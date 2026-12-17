// src/core/kv_ssd_arena.cpp - see include/basalt/core/kv_ssd_arena.hpp.
#include "basalt/core/kv_ssd_arena.hpp"

#include "basalt/core/conversation_memory.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#endif
#endif

namespace basalt::core {

namespace {

using basalt::platform::Completion;
using basalt::platform::DirectFile;
using basalt::platform::IoVec;

constexpr uint64_t kPage = kKvSsdPageBytes;
constexpr uint64_t kInitChunkBytes = 8ull << 20;   // 8 MiB sequential zero-fill chunks (sec. 6.3)
constexpr int      kInitQd = 4;                    // matches P1_REPORT arena-creation gate
constexpr uint64_t kMinJournalBytes = 16ull << 10; // 4 pages minimum
constexpr uint64_t kMinUnitBytes = 8192;           // 1 header page + at least 1 payload page

constexpr char kSuperMagic[8]   = {'B', 'A', 'S', 'A', 'L', 'T', 'K', 'A'};
constexpr char kJournalMagic[8] = {'B', 'K', 'A', 'J', 'R', 'N', '0', '1'};
constexpr char kSnapMagic[8]    = {'B', 'K', 'A', 'S', 'N', 'P', '0', '1'};
constexpr char kExtentMagic[8]  = {'B', 'K', 'A', 'E', 'X', 'T', '0', '1'};
constexpr char kRecordMagic[8]  = {'B', 'K', 'A', 'R', 'E', 'C', '0', '1'};

constexpr uint32_t kJournalMaxEntries = 62;

inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }
inline uint64_t align_down(uint64_t v, uint64_t a) { return (v / a) * a; }

// ------------------------------------------------------------------------------------------------ XXH64 & CRC-64-XZ

constexpr uint64_t kXxhP1 = 11400714785074694791ull;
constexpr uint64_t kXxhP2 = 14029467366897019727ull;
constexpr uint64_t kXxhP3 = 1609587929392839161ull;
constexpr uint64_t kXxhP4 = 9650029242287828579ull;
constexpr uint64_t kXxhP5 = 2870177450012600261ull;

inline uint64_t xxh_rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
inline uint64_t xxh_round(uint64_t acc, uint64_t in) { return xxh_rotl(acc + in * kXxhP2, 31) * kXxhP1; }
inline uint64_t xxh_merge(uint64_t acc, uint64_t v) { return (acc ^ xxh_round(0, v)) * kXxhP1 + kXxhP4; }
inline uint64_t load_le64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline uint32_t load_le32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

/// Streaming XXH64 producing bit-identical digests to `kv_ssd_xxh64` across arbitrary chunk/iovec splits.
struct Xxh64Stream {
    uint64_t total = 0;
    uint64_t v1 = 0, v2 = 0, v3 = 0, v4 = 0;
    uint8_t  mem[32] = {};
    size_t   memsize = 0;
    uint64_t seed = 0;

    explicit Xxh64Stream(uint64_t s = 0) : seed(s) {
        v1 = s + kXxhP1 + kXxhP2;
        v2 = s + kXxhP2;
        v3 = s;
        v4 = s - kXxhP1;
    }

    void update(const void* data, size_t n) {
        if (n == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        const uint8_t* const end = p + n;
        total += n;
        if (memsize + n < 32) {
            std::memcpy(mem + memsize, p, n);
            memsize += n;
            return;
        }
        if (memsize > 0) {
            const size_t fill = 32 - memsize;
            std::memcpy(mem + memsize, p, fill);
            v1 = xxh_round(v1, load_le64(mem));
            v2 = xxh_round(v2, load_le64(mem + 8));
            v3 = xxh_round(v3, load_le64(mem + 16));
            v4 = xxh_round(v4, load_le64(mem + 24));
            p += fill;
            memsize = 0;
        }
        if (p + 32 <= end) {
            const uint8_t* const limit = end - 32;
            do {
                v1 = xxh_round(v1, load_le64(p));
                v2 = xxh_round(v2, load_le64(p + 8));
                v3 = xxh_round(v3, load_le64(p + 16));
                v4 = xxh_round(v4, load_le64(p + 24));
                p += 32;
            } while (p <= limit);
        }
        if (p < end) {
            memsize = (size_t) (end - p);
            std::memcpy(mem, p, memsize);
        }
    }

    void update_zeros(size_t n) {
        if (n == 0) return;
        static constexpr uint8_t kZeros[256] = {};
        while (n > 0) {
            const size_t step = std::min(n, sizeof(kZeros));
            update(kZeros, step);
            n -= step;
        }
    }

    uint64_t digest() const {
        uint64_t h;
        if (total >= 32) {
            h = xxh_rotl(v1, 1) + xxh_rotl(v2, 7) + xxh_rotl(v3, 12) + xxh_rotl(v4, 18);
            h = xxh_merge(h, v1);
            h = xxh_merge(h, v2);
            h = xxh_merge(h, v3);
            h = xxh_merge(h, v4);
        } else {
            h = seed + kXxhP5;
        }
        h += total;
        const uint8_t* p = mem;
        const uint8_t* const end = mem + memsize;
        for (; p + 8 <= end; p += 8) h = xxh_rotl(h ^ xxh_round(0, load_le64(p)), 27) * kXxhP1 + kXxhP4;
        if (p + 4 <= end) {
            h = xxh_rotl(h ^ (uint64_t) load_le32(p) * kXxhP1, 23) * kXxhP2 + kXxhP3;
            p += 4;
        }
        for (; p < end; ++p) h = xxh_rotl(h ^ (uint64_t) *p * kXxhP5, 11) * kXxhP1;
        h ^= h >> 33;
        h *= kXxhP2;
        h ^= h >> 29;
        h *= kXxhP3;
        h ^= h >> 32;
        return h;
    }
};

const std::array<uint64_t, 256>& crc64_table() {
    static const std::array<uint64_t, 256> kTable = [] {
        constexpr uint64_t kPoly = 0xC96C5795D7870F42ull;   // CRC-64-XZ (ECMA-182 reflected)
        std::array<uint64_t, 256> t{};
        for (uint64_t i = 0; i < 256; ++i) {
            uint64_t c = i;
            for (int b = 0; b < 8; ++b) c = (c & 1ull) ? ((c >> 1) ^ kPoly) : (c >> 1);
            t[(size_t) i] = c;
        }
        return t;
    }();
    return kTable;
}

// ------------------------------------------------------------------------------------------------ RAII aligned buffer

struct AlignedBuf {
    void*  p = nullptr;
    size_t n = 0;

    AlignedBuf() = default;
    explicit AlignedBuf(size_t bytes) : p(bytes > 0 ? DirectFile::alloc_aligned(bytes) : nullptr), n(bytes) {}
    ~AlignedBuf() { reset(); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) { reset(); p = o.p; n = o.n; o.p = nullptr; o.n = 0; }
        return *this;
    }
    void reset() {
        if (p) DirectFile::free_aligned(p);
        p = nullptr;
        n = 0;
    }
    uint8_t* data() const { return static_cast<uint8_t*>(p); }
    explicit operator bool() const { return p != nullptr; }
};

// ------------------------------------------------------------------------------------------------ On-disk formats

struct SuperblockPage {
    char     magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t generation;
    uint64_t arena_bytes;
    uint64_t unit_bytes;
    uint32_t extent_cells;
    uint32_t n_units;
    uint64_t journal_off;
    uint64_t journal_bytes;
    uint64_t snapshot_off[2];
    uint64_t snapshot_bytes;
    uint64_t data_off;
    uint64_t active_snapshot_gen;
    uint64_t active_snapshot_seq;
    uint32_t active_snapshot_slot;
    uint32_t reserved0;
    uint64_t written_init;
    uint64_t written_extent;
    uint64_t written_record;
    uint64_t written_journal;
    uint64_t lifetime_read;
    int64_t  day_bucket_epoch_hr;
    uint64_t day_buckets[24];
    int64_t  created_unix;
    int64_t  last_open_unix;
    uint64_t identity;
    uint64_t last_journal_seq;
    char     os_tag[16];
    uint8_t  pad[4096 - 408 - 8];
    uint64_t crc64;
};
static_assert(sizeof(SuperblockPage) == kKvSsdPageBytes, "SuperblockPage must be 4096 bytes");

struct ExtentSegmentDisk {
    uint32_t offset;
    uint32_t length;
    uint64_t xxh64;
};
static_assert(sizeof(ExtentSegmentDisk) == 16, "ExtentSegmentDisk must be 16 bytes");

struct ExtentHeaderPage {
    char              magic[8];
    uint32_t          version;
    uint32_t          flags;
    uint64_t          key;
    uint64_t          identity;
    uint64_t          geom_hash;
    int64_t           cells_from;
    uint32_t          n_cells;
    uint32_t          n_segments;
    uint64_t          lineage;
    uint64_t          payload_bytes;
    uint64_t          stored_bytes;
    uint64_t          content_hash;
    uint32_t          unit_index;
    uint32_t          reserved0;
    uint64_t          user_meta[4];
    ExtentSegmentDisk segments[kKvSsdMaxExtentSegments];
    uint8_t           pad[4096 - 128 - 16 * kKvSsdMaxExtentSegments - 8];
    uint64_t          header_crc64;
};
static_assert(sizeof(ExtentHeaderPage) == kKvSsdPageBytes, "ExtentHeaderPage must be 4096 bytes");

struct RecordChunkHeaderPage {
    char     magic[8];
    uint32_t version;
    uint32_t kind;
    uint64_t key;
    uint64_t identity;
    uint64_t record_gen;
    uint64_t total_payload_bytes;
    uint64_t total_content_hash;
    uint32_t chunk_index;
    uint32_t chunk_count;
    uint32_t unit_index;
    uint32_t chunk_payload_bytes;
    uint64_t chunk_hash;
    uint64_t user_meta[4];
    uint32_t flags;
    uint32_t reserved0;
    uint8_t  pad[4096 - 120 - 8];
    uint64_t header_crc64;
};
static_assert(sizeof(RecordChunkHeaderPage) == kKvSsdPageBytes, "RecordChunkHeaderPage must be 4096 bytes");

enum class JournalOp : uint32_t {
    kNone            = 0,
    kExtentSealed    = 1,
    kRecordBegin     = 2,
    kRecordUnits     = 3,
    kRecordExtRefs   = 4,
    kRecordStateRefs = 5,
    kRecordEnd       = 6,
    kUnitFreed       = 7,
    kRecordDrop      = 8,
    kSnapshot        = 9,
};

struct JournalEntryDisk {
    uint32_t op;
    uint32_t arg0;
    uint8_t  body[56];
};
static_assert(sizeof(JournalEntryDisk) == 64, "JournalEntryDisk must be 64 bytes");

struct JournalPageDisk {
    char             magic[8];
    uint32_t         version;
    uint32_t         n_entries;
    uint64_t         seq;
    int64_t          arena_created_unix;
    uint64_t         txn_id;
    uint32_t         page_in_txn;
    uint32_t         txn_pages;
    int64_t          timestamp_unix;
    uint64_t         batch_written_extent;
    uint64_t         batch_written_record;
    uint64_t         reserved[6];
    JournalEntryDisk entries[kJournalMaxEntries];
    uint64_t         crc64;
};
static_assert(sizeof(JournalPageDisk) == kKvSsdPageBytes, "JournalPageDisk must be 4096 bytes");

struct SnapshotHeaderPage {
    char     magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t snapshot_gen;
    uint64_t covered_seq;
    uint64_t lru_clock;
    uint64_t next_record_gen;
    uint64_t next_txn_id;
    uint32_t n_extents;
    uint32_t n_records;
    uint64_t payload_bytes;
    uint64_t payload_crc64;
    uint8_t  pad[4096 - 80 - 8];
    uint64_t header_crc64;
};
static_assert(sizeof(SnapshotHeaderPage) == kKvSsdPageBytes, "SnapshotHeaderPage must be 4096 bytes");

struct SnapshotExtentDisk {
    uint64_t key;
    uint64_t identity;
    uint64_t geom_hash;
    uint64_t content_hash;
    uint64_t lineage;
    uint64_t lru_clock;
    int64_t  cells_from;
    uint32_t unit;
    uint32_t n_cells;
    uint32_t payload_bytes;
    uint32_t flags;
};
static_assert(sizeof(SnapshotExtentDisk) == 72, "SnapshotExtentDisk must be 72 bytes");

struct SnapshotRecordDisk {
    uint64_t key;
    uint64_t identity;
    uint64_t record_gen;
    uint64_t payload_bytes;
    uint64_t content_hash;
    uint64_t lru_clock;
    uint64_t user_meta[4];
    uint32_t kind;
    uint32_t flags;
    uint32_t n_units;
    uint32_t n_ext_refs;
    uint32_t n_state_refs;
    uint32_t reserved;
};
static_assert(sizeof(SnapshotRecordDisk) == 104, "SnapshotRecordDisk must be 104 bytes");

template <typename T>
inline void put_field(uint8_t* dst, size_t off, const T& val) {
    std::memcpy(dst + off, &val, sizeof(T));
}
template <typename T>
inline T get_field(const uint8_t* src, size_t off) {
    T val{};
    std::memcpy(&val, src + off, sizeof(T));
    return val;
}

uint64_t page_crc64(const void* page) {
    return kv_ssd_crc64(page, kKvSsdPageBytes - sizeof(uint64_t), 0);
}

void fill_os_tag(char (&tag)[16]) {
    std::memset(tag, 0, sizeof(tag));
#if defined(_WIN32)
    const char* s = "win32-x86_64";
#elif defined(__linux__) && (defined(__aarch64__) || defined(_M_ARM64))
    const char* s = "linux-aarch64";
#elif defined(__linux__)
    const char* s = "linux-x86_64";
#else
    const char* s = "posix";
#endif
    std::memcpy(tag, s, std::min(std::strlen(s), sizeof(tag) - 1));
}

int64_t system_unix_now() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

size_t hour_bucket_idx(int64_t hr) {
    int64_t m = hr % 24;
    if (m < 0) m += 24;
    return (size_t) m;
}

bool ends_with_bka(const std::string& p) {
    if (p.size() < 4) return false;
    const size_t n = p.size();
    return p[n - 4] == '.' && (p[n - 3] == 'b' || p[n - 3] == 'B') &&
           (p[n - 2] == 'k' || p[n - 2] == 'K') && (p[n - 1] == 'a' || p[n - 1] == 'A');
}

std::string parent_dir(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    if (slash == std::string::npos) return {};
    if (slash == 0) return "/";
    return path.substr(0, slash);
}

// ------------------------------------------------------------------------------------------------ Platform lock & FIEMAP

enum class FiemapCheck { Ok, Unsupported, NotPreallocated, Error };

#if defined(__linux__)
FiemapCheck check_fiemap_linux(int fd, uint64_t expected_bytes, const std::string& path, std::string& err) {
    constexpr uint32_t kBatch = 256;
    const size_t buf_bytes = sizeof(struct fiemap) + kBatch * sizeof(struct fiemap_extent);
    std::vector<uint8_t> raw(buf_bytes, 0);
    auto* fm = reinterpret_cast<struct fiemap*>(raw.data());

    uint64_t covered = 0;
    while (covered < expected_bytes) {
        std::memset(raw.data(), 0, buf_bytes);
        fm->fm_start = covered;
        fm->fm_length = expected_bytes - covered;
        fm->fm_flags = FIEMAP_FLAG_SYNC;
        fm->fm_extent_count = kBatch;
        if (::ioctl(fd, FS_IOC_FIEMAP, fm) < 0) {
            const int e = errno;
            if (e == EOPNOTSUPP || e == ENOTTY || e == EINVAL) {
                basalt::log::warn("basalt serve",
                                  "kv_ssd: FIEMAP unsupported for %s (%s); skipping preallocation verification",
                                  path.c_str(), std::strerror(e));
                return FiemapCheck::Unsupported;
            }
            err = "kv_ssd: FIEMAP ioctl failed on " + path + " (" + std::strerror(e) + ")";
            return FiemapCheck::Error;
        }
        if (fm->fm_mapped_extents == 0) {
            err = "kv_ssd: " + path + " is sparse or unallocated at offset " + std::to_string(covered);
            return FiemapCheck::NotPreallocated;
        }
        const uint64_t prev = covered;
        bool saw_last = false;
        for (uint32_t i = 0; i < fm->fm_mapped_extents; ++i) {
            const struct fiemap_extent& ext = fm->fm_extents[i];
            if (ext.fe_logical > covered) {
                err = "kv_ssd: " + path + " has an unallocated hole at offset " + std::to_string(covered);
                return FiemapCheck::NotPreallocated;
            }
            if ((ext.fe_flags & (FIEMAP_EXTENT_UNWRITTEN | FIEMAP_EXTENT_DELALLOC)) != 0) {
                err = "kv_ssd: " + path + " contains unwritten or delalloc extents at offset " +
                      std::to_string(ext.fe_logical) + " (must be zero-filled, not fallocate/sparse)";
                return FiemapCheck::NotPreallocated;
            }
            const uint64_t end = ext.fe_logical + ext.fe_length;
            if (end > covered) covered = end;
            if ((ext.fe_flags & FIEMAP_EXTENT_LAST) != 0) saw_last = true;
        }
        if (covered <= prev) {
            err = "kv_ssd: " + path + " FIEMAP made no progress at offset " + std::to_string(covered);
            return FiemapCheck::NotPreallocated;
        }
        if (saw_last && covered < expected_bytes) {
            err = "kv_ssd: " + path + " has a trailing hole after offset " + std::to_string(covered);
            return FiemapCheck::NotPreallocated;
        }
    }
    return FiemapCheck::Ok;
}
#endif

/// Probes whether `path` is currently available (missing or not exclusively locked).
bool probe_candidate_unlocked(const std::string& path) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(basalt::platform::to_wide_path(path).c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        CloseHandle(h);
        return true;
    }
    const DWORD e = GetLastError();
    if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return true;
    if (e == ERROR_SHARING_VIOLATION || e == ERROR_LOCK_VIOLATION) return false;
    return true;   // let open() report permission/other errors explicitly
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (errno == ENOENT) return true;
        return true;   // let open() report permission/other errors explicitly
    }
    const bool ok = (::flock(fd, LOCK_EX | LOCK_NB) == 0);
    if (ok) (void) ::flock(fd, LOCK_UN);
    ::close(fd);
    return ok;
#endif
}

// ------------------------------------------------------------------------------------------------ Token bucket

class TokenBucket {
public:
    void configure(uint64_t rate_bps, uint64_t burst_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        rate_bps_ = rate_bps;
        if (burst_bytes > 0) {
            burst_bytes_ = burst_bytes;
        } else if (rate_bps > 0) {
            burst_bytes_ = std::min<uint64_t>(kKvSsdDefaultIoBurstBytes, std::max<uint64_t>(4ull << 20, rate_bps / 10));
        } else {
            burst_bytes_ = kKvSsdDefaultIoBurstBytes;
        }
        tokens_ = (double) burst_bytes_;
        last_ = std::chrono::steady_clock::now();
        stopped_ = false;
        cv_.notify_all();
    }

    void stop() {
        std::lock_guard<std::mutex> lk(mu_);
        stopped_ = true;
        cv_.notify_all();
    }

    void acquire(uint64_t bytes) {
        if (bytes == 0) return;
        std::unique_lock<std::mutex> lk(mu_);
        while (bytes > 0 && !stopped_) {
            const uint64_t rate = rate_bps_;
            if (rate == 0) return;
            const double cap = (double) std::max<uint64_t>(kPage, burst_bytes_);
            const auto now = std::chrono::steady_clock::now();
            const double dt = std::chrono::duration<double>(now - last_).count();
            if (dt > 0.0) {
                tokens_ = std::min(cap, tokens_ + dt * (double) rate);
                last_ = now;
            }
            const double take = std::min<double>((double) bytes, cap);
            if (tokens_ >= take) {
                tokens_ -= take;
                bytes -= (uint64_t) take;
            } else {
                const double wait_s = (take - tokens_) / (double) rate;
                auto wait_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(wait_s));
                if (wait_ns < std::chrono::nanoseconds(50000)) wait_ns = std::chrono::nanoseconds(50000);
                cv_.wait_for(lk, wait_ns);
            }
        }
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    uint64_t rate_bps_ = 0;
    uint64_t burst_bytes_ = kKvSsdDefaultIoBurstBytes;
    double   tokens_ = 0.0;
    std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
    bool stopped_ = false;
};

// ------------------------------------------------------------------------------------------------ Indexed entries

struct ExtentEntry {
    uint64_t key = 0;
    uint64_t identity = 0;
    uint64_t geom_hash = 0;
    int64_t  cells_from = 0;
    uint32_t n_cells = 0;
    uint32_t flags = 0;
    uint64_t lineage = 0;
    uint64_t content_hash = 0;
    uint32_t payload_bytes = 0;
    uint32_t unit = 0;
    uint32_t refcount = 0;
    uint64_t lru_clock = 0;
};

struct RecordEntry {
    std::weak_ptr<void> hold;
    KvSsdRecordKind kind = KvSsdRecordKind::Conversation;
    uint64_t key = 0;
    uint64_t identity = 0;
    uint64_t record_gen = 0;
    uint64_t payload_bytes = 0;
    uint64_t content_hash = 0;
    uint64_t lru_clock = 0;
    uint32_t flags = 0;
    uint32_t refcount = 0;
    uint64_t user_meta[4] = {0, 0, 0, 0};
    std::vector<uint32_t> units;
    std::vector<uint64_t> ref_extents;
    std::vector<uint64_t> ref_states;
};

enum UnitOwner : uint8_t { kOwnerFree = 0, kOwnerExtent = 1, kOwnerRecord = 2 };

// ------------------------------------------------------------------------------------------------ I/O wait batch

struct IoWaitBatch {
    size_t remaining = 0;
    std::vector<Completion> results;
    std::unordered_map<uint64_t, size_t> tag_to_idx;
};

// ------------------------------------------------------------------------------------------------ Writer jobs

enum class JobKind { kBatch, kDropRecord, kDropCorruptExtent, kDropCorruptRecord, kFlushSnapshot };

struct WriterJob {
    JobKind kind = JobKind::kBatch;
    const KvSsdBatch* batch = nullptr;
    uint64_t key = 0;
    uint64_t expect_gen = 0; // for DropCorruptRecord (avoid dropping a newer replacement)
    uint32_t expect_unit = 0; // for DropCorruptExtent
    KvSsdBatchResult batch_result;
    bool ok = false;
    std::string error;

    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
};

}  // namespace

// ------------------------------------------------------------------------------------------------ Public hash & status

uint64_t kv_ssd_xxh64(const void* data, size_t n, uint64_t seed) {
    Xxh64Stream h(seed);
    h.update(data, n);
    return h.digest();
}

uint64_t kv_ssd_crc64(const void* data, size_t n, uint64_t seed) {
    const auto& table = crc64_table();
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t c = ~seed;
    for (size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return ~c;
}

const char* kv_ssd_open_status_name(KvSsdOpenStatus s) {
    switch (s) {
        case KvSsdOpenStatus::Ok: return "ok";
        case KvSsdOpenStatus::InvalidArgs: return "invalid arguments";
        case KvSsdOpenStatus::NotFound: return "file not found";
        case KvSsdOpenStatus::Locked: return "locked by another instance";
        case KvSsdOpenStatus::ReadOnly: return "read-only or permission denied";
        case KvSsdOpenStatus::SizeMismatch: return "arena size mismatch";
        case KvSsdOpenStatus::UnsupportedVersion: return "unsupported arena format version";
        case KvSsdOpenStatus::LayoutMismatch: return "arena layout or identity mismatch";
        case KvSsdOpenStatus::NotPreallocated: return "file is not fully preallocated";
        case KvSsdOpenStatus::Corrupt: return "corrupt superblock or snapshot";
        case KvSsdOpenStatus::IoError: return "I/O error";
    }
    return "unknown";
}

// ------------------------------------------------------------------------------------------------ KvSsdArena::Impl

struct KvSsdArena::Impl {
    // Configuration & immutable geometry while open
    std::string path;
    KvSsdArenaOptions opts;
    bool open = false;
    uint64_t arena_bytes = 0;
    uint64_t unit_bytes = 0;
    uint32_t extent_cells = 0;
    uint32_t n_units = 0;
    uint64_t identity = 0;
    uint64_t journal_off = 0;
    uint64_t journal_bytes = 0;
    uint64_t n_journal_pages = 0;
    uint64_t snapshot_off[2] = {0, 0};
    uint64_t snapshot_bytes = 0;
    uint64_t data_off = 0;
    int64_t  created_unix = 0;
    int64_t  last_open_unix = 0;

    // File & OS lock
    DirectFile file;
#if !defined(_WIN32)
    int lock_fd = -1;
#endif

    // Shared DirectFile completion demuxer (leader-follower, Linux & Windows identical)
    std::mutex io_mu;
    std::condition_variable io_cv;
    bool poller_active = false;
    std::atomic<uint64_t> next_tag{1};
    std::unordered_map<uint64_t, IoWaitBatch*> inflight;

    TokenBucket bucket;

    // Index & stats (mutated exclusively by writer thread during open operation; read under index_mu)
    mutable std::mutex index_mu;
    std::unordered_map<uint64_t, ExtentEntry> extents;
    std::unordered_map<uint64_t, RecordEntry> records;
    std::vector<uint8_t>  unit_owner;
    std::vector<uint64_t> unit_owner_key;
    std::vector<uint32_t> unit_pin;
    uint32_t free_units = 0;
    uint32_t alloc_cursor = 0;

    // Journal, snapshot, superblock & TBW state (owned by writer thread once running; stats read under index_mu)
    uint64_t sb_gen = 0;
    uint64_t journal_seq = 0;
    uint64_t last_sb_journal_seq = 0;
    uint64_t next_txn_id = 1;
    uint64_t next_record_gen = 1;
    uint64_t lru_clock = 0;
    uint64_t active_snapshot_gen = 0;
    uint64_t active_snapshot_seq = 0;
    uint32_t active_snapshot_slot = 0;
    bool     sb_dirty = false;

    uint64_t written_init = 0;
    uint64_t written_extent = 0;
    uint64_t written_record = 0;
    uint64_t written_journal = 0;
    std::atomic<uint64_t> lifetime_read{0};
    uint64_t clean_skips = 0;
    uint64_t dedupe = 0;
    uint64_t lineage_mismatch = 0;
    uint64_t evicted_records = 0;
    uint64_t corrupt_drops = 0;
    uint64_t snapshots_written = 0;
    double   nvme_read_gbps = 0.0;
    double   nvme_write_gbps = 0.0;
    bool     sync_warned = false;

    int64_t  day_bucket_epoch_hr = 0;
    uint64_t day_buckets[24] = {};
    RefusalEpisodes cap_refusal_episodes;

    // Dedicated writer thread
    std::mutex writer_mu;
    std::condition_variable writer_cv;
    std::deque<WriterJob*> writer_queue;
    bool writer_stop = false;
    std::thread writer_thread;

    int64_t now_unix() const { return opts.clock_fn ? opts.clock_fn() : system_unix_now(); }

    uint64_t unit_offset(uint32_t unit) const { return data_off + (uint64_t) unit * unit_bytes; }

    // ---- Rolling 24h day window (caller holds index_mu or single-threaded open/close)
    void advance_day_window_locked(int64_t unix_sec) {
        const int64_t cur_hr = unix_sec >= 0 ? (unix_sec / 3600) : ((unix_sec - 3599) / 3600);
        if (cur_hr <= day_bucket_epoch_hr) return;
        const int64_t diff = cur_hr - day_bucket_epoch_hr;
        if (diff >= 24) {
            std::memset(day_buckets, 0, sizeof(day_buckets));
        } else {
            for (int64_t h = day_bucket_epoch_hr + 1; h <= cur_hr; ++h) day_buckets[hour_bucket_idx(h)] = 0;
        }
        day_bucket_epoch_hr = cur_hr;
    }

    uint64_t day_bytes_locked(int64_t unix_sec) const {
        const int64_t cur_hr = unix_sec >= 0 ? (unix_sec / 3600) : ((unix_sec - 3599) / 3600);
        const int64_t diff = cur_hr - day_bucket_epoch_hr;
        if (diff >= 24) return 0;
        uint64_t sum = 0;
        for (int i = 0; i < 24; ++i) {
            if (diff > 0) {
                // Exclude buckets that would be zeroed when advancing to cur_hr.
                bool expired = false;
                for (int64_t h = day_bucket_epoch_hr + 1; h <= cur_hr; ++h) {
                    if ((int) hour_bucket_idx(h) == i) { expired = true; break; }
                }
                if (expired) continue;
            }
            sum += day_buckets[i];
        }
        return sum;
    }

    void add_day_bytes_locked(uint64_t bytes, int64_t unix_sec) {
        if (bytes == 0) return;
        advance_day_window_locked(unix_sec);
        const int64_t cur_hr = unix_sec >= 0 ? (unix_sec / 3600) : ((unix_sec - 3599) / 3600);
        // If unix_sec was slightly older than day_bucket_epoch_hr, clamp into current window if within 24h.
        if (day_bucket_epoch_hr - cur_hr >= 24) return;
        const int64_t target_hr = cur_hr > day_bucket_epoch_hr ? day_bucket_epoch_hr : cur_hr;
        day_buckets[hour_bucket_idx(target_hr)] += bytes;
    }

    // ---- Shared DirectFile leader-follower I/O helpers

    uint64_t alloc_tag() {
        uint64_t t = next_tag.fetch_add(1, std::memory_order_relaxed);
        if (t == DirectFile::WAKE_TAG || t == 0) t = next_tag.fetch_add(1, std::memory_order_relaxed);
        return t;
    }

    bool submit_one_io(IoWaitBatch& wb, size_t idx, bool write, const IoVec* iov, size_t n_iov, uint64_t offset,
                       std::string& err) {
        const uint64_t tag = alloc_tag();
        {
            std::lock_guard<std::mutex> lk(io_mu);
            wb.tag_to_idx[tag] = idx;
            ++wb.remaining;
            inflight[tag] = &wb;
        }
        const bool ok = write ? file.submit_writev(iov, n_iov, offset, tag, err)
                              : file.submit_readv(iov, n_iov, offset, tag, err);
        if (!ok) {
            std::lock_guard<std::mutex> lk(io_mu);
            inflight.erase(tag);
            wb.tag_to_idx.erase(tag);
            --wb.remaining;
        }
        return ok;
    }

    /// Waits until `wb.remaining <= target_remaining` (0 waits for every request in `wb`).
    void wait_io_batch(IoWaitBatch& wb, size_t target_remaining = 0) {
        std::unique_lock<std::mutex> lk(io_mu);
        while (wb.remaining > target_remaining) {
            if (!poller_active) {
                poller_active = true;
                lk.unlock();
                Completion comps[64];
                const int n = file.wait(comps, 64, -1);
                lk.lock();
                if (n <= 0 && !file.is_open()) {
                    // File was closed unexpectedly; fail remaining entries of this batch.
                    for (auto& [tag, idx] : wb.tag_to_idx) {
                        inflight.erase(tag);
                        wb.results[idx] = Completion{tag, 0, false, EIO};
                    }
                    wb.tag_to_idx.clear();
                    wb.remaining = 0;
                    poller_active = false;
                    io_cv.notify_all();
                    break;
                }
                for (int i = 0; i < n; ++i) {
                    const Completion& c = comps[i];
                    if (c.tag == DirectFile::WAKE_TAG) continue;
                    auto it = inflight.find(c.tag);
                    if (it == inflight.end()) continue;
                    IoWaitBatch* owner = it->second;
                    inflight.erase(it);
                    auto idx_it = owner->tag_to_idx.find(c.tag);
                    if (idx_it != owner->tag_to_idx.end()) {
                        owner->results[idx_it->second] = c;
                        owner->tag_to_idx.erase(idx_it);
                        if (owner->remaining > 0) --owner->remaining;
                    }
                }
                poller_active = false;
                io_cv.notify_all();
            } else {
                io_cv.wait(lk, [&] { return wb.remaining <= target_remaining || !poller_active; });
            }
        }
    }

    bool sync_read_page(uint64_t offset, void* aligned_dst, uint64_t bytes, bool throttle, std::string& err) {
        if (throttle) bucket.acquire(bytes);
        IoVec iov{aligned_dst, (size_t) bytes};
        IoWaitBatch wb;
        wb.results.resize(1);
        if (!submit_one_io(wb, 0, false, &iov, 1, offset, err)) return false;
        wait_io_batch(wb, 0);
        if (!wb.results[0].ok || wb.results[0].bytes != bytes) {
            err = "kv_ssd: read failed at offset " + std::to_string(offset) + " (got " +
                  std::to_string(wb.results[0].bytes) + "/" + std::to_string(bytes) + ", err " +
                  std::to_string(wb.results[0].error) + ")";
            return false;
        }
        return true;
    }

    bool sync_write_iov(uint64_t offset, const IoVec* iov, size_t n_iov, uint64_t total_bytes, bool throttle,
                        std::string& err) {
        if (throttle) bucket.acquire(total_bytes);
        IoWaitBatch wb;
        wb.results.resize(1);
        if (!submit_one_io(wb, 0, true, iov, n_iov, offset, err)) return false;
        wait_io_batch(wb, 0);
        if (!wb.results[0].ok || wb.results[0].bytes != total_bytes) {
            err = "kv_ssd: write failed at offset " + std::to_string(offset) + " (wrote " +
                  std::to_string(wb.results[0].bytes) + "/" + std::to_string(total_bytes) + ", err " +
                  std::to_string(wb.results[0].error) + ")";
            return false;
        }
        return true;
    }

    // ---- Superblock helpers

    SuperblockPage build_superblock_locked(uint64_t gen, uint64_t pending_journal_bytes, int64_t now_s,
                                           bool count_in_day) {
        SuperblockPage sb{};
        std::memcpy(sb.magic, kSuperMagic, sizeof(kSuperMagic));
        sb.version = kKvSsdArenaVersion;
        sb.header_bytes = kKvSsdPageBytes;
        sb.generation = gen;
        sb.arena_bytes = arena_bytes;
        sb.unit_bytes = unit_bytes;
        sb.extent_cells = extent_cells;
        sb.n_units = n_units;
        sb.journal_off = journal_off;
        sb.journal_bytes = journal_bytes;
        sb.snapshot_off[0] = snapshot_off[0];
        sb.snapshot_off[1] = snapshot_off[1];
        sb.snapshot_bytes = snapshot_bytes;
        sb.data_off = data_off;
        sb.active_snapshot_gen = active_snapshot_gen;
        sb.active_snapshot_seq = active_snapshot_seq;
        sb.active_snapshot_slot = active_snapshot_slot;
        sb.written_init = written_init;
        sb.written_extent = written_extent;
        sb.written_record = written_record;
        sb.written_journal = written_journal + pending_journal_bytes;
        sb.lifetime_read = lifetime_read.load(std::memory_order_relaxed);
        advance_day_window_locked(now_s);
        if (count_in_day && pending_journal_bytes > 0) {
            // Preview updated day buckets inside the serialized SB without mutating until I/O succeeds.
            std::memcpy(sb.day_buckets, day_buckets, sizeof(day_buckets));
            sb.day_bucket_epoch_hr = day_bucket_epoch_hr;
            const int64_t cur_hr = now_s >= 0 ? (now_s / 3600) : ((now_s - 3599) / 3600);
            if (day_bucket_epoch_hr - cur_hr < 24) {
                const int64_t target_hr = cur_hr > day_bucket_epoch_hr ? day_bucket_epoch_hr : cur_hr;
                sb.day_buckets[hour_bucket_idx(target_hr)] += pending_journal_bytes;
            }
        } else {
            sb.day_bucket_epoch_hr = day_bucket_epoch_hr;
            std::memcpy(sb.day_buckets, day_buckets, sizeof(day_buckets));
        }
        sb.created_unix = created_unix;
        sb.last_open_unix = last_open_unix;
        sb.identity = identity;
        sb.last_journal_seq = journal_seq;
        fill_os_tag(sb.os_tag);
        sb.crc64 = page_crc64(&sb);
        return sb;
    }

    bool write_superblock(bool count_in_day, bool throttle, std::string& err) {
        AlignedBuf buf(kPage);
        if (!buf) { err = "kv_ssd: failed to allocate aligned superblock buffer"; return false; }
        const int64_t now_s = now_unix();
        uint64_t next_gen = 0;
        SuperblockPage sb{};
        {
            std::lock_guard<std::mutex> lk(index_mu);
            next_gen = sb_gen + 1;
            sb = build_superblock_locked(next_gen, kPage, now_s, count_in_day);
        }
        std::memcpy(buf.data(), &sb, kPage);
        const uint64_t off = ((next_gen - 1) & 1ull) * kPage;
        IoVec iov{buf.data(), kPage};
        if (!sync_write_iov(off, &iov, 1, kPage, throttle, err)) return false;
        if (!file.sync(err)) return false;
        {
            std::lock_guard<std::mutex> lk(index_mu);
            sb_gen = next_gen;
            written_journal += kPage;
            last_sb_journal_seq = journal_seq;
            if (count_in_day) add_day_bytes_locked(kPage, now_s);
            sb_dirty = false;
        }
        return true;
    }

    static bool validate_superblock_layout(const SuperblockPage& sb, uint64_t file_size) {
        if (sb.header_bytes != kPage || sb.generation == 0) return false;
        if (sb.arena_bytes != file_size || sb.arena_bytes < 2 * kPage + kMinJournalBytes + 2 * kPage + kMinUnitBytes)
            return false;
        if (sb.unit_bytes < kMinUnitBytes || (sb.unit_bytes % kPage) != 0) return false;
        if (sb.extent_cells == 0 || sb.n_units == 0) return false;
        if (sb.journal_off != 2 * kPage || sb.journal_bytes < kMinJournalBytes || (sb.journal_bytes % kPage) != 0)
            return false;
        if (sb.snapshot_bytes < kPage || (sb.snapshot_bytes % kPage) != 0) return false;
        if (sb.snapshot_off[0] != sb.journal_off + sb.journal_bytes) return false;
        if (sb.snapshot_off[1] != sb.snapshot_off[0] + sb.snapshot_bytes) return false;
        if (sb.data_off != sb.snapshot_off[1] + sb.snapshot_bytes) return false;
        if (sb.data_off > sb.arena_bytes) return false;
        if ((sb.arena_bytes - sb.data_off) / sb.unit_bytes < sb.n_units) return false;
        if (sb.active_snapshot_slot > 1) return false;
        return true;
    }

    // ---- Index state helpers (caller holds index_mu or runs during single-threaded open)

    void reset_index_locked() {
        extents.clear();
        records.clear();
        unit_owner.assign(n_units, kOwnerFree);
        unit_owner_key.assign(n_units, 0);
        unit_pin.assign(n_units, 0);
        free_units = n_units;
        alloc_cursor = 0;
    }

    void mark_unit_owned_locked(uint32_t u, UnitOwner owner, uint64_t key) {
        if (u >= n_units) return;
        if (unit_owner[u] == kOwnerFree) {
            if (free_units > 0) --free_units;
        }
        unit_owner[u] = owner;
        unit_owner_key[u] = key;
    }

    void mark_unit_free_locked(uint32_t u) {
        if (u >= n_units) return;
        if (unit_owner[u] != kOwnerFree) {
            unit_owner[u] = kOwnerFree;
            unit_owner_key[u] = 0;
            ++free_units;
        }
    }

    void rebuild_ownership_and_refcounts_locked() {
        unit_owner.assign(n_units, kOwnerFree);
        unit_owner_key.assign(n_units, 0);
        free_units = n_units;
        for (auto& [k, e] : extents) {
            e.refcount = 0;
            mark_unit_owned_locked(e.unit, kOwnerExtent, k);
        }
        for (auto& [k, r] : records) {
            r.refcount = 0;
            for (uint32_t u : r.units) mark_unit_owned_locked(u, kOwnerRecord, k);
        }
        for (const auto& [k, r] : records) {
            for (uint64_t ek : r.ref_extents) {
                auto it = extents.find(ek);
                if (it != extents.end()) ++it->second.refcount;
            }
            for (uint64_t sk : r.ref_states) {
                auto it = records.find(sk);
                if (it != records.end()) ++it->second.refcount;
            }
        }
    }

    /// Drops a record from the index, freeing its own units and any referenced extents/states whose refcount hits 0.
    /// Keys in `keep_extents` / `keep_states` are decremented to 0 without freeing (used when an incoming batch
    /// will immediately reference them). Appends all freed units to `freed_out`.
    void drop_record_internal_locked(uint64_t key,
                                     const std::unordered_set<uint64_t>* keep_extents,
                                     const std::unordered_set<uint64_t>* keep_states,
                                     std::vector<uint32_t>& freed_out) {
        auto it = records.find(key);
        if (it == records.end()) return;
        RecordEntry rec = std::move(it->second);
        records.erase(it);

        for (uint32_t u : rec.units) {
            if (u < n_units && unit_owner[u] == kOwnerRecord && unit_owner_key[u] == key) {
                mark_unit_free_locked(u);
                freed_out.push_back(u);
            }
        }
        for (uint64_t ek : rec.ref_extents) {
            auto eit = extents.find(ek);
            if (eit == extents.end()) continue;
            if (eit->second.refcount > 0) --eit->second.refcount;
            if (eit->second.refcount == 0 && (!keep_extents || keep_extents->count(ek) == 0)) {
                const uint32_t u = eit->second.unit;
                extents.erase(eit);
                if (u < n_units && unit_owner[u] == kOwnerExtent && unit_owner_key[u] == ek) {
                    mark_unit_free_locked(u);
                    freed_out.push_back(u);
                }
            }
        }
        for (uint64_t sk : rec.ref_states) {
            auto sit = records.find(sk);
            if (sit == records.end()) continue;
            if (sit->second.refcount > 0) --sit->second.refcount;
            if (sit->second.refcount == 0 && (!keep_states || keep_states->count(sk) == 0)) {
                drop_record_internal_locked(sk, keep_extents, keep_states, freed_out);
            }
        }
    }

    /// Applies an atomic record replacement / insertion in RAM index.
    void apply_record_put_locked(RecordEntry next, std::vector<uint32_t>* freed_old_out) {
        // Bump refcounts for the NEW record's references FIRST so shared extents/states never dip to 0.
        for (uint64_t ek : next.ref_extents) {
            auto eit = extents.find(ek);
            if (eit != extents.end()) ++eit->second.refcount;
        }
        for (uint64_t sk : next.ref_states) {
            auto sit = records.find(sk);
            if (sit != records.end()) ++sit->second.refcount;
        }

        // Preserve any incoming references if this record is itself referenced (e.g. State record replacement).
        uint32_t inherited_refs = 0;
        std::vector<uint32_t> freed;
        auto old_it = records.find(next.key);
        if (old_it != records.end()) {
            inherited_refs = old_it->second.refcount;
            RecordEntry old = std::move(old_it->second);
            records.erase(old_it);
            for (uint32_t u : old.units) {
                if (u < n_units && unit_owner[u] == kOwnerRecord && unit_owner_key[u] == old.key) {
                    mark_unit_free_locked(u);
                    freed.push_back(u);
                }
            }
            for (uint64_t ek : old.ref_extents) {
                auto eit = extents.find(ek);
                if (eit == extents.end()) continue;
                if (eit->second.refcount > 0) --eit->second.refcount;
                if (eit->second.refcount == 0) {
                    const uint32_t u = eit->second.unit;
                    extents.erase(eit);
                    if (u < n_units && unit_owner[u] == kOwnerExtent && unit_owner_key[u] == ek) {
                        mark_unit_free_locked(u);
                        freed.push_back(u);
                    }
                }
            }
            for (uint64_t sk : old.ref_states) {
                auto sit = records.find(sk);
                if (sit == records.end()) continue;
                if (sit->second.refcount > 0) --sit->second.refcount;
                if (sit->second.refcount == 0) drop_record_internal_locked(sk, nullptr, nullptr, freed);
            }
        }
        next.refcount = inherited_refs;
        for (uint32_t u : next.units) mark_unit_owned_locked(u, kOwnerRecord, next.key);
        if (next.lru_clock > lru_clock) lru_clock = next.lru_clock;
        if (next.record_gen >= next_record_gen) next_record_gen = next.record_gen + 1;
        records[next.key] = std::move(next);
        if (freed_old_out) freed_old_out->insert(freed_old_out->end(), freed.begin(), freed.end());
    }

    // ---- Journal serialization & replay

    static void append_unit_freed_entries(std::vector<JournalEntryDisk>& out, const std::vector<uint32_t>& units) {
        for (size_t i = 0; i < units.size(); i += 14) {
            const uint32_t cnt = (uint32_t) std::min<size_t>(14, units.size() - i);
            JournalEntryDisk e{};
            e.op = (uint32_t) JournalOp::kUnitFreed;
            e.arg0 = cnt;
            for (uint32_t j = 0; j < cnt; ++j) put_field(e.body, (size_t) j * 4, units[i + j]);
            out.push_back(e);
        }
    }

    static void append_extent_sealed_entry(std::vector<JournalEntryDisk>& out, const ExtentEntry& ext) {
        JournalEntryDisk e{};
        e.op = (uint32_t) JournalOp::kExtentSealed;
        e.arg0 = ext.unit;
        put_field(e.body, 0, ext.key);
        put_field(e.body, 8, ext.identity);
        put_field(e.body, 16, ext.geom_hash);
        put_field(e.body, 24, ext.content_hash);
        put_field(e.body, 32, ext.lineage);
        put_field<uint32_t>(e.body, 40, (uint32_t) ext.cells_from);
        put_field(e.body, 44, ext.n_cells);
        put_field(e.body, 48, ext.payload_bytes);
        put_field(e.body, 52, ext.flags);
        out.push_back(e);
    }

    static void append_record_put_entries(std::vector<JournalEntryDisk>& out, const RecordEntry& rec) {
        JournalEntryDisk beg{};
        beg.op = (uint32_t) JournalOp::kRecordBegin;
        beg.arg0 = (uint32_t) rec.kind;
        put_field(beg.body, 0, rec.key);
        put_field(beg.body, 8, rec.identity);
        put_field(beg.body, 16, rec.record_gen);
        put_field(beg.body, 24, rec.payload_bytes);
        put_field(beg.body, 32, rec.content_hash);
        put_field(beg.body, 40, rec.lru_clock);
        put_field<uint16_t>(beg.body, 48, (uint16_t) rec.units.size());
        put_field<uint16_t>(beg.body, 50, (uint16_t) rec.ref_extents.size());
        put_field<uint16_t>(beg.body, 52, (uint16_t) rec.ref_states.size());
        put_field<uint16_t>(beg.body, 54, 0);
        out.push_back(beg);

        for (size_t i = 0; i < rec.units.size(); i += 14) {
            const uint32_t cnt = (uint32_t) std::min<size_t>(14, rec.units.size() - i);
            JournalEntryDisk u{};
            u.op = (uint32_t) JournalOp::kRecordUnits;
            u.arg0 = cnt;
            for (uint32_t j = 0; j < cnt; ++j) put_field(u.body, (size_t) j * 4, rec.units[i + j]);
            out.push_back(u);
        }
        for (size_t i = 0; i < rec.ref_extents.size(); i += 7) {
            const uint32_t cnt = (uint32_t) std::min<size_t>(7, rec.ref_extents.size() - i);
            JournalEntryDisk r{};
            r.op = (uint32_t) JournalOp::kRecordExtRefs;
            r.arg0 = cnt;
            for (uint32_t j = 0; j < cnt; ++j) put_field(r.body, (size_t) j * 8, rec.ref_extents[i + j]);
            out.push_back(r);
        }
        for (size_t i = 0; i < rec.ref_states.size(); i += 7) {
            const uint32_t cnt = (uint32_t) std::min<size_t>(7, rec.ref_states.size() - i);
            JournalEntryDisk r{};
            r.op = (uint32_t) JournalOp::kRecordStateRefs;
            r.arg0 = cnt;
            for (uint32_t j = 0; j < cnt; ++j) put_field(r.body, (size_t) j * 8, rec.ref_states[i + j]);
            out.push_back(r);
        }
        JournalEntryDisk end{};
        end.op = (uint32_t) JournalOp::kRecordEnd;
        end.arg0 = rec.flags;
        put_field(end.body, 0, rec.key);
        put_field(end.body, 8, rec.record_gen);
        for (int k = 0; k < 4; ++k) put_field(end.body, 16 + (size_t) k * 8, rec.user_meta[k]);
        out.push_back(end);
    }

    static void append_record_drop_entry(std::vector<JournalEntryDisk>& out, KvSsdRecordKind kind, uint64_t key) {
        JournalEntryDisk e{};
        e.op = (uint32_t) JournalOp::kRecordDrop;
        e.arg0 = (uint32_t) kind;
        put_field(e.body, 0, key);
        out.push_back(e);
    }

    static size_t journal_pages_needed(size_t n_entries) {
        return n_entries == 0 ? 0 : (n_entries + kJournalMaxEntries - 1) / kJournalMaxEntries;
    }

    /// Writes `entries` as one atomic multi-page journal transaction + fdatasync.
    /// Does NOT trigger automatic snapshot here; caller checks snapshot thresholds before/after.
    bool write_journal_txn(const std::vector<JournalEntryDisk>& entries, uint64_t batch_ext_bytes,
                           uint64_t batch_rec_bytes, int64_t now_s, uint64_t& journal_bytes_written,
                           std::string& err) {
        journal_bytes_written = 0;
        if (entries.empty()) return true;
        const size_t n_pages = journal_pages_needed(entries.size());
        if (n_pages > n_journal_pages) {
            err = "kv_ssd: journal transaction (" + std::to_string(n_pages) + " pages) exceeds journal ring (" +
                  std::to_string(n_journal_pages) + " pages)";
            return false;
        }
        const uint64_t txn = next_txn_id++;
        const uint64_t start_seq = journal_seq + 1;

        AlignedBuf buf(n_pages * kPage);
        if (!buf) { err = "kv_ssd: failed to allocate journal write buffer"; return false; }
        std::memset(buf.data(), 0, n_pages * kPage);

        for (size_t p = 0; p < n_pages; ++p) {
            JournalPageDisk page{};
            std::memcpy(page.magic, kJournalMagic, sizeof(kJournalMagic));
            page.version = kKvSsdArenaVersion;
            const size_t from = p * kJournalMaxEntries;
            const size_t cnt = std::min<size_t>(kJournalMaxEntries, entries.size() - from);
            page.n_entries = (uint32_t) cnt;
            page.seq = start_seq + p;
            page.arena_created_unix = created_unix;
            page.txn_id = txn;
            page.page_in_txn = (uint32_t) p;
            page.txn_pages = (uint32_t) n_pages;
            page.timestamp_unix = now_s;
            if (p + 1 == n_pages) {
                page.batch_written_extent = batch_ext_bytes;
                page.batch_written_record = batch_rec_bytes;
            }
            for (size_t j = 0; j < cnt; ++j) page.entries[j] = entries[from + j];
            page.crc64 = page_crc64(&page);
            std::memcpy(buf.data() + p * kPage, &page, kPage);
        }

        // Handle wrap across end of ring in at most two contiguous writes.
        const uint64_t first_slot = (start_seq - 1) % n_journal_pages;
        const size_t first_run = (size_t) std::min<uint64_t>(n_pages, n_journal_pages - first_slot);
        const size_t second_run = n_pages - first_run;

        const uint64_t total_jrn_bytes = (uint64_t) n_pages * kPage;
        bucket.acquire(total_jrn_bytes);

        IoWaitBatch wb;
        wb.results.resize(second_run > 0 ? 2 : 1);
        IoVec iov0{buf.data(), first_run * kPage};
        if (!submit_one_io(wb, 0, true, &iov0, 1, journal_off + first_slot * kPage, err)) return false;
        if (second_run > 0) {
            IoVec iov1{buf.data() + first_run * kPage, second_run * kPage};
            if (!submit_one_io(wb, 1, true, &iov1, 1, journal_off, err)) {
                wait_io_batch(wb, 0);
                return false;
            }
        }
        wait_io_batch(wb, 0);
        if (!wb.results[0].ok || wb.results[0].bytes != first_run * kPage ||
            (second_run > 0 && (!wb.results[1].ok || wb.results[1].bytes != second_run * kPage))) {
            err = "kv_ssd: journal write failed";
            return false;
        }
        if (!file.sync(err)) return false;

        journal_seq = start_seq + n_pages - 1;
        journal_bytes_written = total_jrn_bytes;
        {
            std::lock_guard<std::mutex> lk(index_mu);
            written_journal += total_jrn_bytes;
            add_day_bytes_locked(total_jrn_bytes, now_s);
            sb_dirty = true;
        }
        return true;
    }

    // ---- Index Snapshot A/B write & load

    bool write_snapshot_and_superblock(std::string& err) {
        const uint32_t next_slot = (active_snapshot_gen == 0) ? 0u : (1u - active_snapshot_slot);
        const uint64_t next_gen = active_snapshot_gen + 1;
        const uint64_t covered_seq = journal_seq;

        std::vector<uint8_t> payload;
        uint32_t n_ext = 0, n_rec = 0;
        uint64_t snap_lru = 0, snap_rec_gen = 0, snap_txn = 0;
        {
            std::lock_guard<std::mutex> lk(index_mu);
            n_ext = (uint32_t) extents.size();
            n_rec = (uint32_t) records.size();
            snap_lru = lru_clock;
            snap_rec_gen = next_record_gen;
            snap_txn = next_txn_id;

            size_t est = (size_t) n_ext * sizeof(SnapshotExtentDisk);
            for (const auto& [k, r] : records) {
                est += sizeof(SnapshotRecordDisk) + r.units.size() * 4 + (r.ref_extents.size() + r.ref_states.size()) * 8;
            }
            payload.reserve(est);
            auto append_bytes = [&](const void* src, size_t n) {
                const auto* b = static_cast<const uint8_t*>(src);
                payload.insert(payload.end(), b, b + n);
            };
            for (const auto& [k, e] : extents) {
                SnapshotExtentDisk d{};
                d.key = e.key;
                d.identity = e.identity;
                d.geom_hash = e.geom_hash;
                d.content_hash = e.content_hash;
                d.lineage = e.lineage;
                d.lru_clock = e.lru_clock;
                d.cells_from = e.cells_from;
                d.unit = e.unit;
                d.n_cells = e.n_cells;
                d.payload_bytes = e.payload_bytes;
                d.flags = e.flags;
                append_bytes(&d, sizeof(d));
            }
            for (const auto& [k, r] : records) {
                SnapshotRecordDisk d{};
                d.key = r.key;
                d.identity = r.identity;
                d.record_gen = r.record_gen;
                d.payload_bytes = r.payload_bytes;
                d.content_hash = r.content_hash;
                d.lru_clock = r.lru_clock;
                for (int i = 0; i < 4; ++i) d.user_meta[i] = r.user_meta[i];
                d.kind = (uint32_t) r.kind;
                d.flags = r.flags;
                d.n_units = (uint32_t) r.units.size();
                d.n_ext_refs = (uint32_t) r.ref_extents.size();
                d.n_state_refs = (uint32_t) r.ref_states.size();
                append_bytes(&d, sizeof(d));
                if (!r.units.empty()) append_bytes(r.units.data(), r.units.size() * sizeof(uint32_t));
                if (!r.ref_extents.empty()) append_bytes(r.ref_extents.data(), r.ref_extents.size() * sizeof(uint64_t));
                if (!r.ref_states.empty()) append_bytes(r.ref_states.data(), r.ref_states.size() * sizeof(uint64_t));
            }
        }

        const uint64_t aligned_total = align_up(kPage + payload.size(), kPage);
        if (aligned_total > snapshot_bytes) {
            err = "kv_ssd: serialized index snapshot (" + std::to_string(aligned_total) +
                  " B) exceeds snapshot slot (" + std::to_string(snapshot_bytes) + " B)";
            return false;
        }

        AlignedBuf buf((size_t) aligned_total);
        if (!buf) { err = "kv_ssd: failed to allocate snapshot buffer"; return false; }
        std::memset(buf.data(), 0, (size_t) aligned_total);

        SnapshotHeaderPage hdr{};
        std::memcpy(hdr.magic, kSnapMagic, sizeof(kSnapMagic));
        hdr.version = kKvSsdArenaVersion;
        hdr.header_bytes = kKvSsdPageBytes;
        hdr.snapshot_gen = next_gen;
        hdr.covered_seq = covered_seq;
        hdr.lru_clock = snap_lru;
        hdr.next_record_gen = snap_rec_gen;
        hdr.next_txn_id = snap_txn;
        hdr.n_extents = n_ext;
        hdr.n_records = n_rec;
        hdr.payload_bytes = payload.size();
        hdr.payload_crc64 = kv_ssd_crc64(payload.data(), payload.size(), 0);
        hdr.header_crc64 = page_crc64(&hdr);

        std::memcpy(buf.data(), &hdr, kPage);
        if (!payload.empty()) std::memcpy(buf.data() + kPage, payload.data(), payload.size());

        const int64_t now_s = now_unix();
        IoVec iov{buf.data(), (size_t) aligned_total};
        if (!sync_write_iov(snapshot_off[next_slot], &iov, 1, aligned_total, true, err)) return false;
        if (!file.sync(err)) return false;

        {
            std::lock_guard<std::mutex> lk(index_mu);
            written_journal += aligned_total;
            add_day_bytes_locked(aligned_total, now_s);
            ++snapshots_written;
            sb_dirty = true;
        }

        // Write SNAPSHOT entry into journal ring (before updating superblock).
        JournalEntryDisk snap_e{};
        snap_e.op = (uint32_t) JournalOp::kSnapshot;
        snap_e.arg0 = next_slot;
        put_field(snap_e.body, 0, next_gen);
        put_field(snap_e.body, 8, covered_seq);
        uint64_t jrn_w = 0;
        if (!write_journal_txn({snap_e}, 0, 0, now_s, jrn_w, err)) return false;

        active_snapshot_slot = next_slot;
        active_snapshot_gen = next_gen;
        active_snapshot_seq = covered_seq;

        // Immediately persist alternating superblock so overwritten ring pages are never needed for replay.
        return write_superblock(/*count_in_day=*/true, /*throttle=*/true, err);
    }

    bool maybe_snapshot_before_txn(size_t incoming_pages, std::string& err) {
        // Reserve 1 page for the kSnapshot journal entry itself so we never overwrite an un-snapshotted page!
        const uint64_t used = journal_seq - active_snapshot_seq;
        if (used + incoming_pages + 1 >= n_journal_pages) {
            return write_snapshot_and_superblock(err);
        }
        return true;
    }

    bool maybe_snapshot_after_txn(std::string& err) {
        const uint64_t used = journal_seq - active_snapshot_seq;
        if (used * 4 >= n_journal_pages * 3) {
            return write_snapshot_and_superblock(err);
        }
        return true;
    }

    bool load_snapshot_on_open(uint32_t slot, uint64_t expect_gen, uint64_t expect_seq, std::string& err) {
        AlignedBuf hdr_buf(kPage);
        if (!hdr_buf) { err = "kv_ssd: failed to allocate snapshot header buffer"; return false; }
        if (!sync_read_page(snapshot_off[slot], hdr_buf.data(), kPage, false, err)) return false;

        SnapshotHeaderPage hdr{};
        std::memcpy(&hdr, hdr_buf.data(), kPage);
        if (std::memcmp(hdr.magic, kSnapMagic, sizeof(kSnapMagic)) != 0 || hdr.version != kKvSsdArenaVersion ||
            hdr.header_bytes != kPage || page_crc64(&hdr) != hdr.header_crc64) {
            err = "kv_ssd: corrupt snapshot header in slot " + std::to_string(slot);
            return false;
        }
        if (hdr.snapshot_gen != expect_gen || hdr.covered_seq != expect_seq) {
            err = "kv_ssd: snapshot generation/sequence mismatch";
            return false;
        }
        if (hdr.payload_bytes > snapshot_bytes - kPage) {
            err = "kv_ssd: snapshot payload exceeds slot size";
            return false;
        }
        const uint64_t aligned_payload = align_up(hdr.payload_bytes, kPage);
        std::vector<uint8_t> payload_copy;
        if (aligned_payload > 0) {
            AlignedBuf pbuf((size_t) aligned_payload);
            if (!pbuf) { err = "kv_ssd: failed to allocate snapshot payload buffer"; return false; }
            if (!sync_read_page(snapshot_off[slot] + kPage, pbuf.data(), aligned_payload, false, err)) return false;
            if (kv_ssd_crc64(pbuf.data(), (size_t) hdr.payload_bytes, 0) != hdr.payload_crc64) {
                err = "kv_ssd: snapshot payload CRC mismatch";
                return false;
            }
            payload_copy.assign(pbuf.data(), pbuf.data() + hdr.payload_bytes);
        } else {
            if (kv_ssd_crc64(nullptr, 0, 0) != hdr.payload_crc64) {
                err = "kv_ssd: empty snapshot CRC mismatch";
                return false;
            }
        }

        reset_index_locked();
        size_t pos = 0;
        auto take_bytes = [&](void* dst, size_t n) -> bool {
            if (n > payload_copy.size() - pos) return false;
            if (n > 0) std::memcpy(dst, payload_copy.data() + pos, n);
            pos += n;
            return true;
        };
        for (uint32_t i = 0; i < hdr.n_extents; ++i) {
            SnapshotExtentDisk d{};
            if (!take_bytes(&d, sizeof(d)) || d.unit >= n_units) {
                err = "kv_ssd: corrupt extent entry in snapshot";
                return false;
            }
            ExtentEntry e;
            e.key = d.key;
            e.identity = d.identity;
            e.geom_hash = d.geom_hash;
            e.content_hash = d.content_hash;
            e.lineage = d.lineage;
            e.lru_clock = d.lru_clock;
            e.cells_from = d.cells_from;
            e.unit = d.unit;
            e.n_cells = d.n_cells;
            e.payload_bytes = d.payload_bytes;
            e.flags = d.flags;
            extents[e.key] = e;
        }
        for (uint32_t i = 0; i < hdr.n_records; ++i) {
            SnapshotRecordDisk d{};
            if (!take_bytes(&d, sizeof(d))) {
                err = "kv_ssd: corrupt record entry in snapshot";
                return false;
            }
            if (d.kind != (uint32_t) KvSsdRecordKind::Conversation && d.kind != (uint32_t) KvSsdRecordKind::State) {
                err = "kv_ssd: unknown record kind in snapshot";
                return false;
            }
            RecordEntry r;
            r.kind = (KvSsdRecordKind) d.kind;
            r.key = d.key;
            r.identity = d.identity;
            r.record_gen = d.record_gen;
            r.payload_bytes = d.payload_bytes;
            r.content_hash = d.content_hash;
            r.lru_clock = d.lru_clock;
            for (int k = 0; k < 4; ++k) r.user_meta[k] = d.user_meta[k];
            r.flags = d.flags;
            r.units.resize(d.n_units);
            r.ref_extents.resize(d.n_ext_refs);
            r.ref_states.resize(d.n_state_refs);
            if (!take_bytes(r.units.data(), r.units.size() * sizeof(uint32_t)) ||
                !take_bytes(r.ref_extents.data(), r.ref_extents.size() * sizeof(uint64_t)) ||
                !take_bytes(r.ref_states.data(), r.ref_states.size() * sizeof(uint64_t))) {
                err = "kv_ssd: truncated record lists in snapshot";
                return false;
            }
            for (uint32_t u : r.units) {
                if (u >= n_units) { err = "kv_ssd: snapshot record unit out of range"; return false; }
            }
            records[r.key] = std::move(r);
        }
        if (pos != payload_copy.size()) {
            err = "kv_ssd: trailing bytes in snapshot payload";
            return false;
        }
        lru_clock = hdr.lru_clock;
        next_record_gen = std::max<uint64_t>(1, hdr.next_record_gen);
        next_txn_id = std::max<uint64_t>(1, hdr.next_txn_id);
        rebuild_ownership_and_refcounts_locked();
        return true;
    }

    bool apply_journal_txn_on_replay(const std::vector<JournalPageDisk>& pages) {
        bool in_record = false;
        RecordEntry cur_rec;
        uint16_t expect_units = 0, expect_ext_refs = 0, expect_state_refs = 0;

        // First validate structural integrity of the transaction entries before mutating state.
        std::vector<JournalEntryDisk> all;
        for (const auto& pg : pages) {
            for (uint32_t i = 0; i < pg.n_entries; ++i) all.push_back(pg.entries[i]);
        }

        for (const auto& e : all) {
            const auto op = (JournalOp) e.op;
            switch (op) {
                case JournalOp::kExtentSealed: {
                    if (in_record) return false;
                    const uint32_t unit = e.arg0;
                    if (unit >= n_units) return false;
                    ExtentEntry ext;
                    ext.unit = unit;
                    ext.key = get_field<uint64_t>(e.body, 0);
                    ext.identity = get_field<uint64_t>(e.body, 8);
                    ext.geom_hash = get_field<uint64_t>(e.body, 16);
                    ext.content_hash = get_field<uint64_t>(e.body, 24);
                    ext.lineage = get_field<uint64_t>(e.body, 32);
                    ext.cells_from = (int64_t) get_field<uint32_t>(e.body, 40);
                    ext.n_cells = get_field<uint32_t>(e.body, 44);
                    ext.payload_bytes = get_field<uint32_t>(e.body, 48);
                    ext.flags = get_field<uint32_t>(e.body, 52);
                    ext.lru_clock = ++lru_clock;
                    extents[ext.key] = ext;
                    mark_unit_owned_locked(unit, kOwnerExtent, ext.key);
                    break;
                }
                case JournalOp::kRecordBegin: {
                    if (in_record) return false;
                    if (e.arg0 != (uint32_t) KvSsdRecordKind::Conversation &&
                        e.arg0 != (uint32_t) KvSsdRecordKind::State)
                        return false;
                    cur_rec = RecordEntry{};
                    cur_rec.kind = (KvSsdRecordKind) e.arg0;
                    cur_rec.key = get_field<uint64_t>(e.body, 0);
                    cur_rec.identity = get_field<uint64_t>(e.body, 8);
                    cur_rec.record_gen = get_field<uint64_t>(e.body, 16);
                    cur_rec.payload_bytes = get_field<uint64_t>(e.body, 24);
                    cur_rec.content_hash = get_field<uint64_t>(e.body, 32);
                    cur_rec.lru_clock = get_field<uint64_t>(e.body, 40);
                    expect_units = get_field<uint16_t>(e.body, 48);
                    expect_ext_refs = get_field<uint16_t>(e.body, 50);
                    expect_state_refs = get_field<uint16_t>(e.body, 52);
                    cur_rec.units.reserve(expect_units);
                    cur_rec.ref_extents.reserve(expect_ext_refs);
                    cur_rec.ref_states.reserve(expect_state_refs);
                    in_record = true;
                    break;
                }
                case JournalOp::kRecordUnits: {
                    if (!in_record || e.arg0 > 14) return false;
                    for (uint32_t j = 0; j < e.arg0; ++j) {
                        const uint32_t u = get_field<uint32_t>(e.body, (size_t) j * 4);
                        if (u >= n_units) return false;
                        cur_rec.units.push_back(u);
                    }
                    break;
                }
                case JournalOp::kRecordExtRefs: {
                    if (!in_record || e.arg0 > 7) return false;
                    for (uint32_t j = 0; j < e.arg0; ++j)
                        cur_rec.ref_extents.push_back(get_field<uint64_t>(e.body, (size_t) j * 8));
                    break;
                }
                case JournalOp::kRecordStateRefs: {
                    if (!in_record || e.arg0 > 7) return false;
                    for (uint32_t j = 0; j < e.arg0; ++j)
                        cur_rec.ref_states.push_back(get_field<uint64_t>(e.body, (size_t) j * 8));
                    break;
                }
                case JournalOp::kRecordEnd: {
                    if (!in_record) return false;
                    const uint64_t k = get_field<uint64_t>(e.body, 0);
                    const uint64_t g = get_field<uint64_t>(e.body, 8);
                    if (k != cur_rec.key || g != cur_rec.record_gen || cur_rec.units.size() != expect_units ||
                        cur_rec.ref_extents.size() != expect_ext_refs ||
                        cur_rec.ref_states.size() != expect_state_refs)
                        return false;
                    cur_rec.flags = e.arg0;
                    for (int m = 0; m < 4; ++m) cur_rec.user_meta[m] = get_field<uint64_t>(e.body, 16 + (size_t) m * 8);
                    apply_record_put_locked(std::move(cur_rec), nullptr);
                    in_record = false;
                    break;
                }
                case JournalOp::kRecordDrop: {
                    if (in_record) return false;
                    const uint64_t key = get_field<uint64_t>(e.body, 0);
                    std::vector<uint32_t> ignored;
                    drop_record_internal_locked(key, nullptr, nullptr, ignored);
                    break;
                }
                case JournalOp::kUnitFreed: {
                    if (in_record || e.arg0 > 14) return false;
                    for (uint32_t j = 0; j < e.arg0; ++j) {
                        const uint32_t u = get_field<uint32_t>(e.body, (size_t) j * 4);
                        if (u >= n_units) continue;
                        if (unit_owner[u] == kOwnerExtent) {
                            extents.erase(unit_owner_key[u]);
                            mark_unit_free_locked(u);
                        } else if (unit_owner[u] == kOwnerRecord) {
                            // If still owned by a record (normally already dropped by kRecordDrop), leave idempotent.
                            if (records.count(unit_owner_key[u]) == 0) mark_unit_free_locked(u);
                        }
                    }
                    break;
                }
                case JournalOp::kSnapshot: {
                    if (in_record) return false;
                    const uint32_t slot = e.arg0;
                    const uint64_t sgen = get_field<uint64_t>(e.body, 0);
                    const uint64_t cseq = get_field<uint64_t>(e.body, 8);
                    if (slot <= 1 && sgen > active_snapshot_gen) {
                        active_snapshot_slot = slot;
                        active_snapshot_gen = sgen;
                        active_snapshot_seq = cseq;
                    }
                    break;
                }
                default:
                    return false;
            }
        }
        return !in_record;
    }

    void replay_journal_on_open() {
        AlignedBuf page_buf(kPage);
        if (!page_buf) return;

        uint64_t expect_seq = active_snapshot_seq + 1;
        uint64_t last_valid = active_snapshot_seq;
        std::vector<JournalPageDisk> pending_txn;

        for (uint64_t step = 0; step < n_journal_pages; ++step) {
            const uint64_t slot = (expect_seq - 1) % n_journal_pages;
            std::string dummy_err;
            if (!sync_read_page(journal_off + slot * kPage, page_buf.data(), kPage, false, dummy_err)) break;

            JournalPageDisk pg{};
            std::memcpy(&pg, page_buf.data(), kPage);
            if (std::memcmp(pg.magic, kJournalMagic, sizeof(kJournalMagic)) != 0 || pg.version != kKvSsdArenaVersion ||
                pg.seq != expect_seq || pg.arena_created_unix != created_unix || pg.n_entries > kJournalMaxEntries ||
                pg.txn_pages == 0 || pg.page_in_txn >= pg.txn_pages || page_crc64(&pg) != pg.crc64) {
                break;
            }
            if (pg.page_in_txn != pending_txn.size()) break;
            if (!pending_txn.empty() &&
                (pg.txn_id != pending_txn[0].txn_id || pg.txn_pages != pending_txn[0].txn_pages)) {
                break;
            }
            pending_txn.push_back(pg);
            if (pending_txn.size() == pg.txn_pages) {
                if (!apply_journal_txn_on_replay(pending_txn)) break;
                if (pg.txn_id >= next_txn_id) next_txn_id = pg.txn_id + 1;
                if (pg.seq > last_sb_journal_seq) {
                    // Crash recovery of TBW counters for transactions committed after the last superblock write.
                    const uint64_t jrn_b = (uint64_t) pending_txn.size() * kPage;
                    written_journal += jrn_b;
                    written_extent += pg.batch_written_extent;
                    written_record += pg.batch_written_record;
                    add_day_bytes_locked(jrn_b + pg.batch_written_extent + pg.batch_written_record, pg.timestamp_unix);
                    sb_dirty = true;
                }
                last_valid = expect_seq;
                pending_txn.clear();
            }
            ++expect_seq;
        }
        journal_seq = last_valid;
        rebuild_ownership_and_refcounts_locked();
    }

    // ---- Eviction & unit allocation (runs exclusively on writer thread)

    bool has_pinned_unit_locked(const std::vector<uint32_t>& units) const {
        for (uint32_t u : units) {
            if (u < n_units && unit_pin[u] > 0) return true;
        }
        return false;
    }

    /// Ensures at least `needed` free unpinned units are available by evicting LRU conversations (and if none remain,
    /// unreferenced states/extents). Commits evictions as their own durable journal transaction BEFORE returning so
    /// reusing the freed units cannot corrupt live on-disk records on a power loss.
    bool ensure_free_units(uint32_t needed,
                           const std::unordered_set<uint64_t>& keep_extents,
                           const std::unordered_set<uint64_t>& keep_states,
                           const std::unordered_set<uint64_t>& protect_records,
                           int64_t now_s,
                           uint64_t& evict_journal_bytes,
                           std::string& err) {
        evict_journal_bytes = 0;
        if (needed == 0) return true;

        std::vector<JournalEntryDisk> evict_entries;
        std::vector<uint32_t> all_freed;
        uint64_t newly_evicted_records = 0;

        {
            std::lock_guard<std::mutex> lk(index_mu);
            while (free_units < needed) {
                // 1. Oldest LRU Conversation record (not protected, no pinned unit).
                uint64_t victim_rec = 0;
                uint64_t best_lru = std::numeric_limits<uint64_t>::max();
                bool found_rec = false;
                for (const auto& [k, r] : records) {
                    if (r.kind != KvSsdRecordKind::Conversation || r.refcount > 0) continue;
                    if (protect_records.count(k) != 0 || !r.hold.expired()) continue;
                    if (has_pinned_unit_locked(r.units)) continue;
                    if (!found_rec || r.lru_clock < best_lru) {
                        found_rec = true;
                        best_lru = r.lru_clock;
                        victim_rec = k;
                    }
                }
                if (found_rec) {
                    std::vector<uint32_t> freed;
                    drop_record_internal_locked(victim_rec, &keep_extents, &keep_states, freed);
                    append_record_drop_entry(evict_entries, KvSsdRecordKind::Conversation, victim_rec);
                    all_freed.insert(all_freed.end(), freed.begin(), freed.end());
                    ++newly_evicted_records;
                    continue;
                }
                // 2. Fallback: oldest unreferenced standalone State record.
                for (const auto& [k, r] : records) {
                    if (r.kind != KvSsdRecordKind::State || r.refcount > 0) continue;
                    if (protect_records.count(k) != 0 || keep_states.count(k) != 0) continue;
                    if (has_pinned_unit_locked(r.units)) continue;
                    if (!found_rec || r.lru_clock < best_lru) {
                        found_rec = true;
                        best_lru = r.lru_clock;
                        victim_rec = k;
                    }
                }
                if (found_rec) {
                    std::vector<uint32_t> freed;
                    drop_record_internal_locked(victim_rec, &keep_extents, &keep_states, freed);
                    append_record_drop_entry(evict_entries, KvSsdRecordKind::State, victim_rec);
                    all_freed.insert(all_freed.end(), freed.begin(), freed.end());
                    ++newly_evicted_records;
                    continue;
                }
                // 3. Fallback: oldest unreferenced standalone Extent.
                uint64_t victim_ext = 0;
                bool found_ext = false;
                for (const auto& [k, e] : extents) {
                    if (e.refcount > 0 || keep_extents.count(k) != 0) continue;
                    if (e.unit < n_units && unit_pin[e.unit] > 0) continue;
                    if (!found_ext || e.lru_clock < best_lru) {
                        found_ext = true;
                        best_lru = e.lru_clock;
                        victim_ext = k;
                    }
                }
                if (found_ext) {
                    const uint32_t u = extents[victim_ext].unit;
                    extents.erase(victim_ext);
                    mark_unit_free_locked(u);
                    all_freed.push_back(u);
                    continue;
                }
                break;
            }
            if (free_units < needed) {
                // Evicted nothing yet on disk, but if we partially modified RAM we must still flush or keep consistent.
                // Note: if evict_entries/all_freed are non-empty, we flush them before reporting NoSpace so RAM == disk.
            }
        }

        if (!evict_entries.empty() || !all_freed.empty()) {
            append_unit_freed_entries(evict_entries, all_freed);
            const size_t need_pages = journal_pages_needed(evict_entries.size());
            if (!maybe_snapshot_before_txn(need_pages, err)) return false;
            if (!write_journal_txn(evict_entries, 0, 0, now_s, evict_journal_bytes, err)) return false;
            {
                std::lock_guard<std::mutex> lk(index_mu);
                evicted_records += newly_evicted_records;
            }
            if (!maybe_snapshot_after_txn(err)) return false;
        }

        std::lock_guard<std::mutex> lk(index_mu);
        if (free_units < needed) {
            err = "kv_ssd: arena has only " + std::to_string(free_units) + " free unit(s), need " +
                  std::to_string(needed);
            return false;
        }
        return true;
    }

    bool allocate_unpinned_units(uint32_t count, std::vector<uint32_t>& out) {
        out.clear();
        if (count == 0) return true;
        out.reserve(count);
        std::lock_guard<std::mutex> lk(index_mu);
        for (uint32_t step = 0; step < n_units && out.size() < count; ++step) {
            const uint32_t u = (alloc_cursor + step) % n_units;
            if (unit_owner[u] == kOwnerFree && unit_pin[u] == 0) out.push_back(u);
        }
        // A reader may still pin a unit released by a replaced record. Skip
        // this optional park instead of blocking the writer behind the reader.
        if (out.size() != count) return false;
        alloc_cursor = (out.back() + 1) % n_units;
        return true;
    }

    // ---- Execute a batch job on the dedicated writer thread

    void check_sync_detector_locked() {
        if (sync_warned || !file.uses_kernel_aio()) return;
        const auto wt = file.write_timing();
        if (wt.samples >= 8 && wt.complete_median_us > 0.0 && wt.submit_median_us > 0.5 * wt.complete_median_us) {
            sync_warned = true;
            basalt::log::warn("basalt serve",
                              "kv_ssd: synchronous kernel AIO writes detected on %s (submit p50 %.1f us vs complete p50 %.1f us)",
                              path.c_str(), wt.submit_median_us, wt.complete_median_us);
        }
    }

    struct PreparedExtent {
        size_t input_idx = 0;
        ExtentEntry entry;
        ExtentHeaderPage header{};
        uint64_t stored_bytes = 0;
        uint64_t write_bytes = 0;   // kPage + stored_bytes
        bool zero_copy = false;
        std::vector<IoVec> zc_iov;  // payload iovecs when zero_copy == true
        AlignedBuf staged;          // header + payload when !zero_copy, or header-only (4 KiB) when zero_copy
    };

    struct PreparedRecord {
        size_t input_idx = 0;
        RecordEntry entry;
        uint32_t chunk_count = 0;
        uint64_t total_write_bytes = 0;
        std::vector<uint32_t> chunk_payload_lens;
        std::vector<uint64_t> chunk_hashes;
    };

    void run_batch_job(WriterJob& job) {
        const KvSsdBatch& batch = *job.batch;
        KvSsdBatchResult& res = job.batch_result;
        res.extent_statuses.assign(batch.extents.size(), KvSsdPutStatus::Written);
        res.record_statuses.assign(batch.records.size(), KvSsdPutStatus::Written);

        const uint64_t max_payload = unit_bytes - kPage;
        const int64_t now_s = now_unix();

        std::vector<PreparedExtent> prep_ext;
        std::unordered_map<uint64_t, uint64_t> batch_ext_hashes; // key -> content_hash for in-batch dedupe
        std::unordered_set<uint64_t> keep_extents;
        std::unordered_set<uint64_t> keep_states;
        std::unordered_set<uint64_t> protect_records;

        uint64_t skip_clean = 0, skip_dedupe = 0, skip_mismatch = 0;

        // 1. Validate extents, compute hashes & check write-once dedupe.
        for (size_t i = 0; i < batch.extents.size(); ++i) {
            const KvSsdExtentPut& req = batch.extents[i];
            if (req.cells_from < 0 || (uint64_t) req.cells_from > std::numeric_limits<uint32_t>::max()) {
                res.status = KvSsdPutStatus::InvalidArgs;
                res.error = "kv_ssd: extent cells_from out of range";
                return;
            }
            if (req.segments.size() > kKvSsdMaxExtentSegments) {
                res.status = KvSsdPutStatus::InvalidArgs;
                res.error = "kv_ssd: extent exceeds max segment count";
                return;
            }
            if (req.segments.empty() && req.bytes > 0 && req.data == nullptr) {
                res.status = KvSsdPutStatus::InvalidArgs;
                res.error = "kv_ssd: null extent payload pointer";
                return;
            }

            // Compute layout, per-segment hashes, and whole-payload XXH64.
            ExtentHeaderPage hdr{};
            std::memcpy(hdr.magic, kExtentMagic, sizeof(kExtentMagic));
            hdr.version = kKvSsdArenaVersion;
            hdr.flags = req.flags;
            hdr.key = req.key;
            hdr.identity = req.identity != 0 ? req.identity : identity;
            hdr.geom_hash = req.geom_hash;
            hdr.cells_from = req.cells_from;
            hdr.n_cells = req.n_cells != 0 ? req.n_cells : extent_cells;
            hdr.lineage = req.lineage;
            for (int m = 0; m < 4; ++m) hdr.user_meta[m] = req.user_meta[m];

            Xxh64Stream whole_hash(0);
            uint64_t payload_off = 0;
            bool can_zero_copy = true;
            std::vector<IoVec> zc_iov;

            if (!req.segments.empty()) {
                hdr.n_segments = (uint32_t) req.segments.size();
                for (size_t s = 0; s < req.segments.size(); ++s) {
                    const KvSsdExtentSegment& seg = req.segments[s];
                    if (seg.bytes > 0 && seg.data == nullptr) {
                        res.status = KvSsdPutStatus::InvalidArgs;
                        res.error = "kv_ssd: null extent segment pointer";
                        return;
                    }
                    if (payload_off > max_payload || seg.bytes > max_payload - payload_off) {
                        res.status = KvSsdPutStatus::NoSpace;
                        res.error = "kv_ssd: extent payload exceeds unit capacity";
                        return;
                    }
                    hdr.segments[s].offset = (uint32_t) payload_off;
                    hdr.segments[s].length = (uint32_t) seg.bytes;
                    hdr.segments[s].xxh64 = kv_ssd_xxh64(seg.data, seg.bytes, 0);
                    whole_hash.update(seg.data, seg.bytes);
                    payload_off += seg.bytes;

                    const uintptr_t addr = (uintptr_t) seg.data;
                    if (seg.bytes == 0 || (addr % kPage) != 0 || (seg.bytes % kPage) != 0) {
                        can_zero_copy = false;
                    } else {
                        zc_iov.push_back(IoVec{const_cast<void*>(seg.data), seg.bytes});
                    }
                    if (seg.align_next_4k) {
                        const uint64_t aligned = align_up(payload_off, kPage);
                        const uint64_t pad_len = aligned - payload_off;
                        if (pad_len > 0) {
                            if (aligned > max_payload) {
                                res.status = KvSsdPutStatus::NoSpace;
                                res.error = "kv_ssd: aligned extent payload exceeds unit capacity";
                                return;
                            }
                            whole_hash.update_zeros((size_t) pad_len);
                            payload_off = aligned;
                            can_zero_copy = false;
                        }
                    }
                }
            } else {
                if (req.bytes > max_payload) {
                    res.status = KvSsdPutStatus::NoSpace;
                    res.error = "kv_ssd: extent payload exceeds unit capacity";
                    return;
                }
                hdr.n_segments = req.bytes > 0 ? 1u : 0u;
                const uint64_t h = kv_ssd_xxh64(req.data, req.bytes, 0);
                if (req.bytes > 0) {
                    hdr.segments[0].offset = 0;
                    hdr.segments[0].length = (uint32_t) req.bytes;
                    hdr.segments[0].xxh64 = h;
                    whole_hash.update(req.data, req.bytes);
                    payload_off = req.bytes;
                    if ((((uintptr_t) req.data) % kPage) == 0 && (req.bytes % kPage) == 0) {
                        zc_iov.push_back(IoVec{const_cast<void*>(req.data), req.bytes});
                    } else {
                        can_zero_copy = false;
                    }
                } else {
                    can_zero_copy = true;
                }
            }

            if (zc_iov.size() + 1 > DirectFile::max_iovecs()) can_zero_copy = false;
            const uint64_t stored_bytes = align_up(payload_off, kPage);
            if (stored_bytes > max_payload) {
                res.status = KvSsdPutStatus::NoSpace;
                res.error = "kv_ssd: aligned extent exceeds unit capacity";
                return;
            }
            const uint64_t content_hash = whole_hash.digest();
            hdr.payload_bytes = payload_off;
            hdr.stored_bytes = stored_bytes;
            hdr.content_hash = content_hash;

            // Write-once check against existing arena index AND earlier entries in this batch.
            bool exists = false;
            uint64_t existing_hash = 0;
            {
                std::lock_guard<std::mutex> lk(index_mu);
                auto it = extents.find(req.key);
                if (it != extents.end()) {
                    exists = true;
                    existing_hash = it->second.content_hash;
                }
            }
            if (!exists) {
                auto bit = batch_ext_hashes.find(req.key);
                if (bit != batch_ext_hashes.end()) {
                    exists = true;
                    existing_hash = bit->second;
                }
            }

            if (opts.strict && (exists || req.expect_clean_violation)) {
                basalt::log::error("basalt serve",
                                   "kv_ssd: strict write-once violation on extent key=0x%016llx (exists=%d, clean_hint=%d)",
                                   (unsigned long long) req.key, exists ? 1 : 0, req.expect_clean_violation ? 1 : 0);
                std::abort();
            }

            if (exists) {
                keep_extents.insert(req.key);
                ++skip_clean;
                if (existing_hash == content_hash) {
                    ++skip_dedupe;
                    res.extent_statuses[i] = KvSsdPutStatus::Deduped;
                } else {
                    ++skip_mismatch;
                    res.extent_statuses[i] = KvSsdPutStatus::LineageMismatch;
                }
                continue;
            }

            batch_ext_hashes[req.key] = content_hash;
            PreparedExtent pe;
            pe.input_idx = i;
            pe.header = hdr;
            pe.stored_bytes = stored_bytes;
            pe.write_bytes = kPage + stored_bytes;
            pe.zero_copy = can_zero_copy;
            pe.entry.key = req.key;
            pe.entry.identity = hdr.identity;
            pe.entry.geom_hash = req.geom_hash;
            pe.entry.cells_from = req.cells_from;
            pe.entry.n_cells = hdr.n_cells;
            pe.entry.flags = req.flags;
            pe.entry.lineage = req.lineage;
            pe.entry.content_hash = content_hash;
            pe.entry.payload_bytes = (uint32_t) payload_off;

            if (can_zero_copy) {
                pe.zc_iov = std::move(zc_iov);
                pe.staged = AlignedBuf(kPage);
                if (!pe.staged) {
                    res.status = KvSsdPutStatus::IoError;
                    res.error = "kv_ssd: out of memory allocating aligned extent header";
                    return;
                }
            } else {
                pe.staged = AlignedBuf((size_t) (kPage + stored_bytes));
                if (!pe.staged) {
                    res.status = KvSsdPutStatus::IoError;
                    res.error = "kv_ssd: out of memory allocating aligned extent staging buffer";
                    return;
                }
                std::memset(pe.staged.data() + kPage, 0, (size_t) stored_bytes);
                uint8_t* dst = pe.staged.data() + kPage;
                if (!req.segments.empty()) {
                    for (size_t s = 0; s < req.segments.size(); ++s) {
                        if (req.segments[s].bytes > 0) {
                            std::memcpy(dst + hdr.segments[s].offset, req.segments[s].data, req.segments[s].bytes);
                        }
                    }
                } else if (req.bytes > 0) {
                    std::memcpy(dst, req.data, req.bytes);
                }
            }
            prep_ext.push_back(std::move(pe));
        }

        // Apply dedupe/mismatch counters even if there is nothing new to write.
        if (skip_clean > 0) {
            std::lock_guard<std::mutex> lk(index_mu);
            clean_skips += skip_clean;
            dedupe += skip_dedupe;
            lineage_mismatch += skip_mismatch;
        }

        // 2. Validate records & compute hashes.
        // Pre-collect all State keys in this batch so Conversation records can reference them regardless of order.
        std::unordered_set<uint64_t> batch_state_keys;
        for (const auto& req : batch.records) {
            if (req.kind == KvSsdRecordKind::State) batch_state_keys.insert(req.key);
        }
        std::vector<PreparedRecord> prep_rec;
        for (size_t i = 0; i < batch.records.size(); ++i) {
            const KvSsdRecordPut& req = batch.records[i];
            if (req.bytes > 0 && req.data == nullptr) {
                res.status = KvSsdPutStatus::InvalidArgs;
                res.error = "kv_ssd: null record payload pointer";
                return;
            }
            const uint64_t chunk_cap = max_payload;
            const uint64_t n_chunks_u64 = req.bytes == 0 ? 1ull : (req.bytes + chunk_cap - 1) / chunk_cap;
            if (n_chunks_u64 > n_units || n_chunks_u64 > 65535ull) {
                res.status = KvSsdPutStatus::NoSpace;
                res.error = "kv_ssd: record requires " + std::to_string(n_chunks_u64) + " units (arena has " +
                            std::to_string(n_units) + ")";
                return;
            }

            // Deduplicate ref_extents and ref_states (preserving order) and verify all targets exist or are in batch.
            std::vector<uint64_t> uniq_ext, uniq_states;
            {
                std::unordered_set<uint64_t> seen;
                for (uint64_t ek : req.ref_extents) {
                    if (seen.insert(ek).second) uniq_ext.push_back(ek);
                }
                seen.clear();
                for (uint64_t sk : req.ref_states) {
                    if (seen.insert(sk).second) uniq_states.push_back(sk);
                }
            }
            if (uniq_ext.size() > 65535 || uniq_states.size() > 65535) {
                res.status = KvSsdPutStatus::InvalidArgs;
                res.error = "kv_ssd: record reference list exceeds 65535 entries";
                return;
            }
            {
                std::lock_guard<std::mutex> lk(index_mu);
                for (uint64_t ek : uniq_ext) {
                    if (extents.count(ek) == 0 && batch_ext_hashes.count(ek) == 0) {
                        res.status = KvSsdPutStatus::InvalidArgs;
                        res.error = "kv_ssd: record references missing extent key";
                        return;
                    }
                    keep_extents.insert(ek);
                }
                for (uint64_t sk : uniq_states) {
                    if (records.count(sk) == 0 && batch_state_keys.count(sk) == 0) {
                        res.status = KvSsdPutStatus::InvalidArgs;
                        res.error = "kv_ssd: record references missing state key";
                        return;
                    }
                    keep_states.insert(sk);
                }
            }
            if (req.kind == KvSsdRecordKind::State) batch_state_keys.insert(req.key);
            protect_records.insert(req.key);

            PreparedRecord pr;
            pr.input_idx = i;
            pr.chunk_count = (uint32_t) n_chunks_u64;
            pr.entry.kind = req.kind;
            pr.entry.key = req.key;
            pr.entry.identity = req.identity != 0 ? req.identity : identity;
            pr.entry.flags = req.flags;
            pr.entry.payload_bytes = req.bytes;
            pr.entry.content_hash = kv_ssd_xxh64(req.data, req.bytes, 0);
            for (int m = 0; m < 4; ++m) pr.entry.user_meta[m] = req.user_meta[m];
            pr.entry.ref_extents = std::move(uniq_ext);
            pr.entry.ref_states = std::move(uniq_states);
            pr.chunk_payload_lens.resize(pr.chunk_count);
            pr.chunk_hashes.resize(pr.chunk_count);

            const auto* src = static_cast<const uint8_t*>(req.data);
            uint64_t off = 0;
            for (uint32_t c = 0; c < pr.chunk_count; ++c) {
                const uint32_t clen = (uint32_t) std::min<uint64_t>(chunk_cap, req.bytes - off);
                pr.chunk_payload_lens[c] = clen;
                pr.chunk_hashes[c] = kv_ssd_xxh64(clen > 0 ? src + off : nullptr, clen, 0);
                pr.total_write_bytes += kPage + align_up(clen, kPage);
                off += clen;
            }
            prep_rec.push_back(std::move(pr));
        }

        // Order State records before Conversation records so replay and commit see referenced states first.
        std::stable_sort(prep_rec.begin(), prep_rec.end(), [](const PreparedRecord& a, const PreparedRecord& b) {
            const int ka = (a.entry.kind == KvSsdRecordKind::State) ? 0 : 1;
            const int kb = (b.entry.kind == KvSsdRecordKind::State) ? 0 : 1;
            return ka < kb;
        });

        // Fast path: nothing new to write (all extents were write-once deduped / skipped and no records).
        if (prep_ext.empty() && prep_rec.empty()) {
            res.status = batch.extents.empty() ? KvSsdPutStatus::Written : res.extent_statuses.back();
            return;
        }

        // 3. Calculate total needed units and exact byte cost for daily TBW budget check.
        uint64_t needed_units_u64 = prep_ext.size();
        uint64_t total_ext_bytes = 0, total_rec_bytes = 0;
        size_t est_journal_entries = prep_ext.size();
        for (const auto& pe : prep_ext) total_ext_bytes += pe.write_bytes;
        for (const auto& pr : prep_rec) {
            needed_units_u64 += pr.chunk_count;
            total_rec_bytes += pr.total_write_bytes;
            est_journal_entries += 2 + (pr.chunk_count + 13) / 14 + (pr.entry.ref_extents.size() + 6) / 7 +
                                   (pr.entry.ref_states.size() + 6) / 7;
        }
        if (needed_units_u64 > n_units) {
            res.status = KvSsdPutStatus::NoSpace;
            res.error = "kv_ssd: batch needs " + std::to_string(needed_units_u64) + " units, arena has " +
                        std::to_string(n_units);
            return;
        }
        const uint32_t needed_units = (uint32_t) needed_units_u64;
        const uint64_t est_jrn_bytes = (uint64_t) journal_pages_needed(est_journal_entries) * kPage;
        const uint64_t est_batch_bytes = total_ext_bytes + total_rec_bytes + est_jrn_bytes;

        // 4. Rolling 24h TBW budget check BEFORE doing any evictions or disk writes (sec. 6.5).
        if (opts.max_bytes_per_day > 0) {
            uint64_t used_day = 0;
            {
                std::lock_guard<std::mutex> lk(index_mu);
                advance_day_window_locked(now_s);
                used_day = day_bytes_locked(now_s);
            }
            if (est_batch_bytes > opts.max_bytes_per_day || used_day > opts.max_bytes_per_day - est_batch_bytes) {
                if (cap_refusal_episodes.refused()) {
                    if (opts.max_bytes_per_day >= 1000ull * 1000 * 1000) {
                        basalt::log::warn("basalt serve",
                                          "kv_ssd: daily write budget reached (%.2f / %.2f GB); refusing new writes until window rolls",
                                          (double) used_day / 1e9, (double) opts.max_bytes_per_day / 1e9);
                    } else {
                        basalt::log::warn("basalt serve",
                                          "kv_ssd: daily write budget reached (%.2f / %.2f MiB); refusing new writes until window rolls",
                                          (double) used_day / (1024.0 * 1024.0),
                                          (double) opts.max_bytes_per_day / (1024.0 * 1024.0));
                    }
                }
                res.status = KvSsdPutStatus::BudgetExceeded;
                res.error = "kv_ssd: daily TBW budget exceeded";
                for (const auto& pe : prep_ext) res.extent_statuses[pe.input_idx] = KvSsdPutStatus::BudgetExceeded;
                for (const auto& pr : prep_rec) res.record_statuses[pr.input_idx] = KvSsdPutStatus::BudgetExceeded;
                return;
            }
            const uint64_t ended_refusals = cap_refusal_episodes.admitted();
            if (ended_refusals > 0) {
                basalt::log::info("basalt serve",
                                  "kv_ssd: daily write budget open again after %llu refusal(s)",
                                  (unsigned long long) ended_refusals);
            }
        }

        // 5. Evict LRU records if free_units < needed_units (committed durably before reusing units).
        uint64_t evict_jrn_bytes = 0;
        if (!ensure_free_units(needed_units, keep_extents, keep_states, protect_records, now_s, evict_jrn_bytes,
                               res.error)) {
            // If a record is being replaced and the tiny arena cannot hold both old and new simultaneously, drop old first.
            bool retry_ok = false;
            if (!protect_records.empty()) {
                std::unordered_set<uint64_t> no_protect;
                uint64_t extra_jrn = 0;
                retry_ok = ensure_free_units(needed_units, keep_extents, keep_states, no_protect, now_s, extra_jrn,
                                             res.error);
                evict_jrn_bytes += extra_jrn;
            }
            if (!retry_ok) {
                res.status = KvSsdPutStatus::NoSpace;
                for (const auto& pe : prep_ext) res.extent_statuses[pe.input_idx] = KvSsdPutStatus::NoSpace;
                for (const auto& pr : prep_rec) res.record_statuses[pr.input_idx] = KvSsdPutStatus::NoSpace;
                return;
            }
        }

        // 6. Allocate fresh unpinned units for all new extents and record chunks.
        std::vector<uint32_t> units;
        if (!allocate_unpinned_units(needed_units, units)) {
            res.status = KvSsdPutStatus::NoSpace;
            res.error = "kv_ssd: unable to allocate free units";
            return;
        }
        size_t u_cursor = 0;
        for (auto& pe : prep_ext) {
            pe.entry.unit = units[u_cursor++];
            pe.header.unit_index = pe.entry.unit;
            pe.header.header_crc64 = page_crc64(&pe.header);
            std::memcpy(pe.staged.data(), &pe.header, kPage);
        }
        for (auto& pr : prep_rec) {
            pr.entry.record_gen = next_record_gen++;
            pr.entry.lru_clock = ++lru_clock;
            pr.entry.units.assign(units.begin() + (ptrdiff_t) u_cursor,
                                  units.begin() + (ptrdiff_t) (u_cursor + pr.chunk_count));
            u_cursor += pr.chunk_count;
        }

        // 7. Data write phase (sec. 6.4 step 1): submit all extent + record unit writes bounded by writer_cap_bytes.
        struct DataWriteOp {
            uint64_t offset = 0;
            uint64_t bytes = 0;
            std::vector<IoVec> iovs;
            AlignedBuf owned_buf; // used for record chunks (staged header + aligned chunk payload)
        };
        std::vector<DataWriteOp> ops;
        ops.reserve(needed_units);

        for (auto& pe : prep_ext) {
            DataWriteOp op;
            op.offset = unit_offset(pe.entry.unit);
            op.bytes = pe.write_bytes;
            if (pe.zero_copy) {
                op.iovs.reserve(1 + pe.zc_iov.size());
                op.iovs.push_back(IoVec{pe.staged.data(), kPage});
                for (const auto& v : pe.zc_iov) op.iovs.push_back(v);
            } else {
                op.iovs.push_back(IoVec{pe.staged.data(), (size_t) pe.write_bytes});
            }
            ops.push_back(std::move(op));
        }

        for (auto& pr : prep_rec) {
            const KvSsdRecordPut& req = batch.records[pr.input_idx];
            const auto* src = static_cast<const uint8_t*>(req.data);
            uint64_t src_off = 0;
            for (uint32_t c = 0; c < pr.chunk_count; ++c) {
                const uint32_t clen = pr.chunk_payload_lens[c];
                const uint64_t aligned_clen = align_up(clen, kPage);
                const uint64_t wbytes = kPage + aligned_clen;

                RecordChunkHeaderPage hdr{};
                std::memcpy(hdr.magic, kRecordMagic, sizeof(kRecordMagic));
                hdr.version = kKvSsdArenaVersion;
                hdr.kind = (uint32_t) pr.entry.kind;
                hdr.key = pr.entry.key;
                hdr.identity = pr.entry.identity;
                hdr.record_gen = pr.entry.record_gen;
                hdr.total_payload_bytes = pr.entry.payload_bytes;
                hdr.total_content_hash = pr.entry.content_hash;
                hdr.chunk_index = c;
                hdr.chunk_count = pr.chunk_count;
                hdr.unit_index = pr.entry.units[c];
                hdr.chunk_payload_bytes = clen;
                hdr.chunk_hash = pr.chunk_hashes[c];
                for (int m = 0; m < 4; ++m) hdr.user_meta[m] = pr.entry.user_meta[m];
                hdr.flags = pr.entry.flags;
                hdr.header_crc64 = page_crc64(&hdr);

                DataWriteOp op;
                op.offset = unit_offset(pr.entry.units[c]);
                op.bytes = wbytes;
                const bool zc_chunk =
                    (clen == 0) || ((((uintptr_t) (src + src_off)) % kPage) == 0 && (clen % kPage) == 0);
                if (zc_chunk) {
                    op.owned_buf = AlignedBuf(kPage);
                    if (!op.owned_buf) {
                        res.status = KvSsdPutStatus::IoError;
                        res.error = "kv_ssd: failed to allocate record chunk header";
                        return;
                    }
                    std::memcpy(op.owned_buf.data(), &hdr, kPage);
                    op.iovs.push_back(IoVec{op.owned_buf.data(), kPage});
                    if (clen > 0) op.iovs.push_back(IoVec{const_cast<uint8_t*>(src + src_off), clen});
                } else {
                    op.owned_buf = AlignedBuf((size_t) wbytes);
                    if (!op.owned_buf) {
                        res.status = KvSsdPutStatus::IoError;
                        res.error = "kv_ssd: failed to allocate record chunk staging buffer";
                        return;
                    }
                    std::memcpy(op.owned_buf.data(), &hdr, kPage);
                    if (clen > 0) std::memcpy(op.owned_buf.data() + kPage, src + src_off, clen);
                    if (aligned_clen > clen) std::memset(op.owned_buf.data() + kPage + clen, 0, (size_t) (aligned_clen - clen));
                    op.iovs.push_back(IoVec{op.owned_buf.data(), (size_t) wbytes});
                }
                ops.push_back(std::move(op));
                src_off += clen;
            }
        }

        // Effective in-flight cap: min(configured cap, B_nvme_w * 20 ms), at least 1 unit so progress is guaranteed.
        uint64_t eff_cap = opts.writer_cap_bytes > 0 ? opts.writer_cap_bytes : kKvSsdDefaultWriterCapBytes;
        if (nvme_write_gbps > 0.0) {
            const uint64_t bw_cap = (uint64_t) (nvme_write_gbps * 1e9 * 0.02);
            eff_cap = std::min(eff_cap, std::max<uint64_t>(unit_bytes, bw_cap));
        }
        eff_cap = std::max(eff_cap, unit_bytes);

        const double t_data0 = basalt::platform::now_us();
        IoWaitBatch wb;
        wb.results.resize(ops.size());
        uint64_t inflight_bytes = 0;
        std::vector<uint8_t> accounted(ops.size(), 0);

        auto reap_accounted = [&]() {
            std::lock_guard<std::mutex> lk(io_mu);
            for (size_t k = 0; k < ops.size(); ++k) {
                if (accounted[k] == 1 && wb.results[k].tag != 0) {
                    accounted[k] = 2;
                    inflight_bytes -= ops[k].bytes;
                }
            }
        };

        for (size_t k = 0; k < ops.size(); ++k) {
            bucket.acquire(ops[k].bytes);
            reap_accounted();
            while (inflight_bytes > 0 && inflight_bytes + ops[k].bytes > eff_cap) {
                const size_t cur_rem = [&] {
                    std::lock_guard<std::mutex> lk(io_mu);
                    return wb.remaining;
                }();
                if (cur_rem > 0) wait_io_batch(wb, cur_rem - 1);
                reap_accounted();
                if (cur_rem == 0) break;
            }
            if (!submit_one_io(wb, k, true, ops[k].iovs.data(), ops[k].iovs.size(), ops[k].offset, res.error)) {
                wait_io_batch(wb, 0);
                res.status = KvSsdPutStatus::IoError;
                return;
            }
            accounted[k] = 1;
            inflight_bytes += ops[k].bytes;
        }
        wait_io_batch(wb, 0);

        for (size_t k = 0; k < ops.size(); ++k) {
            if (!wb.results[k].ok || wb.results[k].bytes != ops[k].bytes) {
                res.status = KvSsdPutStatus::IoError;
                res.error = "kv_ssd: data unit write failed (err " + std::to_string(wb.results[k].error) + ")";
                return;
            }
        }

        // 8. One fdatasync for all data units (sec. 6.4 step 2).
        if (!file.sync(res.error)) {
            res.status = KvSsdPutStatus::IoError;
            return;
        }

        const double dt_us = basalt::platform::now_us() - t_data0;
        if (dt_us > 1.0 && (total_ext_bytes + total_rec_bytes) >= (1ull << 20)) {
            const double gbps = (double) (total_ext_bytes + total_rec_bytes) / (dt_us * 1e3);
            nvme_write_gbps = nvme_write_gbps <= 0.0 ? gbps : (0.7 * nvme_write_gbps + 0.3 * gbps);
        }

        // 9. Build journal transaction entries (sec. 6.4 step 3): EXTENT_SEALED + RECORD_PUT + freed old units.
        std::vector<JournalEntryDisk> jrn_entries;
        for (const auto& pe : prep_ext) append_extent_sealed_entry(jrn_entries, pe.entry);
        for (const auto& pr : prep_rec) append_record_put_entries(jrn_entries, pr.entry);

        // Identify old units that atomic replacement will free (to log UNIT_FREED alongside RECORD_PUT).
        std::vector<uint32_t> replaced_freed_units;
        {
            std::lock_guard<std::mutex> lk(index_mu);
            for (const auto& pr : prep_rec) {
                auto it = records.find(pr.entry.key);
                if (it != records.end()) {
                    replaced_freed_units.insert(replaced_freed_units.end(), it->second.units.begin(),
                                                it->second.units.end());
                }
            }
        }
        if (!replaced_freed_units.empty()) append_unit_freed_entries(jrn_entries, replaced_freed_units);

        const size_t txn_pages = journal_pages_needed(jrn_entries.size());
        if (!maybe_snapshot_before_txn(txn_pages, res.error)) {
            res.status = KvSsdPutStatus::IoError;
            return;
        }

        // 10. Write journal pages + fdatasync (sec. 6.4 steps 3 & 4).
        uint64_t commit_jrn_bytes = 0;
        if (!write_journal_txn(jrn_entries, total_ext_bytes, total_rec_bytes, now_s, commit_jrn_bytes, res.error)) {
            res.status = KvSsdPutStatus::IoError;
            return;
        }

        // 11. Commit in-memory index & TBW counters atomically.
        {
            std::lock_guard<std::mutex> lk(index_mu);
            for (auto& pe : prep_ext) {
                pe.entry.lru_clock = ++lru_clock;
                extents[pe.entry.key] = pe.entry;
                mark_unit_owned_locked(pe.entry.unit, kOwnerExtent, pe.entry.key);
            }
            for (auto& pr : prep_rec) {
                apply_record_put_locked(std::move(pr.entry), nullptr);
            }
            written_extent += total_ext_bytes;
            written_record += total_rec_bytes;
            add_day_bytes_locked(total_ext_bytes + total_rec_bytes, now_s);
            sb_dirty = true;
            check_sync_detector_locked();
        }

        // 12. Snapshot if journal ring occupancy >= 75%.
        if (!maybe_snapshot_after_txn(res.error)) {
            res.status = KvSsdPutStatus::IoError;
            return;
        }

        res.bytes_written_extent = total_ext_bytes;
        res.bytes_written_record = total_rec_bytes;
        res.bytes_written_journal = evict_jrn_bytes + commit_jrn_bytes;
        res.status = KvSsdPutStatus::Written;
    }

    void run_drop_record_job(WriterJob& job) {
        std::vector<JournalEntryDisk> entries;
        std::vector<uint32_t> freed;
        KvSsdRecordKind kind = KvSsdRecordKind::Conversation;
        bool existed = false;
        {
            std::lock_guard<std::mutex> lk(index_mu);
            auto it = records.find(job.key);
            if (it == records.end()) {
                job.ok = false;
                job.error = "kv_ssd: record not found";
                return;
            }
            if (job.kind == JobKind::kDropCorruptRecord && it->second.record_gen != job.expect_gen) {
                job.ok = true;
                return;
            }
            existed = true;
            kind = it->second.kind;
            // If dropping a corrupt State record, also drop any Conversation records referencing it (fail-closed).
            std::vector<uint64_t> dependents;
            if (kind == KvSsdRecordKind::State) {
                for (const auto& [ck, cr] : records) {
                    if (std::find(cr.ref_states.begin(), cr.ref_states.end(), job.key) != cr.ref_states.end()) {
                        dependents.push_back(ck);
                    }
                }
            }
            for (uint64_t dk : dependents) {
                append_record_drop_entry(entries, KvSsdRecordKind::Conversation, dk);
                drop_record_internal_locked(dk, nullptr, nullptr, freed);
            }
            if (records.count(job.key) != 0) {
                append_record_drop_entry(entries, kind, job.key);
                drop_record_internal_locked(job.key, nullptr, nullptr, freed);
            }
            if (job.kind == JobKind::kDropCorruptRecord) ++corrupt_drops;
        }
        if (!existed) return;
        append_unit_freed_entries(entries, freed);
        const int64_t now_s = now_unix();
        const size_t pages = journal_pages_needed(entries.size());
        if (!maybe_snapshot_before_txn(pages, job.error)) { job.ok = false; return; }
        uint64_t jw = 0;
        if (!write_journal_txn(entries, 0, 0, now_s, jw, job.error)) { job.ok = false; return; }
        if (!maybe_snapshot_after_txn(job.error)) { job.ok = false; return; }
        job.ok = true;
    }

    void run_drop_corrupt_extent_job(WriterJob& job) {
        std::vector<JournalEntryDisk> entries;
        std::vector<uint32_t> freed;
        bool found = false;
        {
            std::lock_guard<std::mutex> lk(index_mu);
            auto it = extents.find(job.key);
            if (it == extents.end() || it->second.unit != job.expect_unit) {
                job.ok = true;
                return;
            }
            found = true;
            // Drop every record referencing this corrupt extent (fail-closed, sec. 6.4).
            std::vector<uint64_t> dependents;
            for (const auto& [rk, r] : records) {
                if (std::find(r.ref_extents.begin(), r.ref_extents.end(), job.key) != r.ref_extents.end()) {
                    dependents.push_back(rk);
                }
            }
            for (uint64_t dk : dependents) {
                const KvSsdRecordKind k = records[dk].kind;
                append_record_drop_entry(entries, k, dk);
                drop_record_internal_locked(dk, nullptr, nullptr, freed);
            }
            auto it2 = extents.find(job.key);
            if (it2 != extents.end()) {
                const uint32_t u = it2->second.unit;
                extents.erase(it2);
                mark_unit_free_locked(u);
                freed.push_back(u);
            }
            ++corrupt_drops;
        }
        if (!found) return;
        append_unit_freed_entries(entries, freed);
        const int64_t now_s = now_unix();
        const size_t pages = journal_pages_needed(entries.size());
        if (!maybe_snapshot_before_txn(pages, job.error)) { job.ok = false; return; }
        uint64_t jw = 0;
        if (!write_journal_txn(entries, 0, 0, now_s, jw, job.error)) { job.ok = false; return; }
        if (!maybe_snapshot_after_txn(job.error)) { job.ok = false; return; }
        job.ok = true;
    }

    void writer_loop() {
        for (;;) {
            WriterJob* job = nullptr;
            {
                std::unique_lock<std::mutex> lk(writer_mu);
                writer_cv.wait(lk, [&] { return writer_stop || !writer_queue.empty(); });
                if (writer_queue.empty()) return;
                job = writer_queue.front();
                writer_queue.pop_front();
            }
            switch (job->kind) {
                case JobKind::kBatch: run_batch_job(*job); break;
                case JobKind::kDropRecord:
                case JobKind::kDropCorruptRecord: run_drop_record_job(*job); break;
                case JobKind::kDropCorruptExtent: run_drop_corrupt_extent_job(*job); break;
                case JobKind::kFlushSnapshot: job->ok = write_snapshot_and_superblock(job->error); break;
            }
            {
                std::lock_guard<std::mutex> lk(job->mu);
                job->done = true;
            }
            job->cv.notify_one();
        }
    }

    void submit_writer_job_sync(WriterJob& job) {
        {
            std::lock_guard<std::mutex> lk(writer_mu);
            writer_queue.push_back(&job);
        }
        writer_cv.notify_one();
        std::unique_lock<std::mutex> lk(job.mu);
        job.cv.wait(lk, [&] { return job.done; });
    }

    // ---- Pin RAII for concurrent reads

    struct UnitPinGuard {
        Impl* impl = nullptr;
        std::vector<uint32_t> units;
        ~UnitPinGuard() { release(); }
        void release() {
            if (!impl || units.empty()) return;
            {
                std::lock_guard<std::mutex> lk(impl->index_mu);
                for (uint32_t u : units) {
                    if (u < impl->unit_pin.size() && impl->unit_pin[u] > 0) --impl->unit_pin[u];
                }
            }
            units.clear();
        }
    };

    void drop_corrupt_extent_sync(uint64_t key, uint32_t unit) {
        WriterJob job;
        job.kind = JobKind::kDropCorruptExtent;
        job.key = key;
        job.expect_unit = unit;
        submit_writer_job_sync(job);
    }

    void drop_corrupt_record_sync(uint64_t key, uint64_t gen) {
        WriterJob job;
        job.kind = JobKind::kDropCorruptRecord;
        job.key = key;
        job.expect_gen = gen;
        submit_writer_job_sync(job);
    }

    void release_lock() {
#if !defined(_WIN32)
        if (lock_fd >= 0) {
            (void) ::flock(lock_fd, LOCK_UN);
            ::close(lock_fd);
            lock_fd = -1;
        }
#endif
    }
};

// ------------------------------------------------------------------------------------------------ KvSsdArena methods

KvSsdArena::KvSsdArena() : impl_(std::make_unique<Impl>()) {}

KvSsdArena::~KvSsdArena() { close(); }

std::string KvSsdArena::format_identity_hex(uint64_t identity) {
    char b[17];
    for (int i = 15; i >= 0; --i, identity >>= 4) b[i] = "0123456789abcdef"[identity & 15u];
    b[16] = '\0';
    return std::string(b, 16);
}

std::vector<std::string> KvSsdArena::candidate_paths(const std::string& path, const std::string& identity_hex,
                                                     int max_replicas) {
    std::vector<std::string> out;
    if (path.empty()) return out;
    const int lim = std::max(0, max_replicas);
    std::string base;
    if (ends_with_bka(path)) {
        base = path.substr(0, path.size() - 4);
    } else {
        std::string dir = path;
        while (dir.size() > 1 && (dir.back() == '/' || dir.back() == '\\')) dir.pop_back();
        const std::string id = identity_hex.empty() ? "0000000000000000" : identity_hex;
        base = dir + "/" + id;
    }
    out.push_back(base + ".bka");
    for (int k = 1; k <= lim; ++k) out.push_back(base + "-" + std::to_string(k) + ".bka");
    return out;
}

std::string KvSsdArena::resolve_path(const std::string& path, const std::string& identity_hex, int max_replicas) {
    for (const auto& cand : candidate_paths(path, identity_hex, max_replicas)) {
        if (probe_candidate_unlocked(cand)) return cand;
    }
    return {};
}

KvSsdOpenStatus KvSsdArena::open(const std::string& path, const KvSsdArenaOptions& opts, std::string& err) {
    close();
    if (path.empty()) {
        err = "kv_ssd: empty arena path";
        return KvSsdOpenStatus::InvalidArgs;
    }

    auto fail_open = [&](KvSsdOpenStatus st, bool unlink_new = false) {
        impl_->file.close();
        if (unlink_new) basalt::platform::remove_file(path);
        impl_->release_lock();
        impl_->open = false;
        return st;
    };

    // Determine whether the file already exists.
    uint64_t existing_size = 0;
    bool existed = basalt::platform::file_size(path, existing_size);

    if (!existed) {
        if (!opts.create) {
            err = "kv_ssd: arena file does not exist: " + path;
            return KvSsdOpenStatus::NotFound;
        }
        if ((!opts.auto_size && opts.arena_bytes == 0) || (opts.arena_bytes % kPage) != 0) {
            err = "kv_ssd: arena_bytes must be a positive multiple of 4096 when creating";
            return KvSsdOpenStatus::InvalidArgs;
        }
        if (opts.unit_bytes < kMinUnitBytes || (opts.unit_bytes % kPage) != 0) {
            err = "kv_ssd: unit_bytes must be >= 8192 and a multiple of 4096 when creating";
            return KvSsdOpenStatus::InvalidArgs;
        }
        if (opts.extent_cells == 0) {
            err = "kv_ssd: extent_cells must be positive when creating";
            return KvSsdOpenStatus::InvalidArgs;
        }
        const std::string pdir = parent_dir(path);
        if (!pdir.empty() && !basalt::platform::make_dirs(pdir)) {
            err = "kv_ssd: cannot create parent directory " + pdir;
            return KvSsdOpenStatus::IoError;
        }
    }

    // Acquire exclusive OS lock on Linux BEFORE opening DirectFile (on Windows, DirectFile::open_rw holds FILE_SHARE_READ).
#if !defined(_WIN32)
    const int lflags = O_RDWR | O_CLOEXEC | (!existed ? (O_CREAT | O_EXCL) : 0);
    impl_->lock_fd = ::open(path.c_str(), lflags, 0644);
    if (impl_->lock_fd < 0 && !existed && errno == EEXIST) {
        // Raced with creation: open existing instead.
        existed = true;
        impl_->lock_fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
    }
    if (impl_->lock_fd < 0) {
        const int e = errno;
        err = "kv_ssd: cannot open " + path + " (" + std::strerror(e) + ")";
        if (e == EROFS || e == EACCES || e == EPERM) return KvSsdOpenStatus::ReadOnly;
        if (e == ENOENT) return KvSsdOpenStatus::NotFound;
        return KvSsdOpenStatus::IoError;
    }
    if (::flock(impl_->lock_fd, LOCK_EX | LOCK_NB) != 0) {
        const int e = errno;
        ::close(impl_->lock_fd);
        impl_->lock_fd = -1;
        if (e == EWOULDBLOCK || e == EAGAIN) {
            err = "kv_ssd: arena is locked by another open instance: " + path;
            return KvSsdOpenStatus::Locked;
        }
        err = "kv_ssd: flock failed on " + path + " (" + std::strerror(e) + ")";
        return KvSsdOpenStatus::IoError;
    }
    if (existed) {
        struct stat st{};
        if (::fstat(impl_->lock_fd, &st) != 0) {
            err = "kv_ssd: fstat failed on " + path;
            return fail_open(KvSsdOpenStatus::IoError);
        }
        existing_size = (uint64_t) st.st_size;
    }
#endif

    impl_->path = path;
    impl_->opts = opts;
    impl_->bucket.configure(opts.io_rate_bytes_per_s, opts.io_burst_bytes);

    if (!existed) {
        // Only creation grows a fully allocated arena. Available blocks already exclude every
        // existing arena. Serialize creators through the last write, including across directories.
        const platform::DiskAllocationLock lock;
        if (!lock) {
            err = "kv_ssd: cannot coordinate disk allocation";
            return fail_open(KvSsdOpenStatus::IoError, true);
        }
        const auto dir = parent_dir(path).empty() ? std::string(".") : parent_dir(path);
        const uint64_t reserve = kInitQd * kInitChunkBytes +
            std::max({opts.unit_bytes, opts.writer_cap_bytes, opts.journal_bytes, kKvSsdDefaultJournalBytes});
        auto headroom = [&] {
            const uint64_t free = opts.space_fn ? opts.space_fn(dir) : platform::disk_free_bytes(dir);
            return free > reserve ? free - reserve : 0;
        };
        // Leave space for a replacement of the same size. No need to initialize more
        // than a full rolling write budget up front. Explicit sizes remain exact.
        const uint64_t room = headroom();
        uint64_t arena_b = opts.arena_bytes;
        if (opts.auto_size && arena_b == 0) {
            arena_b = room / 2;
            if (opts.max_bytes_per_day) arena_b = std::min(arena_b, opts.max_bytes_per_day);
            arena_b = align_down(arena_b, kPage);
        }
        if (arena_b == 0 || arena_b > room) {
            err = "kv_ssd: insufficient disk space above the allocation reserve";
            return fail_open(KvSsdOpenStatus::IoError, true);
        }
        const uint64_t unit_b = opts.unit_bytes;
        uint64_t jrn_b = opts.journal_bytes;
        if (jrn_b == 0) {
            jrn_b = std::min<uint64_t>(kKvSsdDefaultJournalBytes,
                                       std::max<uint64_t>(kMinJournalBytes, align_down(arena_b / 16, kPage)));
        }
        if (jrn_b < kMinJournalBytes || (jrn_b % kPage) != 0) {
            err = "kv_ssd: journal_bytes must be >= 16384 and a multiple of 4096";
            return fail_open(KvSsdOpenStatus::InvalidArgs, true);
        }
        const uint64_t jrn_off = 2 * kPage;
        if (jrn_off + jrn_b >= arena_b) {
            err = "kv_ssd: arena_bytes too small for superblocks + journal";
            return fail_open(KvSsdOpenStatus::InvalidArgs, true);
        }
        const uint64_t avail_after_jrn = arena_b - (jrn_off + jrn_b);
        uint64_t snap_b = opts.snapshot_bytes > 0 ? align_up(opts.snapshot_bytes, kPage) : 0;
        if (snap_b == 0) {
            const uint64_t est_units = avail_after_jrn / unit_b;
            snap_b = align_up(std::max<uint64_t>(16384ull, est_units * 1024ull + 32768ull), kPage);
            if (avail_after_jrn > unit_b + 2 * kPage && 2 * snap_b + unit_b > avail_after_jrn) {
                snap_b = align_down((avail_after_jrn - unit_b) / 2, kPage);
            }
        }
        if (snap_b < kPage || 2 * snap_b >= avail_after_jrn || (avail_after_jrn - 2 * snap_b) < unit_b) {
            err = "kv_ssd: arena_bytes too small for layout (superblocks + journal + 2 snapshots + >= 1 unit)";
            return fail_open(KvSsdOpenStatus::InvalidArgs, true);
        }
        const uint64_t snap0 = jrn_off + jrn_b;
        const uint64_t snap1 = snap0 + snap_b;
        const uint64_t d_off = snap1 + snap_b;
        const uint64_t n_u64 = (arena_b - d_off) / unit_b;
        if (n_u64 == 0 || n_u64 > std::numeric_limits<uint32_t>::max()) {
            err = "kv_ssd: invalid unit count";
            return fail_open(KvSsdOpenStatus::InvalidArgs, true);
        }

        // Open DirectFile and sequentially zero-fill [0, arena_bytes) in 8-MiB AIO writes (sec. 6.3).
        if (!impl_->file.open_rw(path, err, opts.io_qd, /*create=*/true)) {
            return fail_open(KvSsdOpenStatus::IoError, true);
        }

        const uint64_t chunk_sz = std::min<uint64_t>(kInitChunkBytes, arena_b);
        AlignedBuf zeros((size_t) chunk_sz);
        if (!zeros) {
            err = "kv_ssd: failed to allocate zero-fill buffer";
            return fail_open(KvSsdOpenStatus::IoError, true);
        }
        std::memset(zeros.data(), 0, (size_t) chunk_sz);

        const size_t n_chunks = (size_t) ((arena_b + chunk_sz - 1) / chunk_sz);
        IoWaitBatch wb;
        wb.results.resize(n_chunks);
        std::vector<uint64_t> chunk_lens(n_chunks, 0);
        uint64_t off = 0;
        for (size_t c = 0; c < n_chunks; ++c) {
            const uint64_t len = std::min<uint64_t>(chunk_sz, arena_b - off);
            chunk_lens[c] = len;
            // Bound in-flight init chunks to kInitQd.
            const size_t rem = [&] {
                std::lock_guard<std::mutex> lk(impl_->io_mu);
                return impl_->inflight.size();
            }();
            if (rem >= (size_t) kInitQd) impl_->wait_io_batch(wb, (size_t) (kInitQd - 1));
            // Recheck each group against unrelated writers, including submitted bytes
            // that may not appear in the filesystem statistics yet.
            if (c % kInitQd == 0 && headroom() < arena_b - off + rem * chunk_sz) {
                impl_->wait_io_batch(wb, 0);
                if (headroom() < arena_b - off) {
                    err = "kv_ssd: disk headroom exhausted during allocation";
                    return fail_open(KvSsdOpenStatus::IoError, true);
                }
            }
            IoVec iov{zeros.data(), (size_t) len};
            if (!impl_->submit_one_io(wb, c, true, &iov, 1, off, err)) {
                impl_->wait_io_batch(wb, 0);
                return fail_open(KvSsdOpenStatus::IoError, true);
            }
            off += len;
        }
        impl_->wait_io_batch(wb, 0);
        for (size_t c = 0; c < n_chunks; ++c) {
            if (!wb.results[c].ok || wb.results[c].bytes != chunk_lens[c]) {
                err = "kv_ssd: zero-fill failed at chunk " + std::to_string(c) + " (err " +
                      std::to_string(wb.results[c].error) + ")";
                return fail_open(KvSsdOpenStatus::IoError, true);
            }
        }
        if (!impl_->file.sync(err)) return fail_open(KvSsdOpenStatus::IoError, true);

        const int64_t now_s = impl_->now_unix();
        impl_->arena_bytes = arena_b;
        impl_->unit_bytes = unit_b;
        impl_->extent_cells = opts.extent_cells;
        impl_->n_units = (uint32_t) n_u64;
        impl_->identity = opts.identity;
        impl_->journal_off = jrn_off;
        impl_->journal_bytes = jrn_b;
        impl_->n_journal_pages = jrn_b / kPage;
        impl_->snapshot_off[0] = snap0;
        impl_->snapshot_off[1] = snap1;
        impl_->snapshot_bytes = snap_b;
        impl_->data_off = d_off;
        impl_->created_unix = now_s;
        impl_->last_open_unix = now_s;
        impl_->day_bucket_epoch_hr = now_s >= 0 ? (now_s / 3600) : ((now_s - 3599) / 3600);
        std::memset(impl_->day_buckets, 0, sizeof(impl_->day_buckets));
        impl_->written_init = arena_b;
        impl_->written_extent = 0;
        impl_->written_record = 0;
        impl_->written_journal = 0;
        impl_->lifetime_read.store(0, std::memory_order_relaxed);
        impl_->sb_gen = 0;
        impl_->journal_seq = 0;
        impl_->last_sb_journal_seq = 0;
        impl_->active_snapshot_gen = 0;
        impl_->active_snapshot_seq = 0;
        impl_->active_snapshot_slot = 0;
        impl_->next_txn_id = 1;
        impl_->next_record_gen = 1;
        impl_->lru_clock = 0;
        impl_->reset_index_locked();

        // Write initial Superblock A (gen 1) and Superblock B (gen 2), excluded from operational 24h day budget.
        if (!impl_->write_superblock(/*count_in_day=*/false, /*throttle=*/false, err) ||
            !impl_->write_superblock(/*count_in_day=*/false, /*throttle=*/false, err)) {
            return fail_open(KvSsdOpenStatus::IoError, true);
        }
#if defined(__linux__)
        const FiemapCheck fc = check_fiemap_linux(impl_->lock_fd, arena_b, path, err);
        if (fc == FiemapCheck::NotPreallocated) return fail_open(KvSsdOpenStatus::NotPreallocated, true);
        if (fc == FiemapCheck::Error) return fail_open(KvSsdOpenStatus::IoError, true);
#endif
    } else {
        // Opening existing file: validate size, FIEMAP, superblocks A/B, snapshot & journal replay.
        if (opts.arena_bytes > 0 && existing_size != opts.arena_bytes) {
            err = "kv_ssd: size mismatch for " + path + " (file is " + std::to_string(existing_size) +
                  " B, requested " + std::to_string(opts.arena_bytes) + " B)";
            return fail_open(KvSsdOpenStatus::SizeMismatch);
        }
        if (existing_size < 2 * kPage || (existing_size % kPage) != 0) {
            err = "kv_ssd: invalid existing arena size " + std::to_string(existing_size);
            return fail_open(KvSsdOpenStatus::SizeMismatch);
        }
#if defined(__linux__)
        const FiemapCheck fc = check_fiemap_linux(impl_->lock_fd, existing_size, path, err);
        if (fc == FiemapCheck::NotPreallocated) return fail_open(KvSsdOpenStatus::NotPreallocated);
        if (fc == FiemapCheck::Error) return fail_open(KvSsdOpenStatus::IoError);
#endif
        if (!impl_->file.open_rw(path, err, opts.io_qd, /*create=*/false)) {
#if defined(_WIN32)
            if (err.find("error 32") != std::string::npos || err.find("error 33") != std::string::npos)
                return fail_open(KvSsdOpenStatus::Locked);
            if (err.find("error 5") != std::string::npos || err.find("error 19") != std::string::npos)
                return fail_open(KvSsdOpenStatus::ReadOnly);
#endif
            return fail_open(KvSsdOpenStatus::IoError);
        }

        AlignedBuf sb_buf(2 * kPage);
        if (!sb_buf) {
            err = "kv_ssd: failed to allocate superblock read buffer";
            return fail_open(KvSsdOpenStatus::IoError);
        }
        if (!impl_->sync_read_page(0, sb_buf.data(), 2 * kPage, false, err)) {
            return fail_open(KvSsdOpenStatus::IoError);
        }

        SuperblockPage sb_cand[2];
        bool valid[2] = {false, false};
        bool saw_bad_version = false;
        uint64_t bad_version_gen = 0;
        for (int s = 0; s < 2; ++s) {
            std::memcpy(&sb_cand[s], sb_buf.data() + (size_t) s * kPage, kPage);
            if (std::memcmp(sb_cand[s].magic, kSuperMagic, sizeof(kSuperMagic)) != 0) continue;
            if (page_crc64(&sb_cand[s]) != sb_cand[s].crc64) {
                if (sb_cand[s].version != kKvSsdArenaVersion) saw_bad_version = true;
                continue;
            }
            if (sb_cand[s].version != kKvSsdArenaVersion) {
                saw_bad_version = true;
                bad_version_gen = std::max(bad_version_gen, sb_cand[s].generation);
                continue;
            }
            if (Impl::validate_superblock_layout(sb_cand[s], existing_size)) valid[s] = true;
        }
        int pick = -1;
        if (valid[0] && valid[1]) pick = (sb_cand[1].generation > sb_cand[0].generation) ? 1 : 0;
        else if (valid[0]) pick = 0;
        else if (valid[1]) pick = 1;

        if (pick < 0 || (bad_version_gen > 0 && bad_version_gen > sb_cand[pick].generation)) {
            if (saw_bad_version) {
                err = "kv_ssd: unsupported arena format version in " + path;
                return fail_open(KvSsdOpenStatus::UnsupportedVersion);
            }
            err = "kv_ssd: neither superblock A nor B is valid in " + path;
            return fail_open(KvSsdOpenStatus::Corrupt);
        }

        const SuperblockPage& sb = sb_cand[pick];
        if (opts.unit_bytes > 0 && sb.unit_bytes != opts.unit_bytes) {
            err = "kv_ssd: unit_bytes mismatch (file=" + std::to_string(sb.unit_bytes) + ", requested=" +
                  std::to_string(opts.unit_bytes) + ")";
            return fail_open(KvSsdOpenStatus::LayoutMismatch);
        }
        if (opts.extent_cells > 0 && sb.extent_cells != opts.extent_cells) {
            err = "kv_ssd: extent_cells mismatch (file=" + std::to_string(sb.extent_cells) + ", requested=" +
                  std::to_string(opts.extent_cells) + ")";
            return fail_open(KvSsdOpenStatus::LayoutMismatch);
        }
        if (opts.identity != 0 && sb.identity != 0 && sb.identity != opts.identity) {
            err = "kv_ssd: identity mismatch";
            return fail_open(KvSsdOpenStatus::LayoutMismatch);
        }

        impl_->arena_bytes = sb.arena_bytes;
        impl_->unit_bytes = sb.unit_bytes;
        impl_->extent_cells = sb.extent_cells;
        impl_->n_units = sb.n_units;
        impl_->identity = sb.identity != 0 ? sb.identity : opts.identity;
        impl_->journal_off = sb.journal_off;
        impl_->journal_bytes = sb.journal_bytes;
        impl_->n_journal_pages = sb.journal_bytes / kPage;
        impl_->snapshot_off[0] = sb.snapshot_off[0];
        impl_->snapshot_off[1] = sb.snapshot_off[1];
        impl_->snapshot_bytes = sb.snapshot_bytes;
        impl_->data_off = sb.data_off;
        impl_->created_unix = sb.created_unix;
        impl_->last_open_unix = impl_->now_unix();
        impl_->sb_gen = sb.generation;
        impl_->active_snapshot_gen = sb.active_snapshot_gen;
        impl_->active_snapshot_seq = sb.active_snapshot_seq;
        impl_->active_snapshot_slot = sb.active_snapshot_slot;
        impl_->last_sb_journal_seq = sb.last_journal_seq;
        impl_->written_init = sb.written_init;
        impl_->written_extent = sb.written_extent;
        impl_->written_record = sb.written_record;
        impl_->written_journal = sb.written_journal;
        impl_->lifetime_read.store(sb.lifetime_read, std::memory_order_relaxed);
        impl_->day_bucket_epoch_hr = sb.day_bucket_epoch_hr;
        std::memcpy(impl_->day_buckets, sb.day_buckets, sizeof(sb.day_buckets));
        impl_->advance_day_window_locked(impl_->last_open_unix);
        impl_->sb_dirty = false;
        impl_->next_txn_id = 1;
        impl_->next_record_gen = 1;
        impl_->lru_clock = 0;

        impl_->reset_index_locked();
        if (impl_->active_snapshot_gen > 0) {
            if (!impl_->load_snapshot_on_open(impl_->active_snapshot_slot, impl_->active_snapshot_gen,
                                              impl_->active_snapshot_seq, err)) {
                return fail_open(KvSsdOpenStatus::Corrupt);
            }
        }
        impl_->replay_journal_on_open();
    }

    // Start dedicated writer thread.
    impl_->writer_stop = false;
    impl_->open = true;
    impl_->writer_thread = std::thread([this] { impl_->writer_loop(); });

    if (opts.probe_on_open) (void) probe_read_gbps();
    return KvSsdOpenStatus::Ok;
}

void KvSsdArena::close() {
    if (!impl_->open) {
        impl_->file.close();
        impl_->release_lock();
        return;
    }
    // Drain and stop writer thread before flushing final superblock.
    {
        std::lock_guard<std::mutex> lk(impl_->writer_mu);
        impl_->writer_stop = true;
    }
    impl_->writer_cv.notify_all();
    if (impl_->writer_thread.joinable()) impl_->writer_thread.join();

    impl_->bucket.stop();

    if (impl_->sb_dirty && impl_->file.is_open()) {
        std::string ignore_err;
        (void) impl_->write_superblock(/*count_in_day=*/true, /*throttle=*/false, ignore_err);
    }

    impl_->open = false;
    impl_->file.close();
    impl_->release_lock();
}

bool KvSsdArena::is_open() const { return impl_->open; }
const std::string& KvSsdArena::path() const { return impl_->path; }

KvSsdPutStatus KvSsdArena::put_extent(const KvSsdExtentPut& ext, std::string& err) {
    if (!impl_->open) {
        err = "kv_ssd: arena not open";
        return KvSsdPutStatus::NotOpen;
    }
    KvSsdBatch batch;
    batch.extents.push_back(ext);
    KvSsdBatchResult r = commit_batch(batch);
    err = std::move(r.error);
    return !kv_ssd_put_ok(r.status) || r.extent_statuses.empty() ? r.status : r.extent_statuses[0];
}

KvSsdPutStatus KvSsdArena::put_record(const KvSsdRecordPut& rec, std::string& err) {
    if (!impl_->open) {
        err = "kv_ssd: arena not open";
        return KvSsdPutStatus::NotOpen;
    }
    KvSsdBatch batch;
    batch.records.push_back(rec);
    KvSsdBatchResult r = commit_batch(batch);
    err = std::move(r.error);
    return !kv_ssd_put_ok(r.status) || r.record_statuses.empty() ? r.status : r.record_statuses[0];
}

KvSsdBatchResult KvSsdArena::commit_batch(const KvSsdBatch& batch) {
    KvSsdBatchResult r;
    if (!impl_->open) {
        r.status = KvSsdPutStatus::NotOpen;
        r.error = "kv_ssd: arena not open";
        return r;
    }
    WriterJob job;
    job.kind = JobKind::kBatch;
    job.batch = &batch;
    impl_->submit_writer_job_sync(job);
    return std::move(job.batch_result);
}

void KvSsdArena::note_clean_skips(uint64_t count) {
    if (count == 0 || !impl_->open) return;
    std::lock_guard<std::mutex> lk(impl_->index_mu);
    impl_->clean_skips += count;
}

bool KvSsdArena::read_extent(uint64_t key, std::vector<uint8_t>& out, KvSsdExtentInfo* info, std::string& err) {
    if (!impl_->open) {
        err = "kv_ssd: arena not open";
        return false;
    }
    ExtentEntry ext{};
    Impl::UnitPinGuard pin{impl_.get(), {}};
    {
        std::lock_guard<std::mutex> lk(impl_->index_mu);
        auto it = impl_->extents.find(key);
        if (it == impl_->extents.end()) {
            err = "kv_ssd: extent not found";
            return false;
        }
        ext = it->second;
        if (ext.unit < impl_->n_units) {
            ++impl_->unit_pin[ext.unit];
            pin.units.push_back(ext.unit);
        }
    }

    const uint64_t stored_bytes = align_up(ext.payload_bytes, kPage);
    const uint64_t total_bytes = kPage + stored_bytes;
    AlignedBuf buf((size_t) total_bytes);
    if (!buf) {
        err = "kv_ssd: failed to allocate aligned extent read buffer";
        return false;
    }

    const bool io_ok = impl_->sync_read_page(impl_->unit_offset(ext.unit), buf.data(), total_bytes, true, err);
    if (io_ok) {
        impl_->lifetime_read.fetch_add(total_bytes, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(impl_->index_mu);
        impl_->sb_dirty = true;
    }
    pin.release();

    bool corrupt = !io_ok;
    ExtentHeaderPage hdr{};
    if (!corrupt) {
        std::memcpy(&hdr, buf.data(), kPage);
        if (std::memcmp(hdr.magic, kExtentMagic, sizeof(kExtentMagic)) != 0 || hdr.version != kKvSsdArenaVersion ||
            page_crc64(&hdr) != hdr.header_crc64 || hdr.key != ext.key || hdr.unit_index != ext.unit ||
            hdr.payload_bytes != ext.payload_bytes || hdr.stored_bytes != stored_bytes ||
            hdr.content_hash != ext.content_hash) {
            err = "kv_ssd: corrupt extent header";
            corrupt = true;
        } else {
            const uint64_t actual_hash = kv_ssd_xxh64(buf.data() + kPage, ext.payload_bytes, 0);
            if (actual_hash != hdr.content_hash) {
                err = "kv_ssd: extent payload hash mismatch";
                corrupt = true;
            }
        }
    }

    if (corrupt) {
        basalt::log::warn("basalt serve", "kv_ssd: dropping corrupt extent key=0x%016llx unit=%u (%s)",
                          (unsigned long long) ext.key, ext.unit, err.c_str());
        impl_->drop_corrupt_extent_sync(ext.key, ext.unit);
        return false;
    }

    out.assign(buf.data() + kPage, buf.data() + kPage + ext.payload_bytes);
    if (info) {
        info->key = ext.key;
        info->identity = ext.identity;
        info->geom_hash = ext.geom_hash;
        info->cells_from = ext.cells_from;
        info->n_cells = ext.n_cells;
        info->flags = ext.flags;
        info->lineage = ext.lineage;
        info->content_hash = ext.content_hash;
        info->payload_bytes = ext.payload_bytes;
        info->unit = ext.unit;
        info->refcount = ext.refcount;
        for (int m = 0; m < 4; ++m) info->user_meta[m] = hdr.user_meta[m];
    }
    return true;
}

bool KvSsdArena::read_extent_into(uint64_t key, const IoVec* payload_iov, size_t n_iov, KvSsdExtentInfo* info,
                                  std::string& err) {
    if (!impl_->open) {
        err = "kv_ssd: arena not open";
        return false;
    }
    ExtentEntry ext{};
    Impl::UnitPinGuard pin{impl_.get(), {}};
    {
        std::lock_guard<std::mutex> lk(impl_->index_mu);
        auto it = impl_->extents.find(key);
        if (it == impl_->extents.end()) {
            err = "kv_ssd: extent not found";
            return false;
        }
        ext = it->second;
        if (ext.unit < impl_->n_units) {
            ++impl_->unit_pin[ext.unit];
            pin.units.push_back(ext.unit);
        }
    }

    const uint64_t stored_bytes = align_up(ext.payload_bytes, kPage);
    if (stored_bytes > 0 && (payload_iov == nullptr || n_iov == 0)) {
        err = "kv_ssd: empty destination iovec list";
        return false;
    }

    AlignedBuf hdr_buf(kPage);
    if (!hdr_buf) {
        err = "kv_ssd: failed to allocate aligned header buffer";
        return false;
    }

    std::vector<IoVec> combined;
    combined.reserve(1 + n_iov);
    combined.push_back(IoVec{hdr_buf.data(), kPage});
    uint64_t rem = stored_bytes;
    for (size_t i = 0; i < n_iov && rem > 0; ++i) {
        if (payload_iov[i].base == nullptr || ((uintptr_t) payload_iov[i].base % kPage) != 0 ||
            payload_iov[i].len == 0 || (payload_iov[i].len % kPage) != 0) {
            err = "kv_ssd: unaligned destination iovec";
            return false;
        }
        const size_t take = (size_t) std::min<uint64_t>(rem, payload_iov[i].len);
        combined.push_back(IoVec{payload_iov[i].base, take});
        rem -= take;
    }
    if (rem > 0) {
        err = "kv_ssd: destination iovecs smaller than stored extent bytes";
        return false;
    }
    if (combined.size() > DirectFile::max_iovecs()) {
        err = "kv_ssd: too many iovecs for single readv";
        return false;
    }

    const uint64_t total_bytes = kPage + stored_bytes;
    impl_->bucket.acquire(total_bytes);
    IoWaitBatch wb;
    wb.results.resize(1);
    bool io_ok = impl_->submit_one_io(wb, 0, false, combined.data(), combined.size(), impl_->unit_offset(ext.unit), err);
    if (io_ok) {
        impl_->wait_io_batch(wb, 0);
        io_ok = wb.results[0].ok && wb.results[0].bytes == total_bytes;
        if (!io_ok) err = "kv_ssd: read_extent_into failed";
    }
    if (io_ok) {
        impl_->lifetime_read.fetch_add(total_bytes, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(impl_->index_mu);
        impl_->sb_dirty = true;
    }
    pin.release();

    bool corrupt = !io_ok;
    ExtentHeaderPage hdr{};
    if (!corrupt) {
        std::memcpy(&hdr, hdr_buf.data(), kPage);
        if (std::memcmp(hdr.magic, kExtentMagic, sizeof(kExtentMagic)) != 0 || hdr.version != kKvSsdArenaVersion ||
            page_crc64(&hdr) != hdr.header_crc64 || hdr.key != ext.key || hdr.unit_index != ext.unit ||
            hdr.payload_bytes != ext.payload_bytes || hdr.stored_bytes != stored_bytes ||
            hdr.content_hash != ext.content_hash) {
            err = "kv_ssd: corrupt extent header";
            corrupt = true;
        } else {
            Xxh64Stream h(0);
            uint64_t left = ext.payload_bytes;
            for (size_t i = 1; i < combined.size() && left > 0; ++i) {
                const size_t n = (size_t) std::min<uint64_t>(left, combined[i].len);
                h.update(combined[i].base, n);
                left -= n;
            }
            if (h.digest() != hdr.content_hash) {
                err = "kv_ssd: extent payload hash mismatch";
                corrupt = true;
            }
        }
    }

    if (corrupt) {
        basalt::log::warn("basalt serve", "kv_ssd: dropping corrupt extent key=0x%016llx unit=%u (%s)",
                          (unsigned long long) ext.key, ext.unit, err.c_str());
        impl_->drop_corrupt_extent_sync(ext.key, ext.unit);
        return false;
    }

    if (info) {
        info->key = ext.key;
        info->identity = ext.identity;
        info->geom_hash = ext.geom_hash;
        info->cells_from = ext.cells_from;
        info->n_cells = ext.n_cells;
        info->flags = ext.flags;
        info->lineage = ext.lineage;
        info->content_hash = ext.content_hash;
        info->payload_bytes = ext.payload_bytes;
        info->unit = ext.unit;
        info->refcount = ext.refcount;
        for (int m = 0; m < 4; ++m) info->user_meta[m] = hdr.user_meta[m];
    }
    return true;
}

bool KvSsdArena::read_extent_segment(uint64_t key, uint32_t segment_index, const IoVec* dst_iov, size_t n_iov,
                                     std::string& err) {
    if (!impl_->open) {
        err = "kv_ssd: arena not open";
        return false;
    }
    ExtentEntry ext{};
    Impl::UnitPinGuard pin{impl_.get(), {}};
    {
        std::lock_guard<std::mutex> lk(impl_->index_mu);
        auto it = impl_->extents.find(key);
        if (it == impl_->extents.end()) {
            err = "kv_ssd: extent not found";
            return false;
        }
        ext = it->second;
        if (ext.unit < impl_->n_units) {
            ++impl_->unit_pin[ext.unit];
            pin.units.push_back(ext.unit);
        }
    }

    AlignedBuf hdr_buf(kPage);
    if (!hdr_buf) {
        err = "kv_ssd: failed to allocate aligned header buffer";
        return false;
    }
    const bool hdr_ok = impl_->sync_read_page(impl_->unit_offset(ext.unit), hdr_buf.data(), kPage, true, err);
    if (hdr_ok) {
        impl_->lifetime_read.fetch_add(kPage, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(impl_->index_mu);
        impl_->sb_dirty = true;
    }
    ExtentHeaderPage hdr{};
    if (!hdr_ok) {
        pin.release();
        impl_->drop_corrupt_extent_sync(ext.key, ext.unit);
        return false;
    }
    std::memcpy(&hdr, hdr_buf.data(), kPage);
    if (std::memcmp(hdr.magic, kExtentMagic, sizeof(kExtentMagic)) != 0 || hdr.version != kKvSsdArenaVersion ||
        page_crc64(&hdr) != hdr.header_crc64 || hdr.key != ext.key || hdr.unit_index != ext.unit) {
        err = "kv_ssd: corrupt extent header";
        pin.release();
        impl_->drop_corrupt_extent_sync(ext.key, ext.unit);
        return false;
    }
    if (segment_index >= hdr.n_segments || segment_index >= kKvSsdMaxExtentSegments) {
        err = "kv_ssd: segment index out of range";
        return false;
    }
    const ExtentSegmentDisk& seg = hdr.segments[segment_index];
    if ((seg.offset % kPage) != 0) {
        err = "kv_ssd: segment offset is not 4K-aligned";
        return false;
    }
    const uint64_t aligned_len = align_up(seg.length, kPage);
    if (aligned_len == 0) return true;
    if (dst_iov == nullptr || n_iov == 0 || n_iov > DirectFile::max_iovecs()) {
        err = "kv_ssd: invalid destination iovecs";
        return false;
    }

    std::vector<IoVec> slice;
    slice.reserve(n_iov);
    uint64_t rem = aligned_len;
    for (size_t i = 0; i < n_iov && rem > 0; ++i) {
        if (dst_iov[i].base == nullptr || ((uintptr_t) dst_iov[i].base % kPage) != 0 || dst_iov[i].len == 0 ||
            (dst_iov[i].len % kPage) != 0) {
            err = "kv_ssd: unaligned destination iovec";
            return false;
        }
        const size_t take = (size_t) std::min<uint64_t>(rem, dst_iov[i].len);
        slice.push_back(IoVec{dst_iov[i].base, take});
        rem -= take;
    }
    if (rem > 0) {
        err = "kv_ssd: destination iovecs smaller than segment";
        return false;
    }

    impl_->bucket.acquire(aligned_len);
    IoWaitBatch wb;
    wb.results.resize(1);
    const uint64_t file_off = impl_->unit_offset(ext.unit) + kPage + seg.offset;
    bool io_ok = impl_->submit_one_io(wb, 0, false, slice.data(), slice.size(), file_off, err);
    if (io_ok) {
        impl_->wait_io_batch(wb, 0);
        io_ok = wb.results[0].ok && wb.results[0].bytes == aligned_len;
        if (!io_ok) err = "kv_ssd: segment read failed";
    }
    if (io_ok) {
        impl_->lifetime_read.fetch_add(aligned_len, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(impl_->index_mu);
        impl_->sb_dirty = true;
    }
    pin.release();

    bool corrupt = !io_ok;
    if (!corrupt) {
        Xxh64Stream h(0);
        uint64_t left = seg.length;
        for (const auto& v : slice) {
            if (left == 0) break;
            const size_t n = (size_t) std::min<uint64_t>(left, v.len);
            h.update(v.base, n);
            left -= n;
        }
        if (h.digest() != seg.xxh64) {
            err = "kv_ssd: segment hash mismatch";
            corrupt = true;
        }
    }
    if (corrupt) {
        basalt::log::warn("basalt serve", "kv_ssd: dropping corrupt extent key=0x%016llx unit=%u (%s)",
                          (unsigned long long) ext.key, ext.unit, err.c_str());
        impl_->drop_corrupt_extent_sync(ext.key, ext.unit);
        return false;
    }
    return true;
}

bool KvSsdArena::read_record(uint64_t key, std::vector<uint8_t>& out, KvSsdRecordInfo* info, std::string& err) {
    if (!impl_->open) {
        err = "kv_ssd: arena not open";
        return false;
    }
    RecordEntry rec;
    Impl::UnitPinGuard pin{impl_.get(), {}};
    {
        std::lock_guard<std::mutex> lk(impl_->index_mu);
        auto it = impl_->records.find(key);
        if (it == impl_->records.end()) {
            err = "kv_ssd: record not found";
            return false;
        }
        rec = it->second;
        for (uint32_t u : rec.units) {
            if (u < impl_->n_units) {
                ++impl_->unit_pin[u];
                pin.units.push_back(u);
            }
        }
    }

    const uint64_t chunk_cap = impl_->unit_bytes - kPage;
    const size_t n_chunks = rec.units.size();
    if (n_chunks == 0) {
        err = "kv_ssd: record has no units";
        return false;
    }

    std::vector<AlignedBuf> bufs(n_chunks);
    std::vector<uint32_t> chunk_lens(n_chunks, 0);
    std::vector<uint64_t> read_lens(n_chunks, 0);
    uint64_t rem = rec.payload_bytes;
    for (size_t c = 0; c < n_chunks; ++c) {
        const uint32_t clen = (uint32_t) std::min<uint64_t>(chunk_cap, rem);
        chunk_lens[c] = clen;
        read_lens[c] = kPage + align_up(clen, kPage);
        bufs[c] = AlignedBuf((size_t) read_lens[c]);
        if (!bufs[c]) {
            err = "kv_ssd: failed to allocate record read buffer";
            return false;
        }
        rem -= clen;
    }

    IoWaitBatch wb;
    wb.results.resize(n_chunks);
    bool submit_ok = true;
    for (size_t c = 0; c < n_chunks; ++c) {
        impl_->bucket.acquire(read_lens[c]);
        IoVec iov{bufs[c].data(), (size_t) read_lens[c]};
        if (!impl_->submit_one_io(wb, c, false, &iov, 1, impl_->unit_offset(rec.units[c]), err)) {
            submit_ok = false;
            break;
        }
    }
    impl_->wait_io_batch(wb, 0);

    uint64_t bytes_got = 0;
    bool io_ok = submit_ok;
    for (size_t c = 0; c < n_chunks; ++c) {
        bytes_got += wb.results[c].bytes;
        if (!wb.results[c].ok || wb.results[c].bytes != read_lens[c]) io_ok = false;
    }
    if (bytes_got > 0) {
        impl_->lifetime_read.fetch_add(bytes_got, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(impl_->index_mu);
        impl_->sb_dirty = true;
    }
    pin.release();

    bool corrupt = !io_ok;
    if (corrupt && err.empty()) err = "kv_ssd: record read I/O failed";

    Xxh64Stream whole_hash(0);
    if (!corrupt) {
        for (size_t c = 0; c < n_chunks; ++c) {
            RecordChunkHeaderPage hdr{};
            std::memcpy(&hdr, bufs[c].data(), kPage);
            if (std::memcmp(hdr.magic, kRecordMagic, sizeof(kRecordMagic)) != 0 || hdr.version != kKvSsdArenaVersion ||
                page_crc64(&hdr) != hdr.header_crc64 || hdr.kind != (uint32_t) rec.kind || hdr.key != rec.key ||
                hdr.record_gen != rec.record_gen || hdr.chunk_index != (uint32_t) c ||
                hdr.chunk_count != (uint32_t) n_chunks || hdr.unit_index != rec.units[c] ||
                hdr.chunk_payload_bytes != chunk_lens[c] || hdr.total_payload_bytes != rec.payload_bytes ||
                hdr.total_content_hash != rec.content_hash) {
                err = "kv_ssd: corrupt record chunk header";
                corrupt = true;
                break;
            }
            const uint8_t* p = bufs[c].data() + kPage;
            if (kv_ssd_xxh64(p, chunk_lens[c], 0) != hdr.chunk_hash) {
                err = "kv_ssd: record chunk hash mismatch";
                corrupt = true;
                break;
            }
            whole_hash.update(p, chunk_lens[c]);
        }
        if (!corrupt && whole_hash.digest() != rec.content_hash) {
            err = "kv_ssd: record total payload hash mismatch";
            corrupt = true;
        }
    }

    if (corrupt) {
        basalt::log::warn("basalt serve", "kv_ssd: dropping corrupt record key=0x%016llx (%s)",
                          (unsigned long long) rec.key, err.c_str());
        impl_->drop_corrupt_record_sync(rec.key, rec.record_gen);
        return false;
    }

    out.resize((size_t) rec.payload_bytes);
    size_t dst_off = 0;
    for (size_t c = 0; c < n_chunks; ++c) {
        if (chunk_lens[c] > 0) {
            std::memcpy(out.data() + dst_off, bufs[c].data() + kPage, chunk_lens[c]);
            dst_off += chunk_lens[c];
        }
    }

    // Touch LRU on successful read.
    (void) touch_record(key);

    if (info) {
        info->kind = rec.kind;
        info->key = rec.key;
        info->identity = rec.identity;
        info->record_gen = rec.record_gen;
        info->payload_bytes = rec.payload_bytes;
        info->content_hash = rec.content_hash;
        info->lru_clock = rec.lru_clock;
        info->flags = rec.flags;
        info->refcount = rec.refcount;
        for (int m = 0; m < 4; ++m) info->user_meta[m] = rec.user_meta[m];
        info->units = std::move(rec.units);
        info->ref_extents = std::move(rec.ref_extents);
        info->ref_states = std::move(rec.ref_states);
    }
    return true;
}

bool KvSsdArena::drop_record(uint64_t key, std::string& err) {
    if (!impl_->open) {
        err = "kv_ssd: arena not open";
        return false;
    }
    WriterJob job;
    job.kind = JobKind::kDropRecord;
    job.key = key;
    impl_->submit_writer_job_sync(job);
    err = std::move(job.error);
    return job.ok;
}

std::shared_ptr<void> KvSsdArena::hold_record(uint64_t key) {
    std::lock_guard<std::mutex> lk(impl_->index_mu);
    auto it = impl_->records.find(key);
    if (it == impl_->records.end() || it->second.kind != KvSsdRecordKind::Conversation) return {};
    if (auto held = it->second.hold.lock()) return held;
    auto held = std::make_shared<uint64_t>(key);
    it->second.hold = held;
    return held;
}

bool KvSsdArena::touch_record(uint64_t key) {
    if (!impl_->open) return false;
    std::lock_guard<std::mutex> lk(impl_->index_mu);
    auto it = impl_->records.find(key);
    if (it == impl_->records.end()) return false;
    it->second.lru_clock = ++impl_->lru_clock;
    return true;
}

bool KvSsdArena::has_extent(uint64_t key) const {
    std::lock_guard<std::mutex> lk(impl_->index_mu);
    return impl_->extents.count(key) != 0;
}

bool KvSsdArena::has_record(uint64_t key) const {
    std::lock_guard<std::mutex> lk(impl_->index_mu);
    return impl_->records.count(key) != 0;
}

bool KvSsdArena::get_extent_info(uint64_t key, KvSsdExtentInfo& out) const {
    std::lock_guard<std::mutex> lk(impl_->index_mu);
    auto it = impl_->extents.find(key);
    if (it == impl_->extents.end()) return false;
    const ExtentEntry& e = it->second;
    out = KvSsdExtentInfo{};
    out.key = e.key;
    out.identity = e.identity;
    out.geom_hash = e.geom_hash;
    out.cells_from = e.cells_from;
    out.n_cells = e.n_cells;
    out.flags = e.flags;
    out.lineage = e.lineage;
    out.content_hash = e.content_hash;
    out.payload_bytes = e.payload_bytes;
    out.unit = e.unit;
    out.refcount = e.refcount;
    return true;
}

bool KvSsdArena::get_record_info(uint64_t key, KvSsdRecordInfo& out) const {
    std::lock_guard<std::mutex> lk(impl_->index_mu);
    auto it = impl_->records.find(key);
    if (it == impl_->records.end()) return false;
    const RecordEntry& r = it->second;
    out = KvSsdRecordInfo{};
    out.kind = r.kind;
    out.key = r.key;
    out.identity = r.identity;
    out.record_gen = r.record_gen;
    out.payload_bytes = r.payload_bytes;
    out.content_hash = r.content_hash;
    out.lru_clock = r.lru_clock;
    out.flags = r.flags;
    out.refcount = r.refcount;
    for (int m = 0; m < 4; ++m) out.user_meta[m] = r.user_meta[m];
    out.units = r.units;
    out.ref_extents = r.ref_extents;
    out.ref_states = r.ref_states;
    return true;
}

std::vector<KvSsdRecordInfo> KvSsdArena::list_records(KvSsdRecordKind kind) const {
    std::vector<KvSsdRecordInfo> out;
    std::lock_guard<std::mutex> lk(impl_->index_mu);
    for (const auto& [k, r] : impl_->records) {
        if (r.kind != kind) continue;
        KvSsdRecordInfo info;
        info.kind = r.kind;
        info.key = r.key;
        info.identity = r.identity;
        info.record_gen = r.record_gen;
        info.payload_bytes = r.payload_bytes;
        info.content_hash = r.content_hash;
        info.lru_clock = r.lru_clock;
        info.flags = r.flags;
        info.refcount = r.refcount;
        for (int m = 0; m < 4; ++m) info.user_meta[m] = r.user_meta[m];
        info.units = r.units;
        info.ref_extents = r.ref_extents;
        info.ref_states = r.ref_states;
        out.push_back(std::move(info));
    }
    return out;
}

std::vector<KvSsdRecordInfo> KvSsdArena::list_all_records() const {
    std::vector<KvSsdRecordInfo> out;
    std::lock_guard<std::mutex> lk(impl_->index_mu);
    out.reserve(impl_->records.size());
    for (const auto& [k, r] : impl_->records) {
        KvSsdRecordInfo info;
        info.kind = r.kind;
        info.key = r.key;
        info.identity = r.identity;
        info.record_gen = r.record_gen;
        info.payload_bytes = r.payload_bytes;
        info.content_hash = r.content_hash;
        info.lru_clock = r.lru_clock;
        info.flags = r.flags;
        info.refcount = r.refcount;
        for (int m = 0; m < 4; ++m) info.user_meta[m] = r.user_meta[m];
        info.units = r.units;
        info.ref_extents = r.ref_extents;
        info.ref_states = r.ref_states;
        out.push_back(std::move(info));
    }
    return out;
}

std::vector<KvSsdExtentInfo> KvSsdArena::list_extents() const {
    std::vector<KvSsdExtentInfo> out;
    std::lock_guard<std::mutex> lk(impl_->index_mu);
    out.reserve(impl_->extents.size());
    for (const auto& [k, e] : impl_->extents) {
        KvSsdExtentInfo info;
        info.key = e.key;
        info.identity = e.identity;
        info.geom_hash = e.geom_hash;
        info.cells_from = e.cells_from;
        info.n_cells = e.n_cells;
        info.flags = e.flags;
        info.lineage = e.lineage;
        info.content_hash = e.content_hash;
        info.payload_bytes = e.payload_bytes;
        info.unit = e.unit;
        info.refcount = e.refcount;
        out.push_back(info);
    }
    return out;
}

void KvSsdArena::set_io_rate(uint64_t bytes_per_s, uint64_t burst_bytes) {
    impl_->opts.io_rate_bytes_per_s = bytes_per_s;
    if (burst_bytes > 0) impl_->opts.io_burst_bytes = burst_bytes;
    impl_->bucket.configure(bytes_per_s, burst_bytes > 0 ? burst_bytes : impl_->opts.io_burst_bytes);
}

double KvSsdArena::probe_read_gbps(uint64_t probe_bytes) {
    if (!impl_->open || probe_bytes == 0) return 0.0;
    const uint64_t total = align_down(std::min<uint64_t>(probe_bytes, impl_->arena_bytes), kPage);
    if (total == 0) return 0.0;

    constexpr int kProbeQd = 4;
    const uint64_t chunk = std::min<uint64_t>(4ull << 20, total);
    std::vector<AlignedBuf> bufs;
    bufs.reserve(kProbeQd);
    for (int i = 0; i < kProbeQd; ++i) {
        bufs.emplace_back((size_t) chunk);
        if (!bufs.back()) return 0.0;
    }

    const size_t n_chunks = (size_t) ((total + chunk - 1) / chunk);
    IoWaitBatch wb;
    wb.results.resize(n_chunks);
    std::string err;

    const double t0 = basalt::platform::now_us();
    uint64_t off = 0;
    for (size_t c = 0; c < n_chunks; ++c) {
        const uint64_t len = std::min<uint64_t>(chunk, total - off);
        if (c >= (size_t) kProbeQd) {
            const size_t reuse_prev = c - (size_t) kProbeQd;
            for (;;) {
                size_t cur_rem = 0;
                bool prev_done = false;
                {
                    std::lock_guard<std::mutex> lk(impl_->io_mu);
                    prev_done = wb.results[reuse_prev].tag != 0;
                    cur_rem = wb.remaining;
                }
                if (prev_done || cur_rem == 0) break;
                impl_->wait_io_batch(wb, cur_rem - 1);
            }
        }
        IoVec iov{bufs[c % (size_t) kProbeQd].data(), (size_t) len};
        if (!impl_->submit_one_io(wb, c, false, &iov, 1, off, err)) {
            impl_->wait_io_batch(wb, 0);
            return 0.0;
        }
        off += len;
    }
    impl_->wait_io_batch(wb, 0);
    const double dt_us = basalt::platform::now_us() - t0;

    uint64_t got = 0;
    for (const auto& c : wb.results) {
        if (c.ok) got += c.bytes;
    }
    const double gbps = (dt_us > 1.0 && got > 0) ? ((double) got / (dt_us * 1e3)) : 0.0;
    {
        std::lock_guard<std::mutex> lk(impl_->index_mu);
        impl_->nvme_read_gbps = gbps;
    }
    return gbps;
}

bool KvSsdArena::flush_snapshot(std::string& err) {
    if (!impl_->open) {
        err = "kv_ssd: arena not open";
        return false;
    }
    WriterJob job;
    job.kind = JobKind::kFlushSnapshot;
    impl_->submit_writer_job_sync(job);
    err = std::move(job.error);
    return job.ok;
}

KvSsdArenaStats KvSsdArena::stats() const {
    KvSsdArenaStats s;
    const auto wt = impl_->file.write_timing();
    const int64_t now_s = impl_->now_unix();
    std::lock_guard<std::mutex> lk(impl_->index_mu);
    s.written_init = impl_->written_init;
    s.written_extent = impl_->written_extent;
    s.written_record = impl_->written_record;
    s.written_journal = impl_->written_journal;
    s.read_bytes = impl_->lifetime_read.load(std::memory_order_relaxed);
    s.clean_skips = impl_->clean_skips;
    s.dedupe = impl_->dedupe;
    s.lineage_mismatch = impl_->lineage_mismatch;
    s.cap_refusals = impl_->cap_refusal_episodes.total();
    s.day_bytes = impl_->day_bytes_locked(now_s);
    s.max_bytes_per_day = impl_->opts.max_bytes_per_day;
    s.free_units = impl_->free_units;
    s.n_units = impl_->n_units;
    s.unit_bytes = impl_->unit_bytes;
    s.extent_cells = impl_->extent_cells;
    s.arena_bytes = impl_->arena_bytes;
    s.extent_count = impl_->extents.size();
    s.record_count = impl_->records.size();
    for (const auto& [k, r] : impl_->records) {
        if (r.kind == KvSsdRecordKind::Conversation) ++s.conversation_count;
        else ++s.state_count;
    }
    s.evicted_records = impl_->evicted_records;
    s.corrupt_drops = impl_->corrupt_drops;
    s.snapshots_written = impl_->snapshots_written;
    s.superblock_generation = impl_->sb_gen;
    s.journal_seq = impl_->journal_seq;
    s.submit_median_us = wt.submit_median_us;
    s.writes_sync = (wt.samples >= 8 && wt.complete_median_us > 0.0 && wt.submit_median_us > 0.5 * wt.complete_median_us);
    s.bypasses_cache = impl_->file.bypasses_cache();
    s.uses_kernel_aio = impl_->file.uses_kernel_aio();
    s.nvme_read_gbps = impl_->nvme_read_gbps;
    s.nvme_write_gbps = impl_->nvme_write_gbps;
    return s;
}

uint64_t KvSsdArena::max_extent_payload_bytes() const { return impl_->unit_bytes > kPage ? impl_->unit_bytes - kPage : 0; }
uint64_t KvSsdArena::max_record_chunk_bytes() const { return impl_->unit_bytes > kPage ? impl_->unit_bytes - kPage : 0; }
uint64_t KvSsdArena::unit_bytes() const { return impl_->unit_bytes; }
uint32_t KvSsdArena::extent_cells() const { return impl_->extent_cells; }
uint32_t KvSsdArena::n_units() const { return impl_->n_units; }
uint64_t KvSsdArena::arena_bytes() const { return impl_->arena_bytes; }

}  // namespace basalt::core
