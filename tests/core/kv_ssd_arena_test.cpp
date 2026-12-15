// tests/core/kv_ssd_arena_test.cpp - CPU tests for KvSsdArena (preallocation, FIEMAP, write-once + strict abort,
// crash replay, snapshot A/B + ring wrap, exact TBW, rolling 24h budget, OS lock + resolve_path, refcount + LRU
// eviction, fail-closed checks, and token-bucket rate limiting).
#include "basalt/core/kv_ssd_arena.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#else
#include <csignal>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace basalt::core;
using basalt::platform::DirectFile;
using basalt::platform::IoVec;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

#define REQUIRE(cond)                                                                    \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FATAL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            ++g_failures;                                                                \
            throw std::runtime_error("requirement failed: " #cond);                      \
        }                                                                                \
    } while (0)

std::string temp_base() {
#if defined(BASALT_TEST_TMPDIR)
    return BASALT_TEST_TMPDIR;
#else
    return basalt::platform::temp_dir();
#endif
}

std::string unique_path(const std::string& tag, const std::string& ext = ".bka") {
    static std::atomic<uint64_t> seq{0};
#if defined(_WIN32)
    const unsigned long pid = (unsigned long) GetCurrentProcessId();
#else
    const unsigned long pid = (unsigned long) getpid();
#endif
    return temp_base() + "/basalt-kv-arena-" + tag + "-" + std::to_string(pid) + "-" +
           std::to_string(seq.fetch_add(1)) + ext;
}

struct ScopedFile {
    std::string path;
    explicit ScopedFile(std::string p) : path(std::move(p)) {}
    ~ScopedFile() {
        if (!path.empty()) {
#if !defined(_WIN32)
            ::chmod(path.c_str(), 0644);
#endif
            basalt::platform::remove_file(path);
        }
    }
};

struct ScopedDir {
    std::string path;
    explicit ScopedDir(std::string p) : path(std::move(p)) { basalt::platform::make_dirs(path); }
    ~ScopedDir() {
        std::vector<basalt::platform::DirFile> files;
        if (basalt::platform::list_files(path, files)) {
            for (const auto& f : files) basalt::platform::remove_file(path + "/" + f.name);
        }
#if !defined(_WIN32)
        ::rmdir(path.c_str());
#else
        basalt::platform::remove_file(path);
#endif
    }
};

std::vector<uint8_t> make_pattern(size_t n, uint64_t seed) {
    std::vector<uint8_t> v(n);
    std::mt19937_64 rng(seed);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint64_t x = rng();
        std::memcpy(v.data() + i, &x, 8);
    }
    if (i < n) {
        const uint64_t x = rng();
        std::memcpy(v.data() + i, &x, n - i);
    }
    return v;
}

void patch_file_bytes(const std::string& path, uint64_t off, const void* data, size_t n) {
#if !defined(_WIN32)
    const int fd = ::open(path.c_str(), O_RDWR);
    REQUIRE(fd >= 0);
    size_t done = 0;
    const auto* p = static_cast<const uint8_t*>(data);
    while (done < n) {
        const ssize_t w = ::pwrite(fd, p + done, n - done, (off_t) (off + done));
        REQUIRE(w > 0);
        done += (size_t) w;
    }
    REQUIRE(::fdatasync(fd) == 0);
    ::close(fd);
#else
    FILE* f = basalt::platform::open_file_utf8(path, "r+b");
    REQUIRE(f != nullptr);
    REQUIRE(basalt::platform::fseek64(f, (int64_t) off, SEEK_SET) == 0);
    REQUIRE(std::fwrite(data, 1, n, f) == n);
    std::fflush(f);
    std::fclose(f);
#endif
}

std::vector<uint8_t> read_file_bytes(const std::string& path, uint64_t off, size_t n) {
    std::vector<uint8_t> out(n, 0);
    const int fd = basalt::platform::open_fd_utf8(path);
    REQUIRE(fd >= 0);
    REQUIRE(basalt::platform::pread_all(fd, out.data(), n, off));
    basalt::platform::close_fd(fd);
    return out;
}

KvSsdArenaOptions fast_create_opts(uint64_t arena_bytes, uint64_t unit_bytes, uint64_t journal_bytes = 64ull << 10) {
    KvSsdArenaOptions o;
    o.arena_bytes = arena_bytes;
    o.unit_bytes = unit_bytes;
    o.extent_cells = 1024;
    o.identity = 0x123456789abcdef0ull;
    o.journal_bytes = journal_bytes;
    o.max_bytes_per_day = 0;    // unlimited unless testing budget
    o.io_rate_bytes_per_s = 0;  // unlimited unless testing token bucket
    o.create = true;
    return o;
}

// ------------------------------------------------------------------------------------------------ 0. Hashes & paths

void test_hashes_and_paths() {
    // Standard CRC-64-XZ ("123456789" -> 0x995dc9bbdf1939fa)
    const char* vec = "123456789";
    CHECK(kv_ssd_crc64(vec, 9, 0) == 0x995dc9bbdf1939faull);
    // Standard XXH64 empty string seed 0 -> 0xef46db3751d8e999
    CHECK(kv_ssd_xxh64("", 0, 0) == 0xef46db3751d8e999ull);
    CHECK(KvSsdArena::format_identity_hex(0x0123456789abcdefull) == "0123456789abcdef");

    const auto dc = KvSsdArena::candidate_paths("/data/kv-ssd/", "0123456789abcdef", 3);
    REQUIRE(dc.size() == 4);
    CHECK(dc[0] == "/data/kv-ssd/0123456789abcdef.bka");
    CHECK(dc[1] == "/data/kv-ssd/0123456789abcdef-1.bka");
    CHECK(dc[3] == "/data/kv-ssd/0123456789abcdef-3.bka");

    const auto fc = KvSsdArena::candidate_paths("/data/custom.bka", "ignored", 2);
    REQUIRE(fc.size() == 3);
    CHECK(fc[0] == "/data/custom.bka");
    CHECK(fc[1] == "/data/custom-1.bka");
    CHECK(fc[2] == "/data/custom-2.bka");
}

// ------------------------------------------------------------------------------------------------ 1. Create + FIEMAP + Reopen

void test_volume_headroom() {
    ScopedFile a(unique_path("first")), b(unique_path("second")), c(unique_path("short"));
    KvSsdArena first, second, short_disk;
    auto opts = fast_create_opts(0, 64 << 10);
    opts.auto_size = true;
    opts.max_bytes_per_day = 4 << 20;
    uint64_t room = 128ull << 20;
    opts.space_fn = [&](const std::string&) { return room; };
    std::string err;
    REQUIRE(first.open(a.path, opts, err) == KvSsdOpenStatus::Ok);
    CHECK(first.arena_bytes() == opts.max_bytes_per_day);
    room -= first.arena_bytes();
    opts.max_bytes_per_day = 0;
    REQUIRE(second.open(b.path, opts, err) == KvSsdOpenStatus::Ok);
    CHECK(second.arena_bytes() > 0 && second.arena_bytes() < room / 2);
    room -= second.arena_bytes();
    opts.auto_size = false;
    opts.arena_bytes = room;
    CHECK(short_disk.open(c.path, opts, err) == KvSsdOpenStatus::IoError);
    uint64_t size = 0;
    CHECK(!basalt::platform::file_size(c.path, size));
    int probes = 0;
    opts.space_fn = [&](const std::string&) -> uint64_t { return ++probes <= 2 ? 1ull << 30 : 0; };
    CHECK(short_disk.open(c.path, opts, err) == KvSsdOpenStatus::IoError);
    CHECK(!basalt::platform::file_size(c.path, size));
    first.close();
    opts.arena_bytes = 0;
    opts.auto_size = true;
    REQUIRE(first.open(a.path, opts, err) == KvSsdOpenStatus::Ok);
    CHECK(first.arena_bytes() == (4ull << 20));
}

void test_create_prealloc_fiemap_reopen() {
    ScopedFile f(unique_path("create"));
    constexpr uint64_t kArena = 8ull << 20;
    constexpr uint64_t kUnit = 256ull << 10;
    auto opts = fast_create_opts(kArena, kUnit);

    KvSsdArena arena;
    std::string err;
    REQUIRE(arena.open(f.path, opts, err) == KvSsdOpenStatus::Ok);
    CHECK(arena.is_open());
    CHECK(arena.arena_bytes() == kArena);
    CHECK(arena.unit_bytes() == kUnit);
    CHECK(arena.extent_cells() == 1024);

    uint64_t fsz = 0;
    REQUIRE(basalt::platform::file_size(f.path, fsz));
    CHECK(fsz == kArena);

    const auto st0 = arena.stats();
    CHECK(st0.written_init == kArena);
    CHECK(st0.written_journal == 2 * kKvSsdPageBytes);
    CHECK(st0.free_units == st0.n_units);
    CHECK(st0.n_units > 10);

    // Put a single-buffer extent, a multi-segment 4K-aligned extent (S6 layer-major style), a 3-unit state record,
    // and a conversation record referencing all of them in ONE atomic batch.
    const auto ext1_data = make_pattern(40000, 101);
    void* seg0_buf = DirectFile::alloc_aligned(4096);
    void* seg1_buf = DirectFile::alloc_aligned(16384);
    void* seg2_buf = DirectFile::alloc_aligned(8192);
    REQUIRE(seg0_buf && seg1_buf && seg2_buf);
    const auto seg0_pat = make_pattern(4096, 201);
    const auto seg1_pat = make_pattern(16384, 202);
    const auto seg2_pat = make_pattern(8192, 203);
    std::memcpy(seg0_buf, seg0_pat.data(), 4096);
    std::memcpy(seg1_buf, seg1_pat.data(), 16384);
    std::memcpy(seg2_buf, seg2_pat.data(), 8192);

    const auto state_data = make_pattern(600000, 301);   // spans 3 units (each holds 252 KiB)
    const auto conv_data = make_pattern(12345, 401);

    KvSsdBatch batch;
    KvSsdExtentPut e1;
    e1.key = 0x1001;
    e1.geom_hash = 0xaaaa;
    e1.cells_from = 0;
    e1.n_cells = 1024;
    e1.lineage = 7;
    e1.user_meta[0] = 42;
    e1.data = ext1_data.data();
    e1.bytes = ext1_data.size();
    batch.extents.push_back(e1);

    KvSsdExtentPut e2;
    e2.key = 0x1002;
    e2.geom_hash = 0xbbbb;
    e2.cells_from = 1024;
    e2.n_cells = 1024;
    e2.flags = 1;
    e2.lineage = 8;
    e2.segments = {
        {seg0_buf, 4096, true},
        {seg1_buf, 16384, true},
        {seg2_buf, 8192, true},
    };
    batch.extents.push_back(e2);

    KvSsdRecordPut srec;
    srec.kind = KvSsdRecordKind::State;
    srec.key = 0x2001;
    srec.user_meta[0] = 999;
    srec.data = state_data.data();
    srec.bytes = state_data.size();
    batch.records.push_back(srec);

    KvSsdRecordPut crec;
    crec.kind = KvSsdRecordKind::Conversation;
    crec.key = 0x3001;
    crec.user_meta[0] = 2048;
    crec.user_meta[1] = 1;
    crec.data = conv_data.data();
    crec.bytes = conv_data.size();
    crec.ref_extents = {0x1001, 0x1002};
    crec.ref_states = {0x2001};
    batch.records.push_back(crec);

    const auto bres = arena.commit_batch(batch);
    REQUIRE(bres.status == KvSsdPutStatus::Written);
    CHECK(bres.extent_statuses.size() == 2 && bres.extent_statuses[0] == KvSsdPutStatus::Written &&
          bres.extent_statuses[1] == KvSsdPutStatus::Written);
    CHECK(bres.record_statuses.size() == 2 && bres.record_statuses[0] == KvSsdPutStatus::Written &&
          bres.record_statuses[1] == KvSsdPutStatus::Written);

    // Zero-copy read_extent_into & read_extent_segment on e2.
    void* zc_a = DirectFile::alloc_aligned(12288);
    void* zc_b = DirectFile::alloc_aligned(16384);
    REQUIRE(zc_a && zc_b);
    IoVec dst_iov[2] = {{zc_a, 12288}, {zc_b, 16384}};
    KvSsdExtentInfo e2_info;
    REQUIRE(arena.read_extent_into(0x1002, dst_iov, 2, &e2_info, err));
    CHECK(e2_info.payload_bytes == 4096 + 16384 + 8192);
    CHECK(std::memcmp(zc_a, seg0_pat.data(), 4096) == 0);
    CHECK(std::memcmp((uint8_t*) zc_a + 4096, seg1_pat.data(), 8192) == 0);
    CHECK(std::memcmp(zc_b, seg1_pat.data() + 8192, 8192) == 0);
    CHECK(std::memcmp((uint8_t*) zc_b + 8192, seg2_pat.data(), 8192) == 0);

    // Single-segment zero-copy read of segment 1 (16 KiB) split across two 8 KiB iovecs.
    std::memset(zc_a, 0, 12288);
    std::memset(zc_b, 0, 16384);
    IoVec seg_iov[2] = {{zc_a, 8192}, {zc_b, 8192}};
    REQUIRE(arena.read_extent_segment(0x1002, 1, seg_iov, 2, err));
    CHECK(std::memcmp(zc_a, seg1_pat.data(), 8192) == 0);
    CHECK(std::memcmp(zc_b, seg1_pat.data() + 8192, 8192) == 0);

    DirectFile::free_aligned(zc_a);
    DirectFile::free_aligned(zc_b);
    DirectFile::free_aligned(seg0_buf);
    DirectFile::free_aligned(seg1_buf);
    DirectFile::free_aligned(seg2_buf);

    // Probe read bandwidth.
    const double gbps = arena.probe_read_gbps(4ull << 20);
    CHECK(gbps > 0.0);

    // Trigger >= 8 writes so sync detector has enough samples to report.
    for (uint64_t i = 0; i < 6; ++i) {
        auto d = make_pattern(8192, 500 + i);
        KvSsdExtentPut ep;
        ep.key = 0x9000 + i;
        ep.cells_from = (int64_t) (i * 1024);
        ep.data = d.data();
        ep.bytes = d.size();
        REQUIRE(arena.put_extent(ep, err) == KvSsdPutStatus::Written);
    }
    const auto st_before_close = arena.stats();
    if (st_before_close.uses_kernel_aio) {
        CHECK(!st_before_close.writes_sync);
    } else {
        CHECK(st_before_close.writes_sync);
    }

    arena.close();
    CHECK(!arena.is_open());

    // Reopen existing arena (FIEMAP + superblock + journal replay).
    KvSsdArenaOptions reopen_opts;
    reopen_opts.arena_bytes = kArena;
    reopen_opts.unit_bytes = kUnit;
    reopen_opts.extent_cells = 1024;
    reopen_opts.identity = opts.identity;
    reopen_opts.io_rate_bytes_per_s = 0;
    reopen_opts.create = false;
    REQUIRE(arena.open(f.path, reopen_opts, err) == KvSsdOpenStatus::Ok);

    CHECK(arena.has_extent(0x1001));
    CHECK(arena.has_extent(0x1002));
    CHECK(arena.has_record(0x2001));
    CHECK(arena.has_record(0x3001));
    CHECK(arena.list_records(KvSsdRecordKind::Conversation).size() == 1);
    CHECK(arena.list_records(KvSsdRecordKind::State).size() == 1);
    CHECK(arena.list_extents().size() == 8);

    std::vector<uint8_t> got;
    KvSsdExtentInfo einfo;
    REQUIRE(arena.read_extent(0x1001, got, &einfo, err));
    CHECK(got == ext1_data);
    CHECK(einfo.user_meta[0] == 42);
    CHECK(einfo.lineage == 7);
    CHECK(einfo.refcount == 1);

    KvSsdRecordInfo rinfo;
    REQUIRE(arena.read_record(0x2001, got, &rinfo, err));
    CHECK(got == state_data);
    CHECK(rinfo.units.size() == 3);
    CHECK(rinfo.refcount == 1);
    CHECK(rinfo.user_meta[0] == 999);

    REQUIRE(arena.read_record(0x3001, got, &rinfo, err));
    CHECK(got == conv_data);
    CHECK(rinfo.ref_extents.size() == 2);
    CHECK(rinfo.ref_states.size() == 1);
    CHECK(rinfo.user_meta[0] == 2048);

    arena.close();
}

// ------------------------------------------------------------------------------------------------ 2. Write-once & strict death

void test_write_once_and_strict_death() {
    ScopedFile f(unique_path("writeonce"));
    auto opts = fast_create_opts(4ull << 20, 128ull << 10);

    KvSsdArena arena;
    std::string err;
    REQUIRE(arena.open(f.path, opts, err) == KvSsdOpenStatus::Ok);

    const auto payload_a = make_pattern(32768, 701);
    const auto payload_b = make_pattern(32768, 702);

    KvSsdExtentPut ep;
    ep.key = 0xabc1;
    ep.cells_from = 0;
    ep.data = payload_a.data();
    ep.bytes = payload_a.size();
    REQUIRE(arena.put_extent(ep, err) == KvSsdPutStatus::Written);

    const auto s1 = arena.stats();
    CHECK(s1.written_extent == kKvSsdPageBytes + 32768);
    CHECK(s1.dedupe == 0 && s1.clean_skips == 0 && s1.lineage_mismatch == 0);

    // Second put with same key + same content -> Deduped, 0 bytes written!
    CHECK(arena.put_extent(ep, err) == KvSsdPutStatus::Deduped);
    const auto s2 = arena.stats();
    CHECK(s2.written_extent == s1.written_extent);
    CHECK(s2.written_journal == s1.written_journal);
    CHECK(s2.dedupe == 1);
    CHECK(s2.clean_skips == 1);
    CHECK(s2.lineage_mismatch == 0);

    // Third put with same key + DIFFERENT content -> LineageMismatch, 0 bytes written!
    ep.data = payload_b.data();
    ep.bytes = payload_b.size();
    CHECK(arena.put_extent(ep, err) == KvSsdPutStatus::LineageMismatch);
    const auto s3 = arena.stats();
    CHECK(s3.written_extent == s1.written_extent);
    CHECK(s3.written_journal == s1.written_journal);
    CHECK(s3.dedupe == 1);
    CHECK(s3.clean_skips == 2);
    CHECK(s3.lineage_mismatch == 1);

    // Original payload A must be untouched on disk.
    std::vector<uint8_t> got;
    REQUIRE(arena.read_extent(0xabc1, got, nullptr, err));
    CHECK(got == payload_a);

    // Close BEFORE fork() so zero background threads exist across fork.
    arena.close();

#if !defined(_WIN32)
    const pid_t pid = ::fork();
    REQUIRE(pid >= 0);
    if (pid == 0) {
        KvSsdArena child;
        KvSsdArenaOptions copts;
        copts.strict = true;
        copts.io_rate_bytes_per_s = 0;
        copts.max_bytes_per_day = 0;
        copts.extent_cells = 0;
        std::string cerr;
        if (child.open(f.path, copts, cerr) != KvSsdOpenStatus::Ok) _exit(2);
        KvSsdExtentPut dup;
        dup.key = 0xabc1;
        dup.data = payload_a.data();
        dup.bytes = payload_a.size();
        (void) child.put_extent(dup, cerr);   // must call std::abort()
        _exit(3);
    }
    int status = 0;
    REQUIRE(::waitpid(pid, &status, 0) == pid);
    CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
#endif
}

// ------------------------------------------------------------------------------------------------ 3. Crash replay

void test_crash_replay() {
    ScopedFile f(unique_path("crash"));
    constexpr uint64_t kArena = 4ull << 20;
    constexpr uint64_t kUnit = 128ull << 10;
    constexpr uint64_t kJrnOff = 2 * kKvSsdPageBytes;
    auto opts = fast_create_opts(kArena, kUnit, 64ull << 10);

    std::vector<std::vector<uint8_t>> pats(6);
    for (size_t i = 0; i < pats.size(); ++i) pats[i] = make_pattern(16384, 800 + i);

    uint32_t total_units = 0;
    {
        KvSsdArena arena;
        std::string err;
        REQUIRE(arena.open(f.path, opts, err) == KvSsdOpenStatus::Ok);
        total_units = arena.n_units();
        for (size_t i = 0; i < 4; ++i) {
            KvSsdExtentPut ep;
            ep.key = 0x4000 + i;
            ep.data = pats[i].data();
            ep.bytes = pats[i].size();
            REQUIRE(arena.put_extent(ep, err) == KvSsdPutStatus::Written);
        }
        arena.close();
    }

    // 3a. Zero out journal page seq=4 (slot 3): simulates crash after data write, before journal seal.
    {
        std::vector<uint8_t> zeros(kKvSsdPageBytes, 0);
        patch_file_bytes(f.path, kJrnOff + 3 * kKvSsdPageBytes, zeros.data(), zeros.size());

        KvSsdArena arena;
        KvSsdArenaOptions ro;
        ro.io_rate_bytes_per_s = 0;
        ro.max_bytes_per_day = 0;
        ro.extent_cells = 0;
        std::string err;
        REQUIRE(arena.open(f.path, ro, err) == KvSsdOpenStatus::Ok);
        CHECK(arena.has_extent(0x4000));
        CHECK(arena.has_extent(0x4001));
        CHECK(arena.has_extent(0x4002));
        CHECK(!arena.has_extent(0x4003));
        CHECK(arena.stats().free_units == total_units - 3);   // unsealed unit reclaimed as free!

        // Writing a new extent reuses seq=4 cleanly.
        KvSsdExtentPut ep;
        ep.key = 0x4004;
        ep.data = pats[4].data();
        ep.bytes = pats[4].size();
        REQUIRE(arena.put_extent(ep, err) == KvSsdPutStatus::Written);
        arena.close();
    }

    // 3b. Flip 1 bit in journal page seq=3 (slot 2) -> CRC64 fails -> stops replay before seq=3 (0x4002 & 0x4004 gone).
    {
        auto pg = read_file_bytes(f.path, kJrnOff + 2 * kKvSsdPageBytes, kKvSsdPageBytes);
        pg[200] ^= 0x01u;
        patch_file_bytes(f.path, kJrnOff + 2 * kKvSsdPageBytes, pg.data(), pg.size());

        KvSsdArena arena;
        KvSsdArenaOptions ro;
        ro.io_rate_bytes_per_s = 0;
        ro.max_bytes_per_day = 0;
        ro.extent_cells = 0;
        std::string err;
        REQUIRE(arena.open(f.path, ro, err) == KvSsdOpenStatus::Ok);
        CHECK(arena.has_extent(0x4000));
        CHECK(arena.has_extent(0x4001));
        CHECK(!arena.has_extent(0x4002));
        CHECK(!arena.has_extent(0x4004));
        CHECK(arena.stats().free_units == total_units - 2);

        // 3c. Also write junk bytes to slot 2 after closing, verify partial/junk page stops replay cleanly.
        arena.close();
        std::vector<uint8_t> junk(kKvSsdPageBytes, 0xA5);
        patch_file_bytes(f.path, kJrnOff + 2 * kKvSsdPageBytes, junk.data(), junk.size());

        REQUIRE(arena.open(f.path, ro, err) == KvSsdOpenStatus::Ok);
        CHECK(arena.has_extent(0x4000));
        CHECK(arena.has_extent(0x4001));
        CHECK(arena.stats().free_units == total_units - 2);

        // 3d. Snapshot + extra write -> corrupt Superblock A -> loads cleanly from Superblock B (and vice versa).
        REQUIRE(arena.flush_snapshot(err));
        KvSsdExtentPut ep;
        ep.key = 0x4005;
        ep.data = pats[5].data();
        ep.bytes = pats[5].size();
        REQUIRE(arena.put_extent(ep, err) == KvSsdPutStatus::Written);
        arena.close();
    }

    // Corrupt Superblock A (offset 0) -> must recover from Superblock B + replay!
    {
        std::vector<uint8_t> garbage(kKvSsdPageBytes, 0xDE);
        patch_file_bytes(f.path, 0, garbage.data(), garbage.size());

        KvSsdArena arena;
        KvSsdArenaOptions ro;
        ro.io_rate_bytes_per_s = 0;
        ro.max_bytes_per_day = 0;
        ro.extent_cells = 0;
        std::string err;
        REQUIRE(arena.open(f.path, ro, err) == KvSsdOpenStatus::Ok);
        CHECK(arena.has_extent(0x4000));
        CHECK(arena.has_extent(0x4001));
        CHECK(arena.has_extent(0x4005));
        std::vector<uint8_t> got;
        REQUIRE(arena.read_extent(0x4005, got, nullptr, err));
        CHECK(got == pats[5]);

        // Refresh both superblocks, then test corrupting Superblock B (offset 4096).
        REQUIRE(arena.flush_snapshot(err));
        REQUIRE(arena.flush_snapshot(err));
        arena.close();

        patch_file_bytes(f.path, kKvSsdPageBytes, garbage.data(), garbage.size());
        REQUIRE(arena.open(f.path, ro, err) == KvSsdOpenStatus::Ok);
        CHECK(arena.has_extent(0x4000));
        CHECK(arena.has_extent(0x4001));
        CHECK(arena.has_extent(0x4005));

        // 3e. Write unsealed junk into a free unit on disk -> still counted as free on reopen.
        const uint32_t free_before = arena.stats().free_units;
        arena.close();
        // Last unit in the arena is unused (only 3 units used out of ~26).
        const uint64_t tail_off = kArena - kUnit;
        std::vector<uint8_t> unsealed(kKvSsdPageBytes, 0x77);
        patch_file_bytes(f.path, tail_off, unsealed.data(), unsealed.size());
        REQUIRE(arena.open(f.path, ro, err) == KvSsdOpenStatus::Ok);
        CHECK(arena.stats().free_units == free_before);
        arena.close();
    }
}

// ------------------------------------------------------------------------------------------------ 4. Snapshot A/B + Journal wrap

void test_snapshot_ab_and_ring_wrap() {
    ScopedFile f(unique_path("wrap"));
    // Tiny journal ring (32 KiB = 8 pages) so ~30 ops wrap the ring multiple times and alternate Snapshot A/B!
    auto opts = fast_create_opts(4ull << 20, 64ull << 10, 32ull << 10);

    std::vector<std::vector<uint8_t>> expected_ext(20);
    std::vector<std::vector<uint8_t>> expected_rec(10);

    {
        KvSsdArena arena;
        std::string err;
        REQUIRE(arena.open(f.path, opts, err) == KvSsdOpenStatus::Ok);

        for (size_t i = 0; i < 20; ++i) {
            expected_ext[i] = make_pattern(12000 + i * 137, 1000 + i);
            KvSsdExtentPut ep;
            ep.key = 0x5000 + i;
            ep.cells_from = (int64_t) (i * 1024);
            ep.data = expected_ext[i].data();
            ep.bytes = expected_ext[i].size();
            REQUIRE(arena.put_extent(ep, err) == KvSsdPutStatus::Written);
        }
        for (size_t i = 0; i < 10; ++i) {
            expected_rec[i] = make_pattern(8000 + i * 211, 2000 + i);
            KvSsdRecordPut rp;
            rp.kind = KvSsdRecordKind::Conversation;
            rp.key = 0x6000 + i;
            rp.data = expected_rec[i].data();
            rp.bytes = expected_rec[i].size();
            rp.ref_extents = {0x5000 + i * 2, 0x5000 + i * 2 + 1};
            REQUIRE(arena.put_record(rp, err) == KvSsdPutStatus::Written);
        }
        // Drop a few records and re-put one to exercise drops + replacements across wraps.
        REQUIRE(arena.drop_record(0x6000, err));
        REQUIRE(arena.drop_record(0x6001, err));
        expected_rec[2] = make_pattern(9500, 2999);
        {
            KvSsdRecordPut rp;
            rp.kind = KvSsdRecordKind::Conversation;
            rp.key = 0x6002;
            rp.data = expected_rec[2].data();
            rp.bytes = expected_rec[2].size();
            rp.ref_extents = {0x5004, 0x5005};
            REQUIRE(arena.put_record(rp, err) == KvSsdPutStatus::Written);
        }

        const auto st = arena.stats();
        CHECK(st.snapshots_written >= 3);
        CHECK(st.journal_seq >= 25);
        arena.close();
    }

    // Reopen and verify complete index & byte-exact content.
    KvSsdArena arena;
    KvSsdArenaOptions ro;
    ro.io_rate_bytes_per_s = 0;
    ro.max_bytes_per_day = 0;
    ro.extent_cells = 0;
    std::string err;
    REQUIRE(arena.open(f.path, ro, err) == KvSsdOpenStatus::Ok);
    CHECK(!arena.has_record(0x6000));
    CHECK(!arena.has_record(0x6001));
    CHECK(!arena.has_extent(0x5000));
    CHECK(!arena.has_extent(0x5003));
    for (size_t i = 2; i < 10; ++i) {
        CHECK(arena.has_record(0x6000 + i));
        std::vector<uint8_t> got;
        REQUIRE(arena.read_record(0x6000 + i, got, nullptr, err));
        CHECK(got == expected_rec[i]);
    }
    for (size_t i = 4; i < 20; ++i) {
        CHECK(arena.has_extent(0x5000 + i));
        std::vector<uint8_t> got;
        REQUIRE(arena.read_extent(0x5000 + i, got, nullptr, err));
        CHECK(got == expected_ext[i]);
    }
    arena.close();
}

// ------------------------------------------------------------------------------------------------ 5. Exact TBW accounting

void test_tbw_exact_accounting() {
    ScopedFile f(unique_path("tbw"));
    constexpr uint64_t kArena = 4ull << 20;
    constexpr uint64_t kUnit = 128ull << 10;   // 124 KiB payload capacity per unit
    auto opts = fast_create_opts(kArena, kUnit, 64ull << 10);

    uint64_t exp_init = kArena;
    uint64_t exp_ext = 0;
    uint64_t exp_rec = 0;
    uint64_t exp_jrn = 2 * kKvSsdPageBytes;   // SB A + SB B on create
    uint64_t exp_read = 0;

    {
        KvSsdArena arena;
        std::string err;
        REQUIRE(arena.open(f.path, opts, err) == KvSsdOpenStatus::Ok);

        auto st = arena.stats();
        CHECK(st.written_init == exp_init);
        CHECK(st.written_extent == exp_ext);
        CHECK(st.written_record == exp_rec);
        CHECK(st.written_journal == exp_jrn);

        // Extent 1: 20 KiB (aligned) -> 4096 + 20480 = 24576 B; 1 journal page = 4096 B
        auto d1 = make_pattern(20480, 3001);
        KvSsdExtentPut e1;
        e1.key = 0x7001;
        e1.data = d1.data();
        e1.bytes = d1.size();
        REQUIRE(arena.put_extent(e1, err) == KvSsdPutStatus::Written);
        exp_ext += 4096 + 20480;
        exp_jrn += 4096;

        // Extent 2: 5000 B (rounds up to 8192 B) -> 4096 + 8192 = 12288 B; 1 journal page = 4096 B
        auto d2 = make_pattern(5000, 3002);
        KvSsdExtentPut e2;
        e2.key = 0x7002;
        e2.data = d2.data();
        e2.bytes = d2.size();
        REQUIRE(arena.put_extent(e2, err) == KvSsdPutStatus::Written);
        exp_ext += 4096 + 8192;
        exp_jrn += 4096;

        // Record spanning 2 units: 150 KiB = 124 KiB (126976) + 26 KiB (26624 -> rounds to 28672)
        // Chunk 0 write = 4096 + 126976 = 131072; Chunk 1 write = 4096 + 28672 = 32768
        auto rd = make_pattern(150 * 1024, 3003);
        KvSsdRecordPut r1;
        r1.kind = KvSsdRecordKind::State;
        r1.key = 0x7100;
        r1.data = rd.data();
        r1.bytes = rd.size();
        REQUIRE(arena.put_record(r1, err) == KvSsdPutStatus::Written);
        exp_rec += (4096 + 126976) + (4096 + 28672);
        exp_jrn += 4096;

        // Deduped extent -> 0 bytes written in every category
        CHECK(arena.put_extent(e1, err) == KvSsdPutStatus::Deduped);

        st = arena.stats();
        CHECK(st.written_init == exp_init);
        CHECK(st.written_extent == exp_ext);
        CHECK(st.written_record == exp_rec);
        CHECK(st.written_journal == exp_jrn);
        CHECK(st.written_total() == exp_init + exp_ext + exp_rec + exp_jrn);

        // Read extent 1 -> 24576 read bytes
        std::vector<uint8_t> got;
        REQUIRE(arena.read_extent(0x7001, got, nullptr, err));
        exp_read += 4096 + 20480;
        CHECK(arena.stats().read_bytes == exp_read);

        arena.close();
        exp_jrn += 4096;   // clean close flushes dirty superblock
    }

    // Reopen and verify every single TBW & read counter persisted bit-exact.
    {
        KvSsdArena arena;
        KvSsdArenaOptions ro;
        ro.io_rate_bytes_per_s = 0;
        ro.max_bytes_per_day = 0;
        ro.extent_cells = 0;
        std::string err;
        REQUIRE(arena.open(f.path, ro, err) == KvSsdOpenStatus::Ok);
        const auto st = arena.stats();
        CHECK(st.written_init == exp_init);
        CHECK(st.written_extent == exp_ext);
        CHECK(st.written_record == exp_rec);
        CHECK(st.written_journal == exp_jrn);
        CHECK(st.read_bytes == exp_read);
        arena.close();
    }
}

// ------------------------------------------------------------------------------------------------ 6. Daily budget + clock

void test_daily_budget_and_clock() {
    ScopedFile f(unique_path("budget"));
    std::atomic<int64_t> fake_now{1700000000};

    auto opts = fast_create_opts(4ull << 20, 128ull << 10, 64ull << 10);
    opts.max_bytes_per_day = 200ull << 10;   // 200 KiB daily cap
    opts.clock_fn = [&] { return fake_now.load(); };

    const auto d1 = make_pattern(64 * 1024, 4001);
    const auto d2 = make_pattern(64 * 1024, 4002);
    const auto d3 = make_pattern(64 * 1024, 4003);

    {
        KvSsdArena arena;
        std::string err;
        REQUIRE(arena.open(f.path, opts, err) == KvSsdOpenStatus::Ok);

        // Each 64 KiB extent costs 68 KiB (extent) + 4 KiB (journal) = 72 KiB.
        KvSsdExtentPut e1; e1.key = 1; e1.data = d1.data(); e1.bytes = d1.size();
        KvSsdExtentPut e2; e2.key = 2; e2.data = d2.data(); e2.bytes = d2.size();
        KvSsdExtentPut e3; e3.key = 3; e3.data = d3.data(); e3.bytes = d3.size();

        REQUIRE(arena.put_extent(e1, err) == KvSsdPutStatus::Written);   // 72 KiB
        REQUIRE(arena.put_extent(e2, err) == KvSsdPutStatus::Written);   // 144 KiB
        // Third put needs 72 KiB -> 216 KiB > 200 KiB -> refused!
        CHECK(arena.put_extent(e3, err) == KvSsdPutStatus::BudgetExceeded);
        CHECK(arena.stats().cap_refusals == 1);
        CHECK(!arena.has_extent(3));

        // Reads MUST continue working even when write budget is full!
        std::vector<uint8_t> got;
        REQUIRE(arena.read_extent(1, got, nullptr, err));
        CHECK(got == d1);
        REQUIRE(arena.read_extent(2, got, nullptr, err));
        CHECK(got == d2);

        // Deduped write-once extent (0 bytes) MUST still succeed!
        CHECK(arena.put_extent(e1, err) == KvSsdPutStatus::Deduped);

        // Advance +12 hours: still within rolling 24h window -> still refused.
        fake_now += 12 * 3600;
        CHECK(arena.put_extent(e3, err) == KvSsdPutStatus::BudgetExceeded);
        CHECK(arena.stats().cap_refusals == 2);
        arena.close();
    }

    // Reopen at +12 hours: rolling 24h usage survived close/reopen -> still refused!
    {
        KvSsdArena arena;
        KvSsdArenaOptions ro;
        ro.max_bytes_per_day = opts.max_bytes_per_day;
        ro.io_rate_bytes_per_s = 0;
        ro.extent_cells = 0;
        ro.clock_fn = [&] { return fake_now.load(); };
        std::string err;
        REQUIRE(arena.open(f.path, ro, err) == KvSsdOpenStatus::Ok);

        KvSsdExtentPut e3; e3.key = 3; e3.data = d3.data(); e3.bytes = d3.size();
        CHECK(arena.put_extent(e3, err) == KvSsdPutStatus::BudgetExceeded);
        CHECK(arena.stats().day_bytes >= 144ull << 10);

        // Advance +13 more hours (total +25h past e1/e2, +13h past the 4 KiB close() superblock):
        // the 144 KiB from t=0 rolled out of the 24h window, leaving only the 4 KiB close() SB from t=+12h!
        fake_now += 13 * 3600;
        CHECK(arena.stats().day_bytes == kKvSsdPageBytes);
        REQUIRE(arena.put_extent(e3, err) == KvSsdPutStatus::Written);
        CHECK(arena.has_extent(3));
        std::vector<uint8_t> got;
        REQUIRE(arena.read_extent(3, got, nullptr, err));
        CHECK(got == d3);

        // Advance another +25h past all writes: entire 24h window rolls to 0.
        fake_now += 25 * 3600;
        CHECK(arena.stats().day_bytes == 0);
        arena.close();
    }
}

// ------------------------------------------------------------------------------------------------ 7. Lock conflict & resolve_path

void test_lock_conflict_and_resolve_path() {
    ScopedDir dir(unique_path("lockdir", ""));
    const std::string id_hex = KvSsdArena::format_identity_hex(0xdeadbeefcafebabeull);
    const std::string p0 = KvSsdArena::resolve_path(dir.path, id_hex);
    CHECK(p0 == dir.path + "/" + id_hex + ".bka");

    auto opts = fast_create_opts(2ull << 20, 64ull << 10, 32ull << 10);
    opts.identity = 0xdeadbeefcafebabeull;

    {
        KvSsdArena a1;
        std::string err;
        REQUIRE(a1.open(p0, opts, err) == KvSsdOpenStatus::Ok);

        // Same-process second open must fail with Locked!
        KvSsdArena a2;
        KvSsdArenaOptions ro;
        ro.io_rate_bytes_per_s = 0;
        ro.extent_cells = 0;
        CHECK(a2.open(p0, ro, err) == KvSsdOpenStatus::Locked);

        // resolve_path must fall back to -1.bka!
        const std::string p1 = KvSsdArena::resolve_path(dir.path, id_hex);
        CHECK(p1 == dir.path + "/" + id_hex + "-1.bka");

        // Open -1.bka -> resolve_path must fall back to -2.bka!
        REQUIRE(a2.open(p1, opts, err) == KvSsdOpenStatus::Ok);
        const std::string p2 = KvSsdArena::resolve_path(dir.path, id_hex);
        CHECK(p2 == dir.path + "/" + id_hex + "-2.bka");

        a2.close();
        a1.close();
    }

#if !defined(_WIN32)
    // Cross-process lock conflict via fork() (0 background threads open in parent when forking).
    int ready_pipe[2] = {-1, -1};
    int stop_pipe[2] = {-1, -1};
    REQUIRE(::pipe(ready_pipe) == 0);
    REQUIRE(::pipe(stop_pipe) == 0);

    const pid_t pid = ::fork();
    REQUIRE(pid >= 0);
    if (pid == 0) {
        ::close(ready_pipe[0]);
        ::close(stop_pipe[1]);
        KvSsdArena child;
        KvSsdArenaOptions co;
        co.io_rate_bytes_per_s = 0;
        co.extent_cells = 0;
        std::string cerr;
        const char ok_byte = (child.open(p0, co, cerr) == KvSsdOpenStatus::Ok) ? '1' : '0';
        const ssize_t wr = ::write(ready_pipe[1], &ok_byte, 1);
        char b = 0;
        const ssize_t rd = ::read(stop_pipe[0], &b, 1);
        child.close();
        ::close(ready_pipe[1]);
        ::close(stop_pipe[0]);
        _exit((ok_byte == '1' && wr == 1 && rd == 1) ? 0 : 1);
    }
    ::close(ready_pipe[1]);
    ::close(stop_pipe[0]);

    char child_ready = 0;
    REQUIRE(::read(ready_pipe[0], &child_ready, 1) == 1 && child_ready == '1');
    {
        KvSsdArena parent_try;
        KvSsdArenaOptions po;
        po.io_rate_bytes_per_s = 0;
        po.extent_cells = 0;
        std::string err;
        CHECK(parent_try.open(p0, po, err) == KvSsdOpenStatus::Locked);
        CHECK(KvSsdArena::resolve_path(dir.path, id_hex) == dir.path + "/" + id_hex + "-1.bka");
    }
    const char go = 'x';
    REQUIRE(::write(stop_pipe[1], &go, 1) == 1);
    ::close(ready_pipe[0]);
    ::close(stop_pipe[1]);
    int cst = 0;
    REQUIRE(::waitpid(pid, &cst, 0) == pid);
    CHECK(WIFEXITED(cst) && WEXITSTATUS(cst) == 0);

    // After child exits, lock is released and parent opens cleanly.
    {
        KvSsdArena parent_ok;
        KvSsdArenaOptions po;
        po.io_rate_bytes_per_s = 0;
        po.extent_cells = 0;
        std::string err;
        CHECK(parent_ok.open(p0, po, err) == KvSsdOpenStatus::Ok);
        parent_ok.close();
    }
#endif
}

// ------------------------------------------------------------------------------------------------ 8. Refcount + LRU + reuse

void test_refcount_lru_eviction_and_reuse() {
    ScopedFile f(unique_path("lru"));
    // Exact layout with 6 units of 64 KiB:
    // SB(8 KiB) + Journal(32 KiB) + SnapA(16 KiB) + SnapB(16 KiB) = 72 KiB; + 6 * 64 KiB (384 KiB) = 456 KiB.
    constexpr uint64_t kUnit = 64ull << 10;
    constexpr uint64_t kJrn = 32ull << 10;
    constexpr uint64_t kSnap = 16ull << 10;
    constexpr uint64_t kArena = 2 * kKvSsdPageBytes + kJrn + 2 * kSnap + 6 * kUnit;

    auto opts = fast_create_opts(kArena, kUnit, kJrn);
    opts.snapshot_bytes = kSnap;

    KvSsdArena arena;
    std::string err;
    REQUIRE(arena.open(f.path, opts, err) == KvSsdOpenStatus::Ok);
    REQUIRE(arena.n_units() == 6);

    const auto d_shared = make_pattern(20000, 5001);
    const auto d_a = make_pattern(20000, 5002);
    const auto d_b = make_pattern(20000, 5003);
    const auto rec_a = make_pattern(10000, 5010);
    const auto rec_b = make_pattern(10000, 5011);
    const auto rec_c = make_pattern(80000, 5012);   // > 60 KiB -> needs 2 units!
    const auto rec_d = make_pattern(80000, 5013);   // needs 2 units!

    // Fill 5 of 6 units: shared extent + ext_a + ext_b + conv_A + conv_B.
    {
        KvSsdBatch b;
        KvSsdExtentPut es; es.key = 10; es.data = d_shared.data(); es.bytes = d_shared.size();
        KvSsdExtentPut ea; ea.key = 11; ea.data = d_a.data(); ea.bytes = d_a.size();
        KvSsdExtentPut eb; eb.key = 12; eb.data = d_b.data(); eb.bytes = d_b.size();
        b.extents = {es, ea, eb};

        KvSsdRecordPut ra;
        ra.kind = KvSsdRecordKind::Conversation;
        ra.key = 100;
        ra.data = rec_a.data();
        ra.bytes = rec_a.size();
        ra.ref_extents = {10, 11};

        KvSsdRecordPut rb;
        rb.kind = KvSsdRecordKind::Conversation;
        rb.key = 101;
        rb.data = rec_b.data();
        rb.bytes = rec_b.size();
        rb.ref_extents = {10, 12};

        b.records = {ra, rb};
        REQUIRE(arena.commit_batch(b).status == KvSsdPutStatus::Written);
    }

    CHECK(arena.stats().free_units == 1);
    KvSsdExtentInfo sinfo;
    REQUIRE(arena.get_extent_info(10, sinfo));
    CHECK(sinfo.refcount == 2);

    // Put conv_C (needs 2 units, only 1 free) -> must evict oldest LRU conv_A (frees conv_A + ext_a = 2 units),
    // keeping shared extent 10 alive with refcount == 1!
    {
        KvSsdRecordPut rc;
        rc.kind = KvSsdRecordKind::Conversation;
        rc.key = 102;
        rc.data = rec_c.data();
        rc.bytes = rec_c.size();
        REQUIRE(arena.put_record(rc, err) == KvSsdPutStatus::Written);
    }
    CHECK(!arena.has_record(100));   // conv_A evicted
    CHECK(!arena.has_extent(11));    // ext_a freed
    CHECK(arena.has_extent(10));     // ext_shared preserved!
    REQUIRE(arena.get_extent_info(10, sinfo));
    CHECK(sinfo.refcount == 1);
    CHECK(arena.has_record(101));    // conv_B intact
    CHECK(arena.has_record(102));    // conv_C written reusing freed units
    CHECK(arena.stats().free_units == 1);
    CHECK(arena.stats().evicted_records == 1);

    std::vector<uint8_t> got;
    REQUIRE(arena.read_extent(10, got, nullptr, err));
    CHECK(got == d_shared);
    REQUIRE(arena.read_record(102, got, nullptr, err));
    CHECK(got == rec_c);

    // Touch conv_C so conv_B is now oldest LRU, then put conv_D (needs 2 units) -> evicts conv_B, freeing conv_B,
    // ext_b AND ext_shared (refcount 1 -> 0), so units are reused!
    CHECK(arena.touch_record(102));
    {
        KvSsdRecordPut rd;
        rd.kind = KvSsdRecordKind::Conversation;
        rd.key = 103;
        rd.data = rec_d.data();
        rd.bytes = rec_d.size();
        REQUIRE(arena.put_record(rd, err) == KvSsdPutStatus::Written);
    }
    CHECK(!arena.has_record(101));   // conv_B evicted
    CHECK(!arena.has_extent(12));    // ext_b freed
    CHECK(!arena.has_extent(10));    // ext_shared now freed!
    CHECK(arena.has_record(102));
    CHECK(arena.has_record(103));
    CHECK(arena.stats().free_units == 2);   // 6 - 2(conv_C) - 2(conv_D) = 2

    // Atomic replacement of conv_D with new payload.
    const auto rec_d2 = make_pattern(70000, 5099);
    {
        KvSsdRecordPut rd2;
        rd2.kind = KvSsdRecordKind::Conversation;
        rd2.key = 103;
        rd2.data = rec_d2.data();
        rd2.bytes = rec_d2.size();
        REQUIRE(arena.put_record(rd2, err) == KvSsdPutStatus::Written);
    }
    REQUIRE(arena.read_record(103, got, nullptr, err));
    CHECK(got == rec_d2);
    CHECK(arena.stats().free_units == 2);

    arena.close();
}

// ------------------------------------------------------------------------------------------------ 9. Fail-closed checks

void test_fail_closed_checks() {
    // 9a. Wrong format version -> UnsupportedVersion
    {
        ScopedFile f(unique_path("badver"));
        auto opts = fast_create_opts(2ull << 20, 64ull << 10, 32ull << 10);
        KvSsdArena arena;
        std::string err;
        REQUIRE(arena.open(f.path, opts, err) == KvSsdOpenStatus::Ok);
        arena.close();

        // Patch version = 99 in both Superblock A and B and recompute CRC64.
        for (int s = 0; s < 2; ++s) {
            auto pg = read_file_bytes(f.path, (uint64_t) s * kKvSsdPageBytes, kKvSsdPageBytes);
            const uint32_t bad_ver = 99;
            std::memcpy(pg.data() + 8, &bad_ver, 4);
            const uint64_t crc = kv_ssd_crc64(pg.data(), kKvSsdPageBytes - 8, 0);
            std::memcpy(pg.data() + kKvSsdPageBytes - 8, &crc, 8);
            patch_file_bytes(f.path, (uint64_t) s * kKvSsdPageBytes, pg.data(), pg.size());
        }

        KvSsdArenaOptions ro;
        ro.io_rate_bytes_per_s = 0;
        ro.extent_cells = 0;
        CHECK(arena.open(f.path, ro, err) == KvSsdOpenStatus::UnsupportedVersion);
    }

    // 9b & 9c. Size mismatch & Layout mismatch
    {
        ScopedFile f(unique_path("mismatch"));
        constexpr uint64_t kArena = 2ull << 20;
        auto opts = fast_create_opts(kArena, 64ull << 10, 32ull << 10);
        KvSsdArena arena;
        std::string err;
        REQUIRE(arena.open(f.path, opts, err) == KvSsdOpenStatus::Ok);
        arena.close();

        KvSsdArenaOptions ro;
        ro.arena_bytes = 4ull << 20;   // wrong size!
        ro.io_rate_bytes_per_s = 0;
        ro.extent_cells = 0;
        CHECK(arena.open(f.path, ro, err) == KvSsdOpenStatus::SizeMismatch);
        // Verify file was NOT resized.
        uint64_t fsz = 0;
        REQUIRE(basalt::platform::file_size(f.path, fsz));
        CHECK(fsz == kArena);

        ro.arena_bytes = kArena;
        ro.unit_bytes = 128ull << 10;   // wrong unit_bytes!
        CHECK(arena.open(f.path, ro, err) == KvSsdOpenStatus::LayoutMismatch);

        ro.unit_bytes = 64ull << 10;
        ro.extent_cells = 512;          // wrong extent_cells!
        CHECK(arena.open(f.path, ro, err) == KvSsdOpenStatus::LayoutMismatch);
    }

    // 9d. Sparse / ftruncate file rejected by FIEMAP
#if defined(__linux__)
    {
        ScopedFile f(unique_path("sparse"));
        const int fd = ::open(f.path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        REQUIRE(fd >= 0);
        REQUIRE(::ftruncate(fd, 2ll << 20) == 0);
        ::close(fd);

        KvSsdArena arena;
        KvSsdArenaOptions ro;
        ro.arena_bytes = 2ull << 20;
        ro.io_rate_bytes_per_s = 0;
        ro.extent_cells = 0;
        std::string err;
        const auto st = arena.open(f.path, ro, err);
        CHECK(st == KvSsdOpenStatus::NotPreallocated || st == KvSsdOpenStatus::Corrupt);
    }
#endif

    // 9e. Corrupted payload bytes in an extent -> read_extent returns false, drops extent & referencing record, frees units!
    {
        ScopedFile f(unique_path("corruptdata"));
        constexpr uint64_t kUnit = 64ull << 10;
        auto opts = fast_create_opts(2ull << 20, kUnit, 32ull << 10);
        uint32_t ext_unit = 0;
        uint64_t data_off = 0;
        uint32_t total_units = 0;

        {
            KvSsdArena arena;
            std::string err;
            REQUIRE(arena.open(f.path, opts, err) == KvSsdOpenStatus::Ok);
            total_units = arena.n_units();

            auto d = make_pattern(16384, 6001);
            auto rc_d = make_pattern(4096, 6002);
            KvSsdBatch b;
            KvSsdExtentPut ep; ep.key = 0x8001; ep.data = d.data(); ep.bytes = d.size();
            b.extents.push_back(ep);
            KvSsdRecordPut rp; rp.kind = KvSsdRecordKind::Conversation; rp.key = 0x8100;
            rp.data = rc_d.data(); rp.bytes = rc_d.size(); rp.ref_extents = {0x8001};
            b.records.push_back(rp);
            REQUIRE(arena.commit_batch(b).status == KvSsdPutStatus::Written);

            KvSsdExtentInfo ei;
            REQUIRE(arena.get_extent_info(0x8001, ei));
            ext_unit = ei.unit;
            arena.close();

            // Read data_off directly from Superblock A (offset 88 in SuperblockPage).
            auto sb_bytes = read_file_bytes(f.path, 0, kKvSsdPageBytes);
            std::memcpy(&data_off, sb_bytes.data() + 88, 8);
        }

        // Flip 1 byte in the extent payload on disk!
        const uint64_t corrupt_off = data_off + (uint64_t) ext_unit * kUnit + kKvSsdPageBytes + 123;
        auto b1 = read_file_bytes(f.path, corrupt_off, 1);
        b1[0] ^= 0xFFu;
        patch_file_bytes(f.path, corrupt_off, b1.data(), 1);

        KvSsdArena arena;
        KvSsdArenaOptions ro;
        ro.io_rate_bytes_per_s = 0;
        ro.extent_cells = 0;
        std::string err;
        REQUIRE(arena.open(f.path, ro, err) == KvSsdOpenStatus::Ok);
        CHECK(arena.has_extent(0x8001));
        CHECK(arena.has_record(0x8100));

        std::vector<uint8_t> got;
        CHECK(!arena.read_extent(0x8001, got, nullptr, err));
        CHECK(!arena.has_extent(0x8001));
        CHECK(!arena.has_record(0x8100));                   // referencing record dropped fail-closed!
        CHECK(arena.stats().free_units == total_units);     // all units freed!
        CHECK(arena.stats().corrupt_drops == 1);
        arena.close();

        // Reopen: drop must remain durable!
        REQUIRE(arena.open(f.path, ro, err) == KvSsdOpenStatus::Ok);
        CHECK(!arena.has_extent(0x8001));
        CHECK(!arena.has_record(0x8100));
        CHECK(arena.stats().free_units == total_units);
        arena.close();
    }

    // 9f. Read-only permissions -> ReadOnly (skip if running as root)
#if !defined(_WIN32)
    if (::geteuid() != 0) {
        ScopedFile f(unique_path("ro"));
        auto opts = fast_create_opts(2ull << 20, 64ull << 10, 32ull << 10);
        KvSsdArena arena;
        std::string err;
        REQUIRE(arena.open(f.path, opts, err) == KvSsdOpenStatus::Ok);
        arena.close();

        REQUIRE(::chmod(f.path.c_str(), 0444) == 0);
        KvSsdArenaOptions ro;
        ro.io_rate_bytes_per_s = 0;
        ro.extent_cells = 0;
        CHECK(arena.open(f.path, ro, err) == KvSsdOpenStatus::ReadOnly);
    }
#endif
}

// ------------------------------------------------------------------------------------------------ 10. Token-bucket rate limit

void test_token_bucket_rate_limit() {
    ScopedFile f(unique_path("ratelimit"));
    // 12 MiB arena with 1 MiB units -> 10+ units available.
    constexpr uint64_t kUnit = 1ull << 20;
    constexpr uint64_t kArena = 12ull << 20;
    auto opts = fast_create_opts(kArena, kUnit, 64ull << 10);

    KvSsdArena arena;
    std::string err;
    REQUIRE(arena.open(f.path, opts, err) == KvSsdOpenStatus::Ok);

    // 32 MiB/s with 1 MiB burst -> writing 8 MiB needs >= 7/32 s = 218.75 ms.
    arena.set_io_rate(32ull << 20, 1ull << 20);
    const auto payload = make_pattern(kUnit - kKvSsdPageBytes, 7001);

    const auto t0 = std::chrono::steady_clock::now();
    for (uint64_t i = 0; i < 8; ++i) {
        KvSsdExtentPut ep;
        ep.key = 0xa000 + i;
        ep.data = payload.data();
        ep.bytes = payload.size();
        REQUIRE(arena.put_extent(ep, err) == KvSsdPutStatus::Written);
    }
    const double write_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(write_ms >= 150.0);

    // Reading 8 MiB at 32 MiB/s with 1 MiB burst must also be throttled >= 150 ms.
    arena.set_io_rate(32ull << 20, 1ull << 20);
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<uint8_t> got;
    for (uint64_t i = 0; i < 8; ++i) {
        REQUIRE(arena.read_extent(0xa000 + i, got, nullptr, err));
        CHECK(got.size() == payload.size());
    }
    const double read_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    CHECK(read_ms >= 150.0);

    arena.close();
}

}  // namespace

int main() {
    try {
        test_hashes_and_paths();
        test_volume_headroom();
        test_create_prealloc_fiemap_reopen();
        test_write_once_and_strict_death();
        test_crash_replay();
        test_snapshot_ab_and_ring_wrap();
        test_tbw_exact_accounting();
        test_daily_budget_and_clock();
        test_lock_conflict_and_resolve_path();
        test_refcount_lru_eviction_and_reuse();
        test_fail_closed_checks();
        test_token_bucket_rate_limit();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "kv_ssd_arena_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("kv_ssd_arena_test: all passed\n");
    return 0;
}
