// include/basalt/core/kv_ssd_arena.hpp - preallocated, write-once NVMe extent arena for Tier-3 KV storage.
//
// A KvSsdArena manages one fixed-size, preallocated and zero-filled file (`*.bka`, little-endian, platform-neutral)
// divided into:
//   - Superblock A (0x0000, 4 KiB) and Superblock B (0x1000, 4 KiB), written alternately with monotonic generation
//     and CRC-64-XZ, holding geometry, active snapshot pointer, exact lifetime TBW counters and a rolling 24h budget.
//   - Journal ring (`journal_off`, default 64 MiB) of 4 KiB CRC-checked pages carrying multi-page atomic transactions
//     (EXTENT_SEALED, RECORD_PUT, UNIT_FREED, RECORD_DROP, SNAPSHOT).
//   - Index Snapshot A and B (`snapshot_off[0..1]`), written alternately once journal occupancy reaches 75% (or
//     before ring wrap), allowing bounded startup replay.
//   - Uniform data units (`n_units` x `unit_bytes` U, 4K-aligned, 1-MiB grid recommended in production):
//       * Extents: strictly write-once, 1 unit each (4 KiB header + 4K-aligned payload or multi-segment payload).
//       * Records (Conversation / State): 1..K units (scatter list), atomically replaceable, with reference counts
//         over referenced extents and state records plus LRU eviction. No PUNCH_HOLE or TRIM is ever issued.
//
// All writes run through a dedicated writer thread over basalt::platform::DirectFile (O_DIRECT + kernel AIO / IOCP)
// with bounded in-flight bytes (`writer_cap_bytes`), shared read/write token-bucket rate limiting (`io_rate_bytes_per_s`),
// crash-consistent commit ordering (data PWRITEV -> fdatasync -> journal PWRITEV -> fdatasync), and a sync-write
// detector backed by DirectFile::write_timing().
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {

inline constexpr uint32_t kKvSsdArenaVersion = 1;
inline constexpr uint32_t kKvSsdPageBytes = 4096;
inline constexpr uint32_t kKvSsdDefaultExtentCells = 1024;
inline constexpr uint64_t kKvSsdDefaultJournalBytes = 64ull << 20;                    // 64 MiB
inline constexpr uint64_t kKvSsdDefaultMaxBytesPerDay = 32ull * 1000 * 1000 * 1000;   // 32 GB
inline constexpr uint64_t kKvSsdDefaultIoRateBytesPerSec = 1000ull * 1000 * 1000;     // 1.0 GB/s (P1-3)
inline constexpr uint64_t kKvSsdDefaultIoBurstBytes = 16ull << 20;                    // 16 MiB
inline constexpr uint64_t kKvSsdDefaultWriterCapBytes = 64ull << 20;                  // 64 MiB
inline constexpr uint32_t kKvSsdMaxExtentSegments = 128;

/// 64-bit hash (XXH64 rounds, matching conversation_store_hash) for payload integrity and content checks.
uint64_t kv_ssd_xxh64(const void* data, size_t n, uint64_t seed = 0);

/// Standard CRC-64-XZ (ECMA-182 reflected) for on-disk metadata integrity (superblock, journal, snapshot, headers).
uint64_t kv_ssd_crc64(const void* data, size_t n, uint64_t seed = 0);

enum class KvSsdOpenStatus : uint32_t {
    Ok = 0,
    InvalidArgs,
    NotFound,
    Locked,
    ReadOnly,
    SizeMismatch,
    UnsupportedVersion,
    LayoutMismatch,
    NotPreallocated,
    Corrupt,
    IoError,
};

const char* kv_ssd_open_status_name(KvSsdOpenStatus s);

enum class KvSsdPutStatus : uint32_t {
    Written = 0,       ///< newly written and durably committed
    Deduped,           ///< extent already present with identical content hash (0 bytes written)
    LineageMismatch,   ///< extent already present with different content hash (0 bytes written, write-once preserved)
    BudgetExceeded,    ///< rolling 24h TBW budget reached (0 bytes written)
    NoSpace,           ///< payload exceeds unit capacity or arena cannot free enough units
    InvalidArgs,
    IoError,
    NotOpen,
};

inline bool kv_ssd_put_ok(KvSsdPutStatus s) {
    return s == KvSsdPutStatus::Written || s == KvSsdPutStatus::Deduped || s == KvSsdPutStatus::LineageMismatch;
}

enum class KvSsdRecordKind : uint32_t {
    Conversation = 1,
    State = 2,
};

struct KvSsdArenaOptions {
    uint64_t arena_bytes = 0;          ///< required on create; on existing file: 0 = read from superblock, >0 = must match
    uint64_t unit_bytes = 0;           ///< uniform unit size U (multiple of 4096; on existing: 0 = read from superblock)
    uint32_t extent_cells = kKvSsdDefaultExtentCells;   ///< E (0 = accept superblock value on existing file)
    uint64_t identity = 0;             ///< model+config identity (0 = wildcard)
    uint64_t journal_bytes = 0;        ///< ring size on create (0 = auto: min(64 MiB, arena/16), >= 16 KiB)
    uint64_t snapshot_bytes = 0;       ///< per-slot snapshot size on create (0 = auto from n_units)
    uint64_t max_bytes_per_day = kKvSsdDefaultMaxBytesPerDay;         ///< rolling 24h write budget (0 = unlimited)
    uint64_t io_rate_bytes_per_s = kKvSsdDefaultIoRateBytesPerSec;    ///< shared read/write token bucket (0 = unlimited)
    uint64_t io_burst_bytes = kKvSsdDefaultIoBurstBytes;              ///< token-bucket burst size (0 = auto)
    uint64_t writer_cap_bytes = kKvSsdDefaultWriterCapBytes;          ///< max in-flight write bytes on writer thread
    int      io_qd = 0;                ///< DirectFile queue depth (0 = default 64, or 1..256)
    bool     create = false;           ///< create and zero-fill if missing (existing file is never resized/overwritten)
    bool     strict = false;           ///< test mode: std::abort() on any write attempt for an already-present extent
    bool     probe_on_open = false;    ///< optionally run sequential read bandwidth probe at open
    bool auto_size = false;           ///< size a missing arena from available volume space
    std::function<uint64_t(const std::string&)> space_fn;  ///< injectable available bytes
    std::function<int64_t()> clock_fn; ///< injectable Unix-seconds clock (empty = std::chrono::system_clock)
};

/// One payload segment of an extent (supports both generic blobs in S3 and 4K-aligned layer-major segments in S6).
struct KvSsdExtentSegment {
    const void* data = nullptr;
    size_t      bytes = 0;
    bool        align_next_4k = false; ///< zero-pad end of segment to 4 KiB so the next segment starts 4K-aligned
};

struct KvSsdExtentPut {
    uint64_t key = 0;
    uint64_t identity = 0;             ///< 0 uses the arena's identity
    uint64_t geom_hash = 0;
    int64_t  cells_from = 0;
    uint32_t n_cells = 0;              ///< 0 uses the arena's extent_cells
    uint32_t flags = 0;
    uint64_t lineage = 0;
    uint64_t user_meta[4] = {0, 0, 0, 0};
    /// Single contiguous payload (`data`, `bytes`), or multi-segment payload when `segments` is non-empty.
    const void* data = nullptr;
    size_t      bytes = 0;
    std::vector<KvSsdExtentSegment> segments;
    /// Optional caller hint that this extent was already known CLEAN on NVMe (triggers std::abort() in strict mode).
    bool expect_clean_violation = false;
};

struct KvSsdRecordPut {
    KvSsdRecordKind kind = KvSsdRecordKind::Conversation;
    uint64_t key = 0;
    uint64_t identity = 0;             ///< 0 uses the arena's identity
    uint32_t flags = 0;
    uint64_t user_meta[4] = {0, 0, 0, 0};
    const void* data = nullptr;
    size_t      bytes = 0;
    std::vector<uint64_t> ref_extents; ///< sealed extent keys referenced by this record (bumps refcount)
    std::vector<uint64_t> ref_states;  ///< state record keys referenced by this record (bumps refcount)
};

/// One atomic park batch: all new extents and records are written in one data phase + fdatasync, then committed in
/// one atomic journal transaction + fdatasync.
struct KvSsdBatch {
    std::vector<KvSsdExtentPut> extents;
    std::vector<KvSsdRecordPut> records;
};

struct KvSsdBatchResult {
    KvSsdPutStatus status = KvSsdPutStatus::Written;
    std::vector<KvSsdPutStatus> extent_statuses;
    std::vector<KvSsdPutStatus> record_statuses;
    uint64_t bytes_written_extent = 0;
    uint64_t bytes_written_record = 0;
    uint64_t bytes_written_journal = 0;
    std::string error;
};

struct KvSsdExtentInfo {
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
    uint64_t user_meta[4] = {0, 0, 0, 0}; ///< populated on read_extent / read_extent_into from on-disk header
};

struct KvSsdRecordInfo {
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

struct KvSsdArenaStats {
    uint64_t written_init = 0;
    uint64_t written_extent = 0;
    uint64_t written_record = 0;
    uint64_t written_journal = 0;      ///< journal pages, index snapshots, and superblock updates
    uint64_t read_bytes = 0;
    uint64_t clean_skips = 0;
    uint64_t dedupe = 0;
    uint64_t lineage_mismatch = 0;
    uint64_t cap_refusals = 0;
    uint64_t day_bytes = 0;
    uint64_t max_bytes_per_day = 0;
    uint32_t free_units = 0;
    uint32_t n_units = 0;
    uint64_t unit_bytes = 0;
    uint32_t extent_cells = 0;
    uint64_t arena_bytes = 0;
    uint64_t extent_count = 0;
    uint64_t record_count = 0;
    uint64_t conversation_count = 0;
    uint64_t state_count = 0;
    uint64_t evicted_records = 0;
    uint64_t corrupt_drops = 0;
    uint64_t snapshots_written = 0;
    uint64_t superblock_generation = 0;
    uint64_t journal_seq = 0;
    bool     writes_sync = false;
    bool     bypasses_cache = false;
    bool     uses_kernel_aio = false;
    double   submit_median_us = 0.0;
    double   nvme_read_gbps = 0.0;
    double   nvme_write_gbps = 0.0;

    uint64_t written_total() const { return written_init + written_extent + written_record + written_journal; }
};

class KvSsdArena {
public:
    KvSsdArena();
    ~KvSsdArena();
    KvSsdArena(const KvSsdArena&) = delete;
    KvSsdArena& operator=(const KvSsdArena&) = delete;

    /// Formats a 64-bit identity as 16 lowercase hex digits.
    static std::string format_identity_hex(uint64_t identity);

    /// Candidate arena file paths for `path`:
    ///   - directory: `<dir>/<identity_hex>.bka`, `<dir>/<identity_hex>-1.bka` .. `-<max_replicas>.bka`
    ///   - `.bka` file: `<base>.bka`, `<base>-1.bka` .. `-<max_replicas>.bka`
    static std::vector<std::string> candidate_paths(const std::string& path, const std::string& identity_hex,
                                                    int max_replicas = 3);

    /// Returns the first candidate path that is not currently exclusively locked, or empty if all are locked.
    static std::string resolve_path(const std::string& path, const std::string& identity_hex, int max_replicas = 3);

    /// Opens an existing preallocated arena or creates and zero-fills a new one when `opts.create` is true.
    KvSsdOpenStatus open(const std::string& path, const KvSsdArenaOptions& opts, std::string& err);

    /// Drains the writer thread, persists any dirty superblock counters, closes the file and releases the OS lock.
    void close();

    bool is_open() const;
    const std::string& path() const;

    /// Write-once extent put (routed through the dedicated writer thread).
    KvSsdPutStatus put_extent(const KvSsdExtentPut& ext, std::string& err);

    /// Record put with atomic replacement if `rec.key` already exists (routed through the dedicated writer thread).
    KvSsdPutStatus put_record(const KvSsdRecordPut& rec, std::string& err);

    /// Atomic multi-extent + multi-record park batch (1 data phase + fdatasync + 1 journal phase + fdatasync).
    KvSsdBatchResult commit_batch(const KvSsdBatch& batch);

    /// Records `count` already-sealed extents skipped on the caller's `clean_on_nvme` fast path without submitting
    /// a write (keeps `stats().clean_skips` accurate under `strict` write-once mode).
    void note_clean_skips(uint64_t count);

    /// Reads an extent into `out`, verifying header CRC64 and payload XXH64. On corruption, drops the extent (and any
    /// referencing records), frees its unit, and returns false.
    bool read_extent(uint64_t key, std::vector<uint8_t>& out, KvSsdExtentInfo* info, std::string& err);

    /// Zero-copy read of an extent's payload directly into caller-provided 4K-aligned iovecs (`sum(len) >= stored_bytes`).
    /// Verifies header CRC64 and full payload XXH64; fail-closed on mismatch.
    bool read_extent_into(uint64_t key, const platform::IoVec* payload_iov, size_t n_iov, KvSsdExtentInfo* info,
                          std::string& err);

    /// Zero-copy read of one 4K-aligned segment of an extent (e.g. a single QSA layer), verified against its per-segment
    /// XXH64 stored in the extent header; fail-closed on mismatch.
    bool read_extent_segment(uint64_t key, uint32_t segment_index, const platform::IoVec* dst_iov, size_t n_iov,
                             std::string& err);

    /// Reads a record across its 1..K units into `out`, verifying per-chunk and whole-payload XXH64; fail-closed.
    bool read_record(uint64_t key, std::vector<uint8_t>& out, KvSsdRecordInfo* info, std::string& err);

    /// Drops a record from the arena, decrementing refcounts of its extents & states and freeing unreferenced units.
    bool drop_record(uint64_t key, std::string& err);

    /// Advances a record's LRU clock (called by S3 on restore/match).
    bool touch_record(uint64_t key);

    /// Exclude a conversation and its referenced extents from LRU eviction while the handle lives.
    std::shared_ptr<void> hold_record(uint64_t key);

    /// In-memory index queries for S3 (`ConversationStore`).
    bool has_extent(uint64_t key) const;
    bool has_record(uint64_t key) const;
    bool get_extent_info(uint64_t key, KvSsdExtentInfo& out) const;
    bool get_record_info(uint64_t key, KvSsdRecordInfo& out) const;
    std::vector<KvSsdRecordInfo> list_records(KvSsdRecordKind kind) const;
    std::vector<KvSsdRecordInfo> list_all_records() const;
    std::vector<KvSsdExtentInfo> list_extents() const;

    /// Dynamically updates the shared read/write token-bucket rate (0 = unlimited; `burst_bytes == 0` keeps default).
    void set_io_rate(uint64_t bytes_per_s, uint64_t burst_bytes = 0);

    /// Sequential read bandwidth probe (up to `probe_bytes`, clamped to arena size). Updates `stats().nvme_read_gbps`.
    double probe_read_gbps(uint64_t probe_bytes = 256ull << 20);

    /// Forces an index snapshot + superblock flush through the writer thread.
    bool flush_snapshot(std::string& err);

    /// Current arena statistics and exact TBW telemetry.
    KvSsdArenaStats stats() const;

    uint64_t max_extent_payload_bytes() const;
    uint64_t max_record_chunk_bytes() const;
    uint64_t unit_bytes() const;
    uint32_t extent_cells() const;
    uint32_t n_units() const;
    uint64_t arena_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::core
