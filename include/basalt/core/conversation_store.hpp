// include/basalt/core/conversation_store.hpp - parked conversations on disk, the tier under the RAM cache.
//
// A conversation leaves the session (a switch to another one, an eviction from the RAM cache, the end of the process)
// as a SavedConversation; the store writes it to its directory and keeps an index of every conversation it may
// restore: the live tokens, the pictures in them and the checkpoint lengths.  A later prompt that starts with one of
// those prefixes reads it back cut at that prefix (the K/V up to it, the running state there, the root checkpoint)
// instead of reading the tokens again - after a restart too, since the index is rebuilt from the files.
//
// A conversation is one file for its tokens, live state and the K/V past its last whole block, plus shared files: one
// per block of K/V cells and one per checkpoint state, each named by its token prefix and its bytes.  The same
// conversation written again a few turns on writes only its new blocks and states; files no conversation refers to
// are removed.  Every name carries the identity it was written under (the model file and every setting
// that changes the state's bytes).  Reads are fail-closed: header, section table and every 1 MiB block of payload carry
// hashes, a shared file must match its name, and any mismatch drops the conversation.  The directory keeps to a byte
// budget, least recently used conversations first.
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/kv_ssd_arena.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

/// The stored-conversation format, written in every file header; a file of another format is dropped.  Change it
/// whenever the stored bytes of a conversation change: the file layouts, the snapshot layout, the K/V or GDN state
/// layout, a checkpoint state.
inline constexpr uint32_t kConversationFormat = 2;

struct ConversationStoreBuffer;

class ConversationStore {
public:
    /// Cells behind one pooled row of a K/V layer's index (before open).
    void set_row_cells(int64_t cells) { row_cells_ = cells > 0 ? cells : 1; }
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        uint64_t entry_id = 0;
    };
    struct Stats {
        size_t files = 0, written = 0, restored = 0, evicted = 0, dropped = 0;
        uint64_t bytes = 0, written_bytes = 0, read_bytes = 0;
        uint64_t whole_bytes = 0;   ///< what the written conversations hold, their shared files counted in full
    };

    struct ArenaConfig {
        std::string path;                                                 ///< DIR or explicit FILE.bka
        uint64_t arena_bytes = 0;                                         ///< 0 = open existing; >0 = create or verify exact size
        uint64_t unit_bytes = 0;                                          ///< uniform unit size U (0 = read from superblock)
        uint32_t extent_cells = kKvSsdDefaultExtentCells;                 ///< E (power of 2 in [256, 4096], default 1024)
        uint64_t max_bytes_per_day = kKvSsdDefaultMaxBytesPerDay;         ///< rolling 24h TBW budget (0 = unlimited)
        uint64_t io_rate_bytes_per_s = kKvSsdDefaultIoRateBytesPerSec;    ///< shared read/write token bucket (0 = unlimited)
        uint64_t io_burst_bytes = kKvSsdDefaultIoBurstBytes;
        uint64_t writer_cap_bytes = kKvSsdDefaultWriterCapBytes;
        int      io_qd = 0;
        bool     strict = false;                                          ///< test mode (--exp kv_ssd_strict=1)
        bool     probe_on_open = false;
        bool auto_size = false;
        std::function<int64_t()> clock_fn;                                ///< injectable Unix-seconds clock for tests
    };

    ConversationStore();
    ~ConversationStore();
    ConversationStore(const ConversationStore&) = delete;
    ConversationStore& operator=(const ConversationStore&) = delete;

    /// Creates `dir` if needed and indexes the files written under `identity`.  `budget` bytes of files at most (every
    /// identity's files count).  False with `error` when the directory cannot be used.
    bool open(const std::string& dir, uint64_t identity, uint64_t budget, std::string& error);

    /// Opens (or creates when `cfg.arena_bytes > 0`) a preallocated write-once KvSsdArena under `identity` and indexes
    /// its stored conversations.  False with `error` on lock/permission/version/size/preallocation failure.
    bool open_arena(const ArenaConfig& cfg, uint64_t identity, std::string& error);

    bool enabled() const { return open_; }
    bool is_arena() const { return open_ && backend_ == Backend::Arena; }
    uint32_t extent_cells() const { return backend_ == Backend::Arena ? extent_cells_ : 4096u; }
    std::string arena_path() const { return backend_ == Backend::Arena ? arena_.path() : std::string(); }
    KvSsdArenaStats arena_stats() const;
    /// Optional callback invoked on the writer thread after an arena job finishes (for live INFO telemetry).
    void set_on_write_complete(std::function<void()> cb);

    /// The longest stored prefix of `prompt` (live tokens or a checkpoint, with the same pictures and control-vector
    /// state), at most prompt.size() - 1 tokens; tokens == 0 when there is none.
    Match best(const int32_t* prompt, size_t n, const std::vector<ConversationImageKey>& images, bool cvec) const;

    /// Keep the exact live state of a suspended request. Release the handle on resume or cancellation.
    std::shared_ptr<void> hold_live(const ConversationCheckpoint& live, bool cvec, Match& match);

    /// Visits stored prefixes (newest entries first: live tokens, then checkpoints) matching `cvec`; `is_root` marks a
    /// conversation's shortest (system-prompt) checkpoint when it also holds a deeper turn checkpoint.
    void visit_prefixes(
        bool cvec,
        const std::function<void(const int32_t* ids, int64_t len, const std::vector<ConversationImageKey>& imgs, bool is_root)>& fn) const;

    /// Bytes `load` allocates for `m` (the RAM admission's figure).
    uint64_t load_bytes(const Match& m) const;

    /// The image of `m` cut at m.tokens: `out.live` is the state there, `out.kv` the K/V up to it, `out.checkpoints`
    /// the chain's root (its shortest checkpoint) and that state once more when it is a checkpoint.  A file that fails
    /// any check is deleted and false returned with `error`; the file stays otherwise (a later prompt may match it).
    bool load(const Match& m, SavedConversation& out, std::string& error);

    /// Queues `image` for writing; the writer thread owns it from here.  Files it supersedes (the same conversation
    /// a turn back) are dropped.  False when the queue is over its byte cap (nothing queued).
    bool put(SavedConversation&& image, uint64_t queue_cap);

    /// Descriptor of one K/V layer's 4096 B-aligned Tier-2 host buffers for zero-copy Arena park and resume.
    struct DirectKvLayer {
        int32_t format = 0;
        int64_t cells = 0;         ///< padded cell count for the conversation length (multiple of page_size)
        int64_t heads = 0;
        int64_t head_dim = 0;
        int64_t page_size = 1;
        int64_t pooled_rows = 0;   ///< valid pooled indexer rows (0 if the layer has no indexer)
        int64_t idx_dim = 0;
        uint64_t rate_cell[4] = {0, 0, 0, 0};  ///< bytes per cell for k, v, k_scale, v_scale
        uint64_t rate_row = 0;                 ///< bytes per pooled indexer row (0 if none)
        /// Pinned 4096 B-aligned Tier-2 host base pointers for [0]=k, [1]=v, [2]=k_scale, [3]=v_scale (null if unused).
        void* host_ptr[4] = {nullptr, nullptr, nullptr, nullptr};
    };

    /// Inputs and callbacks for synchronous zero-copy Tier-2 -> Tier-3 park directly from `st.host` (no SavedConversation copy).
    struct DirectArenaPark {
        std::array<int64_t, 18> geometry{};
        int64_t layer_lo = 0, layer_hi = 0;
        bool cvec = true;
        ConversationCheckpoint live;
        std::vector<ConversationCheckpoint> checkpoints;
        std::vector<DirectKvLayer> layers;
        /// Optional per-extent CLEAN keys known by the slot (`(*clean_ekeys)[e] == ekey` => already sealed on NVMe).
        const std::vector<uint64_t>* clean_ekeys = nullptr;
        /// Copies `row_count` pooled indexer rows starting at `row0` of `layer_idx` into 4K-aligned host `dst`.
        std::function<bool(size_t layer_idx, int64_t row0, int64_t row_count, uint8_t* dst, std::string& err)> read_pooled;
        /// Optional fallback when `layers[layer_idx].host_ptr[kind] == nullptr`.
        std::function<bool(size_t layer_idx, int kind, int64_t cell0, int64_t cell_count, uint8_t* dst, std::string& err)> read_kv_fallback;
    };

    /// Inputs, callbacks and outputs for synchronous zero-copy Tier-3 -> Tier-2 resume directly into `st.host` (PREADV).
    struct DirectArenaResume {
        /// Called after reading and validating the Conversation & State records, BEFORE writing any K/V bytes.
        /// Receives the matched token count `positions`, loaded `live` state and optional `root` checkpoint (so the
        /// caller can validate running-state byte sizes before backing/overwriting the slot), and the on-disk layer
        /// geometry `meta`. Must back the slot for `positions` and populate `targets[i].host_ptr[0..3]`.
        /// Returning false aborts locally without dropping the healthy NVMe record.
        std::function<bool(int64_t positions, const ConversationCheckpoint& live, const ConversationCheckpoint* root,
                           const std::vector<DirectKvLayer>& meta, std::vector<DirectKvLayer>& targets,
                           std::string& err)> prepare;
        /// Uploads `row_count` pooled indexer rows starting at `row0` of `layer_idx` from host `src` to device.
        std::function<bool(size_t layer_idx, int64_t row0, int64_t row_count, const uint8_t* src, std::string& err)> write_pooled;
        /// Optional fallback when `targets[layer_idx].host_ptr[kind] == nullptr`.
        std::function<bool(size_t layer_idx, int kind, int64_t cell0, int64_t cell_count, const uint8_t* src, std::string& err)> write_kv_fallback;

        std::array<int64_t, 18> geometry{};
        int64_t layer_lo = 0, layer_hi = 0;
        bool cvec = true;
        ConversationCheckpoint live;
        std::vector<ConversationCheckpoint> checkpoints;
        /// Full sealed extent keys [0, n_full_extents) loaded cleanly from NVMe (slot marks these CLEAN).
        std::vector<uint64_t> loaded_ekeys;
        uint64_t zero_copy_extents = 0;
    };

    /// Synchronous zero-copy direct park from Tier-2 host buffers into KvSsdArena (skips CLEAN extents with 0 NVMe writes).
    /// Returns false on refusal/error (never mutates `entries_` on failure). On success, `sealed_ekeys_out` receives all
    /// sealed extent keys [0, nb) so the caller can mark them CLEAN on the slot.
    bool put_arena_direct(DirectArenaPark&& req, std::vector<uint64_t>* sealed_ekeys_out, std::string& error);

    /// Synchronous zero-copy direct resume from KvSsdArena into Tier-2 host buffers via PREADV (`read_extent_into`).
    /// Corrupt on-disk records/extents are dropped fail-closed; local `prepare`/`write_pooled` failures preserve the record.
    bool load_arena_direct(const Match& m, DirectArenaResume& req, std::string& error);

    /// Whether an image with these live tokens is stored or queued.
    bool holds(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images, bool cvec) const;

    /// Waits until every queued image is written.
    void flush();

    Stats stats() const;
    uint64_t queued_bytes() const;
    /// Whether an image of `bytes` would be written: the volume keeps its floor free after the queue and the image. A
    /// caller asks before it copies a conversation off the card, so a full disk costs no copy the writer then drops.
    bool fits(uint64_t bytes) const;

private:
    enum class Backend { None, Files, Arena };
    struct Entry;
    struct Job;
    struct PartFile {                        ///< a block or state file: its size and the conversations that use it
        uint64_t bytes = 0;
        int refs = 0;
        int64_t mtime = 0;
    };
    void writer();
    bool write_job(Job& job, uint64_t& wrote, uint64_t& whole, std::string& error);
    bool write_job_arena(Job& job, uint64_t& wrote, uint64_t& whole, std::string& error);
    bool load_arena(const Match& m, SavedConversation& out, std::string& error);
    void sync_arena_entries_locked(bool count_dropped);
    Entry* find_entry_locked(const Match& m) const;
    void evict_locked();
    void drop_locked(size_t index);
    void release_locked(const std::vector<std::string>& refs);
    void gc_locked(int64_t min_age);         ///< removes unused block and state files at least `min_age` s old

    Backend backend_ = Backend::None;
    std::string dir_;
    KvSsdArena arena_;
    uint32_t extent_cells_ = kKvSsdDefaultExtentCells;
    bool arena_strict_ = false;
    uint64_t arena_evicted_base_ = 0;
    std::vector<uint64_t> pending_arena_drops_;
    std::function<void()> on_write_complete_;
    mutable std::atomic<bool> full_said_{false};   ///< fits() said the volume is full, once until it has room again
    uint64_t identity_ = 0, budget_ = 0;
    bool open_ = false;
    mutable std::mutex mu_;
    std::condition_variable cv_, idle_;
    std::vector<std::unique_ptr<Entry>> entries_;
    std::map<std::string, PartFile> parts_;   ///< block and state files of this identity, by name
    std::deque<std::shared_ptr<Job>> queue_;
    uint64_t queue_bytes_ = 0, writing_bytes_ = 0, clock_ = 0, next_id_ = 0;
    bool stop_ = false, busy_ = false;
    Stats stats_;
    std::vector<std::unique_ptr<ConversationStoreBuffer>> read_bufs_;   ///< the loads' aligned read buffers, kept
    std::thread thread_;
    int64_t row_cells_ = 1;
};

/// The 64-bit hash the store's identity and file checks use (XXH64's rounds).
uint64_t conversation_store_hash(const void* data, size_t n, uint64_t seed);
/// `seed` hashed on with a file's size and samples of its bytes: what names the model file in a store's identity.
uint64_t conversation_store_hash_file(const std::string& path, uint64_t seed);

}  // namespace basalt::core
