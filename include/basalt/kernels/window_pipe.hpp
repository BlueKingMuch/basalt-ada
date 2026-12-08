// include/basalt/kernels/window_pipe.hpp - GPU-side acceptance, mapped-pinned publication,
// device penalty-history ring buffer, and conditional multi-window control primitives.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::kernels {

inline constexpr int kPipeMaxT = 16;
inline constexpr int kPipeMaxSegs = 16;
inline constexpr int kPipeRingSlots = 4;
inline constexpr int kPipeMaxEos = 16;
inline constexpr int kPenaltyRingCap = 4096;
inline constexpr int kPenaltyUndoDepth = 4;

/// Host-mapped (zero-copy) result record for one verify window (Solo or Batch up to kPipeMaxSegs).
/// Device writes fields, issues __threadfence_system(), then releases `done_epoch = epoch`.
struct alignas(64) MappedWindowResult {
    volatile uint32_t done_epoch;
    int32_t n_segs;
    int32_t any_stop;
    int32_t reserved;
    int32_t a[kPipeMaxSegs];
    int32_t keep[kPipeMaxSegs];
    int32_t commit_keep[kPipeMaxSegs];
    int32_t emit_n[kPipeMaxSegs];
    int32_t stop_flag[kPipeMaxSegs];
    int32_t next_anchor[kPipeMaxSegs];
    int64_t next_pos[kPipeMaxSegs];
    int32_t outv[kPipeMaxSegs * kPipeMaxT];
};

/// Host-mapped publication of freshly drafted tokens so host I/O (O_DIRECT PLE, suffix, stats) starts immediately.
struct alignas(64) MappedDraftPub {
    volatile uint32_t done_epoch;
    int32_t n_segs;
    int32_t n_draft[kPipeMaxSegs];
    int32_t anchor[kPipeMaxSegs];
    int64_t pos[kPipeMaxSegs];
    int32_t tokens[kPipeMaxSegs * kPipeMaxT];
    float conf[kPipeMaxSegs * kPipeMaxT];
};

/// Device-resident per-segment scalars produced by gpu_accept_window for downstream GPU kernels.
struct GpuAcceptOut {
    int32_t* d_a = nullptr;           ///< [kPipeMaxSegs]
    int32_t* d_keep = nullptr;        ///< [kPipeMaxSegs]
    int32_t* d_commit_keep = nullptr; ///< [kPipeMaxSegs]
    int32_t* d_emit_n = nullptr;      ///< [kPipeMaxSegs]
    int32_t* d_stop = nullptr;        ///< [kPipeMaxSegs]
    int32_t* d_next_anchor = nullptr; ///< [kPipeMaxSegs]
    int64_t* d_next_pos = nullptr;    ///< [kPipeMaxSegs]
    uint32_t* d_any_stop = nullptr;   ///< [1]
    void* d_alloc = nullptr;          ///< single backing allocation

    bool alloc(std::string& err);
    void free();
};

/// Arguments passed by value to gpu_accept_window.
struct GpuAcceptArgs {
    int32_t n_segs = 1;
    uint32_t epoch = 1;
    int32_t n_eos = 0;
    int32_t eos_ids[kPipeMaxEos] = {};
    int32_t row0[kPipeMaxSegs] = {};
    int32_t len[kPipeMaxSegs] = {};
    int64_t pos0[kPipeMaxSegs] = {};
    int64_t rem_tokens[kPipeMaxSegs] = {};   ///< max emitted tokens: max(1, min(max_new - produced, ctx - 1 - pos0))
    /// Optional device overrides for Stage 2 chained windows (null -> use row0/len/pos0/rem_tokens).
    const int32_t* d_row0_ovr = nullptr;
    const int32_t* d_len_ovr = nullptr;
    const int64_t* d_prev_next_pos = nullptr;
    const int32_t* d_prev_emit_n = nullptr;
};

/// GPU-side speculative acceptance, EOS / max_new stop detection, and mapped-pinned publication.
void gpu_accept_window(const int32_t* d_win_tokens, const int32_t* d_out_tokens, const GpuAcceptArgs& args,
                       const GpuAcceptOut& d_out, MappedWindowResult* m_res, void* stream);

/// Per-slot/session GPU-resident 4096-token circular penalty history with bounded undo log for Stage 2 rollback.
struct GpuPenaltyRing {
    int32_t* d_ring = nullptr;         ///< [kPenaltyRingCap] circular buffer
    int64_t* d_len = nullptr;          ///< [1] total committed token count
    int32_t* d_undo_tok = nullptr;     ///< [kPenaltyUndoDepth * kPipeMaxT] overwritten values before update
    int64_t* d_undo_old_len = nullptr; ///< [kPenaltyUndoDepth]
    int32_t* d_undo_count = nullptr;   ///< [kPenaltyUndoDepth]
    int32_t* d_undo_head = nullptr;    ///< [1] monotonic push count
    int32_t* d_rb_ok = nullptr;        ///< [1] rollback status word (1=ok, 0=underflow/need reseed)
    void* d_alloc = nullptr;
    int32_t* h_stage = nullptr;        ///< pinned [kPenaltyRingCap] for async seed()
    void* seed_ev_ = nullptr;          ///< cudaEvent_t synchronizing host h_stage across calls
    bool seed_pending_ = false;

    bool alloc(std::string& err);
    void free();
    bool ready() const { return d_ring != nullptr; }

    /// Async-seeds the ring from host tokens[0..n) onto `stream` (uses `h_stage`).
    /// Host caller may reuse/free `tokens` immediately upon return.
    bool seed(const int32_t* tokens, int64_t n, void* stream, std::string& err);
};

/// Batch descriptor for materializing or updating up to kPipeMaxSegs GpuPenaltyRings on GPU.
struct GpuPenaltyBatchArgs {
    int32_t n_segs = 1;
    int32_t max_pen_h = 0;
    int32_t row0[kPipeMaxSegs] = {};
    int32_t seg_len[kPipeMaxSegs] = {};
    int32_t pen_n[kPipeMaxSegs] = {};
    int32_t* d_ring[kPipeMaxSegs] = {};
    int64_t* d_len[kPipeMaxSegs] = {};
    int32_t* d_undo_tok[kPipeMaxSegs] = {};
    int64_t* d_undo_old_len[kPipeMaxSegs] = {};
    int32_t* d_undo_count[kPipeMaxSegs] = {};
    int32_t* d_undo_head[kPipeMaxSegs] = {};
};

/// Materializes tail-aligned `[total_rows][max_pen_h]` penalty history rows on GPU from device rings + window tokens,
/// bitwise matching basalt::kernels::penalty_rows (padded left with -1).
void gpu_penalty_ring_materialize(const GpuPenaltyBatchArgs& args, int total_rows, const int32_t* d_win_tokens,
                                  int32_t* d_hist_out, void* stream);

/// Appends kept window tokens `d_win_tokens[row0 .. row0 + keep)` into each segment's GpuPenaltyRing on GPU,
/// saving overwritten slots into the undo ring. If `d_commit_keep` is null, uses `args.seg_len[sg]`.
void gpu_penalty_ring_update(const GpuPenaltyBatchArgs& args, const int32_t* d_win_tokens,
                             const int32_t* d_commit_keep, void* stream);

/// Rolls back `ring` on GPU to `target_len` using its undo log (restoring overwritten entries even across 4096 wraparound).
/// Sets `*h_ok_out` (mapped or synced): 1 if exact undo succeeded, 0 if undo depth exceeded (caller must re-seed).
bool gpu_penalty_ring_rollback(const GpuPenaltyRing& ring, int64_t target_len, void* stream, bool& exact_ok,
                               std::string& err);

/// Arguments for publishing freshly drafted tokens to host mapped memory.
struct GpuDraftPubArgs {
    int32_t n_segs = 1;
    uint32_t epoch = 1;
    int32_t n_draft[kPipeMaxSegs] = {};
    int32_t static_anchor[kPipeMaxSegs] = {};
    int64_t static_pos[kPipeMaxSegs] = {};
    const int32_t* d_anchor = nullptr;           ///< optional device [n_segs]
    const int64_t* d_pos = nullptr;              ///< optional device [n_segs]
    const int32_t* d_tokens[kPipeMaxSegs] = {};  ///< device `[n_draft[sg]]`
    const float* d_conf[kPipeMaxSegs] = {};      ///< optional device `[n_draft[sg]]`
    const uint32_t* d_ran = nullptr;             ///< optional device [1] (0 -> publish n_draft[sg]=0)
};

void gpu_publish_draft_tokens(const GpuDraftPubArgs& args, MappedDraftPub* m_pub, void* stream);

/// Prepares DFlash2 block metadata (`d_meta_out`) from device scalars `d_next_anchor[0]` and `d_next_pos[0]`:
/// `d_meta_out[0] = anchor`, plus if `tripled`, `d_meta_out[1 + 3*t .. 3 + 3*t] = (int32_t)(pos0 + t)` for `t < block`,
/// else `d_meta_out[1] = (int32_t) pos0`. Capturable inside CUDA graphs (0 spills).
void gpu_prepare_dflash2_meta(const int32_t* d_next_anchor, const int64_t* d_next_pos, int block,
                              int32_t* d_meta_out, bool tripled, void* stream);

/// Sets CUDA Graph conditional handle `cond_handle` to 1 iff `*d_any_stop == 0` AND
/// (`m_host_yield_flag == nullptr || *m_host_yield_flag == 0`), else 0. If `d_cond_out != nullptr`, writes that
/// 0/1 value to `*d_cond_out` so post-conditional `gpu_publish_draft_tokens` sees whether the body ran.
bool gpu_set_cond_from_flags(unsigned long long cond_handle, const uint32_t* d_any_stop,
                             const uint32_t* m_host_yield_flag, void* stream,
                             uint32_t* d_cond_out = nullptr);

/// Allocates/frees host-mapped zero-copy structs (`cudaHostAllocMapped | cudaHostAllocPortable`).
bool alloc_mapped_host(size_t bytes, void** host_ptr, void** dev_ptr, std::string& err);
void free_mapped_host(void* host_ptr);

}  // namespace basalt::kernels
