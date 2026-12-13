// include/basalt/models/qwen4exp/decode/dflash2.hpp - the DFlash 2 block drafter on the GPU (either the pack's
// `dflash2` section with meta.dflash2, or an external `--dflash2 FILE` `BSLTDF2\x01` sidecar).
//
// Its context is the target: for a few target layers (the taps), the next layer's block input (the hyper-connection
// read's mixed rows, before attention), per position, projected (fc over the taps side by side), normed (hidden_norm)
// and, per drafter layer, keyed (k_proj, k_norm, RoPE) and valued (v_proj) into that layer's ring of `window`
// positions.  A draft is one block of `block` rows at the positions pos .. pos + block - 1: the target's embedding of
// the anchor (the token at pos), then of the mask token.  Each sliding-window layer wraps its attention and its SwiGLU
// MLP in a two-tap grouped dynamic convolution along the block's rows (prepare on the normed input, finish on the
// sublayer's output); the attention reads the context and the block's own keys, causal over the block when the drafter
// is.  Rows 1 .. block - 1, normed (norm), are scored by the target's head: their top candidates (with the pack's int8 head, its
// 16 best rows per column on tensor cores without the logits, head_topk.hpp; the selector's softmax over a row's
// candidates does not change with the row's log-sum-exp, so their raw scores stand for their log probabilities), and the
// selector's rank-`rank` bilinear walk (candidate_path) picks one path through them, each draft with its chance.
//
// Projections run on the window gemm as stored: BF16 as in the checkpoint, or rounded by the converter (Q8_0 read as Q8
// planes, or NVFP4 planes); drafts only, every draft is verified exactly.  The head is the target's own.  With the
// pack's draft vocabulary (its mtp/draft_vocab: the base tier) the int8 head scores only the listed tokens' rows and
// kCtxRows context rows, read from the target's head through an id map: the context rows hold the tokens the list lacks
// that the conversations used (each draft's anchor, a prompt's latest ones), the oldest replaced first.  One ring set
// per session (a batch slot or the main sequence).  Every call runs on the stream it is given.
#pragma once

#include "basalt/kernels/q8_mma.hpp"
#include "basalt/kernels/window_pipe.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <algorithm>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp {
struct Df2CommitSlot;
}

namespace basalt::core {

class LoadPlan;
class NativeHead;
struct MtpSeqReq;
struct SessionState;
class WeightTable;

struct Dflash2Config {
    int layers = 0, block = 0, mask_id = 0, window = 0, n_head = 0, n_kv = 0, head_dim = 0, ff = 0, conv_group = 0;
    int rank = 0, top_k = 0;
    bool causal = false;
    bool tap_mean = false;      ///< true for BSLTDF2 sidecars trained on mean(R[0..hc-1]) instead of mixed mHC read rows
    float theta = 0.0f, eps = 1e-6f;
    std::vector<int> targets;   ///< zero-based ids of the target layers it taps (each through the next layer's block input), in the fc's order
    /// meta.dflash2 of a pack, checked against the target's widths; false with `err` when it cannot run.
    static bool from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dflash2Config& out,
                          std::string& err);
    /// Reads a standalone `BSLTDF2\x01` sidecar header (or attached `BSLTDF2\x01` section) when `section` begins with
    /// that magic, else `meta.dflash2`; sets `weight_bytes` to the payload bytes `load` places on the device.
    static bool from_source(const FileRange& section, const Json& meta, const ModelGeometry& g, Dflash2Config& out,
                            uint64_t& weight_bytes, std::string& err);
};

class Dflash2Drafter {
public:
    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// The bytes `load` and `bind` place on the device for `sessions` sessions (weights, session 0's ring set, the scratch
    /// of `sessions` batch slots, the head's top-k or logprobs scratch for a head of `head_bytes`); the other sessions' ring
    /// sets come on their first use (`rings_for`).
    static uint64_t plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                               uint64_t head_bytes);
    /// Reads the section's (or `BSLTDF2\x01` file's) weights to the current device and holds `sessions` sessions,
    /// session 0's ring set allocated (the others' on their first use, `rings_for`); `vocab`: the draft vocabulary (int32 ids), empty for none.
    /// `max_pass_slots`: optional cap on per-pass draft scratch width (0: default `kPassRows / block`).
    bool load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions,
              std::string& err, int max_pass_slots = 0);
    /// One session's ring set, in bytes as it is allocated (one allocation).
    uint64_t ring_set_bytes() const;
    /// Cap the total number of ring sets allocated across all sessions (0: unlimited).
    void set_max_rings(int n) { max_rings_ = n > 0 ? n : 0; }
    int max_rings() const { return max_rings_; }
    /// Session `sess` holds its ring set.
    bool has_rings(int sess) const { return sess >= 0 && (size_t) sess < ring_buf_.size() && ring_buf_[(size_t) sess] != nullptr; }
    /// Count of sessions currently holding an active ring set, pooled free ring sets, and total allocated ring sets.
    int active_rings() const;
    int free_rings() const { return (int) free_ring_bufs_.size(); }
    int allocated_rings() const { return active_rings() + free_rings(); }
    bool has_free_rings() const { return !free_ring_bufs_.empty(); }
    /// Whether `rings_for(sess)` can succeed without exceeding `max_rings_` (already held, free-list hit, or under cap).
    bool can_acquire_ring(int sess) const;
    /// Bind a zeroed ring set unless already bound. With `resumed`, recover a plain probe's context
    /// if its buffer is still free. The caller makes room for new allocations first.
    bool rings_for(int sess, std::string& err, bool* resumed = nullptr);
    /// A plain probe leaves a hint in the free list. Neither the session nor its graphs hold the buffer.
    bool detach_rings(int sess, std::string& err, bool sample = false);
    void forget_samples();
    /// Frees pooled rings in the free list down to `keep` buffers (synchronizes device first); returns count freed.
    size_t trim_free_rings(int keep = 0);
    /// The target's head (int8 rows, Q8_0 bit planes, Q6_K vhead, or GGUF blocks the native MMVQ takes) and its vocabulary.
    bool bind(const NativeHead* head, int64_t n_vocab, std::string& err);
    uint64_t bind_bytes(const NativeHead* head, int64_t n_vocab) const;
    /// A request's prompt: its latest tokens the list lacks take context rows (with a draft vocabulary).
    void note_prompt(const int32_t* ids, int64_t n);
    /// Session ring bounds for new / restored / forked conversations.
    void zero_session(int sess);
    void restore_session(int sess, int64_t pos);
    bool copy_session(int from, int to, std::string& err);

    bool on() const { return w_ != nullptr; }
    bool has_draft_vocab() const { return map_ != nullptr; }
    const Dflash2Config& config() const { return c_; }
    int drafts() const { return c_.block - 1; }

    /// The taps: [kTapRows][targets][n_embd] fp32 on the device, one set a lane: lane 0 the windows' (the serving thread's
    /// drafts), lane 1 the prompt reads' (a read may run beside other slots' windows).  Row r's tap of target slot k is at
    /// taps(lane) + (r * targets + k) * n_embd.
    static constexpr int kTapRows = 2048;
    float* taps(int lane) const { return lane_[lane].taps; }
    int64_t tap_ld() const { return (int64_t) c_.targets.size() * n_embd_; }
    /// The tap slot that reads completed layer `l`, or -1.
    int tap_slot(int64_t l) const;

    /// Context: tap rows [row0, row0 + n) of `lane` are positions pos .. pos + n - 1 of session `sess`.  Lane 1 runs on the
    /// drafter's own stream and returns once it has run.
    bool commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err);
    /// commit(0, sess, 0, n, ...) on the drafter's early stream once `after` has fired (a solo window's taps); joined before
    /// the next draft or commit via `join_early`.
    bool commit_after(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err);
    /// Batch equivalent of `commit_after`: commits all segments' tap rows on `early_` behind `after`.
    bool commit_window_after(cudaEvent_t after, const int* sess, const int* row0, const int* n, const int64_t* pos,
                             int count, std::string& err);
    /// Joins any pending early commit onto `s` (or synchronizes `early_done_` if `s == nullptr`).
    bool join_early(cudaStream_t s, std::string& err);
    /// A batch window's context on lane 0 at once: slot i's tap rows [row0[i], row0[i] + n[i]) are positions pos[i] ..
    /// of session sess[i].  One pass of the projections over the window's rows (each row's result is its own, so the
    /// same as `commit` slot by slot), then each slot's rows into its rings.
    bool commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count, cudaStream_t s,
                       std::string& err);
    /// A block from `anchor` at `pos` for session `sess`: its drafts land in pinned memory, read by `take` once `s` has run.
    bool draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err);
    /// Stage 2 conditional Verify->Draft launch on `s`: consumes `acc.d_next_anchor`/`d_next_pos`/`d_any_stop` and
    /// `host_yield_d` via `cudaGraphCondTypeIf`, skipping the DFlash2 body when stopping/yielding.
    bool draft_cond_from_accept(int sess, const kernels::GpuAcceptOut& acc, const uint32_t* host_yield_d,
                                cudaStream_t s, std::string& err);
    int take_cond(cudaStream_t s, int32_t* ids, float* conf, int max_n, bool& ran_out);
    void drain_cond(cudaStream_t s);
    void note_anchor(int32_t anchor);
    int32_t last_pub_anchor() const { return pub_anchor_; }
    int64_t last_pub_pos() const { return pub_pos_; }
    /// The last draft's tokens and chances (block - 1 of them, at most max_n); syncs `s`.
    int take(cudaStream_t s, int32_t* ids, float* conf, int max_n);
    /// Blocks for `count` sessions (count <= kBatchSlots), in passes of pass_slots() sessions: session sess[i]'s block
    /// from anchor[i] at pos[i] takes rows [i * block, +block) of its pass's projections, its own rings in the attention.
    /// Every pass's drafts land in their own part of pinned memory, read by `take_batch` once `s` has run: the host
    /// never waits between passes.
    static constexpr int kBatchSlots = 64;
    /// The slots one pass takes: the projections' activation quantize holds at most kPassRows rows (a block each).
    static constexpr int kPassRows = 320;
    int pass_slots() const {
        const int by_rows = (c_.block > 0 && rows_max_ > 0) ? (rows_max_ / c_.block) : kBatchSlots;
        const int by_pass = c_.block > 0 ? (kPassRows / c_.block) : kBatchSlots;
        return std::max(1, std::min({kBatchSlots, by_pass, by_rows}));
    }
    bool draft_batch(const int* sess, const int32_t* anchor, const int64_t* pos, int count, cudaStream_t s, std::string& err);
    /// Session i's drafts of the last draft_batch (i its index in that call; block - 1 of them, at most max_n); the
    /// first call syncs `s`.
    int take_batch(int i, cudaStream_t s, int32_t* ids, float* conf, int max_n);

    double ms_draft = 0;
    int64_t rounds = 0;

private:
    /// A projection as the window gemm reads it: BF16 rows, Q8 planes or NVFP4 planes (`scale` its FP32 multiplier).
    struct Mat {
        const uint8_t* w = nullptr;
        const float* scale = nullptr;
        kernels::wgemm::Format fmt = kernels::wgemm::Format::Bf16;
    };
    struct Layer {
        Mat q, k, v, o, gate, up, down, conv_a, conv_f;
        float *attn_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *base_a = nullptr, *base_f = nullptr;
    };
    struct Ring { uint16_t *k = nullptr, *v = nullptr; };
    // many rows of a Q8 projection take q8_mma.hpp's tiles, picked from `table`
    void gemm(const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int T,
              const kernels::wgemm::Workspace& ws, cudaStream_t s,
              kernels::q8mma::Table table = kernels::q8mma::Table::Split) const;
    void* dev(size_t bytes, bool& ok);
    bool load_bsltdf2(const FileRange& section, const ModelGeometry& g, uint64_t& data_offset, uint64_t& payload_bytes,
                      Json& root, std::string& err);
    /// One pass of draft_batch: its sessions are slots out0 .. out0 + count - 1 of the call.
    bool draft_pass(const int* sess, const int32_t* anchor, const int64_t* pos, int count, int out0, cudaStream_t s,
                    std::string& err, bool skip_d2h = false);
    bool record_layers(int count, const int* sess, const int64_t* min_p, const int32_t* pos3, cudaStream_t s);
    bool record_draft_body(int sess, cudaStream_t s, std::string& err);
    bool record_pass_body(const int* sess, int count, cudaStream_t s, std::string& err);

    static constexpr int kGraphSlots = 8;
    static constexpr int kGraphCacheCap = 32;
    struct CapturedGraph {
        int count = 0;
        int flags = 0;   // bit0: exact_head, bit1: has_map, bit2: solo_draft
        int sess[kGraphSlots] = {};
        int64_t min_pos[kGraphSlots] = {};
        cudaGraphExec_t exec = nullptr;
        uint64_t stamp = 0;
    };
    struct CondGraph {
        int sess = -1;
        int flags = 0;
        int64_t min_pos = 0;
        const int32_t* d_next_anchor = nullptr;
        const int64_t* d_next_pos = nullptr;
        const uint32_t* d_any_stop = nullptr;
        const uint32_t* host_yield_d = nullptr;
        cudaGraphExec_t exec = nullptr;
    };
    void destroy_graphs();
    void invalidate_graphs(int sess);
    bool flush_ctx_pending(cudaStream_t s, std::string& err);
    template <class RecordFn>
    bool run_captured_graph(int count, int flags, const int* sess, const int64_t* min_p, cudaStream_t s,
                            const RecordFn& record, std::string& err);

    Dflash2Config c_;
    int64_t n_embd_ = 0, n_vocab_ = 0, cap_ = 0;
    std::vector<void*> allocs_;
    uint8_t* w_ = nullptr;   // the section's bytes on the device
    Mat fc_, sel_h_;
    const uint16_t *pred_ = nullptr, *succ_ = nullptr;
    float *hidden_norm_ = nullptr, *norm_ = nullptr;
    std::vector<Layer> L_;
    std::vector<std::vector<Ring>> rings_;   // [session][layer]
    std::vector<void*> ring_buf_;            // [session] owned device buffer for that session's ring set, or null
    struct FreeRing {
        void* data;
        int sample = -1;
        int64_t first = 0;
    };
    std::vector<FreeRing> free_ring_bufs_;
    int max_rings_ = 0;                      // cap on allocated ring sets (0: unlimited)
    std::vector<int64_t> min_pos_;           // [session] earliest valid position in ring after unparked restore
    const NativeHead* head_ = nullptr;
    // scratch: a lane's taps and commit buffers, lane 0's also the draft's
    struct Lane {
        float* taps = nullptr;
        void* act = nullptr;   // bf16 rows for the window gemm, up to kTapRows x (targets * n_embd)
        float *ctx = nullptr, *kb = nullptr, *vb = nullptr;
        int32_t* pos3 = nullptr;
        int32_t* h_pos = nullptr;   // pinned, a ring of kStages * kTapRows rows: the commits between two syncs fit in it
        int64_t at = 0;
        kernels::wgemm::Workspace ws;
    };
    static constexpr int kStages = 4;
    Lane lane_[2];
    int kv_layers(int T) const;
    void kv_project(Lane& ln, int T, int l0, int l1, cudaStream_t s) const;
    cudaStream_t own_ = nullptr;   // lane 1's stream
    cudaStream_t early_ = nullptr;   // commit_after's
    cudaEvent_t early_done_ = nullptr;
    bool early_pending_ = false;
    basalt::kernels::MappedDraftPub* m_pub_h_ = nullptr;
    basalt::kernels::MappedDraftPub* m_pub_d_ = nullptr;
    uint32_t pub_epoch_ = 0;
    bool pub_active_ = false;
    bool pub_result_ = false;
    bool cond_active_ = false;
    int32_t pub_anchor_ = 0;
    int64_t pub_pos_ = -1;
    uint32_t* d_cond_ran_ = nullptr;
    std::vector<CondGraph> cond_graphs_;
    void wait_mapped_pub(cudaStream_t s);
    void* act_ = nullptr;
    void head_logits(const void* x_q8_1, int rows, cudaStream_t s);
    float *xn_ = nullptr, *kb_ = nullptr, *vb_ = nullptr;
    float *x_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qo_ = nullptr, *tmp_ = nullptr;
    float *g_ = nullptr, *u_ = nullptr, *att_scr_ = nullptr, *logits_ = nullptr, *lp_ = nullptr, *lp_scr_ = nullptr;
    float* selh_ = nullptr;
    float* mask_x_ = nullptr;   // the mask token's embedding, rows 1 .. block - 1 of every solo draft's input
    bool mask_x_set_ = false;   // mask_x_ holds the bound embedding's rows (load and bind clear it)
    float* pairs_ = nullptr;    // candidate_path's pair scores
    void* hq_ = nullptr;
    void* vhead_scr_ = nullptr; // Q6_K two-stage vhead scratch when NativeHead holds vproxy()
    bool exact_head_ = false;
    void* topk_scr_ = nullptr;   // the int8 head's top-k scratch (head_topk.hpp; a pack with the head_i8 section)
    const int8_t* i8_codes_ = nullptr;
    const float* i8_scales_ = nullptr;
    int8_t* own_i8_codes_ = nullptr;
    float* own_i8_scales_ = nullptr;
    bool compact_i8_ = false;
    // the draft vocabulary: position p of the head's list is token map_[p]: the base list, the context rows (a ring), -1 padding
    bool ctx_send(const int32_t* anchors, int n, cudaStream_t s, std::string& err);
    FileRange vocab_;
    int32_t* map_ = nullptr;
    int64_t n_base_ = 0, n_rows_ = 0;   ///< listed tokens, and the positions the head scores (a multiple of 128)
    Dflash2CtxRows ctx_;                ///< guarded by ctx_mu_ (prompt reads note into it beside the drafts)
    std::mutex ctx_mu_;
    int32_t* h_stage_ = nullptr;        ///< pinned, the context rows' upload staging
    cudaEvent_t stage_done_ = nullptr;  ///< recorded after the staging's last copies
    bool stage_pending_ = false;        ///< stage_done_ is recorded and the staging is not yet released
    int32_t *tok_ = nullptr, *picks_ = nullptr, *ids_ = nullptr;
    int64_t sel_rows_ = 0;
    float* conf_ = nullptr;
    int32_t *h_meta_ = nullptr, *h_ids_ = nullptr;   // pinned
    float* h_conf_ = nullptr;
    int64_t att_cells_ = 0;
    int rows_max_ = 0;          // the rows the draft scratch holds (block x batch slots)
    int head_max_cols_ = 0;     // max candidate columns scored per head_logits pass
    bool batch_synced_ = true;
    models::qwen4exp::Df2CommitSlot* d_cslots_ = nullptr;
    models::qwen4exp::Df2CommitSlot* h_cslots_ = nullptr;   // pinned [kStages][layers * kBatchSlots]
    int cslots_stage_ = 0;
    std::vector<CapturedGraph> graphs_;
    uint64_t graph_lru_ = 0;
};

}  // namespace basalt::core

namespace basalt::models::qwen4exp {

#ifndef BASALT_QWEN4EXP_KDF2TARGETS_DEFINED
#define BASALT_QWEN4EXP_KDF2TARGETS_DEFINED
inline constexpr int kDf2Targets = 5;
#endif

/// Legacy stub kept only so untouched MtpDrafter translation units (`df2_`) compile cleanly; runtime DFlash 2 runs
/// directly through `basalt::core::Dflash2Drafter`.
class QwenDflash2 {
public:
    QwenDflash2() = default;
    ~QwenDflash2() = default;
    QwenDflash2(const QwenDflash2&) = delete;
    QwenDflash2& operator=(const QwenDflash2&) = delete;

    static bool plan_bytes(const core::FileRange&, int, uint64_t& out, std::string&) { out = 0; return true; }
    void set_stores(int) {}
    void set_prompt_len(int64_t) {}
    bool load(const core::FileRange&, const core::ModelGeometry&, int, core::LoadPlan&, std::string& err, int64_t = 2048) {
        err = "dflash2: QwenDflash2 is superseded by basalt::core::Dflash2Drafter";
        return false;
    }
    int device() const { return 0; }
    uint64_t vram_bytes() const { return 0; }
    void set_ver_tap(const float*, int64_t) {}
    void set_cum_th(float) {}
    void set_ple_session(core::SessionState*) {}
    void set_max_drafts(int) {}
    void set_launch_hook(std::function<void()>) {}
    void wrote(int64_t, int64_t) {}
    int64_t first_needed() const { return 0; }
    bool idle(std::string&) { return true; }
    bool finish(std::string&) { return true; }
    uint64_t bind_bytes(int, int64_t) const { return 0; }
    bool bind(const core::WeightTable&, const core::NativeHead*, std::string&) { return true; }
    bool prewarm(std::string&) { return true; }
    void begin_request(const int64_t*, int64_t) {}
    void kv_restore(int64_t) {}
    bool prefill_ver_rows(int, int64_t, std::string&) { return true; }
    bool copy_store(int, int, int64_t, std::string&) { return true; }
    cudaEvent_t done_event() { return nullptr; }
    bool draft(int, const int32_t*, int64_t, int, int32_t*, std::string& err, float* = nullptr, int* = nullptr) {
        err = "dflash2: inactive";
        return false;
    }
    bool draft_first(int, int32_t, int64_t, int32_t*, std::string& err, float* = nullptr, int* = nullptr) {
        err = "dflash2: inactive";
        return false;
    }
    bool draft_seqs(core::MtpSeqReq*, int, std::string& err) {
        err = "dflash2: inactive";
        return false;
    }
    bool catch_up(int, int, int, int64_t, std::string&) { return true; }
    bool commit_prefill_bf16(int, int, int64_t, std::string&) { return true; }
    void restore_parked(const int32_t*, int64_t) {}
    uint16_t* prefill_tap_bf16() const { return nullptr; }
    int64_t prefill_tap_cap() const { return 0; }
    std::vector<int> targets() const { return {}; }
};

}  // namespace basalt::models::qwen4exp
