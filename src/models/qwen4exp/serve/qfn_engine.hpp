// src/models/qwen4exp/serve/qfn_engine.hpp - Flash-Next's serving state, ordered by resource lifetime.
#pragma once

#include "resource_planner.hpp"

#include "basalt/models/qwen4exp/shared_names.hpp"
#include "../../../program/serve/state.hpp"
#include "qfn_runtime.hpp"
#include "basalt/model/adapter.hpp"
#include "../../../program/cli/tokens.hpp"
#include "loans.hpp"
#include "slot_vision.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/program/community_row.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/core/logit_bias.hpp"
#include "basalt/core/window_parts.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/draft_cum.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/core/conversation_memory.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/pinned.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/moe/parked_demand.hpp"
#include "basalt/core/plan/layer_ledger.hpp"
#include "basalt/core/plan/migration.hpp"
#include "basalt/core/plan/prefill_layout.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/core/staged_copy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/cpu/cpu_quota.hpp"
#include "basalt/program/image_loan.hpp"
#include "basalt/program/tokenizer.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_pipe.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/dflash2.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"
#include "basalt/program/conv_cache.hpp"
#include "basalt/program/ppl_gate.hpp"
#include "basalt/program/probe_rates.hpp"
namespace basalt::models::qwen4exp { std::shared_ptr<basalt::program::ProbePeerPath> make_probe_peer_path(); }
#include "basalt/model/batch_driver.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "basalt/spec/suffix_drafter.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/preprocess.hpp"
#include <cerrno>
#include <cstddef>   // std::ptrdiff_t

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <algorithm>
#include <iostream>
#include <future>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <new>
#include <charconv>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <set>
#include <tuple>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::models::qwen4exp::serve {
namespace serve_loans = basalt::models::qwen4exp::serve;
using engine_local::Drive;
using engine_local::GpuStage;
using engine_local::JobRunner;
using engine_local::PromptStage;
using engine_local::SplitDrive;
using engine_local::biggest_chunk;
using engine_local::drive_pool_multi;
using engine_local::drive_pool_split;
using engine_local::peer_hot_share_order;

// ---- --serve's conversation cache.  A chat or an agent sends the whole conversation again with every request, and
// reading it again would make a long session wait for every turn.  What a sequence leaves behind splits in
// two, and only one half needs copying:
//   * positional state - the KV cache of the 12 QSA layers and their pooled indexer keys, the draft layer's KV.  A
//     cell is written once for its position and read only by later positions (the block scores take `dead` for the
//     block being filled, never its pooled row), so rewinding to a position just means writing from there again.
//   * running state - the 36 GDN recurrences and conv histories, each QSA layer's indexer tail (the unfinished
//     block's raw keys) and the PLE's normalized history.  Each describes "everything so far" and cannot be
//     rewound, so a checkpoint is a copy of exactly these, the same set the verifier snapshots to roll
//     back rejected drafts.
// A checkpoint is only valid while the positional cells below it still hold its tokens, so the serve loop keeps
// just the checkpoints that are prefixes of the tokens the session holds now.
using ConvStateSizes = basalt::core::ConversationStateSizes;

/// Pipelined windows: the least chance (the cumulative draft rule's product up to the guess) a window's successor is
/// launched on, and how far below the window threshold the chain runs on past its window so there are drafts for it.
inline constexpr float kPairTheta = 0.50f;
inline constexpr float kPairChainScale = 0.25f;
inline constexpr double kPairFull = 0.70;   ///< the share of windows accepted whole from which the chain runs on

ConvStateSizes conv_state_sizes(const basalt::core::ModelGeometry& g, const basalt::core::SessionState& ss);
bool checkpoint_save(ConvCheckpoint& c, const basalt::core::SessionState& ss, const basalt::core::ModelGeometry& g);
bool checkpoint_restore(const ConvCheckpoint& c, basalt::core::SessionState& ss, const basalt::core::ModelGeometry& g);
uint64_t conversation_identity(const Options& o, const basalt::core::ModelGeometry& g);

class QfnSession;
class QfnRead;
class QfnEngine;

// Flash-Next's engine: the verifier, the expert tiers, the elastic KV, the prompt path and the drafter over the objects
// startup loaded.  The shared server (program/serve/session_engine.cpp) schedules; QfnSession (qfn_session.cpp) is the
// model's side of its hooks, one per slot, over this.
class QfnEngine final : private Context {
public:
    explicit QfnEngine(Context& context) : Context(context) {}
    ~QfnEngine();
    /// The draft-length rule's bins: those of the drafter the pack carries (the block drafter in place of the MTP).
    basalt::core::DraftCumTable draft_table() const {
        return df_on ? basalt::core::DraftCumTable::Dflash2 : basalt::core::DraftCumTable::Mtp;
    }
    int init_before_input();
    int init_after_input();
    /// The experts every card's cache and tier hold now: the engine's expert slots.
    int64_t gpu_slots() const;
    std::string peer_slots_sent;
    void at_exit();
    basalt::program::serve::LookupCounts lookup_counts();
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed);
    int serve();
    int init();
    int init_slots();
    int batch_check(basalt::model::Started& started);

private:
    friend class QfnSession;
    friend class QfnRead;
    using Context::o;
    using Context::model_file;
    using Context::err;
    using Context::n_vocab;
    using Context::grammar_vocab;
    basalt::prefill::Prefill sp{};
    void* borrow{};
    uint64_t borrow_bytes{};
    int32_t lend_first{};
    // ---- who borrows, and from whose cache.  One entry per prompt path: CUDA0's (layers [0, split_at[0]), which is
    // the whole model without a split) borrowing the tail of CUDA0's cache, then one per stage borrowing the tail
    // of its own cache.  A loan is sized by the exact `Prefill::bytes_needed` for the chunk, is laid out by
    // `Prefill::relayout`. Synchronous decode may run with this tail unpublished until the next chunk.
    // The slot owns the transaction.  A stage may only lend the rows for its own layers: `host_res` is one table whose slot values
    // are indices into whichever cache owns the layer, so a loan that marked rows by slot number alone would hand
    // CUDA0 a slot belonging to another stage's cache.
    struct PfPart {
        basalt::core::ExpertCache* cache = nullptr;
        const basalt::core::SessionState* ses = nullptr;
        basalt::prefill::Prefill* sp = nullptr;
        int dev = -1;                  // -1: leave the device alone (CUDA0)
        int64_t lb = 0, le = 0;        // the layers whose rows this cache holds - the only rows it may lend
        int32_t first = -1;            // the first slot it may lend, for the chunk that was chosen
        int32_t first_now = -1;        // where its buffers are laid out now
        std::vector<std::pair<int32_t, int32_t>> lent;
        // A private buffer can be idle between consecutive admissions. Its
        // owner, including the device to release it on, outlives the read.
        struct Release {
            int device;
            bool operator()(void* ptr, bool* synced = nullptr) const;
        };
        std::unique_ptr<void, Release> own{nullptr, Release{dev}};
        uint64_t own_bytes = 0;
        bool own_now = false;
        bool release_own();

        // Shared by verify pricing, parking and lending. The layer range
        // and expert layout are fixed for the lifetime of this participant.
        struct Suffix {
            std::vector<core::plan::PrefillLoan> sums;
            std::vector<int32_t> owners;
            int64_t slots = -1, first = -1, min_keep = -1;
            uint64_t places = 0, usage = 0;
            double miss_ms = 0;
            bool mirrored = false, held = false;
        } suffix{};
    };
    std::vector<PfPart> pf_parts{};
    QfnRead* held_read_ = nullptr;  ///< borrowed from the admitting session until the next chunk or a pool change
    bool return_prefill(std::string& err, bool final = false);
    static constexpr int kRingDecoding = 64;
    int read_depth() const {
        return slots_running_ > 0 || (xcache.full_slots() > 0 && xcache.slots() == xcache.full_slots())
                   ? kRingDecoding : 0;
    }
    using ReadLayout = basalt::prefill::Prefill::Layout;
    struct ReadPlanner;
    std::pair<int64_t, int64_t> read_chunks(int64_t tokens, int64_t cap) const;
    struct SplitRegion {
        uint8_t *weights = nullptr, *session = nullptr, *buffers = nullptr;
        ReadLayout layout;
    };
    bool any_loan{};
    static constexpr int64_t kStepChunks[] = {6144, 4096, 3072, 2048, 1536, 1024, 512};
    int64_t split_chunk_max{};
    bool split_ready{};
    bool stages_detached_ = false;
    void detach_prompt_stages();
    void init_prompt_stages();
    std::vector<uint32_t> split_hist, split_suffix;   // scratch for one synchronous read across stages
    int64_t split_hist_tokens{};
    // the penalty-history buffer: one row per verify-window row (`penalty_rows`), each the last `penalty_last_n`
    // tokens that row's pick follows, -1 padded in front.  Allocated once at the cap for the widest window; a
    // request without penalties gets a null buffer and takes the byte-for-byte neutral path (no upload, no buffer
    // handed to the sampler).
    static constexpr int kPenaltyWindowCap = basalt::program::serve::Runtime::kPenaltyWindowCap;
    static constexpr size_t kHistSlots = (size_t) kPenaltyWindowCap* (size_t) basalt::kernels::kVerifyMaxT;
    int32_t* d_hist{};
    std::vector<int32_t> hist_stage{};
    int hist_dev{};
    struct SlotPenRing {
        int dev = 0;
        basalt::kernels::GpuPenaltyRing ring{};
        SlotPenRing() = default;
        SlotPenRing(SlotPenRing&& o) noexcept : dev(o.dev), ring(o.ring) { o.ring = {}; }
        SlotPenRing& operator=(SlotPenRing&& o) noexcept {
            if (this != &o) {
                reset();
                dev = o.dev;
                ring = o.ring;
                o.ring = {};
            }
            return *this;
        }
        SlotPenRing(const SlotPenRing&) = delete;
        SlotPenRing& operator=(const SlotPenRing&) = delete;
        void reset() {
            if (ring.ready()) {
                const basalt::core::OnDevice on(dev);
                (void) cudaDeviceSynchronize();
                ring.free();
            }
        }
        ~SlotPenRing() { reset(); }
    };
    std::vector<SlotPenRing> pen_rings{};
    bool pen_ring_capable() const { return d_hist != nullptr && n_stages == 1 && !pipe_on; }
    int pen_ring_device() const { return last_st ? last_st->dev : (hist_dev >= 0 ? hist_dev : 0); }
    cudaStream_t pen_ring_stream() { return stage_ver(std::max(0, n_stages - 1)).stream(); }
    SlotPenRing& pen_ring_at(int b);
    bool slot_sync_pen_ring(int b, const int32_t* toks, int64_t n, std::string& e);
    bool slot_rollback_pen_ring(int b, int64_t target_len, bool& exact_ok, std::string& e);
    void fill_pen_seg(basalt::kernels::GpuPenaltyBatchArgs& pa, int seg, int b, int r0, int T, int hn);
    bool reconstruct_pen_rows(int b, const int32_t* win_tok, int T, int hn, int pen_stride, int32_t* dst, std::string& e);
    static void fill_accept_args(basalt::kernels::GpuAcceptArgs& aa, const basalt::model::DecodeRequest* reqs,
                                 const int* row0, int n);
    basalt::core::Verifier ver{};
    basalt::core::VerifyHits vh{};
    // --diag-fixed-experts: the windows' residency tables, no expert in VRAM (the host's, and one per card), so the CPU
    // pool computes every row of a window whatever the cards hold
    std::vector<int32_t> fixed_res{};
    std::vector<std::pair<int, int32_t*>> fixed_res_d{};
    // Layer split: `ver` runs layers [0, K1) and hands its residual to the next stage's verifier, and so on; the
    // last runs the head.  The hand-offs are mapped pinned memory, portable: a stage on another GPU reads it.
    basalt::core::Verifier ver_same{};
    SplitDrive split_drive{};
    SplitDrive split_drive_b{};
    basalt::core::Verifier ver_b{};   // pipelined windows: the second chain over the same sessions (stage 0)
    void* pair_snap{};
    std::vector<float*> hand_hosts{};
    float* hb_host{};
    int n_stages{};
    bool pipe_on{};
    basalt::core::PoolMultiFn win_pool_fn{};
    void* win_pool_user{};
    std::vector<basalt::core::SessionState> rviews{};
    std::vector<std::vector<basalt::core::SessionState>> sviews{};   ///< a layer split's later stages' views of a slot's state, per stage and slot
    basalt::core::SessionState* rsp{};
    // A layer split's mid-prompt checkpoints: when the last stage reports a chunk, the earlier ones already read
    // the next, so each stage saves its own part when it reaches a checkpoint position (the same rule as the main card's:
    // every `prompt_cache_every` tokens from where the request resumed), and the last stage puts them together.
    std::mutex part_mu{};
    std::map<int64_t, std::vector<ConvCheckpoint>> part_at{};   // position -> one part per stage
    std::vector<int64_t> part_next{};
    bool all_experts_resident{};
    // --expert-profile-save: what the adaptive tier learned, kept across restarts (opt-in; off: `heat` stays empty
    // and nothing below runs).  It needs the adaptive tier's counts and the residency table.
    std::vector<double> heat{};
    Clock::time_point profile_saved_at{};
    cudaStream_t adapt_stream{};
    cudaEvent_t adapt_ev{};
    bool peer_landing{};
    std::vector<uint8_t> xlanding{};
    cudaEvent_t refill_start{};
    bool adapt_fast{};
    float fast_decay{};
    struct XSwap { int32_t layer, in, out, lout, slot; uint64_t off; bool xchg, p2p; int source; };
    bool peer_excl{};
    bool xq_across{};
    std::vector<XSwap> xq{};
    int xq_stage{};
    // since the start: the swaps the rounds queued, and those a round left for a later one (no free RAM place)
    int64_t xq_swapped{};
    int64_t xq_noplace{};
    std::vector<uint8_t> xq_copy_ok{};
    int S{};
    int S_mtp{};
    std::vector<int32_t> res_at_start{};
    std::vector<int32_t> peer_at_start{};
    int64_t rounds{};
    std::optional<basalt::spec::SuffixDrafter> sfx;
    std::optional<basalt::spec::DraftPolicy> policy;
    bool mrope_identity{};
    std::vector<const float*> row_ptr{};   ///< the prompt path's rows of a picture, by position

    // ---- the vision path: pictures' rows, and each slot's rows of the image position table (slot_vision.hpp)
    struct SlotVision {
        int range = 0;                 ///< the table's rows this slot's rotary positions read (0: the identity rows)
        int32_t off = 0;               ///< its rotary offset: range * cells with a range, else its pictures' shift
        VisFold fold;                  ///< the pictures a restored running state named by their sum only
        std::vector<VisImg> imgs;      ///< the pictures in its conversation after those, by position
    };
    static constexpr size_t kHeadBytes = 2 * sizeof(int32_t) + kVisHeadBytes;   ///< the PLE hash's last two tokens, the pictures
    std::vector<SlotVision> vis_slot{};
    bool release_kept_own();
    bool keep_own_ = false;            ///< another admission's read follows at once: a read keeps its own buffers for it (round_begin gives them back)
    bool read_no_split_ = false;       ///< the read in hand needs the main card alone (pictures, a slot's own table rows)
    int64_t mrope_cells() const { return o.max_context + 64; }
    /// slot b's rotary offset into the image position table (SlotVision::off; 0: the identity rows)
    int32_t vis_rope_offset(int b) const { return mrope_host.empty() ? 0 : vis_slot[(size_t) b].off; }
    /// The slot's pictures as given. `rows`: a read that looks up picture cells is ahead, so the slot takes a range of the
    /// table; else it gives its range back and reads the identity rows shifted by its pictures (the rows of every text cell
    /// past them).
    bool vis_set(int b, const VisFold& fold, std::vector<VisImg> imgs, bool rows, std::string& e);
    /// The first cell a read or window from `pos` on may still look up: the indexer rotates a block of cells at its
    /// first cell once its last one is written.
    int64_t vis_open_cell(int64_t pos) const { return pos - pos % basalt::kernels::qsa_real_shapes().idx_block; }
    void vis_select(int b);            ///< the prompt path reads the table rows of slot b (the current device and every stage's)
    void vis_unselect();
    bool vis_attach(int64_t tokens, std::string& e);
    void vis_detach();
    bool vis_encode(const std::vector<float>& patches, basalt::vision::Size sz, std::vector<float>& rows, std::string& e);
    basalt::model::Result slot_embeddings(int b, const float* rows, int n_rows, int64_t pos, basalt::model::ImageGrid grid);
    int64_t vis_attached_tokens = 0;
    void* vis_own_buf_ = nullptr;
    std::vector<std::pair<int32_t, int32_t>> vram_evicted{};   // (residency index, slot) the shrinks took
    int64_t chunk_full{};
    int64_t kKvGrowCells{};
    static constexpr int64_t kKvWindowCells = 2* basalt::kernels::kVerifySegMaxT + 64;   // a decoding session's next window
    static constexpr int64_t kPeerTakeCells = 32768;   // a fit backing this many new cells hands its experts to the peer
    int64_t kv_moves{};
    std::chrono::steady_clock::time_point kv_mapped_at{};   // last session_kv_map timestamp (paged-driver telemetry settles after)
    int64_t kv_ceiling_sent = -1;   // the elastic KV's ceiling the server was last told (INFO elastic_kv_ceiling)
    int cobatch_t2_sent = -1;
    int cobatch_ring10_sent = -1;
    int cobatch_df2_sent = -1;
    int cobatch_qsa_sent = -1;
    int planner_tier1_sent = -1;
    int planner_qsa_sent = -1;
    int planner_pcie_sent = -1;
    int planner_quantum_sent = -1;
    void planner_telemetry_note();
    void cobatch_telemetry_note();
    /// the last kv_fit, graph_room or df_rings refused for want of room (it waits or is refused), not for an error
    bool kv_short{};
    bool kv_keep_routed{};   // an admission while slots decode: a shrink keeps their routed experts
    // a solo request's fits before its prompt read leave their handoffs to the peer to that read: (peer slot, its
    // expert, the expert it takes), done by the split's loan of the slot or else before the first window
    bool peer_defer{};
    std::vector<std::array<int32_t, 3>> peer_due{};
    int64_t peer_due_off{}, peer_due_lent_n{};
    bool batch_spec{};
    /// the solo conversation's draft K/V waits in slot 0's store while a request in another slot holds the main one
    bool solo_draft_in0{};
    int S_all{};
    // the batch slots' sessions (the shared rounds run them), their driver state, the last window's picks and rows, its
    // commit while it runs beside the drafts, and the slots whose next cells wait for a prompt read beside them
    basalt::model::BatchShared slot_shared{};
    int32_t win_out[basalt::kernels::kVerifyMaxT] = {};
    int win_rows{};
    int win_segs{};
    bool commit_open{};
    bool batch_early_ = false;
    std::string batch_early_err_;
    std::vector<uint8_t> kv_wait{};
    bool slot_windows(QfnSession* const* ss, const basalt::model::DecodeRequest* reqs, int n, std::string& e);
    bool commit_settle(std::string& e);
    bool df2_flush(std::string& e) { return !df_on || dflash2.join_early(ver.stream(), e); }
    /// After a batch window: the rate the staged copies reached beside the pool (the GPU's own stamps and the host planner's copy counts),
    /// a running mean that sets the bus share of both planners.
    void measure_link();
    using Observation = basalt::core::plan::Observation;
    Observation window_;
    bool verify_read_ = false;
    void record_observation(const Observation& sample, bool chunk = false);
    double link_gbps_ = 0.0;
    int64_t link_n_ = 0;
    double bt_draft{};
    int64_t bt_slotwin{};
    int64_t bt_dr_off{};
    int64_t bt_dr_acc{};
    bool logit_hash{};
    std::vector<float> lh_buf{};
    using Demand = basalt::core::plan::SessionDemand;
    Demand demand_;
    basalt::core::ConversationCache* conversations_ = nullptr;
    basalt::core::moe::ParkedDemand parked_{true};   ///< weights rounded to float, as this tier has always priced them
    std::vector<float> recent_hit_;
    double expected_kept() const;
    int expected_rows(int64_t remaining) const;
    void protect_parked(int64_t remaining = 0);
    struct Resume {
        Demand::Profile prefix;
        std::vector<int> active;
        int64_t remaining = 0;
    } resume_;
    bool wake_pending_ = false;
    bool wake_prefix();
    bool resume_fence(std::string& err);
    std::vector<Demand::Slot> routes_;   ///< by slot, keeping the prompt reads' routes for the loan's refill
    std::vector<int> route_slots_;
    static void route_pool(void* user, const float* x, const int32_t* ids, int64_t rows, int64_t k,
                           float* out, int64_t layer);
    bool route_begin(const int* slots, const int* lens, int n, std::string& err);
    void flush_slot_routes(int b, bool prompt = false);
    void route_end(const int* slots, const basalt::model::DecodeRequest* reqs, int n, bool ok);
    bool batch_adapt{};
    int64_t ba_win{};
    int64_t ba_swaps{};
    int64_t ba_rounds{};
    int64_t ba_swaps_l{};
    int64_t ba_rounds_l{};
    int64_t ba_h_l{};
    int64_t ba_m_l{};
    int64_t ba_noplace{};   // the batch rounds' swaps deferred for want of a free RAM place
    double ba_ms{};
    JobRunner ba_thr{};   // queues the adaptive copies beside the windows
    bool ba_job{};
    /// waits for the adaptive copies the worker is queuing: they read the round (xq) and write its results (xq_copy_ok)
    void ba_join() {
        if (ba_job) ba_thr.join();
        ba_job = false;
    }
    double bt_run{};
    double bt_commit{};
    double bt_wait0{};
    double bt_pool0{};
    int64_t bt_miss0{};
    int64_t bt_hits0{};
    int64_t bt_pcie0{};
    int64_t bt_windows{};
    int64_t bt_rows{};
    int64_t bt_tokens{};
    Clock::time_point bt_start{};
    bool ov_active{};
    std::function<bool ()> ov_post{};   // what the overlapped read's thread does right after its last chunk

    int64_t part_slots(const PfPart& p, int64_t c);
    uint64_t part_bytes(const PfPart& p, int32_t first);
    int init_prompt_paths();
    bool split_region(PromptStage& st, int64_t cells, int64_t chunk, int64_t l0, int64_t l1, SplitRegion& region);
    basalt::core::Verifier& stage_ver(int st);
    int pcie_num_of(double f);
    basalt::core::Verifier& stage_verb(int st);
    bool fixed_experts(basalt::core::VerifyHits& h, int dev);
    void res_upload();
    using Migration = basalt::core::plan::Migration;
    Migration migration_;
    Migration::Window prices_;
    std::vector<basalt::core::PeerExperts*> migration_peers_;
    std::vector<int> lane_devices_;   ///< the card of each lane, the primary first
    std::vector<double> memory_rates_;
    double migration_remaining_ = 0, refill_charge_ms_ = 0;
    int64_t learned_windows_ = 0, planned_windows_ = 0;
    basalt::core::plan::LayerLedger ledger_;   ///< decayed sums behind prices_.layers, from the windows' clocks
    void reset_migration();
    void rebuild_lanes();
    std::map<int, int64_t> peer_reserves_;
    basalt::core::PeerExperts& tier(size_t index) const { return index ? *xpeers[index - 1] : peer; }
    std::vector<int32_t> peer_ranking();
    bool switch_peer(size_t index, bool attach, int64_t reserve, std::string& err);
    bool refill_peer(size_t index, bool wait, std::string& err);
    void observe_migration(const basalt::core::plan::Traffic& exposed_stage);
    std::string migration_note() const;
    std::string layer_note() const;
    void apply_pending(bool wait);
    bool xq_round(int64_t remaining = 0);
    bool xq_advance();
    bool xq_drain();
    void save_profile(const char* why);
    void make_view(basalt::core::SessionState& v, int b, size_t stage = 0);
    int32_t loan_plan(int64_t live, int64_t& chunk);
    void relend();
    bool home_given_up(int64_t live, std::string& e);
    bool vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply = nullptr);
    int64_t cache_floor_slots();
    int64_t kv_ceiling();
    void kv_ceiling_note();
    bool move_routed_below(int64_t first, const char* why, std::string& e,
                           const std::vector<serve_loans::LentEntry>* lent_out = nullptr);
    bool kv_drain(std::string& e);
    void warm_solo_graphs();
    /// `self`: the slot whose own allocation this is; beside slots that keep every expert resident it is refused (kv_short)
    /// instead of shrinking the cache
    /// `optional`: a trade the planner may decline (a promotion, a drafter's rings, the CLOCK pool's own growth). What a
    /// window cannot run without (the default) also takes the CLOCK pool's pages above its minimum before it is refused.
    bool graph_room(uint64_t bytes, std::string& e, const char* what = "batch window graphs",
                    const basalt::core::SessionState* self = nullptr, bool optional = false);
    /// Slots running together keep every expert resident (several slots on the zero-doorbell windows, every expert in
    /// VRAM): then the slots other than `self` that hold cells, else 0
    int resident_peers(const basalt::core::SessionState& self);
    // Slots with a draft row share the pool. A fresh binding starts at the restored position.
    bool df_rings_optional(int b, int64_t pos, std::string& e, bool* fresh_out = nullptr, bool admission = false);
    int df_dm_limit() const { return ver.dm_rows() > 0 ? ver.dm_rows() : basalt::kernels::kVerifyDmMaxT; }
    int round_rows(int slots, int cap, int window) const {
        if (!ver.zero_doorbell()) {
            // A wider round cut into device-planned windows runs one row a slot: a second window's commit and
            // the drafter's rings between two windows of a round cost more than drafts return there.
            const int dm = df_dm_limit();
            if (split_rounds_ && slots > dm) return slots;
            return std::min(cap, std::max(slots, dm));
        }
        const int want = slots * window;
        return cap > 0 && want >= 2 * cap ? want / cap * cap : cap;
    }
    /// The rows of one window of a split round: what the device-planned tail holds. Without a cost plan to share a
    /// round's rows out evenly, the planned slots' even share of them, so no window is left a few rows.
    int split_window_rows() const {
        const int dm = std::min(df_dm_limit(), ver.max_t());
        const int n = (int) planned_slots_.size();
        if (batch_spec || n <= dm) return dm;
        const int windows = round_windows(n, dm);
        return (n + windows - 1) / windows;
    }
    int df_budget(int running, int eligible) const {
        if (S <= 1 || !df_on) return 0;
        if (solo() || turns) return 1;
        const int cap = std::min(ver.max_t(), ver.zero_doorbell() ? basalt::kernels::kVerifyMaxT
                                                                 : basalt::kernels::kVerifyHostMaxT);
        return batch_spec ? draft_ring_budget(running, round_rows(running, cap, S), eligible) : 0;
    }
    bool df_cobatch_no_draft() const {
        const int running = std::max(1, slots_running_);
        return !live_draft_ || df_budget(running, running) == 0;
    }
    bool reclaim_rings(int64_t deficit);
    /// The batch windows' graphs captured at the start, so no round captures (QfnSession::window_rows_class trims a
    /// round's draft rows down to a captured count): every row count up to kBatchGraphDense, then multiples of
    /// kBatchGraphStep up to the verifier's rows, while the VRAM left stays above the reserve.
    static constexpr int kBatchGraphDense = 64, kBatchGraphStep = 16;
    bool batch_graphs_warm = false;
    void warm_batch_graphs();
    /// Slot 0 reads two internal prompts through the real read path, one a full chunk and a one-row tail, one of an odd half chunk, so the
    /// first request pays no lazy module load or cuBLAS algorithm pick at its chunks' shapes.  The slot, its cells and the
    /// loan end as after any request.
    bool warm_prompt_path(QfnSession& s, std::string& err);
    bool cache_regrow(std::string& e);
    bool peer_take(const std::vector<int32_t>& off, std::string& e);
    void peer_due_lent(std::vector<std::pair<int32_t, int32_t>>& lent);
    bool peer_due_apply(std::string& e);
    bool kv_fit(basalt::core::SessionState& s, int64_t cells, std::string& e, bool shrink = true, int64_t min_cells = -1);
    bool kv_release(basalt::core::SessionState& s, int64_t cells, std::string& e, bool regrow = true, bool to_zero = false);
    int64_t slot_cells(const basalt::core::SessionState& u, int64_t positions) const;
    uint64_t row_hash(int t);
    void enc_command(const std::string& cmd);
    // ---- the solo path: a start without slots runs the verifier's solo windows (qfn_solo.cpp)
    int64_t pool_headroom() const { return bslot_ss.empty() || turns ? 0 : (int64_t) kGraphHeadroom; }   ///< device memory a pool keeps free for window graphs
    bool turns{};   ///< the slots exist but their K/V has no batch kernels: each slot's window is a solo window, in turn
    bool solo() const { return bslot_ss.empty(); }
    bool draft_cells() const { return mtp_on && (batch_spec || solo()); }
    int df_read_sess = 0;   ///< the block drafter's session a prompt read commits to (its slot)
    basalt::model::Result solo_window(int b, const basalt::model::DecodeRequest& r);
    const std::function<void()>* solo_hook_ = nullptr;   ///< run once the lone slot's draft kernels are launched
    bool solo_enter(int b, int64_t pos);
    void solo_leave(std::string& e);
    void finish_window(std::string& e) {
        drain_auto_draft();
        (void) df2_flush(e);
        if (solo() || turns) solo_leave(e);
    }
    basalt::core::SessionState* solo_bound_ = nullptr;
    int solo_b_ = -1;
    bool read_others_ = false;   ///< the prompt read now is a slot's while other slots decode: its windows are batch windows
    basalt::model::Result solo_kept(int keep);
    basalt::model::Result solo_draft(int32_t anchor, int64_t pos, int n);
    basalt::model::Result solo_draft_block(int32_t anchor, int64_t pos);
    basalt::model::Result solo_draft_end(int32_t* ids, float* conf, int max_n, int& n);
    basalt::model::Result solo_bias(const float* bias);
    basalt::model::Result slot_bias(int b, const float* bias);
    std::vector<std::vector<float>> slot_bias_;   ///< (turns) each slot's logit bias, empty: none
    int bias_bound_ = -1;                         ///< the slot whose bias the verifier holds, -1: none set
    bool bias_any_ = false;                       ///< some slot has had a bias
    int32_t solo_out[basalt::kernels::kVerifySegMaxT] = {};
    int solo_rows_ = 0, solo_T_ = 0;
    int64_t solo_pos_ = 0;
    bool solo_gpu_pen_ = false;
    int solo_gpu_pen_slot_ = 0;
    bool auto_draft_pending_ = false;
    const uint32_t* host_yield_d_ = nullptr;
    bool overlap_window_capable() const {
        return df_on && ver.is_all_resident() && ver.df_taps_event() != nullptr && !pipe_on;
    }
    void set_host_yield_flag(const uint32_t* dev_flag, const uint32_t* host_flag) {
        (void) host_flag;
        host_yield_d_ = dev_flag;
    }
    void arm_auto_draft(int slot);
    basalt::model::Result draft_block(int slot, int32_t anchor, int64_t pos, int32_t* ids, float* prob, int cap, int& n);
    void drain_auto_draft() {
        if (df_on && auto_draft_pending_) {
            dflash2.drain_cond(ver.stream());
            auto_draft_pending_ = false;
        }
    }
    basalt::model::Result rollback_speculative_window(int b, int64_t target_pos, int64_t target_ids_len);
    bool slot_rollback_pen_ring_delta(int b, int32_t delta, bool& exact_ok, std::string& e);
    int32_t solo_draft_[basalt::core::kMtpChainMax + 16] = {};
    float solo_conf_[basalt::core::kMtpChainMax + 16] = {};
    int solo_n_ = 0, solo_kept_ = 1;
    bool solo_early_ = false;   // the block drafter committed the window's rows from its taps (Dflash2Drafter::commit_after)
    std::string solo_early_err_;
    bool solo_own_ = false;
    basalt::core::DraftCumAdapt solo_cum_{draft_table()};
    // --exp mtp_rule=1: the cost-aware draft rule (DraftRule) for the solo windows' chains and windows
    bool solo_rule_on_ = false;
    bool solo_skip_on_ = false;   // mtp_skip: a round makes no drafts when the rule expects none to pay
    struct MtpRule {
        basalt::core::DraftRuleAdapt adapt{};
        basalt::core::DraftRule current{};
        std::chrono::steady_clock::time_point start{};
        int64_t next_pos = -1;
        bool skipped = false;
    };
    MtpRule solo_rule_{};
    void observe_chain(MtpRule& rule, bool own, int rows, int keep, int row0, const int32_t* picks);
    basalt::model::Result draft_chain(MtpRule& rule, float th, int store, const float* rows, int T,
                                       const int32_t* picks, int64_t p, int a, int32_t* ids, float* prob, int& n);
    // ---- what a slot's session asks of the engine (qfn_slots.cpp)
    basalt::core::SessionState& slot_state(int b);
    basalt::core::SessionState& stage_state(size_t k, int b);   ///< slot b's state on stage k of a layer split (0: the main card)
    bool stage_regions(size_t k, int b, std::vector<basalt::core::DeviceRegion>& out, std::string& e);
    bool cards_idle(const char* what, std::string& e);
    bool zero_slot(int b, std::string& e);
    basalt::model::Result slot_kv_back(int b, int64_t positions);
    void slot_kv_trim(int b, int64_t positions);
    void room_take();
    uint64_t slot_room_wanted(int b, int64_t positions);
    uint64_t read_room_wanted(int slot, int64_t pos, int64_t tokens, bool window_eligible = true, uint64_t* loan_cost_bytes = nullptr);   ///< qfn_read.cpp: what a read of `tokens` lacks for buffers of its own
    int64_t room_above_reserve() const;   ///< free device memory past the reserve and the window graphs' room
    int64_t slot_kv_bytes(int b);
    std::string kv_line(int b);
    size_t running_bytes(int b);
    bool slot_running_state(int b, int64_t pos, bool save, basalt::core::RunningState& s, std::string& e);
    bool slot_running_restored(int b, int64_t pos, const uint8_t* head, std::string& e);
    size_t slot_cells_bytes(int b, int64_t positions);
    bool slot_save_cells(int b, std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e);
    bool slot_restore_cells(int b, const std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e);
    // Per-slot Tier-3 NVMe clean_on_nvme extent keys [0..n_clean): invariant I3.
    std::vector<std::vector<uint64_t>> slot_nvme_clean_{};
    int64_t slot_nvme_extent_cells_ = 0;
    void nvme_clean_clear(int b);
    void nvme_clean_invalidate_from(int b, int64_t pos);
    void nvme_clean_mark(int b, int64_t extent_cells, const std::vector<uint64_t>& ekeys);
    bool slot_direct_arena_kv_capable(int b) const;
    bool slot_park_direct_arena(int b, basalt::core::ConversationStore& store,
                                const basalt::core::ConversationCheckpoint& live,
                                const std::vector<basalt::core::ConversationCheckpoint>& checkpoints, bool cvec,
                                bool& parked, std::string& e);
    bool slot_restore_direct_arena(int b, basalt::core::ConversationStore& store,
                                   const basalt::core::ConversationStore::Match& match,
                                   basalt::core::ConversationCheckpoint& live_out,
                                   std::vector<basalt::core::ConversationCheckpoint>& checkpoints_out, bool& cvec_out,
                                   std::string& e);
    void slot_set_history(int b, const int32_t* tokens, int64_t n);
    /// `self`: the slot's session (a short part is read through its windows: solo when the slot runs alone, else a one-segment batch window); null: the prompt path only
    int64_t slot_read(int b, const basalt::model::PrefillRequest& r, std::string& e, QfnSession* self = nullptr);
    static constexpr int64_t kReadFailed = 1, kReadRefused = 2;   ///< slot_read's results other than 0
    bool read_finish(int b, std::string& e);
    bool read_windows_ok(int64_t a, int64_t b) const;
    bool read_windows(QfnSession& self, const int64_t* ids, int64_t a, int64_t b, const basalt::model::PrefillRequest& r, std::string& e);
    bool round_begin(int running, std::string& e);
    bool plan_decode_round(std::vector<int>& slots, const std::vector<int64_t>& remaining, std::string& e);
    void observe_decode_window(int rows, int slots, int tier2, double ms);
    bool plan_quantum(std::vector<int>& slots, const std::vector<int64_t>& remaining, std::string& e);
    bool admit_gdn(int b, const basalt::model::PrefillRequest& r, std::string& e);
    bool migrate_gdn(int b, bool tier2, std::string& e, bool discard = false);
    double step_ms(int slots) const;
    bool every_expert_vram() const;
    bool online_prefill() const;
    uint64_t slot_grow_bytes(int slot, int64_t positions);
    double prefill_read_ms(int64_t pos, int64_t rows, bool delta, uint64_t grow = 0);
    bool auto_short_read(int64_t pos, int64_t rows, bool tier2, bool delta = false, uint64_t grow = 0);
    basalt::model::PrefillSchedule prefill_read_cap(int64_t rows, int64_t pos, const std::vector<int64_t>& remaining,
                                                    uint64_t grow = 0);
    PrefillCost prefill_cost(PrefillRead read, bool with_peer) const;
    PrefillCost read_cost(int64_t rows, bool delta) const;
    void observe_prefill_read(const Observation& sample, int64_t pos, bool delta);
    double prefill_refill_ms(uint64_t bytes) const;
    double refill_ms_per_byte_ = 0.0;
    double loan_layout_ms_ = 0.0;
    double verify_read_ms(bool tier2) const;
    void observe_verify_read(bool tier2, int rows, double ms);
    bool reclaim_prefill_clock(uint64_t bytes, std::string& err);
    /// Return up to the available surplus, rounded to the mapping granularity.
    bool reclaim_clock_to(int64_t floor_cells, uint64_t bytes, std::string& err, const char* what = "prefill");
    /// What a required allocation that is `short_bytes` short takes from the CLOCK pool above its minimum (kv_fit and
    /// graph_room, before they refuse). False with `err` empty: the pool had nothing to give.
    bool clock_gives(int64_t short_bytes, std::string& err);
    uint64_t prefill_clock_bytes(int64_t cells) const;
    int64_t prefill_clock_floor();
    int64_t clock_min_cells() const;   ///< the CLOCK pool's smallest size in slots; 0 without a pool that resizes
    void prepare_prefill_rates();
    double prefill_sm_hz_ = 0.0;
    double prefill_vram_gbps_ = 0.0;
    double prefill_link_gbps_ = 0.0;
    std::vector<int64_t> prefill_decode_remaining_;
    VerifyReadTiming verify_read_timing_[2];
    PrefillTiming prefill_timing_[2][3];  ///< residency and PrefillRead
    std::vector<int64_t> qsa_window_end_;   ///< logical positions through each slot's next verify window
    int64_t qsa_working_pages_ = 0;
    std::array<double, basalt::kernels::kMaxBatchSlots + 1> decode_step_ms_{};
    std::vector<int> quantum_fifo_;
    std::vector<int> quantum_group_;
    int quantum_left_ = 0;
    int quantum_size_ = 0;
    int quantum_width_ = 0;
    bool plan_clock(int64_t working_pages, double qsa_ms, bool changed, std::string& e);
    double loan_price_ms(int64_t larger, int64_t smaller);
    double expert_tail_ms(uint64_t bytes, bool more);
    double prefill_work_rows_ = 0;
    /// What slot b's verify window costs by physics (model/verify_cost.hpp); false when the slots draft nothing.
    bool verify_cost_prior(int b, basalt::model::VerifyCostPrior& p);
    double decode_link_gbps() const { return link_gbps_ > 0.0 ? link_gbps_ : drive.d.bus_gbps; }
    double miss_ms_ = 0.0;
    double measured_link_ms_ = 0.0;
    double cpu_miss_ms_ = 0.0;
    double pcie_miss_ms_ = 0.0;
    /// A window of more rows than the device-planned tail holds plans its experts on the host and fetches the staged
    /// ones on its own stream, behind the device's own groups: the pool and that fetch end a layer together, or one
    /// of them waits.
    bool past_tail(int rows) const { return ver.dm_rows() > 0 && rows > ver.dm_rows(); }
    /// What the windows measured, those the tail holds first (all of them where there is no tail) and those past its
    /// rows second: the experts a window misses, and for the windows past the tail the pool's time for an expert
    /// with no staged copy beside it and the device's own work between a layer's ring and its join.
    struct StagedPlan {
        double misses = 0.0;
        WindowRate cpu_free;
        double chain_ms = 0.0;
    };
    StagedPlan staged_plan_[2];
    WindowRate staged_link_;   ///< the link's time per staged expert of a window past the tail
    StagedLoss staged_loss_;   ///< what a staged expert's copy still costs that window's pool
    std::vector<WindowEvidence> window_evidence_;   ///< by the slots of a round wider than the device-planned tail
    bool split_rounds_ = false;    ///< such a round runs as device-planned windows
    bool evidence_wide_ = false;   ///< the round planned last was one of them
    Clock::time_point planned_at_{};
    std::vector<double> gdn_cover_ms_;   ///< CPU tail by decode width, excluding prompt windows
    double gdn_h2d_gbps_ = 0.0;
    double gdn_d2h_gbps_ = 0.0;
    double last_ms_wait_ = 0.0;
    double last_ms_run_ = 0.0;
    int64_t last_cpu_misses_ = 0;
    int64_t last_pcie_misses_ = 0;
    int measured_windows_ = 0;
    std::vector<float> prior_usage_;
    std::vector<float> decode_usage_;
    uint64_t decode_usage_generation_ = 0;
    std::vector<int> planned_slots_;
    std::vector<int> draft_slots_;   ///< planned slots with a next token and device-backed recurrent state
    uint64_t last_qsa_misses_ = 0;
    double clock_before_ms_ = 0.0;
    double clock_price_ms_ = 0.0;
    int32_t clock_trial_from_ = 0;
    bool clock_retry_ = true;
    bool clock_warming_ = false;
    bool live_draft_ = true;
    bool plain_sample_ = false;
    std::vector<DraftEvidence> draft_evidence_;   ///< by the number of slots in the round
    int evidence_slots_ = 0;      ///< the width and kind of the round planned last, which the next plan scores
    bool evidence_drafts_ = false;
    uint64_t evidence_captures_ = 0;
    int rounds_since_plan_ = 0;
    bool round_dirty_ = false;    ///< the round moved state or bound a fresh drafter ring: not evidence
    double draft_round_ms_ = 0.0;
    int64_t draft_round_kept_ = 0;
    int64_t draft_round_offered_ = 0;
    /// The running totals behind a window's time (core/window_parts.hpp), over both verifier chains.
    bool window_parts(basalt::core::WindowParts& p) const;
    basalt::model::Result probe_env(basalt::program::ProbeEnv& env);
    basalt::model::Result probe_command(const std::string& line);
    bool probe_adapt(const std::string& cmd, std::string& e);
    bool sleep_cache(bool down, int64_t& slots, std::string& e);
    bool vram_reserve(int64_t mib, int64_t& slots, std::string& e);
    basalt::program::serve::LookupCounts lookup_counts_now() { return lookup_counts(); }
    std::vector<basalt::model::ModelSession::CardExperts> cards_experts();
    std::string info_words();
    std::vector<int64_t> read_ids_{};   ///< the prompt being read (the PLE warm-up thread reads it)
    std::set<int> reading_{};          ///< the slots whose prompt read is open
    bool regrow_due_ = false;          ///< the cells gave room back that the expert cache has not mapped again
    Clock::time_point last_window_end_{};
    Clock::time_point round_rb0_{};
    double bt_gap{}, bt_up{};
    struct DispSnap { double wait = 0, pool = 0, host = 0, plan = 0, actq = 0, jobs = 0, run = 0; int64_t misses = 0, entries = 0, hits = 0, pcie = 0, peer = 0; } bt_ds{};   ///< the dispatch counters at the last window report
    int slots_running_ = 1;            ///< the slots of the last round

    int init_prompt();
    int init_verify();
    int init_tiers();
    int init_memory();
    int capture_windows();
};


}  // namespace basalt::models::qwen4exp::serve
