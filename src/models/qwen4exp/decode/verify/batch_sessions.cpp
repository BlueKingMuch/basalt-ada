#include "basalt/core/device_copy.hpp"
#include "common.hpp"
#include "expert_plan.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::core {
using namespace verify_detail;

// ================================ BATCH WINDOWS (see init_slots) ================================

bool Verifier::init_slots(const std::vector<SessionState*>& slots, std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr || ss_ == nullptr) { err = "verify: init_slots before init"; return false; }
    if (slots.empty() || (int) slots.size() > basalt::kernels::kMaxBatchSlots) {
        err = "verify: init_slots needs 1.." + std::to_string(basalt::kernels::kMaxBatchSlots) + " sessions";
        return false;
    }
    for (SessionState* x : slots) {
        if (x == nullptr || x->layer_lo != ss_->layer_lo || x->layer_hi != ss_->layer_hi ||
            x->max_cells > ss_->max_cells || x->gdn_ord0 != ss_->gdn_ord0 || x->qsa_ord0 != ss_->qsa_ord0) {
            err = "verify: a slot's session is not carved like the stage's own (layer range, a context at most the stage's)";
            return false;
        }
    }
    const basalt::kernels::QsaShapes s = shapes_of(*g_);
    const size_t layers = (size_t) (le_ - lb_);
    const size_t peers = dm_ ? (dm_->pdev >= 0) + dm_->xp.size() : 0;
    const size_t timing_bytes = layers * sizeof(LayerTimes) +
                                (2 + peers * layers * 2 * 8) * sizeof(unsigned long long);
    if (!mapped(timing_bytes, (void**) &h_times_, (void**) &m_times_)) {
        err = "verify: the batch timing buffers failed";
        return false;
    }
    pool_times_.resize(layers);
    const int64_t S = (int64_t) slots.size(), CB = 2 + max_t_;
    const int64_t TS = (s.idx_block - 1) * g_->idx_key_dim, nQ = g_->n_qsa_layers();
    void* d = nullptr;
    if (!mapped((size_t) (S * CB * 4 + 16), (void**) &h_commitb_, (void**) &m_commitb_)) {
        err = "verify: the batch commit staging failed";
        return false;
    }
    if (!mapped((size_t) max_t_ * sizeof(basalt::kernels::SegRow), (void**) &h_segb_, (void**) &m_segb_)) {
        err = "verify: the batch segment staging failed";
        return false;
    }
    segf_cap_ = (int) std::min<int64_t>(max_t_, S);
    if (!mapped((size_t) segf_cap_ * sizeof(basalt::kernels::SegRow), (void**) &h_segf_, (void**) &m_segf_)) {
        err = "verify: the batch segment head staging failed";
        return false;
    }
    for (int i = 0; i < segf_cap_; ++i) { h_segf_[i] = basalt::kernels::SegRow{}; h_segf_[i].j = 1; }
    using namespace basalt::kernels;
    if (!mapped((size_t) (basalt::kernels::kQsaSegMaxRows + kVerifyMaxT) * sizeof(QsaSeg), (void**) &h_qseg_, (void**) &m_qseg_)) {
        err = "verify: the batch QSA table staging failed";
        return false;
    }
    std::fill_n(h_qseg_, basalt::kernels::kQsaSegMaxRows + kVerifyMaxT, QsaSeg{});
    if (!(qsa_dec_fused_supported(s))) {
        err = "verify: batch windows need the native QSA kernels";
        return false;
    }
    batch_stream_ = false;
    for (int64_t l = lb_; l < le_; ++l) {
        if (!is_qsa_layer(*g_, l)) continue;
        int64_t qi = 0;
        for (int64_t m = 0; m < l; ++m) qi += is_qsa_layer(*g_, m) ? 1 : 0;
        for (SessionState* x : slots) {
            const QsaState& st = x->qsa_states[qi];
            if (st.kv_mode > 1) {
                err = "verify: batch windows do not support ring KV mode";
                return false;
            }
            if (!st.kv_int8 && !st.kv_k8v5 && st.clock_min_slots == 0 && st.kv_mode != 0) {
                err = "verify: this fixed streaming format does not have batch windows";
                return false;
            }
            if (st.kv_rot && !st.kv_k8v5 && !st.kv_q4) {
                err = "verify: rotated INT8 K/V has no segmented batch kernel";
                return false;
            }
            batch_stream_ = batch_stream_ || st.kv_mode == 1;
        }
    }
    const uint64_t a = ((uint64_t) S * CB * 4 + 255) & ~255ull;
    const uint64_t b = (a + (uint64_t) S * std::max<int64_t>(nQ, 1) * TS * 4 + 255) & ~255ull;
    const uint64_t b1 = (b + (uint64_t) max_t_ * sizeof(basalt::kernels::SegRow) + 255) & ~255ull;
    const uint64_t b2 = (b1 + (uint64_t) segf_cap_ * sizeof(basalt::kernels::SegRow) + 255) & ~255ull;
    const uint64_t b3 = (b2 + (uint64_t) (basalt::kernels::kQsaSegMaxRows + kVerifyMaxT) * sizeof(QsaSeg) + 255) & ~255ull;
    const uint64_t HSb = (uint64_t) NG_HIST * ple_hc_dim() * sizeof(float);
    const uint64_t b4 = (b3 + (uint64_t) S * sizeof(float*) + 255) & ~255ull;
    const uint64_t b5 = (b4 + (uint64_t) max_t_ * HSb + 255) & ~255ull;
    if (cudaMalloc(&d, b5 + (uint64_t) std::max<int64_t>(nQ, 1) * S * sizeof(QsaSegSlot)) != cudaSuccess) {
        err = "verify: the batch buffers do not fit";
        return false;
    }
    arena_b_ = d;
    commitb_ = (int32_t*) d;
    tail_snap_b_ = (float*) ((uint8_t*) d + a);
    segb_ = (basalt::kernels::SegRow*) ((uint8_t*) d + b);
    segf_ = (basalt::kernels::SegRow*) ((uint8_t*) d + b1);
    d_qrows_ = (QsaSeg*) ((uint8_t*) d + b2);
    d_qsegs_ = d_qrows_ + basalt::kernels::kQsaSegMaxRows;
    d_ple_slots_ = (float**) ((uint8_t*) d + b3);
    ple_work_ = (float*) ((uint8_t*) d + b4);
    {   // static per-slot pointers: the PLE histories and, per QSA layer, the slots' caches and indexer state
        std::vector<float*> ph((size_t) S);
        for (int64_t i = 0; i < S; ++i) ph[(size_t) i] = slots[(size_t) i]->ple_hist;
        basalt::core::device_copy(d_ple_slots_, ph.data(), (size_t) S * sizeof(float*), cudaMemcpyHostToDevice);
        d_qslots_.assign((size_t) nQ, nullptr);
        QsaSegSlot* dev = (QsaSegSlot*) ((uint8_t*) d + b5);
        for (int64_t l = lb_; l < le_; ++l) {
            if (!is_qsa_layer(*g_, l)) continue;
            int64_t qi = 0;
            for (int64_t m = 0; m < l; ++m) qi += is_qsa_layer(*g_, m) ? 1 : 0;
            std::vector<QsaSegSlot> hs((size_t) S);
            for (int64_t i = 0; i < S; ++i) {
                const QsaState& st = slots[(size_t) i]->qsa_states[qi];
                QsaSegSlot& e = hs[(size_t) i];
                e.k_pool = st.k_pool; e.v_pool = st.v_pool; e.k_q = st.k_q; e.v_q = st.v_q;
                e.k_scale = st.k_scale; e.v_scale = st.v_scale;
                e.k_q4 = st.k_q4; e.v_q4 = st.v_q4; e.k_q80 = st.k_q80; e.v_q51 = st.v_q51; e.kv_fp4 = st.kv_fp4;
                e.page_table = st.page_table; e.host = st.host;
                if (st.kv_mode == 1) e.map = st.map;   // a resident slot keeps the null map the resolve skips
                e.tail = st.idx_tail; e.dead = st.idx_dead; e.pooled = st.idx_pooled;
                e.tail_snap = tail_snap_b_ + ((size_t) i * nQ + qi) * TS;
                e.block_pos = st.idx_block_pos; e.max_cells = (int32_t) st.max_cells;
                e.pooled_stride = (int32_t) st.idx_pooled_stride;
                e.mrope_off = (int32_t) slot_mrope_off((int) i);
                e.pooled_bf16 = st.idx_pooled_bf16;
            }
            basalt::core::device_copy(dev, hs.data(), (size_t) S * sizeof(QsaSegSlot), cudaMemcpyHostToDevice);
            d_qslots_[(size_t) qi] = dev;
            dev += S;
        }
    }
    slots_ = slots;
    gdn_ring_capacity_ = 0;
    for (SessionState* x : slots)
        if ((x->gdn_tier2 || x->gdn_device_arena != nullptr) && x->gdn_alloc > 0) ++gdn_ring_capacity_;
    if (gdn_ring_capacity_ > basalt::kernels::kGdnRingMaxSlots) {
        err = "verify: Tier-2 GDN slot count exceeds kGdnRingMaxSlots";
        return false;
    }
    if (gdn_ring_capacity_ > 0) {
        gdn_ring_layer_bytes_ = (size_t) gdn_rec_bytes(*g_, ss_->gdn_bf16);
        const uint64_t slot_bytes = 3ull * (uint64_t) gdn_ring_layer_bytes_;
        auto* ra = new KvArena();
        std::string aerr;
        if (ra->open({slot_bytes}, gdn_ring_capacity_, 1, aerr)) {
            gdn_ring_arena_ = ra;
            gdn_ring_vram_ = reinterpret_cast<float*>(ra->array(0));
            gdn_ring_owned_malloc_ = false;
            gdn_ring_backed_ = 0;
        } else {
            delete ra;
            void* rbuf = nullptr;
            if (cudaMalloc(&rbuf, (size_t) gdn_ring_capacity_ * (size_t) slot_bytes) != cudaSuccess) {
                err = "verify: 3-layer GDN rolling ring allocation failed";
                return false;
            }
            gdn_ring_vram_ = reinterpret_cast<float*>(rbuf);
            gdn_ring_owned_malloc_ = true;
            gdn_ring_backed_ = gdn_ring_capacity_;
        }
        if (!mapped(sizeof(basalt::kernels::GdnRingPlan), (void**) &h_gring_, (void**) &m_gring_) ||
            cudaMalloc((void**) &d_gring_, sizeof(basalt::kernels::GdnRingPlan)) != cudaSuccess) {
            err = "verify: GDN ring plan staging failed";
            return false;
        }
        cudaMemset(d_gring_, 0, sizeof(basalt::kernels::GdnRingPlan));
        int p_lo = 0, p_hi = 0;
        (void) cudaDeviceGetStreamPriorityRange(&p_lo, &p_hi);
        if (cudaStreamCreateWithPriority(&gdn_h2d_cs_, cudaStreamNonBlocking, p_hi) != cudaSuccess ||
            cudaStreamCreateWithPriority(&gdn_d2h_cs_, cudaStreamNonBlocking, p_hi) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_gdn_start_, cudaEventDisableTiming) != cudaSuccess) {
            err = "verify: GDN ring side streams/events failed";
            return false;
        }
        for (int i = 0; i < 3; ++i) {
            if (cudaEventCreateWithFlags(&ev_gdn_loaded_[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_gdn_done_[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_gdn_stored_[i], cudaEventDisableTiming) != cudaSuccess) {
                err = "verify: GDN ring stage events failed";
                return false;
            }
        }
    }
    if (gdn_ring_capacity_ > 0)
        basalt::log::info("basalt verify", "GDN ring capacity=%d slots, host-backed=%d", gdn_ring_capacity_, gdn_tier2_slots());
    batch_dm_ = dm_ != nullptr;
    slot_sp_.assign(slots.size(), sampling_);   // greedy until set_slot_sampling
    basalt::log::info("basalt verify", "batch windows of up to %lld sequences (layers [%lld, %lld))%s%s", (long long) S,
                 (long long) lb_, (long long) le_, batch_stream_ ? ", the slots' K/V streamed from RAM" : "",
                 gdn_ring_capacity_ > 0 ? ", 3-layer rolling GDN ring available" : "");
    if (dm_ != nullptr && dm_->stage_src != nullptr)
        basalt::log::info("basalt verify", "batch windows: a layer with %d+ CPU misses sends a share of them over PCIe to "
                          "CUDA0", dm_->stage_min);
    return true;
}

bool Verifier::bind_session(SessionState* s, std::string& err, bool fresh) {
    (void) fresh;
    if (s == nullptr || ss_ == nullptr) { err = "verify: bind_session without a session"; return false; }
    if (s == ss_) return true;
    if (!wait_commit(err)) return false;   // the last commit still works on the old session's state
    ss_ = s;
    return true;
}

int Verifier::solo_set_count() const {
    return (exec_[1] != nullptr || exec_nr_[1] != nullptr || commit_exec_ != nullptr) ? 1 : 0;
}

int Verifier::gdn_tier2_slots() const {
    return (int) std::count_if(slots_.begin(), slots_.end(), [](const SessionState* s) {
        return s->gdn_host_backed();
    });
}

uint64_t Verifier::gdn_ring_mapped_bytes() const {
    if (gdn_ring_arena_ != nullptr) return gdn_ring_arena_->mapped_bytes();
    if (gdn_ring_owned_malloc_) return 3ull * (uint64_t) gdn_ring_capacity_ * (uint64_t) gdn_ring_layer_bytes_;
    return 0;
}

bool Verifier::ensure_gdn_ring(int n_ov, std::string& err) {
    if (n_ov <= gdn_ring_backed_ || gdn_ring_arena_ == nullptr) return true;
    const uint64_t add = gdn_ring_arena_->grow_bytes(n_ov);
    if (add > 0 && graph_room && !graph_room(add, err)) return false;
    if (!gdn_ring_arena_->map(n_ov, err)) return false;
    gdn_ring_backed_ = (int) gdn_ring_arena_->cells();
    return true;
}

bool Verifier::trim_gdn_ring(int keep_ov, std::string& err) {
    if (gdn_ring_arena_ == nullptr || keep_ov >= gdn_ring_backed_) return true;
    const OnDevice on_device(device_);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("verify: trim_gdn_ring sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (!gdn_ring_arena_->unmap(std::max(0, keep_ov), err)) return false;
    gdn_ring_backed_ = (int) gdn_ring_arena_->cells();
    return true;
}

bool Verifier::warm_session(SessionState* s, std::string& err, bool fresh) {
    (void) fresh;
    if (s == nullptr || ss_ == nullptr) { err = "verify: warm_session without a session"; return false; }
    if (!wait_commit(err)) return false;
    SessionState* const home = ss_;
    ss_ = s;
    refresh_ar();
    bool ok = capture_commit(err);
    for (int T = 1; ok && T <= solo_max_t(); ++T) ok = capture(T, err);
    ss_ = home;
    return ok;
}

bool Verifier::solo_wave_fits(int T, int64_t pos0) const {
    if (T < 2 || ss_ == nullptr) return false;   // (one row is one wave either way)
    int64_t pool = -1;
    for (int64_t j = 0; j < ss_->qsa_alloc; ++j) {
        const QsaState& st = ss_->qsa_states[ss_->qsa_ord0 + j];
        if (st.kv_mode != 1 || st.clock_min_slots <= 0) continue;
        const int64_t live = st.clock_arena != nullptr ? st.clock_arena->cells() : st.n_slots;
        pool = pool < 0 ? live : std::min(pool, live);
    }
    if (pool <= 0) return false;
    const basalt::kernels::QsaShapes sh = shapes_of(*g_);
    const int64_t need = std::min<int64_t>((pos0 + T + sh.page_size - 1) / sh.page_size + 2,
                                           T * basalt::kernels::kv_stream_row_pages(sh, cap_));
    return need <= pool;
}

bool Verifier::warm_graphs(std::string& err) {
    refresh_ar();
    if (!capture_commit(err)) return false;
    for (int T = 1; T <= solo_max_t(); ++T)
        if (!capture(T, err)) return false;
    // with streamed K/V the one-wave variants of the multi-row windows too, so a short context never captures mid-reply
    if (solo_wave_fits(2, 0)) {
        solo_one_wave_ = true;
        for (int T = 2; T <= solo_max_t(); ++T)
            if (!capture(T, err)) { solo_one_wave_ = false; return false; }
        solo_one_wave_ = false;
    }
    // the batch windows' graphs, one per row count, are captured by their first window (stage_batch), their room made
    // from the expert cache then, so a start holds none of them
    return true;
}

}  // namespace basalt::core
