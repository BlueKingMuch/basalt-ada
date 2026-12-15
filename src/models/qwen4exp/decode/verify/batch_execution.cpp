#include "common.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/log.hpp"
#include "cpu_warm.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// The graph's own stream is complete by the time the picks are visible.
// The host and peer clocks have unrelated epochs. Anchor each measured
// duration at the ring publication, subtract local work up to the join
// and bound the exposed remainder by the actual wait/consume interval.
void Verifier::batch_work(plan::Observation& out) const {
    const auto span = [](auto a, auto b) { return b > a ? (b - a) * 1e-6 : 0.0; };
    const auto* graph = graph_times(h_times_);
    const double gpu = span(graph[0], graph[1]);
    if (next_) next_->batch_work(out);
    if (!batch_used_pool_) { out.gpu(gpu, 0); return; }
    double stalls = 0;
    const auto row = (uint64_t) g_->n_embd * sizeof(float);
    const auto x = (uint64_t) last_t_ * row;
    const auto xq = batch_used_dm_ ? (uint64_t) last_t_ * dm_->xq_stride / dm_rows_ : 0;
    for (size_t i = 0; i < pool_times_.size(); ++i) {
        const auto& t = h_times_[i];
        const auto& pool = pool_times_[i];
        const double cover = span(t.published, t.join), wait = span(t.join, t.received);
        const double send = span(t.send, t.published);
        out.join_ms += cover;
        auto& layer = out.layer((size_t) lb_ + i);
        layer.cover_ms += cover;
        layer.wait_ms += wait;
        const auto tail = [&](double service) { return std::clamp(service - cover, 0.0, wait); };
        const double cpu = std::max(0.0, pool.work - pool.peer_wait);
        double blocked = tail(pool.work);
        plan::ProducerJoin join;
        uint64_t input = x + last_t_ * ss_->k * sizeof(int32_t);
        uint64_t output = pool.host_rows * row;
        if (batch_used_dm_) {
            const auto& ring = dm_->h_ring[i];
            if (ring.n_cpu) {
                out.cpu(cpu, tail(cpu));
                layer.cpu(cpu, tail(cpu));
                join.add(-1, tail(cpu));
            }
            else blocked = 0;
            uint64_t peers = 0;
            size_t index = 0;
            const bool warm = dm_->rq || dm_->warm;
            const auto account = [&](int dev, const basalt::kernels::DmRing& r) {
                auto& link = out.peer(dev);
                const auto* p = peer_times(index++) + 8 * i;
                if (!r.n_peer && !warm) return;
                const double read = span(p[0], p[1]);
                link.record(sizeof(r) + xq, read, tail(read));
                if (!r.n_peer) return;
                peers += r.n_peer;
                // The persistent kernel writes results directly to mapped
                // rows. Service includes their projection and the final fence.
                const double service = span(p[0], p[4]);
                link.record(r.n_peer * row, span(p[1], p[4]), tail(service) - tail(read));
                layer.peer(dev, service, tail(service));
                join.add(dev, tail(service));
                blocked = std::max(blocked, tail(service));
            };
            if (dm_->pdev >= 0) account(dm_->pdev, ring);
            for (const auto& peer : dm_->xp) if (peer.ps) account(peer.dev, peer.h_ring[i]);
            const auto header = (5 + 2 * last_t_ * ss_->k) * sizeof(int32_t);
            input = header * (1 + dm_->xp.size()) + (ring.n_cpu ? x : 0) + (peers || warm ? xq : 0);
            output = (ring.n_cpu + peers) * row;
        } else {
            if (pool.host_rows) {
                out.cpu(cpu, tail(cpu));
                layer.cpu(cpu, tail(cpu));
                join.add(-1, tail(cpu));
            }
            if (peer_ && pool.peer_bytes) {
                layer.peer(peer_->device(), pool.peer_ms, tail(pool.peer_ms));
                join.add(peer_->device(), tail(pool.peer_ms));
            }
            if (peer_) out.peer(peer_->device()).record(pool.peer_bytes, pool.peer_ms,
                                                        std::min(pool.peer_wait, blocked));
        }
        // CPU and peer service run concurrently. Charge only the last
        // producer at the join. The fused mapped reads are kernel work.
        if (join.last < 0) out.host.marginal_ms += join.marginal_ms();
        else out.peer(join.last).marginal_ms += join.marginal_ms();
        stalls += blocked;
        out.host.record(input, send, send);
        // Remove the producer tail before attributing the mapped read.
        out.host.record(output, wait - blocked, wait - blocked);
    }
    out.gpu(gpu, stalls);
}

double Verifier::staged_tail_ms(size_t layer, unsigned long long end, double ms) const {
    if (!batch_used_dm_ || layer >= pool_times_.size()) return ms;   // inline fetch
    const auto ready = h_times_[layer].stage_join;
    return end > ready ? std::min(ms, (end - ready) * 1e-6) : 0.0;
}

bool Verifier::batch_wave_fits(int S, const int* lens, const int64_t* pos0) const {
    using namespace basalt::kernels;
    // A streamed window resolves and attends all its rows in one wave when every QSA layer's CLOCK pool, at its live
    // size, holds every page the window's slots can select (a slot's cells after the window, or its rows' selection
    // width, whichever is fewer): no row's resolve can then evict a page another row of the wave reads.  Else its rows go
    // in the sub-waves the pool's floor allows, as the graphs captured for the floor do (record_qsa).
    if (!batch_stream_ || !ss_) return false;
    int64_t pool = -1;
    for (int64_t j = 0; j < ss_->qsa_alloc; ++j) {
        const QsaState& st = ss_->qsa_states[ss_->qsa_ord0 + j];
        if (st.kv_mode != 1) continue;
        const int64_t live = st.clock_arena != nullptr ? st.clock_arena->cells() : st.n_slots;
        pool = pool < 0 ? live : std::min(pool, live);
    }
    const QsaShapes sh = shapes_of(*g_);
    const int64_t row_pages = kv_stream_row_pages(sh, cap_);
    int64_t need = 0;
    for (int s = 0; s < S; ++s) {
        const int64_t n = lens != nullptr ? lens[s] : 1;
        need += std::min<int64_t>((pos0[s] + n + sh.page_size - 1) / sh.page_size + 2, n * row_pages);
    }
    return pool > 0 && need <= pool;
}

// Capture only. No graph runs and no live segment table, token or slot state needs to be overwritten.
bool Verifier::capture_batch_rows(int R, std::string& err) {
    refresh_ar();
    const bool saved = stream_one_wave_;
    const int64_t start = 0;
    stream_one_wave_ = batch_wave_fits(1, &R, &start);
    const bool ok = capture_batch(R, err) && capture_commit_batch(R, err);
    stream_one_wave_ = saved;
    return ok;
}

bool Verifier::stage_batch(const int* slots, const int* lens, int S, const int32_t* tokens, const int64_t* pos0,
                           std::string& err) {
    using namespace basalt::kernels;
    if (!commit_flush(err)) return false;
    if (early_) { err = "verify: commit_early committed a window the session never kept"; return false; }
    int R = 0;
    for (int s = 0; s < S && s <= max_t_; ++s) R += lens != nullptr ? lens[s] : 1;
    if (S < 1 || S > max_t_ || R < S || R > max_t_) {
        err = "verify: batch rows out of range (init_slots)";
        return false;
    }
    for (int s = 0; s < S; ++s) {
        bool dup = false;
        for (int u = 0; u < s; ++u) dup = dup || slots[u] == slots[s];
        if (slots[s] < 0 || slots[s] >= (int) slots_.size() || dup ||
            (lens != nullptr && (lens[s] < 1 || lens[s] > kVerifySegMaxT))) {
            err = "verify: a batch segment's slot is out of range or twice, or its length is out of range";
            return false;
        }
    }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU; restart the engine"; return false; }
    if (basalt::kernels::wait_abort_code() != 0) { err = "verify: a device wait timed out in an earlier window; restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    for (int s = 0; s < S; ++s) {
        if (pos0[s] < 0 || pos0[s] + (lens != nullptr ? lens[s] : 1) > slots_[(size_t) slots[s]]->max_cells) {
            err = "verify: slot " + std::to_string(slots[s]) + " runs past its context";
            return false;
        }
        const int seg_n = lens != nullptr ? lens[s] : 1;
        if (slots_[(size_t) slots[s]]->gdn_tier2 && seg_n != 1) {
            err = "verify: Tier-2 GDN slot " + std::to_string(slots[s]) + " requires a 1-row segment (got " +
                  std::to_string(seg_n) + ")";
            return false;
        }
    }
    stream_one_wave_ = batch_wave_fits(S, lens, pos0);
    if (gdn_ring_capacity_ > 0) {
        int need_ov = 0;
        for (int s = 0; s < S; ++s)
            if (slots_[(size_t) slots[s]]->gdn_tier2) ++need_ov;
        if (need_ov > gdn_ring_capacity_) {
            err = "verify: active Tier-2 GDN slots exceed ring capacity";
            return false;
        }
        if (!ensure_gdn_ring(need_ov, err)) return false;
    }
    // A row count not warmed at startup needs room for its graphs before first use. Making
    // room can send experts out of the cache, which turns the window from the zero-doorbell graph to the doorbell one: the
    // graph is chosen again after it, the doorbell graph's room made in turn, and the choice made last (#1566).  The graphs
    // stay while the device has room for them: a row count gives its graphs up only when that room cannot be made.
    const auto room_for = [&] {
        refresh_ar();
        if (!graph_room || (exec_bm_[bkey(R)] != nullptr && commit_bm_[R] != nullptr)) return true;
        if (graph_room_free && !graph_room_free(kBatchGraphBytes) && evict_batch_graph(R)) return true;
        if (graph_room(kBatchGraphBytes, err)) return true;
        err.clear();   // the cache cannot give more: a row count that has not run lately gives up its graphs instead
        return evict_batch_graph(R);
    };
    if (!room_for() || !room_for()) return false;
    refresh_ar();
    if (!capture_batch(R, err) || !capture_commit_batch(R, err)) return false;
    bm_used_[R] = ++bm_tick_;
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    const int64_t CB = 2 + max_t_;
    const uint64_t c_words = gdn_conv_floats(g);
    const bool do_ple = ss_->ple.ready() && ple_stage();
    uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];   // (not `rows`: that is the slots of the window's rows)
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < kQsaSegMaxRows + kVerifyMaxT; ++t) h_qseg_[t] = QsaSeg{-1, 0, 0, 0};   // unused until set
    int n_ov = 0;
    if (h_gring_ != nullptr) h_gring_->n_ov = 0;
    for (int sg = 0, r0 = 0; sg < S; ++sg) {
        const int n = lens != nullptr ? lens[sg] : 1;
        const SessionState& sx = *slots_[(size_t) slots[sg]];
        int32_t ring_slot = -1;
        if (sx.gdn_tier2 && h_gring_ != nullptr) {
            ring_slot = n_ov++;
            h_gring_->host_base[ring_slot] =
                (uint64_t) ((uintptr_t) sx.gdn_state - (uintptr_t) sx.gdn_ord0 * gdn_ring_layer_bytes_);
        }
        int32_t prev[2] = {sx.ple_prev[0], sx.ple_prev[1]};
        h_qseg_[kQsaSegMaxRows + sg] = QsaSeg{slots[sg], r0, n, 0};
        int32_t* c = h_commitb_ + (size_t) slots[sg] * CB;   // the commit's rows, all kept until commit_slots says less
        c[0] = n;
        c[1] = n - 1;
        for (int64_t j = 0; j < CB - 2; ++j) c[2 + j] = j < n ? (int32_t) (pos0[sg] + j) : -1;
        for (int j = 0; j < n; ++j) {
            const int t = r0 + j;
            const int64_t pos = pos0[sg] + j;
            h_tok_[t] = tokens[t];
            qsa_step_fill(h_step_ + t * kStepCount, pos, s);
            const int32_t rope_pos = (int32_t) (pos + slot_mrope_off(slots[sg]));
            for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = rope_pos;
            for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = rope_pos;
            for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = rope_pos;
            if (do_ple) {
                ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, ple_rows + t * PLE_N_HEADS);
                prev[0] = prev[1];
                prev[1] = tokens[t];
            }
            h_qseg_[t] = QsaSeg{slots[sg], r0, n, 0};
            SegRow& e = h_segb_[t];   // the state of layer 0 of the slot's session
            const uint64_t s_words = sx.gdn_layer_words(g);
            e.gdn = (float*) ((uintptr_t) sx.gdn_state - (uintptr_t) sx.gdn_ord0 * s_words * sizeof(float));
            e.gdn_conv = sx.gdn_conv != nullptr
                             ? (float*) ((uintptr_t) sx.gdn_conv - (uintptr_t) sx.gdn_ord0 * c_words * sizeof(float))
                             : nullptr;
            e.row0 = r0; e.j = j; e.n = n; e.n_keep = n; e.slot = slots[sg]; e.pos = (int32_t) pos;
            e.tree_parent = nullptr;   // a chain, not a tree
            e.ring_slot = ring_slot;
            e.pad0 = 0;
            last_rows_[t] = slots[sg];
            last_tokens_[t] = tokens[t];
            last_pos_b_[t] = pos;
        }
        h_segf_[sg] = h_segb_[r0];   // the segment's first row (n_keep: commit_slots_begin sets it)
        last_seg_slot_[sg] = slots[sg];
        last_seg_len_[sg] = n;
        r0 += n;
    }
    if (h_gring_ != nullptr) h_gring_->n_ov = n_ov;
    for (int sg = S; sg < segf_cap_; ++sg) { h_segf_[sg] = SegRow{}; h_segf_[sg].j = 1; }   // no segment: its blocks exit
    ple_defer_n_ = 0;
    const bool eager_ar = ar_on() && (!do_ple || ss_->ple.table->mode() == basalt::kernels::PleIo::Mmap ||
                                      std::getenv("NV_SANITIZER_INJECTION_TRANSPORT_TYPE") != nullptr);
    const bool dm_defer = !ar_on() && dm_ != nullptr && batch_dm_ && R <= dm_rows_;
    if (do_ple && lb_ == 0 && ((ar_on() && !eager_ar) || dm_defer)) {   // gathered once the graph is launched (run_slot_segs)
        ple_defer_keys_.assign(ple_rows, ple_rows + (size_t) R * PLE_N_HEADS);
        ple_defer_n_ = (size_t) R;
        ss_->ple.table->prefetch_batch(ple_rows, (size_t) R);
    } else if (do_ple && !ss_->ple.table->gather_batch(ple_rows, (size_t) R, h_ple_, err)) return false;
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = R;
    in_place_run_ = -1;
    last_nseg_ = S;
    last_batch_ = true;
    ms_host += ms_since(t0);
    return true;
}

// The staged share's RAM addresses (a mapped, 16-byte aligned copy or 0), read again when the source's places moved
// since: between windows, on the window's stream ahead of it.  The last window synchronized its stream, so the host
// copy is free to rewrite.
bool Verifier::dm_stage_places(std::string& err) {
    DecMoe* d = dm_;
    if (d == nullptr || d->stage_src == nullptr) return true;
    const uint64_t gen = warm_src_->places_generation();
    if (gen == d->stage_gen) return true;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    const int64_t LE = g.n_layers * g.n_expert;
    int64_t lo = LE, hi = 0;
    for (int64_t i = 0; i < LE; ++i) {
        const unsigned long long p = (unsigned long long) warm_src_->device_alias(i / g.n_expert, i % g.n_expert);
        const unsigned long long v = (p & 15ull) == 0 ? p : 0ull;
        if (d->stage_host[i] != v) {
            if (lo == LE) lo = i;
            hi = i + 1;
            d->stage_host[i] = v;
        }
    }
    d->stage_gen = gen;
    // Upload in <=16 KB pieces (matching dm_sync's kSmallCopy) so cs_ passes adaptive swap copies on the copy engine.
    constexpr size_t kSmallCopy = 16384;
    const size_t bytes = lo < hi ? (size_t) (hi - lo) * 8 : 0;
    for (size_t o = 0; o < bytes; o += kSmallCopy) {
        if (cudaMemcpyAsync((uint8_t*) (d->stage_src + lo) + o, (const uint8_t*) (d->stage_host + lo) + o,
                            std::min(kSmallCopy, bytes - o), cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = std::string("verify: the staged share's addresses: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    return true;
}

bool Verifier::run_slot_segs(const int* rows, const int* lens, int S, const int32_t* tokens, const int64_t* pos,
                             PoolMultiFn pool, void* user, int32_t* out, std::string& err) {
    using namespace basalt::kernels;
    const bool fast_accept_req = fast_accept_set_;
    auto post_accept = std::move(post_accept_hook_);
    pre_recorded_commit_go_ = false;
    top_valid_ = false;
    const bool gpu_pen_on = gpu_pen_on_;
    int32_t* const pen_hist = gpu_pen_hist_;
    const GpuPenaltyBatchArgs pen_args = gpu_pen_args_;
    struct FastReset {
        Verifier& v;
        ~FastReset() {
            v.fast_accept_set_ = false;
            v.gpu_pen_on_ = false;
            v.gpu_pen_hist_ = nullptr;
        }
    } fast_reset{*this};
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    if (gs_live_ && !gs_move(false, err)) return false;
    gs_split_ = false;
    if (!stage_batch(rows, lens, S, tokens, pos, err)) return false;
    const int R = last_t_;   // the window's rows
    const bool dm = !ar_on() && dm_ != nullptr && batch_dm_ && R <= dm_rows_;
    if (dm && !dm_begin(err, nullptr)) return false;
    if (dm && !dm_stage_places(err)) {
        release_gpu_waits(5000);
        (void) peer_released();
        return false;
    }
    order_after_commit();
    set_head_keep(0);   // the slots sample with their own parameters: every row exact
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    const bool eager_ar = ar_on() && ple_defer_n_ == 0;
    if (eager_ar) ar_handoff();
    batch_used_dm_ = dm;
    batch_used_pool_ = !ar_on();
    if (batch_used_pool_) std::fill(pool_times_.begin(), pool_times_.end(), PoolTimes{});
    const cudaError_t le = cudaGraphLaunch(exec_bm_[bkey(R)], cs_);
    if (le != cudaSuccess) {
        if (dm) { release_gpu_waits(5000); (void) peer_released(); }
        err = std::string("verify: batch launch: ") + cudaGetErrorString(le);
        return false;
    }
    (void) cudaStreamQuery(cs_);
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int64_t steps = ar_on() ? 0 : le_ - lb_;   // the zero-doorbell graph rings no layer
    if (ar_on() && ple_defer_n_ > 0) {   // the GPU runs the window's head while the rows are gathered; the graph waits for the hand-off
        const size_t n = ple_defer_n_;
        ple_defer_n_ = 0;
        if (!ss_->ple.table->gather_batch(ple_defer_keys_.data(), n, h_ple_, err)) {
            ar_handoff();   // the window runs on stale rows and is discarded with the error
            (void) cudaStreamSynchronize(cs_);
            return false;
        }
    }
    if (ar_on() && !eager_ar) ar_handoff();
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify batch: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            basalt::platform::cpu_relax();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    const bool drained = release_gpu_waits(5000);
                    err = "verify batch: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")" +
                          released_note(drained) + peer_released();
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000)) +
                      peer_released();
                return false;
            }
        }
        basalt::platform::load_fence();   // the ring was seen: what it covers is read after it
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot();
        progress_at("verify batch: the CPU experts of layer", l);
        const auto* hp = !dm ? peer_ : nullptr;
        const double wait = hp ? hp->ms_wait : 0, service = hp ? hp->service_ms() : 0;
        const auto transferred = hp ? hp->service_bytes() : 0;
        if (dm) {   // the ring's own rows and tiers: the pool computes the CPU's entries only
            const basalt::kernels::DmRing& Rg = dm_->h_ring[k];
            sink_.ext_kind = Rg.kind;
            if (pool != nullptr) pool(user, dm_->h_x + (size_t) k * dm_->x_stride, Rg.ids, R, ss_->k, h_ymiss_, l);
            sink_.ext_kind = nullptr;
        } else if (pool != nullptr) pool(user, h_x_, h_ids_, R, ss_->k, h_ymiss_, l);
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        basalt::platform::store_fence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        if (k == 0 && ple_defer_n_ > 0) {
            const size_t pn = ple_defer_n_;
            ple_defer_n_ = 0;
            if (!ss_->ple.table->gather_batch(ple_defer_keys_.data(), pn, h_ple_, err)) {
                release_gpu_waits(5000);
                (void) peer_released();
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            basalt::platform::store_fence();
        }
        *flag = want;
        if (dm && dm_->warm != nullptr && l + 1 < le_) {   // the next layer's warm-up between batch doorbells
            CpuWarm& w = *dm_->warm;
            warm_pool_->idle_stop();
            w.layer = (int) (l + 1);
            w.n_tok = std::min(R, dm_rows_);
            w.xq = dm_->h_xq + (size_t) k * dm_->xq_stride;
            w.res0 = dm_->shadow0.data() + (size_t) (l + 1) * g.n_expert;
            w.res1 = dm_->pdev >= 0 ? dm_->shadow1.data() + (size_t) (l + 1) * g.n_expert : nullptr;
            w.arrive.store(0, std::memory_order_relaxed);
            w.ready.store(0, std::memory_order_relaxed);
            w.n_blobs = 0;
            warm_pool_->idle_start(&warm_job, &w);
        }
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        auto& sample = pool_times_[(size_t) k];
        sample.work = ms_since(b);
        ms_pool += sample.work;
        if (hp) {
            sample.peer_wait = hp->ms_wait - wait;
            sample.peer_ms = hp->service_ms() - service;
            sample.peer_bytes = hp->service_bytes() - transferred;
        }
        if (!dm) {
            const auto entries = (uint64_t) (R * ss_->k);
            sample.host_rows = device_plan_ || !sink_.counts ? entries :
                               entries - std::min(entries, (uint64_t) sink_.counts[1]);
        }
    }
    if (dm && dm_->warm != nullptr) warm_pool_->idle_stop();
    if (taps_hook_) {
        const std::function<void()> f = std::move(taps_hook_);
        taps_hook_ = nullptr;
        f();
    }
    // the sampling is queued behind the window's graph before the host waits for it: the picks' launches overlap the graph's
    // tail instead of following its wait (the stream orders them; a window that fails is discarded whole, its picks with it)
    const bool tail_sample = le_ >= g.n_layers;
    if (tail_sample && gpu_pen_on && pen_hist != nullptr)
        gpu_penalty_ring_materialize(pen_args, R, tok_, pen_hist, cs_);
    if (tail_sample && !sample_rows(R, err, false)) return false;
    const bool use_fast_accept = tail_sample && fast_accept_req && ar_on() && !prof_on_ && m_res_h_ != nullptr &&
                                 S <= kPipeMaxSegs;
    if (use_fast_accept) {
        if (++res_epoch_ == 0) ++res_epoch_;
        fast_accept_args_.epoch = res_epoch_;
        gpu_accept_window(tok_, m_out_, fast_accept_args_, accept_out_, m_res_d_, cs_);
        // The commit depends on the window, not the conditional draft queued behind it.
        if (S == 1 && post_accept) {
            if (cudaEventRecord(ev_commit_go_, cs_) != cudaSuccess) {
                err = "verify: batch commit event failed";
                return false;
            }
            if (!post_accept(err)) return false;
            pre_recorded_commit_go_ = true;
        }
        (void) cudaStreamQuery(cs_);
        const uint32_t want = res_epoch_;
        volatile uint32_t* const ep = &m_res_h_->done_epoch;
        uint32_t spins = 0;
        const Clock::time_point wt0 = Clock::now();
        while (__atomic_load_n(ep, __ATOMIC_ACQUIRE) != want) {
            basalt::platform::cpu_relax();
            if ((++spins & 1023u) == 0) {
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && q != cudaSuccess) break;
                if (Clock::now() - wt0 > std::chrono::seconds(20)) break;
            }
        }
        const bool san = std::getenv("NV_SANITIZER_INJECTION_TRANSPORT_TYPE") != nullptr;
        const cudaError_t se = (__atomic_load_n(ep, __ATOMIC_ACQUIRE) != want || san) ? cudaStreamSynchronize(cs_) : cudaSuccess;
        std::atomic_thread_fence(std::memory_order_acquire);
        const bool dm_ok = !dm || dm_end(err);
        if (!window_intact(err) || !dm_ok) return false;
        if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
        if (!ar_plan_intact(err)) return false;
        ++windows;
        for (int sg = 0; sg < S; ++sg) {
            const int r0 = fast_accept_args_.row0[sg];
            const int ln = fast_accept_args_.len[sg];
            for (int j = 0; j < ln; ++j) out[r0 + j] = m_res_h_->outv[sg * kPipeMaxT + j];
        }
        progress_at("decode");
        progress_beat();
        return true;
    }
    progress_at("verify batch: waiting for the GPU to finish the window", R);
    const cudaError_t se = cudaStreamSynchronize(cs_);
    const bool dm_ok = !dm || dm_end(err);
    if (!window_intact(err) || !dm_ok) return false;
    if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
    if (!ar_plan_intact(err)) return false;
    if (prof_on_) collect_profile();
    ++windows;
    if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_segs(rows, lens, S, tokens, pos, pool, next_user_, out, err);
    for (int t = 0; t < R; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::commit_slots(const int* n_keep, std::string& err) {
    return commit_slots_begin(n_keep, err) && commit_slots_end(err);
}

bool Verifier::commit_slots_begin(const int* n_keep, std::string& err) {
    if (!commit_flush(err)) return false;
    const OnDevice on_device(device_);
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    commit_t0_ = Clock::now();
    const int64_t CB = 2 + max_t_;
    if (n_keep != nullptr) {
        for (int sg = 0; sg < last_nseg_; ++sg)
            if (n_keep[sg] < 1 || n_keep[sg] > last_seg_len_[sg]) { err = "verify: commit count out of range"; return false; }
        for (int sg = 0, r0 = 0; sg < last_nseg_; r0 += last_seg_len_[sg], ++sg) {
            const int k = n_keep[sg], n = last_seg_len_[sg];
            for (int j = 0; j < n; ++j) h_segb_[r0 + j].n_keep = k;
            h_segf_[sg].n_keep = k;
            int32_t* c = h_commitb_ + (size_t) last_seg_slot_[sg] * CB;
            c[0] = k;
            c[1] = k - 1;
            for (int j = k; j < n; ++j) c[2 + j] = -1;
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const bool recorded = pre_recorded_commit_go_;
    pre_recorded_commit_go_ = false;
    if ((!recorded && cudaEventRecord(ev_commit_go_, cs_) != cudaSuccess) || cudaStreamWaitEvent(cm_, ev_commit_go_, 0) != cudaSuccess) {
        err = std::string("verify: batch commit sync event: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const cudaError_t le = cudaGraphLaunch(commit_bm_[last_t_], cm_);
    if (le != cudaSuccess) { err = std::string("verify: batch commit launch: ") + cudaGetErrorString(le); return false; }
    if (cudaEventRecord(commit_done_, cm_) != cudaSuccess) {
        err = std::string("verify: batch commit done event: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamQuery(cm_);
    commit_pending_ = true;
    // (the PLE history the commit leaves is known from the tokens: it advances now, the graph runs beside the caller)
    if (ple_stage())
        for (int sg = 0, r0 = 0; sg < last_nseg_; r0 += last_seg_len_[sg], ++sg) {
            SessionState& sx = *slots_[(size_t) last_seg_slot_[sg]];
            const int k = n_keep != nullptr ? n_keep[sg] : last_seg_len_[sg];
            for (int j = 0; j < k; ++j) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = last_tokens_[r0 + j];
            }
        }
    commit_next_keep_.assign(n_keep != nullptr ? n_keep : nullptr, n_keep != nullptr ? n_keep + last_nseg_ : nullptr);
    return true;
}

bool Verifier::commit_slots_end(std::string& err) {
    const OnDevice on_device(device_);
    if (commit_pending_) {
        commit_pending_ = false;
        const cudaError_t se = cudaEventSynchronize(commit_done_);
        if (se != cudaSuccess) { err = std::string("verify: batch commit: ") + cudaGetErrorString(se); return false; }
    }
    ms_commit += ms_since(commit_t0_);
    return next_ == nullptr || next_->commit_slots(commit_next_keep_.empty() ? nullptr : commit_next_keep_.data(), err);
}

bool Verifier::sample_rows(int S, std::string& err, bool sync) {
    bool any = false, wide = false;
    for (int t = 0; t < S; ++t) {
        const basalt::kernels::SamplerParams& sp = slot_sp_[(size_t) last_rows_[t]];
        wide = wide || (!sp.greedy && sp.temperature > 0.0f &&
                        basalt::kernels::sampler_list_len(sp.top_k, (int) n_vocab_) > basalt::kernels::kSamplerNarrowMax);
    }
    if (wide && !exact_head_rows(S, err)) return false;
    // One segment has a single Philox sequence. The narrow sampler also publishes its candidates for MTP.
    if (last_nseg_ == 1) {
        auto sp = slot_sp_[(size_t) last_seg_slot_[0]];
        const bool sampled = !sp.greedy && sp.temperature > 0.0f;
        const bool pen = bh_d_ != nullptr && sp.penalty_last_n > 0;
        if (!sampled && !pen && !sp.logit_bias) return true;
        sp.counter = (uint64_t) last_pos_b_[0];
        if (!pen) sp.penalty_last_n = 0;
        top_valid_ = sampled && !wide;
        if (top_valid_) { sp.top_ids = m_top_; sp.n_top = kTopIds; }
        basalt::kernels::sample_tokens(head_logits_, S, (int) n_vocab_, pen ? bh_d_ : nullptr, pen ? bh_len_ : 0, sp, m_out_, cs_);
        if (sync && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "verify batch: the row sampling failed"; return false; }
        return true;
    }
    // one launch for the sampled rows: each row its own slot's params and position, as its one-row call had
    std::vector<basalt::kernels::SamplerParams> rows((size_t) S);
    bool pen_any = false;
    for (int t = 0; t < S; ++t) {
        basalt::kernels::SamplerParams sp = slot_sp_[(size_t) last_rows_[t]];
        const bool pen = bh_d_ != nullptr && sp.penalty_last_n > 0;
        sp.counter = (uint64_t) last_pos_b_[t];   // Philox(seed, position): the solo window's draw for this position
        if (!pen) sp.penalty_last_n = 0;
        pen_any = pen_any || pen;
        rows[(size_t) t] = sp;
    }
    const bool batched = basalt::kernels::sample_rows_supported(rows.data(), S, (int) n_vocab_, cs_);
    if (batched) {
        basalt::kernels::sample_rows_sorted(head_logits_, S, (int) n_vocab_, pen_any ? bh_d_ : nullptr,
                                            pen_any ? bh_len_ : 0, rows.data(), m_out_, cs_);
        any = true;
    }
    for (int t = 0; t < S; ++t) {
        const basalt::kernels::SamplerParams& sp = rows[(size_t) t];
        const bool pen = sp.penalty_last_n > 0;
        const bool greedy = sp.greedy || sp.temperature <= 0.0f;
        if (greedy && !pen) continue;   // the recorded greedy pick stands
        if (batched && !greedy) continue;
        basalt::kernels::sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, 1, (int) n_vocab_,
                                       pen ? bh_d_ + (size_t) t * (size_t) bh_len_ : nullptr, pen ? bh_len_ : 0, sp,
                                       m_out_ + t, cs_);
        any = true;
    }
    if (any && sync && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "verify batch: the row sampling failed"; return false; }
    return true;
}

}  // namespace basalt::core
