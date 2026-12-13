#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/kv_host_arena.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Impl::ensure_kv_stage_events() {
    for (int b = 0; b < 2; ++b) {
        if (!kv_stage_filled[b] && cudaEventCreateWithFlags(&kv_stage_filled[b], cudaEventDisableTiming) != cudaSuccess)
            return false;
        if (!kv_stage_used[b] && cudaEventCreateWithFlags(&kv_stage_used[b], cudaEventDisableTiming) != cudaSuccess)
            return false;
    }
    return true;
}

bool Prefill::Impl::build_kv_lookahead(int64_t lb, int64_t le, int64_t qsa_base, int64_t p0, int64_t T_chunk,
                                       const basalt::kernels::QsaShapes& s, bool stream_all,
                                       const std::vector<size_t>& seq_start, std::string& err) {
    kv_la.active = false;
    kv_la.qsa_base = qsa_base;
    kv_la.layer_buf.clear();
    kv_la.layer_ord.clear();
    kv_la.pieces.clear();
    kv_la.cursor = 0;
    a_kv_done.store(0, std::memory_order_relaxed);
    a_kv_filled.store(0, std::memory_order_relaxed);

    if (p0 <= 0 || stage_count < 2) return true;
    if (basalt::core::exp_flag("kv_lookahead", 1.0) == 0.0) return true;
    if (!stage[0].present() || !stage[1].present()) return true;
    if (p0 + T_chunk > stage_cells) {
        err = "prefill: KV staging pool (" + std::to_string(stage_cells) +
              " cells) is too small for prompt end " + std::to_string(p0 + T_chunk);
        return false;
    }

    const int64_t n_blocks = (p0 + s.page_size - 1) / s.page_size;
    if (n_blocks <= 0) return true;
    const uint64_t rows = (uint64_t) n_blocks * (uint64_t) s.n_head_kv * (uint64_t) s.page_size;
    constexpr size_t kPiece = (size_t) basalt::core::policy::kPieceBytes;

    int64_t prev_qsa_l = lb - 1;
    int local_q = 0;
    int sched_ord = 0;
    for (int64_t l = lb; l < le; ++l) {
        if (!core::is_qsa_layer(*g, l)) continue;
        const core::QsaState& st = ss->qsa_states[qsa_base + local_q];
        if (st.kv_mode != 1 || !st.host.present()) {
            kv_la.layer_buf.push_back(-1);
            kv_la.layer_ord.push_back(-1);
            prev_qsa_l = l;
            ++local_q;
            continue;
        }
        const int buf = sched_ord & 1;
        const basalt::kernels::KvHostPools& dst = stage[buf];
        struct RunSpan { uint8_t* d; const uint8_t* s; size_t bytes; };
        RunSpan runs[4];
        int n_runs = 0;
        if (st.kv_k8v5) {
            runs[n_runs++] = {(uint8_t*) dst.k_q80, (const uint8_t*) st.host.k_q80,
                              (size_t) (rows * basalt::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim))};
            runs[n_runs++] = {(uint8_t*) dst.v_q51, (const uint8_t*) st.host.v_q51,
                              (size_t) (rows * basalt::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim))};
        } else if (st.kv_q4) {
            const size_t nb = (size_t) (rows * basalt::kernels::kv_q4_bytes_per_head((int) s.head_dim));
            runs[n_runs++] = {(uint8_t*) dst.k_q4, (const uint8_t*) st.host.k_q4, nb};
            runs[n_runs++] = {(uint8_t*) dst.v_q4, (const uint8_t*) st.host.v_q4, nb};
        } else if (st.kv_int8) {
            const size_t codes = (size_t) (rows * (uint64_t) s.head_dim);
            const size_t scales = (size_t) (rows * (uint64_t) (s.head_dim / 64) * 2ull);
            runs[n_runs++] = {(uint8_t*) dst.k_q, (const uint8_t*) st.host.k_q, codes};
            runs[n_runs++] = {(uint8_t*) dst.v_q, (const uint8_t*) st.host.v_q, codes};
            runs[n_runs++] = {(uint8_t*) dst.k_scale, (const uint8_t*) st.host.k_scale, scales};
            runs[n_runs++] = {(uint8_t*) dst.v_scale, (const uint8_t*) st.host.v_scale, scales};
        } else {
            const size_t nb = (size_t) (rows * (uint64_t) s.head_dim * 2ull);
            runs[n_runs++] = {(uint8_t*) dst.k_pool, (const uint8_t*) st.host.k_pool, nb};
            runs[n_runs++] = {(uint8_t*) dst.v_pool, (const uint8_t*) st.host.v_pool, nb};
        }

        const size_t first_idx = kv_la.pieces.size();
        for (int r = 0; r < n_runs; ++r) {
            const size_t seam = (st.host_arena != nullptr && (size_t) r < st.host_arena->num_arrays())
                                    ? (size_t) st.host_arena->chunk_bytes((size_t) r)
                                    : 0;
            for (size_t off = 0; off < runs[r].bytes;) {
                size_t len = std::min(kPiece, runs[r].bytes - off);
                if (seam > 0) {
                    const size_t to_seam = seam - (off % seam);
                    len = std::min(len, to_seam);
                }
                KvPiece p;
                p.dst = runs[r].d + off;
                p.src = runs[r].s + off;
                p.bytes = len;
                p.ord = sched_ord;
                p.buf = buf;
                kv_la.pieces.push_back(p);
                off += len;
            }
        }
        const size_t np = kv_la.pieces.size() - first_idx;
        if (np == 0) {
            kv_la.layer_buf.push_back(-1);
            kv_la.layer_ord.push_back(-1);
            prev_qsa_l = l;
            ++local_q;
            continue;
        }
        kv_la.pieces[first_idx].first = true;
        kv_la.pieces.back().last = true;

        const int64_t win_lo = prev_qsa_l + 1;
        const int64_t win_layers = std::max<int64_t>(0, l - win_lo);
        const size_t s0 = stream_all ? seq_start[(size_t) std::min(win_lo, l)] : 0;
        const size_t s1 = stream_all ? seq_start[(size_t) l] : 0;
        const size_t span = s1 > s0 ? (s1 - s0) : 0;

        for (size_t i = 0; i < np; ++i) {
            KvPiece& p = kv_la.pieces[first_idx + i];
            p.issue_idx = span > 0 ? (s0 + (size_t) ((uint64_t) i * (uint64_t) span / (uint64_t) np)) : s0;
            p.issue_layer = win_layers > 0
                                ? (win_lo + (int64_t) ((uint64_t) i * (uint64_t) win_layers / (uint64_t) np))
                                : l;
        }

        kv_la.layer_buf.push_back(buf);
        kv_la.layer_ord.push_back(sched_ord);
        ++sched_ord;
        prev_qsa_l = l;
        ++local_q;
    }

    if (sched_ord == 0) return true;
    if (!ensure_kv_stage_events()) {
        err = "prefill: could not create KV lookahead events";
        return false;
    }
    kv_la.init_used_live[0] = kv_stage_used_live[0];
    kv_la.init_used_live[1] = kv_stage_used_live[1];
    kv_la.active = true;
    return true;
}

bool Prefill::Impl::issue_kv_piece(const KvPiece& p, bool from_issuer, const std::atomic<bool>* stop, std::string* err,
                                   ChunkTiming* timing) {
    if (p.first) {
        if (from_issuer) {
            if (p.ord >= 2) {
                const int need_done = p.ord - 1;
                if (a_kv_done.load(std::memory_order_acquire) < need_done) {
                    (void) cudaStreamQuery(copy);
                    while (a_kv_done.load(std::memory_order_acquire) < need_done) {
                        if (stop != nullptr && stop->load(std::memory_order_acquire)) return false;
                        std::this_thread::yield();
                    }
                }
                if (cudaStreamWaitEvent(copy, kv_stage_used[p.buf], 0) != cudaSuccess) return false;
            } else if (kv_la.init_used_live[p.buf]) {
                if (cudaStreamWaitEvent(copy, kv_stage_used[p.buf], 0) != cudaSuccess) return false;
            }
        } else {
            if (kv_stage_used_live[p.buf]) {
                if (cudaStreamWaitEvent(copy, kv_stage_used[p.buf], 0) != cudaSuccess) {
                    if (err) *err = std::string("prefill: KV lookahead wait failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
        }
    }
    if (timing) timing->kv.start(copy, p.bytes, -1);
    if (cudaMemcpyAsync(p.dst, p.src, p.bytes, cudaMemcpyDefault, copy) != cudaSuccess) {
        if (err) *err = std::string("prefill: KV lookahead copy failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (timing) timing->kv.publish(copy, (size_t) p.ord);
    if (p.last) {
        if (cudaEventRecord(kv_stage_filled[p.buf], copy) != cudaSuccess) {
            if (err) *err = std::string("prefill: KV lookahead event record failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        (void) cudaStreamQuery(copy);
        if (from_issuer) a_kv_filled.store(p.ord + 1, std::memory_order_release);
    }
    return true;
}

bool Prefill::Impl::kv_lookahead_step(int64_t l, bool threaded_issue, std::string& err, ChunkTiming* timing) {
    if (!kv_la.active || threaded_issue) return true;
    bool issued_any = false;
    while (kv_la.cursor < kv_la.pieces.size() && kv_la.pieces[kv_la.cursor].issue_layer <= l) {
        if (!issue_kv_piece(kv_la.pieces[kv_la.cursor++], false, nullptr, &err, timing)) return false;
        issued_any = true;
    }
    if (issued_any) (void) cudaStreamQuery(copy);
    return true;
}

bool Prefill::Run::Chunk::publish_route(int64_t layer) {
    if (!route_snapshot.counts) return true;
    const size_t stride = (size_t) g.n_expert, offset = (size_t) layer * stride;
    if (cudaMemcpyAsync(route_snapshot.counts + offset, m.hist + offset, stride * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
        err = "prefill: could not read routing counts";
        return false;
    }
    if (cudaEventRecord(route_snapshot.ready[(size_t) layer], cs) != cudaSuccess) {
        cudaStreamSynchronize(cs);  // the copy still owns the host row until it finishes
        err = "prefill: could not record routing readiness";
        return false;
    }
    route_snapshot.recorded.store(layer, std::memory_order_release);
    return true;
}

bool Prefill::Run::Chunk::start_stream() {
    if (timing) timing->copies.through.resize((size_t) m.ring);
    if (stream_all && first_stage && LB == 0 && LE == g.n_layers && !ppc && m.hist_on) {
        const size_t elems = (size_t) g.n_layers * g.n_expert;
        const size_t bytes = elems * sizeof(uint32_t);
        route_snapshot.stream = cs;
        uint32_t* counts = nullptr;
        if (cudaMallocHost((void**) &counts, 2 * bytes) == cudaSuccess) {
            route_snapshot.ready.resize((size_t) g.n_layers, nullptr);
            bool ready = true;
            for (cudaEvent_t& event : route_snapshot.ready) {
                if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
                    ready = false;
                    break;
                }
            }
            if (ready && cudaMemcpyAsync(counts + elems, m.hist, bytes, cudaMemcpyDeviceToHost, cs) == cudaSuccess) {
                route_snapshot.counts = counts;
                route_snapshot.base = counts + elems;
                route_snapshot.base_queued = true;
                route_snapshot.ready_diffed.assign((size_t) g.n_layers, 0);
            } else {
                cudaStreamSynchronize(cs);
                cudaFreeHost(counts);
            }
        }
    }
    if (stream_all) {
        seq_start.assign((size_t) g.n_layers + 1, 0);
        std::vector<Stager::Job> js;
        for (int64_t l = LB; l < LE; ++l) {
            seq_start[(size_t) l] = seq.size();
            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                if (ppc && ppc->peer && ppc->peer->has(l, e)) continue;   // multi-GPU: computed on (or read from) the peer
                int job = -1;
                const uint8_t* b = nullptr;
                if (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)) {   // no host copy: from the peer
                    seq.push_back({(int32_t) l, e, nullptr, -1, m.ring_peer->slot_ptr(l, e)});
                    continue;
                }
                if (const uint8_t* rp = remote_blob(l, e)) {   // no pinned host copy: from the other card's cache
                    seq.push_back({(int32_t) l, e, nullptr, -1, rp});
                    continue;
                }
                {
                    b = m.src->blob(l, e);
                    if (!b) { err = "prefill: expert source has no blob"; return false; }
                    if (!m.src->pinned(l, e)) {
                        job = (int) js.size();
                        js.push_back(make_job(*m.src, l, e, b, (size_t) lay0.blob_bytes(l)));
                    }
                }
                seq.push_back({(int32_t) l, e, b, job, nullptr});
            }
        }
        for (int64_t l = LE; l <= g.n_layers; ++l) {
            seq_start[(size_t) l] = seq.size();
        }
        m.stager->start(std::move(js));
    }
    chunk_stager_done.st = stream_all ? m.stager.get() : nullptr;
    peer_async = remote_device >= 0 && m.peer_stage.setup(remote_device, (size_t) MAXBLOB());
    if (!m.build_kv_lookahead(LB, LE, qsa_index, p0, T, s, stream_all, seq_start, err)) return false;
    if (timing) timing->kv.through.resize(m.kv_la.layer_ord.size());
    if (threaded_issue) {
        issuer = std::thread([this] {
            const core::OnDevice od(m.device);
            PinnedCopyDecision pinned_copy;
            auto drain_kv_to = [&](size_t target_idx) -> bool {
                if (!m.kv_la.active) return true;
                bool issued_any = false;
                while (m.kv_la.cursor < m.kv_la.pieces.size() &&
                       m.kv_la.pieces[m.kv_la.cursor].issue_idx <= target_idx) {
                    if (!m.issue_kv_piece(m.kv_la.pieces[m.kv_la.cursor++], true, &a_stop, nullptr, timing)) return false;
                    issued_any = true;
                }
                if (issued_any) (void) cudaStreamQuery(m.copy);
                return true;
            };
            for (size_t idx = 0; idx < seq.size(); ++idx) {
                if (!drain_kv_to(idx)) {
                    a_stop.store(true, std::memory_order_release);
                    return;
                }
                if (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                    (void) cudaStreamQuery(m.copy);
                    while (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                        if (a_stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                }
                const StreamEntry& en = seq[idx];
                const int sl = (int) (idx % (size_t) m.ring);
                const auto th = Clock::now();
                const bool skip = pinned_copy.skip(en, route_snapshot.counts != nullptr, m.stage_live[sl],
                    [&] { cudaEventSynchronize(m.used[m.used_of[sl]]); },
                    [&] { return route_snapshot.recorded.load(std::memory_order_acquire); },
                    [&](int32_t layer) -> const uint32_t* {
                        if (cudaEventQuery(route_snapshot.ready[(size_t) layer]) != cudaSuccess) return nullptr;
                        uint32_t* row = route_snapshot.counts + (size_t) layer * g.n_expert;
                        if (route_snapshot.base && !route_snapshot.ready_diffed[(size_t) layer]) {
                            subtract_route_base(row, route_snapshot.base + (size_t) layer * g.n_expert,
                                                (size_t) g.n_expert);
                            route_snapshot.ready_diffed[(size_t) layer] = 1;
                        }
                        return row;
                    });
                const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                if (!skip) {
                    const uint8_t* hb = en.pdev || en.job < 0 ? nullptr : m.stager->wait(en.job);
                    if (timing) timing->copies.start(m.copy, bytes, en.pdev ? remote_device : -1);
                    if (en.pdev != nullptr) {
                        if (peer_async) m.peer_stage.copy(m.stage_dev[sl], en.pdev, bytes, m.copy);
                        else cudaMemcpyPeerAsync(m.stage_dev[sl], m.device, en.pdev, remote_device, bytes, m.copy);
                        ++iss_dma;
                    } else if (en.job < 0) {
                        cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                        ++iss_dma;
                    } else {
                        cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                        m.stager->issued_one(en.job, m.copy);
                    }
                }
                if (timing) timing->copies.publish(m.copy, sl, skip);
                // Preserve the ring dependency even when routing proves the copy is unnecessary.
                cudaEventRecord(m.copied[sl], m.copy);
                // Flush the copy stream periodically so queued copies and their events reach the compute stream.
                if ((idx & 15) == 15 || idx + 1 == seq.size() || en.job >= 0) (void) cudaStreamQuery(m.copy);
                m.stage_live[sl] = true;
                iss_ms += ms_since(th);
                if (!skip) ++iss_streamed;
                a_issued.store(idx + 1, std::memory_order_release);
            }
            if (!drain_kv_to(seq.size())) {
                a_stop.store(true, std::memory_order_release);
                return;
            }
        });
    }
    return true;
}

}  // namespace basalt::prefill
