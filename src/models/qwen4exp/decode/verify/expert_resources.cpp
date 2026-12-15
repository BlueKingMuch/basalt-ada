#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/core/device_copy.hpp"
#include "common.hpp"
#include "expert_plan.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/route_report.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/log.hpp"

#include <cmath>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

bool Verifier::tile_layer(int64_t l) const {
    if (!ar_on() || g_ == nullptr || g_->dense() || l < 0) return false;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    if (!lay.native || (size_t) l >= lay.fmt.size()) return false;
    const auto& f = lay.fmt[(size_t) l];
    const basalt::kernels::NativeExpertLayout L = basalt::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type);
    return f.gu_type == 40 && f.up_type == 40 && f.d_type == 40 && f.n_embd == 2048 && f.n_ff == 512 &&
           L.bytes == basalt::kernels::moe::tail_offset(2048, 512) + 16;
}
using namespace verify_detail;

// How many of a layer's m missed experts go over the bus (the rest to the pool) so that both finish together, for each m: the pool
// at 45 GB/s with a fixed start, the copies at the link's rate (`link_gbps`: measured while windows run, seeded from the probe)
std::vector<int32_t> Verifier::staged_table(int64_t blob, int stage_slots, double link_gbps) {
    constexpr double kPoolBytesPerUs = 45e3, kPoolFixUs = 15.0, kStageFixUs = 35.0;
    const double cpu_us = (double) blob / kPoolBytesPerUs, link_us = (double) blob / (link_gbps * 1e3);
    std::vector<int32_t> kt((size_t) basalt::kernels::kDmCap + 1, 0);
    for (int m = 1; m <= basalt::kernels::kDmCap; ++m) {
        double best = kPoolFixUs + m * cpu_us;
        for (int k = 1; k <= std::min(m, stage_slots); ++k) {
            const double t = std::max(kPoolFixUs + (m - k) * cpu_us, kStageFixUs + k * link_us);
            if (t < best) { best = t; kt[(size_t) m] = k; }
        }
    }
    return kt;
}

std::vector<int32_t> Verifier::build_staged_tables(int stage_slots, double link_gbps, int* min_m_out) const {
    using namespace basalt::kernels;
    constexpr double kPoolBytesPerUs = 45e3, kPoolFixUs = 15.0, kStageFixUs = 35.0;
    const ModelGeometry& g = *g_;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    const bool avx512 = basalt::kernels::cpu::cpu_avx512_ok();
    const double link_bpus = link_gbps > 0.0 ? link_gbps * 1e3 : 18e3;
    std::vector<int32_t> kt((size_t) g.n_layers * (kDmCap + 1), 0);
    int min_m = kDmCap;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const auto& f = lay.fmt[(size_t) l];
        const double blob = (double) f.bytes;
        double cpu_us = blob / kPoolBytesPerUs;
        if (!avx512) {
            // AVX2 pool rates per sub-projection: 2/3-bit i-quant gate/up is unpack-bound (~20-26 GB/s), IQ4_XS
            // multi-row gate/up reaches ~44-51 GB/s, Q2_0 down ~21 GB/s, and IQ4_NL/Q5_0 down streams near DDR (~43 GB/s).
            const double gu_b = (double) std::min(f.down_off, f.bytes);
            const double dn_b = (double) (f.bytes - std::min(f.down_off, f.bytes));
            const bool i23 = (f.gu_type == 16 || f.gu_type == 17 || f.gu_type == 18 || f.gu_type == 21 || f.gu_type == 22);
            const double gu_bpus = i23 ? 23e3 : (f.gu_type == 23 ? 44e3 : 40e3);
            const double dn_bpus = (f.d_type == 42) ? 23e3 : 43e3;
            cpu_us = std::max(cpu_us, gu_b / gu_bpus + dn_b / dn_bpus);
        }
        const double link_us = blob / link_bpus;
        // CpuWarm prefetches the top CPU-only blobs into L3/V-Cache before the doorbell, giving the pool a head-start
        // on the first 1-2 misses; simultaneous PCIe DMA also shares host DRAM bandwidth with the CPU pool.
        const double warm_save_us = (dm_ != nullptr && dm_->warm != nullptr) ? 35.0 : 0.0;
        const double contend_us = !avx512 ? 0.25 * (blob / 42e3) : 0.10 * (blob / 45e3);
        int32_t* ktl = kt.data() + (size_t) l * (kDmCap + 1);
        for (int m = 1; m <= kDmCap; ++m) {
            auto pool_time = [&](int cpu_m, int st_k) {
                return std::max(kPoolFixUs, kPoolFixUs + cpu_m * cpu_us - warm_save_us) + st_k * contend_us;
            };
            double best = pool_time(m, 0);
            for (int k = 1; k <= std::min(m, stage_slots); ++k) {
                const double t = std::max(pool_time(m - k, k), kStageFixUs + k * link_us);
                if (t < best) { best = t; ktl[(size_t) m] = k; }
            }
            if (ktl[(size_t) m] > 0 && m < min_m) min_m = m;
        }
    }
    if (min_m_out != nullptr) *min_m_out = min_m;
    return kt;
}

// The link rate the staged copies reach changed: the device tail's staged share is planned again for it
void Verifier::set_staged_link(double gbps) {
    if (gbps <= 0.0) return;
    link_gbps_ = gbps;
    DecMoe* d = dm_;
    if (d == nullptr || d->stage_k == nullptr || d->stage_slots <= 0 || g_ == nullptr) return;
    int min_m = d->stage_min;
    const std::vector<int32_t> kt = build_staged_tables(d->stage_slots, gbps, &min_m);
    d->stage_min = min_m;
    const OnDevice on_device(device_);
    (void) basalt::core::device_copy(d->stage_k, kt.data(), kt.size() * 4, cudaMemcpyHostToDevice);
}

bool Verifier::set_staged_fraction(double fraction) {
    time_device_stage_ = true;
    DecMoe* d = dm_;
    if (d == nullptr || d->stage_k == nullptr) return true;
    std::vector<int32_t> table((size_t) g_->n_layers * (basalt::kernels::kDmCap + 1));
    for (int m = 1; m <= basalt::kernels::kDmCap; ++m)
        table[(size_t) m] = std::min(d->stage_slots, (int) std::lround(m * fraction));
    for (int64_t l = 1; l < g_->n_layers; ++l)
        std::copy_n(table.data(), basalt::kernels::kDmCap + 1,
                    table.data() + l * (basalt::kernels::kDmCap + 1));
    const OnDevice on_device(device_);
    return basalt::core::device_copy(d->stage_k, table.data(), table.size() * sizeof(int32_t),
                                      cudaMemcpyHostToDevice) == cudaSuccess;
}

// The staged copies of the last batch window, in ns: [layer * 2] the copy's start and [layer * 2 + 1] its end (0: none this window)
bool Verifier::link_stamps(std::vector<unsigned long long>& out) {
    if (link_st_ == nullptr) return false;
    out.assign((size_t) (le_ - lb_) * 2, 0);
    const OnDevice on_device(device_);
    return cudaMemcpy(out.data(), link_st_, out.size() * 8, cudaMemcpyDeviceToHost) == cudaSuccess;
}

namespace {
template<class Lane>
void free_lane(Lane& lane, int dev) {
    const OnDevice on(dev);
    if (lane.ps) {
        cudaStreamSynchronize(lane.ps);
        cudaStreamDestroy(lane.ps);
        lane.ps = nullptr;
    }
    const auto release = [](auto& p) {
        if (p) cudaFree(p);
        p = nullptr;
    };
    release(lane.ptab);
    release(lane.lay);
    release(lane.pscr);
    release(lane.parr);
    release(lane.rq);
    release(lane.rs);
    lane.warm_left = 0;
}

template<class Lane>
bool open_lane(Lane& lane, DecMoe& d, const ModelGeometry& g, int dev, std::string& err, bool defer = false) {
    using namespace basalt::kernels;
    const OnDevice on(dev);
    const auto& lay = cpu::expert_layout();
    std::vector<NativeExpertLayout> ls;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const auto& f = lay.fmt[(size_t) l];
        ls.push_back(native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type));
    }
    int sharing = d.first->device() == dev;
    for (const auto& x : d.xp) sharing += x.dev == dev;
    const int blocks = dec_moe_peer_blocks(d.pq2);
    lane.pblocks = std::max(1, blocks / sharing);
    const size_t table = (size_t) g.n_layers * g.n_expert * sizeof(*lane.ptab);
    const size_t scratch = dec_moe_peer_scratch_bytes((int) g.n_embd, (int) lay.fmt[0].n_ff);
    const size_t layouts = ls.size() * sizeof(NativeExpertLayout);
    if (blocks <= 0 || cudaStreamCreateWithFlags(&lane.ps, cudaStreamNonBlocking) != cudaSuccess ||
        !dec_moe_table_load(lane.ps) || cudaMalloc(&lane.ptab, table) != cudaSuccess ||
        cudaMemset(lane.ptab, 0, table) != cudaSuccess || cudaMalloc(&lane.lay, layouts) != cudaSuccess ||
        device_copy(lane.lay, ls.data(), layouts, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMalloc(&lane.pscr, scratch) != cudaSuccess || cudaMemset(lane.pscr, 0, scratch) != cudaSuccess ||
        cudaMalloc(&lane.parr, 64) != cudaSuccess) {
        err = std::string("verify: device-planned MoE peer buffers: ") + cudaGetErrorString(cudaGetLastError());
        free_lane(lane, dev);
        return false;
    }
    if (d.router.empty() || !warm_router(d.router, d.scales, &lane.rq, &lane.rs, defer))
        basalt::log::warn("basalt verify", "the peer's L2 warm-up is off");
    else if (defer) lane.warm_left = d.router.size() + d.scales.size() * sizeof(float);
    return true;
}
}  // namespace

// Upload the immutable predictor after acknowledging attach. Launches on
// this same stream can use the predictor as soon as the last copy is queued.
bool Verifier::refill_router(PeerExperts& peer, uint64_t bytes, bool wait, bool& busy, std::string& err) {
    busy = false;
    if (!dm_) return true;
    const auto upload = [&](auto& lane) {
        if (!lane.warm_left) return true;
        const OnDevice on(peer.device());
        busy = true;
        auto status = wait ? cudaStreamSynchronize(lane.ps) : cudaStreamQuery(lane.ps);
        if (!wait && status == cudaErrorNotReady) return true;
        const auto scales = dm_->scales.size() * sizeof(float);
        const bool q = lane.warm_left > scales;
        const size_t left = q ? lane.warm_left - scales : lane.warm_left;
        const size_t offset = (q ? dm_->router.size() : scales) - left;
        const size_t n = std::min<size_t>(left, bytes);
        auto* dst = q ? lane.rq : reinterpret_cast<int8_t*>(lane.rs);
        auto* src = q ? dm_->router.data() : reinterpret_cast<int8_t*>(dm_->scales.data());
        if (status == cudaSuccess)
            status = cudaMemcpyAsync(dst + offset, src + offset, n, cudaMemcpyHostToDevice, lane.ps);
        if (status != cudaSuccess) {
            err = std::string("verify: uploading peer router: ") + cudaGetErrorString(status);
            return false;
        }
        lane.warm_left -= n;
        return true;
    };
    if (&peer == dm_->first) return upload(*dm_);
    for (auto& x : dm_->xp) if (&peer == x.peer) return upload(x);
    return true;
}

void Verifier::drop_split_graphs(bool batch) {
    const auto discard = [](auto& e) {
        if (e) cudaGraphExecDestroy(e);
        e = nullptr;
    };
    for (auto& e : exec_) discard(e);
    for (auto& e : exec_nr_) discard(e);
    for (auto& e : exec_1w_) discard(e);
    for (auto& e : exec_nr_1w_) discard(e);
    if (gs_nk0_) discard(commit_exec_);
    if (batch) {
        for (auto& kv : exec_bm_) discard(kv.second);
        exec_bm_.clear();
    }
}

bool Verifier::detach_peer(int dev, std::string& err) {
    const OnDevice on(device_);
    flush_post_launch();
    if (!wait_commit(err) || !dm_end(err)) return false;
    if (cs_ && cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "verify: cannot synchronize before peer detach";
        return false;
    }
    auto* d = dm_;
    const auto clear = [&](int32_t* res, std::vector<int32_t>& shadow) {
        // Even shapes first captured while drained bind the permanent CUDA0 table.
        if (cudaMemsetAsync(res, 0xff, shadow.size() * sizeof(int32_t), cs_) != cudaSuccess ||
            cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = "verify: clearing peer residency failed";
            return false;
        }
        std::fill(shadow.begin(), shadow.end(), -1);
        return true;
    };
    if (d && d->pdev == dev) {
        if (d->warm) { warm_pool_->idle_stop(); d->warm->res1 = nullptr; }
        if (!clear(d->res1, d->shadow1)) return false;
        if (hs_rows_ || gs_nk0_) drop_split_graphs(gs_nk0_ || !hs_two_);
        hs_free();
        gs_free();
        free_lane(*d, dev);
        d->pdev = -1;
    }
    if (d) for (auto& x : d->xp) {
        if (x.dev != dev || !x.ps) continue;
        if (!clear(x.res, x.shadow)) return false;
        free_lane(x, dev);
    }
    if (peer_ && peer_->device() == dev) peer_ = nullptr;
    return true;
}

bool Verifier::attach_peer(PeerExperts* peer, std::string& err) {
    const OnDevice on(device_);
    auto* d = dm_;
    if (!d) {
        if (std::find(xpeers_.begin(), xpeers_.end(), peer) == xpeers_.end()) peer_ = peer;
        return true;
    }
    if (peer == d->first && d->pdev < 0) {
        if (!wait_commit(err) || !open_lane(*d, *d, *g_, peer->device(), err, true)) return false;
        peer_ = peer;
        d->pdev = peer->device();
        hs_init(true);
        gs_init();
        if (gs_nk0_) drop_split_graphs(true);
    }
    for (auto& x : d->xp) {
        if (x.peer != peer || x.ps) continue;
        x.dev = peer->device();
        if (!open_lane(x, *d, *g_, x.dev, err, true)) return false;
    }
    return true;
}

bool Verifier::dm_init(std::string& err) {
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    const char* why = nullptr;
    // the peer card's kernel holds kVerifyDmMaxT rows; CUDA0's own planners kDmCap entries
    const bool peers = peer_ != nullptr || !xpeers_.empty();
    const int rows = peers ? (int) kVerifyDmMaxT : std::min((int) kVerifyDmMaxRows, (int) (kDmCap / std::max<int64_t>(1, ss_->k)));
    if (!lay.native) why = "the experts are not a native pack";
    else if (all_resident_ && !elastic_experts_) why = "every expert is resident";
    else if (hits_.h_res == nullptr) why = "no host residency table";
    else if ((int64_t) std::min(max_t_, rows) * ss_->k > kDmCap) why = "the window is too large";   // (a batch window of more rows than a segment runs the host-planned tail)
    for (int64_t l = 0; why == nullptr && l < g.n_layers; ++l) {
        const auto& f = lay.fmt[(size_t) l];
        if (!dec_moe_layer_ok(f, peers)) why = "an expert format the kernels do not cover";
    }
    if (why != nullptr) {
        basalt::log::warn("basalt verify", "the device-planned MoE tail is off: %s", why);
        if (route_tail_skip_ > 0) basalt::log::info("basalt verify", "route-tail-skip is off: it needs the device-planned MoE tail");
        if (route_prior_ > 0.0f) basalt::log::info("basalt verify", "route-prior is off: it needs the device-planned MoE tail");
        route_tail_skip_ = 0;
        route_prior_ = 0.0f;
        return true;
    }
    DecMoe* d = new DecMoe;
    dm_ = d;
    dm_rows_ = std::min(max_t_, rows);
    const int64_t LE = g.n_layers * g.n_expert, N = g.n_embd, T = dm_rows_, K = ss_->k;
    d->rings = le_ - lb_;
    d->x_stride = (size_t) (T * N);
    d->xq_stride = (size_t) (T * (N / 32) * 36);
    bool ok = cudaMalloc((void**) &d->res0, (size_t) LE * 4) == cudaSuccess &&
              cudaMalloc((void**) &d->res1, (size_t) LE * 4) == cudaSuccess &&
              cudaMalloc((void**) &d->plan, sizeof(DmPlan)) == cudaSuccess &&
              cudaMalloc((void**) &d->ctr, 64) == cudaSuccess && cudaMemset(d->ctr, 0, 64) == cudaSuccess &&
              cudaMemset(d->res1, 0xff, (size_t) LE * 4) == cudaSuccess &&
              mapped((size_t) d->rings * sizeof(DmRing), (void**) &d->h_ring, (void**) &d->m_ring) &&
              mapped((size_t) d->rings * d->x_stride * 4, (void**) &d->h_x, (void**) &d->m_x) &&
              mapped((size_t) d->rings * d->xq_stride, (void**) &d->h_xq, (void**) &d->m_xq) &&
              mapped(256, (void**) &d->h_w, (void**) &d->m_w) &&
              mapped((size_t) (T * K * N) * 4, (void**) &d->h_rows, (void**) &d->m_rows) &&
              cudaMalloc(&d->vscr, dec_moe_vram_scratch_bytes((int) lay.fmt[0].n_ff)) == cudaSuccess &&
              cudaMalloc((void**) &d->vsync, (kDmCap + 1) * 4) == cudaSuccess &&
              cudaMemset(d->vsync, 0, (kDmCap + 1) * 4) == cudaSuccess &&
              cudaMalloc(&d->xq_pub, d->xq_stride) == cudaSuccess &&
              cudaMalloc((void**) &d->pub, (size_t) d->rings * 16) == cudaSuccess &&
              cudaMemset(d->pub, 0, (size_t) d->rings * 16) == cudaSuccess &&
              cudaMalloc((void**) &d->cseen, 4) == cudaSuccess && cudaMemset(d->cseen, 0, 4) == cudaSuccess &&
              cudaMalloc((void**) &d->landed, (size_t) (d->rings + 1) * 4) == cudaSuccess &&
              cudaMemset(d->landed, 0, (size_t) (d->rings + 1) * 4) == cudaSuccess;
    if (ok && cudaHostAlloc((void**) &d->landed_pin, DecMoe::kPinSlots * 4, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        d->landed_pin = nullptr;
    }
    d->vram = -1;
    if (ok && hits_.slot_off != nullptr && hits_.n_slots > 0)
        ok = cudaMalloc((void**) &d->slot_off, (size_t) hits_.n_slots * 8) == cudaSuccess &&
             basalt::core::device_copy(d->slot_off, hits_.slot_off, (size_t) hits_.n_slots * 8, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok)
        ok = cudaMalloc((void**) &d->ptab0, (size_t) LE * 8) == cudaSuccess &&
             cudaMemset(d->ptab0, 0, (size_t) LE * 8) == cudaSuccess;
    if (ok && diagnostics().wait_stats)
        ok = cudaMalloc((void**) &d->wstat, kDmStatWords * 8) == cudaSuccess &&
             cudaMemset(d->wstat, 0, kDmStatWords * 8) == cudaSuccess;
    if (ok && (route_tail_skip_ > 0 || route_prior_ > 0.0f))
        ok = cudaMalloc((void**) &d->route_counts, 8 * 8) == cudaSuccess && cudaMemset(d->route_counts, 0, 8 * 8) == cudaSuccess;
    if (!ok) { err = "verify: device-planned MoE buffers"; return false; }
    d->rows_words = (size_t) (T * K * N);
    d->tags = d->wstat == nullptr;
    d->shadow0.assign((size_t) LE, INT32_MIN);
    d->shadow1.assign((size_t) LE, -1);
    d->pin_stride = (size_t) LE * 24;   // [res0 | ptab0 | res1 | ptab1] per slot
    if (cudaHostAlloc((void**) &d->pin, d->pin_stride * DecMoe::kPinSlots, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        d->pin = nullptr;
    }
    // the warm-ups' predictors, quantized once: every layer's router in int8 for the peer's, in 4-bit for the CPU pool's
    // the staged share and the CPU warm-up are for layers with q8 activation rows
    const bool float_rows = std::any_of(lay.fmt.begin(), lay.fmt.end(), [](const basalt::kernels::cpu::NativeFmt& f) {
        return f.gu_act == basalt::kernels::cpu::kNativeActF32;
    });
    const bool cpu_warm = warm_pool_ != nullptr && warm_src_ != nullptr && K <= 16 && !float_rows &&
                          (int64_t) lay.fmt.size() == g.n_layers &&
                          std::all_of(lay.fmt.begin(), lay.fmt.end(), [](const basalt::kernels::cpu::NativeFmt& f) {
                              return f.bytes > 0 && f.down_off <= f.bytes;
                          });
    std::vector<int8_t> rq_h;
    std::vector<float> rs_h;
    std::vector<uint8_t> rq4_h;
    std::vector<float> rs4_h;
    // Build the primary tables even for a start under external ownership.
    // The first attach must work with graphs captured before any peer existed.
    const bool peer_on = peer_ != nullptr;
    const bool codes_ok = (cpu_warm || peer_on) &&
                          router_codes(*wt_, g, peer_on ? &rq_h : nullptr, peer_on ? &rs_h : nullptr,
                                       cpu_warm ? &rq4_h : nullptr, cpu_warm ? &rs4_h : nullptr);
    if (peer_on) {
        d->first = peer_;
        if (codes_ok) {
            d->router = std::move(rq_h);
            d->scales = std::move(rs_h);
        }
        for (const auto& f : lay.fmt) d->pq2 |= f.gu_type == 42;
        d->tag = true;
        for (size_t i = 0; i < d->rows_words; ++i) ((volatile uint32_t*) d->h_rows)[i] = dec_moe_tag_word();
        for (PeerExperts* xpe : xpeers_) {
            if (!xpe) continue;
            if ((int) d->xp.size() == kDmMaxX) {
                basalt::log::warn("basalt verify", "the device plan serves %d further peers; the others' experts run on the CPU",
                                  kDmMaxX);
                break;
            }
            auto& x = d->xp.emplace_back();
            x.peer = xpe;
            x.dev = xpe->device();
            if (cudaMalloc((void**) &x.res, (size_t) LE * 4) != cudaSuccess ||
                cudaMemset(x.res, 0xff, (size_t) LE * 4) != cudaSuccess ||
                !mapped((size_t) d->rings * sizeof(DmRing), (void**) &x.h_ring, (void**) &x.m_ring) ||
                !mapped(256, (void**) &x.h_w, (void**) &x.m_w)) {
                err = "verify: device-planned MoE buffers of a further peer";
                return false;
            }
            x.shadow.assign((size_t) LE, INT32_MIN);
        }
        d->shadow1.assign((size_t) LE, INT32_MIN);
        if (peer_->valid()) {
            if (!open_lane(*d, *d, *g_, peer_->device(), err)) return false;
            d->pdev = peer_->device();
            for (auto& x : d->xp)
                if (x.peer->valid() && !open_lane(x, *d, *g_, x.dev, err)) return false;
            hs_init();
            gs_init();
        } else {
            peer_ = nullptr;
        }
    }
    if (cpu_warm && codes_ok) {
        CpuWarm* w = new CpuWarm;
        w->rq = std::move(rq4_h);
        w->rs = std::move(rs4_h);
        w->n_expert = (int) g.n_expert; w->n_embd = (int) N; w->k = (int) K; w->src = warm_src_;
        w->bytes.resize((size_t) g.n_layers);
        w->down_off.resize((size_t) g.n_layers);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            w->bytes[(size_t) l] = lay.fmt[(size_t) l].bytes;
            w->down_off[(size_t) l] = lay.fmt[(size_t) l].down_off;
        }
        w->logits.assign((size_t) kVerifyDmMaxRows * g.n_expert, 0.0f);
        d->warm = w;
    }
    // The staged share: on one card, a batch window's layer with enough CPU misses sends some of them to CUDA0, copied
    // over PCIe from their RAM copies into staging while the pool reads the rest.  An expert without a mapped RAM copy
    // is never staged; the addresses are read again before a batch window when the source's places moved (a swap).
    // The count staged for m misses balances the pool's time for the rest against the copy's, both reading host
    // memory at once, priced per layer for mixed-size packs and the measured host-to-device PCIe rate.
    bool stage = !float_rows && !d->first && d->xp.empty() && lb_ == 0 && le_ == g.n_layers && hand_in_ == nullptr &&
                 warm_src_ != nullptr && staging_ != nullptr && (int64_t) lay.fmt.size() == g.n_layers && lay.max_blob > 0;
    for (int64_t l = 0; stage && l < g.n_layers; ++l)
        stage = warm_src_->pcie_layer(l) && lay.fmt[(size_t) l].bytes > 0 && lay.fmt[(size_t) l].bytes % 16 == 0;
    const int64_t stride = dec_moe_stage_stride((int64_t) lay.max_blob);
    const int stage_slots =
        (int) std::min<int64_t>(kDmStageMax, (int64_t) (kStagingBlobs * (int64_t) lay.max_blob) / stride);
    if (stage && stage_slots >= 1) {
        // per layer: the pool's experts after its doorbell, the staged ones after the copy, their own launches and
        // the combine's wait for them
        const double link_bpus = link_gbps_ > 0.0 ? link_gbps_ * 1e3 : 18e3;
        int min_m = kDmCap;
        const std::vector<int32_t> kt = build_staged_tables(stage_slots, link_gbps_, &min_m);
        d->stage_blob = (int64_t) lay.max_blob;
        d->stage_slots = stage_slots;
        int st_least = 0, st_greatest = 0;   // the copy's blocks go first as the FFN read's leave the SMs
        bool sok = cudaMalloc((void**) &d->stage_src, (size_t) LE * 8) == cudaSuccess &&
                   cudaMemset(d->stage_src, 0, (size_t) LE * 8) == cudaSuccess &&
                   cudaMallocHost((void**) &d->stage_host, (size_t) LE * 8) == cudaSuccess &&
                   cudaMalloc((void**) &d->stage_k, kt.size() * 4) == cudaSuccess &&
                   basalt::core::device_copy(d->stage_k, kt.data(), kt.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaDeviceGetStreamPriorityRange(&st_least, &st_greatest) == cudaSuccess &&
                   cudaStreamCreateWithPriority(&d->st_s, cudaStreamNonBlocking, st_greatest) == cudaSuccess &&
                   cudaEventCreateWithFlags(&d->st_fork, cudaEventDisableTiming) == cudaSuccess &&
                   cudaEventCreateWithFlags(&d->st_join, cudaEventDisableTiming) == cudaSuccess;
        if (!sok) { err = "verify: the staged share's buffers"; return false; }
        std::memset(d->stage_host, 0, (size_t) LE * 8);
        d->stage_gen = warm_src_->places_generation() + 1;   // read at the first batch window
        d->stage_stride = stride;
        d->stage_blocks = 8;
        d->stage_min = min_m;
        basalt::log::info("basalt verify", "the verify window's staged share is on (up to %d slots, %.1f GB/s link, from %d misses)",
                          stage_slots, link_bpus / 1e3, d->stage_min);
    }
    std::string served;
    if (d->pdev >= 0) {
        served = ", the peer card served by a persistent kernel (" + std::to_string(d->pblocks) + " blocks";
        for (const DecMoe::XPeer& x : d->xp) served += ", then " + std::to_string(x.pblocks) + " on CUDA" + std::to_string(x.dev);
        served += ")";
    }
    basalt::log::info("basalt verify", "the MoE tail planned on the device%s", served.c_str());
    if (d->warm != nullptr)
        basalt::log::info("basalt verify", "the CPU pool warms up to %d likeliest next-layer experts between doorbells",
                          CpuWarm::kMaxBlobs);
    return true;
}

void Verifier::dm_free() {
    DecMoe* d = dm_;
    if (d == nullptr) return;
    hs_free();
    gs_free();
    if (d->warm != nullptr) {
        warm_pool_->idle_stop();
        delete d->warm;
    }
    if (d->pdev >= 0) free_lane(*d, d->pdev);
    for (DecMoe::XPeer& x : d->xp) {
        if (x.ps) free_lane(x, x.dev);
        if (x.res) cudaFree(x.res);
        for (void* h : {(void*) x.h_ring, (void*) x.h_w})
            if (h) cudaFreeHost(h);
    }
    if (d->st_s) { cudaStreamSynchronize(d->st_s); cudaStreamDestroy(d->st_s); }
    for (cudaEvent_t e : {d->st_fork, d->st_join})
        if (e) cudaEventDestroy(e);
    for (void* p : {(void*) d->res0, (void*) d->res1, (void*) d->plan, (void*) d->ctr, (void*) d->slot_off, d->vscr,
                    (void*) d->vsync, d->xq_pub, (void*) d->wstat,
                    (void*) d->ptab0, (void*) d->pub, (void*) d->cseen, (void*) d->landed,
                    (void*) d->stage_src, (void*) d->stage_k, (void*) d->route_counts})
        if (p) cudaFree(p);
    if (d->stage_host) cudaFreeHost(d->stage_host);
    if (d->pin) cudaFreeHost(d->pin);
    if (d->landed_pin) cudaFreeHost(d->landed_pin);
    for (void* h : {(void*) d->h_ring, (void*) d->h_x, (void*) d->h_xq, (void*) d->h_w, (void*) d->h_rows})
        if (h) cudaFreeHost(h);
    delete d;
    dm_ = nullptr;
}

std::vector<std::string> Verifier::route_report() const {
    if (dm_ == nullptr || dm_->route_counts == nullptr) return {};
    const OnDevice on(device_);
    unsigned long long c[8] = {};
    if (basalt::core::device_copy(c, dm_->route_counts, sizeof c, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return {};
    }
    return ::basalt::core::route_report(c, route_tail_skip_, route_prior_);
}

}  // namespace basalt::core
