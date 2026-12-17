// src/models/deepseek41/prefill_ffn.cpp - the routed and shared experts over a chunk of prompt tokens. With gpu-mode
// split one instance runs one card's layers: its buffers live on that device and it stages experts from that card's tier.
//
// Routed: the (token, slot) pairs of the chunk are grouped by expert; each expert's blob is staged once (copied from the
// VRAM tier or the pinned RAM tier, else read from the file) and runs over all its tokens on the MMQ products (gate/up,
// clamped SwiGLU, down). Staging of one launch overlaps the products of the previous one. A second card computes its own
// experts and a share of the RAM ones, read over its own link, beside the main card (prefill::PeerShare), and in a chunk
// the host buffers hold the CPU pool computes a share of them straight from RAM, on a thread of its own: the three are
// shared out by what each takes (prefillp::RamShare), the experts with the fewest rows to the pool. The file experts are
// read meanwhile and staged launch by launch as they land. All rows join the main card's before the weighted sum.
// Shared: the dense matvec over columns of up to eight tokens.
#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "models/deepseek41/prefill_ffn.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/core/device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "basalt/core/expert_tier.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {

using prefillp::kStageExperts;
constexpr int kSharedRows = 1024;   // tokens per shared-expert sub-chunk
constexpr int kNvfp4 = 40;          // ggml's NVFP4: its blob ends in the FP32 scale tail

// The scale tails of a launch's experts (NVFP4 only), either via per-expert device pointers or strided staging blobs.
basalt::prefill::mmq::ClampedTails clamped_tails_of(const ExpertLayer& el, const void* const* w_ptrs,
                                                    const uint8_t* blobs, const int32_t* bounds, int n) {
    basalt::prefill::mmq::ClampedTails t;
    if (el.gu_type != kNvfp4) return t;
    t.ptrs = reinterpret_cast<const uint8_t* const*>(w_ptrs);
    t.blobs = blobs;
    t.stride = staged_stride(el);
    t.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
    t.bounds = bounds;
    t.n = n;
    return t;
}

ExpertTails tails_of(const ExpertLayer& el, const uint8_t* blobs, const int32_t* bounds, int n) {
    ExpertTails t;
    if (el.gu_type != kNvfp4) return t;
    t.blobs = blobs;
    t.stride = staged_stride(el);
    t.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
    t.bounds = bounds;
    t.n = n;
    return t;
}

// The CPU pool's share of a layer runs on a thread of its own: it is more experts than one pool batch holds, so the
// pool takes it batch after batch, and the prompt's thread goes on staging the cards' experts meanwhile.
class PoolDriver {
public:
    ~PoolDriver() {
        if (!thread_.joinable()) return;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return !busy_; });
            quit_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    /// `jobs` and what they point at stay as they are until join.
    void start(kernels::cpu::ExpertPool* pool, const kernels::cpu::NativeFmt& f, kernels::cpu::ExpertJobMulti* jobs, int n) {
        if (!thread_.joinable()) {
            try {
                thread_ = std::thread([this] { run(); });
            } catch (const std::exception&) {   // no thread to be had: the share runs here, as one batch after another
                const auto t0 = std::chrono::steady_clock::now();
                pool->run_split_multi_native(f, jobs, n);
                ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return;
            }
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            pool_ = pool;
            fmt_ = &f;
            jobs_ = jobs;
            n_ = n;
            busy_ = true;
        }
        cv_.notify_all();
    }
    /// The share is done: its wall time in ms.
    double join() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !busy_; });
        return ms_;
    }

private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return quit_ || busy_; });
            if (quit_) return;
            lk.unlock();
            const auto t0 = std::chrono::steady_clock::now();
            pool_->run_split_multi_native(*fmt_, jobs_, n_);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            lk.lock();
            ms_ = ms;
            busy_ = false;
            cv_.notify_all();
        }
    }
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    kernels::cpu::ExpertPool* pool_ = nullptr;
    const kernels::cpu::NativeFmt* fmt_ = nullptr;
    kernels::cpu::ExpertJobMulti* jobs_ = nullptr;
    int n_ = 0;
    double ms_ = 0;
    bool busy_ = false, quit_ = false;
};

class Impl final : public PrefillFfn {
public:
    Impl(const DsModel& m, LayerOps& ops, int cap, int card)
        : m_(m), host_(m.prompt_host()), g_(m.geo()), ops_(ops), cap_(cap), device_(m.card_device(card)), tier_lo_(m.tier_lo(card)) {}
    ~Impl() override {
        core::OnDevice here(device_);
        stop_prefetch();
        if (copy_) cudaStreamSynchronize(copy_);
        if (ids_st_) cudaStreamSynchronize(ids_st_);
        for (int i = 0; i < 2; ++i)
            if (h_done_[i]) cudaEventSynchronize(h_done_[i]);
        for (cudaEvent_t e : pf_events_) cudaEventDestroy(e);
        for (const auto& o : pf_out_) cudaEventDestroy(o.first);
        for (Stage& b : stage_) {
            if (b.copied) cudaEventDestroy(b.copied);
            if (b.done) cudaEventDestroy(b.done);
        }
        for (Stage& b : dstage_) {
            if (b.copied) cudaEventDestroy(b.copied);
            if (b.done) cudaEventDestroy(b.done);
        }
        for (int i = 0; i < 2; ++i)
            if (h_done_[i]) cudaEventDestroy(h_done_[i]);
        if (ids_ev_in_) cudaEventDestroy(ids_ev_in_);
        if (ids_ev_out_) cudaEventDestroy(ids_ev_out_);
        if (ids_st_) cudaStreamDestroy(ids_st_);
        if (copy_) cudaStreamDestroy(copy_);
        for (void* p : dev_) cudaFree(p);
        for (void* p : pinned_) cudaFreeHost(p);
    }

    bool init(std::string& err) {
        core::OnDevice here(device_);
        namespace mmq = basalt::prefill::mmq;
        for (const ExpertLayer& e : m_.pack().experts)
            if (!mmq::fits(e.gu_type, 2 * g_.n_ff_exp) || !mmq::fits(e.d_type, g_.n_embd)) {
                err = "deepseek41: the prompt MMQ path does not cover an expert format of this pack";
                return false;
            }
        // the host buffers were allocated with the tier, before it took the free RAM
        tier_ = ops_.expert_tier(err);
        if (!tier_) {
            if (err.empty()) err = "deepseek41: the prompt path needs the expert tier";
            return false;
        }
        const size_t K = (size_t) g_.n_used, n = (size_t) g_.n_embd;
        max_rows_ = prefillp::stage_rows(K, cap_);
        const size_t E = (size_t) cap_ * K, R = (size_t) max_rows_, ff = (size_t) g_.n_ff_exp;
        const size_t bnd_cap = 2 * (size_t) g_.n_expert + 16;
        // the largest q8 buffer either product reads; xq_tok_ holds the chunk's quantized inputs once per layer
        bool ok = dev(xq1_, mmq::q8_bytes((int64_t) R, g_.n_embd)) &&
                  dev(xq2_, mmq::q8_bytes((int64_t) R, g_.n_ff_exp)) &&
                  dev(xq_tok_, mmq::q8_bytes((int64_t) cap_, g_.n_embd));
        ok = ok && dev(gu_, R * 2 * ff * 4);
        ok = ok && dev(ident_, E * 4) && dev(rows_, E * n * 4) && dev(map_, E * 4) && dev(sbnd_, 8 * 4) &&
             dev(bnd_all_, bnd_cap * 4);
        ok = ok && pin(h_ids_, E * 4);
        for (int i = 0; i < 2; ++i) {
            ok = ok && pin(h_tok_[i], E * 4) && pin(h_map_[i], E * 4) && pin(h_bnd_[i], bnd_cap * 4) &&
                 cudaEventCreateWithFlags(&h_done_[i], cudaEventDisableTiming) == cudaSuccess;
        }
        for (int i = 0; i < 2; ++i) {
            Stage& b = stage_[i];
            ok = ok && dev(b.blobs, host_.device_stride * kStageExperts) && dev(b.tok, R * 4) &&
                 dev(b.w_gu, kStageExperts * sizeof(void*)) && dev(b.w_dn, kStageExperts * sizeof(void*)) &&
                 pin(b.h_w_gu, kStageExperts * sizeof(void*)) && pin(b.h_w_dn, kStageExperts * sizeof(void*)) &&
                 cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) == cudaSuccess;
        }
        ok = ok && cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithFlags(&ids_st_, cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&ids_ev_in_, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&ids_ev_out_, cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            err = "out of memory for the prefill expert buffers";
            return false;
        }
        mmq::iota(ident_, (int64_t) E, nullptr);
        cudaDeviceSynchronize();
        memory_ = core::device_rates(device_).mem_bytes;
        // every tile the products may pick, on each card that runs them: a tile's first launch in a long chunk would wait
        // for the expert copies queued on the card
        std::vector<std::pair<int, int64_t>> routed, all;
        auto add = [](std::vector<std::pair<int, int64_t>>& v, int t, int64_t rows) {
            if (std::find(v.begin(), v.end(), std::make_pair(t, rows)) == v.end()) v.emplace_back(t, rows);
        };
        for (const ExpertLayer& e : m_.pack().experts) {
            add(routed, e.gu_type, 2 * (int64_t) g_.n_ff_exp);
            add(routed, e.d_type, g_.n_embd);
        }
        all = routed;
        const int64_t nf = (int64_t) g_.n_ff_exp * std::max(g_.n_shared, 1);
        const std::pair<const char*, int64_t> shexp[] = {{"ffn_gate_shexp.weight", nf}, {"ffn_up_shexp.weight", nf},
                                                         {"ffn_down_shexp.weight", g_.n_embd}, {"engram_kv.weight", 5 * g_.n_embd}};
        for (int il = 0; il < g_.n_layers; ++il)
            for (const auto& [name, rows] : shexp)
                if (const DevTensor* t = m_.tensor(il, name); t && mmq::fits(t->type, rows)) add(all, t->type, rows);
        for (const auto& [t, rows] : all) mmq::load(t, rows);
        if (tier_->peer_share())   // every second card runs its block's prompt products
            for (const auto& p : tier_->peers()) {
                const core::OnDevice od(p->device());
                for (const auto& [t, rows] : routed) mmq::load(t, rows);
            }
        return true;
    }

    uint64_t device_bytes() const override { return allocated_bytes_ + ctx_.device_bytes(); }

    void chunk_layers(const std::vector<int>& tokens) override {
        core::OnDevice here(device_);
        if (ids_staged_layer_ >= 0) {
            cudaEventSynchronize(ids_ev_out_);
            ids_staged_layer_ = -1;
        }
        run_layers_ = (int) tokens.size();
        layer_tokens_ = tokens;
        layer0_noted_ = false;
    }

    void prepare_routed(int il, int T, const int32_t* ids, void* stream) override {
        core::OnDevice here(device_);
        cudaStream_t st = (cudaStream_t) stream;
        if (ids_staged_layer_ >= 0) cudaEventSynchronize(ids_ev_out_);
        cudaEventRecord(ids_ev_in_, st);
        cudaStreamWaitEvent(ids_st_, ids_ev_in_, 0);
        cudaMemcpyAsync(h_ids_, ids, (size_t) T * (size_t) g_.n_used * 4, cudaMemcpyDeviceToHost, ids_st_);
        cudaEventRecord(ids_ev_out_, ids_st_);
        ids_staged_layer_ = il;
        ids_staged_tokens_ = T;
        if (il == tier_lo_) {
            stop_prefetch();
            ahead_ = false;
            layer0_noted_ = false;
            if (tier_->observed_total(0) == 0) {
                ahead_primed_ = false;
                return;
            }
            ahead_primed_ = true;
            if (use_stream(T)) {
                ahead_ = start_ahead();
                if (ahead_) {
                    const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
                    const int64_t target = std::min<int64_t>(prefillp::kAheadSlots, (int64_t) run_layers_ * G);
                    while (issued_ < target && !host_.reads.busy()) {
                        if (!issue_next(prime_error_)) break;
                    }
                }
            }
        }
    }

    bool routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
                std::string& err) override {
        core::OnDevice here(device_);
        namespace mmq = basalt::prefill::mmq;
        const int K = g_.n_used;
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
        if (L.bytes != el.blob_bytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
            return false;
        }
        cudaStream_t st = (cudaStream_t) stream;
        if (il == tier_lo_ && !ahead_primed_) {   // this card's first layer of the chunk: the read-ahead starts over
            stop_prefetch();
            ahead_ = false;
            layer0_noted_ = false;
            if (tier_->observed_total(0) == 0) {
                if (ids_staged_layer_ == il && ids_staged_tokens_ == T) {
                    cudaEventSynchronize(ids_ev_out_);
                } else {
                    cudaStreamSynchronize(st);
                    basalt::core::device_copy(h_ids_, ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost);
                    ids_staged_layer_ = il;
                    ids_staged_tokens_ = T;
                    cudaEventRecord(ids_ev_out_, ids_st_);
                }
                for (int e = 0; e < T * K; ++e) {
                    if (h_ids_[e] < 0 || h_ids_[e] >= g_.n_expert) {
                        err = "deepseek41: router returned a bad expert id";
                        return false;
                    }
                }
                tier_->note_prompt_routes(0, h_ids_, T, K);
                layer0_noted_ = true;
            }
            if (use_stream(T)) ahead_ = start_ahead();
        }
        ahead_primed_ = false;
        if (!prime_error_.empty()) {
            err = prime_error_;
            return false;
        }
        if (ahead_) return routed_ahead(il, T, x, ids, w, out, st, err);
        if (ids_staged_layer_ == il && ids_staged_tokens_ == T) {
            cudaEventSynchronize(ids_ev_out_);
            ids_staged_layer_ = -1;
        } else {
            cudaStreamSynchronize(st);
            basalt::core::device_copy(h_ids_, ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost);
        }
        const int buf = il & 1;
        cudaEventSynchronize(h_done_[buf]);
        int32_t* const map_h = h_map_[buf];
        std::vector<std::vector<int32_t>> by((size_t) g_.n_expert);   // pair = t * K + slot
        for (int e = 0; e < T * K; ++e) {
            if (h_ids_[e] < 0 || h_ids_[e] >= g_.n_expert) {
                err = "deepseek41: router returned a bad expert id";
                return false;
            }
            by[(size_t) h_ids_[e]].push_back(e);
        }
        const int tl = il - tier_lo_;
        if (!(il == tier_lo_ && layer0_noted_)) tier_->note_prompt_routes(tl, h_ids_, T, K);
        layer0_noted_ = false;
        std::vector<int> used;
        for (int e = 0; e < g_.n_expert; ++e)
            if (!by[(size_t) e].empty()) used.push_back(e);
        tier_->stamp_prompt_chunk(tl, used.data(), (int) used.size());
        Share share;
        if (!plan_share(il, T, x, by, used, share, map_h, stream, err)) return false;

        // Only the launch order changes. map_h still maps every original slot to its product.
        const auto first = std::stable_partition(used.begin(), used.end(), [&](int e) {
            const auto src = tier_->locate(tl, e);
            return src.dev || src.pinned;
        });
        const size_t resident = (size_t) (first - used.begin());
        if (used.size() - resident > 1) {
            std::stable_sort(first, used.end(), [&](int a, int b) {
                const size_t ca = by[(size_t) a].size(), cb = by[(size_t) b].size();
                if (ca != cb) return ca > cb;
                const int la = tier_->recent_uses(tl, a), lb = tier_->recent_uses(tl, b);
                return la != lb ? la > lb : a < b;
            });
        }
        size_t wave = resident, end = resident;
        std::vector<core::FileReads::Blob> batch;
        std::vector<core::ExpertTier::PromptAdmit> wave_admit;
        bool wave_inflight = false;
        struct WaveCleanup {
            core::FileReads& reads;
            core::ExpertTier* tier;
            std::vector<core::ExpertTier::PromptAdmit>& admit;
            bool& inflight;
            ~WaveCleanup() {
                if (!inflight) return;
                std::string ignored;
                const bool ok = reads.wait(ignored);
                tier->finish_prompt_admit(admit.data(), admit.size(), ok);
                admit.clear();
                inflight = false;
            }
        } wave_cleanup{host_.reads, tier_, wave_admit, wave_inflight};
        const auto wait_wave = [&]() {
            if (!wave_inflight) return true;
            const bool ok = host_.reads.wait(err);
            tier_->finish_prompt_admit(wave_admit.data(), wave_admit.size(), ok);
            wave_admit.clear();
            wave_inflight = false;
            return ok;
        };
        // The blobs [first, first + count) of the wave out are in (the reader marks each as it lands).
        const auto wait_landed = [&](size_t first, size_t count) {
            for (size_t i = first; i < first + count; ++i)
                for (uint32_t spins = 0; !host_.reads.landed(i); ++spins) {
                    basalt::platform::cpu_relax();
                    if ((spins & 255u) == 255u) std::this_thread::yield();
                }
        };
        const auto submit = [&]() {
            if (end == used.size()) return true;
            if (!wait_wave()) return false;   // the wave before it is read and its admissions are published
            if (!host_.ring_pieces) {
                err = "deepseek41: no host ring for file experts";
                return false;
            }
            // The ring is shared by all launches. Only their DMA needs to finish before reuse.
            for (const Stage& b : stage_)
                if (cudaEventSynchronize(b.copied) != cudaSuccess) {
                    err = "deepseek41: staging prompt experts failed";
                    return false;
                }
            wave = end;
            end = std::min(used.size(), wave + host_.ring_pieces);
            batch.clear();
            wave_admit.clear();
            const uint64_t base_off = m_.pack().experts_range.offset + el.offset;
            for (size_t i = wave; i < end; ++i) {
                const int e = used[i];
                core::ExpertTier::PromptAdmit adm;
                if (uint8_t* dst = tier_->admit_prompt_miss(tl, e, adm)) {
                    wave_admit.push_back(adm);
                    batch.push_back({base_off + (uint64_t) e * el.blob_bytes, el.blob_bytes, dst, /*padded=*/true});
                } else {
                    batch.push_back(file_blob(el, e, (int64_t) (i - wave)));
                }
            }
            host_.reads.start(batch);
            wave_inflight = true;
            return true;
        };
        if (!submit()) return false;

        const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                               mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
        if (!used.empty()) mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);

        // the main card's rows first, in launch order; the second card's and the CPU's blocks after them
        int64_t pos = 0;
        size_t bnd_off = 0;
        for (size_t b0 = 0; b0 < used.size();) {
            // experts of this launch: up to kStageExperts, up to max_rows_ rows
            int nb = 0;
            int64_t rows = 0, max_rows = 0;
            if (b0 >= resident && b0 == end && !submit()) return false;
            size_t stop = b0 < resident ? resident : end;
            if (b0 >= resident) {
                // A launch of file experts is the ones that have landed by now, at least one: the link and the
                // products follow the reads blob by blob, and behind the layer's last read stands the copy of the few
                // experts that landed with it, not of a whole launch that waited for it.
                wait_landed(b0 - wave, 1);
                size_t in = b0 + 1;
                while (in < stop && in - b0 < (size_t) kStageExperts && host_.reads.landed(in - wave)) ++in;
                stop = in;
            }
            while (b0 + (size_t) nb < stop && nb < kStageExperts) {
                const int64_t c = (int64_t) by[(size_t) used[b0 + (size_t) nb]].size();
                if (nb > 0 && rows + c > max_rows_) break;
                rows += c;
                max_rows = std::max(max_rows, c);
                ++nb;
            }
            Stage& B = stage_[launch_++ & 1];
            cudaEventSynchronize(B.copied);                  // the pinned staging of the launch before last is free
            cudaStreamWaitEvent(copy_, B.done, 0);           // so is its device buffer
            for (int q = 0; q < nb; ++q) {
                const int e = used[b0 + (size_t) q];
                uint8_t* dst = B.blobs + staged_stride(el) * (size_t) q;
                const auto src = tier_->locate(tl, e);
                if (src.dev && zero_copy) {
                    B.h_w_gu[q] = src.dev;
                    B.h_w_dn[q] = (const uint8_t*) src.dev + L.down_off;
                } else if (src.dev) {
                    cudaMemcpyAsync(dst, src.dev, L.bytes, cudaMemcpyDeviceToDevice, copy_);
                    B.h_w_gu[q] = dst;
                    B.h_w_dn[q] = dst + L.down_off;
                } else if (src.pinned) {
                    cudaMemcpyAsync(dst, src.pinned, L.bytes, cudaMemcpyHostToDevice, copy_);
                    B.h_w_gu[q] = dst;
                    B.h_w_dn[q] = dst + L.down_off;
                } else {
                    cudaMemcpyAsync(dst, batch[b0 + q - wave].dst, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
                    B.h_w_gu[q] = dst;
                    B.h_w_dn[q] = dst + L.down_off;
                }
            }
            if (zero_copy) {
                cudaMemcpyAsync(B.w_gu, B.h_w_gu, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, copy_);
                cudaMemcpyAsync(B.w_dn, B.h_w_dn, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, copy_);
            }
            cudaEventRecord(B.copied, copy_);
            int32_t* const tok_h = h_tok_[buf] + pos;
            int32_t* const bnd_h = h_bnd_[buf] + bnd_off;
            int32_t tok_n = 0;
            bnd_h[0] = 0;
            for (int q = 0; q < nb; ++q) {
                for (int32_t p : by[(size_t) used[b0 + (size_t) q]]) {
                    map_h[(size_t) p] = (int32_t) (pos + tok_n);
                    tok_h[tok_n++] = p / K;
                }
                bnd_h[q + 1] = tok_n;
            }
            cudaMemcpyAsync(B.tok, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
            int32_t* const bnd_d = bnd_all_ + bnd_off;
            cudaMemcpyAsync(bnd_d, bnd_h, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, st);
            bnd_off += (size_t) (nb + 1);
            cudaStreamWaitEvent(st, B.copied, 0);
            mmq::gather_q8(xq_tok_, T, B.tok, xq1_, rows, g_.n_embd, st);
            mmq::Product p;
            p.w = zero_copy ? nullptr : B.blobs;
            p.w_ptrs = zero_copy ? B.w_gu : nullptr;
            p.type = el.gu_type;
            p.w_rows = 2 * (int64_t) g_.n_ff_exp;
            p.w_cols = g_.n_embd;
            p.expert_bytes = staged_stride(el);
            p.n = nb;
            p.xq = xq1_;
            p.bounds = bnd_d;
            p.ids = ident_;
            p.total_rows = rows;
            p.max_rows = max_rows;
            p.dst = gu_;
            p.ld_dst = p.w_rows;
            ctx_.run(p, st);
            const mmq::ClampedTails tails = clamped_tails_of(el, zero_copy ? B.w_gu : nullptr, B.blobs, bnd_d, nb);
            mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
            mmq::Product d;
            d.w = zero_copy ? nullptr : (B.blobs + L.down_off);
            d.w_ptrs = zero_copy ? B.w_dn : nullptr;
            d.type = el.d_type;
            d.w_rows = g_.n_embd;
            d.w_cols = g_.n_ff_exp;
            d.expert_bytes = staged_stride(el);
            d.n = nb;
            d.xq = xq2_;
            d.bounds = bnd_d;
            d.ids = ident_ + pos;
            d.total_rows = rows;
            d.max_rows = max_rows;
            d.dst = rows_;
            d.ld_dst = g_.n_embd;
            ctx_.run(d, st);
            cudaEventRecord(B.done, st);
            b0 += (size_t) nb;
            pos += rows;
        }
        if (!wait_wave()) return false;   // the last wave's admissions are published before the next layer locates them
        if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1)   // the pinned staging is shared: the card's DMA out
            cudaStreamSynchronize(copy_);                         // of it must end before the other card stages into it
        if (!finish_share(share, stream, err)) return false;
        cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
        cudaEventRecord(h_done_[buf], st);
        weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st);
        return true;
    }

    bool shared(int il, int T, const float* x, float* out, void* stream, std::string& err) override {
        core::OnDevice here(device_);
        auto Tn = [&](const char* s) { return m_.tensor(il, s); };
        const DevTensor *gt = Tn("ffn_gate_shexp.weight"), *up = Tn("ffn_up_shexp.weight"), *dn = Tn("ffn_down_shexp.weight");
        if (!gt || !up || !dn) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks shared expert tensors";
            return false;
        }
        const int n = g_.n_embd, nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
        namespace mmq = basalt::prefill::mmq;
        if (!mmq::fits(gt->type, nf) || !mmq::fits(up->type, nf) || !mmq::fits(dn->type, n)) {
            err = "deepseek41: the prompt MMQ path does not cover a shared expert format of this pack";
            return false;
        }
        float* sg = gu_;
        float* su = gu_ + (size_t) kSharedRows * nf;
        // the three dense products over sub-chunks of kSharedRows tokens
        for (int t0 = 0; t0 < T; t0 += kSharedRows) {
            const int nc = std::min(kSharedRows, T - t0);
            const int32_t b[2] = {0, nc};
            put_words(b, sbnd_, 2, stream);
            mmq::quantize(x + (size_t) t0 * n, nullptr, xq1_, gt->type, n, n, nc, stream);
            dense(gt, nf, n, xq1_, nc, sg, stream);
            if (up->type != gt->type) mmq::quantize(x + (size_t) t0 * n, nullptr, xq1_, up->type, n, n, nc, stream);
            dense(up, nf, n, xq1_, nc, su, stream);
            mmq::swiglu_clamped_quantize(sg, su, xq2_, dn->type, nc, nf, g_.clamp_shexp[(size_t) il], stream);
            dense(dn, n, nf, xq2_, nc, out + (size_t) t0 * n, stream);
        }
        return true;
    }

    void set_split_share(prefill::PeerShare* share, const prefill::ShareRates& rates) override {
        split_share_ = share;
        split_rates_ = rates;
    }

    bool dense_rows(const void* w, int type, int rows, int cols, const float* x, int T, float* out, void* stream) override {
        core::OnDevice here(device_);
        namespace mmq = basalt::prefill::mmq;
        if (!mmq::fits(type, rows) || mmq::q8_bytes(kSharedRows, cols) > mmq::q8_bytes(max_rows_, g_.n_embd)) return false;
        for (int t0 = 0; t0 < T; t0 += kSharedRows) {
            const int nc = std::min(kSharedRows, T - t0);
            const int32_t b[2] = {0, nc};
            put_words(b, sbnd_, 2, stream);
            mmq::quantize(x + (size_t) t0 * cols, nullptr, xq1_, type, cols, cols, nc, stream);
            basalt::prefill::mmq::Product p;
            p.w = w;
            p.type = type;
            p.w_rows = rows;
            p.w_cols = cols;
            p.expert_bytes = mmq::matrix_bytes(type, rows, cols);
            p.n = 1;
            p.xq = xq1_;
            p.bounds = sbnd_;
            p.ids = ident_;
            p.total_rows = nc;
            p.max_rows = nc;
            p.dst = out + (size_t) t0 * rows;
            p.ld_dst = rows;
            ctx_.run(p, stream);
        }
        return true;
    }

private:
    struct Share {
        std::vector<kernels::cpu::ExpertJobMulti> jobs;
        std::vector<int32_t> act_tokens, pair;   // tokens whose activations the CPU needs; each CPU row's (token, slot) pair
        int cpu_rows = 0;
        int64_t cpu_at = 0;                      // the CPU rows' first row in the layer's rows
        bool peer = false;                       // the second card took a share
        int layer = -1;                          // whose (the tier's layer): the share of that card joins it
        prefill::PeerShare* peer_share = nullptr;
        void* peer_stream = nullptr;
        PoolDriver* driver = nullptr;            // runs the jobs
        double pool_ms = 0;                      // their wall time, once joined
        double blob = 0, link_ms = 0;            // the layer's blob; the main link's time for what it stages beside the pool
        int staged = 0;                          // ... and those experts
        void join() {
            if (driver) pool_ms = driver->join();
            driver = nullptr;
        }
        ~Share() {
            join();
            if (peer && peer_share) {
                std::string ignored;
                (void) peer_share->join(peer_stream, ignored);
                peer = false;
            }
        }
    };

    prefill::PeerShare* active_share(int tl) const {
        if (tier_)
            if (prefill::PeerShare* s = tier_->share_for(tl)) return s;
        return split_share_;
    }

    bool has_share() const { return (tier_ && tier_->peer_share()) || split_share_ != nullptr; }

    // A layer's formats and its clamped SwiGLU, for the second card.
    prefill::PeerShare::Layer share_layer(int il) const {
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
        prefill::PeerShare::Layer sl;
        sl.gu_type = el.gu_type;
        sl.d_type = el.d_type;
        sl.blob_bytes = el.blob_bytes;
        sl.stride = staged_stride(el);
        sl.gu_stride = sl.stride;
        sl.down_off = L.down_off;
        sl.d_stride = sl.stride;
        const int n_ff = g_.n_ff_exp;
        const float limit = g_.clamp_exp[(size_t) il];
        sl.act = [n_ff, limit, el](const float* gu, float* h, const prefill::PeerShare::Launch& l, void* stream) {
            const ExpertTails tails = tails_of(el, l.stage + staged_stride(el) * (size_t) l.q0, l.bounds, l.n);
            swiglu_split_clamped(gu, h, l.rows, n_ff, limit, stream, &tails);
        };
        return sl;
    }

    // Starts the second card on `peer` experts of layer `il` (its homes and the RAM ones it takes), rows by `by`; its rows
    // fill the layer's rows from `at` on. Returns that block's end in `end`.
    bool start_peer(int il, int T, const float* x, const std::vector<std::vector<int32_t>>& by, const std::vector<int>& peer,
                    int64_t at, int64_t& end, int32_t* map_h, void* stream, std::string& err) {
        const int K = g_.n_used;
        const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
        prefill::PeerShare* sh = active_share(tl);
        if (!sh) {
            err = "deepseek41: missing peer share";
            return false;
        }
        std::vector<std::vector<int32_t>> tok(peer.size());
        std::vector<prefill::PeerShare::Expert> ex;
        end = at;
        for (size_t i = 0; i < peer.size(); ++i) {
            const int e = peer[i];
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            for (int32_t p : by[(size_t) e]) {
                tok[i].push_back(p / K);
                map_h[(size_t) p] = (int32_t) end++;
            }
            prefill::PeerShare::Expert x1;
            x1.blob = src.peer ? src.peer : src.pinned;
            x1.on_peer = src.peer != nullptr;
            x1.tok = tok[i].data();
            x1.n = (int) tok[i].size();
            ex.push_back(x1);
        }
        return sh->run(share_layer(il), x, T, ex, rows_ + (size_t) at * (size_t) g_.n_embd, stream, err);
    }

    // The second card's experts of layer `il` in a long chunk start their staging before its routing.
    void prepare_peer(int il) {
        const int tl = il - tier_lo_;   // the tier's and this card's own layer index
        prefill::PeerShare* sh = active_share(tl);
        if (!sh) return;
        std::vector<prefill::PeerShare::Expert> ex;
        for (int e = 0; e < g_.n_expert; ++e) {
            if (!on_peer_[(size_t) tl][(size_t) e]) continue;
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            prefill::PeerShare::Expert x1;
            x1.blob = src.peer ? src.peer : src.pinned;
            x1.on_peer = src.peer != nullptr;
            ex.push_back(x1);
        }
        if (!ex.empty()) sh->prepare(share_layer(il), ex);
    }

    // Of the RAM experts `ram` (highest ids first, `rows` each), how many the second card takes beside its own experts. In a
    // long chunk (`tokens` > 0) the main card's link reads ahead while the layer's attention runs. `layer` is the tier's.
    int peer_count(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
                   int tokens = 0) const {
        if (tier_ && tier_->share_for(layer))
            return tier_->peer_take(layer, ram_rows, main_rows, main_bytes, peer_rows, tokens, prefillp::kPreRouteCycles);
        if (!split_share_) return 0;
        const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + layer)];
        const double lead = split_rates_.sm_hz0 > 0 ? (double) tokens * prefillp::kPreRouteCycles / split_rates_.sm_hz0 : 0.0;
        const double in_row =
            (double) (basalt::prefill::mmq::q8_bytes(2, g_.n_embd) - basalt::prefill::mmq::q8_bytes(1, g_.n_embd));
        const double out_row = 4.0 * (double) g_.n_embd;
        return prefill::peer_take(split_rates_, ram_rows, main_rows, main_bytes, peer_rows, (double) el.blob_bytes, in_row,
                                  out_row, lead);
    }

    // The layer's prices as the forecast reads them (DsModel::prompt_dims), for the split of its routed RAM experts.
    prefillp::Layer layer_prices(int il) const {
        const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
        prefillp::Layer l;
        l.blob = (double) m_.pack().experts[(size_t) il].blob_bytes;
        l.gpu = tier_->share_for(tl) || !split_share_ ? tier_->share_rates(tl) : split_rates_;
        l.memory = memory_;
        const auto& io = host_.reads.stats();
        l.disk = io.read_us > 0 ? (io.direct_bytes + io.cached_bytes) * 1e6 / io.read_us : tier_->file_bytes_per_second();
        const core::plan::PoolPrice price = tier_->cpu_price();
        l.cpu = tier_->cpu_bytes_per_second(tl, 1);
        l.cpu_pass_rows = price.measured() ? price.rows_per_pass() : 1;
        l.cpu_lost = price.displaced();
        return l;
    }

    // Takes out of `used` what the second card and the CPU pool compute, and starts them; the main card's bus carries
    // the rest. The second card keeps its own experts; the pinned ones are shared out by what each producer takes for
    // them (prefillp::RamShare): the experts with the most rows to the cards, the pool the others, as many as finish
    // with the links. An expert of more rows than a pool job holds is several jobs over its blob.
    bool plan_share(int il, int T, const float* x, const std::vector<std::vector<int32_t>>& by, std::vector<int>& used, Share& s,
                    int32_t* map_h, void* stream, std::string& err) {
        const int K = g_.n_used;
        const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
        const bool has_peer = active_share(tl) != nullptr;
        std::vector<int> ram, peer;
        std::vector<int64_t> ram_rows;
        prefillp::Fixed fx;
        for (int e : used) {
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            const int64_t c = (int64_t) by[(size_t) e].size();
            if (src.peer && has_peer) {
                peer.push_back(e);
                fx.peer_rows += (double) c;
            } else if (src.pinned) {
                ram.push_back(e);
                ram_rows.push_back(c);
            } else {
                fx.main_rows += (double) c;
                fx.main_blobs += 1;
                if (!src.dev) fx.file_blobs += 1;
            }
        }
        if (ram.empty() && peer.empty()) return true;
        const size_t n = (size_t) g_.n_embd;
        const bool pool = T <= host_.share_rows && tier_->pool() != nullptr;
        fx.cpu_rows = pool ? host_.out_rows : 0;
        fx.peer = has_peer;
        const prefillp::Layer prices = layer_prices(il);
        const double in_row =
            (double) (basalt::prefill::mmq::q8_bytes(2, g_.n_embd) - basalt::prefill::mmq::q8_bytes(1, g_.n_embd));
        const auto& plan = share_.split(prices, in_row, 4.0 * (double) g_.n_embd, kernels::cpu::MAXT, ram_rows, fx);
        std::vector<uint8_t> stays((size_t) g_.n_expert, 0);
        int rows = 0;
        std::vector<int32_t> tok_row(pool ? (size_t) T : 0, -1);
        // (without a priced path for them, an unmeasured link and no pool, they stay on the main card's bus)
        for (size_t i = 0; plan.feasible() && i < ram.size(); ++i) {
            using Owner = core::plan::MultiBusEqualizer::Owner;
            const int e = ram[i];
            const Owner owner = plan.assignment[i].owner;
            if (owner == Owner::PeerFetch) peer.push_back(e);
            if (owner != Owner::CpuPool) continue;
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            const std::vector<int32_t>& pairs = by[(size_t) e];
            for (size_t j = 0; j < pairs.size(); ++j) {
                if (j % kernels::cpu::MAXT == 0) {   // a job holds MAXT rows: the expert's next rows start another
                    s.jobs.emplace_back();
                    s.jobs.back().blob = src.pinned;
                }
                kernels::cpu::ExpertJobMulti& job = s.jobs.back();
                const int32_t p = pairs[j], t = p / K;
                if (tok_row[(size_t) t] < 0) {
                    tok_row[(size_t) t] = (int32_t) s.act_tokens.size();
                    s.act_tokens.push_back(t);
                }
                job.nact[job.nt] = host_.act + (size_t) tok_row[(size_t) t] * kernels::cpu::kNativeActBytes;
                job.out[job.nt] = host_.hrows + (size_t) rows * n;
                ++job.nt;
                s.pair.push_back(p);
                ++rows;
            }
            stays[(size_t) e] = 1;
            s.cpu_rows += (int) pairs.size();
        }
        for (int e : peer) stays[(size_t) e] = 1;
        if (rows == 0 && peer.empty()) return true;
        used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return stays[(size_t) e] != 0; }), used.end());
        int64_t at = 0;
        for (int e : used) at += (int64_t) by[(size_t) e].size();
        if (!peer.empty()) {
            if (!start_peer(il, T, x, by, peer, at, at, map_h, stream, err)) return false;
            s.peer = true;
            s.layer = tl;
            s.peer_share = active_share(tl);
            s.peer_stream = stream;
        }
        s.cpu_at = at;
        for (size_t i = 0; i < s.pair.size(); ++i) map_h[(size_t) s.pair[i]] = (int32_t) (at + (int64_t) i);
        if (rows == 0) return true;
        if (cudaMemcpyAsync(host_.hx, x, (size_t) T * n * 4, cudaMemcpyDeviceToHost, ids_st_) != cudaSuccess ||
            cudaStreamSynchronize(ids_st_) != cudaSuccess) {
            err = "deepseek41: reading a short read's activations failed";
            return false;
        }
        const auto& f = tier_->fmt(tl);
        for (size_t i = 0; i < s.act_tokens.size(); ++i)
            kernels::cpu::native_quant_act(f, host_.hx + (size_t) s.act_tokens[i] * g_.n_embd, host_.act + i * kernels::cpu::kNativeActBytes);
        // what the pool runs beside: the main link's copies of the experts left to it (the card's own need none)
        s.blob = prices.blob;
        for (int e : used) s.staged += tier_->locate(tl, e).dev == nullptr;
        s.link_ms = prices.gpu.link0 > 0 ? (double) s.staged * prices.blob * 1e3 / prices.gpu.link0 : 0.0;
        driver_.start(tier_->pool(), f, s.jobs.data(), (int) s.jobs.size());
        s.driver = &driver_;
        return true;
    }

    // The rows of the CPU and the second card join the others'.
    bool finish_share(Share& s, void* stream, std::string& err) {
        s.join();
        if (!s.jobs.empty()) {   // the pool's wave, for its price: its jobs by their rows, and the copies beside it
            int by_rows[kernels::cpu::MAXT + 1] = {};
            for (const kernels::cpu::ExpertJobMulti& j : s.jobs) ++by_rows[j.nt];
            tier_->note_cpu_wave(s.pool_ms, s.blob, by_rows, s.link_ms, s.staged);
        }
        if (s.peer) {
            s.peer = false;
            if (!active_share(s.layer)->join(stream, err)) return false;
        }
        if (s.pair.empty()) return true;
        const size_t rows = s.pair.size(), n = (size_t) g_.n_embd;
        cudaMemcpyAsync(rows_ + (size_t) s.cpu_at * n, host_.hrows, rows * n * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);
        return true;
    }

    // Which experts of each layer the second card computes in a long chunk: its own, and the RAM ones it reads over its
    // own link where that prices lower, at the layer's tokens with every expert taking an even share of the rows (the
    // groups are staged before the routing is known). The card's layers, in its order: l is the tier's index too.
    void plan_peer() {
        const int nl = run_layers_, K = g_.n_used, NE = g_.n_expert;
        on_peer_.assign((size_t) nl, std::vector<uint8_t>((size_t) NE, 0));
        if (!has_share()) return;
        for (int l = 0; l < run_layers_; ++l) {
            const int64_t each = (int64_t) layer_tokens_[(size_t) l] * K / NE;
            std::vector<int> ram;
            int64_t main_rows = 0, peer_rows = 0;
            double main_bytes = 0;
            for (int e = NE - 1; e >= 0; --e) {
                const core::ExpertTier::Source src = tier_->locate(l, e);
                if (src.peer) {
                    on_peer_[(size_t) l][(size_t) e] = 1;
                    peer_rows += each;
                } else if (src.pinned) {
                    ram.push_back(e);
                } else {
                    main_rows += each;
                    if (!src.dev) main_bytes += (double) m_.pack().experts[(size_t) (tier_lo_ + l)].blob_bytes;
                }
            }
            const int take = peer_count(l, std::vector<int64_t>(ram.size(), each), main_rows, main_bytes, peer_rows,
                                        layer_tokens_[(size_t) l]);
            for (int i = 0; i < take; ++i) on_peer_[(size_t) l][(size_t) ram[(size_t) i]] = 1;
        }
    }

    core::FileReads::Blob file_blob(const ExpertLayer& el, int e, int64_t seq) const {
        const uint64_t off = m_.pack().experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes;
        return host_.blob(seq, off, el.blob_bytes);
    }

    bool use_stream(int tokens) {
        const auto d = m_.prompt_dims();
        const int n = run_layers_ > 0 ? std::min<int>(run_layers_, std::max(0, (int) d.layers.size() - tier_lo_))
                                      : std::max(0, (int) d.layers.size() - tier_lo_);
        const int* per_layer = (!layer_tokens_.empty() && (int) layer_tokens_.size() >= n) ? layer_tokens_.data() : nullptr;
        const auto cost = prefillp::prompt_cost(d, per_layer, tier_lo_, n, tokens);
        if (!cost.stream()) return false;
        if (ahead_ready_) return true;
        uint64_t free = 0, total = 0;
        std::string why;
        return core::device_memory(device_, free, total, why) && free >= tier_->free_floor() + prefillp::ahead_bytes(d);
    }

    // One sequence across layer boundaries. Only the FileReads worker touches the file.
    bool start_ahead() {
        if (!ahead_buffers()) return false;
        plan_peer();
        pf_idx_.assign((size_t) run_layers_, std::vector<int32_t>((size_t) g_.n_expert, -1));
        pf_blobs_.clear();
        for (int l = 0; l < run_layers_; ++l) {
            const auto& el = m_.pack().experts[tier_lo_ + l];
            for (int e = 0; e < g_.n_expert; ++e) {
                const auto src = tier_->locate(l, e);
                if (src.dev || src.pinned || src.peer) continue;
                if (host_.ring_pieces < kStageExperts) return false;
                pf_idx_[l][e] = (int32_t) pf_blobs_.size();
                pf_blobs_.push_back(file_blob(el, e, (int64_t) pf_blobs_.size()));
            }
        }
        cudaStreamSynchronize(copy_);
        for (const auto& o : pf_out_) pf_events_.push_back(o.first);
        pf_out_.clear();
        pf_ready_ = pf_released_ = pf_started_ = 0;
        issued_ = consumed_ = 0;
        read_ahead();
        prepare_peer(tier_lo_);
        return true;
    }

    // Hands the reader the slots whose copies are done: those already done, or with `wait_oldest` the oldest one too.
    void release_done(bool wait_oldest) {
        int64_t upto = -1;
        while (!pf_out_.empty()) {
            const auto [ev, end] = pf_out_.front();
            if (wait_oldest) {
                cudaEventSynchronize(ev);
                wait_oldest = false;
            } else if (cudaEventQuery(ev) != cudaSuccess) {
                break;
            }
            upto = end;
            pf_events_.push_back(ev);
            pf_out_.pop_front();
        }
        if (upto < 0) return;
        pf_released_ = upto;
    }

    // Feed the next staging group's worth of file transfers while the caller issues H2D and MMQ.
    void read_ahead() {
        if (host_.reads.busy()) return;
        const int64_t end = std::min({(int64_t) pf_blobs_.size(), pf_released_ + host_.ring_pieces,
                                      pf_started_ + kStageExperts});
        if (end <= pf_started_) return;
        host_.reads.start({pf_blobs_.begin() + pf_started_, pf_blobs_.begin() + end});
        pf_started_ = end;
    }

    bool wait_ready(int64_t seq, std::string& err) {
        release_done(false);
        while (pf_ready_ <= seq) {
            if (!host_.reads.busy()) {
                release_done(true);
                read_ahead();
            }
            if (!host_.reads.wait(err)) return false;
            pf_ready_ = pf_started_;
            read_ahead();
        }
        return true;
    }

    bool ahead_buffers() {
        if (ahead_ready_) return true;
        const size_t E = (size_t) cap_ * g_.n_used;
        if (!tok_all_ && !dev(tok_all_, E * 4)) return false;
        for (Stage& b : dstage_) {
            if ((!b.blobs && !dev(b.blobs, host_.device_stride * kStageExperts)) ||
                (!b.w_gu && !dev(b.w_gu, kStageExperts * sizeof(void*))) ||
                (!b.w_dn && !dev(b.w_dn, kStageExperts * sizeof(void*))) ||
                (!b.h_w_gu && !pin(b.h_w_gu, kStageExperts * sizeof(void*))) ||
                (!b.h_w_dn && !pin(b.h_w_dn, kStageExperts * sizeof(void*))) ||
                (!b.copied && cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) != cudaSuccess) ||
                (!b.done && cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) != cudaSuccess))
                return false;
        }
        ahead_ready_ = true;
        return true;
    }

    // Starts the copies of the next group of experts (in layer order) into its slot; they depend on no routing. VRAM
    // experts execute in place via w_gu/w_dn pointer tables with no D2D copy; the second card's experts stay where they are.
    bool issue_next(std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
        const int l = (int) (issued_ / G), g = (int) (issued_ % G);   // the card's layer, in its order
        Stage& D = dstage_[issued_ % prefillp::kAheadSlots];
        const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + l)];
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
        const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                               mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
        int64_t last = -1;   // the group's last ring piece
        for (int q = 0; q < kStageExperts && g * kStageExperts + q < g_.n_expert; ++q)
            if (const int32_t i = pf_idx_[l][g * kStageExperts + q]; i >= 0) last = i;
        if (last >= 0 && !wait_ready(last, err)) return false;
        cudaEventSynchronize(D.copied);
        cudaStreamWaitEvent(copy_, D.done, 0);
        int nq = 0;
        for (int q = 0; q < kStageExperts; ++q) {
            const int e = g * kStageExperts + q;
            if (e >= g_.n_expert) break;
            nq = q + 1;
            if (on_peer_[(size_t) l][(size_t) e]) {
                D.h_w_gu[q] = nullptr;
                D.h_w_dn[q] = nullptr;
                continue;
            }
            uint8_t* dst = D.blobs + staged_stride(el) * (size_t) q;
            const core::ExpertTier::Source src = tier_->locate(l, e);
            if (src.dev && zero_copy) {
                D.h_w_gu[q] = src.dev;
                D.h_w_dn[q] = (const uint8_t*) src.dev + L.down_off;
            } else if (src.dev) {
                cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
                D.h_w_gu[q] = dst;
                D.h_w_dn[q] = dst + L.down_off;
            } else if (src.pinned) {
                cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
                D.h_w_gu[q] = dst;
                D.h_w_dn[q] = dst + L.down_off;
            } else {
                const int32_t seq = pf_idx_[l][e];
                cudaMemcpyAsync(dst, pf_blobs_[seq].dst, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
                D.h_w_gu[q] = dst;
                D.h_w_dn[q] = dst + L.down_off;
            }
        }
        if (zero_copy && nq > 0) {
            cudaMemcpyAsync(D.w_gu, D.h_w_gu, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_);
            cudaMemcpyAsync(D.w_dn, D.h_w_dn, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_);
        }
        cudaEventRecord(D.copied, copy_);
        if (last >= 0) {
            cudaEvent_t ev = nullptr;
            if (!pf_events_.empty()) {
                ev = pf_events_.back();
                pf_events_.pop_back();
            } else if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                err = "deepseek41: cannot create a ring event";
                return false;
            }
            cudaEventRecord(ev, copy_);
            pf_out_.emplace_back(ev, last + 1);
        }
        ++issued_;
        return true;
    }

    // The routed experts of one layer for a long chunk: every group of experts is staged ahead of its products, across
    // layer boundaries, so the bus copies overlap the attention and the products of the layers before. The second card
    // computes its share beside them.
    bool routed_ahead(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, cudaStream_t st,
                      std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        const int K = g_.n_used, NE = g_.n_expert;
        const int G = (NE + kStageExperts - 1) / kStageExperts;
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
        if (L.bytes != el.blob_bytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
            return false;
        }
        if (ids_staged_layer_ == il && ids_staged_tokens_ == T) {
            cudaEventSynchronize(ids_ev_out_);
            ids_staged_layer_ = -1;
        } else {
            cudaStreamSynchronize(st);
            basalt::core::device_copy(h_ids_, ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost);
        }
        const int buf = il & 1;
        cudaEventSynchronize(h_done_[buf]);
        int32_t* const map_h = h_map_[buf];
        int32_t* const tok_h = h_tok_[buf];
        std::vector<std::vector<int32_t>> by((size_t) NE);   // pair = t * K + slot
        for (int e = 0; e < T * K; ++e) {
            if (h_ids_[e] < 0 || h_ids_[e] >= NE) {
                err = "deepseek41: router returned a bad expert id";
                return false;
            }
            by[(size_t) h_ids_[e]].push_back(e);
        }
        if (!(il == tier_lo_ && layer0_noted_)) tier_->note_prompt_routes(il - tier_lo_, h_ids_, T, K);
        layer0_noted_ = false;
        std::vector<int> used_ahead;
        for (int e = 0; e < NE; ++e)
            if (!by[(size_t) e].empty()) used_ahead.push_back(e);
        tier_->stamp_prompt_chunk(il - tier_lo_, used_ahead.data(), (int) used_ahead.size());
        // the main card's rows first, expert by expert (the second card's experts take none here); the second card's block
        // after them
        const std::vector<uint8_t>& away = on_peer_[(size_t) (il - tier_lo_)];
        auto here = [&](int e) { return away[(size_t) e] ? (int64_t) 0 : (int64_t) by[(size_t) e].size(); };
        int32_t tok_n = 0;
        std::vector<int64_t> start((size_t) NE + 1, 0);
        std::vector<int> peer;
        for (int e = 0; e < NE; ++e) {
            if (away[(size_t) e]) {
                peer.push_back(e);   // with or without rows: its staging may have started already
            } else {
                for (int32_t p : by[(size_t) e]) {
                    map_h[(size_t) p] = tok_n;
                    tok_h[tok_n++] = p / K;
                }
            }
            start[(size_t) e + 1] = (int64_t) tok_n;
        }
        if (tok_n > 0) cudaMemcpyAsync(tok_all_, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
        int64_t end = 0;
        if (!peer.empty() && !start_peer(il, T, x, by, peer, (int64_t) tok_n, end, map_h, st, err)) return false;
        if (il + 1 - tier_lo_ < run_layers_) prepare_peer(il + 1);

        const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                               mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
        if (tok_n > 0) mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);

        size_t bnd_off = 0;
        for (int g = 0; g < G; ++g) {
            while (issued_ <= consumed_)
                if (!issue_next(err)) return false;
            Stage& D = dstage_[consumed_ % prefillp::kAheadSlots];
            const int e0 = g * kStageExperts, e1 = std::min(NE, e0 + kStageExperts);
            cudaStreamWaitEvent(st, D.copied, 0);
            // sub-ranges of experts of at most max_rows_ rows (one range unless the routing is very skewed); an expert
            // without rows here inside a range takes no tile
            for (int q0 = e0; q0 < e1;) {
                if (here(q0) == 0) {
                    ++q0;
                    continue;
                }
                int q1 = q0, last = q0;
                int64_t rows = 0, max_rows = 0;
                while (q1 < e1 && (q1 == q0 || rows + here(q1) <= max_rows_)) {
                    rows += here(q1);
                    max_rows = std::max<int64_t>(max_rows, here(q1));
                    if (here(q1) > 0) last = q1;
                    ++q1;
                }
                q1 = last + 1;
                {
                    int32_t* const bnd_h = h_bnd_[buf] + bnd_off;
                    int32_t* const bnd_d = bnd_all_ + bnd_off;
                    for (int q = q0; q <= q1; ++q) bnd_h[q - q0] = (int32_t) (start[(size_t) q] - start[(size_t) q0]);
                    cudaMemcpyAsync(bnd_d, bnd_h, (size_t) (q1 - q0 + 1) * 4, cudaMemcpyHostToDevice, st);
                    bnd_off += (size_t) (q1 - q0 + 1);
                    const int32_t* tk = tok_all_ + start[(size_t) q0];
                    const int32_t* pr = ident_ + start[(size_t) q0];
                    uint8_t* blobs = D.blobs + staged_stride(el) * (size_t) (q0 - e0);
                    const void* const* w_gu = zero_copy ? (D.w_gu + (q0 - e0)) : nullptr;
                    const void* const* w_dn = zero_copy ? (D.w_dn + (q0 - e0)) : nullptr;
                    mmq::gather_q8(xq_tok_, T, tk, xq1_, rows, g_.n_embd, st);
                    mmq::Product p;
                    p.w = zero_copy ? nullptr : blobs;
                    p.w_ptrs = w_gu;
                    p.type = el.gu_type;
                    p.w_rows = 2 * (int64_t) g_.n_ff_exp;
                    p.w_cols = g_.n_embd;
                    p.expert_bytes = staged_stride(el);
                    p.n = q1 - q0;
                    p.xq = xq1_;
                    p.bounds = bnd_d;
                    p.ids = ident_;
                    p.total_rows = rows;
                    p.max_rows = max_rows;
                    p.dst = gu_;
                    p.ld_dst = p.w_rows;
                    ctx_.run(p, st);
                    const mmq::ClampedTails tails = clamped_tails_of(el, w_gu, blobs, bnd_d, q1 - q0);
                    mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
                    mmq::Product d;
                    d.w = zero_copy ? nullptr : (blobs + L.down_off);
                    d.w_ptrs = w_dn;
                    d.type = el.d_type;
                    d.w_rows = g_.n_embd;
                    d.w_cols = g_.n_ff_exp;
                    d.expert_bytes = staged_stride(el);
                    d.n = q1 - q0;
                    d.xq = xq2_;
                    d.bounds = bnd_d;
                    d.ids = pr;
                    d.total_rows = rows;
                    d.max_rows = max_rows;
                    d.dst = rows_;
                    d.ld_dst = g_.n_embd;
                    ctx_.run(d, st);
                }
                q0 = q1;
            }
            cudaEventRecord(D.done, st);
            ++consumed_;
            while (issued_ < std::min<int64_t>(consumed_ + prefillp::kAheadSlots, (int64_t) run_layers_ * G))
                if (!issue_next(err)) return false;
        }
        if (!peer.empty() && !active_share(il - tier_lo_)->join(st, err)) return false;
        cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
        cudaEventRecord(h_done_[buf], st);
        weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st);
        if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1) {   // the pinned ring is shared: this card leaves no
            stop_prefetch();                                       // read of it queued for the other card's turn
            cudaStreamSynchronize(copy_);
        }
        return true;
    }

    void stop_prefetch() {
        std::string ignored;
        host_.reads.wait(ignored);
        prime_error_.clear();
        if (ahead_ && copy_) cudaStreamSynchronize(copy_);
    }

    // y[nc][rows] = x . W^T over bounds {0, nc}
    void dense(const DevTensor* w, int rows, int cols, const void* xq, int nc, float* dst, void* stream) {
        basalt::prefill::mmq::Product p;
        p.w = w->ptr;
        p.type = w->type;
        p.w_rows = rows;
        p.w_cols = cols;
        p.expert_bytes = basalt::prefill::mmq::matrix_bytes(w->type, rows, cols);
        p.n = 1;
        p.xq = xq;
        p.bounds = sbnd_;
        p.ids = ident_;
        p.total_rows = nc;
        p.max_rows = nc;
        p.dst = dst;
        p.ld_dst = rows;
        ctx_.run(p, stream);
    }

    template <class P>
    bool dev(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        dev_.push_back(v);
        allocated_bytes_ += bytes;
        p = (P*) v;
        return true;
    }

    template <class P>
    bool pin(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMallocHost(&v, bytes) != cudaSuccess) return false;
        pinned_.push_back(v);
        p = (P*) v;
        return true;
    }

    const DsModel& m_;
    PromptHost& host_;
    const Geometry& g_;
    LayerOps& ops_;
    core::ExpertTier* tier_ = nullptr;
    prefill::PeerShare* split_share_ = nullptr;
    prefill::ShareRates split_rates_{};
    prefillp::RamShare share_;           // a layer's RAM experts over the links and the pool
    PoolDriver driver_;                  // the thread that runs the pool's share
    double memory_ = 0;                  // the card's memory bytes per second
    struct Stage {
        uint8_t* blobs = nullptr;
        int32_t* tok = nullptr;
        const void **w_gu = nullptr, **w_dn = nullptr;
        const void **h_w_gu = nullptr, **h_w_dn = nullptr;
        cudaEvent_t copied = nullptr, done = nullptr;
    };
    Stage stage_[2];
    cudaStream_t copy_ = nullptr, ids_st_ = nullptr;
    cudaEvent_t ids_ev_in_ = nullptr, ids_ev_out_ = nullptr;
    int ids_staged_layer_ = -1, ids_staged_tokens_ = 0;
    uint64_t launch_ = 0;
    bool ahead_ = false, ahead_primed_ = false, ahead_ready_ = false, layer0_noted_ = false;
    int run_layers_ = 0;
    std::vector<int> layer_tokens_;                 // [layer] the chunk's tokens through it
    std::vector<std::vector<uint8_t>> on_peer_;     // [layer][expert] the second card computes it in a long chunk
    int64_t issued_ = 0, consumed_ = 0;
    Stage dstage_[prefillp::kAheadSlots];
    int32_t *tok_all_ = nullptr, *bnd_all_ = nullptr;
    // read-ahead of the experts that only the file has
    std::string prime_error_;
    int64_t pf_ready_ = 0, pf_released_ = 0, pf_started_ = 0;
    std::vector<core::FileReads::Blob> pf_blobs_;
    std::deque<std::pair<cudaEvent_t, int64_t>> pf_out_;   // copies out of the ring in flight: event, pieces done after it
    std::vector<cudaEvent_t> pf_events_;                  // events free for reuse
    std::vector<std::vector<int32_t>> pf_idx_;
    int cap_;
    const int device_;    // the card this runs on (the main device with one card)
    const int tier_lo_;   // the global layer its tier's layer 0 covers: a tier call's index is il - tier_lo_
    int64_t max_rows_ = 0;               // (token, slot) rows one launch handles
    std::vector<void*> dev_, pinned_;
    uint64_t allocated_bytes_ = 0;
    void *xq1_ = nullptr, *xq2_ = nullptr, *xq_tok_ = nullptr;
    int32_t *ident_ = nullptr, *sbnd_ = nullptr;
    float *gu_ = nullptr, *rows_ = nullptr;
    int32_t* map_ = nullptr;                 // [pair] the row of the layer's rows that holds it
    int32_t *h_ids_ = nullptr, *h_tok_[2] = {nullptr, nullptr}, *h_map_[2] = {nullptr, nullptr}, *h_bnd_[2] = {nullptr, nullptr};
    cudaEvent_t h_done_[2] = {nullptr, nullptr};
    basalt::prefill::mmq::Context ctx_;
};

}  // namespace

std::unique_ptr<PrefillFfn> make_prefill_ffn(const DsModel& model, LayerOps& ops, int max_tokens, std::string& err,
                                             int card) {
    core::OnDevice here(model.card_device(card));   // the launch context binds to the card that runs the products
    auto p = std::make_unique<Impl>(model, ops, max_tokens, card);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
