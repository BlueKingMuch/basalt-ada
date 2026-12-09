// tests/models/qwen4exp/kernels/pk_moe_bench.cpp - the MoE half of one decode layer (hc read 2 with the router, routed experts, shared
// expert, combine) as the engine launches it, against the persistent experts kernel (pk_moe.hpp): bitwise equality
// of the layer output and time per layer, over a pool of layers so no layer's weights are in L2 when it runs.
// Synthetic weights in the model's formats (random bytes are valid codes; only the fp16 block scales are set); all
// routed experts are VRAM-resident.
//
//     build/bin/pk_moe_bench [--a3b] [--gu 18] [--dt 20] [--layers 6] [--tlo 1] [--thi 4] [--reps 40]
//                            [--corr 0.7] [--chains 1] [--noshared] [--moe-only] [--nowait] [--trace]
//
// Per layer, ar: hc/router -> resident_plan -> native_expert_grouped -> native_moe_combine_multi (ar_on() path);
// ref: hc/router -> dec_moe_glue -> dec_moe_combine; pk: hc/router -> pk_moe_experts with side-stream shared flag.
#include "basalt/core/diag.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/pk_moe.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace K = basalt::kernels;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template<typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
int block_values(int t) { return t == 20 || t == 7 || t == 8 ? 32 : t == 42 ? 64 : 256; }

// `rows` rows of `n` values of format t: random bytes with finite fp16 scale(s) in every block
std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = K::iq_row_bytes(t, n), bs = K::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        if (t == 29) {
            const uint8_t nib = (uint8_t) ((sgn(rng) ? 0x8 : 0x0) | (1 + (byte(rng) & 1)));
            w[o + 55] = (uint8_t) ((w[o + 55] & 0x0F) | (nib << 4));
        } else if (t == 10 || t == 11) {
            const size_t at = t == 10 ? 80 : 108;
            for (int j = 0; j < (t == 10 ? 2 : 1); ++j) {
                const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | ((1 + ex(rng) % 4) << 10) | man(rng));
                std::memcpy(&w[o + at + 2 * j], &h, 2);
            }
        } else if (t == 14) {
            const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | ((1 + ex(rng) % 4) << 10) | man(rng));
            std::memcpy(&w[o + 208], &h, 2);
        } else {
            const int e = (t == 12 || t == 13) ? 1 + ex(rng) % 4 : ex(rng);
            const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (e << 10) | man(rng));
            std::memcpy(&w[o], &h, 2);
            if (t == 12 || t == 13 || t == 7) {
                const int em = (t == 7) ? ex(rng) : 1 + ex(rng) % 4;
                const uint16_t m = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (em << 10) | man(rng));
                std::memcpy(&w[o + 2], &m, 2);
            }
        }
    }
    return w;
}

uint8_t* upload(const std::vector<uint8_t>& v) {
    uint8_t* d = dalloc<uint8_t>(v.size());
    ck(cudaMemcpy(d, v.data(), v.size(), cudaMemcpyHostToDevice), "upload");
    return d;
}
uint16_t* upload_bf16(size_t n, float sc, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = bf16(sc * nd(rng));
    uint16_t* d = dalloc<uint16_t>(n);
    ck(cudaMemcpy(d, v.data(), n * 2, cudaMemcpyHostToDevice), "upload");
    return d;
}

constexpr int HC = 4;

struct Layer {
    uint16_t *wd, *wu, *wi, *wr, *gate_inp;
    float* wn;
    uint8_t *sg, *su, *sdn;   // shared expert gate / up / down (Q8_0)
    unsigned long long* ptab;
    int32_t* res;
    uint8_t* arena;
    // per-layer saved router/activation outputs for --moe-only
    int32_t* ids_s;
    float *wts_s, *mixed_s;
    void* xq_s;
};

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

uint32_t canon_zero_bits(float x) {
    if (x == 0.0f) return 0u;
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return u;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool a3b = false;
    bool gu_set = false, dt_set = false, nl_set = false, blobs_set = false;
    int gu = 18, dt = 20, NL = 6, tlo = 1, thi = 4, reps = 40, nblobs = 48, chains = 1;
    float corr = 0.7f;
    bool uniform = false;
    bool with_wait = true;
    bool with_shared = true;
    bool moe_only = false;
    int only = -1;
    bool trace = false;
    bool hot = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto num = [&](int& v) { if (i + 1 < argc) v = std::atoi(argv[++i]); };
        if (a == "--a3b") a3b = true;
        else if (a == "--gu") { num(gu); gu_set = true; }
        else if (a == "--dt") { num(dt); dt_set = true; }
        else if (a == "--layers") { num(NL); nl_set = true; }
        else if (a == "--tlo") num(tlo);
        else if (a == "--thi") num(thi);
        else if (a == "--reps") num(reps);
        else if (a == "--blobs") { num(nblobs); blobs_set = true; }
        else if (a == "--chains") num(chains);
        else if (a == "--corr" && i + 1 < argc) corr = (float) std::atof(argv[++i]);
        else if (a == "--uniform") uniform = true;
        else if (a == "--nowait") with_wait = false;
        else if (a == "--noshared") with_shared = false;
        else if (a == "--moe-only") moe_only = true;
        else if (a == "--only") num(only);
        else if (a == "--trace") trace = true;
        else if (a == "--hot") hot = true;   // experts alias a few blobs: weights stay in L2 (compute-only timing)
        else if (a == "--exp" && i + 1 < argc) {
            const std::string kv = argv[++i];
            const size_t eq = kv.find('=');
            basalt::core::diagnostics().exp[kv.substr(0, eq)] = std::atof(kv.c_str() + eq + 1);
        }
    }
    if (a3b) {
        if (!gu_set) gu = 23;
        if (!dt_set) dt = 12;
        if (!nl_set) NL = 10;
        if (!blobs_set) nblobs = 96;
        if (!with_wait) {} else with_wait = false;   // A3B 100% VRAM-resident runs without dm_wait
    }
    const int N = a3b ? 2048 : 2560;
    const int D = N * HC;
    const int LR = a3b ? 256 : 320;
    const int NE = a3b ? 256 : 512;
    const int KT = a3b ? 8 : 10;
    const int FF = a3b ? 512 : 640;
    const int TM = std::max(8, thi);
    chains = std::max(1, chains);

    if (!K::hc_fused_supported()) { std::printf("pk_moe_bench: no fused hc read on this device\n"); return 1; }
    const K::NativeExpertLayout L = K::native_expert_layout(gu, dt, N, FF);
    if (!K::native_expert_supported(gu, dt, N, FF)) {
        std::printf("pk_moe_bench: formats %d/%d at %dx%d not supported\n", gu, dt, N, FF);
        return 1;
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);

    // ---- weights: NL layers, each with its own hc matrices, router, shared expert and NE resident experts
    const size_t slot = (L.bytes + 255) & ~(size_t) 255;
    std::vector<uint8_t*> blobs;
    for (int b = 0; b < nblobs; ++b) {
        auto blob = random_rows(gu, 2 * FF, N, rng);
        const auto down = random_rows(dt, N, FF, rng);
        blob.insert(blob.end(), down.begin(), down.end());
        if (blob.size() != L.bytes) { std::fprintf(stderr, "blob %zu != %zu\n", blob.size(), L.bytes); return 2; }
        blobs.push_back(upload(blob));
    }
    std::vector<int32_t> hres(NE);
    for (int e = 0; e < NE; ++e) hres[e] = e;
    std::vector<Layer> lay(NL);
    for (int l = 0; l < NL; ++l) {
        Layer& y = lay[l];
        y.wd = upload_bf16((size_t) LR * D, 0.02f, rng);
        y.wu = upload_bf16((size_t) D * LR, 0.05f, rng);
        y.wi = upload_bf16((size_t) HC * D, 0.02f, rng);
        y.wr = upload_bf16((size_t) NE * N, 0.05f, rng);
        y.gate_inp = upload_bf16(N, 0.05f, rng);
        std::vector<float> wn(D);
        for (auto& x : wn) x = 1.0f + 0.3f * nd(rng);
        y.wn = dalloc<float>(D);
        ck(cudaMemcpy(y.wn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice), "wn");
        K::hc8_prepare(y.wd, LR, D);
        K::hc8_prepare(y.wu, D, LR);
        K::hc8_prepare(y.wi, HC, D);
        y.sg = upload(random_rows(8, FF, N, rng));
        y.su = upload(random_rows(8, FF, N, rng));
        y.sdn = upload(random_rows(8, N, FF, rng));
        y.arena = hot ? nullptr : dalloc<uint8_t>(slot * NE);
        std::vector<unsigned long long> p(NE);
        for (int e = 0; e < NE; ++e) {
            if (hot) { p[e] = (unsigned long long) blobs[e % nblobs]; continue; }
            uint8_t* d = y.arena + slot * (size_t) e;
            ck(cudaMemcpy(d, blobs[(e * 7 + l * 13 + e / nblobs) % nblobs], L.bytes, cudaMemcpyDeviceToDevice), "blob");
            p[e] = (unsigned long long) d;
        }
        y.ptab = dalloc<unsigned long long>(NE);
        ck(cudaMemcpy(y.ptab, p.data(), NE * 8, cudaMemcpyHostToDevice), "ptab");
        y.res = dalloc<int32_t>(NE);
        ck(cudaMemcpy(y.res, hres.data(), NE * 4, cudaMemcpyHostToDevice), "res");
        y.ids_s = dalloc<int32_t>((size_t) TM * KT);
        y.wts_s = dalloc<float>((size_t) TM * KT);
        y.mixed_s = dalloc<float>((size_t) TM * N);
        y.xq_s = dalloc<uint8_t>((size_t) TM * (N / 32) * 36);
    }

    // ---- activations: tokens share `chains` base rows (corr scales the per-token noise; --uniform draws independent rows)
    std::vector<float> Rh((size_t) TM * D), boh((size_t) TM * N), injh((size_t) TM * HC);
    {
        std::vector<float> bases((size_t) chains * D);
        for (auto& x : bases) x = nd(rng);
        for (int t = 0; t < TM; ++t) {
            const float* base = &bases[(size_t) (t % chains) * D];
            for (int i = 0; i < D; ++i)
                Rh[(size_t) t * D + i] = uniform ? nd(rng) : (base[i] + corr * nd(rng));
        }
        for (auto& x : boh) x = 0.5f * nd(rng);
        for (auto& x : injh) x = nd(rng);
    }
    auto up_f = [&](const std::vector<float>& v) {
        float* d = dalloc<float>(v.size());
        ck(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "up");
        return d;
    };
    float *dR = up_f(Rh), *dbo = up_f(boh), *dinj = up_f(injh);
    float *R2 = dalloc<float>((size_t) TM * D), *xn = dalloc<float>((size_t) TM * D), *lo = dalloc<float>((size_t) TM * LR),
          *rs = dalloc<float>((size_t) TM * HC), *io = dalloc<float>((size_t) TM * HC), *mixed = dalloc<float>((size_t) TM * N),
          *logits = dalloc<float>((size_t) TM * NE), *wts = dalloc<float>((size_t) TM * KT);
    int32_t* ids = dalloc<int32_t>((size_t) TM * KT);
    void* xq = dalloc<uint8_t>((size_t) TM * (N / 32) * 36);
    const int cap_max = std::max(TM * KT, K::kDmCap);
    float* parts = dalloc<float>((size_t) cap_max * N);
    float* out_ar = dalloc<float>((size_t) TM * N);
    float* out_ref = dalloc<float>((size_t) TM * N);
    float* out_pk = dalloc<float>((size_t) TM * N);
    float* out_v1 = dalloc<float>((size_t) TM * N);
    const size_t scr_bytes = std::max(K::native_expert_scratch_bytes(cap_max, FF), K::pk_moe_scratch_bytes(FF)) + 4096;
    void* scratch = dalloc<uint8_t>(scr_bytes);
    K::DmPlan* plan = dalloc<K::DmPlan>(1);
    int32_t* rplan = dalloc<int32_t>((size_t) (12 * cap_max + 64));
    uint32_t *m_w = nullptr, *m_flag = nullptr, *m_plan_err = nullptr;
    ck(cudaHostAlloc((void**) &m_w, 256, cudaHostAllocMapped), "hostalloc");
    ck(cudaHostAlloc((void**) &m_flag, 256, cudaHostAllocMapped), "hostalloc");
    ck(cudaHostAlloc((void**) &m_plan_err, 64, cudaHostAllocMapped), "hostalloc");
    std::memset(m_w, 0, 256); std::memset(m_flag, 0, 256); std::memset(m_plan_err, 0, 64);
    float* m_rows = dalloc<float>(1);
    unsigned int* sync = dalloc<unsigned int>(std::max<int>(K::kPkSyncWords, 512));
    // shared expert
    float *sh_gate = dalloc<float>((size_t) TM * FF), *sh_up = dalloc<float>((size_t) TM * FF), *sh_g = dalloc<float>(TM),
          *shared = dalloc<float>((size_t) TM * N);
    void* sh_xq = dalloc<uint8_t>((size_t) TM * (N / 32) * 36 + 4096);

    cudaStream_t cs, sh;
    int lo_p = 0, hi_p = 0;
    ck(cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p), "prio");
    ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream");
    ck(cudaStreamCreateWithPriority(&sh, cudaStreamNonBlocking, hi_p), "stream");
    cudaEvent_t ev_fork, ev_join, e0, e1;
    ck(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming), "event");
    ck(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming), "event");
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");

    // the layer's hc read 2 + router + q8_1 activations (hc_fused router for T <= 8; wide hc + mmvf router for T > 8)
    auto hc_route = [&](int l, int T, bool first_plain, int32_t* o_ids, float* o_wts, float* o_mixed, void* o_xq) {
        K::HcFusedArgs h;
        h.T = T; h.n_embd = N; h.R = dR; h.R_out = R2; h.apply = true; h.bo_prev = dbo; h.inj_prev = dinj;
        h.w_norm = lay[l].wn; h.w_down = lay[l].wd; h.w_up = lay[l].wu; h.w_inject = lay[l].wi;
        h.eps = 1e-6f; h.lo = lo; h.rs = rs; h.inject_out = io; h.mixed = o_mixed; h.xn = xn;
        if (T <= 8) {
            h.w_router = lay[l].wr; h.logits = logits; h.ids = o_ids; h.weights = o_wts; h.xq = o_xq;
            K::PdlScope ps(true, first_plain);
            K::hc_fused_read(h, cs);
        } else {
            {
                K::PdlScope ps(true, first_plain);
                K::hc_fused_read(h, cs);
            }
            K::PdlScope ps(false);
            K::bf16_gemv_fp32_mmvf_multi(o_mixed, N, lay[l].wr, logits, NE, N, NE, T, cs);
            K::native_router_multi(logits, o_ids, o_wts, T, NE, KT, cs, true);
            K::quantize_q8_1_rows(o_mixed, T, N, o_xq, cs);
        }
    };
    auto shared_chain = [&](int l, int T, const float* mx, bool flag) {
        if (!with_shared) return;
        ck(cudaEventRecord(ev_fork, cs), "record");
        ck(cudaStreamWaitEvent(sh, ev_fork, 0), "wait");
        K::NativeSharedWeights nsw;
        nsw.gate_type = 8; nsw.gate_data = lay[l].sg; nsw.up_type = 8; nsw.up_data = lay[l].su;
        nsw.down_type = 8; nsw.down_data = lay[l].sdn; nsw.q8_1 = sh_xq;
        K::PdlScope ps(false);
        K::shared_expert_multi(T, mx, nsw, lay[l].gate_inp, sh_gate, sh_up, sh_g, shared, N, FF, sh);
        if (flag) K::pk_moe_shared_done(sync, sh);
    };
    auto join_side = [&]() {
        if (!with_shared) return;
        ck(cudaEventRecord(ev_join, sh), "record");
        ck(cudaStreamWaitEvent(cs, ev_join, 0), "wait");
    };
    auto ar_run = [&](int l, int T, bool first_plain, float* dst_out) {
        int32_t* cur_ids = moe_only ? lay[l].ids_s : ids;
        float* cur_wts = moe_only ? lay[l].wts_s : wts;
        float* cur_mx = moe_only ? lay[l].mixed_s : mixed;
        void* cur_xq = moe_only ? lay[l].xq_s : xq;
        if (!moe_only) hc_route(l, T, first_plain, cur_ids, cur_wts, cur_mx, cur_xq);
        shared_chain(l, T, cur_mx, false);
        const int cap_t = T * KT;
        int32_t* p_counts = rplan;
        int32_t* p_start = rplan + 4;
        int32_t* p_dst = p_start + cap_t + 1;
        int32_t* p_tok = p_dst + cap_t;
        const long long ptr_off = ((4 + (cap_t + 1) + 2ll * cap_t) + 1ll) & ~1ll;
        unsigned long long* p_ptr = (unsigned long long*) (rplan + ptr_off);
        K::resident_plan(cur_ids, cap_t, KT, lay[l].res, NE,
                         hot ? (const uint8_t*) nullptr : lay[l].arena,
                         hot ? lay[l].ptab : nullptr,
                         (long long) slot, rplan, (long long) cap_t, nullptr, 0, cs, m_plan_err);
        {
            K::PdlScope ps(true);
            K::native_expert_grouped(L, p_ptr, p_start, p_counts, p_dst, p_tok, cap_t, cap_t, cur_xq, scratch, parts, cs, 0);
        }
        join_side();
        K::native_moe_combine_multi(parts, cur_wts, with_shared ? shared : nullptr, dst_out, N, KT, T, cs);
    };
    auto ref = [&](int l, int T, bool first_plain) {
        int32_t* cur_ids = moe_only ? lay[l].ids_s : ids;
        float* cur_wts = moe_only ? lay[l].wts_s : wts;
        float* cur_mx = moe_only ? lay[l].mixed_s : mixed;
        void* cur_xq = moe_only ? lay[l].xq_s : xq;
        if (!moe_only) hc_route(l, T, first_plain, cur_ids, cur_wts, cur_mx, cur_xq);
        shared_chain(l, T, cur_mx, false);
        {
            K::PdlScope ps(true);
            K::DmGlueArgs ga;
            ga.ids = cur_ids; ga.ptab = lay[l].ptab; ga.n_tok = T; ga.k = KT; ga.n_expert = NE; ga.plan = plan; ga.xq = cur_xq;
            K::dec_moe_glue(L, ga, scratch, parts, T * KT, cs);
        }
        join_side();
        if (with_wait) {
            K::PdlScope ps(false);
            K::dec_moe_wait(plan, m_w + 16, m_flag, (uint32_t) (l + 1), cs, nullptr, l, true);
        }
        K::dec_moe_combine(parts, m_rows, m_rows, plan, cur_wts, with_shared ? shared : nullptr, out_ref, N, KT, T,
                           nullptr, nullptr, (uint32_t) (l + 1), cs, with_wait);
    };
    unsigned long long* d_trace = dalloc<unsigned long long>(K::PK_T_SLOTS);
    bool tracing = false;
    auto pk = [&](int l, int T, bool first_plain) {
        int32_t* cur_ids = moe_only ? lay[l].ids_s : ids;
        float* cur_wts = moe_only ? lay[l].wts_s : wts;
        float* cur_mx = moe_only ? lay[l].mixed_s : mixed;
        void* cur_xq = moe_only ? lay[l].xq_s : xq;
        if (!moe_only) hc_route(l, T, first_plain, cur_ids, cur_wts, cur_mx, cur_xq);
        shared_chain(l, T, cur_mx, true);
        K::PkMoeArgs a;
        a.ids = cur_ids; a.weights = cur_wts;
        if (hot) {
            a.ptab = lay[l].ptab;
        } else {
            a.res = lay[l].res; a.cache_base = lay[l].arena; a.slot_off = nullptr; a.blob = (long long) slot;
        }
        a.n_tok = T; a.k = KT; a.n_expert = NE; a.xq = cur_xq;
        a.shared = with_shared ? shared : nullptr; a.out = out_pk; a.parts = parts; a.sync = sync; a.shared_flag = with_shared;
        if (tracing) a.trace = d_trace;
        K::PdlScope ps(!moe_only || !first_plain);
        K::pk_moe_experts(L, a, scratch, cs);
    };

    int fails = 0;
    std::vector<float> har((size_t) TM * N), hv1((size_t) TM * N), hr((size_t) TM * N), hp((size_t) TM * N);
    const double pool_mib = hot ? (nblobs * L.bytes / (1024.0 * 1024.0)) : ((double) NL * NE * slot / (1024.0 * 1024.0));
    std::printf("pk_moe_bench: %s (N=%d LR=%d NE=%d K=%d FF=%d) gu=%d dt=%d, %d layers, blob %.2f MB (pool %.0f MiB %s), %s, %s\n",
                a3b ? "Qwen4-35B-A3B" : "Flash-Next", N, LR, NE, KT, FF, gu, dt, NL, L.bytes / 1e6, pool_mib,
                hot ? "hot-L2" : "cold-DRAM", with_shared ? "co-shared Q8_0" : "no-shared",
                moe_only ? "moe-only" : (with_wait ? "hc+moe (dm_wait)" : "hc+moe (no dm_wait)"));

    for (int T = tlo; T <= thi; ++T) {
        const bool glue_ok = K::dec_moe_glue_ok(L) && (T * KT <= K::kDmCap) && (T <= K::kVerifyDmMaxT);
        const bool pk_ok = K::pk_moe_ok(L) && (T * KT <= K::kDmCap) && (T <= (a3b ? 16 : K::kVerifyDmMaxT));

        // Pre-populate per-layer routes & xq if --moe-only
        for (int l = 0; l < NL; ++l) {
            hc_route(l, T, true, lay[l].ids_s, lay[l].wts_s, lay[l].mixed_s, lay[l].xq_s);
        }
        ck(cudaStreamSynchronize(cs), "sync prep");

        // ---- bitwise parity over all NL layers: ar vs ar_v1, and (when eligible) ref & pk vs ar_v1 / ref
        size_t bad_ar = 0, bad_pk = 0, nonfinite = 0;
        double groups = 0, max_m_sum = 0;
        for (int l = 0; l < NL; ++l) {
            K::native_grouped_set_v1(true);
            ck(cudaMemset(out_v1, 0xFF, (size_t) T * N * 4), "memset");
            ar_run(l, T, true, out_v1);
            ck(cudaStreamSynchronize(cs), "sync");
            ck(cudaStreamSynchronize(sh), "sync");
            K::native_grouped_set_v1(false);

            ck(cudaMemset(out_ar, 0xFF, (size_t) T * N * 4), "memset");
            ar_run(l, T, true, out_ar);
            ck(cudaStreamSynchronize(cs), "sync");
            ck(cudaStreamSynchronize(sh), "sync");

            ck(cudaMemcpy(hv1.data(), out_v1, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "copy v1");
            ck(cudaMemcpy(har.data(), out_ar, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "copy ar");
            for (size_t i = 0; i < (size_t) T * N; ++i) {
                uint32_t a, b;
                std::memcpy(&a, &hv1[i], 4); std::memcpy(&b, &har[i], 4);
                bad_ar += a != b;
                nonfinite += !std::isfinite(hv1[i]);
            }

            if (glue_ok && pk_ok) {
                ck(cudaMemset(out_ref, 0xFF, (size_t) T * N * 4), "memset");
                ref(l, T, true);
                ck(cudaStreamSynchronize(cs), "sync");
                ck(cudaStreamSynchronize(sh), "sync");
                ck(cudaMemcpy(hr.data(), out_ref, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "copy ref");

                ck(cudaMemset(out_pk, 0xFF, (size_t) T * N * 4), "memset");
                pk(l, T, true);
                ck(cudaStreamSynchronize(cs), "sync");
                ck(cudaStreamSynchronize(sh), "sync");
                ck(cudaMemcpy(hp.data(), out_pk, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "copy pk");

                for (size_t i = 0; i < (size_t) T * N; ++i) {
                    uint32_t a, b;
                    std::memcpy(&a, &hr[i], 4); std::memcpy(&b, &hp[i], 4);
                    bad_pk += a != b;
                    bad_pk += canon_zero_bits(hv1[i]) != canon_zero_bits(hp[i]);
                }
            } else if (pk_ok) {
                ck(cudaMemset(out_pk, 0xFF, (size_t) T * N * 4), "memset");
                pk(l, T, true);
                ck(cudaStreamSynchronize(cs), "sync");
                ck(cudaStreamSynchronize(sh), "sync");
                ck(cudaMemcpy(hp.data(), out_pk, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "copy pk");
                for (size_t i = 0; i < (size_t) T * N; ++i)
                    bad_pk += canon_zero_bits(hv1[i]) != canon_zero_bits(hp[i]);
            }

            std::vector<int32_t> hid((size_t) T * KT);
            ck(cudaMemcpy(hid.data(), moe_only ? lay[l].ids_s : ids, hid.size() * 4, cudaMemcpyDeviceToHost), "ids");
            std::vector<int> cnts(NE, 0);
            int uniq = 0, max_m = 0;
            for (int32_t e : hid) {
                if (e >= 0 && e < NE) {
                    if (cnts[e]++ == 0) ++uniq;
                    max_m = std::max(max_m, cnts[e]);
                }
            }
            groups += uniq;
            max_m_sum += max_m;
        }
        const double avg_ne = groups / NL;
        const double avg_m = avg_ne > 0 ? (T * KT) / avg_ne : 0.0;
        std::printf("T %2d: %5.1f distinct experts/layer (mean m=%.2f, max m=%.1f); ar vs v1: %s (%zu diff)%s, %zu non-finite\n",
                    T, avg_ne, avg_m, max_m_sum / NL, bad_ar ? "FAIL" : "bitwise equal", bad_ar,
                    pk_ok ? (bad_pk ? "; pk: FAIL" : "; pk: bitwise equal") : "; pk: n/a", nonfinite);
        fails += (bad_ar != 0) || (bad_pk != 0) || (nonfinite != 0);

        if (trace && pk_ok) {
            using namespace K;
            std::vector<std::vector<double>> col(PK_T_SLOTS);
            double distinct = 0;
            tracing = true;
            for (int i = 0; i < 6 + reps; ++i) {
                const int l = i % NL;
                std::vector<unsigned long long> init(PK_T_SLOTS, 0);
                for (int s2 : {PK_T_ENTRY_MIN, PK_T_WAIT_MIN, PK_T_PLAN_MIN, PK_T_GU_FIRST, PK_T_GU_END_MIN, PK_T_DOWN_FIRST, PK_T_BLOCK_END_MIN})
                    init[s2] = ~0ull;
                ck(cudaMemcpy(d_trace, init.data(), init.size() * 8, cudaMemcpyHostToDevice), "trace init");
                pk(l, T, true);
                ck(cudaStreamSynchronize(cs), "sync");
                ck(cudaStreamSynchronize(sh), "sync");
                std::vector<unsigned long long> h(PK_T_SLOTS);
                ck(cudaMemcpy(h.data(), d_trace, h.size() * 8, cudaMemcpyDeviceToHost), "trace");
                std::vector<int32_t> hid((size_t) T * KT);
                ck(cudaMemcpy(hid.data(), moe_only ? lay[l].ids_s : ids, hid.size() * 4, cudaMemcpyDeviceToHost), "ids");
                if (i < 6) continue;
                distinct += std::set<int32_t>(hid.begin(), hid.end()).size();
                const double t0 = (double) h[PK_T_WAIT_MIN];
                for (int s2 = 0; s2 < PK_T_SLOTS; ++s2) {
                    const bool sum = s2 == PK_T_GU_BUSY || s2 == PK_T_DOWN_BUSY || s2 == PK_T_SWIGLU_WAIT;
                    const bool cnt = s2 == PK_T_GU_ITEMS || s2 == PK_T_DOWN_ITEMS;
                    col[s2].push_back(cnt ? (double) h[s2] : sum ? h[s2] * 1e-3 : ((double) h[s2] - t0) * 1e-3);
                }
            }
            tracing = false;
            auto md = [&](int s2) { auto v = col[s2]; std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
            const double ne = distinct / reps;
            const double gub = ne * L.down_off, dnb = ne * (L.bytes - L.down_off);
            std::printf("  T %d trace: %.1f distinct experts, gate/up %.1f MB, down %.1f MB (us after wait, medians)\n", T, ne,
                        gub / 1e6, dnb / 1e6);
            std::printf("    first block in %.1f  last block in %.1f  plan %.1f..%.1f  gu first start %.1f  first gu end %.1f  last gu end %.1f\n",
                        md(PK_T_ENTRY_MIN), md(PK_T_ENTRY_MAX), md(PK_T_PLAN_MIN), md(PK_T_PLAN_MAX), md(PK_T_GU_FIRST), md(PK_T_GU_END_MIN), md(PK_T_GU_LAST));
            std::printf("    first down start %.1f  last down end %.1f  shared seen %.1f  combine end %.1f  first block done %.1f  last block done %.1f\n",
                        md(PK_T_DOWN_FIRST), md(PK_T_DOWN_LAST), md(PK_T_SHARED_SEEN), md(PK_T_COMBINE_END), md(PK_T_BLOCK_END_MIN), md(PK_T_BLOCK_END));
            const double gus = md(PK_T_GU_LAST) - md(PK_T_PLAN_MAX), dns = md(PK_T_DOWN_LAST) - md(PK_T_GU_LAST);
            std::printf("    gu items %.0f (mean %.2f us, busy %.0f block-us), down items %.0f (mean %.2f us, busy %.0f block-us), swiglu wait %.0f block-us\n",
                        md(PK_T_GU_ITEMS), md(PK_T_GU_BUSY) / md(PK_T_GU_ITEMS), md(PK_T_GU_BUSY), md(PK_T_DOWN_ITEMS),
                        md(PK_T_DOWN_BUSY) / md(PK_T_DOWN_ITEMS), md(PK_T_DOWN_BUSY), md(PK_T_SWIGLU_WAIT));
            std::printf("    gate/up phase (plan end -> last gu end) %.1f us = %.2f TB/s;  down phase (last gu end -> last down end) %.1f us = %.2f TB/s\n", gus,
                        gub / gus * 1e-6, dns, dnb / dns * 1e-6);
            continue;
        }

        // ---- time: NL layers per graph, ar (0), glue/ref (1), pk (2) alternating
        if (reps <= 0) continue;
        const bool en[3] = { true, glue_ok, pk_ok };
        cudaGraph_t g[3] = {};
        cudaGraphExec_t ge[3] = {};
        for (int v = 0; v < 3; ++v) {
            if (!en[v] || (only >= 0 && v != only)) continue;
            ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "capture");
            for (int l = 0; l < NL; ++l) {
                if (v == 0) ar_run(l, T, l == 0, out_ar);
                else if (v == 1) ref(l, T, l == 0);
                else pk(l, T, l == 0);
            }
            if (v == 2) join_side();
            ck(cudaStreamEndCapture(cs, &g[v]), "capture");
            ck(cudaGraphInstantiate(&ge[v], g[v], 0), "instantiate");
        }
        std::vector<float> t[3];
        for (int i = 0; i < 8 + reps; ++i) {
            for (int s = 0; s < 3; ++s) {
                const int vv = (s + i) % 3;
                if (!en[vv] || (only >= 0 && vv != only)) continue;
                ck(cudaEventRecord(e0, cs), "record");
                ck(cudaGraphLaunch(ge[vv], cs), "launch");
                ck(cudaEventRecord(e1, cs), "record");
                ck(cudaEventSynchronize(e1), "bench");
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                if (i >= 8) t[vv].push_back(1e3f * ms / NL);
            }
        }
        const double routed_mb = avg_ne * L.bytes / 1e6;
        const float tar = t[0].empty() ? 0.f : median(t[0]);
        const float tref = t[1].empty() ? 0.f : median(t[1]);
        const float tpk = t[2].empty() ? 0.f : median(t[2]);
        std::printf("  T %2d (%.1f MB/lay): ar %6.1f us/lay (%.0f GB/s) | glue %s | pk %s  (median of %d x %d lay)\n",
                    T, routed_mb, tar, tar > 0 ? routed_mb * 1e3 / tar : 0.0,
                    t[1].empty() ? "   n/a   " : ([&]{ char b[32]; std::snprintf(b, sizeof(b), "%6.1f us", tref); return std::string(b); })().c_str(),
                    t[2].empty() ? "   n/a   " : ([&]{ char b[32]; std::snprintf(b, sizeof(b), "%6.1f us", tpk); return std::string(b); })().c_str(),
                    reps, NL);
        for (int v = 0; v < 3; ++v) {
            if (ge[v]) cudaGraphExecDestroy(ge[v]);
            if (g[v]) cudaGraphDestroy(g[v]);
        }
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
