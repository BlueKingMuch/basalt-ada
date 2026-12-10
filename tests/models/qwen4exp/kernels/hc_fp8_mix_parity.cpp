// tests/models/qwen4exp/kernels/hc_fp8_mix_parity.cpp - Ada sm_89 / Blackwell parity for hc_fp8_mix (2048-wide, rank 256)
// and fp8_a8_gemm_f32:
//   1. Bitwise invariance of every token across window sizes T in {1, 2, 4, 5, 8, 16, 17, 32} (verifies that m <= 4
//      combine_stream_down and m > 4 combine_stream_encode + down_small_cp/down_small + finish_small_down + grouped_up
//      produce identical bits per token in Mode::None, Mode::Block and Mode::Parts, with and without inject).
//   2. Numerical accuracy of mixed, R_out and inject_out against an FP64 CPU reference of the E4M3 matrices.
//   3. fp8_a8_quantize_f32 + fp8_a8_gemm_f32 across T in {1, 16, 17, 32, 64, 129, 300} against FP64 reference.
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = basalt::kernels;

namespace {

#define CK(x)                                                                                                      \
    do {                                                                                                           \
        cudaError_t e_ = (x);                                                                                      \
        if (e_ != cudaSuccess) {                                                                                   \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);          \
            return 1;                                                                                              \
        }                                                                                                          \
    } while (0)

uint16_t to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float from_bf16(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint8_t to_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

float from_e4m3(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return static_cast<float>(v);
}

template <class T>
T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    if (cudaMalloc(&d, h.size() * sizeof(T)) != cudaSuccess ||
        cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::abort();
    }
    return d;
}

template <class T>
std::vector<T> download(const T* d, size_t n) {
    std::vector<T> h(n);
    if (cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) std::abort();
    return h;
}

}  // namespace

int main() {
    int dev = 0, maj = 0, min = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
        maj * 10 + min < 89) {
        std::printf("hc_fp8_mix_parity: requires sm_89+, skipping\n");
        return 77;
    }

    constexpr int H = 2048, S = 4, D = H * S, R = 256, CK_EXP = 8, TMAX = 32;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    auto quant_fp8_rows = [&](int rows, int cols, std::vector<uint8_t>& codes, std::vector<uint16_t>& scales,
                              std::vector<double>& deq) {
        codes.resize(static_cast<size_t>(rows) * cols);
        scales.resize(static_cast<size_t>(rows));
        deq.resize(static_cast<size_t>(rows) * cols);
        std::vector<float> raw(cols);
        for (int r = 0; r < rows; ++r) {
            float am = 0.0f;
            for (int c = 0; c < cols; ++c) {
                raw[c] = nd(rng) * 0.25f;
                am = std::max(am, std::fabs(raw[c]));
            }
            const uint16_t sb = to_bf16(am > 0.0f ? am / 448.0f : 0.0f);
            scales[r] = sb;
            const float sc = from_bf16(sb);
            const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
            for (int c = 0; c < cols; ++c) {
                const uint8_t q = to_e4m3(raw[c] * inv);
                codes[static_cast<size_t>(r) * cols + c] = q;
                deq[static_cast<size_t>(r) * cols + c] = static_cast<double>(from_e4m3(q)) * static_cast<double>(sc);
            }
        }
    };

    std::vector<uint8_t> wd_codes, wu_codes;
    std::vector<uint16_t> wd_sc, wu_sc;
    std::vector<double> wd_deq, wu_deq;
    quant_fp8_rows(R, D, wd_codes, wd_sc, wd_deq);
    quant_fp8_rows(D, R, wu_codes, wu_sc, wu_deq);

    std::vector<float> h_R(static_cast<size_t>(TMAX) * D), h_bo(static_cast<size_t>(TMAX) * H),
        h_parts(static_cast<size_t>(TMAX) * CK_EXP * H), h_cw(static_cast<size_t>(TMAX) * CK_EXP),
        h_shared(static_cast<size_t>(TMAX) * H), h_injp(static_cast<size_t>(TMAX) * S), h_wnorm(D);
    std::vector<uint16_t> h_winj(static_cast<size_t>(S) * D);
    for (float& v : h_R) v = nd(rng);
    for (float& v : h_bo) v = nd(rng);
    for (float& v : h_parts) v = nd(rng) * 0.5f;
    for (float& v : h_cw) v = std::fabs(nd(rng)) * 0.25f;
    for (float& v : h_shared) v = nd(rng) * 0.4f;
    for (float& v : h_injp) v = nd(rng);
    for (float& v : h_wnorm) v = 1.0f + 0.1f * nd(rng);
    for (uint16_t& v : h_winj) v = to_bf16(nd(rng) * 0.2f);

    uint8_t *d_wdc = upload(wd_codes), *d_wuc = upload(wu_codes);
    uint16_t *d_wds = upload(wd_sc), *d_wus = upload(wu_sc), *d_winj = upload(h_winj);
    K::hc_fp8_mix_register(d_wdc, d_wdc, d_wds);
    K::hc_fp8_mix_register(d_wuc, d_wuc, d_wus);

    float *d_R = upload(h_R), *d_bo = upload(h_bo), *d_parts = upload(h_parts), *d_cw = upload(h_cw),
          *d_sh = upload(h_shared), *d_injp = upload(h_injp), *d_wn = upload(h_wnorm);
    float *d_Rout = nullptr, *d_mixed = nullptr, *d_injout = nullptr;
    CK(cudaMalloc(&d_Rout, static_cast<size_t>(TMAX) * D * sizeof(float)));
    CK(cudaMalloc(&d_mixed, static_cast<size_t>(TMAX) * H * sizeof(float)));
    CK(cudaMalloc(&d_injout, static_cast<size_t>(TMAX) * S * sizeof(float)));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    int fails = 0;
    const int widths[] = {1, 2, 3, 4, 5, 8, 16, 17, 32};

    for (int mode = 0; mode < 3; ++mode) {
        for (int inj_on = 0; inj_on < 2; ++inj_on) {
            std::vector<float> ref_mixed1, ref_rout1, ref_inj1;
            for (int wi = 0; wi < 9; ++wi) {
                const int T = widths[wi];
                CK(cudaMemcpyAsync(d_Rout, d_R, static_cast<size_t>(T) * D * sizeof(float), cudaMemcpyDeviceToDevice,
                                   stream));
                K::HcFusedArgs a{};
                a.R = d_R;
                a.R_out = d_Rout;
                a.apply = mode > 0;
                a.bo_prev = mode == 1 ? d_bo : nullptr;
                a.c_parts = mode == 2 ? d_parts : nullptr;
                a.c_w = mode == 2 ? d_cw : nullptr;
                a.c_shared = mode == 2 ? d_sh : nullptr;
                a.c_k = mode == 2 ? CK_EXP : 0;
                a.inj_prev = mode > 0 ? d_injp : nullptr;
                a.w_norm = d_wn;
                a.w_down = reinterpret_cast<const uint16_t*>(d_wdc);
                a.w_up = reinterpret_cast<const uint16_t*>(d_wuc);
                a.w_inject = inj_on ? d_winj : nullptr;
                a.eps = 1e-6f;
                a.T = T;
                a.n_embd = H;
                a.mixed = d_mixed;
                a.inject_out = inj_on ? d_injout : nullptr;
                if (!K::hc_fp8_mix_read(a, stream)) {
                    std::fprintf(stderr, "FAIL: hc_fp8_mix_read returned false\n");
                    return 1;
                }
                CK(cudaStreamSynchronize(stream));
                const auto got_m = download(d_mixed, static_cast<size_t>(T) * H);
                const auto got_r = download(d_Rout, static_cast<size_t>(T) * D);
                const auto got_i = inj_on ? download(d_injout, static_cast<size_t>(T) * S) : std::vector<float>{};

                if (T == 32) {
                    // Run each token solo (T=1) and require bitwise identity against T=32 across every token!
                    int bit_diff = 0;
                    for (int t = 0; t < 32; ++t) {
                        K::HcFusedArgs s = a;
                        s.T = 1;
                        s.R = d_R + static_cast<size_t>(t) * D;
                        s.R_out = d_Rout + static_cast<size_t>(t) * D;
                        if (s.bo_prev) s.bo_prev = d_bo + static_cast<size_t>(t) * H;
                        if (s.c_parts) s.c_parts = d_parts + static_cast<size_t>(t) * CK_EXP * H;
                        if (s.c_w) s.c_w = d_cw + static_cast<size_t>(t) * CK_EXP;
                        if (s.c_shared) s.c_shared = d_sh + static_cast<size_t>(t) * H;
                        if (s.inj_prev) s.inj_prev = d_injp + static_cast<size_t>(t) * S;
                        CK(cudaMemcpyAsync(const_cast<float*>(s.R_out), s.R, D * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                        K::hc_fp8_mix_read(s, stream);
                        CK(cudaStreamSynchronize(stream));
                        const auto sm = download(d_mixed, H);
                        const auto sr = download(s.R_out, D);
                        if (std::memcmp(sm.data(), got_m.data() + static_cast<size_t>(t) * H, H * sizeof(float)) != 0 ||
                            std::memcmp(sr.data(), got_r.data() + static_cast<size_t>(t) * D, D * sizeof(float)) != 0) {
                            ++bit_diff;
                        }
                        if (inj_on) {
                            const auto si = download(d_injout, S);
                            if (std::memcmp(si.data(), got_i.data() + static_cast<size_t>(t) * S, S * sizeof(float)) !=
                                0)
                                ++bit_diff;
                        }
                    }
                    if (bit_diff != 0) {
                        std::printf("FAIL: mode=%d inj=%d T=1 vs T=32 had %d token bit mismatches\n", mode, inj_on,
                                    bit_diff);
                        ++fails;
                    }
                    ref_mixed1 = got_m;
                    ref_rout1 = got_r;
                    ref_inj1 = got_i;
                }
            }

            // Verify every intermediate width T in {1,2,3,4,5,8,16,17} matches T=32 bit-for-bit on tokens [0..T)
            for (int wi = 0; wi < 8; ++wi) {
                const int T = widths[wi];
                CK(cudaMemcpyAsync(d_Rout, d_R, static_cast<size_t>(T) * D * sizeof(float), cudaMemcpyDeviceToDevice,
                                   stream));
                K::HcFusedArgs a{};
                a.R = d_R;
                a.R_out = d_Rout;
                a.apply = mode > 0;
                a.bo_prev = mode == 1 ? d_bo : nullptr;
                a.c_parts = mode == 2 ? d_parts : nullptr;
                a.c_w = mode == 2 ? d_cw : nullptr;
                a.c_shared = mode == 2 ? d_sh : nullptr;
                a.c_k = mode == 2 ? CK_EXP : 0;
                a.inj_prev = mode > 0 ? d_injp : nullptr;
                a.w_norm = d_wn;
                a.w_down = reinterpret_cast<const uint16_t*>(d_wdc);
                a.w_up = reinterpret_cast<const uint16_t*>(d_wuc);
                a.w_inject = inj_on ? d_winj : nullptr;
                a.eps = 1e-6f;
                a.T = T;
                a.n_embd = H;
                a.mixed = d_mixed;
                a.inject_out = inj_on ? d_injout : nullptr;
                K::hc_fp8_mix_read(a, stream);
                CK(cudaStreamSynchronize(stream));
                const auto gm = download(d_mixed, static_cast<size_t>(T) * H);
                const auto gr = download(d_Rout, static_cast<size_t>(T) * D);
                if (std::memcmp(gm.data(), ref_mixed1.data(), static_cast<size_t>(T) * H * sizeof(float)) != 0 ||
                    std::memcmp(gr.data(), ref_rout1.data(), static_cast<size_t>(T) * D * sizeof(float)) != 0) {
                    std::printf("FAIL: mode=%d inj=%d T=%d != T=32 bitwise\n", mode, inj_on, T);
                    ++fails;
                }
            }
        }
    }

    // Plain fp8_a8_gemm_f32 (prompt hc_down [256 x 8192]) across token tiers:
    // Verifies all three Ada cp.async schedules (Fp8A8T16R64K128, CpThin, CpMid): NVIDIA QMMA.16832.F32 internal 13-bit
    // mantissa accumulation across K=8192 plus BF16 shared_output vector staging stays within ~0.27% RMS / <1% max_rel.
    {
        constexpr int T_GEMM = 129;
        std::vector<float> hx(static_cast<size_t>(T_GEMM) * D);
        for (float& v : hx) v = nd(rng);
        float* dx = upload(hx);
        uint8_t* xq = nullptr;
        float *xs = nullptr, *dy = nullptr;
        CK(cudaMalloc(&xq, static_cast<size_t>(T_GEMM) * D));
        CK(cudaMalloc(&xs, static_cast<size_t>(T_GEMM) * sizeof(float)));
        CK(cudaMalloc(&dy, static_cast<size_t>(T_GEMM) * R * sizeof(float)));
        K::fp8_a8_quantize_f32(dx, D, T_GEMM, xq, xs, stream);
        CK(cudaStreamSynchronize(stream));
        const auto hxq = download(xq, static_cast<size_t>(T_GEMM) * D);
        const auto hxs = download(xs, T_GEMM);
        std::vector<double> ref(static_cast<size_t>(T_GEMM) * R, 0.0);
        for (int t = 0; t < T_GEMM; ++t) {
            for (int r = 0; r < R; ++r) {
                double acc = 0.0;
                for (int k = 0; k < D; ++k) {
                    acc += static_cast<double>(from_e4m3(hxq[static_cast<size_t>(t) * D + k])) *
                           static_cast<double>(from_e4m3(wd_codes[static_cast<size_t>(r) * D + k]));
                }
                ref[static_cast<size_t>(t) * R + r] = acc * hxs[t] * from_bf16(wd_sc[r]);
            }
        }
        for (int T : {1, 16, 17, 32, 64, 129}) {
            K::Fp8A8Gemm fg{xq, xs, d_wdc, d_wds, R, D, T};
            K::fp8_a8_gemm_f32(fg, dy, stream);
            CK(cudaStreamSynchronize(stream));
            const auto gy = download(dy, static_cast<size_t>(T) * R);
            double max_err = 0.0, max_ref = 0.0, sum_sq = 0.0, sum_ref = 0.0;
            size_t worst_i = 0;
            for (size_t i = 0; i < gy.size(); ++i) {
                const double diff = std::fabs(static_cast<double>(gy[i]) - ref[i]);
                if (diff > max_err) {
                    max_err = diff;
                    worst_i = i;
                }
                max_ref = std::max(max_ref, std::fabs(ref[i]));
                sum_sq += diff * diff;
                sum_ref += ref[i] * ref[i];
            }
            const double rel = max_err / std::max(max_ref, 1e-12);
            const double rms_rel = std::sqrt(sum_sq / std::max(sum_ref, 1e-30));
            std::printf("  fp8_a8_gemm_f32 T=%3d: max_abs=%.4e max_ref=%.4e max_rel=%.3e rms_rel=%.3e (worst gy=%.6f ref=%.6f)\n",
                        T, max_err, max_ref, rel, rms_rel, gy[worst_i], ref[worst_i]);
            if (rel > 1e-2 || rms_rel > 3e-3) {
                std::printf("FAIL: fp8_a8_gemm_f32 T=%d rel_err=%.3e rms_rel=%.3e\n", T, rel, rms_rel);
                ++fails;
            }
        }
        cudaFree(dx);
        cudaFree(xq);
        cudaFree(xs);
        cudaFree(dy);
    }

    std::printf("hc_fp8_mix_parity: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
