// src/models/qwen4exp/prefill/gemm.cu - see include/basalt/models/qwen4exp/prefill/gemm.hpp.
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

namespace basalt::prefill {
namespace {

constexpr size_t al256(size_t v) noexcept { return (v + 255u) & ~size_t{255}; }

int fp8_prefill_mode() noexcept {
    static const int mode = [] {
        if (const char* v = std::getenv("BASALT_QWEN4_PREFILL_FP8")) return std::atoi(v);
        return 1;   // default on sm_89+: FP8 E4M3 dense native projections
    }();
    return mode;
}

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        basalt::log::error("basalt", "prefill gemm: %s: cuBLAS status %d", what, (int) s);
        std::exit(1);
    }
}

// A setup call whose failure the engine survives (the handle keeps its defaults), but says so.
void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        basalt::log::warn("basalt", "prefill gemm: %s: cuBLAS status %d (continuing)", what, (int) s);
}

// ---------------------------------------------------------------- FP8 E4M3 kernels (sm_89+)
__device__ __forceinline__ float fp8_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float bits_to_f32(uint16_t u, bool is_bf16) {
    if (is_bf16) return __uint_as_float((uint32_t) u << 16);
    return __half2float(__ushort_as_half(u));
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float a, float b) {
    return (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float h2f_bytes(const uint8_t* p) {
    return __half2float(__ushort_as_half((uint16_t) (p[0] | (p[1] << 8))));
}

__device__ __forceinline__ void scale_min_k4_fp8(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Single-pass register-resident per-token FP8 E4M3 activation quantizer (128 threads = 4 warps per token row, 2 rows/CTA).
template <bool IS_BF16, int K_FIXED>
__global__ void __launch_bounds__(256) quant_act_fast_kernel(const uint16_t* __restrict__ X, int64_t T,
                                                             uint8_t* __restrict__ X8, float* __restrict__ sx) {
    static_assert(K_FIXED % 128 == 0 && (K_FIXED / 128) % 4 == 0, "K_FIXED must divide into 4-multiples per thread");
    constexpr int PER = K_FIXED / 128;
    __shared__ float smax[2][4];
    const int row_local = threadIdx.x >> 7;
    const int tid = threadIdx.x & 127;
    const int warp = tid >> 5, lane = tid & 31;
    const int64_t t = (int64_t) blockIdx.x * 2 + row_local;
    float vals[PER];
    float amax = 0.0f;
    if (t < T) {
        const uint16_t* row = X + t * K_FIXED + tid * PER;
        if constexpr (PER == 4) {
            const uint2 u = *reinterpret_cast<const uint2*>(row);
            const uint16_t h[4] = {(uint16_t) u.x, (uint16_t) (u.x >> 16), (uint16_t) u.y, (uint16_t) (u.y >> 16)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                vals[j] = bits_to_f32(h[j], IS_BF16);
                amax = fmaxf(amax, fabsf(vals[j]));
            }
        } else {
            const uint4* r4 = reinterpret_cast<const uint4*>(row);
#pragma unroll
            for (int c = 0; c < PER / 8; ++c) {
                const uint4 u = r4[c];
                const uint16_t h[8] = {(uint16_t) u.x,          (uint16_t) (u.x >> 16), (uint16_t) u.y,
                                       (uint16_t) (u.y >> 16),  (uint16_t) u.z,          (uint16_t) (u.z >> 16),
                                       (uint16_t) u.w,          (uint16_t) (u.w >> 16)};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float f = bits_to_f32(h[j], IS_BF16);
                    vals[c * 8 + j] = f;
                    amax = fmaxf(amax, fabsf(f));
                }
            }
        }
    }
    amax = fp8_warp_max(amax);
    if (lane == 0) smax[row_local][warp] = amax;
    __syncthreads();
    amax = fmaxf(fmaxf(smax[row_local][0], smax[row_local][1]), fmaxf(smax[row_local][2], smax[row_local][3]));
    if (t < T) {
        const float scale = amax > 0.0f ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = amax > 0.0f ? (448.0f / amax) : 0.0f;
        if (tid == 0) sx[t] = scale;
        uint8_t* dst = X8 + t * K_FIXED + tid * PER;
        if constexpr (PER == 4) {
            const uint16_t p0 = f32x2_to_e4m3x2(vals[0] * inv, vals[1] * inv);
            const uint16_t p1 = f32x2_to_e4m3x2(vals[2] * inv, vals[3] * inv);
            *reinterpret_cast<uint32_t*>(dst) = (uint32_t) p0 | ((uint32_t) p1 << 16);
        } else {
            uint4* d4 = reinterpret_cast<uint4*>(dst);
#pragma unroll
            for (int c = 0; c < PER / 16; ++c) {
                uint32_t w[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int b = c * 16 + q * 4;
                    const uint16_t lo = f32x2_to_e4m3x2(vals[b + 0] * inv, vals[b + 1] * inv);
                    const uint16_t hi = f32x2_to_e4m3x2(vals[b + 2] * inv, vals[b + 3] * inv);
                    w[q] = (uint32_t) lo | ((uint32_t) hi << 16);
                }
                d4[c] = make_uint4(w[0], w[1], w[2], w[3]);
            }
        }
    }
}

// Generic 2-pass L1-cached per-token FP8 E4M3 activation quantizer for arbitrary K % 32 == 0.
template <bool IS_BF16>
__global__ void __launch_bounds__(256) quant_act_gen_kernel(const uint16_t* __restrict__ X, int64_t T, int64_t K,
                                                            uint8_t* __restrict__ X8, float* __restrict__ sx) {
    __shared__ float smax[2][4];
    const int row_local = threadIdx.x >> 7;
    const int tid = threadIdx.x & 127;
    const int warp = tid >> 5, lane = tid & 31;
    const int64_t t = (int64_t) blockIdx.x * 2 + row_local;
    float amax = 0.0f;
    if (t < T) {
        const uint16_t* row = X + t * K;
        for (int64_t k = tid * 8; k < K; k += 1024) {
            const uint4 u = *reinterpret_cast<const uint4*>(row + k);
            const uint16_t h[8] = {(uint16_t) u.x,         (uint16_t) (u.x >> 16), (uint16_t) u.y,
                                   (uint16_t) (u.y >> 16), (uint16_t) u.z,         (uint16_t) (u.z >> 16),
                                   (uint16_t) u.w,         (uint16_t) (u.w >> 16)};
#pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(bits_to_f32(h[j], IS_BF16)));
        }
    }
    amax = fp8_warp_max(amax);
    if (lane == 0) smax[row_local][warp] = amax;
    __syncthreads();
    amax = fmaxf(fmaxf(smax[row_local][0], smax[row_local][1]), fmaxf(smax[row_local][2], smax[row_local][3]));
    if (t < T) {
        const float scale = amax > 0.0f ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = amax > 0.0f ? (448.0f / amax) : 0.0f;
        if (tid == 0) sx[t] = scale;
        const uint16_t* row = X + t * K;
        uint8_t* dst = X8 + t * K;
        for (int64_t k = tid * 8; k < K; k += 1024) {
            const uint4 u = *reinterpret_cast<const uint4*>(row + k);
            const uint16_t h[8] = {(uint16_t) u.x,         (uint16_t) (u.x >> 16), (uint16_t) u.y,
                                   (uint16_t) (u.y >> 16), (uint16_t) u.z,         (uint16_t) (u.z >> 16),
                                   (uint16_t) u.w,         (uint16_t) (u.w >> 16)};
            float f[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) f[j] = bits_to_f32(h[j], IS_BF16) * inv;
            const uint32_t w0 = (uint32_t) f32x2_to_e4m3x2(f[0], f[1]) | ((uint32_t) f32x2_to_e4m3x2(f[2], f[3]) << 16);
            const uint32_t w1 = (uint32_t) f32x2_to_e4m3x2(f[4], f[5]) | ((uint32_t) f32x2_to_e4m3x2(f[6], f[7]) << 16);
            *reinterpret_cast<uint2*>(dst + k) = make_uint2(w0, w1);
        }
    }
}

// Decode 8 consecutive values of GGUF row `row` starting at column `k0` (multiple of 8).
template <int TYPE>
__device__ __forceinline__ void decode_sub8_f32(const uint8_t* row, int64_t k0, float (&out)[8]) {
    const int64_t gi_in_row = k0 >> 5;
    const int l0 = (int) (k0 & 24);
    if constexpr (TYPE == 8) {
        const uint8_t* b = row + (size_t) gi_in_row * 34;
        const float d = h2f_bytes(b);
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) (int8_t) b[2 + l0 + k] * d;
    } else if constexpr (TYPE == 12) {
        const uint8_t* b = row + (size_t) (gi_in_row / 8) * 144;
        const int gi = (int) (gi_in_row & 7), j64 = gi >> 1, hi = gi & 1;
        const float d = h2f_bytes(b), dmin = h2f_bytes(b + 2);
        int sc, m;
        scale_min_k4_fp8(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* q = b + 16 + 32 * j64 + l0;
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = d1 * (float) (hi ? (q[k] >> 4) : (q[k] & 0xF)) - m1;
    } else if constexpr (TYPE == 13) {
        const uint8_t* b = row + (size_t) (gi_in_row / 8) * 176;
        const int gi = (int) (gi_in_row & 7), j64 = gi >> 1, hi = gi & 1;
        const float d = h2f_bytes(b), dmin = h2f_bytes(b + 2);
        int sc, m;
        scale_min_k4_fp8(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* qh = b + 16 + l0;
        const uint8_t* ql = b + 48 + 32 * j64 + l0;
        const uint8_t u = (uint8_t) (1u << (2 * j64 + hi));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int nib = hi ? (ql[k] >> 4) : (ql[k] & 0xF);
            out[k] = d1 * (float) (nib + ((qh[k] & u) ? 16 : 0)) - m1;
        }
    }
}

// Coalesced L1-resident per-row GGUF -> FP8 E4M3 dequantizer (128 threads = 4 warps per weight row, 2 rows/CTA).
// Supports single-matrix (`W2 == nullptr`) or vertically concatenated `[W1; W2]` when `TYPE == TYPE2`.
template <int TYPE>
__global__ void __launch_bounds__(256) dequant_w_e4m3_kernel(const uint8_t* __restrict__ W1, int64_t N1,
                                                             const uint8_t* __restrict__ W2, int64_t N_total, int64_t K,
                                                             int64_t row_bytes, uint8_t* __restrict__ W8,
                                                             float* __restrict__ sw) {
    __shared__ float smax[2][4];
    const int row_local = threadIdx.x >> 7;
    const int tid = threadIdx.x & 127;
    const int warp = tid >> 5, lane = tid & 31;
    const int64_t r = (int64_t) blockIdx.x * 2 + row_local;
    const uint8_t* src_row = nullptr;
    if (r < N_total) {
        src_row = (r < N1) ? (W1 + r * row_bytes) : (W2 + (r - N1) * row_bytes);
    }
    float amax = 0.0f;
    if (src_row != nullptr) {
        for (int64_t k = tid * 8; k < K; k += 1024) {
            float f[8];
            decode_sub8_f32<TYPE>(src_row, k, f);
#pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(f[j]));
        }
    }
    amax = fp8_warp_max(amax);
    if (lane == 0) smax[row_local][warp] = amax;
    __syncthreads();
    amax = fmaxf(fmaxf(smax[row_local][0], smax[row_local][1]), fmaxf(smax[row_local][2], smax[row_local][3]));
    if (src_row != nullptr) {
        const float scale = amax > 0.0f ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = amax > 0.0f ? (448.0f / amax) : 0.0f;
        if (tid == 0) sw[r] = scale;
        uint8_t* dst = W8 + r * K;
        for (int64_t k = tid * 8; k < K; k += 1024) {
            float f[8];
            decode_sub8_f32<TYPE>(src_row, k, f);
#pragma unroll
            for (int j = 0; j < 8; ++j) f[j] *= inv;
            const uint32_t w0 = (uint32_t) f32x2_to_e4m3x2(f[0], f[1]) | ((uint32_t) f32x2_to_e4m3x2(f[2], f[3]) << 16);
            const uint32_t w1 = (uint32_t) f32x2_to_e4m3x2(f[4], f[5]) | ((uint32_t) f32x2_to_e4m3x2(f[6], f[7]) << 16);
            *reinterpret_cast<uint2*>(dst + k) = make_uint2(w0, w1);
        }
    }
}

// Coalesced Hc8 pair `[W1; W2]` -> padded FP8 E4M3 (`[N_pad, K]`), zeroing any padding rows `[N1 + N2, N_pad)`.
__global__ void __launch_bounds__(256) dequant_hc8_pair_e4m3_kernel(const int8_t* __restrict__ q1,
                                                                    const uint16_t* __restrict__ s1, int srow1,
                                                                    int64_t N1, const int8_t* __restrict__ q2,
                                                                    const uint16_t* __restrict__ s2, int srow2,
                                                                    int64_t N2, int64_t N_pad, int64_t K,
                                                                    uint8_t* __restrict__ W8, float* __restrict__ sw) {
    __shared__ float smax[2][4];
    const int row_local = threadIdx.x >> 7;
    const int tid = threadIdx.x & 127;
    const int warp = tid >> 5, lane = tid & 31;
    const int64_t r = (int64_t) blockIdx.x * 2 + row_local;
    const int8_t* qr = nullptr;
    const uint16_t* sr = nullptr;
    if (r < N1) {
        qr = q1 + r * K;
        sr = s1 + r * srow1;
    } else if (r < N1 + N2) {
        qr = q2 + (r - N1) * K;
        sr = s2 + (r - N1) * srow2;
    }
    float amax = 0.0f;
    if (qr != nullptr) {
        for (int64_t k = tid * 8; k < K; k += 1024) {
            const float sc = __half2float(__ushort_as_half(sr[k >> 5]));
            const uint2 qw = *reinterpret_cast<const uint2*>(qr + k);
            int max_i = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int v = (int) (int8_t) ((j < 4 ? qw.x : qw.y) >> (8 * (j & 3)));
                const int av = v < 0 ? -v : v;
                if (av > max_i) max_i = av;
            }
            amax = fmaxf(amax, (float) max_i * fabsf(sc));
        }
    }
    amax = fp8_warp_max(amax);
    if (lane == 0) smax[row_local][warp] = amax;
    __syncthreads();
    amax = fmaxf(fmaxf(smax[row_local][0], smax[row_local][1]), fmaxf(smax[row_local][2], smax[row_local][3]));
    if (r < N_pad) {
        uint8_t* dst = W8 + r * K;
        if (qr == nullptr) {
            if (tid == 0) sw[r] = 0.0f;
            for (int64_t k = tid * 8; k < K; k += 1024) *reinterpret_cast<uint2*>(dst + k) = make_uint2(0u, 0u);
        } else {
            const float scale = amax > 0.0f ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv = amax > 0.0f ? (448.0f / amax) : 0.0f;
            if (tid == 0) sw[r] = scale;
            for (int64_t k = tid * 8; k < K; k += 1024) {
                const float mul = __half2float(__ushort_as_half(sr[k >> 5])) * inv;
                const uint2 qw = *reinterpret_cast<const uint2*>(qr + k);
                float f[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int v = (int) (int8_t) ((j < 4 ? qw.x : qw.y) >> (8 * (j & 3)));
                    f[j] = (float) v * mul;
                }
                const uint32_t w0 =
                    (uint32_t) f32x2_to_e4m3x2(f[0], f[1]) | ((uint32_t) f32x2_to_e4m3x2(f[2], f[3]) << 16);
                const uint32_t w1 =
                    (uint32_t) f32x2_to_e4m3x2(f[4], f[5]) | ((uint32_t) f32x2_to_e4m3x2(f[6], f[7]) << 16);
                *reinterpret_cast<uint2*>(dst + k) = make_uint2(w0, w1);
            }
        }
    }
}

__global__ void __launch_bounds__(256) fp8_scale_epilogue_f4_kernel(float* __restrict__ Y, int64_t ldy,
                                                                    const float* __restrict__ sw,
                                                                    const float* __restrict__ sx, int64_t T,
                                                                    int64_t n4) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * n4) return;
    const int64_t t = idx / n4, c4 = idx % n4;
    const float sxt = sx[t];
    const float4 sw4 = reinterpret_cast<const float4*>(sw)[c4];
    float4* row4 = reinterpret_cast<float4*>(Y + t * ldy);
    float4 y4 = row4[c4];
    y4.x *= sxt * sw4.x;
    y4.y *= sxt * sw4.y;
    y4.z *= sxt * sw4.z;
    y4.w *= sxt * sw4.w;
    row4[c4] = y4;
}

__global__ void __launch_bounds__(256) fp8_scale_epilogue_scalar_kernel(float* __restrict__ Y, int64_t ldy,
                                                                        const float* __restrict__ sw,
                                                                        const float* __restrict__ sx, int64_t T,
                                                                        int64_t N) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * N) return;
    const int64_t t = idx / N, n = idx % N;
    Y[t * ldy + n] *= sx[t] * sw[n];
}

int ggml_fp8_row_bytes(int type, int64_t K) noexcept {
    if (type == 8 && K % 32 == 0) return (int) (K / 32 * 34);
    if (type == 12 && K % 256 == 0) return (int) (K / 256 * 144);
    if (type == 13 && K % 256 == 0) return (int) (K / 256 * 176);
    return 0;
}

// Cached cublasLt FP8 E4M3 plan per (dev, T, N, K, ldy, ws_bytes).
struct Fp8Plan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr, d = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool fused_scale = false;
    bool ok = false;
};
std::mutex g_fp8_mu;
std::map<std::tuple<int, int64_t, int64_t, int64_t, int64_t, size_t>, Fp8Plan> g_fp8_plans;

Fp8Plan& get_fp8_plan_locked(int dev, cublasLtHandle_t lt, int64_t T, int64_t N, int64_t K, int64_t ldy, size_t ws,
                             const void* dummy_scale_dev) {
    Fp8Plan& p = g_fp8_plans[std::make_tuple(dev, T, N, K, ldy, ws)];
    if (p.op != nullptr) return p;

    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    auto try_build = [&](bool outer_vec, cudaDataType_t c_type) -> bool {
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr, ld = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        bool ok = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) ==
                      CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) ==
                      CUBLAS_STATUS_SUCCESS;
        if (ok && outer_vec) {
            const int32_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
            ok = dummy_scale_dev != nullptr &&
                 cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof smode) ==
                     CUBLAS_STATUS_SUCCESS &&
                 cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof smode) ==
                     CUBLAS_STATUS_SUCCESS &&
                 cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_scale_dev,
                                                sizeof dummy_scale_dev) == CUBLAS_STATUS_SUCCESS &&
                 cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_scale_dev,
                                                sizeof dummy_scale_dev) == CUBLAS_STATUS_SUCCESS;
        }
        ok = ok &&
             cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, (uint64_t) K, (uint64_t) N, K) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, (uint64_t) K, (uint64_t) T, K) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatrixLayoutCreate(&lc, c_type, (uint64_t) N, (uint64_t) T, ldy) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatrixLayoutCreate(&ld, CUDA_R_32F, (uint64_t) N, (uint64_t) T, ldy) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) ==
                 CUBLAS_STATUS_SUCCESS;
        cublasLtMatmulHeuristicResult_t r{};
        int got = 0;
        ok = ok &&
             cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, ld, pref, 1, &r, &got) == CUBLAS_STATUS_SUCCESS &&
             got > 0 && r.state == CUBLAS_STATUS_SUCCESS;
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (ok) {
            p.op = op;
            p.a = la;
            p.b = lb;
            p.c = lc;
            p.d = ld;
            p.algo = r.algo;
            p.fused_scale = outer_vec;
            p.ok = true;
            return true;
        }
        if (ld) cublasLtMatrixLayoutDestroy(ld);
        if (lc) cublasLtMatrixLayoutDestroy(lc);
        if (lb) cublasLtMatrixLayoutDestroy(lb);
        if (la) cublasLtMatrixLayoutDestroy(la);
        if (op) cublasLtMatmulDescDestroy(op);
        return false;
    };

    if (try_build(true, CUDA_R_32F) || try_build(true, CUDA_R_16BF) || try_build(false, CUDA_R_32F) ||
        try_build(false, CUDA_R_16BF)) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            basalt::log::info("basalt", "prefill gemm: sm_89+ FP8 E4M3 cublasLt active (mode=%d, scale=%s)",
                              fp8_prefill_mode(), p.fused_scale ? "fused-outer-vec" : "epilogue");
        }
    } else {
        (void) cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        p.ok = false;
    }
    (void) cudaGetLastError();
    return p;
}

// One handle made ahead of time per device, taken by the first Gemm that starts there.
cublasHandle_t g_prepared[16] = {};
bool g_cublas_warmed[16] = {};

void warm_cublas_once(int dev, int cc, cublasHandle_t h, cublasLtHandle_t fp8_lt, void* workspace, size_t ws_bytes,
                      cudaStream_t s) {
    if (dev < 0 || dev >= 16 || g_cublas_warmed[dev] || workspace == nullptr || ws_bytes < (128u << 10)) return;
    g_cublas_warmed[dev] = true;
    uint8_t* base = (uint8_t*) workspace;
    (void) cudaMemsetAsync(base, 0, 65536, s);
    const uint16_t* dA = (const uint16_t*) base;
    const uint16_t* dB = (const uint16_t*) (base + 8192);
    float* dC = (float*) (base + 16384);
    const float* dS = (const float*) (base + 32768);
    void* sub_ws = base + 65536;
    const size_t sub_ws_bytes = ws_bytes - 65536;
    (void) cublasSetWorkspace(h, sub_ws, sub_ws_bytes);
    const float alpha = 1.0f, beta = 0.0f;
    (void) cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &alpha, dA, CUDA_R_16BF, 16, dB, CUDA_R_16BF, 16,
                        &beta, dC, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    (void) cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &alpha, dA, CUDA_R_16F, 16, dB, CUDA_R_16F, 16,
                        &beta, dC, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (cc >= 89 && fp8_lt != nullptr && fp8_prefill_mode() > 0) {
        std::lock_guard<std::mutex> lk(g_fp8_mu);
        Fp8Plan& p = get_fp8_plan_locked(dev, fp8_lt, 64, 64, 64, 64, sub_ws_bytes, dS);
        if (p.ok) {
            if (p.fused_scale) {
                (void) cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dS, sizeof dS);
                (void) cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dS, sizeof dS);
            }
            (void) cublasLtMatmul(fp8_lt, p.op, &alpha, base, p.a, base + 8192, p.b, &beta, dC, p.c, dC, p.d, &p.algo,
                                  sub_ws, sub_ws_bytes, s);
        }
    }
    (void) cublasSetWorkspace(h, workspace, ws_bytes);
}

// Under --diag-main-card-bits, the main card's algorithm for a product, as its cublasLt heuristic picks it within the workspace: the one
// cublasGemmEx runs there (bit-identical to it).  Shared by every stage's Gemm, made once per product shape.
struct MainAlgo {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool ok = false;
};
std::mutex g_main_mu;
cublasLtHandle_t g_main_lt = nullptr;   // made on the main card (CUDA 0): its heuristic
std::map<std::tuple<int, int64_t, int64_t, int64_t, int64_t, size_t>, MainAlgo> g_main_algos;

const MainAlgo& main_algo(int type, int64_t T, int64_t N, int64_t K, int64_t ldy, size_t ws) {
    std::lock_guard<std::mutex> lk(g_main_mu);
    MainAlgo& m = g_main_algos[std::make_tuple(type, T, N, K, ldy, ws)];
    if (m.op != nullptr) return m;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(0);
    if (g_main_lt == nullptr && cublasLtCreate(&g_main_lt) != CUBLAS_STATUS_SUCCESS) g_main_lt = nullptr;
    const cudaDataType_t dt = (cudaDataType_t) type;
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    bool ok = cublasLtMatmulDescCreate(&m.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(m.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(m.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&m.a, dt, (uint64_t) K, (uint64_t) N, K) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&m.b, dt, (uint64_t) K, (uint64_t) T, K) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&m.c, CUDA_R_32F, (uint64_t) N, (uint64_t) T, ldy) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulPreference_t pref = nullptr;
    ok = ok && g_main_lt != nullptr && cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) ==
             CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t r{};
    int got = 0;
    ok = ok && cublasLtMatmulAlgoGetHeuristic(g_main_lt, m.op, m.a, m.b, m.c, m.c, pref, 1, &r, &got) == CUBLAS_STATUS_SUCCESS &&
         got > 0 && r.state == CUBLAS_STATUS_SUCCESS;
    if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
    if (ok) m.algo = r.algo;
    m.ok = ok;
    if (!ok) basalt::log::warn("basalt", "prefill gemm: no main-card algorithm for a %lld x %lld x %lld product: this card's "
                               "own (its bits may differ from the main card's)", (long long) T, (long long) N, (long long) K);
    cudaSetDevice(cur);
    (void) cudaGetLastError();
    return m;
}

int query_cc(int dev) noexcept {
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return maj * 10 + min;
}

}  // namespace

bool Gemm::prepare_handle(std::string& err) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || g_prepared[dev] != nullptr) return true;
    if (const cublasStatus_t s = cublasCreate(&g_prepared[dev]); s != CUBLAS_STATUS_SUCCESS) {
        g_prepared[dev] = nullptr;
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    return true;
}

Gemm::~Gemm() {
    const core::OnDevice od(device_);
    if (handle_) cublasDestroy((cublasHandle_t) handle_);
    if (lt_) cublasLtDestroy((cublasLtHandle_t) lt_);
    if (fp8_lt_) cublasLtDestroy((cublasLtHandle_t) fp8_lt_);
    if (fp8_aux_) cudaFree(fp8_aux_);
    if (!external_) {
        if (scratch_) cudaFree(scratch_);
        if (workspace_) cudaFree(workspace_);
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    cublasHandle_t h = nullptr;
    int dev = 0;
    cudaGetDevice(&dev);
    device_ = dev;
    cc_ = query_cc(dev);
    if (dev >= 0 && dev < 16 && g_prepared[dev] != nullptr) {
        h = g_prepared[dev];
        g_prepared[dev] = nullptr;
    } else if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    note(cublasSetWorkspace(h, workspace_, ws_bytes), "cublasSetWorkspace");
    if (dev != 0 && basalt::core::diagnostics().main_card_bits) note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    if (cc_ >= 89 && fp8_prefill_mode() > 0) {
        if (cublasLtCreate((cublasLtHandle_t*) &fp8_lt_) != CUBLAS_STATUS_SUCCESS) fp8_lt_ = nullptr;
        const size_t aux_b = 4u << 20;
        if (cudaMalloc(&fp8_aux_, aux_b) == cudaSuccess) fp8_aux_bytes_ = aux_b;
        else (void) cudaGetLastError();
    }
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    warm_cublas_once(dev, cc_, h, (cublasLtHandle_t) fp8_lt_, workspace_, ws_bytes, (cudaStream_t) stream);
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    reset_act_cache();
    return true;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    reset_act_cache();
    cublasSetWorkspace((cublasHandle_t) handle_, workspace_, ws_bytes);
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    // every failure names the call and the real status, so "no VRAM" can be told from a broken install
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) device_ = dev;
    cc_ = query_cc(dev);
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    // A fixed workspace so the handle never allocates on the way (and graphs could capture it later).
    const size_t ws = 32u << 20;
    if (const cudaError_t e = cudaMalloc(&workspace_, ws); e != cudaSuccess) {
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    note(cublasSetWorkspace(h, workspace_, ws), "cublasSetWorkspace");
    ws_bytes_ = ws;
    if (dev != 0 && basalt::core::diagnostics().main_card_bits) note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    if (cc_ >= 89 && fp8_prefill_mode() > 0) {
        if (cublasLtCreate((cublasLtHandle_t*) &fp8_lt_) != CUBLAS_STATUS_SUCCESS) fp8_lt_ = nullptr;
        const size_t aux_b = 4u << 20;
        if (cudaMalloc(&fp8_aux_, aux_b) == cudaSuccess) fp8_aux_bytes_ = aux_b;
        else (void) cudaGetLastError();
    }
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    warm_cublas_once(dev, cc_, h, (cublasLtHandle_t) fp8_lt_, workspace_, ws, (cudaStream_t) stream);
    if (scratch_elems > 0) {
        if (const cudaError_t e = cudaMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != cudaSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    reset_act_cache();
    return true;
}

bool Gemm::prepare_act_fp8(const uint16_t* X, int64_t T, int64_t K, bool is_bf16, uint8_t* x8_dst, float* sx_dst) {
    if (((uintptr_t) X & 15u) != 0 || ((uintptr_t) x8_dst & 15u) != 0 || K < 32 || (K & 31) != 0) return false;
    const unsigned grid = (unsigned) ((T + 1) / 2);
    cudaStream_t st = (cudaStream_t) stream_;
    if (is_bf16) {
        if (K == 512) quant_act_fast_kernel<true, 512><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else if (K == 2048) quant_act_fast_kernel<true, 2048><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else if (K == 4096) quant_act_fast_kernel<true, 4096><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else if (K == 8192) quant_act_fast_kernel<true, 8192><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else quant_act_gen_kernel<true><<<grid, 256, 0, st>>>(X, T, K, x8_dst, sx_dst);
    } else {
        if (K == 512) quant_act_fast_kernel<false, 512><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else if (K == 2048) quant_act_fast_kernel<false, 2048><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else if (K == 4096) quant_act_fast_kernel<false, 4096><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else if (K == 8192) quant_act_fast_kernel<false, 8192><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else quant_act_gen_kernel<false><<<grid, 256, 0, st>>>(X, T, K, x8_dst, sx_dst);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool Gemm::fp8_matmul(const void* W8, const float* sw, const void* X8, const float* sx, float* Y, int64_t T, int64_t N,
                      int64_t K, int64_t ldy) {
    if (fp8_lt_ == nullptr || workspace_ == nullptr || ((uintptr_t) W8 & 15u) != 0 || ((uintptr_t) X8 & 15u) != 0 ||
        ((uintptr_t) Y & 15u) != 0)
        return false;
    cudaStream_t st = (cudaStream_t) stream_;
    bool fused = false;
    {
        std::lock_guard<std::mutex> lk(g_fp8_mu);
        Fp8Plan& p = get_fp8_plan_locked(device_, (cublasLtHandle_t) fp8_lt_, T, N, K, ldy, ws_bytes_, sw);
        if (!p.ok) return false;
        fused = p.fused_scale;
        if (fused) {
            if (cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sw, sizeof sw) !=
                    CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sx, sizeof sx) !=
                    CUBLAS_STATUS_SUCCESS)
                return false;
        }
        const float alpha = 1.0f, beta = 0.0f;
        if (cublasLtMatmul((cublasLtHandle_t) fp8_lt_, p.op, &alpha, W8, p.a, X8, p.b, &beta, Y, p.c, Y, p.d, &p.algo,
                           workspace_, ws_bytes_, st) != CUBLAS_STATUS_SUCCESS)
            return false;
    }
    if (!fused) {
        if ((N & 3) == 0 && (ldy & 3) == 0 && ((uintptr_t) sw & 15u) == 0) {
            const int64_t n4 = N / 4;
            const unsigned blocks = (unsigned) ((T * n4 + 255) / 256);
            fp8_scale_epilogue_f4_kernel<<<blocks, 256, 0, st>>>(Y, ldy, sw, sx, T, n4);
        } else {
            const unsigned blocks = (unsigned) ((T * N + 255) / 256);
            fp8_scale_epilogue_scalar_kernel<<<blocks, 256, 0, st>>>(Y, ldy, sw, sx, T, N);
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    product(CUDA_R_16BF, X, W, Y, T, N, K, ldy, beta, "cublasGemmEx");
}

void Gemm::product(int type, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                   float beta, const char* what) {
    const float alpha = 1.0f;
    if (lt_ != nullptr) {   // --diag-main-card-bits, off the main card: the main card's algorithm
        const MainAlgo& m = main_algo(type, T, N, K, ldy, ws_bytes_);
        if (m.ok) {
            ck(cublasLtMatmul((cublasLtHandle_t) lt_, m.op, &alpha, W, m.a, X, m.b, &beta, Y, m.c, Y, m.c, &m.algo, workspace_,
                              ws_bytes_, (cudaStream_t) stream_),
               "cublasLtMatmul");
            return;
        }
    }
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    (cudaDataType_t) type, (int) K, X, (cudaDataType_t) type, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       what);
}

void Gemm::bf16_w(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    basalt::kernels::Hc8View v;
    if (basalt::kernels::hc8_view(W, v) && v.owned) {
        if (v.rows != N || v.cols != K) {
            basalt::log::error("basalt", "prefill gemm: an 8-bit copy is %d x %d, the product wants %lld x %lld", v.rows,
                         v.cols, (long long) N, (long long) K);
            std::exit(1);
        }
        if (ldy <= 0) ldy = N;
        const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
        if (rows <= 0 || scratch_ == nullptr) {
            basalt::log::error("basalt", "prefill gemm: no scratch for an 8-bit matrix (K=%lld)", (long long) K);
            std::exit(1);
        }
        reset_act_cache();
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min<int64_t>(rows, N - r0);
            basalt::kernels::hc8_dequant_bf16(v, r0, n, scratch_, stream_);
            bf16(X, scratch_, Y + r0, T, n, K, ldy);
        }
        return;
    }
    bf16(X, W, Y, T, N, K, ldy);
}

bool Gemm::bf16_w2(const uint16_t* X, const uint16_t* W1, int64_t N1, const uint16_t* W2, int64_t N2, float* Y,
                   int64_t T, int64_t K, int64_t ldy) {
    if (T <= 0 || N1 <= 0 || N2 <= 0 || scratch_ == nullptr) return false;
    const int64_t stride_y = ldy > 0 ? ldy : (N1 + N2);

    // Optional sm_89+ FP8 E4M3 path for large Hc8 pairs (`BASALT_QWEN4_PREFILL_FP8=2`, e.g. [w_down; w_inject]).
    if (cc_ >= 89 && fp8_lt_ != nullptr && fp8_prefill_mode() >= 2 && T >= 128 && (K & 31) == 0 && K >= 2048) {
        const int64_t N_pad = (N1 + N2 + 15) & ~int64_t{15};
        basalt::kernels::Hc8View v1, v2;
        if (stride_y >= N_pad && (stride_y & 3) == 0 && basalt::kernels::hc8_view(W1, v1) && v1.owned &&
            basalt::kernels::hc8_view(W2, v2) && v2.owned && v1.rows == N1 && v1.cols == K && v2.rows == N2 &&
            v2.cols == K) {
            const size_t cap = (size_t) scratch_elems_ * 2;
            const size_t x8_b = al256((size_t) T * (size_t) K);
            const size_t sx_b = al256((size_t) T * sizeof(float));
            const size_t w8_b = al256((size_t) N_pad * (size_t) K);
            const size_t sw_b = al256((size_t) N_pad * sizeof(float));
            uint8_t *w8 = nullptr, *x8 = nullptr;
            float *sw = nullptr, *sx = nullptr;
            if (w8_b + sw_b + x8_b + sx_b <= cap) {
                uint8_t* raw = (uint8_t*) scratch_;
                w8 = raw;
                sw = (float*) (raw + w8_b);
                sx = (float*) (raw + cap - sx_b);
                x8 = raw + cap - sx_b - x8_b;
            } else if (x8_b <= cap && fp8_aux_ != nullptr && w8_b + sw_b + sx_b <= fp8_aux_bytes_) {
                x8 = (uint8_t*) scratch_;
                uint8_t* aux = (uint8_t*) fp8_aux_;
                w8 = aux;
                sw = (float*) (aux + w8_b);
                sx = (float*) (aux + w8_b + sw_b);
            }
            if (w8 != nullptr) {
                reset_act_cache();
                const unsigned w_grid = (unsigned) ((N_pad + 1) / 2);
                dequant_hc8_pair_e4m3_kernel<<<w_grid, 256, 0, (cudaStream_t) stream_>>>(
                    v1.q, v1.s, v1.srow, N1, v2.q, v2.s, v2.srow, N2, N_pad, K, w8, sw);
                if (cudaGetLastError() == cudaSuccess && prepare_act_fp8(X, T, K, true, x8, sx) &&
                    fp8_matmul(w8, sw, x8, sx, Y, T, N_pad, K, stride_y)) {
                    return true;
                }
                (void) cudaGetLastError();
            }
        }
    }

    if ((N1 + N2) * K > scratch_elems_) return false;
    const size_t cap = (size_t) scratch_elems_ * 2;
    const size_t used_b = (size_t) (N1 + N2) * (size_t) K * sizeof(uint16_t);
    if (act_x_ != nullptr) {
        const size_t cached_b = al256((size_t) act_T_ * (size_t) act_K_) + al256((size_t) act_T_ * sizeof(float));
        if (used_b + cached_b > cap) reset_act_cache();
    }
    auto stage_w = [&](const uint16_t* W, int64_t rows, uint16_t* dst) -> bool {
        basalt::kernels::Hc8View v;
        if (basalt::kernels::hc8_view(W, v) && v.owned) {
            if (v.rows != rows || v.cols != K) return false;
            basalt::kernels::hc8_dequant_bf16(v, 0, rows, dst, stream_);
            return true;
        }
        return cudaMemcpyAsync(dst, W, (size_t) rows * (size_t) K * sizeof(uint16_t), cudaMemcpyDeviceToDevice,
                               (cudaStream_t) stream_) == cudaSuccess;
    };
    if (!stage_w(W1, N1, scratch_) || !stage_w(W2, N2, scratch_ + N1 * K)) return false;
    bf16(X, scratch_, Y, T, N1 + N2, K, stride_y);
    return true;
}

const uint16_t* Gemm::bf16_rows(const uint16_t* W, int64_t N, int64_t K) {
    basalt::kernels::Hc8View v;
    if (!basalt::kernels::hc8_view(W, v) || !v.owned) return W;
    if (v.rows != N || v.cols != K || scratch_ == nullptr || N * K > scratch_elems_) return nullptr;
    reset_act_cache();
    basalt::kernels::hc8_dequant_bf16(v, 0, N, scratch_, stream_);
    return scratch_;
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    product(CUDA_R_16F, X, W, Y, T, N, K, ldy, beta, "cublasGemmEx f16");
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta) {
    if (T <= 0 || N <= 0) return;
    const int64_t stride_y = ldy > 0 ? ldy : N;

    const int fmode = fp8_prefill_mode();
    const bool shape_wins_fp8 = fmode >= 2 || (K >= N && N >= 1024);
    if (cc_ >= 89 && fp8_lt_ != nullptr && fmode >= 1 && shape_wins_fp8 && lt_ == nullptr && beta == 0.0f && T >= 64 &&
        (N & 15) == 0 && scratch_ != nullptr) {
        const int rb = ggml_fp8_row_bytes(ggml_type, K);
        const size_t cap = (size_t) scratch_elems_ * 2;
        const size_t w8_b = al256((size_t) N * (size_t) K);
        const size_t sw_b = al256((size_t) N * sizeof(float));
        const size_t x8_b = al256((size_t) T * (size_t) K);
        const size_t sx_b = al256((size_t) T * sizeof(float));
        if (rb > 0 && w8_b + sw_b + x8_b + sx_b <= cap) {
            uint8_t* raw = (uint8_t*) scratch_;
            uint8_t* w8 = raw;
            float* sw = (float*) (raw + w8_b);
            float* sx = (float*) (raw + cap - sx_b);
            uint8_t* x8 = raw + cap - sx_b - x8_b;
            const unsigned w_grid = (unsigned) ((N + 1) / 2);
            cudaStream_t st = (cudaStream_t) stream_;
            if (ggml_type == 8)
                dequant_w_e4m3_kernel<8><<<w_grid, 256, 0, st>>>((const uint8_t*) W_blocks, N, nullptr, N, K, rb, w8, sw);
            else if (ggml_type == 12)
                dequant_w_e4m3_kernel<12><<<w_grid, 256, 0, st>>>((const uint8_t*) W_blocks, N, nullptr, N, K, rb, w8, sw);
            else
                dequant_w_e4m3_kernel<13><<<w_grid, 256, 0, st>>>((const uint8_t*) W_blocks, N, nullptr, N, K, rb, w8, sw);

            bool act_ok = (act_x_ == X && act_T_ == T && act_K_ == K && !act_bf16_);
            if (!act_ok) {
                act_ok = prepare_act_fp8(X, T, K, false, x8, sx);
                if (act_ok) {
                    act_x_ = X;
                    act_T_ = T;
                    act_K_ = K;
                    act_bf16_ = false;
                }
            }
            if (cudaGetLastError() == cudaSuccess && act_ok && fp8_matmul(w8, sw, x8, sx, Y, T, N, K, stride_y)) return;
            reset_act_cache();
            (void) cudaGetLastError();
        }
    }

    reset_act_cache();
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) { basalt::log::error("basalt", "prefill gemm: scratch too small for K=%lld", (long long) K); std::exit(1); }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            basalt::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, stride_y, beta);
        }
        return;
    }
    basalt::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16(X, scratch_, Y, T, N, K, stride_y, beta);
}

bool Gemm::native2(const uint16_t* X, int type1, const void* W1, int64_t N1, int type2, const void* W2, int64_t N2,
                   float* Y, int64_t T, int64_t K, int64_t ldy) {
    if (T <= 0 || N1 <= 0 || N2 <= 0 || scratch_ == nullptr) return false;
    const int64_t N_tot = N1 + N2;
    const int64_t stride_y = ldy > 0 ? ldy : N_tot;

    const int fmode = fp8_prefill_mode();
    const bool shape_wins_fp8 = fmode >= 2 || (K >= N_tot && N_tot >= 1024);
    if (cc_ >= 89 && fp8_lt_ != nullptr && fmode >= 1 && shape_wins_fp8 && lt_ == nullptr && type1 == type2 && T >= 64 &&
        (N_tot & 15) == 0) {
        const int rb = ggml_fp8_row_bytes(type1, K);
        const size_t cap = (size_t) scratch_elems_ * 2;
        const size_t w8_b = al256((size_t) N_tot * (size_t) K);
        const size_t sw_b = al256((size_t) N_tot * sizeof(float));
        const size_t x8_b = al256((size_t) T * (size_t) K);
        const size_t sx_b = al256((size_t) T * sizeof(float));
        if (rb > 0 && w8_b + sw_b + x8_b + sx_b <= cap) {
            uint8_t* raw = (uint8_t*) scratch_;
            uint8_t* w8 = raw;
            float* sw = (float*) (raw + w8_b);
            float* sx = (float*) (raw + cap - sx_b);
            uint8_t* x8 = raw + cap - sx_b - x8_b;
            const unsigned w_grid = (unsigned) ((N_tot + 1) / 2);
            cudaStream_t st = (cudaStream_t) stream_;
            if (type1 == 8)
                dequant_w_e4m3_kernel<8><<<w_grid, 256, 0, st>>>((const uint8_t*) W1, N1, (const uint8_t*) W2, N_tot, K, rb, w8, sw);
            else if (type1 == 12)
                dequant_w_e4m3_kernel<12><<<w_grid, 256, 0, st>>>((const uint8_t*) W1, N1, (const uint8_t*) W2, N_tot, K, rb, w8, sw);
            else
                dequant_w_e4m3_kernel<13><<<w_grid, 256, 0, st>>>((const uint8_t*) W1, N1, (const uint8_t*) W2, N_tot, K, rb, w8, sw);

            bool act_ok = (act_x_ == X && act_T_ == T && act_K_ == K && !act_bf16_);
            if (!act_ok) {
                act_ok = prepare_act_fp8(X, T, K, false, x8, sx);
                if (act_ok) {
                    act_x_ = X;
                    act_T_ = T;
                    act_K_ = K;
                    act_bf16_ = false;
                }
            }
            if (cudaGetLastError() == cudaSuccess && act_ok && fp8_matmul(w8, sw, x8, sx, Y, T, N_tot, K, stride_y))
                return true;
            reset_act_cache();
            (void) cudaGetLastError();
        }
    }

    if (N_tot * K > scratch_elems_) return false;
    reset_act_cache();
    basalt::kernels::dequant_f16(type1, W1, 0, N1, K, scratch_, stream_);
    basalt::kernels::dequant_f16(type2, W2, 0, N2, K, scratch_ + N1 * K, stream_);
    f16(X, scratch_, Y, T, N_tot, K, stride_y);
    return true;
}

}  // namespace basalt::prefill
