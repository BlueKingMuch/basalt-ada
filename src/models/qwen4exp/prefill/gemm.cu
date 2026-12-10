#include <vector>
// src/models/qwen4exp/prefill/gemm.cu - see include/basalt/models/qwen4exp/prefill/gemm.hpp.
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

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
#include <future>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <tuple>
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"


namespace basalt::prefill {
namespace {

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        basalt::log::error("basalt", "prefill gemm: %s: cuBLAS status %d", what, (int) s);
        std::exit(1);
    }
}

// A setup call whose failure the engine survives (the handle keeps its defaults), but says so.
void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) basalt::log::warn("basalt", "prefill gemm: %s: cuBLAS status %d (continuing)", what, (int) s);
}

constexpr size_t al256(size_t v) noexcept { return (v + 255u) & ~size_t{255}; }

int fp8_prefill_mode(int cc) noexcept {
    static const int env_mode = [] {
        if (const char* v = std::getenv("BASALT_QWEN4_PREFILL_FP8")) return std::atoi(v);
        return -1;
    }();
    if (env_mode >= 0) return env_mode;
    return cc == 89 ? 1 : 0;   // default on Ada sm_89: FP8 E4M3 dense native projections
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
        if constexpr (PER % 16 != 0) {
            const uint2* r2 = reinterpret_cast<const uint2*>(row);
#pragma unroll
            for (int c = 0; c < PER / 4; ++c) {
                const uint2 u = r2[c];
                const uint16_t h[4] = {(uint16_t) u.x, (uint16_t) (u.x >> 16), (uint16_t) u.y, (uint16_t) (u.y >> 16)};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float f = bits_to_f32(h[j], IS_BF16);
                    vals[c * 4 + j] = f;
                    amax = fmaxf(amax, fabsf(f));
                }
            }
        } else {
            const uint4* r4 = reinterpret_cast<const uint4*>(row);
#pragma unroll
            for (int c = 0; c < PER / 8; ++c) {
                const uint4 u = r4[c];
                const uint16_t h[8] = {(uint16_t) u.x,         (uint16_t) (u.x >> 16), (uint16_t) u.y,
                                       (uint16_t) (u.y >> 16), (uint16_t) u.z,         (uint16_t) (u.z >> 16),
                                       (uint16_t) u.w,         (uint16_t) (u.w >> 16)};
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
        if constexpr (PER % 16 != 0) {
            uint32_t* d1 = reinterpret_cast<uint32_t*>(dst);
#pragma unroll
            for (int c = 0; c < PER / 4; ++c) {
                const int b = c * 4;
                const uint16_t p0 = f32x2_to_e4m3x2(vals[b + 0] * inv, vals[b + 1] * inv);
                const uint16_t p1 = f32x2_to_e4m3x2(vals[b + 2] * inv, vals[b + 3] * inv);
                d1[c] = (uint32_t) p0 | ((uint32_t) p1 << 16);
            }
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

__constant__ int8_t kv_iq4nl_fp8[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                          1,    13,   25,  38,  53,  69,  89,  113};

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
    } else if constexpr (TYPE == 14) {
        const uint8_t* b = row + (size_t) (gi_in_row / 8) * 210;
        const int gi = (int) (gi_in_row & 7), n = gi >> 2, qu = gi & 3;
        const uint8_t* ql = b + 64 * n + ((qu & 1) ? 32 : 0) + l0;
        const uint8_t* qh = b + 128 + 32 * n + l0;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
        const float ds = h2f_bytes(b + 208) * (float) sc[(l0 >> 4) + 2 * qu];
        const int ql_sh = (qu >= 2) ? 4 : 0;
        const int qh_sh = 2 * qu;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int q = ((ql[k] >> ql_sh) & 0xF) | (((qh[k] >> qh_sh) & 3) << 4);
            out[k] = ds * (float) (q - 32);
        }
    } else if constexpr (TYPE == 23) {
        const uint8_t* b = row + (size_t) (gi_in_row / 8) * 136;
        const int ib = (int) (gi_in_row & 7);
        const float d = h2f_bytes(b);
        const uint16_t scales_h = (uint16_t) (b[2] | (b[3] << 8));
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t* qs = b + 8 + 16 * ib + (l0 & 8);
        const bool hi = l0 >= 16;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint8_t byte = qs[k];
            out[k] = dl * (float) kv_iq4nl_fp8[hi ? (byte >> 4) : (byte & 0xF)];
        }
    }
}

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

int ggml_fp8_row_bytes(int type, int64_t K, int fmode = 1) noexcept {
    if (type == 8 && K % 32 == 0) return (int) (K / 32 * 34);
    if (type == 12 && K % 256 == 0) return (int) (K / 256 * 144);
    if (type == 13 && K % 256 == 0) return (int) (K / 256 * 176);
    if (fmode >= 3 && type == 14 && K % 256 == 0) return (int) (K / 256 * 210);
    if (fmode >= 3 && type == 23 && K % 256 == 0) return (int) (K / 256 * 136);
    return 0;
}

void launch_dequant_w_e4m3(int type, const void* W1, int64_t N1, const void* W2, int64_t N_tot, int64_t K, int rb,
                           uint8_t* w8, float* sw, cudaStream_t st) {
    const unsigned w_grid = (unsigned) ((N_tot + 1) / 2);
    const auto* p1 = static_cast<const uint8_t*>(W1);
    const auto* p2 = static_cast<const uint8_t*>(W2);
    switch (type) {
        case 8: dequant_w_e4m3_kernel<8><<<w_grid, 256, 0, st>>>(p1, N1, p2, N_tot, K, rb, w8, sw); break;
        case 12: dequant_w_e4m3_kernel<12><<<w_grid, 256, 0, st>>>(p1, N1, p2, N_tot, K, rb, w8, sw); break;
        case 13: dequant_w_e4m3_kernel<13><<<w_grid, 256, 0, st>>>(p1, N1, p2, N_tot, K, rb, w8, sw); break;
        case 14: dequant_w_e4m3_kernel<14><<<w_grid, 256, 0, st>>>(p1, N1, p2, N_tot, K, rb, w8, sw); break;
        case 23: dequant_w_e4m3_kernel<23><<<w_grid, 256, 0, st>>>(p1, N1, p2, N_tot, K, rb, w8, sw); break;
        default: break;
    }
}

struct Fp8Plan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr, d = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool fused_scale = false;
    bool ok = false;
};
std::mutex g_fp8_mu;
std::map<std::tuple<int, int64_t, int64_t, int64_t, int64_t, size_t>, Fp8Plan> g_fp8_plans;

Fp8Plan& get_fp8_plan_locked(int dev, int cc, cublasLtHandle_t lt, int64_t T, int64_t N, int64_t K, int64_t ldy,
                             size_t ws, const void* dummy_scale_dev) {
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
                              fp8_prefill_mode(cc), p.fused_scale ? "fused-outer-vec" : "epilogue");
        }
    } else {
        (void) cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        p.ok = false;
    }
    (void) cudaGetLastError();
    return p;
}

bool g_cublas_warmed[16] = {};

void warm_fp8_once(int dev, int cc, cublasLtHandle_t fp8_lt, void* workspace, size_t ws_bytes, cudaStream_t s) {
    if (dev < 0 || dev >= 16 || g_cublas_warmed[dev] || workspace == nullptr || ws_bytes < (128u << 10)) return;
    g_cublas_warmed[dev] = true;
    if (cc >= 89 && fp8_lt != nullptr && fp8_prefill_mode(cc) > 0) {
        uint8_t* base = (uint8_t*) workspace;
        (void) cudaMemsetAsync(base, 0, 65536, s);
        float* dC = (float*) (base + 16384);
        const float* dS = (const float*) (base + 32768);
        void* sub_ws = base + 65536;
        const size_t sub_ws_bytes = ws_bytes - 65536;
        const float alpha = 1.0f, beta = 0.0f;
        std::lock_guard<std::mutex> lk(g_fp8_mu);
        Fp8Plan& p = get_fp8_plan_locked(dev, cc, fp8_lt, 64, 64, 64, 64, sub_ws_bytes, dS);
        if (p.ok) {
            if (p.fused_scale) {
                (void) cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dS, sizeof dS);
                (void) cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dS, sizeof dS);
            }
            (void) cublasLtMatmul(fp8_lt, p.op, &alpha, base, p.a, base + 8192, p.b, &beta, dC, p.c, dC, p.d, &p.algo,
                                  sub_ws, sub_ws_bytes, s);
        }
    }
}



// ---------------------------------------------------------------- thin products
// Y[T, N] = X[T, K] . W[N, K]^T for N <= kThinMaxN (a GDN gate pair, a router, a one-row gate): one kernel of our own
// instead of cuBLAS, whose first launch of each shape's kernel costs milliseconds of host heuristics and a lazy module
// load inside the first prompt.  A block takes 64 tokens x 32 rows of W over the whole K in steps of 64 (cp.async, three
// stages), each warp 16 tokens x 32 rows on m16n8k16 (FP32 accumulate); W rows past N and tokens past T read zeros.
// The sum order depends on nothing but K, so every card gives the same bits.
constexpr int TH_BM = 64, TH_BN = 32, TH_BK = 64, TH_ST = 3;
constexpr int TH_SMEM = TH_ST * (TH_BM + TH_BN) * TH_BK * 2;
__device__ __forceinline__ int th_at(int row, int ch) { return row * TH_BK + ((ch ^ (row & 7)) << 3); }
__device__ __forceinline__ void th_cp16(void* smem, const void* gmem, bool valid) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void th_ldsm4(uint32_t (&r)[4], const void* smem) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
}
template <bool F16>
__device__ __forceinline__ void th_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (F16)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// up to three weight matrices over the same X in one launch: segment s covers x-tiles [tile0[s], tile0[s + 1])
struct ThinSegs {
    const uint16_t* W[3];
    float* Y[3];
    int N[3], tile0[4];
    int64_t ldy[3];
    int n;
};
template <bool F16>
__global__ void __launch_bounds__(128) thin_kernel(const uint16_t* __restrict__ X, const __grid_constant__ ThinSegs sg,
                                                   int T, int K, float beta) {
    int seg = 0;
    while (seg + 1 < sg.n && (int) blockIdx.x >= sg.tile0[seg + 1]) ++seg;
    const uint16_t* __restrict__ W = sg.W[seg];
    float* __restrict__ Y = sg.Y[seg];
    const int N = sg.N[seg];
    const int64_t ldy = sg.ldy[seg];
    extern __shared__ __align__(16) uint16_t th_smem[];
    uint16_t* As = th_smem;
    uint16_t* Bs = th_smem + TH_ST * TH_BM * TH_BK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t t0 = (int64_t) blockIdx.y * TH_BM;
    const int n0 = ((int) blockIdx.x - sg.tile0[seg]) * TH_BN, KT = K / TH_BK;
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            const bool ok = t0 + row < T;
            th_cp16(As + st * TH_BM * TH_BK + th_at(row, ch), X + (ok ? (t0 + row) * K : 0) + kt * TH_BK + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            const bool ok = n0 + row < N;
            th_cp16(Bs + st * TH_BN * TH_BK + th_at(row, ch), W + (ok ? (int64_t) (n0 + row) * K : 0) + kt * TH_BK + ch * 8, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float acc[4][4] = {};
#pragma unroll
    for (int s = 0; s < TH_ST - 1; ++s) {
        if (s < KT) load(s, s);
        else asm volatile("cp.async.commit_group;\n" ::);
    }
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(TH_ST - 2));
        __syncthreads();
        if (kt + TH_ST - 1 < KT) load((kt + TH_ST - 1) % TH_ST, kt + TH_ST - 1);
        else asm volatile("cp.async.commit_group;\n" ::);
        const uint16_t* a_s = As + (kt % TH_ST) * TH_BM * TH_BK;
        const uint16_t* b_s = Bs + (kt % TH_ST) * TH_BN * TH_BK;
#pragma unroll
        for (int kk = 0; kk < TH_BK / 16; ++kk) {
            uint32_t a[4], b[2][4];
            th_ldsm4(a, a_s + th_at(warp * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int nb = 0; nb < 2; ++nb)
                th_ldsm4(b[nb], b_s + th_at(nb * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) th_mma<F16>(acc[nt], a, b[nt >> 1][(nt & 1) * 2], b[nt >> 1][(nt & 1) * 2 + 1]);
        }
    }
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
        const int64_t t = t0 + warp * 16 + rh * 8 + g;
        if (t >= T) continue;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int n = n0 + nt * 8 + 2 * q + e;
                if (n >= N) continue;
                float* y = Y + t * ldy + n;
                *y = beta != 0.0f ? *y + acc[nt][rh * 2 + e] : acc[nt][rh * 2 + e];
            }
    }
}
constexpr int64_t kThinMaxN = 256;
// the thin kernel's operands: K a whole number of steps, 16-byte aligned rows
bool thin_fits(const uint16_t* X, const uint16_t* W, int64_t N, int64_t K, float beta) {
    return N <= kThinMaxN && K % TH_BK == 0 && ((uintptr_t) X & 15) == 0 && ((uintptr_t) W & 15) == 0 &&
           (beta == 0.0f || beta == 1.0f);
}
void thin_launch(bool f16, const uint16_t* X, ThinSegs& sg, int64_t T, int64_t K, float beta, cudaStream_t s);
void thin(bool f16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
          float beta, cudaStream_t s) {
    ThinSegs sg{};
    sg.n = 1; sg.W[0] = W; sg.Y[0] = Y; sg.N[0] = (int) N; sg.ldy[0] = ldy; sg.tile0[0] = 0;
    thin_launch(f16, X, sg, T, K, beta, s);
}
void thin_launch(bool f16, const uint16_t* X, ThinSegs& sg, int64_t T, int64_t K, float beta, cudaStream_t s) {
    int tiles = 0;
    for (int i = 0; i < sg.n; ++i) { sg.tile0[i] = tiles; tiles += (sg.N[i] + TH_BN - 1) / TH_BN; }
    sg.tile0[sg.n] = tiles;
    const dim3 grid((unsigned) tiles, (unsigned) ((T + TH_BM - 1) / TH_BM));
    if (f16) thin_kernel<true><<<grid, 128, TH_SMEM, s>>>(X, sg, (int) T, (int) K, beta);
    else thin_kernel<false><<<grid, 128, TH_SMEM, s>>>(X, sg, (int) T, (int) K, beta);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill gemm: thin product: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

// One handle made ahead of time per device, taken by the first Gemm that starts there.
cublasHandle_t g_prepared[16] = {};

// A token's output must not depend on how many rows share its launch (#132).  cuBLAS picks the kernel, its tiles and
// its K split from the whole problem shape, T included, so the same token row got different bits from a 37-row chunk
// than from a 512-row one.  One algorithm is therefore chosen per weight shape (types, N, K, ldy) at the width a full
// window is read with, with split-K 1 so the K reduction stays one pass, and every width of that shape runs it through
// cublasLt.  A shape whose algorithm is not valid at every probed width takes cublasGemmEx at every width instead:
// never one width the pinned algorithm and another the heuristic.  A width the probe did not cover can still reject the
// algorithm at run time; that width alone falls back to cublasGemmEx and says so once per shape, because its bits can
// then differ from a pinned width's.  The plan is shared by every stage's Gemm, so a peer prompt stage that
// --diag-main-card-bits asks to match the main card runs it too, at every width.
constexpr int64_t PIN_T = 512;
const int64_t PIN_PROBE[] = {1, 7, 37, 64, 128, 300, 511, PIN_T, 700, 1024, 2048, 4096, 32768};

struct Pinned {
    bool tried = false;
    bool ok = false;                  // an algorithm valid at every probed width, split-K 1
    size_t need_ws = 0;               // the workspace that algorithm asks for
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;   // W: K x N
    cublasLtMatmulAlgo_t algo{};
    bool warned = false;              // a width rejected the pinned algorithm and took cublasGemmEx: said once
    std::map<int64_t, std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t>> bc;   // T -> (X, Y)
};

std::mutex g_pin_mu;
std::map<std::tuple<int, int64_t, int64_t, int64_t>, Pinned> g_pinned;
cublasLtHandle_t g_pin_lt = nullptr;   // made on the main card (CUDA 0): the heuristic runs there

Pinned& pinned(int type, int64_t N, int64_t K, int64_t ldy, size_t ws) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    Pinned& p = g_pinned[std::make_tuple(type, N, K, ldy)];
    if (p.tried) return p;
    p.tried = true;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(0);                       // the heuristic of the card that must define the bits
    if (g_pin_lt == nullptr && cublasLtCreate(&g_pin_lt) != CUBLAS_STATUS_SUCCESS) g_pin_lt = nullptr;
    const cudaDataType_t dt = (cudaDataType_t) type;
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    bool ok = g_pin_lt != nullptr &&
              cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&p.a, dt, (uint64_t) K, (uint64_t) N, K) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulPreference_t pref = nullptr;
    ok = ok && cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) ==
             CUBLAS_STATUS_SUCCESS;
    auto valid_every_width = [&](const cublasLtMatmulAlgo_t& algo) {
        for (int64_t t : PIN_PROBE) {
            cublasLtMatrixLayout_t bt = nullptr, ct = nullptr;
            bool vok = cublasLtMatrixLayoutCreate(&bt, dt, (uint64_t) K, (uint64_t) t, K) == CUBLAS_STATUS_SUCCESS &&
                       cublasLtMatrixLayoutCreate(&ct, CUDA_R_32F, (uint64_t) N, (uint64_t) t, ldy) == CUBLAS_STATUS_SUCCESS;
            if (vok) {
                cublasLtMatmulHeuristicResult_t chk{};
                vok = cublasLtMatmulAlgoCheck(g_pin_lt, p.op, p.a, bt, ct, ct, &algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                      chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws;
            }
            if (bt != nullptr) cublasLtMatrixLayoutDestroy(bt);
            if (ct != nullptr) cublasLtMatrixLayoutDestroy(ct);
            if (!vok) return false;
        }
        return true;
    };
    bool found = false;
    for (int64_t head_t : {int64_t{4096}, PIN_T}) {
        if (!ok || found) break;
        cublasLtMatrixLayout_t b = nullptr, c = nullptr;
        if (cublasLtMatrixLayoutCreate(&b, dt, (uint64_t) K, (uint64_t) head_t, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) head_t, ldy) == CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulHeuristicResult_t rs[32]{};
            int got = 0;
            if (cublasLtMatmulAlgoGetHeuristic(g_pin_lt, p.op, p.a, b, c, c, pref, 32, rs, &got) == CUBLAS_STATUS_SUCCESS) {
                for (int i = 0; i < got && !found; i++) {
                    int sp = 0;
                    size_t ret = 0;
                    if (rs[i].state == CUBLAS_STATUS_SUCCESS && rs[i].workspaceSize <= ws &&
                        cublasLtMatmulAlgoConfigGetAttribute(&rs[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sp, sizeof sp,
                                                             &ret) == CUBLAS_STATUS_SUCCESS &&
                        sp == 1 && valid_every_width(rs[i].algo)) {
                        p.algo = rs[i].algo;
                        p.need_ws = rs[i].workspaceSize;
                        found = true;
                    }
                }
            }
        }
        if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
        if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
    }
    if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
    ok = ok && found;                       // no split-K 1 candidate valid at all widths: every width takes cublasGemmEx
    p.ok = ok;
    if (!ok)
        basalt::log::warn("basalt", "prefill gemm: no one algorithm for a %lld x %lld product at every window width: "
                                    "cublasGemmEx runs every width (a chunk's bits may depend on its width)",
                           (long long) N, (long long) K);
    cudaSetDevice(cur);
    (void) cudaGetLastError();
    return p;
}

// (X, Y) layouts of one width of a shape, made once.
std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t> pinned_layouts(Pinned& p, int type, int64_t N, int64_t K, int64_t T,
                                                                        int64_t ldy) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    if (const auto it = p.bc.find(T); it != p.bc.end()) return it->second;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    if (cublasLtMatrixLayoutCreate(&b, (cudaDataType_t) type, (uint64_t) K, (uint64_t) T, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) T, ldy) != CUBLAS_STATUS_SUCCESS) {
        if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
        if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
        return {nullptr, nullptr};
    }
    return p.bc.emplace(T, std::make_pair(b, c)).first->second;
}

// The pinned algorithm was valid at every probed width but not at this one: cublasGemmEx runs the chunk, so its bits can
// differ from a pinned width's.  Warn once per shape instead of leaving the mixed case silent.
void warn_width_fallback(Pinned& p, int64_t T, int64_t N, int64_t K) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    if (p.warned) return;
    p.warned = true;
    basalt::log::warn("basalt", "prefill gemm: the pinned algorithm is not valid at a %lld-row chunk of a %lld x %lld "
                                "product: that width takes cublasGemmEx, so its bits may differ from a pinned width's",
                     (long long) T, (long long) N, (long long) K);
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
    // The prompt path's kernel files, and cuBLAS's products at the prompt's shapes, now, on zeroed memory of its own:
    // each loads its kernels on the first launch (milliseconds to tens of milliseconds each, cuBLAS's heuristics too),
    // which would otherwise stall the first prompt.  The thin products (N <= 256) are our own kernel; cuBLAS keeps the
    // FP16 native projections and the PLE block's key and value products (BF16, at the chunk sizes of the list below).
    warm_prompt_kernels();
    {
        cudaFuncAttributes fa;
        (void) cudaFuncGetAttributes(&fa, thin_kernel<false>);
        (void) cudaGetLastError();
    }
    // The PLE products run over sub-batches of a long chunk (up to the whole chunk), and cuBLAS picks a different kernel
    // for a long M than for a short one: each distinct kernel loads on its first launch (about ten milliseconds the first
    // long one).  Warm a short and the long sizes a prompt chunk reaches; the long ones when the card has the room.
    const int64_t T16 = 256, N16 = 8192, K16 = 2048, E = basalt::kernels::ple_n_embd(), HD = basalt::kernels::ple_hc_dim();
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::vector<int64_t> warm_t = {4096};
    for (const int64_t t : {16384, 32768}) {
        const size_t need = (size_t) t * std::max(HD, E) * 4 + (size_t) t * std::max(K16, E) * 2 + (size_t) std::max(N16 * K16, HD * E) * 2 + (96u << 20);
        if (free_b > need + (4ull << 30)) warm_t.push_back(t);   // leave the card's other users their room
    }
    const int64_t kWarmMax = warm_t.back();
    const size_t wb = (size_t) std::max(N16 * K16, HD * E) * 2, xb = (size_t) kWarmMax * std::max(K16, E) * 2,
                 yb = (size_t) kWarmMax * std::max(N16, HD) * 4, wsb = 32u << 20;
    uint8_t* tmp = nullptr;
    if (cudaMalloc((void**) &tmp, wb + xb + yb + wsb) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;   // no room for the warm-up: the first prompt pays the loads
    }
    cublasHandle_t h = g_prepared[dev];
    void *W = tmp, *X = tmp + wb, *ws = tmp + wb + xb + yb;
    float* Y = (float*) (tmp + wb + xb);
    const float alpha = 1.0f, beta = 0.0f;
    cudaMemset(tmp, 0, wb + xb);
    note(cublasSetWorkspace(h, ws, wsb), "cublasSetWorkspace");
    note(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N16, (int) T16, (int) K16, &alpha, W, CUDA_R_16F, (int) K16, X,
                      CUDA_R_16F, (int) K16, &beta, Y, CUDA_R_32F, (int) N16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
         "cublasGemmEx f16 warm-up");
    for (const int64_t wt : warm_t)
        for (const int64_t n : {HD, E})
            note(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) wt, (int) E, &alpha, W, CUDA_R_16BF, (int) E, X,
                              CUDA_R_16BF, (int) E, &beta, Y, CUDA_R_32F, (int) n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                 "cublasGemmEx bf16 warm-up");
    cudaDeviceSynchronize();
    note(cublasSetWorkspace(h, nullptr, 0), "cublasSetWorkspace");
    cudaFree(tmp);
    return true;
}

void Gemm::warm_ple_products(int64_t rows) {
    static std::mutex mu;
    static std::set<std::pair<int, int64_t>> done;
    static std::vector<std::future<void>> pending;
    int dev = 0;
    cudaGetDevice(&dev);
    if (rows <= 0) return;
    const int64_t E = basalt::kernels::ple_n_embd(), HD = basalt::kernels::ple_hc_dim();
    const size_t wb = (size_t) std::max(HD, E) * E * 2, xb = (size_t) rows * E * 2,
                 yb = (size_t) rows * std::max(HD, E) * 4, wsb = 32u << 20;   // the prompt path's cuBLAS workspace (GEMM_WS)
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < wb + xb + yb + wsb + (768ull << 20)) {
        (void) cudaGetLastError();
        return;
    }
    std::lock_guard<std::mutex> lk(mu);
    if (!done.insert({dev, rows}).second) return;
    pending.push_back(std::async(std::launch::async, [dev, rows, E, HD, wb, xb, yb, wsb] {
        cudaSetDevice(dev);
        cublasHandle_t h = nullptr;
        cudaStream_t st = nullptr;
        uint8_t* tmp = nullptr;
        if (cublasCreate(&h) == CUBLAS_STATUS_SUCCESS && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
            cudaMalloc((void**) &tmp, wb + xb + yb + wsb) == cudaSuccess) {
            void *W = tmp, *X = tmp + wb, *ws = tmp + wb + xb + yb;
            float* Y = (float*) (tmp + wb + xb);
            const float alpha = 1.0f, beta = 0.0f;
            cudaMemsetAsync(tmp, 0, wb + xb, st);
            cublasSetStream(h, st);
            cublasSetWorkspace(h, ws, wsb);
            for (const int64_t n : {HD, E})
                cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) rows, (int) E, &alpha, W, CUDA_R_16BF, (int) E, X,
                             CUDA_R_16BF, (int) E, &beta, Y, CUDA_R_32F, (int) n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            cudaStreamSynchronize(st);
        }
        if (h != nullptr) cublasDestroy(h);
        if (st != nullptr) cudaStreamDestroy(st);
        if (tmp != nullptr) cudaFree(tmp);
        (void) cudaGetLastError();
    }));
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
    // the main card's pinned algorithm runs through this handle; a peer takes it under --diag-main-card-bits
    note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    if (cc_ >= 89 && fp8_prefill_mode(cc_) > 0) {
        if (cublasLtCreate((cublasLtHandle_t*) &fp8_lt_) != CUBLAS_STATUS_SUCCESS) fp8_lt_ = nullptr;
        const size_t aux_b = 4u << 20;
        if (cudaMalloc(&fp8_aux_, aux_b) == cudaSuccess) fp8_aux_bytes_ = aux_b;
        else (void) cudaGetLastError();
    }
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    // Never write into external `workspace_` here: in serve mode it aliases live resident expert-cache slots.
    if (fp8_aux_ != nullptr && fp8_aux_bytes_ >= (128u << 10))
        warm_fp8_once(dev, cc_, (cublasLtHandle_t) fp8_lt_, fp8_aux_, fp8_aux_bytes_, (cudaStream_t) stream);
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
    note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    if (cc_ >= 89 && fp8_prefill_mode(cc_) > 0) {
        if (cublasLtCreate((cublasLtHandle_t*) &fp8_lt_) != CUBLAS_STATUS_SUCCESS) fp8_lt_ = nullptr;
        const size_t aux_b = 4u << 20;
        if (cudaMalloc(&fp8_aux_, aux_b) == cudaSuccess) fp8_aux_bytes_ = aux_b;
        else (void) cudaGetLastError();
    }
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    warm_fp8_once(dev, cc_, (cublasLtHandle_t) fp8_lt_, workspace_, ws, (cudaStream_t) stream);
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
        else if (K == 2560) quant_act_fast_kernel<true, 2560><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else if (K == 4096) quant_act_fast_kernel<true, 4096><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else if (K == 6144) quant_act_fast_kernel<true, 6144><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else if (K == 8192) quant_act_fast_kernel<true, 8192><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else if (K == 10240) quant_act_fast_kernel<true, 10240><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else quant_act_gen_kernel<true><<<grid, 256, 0, st>>>(X, T, K, x8_dst, sx_dst);
    } else {
        if (K == 512) quant_act_fast_kernel<false, 512><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else if (K == 2048) quant_act_fast_kernel<false, 2048><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else if (K == 2560) quant_act_fast_kernel<false, 2560><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else if (K == 4096) quant_act_fast_kernel<false, 4096><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else if (K == 6144) quant_act_fast_kernel<false, 6144><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else if (K == 8192) quant_act_fast_kernel<false, 8192><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
        else if (K == 10240) quant_act_fast_kernel<false, 10240><<<grid, 256, 0, st>>>(X, T, x8_dst, sx_dst);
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
        Fp8Plan& p = get_fp8_plan_locked(device_, cc_, (cublasLtHandle_t) fp8_lt_, T, N, K, ldy, ws_bytes_, sw);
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
    if ((type == CUDA_R_16BF || type == CUDA_R_16F) && thin_fits(X, W, N, K, beta)) {
        thin(type == CUDA_R_16F, X, W, Y, T, N, K, ldy, beta, (cudaStream_t) stream_);
        return;
    }
    const float alpha = 1.0f;
    if (lt_ != nullptr && (device_ == 0 || basalt::core::diagnostics().main_card_bits)) {
        // The shape's one algorithm, whatever this launch's width (#132).  A peer stage keeps its own cuBLAS choice
        // unless the diagnostic asks it to read with the main card's bits, as before.
        Pinned& p = pinned(type, N, K, ldy, ws_bytes_);
        if (p.ok && p.need_ws <= ws_bytes_) {
            const auto bc = pinned_layouts(p, type, N, K, T, ldy);
            cublasLtMatmulHeuristicResult_t chk{};
            if (bc.first != nullptr &&
                cublasLtMatmulAlgoCheck((cublasLtHandle_t) lt_, p.op, p.a, bc.first, bc.second, bc.second, &p.algo, &chk) ==
                    CUBLAS_STATUS_SUCCESS) {
                ck(cublasLtMatmul((cublasLtHandle_t) lt_, p.op, &alpha, W, p.a, X, bc.first, &beta, Y, bc.second, Y, bc.second,
                                  &p.algo, workspace_, ws_bytes_, (cudaStream_t) stream_),
                   "cublasLtMatmul");
                return;
            }
            warn_width_fallback(p, T, N, K);
        }
    }
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    (cudaDataType_t) type, (int) K, X, (cudaDataType_t) type, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       what);
}

void Gemm::i8_multi(const uint16_t* X, int x_type, int64_t T, int64_t K, const I8Out* outs, int n, prefill::i8::Epilogue epi) {
    if (T <= 0 || n <= 0) return;
    if (prefill::i8::plane_bytes(T, K) > i8_act_bytes_) {
        basalt::log::error("basalt", "prefill i8: %lld x %lld activations past the bound plane", (long long) T, (long long) K);
        std::exit(1);
    }
    if (X != nullptr)
        prefill::i8::quantize(X, x_type == 1 ? prefill::i8::In::F16 : prefill::i8::In::BF16, T, K, K, i8_act_, stream_);
    prefill::i8::Segment seg[prefill::i8::kMaxSegments];
    for (int i = 0; i < n; ++i)
        seg[i] = {outs[i].codes, outs[i].N, outs[i].Y, outs[i].ldy > 0 ? outs[i].ldy : outs[i].N, (const float*) outs[i].scales};
    // the dequantization scratch is free between products: a split-K product's int32 sums
    reset_act_cache();
    prefill::i8::gemm_segmented(seg, n, K, i8_act_, T, epi, stream_, scratch_, (size_t) scratch_elems_ * sizeof(uint16_t));
}

void Gemm::bind_i8(void* plane, size_t bytes) {
    i8_act_ = plane;
    i8_act_bytes_ = bytes;
}

void Gemm::i8(const uint16_t* X, int x_type, const void* codes, const void* scales, float* Y, int64_t T, int64_t N, int64_t K,
              int64_t ldy, float beta) {
    const I8Out o{codes, scales, N, Y, ldy};
    i8_multi(X, x_type, T, K, &o, 1, beta != 0.0f ? prefill::i8::Epilogue::Add : prefill::i8::Epilogue::Store);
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

    if (cc_ >= 89 && fp8_lt_ != nullptr && fp8_prefill_mode(cc_) >= 2 && T >= 128 && (K & 31) == 0 && K >= 2048) {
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

void Gemm::bf16_multi(const uint16_t* X, const BF16Seg* segs, int n, int64_t T, int64_t K) {
    bool one_launch = n >= 1 && n <= 3;
    for (int i = 0; one_launch && i < n; ++i) {
        basalt::kernels::Hc8View v;
        one_launch = !(basalt::kernels::hc8_view(segs[i].W, v) && v.owned) && thin_fits(X, segs[i].W, segs[i].N, K, 0.0f);
    }
    if (!one_launch) {
        for (int i = 0; i < n; ++i) bf16_w(X, segs[i].W, segs[i].Y, T, segs[i].N, K, segs[i].ldy);
        return;
    }
    ThinSegs sg{};
    sg.n = n;
    for (int i = 0; i < n; ++i) {
        sg.W[i] = segs[i].W; sg.Y[i] = segs[i].Y; sg.N[i] = (int) segs[i].N;
        sg.ldy[i] = segs[i].ldy > 0 ? segs[i].ldy : segs[i].N;
    }
    thin_launch(false, X, sg, T, K, 0.0f, (cudaStream_t) stream_);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill gemm: thin products: %s", cudaGetErrorString(e));
        std::exit(1);
    }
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

    const int fmode = fp8_prefill_mode(cc_);
    const bool shape_wins_fp8 = fmode >= 2 || (K >= N && N >= 1024);
    const bool peer_pin = device_ != 0 && basalt::core::diagnostics().main_card_bits;
    if (cc_ >= 89 && fp8_lt_ != nullptr && fmode >= 1 && shape_wins_fp8 && !peer_pin && beta == 0.0f && T >= 64 &&
        (N & 15) == 0 && scratch_ != nullptr) {
        const int rb = ggml_fp8_row_bytes(ggml_type, K, fmode);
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
            cudaStream_t st = (cudaStream_t) stream_;
            launch_dequant_w_e4m3(ggml_type, W_blocks, N, nullptr, N, K, rb, w8, sw, st);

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

    const int fmode = fp8_prefill_mode(cc_);
    const bool shape_wins_fp8 = fmode >= 2 || (K >= N_tot && N_tot >= 1024);
    const bool peer_pin = device_ != 0 && basalt::core::diagnostics().main_card_bits;
    if (cc_ >= 89 && fp8_lt_ != nullptr && fmode >= 1 && shape_wins_fp8 && !peer_pin && type1 == type2 && T >= 64 &&
        (N_tot & 15) == 0) {
        const int rb = ggml_fp8_row_bytes(type1, K, fmode);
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
            cudaStream_t st = (cudaStream_t) stream_;
            launch_dequant_w_e4m3(type1, W1, N1, W2, N_tot, K, rb, w8, sw, st);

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

namespace {
__global__ void narrow_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t rows, int64_t width,
                                   int64_t ldy) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const int64_t r = i / width, c = i % width;
    dst[r * ldy + c] = __bfloat16_as_ushort(__float2bfloat16_rn(src[i]));
}
__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float f = __uint_as_float((uint32_t) in[i] << 16);
    out[i] = __half_as_ushort(__float2half_rn(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)));
}
__global__ void swiglu_pair_f16_kernel(const uint16_t* __restrict__ g, const uint16_t* __restrict__ u,
                                       uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = __uint_as_float((uint32_t) g[i] << 16), b = __uint_as_float((uint32_t) u[i] << 16);
    const float h = a / (1.0f + __expf(-a)) * b;
    out[i] = __half_as_ushort(__float2half_rn(isnan(h) ? h : fminf(fmaxf(h, -65504.0f), 65504.0f)));
}
__global__ void narrow_bf16_pair_kernel(const float* __restrict__ src, uint16_t* __restrict__ y1, int64_t n1,
                                        uint16_t* __restrict__ y2, int64_t n2, int64_t rows) {
    const int64_t n_tot = n1 + n2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_tot) return;
    const int64_t r = i / n_tot, c = i % n_tot;
    const uint16_t h = __bfloat16_as_ushort(__float2bfloat16_rn(src[i]));
    if (c < n1) y1[r * n1 + c] = h;
    else y2[r * n2 + (c - n1)] = h;
}
unsigned blocks_of(int64_t n) { return (unsigned) ((n + 255) / 256); }
}  // namespace

void Gemm::native_bf16(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y, int64_t T, int64_t N, int64_t K,
                       int64_t ldy, bool act_bf16) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;

    const int fmode = fp8_prefill_mode(cc_);
    const bool shape_wins_fp8 = fmode >= 2 || (K >= N && N >= 1024);
    const bool peer_pin = device_ != 0 && basalt::core::diagnostics().main_card_bits;
    if (cc_ >= 89 && fp8_lt_ != nullptr && fmode >= 1 && shape_wins_fp8 && !peer_pin && T >= 64 && (N & 15) == 0 &&
        scratch_ != nullptr && nat_ != nullptr && nat_elems_ >= N) {
        const int rb = ggml_fp8_row_bytes(ggml_type, K, fmode);
        int64_t tb = nat_elems_ / N;
        if (tb < T) tb &= ~int64_t{15};
        const size_t cap = (size_t) scratch_elems_ * 2;
        const size_t w8_b = al256((size_t) N * (size_t) K);
        const size_t sw_b = al256((size_t) N * sizeof(float));
        const size_t x8_b = al256((size_t) T * (size_t) K);
        const size_t sx_b = al256((size_t) T * sizeof(float));
        if (rb > 0 && tb > 0 && w8_b + sw_b + x8_b + sx_b <= cap) {
            uint8_t* raw = (uint8_t*) scratch_;
            uint8_t* w8 = raw;
            float* sw = (float*) (raw + w8_b);
            float* sx = (float*) (raw + cap - sx_b);
            uint8_t* x8 = raw + cap - sx_b - x8_b;
            cudaStream_t st = (cudaStream_t) stream_;
            launch_dequant_w_e4m3(ggml_type, W_blocks, N, nullptr, N, K, rb, w8, sw, st);

            bool act_ok = (act_x_ == X && act_T_ == T && act_K_ == K && act_bf16_ == act_bf16);
            if (!act_ok) {
                act_ok = prepare_act_fp8(X, T, K, act_bf16, x8, sx);
                if (act_ok) {
                    act_x_ = X;
                    act_T_ = T;
                    act_K_ = K;
                    act_bf16_ = act_bf16;
                }
            }
            bool all_ok = cudaGetLastError() == cudaSuccess && act_ok;
            for (int64_t t0 = 0; all_ok && t0 < T; t0 += tb) {
                const int64_t m = std::min<int64_t>(tb, T - t0);
                all_ok = fp8_matmul(w8, sw, x8 + t0 * K, sx + t0, nat_, m, N, K, N);
                if (all_ok) {
                    narrow_bf16_kernel<<<blocks_of(m * N), 256, 0, st>>>(nat_, Y + t0 * ldy, m, N, ldy);
                    all_ok = cudaGetLastError() == cudaSuccess;
                }
            }
            if (all_ok) return;
            reset_act_cache();
            (void) cudaGetLastError();
        }
    }

    reset_act_cache();
    // the weight's rows dequantized once (in row slices when the scratch cannot hold them all), then every token of the
    // chunk against them, as many at a time as the FP32 buffer holds.  When X is BF16, dequantize weights directly to
    // BF16 (`dequant_bf16`) or stage converted FP16 activation slices into `scratch_` for iq-only types.
    const bool use_bf16 = false;
    const bool stage_x_f16 = act_bf16;
    const int64_t total_rows = scratch_ != nullptr && K > 0 ? scratch_elems_ / K : 0;
    const int64_t x_rows = !stage_x_f16 ? 0
                         : (N + T <= total_rows ? T : std::min<int64_t>(T, std::max<int64_t>(1, total_rows / 4)));
    const int64_t rows = std::min<int64_t>(N, total_rows - x_rows);
    if (rows <= 0 || scratch_ == nullptr || nat_ == nullptr || nat_elems_ < rows) {
        basalt::log::error("basalt", "prefill gemm: no buffer for a native product of %lld x %lld", (long long) N, (long long) K);
        std::exit(1);
    }
    for (int64_t r0 = 0; r0 < N; r0 += rows) {
        const int64_t n = std::min<int64_t>(rows, N - r0);
        if (use_bf16) basalt::kernels::dequant_bf16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
        else basalt::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
        const int64_t tb = stage_x_f16 ? std::min<int64_t>(nat_elems_ / n, x_rows) : (nat_elems_ / n);
        uint16_t* x_f16 = scratch_ + n * K;
        for (int64_t t0 = 0; t0 < T; t0 += tb) {
            const int64_t m = std::min<int64_t>(tb, T - t0);
            if (use_bf16) {
                bf16(X + t0 * K, scratch_, nat_, m, n, K, n);
            } else {
                const uint16_t* xm = X + t0 * K;
                if (stage_x_f16) {
                    bf16_to_f16(xm, x_f16, m * K, stream_);
                    xm = x_f16;
                }
                f16(xm, scratch_, nat_, m, n, K, n);
            }
            narrow_bf16_kernel<<<blocks_of(m * n), 256, 0, (cudaStream_t) stream_>>>(nat_, Y + t0 * ldy + r0, m, n, ldy);
        }
    }
}

bool Gemm::native_bf16_pair(const uint16_t* X, int type1, const void* W1, uint16_t* Y1, int64_t N1, int type2,
                            const void* W2, uint16_t* Y2, int64_t N2, int64_t T, int64_t K) {
    if (T <= 0 || N1 <= 0 || N2 <= 0 || scratch_ == nullptr || nat_ == nullptr) return false;
    const int64_t N_tot = N1 + N2;
    const int fmode = fp8_prefill_mode(cc_);
    const bool shape_wins_fp8 = fmode >= 2 || (K >= N_tot && N_tot >= 1024);
    const bool peer_pin = device_ != 0 && basalt::core::diagnostics().main_card_bits;
    if (cc_ < 89 || fp8_lt_ == nullptr || fmode < 1 || !shape_wins_fp8 || peer_pin || type1 != type2 || T < 64 ||
        (N_tot & 15) != 0 || nat_elems_ < N_tot)
        return false;
    const int rb = ggml_fp8_row_bytes(type1, K, fmode);
    int64_t tb = nat_elems_ / N_tot;
    if (tb < T) tb &= ~int64_t{15};
    const size_t cap = (size_t) scratch_elems_ * 2;
    const size_t w8_b = al256((size_t) N_tot * (size_t) K);
    const size_t sw_b = al256((size_t) N_tot * sizeof(float));
    const size_t x8_b = al256((size_t) T * (size_t) K);
    const size_t sx_b = al256((size_t) T * sizeof(float));
    if (rb <= 0 || tb <= 0 || w8_b + sw_b + x8_b + sx_b > cap) return false;

    uint8_t* raw = (uint8_t*) scratch_;
    uint8_t* w8 = raw;
    float* sw = (float*) (raw + w8_b);
    float* sx = (float*) (raw + cap - sx_b);
    uint8_t* x8 = raw + cap - sx_b - x8_b;
    cudaStream_t st = (cudaStream_t) stream_;
    launch_dequant_w_e4m3(type1, W1, N1, W2, N_tot, K, rb, w8, sw, st);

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
    bool all_ok = cudaGetLastError() == cudaSuccess && act_ok;
    for (int64_t t0 = 0; all_ok && t0 < T; t0 += tb) {
        const int64_t m = std::min<int64_t>(tb, T - t0);
        all_ok = fp8_matmul(w8, sw, x8 + t0 * K, sx + t0, nat_, m, N_tot, K, N_tot);
        if (all_ok) {
            narrow_bf16_pair_kernel<<<blocks_of(m * N_tot), 256, 0, st>>>(nat_, Y1 + t0 * N1, N1, Y2 + t0 * N2, N2, m);
            all_ok = cudaGetLastError() == cudaSuccess;
        }
    }
    if (all_ok) return true;
    reset_act_cache();
    (void) cudaGetLastError();
    return false;
}

void bf16_to_f16(const uint16_t* in, uint16_t* out, int64_t n, void* stream) {
    if (n > 0) bf16_to_f16_kernel<<<blocks_of(n), 256, 0, (cudaStream_t) stream>>>(in, out, n);
}

void swiglu_pair_f16(const uint16_t* g, const uint16_t* u, uint16_t* out, int64_t rows, int64_t width, void* stream) {
    if (rows > 0) swiglu_pair_f16_kernel<<<blocks_of(rows * width), 256, 0, (cudaStream_t) stream>>>(g, u, out, rows * width);
}

}  // namespace basalt::prefill
