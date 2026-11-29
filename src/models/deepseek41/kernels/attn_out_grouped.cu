// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// DeepSeek-V4.1 wo_a for decode: all 8 groups (and every token) of the block-diagonal projection in one launch.
// Each output row runs the arithmetic of native_q5_k_mmvq / native_q6_k_mmvq / native_q8_0_mmvq with one column
// (same q8_1 activation, same per-block order, same cross-warp and shuffle reduction), so the results are bitwise equal.
#include "basalt/kernels/dp4a.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "attn_out_grouped.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace basalt::models::deepseek41 {
namespace {

constexpr int QK = 256;
constexpr int WARP = 32;
constexpr int TILED_WARPS = 8;
constexpr int Q5_VDR = 2;
constexpr int Q5_QI = 32;

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};

static_assert(sizeof(Q5KBlock) == 176 && sizeof(Q6KBlock) == 210 && sizeof(Q81Block) == 36 && sizeof(Q80Block) == 34);

__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}

// Exact pinned vec_dot_q5_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q5_q8_dot_impl(
    const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm5,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = DP4A(v0i, u[2 * i], DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = DP4A(0x01010101, u[2 * i], DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

// Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales,
// signed-byte subtraction, DP4A order, and the float accumulation sequence.
__device__ __forceinline__ float q6_q8_dot_sc(int vl, int vh, const int* __restrict__ u,
                                              const int* __restrict__ sc,
                                              float d, const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (DP4A(vi, u[i], 0) * sc[i]);
    }
    return d * sumf;
}

struct Q5Fmt {
    using Block = Q5KBlock;
    static constexpr int kElems = QK;
    static constexpr int kQ8PerBlock = QK / 32;
    static constexpr int kStride = 8;
    static constexpr int kTileBlocks = 8;
    struct W {
        int vl[2], vh[2];
        uint16_t aux[2];
        half2 dm;
        int bq8_offset;
    };
    static __device__ __forceinline__ int kqs(int lane) { return Q5_VDR * (lane % (Q5_QI / Q5_VDR)); }
    static __device__ __forceinline__ int kbx_step(int y, int lane) { return 2 * y + (lane >= 16 ? 1 : 0); }
    static __device__ __forceinline__ W load(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5->dm;
        return r;
    }
    static __device__ __forceinline__ float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        const uint8_t* m = sc + 2;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        return q5_q8_dot_impl(r.vl, r.vh, u, sc, m, r.dm, d8);
    }
};

struct Q6Fmt {
    using Block = Q6KBlock;
    static constexpr int kElems = QK;
    static constexpr int kQ8PerBlock = QK / 32;
    static constexpr int kStride = 4;
    static constexpr int kTileBlocks = 8;
    struct W {
        int vl, vh, sc[2];
        float d;
        int bq8_offset;
    };
    static __device__ __forceinline__ int kqs(int lane) { return lane; }
    static __device__ __forceinline__ int kbx_step(int y, int) { return y; }
    static __device__ __forceinline__ W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        r.vl = load_int_b2(w->ql, iqs);
        r.vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        r.sc[0] = w->scales[scale_offset];
        r.sc[1] = w->scales[scale_offset + 4];
        r.d = w->d;
        return r;
    }
    static __device__ __forceinline__ float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + 2 * i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + 2 * i].ds);
        }
        return q6_q8_dot_sc(r.vl, r.vh, u, r.sc, r.d, d8);
    }
};

// native_small_q80_kernel's mapping (QI 8, two words per thread): its blocks are not 4-byte aligned.
struct Q8Fmt {
    using Block = Q80Block;
    static constexpr int kElems = 32;
    static constexpr int kQ8PerBlock = 1;
    static constexpr int kStride = 32;
    static constexpr int kTileBlocks = 32;
    struct W {
        int qs0, qs1;
        float d0;
    };
    static __device__ __forceinline__ int kqs(int lane) { return 2 * (lane % 4); }
    static __device__ __forceinline__ int kbx_step(int y, int lane) { return 8 * y + (lane >> 2); }
    static __device__ __forceinline__ W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.qs0 = load_int_b2(w->qs, iqs);
        r.qs1 = load_int_b2(w->qs, iqs + 1);
        r.d0 = w->d;
        return r;
    }
    static __device__ __forceinline__ float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = DP4A(r.qs0, reinterpret_cast<const int*>(x->qs)[iqs], 0);
        sumi = DP4A(r.qs1, reinterpret_cast<const int*>(x->qs)[iqs + 1], sumi);
        return r.d0 * __low2float(x->ds) * float(sumi);
    }
};

// grid (row_blocks, groups); block (32, 8): 1 warp per output row (2 rows/warp for NT<=4, 1 row/warp for NT>4).
// Group activations are staged into shared memory in K-tiles; each warp executes the 4 reference-warp chains in order,
// then sums them + warp_sum, matching the original 4-warp layout bit-for-bit.
template <typename F, int NT>
__global__ void __launch_bounds__(TILED_WARPS * WARP, 3)
wo_a_grouped_tokens_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y_out) {
    constexpr int kGroupIn = kAttnGroupIn;
    constexpr int blocks_per_row = kGroupIn / F::kElems;
    constexpr int kTileBlocks = NT == 1 ? blocks_per_row : F::kTileBlocks;
    constexpr int kTileQ8 = kTileBlocks * F::kQ8PerBlock;
    constexpr int kRowsPerWarp = NT <= 4 ? 2 : 1;
    const int warp = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int tid = WARP * warp + lane;
    const int g = int(blockIdx.y);
    const int row_base = (int(blockIdx.x) * TILED_WARPS + warp) * kRowsPerWarp;
    const typename F::Block* wg = w + (size_t) g * kAttnOutRank * blocks_per_row;
    const int iqs = F::kqs(lane);

    __shared__ uint32_t sx_u32[NT * kTileQ8 * 9];
    const Q81Block* sx = reinterpret_cast<const Q81Block*>(sx_u32);

    float acc[kRowsPerWarp][NT][4];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int y = 0; y < 4; ++y) acc[r][t][y] = 0.0f;

    constexpr int kWords = NT * kTileQ8 * 9;
    for (int kbx_base = 0; kbx_base < blocks_per_row; kbx_base += kTileBlocks) {
        const int q8_base = kbx_base * F::kQ8PerBlock;
        for (int idx = tid; idx < kWords; idx += TILED_WARPS * WARP) {
            const int t = idx / (kTileQ8 * 9);
            const int rem = idx - t * (kTileQ8 * 9);
            const Q81Block* src = x + (size_t) (t * kAttnGroups + g) * (kGroupIn / 32) + q8_base;
            sx_u32[idx] = reinterpret_cast<const uint32_t*>(src)[rem];
        }
        __syncthreads();

#pragma unroll
        for (int m = 0; m < kTileBlocks / F::kStride; ++m) {
#pragma unroll
            for (int y = 0; y < 4; ++y) {
                const int kbx_local = F::kStride * m + F::kbx_step(y, lane);
                const int kbx = kbx_base + kbx_local;
                typename F::W wv[kRowsPerWarp];
#pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    if (row_base + r < kAttnOutRank) {
                        wv[r] = F::load(wg + (size_t) (row_base + r) * blocks_per_row + kbx, iqs);
                    }
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const Q81Block* bx = sx + t * kTileQ8 + kbx_local * F::kQ8PerBlock;
#pragma unroll
                    for (int r = 0; r < kRowsPerWarp; ++r) {
                        if (row_base + r < kAttnOutRank) {
                            acc[r][t][y] += F::apply(wv[r], bx, iqs);
                        }
                    }
                }
            }
        }
        if (kbx_base + kTileBlocks < blocks_per_row) __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int row = row_base + r;
        if (row >= kAttnOutRank) break;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float tmp = acc[r][t][0];
#pragma unroll
            for (int y = 1; y < 4; ++y) tmp += acc[r][t][y];
            tmp = warp_sum(tmp);
            if (lane == 0) y_out[(size_t) t * (kAttnGroups * kAttnOutRank) + (size_t) g * kAttnOutRank + row] = tmp;
        }
    }
}

template <typename F, int NT>
void launch_nt(const typename F::Block* w, const Q81Block* x, float* oa, cudaStream_t s) {
    constexpr int kRowsPerBlock = TILED_WARPS * (NT <= 4 ? 2 : 1);
    const dim3 grid((kAttnOutRank + kRowsPerBlock - 1) / kRowsPerBlock, kAttnGroups), block(WARP, TILED_WARPS);
    wo_a_grouped_tokens_kernel<F, NT><<<grid, block, 0, s>>>(w, x, oa);
}

template <typename F>
void launch(const void* wo_a, const void* xq, float* oa, int n_tokens, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(wo_a);
    const auto* x = static_cast<const Q81Block*>(xq);
    switch (n_tokens) {
        case 1: launch_nt<F, 1>(w, x, oa, s); break;
        case 2: launch_nt<F, 2>(w, x, oa, s); break;
        case 3: launch_nt<F, 3>(w, x, oa, s); break;
        case 4: launch_nt<F, 4>(w, x, oa, s); break;
        case 5: launch_nt<F, 5>(w, x, oa, s); break;
        case 6: launch_nt<F, 6>(w, x, oa, s); break;
        case 7: launch_nt<F, 7>(w, x, oa, s); break;
        default: launch_nt<F, 8>(w, x, oa, s); break;
    }
}

}  // namespace

bool wo_a_grouped(int type, const void* wo_a, const void* xq, float* oa, int n_tokens, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (type != 14 && type != 13 && type != 8) return false;
    if (n_tokens < 1 || n_tokens > 8) throw std::invalid_argument("wo_a_grouped: tokens");
    if (type == 14) launch<Q6Fmt>(wo_a, xq, oa, n_tokens, s);
    else if (type == 13) launch<Q5Fmt>(wo_a, xq, oa, n_tokens, s);
    else launch<Q8Fmt>(wo_a, xq, oa, n_tokens, s);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("wo_a_grouped: launch failed");
    return true;
}

}  // namespace basalt::models::deepseek41
