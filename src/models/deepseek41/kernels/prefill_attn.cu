// DeepSeek-V4.1 prompt-chunk sparse MQA on tensor cores: one block per (chunk of 64 keys, group of 16 heads, token).
// The key rows are gathered once into shared memory and serve as both K and V. The chunk statistics and the merge with
// the sink follow the layout of the scalar kernel in attn_mqa.cu.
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
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "basalt/models/deepseek41/prefill_attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "cache_rows.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <stdexcept>
#include <string>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kMmaCells = 32;
constexpr int kLd = kAttnHeadDim + 8;   // 520 halves (zero bank conflicts for ldmatrix)
constexpr int kPLd = kMmaCells + 8;     // 40 halves
constexpr int kBlockHeads = 32;         // 2 blocks of 32 heads = 64 heads total
constexpr int kThreads = 512;           // 16 warps/block (4 warps/sub-core)

constexpr size_t kSmemBytes = (size_t) (kBlockHeads * kLd + kMmaCells * kLd + kBlockHeads * kPLd) * 2 +
                              (2 * (size_t) kBlockHeads * kMmaCells + 2 * kBlockHeads) * sizeof(float) +
                              kMmaCells * sizeof(int);

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t) __cvta_generic_to_shared(p)));
}

__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t) __cvta_generic_to_shared(p)));
}

__device__ __forceinline__ void mma16816_f32(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t codes, __half2 scale) {
    const __half2 h = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) codes, __NV_E4M3)), scale);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 fp4x8_to_h8(uint32_t codes, __half2 scale) {
    const uint32_t lo = codes & 0x0f0f0f0fu, hi = (codes >> 4) & 0x0f0f0f0fu;
    const uint32_t l = ((lo & 0x07070707u) << 1) | ((lo & 0x08080808u) << 4);
    const uint32_t h = ((hi & 0x07070707u) << 1) | ((hi & 0x08080808u) << 4);
    const uint32_t a = __byte_perm(l, h, 0x5140), b = __byte_perm(l, h, 0x7362);
    const __half2 k16k = __float2half2_rn(16384.0f);
    uint32_t out[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t bits = __byte_perm(p < 2 ? a : b, 0u, (p & 1) ? 0x3424 : 0x1404);
        const __half2 v = __hmul2(__hmul2(*reinterpret_cast<const __half2*>(&bits), k16k), scale);
        out[p] = *reinterpret_cast<const uint32_t*>(&v);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

__device__ __forceinline__ void rotate_pair(float& x0, float& x1, float pos, float step, float mscale, bool inverse) {
    float s, c;
    sincosf(pos * step, &s, &c);
    c *= mscale;
    s *= mscale;
    if (inverse) s = -s;
    const float a = x0 * c - x1 * s;
    const float b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}

// Single-pass fused Flash-MLA kernel for DeepSeek-V4.1 prompt chunks:
// - 2 blocks per token (32 heads/block, 16 warps = 512 threads): eliminates o_part global write/read, mqa_tc_merge,
//   and redundant Q reloads (1x Q load instead of 10x).
// - 16 threads/key coalesced 128-bit loads directly from FP8 window (528 B) and FP4 compressed (288 B) rows.
// - 2x-rate FP16-accumulate MMA (mma.m16n8k16.f16.f16.f16.f16) flushed to FP32 per 32-dim pair (QK^T) and per 32-key
//   tile (PV), hardware __expf softmax, and fused in-register inverse RoPE on dims 448..511.
template <bool kPacked>
__global__ void __launch_bounds__(kThreads, 1) mqa_tc_fused_kernel(MqaArgs a, bool sparse) {
    extern __shared__ __align__(128) unsigned char smraw[];
    constexpr int M = kBlockHeads;
    uint16_t* qh = reinterpret_cast<uint16_t*>(smraw);
    uint16_t* ks = qh + M * kLd;
    uint16_t* ph = ks + kMmaCells * kLd;
    float* sp = reinterpret_cast<float*>(ph + M * kPLd);   // [2][M][32]
    float* alpha_s = sp + 2 * M * kMmaCells;
    float* l_s = alpha_s + M;
    int* row_ok = reinterpret_cast<int*>(l_s + M);

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int h0 = (int) blockIdx.x * M, t = (int) blockIdx.y;
    const int id = lane >> 3, r8 = lane & 7;
    const int rg = w & 1;
    const int kh = (w >> 1) & 1;
    const int cp = w >> 2;   // 0..3 (8 keys/warp)
    const int dq = w >> 1;   // 0..7 (64 dims/warp)
    const int c_load = tid >> 4, l16 = tid & 15;

    // Load scaled Q (32 x 512 floats = 4096 float4 = 8 float4/thread) -> FP16 in smem.
    const float4* qg4 = reinterpret_cast<const float4*>(a.q + ((size_t) t * kAttnHeads + h0) * kAttnHeadDim);
    const float sc_q = a.scale;
#pragma unroll
    for (int i = tid; i < M * (kAttnHeadDim / 4); i += kThreads) {
        const float4 v = qg4[i];
        const __half2 h01 = __floats2half2_rn(v.x * sc_q, v.y * sc_q);
        const __half2 h23 = __floats2half2_rn(v.z * sc_q, v.w * sc_q);
        const int h = i >> 7, e4 = i & 127;
        *reinterpret_cast<uint2*>(qh + h * kLd + e4 * 4) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }

    float m[2], l[2];
    m[0] = a.sinks[h0 + w * 2];
    m[1] = a.sinks[h0 + w * 2 + 1];
    l[0] = 1.f;
    l[1] = 1.f;
    if (tid < M) l_s[tid] = 1.f;

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    const int wn = a.win_n[t];
    const int64_t wstart = a.win_start[t];
    const int wcap = a.win_cap;
    const int n_sel = sparse ? a.n_sel : 0;
    const int comp_lim = sparse ? a.comp_limit[t] : 0;
    const int32_t* sel_row = sparse ? (a.sel + (size_t) t * n_sel) : nullptr;
    const uint8_t* win_base = static_cast<const uint8_t*>(a.win);
    const uint8_t* comp_base = static_cast<const uint8_t*>(a.comp);

    auto run_mma_tile = [&]() {
        // S = Q K^T (full-rate FP32-accumulate m16n8k16 MMA across all 8 x 32-dim tiles).
        {
            float cf[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int kb = (kh * 16 + kk * 2) * 16;
                uint32_t b[4], ah0[4], ah1[4];
                ldsm4(b, ks + (cp * 8 + r8) * kLd + kb + id * 8);
                ldsm4(ah0, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kb + (id >> 1) * 8);
                ldsm4(ah1, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kb + 16 + (id >> 1) * 8);
                mma16816_f32(cf, ah0, b[0], b[1]);
                mma16816_f32(cf, ah1, b[2], b[3]);
            }
            const int row = rg * 16 + (lane >> 2);
            const int col = cp * 8 + (lane & 3) * 2;
            sp[(kh * M + row) * 32 + col] = cf[0];
            sp[(kh * M + row) * 32 + col + 1] = cf[1];
            sp[(kh * M + row + 8) * 32 + col] = cf[2];
            sp[(kh * M + row + 8) * 32 + col + 1] = cf[3];
        }
        __syncthreads();

        // Online softmax: 2 heads/warp, 1 lane/key.
        const bool valid_lane = row_ok[lane] != 0;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = w * 2 + hh;
            const float sc = valid_lane ? (sp[h * 32 + lane] + sp[(M + h) * 32 + lane]) : -INFINITY;
            float mx = sc;
#pragma unroll
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float nm = fmaxf(m[hh], mx);
            const float alpha = __expf(m[hh] - nm);
            const float p = valid_lane ? __expf(sc - nm) : 0.f;
            float sum = p;
#pragma unroll
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            l[hh] = l[hh] * alpha + sum;
            m[hh] = nm;
            ph[h * kPLd + lane] = __half_as_ushort(__float2half_rn(p));
            if (lane == 0) {
                alpha_s[h] = alpha;
                l_s[h] = l[hh];
            }
        }
        __syncthreads();

        // O = O * alpha + P V (full-rate FP32-accumulate m16n8k16 MMA directly into acc[]).
        {
            const float a0 = alpha_s[rg * 16 + (lane >> 2)], a1 = alpha_s[rg * 16 + (lane >> 2) + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] *= a0; acc[j][1] *= a0;
                acc[j][2] *= a1; acc[j][3] *= a1;
            }
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                uint32_t ah[4];
                ldsm4(ah, ph + (rg * 16 + (id & 1) * 8 + r8) * kPLd + s2 * 16 + (id >> 1) * 8);
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    uint32_t b[4];
                    ldsm4t(b, ks + (s2 * 16 + (id & 1) * 8 + r8) * kLd + dq * 64 + jj * 16 + (id >> 1) * 8);
                    mma16816_f32(acc[2 * jj], ah, b[0], b[1]);
                    mma16816_f32(acc[2 * jj + 1], ah, b[2], b[3]);
                }
            }
        }
    };

    // Phase 1: Window rows (FP8 packed with register prefetch, or FP16).
    if constexpr (kPacked) {
        auto fetch_win = [&](int j0, bool& vc_out, uint4& u0_out, uint4& u1_out, uint8_t& sc_out) {
            const int j = j0 + c_load;
            vc_out = j < wn;
            u0_out = make_uint4(0, 0, 0, 0);
            u1_out = make_uint4(0, 0, 0, 0);
            sc_out = 0;
            if (vc_out) {
                int r = (int) ((wstart + j) % wcap);
                if (r < 0) r += wcap;
                const uint8_t* row = win_base + (size_t) r * kWinRowBytes;
                u0_out = reinterpret_cast<const uint4*>(row)[l16 * 2];
                u1_out = reinterpret_cast<const uint4*>(row)[l16 * 2 + 1];
                sc_out = row[kLatent + l16];
            }
        };
        bool vc_pf = false;
        uint4 u0_pf = make_uint4(0, 0, 0, 0), u1_pf = make_uint4(0, 0, 0, 0);
        uint8_t sc_pf = 0;
        if (wn > 0) fetch_win(0, vc_pf, u0_pf, u1_pf, sc_pf);
        for (int j0 = 0; j0 < wn; j0 += kMmaCells) {
            __syncthreads();
            if (l16 == 0) row_ok[c_load] = vc_pf ? 1 : 0;
            uint16_t* dst = ks + c_load * kLd + l16 * 32;
            if (vc_pf) {
                const __half2 hs = __float2half2_rn(rows::ue8m0_value(sc_pf));
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    e4m3x2_to_h2(u0_pf.x & 0xffffu, hs), e4m3x2_to_h2(u0_pf.x >> 16, hs),
                    e4m3x2_to_h2(u0_pf.y & 0xffffu, hs), e4m3x2_to_h2(u0_pf.y >> 16, hs));
                *reinterpret_cast<uint4*>(dst + 8) = make_uint4(
                    e4m3x2_to_h2(u0_pf.z & 0xffffu, hs), e4m3x2_to_h2(u0_pf.z >> 16, hs),
                    e4m3x2_to_h2(u0_pf.w & 0xffffu, hs), e4m3x2_to_h2(u0_pf.w >> 16, hs));
                *reinterpret_cast<uint4*>(dst + 16) = make_uint4(
                    e4m3x2_to_h2(u1_pf.x & 0xffffu, hs), e4m3x2_to_h2(u1_pf.x >> 16, hs),
                    e4m3x2_to_h2(u1_pf.y & 0xffffu, hs), e4m3x2_to_h2(u1_pf.y >> 16, hs));
                *reinterpret_cast<uint4*>(dst + 24) = make_uint4(
                    e4m3x2_to_h2(u1_pf.z & 0xffffu, hs), e4m3x2_to_h2(u1_pf.z >> 16, hs),
                    e4m3x2_to_h2(u1_pf.w & 0xffffu, hs), e4m3x2_to_h2(u1_pf.w >> 16, hs));
            } else {
                const uint4 z = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst) = z;
                *reinterpret_cast<uint4*>(dst + 8) = z;
                *reinterpret_cast<uint4*>(dst + 16) = z;
                *reinterpret_cast<uint4*>(dst + 24) = z;
            }
            __syncthreads();
            if (j0 + kMmaCells < wn) fetch_win(j0 + kMmaCells, vc_pf, u0_pf, u1_pf, sc_pf);
            run_mma_tile();
        }
    } else {
        for (int j0 = 0; j0 < wn; j0 += kMmaCells) {
            __syncthreads();
            const int j = j0 + c_load;
            const bool vc = j < wn;
            int r = -1;
            if (vc) {
                r = (int) ((wstart + j) % wcap);
                if (r < 0) r += wcap;
            }
            if (l16 == 0) row_ok[c_load] = vc ? 1 : 0;
            uint16_t* dst = ks + c_load * kLd + l16 * 32;
            if (vc) {
                const uint4* src = reinterpret_cast<const uint4*>(win_base + (size_t) r * kAttnHeadDim * 2) + l16 * 4;
                *reinterpret_cast<uint4*>(dst) = src[0];
                *reinterpret_cast<uint4*>(dst + 8) = src[1];
                *reinterpret_cast<uint4*>(dst + 16) = src[2];
                *reinterpret_cast<uint4*>(dst + 24) = src[3];
            } else {
                const uint4 z = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst) = z;
                *reinterpret_cast<uint4*>(dst + 8) = z;
                *reinterpret_cast<uint4*>(dst + 16) = z;
                *reinterpret_cast<uint4*>(dst + 24) = z;
            }
            __syncthreads();
            run_mma_tile();
        }
    }

    // Phase 2: Selected compressed rows (FP4 packed with scattered-DRAM register prefetch, or FP16).
    if constexpr (kPacked) {
        auto fetch_comp = [&](int j0, int& r_out, uint4& q_out, uint16_t& sc_out) {
            r_out = -1;
            q_out = make_uint4(0, 0, 0, 0);
            sc_out = 0;
            const int j = j0 + c_load;
            if (j < n_sel) {
                const int id_c = sel_row[j];
                if (id_c >= 0 && id_c < comp_lim) {
                    r_out = id_c;
                    const uint8_t* row = comp_base + (size_t) id_c * kCompRowBytes;
                    q_out = reinterpret_cast<const uint4*>(row)[l16];
                    sc_out = reinterpret_cast<const uint16_t*>(row + kLatent / 2)[l16];
                }
            }
        };
        int r_pf = -1;
        uint4 q_pf = make_uint4(0, 0, 0, 0);
        uint16_t sc_pf = 0;
        if (n_sel > 0) fetch_comp(0, r_pf, q_pf, sc_pf);
        for (int j0 = 0; j0 < n_sel; j0 += kMmaCells) {
            const bool any = __syncthreads_or(r_pf >= 0);
            if (!any) {
                if (j0 + kMmaCells < n_sel) fetch_comp(j0 + kMmaCells, r_pf, q_pf, sc_pf);
                continue;
            }
            if (l16 == 0) row_ok[c_load] = r_pf >= 0 ? 1 : 0;
            uint16_t* dst = ks + c_load * kLd + l16 * 32;
            if (r_pf >= 0) {
                const __half2 hs0 = __half2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc_pf & 0xffu), __NV_E4M3)));
                const __half2 hs1 = __half2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc_pf >> 8), __NV_E4M3)));
                *reinterpret_cast<uint4*>(dst) = fp4x8_to_h8(q_pf.x, hs0);
                *reinterpret_cast<uint4*>(dst + 8) = fp4x8_to_h8(q_pf.y, hs0);
                *reinterpret_cast<uint4*>(dst + 16) = fp4x8_to_h8(q_pf.z, hs1);
                *reinterpret_cast<uint4*>(dst + 24) = fp4x8_to_h8(q_pf.w, hs1);
            } else {
                const uint4 z = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst) = z;
                *reinterpret_cast<uint4*>(dst + 8) = z;
                *reinterpret_cast<uint4*>(dst + 16) = z;
                *reinterpret_cast<uint4*>(dst + 24) = z;
            }
            __syncthreads();
            if (j0 + kMmaCells < n_sel) fetch_comp(j0 + kMmaCells, r_pf, q_pf, sc_pf);
            run_mma_tile();
        }
    } else {
        for (int j0 = 0; j0 < n_sel; j0 += kMmaCells) {
            const int j = j0 + c_load;
            int r = -1;
            if (j < n_sel) {
                const int id_c = sel_row[j];
                if (id_c >= 0 && id_c < comp_lim) r = id_c;
            }
            const bool any = __syncthreads_or(r >= 0);
            if (!any) continue;
            if (l16 == 0) row_ok[c_load] = r >= 0 ? 1 : 0;
            uint16_t* dst = ks + c_load * kLd + l16 * 32;
            if (r >= 0) {
                const uint4* src = reinterpret_cast<const uint4*>(comp_base + (size_t) r * kAttnHeadDim * 2) + l16 * 4;
                *reinterpret_cast<uint4*>(dst) = src[0];
                *reinterpret_cast<uint4*>(dst + 8) = src[1];
                *reinterpret_cast<uint4*>(dst + 16) = src[2];
                *reinterpret_cast<uint4*>(dst + 24) = src[3];
            } else {
                const uint4 z = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst) = z;
                *reinterpret_cast<uint4*>(dst + 8) = z;
                *reinterpret_cast<uint4*>(dst + 16) = z;
                *reinterpret_cast<uint4*>(dst + 24) = z;
            }
            __syncthreads();
            run_mma_tile();
        }
    }

    __syncthreads();
    // Normalize, apply fused inverse RoPE on dims 448..511 (dq == 7), and store float2 to a.out.
    const int row = rg * 16 + (lane >> 2);
    const float i0 = 1.f / l_s[row], i1 = 1.f / l_s[row + 8];
    const float pos_f = (float) a.pos[t];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int dd = dq * 64 + j * 8 + (lane & 3) * 2;
        float x0 = acc[j][0] * i0, x1 = acc[j][1] * i0;
        float y0 = acc[j][2] * i1, y1 = acc[j][3] * i1;
        if (dq == 7) {
            const float step = a.rope.step[(dd - kAttnNopeDim) >> 1];
            rotate_pair(x0, x1, pos_f, step, a.rope.mscale, true);
            rotate_pair(y0, y1, pos_f, step, a.rope.mscale, true);
        }
        *reinterpret_cast<float2*>(a.out + ((size_t) t * kAttnHeads + h0 + row) * kAttnHeadDim + dd) = make_float2(x0, x1);
        *reinterpret_cast<float2*>(a.out + ((size_t) t * kAttnHeads + h0 + row + 8) * kAttnHeadDim + dd) = make_float2(y0, y1);
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <bool kPacked>
void launch_fused(const MqaArgs& a, bool sparse, cudaStream_t s) {
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64 || !attr[dev].load(std::memory_order_acquire)) {
        cudaFuncSetAttribute(mqa_tc_fused_kernel<kPacked>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmemBytes);
        if (dev >= 0 && dev < 64) attr[dev].store(true, std::memory_order_release);
    }
    mqa_tc_fused_kernel<kPacked><<<dim3(kAttnHeads / kBlockHeads, a.n_tokens), kThreads, kSmemBytes, s>>>(a, sparse);
    check("mqa_tc_fused");
}

}  // namespace

void sparse_mqa_tc(const MqaArgs& a, float* workspace, void* stream) {
    (void) workspace;
    const bool packed = a.win_type == LatentType::Fp8;
    if (a.n_tokens < 1 || a.n_sel > 512 || a.n_sel < 0 || (a.win_type != LatentType::Fp8 && a.win_type != LatentType::F16) ||
        (a.sel && a.n_sel > 0 && a.comp_type != (packed ? LatentType::Fp4 : LatentType::F16)))
        throw std::invalid_argument("sparse_mqa_tc: arguments");
    cudaStream_t s = (cudaStream_t) stream;
    const bool sparse = a.sel != nullptr && a.n_sel > 0;
    if (packed) launch_fused<true>(a, sparse, s);
    else launch_fused<false>(a, sparse, s);
}

}  // namespace basalt::models::deepseek41
