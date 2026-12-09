// src/models/qwen4exp/kernels/dflash2.cu - Qwen3.8-Flash-Next DFlash 2 block-diffusion drafter CUDA kernels.
// Compiled WITHOUT --use_fast_math so conv2 exact IEEE rounding (`__fmul_rn` / `__fmaf_rn`) matches bitwise across kernels.
#include "basalt/models/qwen4exp/kernels/dflash2_kernels.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::qwen4exp {
namespace {

using basalt::kernels::launch_pdl;
using basalt::kernels::pdl_launch_dependents;
using basalt::kernels::pdl_wait;
using basalt::kernels::q8_1_ds;
using basalt::kernels::q8_1_finite;
using basalt::kernels::q8_1_quant;

constexpr int kThreads = 256;
constexpr int kQ8Block = 34;
constexpr int kTopChunk = 4096;

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "ggml block_q8_1");

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("qwen4exp dflash2 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float bf16f(uint16_t u) { return __uint_as_float((uint32_t) u << 16); }
__device__ __forceinline__ uint16_t f2bf16(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }

__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float softcap_val(float v, float cap) {
    return cap > 0.f ? cap * fast_tanh(v / cap) : v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

__device__ __forceinline__ float block_sum128(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[w] = v;
    __syncthreads();
    return red[0] + red[1] + red[2] + red[3];
}

__device__ __forceinline__ float block_sum512(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) s += red[j];
    return s;
}

__device__ __forceinline__ bool better_cand(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}

__device__ __forceinline__ bool strict_better(float a, int ia, int ja, float b, int ib, int jb) {
    return a > b || (a == b && (ia < ib || (ia == ib && ja < jb)));
}

// ---- context tap gathering & fc Q8_0 slice split ----------------------------------------------------------------------

// Grid (rows, 5 * (W / 256)): 256 threads/CTA.
template <int W>
__global__ void __launch_bounds__(256) pack_tap_bf16_kernel(const float* __restrict__ tap, int64_t tap_stride,
                                                            uint16_t* __restrict__ out) {
    static_assert(W % 256 == 0, "W must be divisible by 256");
    constexpr int kCtasPerSlot = W / 256;
    pdl_launch_dependents();
    pdl_wait();
    const int r = (int) blockIdx.x;
    const int by = (int) blockIdx.y;
    const int slot = by / kCtasPerSlot;
    const int col = (by - slot * kCtasPerSlot) * 256 + (int) threadIdx.x;
    out[(int64_t) r * (kDf2Targets * W) + (int64_t) by * 256 + (int) threadIdx.x] =
        f2bf16(tap[(int64_t) slot * tap_stride + (int64_t) r * W + col]);
}

// Grid (rows, W / 256): 256 threads/CTA; averages hc streams of R([rows][hc][W]) into slot's BF16 cols.
template <int W>
__global__ void __launch_bounds__(256) pack_prefill_tap_bf16_kernel(const float* __restrict__ R, int hc, int slot,
                                                                    uint16_t* __restrict__ dst) {
    static_assert(W % 256 == 0, "W must be divisible by 256");
    const int r = (int) blockIdx.x;
    const int col = (int) blockIdx.y * 256 + (int) threadIdx.x;
    const float* base = R + ((int64_t) r * hc) * W + col;
    float s = 0.f;
    if (hc == 4) {
        s = 0.25f * ((base[0] + base[W]) + (base[2 * W] + base[3 * W]));
    } else {
        for (int c = 0; c < hc; ++c) s += base[(int64_t) c * W];
        s /= (float) hc;
    }
    dst[(int64_t) r * (kDf2Targets * W) + (int64_t) slot * W + col] = f2bf16(s);
}

// Splits [W][5 * W] Q8_0 into 5 contiguous [W][W] Q8_0 submatrices.
template <int W>
__global__ void __launch_bounds__(256) split_fc_q8_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    static_assert(W % 32 == 0, "W must be divisible by 32");
    constexpr int kHeadNb = W / 32;
    constexpr int kFullRowBlocks = kDf2Targets * kHeadNb;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) W * kFullRowBlocks) return;
    const int row = (int) (idx / kFullRowBlocks);
    const int blk = (int) (idx % kFullRowBlocks);
    const int part = blk / kHeadNb;
    const int pb = blk - part * kHeadNb;
    const uint8_t* s = src + idx * kQ8Block;
    uint8_t* d = dst + (((int64_t) part * W + row) * kHeadNb + pb) * kQ8Block;
#pragma unroll
    for (int i = 0; i < 17; ++i) reinterpret_cast<uint16_t*>(d)[i] = reinterpret_cast<const uint16_t*>(s)[i];
}

// ---- block inputs (anchor FP32 embedding + mask FP32 embedding) -------------------------------------------------------

template <int W>
__global__ void __launch_bounds__(kThreads) block_inputs_batch_kernel(const float* __restrict__ anchor_emb,
                                                                      const float* __restrict__ mask_emb, int block,
                                                                      float* __restrict__ x) {
    static_assert(W % kThreads == 0, "W must be divisible by kThreads");
    constexpr int kPer = W / kThreads;
    pdl_launch_dependents();
    pdl_wait();
    const int t = (int) blockIdx.x, s = (int) blockIdx.y;
    const float* src = (t == 0) ? (anchor_emb + (int64_t) s * W) : mask_emb;
    float* dst = x + ((int64_t) s * block + t) * W;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = (int) threadIdx.x + i * kThreads;
        dst[c] = src[c];
    }
}

// ---- dynamic 2-tap group-16 causal convolutions ----------------------------------------------------------------------

template <int W>
__global__ void __launch_bounds__(kThreads) conv2_pack_kernel(const float* __restrict__ z, const float* __restrict__ dyn,
                                                              int64_t ld_dyn, const float* __restrict__ base, int block,
                                                              uint16_t* __restrict__ act_bf16, float* __restrict__ y_opt) {
    static_assert(W % kThreads == 0 && W % kDf2ConvGroup == 0, "W must divide kThreads and kDf2ConvGroup");
    constexpr int kPer = W / kThreads;
    constexpr int kConvGroups = W / kDf2ConvGroup;
    pdl_launch_dependents();
    pdl_wait();
    const int r = (int) blockIdx.x;
    const int t = r % block;
    const float* dr = dyn + (int64_t) r * ld_dyn;
    const float* zr = z + (int64_t) r * W;
    const float* zp = zr - W;
    uint16_t* ar = act_bf16 + (int64_t) r * W;
    float* yr = y_opt ? y_opt + (int64_t) r * W : nullptr;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = (int) threadIdx.x + i * kThreads;
        const int g = c / kDf2ConvGroup;
        float acc = __fmul_rn(base[c] + dr[g], zr[c]);
        if (t > 0) acc = __fmaf_rn(base[W + c] + dr[kConvGroups + g], zp[c], acc);
        ar[c] = f2bf16(acc);
        if (yr) yr[c] = acc;
    }
}

template <int W>
__global__ void __launch_bounds__(kThreads) conv2_add_kernel(const float* __restrict__ z, const float* __restrict__ dyn,
                                                             int64_t ld_dyn, const float* __restrict__ base, int block,
                                                             float* __restrict__ x) {
    static_assert(W % kThreads == 0 && W % kDf2ConvGroup == 0, "W must divide kThreads and kDf2ConvGroup");
    constexpr int kPer = W / kThreads;
    constexpr int kConvGroups = W / kDf2ConvGroup;
    pdl_launch_dependents();
    pdl_wait();
    const int r = (int) blockIdx.x;
    const int t = r % block;
    const float* dr = dyn + (int64_t) r * ld_dyn + 2 * kConvGroups;
    const float* b2 = base + 2 * W;
    const float* zr = z + (int64_t) r * W;
    const float* zp = zr - W;
    float* xr = x + (int64_t) r * W;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = (int) threadIdx.x + i * kThreads;
        const int g = c / kDf2ConvGroup;
        float acc = __fmul_rn(b2[c] + dr[g], zr[c]);
        if (t > 0) acc = __fmaf_rn(b2[W + c] + dr[kConvGroups + g], zp[c], acc);
        xr[c] += acc;
    }
}

template <int W>
__global__ void __launch_bounds__(512) conv2_add_norm_pack_kernel(const float* __restrict__ z,
                                                                  const float* __restrict__ dyn, int64_t ld_dyn,
                                                                  const float* __restrict__ base, int block,
                                                                  float* __restrict__ x, const float* __restrict__ norm_w,
                                                                  float eps, uint16_t* __restrict__ act_bf16,
                                                                  float* __restrict__ xn_out) {
    static_assert(W % 512 == 0 && W % kDf2ConvGroup == 0, "W must divide 512 and kDf2ConvGroup");
    constexpr int kPer512 = W / 512;
    constexpr int kConvGroups = W / kDf2ConvGroup;
    pdl_wait();
    __shared__ float red[16];
    const int tid = threadIdx.x;
    const float* b2 = base + 2 * W;
    float wv[kPer512], b0v[kPer512], b1v[kPer512];
#pragma unroll
    for (int j = 0; j < kPer512; ++j) {
        const int c = tid + j * 512;
        wv[j] = norm_w[c];
        b0v[j] = b2[c];
        b1v[j] = b2[W + c];
    }
    const int r = (int) blockIdx.x;
    const int t = r % block;
    const float* dr = dyn + (int64_t) r * ld_dyn + 2 * kConvGroups;
    const float* zr = z + (int64_t) r * W;
    const float* zp = zr - W;
    float* xr = x + (int64_t) r * W;
    float xv[kPer512];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kPer512; ++j) {
        const int c = tid + j * 512;
        const int g = c / kDf2ConvGroup;
        float acc = __fmul_rn(b0v[j] + dr[g], zr[c]);
        if (t > 0) acc = __fmaf_rn(b1v[j] + dr[kConvGroups + g], zp[c], acc);
        xv[j] = xr[c] + acc;
        xr[c] = xv[j];
        ss = fmaf(xv[j], xv[j], ss);
    }
    const float inv = rsqrtf(block_sum512(ss, red) / (float) W + eps);
    uint16_t* ar = act_bf16 + (int64_t) r * W;
    float* yr = xn_out ? xn_out + (int64_t) r * W : nullptr;
    pdl_launch_dependents();
#pragma unroll
    for (int j = 0; j < kPer512; ++j) {
        const int c = tid + j * 512;
        const float v = xv[j] * inv * wv[j];
        if (yr) yr[c] = v;
        ar[c] = f2bf16(v);
    }
}

template <int W>
__global__ void __launch_bounds__(512) rms_norm_add_pack_kernel(const float* __restrict__ res,
                                                                 const float* __restrict__ norm_w, float eps,
                                                                 float* __restrict__ x, uint16_t* __restrict__ act_bf16,
                                                                 float* __restrict__ xn_out) {
    static_assert(W % 512 == 0, "W must divide 512");
    constexpr int kPer512 = W / 512;
    pdl_wait();
    __shared__ float red[16];
    const int tid = threadIdx.x;
    float wv[kPer512];
#pragma unroll
    for (int j = 0; j < kPer512; ++j) wv[j] = norm_w[tid + j * 512];
    const int r = (int) blockIdx.x;
    float* xr = x + (int64_t) r * W;
    const float* rr = res + (int64_t) r * W;
    float xv[kPer512];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kPer512; ++j) {
        const int c = tid + j * 512;
        xv[j] = xr[c] + rr[c];
        xr[c] = xv[j];
        ss = fmaf(xv[j], xv[j], ss);
    }
    const float inv = rsqrtf(block_sum512(ss, red) / (float) W + eps);
    uint16_t* ar = act_bf16 + (int64_t) r * W;
    float* yr = xn_out ? xn_out + (int64_t) r * W : nullptr;
    pdl_launch_dependents();
#pragma unroll
    for (int j = 0; j < kPer512; ++j) {
        const int c = tid + j * 512;
        const float v = xv[j] * inv * wv[j];
        if (yr) yr[c] = v;
        ar[c] = f2bf16(v);
    }
}

__global__ void __launch_bounds__(256) swiglu_pack_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                          int64_t total, uint16_t* __restrict__ act_bf16,
                                                          float* __restrict__ h_opt) {
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const float gv = gate[i], uv = up[i];
        const float hv = gv / (1.0f + expf(-gv)) * uv;
        act_bf16[i] = f2bf16(hv);
        if (h_opt) h_opt[i] = hv;
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) swiglu_pack_vec4_kernel(const float4* __restrict__ gate, const float4* __restrict__ up,
                                                               int64_t total4, uint2* __restrict__ act_bf16,
                                                               float4* __restrict__ h_opt) {
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total4) {
        const float4 g = gate[i], u = up[i];
        const float4 h = make_float4(g.x / (1.0f + expf(-g.x)) * u.x, g.y / (1.0f + expf(-g.y)) * u.y,
                                     g.z / (1.0f + expf(-g.z)) * u.z, g.w / (1.0f + expf(-g.w)) * u.w);
        const __nv_bfloat162 lo = __floats2bfloat162_rn(h.x, h.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(h.z, h.w);
        act_bf16[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        if (h_opt) h_opt[i] = h;
    }
    pdl_launch_dependents();
}

// ---- block QK RMSNorm + NeoX RoPE + ring KV write --------------------------------------------------------------------

struct Df2RopeFreq {
    float inv[kDf2HeadDim / 2];
};

Df2RopeFreq make_df2_rope(float rope_base) {
    Df2RopeFreq r{};
    for (int i = 0; i < kDf2HeadDim / 2; ++i)
        r.inv[i] = (float) std::pow((double) rope_base, -2.0 * (double) i / (double) kDf2HeadDim);
    return r;
}

template <int H, int KVH>
__global__ void __launch_bounds__(kDf2HeadDim) block_qk_prep_batch_kernel(
    const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm, float eps,
    const __grid_constant__ Df2RopeFreq rope, const int32_t* __restrict__ meta, int block, float* __restrict__ q_out,
    const __grid_constant__ Df2BatchKv kv, int64_t cap) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float red[4];
    __shared__ float y_sh[kDf2HeadDim];
    const int r = (int) blockIdx.x;
    const int s = r / block;
    const int t = r - s * block;
    const int h = (int) blockIdx.y;
    const int d = threadIdx.x;
    const int lane = d & 31, warp = d >> 5;
    const bool is_q = h < H;
    const int head = is_q ? h : h - H;
    const float xv = is_q ? q[((int64_t) r * H + head) * kDf2HeadDim + d]
                          : kb[((int64_t) r * KVH + head) * kDf2HeadDim + d];
    const float ws = warp_sum(xv * xv);
    if (lane == 0) red[warp] = ws;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.f / (float) kDf2HeadDim) + eps);
    float y = xv * inv * (is_q ? q_norm[d] : k_norm[d]);
    y_sh[d] = y;
    __syncthreads();
    const int pair = d & 63;
    const int32_t p = meta[2 * s + 1] + t;
    float sn = 0.f, cs = 1.f;
    __sincosf((float) p * rope.inv[pair], &sn, &cs);
    const float rot = (d < 64) ? (y_sh[pair] * cs - y_sh[pair + 64] * sn) : (y_sh[pair] * sn + y_sh[pair + 64] * cs);
    if (is_q) {
        q_out[((int64_t) r * H + head) * kDf2HeadDim + d] = rot;
        return;
    }
    const int64_t cell = cap > 0 ? (int64_t) p % cap : (int64_t) p;
    const int64_t dst_off = (cell * KVH + head) * kDf2HeadDim + d;
    kv.k[s][dst_off] = __half_as_ushort(__float2half_rn(rot));
    kv.v[s][dst_off] = __half_as_ushort(__float2half_rn(vb[((int64_t) r * KVH + head) * kDf2HeadDim + d]));
}

template <int KVH>
__global__ void __launch_bounds__(kDf2HeadDim) kv_commit_batch_kernel(
    const float* __restrict__ kb, const float* __restrict__ vb, const float* __restrict__ k_norm, float eps,
    const __grid_constant__ Df2RopeFreq rope, const int32_t* __restrict__ pos,
    const __grid_constant__ Df2CommitSegs segs, int64_t cap) {
    pdl_wait();
    __shared__ float red[kDf2HeadDim / 32];
    __shared__ float xs[kDf2HeadDim];
    const int t = (int) blockIdx.x, head = (int) blockIdx.y, d = (int) threadIdx.x;
    const float x = kb[((int64_t) t * KVH + head) * kDf2HeadDim + d];
    const float inv = rsqrtf(block_sum128(x * x, red) / (float) kDf2HeadDim + eps);
    float y = x * inv * k_norm[d];
    xs[d] = y;
    __syncthreads();
    constexpr int half = kDf2HeadDim / 2;
    const int i = d < half ? d : d - half;
    const int32_t p = pos[t];
    float sn = 0.f, cs = 1.f;
    __sincosf((float) p * rope.inv[i], &sn, &cs);
    y = d < half ? y * cs - xs[d + half] * sn : y * cs + xs[d - half] * sn;
    const int sk = segs.at_d ? basalt::kernels::seg_of(*segs.at_d, t) : 0;
    const int64_t cell = cap > 0 ? (int64_t) p % cap : (int64_t) p;
    const int64_t at = (cell * KVH + head) * kDf2HeadDim + d;
    reinterpret_cast<__half*>(segs.k[sk])[at] = __float2half_rn(y);
    reinterpret_cast<__half*>(segs.v[sk])[at] = __float2half_rn(vb[((int64_t) t * KVH + head) * kDf2HeadDim + d]);
}

__global__ void __launch_bounds__(kDf2HeadDim) kv_commit_slots_kernel(
    const float* __restrict__ kb, const float* __restrict__ vb, const float* __restrict__ k_norm, float eps,
    const __grid_constant__ Df2RopeFreq rope, const Df2CommitSlot* __restrict__ slots, int64_t cap) {
    pdl_wait();
    __shared__ float red[kDf2HeadDim / 32];
    __shared__ float xs[kDf2HeadDim];
    const Df2CommitSlot sl = slots[blockIdx.z];
    const int t = (int) blockIdx.x;
    if (t >= sl.n) return;
    const int head = (int) blockIdx.y, d = (int) threadIdx.x, n_kv = (int) gridDim.y;
    const int row = sl.row0 + t;
    const float x = kb[((int64_t) row * n_kv + head) * kDf2HeadDim + d];
    const float inv = rsqrtf(block_sum128(x * x, red) / (float) kDf2HeadDim + eps);
    float y = x * inv * k_norm[d];
    xs[d] = y;
    __syncthreads();
    constexpr int half = kDf2HeadDim / 2;
    const int i = d < half ? d : d - half;
    const int64_t p = sl.pos0 + t;
    float sn = 0.f, cs = 1.f;
    __sincosf((float) p * rope.inv[i], &sn, &cs);
    y = d < half ? y * cs - xs[d + half] * sn : y * cs + xs[d - half] * sn;
    const int64_t cell = cap > 0 ? p % cap : p;
    const int64_t at = (cell * n_kv + head) * kDf2HeadDim + d;
    reinterpret_cast<__half*>(sl.k)[at] = __float2half_rn(y);
    reinterpret_cast<__half*>(sl.v)[at] = __float2half_rn(vb[((int64_t) row * n_kv + head) * kDf2HeadDim + d]);
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(kDf2HeadDim) kv_commit_slots_layers_kernel(
    const float* __restrict__ kb, const float* __restrict__ vb, const __grid_constant__ Df2CommitNorms norms,
    int rows_stride, int count, float eps, const __grid_constant__ Df2RopeFreq rope,
    const Df2CommitSlot* __restrict__ slots, int64_t cap) {
    pdl_wait();
    __shared__ float red[kDf2HeadDim / 32];
    __shared__ float xs[kDf2HeadDim];
    const int bz = (int) blockIdx.z;
    const int l = bz / count;
    const Df2CommitSlot sl = slots[bz];
    const int t = (int) blockIdx.x;
    if (t >= sl.n) return;
    const int head = (int) blockIdx.y, d = (int) threadIdx.x, n_kv = (int) gridDim.y;
    const int row = sl.row0 + t;
    const int64_t idx = (((int64_t) l * rows_stride + row) * n_kv + head) * kDf2HeadDim + d;
    const float x = kb[idx];
    const float inv = rsqrtf(block_sum128(x * x, red) / (float) kDf2HeadDim + eps);
    float y = x * inv * norms.k_norm[l][d];
    xs[d] = y;
    __syncthreads();
    constexpr int half = kDf2HeadDim / 2;
    const int i = d < half ? d : d - half;
    const int64_t p = sl.pos0 + t;
    float sn = 0.f, cs = 1.f;
    __sincosf((float) p * rope.inv[i], &sn, &cs);
    y = d < half ? y * cs - xs[d + half] * sn : y * cs + xs[d - half] * sn;
    const int64_t cell = cap > 0 ? p % cap : p;
    const int64_t at = (cell * n_kv + head) * kDf2HeadDim + d;
    reinterpret_cast<__half*>(sl.k)[at] = __float2half_rn(y);
    reinterpret_cast<__half*>(sl.v)[at] = __float2half_rn(vb[idx]);
    pdl_launch_dependents();
}

// ---- fused draft-row RMSNorm + BF16 & Q8_1 packing -------------------------------------------------------------------

template <int W>
__global__ void __launch_bounds__(512) norm_draft_pack_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                              float eps, int block, int n_drafts,
                                                              uint16_t* __restrict__ act_bf16, Q81* __restrict__ hq,
                                                              float* __restrict__ hd_opt) {
    static_assert(W % 512 == 0, "W must be divisible by 512");
    constexpr int kPer512 = W / 512;
    constexpr int kHeadNb = W / 32;
    pdl_launch_dependents();
    __shared__ float red[16];
    __shared__ float row_sh[W];
    const int tid = threadIdx.x;
    float wv[kPer512];
#pragma unroll
    for (int j = 0; j < kPer512; ++j) wv[j] = w[tid + j * 512];
    pdl_wait();
    const int out_r = (int) blockIdx.x;
    const int s = out_r / n_drafts;
    const int d = out_r - s * n_drafts;
    const float* xr = x + ((int64_t) s * block + 1 + d) * W;
    float xv[kPer512];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kPer512; ++j) {
        const int c = tid + j * 512;
        xv[j] = xr[c];
        ss = fmaf(xv[j], xv[j], ss);
    }
    const float inv = rsqrtf(block_sum512(ss, red) / (float) W + eps);
    uint16_t* ar = act_bf16 ? act_bf16 + (int64_t) out_r * W : nullptr;
    float* hr = hd_opt ? hd_opt + (int64_t) out_r * W : nullptr;
#pragma unroll
    for (int j = 0; j < kPer512; ++j) {
        const int c = tid + j * 512;
        const float v = xv[j] * inv * wv[j];
        if (ar) ar[c] = f2bf16(v);
        row_sh[c] = v;
        if (hr) hr[c] = v;
    }
    __syncthreads();
    if (hq) {
        const int warp = tid >> 5, lane = tid & 31;
        Q81* qr = hq + (int64_t) out_r * kHeadNb;
#pragma unroll
        for (int j = 0; j < kPer512; ++j) {
            const int b = warp + j * 16;
            const float xi = row_sh[b * 32 + lane];
            const float amax = warp_max(fabsf(xi));
            const float sum = warp_sum(xi);
            const float sc = q8_1_finite(amax / 127.0f);
            qr[b].qs[lane] = q8_1_quant(xi, sc, amax);
            if (lane == 0) qr[b].ds = q8_1_ds(sc, sum);
        }
    }
}

// ---- barrier-minimal exact Q8-rescored Top-16 + full-vocab tail LSE extraction ---------------------------------------

__device__ __forceinline__ int q80_word(const uint8_t* qs, int i32) {
    const auto* x = reinterpret_cast<const uint16_t*>(qs);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

__device__ __forceinline__ float q80_dot(const uint8_t* __restrict__ w, const Q81* x, int nb, int lane) {
    const int k = 2 * (lane & 3);
    float s = 0.f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const uint8_t* blk = w + (size_t) b * kQ8Block;
        const int* xq = reinterpret_cast<const int*>(x[b].qs);
        int sumi = __dp4a(q80_word(blk + 2, k), xq[k], 0);
        sumi = __dp4a(q80_word(blk + 2, k + 1), xq[k + 1], sumi);
        s += __half2float(*reinterpret_cast<const __half*>(blk)) * __low2float(x[b].ds) * (float) sumi;
    }
    return warp_sum(s);
}

__device__ __forceinline__ float q8p_dot(const void* __restrict__ planes, int64_t n_vocab, int64_t v, const Q81* x, int nb,
                                         int lane) {
    const int n_in = nb * 32;
    const int8_t* codes = static_cast<const int8_t*>(planes) + v * n_in;
    const __half* scales = reinterpret_cast<const __half*>(static_cast<const int8_t*>(planes) + n_vocab * n_in) + v * nb;
    const int half_b = lane & 1;
    float s = 0.f;
    for (int b = lane >> 1; b < nb; b += 16) {
        const int4 q = __ldg(reinterpret_cast<const int4*>(codes + b * 32 + half_b * 16));
        const int* xq = reinterpret_cast<const int*>(x[b].qs) + half_b * 4;
        int sumi = __dp4a(q.x, xq[0], 0);
        sumi = __dp4a(q.y, xq[1], sumi);
        sumi = __dp4a(q.z, xq[2], sumi);
        sumi = __dp4a(q.w, xq[3], sumi);
        s += __half2float(__ldg(scales + b)) * __low2float(x[b].ds) * (float) sumi;
    }
    return warp_sum(s);
}

__global__ void __launch_bounds__(256) top16_part_kernel(const float* logits, int n_vocab, float cap,
                                                         float2* part, float2* part_lse) {
    __shared__ float w_val[8 * kDf2TopK];
    __shared__ int w_id[8 * kDf2TopK];
    __shared__ float lse_sh[8];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = (int) blockIdx.x, chunk = (int) blockIdx.y;
    const int c0 = chunk * kTopChunk;
    const float* row = logits + (int64_t) r * n_vocab;

    pdl_wait();
    float vals[16];
    uint32_t alive = 0u;
    float tm = -INFINITY;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int col = c0 + j * 256 + tid;
        if (col < n_vocab) {
            const float v = row[col];
            vals[j] = v;
            alive |= (1u << j);
            if (part_lse) tm = fmaxf(tm, softcap_val(v, cap));
        } else {
            vals[j] = -INFINITY;
        }
    }

    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bj = -1;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (alive & (1u << j)) {
                const int col = c0 + j * 256 + tid;
                if (better_cand(vals[j], col, bv, bi)) {
                    bv = vals[j];
                    bi = col;
                    bj = j;
                }
            }
        }
        int wl = lane, wj = bj;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const int ol = __shfl_xor_sync(0xffffffffu, wl, o);
            const int oj = __shfl_xor_sync(0xffffffffu, wj, o);
            if (better_cand(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                wl = ol;
                wj = oj;
            }
        }
        if (lane == wl && wj >= 0 && wj < 16) alive &= ~(1u << wj);
        if (lane == 0) {
            w_val[warp * kDf2TopK + k] = bv;
            w_id[warp * kDf2TopK + k] = bi;
        }
    }
    if (part_lse) {
        const float wm = warp_max(tm);
        if (lane == 0) lse_sh[warp] = wm;
    }
    __syncthreads();
    pdl_launch_dependents();

    float2* dst = part + ((int64_t) r * gridDim.y + chunk) * kDf2TopK;
    if (tid < 8 * kDf2TopK) {
        const float mv = w_val[tid];
        const int mi = w_id[tid];
        int rk = 0;
        for (int j = 0; j < 8 * kDf2TopK; ++j)
            if (strict_better(w_val[j], w_id[j], j, mv, mi, tid)) ++rk;
        if (rk < kDf2TopK) dst[rk] = make_float2(mv, __int_as_float(mi));
    }

    if (part_lse) {
        float cm = lse_sh[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) cm = fmaxf(cm, lse_sh[w]);
        float tl = 0.f;
        if (isfinite(cm)) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int col = c0 + j * 256 + tid;
                if (col < n_vocab) tl += __expf(softcap_val(vals[j], cap) - cm);
            }
        }
        const float wl = warp_sum(tl);
        __syncthreads();
        if (lane == 0) lse_sh[warp] = wl;
        __syncthreads();
        if (tid == 0) {
            float sl = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sl += lse_sh[w];
            part_lse[(int64_t) r * gridDim.y + chunk] = make_float2(cm, sl);
        }
    }
}

template <int W>
__global__ void __launch_bounds__(512) top16_rescore_kernel(const float2* part, const float2* part_lse, int chunks,
                                                            const void* __restrict__ head_q8, bool head_planes,
                                                            const Q81* hq, int n_vocab, float cap, int32_t* cand_out,
                                                            float* tail_lse_out) {
    static_assert(W % 32 == 0, "W must be divisible by 32");
    constexpr int kHeadNb = W / 32;
    constexpr int kQ8Row = kHeadNb * kQ8Block;
    __shared__ float all_v[64 * kDf2TopK];
    __shared__ int all_id[64 * kDf2TopK];
    __shared__ int cand64_id[kDf2Rescore];
    __shared__ float cand64_v[kDf2Rescore];
    __shared__ float cand64_unary[kDf2Rescore];
    __shared__ float win16_unary[kDf2TopK];
    __shared__ float m_all_sh;
    __shared__ float l_all_sh;
    __shared__ Q81 xh_sh[kHeadNb];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = (int) blockIdx.x;
    const int n_cand = chunks * kDf2TopK;
    const int n_rescore = head_q8 ? kDf2Rescore : kDf2TopK;
    const float2* src = part + (int64_t) r * n_cand;

    if (tid < kDf2Rescore) {
        cand64_id[tid] = 0x7fffffff;
        cand64_v[tid] = -INFINITY;
        cand64_unary[tid] = -INFINITY;
    }

    pdl_wait();
    const auto load_slot = [&](int idx, float& vo, int& io) {
        if (idx < n_cand) {
            const float2 p = src[idx];
            const int id = __float_as_int(p.y);
            if (id >= 0 && id < n_vocab) {
                vo = p.x;
                io = id;
            } else {
                vo = -INFINITY;
                io = 0x7fffffff;
            }
            all_v[idx] = vo;
            all_id[idx] = io;
        } else {
            vo = -INFINITY;
            io = 0x7fffffff;
        }
    };

    const int i0 = tid, i1 = tid + 512;
    float v0, v1;
    int id0, id1;
    load_slot(i0, v0, id0);
    load_slot(i1, v1, id1);

    if (head_q8) {
        const Q81* xh_g = hq + (int64_t) r * kHeadNb;
        for (int k = tid; k < kHeadNb * 9; k += 512)
            reinterpret_cast<int*>(xh_sh)[k] = reinterpret_cast<const int*>(xh_g)[k];
    }

    if (tail_lse_out && part_lse && warp == 15) {
        const float2* lr = part_lse + (int64_t) r * chunks;
        const int c0 = lane, c1 = lane + 32;
        const float2 p0 = c0 < chunks ? lr[c0] : make_float2(-INFINITY, 0.f);
        const float2 p1 = c1 < chunks ? lr[c1] : make_float2(-INFINITY, 0.f);
        const float m_all = warp_max(fmaxf(p0.x, p1.x));
        float l_loc = 0.f;
        if (isfinite(m_all)) {
            if (c0 < chunks && isfinite(p0.x)) l_loc += p0.y * __expf(p0.x - m_all);
            if (c1 < chunks && isfinite(p1.x)) l_loc += p1.y * __expf(p1.x - m_all);
        }
        const float l_all = warp_sum(l_loc);
        if (lane == 0) {
            m_all_sh = m_all;
            l_all_sh = l_all;
        }
    }
    __syncthreads();

    int rk0 = 0, rk1 = 0;
    for (int j = 0; j < n_cand; ++j) {
        const float vj = all_v[j];
        const int ij = all_id[j];
        if (i0 < n_cand && strict_better(vj, ij, j, v0, id0, i0)) ++rk0;
        if (i1 < n_cand && strict_better(vj, ij, j, v1, id1, i1)) ++rk1;
    }
    if (i0 < n_cand && rk0 < n_rescore) { cand64_id[rk0] = id0; cand64_v[rk0] = v0; cand64_unary[rk0] = v0; }
    if (i1 < n_cand && rk1 < n_rescore) { cand64_id[rk1] = id1; cand64_v[rk1] = v1; cand64_unary[rk1] = v1; }
    __syncthreads();

    int32_t* out = cand_out + (int64_t) r * 2 * kDf2TopK;
    if (!head_q8) {
        pdl_launch_dependents();
        if (tid < kDf2TopK) {
            out[tid] = cand64_id[tid];
            out[kDf2TopK + tid] = __float_as_int(cand64_v[tid]);
        }
        if (tail_lse_out && warp == 0) {
            const float m_all = m_all_sh;
            const float u = (lane < kDf2TopK && cand64_id[lane] < n_vocab) ? cand64_unary[lane] : -INFINITY;
            const float term = (isfinite(u) && isfinite(m_all)) ? __expf(softcap_val(u, cap) - m_all) : 0.f;
            const float s16 = warp_sum(term);
            if (lane == 0) {
                tail_lse_out[2 * r] = m_all;
                tail_lse_out[2 * r + 1] = fmaxf(0.f, l_all_sh - s16);
            }
        }
        return;
    }

    for (int c = warp; c < kDf2Rescore; c += 16) {
        const int id = cand64_id[c];
        float ex = -INFINITY;
        if (id >= 0 && id < n_vocab) {
            ex = head_planes
                     ? q8p_dot(head_q8, n_vocab, id, xh_sh, kHeadNb, lane)
                     : q80_dot(static_cast<const uint8_t*>(head_q8) + (size_t) id * kQ8Row, xh_sh, kHeadNb, lane);
        }
        if (lane == 0) cand64_v[c] = ex;
    }
    __syncthreads();
    pdl_launch_dependents();

    if (tid < kDf2Rescore) {
        const float mv = cand64_v[tid];
        const int mi = cand64_id[tid] < n_vocab ? cand64_id[tid] : 0x7fffffff;
        int rk = 0;
        for (int j = 0; j < kDf2Rescore; ++j) {
            const int ji = cand64_id[j] < n_vocab ? cand64_id[j] : 0x7fffffff;
            if (strict_better(cand64_v[j], ji, j, mv, mi, tid)) ++rk;
        }
        if (rk < kDf2TopK) {
            out[rk] = mi;
            out[kDf2TopK + rk] = __float_as_int(mv);
            win16_unary[rk] = mi < n_vocab ? cand64_unary[tid] : -INFINITY;
        }
    }
    if (tail_lse_out) {
        __syncthreads();
        if (warp == 0) {
            const float m_all = m_all_sh;
            const float u = lane < kDf2TopK ? win16_unary[lane] : -INFINITY;
            const float term = (isfinite(u) && isfinite(m_all)) ? __expf(softcap_val(u, cap) - m_all) : 0.f;
            const float s16 = warp_sum(term);
            if (lane == 0) {
                tail_lse_out[2 * r] = m_all;
                tail_lse_out[2 * r + 1] = fmaxf(0.f, l_all_sh - s16);
            }
        }
    }
}

__global__ void __launch_bounds__(512) select_kernel(const int32_t* meta, int meta_stride, const int32_t* cand,
                                                     const float* tail_lse, const float* g,
                                                     const uint16_t* __restrict__ pred,
                                                     const uint16_t* __restrict__ succ, int n_drafts, float cap,
                                                     int32_t* ids_out, int ids_stride, float* conf_out, int conf_stride) {
    __shared__ __align__(16) float pg[kDf2Rank];
    __shared__ float sc_sh[kDf2TopK];
    __shared__ int32_t prev_s;

    const int s = (int) blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    pdl_wait();

    for (int d = 0; d < n_drafts; ++d) {
        const int r = s * n_drafts + d;
        const int32_t prev = d == 0 ? meta[s * meta_stride] : prev_s;
        if (tid < kDf2Rank)
            pg[tid] = prev >= 0 ? bf16f(__ldg(pred + (int64_t) prev * kDf2Rank + tid)) * g[(int64_t) r * kDf2Rank + tid]
                                : 0.f;
        __syncthreads();

        const int32_t id = cand[r * 2 * kDf2TopK + warp];
        float dot = 0.f;
        if (id >= 0) {
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(succ + (int64_t) id * kDf2Rank) + lane);
            const float4 p0 = reinterpret_cast<const float4*>(pg)[2 * lane];
            const float4 p1 = reinterpret_cast<const float4*>(pg)[2 * lane + 1];
            dot += p0.x * bf16f((uint16_t) (sv.x & 0xffffu));
            dot += p0.y * bf16f((uint16_t) (sv.x >> 16));
            dot += p0.z * bf16f((uint16_t) (sv.y & 0xffffu));
            dot += p0.w * bf16f((uint16_t) (sv.y >> 16));
            dot += p1.x * bf16f((uint16_t) (sv.z & 0xffffu));
            dot += p1.y * bf16f((uint16_t) (sv.z >> 16));
            dot += p1.z * bf16f((uint16_t) (sv.w & 0xffffu));
            dot += p1.w * bf16f((uint16_t) (sv.w >> 16));
            dot = warp_sum(dot);
        }
        if (lane == 0) sc_sh[warp] = __int_as_float(cand[r * 2 * kDf2TopK + kDf2TopK + warp]) + dot;
        __syncthreads();

        if (warp == 0) {
            float bv = lane < kDf2TopK ? sc_sh[lane] : -INFINITY;
            int32_t bi = lane < kDf2TopK ? cand[r * 2 * kDf2TopK + lane] : 0x7fffffff;
            const float my_sc = bv;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (better_cand(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const float top = softcap_val(bv, cap);
            float m_ref = top, tail_term = 0.f;
            if (tail_lse) {
                const float m_t = tail_lse[2 * r];
                const float l_t = tail_lse[2 * r + 1];
                if (isfinite(m_t) && l_t > 0.f) {
                    m_ref = fmaxf(top, m_t);
                    tail_term = l_t * __expf(m_t - m_ref);
                }
            }
            const float my_cap = lane < kDf2TopK ? softcap_val(my_sc, cap) : -INFINITY;
            const float z16 = warp_sum(lane < kDf2TopK ? __expf(my_cap - m_ref) : 0.f);
            if (lane == 0) {
                ids_out[s * ids_stride + d] = bi;
                conf_out[s * conf_stride + d] = __expf(top - m_ref) / (z16 + tail_term);
                prev_s = bi;
            }
        }
        if (d + 1 < n_drafts) __syncthreads();
    }
    pdl_launch_dependents();
}

__global__ void copy_words_kernel(int32_t* dst, const int32_t* src, int n_words) {
    pdl_wait();
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = (int) (gridDim.x * blockDim.x);
    for (int k = i; k < n_words; k += stride) dst[k] = src[k];
    pdl_launch_dependents();
}

}  // namespace

void dflash2_pack_tap_bf16(const float* tap, int64_t tap_stride, int rows, void* act_bf16, void* stream, int width) {
    if (rows <= 0) return;
    if (width == 2560) {
        launch_pdl(pack_tap_bf16_kernel<2560>, dim3((unsigned) rows, 50u), dim3(256), 0, (cudaStream_t) stream, tap,
                   tap_stride, static_cast<uint16_t*>(act_bf16));
    } else if (width == 2048) {
        launch_pdl(pack_tap_bf16_kernel<2048>, dim3((unsigned) rows, 40u), dim3(256), 0, (cudaStream_t) stream, tap,
                   tap_stride, static_cast<uint16_t*>(act_bf16));
    } else {
        throw std::runtime_error("dflash2_pack_tap_bf16: unsupported width " + std::to_string(width));
    }
    if (!stream) cudaDeviceSynchronize();
    check("pack_tap_bf16");
}

void dflash2_pack_prefill_tap_bf16(const float* R, int hc, int rows, int slot, void* dst_bf16, void* stream, int width) {
    if (rows <= 0) return;
    if (width == 2560) {
        pack_prefill_tap_bf16_kernel<2560><<<dim3((unsigned) rows, 10u), dim3(256), 0, (cudaStream_t) stream>>>(
            R, hc, slot, static_cast<uint16_t*>(dst_bf16));
    } else if (width == 2048) {
        pack_prefill_tap_bf16_kernel<2048><<<dim3((unsigned) rows, 8u), dim3(256), 0, (cudaStream_t) stream>>>(
            R, hc, slot, static_cast<uint16_t*>(dst_bf16));
    } else {
        throw std::runtime_error("dflash2_pack_prefill_tap_bf16: unsupported width " + std::to_string(width));
    }
    if (!stream) cudaDeviceSynchronize();
    check("pack_prefill_tap_bf16");
}

void dflash2_split_fc_q8(const void* fc_q8_full, void* fc_q8_parts, void* stream, int width) {
    if (width == 2560) {
        constexpr int64_t total = (int64_t) 2560 * kDf2Targets * (2560 / 32);
        split_fc_q8_kernel<2560><<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
            static_cast<const uint8_t*>(fc_q8_full), static_cast<uint8_t*>(fc_q8_parts));
    } else if (width == 2048) {
        constexpr int64_t total = (int64_t) 2048 * kDf2Targets * (2048 / 32);
        split_fc_q8_kernel<2048><<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
            static_cast<const uint8_t*>(fc_q8_full), static_cast<uint8_t*>(fc_q8_parts));
    } else {
        throw std::runtime_error("dflash2_split_fc_q8: unsupported width " + std::to_string(width));
    }
    if (!stream) cudaDeviceSynchronize();
    check("split_fc_q8");
}

void dflash2_block_inputs_batch(const float* anchor_emb, const float* mask_emb, int block, int count, float* x,
                                void* stream, int width) {
    if (count <= 0 || block <= 0) return;
    if (width == 2560) {
        launch_pdl(block_inputs_batch_kernel<2560>, dim3((unsigned) block, (unsigned) count), dim3(kThreads), 0,
                   (cudaStream_t) stream, anchor_emb, mask_emb, block, x);
    } else if (width == 2048) {
        launch_pdl(block_inputs_batch_kernel<2048>, dim3((unsigned) block, (unsigned) count), dim3(kThreads), 0,
                   (cudaStream_t) stream, anchor_emb, mask_emb, block, x);
    } else {
        throw std::runtime_error("dflash2_block_inputs_batch: unsupported width " + std::to_string(width));
    }
    if (!stream) cudaDeviceSynchronize();
    check("block_inputs_batch");
}

void dflash2_conv2_pack(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block, int count,
                        void* act_bf16, float* y_opt, void* stream, int width) {
    const int rows = count * block;
    if (rows <= 0) return;
    if (width == 2560) {
        launch_pdl(conv2_pack_kernel<2560>, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, z, dyn,
                   ld_dyn, base, block, static_cast<uint16_t*>(act_bf16), y_opt);
    } else if (width == 2048) {
        launch_pdl(conv2_pack_kernel<2048>, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, z, dyn,
                   ld_dyn, base, block, static_cast<uint16_t*>(act_bf16), y_opt);
    } else {
        throw std::runtime_error("dflash2_conv2_pack: unsupported width " + std::to_string(width));
    }
    if (!stream) cudaDeviceSynchronize();
    check("conv2_pack");
}

void dflash2_conv2_add(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block, int count,
                       float* x, void* stream, int width) {
    const int rows = count * block;
    if (rows <= 0) return;
    if (width == 2560) {
        launch_pdl(conv2_add_kernel<2560>, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, z, dyn,
                   ld_dyn, base, block, x);
    } else if (width == 2048) {
        launch_pdl(conv2_add_kernel<2048>, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, z, dyn,
                   ld_dyn, base, block, x);
    } else {
        throw std::runtime_error("dflash2_conv2_add: unsupported width " + std::to_string(width));
    }
    if (!stream) cudaDeviceSynchronize();
    check("conv2_add");
}

void dflash2_conv2_add_norm_pack(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block,
                                 int count, float* x, const float* norm_w, float eps, void* act_bf16, float* xn_out,
                                 void* stream, int width) {
    const int rows = count * block;
    if (rows <= 0) return;
    if (width == 2560) {
        launch_pdl(conv2_add_norm_pack_kernel<2560>, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream, z, dyn,
                   ld_dyn, base, block, x, norm_w, eps, static_cast<uint16_t*>(act_bf16), xn_out);
    } else if (width == 2048) {
        launch_pdl(conv2_add_norm_pack_kernel<2048>, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream, z, dyn,
                   ld_dyn, base, block, x, norm_w, eps, static_cast<uint16_t*>(act_bf16), xn_out);
    } else {
        throw std::runtime_error("dflash2_conv2_add_norm_pack: unsupported width " + std::to_string(width));
    }
    if (!stream) cudaDeviceSynchronize();
    check("conv2_add_norm_pack");
}

void dflash2_rms_norm_add_pack(const float* res, const float* norm_w, float eps, int rows, float* x, void* act_bf16,
                               float* xn_out, void* stream, int width) {
    if (rows <= 0) return;
    if (width == 2560) {
        launch_pdl(rms_norm_add_pack_kernel<2560>, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream, res,
                   norm_w, eps, x, static_cast<uint16_t*>(act_bf16), xn_out);
    } else if (width == 2048) {
        launch_pdl(rms_norm_add_pack_kernel<2048>, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream, res,
                   norm_w, eps, x, static_cast<uint16_t*>(act_bf16), xn_out);
    } else {
        throw std::runtime_error("dflash2_rms_norm_add_pack: unsupported width " + std::to_string(width));
    }
    if (!stream) cudaDeviceSynchronize();
    check("rms_norm_add_pack");
}

void dflash2_swiglu_pack(const float* gate, const float* up, int rows, int ff, void* act_bf16, float* h_opt,
                         void* stream) {
    const int64_t total = (int64_t) rows * ff;
    if (total <= 0) return;
    const bool vec4 = (ff % 4 == 0) && (((uintptr_t) gate & 15) == 0) && (((uintptr_t) up & 15) == 0) &&
                      (((uintptr_t) act_bf16 & 7) == 0) && (!h_opt || ((uintptr_t) h_opt & 15) == 0);
    if (vec4) {
        const int64_t total4 = total / 4;
        launch_pdl(swiglu_pack_vec4_kernel, dim3((unsigned) ((total4 + 255) / 256)), dim3(256), 0,
                   (cudaStream_t) stream, reinterpret_cast<const float4*>(gate), reinterpret_cast<const float4*>(up),
                   total4, static_cast<uint2*>(act_bf16), reinterpret_cast<float4*>(h_opt));
    } else {
        launch_pdl(swiglu_pack_kernel, dim3((unsigned) ((total + 255) / 256)), dim3(256), 0, (cudaStream_t) stream,
                   gate, up, total, static_cast<uint16_t*>(act_bf16), h_opt);
    }
    if (!stream) cudaDeviceSynchronize();
    check("swiglu_pack");
}

void dflash2_block_qk_prep_batch(const float* q, const float* kb, const float* vb, const float* q_norm, const float* k_norm,
                                 float eps, float rope_base, const int32_t* meta, int block, int count, float* q_out,
                                 const Df2BatchKv& kv, int64_t cap, void* stream, int n_head, int n_head_kv) {
    const int rows = count * block;
    if (rows <= 0) return;
    if (n_head == 32 && n_head_kv == 8) {
        launch_pdl(block_qk_prep_batch_kernel<32, 8>, dim3((unsigned) rows, 40u), dim3(kDf2HeadDim), 0,
                   (cudaStream_t) stream, q, kb, vb, q_norm, k_norm, eps, make_df2_rope(rope_base), meta, block, q_out,
                   kv, cap);
    } else if (n_head == 16 && n_head_kv == 2) {
        launch_pdl(block_qk_prep_batch_kernel<16, 2>, dim3((unsigned) rows, 18u), dim3(kDf2HeadDim), 0,
                   (cudaStream_t) stream, q, kb, vb, q_norm, k_norm, eps, make_df2_rope(rope_base), meta, block, q_out,
                   kv, cap);
    } else {
        throw std::runtime_error("dflash2_block_qk_prep_batch: unsupported heads (" + std::to_string(n_head) + ", " +
                                 std::to_string(n_head_kv) + ")");
    }
    if (!stream) cudaDeviceSynchronize();
    check("block_qk_prep_batch");
}

void dflash2_norm_draft_pack(const float* x, const float* norm_w, float eps, int block, int count, int n_drafts,
                             void* act_bf16, void* hq_q8_1, float* hd_opt, void* stream, int width) {
    const int rows = count * n_drafts;
    if (rows <= 0) return;
    if (width == 2560) {
        launch_pdl(norm_draft_pack_kernel<2560>, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream, x, norm_w,
                   eps, block, n_drafts, static_cast<uint16_t*>(act_bf16), static_cast<Q81*>(hq_q8_1), hd_opt);
    } else if (width == 2048) {
        launch_pdl(norm_draft_pack_kernel<2048>, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream, x, norm_w,
                   eps, block, n_drafts, static_cast<uint16_t*>(act_bf16), static_cast<Q81*>(hq_q8_1), hd_opt);
    } else {
        throw std::runtime_error("dflash2_norm_draft_pack: unsupported width " + std::to_string(width));
    }
    if (!stream) cudaDeviceSynchronize();
    check("norm_draft_pack");
}

void dflash2_kv_commit_batch(const float* kb, const float* vb, const float* k_norm, float eps, float rope_base,
                             const int32_t* pos, const Df2CommitSegs& segs, int64_t cap, int rows, void* stream,
                             int n_head_kv) {
    if (rows <= 0) return;
    if (n_head_kv == 8) {
        launch_pdl(kv_commit_batch_kernel<8>, dim3((unsigned) rows, 8u), dim3(kDf2HeadDim), 0, (cudaStream_t) stream,
                   kb, vb, k_norm, eps, make_df2_rope(rope_base), pos, segs, cap);
    } else if (n_head_kv == 2) {
        launch_pdl(kv_commit_batch_kernel<2>, dim3((unsigned) rows, 2u), dim3(kDf2HeadDim), 0, (cudaStream_t) stream,
                   kb, vb, k_norm, eps, make_df2_rope(rope_base), pos, segs, cap);
    } else {
        throw std::runtime_error("dflash2_kv_commit_batch: unsupported n_head_kv " + std::to_string(n_head_kv));
    }
    if (!stream) cudaDeviceSynchronize();
    check("kv_commit_batch");
}

void dflash2_kv_commit_slots(const float* kb, const float* vb, const float* k_norm, float eps, float rope_base,
                             const Df2CommitSlot* slots_dev, int count, int max_n, int64_t cap, void* stream,
                             int n_head_kv) {
    if (count <= 0 || max_n <= 0 || n_head_kv <= 0) return;
    launch_pdl(kv_commit_slots_kernel, dim3((unsigned) max_n, (unsigned) n_head_kv, (unsigned) count),
               dim3(kDf2HeadDim), 0, (cudaStream_t) stream, kb, vb, k_norm, eps, make_df2_rope(rope_base), slots_dev,
               cap);
    if (!stream) cudaDeviceSynchronize();
    check("kv_commit_slots");
}

void dflash2_kv_commit_slots_layers(const float* kb, const float* vb, const Df2CommitNorms& norms, int n_layers,
                                    int rows_stride, float eps, float rope_base, const Df2CommitSlot* slots_dev,
                                    int count, int max_n, int64_t cap, void* stream, int n_head_kv) {
    if (n_layers <= 0 || count <= 0 || max_n <= 0 || n_head_kv <= 0 || rows_stride <= 0) return;
    if (n_layers > kDf2MaxLayers) throw std::runtime_error("dflash2_kv_commit_slots_layers: n_layers exceeds max");
    launch_pdl(kv_commit_slots_layers_kernel,
               dim3((unsigned) max_n, (unsigned) n_head_kv, (unsigned) (n_layers * count)), dim3(kDf2HeadDim), 0,
               (cudaStream_t) stream, kb, vb, norms, rows_stride, count, eps, make_df2_rope(rope_base), slots_dev, cap);
    if (!stream) cudaDeviceSynchronize();
    check("kv_commit_slots_layers");
}

size_t dflash2_top16_scratch_bytes(int max_rows, int n_vocab) {
    const int chunks = (n_vocab + kTopChunk - 1) / kTopChunk;
    return ((size_t) max_rows * chunks * kDf2TopK + (size_t) max_rows * chunks) * sizeof(float2);
}

void dflash2_top16(const float* logits, int n_vocab, float softcap, const void* head_q8, bool head_planes, const void* hq,
                   int rows, void* scratch, size_t scratch_bytes, int32_t* cand_out, float* tail_lse_out, void* stream,
                   int width) {
    if (rows <= 0) return;
    const int chunks = (n_vocab + kTopChunk - 1) / kTopChunk;
    if (chunks > 64) throw std::runtime_error("dflash2_top16: n_vocab exceeds 262144");
    const size_t need = dflash2_top16_scratch_bytes(rows, n_vocab);
    if (!scratch || scratch_bytes < need) throw std::runtime_error("dflash2_top16: insufficient scratch");
    auto* part = static_cast<float2*>(scratch);
    float2* part_lse = tail_lse_out ? part + (size_t) rows * chunks * kDf2TopK : nullptr;
    launch_pdl(top16_part_kernel, dim3((unsigned) rows, (unsigned) chunks), dim3(256), 0, (cudaStream_t) stream, logits,
               n_vocab, softcap, part, part_lse);
    if (width == 2560) {
        launch_pdl(top16_rescore_kernel<2560>, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream, part,
                   part_lse, chunks, head_q8, head_planes, static_cast<const Q81*>(hq), n_vocab, softcap, cand_out,
                   tail_lse_out);
    } else if (width == 2048) {
        launch_pdl(top16_rescore_kernel<2048>, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream, part,
                   part_lse, chunks, head_q8, head_planes, static_cast<const Q81*>(hq), n_vocab, softcap, cand_out,
                   tail_lse_out);
    } else {
        throw std::runtime_error("dflash2_top16: unsupported width " + std::to_string(width));
    }
    if (!stream) cudaDeviceSynchronize();
    check("top16");
}

void dflash2_select(const int32_t* meta, int meta_stride, const int32_t* cand, const float* tail_lse, const float* g,
                    const void* pred_bf16, const void* succ_bf16, int count, int n_drafts, float softcap,
                    int32_t* ids_out, int ids_stride, float* conf_out, int conf_stride, void* stream) {
    if (count <= 0 || n_drafts <= 0) return;
    launch_pdl(select_kernel, dim3((unsigned) count), dim3(512), 0, (cudaStream_t) stream, meta, meta_stride, cand,
               tail_lse, g, static_cast<const uint16_t*>(pred_bf16), static_cast<const uint16_t*>(succ_bf16),
               n_drafts, softcap, ids_out, ids_stride, conf_out, conf_stride);
    if (!stream) cudaDeviceSynchronize();
    check("select");
}

void dflash2_copy_words(void* dst, const void* src, int n_words, void* stream) {
    if (n_words <= 0) return;
    launch_pdl(copy_words_kernel, dim3((unsigned) ((n_words + 255) / 256)), dim3(256), 0, (cudaStream_t) stream,
               static_cast<int32_t*>(dst), static_cast<const int32_t*>(src), n_words);
    if (!stream) cudaDeviceSynchronize();
    check("copy_words");
}

namespace {
__global__ void __launch_bounds__(256) tap_mean_f32_kernel(const float* __restrict__ R, int hc, int width,
                                                           float* __restrict__ dst, int64_t dst_ld) {
    const int r = (int) blockIdx.x;
    const int col = (int) blockIdx.y * 256 + (int) threadIdx.x;
    if (col >= width) return;
    const float* base = R + ((int64_t) r * hc) * width + col;
    float s = 0.0f;
    if (hc == 4) {
        s = 0.25f * ((base[0] + base[width]) + (base[2 * width] + base[3 * width]));
    } else {
        for (int c = 0; c < hc; ++c) s += base[(int64_t) c * width];
        s /= (float) hc;
    }
    dst[(int64_t) r * dst_ld + col] = s;
}
}  // namespace

void dflash2_tap_mean_f32(const float* R, int hc, int rows, int width, float* dst, int64_t dst_ld, void* stream) {
    if (rows <= 0 || width <= 0 || hc <= 0) return;
    const unsigned gy = (unsigned) ((width + 255) / 256);
    launch_pdl(tap_mean_f32_kernel, dim3((unsigned) rows, gy), dim3(256), 0, (cudaStream_t) stream,
               R, hc, width, dst, dst_ld);
    if (!stream) cudaDeviceSynchronize();
    check("tap_mean_f32");
}

}  // namespace basalt::models::qwen4exp
