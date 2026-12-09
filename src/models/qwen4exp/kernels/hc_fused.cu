// src/models/qwen4exp/kernels/hc_fused.cu - see include/basalt/models/qwen4exp/kernels/hc_fused.hpp.
//
// Built WITHOUT fast math, like fused_gr.cu, so the hc arithmetic below is fused_gr.cu's expressions compiled the
// same way.  The router part reproduces kernels built WITH fast math (the MMVF GEMV and the native top-10): those
// operations are spelled out as the flush-to-zero PTX instructions that build emits.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/ptx_shfl.cuh"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

// the widths: Flash-Next's, or another shape's where a translation unit defines them before including this file
// (hc_fused_a3b.cu)
#ifndef HC_FUSED_N
#define HC_FUSED_N 2560
#define HC_FUSED_LR 320
#endif
constexpr int N = HC_FUSED_N;        // n_embd
constexpr int HC = 4;                // streams
constexpr int D = N * HC;            // 10240 at Flash-Next's width
constexpr int LR = HC_FUSED_LR;      // hc_lr
constexpr int NE = N == 2048 ? 256 : 512;              // experts
constexpr int KT = N == 2048 ? 8 : 10;                 // routed per token
constexpr int MAXT = 8;              // tokens of one read (a tile)
constexpr int kHcMaxWindow = 256;    // tokens of a window the read tiles
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int NRT = N == 2048 ? 65 : 81;               // router items: the experts split over this many CTAs
constexpr int SMEM = 98 * 1024;      // dynamic shared memory per CTA
constexpr int RT_MAX_ROWS = (NE + NRT - 1) / NRT;   // router rows per router item
static_assert(NE / NRT < RT_MAX_ROWS, "router item 0 has a spare row");

// down items over half-streams (no norm tasks)
constexpr int CN_HS = 2 * HC;                  // half-streams
constexpr int CN_W = N / 2;                    // elements per half-stream
constexpr int CN_RG = 32;                      // w_down rows per item
constexpr int CN_G = LR / CN_RG;               // row groups
constexpr int CN_ND = CN_G * CN_HS + CN_HS;    // items: w_down's, then w_inject's (one per half-stream)
constexpr int CN_ROWS = LR + HC;               // dot products per (token, half-stream): w_down's rows, then w_inject's
constexpr int CN_SB = CN_W / 32 * 2;           // scale bytes per row and half-stream
constexpr int CN_WB = CN_RG * CN_W;            // weight bytes in shared memory
constexpr int CN_SWB = 4 * CN_SB;              // scale bytes per warp's four rows
constexpr int CN_SWT = 384;                    // tensor copies: a warp's scales on their own 128-byte aligned run
constexpr int CN_XOFF = CN_WB + WARPS * CN_SWT; // x after the weights and scales
constexpr int CN_MIN_NU = N / 32;              // up slices of 32 columns at most
constexpr int CN_PART = MAXT * CN_HS * CN_ROWS;   // floats of the dot products
constexpr int CN_SSN = MAXT * CN_HS;              // floats of the sums of squares
static_assert(LR % CN_RG == 0 && CN_W % 256 == 0 && CN_XOFF % 16 == 0 && CN_SWT >= CN_SWB && CN_SWT % 128 == 0 &&
              CN_WB % 128 == 0 && (4 * CN_W) % 128 == 0, "cn geometry");
static_assert(CN_XOFF + MAXT * CN_W * 4 <= SMEM, "cn item fits");
static_assert(32 * (4 * LR + 16) + 128 + 4 * 32 * 16 * 2 + (MAXT * (LR + 8) + 3 * MAXT * 4 * 32) * 4 + D + 3 * (2 * NE + 2 * KT) * 4 <= SMEM,
              "an 8-bit mma up slice of 32 columns with its B fragments and the top-k's dry run");

// One q8_1 block (iq_kernels.cu's block_q8_1) and its q8_1_store: lane i holds value i of block ib.
struct HcQ81 {
    half2 ds;
    int8_t qs[32];
};

// Inline-PTX warp & IEEE-754 RN helpers avoiding CUDA 12/13 out-of-line ABI slowpath calls
// ($__cuda_sm70_*, $__cuda_sm3x_div_rn_noftz_f32_slowpath, $__cuda_sm20_rcp_rn_f32_slowpath).
__device__ __forceinline__ void hc_ptx_syncwarp(unsigned mask = 0xffffffffu) {
#if defined(__CUDA_ARCH__)
    asm volatile("bar.warp.sync %0;" ::"r"(mask) : "memory");
#else
    __syncwarp(mask);
#endif
}

__device__ __forceinline__ unsigned hc_ptx_ballot_sync(unsigned mask, int pred) {
#if defined(__CUDA_ARCH__)
    unsigned r;
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %1, 0; vote.sync.ballot.b32 %0, p, %2; }"
                 : "=r"(r)
                 : "r"(pred), "r"(mask));
    return r;
#else
    return __ballot_sync(mask, pred);
#endif
}

__device__ __forceinline__ unsigned hc_ptx_uniform_u32(unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned u;
    asm("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(u) : "r"(v));
    return u;
#else
    return v;
#endif
}

__device__ __forceinline__ int hc_ptx_uniform_i32(int v) {
    return (int) hc_ptx_uniform_u32((unsigned) v);
}

// Bit-exact IEEE-754 round-to-nearest-even reciprocal (__frcp_rn) without ABI slowpath calls.
__device__ __forceinline__ float hc_rcp_rn_noabi(float x) {
#if defined(__CUDA_ARCH__)
    const unsigned ax = __float_as_uint(x) & 0x7fffffffu;
    if (ax >= 0x01800000u && ax < 0x7e800000u) {
        float y;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        const float e1 = __fmaf_rn(-x, y, 1.0f);
        const float q = __fmaf_rn(y, e1, y);
        const float e2 = __fmaf_rn(-x, q, 1.0f);
        return __fmaf_rn(y, e2, q);
    }
    if (ax == 0u || ax >= 0x7f800000u) {
        float y;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
    const float s = (ax < 0x01800000u) ? 16777216.0f : 5.9604644775390625e-8f;
    const float xs = __fmul_rn(x, s);
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(xs));
    const float e1 = __fmaf_rn(-xs, y, 1.0f);
    float q = __fmaf_rn(y, e1, y);
    const float e2 = __fmaf_rn(-xs, q, 1.0f);
    q = __fmaf_rn(y, e2, q);
    return __fmul_rn(q, s);
#else
    return 1.0f / x;
#endif
}

// Bit-exact IEEE-754 round-to-nearest-even division (__fdiv_rn) without ABI slowpath calls.
__device__ __forceinline__ float hc_div_rn_noabi(float a, float b) {
#if defined(__CUDA_ARCH__)
    const unsigned ua = __float_as_uint(a) & 0x7fffffffu;
    const unsigned ub = __float_as_uint(b) & 0x7fffffffu;
    if (ua >= 0x01800000u && ua < 0x7e000000u && ub >= 0x01800000u && ub < 0x7d800000u) {
        float y;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(b));
        const float e = __fmaf_rn(-b, y, 1.0f);
        y = __fmaf_rn(e, y, y);
        const float q = __fmul_rn(a, y);
        const float rem = __fmaf_rn(-b, q, a);
        return __fmaf_rn(y, rem, q);
    }
    if (ua == 0u || ub == 0u || ua >= 0x7f800000u || ub >= 0x7f800000u) {
        float r;
        asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
        return r;
    }
    const float sa = (ua < 0x01800000u) ? 16777216.0f : (ua > 0x7d800000u ? 0.00390625f : 1.0f);
    const float sa_inv = (ua < 0x01800000u) ? 5.9604644775390625e-8f : (ua > 0x7d800000u ? 256.0f : 1.0f);
    const float sb = (ub < 0x01800000u) ? 16777216.0f : (ub > 0x7d000000u ? 0.00390625f : 1.0f);
    const float as = __fmul_rn(a, sa), bs = __fmul_rn(b, sb);
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(bs));
    const float e = __fmaf_rn(-bs, y, 1.0f);
    y = __fmaf_rn(e, y, y);
    float q = __fmul_rn(as, y);
    const float rem = __fmaf_rn(-bs, q, as);
    q = __fmaf_rn(y, rem, q);
    return __fmul_rn(q, __fmul_rn(sa_inv, sb));
#else
    return a / b;
#endif
}

__device__ __forceinline__ float hc_div127_rn_noabi(float a) {
#if defined(__CUDA_ARCH__)
    const unsigned ua = __float_as_uint(a) & 0x7fffffffu;
    constexpr float kInv127 = 0.0078740157186985015869f;   // 0x3c010204
    if (ua >= 0x01800000u && ua < 0x7e000000u) {
        const float q = __fmul_rn(a, kInv127);
        const float rem = __fmaf_rn(-127.0f, q, a);
        return __fmaf_rn(kInv127, rem, q);
    }
    return hc_div_rn_noabi(a, 127.0f);
#else
    return a / 127.0f;
#endif
}

__device__ __forceinline__ float hc_divN_rn_noabi(float s) {
    if constexpr ((N & (N - 1)) == 0) return s * (1.0f / (float) N);
    else return hc_div_rn_noabi(s, (float) N);
}

__device__ __forceinline__ void hc_q8_1_store(float xi, HcQ81* __restrict__ y, int ib, int lane) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, ptx_shfl_xor_sync(0xffffffffu, amax, o));
        sum += ptx_shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(hc_div127_rn_noabi(amax));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = roundf(hc_div_rn_noabi(xi, d));
        q = (int8_t) (qf > 127.0f ? 127.0f : qf < -127.0f ? -127.0f : qf);
    }
    y[ib].qs[lane] = q;
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
}

// The int8-row form's q8_1 blocks (x and lo, in a tile and in a wide window alike): d as q8_1_store's, each code
// round(x * (1 / d)) with the block's one correctly rounded reciprocal
__device__ __forceinline__ float hc_q8_inv(float d) { return d != 0.0f ? hc_rcp_rn_noabi(d) : 0.0f; }
__device__ __forceinline__ int8_t hc_q8_code(float xi, float inv) {
    const float q = roundf(xi * inv);
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}
__device__ __forceinline__ void hc_q8_1_store_i8(float xi, HcQ81* __restrict__ y, int ib, int lane) {
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, ptx_shfl_xor_sync(0xffffffffu, amax, o));
    const float d = q8_1_finite(hc_div127_rn_noabi(amax));
    y[ib].qs[lane] = hc_q8_code(xi, hc_q8_inv(d));
    if (lane == 0) y[ib].ds = q8_1_ds(d, 0.0f);   // (the sum: no reader)
}

// native_quantize_q8_1's arithmetic (its file is built with --use_fast_math: approximate flush-to-zero divisions)
__device__ __forceinline__ float div_approx_ftz(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ void hc_q8_1_store_native(float xi, HcQ81* __restrict__ y, int ib, int lane) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, ptx_shfl_xor_sync(0xffffffffu, amax, o));
        sum += ptx_shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(div_approx_ftz(amax, 127.0f));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float v = roundf(div_approx_ftz(xi, d));
        q = (int8_t) (v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v);
    }
    y[ib].qs[lane] = q;
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
}

// A read without a router that writes xq, up slices of whole q8_1 blocks: the epilogue's warps write them (each warp
// stores 32 consecutive values of one token: T * nc is a multiple of 32 and THREADS of 32)
__device__ __forceinline__ bool up_q8_inline(const HcFusedArgs& a, int c0, int nc) {
    return a.xq != nullptr && a.w_router == nullptr && nc == 32 && c0 % 32 == 0;
}

// A read without a router that writes xq: per q8_1 block of a token row, the columns of the up slices done so far
// (the slice that completes a block quantizes it for every token and zeroes its count)
// consecutive reads (and the tiles of one wide window, which run side by side) take different counter sets: a read's
// CTAs claim work before the previous kernel is done
constexpr int NSLOT = kHcMaxWindow / MAXT;
__device__ unsigned g_hc_q8cnt[NSLOT][N / 32];

// The up slice's mixed columns are written: count them per q8_1 block, and the slice that completes a block writes its
// q8_1 rows (on the stored values: the same bits as native_quantize_q8_1).
template <int T>
__device__ __forceinline__ void hc_up_q8(const HcFusedArgs& a, int c0, int nc, int tid, int uwarp,
                                         unsigned* __restrict__ cnt) {
    __shared__ int s_done[4];
    const int j0 = c0 / 32, nj = (c0 + nc - 1) / 32 - j0 + 1;   // nc <= 32 * 3 + 1
    __threadfence();
    __syncthreads();
    if (tid < nj) {
        const int j = j0 + tid, lo = max(c0, 32 * j), hi = min(c0 + nc, 32 * j + 32);
        const unsigned n = (unsigned) (hi - lo);
        const bool done = atomicAdd(&cnt[j], n) + n == 32u;
        if (done) {
            cnt[j] = 0;
            __threadfence();
        }
        s_done[tid] = done;
    }
    __syncthreads();
    for (int w = uwarp; w < nj * T; w += WARPS) {
        const int jj = w / T, k = w - jj * T;
        if (!hc_ptx_uniform_i32(s_done[jj])) continue;
        const int q = k * (N / 32) + j0 + jj;
        hc_q8_1_store_native(__ldcg(a.mixed + (size_t) q * 32 + (tid & 31)), static_cast<HcQ81*>(a.xq), q, tid & 31);
    }
}

// each counter in its own 256-byte block: the CTAs polling one do not queue behind the atomics on another
struct alignas(256) HcCtr {
    unsigned v;
};
struct HcSync {
    HcCtr q, up, exit, epoch;
};
__device__ HcSync g_hc_sync[NSLOT];
static_assert(sizeof(g_hc_q8cnt) / sizeof(g_hc_q8cnt[0]) == NSLOT, "a q8_1 count set per counter set");

// A tensor map as a kernel argument. The descriptor type is aligned more strictly than the hardware needs on newer
// toolkits, and a by-value argument with that alignment is not representable on every host compiler, so the argument
// carries the bytes at the boundary the hardware requires and the kernel reads them as descriptors.
struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");

struct HcLaunch {
    HcFusedArgs a;
    int nb;          // CTAs (one per SM)
    int slot;        // counter set
    int nu;          // up slices (0: every CTA past the down items)
    unsigned long long* dbg;   // bench only: per-CTA phase times [nb][16]
    int early;       // 1: the next kernel let in at the start; 2: once the previous kernel is done
    int chain;       // a later tile of a wide window: no wait at the start (the first tile's wait covers the kernel
                     // before the read), the previous tile awaited at the end instead
    // the down items' dot products [MAXT][CN_HS][CN_ROWS] and the half-streams' sums of squares [MAXT][CN_HS], each
    // tagged with the read's tag (tag << 32 | f32 bits): an up item reads them as they arrive, no count and no copy
    unsigned long long* cnp;
    unsigned long long* cns;
    float* t10_dummy;                      // [NE] fixed logits for the top-10's dry run
    float* t10_scratch;                    // [nb][2 * KT] its outputs
    unsigned long long* lg64;              // [MAXT][NE] logits tagged with the read's epoch (tag << 32 | f32 bits)
    TmaDesc tm[6];   // q_down, s_down, q_inject, s_inject by four rows; q_up, s_up
};

// cuda.h gives the descriptor its alignas only when the compiler reports a C++11 __cplusplus, which MSVC does not
// unless the build passes /Zc:__cplusplus. A descriptor off the boundary faults when the kernel reads it, so the build
// says so at compile time rather than at launch. The boundary is named here rather than taken from the header, whose
// spelling of it changed between toolkit versions; 64 is what the hardware requires, and the newer toolkits align
// the type more strictly, which satisfies it.
static_assert(alignof(CUtensorMap) >= 64, "CUtensorMap lost its alignas: the build needs /Zc:__cplusplus");
static_assert(offsetof(HcLaunch, tm) % 64 == 0, "the TMA descriptors must sit on the map boundary");

// ---------------------------------------------------------------- primitives
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
// Compute capability 8.9 has neither the bulk and tensor copies nor transaction-count barriers.  There the rows land
// by cp.async, 16 bytes per thread, in the same shared-memory layouts, every copy waited on by the threads that issued
// it and published by the barrier after the wait; the L2 prefetch goes by line.  The arithmetic on the rows is the
// same code.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define HC_BULK 1
#else
#define HC_BULK 0
#endif
#if HC_BULK
__device__ __forceinline__ void mbar_init(uint64_t* bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, unsigned ph) {
    unsigned done = 0;
    while (!done) {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done) : "r"(smem_u32(bar)), "r"(ph) : "memory");
    }
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, unsigned bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// A 2D tensor copy (box of the map) at element coordinates (x, y) into shared memory, completing on bar.
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(smem_u32(bar))
                 : "memory");
}
__device__ __forceinline__ void tma_3d(void* dst, const CUtensorMap* map, int x, int y, int z, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                 ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(z), "r"(smem_u32(bar))
                 : "memory");
}
__device__ __forceinline__ void tma_4d(void* dst, const CUtensorMap* map, int x, int y, int z, int w, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];"
                 ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(z), "r"(w), "r"(smem_u32(bar))
                 : "memory");
}
__device__ __forceinline__ void prefetch_l2(const void* p, size_t bytes) {   // 16-byte aligned, multiple of 16
    const char* c = (const char*) p;
    for (size_t o = 0; o < bytes; o += 65536) {
        const unsigned sz = (unsigned) (bytes - o < 65536 ? bytes - o : 65536);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(c + o), "r"(sz) : "memory");
    }
}
#endif
__device__ __forceinline__ void hc_cp16(void* dst, const void* src) {   // both 16-byte aligned
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
#endif
}
__device__ __forceinline__ void hc_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
// this thread's copies have landed; that the other threads see them is the caller's barrier
__device__ __forceinline__ void hc_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}
__device__ __forceinline__ void prefetch_l2_lines(const void* p, size_t bytes) {
    const char* c = (const char*) p;
    for (size_t o = 0; o < bytes; o += 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(c + o) : "memory");
}
// DBG: the bench's phase times (a separate instantiation of the kernel); otherwise no code at all
template <bool DBG>
__device__ __forceinline__ void stamp(unsigned long long* dbg, int b, int i, int tid) {
    if constexpr (DBG) {
        if (dbg != nullptr && tid == 0) {
            unsigned long long t;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            dbg[b * 16 + i] = t;
        }
    }
}
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
// A value carried with the read's tag in one 64-bit access: a reader that sees the tag sees the value.
__device__ __forceinline__ unsigned long long ld_tagged_raw(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_tagged(unsigned long long* p, float v, unsigned tag) {
    const unsigned long long x = ((unsigned long long) tag << 32) | __float_as_uint(v);
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(x) : "memory");
}
// Reads again, all together, every value of w whose tag is not `tag` (addr(i): its address), until none is missing.
template <int M, class F>
__device__ __forceinline__ void tagged_settle(unsigned long long (&w)[M], unsigned tag, const F& addr) {
    bool bad;
    do {
        bad = false;
#pragma unroll
        for (int i = 0; i < M; ++i)
            if ((unsigned) (w[i] >> 32) != tag) {
                w[i] = ld_tagged_raw(addr(i));
                bad = true;
            }
    } while (bad);
}
// every thread's writes so far (ordered before the increment by the barrier), then one release increment
__device__ __forceinline__ void cta_signal(unsigned* ctr, int tid) {
    __syncthreads();
    if (tid == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(ctr) : "memory");
}
// fence false: the acquire load and the barrier order the CTA's later accesses (no full fence)
__device__ __forceinline__ void cta_wait(const unsigned* ctr, unsigned target, int tid, bool fence = true) {
    if (tid == 0) {
        while (ld_acquire(ctr) < target) {}
        if (fence) __threadfence();
    }
    __syncthreads();
}

// the flush-to-zero single-precision operations of a fast-math build
__device__ __forceinline__ float fma_ftz(float a, float b, float c) {
    float d;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}
__device__ __forceinline__ float add_ftz(float a, float b) {
    float d;
    asm("add.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float sub_ftz(float a, float b) {
    float d;
    asm("sub.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float mul_ftz(float a, float b) {
    float d;
    asm("mul.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float max_ftz(float a, float b) {
    float d;
    asm("max.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float ex2_ftz(float a) {
    float d;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(d) : "f"(a));
    return d;
}
__device__ __forceinline__ float rcp_ftz(float a) {
    float d;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(d) : "f"(a));
    return d;
}
__device__ __forceinline__ float expf_fast(float x) { return ex2_ftz(mul_ftz(x, 1.4426950216293335f)); }
__device__ __forceinline__ float warp_sum_ftz(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = add_ftz(v, ptx_shfl_xor_sync(0xffffffffu, v, o, 32));
    return v;
}
__device__ __forceinline__ float warp_max_ftz(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = max_ftz(v, ptx_shfl_xor_sync(0xffffffffu, v, o, 32));
    return v;
}

// fused_gr.cu's operations
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += ptx_shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// The 32-lane xor tree of `warp_sum`, for 16 values at once: four halving steps (offsets 16, 8, 4, 2) each send half
// of the values to the partner lane and add the other half, then one butterfly step (offset 1).  Every value is summed
// over exactly the pairs, in exactly the tree, of warp_sum (and a + b == b + a), so each total has warp_sum's bits;
// lanes 2m and 2m + 1 end with value m.
template <int O, int N_HALF>
__device__ __forceinline__ void warp_sum16_step(float (&v)[16], int lane) {
    const bool h = (lane & O) != 0;
#pragma unroll
    for (int j = 0; j < N_HALF; ++j) {
        const float keep = h ? v[j + N_HALF] : v[j], send = h ? v[j] : v[j + N_HALF];
        v[j] = keep + ptx_shfl_xor_sync(0xffffffffu, send, O);
    }
}
__device__ __forceinline__ float warp_sum16(float (&v)[16], int lane) {
    warp_sum16_step<16, 8>(v, lane);
    warp_sum16_step<8, 4>(v, lane);
    warp_sum16_step<4, 2>(v, lane);
    warp_sum16_step<2, 1>(v, lane);
    return v[0] + ptx_shfl_xor_sync(0xffffffffu, v[0], 1);
}

__device__ __forceinline__ float warp_sum8(float v0, float v1, float v2, float v3, float v4, float v5, float v6,
                                           float v7, int lane) {
    const bool h16 = (lane & 16) != 0;
    v0 = (h16 ? 0.0f : v0) + ptx_shfl_xor_sync(0xffffffffu, h16 ? v0 : 0.0f, 16);
    v1 = (h16 ? 0.0f : v1) + ptx_shfl_xor_sync(0xffffffffu, h16 ? v1 : 0.0f, 16);
    v2 = (h16 ? 0.0f : v2) + ptx_shfl_xor_sync(0xffffffffu, h16 ? v2 : 0.0f, 16);
    v3 = (h16 ? 0.0f : v3) + ptx_shfl_xor_sync(0xffffffffu, h16 ? v3 : 0.0f, 16);
    v4 = (h16 ? 0.0f : v4) + ptx_shfl_xor_sync(0xffffffffu, h16 ? v4 : 0.0f, 16);
    v5 = (h16 ? 0.0f : v5) + ptx_shfl_xor_sync(0xffffffffu, h16 ? v5 : 0.0f, 16);
    v6 = (h16 ? 0.0f : v6) + ptx_shfl_xor_sync(0xffffffffu, h16 ? v6 : 0.0f, 16);
    v7 = (h16 ? 0.0f : v7) + ptx_shfl_xor_sync(0xffffffffu, h16 ? v7 : 0.0f, 16);
    const bool h8 = (lane & 8) != 0;
    v0 = (h8 ? v4 : v0) + ptx_shfl_xor_sync(0xffffffffu, h8 ? v0 : v4, 8);
    v1 = (h8 ? v5 : v1) + ptx_shfl_xor_sync(0xffffffffu, h8 ? v1 : v5, 8);
    v2 = (h8 ? v6 : v2) + ptx_shfl_xor_sync(0xffffffffu, h8 ? v2 : v6, 8);
    v3 = (h8 ? v7 : v3) + ptx_shfl_xor_sync(0xffffffffu, h8 ? v3 : v7, 8);
    const bool h4 = (lane & 4) != 0;
    v0 = (h4 ? v2 : v0) + ptx_shfl_xor_sync(0xffffffffu, h4 ? v0 : v2, 4);
    v1 = (h4 ? v3 : v1) + ptx_shfl_xor_sync(0xffffffffu, h4 ? v1 : v3, 4);
    const bool h2 = (lane & 2) != 0;
    v0 = (h2 ? v1 : v0) + ptx_shfl_xor_sync(0xffffffffu, h2 ? v0 : v1, 2);
    return v0 + ptx_shfl_xor_sync(0xffffffffu, v0, 1);
}

__device__ __forceinline__ float sigmoidf_(float x) { return hc_rcp_rn_noabi(1.0f + expf(-x)); }
// the combine's operations as its fast-math build emits them (flush-to-zero, each rounded)
__device__ __forceinline__ float cb_mul(float a, float b) { float d; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d; }
__device__ __forceinline__ float cb_fma(float a, float b, float c) { float d; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c)); return d; }
__device__ __forceinline__ float cb_add(float a, float b) { float d; asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d; }
// token k's previous write at element e (of n_embd): bo_prev, or the routed experts' combine formed here
__device__ __forceinline__ float bo_at(const HcFusedArgs& a, int k, int e) {
    if (a.c_parts == nullptr) return a.bo_prev[(size_t) k * N + e];
    const float* p = a.c_parts + (size_t) k * a.c_k * N + e;
    const float* w = a.c_w + k * a.c_k;
    float s = cb_mul(p[0], w[0]);
    for (int j = 1; j < a.c_k; ++j) s = cb_fma(p[(size_t) j * N], w[j], s);
    if (a.c_shared != nullptr) s = cb_add(s, a.c_shared[(size_t) k * N + e]);
    return s;
}
__device__ __forceinline__ float4 bo_at4(const HcFusedArgs& a, int k, int e) {
    if (a.c_parts == nullptr) return *reinterpret_cast<const float4*>(a.bo_prev + (size_t) k * N + e);
    const float* p = a.c_parts + (size_t) k * a.c_k * N + e;
    const float* w = a.c_w + k * a.c_k;
    float4 v = *reinterpret_cast<const float4*>(p);
    float w0 = w[0];
    float4 s = make_float4(cb_mul(v.x, w0), cb_mul(v.y, w0), cb_mul(v.z, w0), cb_mul(v.w, w0));
    for (int j = 1; j < a.c_k; ++j) {
        v = *reinterpret_cast<const float4*>(p + (size_t) j * N);
        const float wj = w[j];
        s = make_float4(cb_fma(v.x, wj, s.x), cb_fma(v.y, wj, s.y), cb_fma(v.z, wj, s.z), cb_fma(v.w, wj, s.w));
    }
    if (a.c_shared != nullptr) {
        v = *reinterpret_cast<const float4*>(a.c_shared + (size_t) k * N + e);
        s = make_float4(cb_add(s.x, v.x), cb_add(s.y, v.y), cb_add(s.z, v.z), cb_add(s.w, v.w));
    }
    return s;
}
// 8-bit weights: int8 with one f16 scale per G8 consecutive values of a row
constexpr int G8 = 32;
__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
// four int8 as floats, exactly: q + 128 as the low byte of 2^23 + (q + 128), less 2^23 + 128
__device__ __forceinline__ float4 i8x4_f(uint32_t q) {
    const uint32_t u = q ^ 0x80808080u;
    return make_float4(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650u)) - 8388736.0f,
                       __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7651u)) - 8388736.0f,
                       __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652u)) - 8388736.0f,
                       __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653u)) - 8388736.0f);
}
// bytes 0, 1 (HI: 2, 3) of four int8 as an f16 pair, exactly: 1024 + (q + 128), less 1152
template <bool HI>
__device__ __forceinline__ uint32_t i8x2_h2(uint32_t q) {
    const uint32_t v = __byte_perm(q ^ 0x80808080u, 0x64646464u, HI ? 0x7362u : 0x5140u);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&v), __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480)));
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float dot8ff(const float4 w0, const float4 w1, const float4 x0, const float4 x1) {
    float acc = 0.0f;
    acc = fmaf(w0.x, x0.x, acc);
    acc = fmaf(w0.y, x0.y, acc);
    acc = fmaf(w0.z, x0.z, acc);
    acc = fmaf(w0.w, x0.w, acc);
    acc = fmaf(w1.x, x1.x, acc);
    acc = fmaf(w1.y, x1.y, acc);
    acc = fmaf(w1.z, x1.z, acc);
    acc = fmaf(w1.w, x1.w, acc);
    return acc;
}

// ---------------------------------------------------------------- the stages (block index passed in)
// ---- cn down items: item d < CN_G * CN_HS takes rows [CN_RG (d / CN_HS), +CN_RG) of the 8-bit w_down over half-stream
// h = d % CN_HS (elements [CN_W h, +CN_W)), the later items w_inject's rows over half-stream d - CN_G * CN_HS.  The item
// forms R' = R + bo * gate and x = R' * w_norm of its half-stream itself, so it waits on no other item; it writes the
// dot products with x (rs not applied) and, for the first row group, the half-stream's sum of R'^2.  The up items then
// form lo = silu(sum_c rs_c (dot_2c + dot_2c+1) / hc) (cn_lo).
struct CnRows {
    const int8_t* q;
    const uint16_t* s;
    int row0, nrows, hs;
};
__device__ __forceinline__ CnRows cn_rows(const HcFusedArgs& a, int d) {
    if (d < CN_G * CN_HS) {
        const int g = d / CN_HS;
        if (a.i8_down != nullptr) return {a.i8_down + (size_t) g * CN_RG * D, nullptr, g * CN_RG, CN_RG, d % CN_HS};
        return {a.q_down + (size_t) g * CN_RG * D, a.s_down + (size_t) g * CN_RG * (D / G8), g * CN_RG, CN_RG, d % CN_HS};
    }
    return {a.q_inject, a.s_inject, LR, HC, d - CN_G * CN_HS};
}
#if HC_BULK
// Warp w's rows [4 w, 4 w + 4) (weights and scales of the half-stream) by two tensor copies into shared memory on
// bars[w], its scales at CN_SWT per warp; warps past the rows arrive alone.  False: no rows (no w_inject), the barriers
// untouched.
// dw (non-null, the int8-row form's w_down rows): the rows' scales into dw[0..nrows), read before the dependency wait
__device__ __forceinline__ bool cn_issue(const HcFusedArgs& a, int d, int tid, char* smem, uint64_t* bars, const CUtensorMap* tm,
                         float* dw = nullptr) {
    const CnRows w = cn_rows(a, d);
    if (w.q == nullptr) return false;
    if (dw != nullptr && a.i8_down != nullptr && w.row0 < LR && tid < w.nrows)
        dw[tid] = __ldg(reinterpret_cast<const float*>(a.i8_down + (size_t) LR * D) + w.row0 + tid);
    const int warp = tid >> 5, lane = tid & 31;
    if (4 * warp >= w.nrows) {
        if (lane == 0) mbar_arrive(&bars[warp]);
        return true;
    }
    if (lane == 0) {
        const CUtensorMap* m = w.row0 < LR ? &tm[0] : &tm[2];
        const int y = (w.row0 < LR ? w.row0 : 0) + 4 * warp;
        uint64_t* bar = &bars[warp];
        const bool i8 = w.row0 < LR && a.i8_down != nullptr;   // int8-row codes: their scales are read from global memory
        mbar_expect_tx(bar, 4 * (CN_W + (i8 ? 0 : CN_SB)));
        tma_2d(smem + 4 * warp * CN_W, m, w.hs * (CN_W / 8), y, bar);
        if (!i8) tma_2d(smem + CN_WB + warp * CN_SWT, m + 1, w.hs * (CN_W / G8), y, bar);
    }
    return true;
}
#else
// Compute capability 8.9: the same rows and scales at the same places by cp.async, the warp's lanes sharing the copies
// (cn_dot / cn_dot_i8 waits on them); nothing when the item has no rows or the warp is past them.
__device__ __forceinline__ void cn_issue_cp(const HcFusedArgs& a, int d, int tid, int uwarp, char* smem,
                                            float* dw = nullptr) {
    const CnRows w = cn_rows(a, d);
    if (w.q == nullptr) return;
    if (dw != nullptr && a.i8_down != nullptr && w.row0 < LR && tid < w.nrows)
        dw[tid] = __ldg(reinterpret_cast<const float*>(a.i8_down + (size_t) LR * D) + w.row0 + tid);
    const int warp = uwarp, lane = tid & 31;
    if (4 * warp >= w.nrows) return;
    const bool i8 = w.row0 < LR && a.i8_down != nullptr;
    constexpr int QCH = CN_W / 16, SCH = CN_SB / 16;   // 16-byte chunks of a row's weights, of its scales
    static_assert(CN_SB % 16 == 0 && (D / G8 * 2) % 16 == 0, "16-byte scale chunks");
    for (int c = lane; c < 4 * QCH; c += 32) {
        const int r = c / QCH, o = c - r * QCH, row = 4 * warp + r;
        const int o_dst = i8 ? (o ^ (row & 7)) : o;
        hc_cp16(smem + row * CN_W + o_dst * 16, w.q + (size_t) row * D + w.hs * CN_W + o * 16);
    }
    if (!i8) {
        for (int c = lane; c < 4 * SCH; c += 32) {
            const int r = c / SCH, o = c - r * SCH;
            hc_cp16(smem + CN_WB + warp * CN_SWT + r * CN_SB + o * 16,
                    w.s + (size_t) (4 * warp + r) * (D / G8) + w.hs * (CN_W / G8) + o * 8);
        }
    }
    hc_cp_commit();
}
#endif
// x of the half-stream for every token into shared memory as two planes per token ([T][2][CN_W / 8] float4: floats 0-3,
// then 4-7 of each chunk of eight); with `ss`, the half-stream's sum of R'^2 per token (thread order, then the warps in
// order) into cns.
constexpr int CN_XB = CN_W / 32;                     // q8_1 blocks of a half-stream
constexpr int CN_XQOFF = CN_XOFF + MAXT * CN_W * 4;  // the down item's q8_1 x after its float x: codes [T][CN_W], then
constexpr int CN_XDOFF = CN_XQOFF + MAXT * CN_W;     // each block's d as the q8_1 block holds it (f16), in f32 [T][CN_XB]
constexpr int CN_DWOFF = CN_XDOFF + MAXT * CN_XB * 4;   // then the int8-row scales of the item's rows
static_assert(CN_DWOFF + CN_RG * 4 <= SMEM, "the q8_1 x and the row scales fit");
// QM (the int8-row form): also x's q8_1 blocks, 1: split in shared memory (codes at CN_XQOFF, d at CN_XDOFF), 2: blocks
// at qg[k * qstride + j]; every block's codes and d are hc_q8_1_store_i8's (its amax over the block's 8 threads).
struct CnXq {
    HcQ81* qg = nullptr;
    int qstride = 0;
};
template <int T, int QM = 0>
__device__ __forceinline__ void cn_x(const HcFusedArgs& a, int hs, int tid, int uwarp, char* smem, float* part,
                                     float* cns, bool ss, CnXq xq = {}, unsigned long long* cns64 = nullptr,
                                     unsigned tag = 0) {
    constexpr int NV = (CN_W / 4 + THREADS - 1) / THREADS;   // float4 per thread and token: tid, then THREADS + tid when in range
    const int c = hs >> 1, lane = tid & 31, warp = uwarp;
    float4 g[NV];
#pragma unroll
    for (int j = 0; j < NV; ++j) {
        const int e = 4 * (tid + THREADS * j);
        const bool in = e < CN_W;
        g[j] = in ? *reinterpret_cast<const float4*>(a.w_norm + hs * CN_W + e) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4* X = reinterpret_cast<float4*>(smem + CN_XOFF);
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[k * HC + c] / (float) HC) : 0.0f;
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            const int e4 = tid + THREADS * j, e = 4 * e4;
            const bool in = e < CN_W;
            float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (in) {
                float4 v = *reinterpret_cast<const float4*>(a.R + (size_t) k * D + hs * CN_W + e);
                if (a.apply) {
                    const float4 bbk = bo_at4(a, k, (hs & 1) * CN_W + e);
                    v.x = fmaf(bbk.x, gw, v.x); v.y = fmaf(bbk.y, gw, v.y);
                    v.z = fmaf(bbk.z, gw, v.z); v.w = fmaf(bbk.w, gw, v.w);
                }
                sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                xv = make_float4(v.x * g[j].x, v.y * g[j].y, v.z * g[j].z, v.w * g[j].w);
                if constexpr (QM != 1) X[k * (CN_W / 4) + (e4 & 1) * (CN_W / 8) + (e4 >> 1)] = xv;
            }
            if constexpr (QM != 0) {   // block e4 / 8: lanes 8 m .. 8 m + 7 (whole blocks a warp: CN_W / 4 a multiple of 8)
                if (THREADS * j < CN_W / 4) {   // a warp-uniform test: the warps past the half-stream's float4 skip it
                    float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
                    amax = fmaxf(amax, ptx_shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, ptx_shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, ptx_shfl_xor_sync(0xffffffffu, amax, 4));
                    const float d = q8_1_finite(hc_div127_rn_noabi(amax)), inv = hc_q8_inv(d);
                    const uint32_t q = (uint32_t) (uint8_t) hc_q8_code(xv.x, inv) | (uint32_t) (uint8_t) hc_q8_code(xv.y, inv) << 8 |
                                       (uint32_t) (uint8_t) hc_q8_code(xv.z, inv) << 16 | (uint32_t) (uint8_t) hc_q8_code(xv.w, inv) << 24;
                    const int blk = e4 >> 3, sub = e4 & 7;
                    if (in) {
                        if constexpr (QM == 1) {
#if HC_BULK
                            *reinterpret_cast<uint32_t*>(smem + CN_XQOFF + k * CN_W + 4 * e4) = q;
#else
                            const int o_swiz = (e4 >> 2) ^ (k & 7);
                            *reinterpret_cast<uint32_t*>(smem + CN_XQOFF + k * CN_W + o_swiz * 16 + 4 * (e4 & 3)) = q;
#endif
                            if (sub == 0) reinterpret_cast<float*>(smem + CN_XDOFF)[k * CN_XB + blk] = __low2float(q8_1_ds(d, 0.0f));
                        } else {
                            HcQ81& o = xq.qg[k * xq.qstride + blk];
                            *reinterpret_cast<uint32_t*>(o.qs + 4 * sub) = q;
                            if (sub == 0) o.ds = q8_1_ds(d, 0.0f);   // (the sum: no reader)
                        }
                    }
                }
            }
        }
        if (ss) {
            const float s = warp_sum(sq);
            if (lane == 0) part[k * WARPS + warp] = s;
        }
    }
    __syncthreads();
    if (ss && tid < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[tid * WARPS + w];
        if (cns64 != nullptr) st_tagged(cns64 + tid * CN_HS + hs, s, tag);
        else cns[tid * CN_HS + hs] = s;
    }
}
// Warp w: rows 4 w .. 4 w + 3 against every token, lane L taking chunks L + 32 q, q ascending (one scale per chunk's dot
// product); the sums of all (row, token) pairs reduced 16 at a time.
template <int T>
__device__ __forceinline__ void cn_dot(const CnRows& w, int tid, int uwarp, const char* smem, uint64_t* bars,
                                       unsigned ph, float* cnp, unsigned long long* cnp64 = nullptr, unsigned tag = 0) {
    const int warp = uwarp, lane = tid & 31;
    if (4 * warp >= w.nrows) return;
#if HC_BULK
    mbar_wait(&bars[warp], ph);
#else
    hc_cp_wait();
    hc_ptx_syncwarp();
#endif
    const int soff = CN_WB + warp * CN_SWT;
    const float4* X = reinterpret_cast<const float4*>(smem + CN_XOFF);
    float acc[4 * T];
#pragma unroll
    for (int i = 0; i < 4 * T; ++i) acc[i] = 0.0f;
#pragma unroll 1
    for (int q = 0; q < CN_W / 256; ++q) {
        const int j = lane + 32 * q;
        float4 w0[4], w1[4];
        float sc[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = 4 * warp + r;
            const uint2 wq = *reinterpret_cast<const uint2*>(smem + row * CN_W + j * 8);
            w0[r] = i8x4_f(wq.x);
            w1[r] = i8x4_f(wq.y);
            sc[r] = h2f(reinterpret_cast<const uint16_t*>(smem + soff + r * CN_SB)[j >> 2]);
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float4 x0 = X[k * (CN_W / 4) + j];
            const float4 x1 = X[k * (CN_W / 4) + CN_W / 8 + j];
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[r * T + k] = fmaf(sc[r], dot8ff(w0[r], w1[r], x0, x1), acc[r * T + k]);
        }
    }
    constexpr int ROUNDS = (4 * T + 15) / 16;
#pragma unroll
    for (int rd = 0; rd < ROUNDS; ++rd) {
        float v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = rd * 16 + i < 4 * T ? acc[rd * 16 + i] : 0.0f;
        const float s = warp_sum16(v, lane);
        const int m = rd * 16 + (lane >> 1);
        if ((lane & 1) == 0 && m < 4 * T) {
            const int r = m / T, k = m - r * T;
            const size_t o = ((size_t) k * CN_HS + w.hs) * CN_ROWS + w.row0 + 4 * warp + r;
            if (cnp64 != nullptr) st_tagged(cnp64 + o, s, tag);
            else cnp[o] = s;
        }
    }
}
// ---- the int8-row form (HcFusedArgs::i8_down / i8_up)
// cn_dot in the int8-row form: warp w's rows 4 w .. 4 w + 3 (codes in shared memory, row scales from global memory)
// against every token's q8_1 x. Lane (h, r, c) = (lane / 16, lane / 4 % 4, lane % 4) runs chain c (blocks c, c + 4, ..)
// of row 4 w + r for tokens h, h + 2, ..: each block's exact integer dot, then acc = fmaf(d_x, dot, acc); the
// chains end as ((c0 + c1) + (c2 + c3)) times the row's scale (native_mmvq's int8-row chain).
template <int T>
__device__ __forceinline__ void cn_dot_i8(const HcFusedArgs& a, const CnRows& w, int tid, int uwarp, char* smem,
                                          uint64_t* bars, unsigned ph, unsigned long long* cnp, unsigned tag,
                                          const float* s_dw) {
#if !HC_BULK && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    (void) bars;
    (void) ph;
    static_assert(WARPS == 8 && CN_RG == 32 && T <= 8, "8-warp 32-row IMMA tile");
    hc_cp_wait();
    __syncthreads();
    const int warp = uwarp, lane = tid & 31, m_tile = warp >> 2, chain = warp & 3;
    const int g = lane >> 2, t4 = lane & 3;
    const int rA = 16 * m_tile + g, rB = rA + 8;
    const char* const qs = smem + CN_XQOFF;
    const float* const xd = reinterpret_cast<const float*>(smem + CN_XDOFF);
    float ch[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < CN_XB / 4; ++i) {
        const int kb = 4 * i + chain;
        const int o0 = (2 * kb) ^ g, o1 = (2 * kb + 1) ^ g;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(smem + rA * CN_W + o0 * 16 + 4 * t4);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(smem + rB * CN_W + o0 * 16 + 4 * t4);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(smem + rA * CN_W + o1 * 16 + 4 * t4);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(smem + rB * CN_W + o1 * 16 + 4 * t4);
        const uint32_t b0 = g < T ? *reinterpret_cast<const uint32_t*>(qs + g * CN_W + o0 * 16 + 4 * t4) : 0u;
        const uint32_t b1 = g < T ? *reinterpret_cast<const uint32_t*>(qs + g * CN_W + o1 * 16 + 4 * t4) : 0u;
        const int k0 = 2 * t4, k1 = k0 + 1;
        const float dx0 = k0 < T ? xd[k0 * CN_XB + kb] : 0.0f;
        const float dx1 = k1 < T ? xd[k1 * CN_XB + kb] : 0.0f;
        int d[4];
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
            : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
        ch[0] = fmaf(dx0, float(d[0]), ch[0]);
        ch[1] = fmaf(dx1, float(d[1]), ch[1]);
        ch[2] = fmaf(dx0, float(d[2]), ch[2]);
        ch[3] = fmaf(dx1, float(d[3]), ch[3]);
    }
    auto* const ex = reinterpret_cast<float (*)[2][4][32]>(smem + CN_XOFF);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) ex[chain][m_tile][jj][lane] = ch[jj];
    __syncthreads();
    const int jj = chain;
    const int k = 2 * t4 + (jj & 1), row_l = 16 * m_tile + g + 8 * (jj >> 1);
    if (k < T && row_l < w.nrows) {
        const float dw = s_dw != nullptr ? s_dw[row_l]
                                         : __ldg(reinterpret_cast<const float*>(a.i8_down + (size_t) LR * D) + w.row0 + row_l);
        const float tot = __fadd_rn(__fadd_rn(ex[0][m_tile][jj][lane], ex[1][m_tile][jj][lane]),
                                    __fadd_rn(ex[2][m_tile][jj][lane], ex[3][m_tile][jj][lane]));
        st_tagged(cnp + ((size_t) k * CN_HS + w.hs) * CN_ROWS + w.row0 + row_l, __fmul_rn(tot, dw), tag);
    }
#else
    constexpr int TH = (T + 1) / 2;
    const int warp = uwarp, lane = tid & 31, c = lane & 3, r = (lane >> 2) & 3, h = lane >> 4;
    if (4 * warp >= w.nrows) return;
    const int row = w.row0 + 4 * warp + r;
    const float dw = s_dw != nullptr ? s_dw[row - w.row0] : __ldg(reinterpret_cast<const float*>(a.i8_down + (size_t) LR * D) + row);
#if HC_BULK
    mbar_wait(&bars[warp], ph);
#else
    hc_cp_wait();
    hc_ptx_syncwarp();
#endif
    const int8_t* qs = reinterpret_cast<const int8_t*>(smem + CN_XQOFF);
    const float* xd = reinterpret_cast<const float*>(smem + CN_XDOFF);
    const char* wr = smem + (4 * warp + r) * CN_W;
    float acc[TH];
#pragma unroll
    for (int i = 0; i < TH; ++i) acc[i] = 0.0f;
#pragma unroll 2
    for (int b = 0; b < CN_XB / 4; ++b) {
        const int kb = 4 * b + c;
        const int4 w0 = *reinterpret_cast<const int4*>(wr + 32 * kb), w1 = *reinterpret_cast<const int4*>(wr + 32 * kb + 16);
#pragma unroll
        for (int i = 0; i < TH; ++i) {
            const int k = 2 * i + h;
            if (k >= T) continue;
            const int4 x0 = *reinterpret_cast<const int4*>(qs + k * CN_W + 32 * kb);
            const int4 x1 = *reinterpret_cast<const int4*>(qs + k * CN_W + 32 * kb + 16);
            int v = __dp4a(w0.x, x0.x, 0);
            v = __dp4a(w0.y, x0.y, v); v = __dp4a(w0.z, x0.z, v); v = __dp4a(w0.w, x0.w, v);
            v = __dp4a(w1.x, x1.x, v); v = __dp4a(w1.y, x1.y, v); v = __dp4a(w1.z, x1.z, v); v = __dp4a(w1.w, x1.w, v);
            acc[i] = fmaf(xd[k * CN_XB + kb], float(v), acc[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < TH; ++i) {
        const float s01 = __fadd_rn(acc[i], ptx_shfl_xor_sync(0xffffffffu, acc[i], 1));   // c0 + c1 at c = 0, c2 + c3 at c = 2
        const float tot = __fadd_rn(s01, ptx_shfl_xor_sync(0xffffffffu, s01, 2));
        const int k = 2 * i + h;
        if (c == 0 && k < T) st_tagged(cnp + ((size_t) k * CN_HS + w.hs) * CN_ROWS + row, __fmul_rn(tot, dw), tag);
    }
#endif
}
// An up item's lo (into lo_s, row stride ls) and rs (into rs_s) from the down items' tagged sums, each read until it
// carries the read's tag; `out`: also the read's lo, rs and inject outputs.
template <int T, bool DBG>
__device__ __forceinline__ void cn_lo(const HcFusedArgs& a, const unsigned long long* cnp, const unsigned long long* cns, unsigned tag,
                      int tid, float* lo_s, int ls, float* rs_s, bool out, unsigned long long* dbg, int b) {
    constexpr int NI = (T * LR + THREADS - 1) / THREADS;
    const unsigned long long none = (unsigned long long) tag << 32;   // a slot past the rows: already settled
    if (tid < T * HC) {
        const int k = tid >> 2, c = tid & 3;
        unsigned long long q[2] = {ld_tagged_raw(cns + k * CN_HS + 2 * c), ld_tagged_raw(cns + k * CN_HS + 2 * c + 1)};
        tagged_settle(q, tag, [&](int i) { return cns + k * CN_HS + 2 * c + i; });
        const float s = __uint_as_float((unsigned) q[0]) + __uint_as_float((unsigned) q[1]);
        const float rsv = rsqrtf(hc_divN_rn_noabi(s) + a.eps);
        rs_s[tid] = rsv;
        if (out) a.rs[tid] = rsv;
    }
    // the w_inject rows' sums too, in every up item: once all have arrived (the barrier below), every down item has read
    // R, and the item may write R' in place
    float qi_sum[HC];
    const int ik = tid >> 2, ir = tid & 3;
    if (tid < T * HC && a.q_inject != nullptr) {
        unsigned long long qi[2 * HC];
#pragma unroll
        for (int m = 0; m < 2 * HC; ++m) qi[m] = ld_tagged_raw(cnp + ((size_t) ik * CN_HS + m) * CN_ROWS + LR + ir);
        tagged_settle(qi, tag, [&](int m) { return cnp + ((size_t) ik * CN_HS + m) * CN_ROWS + LR + ir; });
#pragma unroll
        for (int c = 0; c < HC; ++c)
            qi_sum[c] = __uint_as_float((unsigned) qi[2 * c]) + __uint_as_float((unsigned) qi[2 * c + 1]);
    }
    __syncthreads();
    if (out && tid < T * HC && a.inject_out != nullptr && a.q_inject != nullptr) {
        float v = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) v = fmaf(rs_s[ik * HC + c], qi_sum[c], v);
        a.inject_out[tid] = v;
    }
    constexpr int STEP = (NI >= 2 && (NI & 1) == 0) ? 2 : 1;
#pragma unroll 1
    for (int i0 = 0; i0 < NI; i0 += STEP) {
        unsigned long long w[STEP * CN_HS];
#pragma unroll
        for (int ii = 0; ii < STEP; ++ii) {
            const int i = i0 + ii, idx = tid + THREADS * i, k = idx / LR, row = idx - k * LR;
#pragma unroll
            for (int h = 0; h < CN_HS; ++h)
                w[ii * CN_HS + h] = (i < NI && idx < T * LR) ? ld_tagged_raw(cnp + ((size_t) k * CN_HS + h) * CN_ROWS + row) : none;
        }
        tagged_settle(w, tag, [&](int m) {
            const int ii = m / CN_HS, h = m - ii * CN_HS, i = i0 + ii, idx = tid + THREADS * i, k = idx / LR, row = idx - k * LR;
            return cnp + ((size_t) k * CN_HS + h) * CN_ROWS + row;
        });
#pragma unroll
        for (int ii = 0; ii < STEP; ++ii) {
            const int i = i0 + ii, idx = tid + THREADS * i, k = idx / LR, row = idx - k * LR;
            if (i >= NI || idx >= T * LR) continue;
            float v = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c)
                v = fmaf(rs_s[k * HC + c], __uint_as_float((unsigned) w[ii * CN_HS + 2 * c]) + __uint_as_float((unsigned) w[ii * CN_HS + 2 * c + 1]), v);
            const float x = v / (float) HC;
            const float l = hc_div_rn_noabi(x, 1.0f + __expf(-x));
            lo_s[k * ls + row] = l;
            if (out) a.lo[idx] = l;
        }
    }
    stamp<DBG>(dbg, b, 11, tid);
    __syncthreads();
    stamp<DBG>(dbg, b, 12, tid);
    stamp<DBG>(dbg, b, 14, tid);
}


// The up CTA u of nu: columns [c0, c0 + nc) of every stream (nc <= UPCM_SL); its slice of w_up as 8-bit rows in
// shared memory.
struct UpSlice {
    int c0, nc;
};
__device__ __forceinline__ UpSlice up_slice(int u, int nu) {
    const int c0 = u * N / nu, c1 = (u + 1) * N / nu;
    return {c0, c1 - c0};
}
constexpr int SU8 = (LR / G8 + 7) & ~7;   // f16 per up row's scales (LR / G8 padded, as hc8_make pads: a 16-byte aligned run)
constexpr int UPG = 4;
constexpr int UPGB8 = UPG * LR + 16;   // 8-bit rows in groups of UPG, 16 bytes after each group
constexpr int LOS = LR + 8;   // the eight tokens' rows of one k-step on distinct banks per half-warp
constexpr int NG8 = LR / G8;  // scale groups per up row
// Shared memory of an up CTA: [the slice (UPCM bytes, or the grouped rows when larger)][lo T x LOS][rp T x 4 x nc: R']
// [px T x 4 x nc: R' * w_norm][g T x 4 x nc][the rows' scales 4 UPCM_SL x SU8 f16, 128-byte aligned]
struct UpSmem {
    float *lo, *rp, *px, *g;
    uint16_t* sc;
};
// The slice as one tensor copy (hc_up_tma): 16-byte k-chunk c of row slot r = 32 stream + col at c * UPCM_CH + 16 r
// (eight consecutive slots are one conflict-free ldmatrix matrix); scales at slot * SU8.
constexpr int UPCM_SL = 32;                    // row slots per stream
constexpr int UPCM_CH = HC * UPCM_SL * 16;     // bytes per k-chunk
constexpr int UPCM = LR / 16 * UPCM_CH;        // the slice's bytes
__device__ __forceinline__ int up_w8_bytes(int nc) { return nc * UPGB8 > UPCM ? nc * UPGB8 : UPCM; }
__device__ __forceinline__ UpSmem up_smem(char* smem, int nc, int T) {
    UpSmem u;
    u.lo = reinterpret_cast<float*>(smem + (size_t) up_w8_bytes(nc));
    u.rp = u.lo + T * LOS;
    u.px = u.rp + T * HC * nc;
    u.g = u.px + T * HC * nc;
    {   // aligned up to 128 bytes by an offset from u.g: preserves shared address space
        char* const p = reinterpret_cast<char*>(u.g + T * HC * nc);
        u.sc = reinterpret_cast<uint16_t*>(p + ((128u - (unsigned) (reinterpret_cast<uintptr_t>(p) & 127u)) & 127u));
    }
    return u;
}
// An up item's shared memory at the widest slice and tile: the slice's area, UpSmem, then the scales' area (the 8-bit
// rows' f16 scales, or in the int8-row form lo's q8_1 blocks) after its 128-byte alignment
constexpr int UPSC_B = 4 * UPCM_SL * SU8 * 2 > MAXT * (LR / 32) * 36 ? 4 * UPCM_SL * SU8 * 2 : MAXT * (LR / 32) * 36;
static_assert(128 + UPSC_B + HC * UPCM_SL * 4 + (UPCM_SL * UPGB8 > UPCM ? UPCM_SL * UPGB8 : UPCM) +
                  (MAXT * LOS + 3 * MAXT * HC * UPCM_SL) * 4 <= SMEM,
              "an up item fits, with its row slots' int8-row scales after the scales' area");

#if HC_BULK
// Thread 0: the slice's 8-bit rows (32 slots per stream from column c0; slots past the slice hold other columns or
// zeros) and their scales in up_smem's chunk layout, completing on bar.
__device__ __forceinline__ void hc_up_tma(UpSlice sl, char* smem, uint16_t* sc, const CUtensorMap* tm, uint64_t* bar, bool i8) {
    mbar_expect_tx(bar, UPCM + (i8 ? 0 : HC * UPCM_SL * SU8 * 2));
    tma_4d(smem, &tm[0], 0, sl.c0, 0, 0, bar);
    if (!i8) tma_3d(sc, &tm[1], 0, sl.c0, 0, bar);
}
#else
// Compute capability 8.9, every thread: the same slice by cp.async (zeros for the slots past the matrix's last column,
// as the tensor copy fills them).
__device__ __forceinline__ void hc_up_copy(const HcFusedArgs& a, UpSlice sl, int tid, char* smem, uint16_t* sc) {
    constexpr int KC = LR / 16;    // 16-byte k-chunks of a row
    constexpr int SC8 = SU8 / 8;   // 16-byte chunks of a row's scales
    constexpr int NQ = HC * UPCM_SL * KC, NS = HC * UPCM_SL * SC8;
    const int8_t* const qup = a.i8_up != nullptr ? a.i8_up : a.q_up;
#pragma unroll 1
    for (int v = tid; v < NQ; v += THREADS) {
        const int kc = v % KC, t = v / KC, slot = t % UPCM_SL, c = t / UPCM_SL, col = sl.c0 + slot;
        void* const dst = smem + kc * UPCM_CH + 16 * (c * UPCM_SL + slot);
        if (col < N) hc_cp16(dst, qup + ((size_t) (c * N + col)) * LR + 16 * kc);
        else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (a.i8_up == nullptr) {
#pragma unroll 1
        for (int v = tid; v < NS; v += THREADS) {
            const int kc = v % SC8, t = v / SC8, slot = t % UPCM_SL, c = t / UPCM_SL, col = sl.c0 + slot;
            void* const dst = sc + (size_t) (c * UPCM_SL + slot) * SU8 + kc * 8;
            if (col < N) hc_cp16(dst, a.s_up + ((size_t) (c * N + col)) * SU8 + kc * 8);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    hc_cp_commit();
}
#endif

// Before the down items are done: R' for the slice and R' * w_norm.
template <int T>
__device__ __forceinline__ void hc_up_pre(const HcFusedArgs& a, UpSlice sl, int tid, char* smem) {
    const int nc = sl.nc;
    const UpSmem u = up_smem(smem, nc, T);
#pragma unroll 1
    for (int idx = tid; idx < T * HC * nc; idx += THREADS) {
        const int k = idx / (HC * nc), rem = idx - k * HC * nc, c = rem / nc, dd = rem - c * nc;
        const int i = c * N + sl.c0 + dd;
        float rv = a.R[(size_t) k * D + i];
        if (a.apply) rv = fmaf(bo_at(a, k, sl.c0 + dd), 2.0f * sigmoidf_(a.inj_prev[k * HC + c] / (float) HC), rv);
        u.rp[idx] = rv;
        u.px[idx] = rv * a.w_norm[i];
    }
}

// R' of the slice to the read's R.
template <int T>
__device__ __forceinline__ void hc_up_rout(const HcFusedArgs& a, UpSlice sl, int tid, char* smem) {
    const int nc = sl.nc, c0 = sl.c0;
    const UpSmem u = up_smem(smem, nc, T);
#pragma unroll 1
    for (int idx = tid; idx < T * HC * nc; idx += THREADS) {
        const int k = idx / (HC * nc), rem = idx - k * HC * nc, c = rem / nc, dd = rem - c * nc;
        a.R_out[(size_t) k * D + c * N + c0 + dd] = u.rp[idx];
    }
}
// The 8-bit up rows on tensor cores: one ldmatrix.x4 of int8 rows covers a whole scale group (32 values) of the tile's
// 16 rows, thread (g, t4) holding bytes 4 t4..4 t4 + 3 of each 16-value half.  Those become f16 pairs (exact), the
// mma's k order permuted alike in A and B: the pair (4 t4, 4 t4 + 1) as k (2 t4, 2 t4 + 1), (4 t4 + 2, 4 t4 + 3) as
// (2 t4 + 8, 2 t4 + 9), so a token's lo loads as one float4 per half.  lo is split into f16 hi + lo parts; each
// group's sums are scaled by their row's scale into the fp32 total.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void split_f16(float a, float b, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(a, b);
    const float2 hf = __half22float2(h);
    const __half2 l = __floats2half2_rn(a - hf.x, b - hf.y);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}
// The up rows on tensor cores: lo and rs come from the down items' sums (cn_lo; `out`: this item writes the read's lo,
// rs and inject), the slice from up_smem's chunk layout with warp w on slots 16 w .. 16 w + 15.
template <int T, bool DBG>
__device__ __forceinline__ void hc_up_main_mma8(const HcFusedArgs& a, UpSlice sl, int tid, int uwarp, char* smem,
                                                unsigned long long* dbg, int b, const unsigned long long* cnp,
                                                const unsigned long long* cns, unsigned tag, bool out, uint64_t* wbar,
                                                unsigned wph, const float* s_udw) {
    static_assert(T <= 8, "one mma column per token");
    const int lane = tid & 31, warp = uwarp, nc = sl.nc, c0 = sl.c0, g = lane >> 2, t4 = lane & 3;
    const UpSmem u = up_smem(smem, nc, T);
    __shared__ float s_rsv8[MAXT * HC];
    cn_lo<T, DBG>(a, cnp, cns, tag, tid, u.lo, LOS, s_rsv8, out, dbg, b);
    if (a.apply) hc_up_rout<T>(a, sl, tid, smem);   // every down item has read R (cn_lo saw all their sums)
#if HC_BULK
    mbar_wait(wbar, wph);   // the slice's 8-bit rows
#else
    (void) wbar;
    (void) wph;
    hc_cp_wait();           // the slice's 8-bit rows
#endif
    __syncthreads();
    float rsr[2][HC];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int c = 0; c < HC; ++c) rsr[j][c] = 2 * t4 + j < T ? s_rsv8[(2 * t4 + j) * HC + c] : 0.0f;
    stamp<DBG>(dbg, b, 9, tid);
    constexpr int ks = 2 * UPCM_CH;   // bytes per k-step
    const unsigned addr = smem_u32(smem + (lane >> 4) * UPCM_CH + (16 * warp + (lane & 15)) * 16);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (a.i8_up != nullptr) {
        // lo as q8_1 blocks (cn_lo wrote it), then the int8-row chain on int8 tensor cores: block s's exact integer
        // dots of the tile's 16 rows x 8 tokens, chain s % 4 adding d_x times each in order, the sum
        // times the row's scale
        HcQ81* loq = reinterpret_cast<HcQ81*>(u.sc);
        for (int w = warp; w < T * (LR / 32); w += WARPS) {
            const int k = w / (LR / 32), j = w - k * (LR / 32);
            hc_q8_1_store_i8(u.lo[k * LOS + 32 * j + lane], loq, w, lane);
        }
        __syncthreads();
        const float* srow = reinterpret_cast<const float*>(a.i8_up + (size_t) D * LR);
        float dw[2];
        static_assert(UPCM_SL == 32, "power-of-two slot stride");
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int slot = 16 * warp + g + 8 * h, c = slot >> 5, dd = slot & 31;
            dw[h] = s_udw != nullptr ? s_udw[slot] : dd < nc ? __ldg(srow + c * N + c0 + dd) : 0.0f;
        }
        float ch[4][4] = {};
#pragma unroll
        for (int s = 0; s < LR / 32; ++s) {
            uint32_t q[4];
#if HC_BULK
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(addr + s * ks));
#else
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(addr + s * ks) : "memory");
#endif
            const HcQ81& xb = loq[(g < T ? g : 0) * (LR / 32) + s];
            const uint32_t b0 = g < T ? *reinterpret_cast<const uint32_t*>(xb.qs + 4 * t4) : 0u;
            const uint32_t b1 = g < T ? *reinterpret_cast<const uint32_t*>(xb.qs + 16 + 4 * t4) : 0u;
            int d[4];
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(b0), "r"(b1), "r"(0));
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const int k = 2 * t4 + (jj & 1);
                const float dx = k < T ? __low2float(loq[k * (LR / 32) + s].ds) : 0.0f;
                ch[s & 3][jj] = fmaf(dx, float(d[jj]), ch[s & 3][jj]);
            }
        }
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) acc[jj] = __fmul_rn(__fadd_rn(__fadd_rn(ch[0][jj], ch[1][jj]), __fadd_rn(ch[2][jj], ch[3][jj])), dw[jj >> 1]);
    } else {
    const float* const lb = u.lo + (g < T ? g : 0) * LOS + 4 * t4;
    const uint16_t* const sc0 = u.sc + (16 * warp + g) * SU8;
    const uint16_t* const sc1 = u.sc + (16 * warp + g + 8) * SU8;
#pragma unroll
    for (int s = 0; s < NG8; ++s) {
        uint32_t q[4];
#if HC_BULK
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(addr + s * ks));
#else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(addr + s * ks) : "memory");
#endif
        float gh[4] = {0.f, 0.f, 0.f, 0.f}, gl[4] = {0.f, 0.f, 0.f, 0.f};   // the group's hi and lo chains
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t af[4] = {i8x2_h2<false>(q[2 * h]), i8x2_h2<false>(q[2 * h + 1]), i8x2_h2<true>(q[2 * h]),
                                    i8x2_h2<true>(q[2 * h + 1])};
            float4 x = *reinterpret_cast<const float4*>(lb + 32 * s + 16 * h);
            if (g >= T) x = make_float4(0.f, 0.f, 0.f, 0.f);
            uint32_t h0, l0, h1, l1;
            split_f16(x.x, x.y, h0, l0);
            split_f16(x.z, x.w, h1, l1);
            mma_f16(gh, af, h0, h1);
            mma_f16(gl, af, l0, l1);
        }
        const float s0 = h2f(sc0[s]), s1 = h2f(sc1[s]);
        acc[0] = fmaf(s0, gh[0] + gl[0], acc[0]);
        acc[1] = fmaf(s0, gh[1] + gl[1], acc[1]);
        acc[2] = fmaf(s1, gh[2] + gl[2], acc[2]);
        acc[3] = fmaf(s1, gh[3] + gl[3], acc[3]);
    }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int k = 2 * t4 + (j & 1);
        const int slot = 16 * warp + g + 8 * (j >> 1), c = slot >> 5, dd = slot & 31;
        if (dd >= nc || k >= T) continue;
        const int idx = (k * HC + c) * nc + dd;
        float rsc = rsr[j & 1][0];
#pragma unroll
        for (int cc = 1; cc < HC; ++cc) rsc = c == cc ? rsr[j & 1][cc] : rsc;
        const float x = u.px[idx] * rsc;
        u.g[idx] = x * sigmoidf_(acc[j]);
    }
    __syncthreads();
    stamp<DBG>(dbg, b, 4, tid);
    if (up_q8_inline(a, c0, nc)) {   // a warp's 32 values are one q8_1 block of one token
        for (int k = warp; k < T; k += WARPS) {
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) s += u.g[(k * HC + c) * 32 + lane];
            const float mv = s / (float) HC;
            a.mixed[(size_t) k * N + c0 + lane] = mv;
            hc_q8_1_store_native(mv, static_cast<HcQ81*>(a.xq), k * (N / 32) + c0 / 32, lane);
        }
    } else {
#pragma unroll 1
        for (int i = tid; i < T * nc; i += THREADS) {
            const int k = i / nc, col = i - k * nc;
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) s += u.g[(k * HC + c) * nc + col];
            a.mixed[(size_t) k * N + c0 + col] = s / (float) HC;
        }
    }
    stamp<DBG>(dbg, b, 5, tid);
}
#endif

// warp_sum16 with the flush-to-zero adds of a fast-math build (mmvf_warp_sum)
template <int O, int N_HALF>
__device__ __forceinline__ void warp_sum16_step_ftz(float (&v)[16], int lane) {
    const bool h = (lane & O) != 0;
#pragma unroll
    for (int j = 0; j < N_HALF; ++j) {
        const float keep = h ? v[j + N_HALF] : v[j], send = h ? v[j] : v[j + N_HALF];
        v[j] = add_ftz(keep, ptx_shfl_xor_sync(0xffffffffu, send, O));
    }
}
__device__ __forceinline__ float warp_sum16_ftz(float (&v)[16], int lane) {
    warp_sum16_step_ftz<16, 8>(v, lane);
    warp_sum16_step_ftz<8, 4>(v, lane);
    warp_sum16_step_ftz<4, 2>(v, lane);
    warp_sum16_step_ftz<2, 1>(v, lane);
    return add_ftz(v[0], ptx_shfl_xor_sync(0xffffffffu, v[0], 1));
}

// Router rows [e0, e1) (at most RT_MAX_ROWS, their weights at wsm): bf16_f32_mmvf_multi_kernel<256, *>'s per-row
// order - thread t's pairs t + 256 j, two ordered FMAs each, the warp's xor tree, then the tree over the 8 warp sums
// and 24 zeros - for every row and token at once; the xor trees run 16 values at a time (warp_sum16_ftz).
// `sh`: one row more at wsm, the shared expert's gate input, whose dot gives gate_sh (shared_expert_multi's sigmoid).
template <int T, int RMAX = RT_MAX_ROWS>
__device__ __forceinline__ void hc_router_rows(const HcFusedArgs& a, const uint16_t* wsm, int e0, int e1, int tid,
                                               int uwarp, float* partials /* [RMAX * T][WARPS] */,
                                               unsigned long long* lg64, unsigned tag, bool sh) {
    const int lane = tid & 31, warp = uwarp, ne = e1 - e0, nr = ne + (sh ? 1 : 0);
    constexpr int PAIRS = N / 2 / THREADS;   // 5 (4 at N == 2048)
    constexpr int TG = (RMAX * T <= 32) ? T : (T < 4 ? T : 4);        // tokens per pass
    constexpr int NV = RMAX * TG;            // values per lane per pass (28 at most: two rounds of 16)
    constexpr int ROUNDS = (NV + 15) / 16;
    static_assert(NV <= 32, "two rounds at most");
#pragma unroll 1
    for (int k0 = 0; k0 < T; k0 += TG) {
        float2 xa[TG][PAIRS];
#pragma unroll
        for (int q = 0; q < TG; ++q)
#pragma unroll
            for (int j = 0; j < PAIRS; ++j)
                xa[q][j] = k0 + q < T ? __ldcg(reinterpret_cast<const float2*>(a.mixed + (size_t) (k0 + q) * N) + tid + THREADS * j)
                                      : make_float2(0.f, 0.f);
        float acc[32];
#pragma unroll
        for (int e = 0; e < RMAX; ++e) {
            uint32_t wr[PAIRS];
#pragma unroll
            for (int j = 0; j < PAIRS; ++j)
                wr[j] = e < nr ? reinterpret_cast<const uint32_t*>(wsm + (size_t) e * N)[tid + THREADS * j] : 0u;
#pragma unroll
            for (int q = 0; q < TG; ++q) {
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < PAIRS; ++j) {
                    const float w0 = __uint_as_float(wr[j] << 16), w1 = __uint_as_float(wr[j] & 0xffff0000u);
                    s = fma_ftz(w0, xa[q][j].x, s);
                    s = fma_ftz(w1, xa[q][j].y, s);
                }
                acc[e * TG + q] = s;
            }
        }
#pragma unroll
        for (int i = NV; i < 32; ++i) acc[i] = 0.0f;
        // the warp trees: value m of round r lands on lanes 2m, 2m + 1
#pragma unroll
        for (int r = 0; r < ROUNDS; ++r) {
            float v[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = acc[r * 16 + i];
            const float sum = warp_sum16_ftz(v, lane);
            const int m = r * 16 + (lane >> 1);
            if ((lane & 1) == 0 && m < NV) partials[m * WARPS + warp] = sum;
        }
        __syncthreads();
        // the tree over the warps: warp 0, lane l < 8 holds warp l's sum, the rest zeros
        if (warp == 0) {
#pragma unroll
            for (int r = 0; r < ROUNDS; ++r) {
                float v[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int m = r * 16 + i;
                    v[i] = lane < WARPS && m < NV ? partials[m * WARPS + lane] : 0.0f;
                }
                const float sum = warp_sum16_ftz(v, lane);
                const int m = r * 16 + (lane >> 1), e = m / TG, q = m - e * TG;
                if ((lane & 1) == 0 && m < NV && e < ne && k0 + q < T) {
                    a.logits[(size_t) (k0 + q) * NE + e0 + e] = sum;
                    st_tagged(lg64 + (size_t) (k0 + q) * NE + e0 + e, sum, tag);
                } else if ((lane & 1) == 0 && m < NV && e == ne && sh && k0 + q < T) {
                    a.gate_sh[k0 + q] = __fdividef(1.0f, 1.0f + __expf(-sum));
                }
            }
        }
        __syncthreads();
    }
}

// native_router.cu `route` for token k, on one warp, selecting by candidates instead of ten argmax passes.  The ten
// passes pick, in order, the largest p with ties to the lower expert - a total order - so the same ten come out of:
// theta = the 10th largest of the 32 lane maxima (every expert of the top ten is at least theta), then every expert
// at least theta ranked by counting.  `cand` is shared memory for 2 * 512 + 2 * 10 words.
// `tg` non-null: the logits come as tagged data (settled on `tag`) instead of plain floats from `logits`.
template <bool DBG>
__device__ __forceinline__ void hc_top10(const float* logits, int32_t* ids, float* weights, int lane, uint32_t* cand,
                         unsigned long long* dbg, int b, const unsigned long long* tg, unsigned tag) {
    constexpr int REG = NE / 32;
    float values[REG];
    if (tg != nullptr) {
        constexpr unsigned ALL = (1u << REG) - 1u;
        unsigned settled = 0u;
#pragma unroll
        for (int i = 0; i < REG; ++i) values[i] = 0.0f;
        do {
#pragma unroll
            for (int i = 0; i < REG; ++i) {
                if (!(settled & (1u << i))) {
                    const unsigned long long wi = ld_tagged_raw(tg + lane + i * 32);
                    if ((unsigned) (wi >> 32) == tag) {
                        values[i] = __uint_as_float((unsigned) wi);
                        settled |= 1u << i;
                    }
                }
            }
        } while (hc_ptx_uniform_u32(settled != ALL) != 0u);
    } else {
#pragma unroll
        for (int i = 0; i < REG; ++i) values[i] = __ldcg(logits + lane + i * 32);
    }
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) maximum = max_ftz(maximum, values[i]);
    maximum = warp_max_ftz(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] = expf_fast(sub_ftz(values[i], maximum));
        sum = add_ftz(sum, values[i]);
    }
    const float reciprocal = rcp_ftz(warp_sum_ftz(sum));
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] = mul_ftz(values[i], reciprocal);
        if (isnan(values[i])) values[i] = -FLT_MAX;
    }
    stamp<DBG>(dbg, b, 12, lane);
    // (v, e) before (v', e') when v > v' or (v == v' and e < e')
    auto before = [](float v, int e, float v2, int e2) { return v > v2 || (v == v2 && e < e2); };
    // the lane's maximum
    float bv = values[0];
    int be = lane;
#pragma unroll
    for (int i = 1; i < REG; ++i)
        if (values[i] > bv) { bv = values[i]; be = lane + 32 * i; }
    // theta: the lane maximum with exactly KT - 1 lane maxima before it
    int rank = 0;
#pragma unroll
    for (int m = 0; m < 32; ++m) {
        const float ov = ptx_shfl_sync(0xffffffffu, bv, m);
        const int oe = ptx_shfl_sync(0xffffffffu, be, m);
        rank += before(ov, oe, bv, be) ? 1 : 0;
    }
    const unsigned at9 = hc_ptx_ballot_sync(0xffffffffu, rank == KT - 1);
    const int src = __ffs(at9) - 1;
    const float tv = ptx_shfl_sync(0xffffffffu, bv, src);
    const int te = ptx_shfl_sync(0xffffffffu, be, src);
    // the candidates (not before theta is false), compacted into shared memory as (value bits, expert)
    unsigned mine = 0;
#pragma unroll
    for (int i = 0; i < REG; ++i)
        if (!before(tv, te, values[i], lane + 32 * i)) mine |= 1u << i;
    const int cnt = __popc(mine);
    int off = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = ptx_shfl_up_sync(0xffffffffu, off, o);
        if (lane >= o) off += y;
    }
    const int total = hc_ptx_uniform_i32(ptx_shfl_sync(0xffffffffu, off, 31));
    off -= cnt;
#pragma unroll
    for (int i = 0; i < REG; ++i)
        if (mine >> i & 1u) {
            cand[2 * off] = __float_as_uint(values[i]);
            cand[2 * off + 1] = (uint32_t) (lane + 32 * i);
            ++off;
        }
    hc_ptx_syncwarp();
    stamp<DBG>(dbg, b, 13, lane);
    // rank every candidate; ranks 0..9 are the selection in order
    float* top_v = reinterpret_cast<float*>(cand + 2 * NE);
    int* top_e = reinterpret_cast<int*>(cand + 2 * NE + KT);
    for (int c = lane; c < total; c += 32) {
        const float v = __uint_as_float(cand[2 * c]);
        const int e = (int) cand[2 * c + 1];
        int r = 0;
        for (int d = 0; d < total; ++d) r += before(__uint_as_float(cand[2 * d]), (int) cand[2 * d + 1], v, e) ? 1 : 0;
        if (r < KT) { top_v[r] = v; top_e[r] = e; }
    }
    hc_ptx_syncwarp();
    stamp<DBG>(dbg, b, 14, lane);
    // route's sums: lane L adds, in rank order, the selected values of its experts (expert & 31 == L)
    float selected_sum = 0.0f;
#pragma unroll
    for (int r = 0; r < KT; ++r)
        if ((top_e[r] & 31) == lane) selected_sum = add_ftz(selected_sum, top_v[r]);
    const float selected = lane < KT ? top_v[lane] : 0.0f;
    const int sel_e = lane < KT ? top_e[lane] : 0;
    selected_sum = max_ftz(warp_sum_ftz(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = rcp_ftz(selected_sum);
    if (lane < KT) {
        ids[lane] = sel_e;
        weights[lane] = mul_ftz(selected, inverse_selected_sum);
    }
}

// Inlined top-k item (avoids CUDA ABI stack frame & 255-reg allocation from __noinline__ on sm_89).
template <bool DBG>
__device__ __forceinline__ void hc_top10_item(const float* logits, int32_t* ids, float* weights, int lane, uint32_t* cand,
                                              unsigned long long* dbg, int b, const unsigned long long* tg,
                                              unsigned tag) {
    hc_top10<DBG>(logits, ids, weights, lane, cand, dbg, b, tg, tag);
}

// ---------------------------------------------------------------- the kernel
// The read is a queue of work items in dependency order: the down items, the up slices, the router rows, the top-10.
// A CTA claims one item at a time (in claim order) and waits only on items before its own, all of them claimed by
// running CTAs, so the read finishes however few of its CTAs are resident.  The down items form R' and x of their
// half-stream themselves and wait on nothing; the up slices wait on the down items, the router rows on the up slices,
// and the top-10 item reads the tagged logits as they land.
struct Items {
    int nu, up, rt, t10, end;
    __device__ __forceinline__ Items(int nb, int nu_, bool router) {
        const int nu0 = nu_ > 0 ? nu_ : (nb - CN_ND > CN_MIN_NU ? nb - CN_ND : CN_MIN_NU);   // CTAs claim several items when the grid is smaller
        nu = hc_ptx_uniform_i32(nu0);
        up = CN_ND;
        rt = hc_ptx_uniform_i32(up + nu0);
        t10 = hc_ptx_uniform_i32(up + nu0 + (router ? NRT : 0));
        end = hc_ptx_uniform_i32(up + nu0 + (router ? NRT + 1 : 0));
    }
};

constexpr int CAND_WORDS = 2 * NE + 2 * KT;   // hc_top10's shared memory per warp

template <int T, bool DBG>
__global__ void __launch_bounds__(THREADS, DBG ? 1 : 2) hc_fused_kernel(const __grid_constant__ HcLaunch L) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ __align__(128) char smem[];
#if HC_BULK
    __shared__ __align__(8) uint64_t bars[2];   // the up slice's copy, the router rows
    __shared__ __align__(8) uint64_t dbars[WARPS];   // the down items' rows, per warp
#endif
    __shared__ float s_ssp[MAXT * WARPS];   // the sums of squares per (token, warp)
    __shared__ int s_item;
    __shared__ unsigned s_tag;
    __shared__ int s_staged;
    __shared__ unsigned s_qpeek;
    const HcFusedArgs& a = L.a;
    const int b = blockIdx.x, tid = threadIdx.x, uwarp = hc_ptx_uniform_i32(tid >> 5), nb = L.nb;
    unsigned long long* dbg = L.dbg;
    HcSync* sy = &g_hc_sync[L.slot];
    stamp<DBG>(dbg, b, 0, tid);
    if (tid == 0) {
#if HC_BULK
        mbar_init(&bars[0], 1);
        mbar_init(&bars[1], 1);
        for (int p = 0; p < WARPS; ++p) mbar_init(&dbars[p], 1);
#endif
        s_item = (int) atomicAdd(&sy->q.v, 1u);
        s_staged = s_item < CN_ND ? 1 : 0;
        s_tag = *reinterpret_cast<const volatile unsigned*>(&sy->epoch.v) + 1u;   // the read's tag: its counter set's use count
        s_qpeek = 0u;
    }
    __syncthreads();
    int item = hc_ptx_uniform_i32(s_item);
#if HC_BULK
    bool cn_bars = false;  // the staged item uses dbars
    const CUtensorMap* const tms = reinterpret_cast<const CUtensorMap*>(L.tm);
#endif
    if (item < CN_ND) {    // the item's weights do not depend on the previous kernel
#if HC_BULK
        cn_bars = cn_issue(a, item, tid, smem, dbars, tms, reinterpret_cast<float*>(smem + CN_DWOFF));
#else
        cn_issue_cp(a, item, tid, uwarp, smem, reinterpret_cast<float*>(smem + CN_DWOFF));
#endif
    }
    if (L.early == 1) pdl_launch_dependents();
    if (!L.chain) pdl_wait();
    if (L.early == 2) pdl_launch_dependents();
    stamp<DBG>(dbg, b, 1, tid);
#if HC_BULK
    unsigned up_ph = 0, rt_ph = 0, dn_ph = 0;
#endif
    while (true) {
        const Items it(nb, L.nu, a.w_router != nullptr);
        if (item >= it.end) break;
        if (item < CN_ND) {
            const int d = item;
            float* const s_dw = reinterpret_cast<float*>(smem + CN_DWOFF);
            if constexpr (DBG) if (tid == 0) dbg[b * 16 + 15] = 1;
#if HC_BULK
            if (!hc_ptx_uniform_i32(s_staged)) cn_bars = cn_issue(a, d, tid, smem, dbars, tms, s_dw);
#else
            if (!hc_ptx_uniform_i32(s_staged)) cn_issue_cp(a, d, tid, uwarp, smem, s_dw);
#endif
            const CnRows w = cn_rows(a, d);
            if (w.q != nullptr) {
                const unsigned tag = hc_ptx_uniform_u32(s_tag);
                if (a.i8_down != nullptr && w.row0 < LR) {   // x and its q8_1 blocks (cn_x ends on a barrier)
                    cn_x<T, 1>(a, w.hs, tid, uwarp, smem, s_ssp, nullptr, d < CN_HS, {}, L.cns, tag);
                    stamp<DBG>(dbg, b, 2, tid);
#if HC_BULK
                    cn_dot_i8<T>(a, w, tid, uwarp, smem, dbars, dn_ph, L.cnp, tag, s_dw);
#else
                    cn_dot_i8<T>(a, w, tid, uwarp, smem, nullptr, 0u, L.cnp, tag, s_dw);
#endif
                } else {
                    cn_x<T>(a, w.hs, tid, uwarp, smem, s_ssp, nullptr, d < CN_HS, {}, L.cns, tag);
                    stamp<DBG>(dbg, b, 2, tid);
#if HC_BULK
                    cn_dot<T>(w, tid, uwarp, smem, dbars, dn_ph, nullptr, L.cnp, tag);
#else
                    cn_dot<T>(w, tid, uwarp, smem, nullptr, 0u, nullptr, L.cnp, tag);
#endif
                }
            }
#if HC_BULK
            if (cn_bars) dn_ph ^= 1u;
#endif
            stamp<DBG>(dbg, b, 3, tid);
        } else if (item < it.rt) {
            const UpSlice sl = up_slice(item - it.up, it.nu);
            if constexpr (DBG) if (tid == 0) dbg[b * 16 + 15] = 2;
            uint16_t* const sc8 = up_smem(smem, sl.nc, T).sc;
            float* const s_udw = reinterpret_cast<float*>(reinterpret_cast<char*>(sc8) + UPSC_B);   // the slots' row scales
#if HC_BULK
            if (tid == 0) hc_up_tma(sl, smem, sc8, &tms[4], &bars[0], a.i8_up != nullptr);   // ahead of R'
#else
            hc_up_copy(a, sl, tid, smem, sc8);   // ahead of R'
#endif
            if (a.i8_up != nullptr && tid < HC * UPCM_SL) {   // the slots' row scales, ahead of the wait
                const int c = tid >> 5, dd = tid & 31;
                s_udw[tid] = dd < sl.nc ? __ldg(reinterpret_cast<const float*>(a.i8_up + (size_t) D * LR) + c * N + sl.c0 + dd) : 0.0f;
            }
            hc_up_pre<T>(a, sl, tid, smem);
            if (tid == 0) s_qpeek = *reinterpret_cast<const volatile unsigned*>(&sy->q.v);
            stamp<DBG>(dbg, b, 2, tid);
            const unsigned tag = hc_ptx_uniform_u32(s_tag);
#if HC_BULK
            hc_up_main_mma8<T, DBG>(a, sl, tid, uwarp, smem, dbg, b, L.cnp, L.cns, tag, item == it.up, &bars[0], up_ph,
                                    a.i8_up != nullptr ? s_udw : nullptr);
            up_ph ^= 1u;
#else
            hc_up_main_mma8<T, DBG>(a, sl, tid, uwarp, smem, dbg, b, L.cnp, L.cns, tag, item == it.up, nullptr, 0u,
                                    a.i8_up != nullptr ? s_udw : nullptr);
#endif
            if (a.xq != nullptr && a.w_router == nullptr && !up_q8_inline(a, sl.c0, sl.nc))
                hc_up_q8<T>(a, sl.c0, sl.nc, tid, uwarp, g_hc_q8cnt[L.slot]);
            if (a.w_router != nullptr) {   // nothing waits on it without a router
                __syncthreads();
                if (tid == 0) {
                    __threadfence();
                    if (atomicAdd(&sy->up.v, 1u) == (unsigned) it.nu - 1u && a.pub_ctr != nullptr) {
                        __threadfence();   // the last slice: mixed is complete
                        atomicAdd(a.pub_ctr + 2, 1u);
                    }
                }
            }
            stamp<DBG>(dbg, b, 3, tid);
        } else if (item >= it.t10) {
            // the top-10 once every router row has stored its logits: warp k takes token k
            if constexpr (DBG) if (tid == 0) dbg[b * 16 + 15] = 3;
            stamp<DBG>(dbg, b, 8, tid);
            const int k = uwarp;
            uint32_t* cand = reinterpret_cast<uint32_t*>(smem) + k * CAND_WORDS;
            if (k < T)
                hc_top10_item<DBG>(a.logits + (size_t) k * NE, a.ids + (size_t) k * KT, a.weights + (size_t) k * KT, tid & 31,
                                   cand, uwarp == 0 ? dbg : nullptr, b, L.lg64 + (size_t) k * NE, hc_ptx_uniform_u32(s_tag));
            if (a.pub_ctr != nullptr) cta_signal(a.pub_ctr + 1, tid);   // the ids are out
            __syncthreads();
            stamp<DBG>(dbg, b, 6, tid);
        } else {
            const int r = item - it.rt, e0 = r * NE / NRT, e1 = (r + 1) * NE / NRT;
            const bool sh = r == 0 && a.w_gate_sh != nullptr;   // item 0's spare row: the shared expert's gate input
            char* const rt_p = smem + RT_MAX_ROWS * N * 2;
#if HC_BULK
            if (tid == 0) {   // the rows into shared memory while the up slices run
                const unsigned bytes = (unsigned) (e1 - e0) * N * 2;
                mbar_expect_tx(&bars[1], bytes + (sh ? N * 2 : 0));
                bulk_g2s(smem, a.w_router + (size_t) e0 * N, bytes, &bars[1]);
                if (sh) bulk_g2s(smem + bytes, a.w_gate_sh, N * 2, &bars[1]);
            }
            cta_wait(&sy->up.v, (unsigned) it.nu, tid, false);
            mbar_wait(&bars[1], rt_ph);
            rt_ph ^= 1u;
#else
            {   // the rows into shared memory while the up slices run
                constexpr int RQ = N * 2 / 16;   // 16-byte chunks of a row
                const int ne = e1 - e0;
#pragma unroll 1
                for (int v = tid; v < (ne + (sh ? 1 : 0)) * RQ; v += THREADS) {
                    const int rr = v / RQ, o = v - rr * RQ;
                    hc_cp16(smem + (size_t) rr * (N * 2) + o * 16,
                            (rr < ne ? a.w_router + (size_t) (e0 + rr) * N : a.w_gate_sh) + o * 8);
                }
                hc_cp_commit();
            }
            hc_cp_wait();
            cta_wait(&sy->up.v, (unsigned) it.nu, tid, false);   // its barrier also publishes the rows
#endif
            stamp<DBG>(dbg, b, 4, tid);
            hc_router_rows<T>(a, reinterpret_cast<const uint16_t*>(smem), e0, e1, tid, uwarp,
                              reinterpret_cast<float*>(rt_p), L.lg64, hc_ptx_uniform_u32(s_tag), sh);
            stamp<DBG>(dbg, b, 5, tid);
            const int nq = T * (N / 32), q0 = r * nq / NRT, q1 = (r + 1) * nq / NRT;
            if (a.xq != nullptr) {   // the item's share of mixed's q8_1 blocks, while the top-10 runs
                for (int q = q0 + uwarp; q < q1; q += WARPS)
                    hc_q8_1_store(__ldcg(a.mixed + (size_t) q * 32 + (tid & 31)), static_cast<HcQ81*>(a.xq), q, tid & 31);
                if (a.pub_ctr != nullptr) cta_signal(a.pub_ctr, tid);   // its share is out
            }
            if (a.xq_sh != nullptr)   // the same blocks for the shared expert, after the count
                for (int q = q0 + uwarp; q < q1; q += WARPS)
                    hc_q8_1_store_native(__ldcg(a.mixed + (size_t) q * 32 + (tid & 31)), static_cast<HcQ81*>(a.xq_sh), q,
                                         tid & 31);
        }
        __syncthreads();
        // every item already claimed (an up item saw as many claims as items): the next claim could only return past the end
        if (tid == 0) {
            s_staged = 0;
            s_item = item >= it.up && item < it.rt && s_qpeek >= (unsigned) it.end ? it.end : (int) atomicAdd(&sy->q.v, 1u);
        }
        __syncthreads();
        item = hc_ptx_uniform_i32(s_item);
    }

    // the next read's weights into L2, then the counters back to zero once every CTA is through
    if (tid == 0) {
        const uint32_t unb = (uint32_t) nb, ub = (uint32_t) b, ub1 = ub + 1u;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (a.pf[r] == nullptr || a.pf_bytes[r] < 16) continue;
            const uint32_t n16 = (uint32_t) (a.pf_bytes[r] >> 4);
            const uint32_t q16 = n16 / unb, r16 = n16 - q16 * unb;
            const size_t lo16 = (size_t) ub * q16 + (ub * r16) / unb;
            const size_t hi16 = (size_t) ub1 * q16 + (ub1 * r16) / unb;
#if HC_BULK
            if (hi16 > lo16) prefetch_l2((const char*) a.pf[r] + lo16 * 16, (hi16 - lo16) * 16);
#else
            if (hi16 > lo16) prefetch_l2_lines((const char*) a.pf[r] + lo16 * 16, (hi16 - lo16) * 16);
#endif
        }
    }
    if (L.chain) pdl_wait();   // done only once the tiles before it are (the read's end is its last tile's)
    stamp<DBG>(dbg, b, 7, tid);
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&sy->exit.v, 1u) == (unsigned) nb - 1) {
            sy->epoch.v += 1u; sy->q.v = 0; sy->up.v = 0; sy->exit.v = 0;
            __threadfence();
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

#ifndef FZ_DEV_ONLY   // host side: another translation unit (the mid chain) takes only the device code
using KernelFn = void (*)(HcLaunch);
constexpr KernelFn kKernels[2][MAXT] = {
    {hc_fused_kernel<1, false>, hc_fused_kernel<2, false>, hc_fused_kernel<3, false>, hc_fused_kernel<4, false>,
     hc_fused_kernel<5, false>, hc_fused_kernel<6, false>, hc_fused_kernel<7, false>, hc_fused_kernel<8, false>},
    {hc_fused_kernel<1, true>, hc_fused_kernel<2, true>, hc_fused_kernel<3, true>, hc_fused_kernel<4, true>,
     hc_fused_kernel<5, true>, hc_fused_kernel<6, true>, hc_fused_kernel<7, true>, hc_fused_kernel<8, true>}};

unsigned long long* g_dbg = nullptr;
int g_slot = 0;
#endif
}  // namespace
#ifndef FZ_DEV_ONLY   // host side: another translation unit (the mid chain) takes only the device code

#ifndef HC_FUSED_READ
bool hc_fused_q8_rows_ok() { return true; }

unsigned hc_fused_pub_arrivals() {
    return basalt::models::qwen4exp::shape_index() == basalt::models::qwen4exp::kA3bShape ? 65u : 81u;
}
#endif

namespace {

// ---------------------------------------------------------------- a wide window in the int8-row form
// More tokens than a tile: the read's stages as kernels over the whole window, each token's arithmetic the fused read's
// (cn_x, the int8-row chains, cn_lo's, the up epilogue's), so a token's outputs are the same bits as in a tile.
//   wide_x     per (half-stream, tile of MAXT tokens): x by cn_x, its sums of squares, its q8_1 blocks to xq, and the
//              w_inject rows over the half-stream (cn_dot)
//   wide_down  the int8-row w_down over each half-stream on int8 tensor cores: 64 rows x 32 tokens a block
//   wide_lo    per token: rs, lo (and its q8_1 blocks), inject
//   up         native_i8row_mmvq (native_mmvq.hpp), the same chain, the logits into xn (up to 32 tokens: upmix, below)
//   wide_mix   per token and column: R', the gates and mixed (and its q8_1 blocks), R <- R'
//   upmix      up and wide_mix as one kernel (up to 32 tokens): the logits on int8 tensor cores, the same chain
struct WideArgs {
    HcQ81* xq;     // [T][D / 32]
    float* cnp;    // [T][CN_HS][CN_ROWS]
    float* cns;    // [T][CN_HS]
    HcQ81* loq;    // [T][LR / 32]
    bool x_early;  // the x kernel releases its dependent at once
};
template <int T>
__global__ void __launch_bounds__(THREADS, 2) hc_wide_x_kernel(const __grid_constant__ HcLaunch L, WideArgs W, int t0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ __align__(128) char smem[];
#if HC_BULK
    __shared__ __align__(8) uint64_t dbars[WARPS];
#endif
    __shared__ float s_ssp[MAXT * WARPS];
    const int hs = blockIdx.x, tid = threadIdx.x, uwarp = hc_ptx_uniform_i32(tid >> 5);
    t0 += blockIdx.y * T;
    HcFusedArgs a = L.a;
    a.R += (size_t) t0 * D;
    if (a.apply) {
        a.bo_prev += (size_t) t0 * N;
        if (a.c_parts != nullptr) {
            a.c_parts += (size_t) t0 * a.c_k * N;
            a.c_w += (size_t) t0 * a.c_k;
            if (a.c_shared != nullptr) a.c_shared += (size_t) t0 * N;
        }
        a.inj_prev += (size_t) t0 * HC;
    }
    const int di = CN_G * CN_HS + hs;   // the half-stream's w_inject item
#if HC_BULK
    const CUtensorMap* const tms = reinterpret_cast<const CUtensorMap*>(L.tm);
    if (tid == 0)
        for (int p = 0; p < WARPS; ++p) mbar_init(&dbars[p], 1);
    __syncthreads();
    const bool inj = cn_issue(a, di, tid, smem, dbars, tms);   // (constant weights, ahead of the wait)
#else
    const bool inj = cn_rows(a, di).q != nullptr;
    if (inj) cn_issue_cp(a, di, tid, uwarp, smem);
#endif
    pdl_wait();
    if (W.x_early) pdl_launch_dependents();
    CnXq xq;
    xq.qg = W.xq + (size_t) t0 * (D / 32) + hs * CN_XB;
    xq.qstride = D / 32;
    cn_x<T, 2>(a, hs, tid, uwarp, smem, s_ssp, W.cns + (size_t) t0 * CN_HS, true, xq);
#if HC_BULK
    if (inj) cn_dot<T>(cn_rows(a, di), tid, uwarp, smem, dbars, 0, W.cnp + (size_t) t0 * CN_HS * CN_ROWS);
#else
    if (inj) cn_dot<T>(cn_rows(a, di), tid, uwarp, smem, nullptr, 0, W.cnp + (size_t) t0 * CN_HS * CN_ROWS);
#endif
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}
// rows [16 MT bx, +16 MT) of w_down over half-stream z for tokens [32 by, +32): the four warps are the four chains (warp w
// takes blocks kb = w, w + 4, ..: chain kb % 4, each in order), every block's exact integer dots by one mma.m16n8k32 a
// tile, chain w adding d_x times each; the warps' chains then meet in shared memory, (chain 0 + 1) + (chain 2 + 3), times
// the row's scale: the bits of one warp running all four chains. MT row tiles of 16 share a warp's token fragments.
template <int MT>
__global__ void __launch_bounds__(128) hc_wide_down_kernel(const int8_t* __restrict__ w8, WideArgs W, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __shared__ float ex[4][MT][4][4][32];   // [chain][row tile][n tile][jj][lane]
    pdl_wait();
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t4 = lane & 3;
    const int hs = blockIdx.z, r0 = blockIdx.x * 16 * MT, n0 = blockIdx.y * 32;
    const int8_t* wa = w8 + (size_t) (r0 + g) * D + hs * CN_W + 4 * t4;
    float ch[MT][4][4] = {};
#pragma unroll
    for (int i = 0; i < CN_XB / 4; ++i) {
        const int kb = 4 * i + warp;
        uint32_t a[MT][4];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int8_t* p0 = wa + (size_t) (16 * m) * D + 32 * kb;
            a[m][0] = __ldg(reinterpret_cast<const uint32_t*>(p0));
            a[m][1] = __ldg(reinterpret_cast<const uint32_t*>(p0 + (size_t) 8 * D));
            a[m][2] = __ldg(reinterpret_cast<const uint32_t*>(p0 + 16));
            a[m][3] = __ldg(reinterpret_cast<const uint32_t*>(p0 + (size_t) 8 * D + 16));
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n = n0 + 8 * nt + g;
            const HcQ81* xb = W.xq + (size_t) (n < T ? n : 0) * (D / 32) + hs * CN_XB + kb;
            const uint32_t b0 = n < T ? *reinterpret_cast<const uint32_t*>(xb->qs + 4 * t4) : 0u;
            const uint32_t b1 = n < T ? *reinterpret_cast<const uint32_t*>(xb->qs + 16 + 4 * t4) : 0u;
            float dx[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int k = n0 + 8 * nt + 2 * t4 + q;
                dx[q] = k < T ? __low2float(W.xq[(size_t) k * (D / 32) + hs * CN_XB + kb].ds) : 0.0f;
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                int d[4];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                    : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]), "r"(b0), "r"(b1), "r"(0));
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) ch[m][nt][jj] = fmaf(dx[jj & 1], float(d[jj]), ch[m][nt][jj]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) ex[warp][m][nt][jj][lane] = ch[m][nt][jj];
    __syncthreads();
    // warp w finishes n tile w
    const float* srow = reinterpret_cast<const float*>(w8 + (size_t) LR * D);
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float dw[2] = {__ldg(srow + r0 + 16 * m + g), __ldg(srow + r0 + 16 * m + g + 8)};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int k = n0 + 8 * warp + 2 * t4 + (jj & 1), row = r0 + 16 * m + g + 8 * (jj >> 1);
            const float v = __fmul_rn(__fadd_rn(__fadd_rn(ex[0][m][warp][jj][lane], ex[1][m][warp][jj][lane]),
                                                __fadd_rn(ex[2][m][warp][jj][lane], ex[3][m][warp][jj][lane])),
                                      dw[jj >> 1]);
            if (k < T) W.cnp[((size_t) k * CN_HS + hs) * CN_ROWS + row] = v;
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}
// token blockIdx.x: cn_lo's rs, lo and inject from the window's sums, and lo's q8_1 blocks (one row a thread: LR = THREADS)
__global__ void __launch_bounds__(THREADS) hc_wide_lo_kernel(const __grid_constant__ HcLaunch L, WideArgs W) {
    __shared__ float rs_s[HC];
    pdl_wait();
    pdl_launch_dependents();
    const HcFusedArgs& a = L.a;
    const int k = blockIdx.x, tid = threadIdx.x;
    const float* cnp = W.cnp + (size_t) k * CN_HS * CN_ROWS;
    if (tid < HC) {
        const float s = W.cns[k * CN_HS + 2 * tid] + W.cns[k * CN_HS + 2 * tid + 1];
        rs_s[tid] = rsqrtf(hc_divN_rn_noabi(s) + a.eps);
    }
    __syncthreads();
    const int row = tid;
    float v = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) v = fmaf(rs_s[c], cnp[(2 * c) * CN_ROWS + row] + cnp[(2 * c + 1) * CN_ROWS + row], v);
    const float x = v / (float) HC;
    const float l = hc_div_rn_noabi(x, 1.0f + __expf(-x));
    a.lo[(size_t) k * LR + row] = l;
    hc_q8_1_store_i8(l, W.loq, k * (LR / 32) + (tid >> 5), tid & 31);
    if (tid < HC) {
        a.rs[k * HC + tid] = rs_s[tid];
        if (a.inject_out != nullptr && a.q_inject != nullptr) {
            float u = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c)
                u = fmaf(rs_s[c], cnp[(2 * c) * CN_ROWS + LR + tid] + cnp[(2 * c + 1) * CN_ROWS + LR + tid], u);
            a.inject_out[k * HC + tid] = u;
        }
    }
}
// token blockIdx.x, columns [256 blockIdx.y, +256): the up epilogue's arithmetic on the logits in xn
__global__ void __launch_bounds__(THREADS) hc_wide_mix_kernel(const __grid_constant__ HcLaunch L) {
    pdl_wait();
    pdl_launch_dependents();
    const HcFusedArgs& a = L.a;
    const int k = blockIdx.x, d = blockIdx.y * THREADS + threadIdx.x;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int i = c * N + d;
        float rv = a.R[(size_t) k * D + i];
        if (a.apply) rv = fmaf(bo_at(a, k, d), 2.0f * sigmoidf_(a.inj_prev[k * HC + c] / (float) HC), rv);
        const float px = rv * a.w_norm[i];
        const float x = px * a.rs[k * HC + c];
        s = __fadd_rn(s, __fmul_rn(x, sigmoidf_(a.xn[(size_t) k * D + i])));   // the epilogue's stored gate, then its sum
        if (a.apply) a.R_out[(size_t) k * D + i] = rv;
    }
    a.mixed[(size_t) k * N + d] = s / (float) HC;
    if (a.xq != nullptr) hc_q8_1_store_native(s / (float) HC, static_cast<HcQ81*>(a.xq), k * (N / 32) + d / 32, threadIdx.x & 31);
}
// The up product and the mix in one kernel (the logits never reach memory): the same arithmetic as native_mmvq's int8-row
// chain (four chains of one block's integer dots times d_x, (c0 + c1) + (c2 + c3), times the row's scale) followed by
// the mix's. Tokens [8 NT by, +8 NT) and columns [32 bx, +32): warp w the columns 4 w .. 4 w + 3, its MMA tile's row
// 4 j + c the up row c N + d for column j (the weights' fragments held for the NT token tiles), so the four rows a
// column's mix sums over sit in the four lanes g % 4 of one lane group and the values meet by shuffles; a column group's
// q8_1 block is then formed a token a warp.
constexpr int UPMIX_NT = 1;   // token tiles of 8 a block
__global__ void __launch_bounds__(256) hc_wide_upmix_kernel(const __grid_constant__ HcLaunch L, WideArgs W, const int8_t* __restrict__ w8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __shared__ float mx[8 * UPMIX_NT][32];
    const HcFusedArgs& a = L.a;
    const int T = a.T;
    const int lane = threadIdx.x & 31, warp = hc_ptx_uniform_i32(threadIdx.x >> 5), g = lane >> 2, t4 = lane & 3;
    const int n0 = blockIdx.y * 8 * UPMIX_NT, d0 = blockIdx.x * 32;
    const int rowA = (g & 3) * N + d0 + 4 * warp + (g >> 2), rowB = ((g + 8) & 3) * N + d0 + 4 * warp + ((g + 8) >> 2);
    const int8_t* wa = w8 + (size_t) rowA * LR + 4 * t4;
    const int8_t* wb = w8 + (size_t) rowB * LR + 4 * t4;
    const float* srow = reinterpret_cast<const float*>(w8 + (size_t) D * LR);
    uint32_t aw[LR / 32][4];
#pragma unroll
    for (int kb = 0; kb < LR / 32; ++kb) {   // constant weights, ahead of the wait
        aw[kb][0] = __ldg(reinterpret_cast<const uint32_t*>(wa + 32 * kb));
        aw[kb][1] = __ldg(reinterpret_cast<const uint32_t*>(wb + 32 * kb));
        aw[kb][2] = __ldg(reinterpret_cast<const uint32_t*>(wa + 32 * kb + 16));
        aw[kb][3] = __ldg(reinterpret_cast<const uint32_t*>(wb + 32 * kb + 16));
    }
    const float scA = __ldg(srow + rowA), scB = __ldg(srow + rowB);
    pdl_wait();
    pdl_launch_dependents();
    float ch[UPMIX_NT][4][4] = {};
#pragma unroll
    for (int kb = 0; kb < LR / 32; ++kb) {
#pragma unroll
        for (int nt = 0; nt < UPMIX_NT; ++nt) {
            const int n = n0 + 8 * nt + g;
            const HcQ81* xb = W.loq + (size_t) (n < T ? n : 0) * (LR / 32) + kb;
            const uint32_t b0 = n < T ? *reinterpret_cast<const uint32_t*>(xb->qs + 4 * t4) : 0u;
            const uint32_t b1 = n < T ? *reinterpret_cast<const uint32_t*>(xb->qs + 16 + 4 * t4) : 0u;
            float dx[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int k = n0 + 8 * nt + 2 * t4 + q;
                dx[q] = k < T ? __low2float(W.loq[(size_t) k * (LR / 32) + kb].ds) : 0.0f;
            }
            int d[4];
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                : "r"(aw[kb][0]), "r"(aw[kb][1]), "r"(aw[kb][2]), "r"(aw[kb][3]), "r"(b0), "r"(b1), "r"(0));
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) ch[nt][kb & 3][jj] = fmaf(dx[jj & 1], float(d[jj]), ch[nt][kb & 3][jj]);
        }
    }
    const int c = g & 3, q = g >> 2;
#pragma unroll
    for (int nt = 0; nt < UPMIX_NT; ++nt) {
        float v[4];   // the logits of rows (g, g + 8) of tokens (2 t4, 2 t4 + 1) of the tile
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
            v[jj] = __fmul_rn(__fadd_rn(__fadd_rn(ch[nt][0][jj], ch[nt][1][jj]), __fadd_rn(ch[nt][2][jj], ch[nt][3][jj])), jj < 2 ? scA : scB);
        // lane (g = 4 q + c, t4) takes the item c: the four logits of its column and token, from the lanes (4 q + c', t4)
        float lg[4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) {
                const float x = ptx_shfl_sync(0xffffffffu, v[r], (4 * q + cc) * 4 + t4);
                if (c == r) lg[cc] = x;
            }
        const int tl = 8 * nt + 2 * t4 + (c & 1), k = n0 + tl, dl = 4 * warp + 2 * (c >> 1) + q, d = d0 + dl;
        float m = 0.0f;
        if (k < T) {
            float sum = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const int i = cc * N + d;
                float rv = a.R[(size_t) k * D + i];
                if (a.apply) rv = fmaf(bo_at(a, k, d), 2.0f * sigmoidf_(a.inj_prev[k * HC + cc] / (float) HC), rv);
                const float px = rv * a.w_norm[i];
                const float x = px * a.rs[k * HC + cc];
                sum = __fadd_rn(sum, __fmul_rn(x, sigmoidf_(lg[cc])));
                if (a.apply) a.R_out[(size_t) k * D + i] = rv;
            }
            m = sum / (float) HC;
            a.mixed[(size_t) k * N + d] = m;
        }
        mx[tl][dl] = m;
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < UPMIX_NT; ++nt) {
        const int kt = n0 + 8 * nt + warp;
        if (a.xq != nullptr && kt < T)
            hc_q8_1_store_native(mx[8 * nt + warp][lane], static_cast<HcQ81*>(a.xq), kt * (N / 32) + d0 / 32, lane);
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}
using WideXFn = void (*)(HcLaunch, WideArgs, int);
constexpr WideXFn kWideX[MAXT] = {hc_wide_x_kernel<1>, hc_wide_x_kernel<2>, hc_wide_x_kernel<3>, hc_wide_x_kernel<4>,
                                   hc_wide_x_kernel<5>, hc_wide_x_kernel<6>, hc_wide_x_kernel<7>, hc_wide_x_kernel<8>};

constexpr int kWideSyncSlots = 8;
struct WideSync {
    HcCtr q, x_done[CN_HS], dn_done, lo_done, exit;
};
__device__ WideSync g_wide_sync[kWideSyncSlots];
int g_wide_sync_slot = 0;

struct WideItems {
    int btx, ntx, nx, nd, nlo, nu, dn, lo, up, end;
    __device__ __host__ __forceinline__ explicit WideItems(int T) {
        btx = T <= 10 ? 1 : T <= 20 ? 2 : T <= 30 ? 3 : 4;
        ntx = (T + btx - 1) / btx;
        nx = CN_HS * ntx;
        nd = CN_G * CN_HS;
        nlo = T;
        nu = N / 32;
        dn = nx;
        lo = dn + nd;
        up = lo + nlo;
        end = up + nu;
    }
};

static_assert(128 + UPSC_B + HC * UPCM_SL * 4 + MAXT * (LR / 32) * (int) sizeof(HcQ81) +
                  (UPCM_SL * UPGB8 > UPCM ? UPCM_SL * UPGB8 : UPCM) + (MAXT * LOS + 3 * MAXT * HC * UPCM_SL) * 4 <= SMEM,
              "wide up phase shared memory fits");

// Phase 1 (wide x): one (hs, token_tile) item reads R once, applies bo_prev/combine if requested, writes R_out,
// saves R' * w_norm into a.xn (L2-resident for down/up), computes cns, optional i8 W.xq, and optional w_inject dots.
template <bool COPY_INJ>
__device__ __forceinline__ void wide_phase_x(const HcFusedArgs& a, const WideArgs& W, int x_item, int btx, int ntx,
                                             int tid, int uwarp, char* smem, float* s_ssp, bool inj_ready) {
    const int T = a.T;
    const int hs = x_item / ntx, tx = x_item - hs * ntx, t0 = tx * btx;
    const int m = T - t0 < btx ? T - t0 : btx;
    const int c = hs >> 1, lane = tid & 31, warp = uwarp;
    constexpr int NV = (CN_W / 4 + THREADS - 1) / THREADS;
    const int inj_idx = CN_G * CN_HS + hs;
    const CnRows w_inj = cn_rows(a, inj_idx);
    const bool has_inj = a.w_inject != nullptr && w_inj.q != nullptr;
    if (COPY_INJ && has_inj && !inj_ready) cn_issue_cp(a, inj_idx, tid, uwarp, smem);
    float4 g[NV];
#pragma unroll
    for (int j = 0; j < NV; ++j) {
        const int e = 4 * (tid + THREADS * j);
        g[j] = e < CN_W ? *reinterpret_cast<const float4*>(a.w_norm + hs * CN_W + e) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4* const X = reinterpret_cast<float4*>(smem + CN_XOFF);
#pragma unroll 1
    for (int kt = 0; kt < m; ++kt) {
        const int k = t0 + kt;
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[k * HC + c] / (float) HC) : 0.0f;
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            const int e4 = tid + THREADS * j, e = 4 * e4;
            const bool in = e < CN_W;
            float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (in) {
                float4 v = *reinterpret_cast<const float4*>(a.R + (size_t) k * D + hs * CN_W + e);
                if (a.apply) {
                    const float4 bb = bo_at4(a, k, (hs & 1) * CN_W + e);
                    v.x = fmaf(bb.x, gw, v.x);
                    v.y = fmaf(bb.y, gw, v.y);
                    v.z = fmaf(bb.z, gw, v.z);
                    v.w = fmaf(bb.w, gw, v.w);
                    *reinterpret_cast<float4*>(a.R_out + (size_t) k * D + hs * CN_W + e) = v;
                }
                sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                xv = make_float4(v.x * g[j].x, v.y * g[j].y, v.z * g[j].z, v.w * g[j].w);
                *reinterpret_cast<float4*>(a.xn + (size_t) k * D + hs * CN_W + e) = xv;
                if (has_inj) X[kt * (CN_W / 4) + (e4 & 1) * (CN_W / 8) + (e4 >> 1)] = xv;
            }
            if (a.i8_down != nullptr && THREADS * j < CN_W / 4) {
                float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
                amax = fmaxf(amax, ptx_shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, ptx_shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, ptx_shfl_xor_sync(0xffffffffu, amax, 4));
                const float d = q8_1_finite(hc_div127_rn_noabi(amax)), inv = hc_q8_inv(d);
                const uint32_t q = (uint32_t) (uint8_t) hc_q8_code(xv.x, inv) |
                                   (uint32_t) (uint8_t) hc_q8_code(xv.y, inv) << 8 |
                                   (uint32_t) (uint8_t) hc_q8_code(xv.z, inv) << 16 |
                                   (uint32_t) (uint8_t) hc_q8_code(xv.w, inv) << 24;
                const int blk = e4 >> 3, sub = e4 & 7;
                if (in) {
                    HcQ81& o = W.xq[(size_t) k * (D / 32) + hs * CN_XB + blk];
                    *reinterpret_cast<uint32_t*>(o.qs + 4 * sub) = q;
                    if (sub == 0) o.ds = q8_1_ds(d, 0.0f);
                }
            }
        }
        const float ws = warp_sum(sq);
        if (lane == 0) s_ssp[kt * WARPS + warp] = ws;
    }
    __syncthreads();
    if (tid < m) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += s_ssp[tid * WARPS + w];
        W.cns[(size_t) (t0 + tid) * CN_HS + hs] = s;
    }
    if (has_inj) {
        hc_cp_wait();
        hc_ptx_syncwarp();
        if (4 * warp < w_inj.nrows) {
            const int soff = CN_WB + warp * CN_SWT;
            for (int kt0 = 0; kt0 < m; kt0 += 2) {
                const int sub_m = m - kt0 < 2 ? m - kt0 : 2;
                float acc[4 * 2] = {};
                for (int q = 0; q < CN_W / 256; ++q) {
                    const int j = lane + 32 * q;
                    float4 x0_0 = X[kt0 * (CN_W / 4) + j], x1_0 = X[kt0 * (CN_W / 4) + CN_W / 8 + j];
                    float4 x0_1 = sub_m > 1 ? X[(kt0 + 1) * (CN_W / 4) + j] : make_float4(0.f, 0.f, 0.f, 0.f);
                    float4 x1_1 = sub_m > 1 ? X[(kt0 + 1) * (CN_W / 4) + CN_W / 8 + j] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int row = 4 * warp + r;
                        const uint2 wq = *reinterpret_cast<const uint2*>(smem + row * CN_W + j * 8);
                        const float4 w0 = i8x4_f(wq.x), w1 = i8x4_f(wq.y);
                        const float sc = h2f(reinterpret_cast<const uint16_t*>(smem + soff + r * CN_SB)[j >> 2]);
                        acc[r * 2 + 0] = fmaf(sc, dot8ff(w0, w1, x0_0, x1_0), acc[r * 2 + 0]);
                        acc[r * 2 + 1] = fmaf(sc, dot8ff(w0, w1, x0_1, x1_1), acc[r * 2 + 1]);
                    }
                }
                const float s = warp_sum8(acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], lane);
                const int mm = lane >> 1;
                if ((lane & 1) == 0 && mm < 8) {
                    const int r = mm >> 1, kt = kt0 + (mm & 1);
                    if (kt - kt0 < sub_m) W.cnp[((size_t) (t0 + kt) * CN_HS + hs) * CN_ROWS + LR + r] = s;
                }
            }
        }
    }
}

// Phase 2 (wide down): loads w_down slice [32][CN_W] once into SMEM and processes all T tokens in 4-token chunks.
__device__ __forceinline__ void wide_phase_down(const HcFusedArgs& a, const WideArgs& W, WideSync* sy, int d, int ntx,
                                                int tid, int uwarp, char* smem, float* s_dw, bool staged) {
    const int T = a.T;
    const int lane = tid & 31, warp = uwarp;
    if (!staged) cn_issue_cp(a, d, tid, uwarp, smem, s_dw);
    const CnRows w = cn_rows(a, d);
    cta_wait(&sy->x_done[w.hs].v, (unsigned) ntx, tid);
    hc_cp_wait();
    __syncthreads();
    if (a.i8_down != nullptr) {
#if !HC_BULK && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        static_assert(WARPS == 8 && CN_RG == 32 && CN_WB + 4 * 2 * 4 * 4 * 32 * 4 <= CN_DWOFF, "wide IMMA down fits");
        const int m_tile = warp >> 2, chain = warp & 3, g = lane >> 2, t4 = lane & 3;
        const int rA = 16 * m_tile + g, rB = rA + 8;
        const int n_tiles = (T + 7) >> 3;
        float ch[4][4] = {};
#pragma unroll
        for (int i = 0; i < CN_XB / 4; ++i) {
            const int kb = 4 * i + chain;
            const int o0 = (2 * kb) ^ g, o1 = (2 * kb + 1) ^ g;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(smem + rA * CN_W + o0 * 16 + 4 * t4);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(smem + rB * CN_W + o0 * 16 + 4 * t4);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(smem + rA * CN_W + o1 * 16 + 4 * t4);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(smem + rB * CN_W + o1 * 16 + 4 * t4);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (nt >= n_tiles) break;
                const int n = 8 * nt + g;
                const HcQ81* const xb = W.xq + (size_t) (n < T ? n : 0) * (D / 32) + w.hs * CN_XB + kb;
                const uint32_t b0 = n < T ? __ldg(reinterpret_cast<const uint32_t*>(xb->qs + 4 * t4)) : 0u;
                const uint32_t b1 = n < T ? __ldg(reinterpret_cast<const uint32_t*>(xb->qs + 16 + 4 * t4)) : 0u;
                const int k0 = 8 * nt + 2 * t4, k1 = k0 + 1;
                const float dx0 = k0 < T ? __low2float(W.xq[(size_t) k0 * (D / 32) + w.hs * CN_XB + kb].ds) : 0.0f;
                const float dx1 = k1 < T ? __low2float(W.xq[(size_t) k1 * (D / 32) + w.hs * CN_XB + kb].ds) : 0.0f;
                int dd[4];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                    : "=r"(dd[0]), "=r"(dd[1]), "=r"(dd[2]), "=r"(dd[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
                ch[nt][0] = fmaf(dx0, float(dd[0]), ch[nt][0]);
                ch[nt][1] = fmaf(dx1, float(dd[1]), ch[nt][1]);
                ch[nt][2] = fmaf(dx0, float(dd[2]), ch[nt][2]);
                ch[nt][3] = fmaf(dx1, float(dd[3]), ch[nt][3]);
            }
        }
        auto* const ex = reinterpret_cast<float (*)[2][4][4][32]>(smem + CN_WB);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) ex[chain][m_tile][nt][jj][lane] = ch[nt][jj];
        __syncthreads();
        if (chain < n_tiles) {
            const float dw0 = s_dw[rA], dw1 = s_dw[rB];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const int k = 8 * chain + 2 * t4 + (jj & 1), row_l = 16 * m_tile + g + 8 * (jj >> 1);
                if (k < T && row_l < w.nrows) {
                    const float tot = __fadd_rn(__fadd_rn(ex[0][m_tile][chain][jj][lane], ex[1][m_tile][chain][jj][lane]),
                                                __fadd_rn(ex[2][m_tile][chain][jj][lane], ex[3][m_tile][chain][jj][lane]));
                    W.cnp[((size_t) k * CN_HS + w.hs) * CN_ROWS + w.row0 + row_l] = __fmul_rn(tot, (jj >> 1) ? dw1 : dw0);
                }
            }
        }
#else
        const int c = lane & 3, r = (lane >> 2) & 3, h = lane >> 4;
        const int row = w.row0 + 4 * warp + r;
        const float dw = s_dw[row - w.row0];
        int8_t* const qs = reinterpret_cast<int8_t*>(smem + CN_XQOFF);
        float* const xd = reinterpret_cast<float*>(smem + CN_XDOFF);
        const char* const wr = smem + (4 * warp + r) * CN_W;
#pragma unroll 1
        for (int t0 = 0; t0 < T; t0 += 4) {
            const int m = T - t0 < 4 ? T - t0 : 4;
            for (int idx8 = tid; idx8 < m * CN_XB * 8; idx8 += THREADS) {
                const int idx = idx8 >> 3, sub = idx8 & 7;
                const int kt = idx / CN_XB, kb = idx - kt * CN_XB;
                const HcQ81& src = W.xq[(size_t) (t0 + kt) * (D / 32) + w.hs * CN_XB + kb];
                reinterpret_cast<uint32_t*>(qs + kt * CN_W + 32 * kb)[sub] =
                    reinterpret_cast<const uint32_t*>(src.qs)[sub];
                if (sub == 0) xd[kt * CN_XB + kb] = __low2float(src.ds);
            }
            __syncthreads();
            if (4 * warp < w.nrows) {
                float acc[2] = {0.0f, 0.0f};
#pragma unroll 2
                for (int b = 0; b < CN_XB / 4; ++b) {
                    const int kb = 4 * b + c;
                    const int4 w0 = *reinterpret_cast<const int4*>(wr + 32 * kb);
                    const int4 w1 = *reinterpret_cast<const int4*>(wr + 32 * kb + 16);
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int kt = 2 * i + h;
                        if (kt >= m) continue;
                        const int4 x0 = *reinterpret_cast<const int4*>(qs + kt * CN_W + 32 * kb);
                        const int4 x1 = *reinterpret_cast<const int4*>(qs + kt * CN_W + 32 * kb + 16);
                        int v = __dp4a(w0.x, x0.x, 0);
                        v = __dp4a(w0.y, x0.y, v); v = __dp4a(w0.z, x0.z, v); v = __dp4a(w0.w, x0.w, v);
                        v = __dp4a(w1.x, x1.x, v); v = __dp4a(w1.y, x1.y, v); v = __dp4a(w1.z, x1.z, v); v = __dp4a(w1.w, x1.w, v);
                        acc[i] = fmaf(xd[kt * CN_XB + kb], float(v), acc[i]);
                    }
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float s01 = __fadd_rn(acc[i], ptx_shfl_xor_sync(0xffffffffu, acc[i], 1));
                    const float tot = __fadd_rn(s01, ptx_shfl_xor_sync(0xffffffffu, s01, 2));
                    const int kt = 2 * i + h;
                    if (c == 0 && kt < m) W.cnp[((size_t) (t0 + kt) * CN_HS + w.hs) * CN_ROWS + row] = __fmul_rn(tot, dw);
                }
            }
            __syncthreads();
        }
#endif
    } else {
        float4* const X = reinterpret_cast<float4*>(smem + CN_XOFF);
        const int soff = CN_WB + warp * CN_SWT;
#pragma unroll 1
        for (int t0 = 0; t0 < T; t0 += 2) {
            const int m = T - t0 < 2 ? T - t0 : 2;
            for (int idx = tid; idx < m * (CN_W / 4); idx += THREADS) {
                const int kt = idx / (CN_W / 4), e4 = idx - kt * (CN_W / 4);
                X[kt * (CN_W / 4) + (e4 & 1) * (CN_W / 8) + (e4 >> 1)] =
                    *reinterpret_cast<const float4*>(a.xn + (size_t) (t0 + kt) * D + w.hs * CN_W + 4 * e4);
            }
            __syncthreads();
            if (4 * warp < w.nrows) {
                float acc[4 * 2] = {};
                for (int q = 0; q < CN_W / 256; ++q) {
                    const int j = lane + 32 * q;
                    const float4 x0_0 = X[j], x1_0 = X[CN_W / 8 + j];
                    const float4 x0_1 = m > 1 ? X[(CN_W / 4) + j] : make_float4(0.f, 0.f, 0.f, 0.f);
                    const float4 x1_1 = m > 1 ? X[(CN_W / 4) + CN_W / 8 + j] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int row = 4 * warp + r;
                        const uint2 wq = *reinterpret_cast<const uint2*>(smem + row * CN_W + j * 8);
                        const float4 w0 = i8x4_f(wq.x), w1 = i8x4_f(wq.y);
                        const float sc = h2f(reinterpret_cast<const uint16_t*>(smem + soff + r * CN_SB)[j >> 2]);
                        acc[r * 2 + 0] = fmaf(sc, dot8ff(w0, w1, x0_0, x1_0), acc[r * 2 + 0]);
                        acc[r * 2 + 1] = fmaf(sc, dot8ff(w0, w1, x0_1, x1_1), acc[r * 2 + 1]);
                    }
                }
                const float s = warp_sum8(acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], lane);
                const int mm = lane >> 1;
                if ((lane & 1) == 0 && mm < 8) {
                    const int r = mm >> 1, kt = mm & 1;
                    if (kt < m) W.cnp[((size_t) (t0 + kt) * CN_HS + w.hs) * CN_ROWS + w.row0 + 4 * warp + r] = s;
                }
            }
            __syncthreads();
        }
    }
}

// Phase 3 (wide lo): per token k, forms rs, lo, optional inject_out, and optional i8_up loq.
__device__ __forceinline__ void wide_phase_lo(const HcFusedArgs& a, const WideArgs& W, WideSync* sy, int k, int nd,
                                              int ntx, int tid, int uwarp) {
    __shared__ float rs_s[HC];
    if (tid == 0) {
        while (ld_acquire(&sy->dn_done.v) < (unsigned) nd) {}
        for (int h = 0; h < CN_HS; ++h) while (ld_acquire(&sy->x_done[h].v) < (unsigned) ntx) {}
        __threadfence();
    }
    __syncthreads();
    const float* const cnp = W.cnp + (size_t) k * CN_HS * CN_ROWS;
    if (tid < HC) {
        const float s = W.cns[(size_t) k * CN_HS + 2 * tid] + W.cns[(size_t) k * CN_HS + 2 * tid + 1];
        const float rsv = rsqrtf(hc_divN_rn_noabi(s) + a.eps);
        rs_s[tid] = rsv;
        a.rs[(size_t) k * HC + tid] = rsv;
    }
    __syncthreads();
    if (tid < HC && a.inject_out != nullptr && a.q_inject != nullptr) {
        float u = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c)
            u = fmaf(rs_s[c], cnp[(2 * c) * CN_ROWS + LR + tid] + cnp[(2 * c + 1) * CN_ROWS + LR + tid], u);
        a.inject_out[(size_t) k * HC + tid] = u;
    }
    const int lane = tid & 31, warp = uwarp;
    for (int wb = warp; wb < LR / 32; wb += WARPS) {
        const int row = wb * 32 + lane;
        float v = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) v = fmaf(rs_s[c], cnp[(2 * c) * CN_ROWS + row] + cnp[(2 * c + 1) * CN_ROWS + row], v);
        const float x = v / (float) HC;
        const float l = hc_div_rn_noabi(x, 1.0f + __expf(-x));
        a.lo[(size_t) k * LR + row] = l;
        if (a.i8_up != nullptr) hc_q8_1_store_i8(l, W.loq, k * (LR / 32) + wb, lane);
    }
}

// Phase 4 (wide up + mix + inline xq): loads w_up slice (32 cols) once into SMEM and processes T tokens in 8-token chunks.
__device__ __forceinline__ void wide_phase_up(const HcFusedArgs& a, const WideArgs& W, WideSync* sy, int u_idx, int nlo,
                                              int tid, int uwarp, char* smem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int T = a.T;
    const int c0 = u_idx * 32;
    const UpSlice sl{c0, 32};
    const UpSmem u = up_smem(smem, 32, MAXT);
    float* const s_udw = reinterpret_cast<float*>(reinterpret_cast<char*>(u.sc) + UPSC_B);
    HcQ81* const loq_sm = reinterpret_cast<HcQ81*>(s_udw + HC * UPCM_SL);
    __shared__ float s_rsv8[MAXT * HC];
    hc_up_copy(a, sl, tid, smem, u.sc);
    if (a.i8_up != nullptr && tid < HC * UPCM_SL) {
        const int c = tid >> 5, dd = tid & 31;
        s_udw[tid] = __ldg(reinterpret_cast<const float*>(a.i8_up + (size_t) D * LR) + c * N + c0 + dd);
    }
    hc_cp_wait();
    __syncthreads();
    cta_wait(&sy->lo_done.v, (unsigned) nlo, tid);
    const int lane = tid & 31, warp = uwarp, g = lane >> 2, t4 = lane & 3;
    constexpr int ks = 2 * UPCM_CH;
    const unsigned addr = smem_u32(smem + (lane >> 4) * UPCM_CH + (16 * warp + (lane & 15)) * 16);
#pragma unroll 1
    for (int t0 = 0; t0 < T; t0 += MAXT) {
        const int m = T - t0 < MAXT ? T - t0 : MAXT;
        if (a.i8_up == nullptr) {
            for (int i = tid; i < m * LR; i += THREADS) {
                const int k = i / LR, r = i - k * LR;
                u.lo[k * LOS + r] = a.lo[(size_t) (t0 + k) * LR + r];
            }
        }
        if (tid < m * HC) s_rsv8[tid] = a.rs[(size_t) (t0 + tid / HC) * HC + tid % HC];
        for (int idx = tid; idx < m * HC * 32; idx += THREADS) {
            const int k = idx / (HC * 32), rem = idx - k * (HC * 32), c = rem >> 5, dd = rem & 31;
            u.px[idx] = a.xn[(size_t) (t0 + k) * D + c * N + c0 + dd];
        }
        if (a.i8_up != nullptr) {
            const int nw = m * (LR / 32) * (int) (sizeof(HcQ81) / 4);
            uint32_t* const dst32 = reinterpret_cast<uint32_t*>(loq_sm);
            const uint32_t* const src32 = reinterpret_cast<const uint32_t*>(W.loq + (size_t) t0 * (LR / 32));
            for (int i = tid; i < nw; i += THREADS) dst32[i] = src32[i];
        }
        __syncthreads();
        float rsr[2][HC];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int c = 0; c < HC; ++c) rsr[j][c] = 2 * t4 + j < m ? s_rsv8[(2 * t4 + j) * HC + c] : 0.0f;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        if (a.i8_up != nullptr) {
            const int s_slot0 = 16 * warp + g, s_slot1 = s_slot0 + 8;
            const float dw[2] = {s_udw[s_slot0], s_udw[s_slot1]};
            float ch[4][4] = {};
#pragma unroll
            for (int s = 0; s < LR / 32; ++s) {
                uint32_t q[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(addr + s * ks) : "memory");
                const HcQ81& xb = loq_sm[(g < m ? g : 0) * (LR / 32) + s];
                const uint32_t b0 = g < m ? *reinterpret_cast<const uint32_t*>(xb.qs + 4 * t4) : 0u;
                const uint32_t b1 = g < m ? *reinterpret_cast<const uint32_t*>(xb.qs + 16 + 4 * t4) : 0u;
                int d[4];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                    : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(b0), "r"(b1), "r"(0));
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int k = 2 * t4 + (jj & 1);
                    const float dx = k < m ? __low2float(loq_sm[k * (LR / 32) + s].ds) : 0.0f;
                    ch[s & 3][jj] = fmaf(dx, float(d[jj]), ch[s & 3][jj]);
                }
            }
#pragma unroll
            for (int jj = 0; jj < 4; ++jj)
                acc[jj] = __fmul_rn(__fadd_rn(__fadd_rn(ch[0][jj], ch[1][jj]), __fadd_rn(ch[2][jj], ch[3][jj])), dw[jj >> 1]);
        } else {
            const float* const lb = u.lo + (g < MAXT ? g : 0) * LOS + 4 * t4;
            const uint16_t* const sc0 = u.sc + (16 * warp + g) * SU8;
            const uint16_t* const sc1 = u.sc + (16 * warp + g + 8) * SU8;
#pragma unroll 4
            for (int s = 0; s < NG8; ++s) {
                uint32_t q[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(addr + s * ks) : "memory");
                float gh[4] = {0.f, 0.f, 0.f, 0.f}, gl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t af[4] = {i8x2_h2<false>(q[2 * h]), i8x2_h2<false>(q[2 * h + 1]), i8x2_h2<true>(q[2 * h]),
                                            i8x2_h2<true>(q[2 * h + 1])};
                    float4 x = *reinterpret_cast<const float4*>(lb + 32 * s + 16 * h);
                    if (g >= m) x = make_float4(0.f, 0.f, 0.f, 0.f);
                    uint32_t h0, l0, h1, l1;
                    split_f16(x.x, x.y, h0, l0);
                    split_f16(x.z, x.w, h1, l1);
                    mma_f16(gh, af, h0, h1);
                    mma_f16(gl, af, l0, l1);
                }
                const float s0 = h2f(sc0[s]), s1 = h2f(sc1[s]);
                acc[0] = fmaf(s0, gh[0] + gl[0], acc[0]);
                acc[1] = fmaf(s0, gh[1] + gl[1], acc[1]);
                acc[2] = fmaf(s1, gh[2] + gl[2], acc[2]);
                acc[3] = fmaf(s1, gh[3] + gl[3], acc[3]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = 2 * t4 + (j & 1);
            const int slot = 16 * warp + g + 8 * (j >> 1), c = slot >> 5, dd = slot & 31;
            if (k >= m) continue;
            const int idx = (k * HC + c) * 32 + dd;
            float rsc = rsr[j & 1][0];
#pragma unroll
            for (int cc = 1; cc < HC; ++cc) rsc = c == cc ? rsr[j & 1][cc] : rsc;
            u.g[idx] = (u.px[idx] * rsc) * sigmoidf_(acc[j]);
        }
        __syncthreads();
        for (int k = warp; k < m; k += WARPS) {
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) s += u.g[(k * HC + c) * 32 + lane];
            const float mv = s / (float) HC;
            a.mixed[(size_t) (t0 + k) * N + c0 + lane] = mv;
            if (a.xq != nullptr)
                hc_q8_1_store_native(mv, static_cast<HcQ81*>(a.xq), (t0 + k) * (N / 32) + u_idx, lane);
        }
        __syncthreads();
    }
#endif
}

__global__ void __launch_bounds__(THREADS, N == 2048 ? 3 : 2) hc_wide_read_kernel(const __grid_constant__ HcLaunch L, WideArgs W,
                                                                   int sync_slot) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ __align__(128) char smem[];
    __shared__ float s_ssp[MAXT * WARPS];
    __shared__ int s_item;
    __shared__ int s_staged;
    const HcFusedArgs& a = L.a;
    const int b = blockIdx.x, tid = threadIdx.x, uwarp = hc_ptx_uniform_i32(tid >> 5), nb = L.nb;
    WideSync* const sy = &g_wide_sync[sync_slot];
    if (tid == 0) {
        s_item = (int) atomicAdd(&sy->q.v, 1u);
        s_staged = 0;
    }
    __syncthreads();
    int item = hc_ptx_uniform_i32(s_item);
    {
        const WideItems it0(a.T);
        if (item < it0.dn) {
            const int hs = item / it0.ntx, inj_idx = CN_G * CN_HS + hs;
            if (a.w_inject != nullptr && cn_rows(a, inj_idx).q != nullptr) {
                cn_issue_cp(a, inj_idx, tid, uwarp, smem);
                if (tid == 0) s_staged = 1;
            }
        } else if (item < it0.lo) {
            cn_issue_cp(a, item - it0.dn, tid, uwarp, smem, reinterpret_cast<float*>(smem + CN_DWOFF));
            if (tid == 0) s_staged = 2;
        }
    }
    __syncthreads();
    if (L.early == 1) pdl_launch_dependents();
    pdl_wait();
    if (L.early == 2) pdl_launch_dependents();
    while (true) {
        const WideItems it(a.T);
        if (item >= it.end) break;
        const int stg = hc_ptx_uniform_i32(s_staged);
        if (item < it.dn) {
            const int hs = item / it.ntx;
            wide_phase_x<true>(a, W, item, it.btx, it.ntx, tid, uwarp, smem, s_ssp, stg == 1);
            cta_signal(&sy->x_done[hs].v, tid);
        } else if (item < it.lo) {
            wide_phase_down(a, W, sy, item - it.dn, it.ntx, tid, uwarp, smem,
                            reinterpret_cast<float*>(smem + CN_DWOFF), stg == 2);
            cta_signal(&sy->dn_done.v, tid);
        } else if (item < it.up) {
            wide_phase_lo(a, W, sy, item - it.lo, it.nd, it.ntx, tid, uwarp);
            cta_signal(&sy->lo_done.v, tid);
        } else {
            wide_phase_up(a, W, sy, item - it.up, it.nlo, tid, uwarp, smem);
        }
        __syncthreads();
        if (tid == 0) {
            s_staged = 0;
            s_item = (int) atomicAdd(&sy->q.v, 1u);
        }
        __syncthreads();
        item = hc_ptx_uniform_i32(s_item);
    }
    if (tid == 0) {
        const uint32_t unb = (uint32_t) nb, ub = (uint32_t) b, ub1 = ub + 1u;
        for (int r = 0; r < 4; ++r) {
            if (a.pf[r] == nullptr || a.pf_bytes[r] == 0) continue;
            const uint32_t n16 = (uint32_t) (a.pf_bytes[r] >> 4);
            const uint32_t q16 = n16 / unb, r16 = n16 - q16 * unb;
            const size_t lo16 = (size_t) ub * q16 + (ub * r16) / unb;
            const size_t hi16 = (size_t) ub1 * q16 + (ub1 * r16) / unb;
            if (hi16 > lo16) prefetch_l2_lines((const char*) a.pf[r] + lo16 * 16, (hi16 - lo16) * 16);
        }
        __threadfence();
        if (atomicAdd(&sy->exit.v, 1u) == (unsigned) nb - 1) {
            sy->q.v = 0;
            for (int h = 0; h < CN_HS; ++h) sy->x_done[h].v = 0;
            sy->dn_done.v = 0;
            sy->lo_done.v = 0;
            sy->exit.v = 0;
            __threadfence();
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

struct DevInfo {
    std::atomic<bool> checked{false};
    bool ok = false;
    bool bulk = false;   // compute capability 9+: tensor copies on the read's maps
    int sms = 0;
    float* t10 = nullptr;                 // [NE] fixed logits for the top-10's dry run, then [sms][2 * KT] float scratch
    unsigned long long* lg = nullptr;     // [NSLOT][MAXT][NE] tagged router logits (zero: no tag)
    unsigned long long* cn = nullptr;     // [NSLOT][MAXT * CN_HS * CN_ROWS + MAXT * CN_HS], tagged (HcLaunch::cnp)
    char* wide = nullptr;                 // [kWideSlots][kWideSlotBytes]: the wide reads' scratch (WideArgs)
};
// a wide read's scratch for kHcMaxWindow tokens; consecutive reads take turns (a read on another stream beside one)
constexpr int kWideSlots = 2;
constexpr size_t kWideXq = (size_t) kHcMaxWindow * (D / 32) * sizeof(HcQ81), kWideCnp = (size_t) kHcMaxWindow * CN_HS * CN_ROWS * 4,
                 kWideCns = (size_t) kHcMaxWindow * CN_HS * 4, kWideLoq = (size_t) kHcMaxWindow * (LR / 32) * sizeof(HcQ81);
constexpr size_t kWideSlotBytes = (kWideXq + kWideCnp + kWideCns + kWideLoq + 1023) & ~(size_t) 1023;
int g_wide_slot = 0;
constexpr size_t CN_SLOT = (size_t) CN_PART + CN_SSN;
DevInfo g_dev[16];
std::mutex g_dev_mu;

const DevInfo& dev_info() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) {
        static DevInfo none;
        return none;
    }
    DevInfo& d = g_dev[dev];
    if (!d.checked.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(g_dev_mu);
        if (!d.checked.load(std::memory_order_relaxed)) {
            int major = 0, minor = 0, sms = 0, optin = 0;
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
            d.sms = sms;
            d.bulk = major >= 9;
            d.ok = (major == 12 || (major == 8 && minor == 9)) && optin >= SMEM + 1024 &&
                   cudaMalloc((void**) &d.t10, ((size_t) NE + (size_t) sms * 2 * KT) * 4) == cudaSuccess &&
                   cudaMalloc((void**) &d.cn, (size_t) NSLOT * CN_SLOT * 8) == cudaSuccess &&
                   cudaMemset(d.cn, 0, (size_t) NSLOT * CN_SLOT * 8) == cudaSuccess &&   // tag 0: no read's
                   cudaMalloc((void**) &d.wide, (size_t) kWideSlots * kWideSlotBytes) == cudaSuccess &&
                   cudaMalloc((void**) &d.lg, (size_t) NSLOT * MAXT * NE * 8) == cudaSuccess &&
                   cudaMemset(d.lg, 0, (size_t) NSLOT * MAXT * NE * 8) == cudaSuccess;
            if (d.ok) {   // distinct logits with a few ties, so the dry run takes the usual path
                std::vector<float> f(NE);
                for (int e = 0; e < NE; ++e) f[e] = (float) (((e * 389) % NE) / 64.0 - 4.0 + (e % 97 == 0 ? 0.0 : 0.001));
                d.ok = basalt::core::device_copy(d.t10, f.data(), NE * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            }
            for (int t = 0; t < MAXT && d.ok; ++t)
                d.ok = cudaFuncSetAttribute(kKernels[0][t], cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess &&
                       cudaFuncSetAttribute(kKernels[1][t], cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess &&
                       cudaFuncSetAttribute(kWideX[t], cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess;
            if (d.ok)
                d.ok = cudaFuncSetAttribute(hc_wide_read_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess;
            cudaGetLastError();
            d.checked.store(true, std::memory_order_release);
        }
    }
    return d;
}

#ifndef HC_FUSED_READ
// 8-bit copies: q = round(w / s) in [-127, 127], s = f16(absmax / 127) per G8 consecutive values of a row; a row's
// `gpr` scales start every `srow` f16 (a multiple of 8: 16-byte aligned runs).  `err` (optional): the sums of w^2
// and of the error^2.
__global__ void hc8_quant_kernel(const uint16_t* w, int64_t groups, int gpr, int srow, int8_t* q, uint16_t* sc,
                                 double* err) {
    const uint32_t ugi = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t gi = (int64_t) ugi;
    double e[2] = {0.0, 0.0};
    if (gi < groups) {
        float x[G8], amax = 0.0f;
        for (int i = 0; i < G8; ++i) {
            x[i] = __uint_as_float((uint32_t) w[gi * G8 + i] << 16);
            amax = fmaxf(amax, fabsf(x[i]));
        }
        const __half h = __float2half_rn(hc_div127_rn_noabi(amax));
        const float s = __half2float(h);
        const uint32_t ugpr = (uint32_t) gpr, qrow = ugi / ugpr, qcol = ugi - qrow * ugpr;
        sc[(int64_t) qrow * srow + (int64_t) qcol] = __half_as_ushort(h);
        for (int i = 0; i < G8; ++i) {
            const float v = s > 0.0f ? fminf(fmaxf(rintf(hc_div_rn_noabi(x[i], s)), -127.0f), 127.0f) : 0.0f;
            q[gi * G8 + i] = (int8_t) v;
            e[0] += (double) x[i] * x[i];
            e[1] += (double) (v * s - x[i]) * (v * s - x[i]);
        }
    }
    if (err != nullptr)
        for (int k = 0; k < 2; ++k) {
            double v = e[k];
            for (int o = 16; o > 0; o >>= 1) {
                const int lo = ptx_shfl_xor_sync(0xffffffffu, __double2loint(v), o);
                const int hi = ptx_shfl_xor_sync(0xffffffffu, __double2hiint(v), o);
                v += __hiloint2double(hi, lo);
            }
            if ((threadIdx.x & 31) == 0) atomicAdd(&err[k], v);
        }
}
struct Hc8Copy {
    int8_t* q = nullptr;   // then the scales, in the same allocation
    uint16_t* s = nullptr;
    size_t bytes = 0;
    int rows = 0, cols = 0, srow = 0;
    bool owned = false;    // keyed by q itself: no bf16 matrix behind it
};
std::mutex g_hc8_mu;
std::unordered_map<const void*, Hc8Copy> g_hc8;
size_t g_hc8_bytes = 0;

// The copies are carved out of large allocations: one cudaMalloc per matrix rounds each up to the allocator's
// granularity, which costs a fraction of a MiB per matrix.  Offsets stay 256-byte aligned, as separate allocations are.
// Copies are never returned, so a chunk is never freed.
cudaError_t hc8_alloc(void** out, size_t bytes) {
    constexpr size_t kChunk = (size_t) 32 << 20, kAlign = 256;
    static char* bases[16] = {};
    static size_t lefts[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return cudaMalloc(out, bytes);
    char*& base = bases[dev];
    size_t& left = lefts[dev];
    bytes = (bytes + kAlign - 1) / kAlign * kAlign;
    if (bytes > left) {
        if (bytes > kChunk / 2) return cudaMalloc(out, bytes);
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, kChunk);
        if (e != cudaSuccess) return e;
        base = (char*) p;
        left = kChunk;
    }
    *out = base;
    base += bytes;
    left -= bytes;
    return cudaSuccess;
}

// the copy of the bf16 matrix w (device memory of the current card); false when there is no VRAM for it
bool hc8_make(const uint16_t* w, int rows, int cols, Hc8Copy& c) {
    const int64_t n = (int64_t) rows * cols, groups = n / G8;
    const int gpr = cols / G8, srow = (gpr + 7) & ~7;
    c.bytes = (size_t) n + (size_t) rows * srow * 2;
    c.rows = rows;
    c.cols = cols;
    c.srow = srow;
    if (hc8_alloc((void**) &c.q, c.bytes) != cudaSuccess) {
        cudaGetLastError();
        basalt::log::error("basalt hc8", "no VRAM for an 8-bit copy (%zu bytes)", c.bytes);
        return false;
    }
    c.s = reinterpret_cast<uint16_t*>(c.q + n);
    cudaMemset(c.s, 0, (size_t) rows * srow * 2);
    hc8_quant_kernel<<<(unsigned) ((groups + 255) / 256), 256>>>(w, groups, gpr, srow, c.q, c.s, nullptr);
    cudaDeviceSynchronize();
    return true;
}

__global__ void hc8_dequant_bf16_kernel(const int8_t* q, const uint16_t* s, int cols, int srow, int64_t row0, int64_t n,
                                        uint16_t* out) {
    const uint32_t ig = blockIdx.x * blockDim.x + threadIdx.x;   // 8 values, one scale group
    const uint32_t cols8 = (uint32_t) (cols >> 3);
    if ((int64_t) ig >= n * (int64_t) cols8) return;
    const uint32_t qr = ig / cols8;
    const int64_t r = row0 + (int64_t) qr;
    const int k = (int) ((ig - qr * cols8) << 3);
    const int64_t i = (int64_t) ig << 3;
    const float sc = __half2float(__ushort_as_half(s[r * srow + k / G8]));
    const uint2 w = *reinterpret_cast<const uint2*>(q + r * cols + k);
    uint16_t o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int v = (int) (int8_t) ((j < 4 ? w.x : w.y) >> (8 * (j & 3)));
        o[j] = __bfloat16_as_ushort(__float2bfloat16_rn((float) v * sc));
    }
    *reinterpret_cast<uint4*>(out + i) = *reinterpret_cast<const uint4*>(o);
}

#endif
}  // namespace
#ifndef HC_FUSED_READ

bool hc8_enabled() { return true; }

bool hc8_only() { return true; }

void hc8_prepare(const uint16_t* w, int rows, int cols) {
    if (w == nullptr || rows <= 0 || cols <= 0 || cols % G8 != 0) return;
    std::lock_guard<std::mutex> lk(g_hc8_mu);
    if (g_hc8.count(w)) return;
    int dev = 0;
    cudaPointerAttributes pa{};
    cudaGetDevice(&dev);
    if (cudaPointerGetAttributes(&pa, w) != cudaSuccess || pa.type != cudaMemoryTypeDevice || pa.device != dev) {
        cudaGetLastError();
        return;   // another card's matrix: its reads stay bf16
    }
    Hc8Copy c;
    if (!hc8_make(w, rows, cols, c)) return;   // that read stays bf16
    g_hc8[w] = c;
    g_hc8_bytes += c.bytes;
}

const void* hc8_adopt(const uint16_t* w, int rows, int cols) {
    if (w == nullptr || rows <= 0 || cols <= 0 || cols % G8 != 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_hc8_mu);
    Hc8Copy c;
    if (!hc8_make(w, rows, cols, c)) return nullptr;
    c.owned = true;
    g_hc8[c.q] = c;
    g_hc8_bytes += c.bytes;
    return c.q;
}

const void* hc8_register(const uint16_t* w, int rows, int cols, int8_t** q, uint16_t** s) {
    *q = nullptr;
    *s = nullptr;
    if (rows <= 0 || cols <= 0 || cols % G8 != 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_hc8_mu);
    if (w != nullptr && g_hc8.count(w)) return w;
    const int64_t n = (int64_t) rows * cols;
    Hc8Copy c;
    c.rows = rows;
    c.cols = cols;
    c.srow = ((cols / G8) + 7) & ~7;
    c.bytes = (size_t) n + (size_t) rows * c.srow * 2;
    if (hc8_alloc((void**) &c.q, c.bytes) != cudaSuccess) {
        cudaGetLastError();
        basalt::log::error("basalt hc8", "no VRAM for an 8-bit copy (%zu bytes)", c.bytes);
        return nullptr;
    }
    c.s = reinterpret_cast<uint16_t*>(c.q + n);
    c.owned = w == nullptr;
    const void* key = w != nullptr ? (const void*) w : (const void*) c.q;
    g_hc8[key] = c;
    g_hc8_bytes += c.bytes;
    *q = c.q;
    *s = c.s;
    return key;
}

bool hc8_lookup(const void* w, const int8_t** q, const uint16_t** s, size_t* bytes) {
    std::lock_guard<std::mutex> lk(g_hc8_mu);
    const auto it = g_hc8.find(w);
    if (it == g_hc8.end()) return false;
    *q = it->second.q;
    *s = it->second.s;
    if (bytes != nullptr) *bytes = it->second.bytes;
    return true;
}

bool hc8_view(const void* w, Hc8View& v) {
    std::lock_guard<std::mutex> lk(g_hc8_mu);
    const auto it = g_hc8.find(w);
    if (it == g_hc8.end()) return false;
    const Hc8Copy& c = it->second;
    v.q = c.q; v.s = c.s; v.rows = c.rows; v.cols = c.cols; v.srow = c.srow; v.bytes = c.bytes; v.owned = c.owned;
    return true;
}

void hc8_dequant_bf16(const Hc8View& v, int64_t row0, int64_t n, uint16_t* out, void* stream) {
    if (n <= 0) return;
    const int64_t units = n * v.cols / 8;
    hc8_dequant_bf16_kernel<<<(unsigned) ((units + 255) / 256), 256, 0, (cudaStream_t) stream>>>(v.q, v.s, v.cols, v.srow,
                                                                                              row0, n, out);
}

size_t hc8_bytes() {
    std::lock_guard<std::mutex> lk(g_hc8_mu);
    return g_hc8_bytes;
}
#endif

#ifdef HC_FUSED_VARIANT
bool hc_fused_supported_a3b() { return dev_info().ok; }
void hc_fused_set_debug_a3b(unsigned long long* dbg) { g_dbg = dbg; }
#else
bool hc_fused_supported_a3b();
void hc_fused_set_debug_a3b(unsigned long long* dbg);
// both widths' builds set up together: the first read may run inside a graph capture
bool hc_fused_supported() { return dev_info().ok && hc_fused_supported_a3b(); }
void hc_fused_init() { (void) hc_fused_supported(); }
void hc_fused_set_debug(unsigned long long* dbg) {
    g_dbg = dbg;
    hc_fused_set_debug_a3b(dbg);
}
#endif

#ifdef HC_FUSED_VARIANT   // another width's build keeps its copies of these to itself
namespace {
#endif
// cuTensorMapEncodeTiled from the driver; the maps of a read's 8-bit matrices, kept per q_down.
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(p);
    }();
    return f;
}
// dims[0] elements of the type, innermost; strides (bytes) of dims 1.. ; box per dim.
bool tmap(CUtensorMap* m, const void* base, CUtensorMapDataType ty, int rank, const cuuint64_t* dims,
          const cuuint64_t* strides, const cuuint32_t* box) {
    const EncodeFn f = encode_fn();
    if (f == nullptr || base == nullptr) return false;
    const cuuint32_t es[5] = {1, 1, 1, 1, 1};
    return f(m, ty, (cuuint32_t) rank, const_cast<void*>(base), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
// A row-major [rows][cols] matrix (row stride `stride` bytes), box [box_r][box_c].
bool tmap_2d(CUtensorMap* m, const void* base, CUtensorMapDataType ty, uint64_t cols, uint64_t rows, uint64_t stride,
             uint32_t box_c, uint32_t box_r) {
    const cuuint64_t dim[2] = {cols, rows}, str[1] = {stride};
    const cuuint32_t box[2] = {box_c, box_r};
    return tmap(m, base, ty, 2, dim, str, box);
}
struct CnMaps {
    CUtensorMap tm[6];
    bool ok;
};
// The tensor maps of a read's 8-bit matrices; false when one failed.
bool cn_maps(const HcFusedArgs& h, CUtensorMap* tm) {
    static std::mutex mu;
    static std::unordered_map<const void*, CnMaps> cache;
    std::lock_guard<std::mutex> lk(mu);
    // the int8-row form: its codes in place of the 8-bit copies' (their scales are read from global memory)
    const void* qdown = h.i8_down != nullptr ? (const void*) h.i8_down : (const void*) h.q_down;
    const void* qup = h.i8_up != nullptr ? (const void*) h.i8_up : (const void*) h.q_up;
    auto it = cache.find(qdown);
    if (it == cache.end()) {
        CnMaps c{};
        constexpr auto U64 = CU_TENSOR_MAP_DATA_TYPE_UINT64, U16 = CU_TENSOR_MAP_DATA_TYPE_UINT16;
        c.ok = tmap_2d(&c.tm[0], qdown, U64, D / 8, LR, D, CN_W / 8, 4) &&
               (h.i8_down != nullptr || tmap_2d(&c.tm[1], h.s_down, U16, D / G8, LR, D / G8 * 2, CN_W / G8, 4)) &&
               (h.q_inject == nullptr || (tmap_2d(&c.tm[2], h.q_inject, U64, D / 8, HC, D, CN_W / 8, 4) &&
                                          tmap_2d(&c.tm[3], h.s_inject, U16, D / G8, HC, D / G8 * 2, CN_W / G8, 4)));
        // q_up [HC][N][LR] as (16 bytes, column, stream, k-chunk) -> hc_up_tma's chunk layout; s_up [HC][N][SU8]
        const cuuint64_t qd[4] = {2, N, HC, LR / 16}, qs[3] = {LR, (cuuint64_t) N * LR, 16};
        const cuuint32_t qb[4] = {2, UPCM_SL, HC, LR / 16};
        const cuuint64_t sd[3] = {SU8, N, HC}, ss[2] = {SU8 * 2, (cuuint64_t) N * SU8 * 2};
        const cuuint32_t sb[3] = {SU8, UPCM_SL, HC};
        c.ok = c.ok && tmap(&c.tm[4], qup, U64, 4, qd, qs, qb) && (h.i8_up != nullptr || tmap(&c.tm[5], h.s_up, U16, 3, sd, ss, sb));
        it = cache.emplace(qdown, c).first;
    }
    std::copy(it->second.tm, it->second.tm + 6, tm);
    return it->second.ok;
}
#ifdef HC_FUSED_VARIANT
}  // namespace
#endif

// chain: a later tile of a wide window (HcLaunch::chain); early_after: the next tile let in once this one waited
static void hc_fused_read_tile(const HcFusedArgs& a, void* stream, bool chain = false, bool early_after = false) {
    const DevInfo& d = dev_info();
    if (!d.ok || a.T < 1 || a.T > MAXT || !a.R || !a.R_out || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs ||
        !a.mixed || !a.xn || (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev)) ||
        (a.w_router && (!a.logits || !a.ids || !a.weights)) || (a.apply && a.inj_prev == a.inject_out) ||
        (a.pub_ctr && (!a.w_router || !a.xq)) ||
        (a.w_gate_sh && (!a.w_router || !a.gate_sh || (reinterpret_cast<uintptr_t>(a.w_gate_sh) & 15u) != 0)) ||
        (a.xq_sh && !a.w_router) || (a.c_parts && (!a.apply || !a.c_w || a.c_k < 1 || a.c_k > 16))) {
        basalt::log::error("basalt", "hc_fused_read: invalid arguments or unsupported device");
        std::exit(1);
    }
    HcLaunch L{};
    L.a = a;
    L.nb = d.sms;
    L.slot = g_slot;
    g_slot = (g_slot + 1) % NSLOT;
    L.dbg = g_dbg;
    L.t10_dummy = d.t10;
    L.t10_scratch = d.t10 + NE;
    L.early = early_after ? 2 : a.next_early ? 1 : 0;
    L.chain = chain ? 1 : 0;
    // the 8-bit copies of the matrices; the prefetches then take the copies too
    {
        HcFusedArgs& h = L.a;
        bool q8 = false;
        if (h.q_down == nullptr) {
            const bool i8 = a.i8_down != nullptr && a.i8_up != nullptr;   // the int8-row form needs no 8-bit down and up
            q8 = (hc8_lookup(a.w_down, &h.q_down, &h.s_down) || i8) && (hc8_lookup(a.w_up, &h.q_up, &h.s_up) || i8) &&
                 (a.w_inject == nullptr || hc8_lookup(a.w_inject, &h.q_inject, &h.s_inject));
            for (int r = 0; q8 && r < 4; ++r) {
                const int8_t* q = nullptr;
                const uint16_t* sc = nullptr;
                size_t bytes = 0;
                if (h.pf[r] != nullptr && hc8_lookup(h.pf[r], &q, &sc, &bytes)) { h.pf[r] = q; h.pf_bytes[r] = bytes; }
            }
        } else {
            q8 = ((h.q_up != nullptr && h.s_down != nullptr && h.s_up != nullptr) || (a.i8_down != nullptr && a.i8_up != nullptr)) &&
                 (a.w_inject == nullptr || (h.q_inject != nullptr && h.s_inject != nullptr));
        }
        if (!q8) {
            basalt::log::error("basalt", "hc_fused_read: the matrices need their 8-bit copies (hc8_prepare)");
            std::exit(1);
        }
        if (a.w_inject == nullptr) h.q_inject = nullptr;
    }
    L.cnp = d.cn + (size_t) L.slot * CN_SLOT;
    L.cns = L.cnp + CN_PART;
    L.lg64 = d.lg + (size_t) L.slot * MAXT * NE;
    if (d.bulk) {
        CUtensorMap maps[6];
        if (!cn_maps(L.a, maps)) {
            basalt::log::error("basalt", "hc_fused_read: the tensor maps of the 8-bit matrices failed");
            std::exit(1);
        }
        std::memcpy(L.tm, maps, sizeof L.tm);
    }
    L.nu = a.xq != nullptr && a.w_router == nullptr ? CN_MIN_NU : 0;   // whole q8_1 blocks
    launch_pdl(kKernels[g_dbg != nullptr ? 1 : 0][a.T - 1], dim3((unsigned) L.nb), dim3(THREADS), (size_t) SMEM,
               (cudaStream_t) stream, L);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "hc_fused_read: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

// A wide window (9 <= T <= 32, Hc8View or int8-row, LR 256 or 320, with optional inline xq) in one fused persistent
// pass reading R and each weight matrix once.
static void hc_fused_read_wide_fused(const HcFusedArgs& a, void* stream) {
    const DevInfo& d = dev_info();
    const cudaStream_t s = (cudaStream_t) stream;
    if (!d.ok || a.T < 1 || a.T > 32 || !a.R || !a.R_out || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs ||
        !a.mixed || !a.xn || a.w_router != nullptr || a.pub_ctr != nullptr || (a.w_inject && !a.inject_out) ||
        (a.apply && (!a.bo_prev || !a.inj_prev)) || (a.apply && a.inj_prev == a.inject_out) ||
        (a.c_parts && (!a.apply || !a.c_w || a.c_k < 1 || a.c_k > 16))) {
        basalt::log::error("basalt", "hc_fused_read (wide fused): invalid arguments or unsupported device");
        std::exit(1);
    }
    HcLaunch L{};
    L.a = a;
    L.nb = d.sms;
    L.early = a.next_early ? 1 : 0;
    HcFusedArgs& h = L.a;
    bool q8 = false;
    if (h.q_down == nullptr) {
        const bool i8 = a.i8_down != nullptr && a.i8_up != nullptr;
        q8 = (hc8_lookup(a.w_down, &h.q_down, &h.s_down) || i8) && (hc8_lookup(a.w_up, &h.q_up, &h.s_up) || i8) &&
             (a.w_inject == nullptr || hc8_lookup(a.w_inject, &h.q_inject, &h.s_inject));
        for (int r = 0; q8 && r < 4; ++r) {
            const int8_t* q = nullptr;
            const uint16_t* sc = nullptr;
            size_t bytes = 0;
            if (h.pf[r] != nullptr && hc8_lookup(h.pf[r], &q, &sc, &bytes)) { h.pf[r] = q; h.pf_bytes[r] = bytes; }
        }
    } else {
        q8 = ((h.q_up != nullptr && h.s_down != nullptr && h.s_up != nullptr) || (a.i8_down != nullptr && a.i8_up != nullptr)) &&
             (a.w_inject == nullptr || (h.q_inject != nullptr && h.s_inject != nullptr));
    }
    if (!q8) {
        basalt::log::error("basalt", "hc_fused_read (wide fused): the matrices need their 8-bit copies (hc8_prepare)");
        std::exit(1);
    }
    if (a.w_inject == nullptr) h.q_inject = nullptr;
    char* base = d.wide + (size_t) g_wide_slot * kWideSlotBytes;
    g_wide_slot = (g_wide_slot + 1) % kWideSlots;
    const int sync_slot = g_wide_sync_slot;
    g_wide_sync_slot = (g_wide_sync_slot + 1) % kWideSyncSlots;
    WideArgs W{};
    W.xq = reinterpret_cast<HcQ81*>(base);
    W.cnp = reinterpret_cast<float*>(base + kWideXq);
    W.cns = reinterpret_cast<float*>(base + kWideXq + kWideCnp);
    W.loq = reinterpret_cast<HcQ81*>(base + kWideXq + kWideCnp + kWideCns);
    launch_pdl(hc_wide_read_kernel, dim3((unsigned) L.nb), dim3(THREADS), (size_t) SMEM, s, L, W, sync_slot);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "hc_fused_read (wide fused): %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

// A wide window in the int8-row form (HcFusedArgs::i8_down): the stages as kernels over the whole window (hc_wide_*).
static void hc_fused_read_wide(const HcFusedArgs& a, void* stream) {
    const DevInfo& d = dev_info();
    const cudaStream_t s = (cudaStream_t) stream;
    if (!d.ok || a.T > kHcMaxWindow || !a.R || !a.R_out || !a.w_norm || !a.lo || !a.rs || !a.mixed || !a.xn ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev)) || (a.apply && a.inj_prev == a.inject_out)) {
        basalt::log::error("basalt", "hc_fused_read: invalid arguments for a wide int8-row read");
        std::exit(1);
    }
    HcLaunch L{};
    L.a = a;
    HcFusedArgs& h = L.a;
    if (a.w_inject != nullptr && h.q_inject == nullptr && !hc8_lookup(a.w_inject, &h.q_inject, &h.s_inject)) {
        basalt::log::error("basalt", "hc_fused_read: w_inject needs its 8-bit copy (hc8_prepare)");
        std::exit(1);
    }
    if (a.w_inject == nullptr) h.q_inject = nullptr;
    if (d.bulk) {
        CUtensorMap maps[6];
        if (!cn_maps(h, maps)) {
            basalt::log::error("basalt", "hc_fused_read: the tensor maps of the 8-bit matrices failed");
            std::exit(1);
        }
        std::memcpy(L.tm, maps, sizeof L.tm);
    }
    char* base = d.wide + (size_t) g_wide_slot * kWideSlotBytes;
    g_wide_slot = (g_wide_slot + 1) % kWideSlots;
    WideArgs W;
    W.xq = reinterpret_cast<HcQ81*>(base);
    W.cnp = reinterpret_cast<float*>(base + kWideXq);
    W.cns = reinterpret_cast<float*>(base + kWideXq + kWideCnp);
    W.loq = reinterpret_cast<HcQ81*>(base + kWideXq + kWideCnp + kWideCns);
    const int T = a.T;
    // down's CTAs started beside the x tile slow it at 33 to 64 tokens (a window whose x tile does not fill the SMs: measured), so
    // x there releases them only when it ends; every other stage and window starts its dependent at once
    W.x_early = T <= 32 || T > 64;
    // the x kernel's tile: the fewest waves of CTAs (one an SM) the window's whole tiles take, shared out over them evenly
    const int waves = (CN_HS * ((T + MAXT - 1) / MAXT) + d.sms - 1) / d.sms;
    const int tiles = std::max(1, waves * d.sms / CN_HS);
    const int XT = std::max(1, std::min(MAXT, (T + tiles - 1) / tiles));
    const int full = T / XT, rest = T - full * XT;
    if (full > 0) launch_pdl(kWideX[XT - 1], dim3(CN_HS, (unsigned) full), dim3(THREADS), (size_t) SMEM, s, L, W, 0);
    if (rest > 0) launch_pdl(kWideX[rest - 1], dim3(CN_HS, 1), dim3(THREADS), (size_t) SMEM, s, L, W, full * XT);
    launch_pdl(hc_wide_down_kernel<4>, dim3(LR / 64, (unsigned) ((T + 31) / 32), CN_HS), dim3(128), (size_t) 0, s, (const int8_t*) h.i8_down, W, T);
    launch_pdl(hc_wide_lo_kernel, dim3((unsigned) T), dim3(THREADS), (size_t) 0, s, L, W);
    if (T <= 32) {   // short windows: one kernel (past that the chain's column tiles of 320 beat it)
        launch_pdl(hc_wide_upmix_kernel, dim3(N / 32, (unsigned) ((T + 7) / 8)), dim3(256), (size_t) 0, s, L, W, (const int8_t*) h.i8_up);
    } else {
        constexpr int kUpCols = 320;   // native_i8row_mmvq's columns a call
        for (int c0 = 0; c0 < T; c0 += kUpCols)
            basalt::kernels::native_i8row_mmvq(h.i8_up, W.loq + (size_t) c0 * (LR / 32), h.xn + (size_t) c0 * D, LR, D,
                                               std::min(kUpCols, T - c0), stream);
        launch_pdl(hc_wide_mix_kernel, dim3((unsigned) T, N / THREADS), dim3(THREADS), (size_t) 0, s, L);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "hc_fused_read (wide): %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

// A window of more tokens than a tile (MAXT: the tokens' x rows share one CTA's shared memory) runs as one read per tile
// of MAXT tokens, each with its own counter set; every token's outputs are independent of the tile it is in.  The tiles
// run side by side: a tile's CTAs take the SMs the previous tile's leave (programmatic launch), and each tile waits on
// the previous one only at its end.  The published counts (pub_ctr) are one read's, so a wide window has none.
#ifndef HC_FUSED_READ
#define HC_FUSED_READ hc_fused_read
void hc_fused_read_a3b(const HcFusedArgs& a, void* stream);
#define HC_FUSED_DISPATCH 1
#endif
void HC_FUSED_READ(const HcFusedArgs& a, void* stream) {
#ifdef HC_FUSED_DISPATCH
    const int eff_n = (a.n_embd == 2560 && basalt::models::qwen4exp::shape_index() == basalt::models::qwen4exp::kA3bShape)
                          ? 2048
                          : a.n_embd;
    if (eff_n == 2048) {   // the 2048-wide shape: the pack's hc_fp8 rows read as NInfer's FP8 mix chain, else the 8-bit copies' read built at that width
        HcFusedArgs b = a;
        b.n_embd = 2048;
        if (!hc_fp8_mix_has(b.w_down) || b.w_router != nullptr) return hc_fused_read_a3b(b, stream);
        if (!hc_fp8_mix_read(b, stream)) {
            basalt::log::error("basalt", "hc_fused_read: the FP8 read refused its arguments");
            std::exit(1);
        }
        return;
    }
#endif
    if (a.n_embd != N) {
        basalt::log::error("basalt", "hc_fused_read: built for width %d, called at %d", N, a.n_embd);
        std::exit(1);
    }
    if (a.T <= MAXT && !(a.T >= 2 && a.c_parts != nullptr && a.c_k >= 2 && a.w_router == nullptr && a.pub_ctr == nullptr && g_dbg == nullptr)) {
        hc_fused_read_tile(a, stream);
        return;
    }
    if (a.T <= 32 && a.w_router == nullptr && a.pub_ctr == nullptr) {
        hc_fused_read_wide_fused(a, stream);
        return;
    }
    if (LR == THREADS && a.i8_down != nullptr && a.i8_up != nullptr && a.w_router == nullptr && a.pub_ctr == nullptr) {
        hc_fused_read_wide(a, stream);
        return;
    }
    if (a.T > kHcMaxWindow || a.pub_ctr != nullptr) {
        basalt::log::error("basalt", "hc_fused_read: a window of %d tokens%s", a.T, a.pub_ctr != nullptr ? " with published counts" : "");
        std::exit(1);
    }
    for (int t0 = 0; t0 < a.T; t0 += MAXT) {
        const int m = std::min(MAXT, a.T - t0);
        const bool last = t0 + m >= a.T;
        HcFusedArgs b = a;
        b.T = m;
        auto at = [&](auto*& p, size_t per) { if (p != nullptr) p += (size_t) t0 * per; };
        at(b.R, (size_t) D);
        at(b.R_out, (size_t) D);
        at(b.bo_prev, (size_t) N);
        at(b.c_parts, (size_t) a.c_k * N);
        at(b.c_w, (size_t) a.c_k);
        at(b.c_shared, (size_t) N);
        at(b.inj_prev, (size_t) HC);
        at(b.lo, (size_t) LR);
        at(b.rs, (size_t) HC);
        at(b.inject_out, (size_t) HC);
        at(b.mixed, (size_t) N);
        at(b.xn, (size_t) D);
        at(b.logits, (size_t) NE);
        at(b.ids, (size_t) KT);
        at(b.weights, (size_t) KT);
        at(b.gate_sh, (size_t) 1);
        if (b.xq != nullptr) b.xq = (char*) b.xq + (size_t) t0 * (N / 32) * sizeof(HcQ81);
        if (b.xq_sh != nullptr) b.xq_sh = (char*) b.xq_sh + (size_t) t0 * (N / 32) * sizeof(HcQ81);
        // the tiles run side by side: each lets the next one in (the first once the kernel before the read is done)
        b.next_early = last ? a.next_early : t0 > 0;
        if (!last)
            for (int r = 0; r < 4; ++r) { b.pf[r] = nullptr; b.pf_bytes[r] = 0; }
        hc_fused_read_tile(b, stream, t0 > 0, t0 == 0);
    }
}

#ifdef HC_FUSED_DISPATCH
namespace {
__global__ void hold_sms_kernel(volatile int* go, int* started) {
    extern __shared__ char hold_smem[];
    if (threadIdx.x == 0) {
        hold_smem[0] = 0;
        atomicAdd(started, 1);
        __threadfence_system();
        while (*go == 0) __nanosleep(1000);
    }
}
}  // namespace
void hc_test_hold_sms(int k, int* go, int* started, void* stream) {
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes attr{};
    cudaFuncGetAttributes(&attr, hold_sms_kernel);
    const int bytes = optin > (int) attr.sharedSizeBytes ? optin - (int) attr.sharedSizeBytes : 64 * 1024;
    cudaFuncSetAttribute(hold_sms_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    hold_sms_kernel<<<k, 32, bytes, (cudaStream_t) stream>>>(go, started);
}
#endif

#endif
}  // namespace basalt::kernels
