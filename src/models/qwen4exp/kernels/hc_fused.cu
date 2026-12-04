// src/models/qwen4exp/kernels/hc_fused.cu - see include/basalt/models/qwen4exp/kernels/hc_fused.hpp.
//
// Built WITHOUT fast math, like fused_gr.cu, so the hc arithmetic below is fused_gr.cu's expressions compiled the
// same way.  The router part reproduces kernels built WITH fast math (the MMVF GEMV and the native top-10): those
// operations are spelled out as the flush-to-zero PTX instructions that build emits.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/kernels/pdl.hpp"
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

struct HcFlash {
    static constexpr int N = 2560;     // n_embd
    static constexpr int HC = 4;       // streams
    static constexpr int D = N * HC;   // 10240
    static constexpr int LR = 320;     // hc_lr
    static constexpr int NE = 512;     // experts
    static constexpr int KT = 10;      // routed per token
    static constexpr int NRT = 81;     // router items
    static constexpr int MAX_T = 12;   // tokens of one read (a tile)
};

struct HcA3b {
    static constexpr int N = 2048;     // n_embd
    static constexpr int HC = 4;       // streams
    static constexpr int D = N * HC;   // 8192
    static constexpr int LR = 256;     // hc_lr
    static constexpr int NE = 256;     // experts
    static constexpr int KT = 8;       // routed per token
    static constexpr int NRT = 65;     // router items
    static constexpr int MAX_T = 16;   // tokens of one read (a tile; 83 KB <= SMEM)
};

constexpr int HC = 4;                  // streams
constexpr int MAXT = 16;               // max tokens across shapes (HcA3b::MAX_T)
constexpr int kHcMaxWindow = 64;       // tokens of a window the read tiles
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int SMEM = 98 * 1024;        // dynamic shared memory per CTA
template <class HS> constexpr int RT_MAX_ROWS_S = (HS::NE + HS::NRT - 1) / HS::NRT;
static_assert(HcFlash::NE / HcFlash::NRT < RT_MAX_ROWS_S<HcFlash>, "Flash router item 0 has a spare row");
static_assert(HcA3b::NE / HcA3b::NRT < RT_MAX_ROWS_S<HcA3b>, "A3B router item 0 has a spare row");

// down items over half-streams (no norm tasks)
constexpr int CN_HS = 2 * HC;                  // half-streams
template <class HS> constexpr int CN_W_S = HS::N / 2;   // elements per half-stream
template <int T> constexpr int CN_RG_T = T <= 8 ? 32 : 16;   // w_down rows per item
template <class HS, int T> constexpr int CN_G_ST = HS::LR / CN_RG_T<T>;     // row groups
template <class HS, int T> constexpr int CN_ND_ST = CN_G_ST<HS, T> * CN_HS + CN_HS;   // items: w_down's, then w_inject's
template <class HS> constexpr int CN_ROWS_S = HS::LR + HC;               // dot products per (token, half-stream)
template <class HS> constexpr int CN_SB_S = CN_W_S<HS> / 32 * 2;         // scale bytes per row and half-stream
template <class HS, int T> constexpr int CN_WB_ST = CN_RG_T<T> * CN_W_S<HS>;   // weight bytes in shared memory
template <class HS> constexpr int CN_SWB_S = 4 * CN_SB_S<HS>;            // scale bytes per warp's four rows
constexpr int CN_SWT = 384;                    // tensor copies: a warp's scales on their own 128-byte aligned run
template <class HS, int T> constexpr int CN_XOFF_ST = CN_WB_ST<HS, T> + WARPS * CN_SWT;   // x after weights and scales
template <class HS> constexpr int CN_MIN_NU_S = HS::N / 32;              // up slices of 32 columns at most
template <class HS> constexpr int CN_PART_S = HS::MAX_T * CN_HS * CN_ROWS_S<HS>;   // floats of the dot products
constexpr int CN_SSN = MAXT * CN_HS;              // floats of the sums of squares
template <class HS> constexpr bool cn_geom_ok() {
    return HS::MAX_T <= MAXT && HS::LR % CN_RG_T<8> == 0 && HS::LR % CN_RG_T<HS::MAX_T> == 0 && CN_W_S<HS> % 256 == 0 &&
           CN_XOFF_ST<HS, 8> % 16 == 0 && CN_XOFF_ST<HS, HS::MAX_T> % 16 == 0 && CN_SWT >= CN_SWB_S<HS> &&
           CN_SWT % 128 == 0 && CN_WB_ST<HS, 8> % 128 == 0 && CN_WB_ST<HS, HS::MAX_T> % 128 == 0 &&
           (4 * CN_W_S<HS>) % 128 == 0 && CN_XOFF_ST<HS, 8> + 8 * CN_W_S<HS> * 4 <= SMEM &&
           CN_XOFF_ST<HS, HS::MAX_T> + HS::MAX_T * CN_W_S<HS> * 4 <= SMEM &&
           32 * (4 * HS::LR + 16) + 128 + 4 * 32 * 16 * 2 + (HS::MAX_T * (HS::LR + 8) + 3 * HS::MAX_T * 4 * 32) * 4 <= SMEM;
}
static_assert(cn_geom_ok<HcFlash>() && cn_geom_ok<HcA3b>(), "cn and up slice geometry fit");

// One q8_1 block (iq_kernels.cu's block_q8_1) and its q8_1_store: lane i holds value i of block ib.
struct HcQ81 {
    half2 ds;
    int8_t qs[32];
};
__device__ __forceinline__ void hc_q8_1_store(float xi, HcQ81* __restrict__ y, int ib, int lane) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    y[ib].qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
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
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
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
__device__ unsigned g_hc_q8cnt[4][HcFlash::N / 32];

// The up slice's mixed columns are written: count them per q8_1 block, and the slice that completes a block writes its
// q8_1 rows (on the stored values: the same bits as native_quantize_q8_1).
template <class HS, int T>
__device__ void hc_up_q8(const HcFusedArgs& a, int c0, int nc, int tid, unsigned* __restrict__ cnt) {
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
    for (int w = tid >> 5; w < nj * T; w += WARPS) {
        const int jj = w / T, k = w - jj * T;
        if (!s_done[jj]) continue;
        const int q = k * (HS::N / 32) + j0 + jj;
        hc_q8_1_store_native(__ldcg(a.mixed + (size_t) q * 32 + (tid & 31)), static_cast<HcQ81*>(a.xq), q, tid & 31);
    }
}

// each counter in its own 256-byte block: the CTAs polling one do not queue behind the atomics on another
struct alignas(256) HcCtr {
    unsigned v;
};
struct HcSync {
    HcCtr q, down, up, exit, epoch;
};
// consecutive reads take different counter sets: a read's CTAs claim work before the previous kernel is done
constexpr int NSLOT = 4;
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
    int early;       // 1: the next kernel let in at the start
    float* cnp;      // [MAXT][CN_HS][CN_ROWS] the down items' dot products
    float* cns;      // [MAXT][CN_HS] the half-streams' sums of squares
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
// Compute capability 8.9 has neither the bulk and tensor copies nor transaction-count barriers.  There the rows land
// by cp.async, 16 bytes per thread, in the same shared-memory layouts, every copy waited on by the threads that issued
// it and published by the barrier after the wait; the L2 prefetch goes by line.  The arithmetic on the rows is the
// same code.  After adamant's Ada port of this kernel (github.com/nixcat-dev/adamant 043b67fa).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define HC_BULK 1
#else
#define HC_BULK 0
#endif
__device__ __forceinline__ void hc_cp16(void* dst, const void* src) {   // both 16-byte aligned
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void hc_cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
// this thread's copies have landed; that the other threads see them is the caller's barrier
__device__ __forceinline__ void hc_cp_wait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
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
// every thread's writes so far, then one release increment
__device__ __forceinline__ void cta_signal(unsigned* ctr, int tid) {
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        atomicAdd(ctr, 1u);
    }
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
    for (int o = 16; o > 0; o >>= 1) v = add_ftz(v, __shfl_xor_sync(0xffffffffu, v, o, 32));
    return v;
}
__device__ __forceinline__ float warp_max_ftz(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = max_ftz(v, __shfl_xor_sync(0xffffffffu, v, o, 32));
    return v;
}

// fused_gr.cu's operations
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// The 32-lane xor tree of `warp_sum`, for 16 values at once: four halving steps (offsets 16, 8, 4, 2) each send half
// of the values to the partner lane and add the other half, then one butterfly step (offset 1).  Every value is summed
// over exactly the pairs, in exactly the tree, of warp_sum (and a + b == b + a), so each total has warp_sum's bits;
// lanes 2m and 2m + 1 end with value m.
__device__ __forceinline__ float warp_sum16(float (&v)[16], int lane) {
#pragma unroll
    for (int o = 16, n = 8; o >= 2; o >>= 1, n >>= 1) {
        const bool h = (lane & o) != 0;
#pragma unroll
        for (int j = 0; j < n; ++j) {
            const float keep = h ? v[j + n] : v[j], send = h ? v[j] : v[j + n];
            v[j] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    return v[0] + __shfl_xor_sync(0xffffffffu, v[0], 1);
}

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }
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
template <class HS, int T>
__device__ __forceinline__ CnRows cn_rows(const HcFusedArgs& a, int d) {
    constexpr int RG = CN_RG_T<T>, G = CN_G_ST<HS, T>;
    if (d < G * CN_HS) {
        const int g = d / CN_HS;
        return {a.q_down + (size_t) g * RG * HS::D, a.s_down + (size_t) g * RG * (HS::D / G8), g * RG, RG, d % CN_HS};
    }
    return {a.q_inject, a.s_inject, HS::LR, HC, d - G * CN_HS};
}
// Warp w's rows [4 w, 4 w + 4) (weights and scales of the half-stream) by two tensor copies into shared memory on
// bars[w], its scales at CN_SWT per warp; warps past the rows arrive alone.  False: no rows (no w_inject), the barriers
// untouched.
template <class HS, int T>
__device__ bool cn_issue(const HcFusedArgs& a, int d, int tid, char* smem, uint64_t* bars, const CUtensorMap* tm) {
    constexpr int CN_W = CN_W_S<HS>, CN_SB = CN_SB_S<HS>;
    const CnRows w = cn_rows<HS, T>(a, d);
    if (w.q == nullptr) return false;
    const int warp = tid >> 5, lane = tid & 31;
    if (4 * warp >= w.nrows) {
        if (lane == 0) mbar_arrive(&bars[warp]);
        return true;
    }
    if (lane == 0) {
        const CUtensorMap* m = w.row0 < HS::LR ? &tm[0] : &tm[2];
        const int y = (w.row0 < HS::LR ? w.row0 : 0) + 4 * warp;
        uint64_t* bar = &bars[warp];
        mbar_expect_tx(bar, 4 * (CN_W + CN_SB));
        tma_2d(smem + 4 * warp * CN_W, m, w.hs * (CN_W / 8), y, bar);
        tma_2d(smem + CN_WB_ST<HS, T> + warp * CN_SWT, m + 1, w.hs * (CN_W / G8), y, bar);
    }
    return true;
}
// Compute capability 8.9: the same rows and scales at the same places by cp.async, the warp's lanes sharing the copies
// (cn_dot waits on them); nothing when the item has no rows or the warp is past them.
template <class HS, int T>
__device__ void cn_issue_cp(const HcFusedArgs& a, int d, int tid, char* smem) {
    constexpr int CN_W = CN_W_S<HS>, CN_SB = CN_SB_S<HS>;
    const CnRows w = cn_rows<HS, T>(a, d);
    if (w.q == nullptr) return;
    const int warp = tid >> 5, lane = tid & 31;
    if (4 * warp >= w.nrows) return;
    constexpr int QCH = CN_W / 16, SCH = CN_SB / 16;   // 16-byte chunks of a row's weights, of its scales
    static_assert(CN_SB % 16 == 0 && (HS::D / G8 * 2) % 16 == 0, "16-byte scale chunks");
    for (int c = lane; c < 4 * QCH; c += 32) {
        const int r = c / QCH, o = c - r * QCH;
        hc_cp16(smem + (4 * warp + r) * CN_W + o * 16, w.q + (size_t) (4 * warp + r) * HS::D + w.hs * CN_W + o * 16);
    }
    for (int c = lane; c < 4 * SCH; c += 32) {
        const int r = c / SCH, o = c - r * SCH;
        hc_cp16(smem + CN_WB_ST<HS, T> + warp * CN_SWT + r * CN_SB + o * 16,
                w.s + (size_t) (4 * warp + r) * (HS::D / G8) + w.hs * (CN_W / G8) + o * 8);
    }
    hc_cp_commit();
}
// x of the half-stream for every token into shared memory as two planes per token ([T][2][CN_W / 8] float4: floats 0-3,
// then 4-7 of each chunk of eight); with `ss`, the half-stream's sum of R'^2 per token (thread order, then the warps in
// order) into cns.
template <class HS, int T>
__device__ void cn_x(const HcFusedArgs& a, int hs, int tid, char* smem, float* part, float* cns, bool ss) {
    constexpr int CN_W = CN_W_S<HS>;
    constexpr int NV = (CN_W / 4 + THREADS - 1) / THREADS;   // float4 per thread and token
    const int c = hs >> 1, lane = tid & 31, warp = tid >> 5;
    float4 g[NV];
#pragma unroll
    for (int j = 0; j < NV; ++j) {
        const int e = 4 * (tid + THREADS * j);
        g[j] = e < CN_W ? *reinterpret_cast<const float4*>(a.w_norm + hs * CN_W + e) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4* X = reinterpret_cast<float4*>(smem + CN_XOFF_ST<HS, T>);
    if constexpr (T <= 8) {
        float4 r[T][NV], bb[T][NV];
        float ip[T];   // every token's gate input first: no load waits inside the token loop
#pragma unroll
        for (int k = 0; k < T; ++k) ip[k] = a.apply ? a.inj_prev[k * HC + c] : 0.0f;
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            const int e = 4 * (tid + THREADS * j);
            const bool in = e < CN_W;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                r[k][j] = in ? *reinterpret_cast<const float4*>(a.R + (size_t) k * HS::D + hs * CN_W + e) : make_float4(0.f, 0.f, 0.f, 0.f);
                bb[k][j] = in && a.apply ? *reinterpret_cast<const float4*>(a.bo_prev + (size_t) k * HS::N + (hs & 1) * CN_W + e)
                                         : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float gw = a.apply ? 2.0f * sigmoidf_(ip[k] / (float) HC) : 0.0f;
            float sq = 0.0f;
#pragma unroll
            for (int j = 0; j < NV; ++j) {
                const int e4 = tid + THREADS * j;
                if (4 * e4 >= CN_W) continue;
                float4 v = r[k][j];
                if (a.apply) {
                    v.x = fmaf(bb[k][j].x, gw, v.x); v.y = fmaf(bb[k][j].y, gw, v.y);
                    v.z = fmaf(bb[k][j].z, gw, v.z); v.w = fmaf(bb[k][j].w, gw, v.w);
                }
                sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                X[k * (CN_W / 4) + (e4 & 1) * (CN_W / 8) + (e4 >> 1)] = make_float4(v.x * g[j].x, v.y * g[j].y, v.z * g[j].z, v.w * g[j].w);
            }
            if (ss) {
                const float s = warp_sum(sq);
                if (lane == 0) part[k * WARPS + warp] = s;
            }
        }
    } else {
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const float ip = a.apply ? a.inj_prev[k * HC + c] : 0.0f;
            const float gw = a.apply ? 2.0f * sigmoidf_(ip / (float) HC) : 0.0f;
            float sq = 0.0f;
#pragma unroll
            for (int j = 0; j < NV; ++j) {
                const int e4 = tid + THREADS * j, e = 4 * e4;
                if (e >= CN_W) continue;
                float4 v = *reinterpret_cast<const float4*>(a.R + (size_t) k * HS::D + hs * CN_W + e);
                if (a.apply) {
                    const float4 bb = *reinterpret_cast<const float4*>(a.bo_prev + (size_t) k * HS::N + (hs & 1) * CN_W + e);
                    v.x = fmaf(bb.x, gw, v.x); v.y = fmaf(bb.y, gw, v.y);
                    v.z = fmaf(bb.z, gw, v.z); v.w = fmaf(bb.w, gw, v.w);
                }
                sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                X[k * (CN_W / 4) + (e4 & 1) * (CN_W / 8) + (e4 >> 1)] = make_float4(v.x * g[j].x, v.y * g[j].y, v.z * g[j].z, v.w * g[j].w);
            }
            if (ss) {
                const float s = warp_sum(sq);
                if (lane == 0) part[k * WARPS + warp] = s;
            }
        }
    }
    __syncthreads();
    if (ss && tid < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[tid * WARPS + w];
        cns[tid * CN_HS + hs] = s;
    }
}
// Warp w: rows 4 w .. 4 w + 3 against every token, lane L taking chunks L + 32 q, q ascending (one scale per chunk's dot
// product); the sums of all (row, token) pairs reduced 16 at a time.
template <class HS, int T>
__device__ void cn_dot(const CnRows& w, int tid, const char* smem, uint64_t* bars, unsigned ph, float* cnp) {
    constexpr int CN_W = CN_W_S<HS>, CN_SB = CN_SB_S<HS>, CN_ROWS = CN_ROWS_S<HS>;
    const int warp = tid >> 5, lane = tid & 31;
    if (4 * warp >= w.nrows) return;
#if HC_BULK
    mbar_wait(&bars[warp], ph);
#else
    hc_cp_wait();   // the warp's own copies (cn_issue_cp)
    __syncwarp();
#endif
    const int soff = CN_WB_ST<HS, T> + warp * CN_SWT;
    const float4* X = reinterpret_cast<const float4*>(smem + CN_XOFF_ST<HS, T>);
    float acc[4 * T];
#pragma unroll
    for (int i = 0; i < 4 * T; ++i) acc[i] = 0.0f;
#pragma unroll 1
    for (int q = 0; q < CN_W / 256; ++q) {
        const int j = lane + 32 * q;
        float4 x0[T], x1[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            x0[k] = X[k * (CN_W / 4) + j];
            x1[k] = X[k * (CN_W / 4) + CN_W / 8 + j];
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = 4 * warp + r;
            const uint2 wq = *reinterpret_cast<const uint2*>(smem + row * CN_W + j * 8);
            const float4 w0 = i8x4_f(wq.x), w1 = i8x4_f(wq.y);
            const float sc = h2f(reinterpret_cast<const uint16_t*>(smem + soff + r * CN_SB)[j >> 2]);
#pragma unroll
            for (int k = 0; k < T; ++k) acc[r * T + k] = fmaf(sc, dot8ff(w0, w1, x0[k], x1[k]), acc[r * T + k]);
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
            cnp[((size_t) k * CN_HS + w.hs) * CN_ROWS + w.row0 + 4 * warp + r] = s;
        }
    }
}
// An up item's lo (into lo_s, row stride ls) and rs (into rs_s) from the down items' sums; `out`: also the read's lo, rs
// and inject outputs.  lbar non-null: cnp and cns are a copy in shared memory that completes on lbar (phase lph); on
// compute capability 8.9 the copy is complete before the call (the caller's wait and barrier) and lbar only says so.
template <class HS, int T, bool DBG>
__device__ void cn_lo(const HcFusedArgs& a, const float* cnp, const float* cns, int tid, float* lo_s, int ls,
                      float* rs_s, bool out, unsigned long long* dbg, int b, uint64_t* lbar, unsigned lph) {
    constexpr int LR = HS::LR, CN_ROWS = CN_ROWS_S<HS>;
    constexpr int NI = (T * LR + THREADS - 1) / THREADS;
    const bool sm = lbar != nullptr;
    const auto ld = [sm](const float* q) { return sm ? *q : __ldcg(q); };
#if HC_BULK
    if (sm) mbar_wait(lbar, lph);
#endif
    if constexpr (T <= 8) {
        float ps[NI][HC];
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int idx = tid + THREADS * i, k = idx / LR, row = idx - k * LR;
#pragma unroll
            for (int c = 0; c < HC; ++c)
                ps[i][c] = idx < T * LR ? ld(cnp + ((size_t) k * CN_HS + 2 * c) * CN_ROWS + row) +
                                              ld(cnp + ((size_t) k * CN_HS + 2 * c + 1) * CN_ROWS + row)
                                        : 0.0f;
        }
        if (tid < T * HC) {
            const int k = tid / HC, c = tid - k * HC;
            const float s = ld(cns + k * CN_HS + 2 * c) + ld(cns + k * CN_HS + 2 * c + 1);
            rs_s[tid] = rsqrtf(s / (float) HS::N + a.eps);
        }
        __syncthreads();
        stamp<DBG>(dbg, b, 12, tid);
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int idx = tid + THREADS * i, k = idx / LR, row = idx - k * LR;
            if (idx >= T * LR) continue;
            float v = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) v = fmaf(rs_s[k * HC + c], ps[i][c], v);
            const float x = v / (float) HC;
            const float l = x / (1.0f + __expf(-x));
            lo_s[k * ls + row] = l;
            if (out) a.lo[idx] = l;
        }
    } else {
        if (tid < T * HC) {
            const int k = tid / HC, c = tid - k * HC;
            const float s = ld(cns + k * CN_HS + 2 * c) + ld(cns + k * CN_HS + 2 * c + 1);
            rs_s[tid] = rsqrtf(s / (float) HS::N + a.eps);
        }
        __syncthreads();
        stamp<DBG>(dbg, b, 12, tid);
#pragma unroll 1
        for (int i = 0; i < NI; ++i) {
            const int idx = tid + THREADS * i, k = idx / LR, row = idx - k * LR;
            if (idx >= T * LR) continue;
            float v = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c)
                v = fmaf(rs_s[k * HC + c],
                         ld(cnp + ((size_t) k * CN_HS + 2 * c) * CN_ROWS + row) +
                             ld(cnp + ((size_t) k * CN_HS + 2 * c + 1) * CN_ROWS + row),
                         v);
            const float x = v / (float) HC;
            const float l = x / (1.0f + __expf(-x));
            lo_s[k * ls + row] = l;
            if (out) a.lo[idx] = l;
        }
    }
    stamp<DBG>(dbg, b, 14, tid);
    if (out && tid < T * HC) {
        a.rs[tid] = rs_s[tid];
        if (a.inject_out != nullptr && a.q_inject != nullptr) {
            const int k = tid / HC, r = tid - k * HC;
            float v = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c)
                v = fmaf(rs_s[k * HC + c], ld(cnp + ((size_t) k * CN_HS + 2 * c) * CN_ROWS + LR + r) +
                                               ld(cnp + ((size_t) k * CN_HS + 2 * c + 1) * CN_ROWS + LR + r), v);
            a.inject_out[tid] = v;
        }
    }
}


// The up CTA u of nu: columns [c0, c0 + nc) of every stream (nc <= UPCM_SL); its slice of w_up as 8-bit rows in
// shared memory.
struct UpSlice {
    int c0, nc;
};
template <class HS>
__device__ __forceinline__ UpSlice up_slice(int u, int nu) {
    const int c0 = u * HS::N / nu, c1 = (u + 1) * HS::N / nu;
    return {c0, c1 - c0};
}
template <class HS> constexpr int SU8_S = ((HS::LR / G8) + 7) & ~7;   // f16 per up row's scales (hc8_make's srow)
constexpr int UPG = 4;
template <class HS> constexpr int UPGB8_S = UPG * HS::LR + 16;   // 8-bit rows in groups of UPG, 16 bytes after each group
template <class HS> constexpr int LOS_S = HS::LR + 8;   // eight tokens' rows of one k-step on distinct banks per half-warp
template <class HS> constexpr int NG8_S = HS::LR / G8;  // scale groups per up row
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
template <class HS> constexpr int UPCM_S = (HS::LR / 16) * UPCM_CH;   // the slice's bytes
template <class HS>
__device__ __forceinline__ int up_w8_bytes(int nc) {
    return nc * UPGB8_S<HS> > UPCM_S<HS> ? nc * UPGB8_S<HS> : UPCM_S<HS>;
}
template <class HS>
__device__ __forceinline__ UpSmem up_smem(char* smem, int nc, int T) {
    UpSmem u;
    u.lo = reinterpret_cast<float*>(smem + (size_t) up_w8_bytes<HS>(nc));
    u.rp = u.lo + T * LOS_S<HS>;
    u.px = u.rp + T * HC * nc;
    u.g = u.px + T * HC * nc;
    {   // aligned up to 128 bytes by an offset from u.g: a pointer made of the rounded number would be a generic one,
        // and every access through it too (include/basalt/kernels/global_ptr.cuh); the same address
        char* const p = reinterpret_cast<char*>(u.g + T * HC * nc);
        u.sc = reinterpret_cast<uint16_t*>(p + ((128u - (unsigned) (reinterpret_cast<uintptr_t>(p) & 127u)) & 127u));
    }
    return u;
}
// Shared memory bytes an up item of nc columns uses (the slice's area, then UpSmem without the scales).
template <class HS, int T>
__device__ __forceinline__ int up_smem_bytes(int nc) {
    return 128 + 4 * UPCM_SL * SU8_S<HS> * 2 + up_w8_bytes<HS>(nc) + (T * LOS_S<HS> + 3 * T * HC * nc) * 4;
}

// Thread 0: the slice's 8-bit rows (32 slots per stream from column c0; slots past the slice hold other columns or
// zeros) and their scales in up_smem's chunk layout, completing on bar.
template <class HS>
__device__ void hc_up_tma(UpSlice sl, char* smem, uint16_t* sc, const CUtensorMap* tm, uint64_t* bar) {
    mbar_expect_tx(bar, UPCM_S<HS> + HC * UPCM_SL * SU8_S<HS> * 2);
    tma_4d(smem, &tm[0], 0, sl.c0, 0, 0, bar);
    tma_3d(sc, &tm[1], 0, sl.c0, 0, bar);
}
// Compute capability 8.9, every thread: the same slice by cp.async (zeros for the slots past the matrix's last column,
// as the tensor copy fills them).
template <class HS>
__device__ void hc_up_copy(const HcFusedArgs& a, UpSlice sl, int tid, char* smem, uint16_t* sc) {
    constexpr int SU8 = SU8_S<HS>;
    constexpr int KC = HS::LR / 16;    // 16-byte k-chunks of a row
    constexpr int SC8 = SU8 / 8;       // 16-byte chunks of a row's scales
    constexpr int NQ = HC * UPCM_SL * KC, NS = HC * UPCM_SL * SC8;
    for (int v = tid; v < NQ; v += THREADS) {
        const int kc = v % KC, t = v / KC, slot = t % UPCM_SL, c = t / UPCM_SL, col = sl.c0 + slot;
        void* const dst = smem + kc * UPCM_CH + 16 * (c * UPCM_SL + slot);
        if (col < HS::N) hc_cp16(dst, a.q_up + ((size_t) (c * HS::N + col)) * HS::LR + 16 * kc);
        else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
    for (int v = tid; v < NS; v += THREADS) {
        const int kc = v % SC8, t = v / SC8, slot = t % UPCM_SL, c = t / UPCM_SL, col = sl.c0 + slot;
        void* const dst = sc + (size_t) (c * UPCM_SL + slot) * SU8 + kc * 8;
        if (col < HS::N) hc_cp16(dst, a.s_up + ((size_t) (c * HS::N + col)) * SU8 + kc * 8);
        else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
    hc_cp_commit();
}

// Before the down items are done: R' for the slice and R' * w_norm.
template <class HS, int T>
__device__ void hc_up_pre(const HcFusedArgs& a, UpSlice sl, int tid, char* smem) {
    const int nc = sl.nc;
    const UpSmem u = up_smem<HS>(smem, nc, T);
    for (int idx = tid; idx < T * HC * nc; idx += THREADS) {
        const int k = idx / (HC * nc), rem = idx - k * HC * nc, c = rem / nc, dd = rem - c * nc;
        const int i = c * HS::N + sl.c0 + dd;
        float rv = a.R[(size_t) k * HS::D + i];
        if (a.apply) rv = fmaf(a.bo_prev[(size_t) k * HS::N + sl.c0 + dd], 2.0f * sigmoidf_(a.inj_prev[k * HC + c] / (float) HC), rv);
        u.rp[idx] = rv;
        u.px[idx] = rv * a.w_norm[i];
    }
}

// R' of the slice to the read's R.
template <class HS, int T>
__device__ void hc_up_rout(const HcFusedArgs& a, UpSlice sl, int tid, char* smem) {
    const int nc = sl.nc, c0 = sl.c0;
    const UpSmem u = up_smem<HS>(smem, nc, T);
    for (int idx = tid; idx < T * HC * nc; idx += THREADS) {
        const int k = idx / (HC * nc), rem = idx - k * HC * nc, c = rem / nc, dd = rem - c * nc;
        a.R_out[(size_t) k * HS::D + c * HS::N + c0 + dd] = u.rp[idx];
    }
}
// Optional mean over streams of R' for the slice, when a target tap layer begins.
template <class HS, int T>
__device__ void hc_up_tap(const HcFusedArgs& a, UpSlice sl, int tid, char* smem) {
    const int nc = sl.nc, c0 = sl.c0;
    const UpSmem u = up_smem<HS>(smem, nc, T);
    for (int idx = tid; idx < T * nc; idx += THREADS) {
        const int k = idx / nc, dd = idx - k * nc;
        const float* p = u.rp + (k * HC) * nc + dd;
        a.tap_mean[(size_t) k * HS::N + c0 + dd] = 0.25f * ((p[0] + p[nc]) + (p[2 * nc] + p[3 * nc]));
    }
}
// The 8-bit up rows on tensor cores: one ldmatrix.x4 of int8 rows covers a whole scale group (32 values) of the tile's
// 16 rows, thread (g, t4) holding bytes 4 t4..4 t4 + 3 of each 16-value half.  Those become f16 pairs (exact), the
// mma's k order permuted alike in A and B: the pair (4 t4, 4 t4 + 1) as k (2 t4, 2 t4 + 1), (4 t4 + 2, 4 t4 + 3) as
// (2 t4 + 8, 2 t4 + 9), so a token's lo loads as one float4 per half.  lo is split into f16 hi + lo parts; each
// group's sums are scaled by their row's scale into the fp32 total.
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
template <class HS, int T, bool DBG>
__device__ void hc_up_main_mma8(const HcFusedArgs& a, UpSlice sl, int tid, char* smem, unsigned long long* dbg, int b,
                                const float* cnp, const float* cns, bool out, uint64_t* lbar, unsigned lph) {
    static_assert(T <= MAXT, "at most MAXT tokens");
    constexpr int LOS = LOS_S<HS>, SU8 = SU8_S<HS>, NG8 = NG8_S<HS>;
    const int lane = tid & 31, warp = tid >> 5, nc = sl.nc, c0 = sl.c0, g = lane >> 2, t4 = lane & 3;
    const UpSmem u = up_smem<HS>(smem, nc, T);
    __shared__ float s_rsv8[MAXT * HC];
    cn_lo<HS, T, DBG>(a, cnp, cns, tid, u.lo, LOS, s_rsv8, out, dbg, b, lbar, lph);
    if (a.apply) hc_up_rout<HS, T>(a, sl, tid, smem);
    if (a.tap_mean != nullptr) hc_up_tap<HS, T>(a, sl, tid, smem);
    __syncthreads();
    stamp<DBG>(dbg, b, 9, tid);
    constexpr int ks = 2 * UPCM_CH;   // bytes per k-step
    const unsigned addr = smem_u32(smem + (lane >> 4) * UPCM_CH + (16 * warp + (lane & 15)) * 16);
    const uint16_t* sc0 = u.sc + (16 * warp + g) * SU8;
    const uint16_t* sc1 = u.sc + (16 * warp + g + 8) * SU8;
#pragma unroll 1
    for (int c_base = 0; c_base < T; c_base += 8) {
        float rsr[2][HC];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int c = 0; c < HC; ++c) rsr[j][c] = c_base + 2 * t4 + j < T ? s_rsv8[(c_base + 2 * t4 + j) * HC + c] : 0.0f;
        const int gk = c_base + g;
        const float* lb = u.lo + (gk < T ? gk : 0) * LOS + 4 * t4;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < NG8; ++s) {
            uint32_t q[4];
#if HC_BULK
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(addr + s * ks));
#else   // the load stays behind the copy wait and the barrier that publish the slice
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(addr + s * ks) : "memory");
#endif
            float gh[4] = {0.f, 0.f, 0.f, 0.f}, gl[4] = {0.f, 0.f, 0.f, 0.f};   // the group's hi and lo chains
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t af[4] = {i8x2_h2<false>(q[2 * h]), i8x2_h2<false>(q[2 * h + 1]), i8x2_h2<true>(q[2 * h]),
                                        i8x2_h2<true>(q[2 * h + 1])};
                float4 x = *reinterpret_cast<const float4*>(lb + 32 * s + 16 * h);
                if (gk >= T) x = make_float4(0.f, 0.f, 0.f, 0.f);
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
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = c_base + 2 * t4 + (j & 1);
            const int slot = 16 * warp + g + 8 * (j >> 1), c = slot / UPCM_SL, dd = slot - c * UPCM_SL;
            if (dd >= nc || k >= T) continue;
            const int idx = (k * HC + c) * nc + dd;
            float rsc = rsr[j & 1][0];
#pragma unroll
            for (int cc = 1; cc < HC; ++cc) rsc = c == cc ? rsr[j & 1][cc] : rsc;
            const float x = u.px[idx] * rsc;
            u.g[idx] = x * sigmoidf_(acc[j]);
        }
    }
    __syncthreads();
    stamp<DBG>(dbg, b, 4, tid);
    const bool q8i = up_q8_inline(a, c0, nc);   // a warp's 32 values are one q8_1 block of one token
    for (int i = tid; i < T * nc; i += THREADS) {
        const int k = i / nc, col = i - k * nc;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += u.g[(k * HC + c) * nc + col];
        a.mixed[(size_t) k * HS::N + c0 + col] = s / (float) HC;
        if (q8i) hc_q8_1_store_native(s / (float) HC, static_cast<HcQ81*>(a.xq), k * (HS::N / 32) + c0 / 32, tid & 31);
    }
    stamp<DBG>(dbg, b, 5, tid);
}

// warp_sum16 with the flush-to-zero adds of a fast-math build (mmvf_warp_sum)
__device__ __forceinline__ float warp_sum16_ftz(float (&v)[16], int lane) {
#pragma unroll
    for (int o = 16, n = 8; o >= 2; o >>= 1, n >>= 1) {
        const bool h = (lane & o) != 0;
#pragma unroll
        for (int j = 0; j < n; ++j) {
            const float keep = h ? v[j + n] : v[j], send = h ? v[j] : v[j + n];
            v[j] = add_ftz(keep, __shfl_xor_sync(0xffffffffu, send, o));
        }
    }
    return add_ftz(v[0], __shfl_xor_sync(0xffffffffu, v[0], 1));
}

// Router rows [e0, e1) (at most RT_MAX_ROWS, their weights at wsm): bf16_f32_mmvf_multi_kernel<256, *>'s per-row
// order - thread t's pairs t + 256 j, two ordered FMAs each, the warp's xor tree, then the tree over the 8 warp sums
// and 24 zeros - for every row and token at once; the xor trees run 16 values at a time (warp_sum16_ftz).
// `sh`: one row more at wsm, the shared expert's gate input, whose dot gives gate_sh (shared_expert_multi's sigmoid).
template <class HS, int T, int RMAX = RT_MAX_ROWS_S<HS>>
__device__ void hc_router_rows(const HcFusedArgs& a, const uint16_t* wsm, int e0, int e1, int tid,
                               float* partials /* [RMAX * T][WARPS] */, unsigned long long* lg64, unsigned tag,
                               bool sh) {
    const int lane = tid & 31, warp = tid >> 5, ne = e1 - e0, nr = ne + (sh ? 1 : 0);
    constexpr int PAIRS = HS::N / 2 / THREADS;
    constexpr int TG = T < 4 ? T : 4;        // tokens per pass
    constexpr int NV = RMAX * TG;            // values per lane per pass (28 at most: two rounds of 16)
    constexpr int ROUNDS = (NV + 15) / 16;
    static_assert(NV <= 32, "two rounds at most");
    constexpr int TP = T <= 8 ? ((T + TG - 1) / TG * TG) : TG;
    float2 xa[TP][PAIRS];
    if constexpr (T <= 8) {
#pragma unroll
        for (int q = 0; q < TP; ++q)
#pragma unroll
            for (int j = 0; j < PAIRS; ++j)
                xa[q][j] = q < T ? __ldcg(reinterpret_cast<const float2*>(a.mixed + (size_t) q * HS::N) + tid + THREADS * j)
                                 : make_float2(0.f, 0.f);
    }
#pragma unroll 1
    for (int k0 = 0; k0 < T; k0 += TG) {
        if constexpr (T > 8) {
#pragma unroll
            for (int q = 0; q < TG; ++q)
#pragma unroll
                for (int j = 0; j < PAIRS; ++j)
                    xa[q][j] = k0 + q < T ? __ldcg(reinterpret_cast<const float2*>(a.mixed + (size_t) (k0 + q) * HS::N) + tid + THREADS * j)
                                          : make_float2(0.f, 0.f);
        }
        float acc[32];
#pragma unroll
        for (int e = 0; e < RMAX; ++e) {
            uint32_t wr[PAIRS];
#pragma unroll
            for (int j = 0; j < PAIRS; ++j)
                wr[j] = e < nr ? reinterpret_cast<const uint32_t*>(wsm + (size_t) e * HS::N)[tid + THREADS * j] : 0u;
#pragma unroll
            for (int q = 0; q < TG; ++q) {
                float s = 0.0f;
                const int qi = T <= 8 ? k0 + q : q;
#pragma unroll
                for (int j = 0; j < PAIRS; ++j) {
                    const float w0 = __uint_as_float(wr[j] << 16), w1 = __uint_as_float(wr[j] & 0xffff0000u);
                    s = fma_ftz(w0, xa[qi][j].x, s);
                    s = fma_ftz(w1, xa[qi][j].y, s);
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
                    a.logits[(size_t) (k0 + q) * HS::NE + e0 + e] = sum;
                    st_tagged(lg64 + (size_t) (k0 + q) * HS::NE + e0 + e, sum, tag);
                } else if ((lane & 1) == 0 && m < NV && e == ne && sh && k0 + q < T) {
                    a.gate_sh[k0 + q] = __fdividef(1.0f, 1.0f + __expf(-sum));
                }
            }
        }
        __syncthreads();
    }
}

// native_router.cu `route` for token k, on one warp, selecting by candidates instead of KT argmax passes.  The KT
// passes pick, in order, the largest p with ties to the lower expert - a total order - so the same KT come out of:
// theta = the KT-th largest of the 32 lane maxima (every expert of the top KT is at least theta), then every expert
// at least theta ranked by counting.  `cand` is shared memory for 2 * NE + 2 * KT words.
// `tg` non-null: the logits come as tagged data (settled on `tag`) instead of plain floats from `logits`.
template <class HS, bool DBG>
__device__ void hc_top10(const float* logits, int32_t* ids, float* weights, int lane, uint32_t* cand,
                         unsigned long long* dbg, int b, const unsigned long long* tg, unsigned tag) {
    constexpr int REG = HS::NE / 32, KT = HS::KT, NE = HS::NE;
    float values[REG];
    if (tg != nullptr) {
        unsigned long long w[REG];
#pragma unroll
        for (int i = 0; i < REG; ++i) w[i] = ld_tagged_raw(tg + lane + i * 32);
        tagged_settle(w, tag, [&](int i) { return tg + lane + i * 32; });
#pragma unroll
        for (int i = 0; i < REG; ++i) values[i] = __uint_as_float((unsigned) w[i]);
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
        const float ov = __shfl_sync(0xffffffffu, bv, m);
        const int oe = __shfl_sync(0xffffffffu, be, m);
        rank += before(ov, oe, bv, be) ? 1 : 0;
    }
    const unsigned at9 = __ballot_sync(0xffffffffu, rank == KT - 1);
    const int src = __ffs(at9) - 1;
    const float tv = __shfl_sync(0xffffffffu, bv, src);
    const int te = __shfl_sync(0xffffffffu, be, src);
    // the candidates (not before theta is false), compacted into shared memory as (value bits, expert)
    unsigned mine = 0;
#pragma unroll
    for (int i = 0; i < REG; ++i)
        if (!before(tv, te, values[i], lane + 32 * i)) mine |= 1u << i;
    const int cnt = __popc(mine);
    int off = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, off, o);
        if (lane >= o) off += y;
    }
    const int total = __shfl_sync(0xffffffffu, off, 31);
    off -= cnt;
#pragma unroll
    for (int i = 0; i < REG; ++i)
        if (mine >> i & 1u) {
            cand[2 * off] = __float_as_uint(values[i]);
            cand[2 * off + 1] = (uint32_t) (lane + 32 * i);
            ++off;
        }
    __syncwarp();
    stamp<DBG>(dbg, b, 13, lane);
    // rank every candidate; ranks 0..KT-1 are the selection in order
    float* top_v = reinterpret_cast<float*>(cand + 2 * NE);
    int* top_e = reinterpret_cast<int*>(cand + 2 * NE + KT);
    for (int c = lane; c < total; c += 32) {
        const float v = __uint_as_float(cand[2 * c]);
        const int e = (int) cand[2 * c + 1];
        int r = 0;
        for (int d = 0; d < total; ++d) r += before(__uint_as_float(cand[2 * d]), (int) cand[2 * d + 1], v, e) ? 1 : 0;
        if (r < KT) { top_v[r] = v; top_e[r] = e; }
    }
    __syncwarp();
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

// One copy of the top-k's code for the item and its dry run, so the dry run loads the code the item runs.
template <class HS, bool DBG>
__device__ __noinline__ void hc_top10_item(const float* logits, int32_t* ids, float* weights, int lane, uint32_t* cand,
                                           unsigned long long* dbg, int b, const unsigned long long* tg,
                                           unsigned tag) {
    hc_top10<HS, DBG>(logits, ids, weights, lane, cand, dbg, b, tg, tag);
}

// ---------------------------------------------------------------- the kernel
// The read is a queue of work items in dependency order: the down items, the up slices, the router rows, the top-k.
// A CTA claims one item at a time (in claim order) and waits only on items before its own, all of them claimed by
// running CTAs, so the read finishes however few of its CTAs are resident.  The down items form R' and x of their
// half-stream themselves and wait on nothing; the up slices wait on the down items, the router rows on the up slices,
// and the top-k item reads the tagged logits as they land.
template <class HS, int T>
struct Items {
    int nu, up, rt, t10, end;
    __device__ Items(int nb, int nu_, bool router) {
        constexpr int ND = CN_ND_ST<HS, T>, MIN_NU = CN_MIN_NU_S<HS>;
        nu = nu_ > 0 ? nu_ : (nb - ND > MIN_NU ? nb - ND : MIN_NU);   // CTAs claim several items when the grid is smaller
        up = ND;
        rt = up + nu;
        t10 = rt + (router ? HS::NRT : 0);
        end = t10 + (router ? 1 : 0);
    }
};

template <class HS> constexpr int CAND_WORDS_S = 2 * HS::NE + 2 * HS::KT;   // hc_top10's shared memory per warp

template <class HS, int T, bool DBG>
__global__ void __launch_bounds__(THREADS, 1) hc_fused_kernel(const __grid_constant__ HcLaunch L) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int CN_ROWS = CN_ROWS_S<HS>, RT_MAX_ROWS = RT_MAX_ROWS_S<HS>, CAND_WORDS = CAND_WORDS_S<HS>;
    extern __shared__ __align__(128) char smem[];
#if HC_BULK
    __shared__ __align__(8) uint64_t bars[2];   // the up slice's copy, the router rows
    __shared__ __align__(8) uint64_t dbars[WARPS];   // the down items' rows, per warp
    __shared__ __align__(8) uint64_t lbar;   // an up item's copy of the down items' sums
#endif
    __shared__ float s_ssp[MAXT * WARPS];   // the sums of squares per (token, warp)
    __shared__ int s_item;
    __shared__ unsigned s_tag;
    const HcFusedArgs& a = L.a;
    const int b = blockIdx.x, tid = threadIdx.x, nb = L.nb;
    unsigned long long* dbg = L.dbg;
    HcSync* sy = &g_hc_sync[L.slot];
    const Items<HS, T> it(nb, L.nu, a.w_router != nullptr);
    stamp<DBG>(dbg, b, 0, tid);
    if (tid == 0) {
#if HC_BULK
        mbar_init(&bars[0], 1);
        mbar_init(&bars[1], 1);
        for (int p = 0; p < WARPS; ++p) mbar_init(&dbars[p], 1);
        mbar_init(&lbar, 1);
#endif
        s_item = (int) atomicAdd(&sy->q.v, 1u);
        s_tag = *reinterpret_cast<const volatile unsigned*>(&sy->epoch.v) + 1u;   // the read's tag: its counter set's use count
    }
    __syncthreads();
    int item = s_item;
    const unsigned tag = s_tag;
    bool staged = false;   // the first down item's rows were requested before the wait
#if HC_BULK
    bool cn_bars = false;  // the staged item uses dbars
#endif
    unsigned qpeek = 0;    // an up item: the queue's claim count seen while it runs
#if HC_BULK
    const CUtensorMap* const tms = reinterpret_cast<const CUtensorMap*>(L.tm);
#endif
    if (item < it.up) {    // the item's weights do not depend on the previous kernel
#if HC_BULK
        cn_bars = cn_issue<HS, T>(a, item, tid, smem, dbars, tms);
#else
        cn_issue_cp<HS, T>(a, item, tid, smem);
#endif
        staged = true;
    }
    if (L.early) pdl_launch_dependents();
    pdl_wait();
    stamp<DBG>(dbg, b, 1, tid);
#if HC_BULK
    unsigned up_ph = 0, rt_ph = 0, dn_ph = 0, lo_ph = 0;
#endif
    while (item < it.end) {
        if (item < it.up) {
            const int d = item;
            if constexpr (DBG) if (tid == 0) dbg[b * 16 + 15] = 1;
#if HC_BULK
            if (!staged) cn_bars = cn_issue<HS, T>(a, d, tid, smem, dbars, tms);
#else
            if (!staged) cn_issue_cp<HS, T>(a, d, tid, smem);
#endif
            const CnRows w = cn_rows<HS, T>(a, d);
            if (w.q != nullptr) {
                cn_x<HS, T>(a, w.hs, tid, smem, s_ssp, L.cns, d < CN_HS);
                stamp<DBG>(dbg, b, 2, tid);
#if HC_BULK
                cn_dot<HS, T>(w, tid, smem, dbars, dn_ph, L.cnp);
#else
                cn_dot<HS, T>(w, tid, smem, nullptr, 0u, L.cnp);
#endif
            }
#if HC_BULK
            if (cn_bars) dn_ph ^= 1u;
#endif
            cta_signal(&sy->down.v, tid);
            stamp<DBG>(dbg, b, 3, tid);
        } else if (item < it.rt) {
            const UpSlice sl = up_slice<HS>(item - it.up, it.nu);
            if constexpr (DBG) if (tid == 0) dbg[b * 16 + 15] = 2;
            uint16_t* const sc8 = up_smem<HS>(smem, sl.nc, T).sc;
#if HC_BULK
            if (tid == 0) hc_up_tma<HS>(sl, smem, sc8, &tms[4], &bars[0]);   // ahead of R'
#else
            hc_up_copy<HS>(a, sl, tid, smem, sc8);   // ahead of R'
#endif
            hc_up_pre<HS, T>(a, sl, tid, smem);
            // the down items' sums by two bulk copies once they are done (after the slice's shared memory)
            const int lst_off = (((up_smem_bytes<HS, T>(sl.nc) + 15) & ~15) + 127) & ~127;
            const unsigned lst_p = (unsigned) (T * CN_HS * CN_ROWS * 4), lst_s = (unsigned) (T * CN_HS * 4);
            const bool lst = lst_off + (int) (lst_p + lst_s) <= SMEM;
            float* const lsm = reinterpret_cast<float*>(smem + lst_off);
            if (tid == 0) qpeek = *reinterpret_cast<const volatile unsigned*>(&sy->q.v);
#if HC_BULK
            if (tid == 0) {
                while (ld_acquire(&sy->down.v) < (unsigned) it.up) {}
                stamp<DBG>(dbg, b, 11, 0);
                if (lst) {
                    asm volatile("fence.proxy.async;" ::: "memory");
                    mbar_expect_tx(&lbar, lst_p + lst_s);
                    bulk_g2s(lsm, L.cnp, lst_p, &lbar);
                    bulk_g2s(lsm + T * CN_HS * CN_ROWS, L.cns, lst_s, &lbar);
                }
            }
            mbar_wait(&bars[0], up_ph);
            stamp<DBG>(dbg, b, 10, tid);
            up_ph ^= 1u;
#else
            if (lst) {   // once the down items are done, every thread copies a share of their sums
                cta_wait(&sy->down.v, (unsigned) it.up, tid, false);
                stamp<DBG>(dbg, b, 11, tid);
                const int nch = (int) ((lst_p + lst_s) / 16);
                for (int v = tid; v < nch; v += THREADS) {
                    const unsigned o = (unsigned) v * 16;
                    hc_cp16(reinterpret_cast<char*>(lsm) + o, o < lst_p ? reinterpret_cast<const char*>(L.cnp) + o
                                                                         : reinterpret_cast<const char*>(L.cns) + (o - lst_p));
                }
                hc_cp_commit();
            } else if (tid == 0) {
                while (ld_acquire(&sy->down.v) < (unsigned) it.up) {}
                stamp<DBG>(dbg, b, 11, 0);
            }
            hc_cp_wait();   // the slice, and the sums
            stamp<DBG>(dbg, b, 10, tid);
#endif
            __syncthreads();
            stamp<DBG>(dbg, b, 2, tid);
#if HC_BULK
            hc_up_main_mma8<HS, T, DBG>(a, sl, tid, smem, dbg, b, lst ? lsm : L.cnp, lst ? lsm + T * CN_HS * CN_ROWS : L.cns,
                                        item == it.up, lst ? &lbar : nullptr, lo_ph);
            if (lst) lo_ph ^= 1u;
#else   // non-null: the sums are the copy in shared memory, complete at the barrier above
            hc_up_main_mma8<HS, T, DBG>(a, sl, tid, smem, dbg, b, lst ? lsm : L.cnp, lst ? lsm + T * CN_HS * CN_ROWS : L.cns,
                                        item == it.up, lst ? reinterpret_cast<uint64_t*>(lsm) : nullptr, 0u);
#endif
            if (a.xq != nullptr && a.w_router == nullptr && !up_q8_inline(a, sl.c0, sl.nc))
                hc_up_q8<HS, T>(a, sl.c0, sl.nc, tid, g_hc_q8cnt[L.slot]);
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
            // the top-k once every router row has stored its logits: warp k takes token k
            if constexpr (DBG) if (tid == 0) dbg[b * 16 + 15] = 3;
            {   // a down CTA may claim the item: its code once on fixed logits while the router runs
                const int warp = tid >> 5;
                if (warp >= 1 && warp <= 3)
                    hc_top10_item<HS, DBG>(L.t10_dummy, reinterpret_cast<int32_t*>(L.t10_scratch + (size_t) b * 2 * HS::KT),
                                           L.t10_scratch + (size_t) b * 2 * HS::KT + HS::KT, tid & 31,
                                           reinterpret_cast<uint32_t*>(smem) + (warp - 1) * CAND_WORDS, nullptr, b, nullptr, 0);
                __syncthreads();
            }
            stamp<DBG>(dbg, b, 8, tid);
            const int warp = tid >> 5;
            uint32_t* cand = reinterpret_cast<uint32_t*>(smem) + warp * CAND_WORDS;
            for (int k = warp; k < T; k += WARPS) {
                hc_top10_item<HS, DBG>(a.logits + (size_t) k * HS::NE, a.ids + (size_t) k * HS::KT,
                                       a.weights + (size_t) k * HS::KT, tid & 31, cand, k == 0 ? dbg : nullptr, b,
                                       L.lg64 + (size_t) k * HS::NE, tag);
                __syncwarp();
            }
            if (a.pub_ctr != nullptr) cta_signal(a.pub_ctr + 1, tid);   // the ids are out
            __syncthreads();
            stamp<DBG>(dbg, b, 6, tid);
        } else {
            const int r = item - it.rt, e0 = r * HS::NE / HS::NRT, e1 = (r + 1) * HS::NE / HS::NRT;
            const bool sh = r == 0 && a.w_gate_sh != nullptr;   // item 0's spare row: the shared expert's gate input
            char* const rt_p = smem + RT_MAX_ROWS * HS::N * 2;
#if HC_BULK
            if (tid == 0) {   // the rows into shared memory while the up slices run
                const unsigned bytes = (unsigned) (e1 - e0) * HS::N * 2;
                mbar_expect_tx(&bars[1], bytes + (sh ? HS::N * 2 : 0));
                bulk_g2s(smem, a.w_router + (size_t) e0 * HS::N, bytes, &bars[1]);
                if (sh) bulk_g2s(smem + bytes, a.w_gate_sh, HS::N * 2, &bars[1]);
            }
            cta_wait(&sy->up.v, (unsigned) it.nu, tid, false);
            mbar_wait(&bars[1], rt_ph);
            rt_ph ^= 1u;
#else
            {   // the rows into shared memory while the up slices run
                constexpr int RQ = HS::N * 2 / 16;   // 16-byte chunks of a row
                const int ne = e1 - e0;
                for (int v = tid; v < (ne + (sh ? 1 : 0)) * RQ; v += THREADS) {
                    const int rr = v / RQ, o = v - rr * RQ;
                    hc_cp16(smem + (size_t) rr * (HS::N * 2) + o * 16,
                            (rr < ne ? a.w_router + (size_t) (e0 + rr) * HS::N : a.w_gate_sh) + o * 8);
                }
                hc_cp_commit();
            }
            hc_cp_wait();
            cta_wait(&sy->up.v, (unsigned) it.nu, tid, false);   // its barrier also publishes the rows
#endif
            stamp<DBG>(dbg, b, 4, tid);
            hc_router_rows<HS, T>(a, reinterpret_cast<const uint16_t*>(smem), e0, e1, tid, reinterpret_cast<float*>(rt_p),
                                  L.lg64, tag, sh);
            stamp<DBG>(dbg, b, 5, tid);
            const int nq = T * (HS::N / 32), q0 = r * nq / HS::NRT, q1 = (r + 1) * nq / HS::NRT;
            if (a.xq != nullptr) {   // the item's share of mixed's q8_1 blocks, while the top-k runs
                for (int q = q0 + (tid >> 5); q < q1; q += WARPS)
                    hc_q8_1_store(__ldcg(a.mixed + (size_t) q * 32 + (tid & 31)), static_cast<HcQ81*>(a.xq), q, tid & 31);
                if (a.pub_ctr != nullptr) cta_signal(a.pub_ctr, tid);   // its share is out
            }
            if (a.xq_sh != nullptr)   // the same blocks for the shared expert, after the count
                for (int q = q0 + (tid >> 5); q < q1; q += WARPS)
                    hc_q8_1_store_native(__ldcg(a.mixed + (size_t) q * 32 + (tid & 31)), static_cast<HcQ81*>(a.xq_sh), q,
                                         tid & 31);
        }
        staged = false;
        __syncthreads();
        // every item already claimed (an up item saw as many claims as items): the next claim could only return past the end
        if (tid == 0) s_item = item >= it.up && item < it.rt && qpeek >= (unsigned) it.end ? it.end : (int) atomicAdd(&sy->q.v, 1u);
        __syncthreads();
        item = s_item;
    }

    // the next read's weights into L2, then the counters back to zero once every CTA is through
    if (tid == 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (a.pf[r] == nullptr || a.pf_bytes[r] < 16) continue;
            const size_t n16 = a.pf_bytes[r] / 16, lo16 = (size_t) b * n16 / nb, hi16 = (size_t) (b + 1) * n16 / nb;
#if HC_BULK
            if (hi16 > lo16) prefetch_l2((const char*) a.pf[r] + lo16 * 16, (hi16 - lo16) * 16);
#else
            if (hi16 > lo16) prefetch_l2_lines((const char*) a.pf[r] + lo16 * 16, (hi16 - lo16) * 16);
#endif
        }
    }
    stamp<DBG>(dbg, b, 7, tid);
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&sy->exit.v, 1u) == (unsigned) nb - 1) {
            sy->epoch.v += 1u; sy->q.v = 0; sy->down.v = 0; sy->up.v = 0; sy->exit.v = 0;
            __threadfence();
        }
    }
#else
    __trap();
#endif
}

#ifndef FZ_DEV_ONLY   // host side: another translation unit (the mid chain) takes only the device code
using KernelFn = void (*)(HcLaunch);
template <class HS> struct HcKernelTab;
template <> struct HcKernelTab<HcFlash> {
    static constexpr KernelFn fn[2][HcFlash::MAX_T] = {
        {hc_fused_kernel<HcFlash, 1, false>, hc_fused_kernel<HcFlash, 2, false>, hc_fused_kernel<HcFlash, 3, false>, hc_fused_kernel<HcFlash, 4, false>,
         hc_fused_kernel<HcFlash, 5, false>, hc_fused_kernel<HcFlash, 6, false>, hc_fused_kernel<HcFlash, 7, false>, hc_fused_kernel<HcFlash, 8, false>,
         hc_fused_kernel<HcFlash, 9, false>, hc_fused_kernel<HcFlash, 10, false>, hc_fused_kernel<HcFlash, 11, false>, hc_fused_kernel<HcFlash, 12, false>},
        {hc_fused_kernel<HcFlash, 1, true>, hc_fused_kernel<HcFlash, 2, true>, hc_fused_kernel<HcFlash, 3, true>, hc_fused_kernel<HcFlash, 4, true>,
         hc_fused_kernel<HcFlash, 5, true>, hc_fused_kernel<HcFlash, 6, true>, hc_fused_kernel<HcFlash, 7, true>, hc_fused_kernel<HcFlash, 8, true>,
         hc_fused_kernel<HcFlash, 9, true>, hc_fused_kernel<HcFlash, 10, true>, hc_fused_kernel<HcFlash, 11, true>, hc_fused_kernel<HcFlash, 12, true>}};
};
template <> struct HcKernelTab<HcA3b> {
    static constexpr KernelFn fn[2][HcA3b::MAX_T] = {
        {hc_fused_kernel<HcA3b, 1, false>, hc_fused_kernel<HcA3b, 2, false>, hc_fused_kernel<HcA3b, 3, false>, hc_fused_kernel<HcA3b, 4, false>,
         hc_fused_kernel<HcA3b, 5, false>, hc_fused_kernel<HcA3b, 6, false>, hc_fused_kernel<HcA3b, 7, false>, hc_fused_kernel<HcA3b, 8, false>,
         hc_fused_kernel<HcA3b, 9, false>, hc_fused_kernel<HcA3b, 10, false>, hc_fused_kernel<HcA3b, 11, false>, hc_fused_kernel<HcA3b, 12, false>,
         hc_fused_kernel<HcA3b, 13, false>, hc_fused_kernel<HcA3b, 14, false>, hc_fused_kernel<HcA3b, 15, false>, hc_fused_kernel<HcA3b, 16, false>},
        {hc_fused_kernel<HcA3b, 1, true>, hc_fused_kernel<HcA3b, 2, true>, hc_fused_kernel<HcA3b, 3, true>, hc_fused_kernel<HcA3b, 4, true>,
         hc_fused_kernel<HcA3b, 5, true>, hc_fused_kernel<HcA3b, 6, true>, hc_fused_kernel<HcA3b, 7, true>, hc_fused_kernel<HcA3b, 8, true>,
         hc_fused_kernel<HcA3b, 9, true>, hc_fused_kernel<HcA3b, 10, true>, hc_fused_kernel<HcA3b, 11, true>, hc_fused_kernel<HcA3b, 12, true>,
         hc_fused_kernel<HcA3b, 13, true>, hc_fused_kernel<HcA3b, 14, true>, hc_fused_kernel<HcA3b, 15, true>, hc_fused_kernel<HcA3b, 16, true>}};
};

unsigned long long* g_dbg = nullptr;
int g_slot = 0;
#endif
}  // namespace
#ifndef FZ_DEV_ONLY   // host side: another translation unit (the mid chain) takes only the device code

bool hc_fused_q8_rows_ok() { return true; }

unsigned hc_fused_pub_arrivals() {
    return basalt::models::qwen4exp::shape_index() == basalt::models::qwen4exp::kA3bShape
               ? (unsigned) HcA3b::NRT
               : (unsigned) HcFlash::NRT;
}

namespace {

bool shape_hc_ok() {
    const int si = basalt::models::qwen4exp::shape_index();
    return si == basalt::models::qwen4exp::kFlashShape || si == basalt::models::qwen4exp::kA3bShape;
}

struct DevInfo {
    std::atomic<bool> checked{false};
    bool ok = false;
    bool bulk = false;   // compute capability 12: the kernel's copies are tensor copies on the read's maps
    int sms = 0;
    float* t10 = nullptr;                 // [HcFlash::NE] fixed logits for dry run, then [sms][2 * HcFlash::KT] scratch
    unsigned long long* lg = nullptr;     // [NSLOT][MAXT][HcFlash::NE] tagged router logits (zero: no tag)
    float* cn = nullptr;                  // [NSLOT][CN_SLOT_MAX]
};
constexpr size_t CN_SLOT_FLASH = (size_t) CN_PART_S<HcFlash> + CN_SSN;
constexpr size_t CN_SLOT_A3B = (size_t) CN_PART_S<HcA3b> + CN_SSN;
constexpr size_t CN_SLOT_MAX = CN_SLOT_FLASH > CN_SLOT_A3B ? CN_SLOT_FLASH : CN_SLOT_A3B;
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
            d.bulk = major == 12;
            constexpr int MAX_NE = HcFlash::NE, MAX_KT = HcFlash::KT;
            d.ok = (major == 12 || (major == 8 && minor == 9)) && optin >= SMEM + 1024 &&
                   cudaMalloc((void**) &d.t10, ((size_t) MAX_NE + (size_t) sms * 2 * MAX_KT) * 4) == cudaSuccess &&
                   cudaMalloc((void**) &d.cn, (size_t) NSLOT * CN_SLOT_MAX * 4) == cudaSuccess &&
                   cudaMalloc((void**) &d.lg, (size_t) NSLOT * MAXT * MAX_NE * 8) == cudaSuccess &&
                   cudaMemset(d.lg, 0, (size_t) NSLOT * MAXT * MAX_NE * 8) == cudaSuccess;
            if (d.ok) {   // distinct logits with a few ties, so the dry run takes the usual path
                std::vector<float> f(MAX_NE);
                for (int e = 0; e < MAX_NE; ++e) f[e] = (float) (((e * 389) % MAX_NE) / 64.0 - 4.0 + (e % 97 == 0 ? 0.0 : 0.001));
                d.ok = basalt::core::device_copy(d.t10, f.data(), MAX_NE * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            }
            for (int t = 0; t < HcFlash::MAX_T && d.ok; ++t)
                d.ok = cudaFuncSetAttribute(HcKernelTab<HcFlash>::fn[0][t], cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess &&
                       cudaFuncSetAttribute(HcKernelTab<HcFlash>::fn[1][t], cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess;
            for (int t = 0; t < HcA3b::MAX_T && d.ok; ++t)
                d.ok = cudaFuncSetAttribute(HcKernelTab<HcA3b>::fn[0][t], cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess &&
                       cudaFuncSetAttribute(HcKernelTab<HcA3b>::fn[1][t], cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess;
            cudaGetLastError();
            d.checked.store(true, std::memory_order_release);
        }
    }
    return d;
}

// 8-bit copies: q = round(w / s) in [-127, 127], s = f16(absmax / 127) per G8 consecutive values of a row; a row's
// `gpr` scales start every `srow` f16 (a multiple of 8: 16-byte aligned runs).  `err` (optional): the sums of w^2
// and of the error^2.
__global__ void hc8_quant_kernel(const uint16_t* w, int64_t groups, int gpr, int srow, int8_t* q, uint16_t* sc,
                                 double* err) {
    const int64_t gi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    double e[2] = {0.0, 0.0};
    if (gi < groups) {
        float x[G8], amax = 0.0f;
        for (int i = 0; i < G8; ++i) {
            x[i] = __uint_as_float((uint32_t) w[gi * G8 + i] << 16);
            amax = fmaxf(amax, fabsf(x[i]));
        }
        const __half h = __float2half_rn(amax / 127.0f);
        const float s = __half2float(h);
        sc[gi / gpr * srow + gi % gpr] = __half_as_ushort(h);
        for (int i = 0; i < G8; ++i) {
            const float v = s > 0.0f ? fminf(fmaxf(rintf(x[i] / s), -127.0f), 127.0f) : 0.0f;
            q[gi * G8 + i] = (int8_t) v;
            e[0] += (double) x[i] * x[i];
            e[1] += (double) (v * s - x[i]) * (v * s - x[i]);
        }
    }
    if (err != nullptr)
        for (int k = 0; k < 2; ++k) {
            double v = e[k];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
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
    const int64_t i = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 8;   // 8 values, one scale group
    if (i >= n * cols) return;
    const int64_t r = row0 + i / cols;
    const int k = (int) (i % cols);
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

}  // namespace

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

bool hc_fused_supported() { return shape_hc_ok() && dev_info().ok; }
void hc_fused_init() { (void) dev_info(); }

void hc_fused_set_debug(unsigned long long* dbg) { g_dbg = dbg; }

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
template <class HS>
bool cn_maps(const HcFusedArgs& h, CUtensorMap* tm) {
    static std::mutex mu;
    static std::unordered_map<const void*, CnMaps> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(h.q_down);
    if (it == cache.end()) {
        CnMaps c{};
        constexpr int CN_W = CN_W_S<HS>, SU8 = SU8_S<HS>;
        constexpr auto U64 = CU_TENSOR_MAP_DATA_TYPE_UINT64, U16 = CU_TENSOR_MAP_DATA_TYPE_UINT16;
        c.ok = tmap_2d(&c.tm[0], h.q_down, U64, HS::D / 8, HS::LR, HS::D, CN_W / 8, 4) &&
               tmap_2d(&c.tm[1], h.s_down, U16, HS::D / G8, HS::LR, HS::D / G8 * 2, CN_W / G8, 4) &&
               (h.q_inject == nullptr || (tmap_2d(&c.tm[2], h.q_inject, U64, HS::D / 8, HC, HS::D, CN_W / 8, 4) &&
                                          tmap_2d(&c.tm[3], h.s_inject, U16, HS::D / G8, HC, HS::D / G8 * 2, CN_W / G8, 4)));
        // q_up [HC][N][LR] as (16 bytes, column, stream, k-chunk) -> hc_up_tma's chunk layout; s_up [HC][N][SU8]
        const cuuint64_t qd[4] = {2, HS::N, HC, HS::LR / 16}, qs[3] = {HS::LR, (cuuint64_t) HS::N * HS::LR, 16};
        const cuuint32_t qb[4] = {2, UPCM_SL, HC, HS::LR / 16};
        const cuuint64_t sd[3] = {SU8, HS::N, HC}, ss[2] = {SU8 * 2, (cuuint64_t) HS::N * SU8 * 2};
        const cuuint32_t sb[3] = {SU8, UPCM_SL, HC};
        c.ok = c.ok && tmap(&c.tm[4], h.q_up, U64, 4, qd, qs, qb) && tmap(&c.tm[5], h.s_up, U16, 3, sd, ss, sb);
        it = cache.emplace(h.q_down, c).first;
    }
    std::copy(it->second.tm, it->second.tm + 6, tm);
    return it->second.ok;
}


template <class HS>
static void hc_fused_read_tile(const HcFusedArgs& a, void* stream) {
    const DevInfo& d = dev_info();
    if (!d.ok || a.T < 1 || a.T > HS::MAX_T || !a.R || !a.R_out || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs ||
        !a.mixed || !a.xn || (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev)) ||
        (a.w_router && (!a.logits || !a.ids || !a.weights)) || (a.apply && a.inj_prev == a.inject_out) ||
        (a.pub_ctr && (!a.w_router || !a.xq)) ||
        (a.w_gate_sh && (!a.w_router || !a.gate_sh || (reinterpret_cast<uintptr_t>(a.w_gate_sh) & 15u) != 0)) ||
        (a.xq_sh && !a.w_router)) {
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
    L.t10_scratch = d.t10 + HcFlash::NE;
    L.early = a.next_early ? 1 : 0;
    // the 8-bit copies of the matrices; the prefetches then take the copies too
    {
        HcFusedArgs& h = L.a;
        bool q8 = false;
        if (h.q_down == nullptr) {
            q8 = hc8_lookup(a.w_down, &h.q_down, &h.s_down) && hc8_lookup(a.w_up, &h.q_up, &h.s_up) &&
                 (a.w_inject == nullptr || hc8_lookup(a.w_inject, &h.q_inject, &h.s_inject));
            for (int r = 0; q8 && r < 4; ++r) {
                const int8_t* q = nullptr;
                const uint16_t* sc = nullptr;
                size_t bytes = 0;
                if (h.pf[r] != nullptr && hc8_lookup(h.pf[r], &q, &sc, &bytes)) { h.pf[r] = q; h.pf_bytes[r] = bytes; }
            }
        } else {
            q8 = h.q_up != nullptr && h.s_down != nullptr && h.s_up != nullptr &&
                 (a.w_inject == nullptr || (h.q_inject != nullptr && h.s_inject != nullptr));
        }
        if (!q8) {
            basalt::log::error("basalt", "hc_fused_read: the matrices need their 8-bit copies (hc8_prepare)");
            std::exit(1);
        }
        if (a.w_inject == nullptr) h.q_inject = nullptr;
    }
    L.cnp = d.cn + (size_t) L.slot * CN_SLOT_MAX;
    L.cns = L.cnp + CN_PART_S<HS>;
    L.lg64 = d.lg + (size_t) L.slot * MAXT * HcFlash::NE;
    if (d.bulk) {   // compute capability 8.9 copies the rows by cp.async and reads no maps
        CUtensorMap maps[6];
        if (!cn_maps<HS>(L.a, maps)) {
            basalt::log::error("basalt", "hc_fused_read: the tensor maps of the 8-bit matrices failed");
            std::exit(1);
        }
        std::memcpy(L.tm, maps, sizeof L.tm);
    }
    L.nu = a.xq != nullptr && a.w_router == nullptr ? CN_MIN_NU_S<HS> : 0;   // whole q8_1 blocks
    launch_pdl(HcKernelTab<HS>::fn[g_dbg != nullptr ? 1 : 0][a.T - 1], dim3((unsigned) L.nb), dim3(THREADS), (size_t) SMEM,
               (cudaStream_t) stream, L);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "hc_fused_read: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

// A window of more tokens than a tile (MAXT: the tokens' x rows share one CTA's shared memory) runs as one read per tile
// of MAXT tokens, each with its own counter set; every token's outputs are independent of the tile it is in.  The
// published counts (pub_ctr) are one read's, so a wide window has none.
template <class HS>
static void hc_fused_read_impl(const HcFusedArgs& a, void* stream) {
    if (a.T <= HS::MAX_T) {
        hc_fused_read_tile<HS>(a, stream);
        return;
    }
    if (a.T > kHcMaxWindow || a.pub_ctr != nullptr) {
        basalt::log::error("basalt", "hc_fused_read: a window of %d tokens%s", a.T, a.pub_ctr != nullptr ? " with published counts" : "");
        std::exit(1);
    }
    for (int t0 = 0; t0 < a.T; t0 += HS::MAX_T) {
        const int m = std::min(HS::MAX_T, a.T - t0);
        const bool last = t0 + m >= a.T;
        HcFusedArgs b = a;
        b.T = m;
        auto at = [&](auto*& p, size_t per) { if (p != nullptr) p += (size_t) t0 * per; };
        at(b.R, (size_t) HS::D);
        at(b.R_out, (size_t) HS::D);
        at(b.bo_prev, (size_t) HS::N);
        at(b.inj_prev, (size_t) HC);
        at(b.lo, (size_t) HS::LR);
        at(b.rs, (size_t) HC);
        at(b.inject_out, (size_t) HC);
        at(b.mixed, (size_t) HS::N);
        at(b.tap_mean, (size_t) HS::N);
        at(b.xn, (size_t) HS::D);
        at(b.logits, (size_t) HS::NE);
        at(b.ids, (size_t) HS::KT);
        at(b.weights, (size_t) HS::KT);
        at(b.gate_sh, (size_t) 1);
        if (b.xq != nullptr) b.xq = (char*) b.xq + (size_t) t0 * (HS::N / 32) * sizeof(HcQ81);
        if (b.xq_sh != nullptr) b.xq_sh = (char*) b.xq_sh + (size_t) t0 * (HS::N / 32) * sizeof(HcQ81);
        b.next_early = last && a.next_early;
        if (!last)
            for (int r = 0; r < 4; ++r) { b.pf[r] = nullptr; b.pf_bytes[r] = 0; }
        hc_fused_read_tile<HS>(b, stream);
    }
}

void hc_fused_read(const HcFusedArgs& a, void* stream) {
    if (!shape_hc_ok()) {
        basalt::log::error("basalt", "hc_fused_read: active shape not supported");
        std::exit(1);
    }
    if (basalt::models::qwen4exp::shape_index() == basalt::models::qwen4exp::kA3bShape)
        hc_fused_read_impl<HcA3b>(a, stream);
    else
        hc_fused_read_impl<HcFlash>(a, stream);
}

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
    constexpr int bytes = 64 * 1024;
    cudaFuncSetAttribute(hold_sms_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    hold_sms_kernel<<<k, 32, bytes, (cudaStream_t) stream>>>(go, started);
}

#endif
}  // namespace basalt::kernels
