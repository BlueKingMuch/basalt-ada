// src/models/qwen4exp/kernels/q6k_head.cu - see include/basalt/models/qwen4exp/kernels/q6k_head.hpp.
//
// Built with --use_fast_math like native_mmvq.cu, whose Q6_K x q8_1 dot this repeats.
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "smem_opt_in.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int QK = 256, Q8K = 32, WARP = 32;
constexpr int VT = 4;      // virtual threads per lane: native_mmvq's four warps of one row
constexpr int WPB = 8;     // warps (rows in flight) per block

// Last validated head input dimension (2048 or 2560) for legacy n_in-less pack/size entry points.
std::atomic<int> g_q6k_nin{2560};
constexpr bool valid_q6k_nin(int n_in) { return n_in == 2048 || n_in == 2560; }

__device__ constexpr int q6k_kb(int bpr, int c) {
    constexpr int kb10[10] = {0, 4, 8, 1, 5, 9, 2, 6, 3, 7};
    constexpr int kb8[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    return bpr == 8 ? kb8[c] : kb10[c];
}
__device__ constexpr int q6k_vt(int bpr, int c) {
    constexpr int vt10[10] = {0, 0, 0, 1, 1, 1, 2, 2, 3, 3};
    constexpr int vt8[8] = {0, 0, 1, 1, 2, 2, 3, 3};
    return bpr == 8 ? vt8[c] : vt10[c];
}

struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q6KBlock) == 210 && sizeof(Q81Block) == 36);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}

// the 16-bit loads of native_mmvq's load_int_b2: blocks are only two-byte aligned
__device__ __forceinline__ int load_b2(const void* ptr, int i32) {
    const uint16_t* x = static_cast<const uint16_t*>(ptr);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

// native_mmvq's Q6KTraits::load for lane `iqs`: the weight half of one virtual thread's dot
struct W6 {
    int vl, vh;
    int sc;      // the two signed scales, bytes 0 and 1
    float d;
};
__device__ __forceinline__ W6 q6_load(const Q6KBlock* __restrict__ b, int iqs) {
    W6 r;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    r.vl = load_b2(b->ql, iqs);
    r.vh = load_b2(b->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    r.sc = (int) (uint8_t) b->scales[scale_offset] | ((int) (uint8_t) b->scales[scale_offset + 4] << 8);
    r.d = __half2float(b->d);
    return r;
}
// a column in shared memory: per q8_1 block b and position p (0..7), {q[p], the block's scale as float}
__device__ __forceinline__ float q6_apply(const W6& r, const int2* __restrict__ x, int kby, int iqs) {
    const int bo = 4 * (iqs / 16) + (iqs % 16) / 8;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 e = x[(kby + bo + 2 * i) * 8 + iqs % 8];
        const int sc = (int) (int8_t) (r.sc >> (8 * i));
        const int vil = (r.vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((r.vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += __int_as_float(e.y) * (DP4A(vi, e.x, 0) * sc);
    }
    return r.d * sumf;
}

// the running (max, its first row, sum of exp(l - max)) of the logits a warp has produced
struct Top {
    float m;
    int idx;   // 0x7fffffff: no rows yet
    float s;
    __device__ __forceinline__ void init() {
        m = __int_as_float(0xff800000);
        idx = 0x7fffffff;
        s = 0.0f;
    }
    __device__ __forceinline__ void take(float l, int row) {
        if (idx == 0x7fffffff) {
            s = 1.0f;
            m = l;
            idx = row;
        } else if (l > m) {
            s = s * __expf(m - l) + 1.0f;
            m = l;
            idx = row;
        } else if (l == m) {
            s += 1.0f;
            if (row < idx) idx = row;
        } else {
            s += __expf(l - m);
        }
    }
    __device__ __forceinline__ void merge(const Top& o) {
        if (o.idx == 0x7fffffff) return;   // no rows
        if (idx == 0x7fffffff) {
            s = o.s;
            m = o.m;
            idx = o.idx;
        } else if (o.m > m) {
            s = o.s + s * __expf(m - o.m);
            m = o.m;
            idx = o.idx;
        } else if (o.m == m) {
            s += o.s;
            if (o.idx < idx) idx = o.idx;
        } else {
            s += o.s * __expf(o.m - m);
        }
    }
};

// Lane L stands for native_mmvq's threads L, L+32, L+64, L+96, whose blocks are kbx = v, v + 4, ... (v = tid / 32);
// their sums are added in the cross-warp order before the same xor tree.  The next row's weights are loaded while
// this one is computed.
template <int NC, int BPR, bool TOP = false>
__device__ __forceinline__ void q6k_rows(const Q6KBlock* __restrict__ w, const int2* const* xc, float* __restrict__ y,
                                         int n_out, int row0, int stride, int lane, Top* top = nullptr,
                                         const int32_t* __restrict__ map = nullptr) {
    W6 cur[BPR];
    if (row0 < n_out) {
#pragma unroll
        for (int c = 0; c < BPR; ++c) cur[c] = q6_load(w + (size_t) row0 * BPR + q6k_kb(BPR, c), lane);
    }
    for (int row = row0; row < n_out; row += stride) {
        const int nrow = row + stride;
        W6 nxt[BPR];
        if (nrow < n_out) {
#pragma unroll
            for (int c = 0; c < BPR; ++c) nxt[c] = q6_load(w + (size_t) nrow * BPR + q6k_kb(BPR, c), lane);
        }
        float p[VT][NC];
#pragma unroll
        for (int v = 0; v < VT; ++v)
#pragma unroll
            for (int j = 0; j < NC; ++j) p[v][j] = 0.0f;
#pragma unroll
        for (int c = 0; c < BPR; ++c)
#pragma unroll
            for (int j = 0; j < NC; ++j)
                p[q6k_vt(BPR, c)][j] += q6_apply(cur[c], xc[j], q6k_kb(BPR, c) * (QK / Q8K), lane);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            float t = p[0][j];
#pragma unroll
            for (int v = 1; v < VT; ++v) t += p[v][j];
            t = warp_sum(t);
            if constexpr (TOP) {
                // a row whose id is negative holds no token: it never wins and adds nothing to the sum
                if (map != nullptr && map[row] < 0) t = __int_as_float(0xff800000);
                else top->take(t, row);
            }
            if (lane == 0) y[(size_t) j * n_out + row] = t;
        }
#pragma unroll
        for (int c = 0; c < BPR; ++c) cur[c] = nxt[c];
    }
}

template <int NC, int BPR>
__global__ void __launch_bounds__(WPB * WARP) q6k_head_kernel(const Q6KBlock* __restrict__ w,
                                                              const Q81Block* __restrict__ x, float* __restrict__ y,
                                                              int n_out) {
    constexpr int XBLK = BPR * QK / Q8K;   // q8_1 blocks per column
    extern __shared__ __align__(16) int2 xe[];
    for (int i = threadIdx.x; i < NC * XBLK * 8; i += blockDim.x) {
        const int b = i / 8, pos = i % 8;
        const Q81Block* blk = x + b;
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int2(__ldg(reinterpret_cast<const int*>(blk->qs) + pos),
                          __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))));
    }
    __syncthreads();
    const int2* xc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) xc[j] = xe + (size_t) j * XBLK * 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    q6k_rows<NC, BPR>(w, xc, y, n_out, blockIdx.x * WPB + warp, gridDim.x * WPB, lane);
}

// One column (n_in 2048 or 2560): the logits, and the argmax (first on ties) with its softmax probability over all rows,
// by block partials and the last block's merge; `map` turns the row into a token id.
template <int BPR>
__global__ void __launch_bounds__(WPB * WARP) q6k_head_top1_kernel(const Q6KBlock* __restrict__ w,
                                                                   const Q81Block* __restrict__ x,
                                                                   float* __restrict__ y, int n_out,
                                                                   const int32_t* __restrict__ map, int* __restrict__ out_id,
                                                                   float* __restrict__ out_prob, float* __restrict__ part,
                                                                   unsigned* __restrict__ count) {
    constexpr int XBLK = BPR * QK / Q8K;
    __shared__ __align__(16) int2 xe[XBLK * 8];
    __shared__ Top wt[WPB];
    __shared__ bool last;
    for (int i = threadIdx.x; i < XBLK * 8; i += blockDim.x) {
        const int b = i / 8, pos = i % 8;
        const Q81Block* blk = x + b;
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int2(__ldg(reinterpret_cast<const int*>(blk->qs) + pos),
                          __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))));
    }
    __syncthreads();
    const int2* xc[1] = {xe};
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    Top top;
    top.init();
    q6k_rows<1, BPR, true>(w, xc, y, n_out, blockIdx.x * WPB + warp, gridDim.x * WPB, lane, &top, map);
    if (lane == 0) wt[warp] = top;
    __syncthreads();
    if (threadIdx.x == 0) {
        Top b = wt[0];
        for (int i = 1; i < WPB; ++i) b.merge(wt[i]);
        part[3 * blockIdx.x] = b.m;
        part[3 * blockIdx.x + 1] = __int_as_float(b.idx);
        part[3 * blockIdx.x + 2] = b.s;
        __threadfence();
        last = atomicAdd(count, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    Top g;   // each thread a strided share of the block partials, then the block
    g.init();
    for (int i = threadIdx.x; i < (int) gridDim.x; i += blockDim.x) {
        Top o;
        o.m = __ldcg(part + 3 * i);
        o.idx = __float_as_int(__ldcg(part + 3 * i + 1));
        o.s = __ldcg(part + 3 * i + 2);
        g.merge(o);
    }
    for (int off = 16; off > 0; off >>= 1) {
        Top o;
        o.m = __shfl_xor_sync(0xffffffffu, g.m, off);
        o.idx = __shfl_xor_sync(0xffffffffu, g.idx, off);
        o.s = __shfl_xor_sync(0xffffffffu, g.s, off);
        g.merge(o);
    }
    if (lane == 0) wt[warp] = g;
    __syncthreads();
    if (threadIdx.x == 0) {
        Top b = wt[0];
        for (int i = 1; i < WPB; ++i) b.merge(wt[i]);
        const int id = b.idx < n_out ? b.idx : 0;
        *out_id = map != nullptr ? map[id] : id;
        *out_prob = 1.0f / b.s;
        *count = 0u;
    }
}

template <int NC, int BPR>
void launch_nc(const void* w, const void* x, float* y, int n_out, cudaStream_t s) {
    constexpr int XBLK = BPR * QK / Q8K;
    // one resident wave: every warp walks rows with the grid's stride
    static int grid_max[64] = {};
    static std::atomic<bool> ready[64];
    const int dev = opt_in_device("q6k_head");
    const size_t smem = (size_t) NC * XBLK * 8 * sizeof(int2);
    if (!ready[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!ready[dev].load(std::memory_order_relaxed)) {
            opt_in_check(cudaFuncSetAttribute(q6k_head_kernel<NC, BPR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem),
                         "q6k_head");
            int sms = 0, per_sm = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q6k_head_kernel<NC, BPR>, WPB * WARP, smem);
            grid_max[dev] = (sms > 0 ? sms : 1) * (per_sm > 0 ? per_sm : 1);
            ready[dev].store(true, std::memory_order_release);
        }
    }
    const long long want = ((long long) n_out + WPB - 1) / WPB;
    const unsigned grid = (unsigned) (want < grid_max[dev] ? want : grid_max[dev]);
    q6k_head_kernel<NC, BPR><<<grid, WPB * WARP, smem, s>>>((const Q6KBlock*) w, (const Q81Block*) x, y, n_out);
}

// ---- the 2-bit copy and the two-stage argmax (head_proxy.cuh)

// The approximate pass over the 2-bit copy, a tile of 32 rows a block (head_proxy.cuh).
template <int BPR>
__global__ void __launch_bounds__(128) proxy_score_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                         const px::X81* __restrict__ x, int n_rows,
                                                         const int32_t* __restrict__ map, float2* __restrict__ cand,
                                                         float2* __restrict__ part) {
    constexpr int kProxyIn = BPR * QK;
    __shared__ px::ScoreShared<kProxyIn> sh;
    px::score_tile<kProxyIn, true>(sh, (int) blockIdx.x, wq, sc, x, n_rows, map, cand, part);
}

// One row's logit by one warp, in q6k_rows' order (the same bits as its one-column result).
template <int BPR>
__device__ __forceinline__ float q6k_row_one(const Q6KBlock* __restrict__ w, const int2* __restrict__ x, int lane) {
    float p[VT] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int c = 0; c < BPR; ++c)
        p[q6k_vt(BPR, c)] += q6_apply(q6_load(w + q6k_kb(BPR, c), lane), x, q6k_kb(BPR, c) * (QK / Q8K), lane);
    float t = p[0];
#pragma unroll
    for (int v = 1; v < VT; ++v) t += p[v];
    return warp_sum(t);
}

// One thread per 32-weight group: the group's dequantized Q6_K values to the 2-bit copy (copy row r from weight row
// rows[r] when `rows` is given, else row r).
template <int BPR>
__global__ void q6k_proxy_pack_kernel(const Q6KBlock* __restrict__ q6, int64_t row0, int64_t n,
                                      uint4* __restrict__ wq, uint16_t* __restrict__ sc, const int32_t* __restrict__ rows) {
    constexpr int G = BPR * 8;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * G) return;
    const int64_t row = row0 + i / G;
    const int g = (int) (i % G);
    const int64_t wr = rows != nullptr ? (int64_t) rows[row] : row;
    const Q6KBlock* b = q6 + (size_t) wr * BPR + g / 8;
    const float d = __half2float(b->d);
    float w[32];
    for (int l = 0; l < 32; ++l) {
        const int k = (g % 8) * 32 + l;   // the weight within the block
        const int h = k / 128, quarter = (k % 128) / 32, ll = k % 32;
        const int lo = (b->ql[64 * h + ll + 32 * (quarter & 1)] >> (4 * (quarter >> 1))) & 0xF;
        const int hi = (b->qh[32 * h + ll] >> (2 * quarter)) & 3;
        w[l] = d * (float) b->scales[8 * h + ll / 16 + 2 * quarter] * (float) ((lo | (hi << 4)) - 32);
    }
    px::pack_group<BPR * QK, true>(w, row, g, wq, sc);
}

// One block: the rows near the best approximate score are scored exactly (a warp per row), the exact best is the pick.
// `by_map`: w is the whole head and row r is w's row map[r].
template <int BPR>
__global__ void __launch_bounds__(512) q6k_proxy_final_kernel(const Q6KBlock* __restrict__ w,
                                                              const Q81Block* __restrict__ x, int n_tiles,
                                                              const int32_t* __restrict__ map,
                                                              const float2* __restrict__ cand,
                                                              const float2* __restrict__ part, int* __restrict__ out_id,
                                                              float* __restrict__ out_prob, int by_map) {
    constexpr int XBLK = BPR * QK / Q8K;
    __shared__ __align__(16) int2 xe[XBLK * 8];
    __shared__ px::Final f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    pdl_wait();
    if (tid == 0) f.cnt = 0;
    for (int i = tid; i < XBLK * 8; i += blockDim.x) {
        const int b = i / 8, pos = i % 8;
        const Q81Block* blk = x + b;
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int2(__ldg(reinterpret_cast<const int*>(blk->qs) + pos),
                          __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))));
    }
    const int n = px::collect<true, true>(f, n_tiles, map, cand, out_id, out_prob);
    if (n == 0) return;
    for (int c = warp; c < n; c += 16) {
        const int r = f.list[c];
        const float y = q6k_row_one<BPR>(w + (size_t) (by_map ? __ldg(map + r) : r) * BPR, xe, lane);
        if (lane == 0) f.ex[c] = y;
    }
    __syncthreads();
    if (warp != 0) return;
    px::pick<true, true>(f, n, n_tiles, map, part, out_id, out_prob);
}

// ---- the verify head: a 2-bit copy of every row scored on the tensor cores, then exact rescoring near the top

// Copy layout, per tile of 16 rows and quad q of 32-weight groups (groups 4q..4q+3): one uint4 of levels per lane of
// an m16n8k32 A fragment (word k: group 4q+k), then per row pair (g, g + 8) a uint4 of four half2 scales.  Word k of
// lane (g, t) holds the levels of rows g and g + 8 at k-offsets 4t..4t+3 and 16+4t..16+4t+3: register r of the
// fragment is (word >> 2r) & 0x03030303.
constexpr int VHIST = 1024;          // bins per column of the block-maximum histogram
constexpr float VBIN = 8.0f;         // bins per logit unit, centred on zero
constexpr int VRESCORE = 512;        // threads of a rescoring block
constexpr int VLIST = 8 * VRESCORE;  // its list: two scan steps of 4 rows per thread
constexpr float VDELTA = 4.0f;       // rescored: within this of the column's 64th best (approximate) logit
constexpr int VKEEP = 64;            // the sampler's widest list

__host__ __device__ inline size_t vtiles(int64_t n) { return (size_t) (n / 16); }
template <int BPR>
__host__ __device__ inline size_t vlevels_bytes(int64_t n) { return vtiles(n) * (2 * BPR) * 32 * 16; }

struct VScratch {   // the scoring kernel's last block leaves its part zeroed for the next call
    unsigned hist[32][VHIST];
    float thr[32];
    unsigned done_score;
};

__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

// One thread per (row, group): the group's dequantized Q6_K values fitted as head_proxy.cuh fits them, its levels
// or-ed into the zeroed copy.
template <int BPR>
__global__ void q6k_vproxy_pack_kernel(const Q6KBlock* __restrict__ q6, int64_t n, uint32_t* __restrict__ wq,
                                       __half* __restrict__ sc) {
    constexpr int G = BPR * 8, VQ = BPR * 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * G) return;
    const int64_t row = i / G;
    const int g = (int) (i % G);
    const Q6KBlock* b = q6 + (size_t) row * BPR + g / 8;
    const float d = __half2float(b->d);
    float w[32];
    for (int l = 0; l < 32; ++l) {
        const int k = (g % 8) * 32 + l;
        const int h = k / 128, quarter = (k % 128) / 32, ll = k % 32;
        const int lo = (b->ql[64 * h + ll + 32 * (quarter & 1)] >> (4 * (quarter >> 1))) & 0xF;
        const int hi = (b->qh[32 * h + ll] >> (2 * quarter)) & 3;
        w[l] = d * (float) b->scales[8 * h + ll / 16 + 2 * quarter] * (float) ((lo | (hi << 4)) - 32);
    }
    float sh;
    const __half hs = px::fit_group<true>(w, sh);
    const size_t tile = (size_t) (row >> 4);
    const int rr = (int) (row & 15), gg = rr & 7, hi8 = rr >> 3, q = g / 4, k = g % 4;
    for (int t = 0; t < 4; ++t) {
        uint32_t word = 0u;
        for (int half = 0; half < 2; ++half)   // registers hi8 (k-offsets 4t..) and 2 + hi8 (16 + 4t..)
            for (int bb = 0; bb < 4; ++bb)
                word |= (uint32_t) px::level(w[16 * half + 4 * t + bb], sh) << (8 * bb + 2 * (2 * half + hi8));
        atomicOr(wq + ((tile * VQ + q) * 32 + gg * 4 + t) * 4 + k, word);
    }
    sc[(((tile * VQ + q) * 8 + gg) * 4 + k) * 2 + hi8] = hs;
}

// Approximate logits of every row into y, persistent blocks of four warps; warp w holds groups GW*w..GW*w+GW-1 of every
// tile (its column fragments stay in registers) and the block adds the four partial sums in warp order.  Each block
// adds its per-column maximum to the histogram.
template <int NC, int BPR>
__global__ void __launch_bounds__(128, (BPR <= 8 && NC <= 8) ? 4 : 3)
q6k_vscore_kernel(const uint4* __restrict__ wq, const uint4* __restrict__ sc,
                  const Q81Block* __restrict__ x, float* __restrict__ y,
                  int n_out, VScratch* __restrict__ vs,
                  const int* __restrict__ col_from, int ncols = NC) {
    constexpr int G = BPR * 8, VQ = BPR * 2, QW = VQ / 4, GW = G / 4;
    static_assert(VQ % 4 == 0 && GW == 4 * QW);
    constexpr int CG = (NC + 7) / 8;
    constexpr int MC = 8 * CG;
    const int n_cols = NC <= 16 ? NC : ncols;
    __shared__ float2 xf_xs[G][4 * CG];   // per group and column pair: -1.5 x scale x sum of q
    __shared__ half2  xf_dd[G][4 * CG];   // per group and column pair: lossless FP16 Q8_1 block scales
    __shared__ float red[4][16][MC + 1];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_tiles = n_out / 16;
    int tile = blockIdx.x;
    uint4 cw[QW], cs[QW];
    if (tile < n_tiles) {
#pragma unroll
        for (int j = 0; j < QW; ++j) {   // constant data: read before the wait
            cw[j] = __ldcs(wq + ((size_t) tile * VQ + warp * QW + j) * 32 + lane);
            cs[j] = __ldcs(sc + ((size_t) tile * VQ + warp * QW + j) * 8 + g);
        }
    }
    pdl_wait();
    // no column's pick is used: every block leaves at once (no histogram entry, so the scratch stays clear)
    if (col_from != nullptr && *(volatile const int*) col_from >= n_cols) return;
    for (int i = tid; i < G * MC; i += 128) {
        const int grp = i / MC, col = i % MC;
        __half dh = __float2half_rn(0.0f);
        float xs = 0.0f;
        if (col < n_cols) {
            const Q81Block* b = x + (size_t) col * G + grp;
            const int* q = reinterpret_cast<const int*>(b->qs);
            int sum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
            dh = __low2half(b->ds);
            xs = -1.5f * __half2float(dh) * (float) sum;
        }
        reinterpret_cast<__half*>(&xf_dd[grp][col >> 1])[col & 1] = dh;
        reinterpret_cast<float*>(&xf_xs[grp][col >> 1])[col & 1] = xs;
    }
    // Keep 2 column groups (16 columns = 64 GPRs) in registers for all CG >= 2 on BPR == 8: leaves at most 8..16
    // remaining columns (18..36 KiB << 64 KiB L1) to stream via __ldg while fitting 3 CTAs/SM (<= 168 regs, 0 spills).
    constexpr int BF_CG = (BPR <= 8) ? (CG >= 2 ? 2 : 1) : (CG == 1 ? 1 : 0);
    uint32_t bf[BF_CG > 0 ? BF_CG : 1][GW][2];
    if constexpr (BF_CG > 0) {
#pragma unroll
        for (int cg = 0; cg < BF_CG; ++cg) {
            const int col = 8 * cg + g;
#pragma unroll
            for (int j = 0; j < GW; ++j) {
                const int grp = warp * GW + j;
                if (col < n_cols) {
                    const int* q = reinterpret_cast<const int*>(x[(size_t) col * G + grp].qs);
                    bf[cg][j][0] = (uint32_t) __ldg(q + t);
                    bf[cg][j][1] = (uint32_t) __ldg(q + 4 + t);
                } else {
                    bf[cg][j][0] = bf[cg][j][1] = 0u;
                }
            }
        }
    }
    __syncthreads();
    const int orow = tid & 15, ocol = tid >> 4;
    float vmax[CG];
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) vmax[cg] = __int_as_float(0xff800000);
    for (; tile < n_tiles; tile += gridDim.x) {
        constexpr int PRE_QW = (BPR <= 8 && CG >= 3) ? 1 : QW;
        const int nt = tile + gridDim.x;
        uint4 nw[PRE_QW > 0 ? PRE_QW : 1], ns[PRE_QW > 0 ? PRE_QW : 1];
        if constexpr (PRE_QW > 0) {
            if (nt < n_tiles) {
#pragma unroll
                for (int j = 0; j < PRE_QW; ++j) {
                    nw[j] = __ldcs(wq + ((size_t) nt * VQ + warp * QW + j) * 32 + lane);
                    ns[j] = __ldcs(sc + ((size_t) nt * VQ + warp * QW + j) * 8 + g);
                }
            }
        }
        float acc[CG][4];
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) acc[cg][0] = acc[cg][1] = acc[cg][2] = acc[cg][3] = 0.0f;
#pragma unroll
        for (int j = 0; j < QW; ++j) {
            const uint32_t ww[4] = {cw[j].x, cw[j].y, cw[j].z, cw[j].w};
            const uint32_t ss[4] = {cs[j].x, cs[j].y, cs[j].z, cs[j].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int jj = j * 4 + k;
                const uint32_t a[4] = {ww[k] & 0x03030303u, (ww[k] >> 2) & 0x03030303u, (ww[k] >> 4) & 0x03030303u,
                                       (ww[k] >> 6) & 0x03030303u};
                const float2 s2 = __half22float2(*reinterpret_cast<const half2*>(&ss[k]));
#pragma unroll
                for (int cg = 0; cg < CG; ++cg) {
                    uint32_t b0 = 0u, b1 = 0u;
                    if constexpr (BF_CG > 0) {
                        if (cg < BF_CG) {
                            b0 = bf[cg][jj][0];
                            b1 = bf[cg][jj][1];
                        } else {
                            const int col = 8 * cg + g;
                            if (col < n_cols) {
                                const int* q = reinterpret_cast<const int*>(x[(size_t) col * G + warp * GW + jj].qs);
                                b0 = (uint32_t) __ldg(q + t);
                                b1 = (uint32_t) __ldg(q + 4 + t);
                            }
                        }
                    } else {
                        const int col = 8 * cg + g;
                        if (col < n_cols) {
                            const int* q = reinterpret_cast<const int*>(x[(size_t) col * G + warp * GW + jj].qs);
                            b0 = (uint32_t) __ldg(q + t);
                            b1 = (uint32_t) __ldg(q + 4 + t);
                        }
                    }
                    int c[4];
                    mma_s8(c, a, b0, b1);
                    const float2 fdd = __half22float2(xf_dd[warp * GW + jj][4 * cg + t]);
                    const float2 fxs = xf_xs[warp * GW + jj][4 * cg + t];
                    acc[cg][0] += s2.x * fmaf(fdd.x, (float) c[0], fxs.x);
                    acc[cg][1] += s2.x * fmaf(fdd.y, (float) c[1], fxs.y);
                    acc[cg][2] += s2.y * fmaf(fdd.x, (float) c[2], fxs.x);
                    acc[cg][3] += s2.y * fmaf(fdd.y, (float) c[3], fxs.y);
                }
            }
        }
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            red[warp][g][8 * cg + 2 * t] = acc[cg][0];
            red[warp][g][8 * cg + 2 * t + 1] = acc[cg][1];
            red[warp][g + 8][8 * cg + 2 * t] = acc[cg][2];
            red[warp][g + 8][8 * cg + 2 * t + 1] = acc[cg][3];
        }
        __syncthreads();
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            const int col = 8 * cg + ocol;
            if (col < n_cols) {
                const float v = ((red[0][orow][col] + red[1][orow][col]) + red[2][orow][col]) + red[3][orow][col];
                y[(size_t) col * n_out + (size_t) tile * 16 + orow] = v;
                vmax[cg] = fmaxf(vmax[cg], v);
            }
        }
        __syncthreads();
        if constexpr (PRE_QW > 0) {
#pragma unroll
            for (int j = 0; j < PRE_QW; ++j) { cw[j] = nw[j]; cs[j] = ns[j]; }
        }
        if (nt < n_tiles) {
#pragma unroll
            for (int j = PRE_QW; j < QW; ++j) {
                cw[j] = __ldcs(wq + ((size_t) nt * VQ + warp * QW + j) * 32 + lane);
                cs[j] = __ldcs(sc + ((size_t) nt * VQ + warp * QW + j) * 8 + g);
            }
        }
    }
    // the block's column maxima (16 lanes per column) into the histogram
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) {
        float vm = vmax[cg];
#pragma unroll
        for (int o = 8; o; o >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, o));
        const int col = 8 * cg + ocol;
        if ((lane & 15) == 0 && col < n_cols && vm > __int_as_float(0xff800000)) {
            const int bin = min(VHIST - 1, max(0, (int) floorf(vm * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[col][bin], 1u);
        }
    }
    // the last block: each column's threshold, the lower edge of the bin holding the 64th largest block maximum
    // (so at or below the 64th largest logit) less VDELTA; then the histogram is cleared
    __shared__ bool last;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done_score, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int c = warp; c < n_cols; c += 4) {
        unsigned v[VHIST / 32], tot[VHIST / 32];   // lane l of row i: bin 32 i + l
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int row = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (row < 0) {
                if (run + tot[i] >= (unsigned) VKEEP) { row = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (row >= 0) {
            unsigned suf = row_v;   // this bin's count and those of the bins above it in the row
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= (unsigned) VKEEP);
            bin = row * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)   // fewer than VKEEP maxima, or the lowest bin: every row
            vs->thr[c] = bin > 0 ? (float) (bin - VHIST / 2) / VBIN - VDELTA : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done_score = 0u;
}

// The rows at or above their column's threshold, rescored exactly (q6k_rows' bits).  Each block scans its slots of 4
// rows and lists its rows in shared memory; whenever another scan step could overflow the list, and at the end, the
// block's warps rescore the list, a warp per (row, column).  Every listed row is rescored whatever the count, so a
// column's rows are the same bits at every window width.
template <int BPR>
__global__ void __launch_bounds__(VRESCORE) q6k_vrescore_kernel(const Q6KBlock* __restrict__ w,
                                                           const Q81Block* __restrict__ x, float* __restrict__ y,
                                                           int n_out, int ncols, const VScratch* __restrict__ vs,
                                                           const int* __restrict__ col_from) {
    constexpr int XBLK = BPR * QK / Q8K;
    extern __shared__ __align__(16) int2 xv[];   // up to 16 columns' q8_1 values, then the block's list
    const int xv_cols = min(16, ncols);
    uint32_t* list = reinterpret_cast<uint32_t*>(xv + (size_t) xv_cols * XBLK * 8);
    __shared__ float thr[32];
    __shared__ unsigned count;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    pdl_wait();
    // the columns below `cf` keep their approximate logits: their picks are discarded
    const int cf = col_from != nullptr ? max(0, *(volatile const int*) col_from) : 0;
    if (cf >= ncols) return;
    if (tid < ncols) thr[tid] = __ldcg(&vs->thr[tid]);
    const int n4 = n_out / 4;
    constexpr int step = VRESCORE;
    for (int col0 = cf; col0 < ncols; col0 += 16) {
        const int nc_blk = min(16, ncols - col0);
        for (int i = tid; i < nc_blk * XBLK * 8; i += blockDim.x) {
            const int b = i / 8, pos = i % 8;
            const Q81Block* blk = x + (size_t) col0 * XBLK + b;
            const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
            xv[i] = make_int2(__ldg(reinterpret_cast<const int*>(blk->qs) + pos),
                              __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))));
        }
        if (tid == 0) count = 0u;
        __syncthreads();
        const int total = nc_blk * n4;
        for (int i0 = blockIdx.x * step; i0 < total; i0 += gridDim.x * step) {
            const int i = i0 + tid;
            unsigned m = 0u;
            int lc = 0, r4 = 0;
            if (i < total) {
                lc = i / n4;
                r4 = i - lc * n4;
                const int col = col0 + lc;
                const float4 v = __ldcg(reinterpret_cast<const float4*>(y + (size_t) col * n_out) + r4);
                const float th = thr[col];
                m = (v.x >= th ? 1u : 0u) | (v.y >= th ? 2u : 0u) | (v.z >= th ? 4u : 0u) | (v.w >= th ? 8u : 0u);
            }
            const int cnt = __popc(m);
            int pre = cnt;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int u = __shfl_up_sync(0xffffffffu, pre, o);
                if (lane >= o) pre += u;
            }
            const int wtot = __shfl_sync(0xffffffffu, pre, 31);
            bool full = false;   // the list cannot take another step
            if (wtot > 0) {
                unsigned base = 0;
                if (lane == 31) base = atomicAdd(&count, (unsigned) wtot);
                base = __shfl_sync(0xffffffffu, base, 31);
                full = base + (unsigned) wtot > (unsigned) (VLIST - 4 * step);
                base += (unsigned) (pre - cnt);
                for (int b = 0; b < 4; ++b)
                    if (m & (1u << b)) list[base++] = ((uint32_t) lc << 18) | (uint32_t) (4 * r4 + b);
            }
            // one decision per block, taken after every write of the step; the count is read only inside, where
            // nothing writes it before the reset's barrier
            if (__syncthreads_or(full) || i0 + gridDim.x * step >= total) {
                const unsigned n = count;
                for (unsigned c = (unsigned) warp; c < n; c += VRESCORE / 32) {
                    const uint32_t e = list[c];
                    const int row = (int) (e & 0x3ffffu), cc = (int) (e >> 18);
                    const float v = q6k_row_one<BPR>(w + (size_t) row * BPR, xv + (size_t) cc * XBLK * 8, lane);
                    if (lane == 0) y[(size_t) (col0 + cc) * n_out + row] = v;
                }
                __syncthreads();
                if (tid == 0) count = 0u;
                __syncthreads();
            }
        }
        __syncthreads();
    }
}

template <int BPR>
size_t vrescore_smem(int ncols) {
    const int xv_cols = ncols < 16 ? ncols : 16;
    return (size_t) xv_cols * (BPR * QK / Q8K) * 8 * sizeof(int2) + VLIST * sizeof(uint32_t);
}

// One grid size for every column count: the blocks' rows, so their maxima and the thresholds, and with them which rows
// are exact, do not depend on the window's width.
template <int BPR>
int vscore_grid(int n_out) {
    static std::atomic<int> grid_max[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    int gm = grid_max[dev].load(std::memory_order_acquire);
    if (gm == 0) {
        int sms = 0, per_sm = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q6k_vscore_kernel<8, BPR>, 128, 0);
        gm = (sms > 0 ? sms : 1) * (per_sm > 0 ? per_sm : 1);
        grid_max[dev].store(gm, std::memory_order_release);
    }
    const int tiles = n_out / 16;
    return tiles < gm ? tiles : gm;
}

template <int NC, int BPR>
void vscore_launch(const void* proxy, const void* x, float* y, int n_out, VScratch* vs, const int* col_from,
                   cudaStream_t s, int ncols = NC) {
    const unsigned grid = (unsigned) vscore_grid<BPR>(n_out);
    const uint4* wq = (const uint4*) proxy;
    const uint4* sc = (const uint4*) ((const char*) proxy + vlevels_bytes<BPR>(n_out));
    if constexpr (NC >= 24) {
        static std::atomic<bool> set_wide[64];
        const int dev = opt_in_device("q6k_vhead_wide");
        if (!set_wide[dev].load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(opt_in_mutex());
            if (!set_wide[dev].load(std::memory_order_relaxed)) {
                cudaFuncSetAttribute(q6k_vscore_kernel<NC, BPR>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                set_wide[dev].store(true, std::memory_order_release);
            }
        }
    }
    launch_pdl(q6k_vscore_kernel<NC, BPR>, dim3(grid), dim3(128), 0, s, wq, sc, (const Q81Block*) x, y, n_out, vs,
               col_from, ncols);
}

template <int BPR>
void top1_launch(const void* weights, const void* x_q8_1, float* y, int n_out, const int32_t* map, int* out_id,
                 float* out_prob, void* scratch, cudaStream_t s) {
    static std::atomic<int> grid_max[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    int gm = grid_max[dev].load(std::memory_order_acquire);
    if (gm == 0) {
        int sms = 0, per_sm = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q6k_head_top1_kernel<BPR>, WPB * WARP, 0);
        gm = (sms > 0 ? sms : 1) * (per_sm > 0 ? per_sm : 1);
        if (gm > 4096) gm = 4096;
        grid_max[dev].store(gm, std::memory_order_release);
    }
    const long long want = ((long long) n_out + WPB - 1) / WPB;
    const unsigned grid = (unsigned) (want < gm ? want : gm);
    float* part = (float*) scratch;
    unsigned* count = (unsigned*) ((char*) scratch + 4096 * 3 * sizeof(float));
    q6k_head_top1_kernel<BPR><<<grid, WPB * WARP, 0, s>>>((const Q6KBlock*) weights, (const Q81Block*) x_q8_1, y, n_out,
                                                          map, out_id, out_prob, part, count);
}

template <int BPR>
void head_mmvq_bpr(const void* weights, const void* x_q8_1, float* y, int n_out, int ncols, cudaStream_t s) {
    switch (ncols) {
        case 1: launch_nc<1, BPR>(weights, x_q8_1, y, n_out, s); break;
        case 2: launch_nc<2, BPR>(weights, x_q8_1, y, n_out, s); break;
        case 3: launch_nc<3, BPR>(weights, x_q8_1, y, n_out, s); break;
        case 4: launch_nc<4, BPR>(weights, x_q8_1, y, n_out, s); break;
        case 5: launch_nc<5, BPR>(weights, x_q8_1, y, n_out, s); break;
        case 6: launch_nc<6, BPR>(weights, x_q8_1, y, n_out, s); break;
        case 7: launch_nc<7, BPR>(weights, x_q8_1, y, n_out, s); break;
        case 8: launch_nc<8, BPR>(weights, x_q8_1, y, n_out, s); break;
        case 9: launch_nc<9, BPR>(weights, x_q8_1, y, n_out, s); break;
        case 10: launch_nc<10, BPR>(weights, x_q8_1, y, n_out, s); break;
        case 11: launch_nc<11, BPR>(weights, x_q8_1, y, n_out, s); break;
        default: launch_nc<12, BPR>(weights, x_q8_1, y, n_out, s); break;
    }
}

template <int BPR>
void vhead_bpr(const void* proxy, const void* weights, const void* x_q8_1, float* y, int n_out, int ncols,
               VScratch* vs, const int* col_from, cudaStream_t s) {
    switch (ncols) {
        case 1: vscore_launch<1, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 2: vscore_launch<2, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 3: vscore_launch<3, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 4: vscore_launch<4, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 5: vscore_launch<5, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 6: vscore_launch<6, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 7: vscore_launch<7, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 8: vscore_launch<8, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 9: vscore_launch<9, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 10: vscore_launch<10, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 11: vscore_launch<11, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 12: vscore_launch<12, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 13: vscore_launch<13, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 14: vscore_launch<14, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 15: vscore_launch<15, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 16: vscore_launch<16, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        default: vscore_launch<32, BPR>(proxy, x_q8_1, y, n_out, vs, col_from, s, ncols); break;
    }
    static int sms[64] = {};
    static std::atomic<bool> ready[64];
    const int dev = opt_in_device("q6k_vhead");
    if (!ready[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!ready[dev].load(std::memory_order_relaxed)) {
            cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
            opt_in_check(cudaFuncSetAttribute(q6k_vrescore_kernel<BPR>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              (int) vrescore_smem<BPR>(16)),
                         "q6k_vhead");
            if (sms[dev] <= 0) sms[dev] = 1;
            ready[dev].store(true, std::memory_order_release);
        }
    }
    launch_pdl(q6k_vrescore_kernel<BPR>, dim3((unsigned) sms[dev]), dim3(VRESCORE), vrescore_smem<BPR>(ncols), s,
               (const Q6KBlock*) weights, (const Q81Block*) x_q8_1, y, n_out, ncols, (const VScratch*) vs, col_from);
}

__device__ __forceinline__ void q6k_half_vals(const uint8_t* __restrict__ ql, const uint8_t* __restrict__ qh,
                                              const int8_t* __restrict__ sc, float d, int l, float (&v)[4]) {
    const int is = l >> 4;
    const uint8_t ql0 = ql[l], ql1 = ql[l + 32], qhv = qh[l];
    const int q1 = (int) ((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32;
    const int q2 = (int) ((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32;
    const int q3 = (int) ((ql0 >> 4) | (((qhv >> 4) & 3) << 4)) - 32;
    const int q4 = (int) ((ql1 >> 4) | (((qhv >> 6) & 3) << 4)) - 32;
    v[0] = d * (float) sc[is + 0] * (float) q1;
    v[1] = d * (float) sc[is + 2] * (float) q2;
    v[2] = d * (float) sc[is + 4] * (float) q3;
    v[3] = d * (float) sc[is + 6] * (float) q4;
}

__device__ __forceinline__ int8_t q6k_quant_i8(float x, float inv) {
    int q = __float2int_rn(x * inv);
    if (q > 127) q = 127;
    else if (q < -127) q = -127;
    return (int8_t) q;
}

template <int BPR>
__global__ void q6k_unpack_i8_rows_kernel(const Q6KBlock* __restrict__ weights, const int32_t* __restrict__ token_ids,
                                          int n_rows, int n_vocab, int8_t* __restrict__ dst_codes,
                                          float* __restrict__ dst_scales) {
    const int row = (int) blockIdx.x * WPB + (int) (threadIdx.x >> 5);
    if (row >= n_rows) return;
    const int l = (int) (threadIdx.x & 31);
    const int32_t tok = token_ids[row];
    int8_t* __restrict__ out = dst_codes + (size_t) row * (BPR * QK);
    if (tok < 0 || tok >= n_vocab) {
        if (l == 0) dst_scales[row] = 0.0f;
        for (int b = 0; b < BPR; ++b) {
            out[b * QK + l + 0] = 0;
            out[b * QK + l + 32] = 0;
            out[b * QK + l + 64] = 0;
            out[b * QK + l + 96] = 0;
            out[b * QK + l + 128] = 0;
            out[b * QK + l + 160] = 0;
            out[b * QK + l + 192] = 0;
            out[b * QK + l + 224] = 0;
        }
        return;
    }
    const Q6KBlock* row_blocks = weights + (size_t) tok * BPR;
    float amax = 0.0f;
    for (int b = 0; b < BPR; ++b) {
        const Q6KBlock* blk = row_blocks + b;
        const float d = __half2float(blk->d);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float v[4];
            q6k_half_vals(blk->ql + h * 64, blk->qh + h * 32, blk->scales + h * 8, d, l, v);
#pragma unroll
            for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(v[i]));
        }
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, WARP));
    }
    const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    if (l == 0) dst_scales[row] = scale;
    for (int b = 0; b < BPR; ++b) {
        const Q6KBlock* blk = row_blocks + b;
        const float d = __half2float(blk->d);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float v[4];
            q6k_half_vals(blk->ql + h * 64, blk->qh + h * 32, blk->scales + h * 8, d, l, v);
            const int base = b * QK + h * 128 + l;
            out[base + 0] = q6k_quant_i8(v[0], inv);
            out[base + 32] = q6k_quant_i8(v[1], inv);
            out[base + 64] = q6k_quant_i8(v[2], inv);
            out[base + 96] = q6k_quant_i8(v[3], inv);
        }
    }
}

}  // namespace

bool q6k_head_supported(int n_in, int ncols) {
    if (!valid_q6k_nin(n_in) || ncols < 1 || ncols > 12) return false;
    g_q6k_nin.store(n_in, std::memory_order_relaxed);
    return true;
}

size_t q6k_head_top1_scratch_bytes() { return 4096 * 3 * sizeof(float) + 256; }

bool q6k_head_top1(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, const int32_t* map,
                   int* out_id, float* out_prob, void* scratch, void* stream) {
    if (!valid_q6k_nin(n_in) || n_out <= 0 || !weights || !x_q8_1 || !y || !out_id || !out_prob || !scratch)
        return false;
    g_q6k_nin.store(n_in, std::memory_order_relaxed);
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) top1_launch<8>(weights, x_q8_1, y, n_out, map, out_id, out_prob, scratch, s);
    else top1_launch<10>(weights, x_q8_1, y, n_out, map, out_id, out_prob, scratch, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_head_top1: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

void q6k_head_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!q6k_head_supported(n_in, ncols) || n_out <= 0 || !weights || !x_q8_1 || !y) {
        basalt::log::error("basalt", "q6k_head_mmvq: unsupported shape (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) head_mmvq_bpr<8>(weights, x_q8_1, y, n_out, ncols, s);
    else head_mmvq_bpr<10>(weights, x_q8_1, y, n_out, ncols, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_head_mmvq: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void q6k_proxy_pack(const void* q6k_rows, int64_t row0, int64_t n, void* proxy, int64_t n_cap, void* stream,
                    const int32_t* rows, int n_in) {
    if (n <= 0) return;
    if (!valid_q6k_nin(n_in)) {
        basalt::log::error("basalt", "q6k_proxy_pack: unsupported n_in %d", n_in);
        std::exit(1);
    }
    g_q6k_nin.store(n_in, std::memory_order_relaxed);
    const int64_t total = n * (n_in / 32);
    const unsigned grid = (unsigned) ((total + 127) / 128);
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) {
        q6k_proxy_pack_kernel<8><<<grid, 128, 0, s>>>(
            (const Q6KBlock*) q6k_rows, row0, n, (uint4*) proxy, px::scales(proxy, n_cap, 2048), rows);
    } else {
        q6k_proxy_pack_kernel<10><<<grid, 128, 0, s>>>(
            (const Q6KBlock*) q6k_rows, row0, n, (uint4*) proxy, px::scales(proxy, n_cap, 2560), rows);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_proxy_pack: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void q6k_proxy_pack(const void* q6k_rows, int64_t row0, int64_t n, void* proxy, int64_t n_cap, void* stream,
                    const int32_t* rows) {
    q6k_proxy_pack(q6k_rows, row0, n, proxy, n_cap, stream, rows, g_q6k_nin.load(std::memory_order_relaxed));
}

bool q6k_proxy_top1(const void* proxy, const void* q6k_rows, const void* x_q8_1, int n_rows, int64_t n_cap,
                    const int32_t* map, int* out_id, float* out_prob, void* scratch, void* stream, bool rows_by_map,
                    int n_in) {
    if (!valid_q6k_nin(n_in) || n_rows <= 0 || n_rows > n_cap || !proxy || !q6k_rows || !x_q8_1 || !map || !out_id ||
        !out_prob || !scratch)
        return false;
    g_q6k_nin.store(n_in, std::memory_order_relaxed);
    const int tiles = (int) px::tiles(n_rows);
    const uint4* wq = (const uint4*) proxy;
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(proxy), n_cap, n_in);
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) px::tiles(n_cap) * px::kPer;
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) {
        launch_pdl(proxy_score_kernel<8>, dim3((unsigned) tiles), dim3(128), 0, s, wq, sc, (const px::X81*) x_q8_1,
                   n_rows, map, cand, part);
        launch_pdl(q6k_proxy_final_kernel<8>, dim3(1), dim3(512), 0, s, (const Q6KBlock*) q6k_rows,
                   (const Q81Block*) x_q8_1, tiles, map, (const float2*) cand, (const float2*) part, out_id, out_prob,
                   rows_by_map ? 1 : 0);
    } else {
        launch_pdl(proxy_score_kernel<10>, dim3((unsigned) tiles), dim3(128), 0, s, wq, sc, (const px::X81*) x_q8_1,
                   n_rows, map, cand, part);
        launch_pdl(q6k_proxy_final_kernel<10>, dim3(1), dim3(512), 0, s, (const Q6KBlock*) q6k_rows,
                   (const Q81Block*) x_q8_1, tiles, map, (const float2*) cand, (const float2*) part, out_id, out_prob,
                   rows_by_map ? 1 : 0);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_proxy_top1: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool q6k_proxy_top1(const void* proxy, const void* q6k_rows, const void* x_q8_1, int n_rows, int64_t n_cap,
                    const int32_t* map, int* out_id, float* out_prob, void* scratch, void* stream, bool rows_by_map) {
    return q6k_proxy_top1(proxy, q6k_rows, x_q8_1, n_rows, n_cap, map, out_id, out_prob, scratch, stream, rows_by_map,
                          g_q6k_nin.load(std::memory_order_relaxed));
}

size_t q6k_vproxy_bytes(int64_t n, int n_in) {
    if (n <= 0 || n % 16 != 0 || !valid_q6k_nin(n_in)) return 0;
    return n_in == 2048 ? vlevels_bytes<8>(n) + vtiles(n) * 16 * 8 * 16
                        : vlevels_bytes<10>(n) + vtiles(n) * 20 * 8 * 16;
}

size_t q6k_vproxy_bytes(int64_t n) { return q6k_vproxy_bytes(n, g_q6k_nin.load(std::memory_order_relaxed)); }

void q6k_vproxy_pack(const void* q6k_rows, int64_t n, void* proxy, void* stream, int n_in) {
    if (n <= 0 || n % 16 != 0 || !valid_q6k_nin(n_in)) {
        basalt::log::error("basalt", "q6k_vproxy_pack: unsupported shape (n %lld, n_in %d)", (long long) n, n_in);
        std::exit(1);
    }
    g_q6k_nin.store(n_in, std::memory_order_relaxed);
    const auto s = (cudaStream_t) stream;
    const int64_t total = n * (n_in / 32);
    const unsigned grid = (unsigned) ((total + 127) / 128);
    if (n_in == 2048) {
        const size_t lb = vlevels_bytes<8>(n);
        cudaMemsetAsync(proxy, 0, lb, s);
        q6k_vproxy_pack_kernel<8><<<grid, 128, 0, s>>>((const Q6KBlock*) q6k_rows, n, (uint32_t*) proxy,
                                                       (__half*) ((char*) proxy + lb));
    } else {
        const size_t lb = vlevels_bytes<10>(n);
        cudaMemsetAsync(proxy, 0, lb, s);
        q6k_vproxy_pack_kernel<10><<<grid, 128, 0, s>>>((const Q6KBlock*) q6k_rows, n, (uint32_t*) proxy,
                                                        (__half*) ((char*) proxy + lb));
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_vproxy_pack: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void q6k_vproxy_pack(const void* q6k_rows, int64_t n, void* proxy, void* stream) {
    q6k_vproxy_pack(q6k_rows, n, proxy, stream, g_q6k_nin.load(std::memory_order_relaxed));
}

size_t q6k_vhead_scratch_bytes() { return sizeof(VScratch); }

bool q6k_vhead_supported(int n_in, int n_out, int ncols) {
    if (!valid_q6k_nin(n_in) || n_out <= 0 || n_out % 16 != 0 || n_out > (1 << 18) || ncols < 1 || ncols > 32)
        return false;
    g_q6k_nin.store(n_in, std::memory_order_relaxed);
    return true;
}

void q6k_vhead(const void* proxy, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
               void* scratch, void* stream, const int* col_from) {
    if (!q6k_vhead_supported(n_in, n_out, ncols) || !proxy || !weights || !x_q8_1 || !y || !scratch) {
        basalt::log::error("basalt", "q6k_vhead: unsupported shape (n_in %d, n_out %d, ncols %d)", n_in, n_out, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    VScratch* vs = (VScratch*) scratch;
    if (n_in == 2048) vhead_bpr<8>(proxy, weights, x_q8_1, y, n_out, ncols, vs, col_from, s);
    else vhead_bpr<10>(proxy, weights, x_q8_1, y, n_out, ncols, vs, col_from, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_vhead: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void q6k_unpack_i8_rows(const void* q6k_weights, const int32_t* token_ids, int n_rows, int n_vocab, int n_in,
                        int8_t* dst_codes, float* dst_scales, void* stream) {
    if (n_rows <= 0) return;
    if (!q6k_weights || !token_ids || !dst_codes || !dst_scales || !valid_q6k_nin(n_in) || n_vocab <= 0) {
        basalt::log::error("basalt", "q6k_unpack_i8_rows: invalid args (n_rows %d, n_vocab %d, n_in %d)", n_rows, n_vocab,
                           n_in);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    const dim3 grid((unsigned) ((n_rows + WPB - 1) / WPB));
    const dim3 block(WPB * WARP);
    if (n_in == 2048) {
        q6k_unpack_i8_rows_kernel<8><<<grid, block, 0, s>>>((const Q6KBlock*) q6k_weights, token_ids, n_rows, n_vocab,
                                                            dst_codes, dst_scales);
    } else {
        q6k_unpack_i8_rows_kernel<10><<<grid, block, 0, s>>>((const Q6KBlock*) q6k_weights, token_ids, n_rows, n_vocab,
                                                             dst_codes, dst_scales);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_unpack_i8_rows: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
