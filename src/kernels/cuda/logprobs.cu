// src/kernels/cuda/logprobs.cu - a pick's log probability and its row's likeliest tokens (see the header).
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cub/block/block_merge_sort.cuh>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kPart = 4 + 2 * kLogprobMaxTop;   // a chunk's scratch: max, (pad), exp sum (double), top ids, top values
constexpr int kMaxVocab = 1 << 20;              // the widest head the merge's shared memory holds

// the better of two (value, id) entries: the larger value, ties to the lower id
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }
// ranked after (pv, pi): what the next argmax round may take
__device__ __forceinline__ bool after(float v, int i, float pv, int pi) { return v < pv || (v == pv && i > pi); }

// The block's best (value, id) of every thread's own `bv`/`bi`: within each warp, then across the warps through shared
// memory. Every thread gets the result.
__device__ void block_best(float& bv, int& bi, float* s_v, int* s_i, int tid) {
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if ((tid & 31) == 0) { s_v[tid >> 5] = bv; s_i[tid >> 5] = bi; }
    __syncthreads();
    bv = s_v[0];
    bi = s_i[0];
    for (int w = 1; w < kWarps; ++w)
        if (better(s_v[w], s_i[w], bv, bi)) { bv = s_v[w]; bi = s_i[w]; }
    __syncthreads();
}

// chunk `chunk` of row `row`: its max, the sum of exp(x - max) and its `top` likeliest entries (raw logits)
__device__ void chunk_stage(const float* __restrict__ logits, int n_vocab, int top, float* __restrict__ scratch, int chunk,
                            int row, int tid) {
    __shared__ float s_x[kLogprobChunk];
    __shared__ float s_v[kWarps];
    __shared__ int s_i[kWarps];
    __shared__ double s_d[kWarps];
    const int i0 = chunk * kLogprobChunk;
    const int n = min(kLogprobChunk, n_vocab - i0);
    const float* src = logits + (size_t) row * (size_t) n_vocab + i0;
    float mx = -INFINITY;
    for (int i = tid; i < n; i += kThreads) { s_x[i] = src[i]; mx = fmaxf(mx, s_x[i]); }
    float bv = mx;
    int bi = 0;
    block_best(bv, bi, s_v, s_i, tid);   // (the max; the ids are not read)
    mx = bv;
    double sum = 0.0;
    if (isfinite(mx)) {
        for (int i = tid; i < n; i += kThreads) sum += (double) expf(s_x[i] - mx);
    } else if (mx > 0.0f) {
        for (int i = tid; i < n; i += kThreads) sum += s_x[i] == mx ? 1.0 : 0.0;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((tid & 31) == 0) s_d[tid >> 5] = sum;
    __syncthreads();
    float* part = scratch + ((size_t) row * row_logprobs_chunks(n_vocab) + chunk) * kPart;
    if (tid == 0) {
        double total = 0.0;
        for (int w = 0; w < kWarps; ++w) total += s_d[w];
        part[0] = mx;
        reinterpret_cast<double*>(part)[1] = total;
    }
    float pv = INFINITY;
    int pi = -1;
    for (int j = 0; j < top; ++j) {
        bv = -INFINITY;
        bi = 0x7fffffff;
        for (int i = tid; i < n; i += kThreads)
            if (after(s_x[i], i0 + i, pv, pi) && better(s_x[i], i0 + i, bv, bi)) { bv = s_x[i]; bi = i0 + i; }
        block_best(bv, bi, s_v, s_i, tid);
        if (tid == 0) {
            reinterpret_cast<int*>(part)[4 + j] = bi;
            part[4 + kLogprobMaxTop + j] = bv;
        }
        pv = bv;
        pi = bi;
    }
}

// row `row`: the chunks merged in order, then the top entries among their candidates
__device__ void merge_stage(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ picks, int top,
                            float* __restrict__ out, const float* __restrict__ scratch, int row, int tid) {
    __shared__ float s_v[kWarps];
    __shared__ int s_i[kWarps];
    __shared__ double s_lse;
    __shared__ double s_inf_lp;
    __shared__ double s_c[(kMaxVocab + kLogprobChunk - 1) / kLogprobChunk];
    const int nc = row_logprobs_chunks(n_vocab);
    const float* parts = scratch + (size_t) row * nc * kPart;
    float* o = out + (size_t) row * kLogprobStride;
    float bv = -INFINITY;
    int bi = 0;
    for (int c = tid; c < nc; c += kThreads) bv = fmaxf(bv, parts[(size_t) c * kPart]);
    block_best(bv, bi, s_v, s_i, tid);   // (the max; the ids are not read)
    const float mx = bv;
    for (int c = tid; c < nc; c += kThreads) {   // each chunk's sum rescaled to the row's max, one thread a chunk
        const float cmx = parts[(size_t) c * kPart];
        const double csum = reinterpret_cast<const double*>(parts + (size_t) c * kPart)[1];
        if (isfinite(mx)) {
            s_c[c] = isfinite(cmx) ? csum * exp((double) cmx - (double) mx) : 0.0;
        } else if (mx > 0.0f) {
            s_c[c] = cmx == mx ? csum : 0.0;
        } else {
            s_c[c] = 0.0;
        }
    }
    __syncthreads();
    if (tid == 0) {
        double sum = 0.0;
        for (int c = 0; c < nc; ++c) sum += s_c[c];   // in chunk order
        const double lse = isfinite(mx) ? ((double) mx + log(sum)) : (mx > 0.0f ? (double) INFINITY : (double) -INFINITY);
        const double inf_lp = (mx > 0.0f && sum > 0.0) ? (sum > 1.0 ? -log(sum) : 0.0) : (double) -INFINITY;
        s_lse = lse;
        s_inf_lp = inf_lp;
        const int pick = picks[row];
        if (pick >= 0 && pick < n_vocab) {
            const float lp = logits[(size_t) row * n_vocab + pick];
            if (isfinite(mx)) o[0] = (float) ((double) lp - lse);
            else if (mx > 0.0f) o[0] = lp == mx ? (float) inf_lp : -INFINITY;
            else o[0] = -INFINITY;
        } else {
            o[0] = -INFINITY;
        }
        o[1] = (float) lse;
    }
    __syncthreads();
    const double lse = s_lse;
    const double inf_lp = s_inf_lp;
    const int nk = nc * top;   // candidates: `top` per chunk (a short last chunk pads with -inf)
    float pv = INFINITY;
    int pi = -1;
    for (int j = 0; j < top; ++j) {
        bv = -INFINITY;
        bi = 0x7fffffff;
        for (int k = tid; k < nk; k += kThreads) {
            const float* part = parts + (size_t) (k / top) * kPart;
            const int id = reinterpret_cast<const int*>(part)[4 + k % top];
            const float v = part[4 + kLogprobMaxTop + k % top];
            if (id < n_vocab && after(v, id, pv, pi) && better(v, id, bv, bi)) { bv = v; bi = id; }
        }
        block_best(bv, bi, s_v, s_i, tid);
        if (tid == 0) {
            const bool real = bi < n_vocab;
            reinterpret_cast<int*>(o)[2 + 2 * j] = real ? bi : -1;
            if (!real) {
                o[3 + 2 * j] = -INFINITY;
            } else if (isfinite(mx)) {
                o[3 + 2 * j] = (float) ((double) bv - lse);
            } else if (mx > 0.0f) {
                o[3 + 2 * j] = bv == mx ? (float) inf_lp : -INFINITY;
            } else {
                o[3 + 2 * j] = -INFINITY;
            }
        }
        pv = bv;
        pi = bi;
    }
}

__global__ void __launch_bounds__(kThreads) chunk_kernel(const float* __restrict__ logits, int n_vocab, int top,
                                                         float* __restrict__ scratch) {
    chunk_stage(logits, n_vocab, top, scratch, (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x);
}

__global__ void __launch_bounds__(kThreads) merge_kernel(const float* __restrict__ logits, int n_vocab,
                                                         const int32_t* __restrict__ picks, int top,
                                                         float* __restrict__ out, const float* __restrict__ scratch) {
    merge_stage(logits, n_vocab, picks, top, out, scratch, (int) blockIdx.x, (int) threadIdx.x);
}

// ---- raw top-k logits (no logsumexp; ties prefer lower token id; key 0 is below every non-NaN score/id)

struct RawGreater {
    __device__ __forceinline__ bool operator()(uint64_t l, uint64_t r) const { return l > r; }
};
__device__ __forceinline__ uint32_t raw_score_bits(float v) {
    if (v == 0.0f) v = 0.0f;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) != 0 ? ~b : (b ^ 0x80000000u);
}
__device__ __forceinline__ uint64_t raw_order_key(float v, int32_t id) {
    if (isnan(v)) return 0ull;
    return ((uint64_t) raw_score_bits(v) << 32) | (uint32_t) (0xffffffffu - (uint32_t) id);
}
__device__ __forceinline__ float raw_score_of(uint64_t key) {
    const uint32_t o = (uint32_t) (key >> 32);
    return __uint_as_float((o & 0x80000000u) != 0 ? (o ^ 0x80000000u) : ~o);
}
__device__ __forceinline__ int32_t raw_id_of(uint64_t key) {
    return key == 0 ? -1 : (int32_t) (0xffffffffu - (uint32_t) key);
}

using RawBlockSort = cub::BlockMergeSort<uint64_t, 256, 8>;

__global__ void __launch_bounds__(256, 2) topk_logits_chunk_kernel(const float* __restrict__ logits, int n_vocab,
                                                                   int top, uint64_t* __restrict__ partial,
                                                                   int n_chunks) {
    __shared__ typename RawBlockSort::TempStorage sort_storage;
    pdl_wait();
    const int chunk = (int) blockIdx.x;
    const int row = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int i0 = chunk * kRawTopkChunk;
    const float* src = logits + (size_t) row * (size_t) n_vocab;
    uint64_t keys[8];
    if (i0 + kRawTopkChunk <= n_vocab && (((uintptr_t) (src + i0)) & 15u) == 0) {
        const float4* src4 = reinterpret_cast<const float4*>(src + i0);
        const float4 v0 = __ldcg(src4 + tid);
        const float4 v1 = __ldcg(src4 + 256 + tid);
        const int base0 = i0 + tid * 4;
        const int base1 = i0 + 1024 + tid * 4;
        keys[0] = raw_order_key(v0.x, base0 + 0);
        keys[1] = raw_order_key(v0.y, base0 + 1);
        keys[2] = raw_order_key(v0.z, base0 + 2);
        keys[3] = raw_order_key(v0.w, base0 + 3);
        keys[4] = raw_order_key(v1.x, base1 + 0);
        keys[5] = raw_order_key(v1.y, base1 + 1);
        keys[6] = raw_order_key(v1.z, base1 + 2);
        keys[7] = raw_order_key(v1.w, base1 + 3);
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int id = i0 + tid + j * 256;
            keys[j] = id < n_vocab ? raw_order_key(__ldcg(src + id), id) : 0ull;
        }
    }
    RawBlockSort(sort_storage).Sort(keys, RawGreater{});
    uint64_t* dst = partial + ((size_t) row * (size_t) n_chunks + (size_t) chunk) * kRawTopkMax;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int rank = tid * 8 + j;
        if (rank < top) dst[rank] = keys[j];
    }
}

__global__ void __launch_bounds__(256, 2) topk_logits_merge_kernel(const uint64_t* __restrict__ partial, int n_chunks,
                                                                   int top, float* __restrict__ out, int stride,
                                                                   int col0, int block, int per) {
    __shared__ typename RawBlockSort::TempStorage sort_storage;
    pdl_wait();
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const uint64_t* src = partial + (size_t) row * (size_t) n_chunks * kRawTopkMax;
    const int total = n_chunks * top;
    uint64_t keys[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int p = tid + j * 256;
        if (p < total) {
            const int c = p / top, r = p - c * top;
            keys[j] = src[(size_t) c * kRawTopkMax + r];
        } else {
            keys[j] = 0ull;
        }
    }
    RawBlockSort(sort_storage).Sort(keys, RawGreater{});
    const int g = col0 + row;
    const int dst_row = (g / per) * block + (block - per) + (g % per);
    float* o = out + (size_t) dst_row * (size_t) stride;
    if (tid == 0) {
        o[0] = 0.0f;
        o[1] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int rank = tid * 8 + j;
        if (rank < top) {
            o[2 + 2 * rank] = __int_as_float(raw_id_of(keys[j]));
            o[3 + 2 * rank] = raw_score_of(keys[j]);
        }
    }
    pdl_launch_dependents();
}

}  // namespace

void row_logprobs(const float* logits, int n_rows, int n_vocab, const int32_t* picks, int top, float* out, float* scratch,
                  void* stream) {
    if (n_rows <= 0 || n_vocab <= 0 || n_vocab > kMaxVocab) return;
    top = top < 0 ? 0 : top > kLogprobMaxTop ? kLogprobMaxTop : top;
    const cudaStream_t st = (cudaStream_t) stream;
    chunk_kernel<<<dim3((unsigned) row_logprobs_chunks(n_vocab), (unsigned) n_rows), kThreads, 0, st>>>(logits, n_vocab, top,
                                                                                                        scratch);
    merge_kernel<<<n_rows, kThreads, 0, st>>>(logits, n_vocab, picks, top, out, scratch);
}

void row_topk_raw(const float* logits, int n_rows, int n_vocab, int top, float* out, int stride, int col0,
                  int block, int per, void* scratch, void* stream) {
    if (n_rows <= 0 || !row_topk_raw_supported(n_vocab, top) || per < 1 || block < per || !logits || !out || !scratch ||
        !stream)
        return;
    const int n_chunks = (n_vocab + kRawTopkChunk - 1) / kRawTopkChunk;
    const cudaStream_t st = (cudaStream_t) stream;
    uint64_t* partial = static_cast<uint64_t*>(scratch);
    launch_pdl(topk_logits_chunk_kernel, dim3((unsigned) n_chunks, (unsigned) n_rows), dim3(256), 0, st, logits,
               n_vocab, top, partial, n_chunks);
    launch_pdl(topk_logits_merge_kernel, dim3((unsigned) n_rows), dim3(256), 0, st, (const uint64_t*) partial,
               n_chunks, top, out, stride, col0, block, per);
}

}  // namespace basalt::kernels
