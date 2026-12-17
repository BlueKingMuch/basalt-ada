// src/models/deepseek41/ops.cu - small device helpers for the DeepSeek layer loop.
#include "models/deepseek41/ops.hpp"

#include "basalt/models/deepseek41/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>

namespace basalt::models::deepseek41 {
namespace {

__global__ void k_add(const float* a, const float* b, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void k_wsum(const float* rows, const float* w, int n_rows, int n, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.f;
    for (int k = 0; k < n_rows; ++k) s += w[k] * rows[(size_t) k * n + i];
    out[i] = s;
}

__global__ void k_wsum_ptrs(RowPtrs r, const float* w, int n_rows, int n, float* out, const float* add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = k < n_rows ? r.p[k][i] : 0.f;   // all loads in flight before the sum
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (k < n_rows) s += w[k] * v[k];
    out[i] = add ? s + add[i] : s;
}

__global__ void k_wsum_window(WindowRowPtrs r, const float* w, int n_rows, int n, float* out, const float* add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = blockIdx.y;
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = k < n_rows ? r.p[t * n_rows + k][i] : 0.f;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (k < n_rows) s += w[t * n_rows + k] * v[k];
    out[(size_t) t * n + i] = add ? s + add[(size_t) t * n + i] : s;
}

__global__ void k_copy_words(const int* src, int* dst, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

template <int N>
struct PutWords {
    int w[N];
};

template <int N>
__global__ void k_put_words(const PutWords<N> s, int* dst, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = s.w[i];
}

__global__ void k_copy_rows(const float4* __restrict__ src, float4* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void k_broadcast_hc4_vec(const float4* __restrict__ src, float4* __restrict__ dst, size_t total4, int n4) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const size_t t = idx / (size_t) n4;
    const int e = (int) (idx - t * (size_t) n4);
    const float4 v = src[idx];
    float4* row = dst + t * 4 * (size_t) n4 + e;
    row[0] = v;
    row[n4] = v;
    row[2 * n4] = v;
    row[3 * n4] = v;
}

__global__ void k_broadcast_hc4_scalar(const float* __restrict__ src, float* __restrict__ dst, size_t total, int n) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t t = idx / (size_t) n;
    const int e = (int) (idx - t * (size_t) n);
    const float v = src[idx];
    float* row = dst + t * 4 * (size_t) n + e;
    row[0] = v;
    row[n] = v;
    row[2 * n] = v;
    row[3 * n] = v;
}

constexpr int kArgmaxBlocks = 64;
struct ArgmaxWs {
    float val[kArgmaxBlocks];
    int idx[kArgmaxBlocks];
    unsigned done;
};

// First largest value wins on ties (lowest index), as a sequential scan with a strict > does.
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

// Each block scans a strided slice; the last block to finish reduces the block results.
__global__ void k_argmax(const float* x, int n, int* out, ArgmaxWs* ws) {
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ bool last;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (better(x[i], i, bv, bi)) bv = x[i], bi = i;
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = bv, si[threadIdx.x >> 5] = bi;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        bv = threadIdx.x < nw ? sv[threadIdx.x] : -INFINITY;
        bi = threadIdx.x < nw ? si[threadIdx.x] : 0x7fffffff;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (better(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if (threadIdx.x == 0) {
            ws->val[blockIdx.x] = bv;
            ws->idx[blockIdx.x] = bi;
            __threadfence();
            last = atomicInc(&ws->done, gridDim.x - 1) == gridDim.x - 1;
        }
    }
    __syncthreads();
    if (!last || threadIdx.x >= 32) return;
    __threadfence();
    bv = -INFINITY;
    bi = 0x7fffffff;
    for (int b = threadIdx.x; b < gridDim.x; b += 32) {
        const float v = *(volatile float*) &ws->val[b];
        const int i = *(volatile int*) &ws->idx[b];
        if (better(v, i, bv, bi)) bv = v, bi = i;
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if (threadIdx.x == 0) *out = bi == 0x7fffffff ? 0 : bi;
}

__global__ void k_engram_dequant_ext_fp8(const uint8_t* __restrict__ raw, float* __restrict__ out, size_t n_rows) {
    __shared__ uint8_t s_scales[8];
    for (size_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        const uint8_t* row_ptr = raw + row * 264;
        if (threadIdx.x < 8) s_scales[threadIdx.x] = row_ptr[256 + threadIdx.x];
        __syncthreads();
        const uint32_t code = row_ptr[threadIdx.x];
        const int scale = s_scales[threadIdx.x >> 5];
        const uint32_t mag = code & 127u;
        float val = 0.f;
        if (mag != 127u && scale != 255) {
            const uint32_t exp = mag >> 3;
            const uint32_t man = mag & 7u;
            const float step = exp ? __uint_as_float((117u + exp) << 23) : 0x1p-9f;
            val = static_cast<float>(exp ? 8u + man : man) * step;
            if (code & 128u) val = -val;
            if (scale >= 10 && scale <= 246) {
                val *= __uint_as_float(static_cast<uint32_t>(scale) << 23);
            } else {
                val = ldexpf(val, scale - 127);
            }
        }
        out[row * 256 + threadIdx.x] = val;
        __syncthreads();
    }
}

}  // namespace

size_t argmax_workspace_bytes() { return sizeof(ArgmaxWs); }

void argmax_index(const float* x, int n, int32_t* out, void* ws, void* stream) {
    k_argmax<<<kArgmaxBlocks, 256, 0, (cudaStream_t) stream>>>(x, n, out, (ArgmaxWs*) ws);
}

void weighted_sum_window(const WindowRowPtrs& rows, const float* w, int n_tokens, int n_rows, int n, float* out,
                         void* stream, const float* add) {
    k_wsum_window<<<dim3((n + 255) / 256, n_tokens), 256, 0, (cudaStream_t) stream>>>(rows, w, n_rows, n, out, add);
}

void argmax_rows(const float* x, int n_rows, int n, int32_t* out, void* ws, void* stream) {
    for (int r = 0; r < n_rows; ++r) argmax_index(x + (size_t) r * n, n, out + r, ws, stream);
}

void copy_words(const void* src, void* dst, int n_words, void* stream) {
    k_copy_words<<<1, 64, 0, (cudaStream_t) stream>>>((const int*) src, (int*) dst, n_words);
}

void put_words(const void* src, void* dst, int n_words, void* stream) {
    if (n_words <= kPutWords) {
        PutWords<kPutWords> s{};
        std::memcpy(s.w, src, (size_t) n_words * 4);
        k_put_words<kPutWords><<<1, kPutWords, 0, (cudaStream_t) stream>>>(s, (int*) dst, n_words);
        return;
    }
    for (int w0 = 0; w0 < n_words; w0 += kPutWordsWide) {
        const int n = std::min(kPutWordsWide, n_words - w0);
        PutWords<kPutWordsWide> s;
        std::memcpy(s.w, (const int*) src + w0, (size_t) n * 4);
        k_put_words<kPutWordsWide><<<1, 1024, 0, (cudaStream_t) stream>>>(s, (int*) dst + w0, n);
    }
}

void copy_rows(const float* src, float* dst, int n, void* stream) {
    const int n4 = n / 4;
    k_copy_rows<<<(n4 + 255) / 256, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const float4*>(src),
                                                                      reinterpret_cast<float4*>(dst), n4);
}

void broadcast_hc4(const float* src, float* dst, int n_tokens, int n, void* stream) {
    if (n_tokens <= 0 || n <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    if ((n & 3) == 0 && ((uintptr_t) src & 15) == 0 && ((uintptr_t) dst & 15) == 0) {
        const int n4 = n / 4;
        const size_t total4 = (size_t) n_tokens * (size_t) n4;
        const unsigned int blocks = (unsigned int) ((total4 + 255) / 256);
        k_broadcast_hc4_vec<<<blocks, 256, 0, st>>>(reinterpret_cast<const float4*>(src), reinterpret_cast<float4*>(dst),
                                                    total4, n4);
    } else {
        const size_t total = (size_t) n_tokens * (size_t) n;
        const unsigned int blocks = (unsigned int) ((total + 255) / 256);
        k_broadcast_hc4_scalar<<<blocks, 256, 0, st>>>(src, dst, total, n);
    }
}

void weighted_sum_row_ptrs(const RowPtrs& rows, const float* w, int n_rows, int n, float* out, void* stream,
                           const float* add) {
    k_wsum_ptrs<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(rows, w, n_rows, n, out, add);
}

void weighted_sum_rows(const float* rows, const float* w, int n_rows, int n, float* out, void* stream) {
    k_wsum<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(rows, w, n_rows, n, out);
}

void rms_norm(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream) {
    rms_norm_rows(x, w, n_tokens, n, eps, out, stream);
}

void add_inplace(float* out, const float* a, int n, void* stream) { add(out, a, out, n, stream); }

void add(const float* a, const float* b, float* out, int n, void* stream) {
    k_add<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(a, b, out, n);
}

void engram_dequant_ext_fp8(const uint8_t* raw, float* out, size_t n_rows, void* stream) {
    if (n_rows == 0) return;
    const unsigned int blocks = static_cast<unsigned int>(std::min<size_t>(n_rows, 1048576));
    k_engram_dequant_ext_fp8<<<blocks, 256, 0, (cudaStream_t) stream>>>(raw, out, n_rows);
}

__global__ void k_vram_window_plan(const int32_t* __restrict__ ids, const uint64_t* __restrict__ res_ptr, int n_ids, int K,
                                   int n_expert, unsigned long long* __restrict__ grp_ptr,
                                   int32_t* __restrict__ grp_start, int32_t* __restrict__ n_groups,
                                   int32_t* __restrict__ ent_dst, int32_t* __restrict__ ent_tok) {
    // One lane per route. Within each warp matching lanes share a leader and a count.
    // Compare with the other warps only, keeping groups and their rows in first-seen order.
    extern __shared__ int routes[];
    __shared__ unsigned totals[1024 / 32];   // at most one CTA
    const int r = threadIdx.x, lane = r % 32, warp = r / 32;
    const int id = r < n_ids ? ids[r] : -1;
    const uint64_t ptr = id >= 0 && id < n_expert ? res_ptr[id] : 0;
    const int e = ptr ? id : -1;
    const unsigned same = __match_any_sync(0xffffffffu, e);
    int first = r - lane + __ffs(same) - 1;
    int rank = __popc(same & ((1u << lane) - 1));
    int count = __popc(same);
    routes[r] = e;
    __syncthreads();
    if (ptr) {
        for (int i = 0; i < warp * 32; ++i) {
            if (routes[i] == e) {
                first = min(first, i);
                ++rank;
            }
        }
        if (rank == 0)
            for (int i = (warp + 1) * 32; i < n_ids; ++i) count += routes[i] == e;
    }

    // Scan two counters together. Neither the group count nor the entry count can exceed blockDim.x.
    const bool leader = ptr && rank == 0;
    unsigned sum = leader ? (1u << 16) + count : 0;
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const unsigned prev = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= d) sum += prev;
    }
    if (lane == 31) totals[warp] = sum;
    __syncthreads();   // the id array is now free to hold the group offsets
    for (int i = 0; i < warp; ++i) sum += totals[i];
    const int groups = sum >> 16;
    const int end = sum & 0xffff;
    if (leader) {
        grp_ptr[groups - 1] = ptr;
        grp_start[groups - 1] = end - count;
        routes[r] = end - count;
    }
    if (r == n_ids - 1) {
        *n_groups = groups;
        grp_start[groups] = end;
    }
    __syncthreads();
    if (ptr) {
        const int pos = routes[first] + rank;
        ent_dst[pos] = r;
        ent_tok[pos] = r / K;
    }
}

void vram_window_plan(const int32_t* ids, const uint64_t* res_ptr, int n_ids, int K, int n_expert,
                      unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst,
                      int32_t* ent_tok, void* stream) {
    if (n_ids <= 0 || K <= 0) return;
    static_assert(kWindowRowPtrs <= 1024, "a window of router entries must fit one CTA");
    const int threads = (n_ids + 31) / 32 * 32;
    k_vram_window_plan<<<1, threads, threads * sizeof(int), (cudaStream_t) stream>>>(
        ids, res_ptr, n_ids, K, n_expert, grp_ptr, grp_start, n_groups, ent_dst, ent_tok);
}

}  // namespace basalt::models::deepseek41
