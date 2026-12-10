// include/basalt/kernels/gdn_commit.cuh - the GDN commit's device code (no kernels): the conv history and the
// recurrent state replayed over a window's accepted rows, from the rows dec_gdn_rec stored (gdn_window.hpp).
// Shared by the plain commit (src/kernels/cuda/gdn_commit.cu) and the commit variants a model schedules itself.
#pragma once

#include "basalt/kernels/gdn_window.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::gdn_dev {

constexpr int S = 128;          // GDN state size
constexpr int RG = 4;
constexpr int RPG = S / RG;

__device__ __forceinline__ float* commit_conv_ptr(const GdnCommitLayers& a, int l) {
    if (a.conv_state != nullptr) return a.conv_state + (size_t) l * a.conv_stride;
    const size_t s_words = a.state_bf16 ? ((size_t) S * a.h_v * S) / 2 : (size_t) S * a.h_v * S;
    return a.state + (size_t) l * a.state_stride + s_words;
}

__device__ __forceinline__ void gdn_conv_commit_n(float* __restrict__ hist, const float* __restrict__ qkv, int C, int n,
                                                  int c) {
    if (c >= C) return;
    if (n <= 0) return;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;          // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}


// One state item's cold state rows in registers + double-buffered shared memory for token inputs (k, v, gate, beta),
// so the next item's DRAM reads are in flight via registers + cp.async without inflating per-thread register pressure.
template <int MAXT>
struct CommitPre {
    float s[RPG];
};

template <int MAXT>
struct CommitSmem {
    float sk[2][MAXT][S];
    float sv[2][MAXT][32];
    float sg[2][MAXT];
    float sb[2][MAXT];
    float red[2][RG][32];
};

__device__ __forceinline__ void commit_cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                 :: "r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
}

template <int KEEP>
__device__ __forceinline__ void commit_cp_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(KEEP) : "memory");
}

template <int MAXT>
__device__ __forceinline__ void commit_pre_load(const GdnCommitLayers& a, int per_layer, int n, int i, int slot,
                                                CommitSmem<MAXT>& sm, CommitPre<MAXT>& p) {
    const int l = i / per_layer, j = i - l * per_layer;
    const int head = j >> 2, cblk = j & 3;
    const float* hbuf = a.h + (size_t) l * a.h_stride;
    const float* gate = a.gate + (size_t) l * a.gb_stride;
    const float* beta = a.beta + (size_t) l * a.gb_stride;
    const int col_local = threadIdx.x, rg = threadIdx.y;
    const int col = cblk * 32 + col_local;
    const int tid = rg * 32 + col_local;
    const int qk = S * a.h_k;
    const int qh = head % a.h_k;
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= n) break;
        const float* ht = hbuf + (size_t) t * a.C;
        commit_cp_async4(&sm.sk[slot][t][tid], ht + qk + qh * S + tid);
        if (rg == 0) commit_cp_async4(&sm.sv[slot][t][col_local], ht + 2 * qk + head * S + col);
    }
    if (tid < n) {
        commit_cp_async4(&sm.sg[slot][tid], gate + (size_t) tid * a.h_v + head);
        commit_cp_async4(&sm.sb[slot][tid], beta + (size_t) tid * a.h_v + head);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    const size_t row_stride = (size_t) a.h_v * S;
    if (a.state_bf16) {
        const __half* base16 = reinterpret_cast<const __half*>(a.state + (size_t) l * a.state_stride) +
                               ((size_t) (rg * RPG) * a.h_v + head) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) p.s[r] = __half2float(base16[r * row_stride]);
    } else {
        const float* base = a.state + (size_t) l * a.state_stride + ((size_t) (rg * RPG) * a.h_v + head) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) p.s[r] = base[r * row_stride];
    }
}

// The step-commit math (gdn_step_commit_block) on state registers and cp.async-staged shared-memory token inputs.
template <int MAXT>
__device__ __forceinline__ void commit_pre_run(const GdnCommitLayers& a, int per_layer, int n, int i, int slot,
                                               CommitSmem<MAXT>& sm, CommitPre<MAXT>& p) {
    const int l = i / per_layer, j = i - l * per_layer;
    const int head = j >> 2, cblk = j & 3;
    const int col_local = threadIdx.x, rg = threadIdx.y;
    const int col = cblk * 32 + col_local;
    __syncthreads();
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= n) break;
        const float gt = __expf(sm.sg[slot][t]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(p.s[r], sm.sk[slot][t][rg * RPG + r], kv);
        sm.red[t & 1][rg][col_local] = kv;
        __syncthreads();
        const float kv_col = sm.red[t & 1][0][col_local] + sm.red[t & 1][1][col_local] + sm.red[t & 1][2][col_local] +
                             sm.red[t & 1][3][col_local];
        const float delta = (sm.sv[slot][t][col_local] - gt * kv_col) * sm.sb[slot][t];
#pragma unroll
        for (int r = 0; r < RPG; ++r) p.s[r] = fmaf(gt, p.s[r], sm.sk[slot][t][rg * RPG + r] * delta);
    }
    const size_t row_stride = (size_t) a.h_v * S;
    if (a.state_bf16) {
        __half* base16 = reinterpret_cast<__half*>(a.state + (size_t) l * a.state_stride) +
                         ((size_t) (rg * RPG) * a.h_v + head) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) base16[r * row_stride] = __float2half_rn(fminf(fmaxf(p.s[r], -65504.0f), 65504.0f));
    } else {
        float* base = a.state + (size_t) l * a.state_stride + ((size_t) (rg * RPG) * a.h_v + head) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = p.s[r];
    }
    __syncthreads();
}

// The grid-stride items with the next state item's loads issued before the current item runs (n <= MAXT rows).
template <int MAXT>
__device__ __forceinline__ void commit_layers_body(const GdnCommitLayers& a, int n, int conv_blocks) {
    __shared__ CommitSmem<MAXT> sm;
    const int per_state = a.h_v * (S / 32), per_layer = per_state + conv_blocks, total = per_layer * a.n_layers;
    const int step = gridDim.x;
    CommitPre<MAXT> cur, nxt;
    const bool states = a.conv_only == 0;
    int cur_slot = 0;
    bool cur_state = states && (int) blockIdx.x < total && (int) blockIdx.x % per_layer < per_state;
    if (cur_state) commit_pre_load(a, per_layer, n, blockIdx.x, cur_slot, sm, cur);
    for (int i = blockIdx.x; i < total; i += step) {
        const int in = i + step;
        const bool next_state = states && in < total && in % per_layer < per_state;
        if (!states && i % per_layer < per_state) continue;   // the state was written by its window
        const int nxt_slot = cur_slot ^ 1;
        if (next_state) commit_pre_load(a, per_layer, n, in, nxt_slot, sm, nxt);
        if (cur_state) {
            if (next_state) commit_cp_wait<1>();
            else commit_cp_wait<0>();
            commit_pre_run(a, per_layer, n, i, cur_slot, sm, cur);
        } else {
            const int l = i / per_layer, j = i - l * per_layer;
            gdn_conv_commit_n(commit_conv_ptr(a, l),
                              a.qkv + (size_t) l * a.h_stride, a.C, n,
                              (j - per_state) * 32 * RG + threadIdx.y * 32 + threadIdx.x);
        }
        cur_state = next_state;
        if (next_state) {
            cur = nxt;
            cur_slot = nxt_slot;
        }
    }
}

}  // namespace basalt::kernels::gdn_dev
