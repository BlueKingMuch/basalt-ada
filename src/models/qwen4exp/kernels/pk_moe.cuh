// src/models/qwen4exp/kernels/pk_moe.cuh - see include/basalt/models/qwen4exp/kernels/pk_moe.hpp.  Included at the end of iq_kernels.cu, after
// dec_moe.cuh: it runs that file's gate/up items (gu2::pair), SwiGLU (dm_swiglu_q8) and down items (dm_down_item).
#include "basalt/models/qwen4exp/kernels/pk_moe.hpp"
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int kPkSpan = 64;                         // output columns per down item
constexpr int kPkSyncArrive = 0, kPkSyncShared = 1, kPkSyncGroups = 2, kPkSyncSpans = 2 + kDmCap;
constexpr int kPkSyncGuNext = kPkSyncSpans + 64, kPkSyncDnNext = kPkSyncGuNext + 1;
static_assert(kPkSyncDnNext < kPkSyncWords, "sync words");

template<int TG, int KC>
struct PkShared {
    static constexpr int kMaxEnt = (KC == 64) ? 16 : kDmMaxEnt;
    static constexpr int kHqBlocks = (KC == 64) ? 16 : 20;
    alignas(16) uint32_t grid[gu2::Fmt2<TG>::kGridWords];
    alignas(16) block_q8_1 hq[kMaxEnt * kHqBlocks];     // one group's SwiGLU rows (n_ff == 512 or 640)
    alignas(16) float out[kMaxEnt * kPkSpan];           // one down item's rows per entry
    alignas(16) int32_t key[kDmCap];
    int32_t ids[kDmCap], kind[kDmCap], first[kDmCap], cnt[kDmCap], gstart[kDmCap], gidx[kDmCap], pos[kDmCap];
    int32_t start[kDmCap + 1], tok[kDmCap], dst[kDmCap];
    unsigned long long p[kDmCap], gptr[kDmCap];
    int32_t ng, ne, last, gu_it, dn_it;
};

// optional stage stamps (PkMoeArgs::trace): device nanosecond clock folded into min/max/sum slots
__device__ __forceinline__ unsigned long long pk_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ void pk_tmin(unsigned long long* t, int slot) { atomicMin(t + slot, pk_now()); }
__device__ __forceinline__ void pk_tmax(unsigned long long* t, int slot) { atomicMax(t + slot, pk_now()); }

__device__ __forceinline__ unsigned int ld_acquire_gpu(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release_gpu(unsigned int* p, unsigned int v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void red_release_add_gpu(unsigned int* p, unsigned int v) {
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ unsigned int pk_arrive(unsigned int* p) {
    unsigned int v;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// every block builds the window's grouping from the ids (dm_glue_gu_kernel's plan for the VRAM tier)
template<int TG, int KC>
__device__ __forceinline__ void pk_plan(PkShared<TG, KC>& sm, const PkMoeArgs& a, int tid) {
    const int n = a.n_tok * a.k;
    const int32_t e0 = tid < n ? __ldcg(a.ids + tid) : -1;
    unsigned long long praw = 0ull;
    if (e0 >= 0 && e0 < a.n_expert) {
        if (a.ptab != nullptr) {
            praw = a.ptab[e0];
        } else if (a.res != nullptr && a.cache_base != nullptr) {
            const int32_t sl = a.res[e0];
            if (sl >= 0) {
                const unsigned long long off = a.slot_off ? a.slot_off[sl]
                                                          : (unsigned long long) sl * (unsigned long long) a.blob;
                praw = (unsigned long long) (uintptr_t) (a.cache_base + off);
            }
        }
    }
    if (tid < n) sm.ids[tid] = e0;
    __syncthreads();
    int32_t key = -1;
    if (tid < n) {
        bool ok = e0 >= 0 && e0 < a.n_expert;
        for (int j = tid - tid % a.k; ok && j < tid; ++j) ok = sm.ids[j] != e0;
        const unsigned long long p = ok ? praw : 0ull;
        sm.p[tid] = p;
        sm.kind[tid] = p != 0ull ? 0 : -1;
        key = p != 0ull ? e0 : -1;
    }
    if (tid < kDmCap) sm.key[tid] = key;
    __syncthreads();
    int first = 0, rank = 0;
    dm_group_keys(sm.key, n, tid, sm.first, sm.cnt, sm.gstart, sm.gidx, sm.start, &sm.ng, &sm.ne, first, rank);
    if (tid < n && sm.kind[tid] == 0) {
        const int pos = sm.gstart[first] + rank;
        sm.pos[tid] = pos;
        sm.tok[pos] = tid / a.k;
        sm.dst[pos] = tid;
        if (sm.first[tid]) sm.gptr[sm.gidx[tid]] = sm.p[tid];
    }
    __syncthreads();
}

// the weighted sum of one 64-column span (dm_combine4_kernel's arithmetic: rows added to +0.0, the products
// accumulated in expert order, the shared row last)
template<int KK>
__device__ __forceinline__ void pk_combine_span(const PkMoeArgs& a, const NativeExpertLayout& L, int sp, int tid) {
    const int64_t N = L.n_embd;
    const int total = a.n_tok * (kPkSpan / 4);
    for (int i = tid; i < total; i += 256) {
        const int tk = i / (kPkSpan / 4), col = sp * kPkSpan + (i % (kPkSpan / 4)) * 4;
        if (col >= N) continue;
        float4 v[KK];
        float w[KK];
#pragma unroll
        for (int j = 0; j < KK; ++j) {
            w[j] = __ldcg(a.weights + tk * KK + j);
            const float4 p = __ldcg(reinterpret_cast<const float4*>(a.parts + (tk * KK + j) * N + col));
            v[j] = a.plus_zero
                       ? make_float4(__fadd_rn(0.0f, p.x), __fadd_rn(0.0f, p.y), __fadd_rn(0.0f, p.z), __fadd_rn(0.0f, p.w))
                       : p;
        }
        float4 h = a.shared ? __ldcg(reinterpret_cast<const float4*>(a.shared + tk * N + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
        float sx = __fmul_rn(v[0].x, w[0]), sy = __fmul_rn(v[0].y, w[0]);
        float sz = __fmul_rn(v[0].z, w[0]), sw = __fmul_rn(v[0].w, w[0]);
#pragma unroll
        for (int j = 1; j < KK; ++j) {
            sx = __fmaf_rn(v[j].x, w[j], sx);
            sy = __fmaf_rn(v[j].y, w[j], sy);
            sz = __fmaf_rn(v[j].z, w[j], sz);
            sw = __fmaf_rn(v[j].w, w[j], sw);
        }
        if (a.shared) {
            sx = __fadd_rn(sx, h.x);
            sy = __fadd_rn(sy, h.y);
            sz = __fadd_rn(sz, h.z);
            sw = __fadd_rn(sw, h.w);
        }
        *reinterpret_cast<float4*>(a.out + tk * N + col) = make_float4(sx, sy, sz, sw);
    }
}

template<int TG, int TD, int KC = 80>
__global__ void __launch_bounds__(256, 2) pk_moe_kernel(PkMoeArgs a, NativeExpertLayout L, float* __restrict__ gate,
                                                        float* __restrict__ up, block_q8_1* __restrict__ g_hq) {
    __shared__ PkShared<TG, KC> sm;
    constexpr int HB = KC == 64 ? 16 : 20;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    unsigned long long* const tr = tid == 0 ? a.trace : nullptr;
    if (tr) { pk_tmin(tr, PK_T_ENTRY_MIN); pk_tmax(tr, PK_T_ENTRY_MAX); }
    const uint32_t* s_grid = gu2::stage_grid<TG>(sm.grid, tid);
    if (tid == 0 && (int) blockIdx.x * 16 < a.n_expert) {   // the layer's table into L2
        if (a.ptab != nullptr) asm volatile("prefetch.global.L2 [%0];" ::"l"(a.ptab + blockIdx.x * 16));
        else if (a.res != nullptr) asm volatile("prefetch.global.L2 [%0];" ::"l"(a.res + blockIdx.x * 16));
    }
    pdl_wait();
    if (tr) { pk_tmin(tr, PK_T_WAIT_MIN); pk_tmax(tr, PK_T_WAIT_MAX); }
    pk_plan<TG, KC>(sm, a, tid);
    if (tr) { pk_tmin(tr, PK_T_PLAN_MIN); pk_tmax(tr, PK_T_PLAN_MAX); }
    const int ng = sm.ng;
    const int nx = (int) (2 * L.n_ff + GU2_ROWS - 1) / GU2_ROWS;
    const int nsp = (int) ((L.n_embd + kPkSpan - 1) / kPkSpan);
    const auto* xq = (const block_q8_1*) a.xq;

    if (ng <= 0) {
        if (a.combine_on) {
            if (a.shared_flag && a.shared) {
                if (tid == 0)
                    while (ld_acquire_gpu(a.sync + kPkSyncShared) == 0u) __nanosleep(32);
                __syncthreads();
            }
            const int64_t N = L.n_embd;
            for (int sp = blockIdx.x; sp < nsp; sp += gridDim.x) {
                const int total = a.n_tok * (kPkSpan / 4);
                for (int i = tid; i < total; i += 256) {
                    const int tk = i / (kPkSpan / 4), col = sp * kPkSpan + (i % (kPkSpan / 4)) * 4;
                    if (col < N) {
                        const float4 h = a.shared ? __ldcg(reinterpret_cast<const float4*>(a.shared + tk * N + col))
                                                  : make_float4(0.f, 0.f, 0.f, 0.f);
                        *reinterpret_cast<float4*>(a.out + tk * N + col) = h;
                    }
                }
            }
        }
        pdl_trigger();
        __syncthreads();
        if (tid == 0 && pk_arrive(a.sync + kPkSyncArrive) + 1u == gridDim.x) {
            a.sync[kPkSyncShared] = 0u;
            a.sync[kPkSyncArrive] = 0u;
        }
        return;
    }

    // gate/up: dynamic work-stealing over items (row block bx, group by); the last block of group `by` runs SwiGLU+q8_1
    // strictly once into global `g_hq` and releases `kPkSyncGroups + by` to `nx + 1`.
    const int gu_total = nx * ng;
    for (;;) {
        if (tid == 0) sm.gu_it = (int) atomicAdd(a.sync + kPkSyncGuNext, 1u);
        __syncthreads();
        const int it = sm.gu_it;
        if (it >= gu_total) break;
        const int bx = it % nx, by = it / nx;
        const int row = bx * GU2_ROWS + 2 * warp;
        const int e0 = sm.start[by], e1 = sm.start[by + 1];
        unsigned long long t0 = 0;
        if (tr) { t0 = pk_now(); atomicMin(tr + PK_T_GU_FIRST, t0); }
        if (row < 2 * L.n_ff)
            gu2::pair<TG, KC, (TG == 22 && KC == 80) ? 1 : ((TG == 21 || TG == 22) ? 2 : (TG == 18 ? 3 : 6))>(
                global_at<const uint8_t>(sm.gptr[by]), row, e0, e1, sm.tok, xq, L, gate, up,
                s_grid, lane);
        __syncthreads();
        if (tid == 0) sm.last = (pk_arrive(a.sync + kPkSyncGroups + by) + 1u == (unsigned) nx);
        __syncthreads();
        if (sm.last) {
            dm_swiglu_q8<TD>(gate, up, e0, e1, (int) L.n_ff, g_hq + (size_t) e0 * HB, tid);
            __syncthreads();
            if (tid == 0) st_release_gpu(a.sync + kPkSyncGroups + by, (unsigned) (nx + 1));
        }
        if (tr) {
            const unsigned long long t1 = pk_now();
            atomicMax(tr + PK_T_GU_LAST, t1);
            atomicMin(tr + PK_T_GU_END_MIN, t1);
            atomicAdd(tr + PK_T_GU_BUSY, t1 - t0);
            atomicAdd(tr + PK_T_GU_ITEMS, 1ull);
        }
    }

    // down: dynamic work-stealing over (group, 64-column span); copies the group's pre-quantized q8_1 rows from g_hq
    // once per group transition on a block instead of re-running SwiGLU 32 times per group.
    constexpr int R = dm_down_rows<TD>(), SUB = kPkSpan / R;
    const int dn_total = ng * nsp;
    int g_staged = -1;
    for (;;) {
        if (tid == 0) sm.dn_it = (int) atomicAdd(a.sync + kPkSyncDnNext, 1u);
        __syncthreads();
        const int it = sm.dn_it;
        if (it >= dn_total) break;
        const int g = it / nsp, sp = it - g * nsp;
        const int e0 = sm.start[g], e1 = sm.start[g + 1];
        unsigned long long tw0 = 0;
        if (tr) tw0 = pk_now();
        if (g != g_staged) {
            if (tid == 0)
                while (ld_acquire_gpu(a.sync + kPkSyncGroups + g) <= (unsigned) nx) __nanosleep(20);
            __syncthreads();
            const uint32_t* src = reinterpret_cast<const uint32_t*>(g_hq + (size_t) e0 * HB);
            uint32_t* dst_hq = reinterpret_cast<uint32_t*>(sm.hq);
            const int words = (e1 - e0) * HB * 9;
            for (int i = tid; i < words; i += 256) dst_hq[i] = __ldcg(src + i);
            g_staged = g;
            __syncthreads();
        }
        unsigned long long td0 = 0;
        if (tr) {
            td0 = pk_now();
            atomicAdd(tr + PK_T_SWIGLU_WAIT, td0 - tw0);
            atomicMin(tr + PK_T_DOWN_FIRST, td0);
        }
#pragma unroll
        for (int sb = 0; sb < SUB; ++sb)
            dm_down_item<TD, HB>(global_at<const uint8_t>(sm.gptr[g]) + L.down_off + (size_t) ((sp * SUB + sb) * R) * L.d_row, e0, e1,
                                 sm.hq, L, sp * SUB + sb, sm.out + sb * R, tid, kPkSpan, sm.gptr[g]);
        __syncthreads();
        constexpr int q = kPkSpan / 4;
        const int nq = (e1 - e0) * q;
        for (int i = tid; i < nq; i += 256) {
            const int e = i / q, c = i - e * q;
            const int r0 = sp * kPkSpan + c * 4;
            if (r0 < L.n_embd)
                *(float4*) (a.parts + (size_t) sm.dst[e0 + e] * L.n_embd + r0) = *(const float4*) &sm.out[e * kPkSpan + c * 4];
        }
        __syncthreads();
        if (tr) {
            const unsigned long long t1 = pk_now();
            atomicMax(tr + PK_T_DOWN_LAST, t1);
            atomicAdd(tr + PK_T_DOWN_BUSY, t1 - td0);
            atomicAdd(tr + PK_T_DOWN_ITEMS, 1ull);
        }
        if (a.combine_on) {
            if (tid == 0) sm.last = pk_arrive(a.sync + kPkSyncSpans + sp) + 1u == (unsigned) ng;
            __syncthreads();
            if (sm.last) {   // every group's rows of this span are in: the combine
                if (a.shared_flag && a.shared) {
                    if (tid == 0)
                        while (ld_acquire_gpu(a.sync + kPkSyncShared) == 0u) __nanosleep(32);
                    __syncthreads();
                }
                if (tr) pk_tmax(tr, PK_T_SHARED_SEEN);
                pk_combine_span<KC == 64 ? 8 : 10>(a, L, sp, tid);
                if (tr) pk_tmax(tr, PK_T_COMBINE_END);
                if (tid == 0) a.sync[kPkSyncSpans + sp] = 0u;
            }
        }
    }
    if (tr) { pk_tmax(tr, PK_T_BLOCK_END); pk_tmin(tr, PK_T_BLOCK_END_MIN); }
    pdl_trigger();   // the next layer's read may start on the SMs this launch leaves (every shared-row wait is past)
    // the last block to arrive zeroes the counters for the next launch
    __syncthreads();
    if (tid == 0) {
        if (pk_arrive(a.sync + kPkSyncArrive) + 1u == gridDim.x) {
            for (int g = 0; g < ng; ++g) a.sync[kPkSyncGroups + g] = 0u;
            a.sync[kPkSyncGuNext] = 0u;
            a.sync[kPkSyncDnNext] = 0u;
            a.sync[kPkSyncShared] = 0u;
            a.sync[kPkSyncArrive] = 0u;
        }
    }
}

template<int TG, int TD, int KC = 80>
int pk_moe_blocks(bool shared_flag = true) {
    static int sms_cache[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (sms_cache[dev] == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        sms_cache[dev] = sms;
    }
    constexpr int per = 2;   // __launch_bounds__(256, 2) with <= 125 regs and <= 27.6 KB static SMEM (capture-safe)
    const int sms = sms_cache[dev];
    const int override_sms = (int) basalt::core::exp_flag("pk_sms", 0);
    if (override_sms > 0) return std::max(1, std::min(sms, override_sms) * per);
    // When shared_flag is false (no side-stream spin wait inside combine), occupy all SMs; when co-resident with
    // the side-stream shared expert, leave an eighth of the SMs (10 SMs on 80-SM AD103) so side-stream MMVQ finishes
    // ahead of the last down item with zero combine spin wait.
    const int use_sms = shared_flag ? std::max(1, sms - sms / 8) : sms;
    return std::max(1, use_sms * per);
}

__global__ void pk_shared_done_kernel(unsigned int* sync) { st_release_gpu(sync + kPkSyncShared, 1u); }

#define PK_PAIRS_80(X) \
    X(16, 20) X(17, 20) X(18, 20) X(21, 20) X(22, 20) X(16, 42) X(17, 42) X(18, 42) X(21, 42) X(22, 42)

#define PK_PAIRS_64(X) \
    PK_PAIRS_80(X) X(23, 20) X(23, 42) \
    X(16, 12) X(17, 12) X(18, 12) X(21, 12) X(22, 12) X(23, 12) \
    X(18, 13) X(21, 13) X(22, 13) X(23, 13) \
    X(21, 14) X(23, 14) \
    X(16, 21) X(17, 21) X(18, 21) X(21, 21) X(22, 21) \
    X(16, 23) X(17, 23) X(18, 23) X(21, 23) X(22, 23) X(23, 23)

}  // namespace

bool pk_moe_ok(const NativeExpertLayout& L) {
    if (L.up_type != L.gu_type) return false;
    if (L.n_ff == 640 && L.n_embd == 2560) {
        switch (L.gu_type * 100 + L.d_type) {
#define PK_OK80(TG, TD) case TG * 100 + TD: return true;
            PK_PAIRS_80(PK_OK80)
#undef PK_OK80
            default: return false;
        }
    }
    if (L.n_ff == 512 && L.n_embd == 2048) {
        switch (L.gu_type * 100 + L.d_type) {
#define PK_OK64(TG, TD) case TG * 100 + TD: return true;
            PK_PAIRS_64(PK_OK64)
#undef PK_OK64
            default: return false;
        }
    }
    return false;
}

size_t pk_moe_scratch_bytes(int n_ff) {
    const size_t f = ((size_t) kDmCap * (size_t) n_ff * sizeof(float) + 255) & ~(size_t) 255;
    const size_t hq = ((size_t) kDmCap * (size_t) ((n_ff + 31) / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255;
    return 2 * f + hq + 256;
}

void pk_moe_experts(const NativeExpertLayout& L, const PkMoeArgs& a, void* scratch, void* stream) {
    const int n = a.n_tok * a.k;
    const int cap = std::max(1, n);
    const size_t f = ((size_t) cap * (size_t) L.n_ff * sizeof(float) + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + f);
    block_q8_1* g_hq = (block_q8_1*) ((uint8_t*) scratch + 2 * f);
    const bool shape80 = L.n_embd == 2560 && L.n_ff == 640 && a.k == 10;
    const bool shape64 = L.n_embd == 2048 && L.n_ff == 512 && a.k == 8;
    if (n > kDmCap || (!shape80 && !shape64) || a.n_tok < 1 || L.up_type != L.gu_type) {
        basalt::log::error("basalt", "pk_moe_experts: %d tokens, k %d, shape %lldx%lld, gate %d / up %d", a.n_tok, a.k,
                           (long long) L.n_embd, (long long) L.n_ff, L.gu_type, L.up_type);
        std::exit(1);
    }
    const int items = (int) ((2 * L.n_ff + GU2_ROWS - 1) / GU2_ROWS) * n;
    cudaStream_t s = (cudaStream_t) stream;
    bool done = false;
    if (shape80) {
        switch (L.gu_type * 100 + L.d_type) {
#define PK_GO80(TG, TD) \
        case TG * 100 + TD: { \
            const int blocks = std::max(1, std::min(items, pk_moe_blocks<TG, TD, 80>(a.shared_flag))); \
            launch_dependent(pk_moe_kernel<TG, TD, 80>, dim3((unsigned) blocks), s, a, L, gate, up, g_hq); \
            done = true; \
            break; \
        }
            PK_PAIRS_80(PK_GO80)
#undef PK_GO80
            default: break;
        }
    } else {
        switch (L.gu_type * 100 + L.d_type) {
#define PK_GO64(TG, TD) \
        case TG * 100 + TD: { \
            const int blocks = std::max(1, std::min(items, pk_moe_blocks<TG, TD, 64>(a.shared_flag))); \
            launch_dependent(pk_moe_kernel<TG, TD, 64>, dim3((unsigned) blocks), s, a, L, gate, up, g_hq); \
            done = true; \
            break; \
        }
            PK_PAIRS_64(PK_GO64)
#undef PK_GO64
            default: break;
        }
    }
    if (!done) {
        basalt::log::error("basalt", "pk_moe_experts: formats %d / %d", L.gu_type, L.d_type);
        std::exit(1);
    }
    check("pk_moe_experts");
}

void pk_moe_shared_done(unsigned int* sync, void* stream) {
    pk_shared_done_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(sync);
    check("pk_moe_shared_done");
}

}  // namespace basalt::kernels
