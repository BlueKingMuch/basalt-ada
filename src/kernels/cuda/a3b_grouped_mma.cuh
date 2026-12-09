#pragma once
// Persistent active-group MoE compute kernels for 2048 x 512 IQ4_XS (type-23) gate/up on sm_89 INT8 Tensor Cores
// (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32) / compacted SIMT stream, and Q4_K (type-12) down.
// Included by iq_kernels.cu strictly under #ifndef IQ_DEV_ONLY so device-only peer translation units do not recompile.

namespace {

constexpr int kCompactGroupMax = 256;

// Compacts consecutive CSR groups [0..ng) (ng <= 256) that share the same weight blob pointer into unique groups
// [0..nu) in shared memory, so split sub-groups of a popular expert (> kGroupMaxEntries) stream weights strictly once.
__device__ __forceinline__ int compact_groups_256_u16(int tid, int ng, const unsigned long long* grp_ptr,
                                                      const int32_t* grp_start, uint16_t* s_idx,
                                                      uint16_t* s_e0, uint16_t* s_e1, int32_t* s_wcnt) {
    const unsigned long long p = tid < ng ? grp_ptr[tid] : 0ull;
    const bool lead = (tid < ng) && (tid == 0 || p != grp_ptr[tid - 1]);
    const int lane = tid & 31, warp = tid >> 5;
    const unsigned mask = ptx_ballot_sync(0xffffffffu, lead ? 1 : 0);
    const int wcnt = __popc(mask), wrank = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0) s_wcnt[warp] = wcnt;
    __syncthreads();
    int wbase = 0, nu = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const int c = s_wcnt[w];
        if (w < warp) wbase += c;
        nu += c;
    }
    if (lead) {
        const int u = wbase + wrank;
        s_idx[u] = (uint16_t) tid;
        s_e0[u] = (uint16_t) grp_start[tid];
    }
    __syncthreads();
    if (tid < nu) s_e1[tid] = (uint16_t) ((tid + 1 < nu) ? (int) s_e0[tid + 1] : grp_start[ng]);
    __syncthreads();
    return nu;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint64_t gx4_evict_first_policy() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ void gx4_cp_async8_ca(void* smem_ptr, const void* glob_ptr) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(s), "l"(glob_ptr) : "memory");
}

__device__ __forceinline__ void gx4_cp_async16_ca(void* smem_ptr, const void* glob_ptr) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(s), "l"(glob_ptr) : "memory");
}

__device__ __forceinline__ void gx4_cp_async8_ef(void* smem_ptr, const void* glob_ptr, uint64_t pol) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2;" ::"r"(s), "l"(glob_ptr), "l"(pol) : "memory");
}

__device__ __forceinline__ void gx4_cp_async16_ef(void* smem_ptr, const void* glob_ptr, uint64_t pol) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(s), "l"(glob_ptr), "l"(pol) : "memory");
}

__device__ __forceinline__ void gx4_cp_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void gx4_cp_wait_all() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}
#endif

// Bit-exact IQ4_XS (type 23) gate/up at n_embd == 2048 (64 sub-blocks of 32 values, 8 superblocks of 136 bytes) on
// INT8 Tensor Cores (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32).
// - Each entry chunk's q8_1 activations are staged once in sm.sx across a contiguous multi-tile run (1..4 tiles = 32..128 rows).
// - Weights stream through a 2-stage coalesced cp.async double-buffer sm.sw[2][32 * 36] (9,216 B, 144 B/row => 36 mod 32 = 4,
//   zero shared-memory bank conflicts on both header multicast and nibble loads) with .L2::evict_first cache hint.
// - After kbx == 7, s_part reuses sm.sw (9,216 B = 8 * 32 * 9 floats) so sm.sx remains intact across all tiles in the run.
// - CT == 1 (cap <= 64): 29,344 B static SMEM, <= 80 regs => 3 CTAs/SM (24 warps/SM = 50.0% occupancy).
// - CT == 2 (cap >  64): 47,904 B static SMEM, <= 128 regs => 2 CTAs/SM (16 warps/SM = 33.3% occupancy, 16 tokens/pass).
constexpr int kGx4Rows = 32;
constexpr int kGx4RowBytes = 8 * 136;            // n_embd == 2048 IQ4_XS row = 1,088 B
constexpr int kGx4FullXStride = 580;             // 64 * 9 = 576 words padded to 580 (580 mod 32 = 4 -> 0 bank conflicts)
constexpr int kGx4WStride = 36;                  // 34 words (136 B) padded to 36 words (144 B; 36 mod 32 = 4 -> 0 bank conflicts)

template<int CT>
struct Gx4Shared {
    alignas(16) uint32_t sx[8 * CT * kGx4FullXStride];
    alignas(16) uint32_t sw[2][kGx4Rows * kGx4WStride];
    uint16_t u_idx[kCompactGroupMax], u_e0[kCompactGroupMax], u_e1[kCompactGroupMax];
    int32_t wcnt[8];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gx4_stage_w(uint32_t* __restrict__ dst, const uint8_t* __restrict__ wbase, int kbx, int tid) {
    const uintptr_t addr = (uintptr_t) wbase;
    if (((addr & 15u) == 0u) && ((kbx & 1) == 0)) {
        const uint64_t pol = gx4_evict_first_policy();
        const int r = tid >> 3, c = tid & 7;
        const uint8_t* src_r = wbase + (size_t) r * kGx4RowBytes + (size_t) kbx * 136;
        uint32_t* dst_r = dst + r * kGx4WStride;
        gx4_cp_async16_ef(dst_r + 4 * c, src_r + 16 * c, pol);
        if (c == 0) gx4_cp_async8_ef(dst_r + 32, src_r + 128, pol);
    } else if ((addr & 7u) == 0u) {
        const uint64_t pol = gx4_evict_first_policy();
        const int r = tid >> 3, c = tid & 7;
        const uint8_t* src_r = wbase + (size_t) r * kGx4RowBytes + (size_t) kbx * 136;
        uint32_t* dst_r = dst + r * kGx4WStride;
        gx4_cp_async8_ef(dst_r + 2 * c, src_r + 8 * c, pol);
        gx4_cp_async8_ef(dst_r + 16 + 2 * c, src_r + 64 + 8 * c, pol);
        if (c == 0) gx4_cp_async8_ef(dst_r + 32, src_r + 128, pol);
    } else {
        for (int i = tid; i < kGx4Rows * 34; i += 256) {
            const int r = i / 34, o = i - r * 34;
            dst[r * kGx4WStride + o] = (uint32_t) get_int_b2(wbase + (size_t) r * kGx4RowBytes + (size_t) kbx * 136, o);
        }
    }
}

template<int CT, int S>
__device__ __forceinline__ void gx4_superblock(float (&acc)[2][CT][4][4], const uint32_t* __restrict__ ws,
                                               const uint32_t* __restrict__ sx, int kbx, int ne, int tid) {
    const int w = tid >> 5, g = (tid >> 2) & 7, t = tid & 3;
    const int kb = 8 * kbx + w;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        uint32_t a[4];
        int ls[2];
        float dw[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t* rw = ws + (16 * mt + 8 * h + g) * kGx4WStride;
            const uint2 hdr = *reinterpret_cast<const uint2*>(rw);
            dw[h] = __half2float(__ushort_as_half((unsigned short) (hdr.x & 0xFFFFu)));
            const uint32_t scales_h = hdr.x >> 16;
            const uint32_t sl_byte = (hdr.y >> (8 * (w >> 1))) & 0xFFu;
            ls[h] = (int) (((sl_byte >> (4 * (w & 1))) & 0x0Fu) | (((scales_h >> (2 * w)) & 0x03u) << 4));
            const int q4 = (int) rw[2 + 4 * w + t];
            const int2 v = get_int_from_table_16(q4, kvalues_iq4nl);
            a[h] = (uint32_t) v.x;
            a[2 + h] = (uint32_t) v.y;
        }
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (CT == 1 || ne > 8 * ct) {
                const int eg = 8 * ct + g;
                uint32_t b0 = 0, b1 = 0;
                if (eg < ne) {
                    const uint32_t* xp = sx + eg * kGx4FullXStride + 9 * kb;
                    b0 = xp[1 + t];
                    b1 = xp[5 + t];
                }
                const int ca = 8 * ct + 2 * t, cb = ca + 1;
                const float d8a = ca < ne ? __uint_as_float(sx[ca * kGx4FullXStride + 9 * kb]) : 0.0f;
                const float d8b = cb < ne ? __uint_as_float(sx[cb * kGx4FullXStride + 9 * kb]) : 0.0f;
                int si[4];
                gm_mma(si, a, b0, b1);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int sumi = si[q] * (ls[q >> 1] - 32);
                    const float d = __fmul_rn(dw[q >> 1], (q & 1) ? d8b : d8a);
                    acc[mt][ct][S][q] = __fmaf_rn(d, (float) sumi, acc[mt][ct][S][q]);
                }
            }
        }
    }
}
#endif

template<int CT>
__global__ void __launch_bounds__(256, CT == 1 ? 3 : 2)
native_gu_iq4xs_mma_kernel(const unsigned long long* __restrict__ grp_ptr,
                           const int32_t* __restrict__ grp_start,
                           const int32_t* __restrict__ n_groups,
                           const int32_t* __restrict__ ent_tok,
                           const block_q8_1* __restrict__ xq,
                           NativeExpertLayout L,
                           float* __restrict__ gate,
                           float* __restrict__ up) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    pdl_launch_dependents();
    const int ng = *n_groups;
    if (ng <= 0) return;
    const int tot_ent = grp_start[ng];
    if (tot_ent <= grp_start[0]) return;
    __shared__ Gx4Shared<CT> sm;
    const int tid = threadIdx.x;
    const bool use_compact = ng <= kCompactGroupMax && tot_ent <= 32767;
    const int nu = use_compact ? compact_groups_256_u16(tid, ng, grp_ptr, grp_start, sm.u_idx, sm.u_e0, sm.u_e1, sm.wcnt)
                               : ng;
    const int n_ff = (int) L.n_ff;
    const int n_tiles = (2 * n_ff) / kGx4Rows;
    const int raw_tiles = nu * n_tiles;
    const int t_run = (CT == 1) ? 1
                    : (n_tiles % 4 == 0 && raw_tiles >= 16 * (int) gridDim.x) ? 4
                    : (n_tiles % 2 == 0 && raw_tiles >=  8 * (int) gridDim.x) ? 2 : 1;
    const int runs_per_u = (CT == 1) ? n_tiles : (n_tiles / t_run);
    const int total_runs = (CT == 1) ? raw_tiles : (nu * runs_per_u);

    for (int run = blockIdx.x; run < total_runs; run += gridDim.x) {
        const int r_in_u = run % runs_per_u, u = run / runs_per_u;
        const unsigned long long ptr = use_compact ? grp_ptr[sm.u_idx[u]] : grp_ptr[u];
        const int e0 = use_compact ? (int) sm.u_e0[u] : grp_start[u];
        const int e1 = use_compact ? (int) sm.u_e1[u] : grp_start[u + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = global_at<const uint8_t>(ptr);
        const int tile0 = (CT == 1) ? r_in_u : (r_in_u * t_run);

        for (int e = e0; e < e1; e += 8 * CT) {
            const int ne = min(8 * CT, e1 - e);
            {
                const int w = tid >> 5, lane = tid & 31;
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    const int col = 8 * ct + w;
                    if (col < ne) {
                        const uint32_t* xsrc = (const uint32_t*) (xq + (size_t) ent_tok[e + col] * 64);
                        uint32_t* xd = sm.sx + col * kGx4FullXStride;
                        for (int i = lane; i < 64 * 9; i += 32) xd[i] = xsrc[i];
                        asm volatile("bar.warp.sync 0xffffffff;");
                        for (int b = lane; b < 64; b += 32) {
                            const uint32_t dsw = xsrc[9 * b];
                            xd[9 * b] = __float_as_uint(__half2float(__ushort_as_half((unsigned short) (dsw & 0xFFFFu))));
                        }
                    }
                }
            }
            __syncthreads();

            for (int ti = 0; ti < ((CT == 1) ? 1 : t_run); ++ti) {
                const int row0 = (tile0 + ti) * kGx4Rows;
                const bool is_up = row0 >= n_ff;
                const int r0 = is_up ? row0 - n_ff : row0;
                const uint8_t* wbase = blob + (is_up ? L.up_off : 0) + (size_t) r0 * kGx4RowBytes;

                float acc[2][CT][4][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int ct = 0; ct < CT; ++ct)
#pragma unroll
                        for (int i = 0; i < 4; ++i)
#pragma unroll
                            for (int q = 0; q < 4; ++q) acc[mt][ct][i][q] = 0.0f;

                gx4_stage_w(sm.sw[0], wbase, 0, tid);
                gx4_cp_commit();
                gx4_cp_wait_all();
                __syncthreads();

#pragma unroll 1
                for (int pass = 0; pass < 2; ++pass) {
                    const int kb0 = 4 * pass;
                    gx4_stage_w(sm.sw[1], wbase, kb0 + 1, tid);
                    gx4_cp_commit();
                    gx4_superblock<CT, 0>(acc, sm.sw[0], sm.sx, kb0 + 0, ne, tid);
                    gx4_cp_wait_all();
                    __syncthreads();

                    gx4_stage_w(sm.sw[0], wbase, kb0 + 2, tid);
                    gx4_cp_commit();
                    gx4_superblock<CT, 1>(acc, sm.sw[1], sm.sx, kb0 + 1, ne, tid);
                    gx4_cp_wait_all();
                    __syncthreads();

                    gx4_stage_w(sm.sw[1], wbase, kb0 + 3, tid);
                    gx4_cp_commit();
                    gx4_superblock<CT, 2>(acc, sm.sw[0], sm.sx, kb0 + 2, ne, tid);
                    gx4_cp_wait_all();
                    __syncthreads();

                    if (pass == 0) {
                        gx4_stage_w(sm.sw[0], wbase, 4, tid);
                        gx4_cp_commit();
                    }
                    gx4_superblock<CT, 3>(acc, sm.sw[1], sm.sx, kb0 + 3, ne, tid);
                    if (pass == 0) gx4_cp_wait_all();
                    __syncthreads();
                }

                // Reduce 8 warps' sub-block trees inside sm.sw (9,216 B = 8 * 32 * 9 floats), leaving sm.sx intact.
                float* s_part = reinterpret_cast<float*>(&sm.sw[0][0]);
                float* dst = is_up ? up : gate;
                const int w = tid >> 5, g = (tid >> 2) & 7, t = tid & 3;
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    const int n_col = min(8, ne - 8 * ct);
                    if (n_col > 0) {
                        if (ct > 0) __syncthreads();
#pragma unroll
                        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const int c_loc = 2 * t + (q & 1);
                                if (c_loc < n_col) {
                                    const int row = 16 * mt + 8 * (q >> 1) + g;
                                    const float lo = __fadd_rn(acc[mt][ct][0][q], acc[mt][ct][2][q]);
                                    const float hi = __fadd_rn(acc[mt][ct][1][q], acc[mt][ct][3][q]);
                                    s_part[(c_loc * kGx4Rows + row) * 9 + w] = __fadd_rn(lo, hi);
                                }
                            }
                        __syncthreads();
                        for (int idx = tid; idx < n_col * kGx4Rows; idx += 256) {
                            const int row = idx & (kGx4Rows - 1), c_loc = idx >> 5;
                            const float* p = s_part + (c_loc * kGx4Rows + row) * 9;
                            const float c0 = __fadd_rn(p[0], p[4]), c1 = __fadd_rn(p[1], p[5]);
                            const float c2 = __fadd_rn(p[2], p[6]), c3 = __fadd_rn(p[3], p[7]);
                            const float d0 = __fadd_rn(c0, c2), d1 = __fadd_rn(c1, c3);
                            dst[(size_t) (e + 8 * ct + c_loc) * n_ff + r0 + row] = __fadd_rn(d0, d1);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

// Persistent active-group Q4_K (type 12) down kernel for n_ff == 512 (32 rows/CTA, 8 lanes/row, 4 CTAs/SM = 32 warps/SM).
// Loads each row's four Split<12>::W call structs strictly once per unique expert and streams all entries [e0, e1) in
// 8-entry SMEM chunks, coalescing split sub-groups of popular experts and eliminating empty gy CTAs.
struct DnQ4k512Shared {
    alignas(16) uint32_t hq_buf[8 * 16 * 9];
    uint16_t u_idx[kCompactGroupMax], u_e0[kCompactGroupMax], u_e1[kCompactGroupMax];
    int32_t wcnt[8];
};

template<bool DEP>
__global__ void __launch_bounds__(256, 4)
native_down_q4k_512_stream_kernel(const unsigned long long* grp_ptr,
                                  const int32_t* grp_start,
                                  const int32_t* n_groups,
                                  const int32_t* ent_dst,
                                  const block_q8_1* hq,
                                  NativeExpertLayout L,
                                  float* __restrict__ out) {
    if constexpr (DEP) {
        pdl_wait();
        pdl_launch_dependents();
    }
    const int ng = *n_groups;
    if (ng <= 0) return;
    const int tot_ent = grp_start[ng];
    if (tot_ent <= grp_start[0]) return;
    __shared__ DnQ4k512Shared sm;
    const int tid = threadIdx.x, rl = tid >> 3, t = tid & 7;
    const bool use_compact = ng <= kCompactGroupMax && tot_ent <= 32767;
    const int nu = use_compact ? compact_groups_256_u16(tid, ng, grp_ptr, grp_start, sm.u_idx, sm.u_e0, sm.u_e1, sm.wcnt)
                               : ng;
    const int n_tiles = (int) (L.n_embd / kDownSub8Rows);
    const int total = nu * n_tiles;
    const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(sm.hq_buf);
    using S = DownSplit<12>;

    for (int item = blockIdx.x; item < total; item += gridDim.x) {
        const int tile = item % n_tiles, u = item / n_tiles;
        const unsigned long long ptr = use_compact ? grp_ptr[sm.u_idx[u]] : grp_ptr[u];
        const int e0 = use_compact ? (int) sm.u_e0[u] : grp_start[u];
        const int e1 = use_compact ? (int) sm.u_e1[u] : grp_start[u + 1];
        if (e0 >= e1) continue;
        const int r = tile * kDownSub8Rows + rl;
        const uint8_t* wr = global_at<const uint8_t>(ptr) + L.down_off + (size_t) r * L.d_row;
        const typename S::W w0 = S::load(wr, 0, 2 * t);
        const typename S::W w1 = S::load(wr, 0, 16 + 2 * t);
        const typename S::W w2 = S::load(wr, 1, 2 * t);
        const typename S::W w3 = S::load(wr, 1, 16 + 2 * t);

        for (int e = e0; e < e1; e += 8) {
            const int n = min(8, e1 - e);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 16);
            const int words = n * (16 * 9);
            for (int i = tid; i < words; i += 256) sm.hq_buf[i] = src[i];
            __syncthreads();
            for (int c = 0; c < n; ++c) {
                const float a0 = __fadd_rn(0.0f, S::apply(w0, s_hq + c * 16, 2 * t));
                const float a1 = __fadd_rn(0.0f, S::apply(w1, s_hq + c * 16, 16 + 2 * t));
                const float a2 = __fadd_rn(0.0f, S::apply(w2, s_hq + c * 16 + 8, 2 * t));
                const float a3 = __fadd_rn(0.0f, S::apply(w3, s_hq + c * 16 + 8, 16 + 2 * t));
                float s = __fadd_rn(__fadd_rn(a0, a2), __fadd_rn(a1, a3));
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) s += ptx_shfl_xor_sync(0xffffffffu, s, o);
                if (t == 0) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s;
            }
            __syncthreads();
        }
    }
}

struct Gu2Iq4xsCompactShared {
    uint16_t u_idx[kCompactGroupMax], u_e0[kCompactGroupMax], u_e1[kCompactGroupMax];
    int32_t wcnt[8];
};

// Persistent active-group SIMT IQ4_XS (type 23) gate/up stream kernel (MAX_NC == 8, zero empty gy CTAs, coalesced split groups).
__global__ void __launch_bounds__(256, 2)
native_gu2_iq4xs_2048_stream_kernel(const unsigned long long* __restrict__ grp_ptr,
                                    const int32_t* __restrict__ grp_start,
                                    const int32_t* __restrict__ n_groups,
                                    const int32_t* __restrict__ ent_tok,
                                    const block_q8_1* __restrict__ xq,
                                    NativeExpertLayout L,
                                    float* __restrict__ gate,
                                    float* __restrict__ up) {
    pdl_launch_dependents();
    const int ng = *n_groups;
    if (ng <= 0) return;
    const int tot_ent = grp_start[ng];
    if (tot_ent <= grp_start[0]) return;
    __shared__ Gu2Iq4xsCompactShared sm;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const bool use_compact = ng <= kCompactGroupMax && tot_ent <= 32767;
    const int nu = use_compact ? compact_groups_256_u16(tid, ng, grp_ptr, grp_start, sm.u_idx, sm.u_e0, sm.u_e1, sm.wcnt)
                               : ng;
    const int n_tiles = (int) ((2 * L.n_ff + GU2_ROWS - 1) / GU2_ROWS);
    const int total = nu * n_tiles;
    for (int item = blockIdx.x; item < total; item += gridDim.x) {
        const int tile = item % n_tiles, u = item / n_tiles;
        const unsigned long long ptr = use_compact ? grp_ptr[sm.u_idx[u]] : grp_ptr[u];
        const int e0 = use_compact ? (int) sm.u_e0[u] : grp_start[u];
        const int e1 = use_compact ? (int) sm.u_e1[u] : grp_start[u + 1];
        if (e0 >= e1) continue;
        const int row = tile * GU2_ROWS + 2 * warp;
        if (row < 2 * L.n_ff)
            gu2::pair<23, 64, 8>(global_at<const uint8_t>(ptr), row, e0, e1, ent_tok, xq, L, gate, up, nullptr, lane);
    }
}

int iq4xs_mma_mode() {
    int dev = 0;
    cudaGetDevice(&dev);
    static int ok[64] = {};
    if (dev >= 0 && dev < 64 && ok[dev] == 0) {
        int major = 0;
        const bool has_tc = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8;
        ok[dev] = has_tc ? 2 : 1;
    }
    if (!(dev >= 0 && dev < 64 && ok[dev] == 2)) return 0;
    return (int) basalt::core::exp_flag("iq4xs_mma", 0);
}

bool iq4xs_mma_on() {
    return iq4xs_mma_mode() != 0;
}

bool q4k_stream_on() {
    return basalt::core::exp_flag("q4k_stream", 1) != 0;
}

void launch_gu_iq4xs_mma(int64_t cap_entries, cudaStream_t s, const unsigned long long* grp_ptr,
                         const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
                         const block_q8_1* X, const NativeExpertLayout& L, float* gate, float* up) {
    const int sms = std::max(1, sm_count());
    const int mode = iq4xs_mma_mode();
    if (mode == 2) {
        native_gu2_iq4xs_2048_stream_kernel<<<(unsigned) (2 * sms), 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    } else if (cap_entries <= 64) {
        native_gu_iq4xs_mma_kernel<1><<<(unsigned) (3 * sms), 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    } else {
        native_gu_iq4xs_mma_kernel<2><<<(unsigned) (2 * sms), 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    }
}

void launch_down_q4k_512_stream(cudaStream_t s, bool chain, const unsigned long long* grp_ptr,
                                const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                const block_q8_1* hq, const NativeExpertLayout& L, float* out) {
    const dim3 gm((unsigned) std::max(1, 4 * sm_count()));
    if (chain)
        launch_dependent(native_down_q4k_512_stream_kernel<true>, gm, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else
        native_down_q4k_512_stream_kernel<false><<<gm, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}

}  // namespace
