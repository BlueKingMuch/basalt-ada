// src/models/qwen4exp/kernels/mid_chain.cu - see include/basalt/models/qwen4exp/kernels/mid_chain.hpp.
//
// Its own translation unit: the device code of dense_tc.cu / gdn_window.cu / hc_fused.cu (and the helpers of
// attn_chain_kernel.cuh's phase code) without their host sides.  Built WITHOUT fast math, like them.
#define FZ_DEV_ONLY
#include "hc_fused.cu"
#define smem smem_dtc
#include "dense_tc.cu"
#undef smem
#define div_approx_ftz div_approx_ftz_rec
#include "../../../kernels/cuda/gdn_window.cu"
#undef div_approx_ftz
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

using namespace basalt::kernels;
// the wait helpers of the bound header: this translation unit keeps its own copies
#define mkb_word mid_mkb_word
#define mkb_give_up mid_mkb_give_up
#define mkb_mwait mid_mkb_mwait
#define mkb_now mid_mkb_now
#define mkb_try mid_mkb_try
#include "attn_chain_bound.cuh"
#define mkc mkmid
#include "attn_chain_kernel.cuh"
#include "basalt/log.hpp"

namespace basalt::kernels {
bool tmap_2d(CUtensorMap* m, const void* base, CUtensorMapDataType ty, uint64_t cols, uint64_t rows, uint64_t stride, uint32_t box_c, uint32_t box_r);
}

namespace mkc {   // mkmid

struct MidFlash {
    static constexpr int NJ = 10;
    static constexpr int P_NIN = 2560, P_NQ = 10240, P_NZ = 6144;
    static constexpr int P_NTQ = P_NQ / 16, P_NT = P_NTQ + P_NZ / 16;
    static constexpr int R_HV = 48, R_HK = 16, R_C = 2 * R_HK * S + R_HV * S, R_ZV = R_HV * S, R_CTA0 = 122;
    static constexpr int O_NIN = 6144, O_NOUT = 2560, O_NLW = 24, O_Q8_SMEM_CH = 9;
    static constexpr bool USE_PRT3 = true;
};

struct MidA3b {
    static constexpr int NJ = 8;
    static constexpr int P_NIN = 2048, P_NQ = 8192, P_NZ = 4096;
    static constexpr int P_NTQ = P_NQ / 16, P_NT = P_NTQ + P_NZ / 16;
    static constexpr int R_HV = 32, R_HK = 16, R_C = 2 * R_HK * S + R_HV * S, R_ZV = R_HV * S, R_CTA0 = 96;
    static constexpr int O_NIN = 4096, O_NOUT = 2048, O_NLW = 16, O_Q8_SMEM_CH = 8;
    static constexpr bool USE_PRT3 = false;
};

template <class MS>
__host__ __device__ constexpr int o_redb_s(int rc) { return MS::O_NLW * 16 * rc * 4; }

template <class MS>
__host__ __device__ constexpr Geo make_geo_s(int tq, int tz, int to, int rc) {
    Geo g{};
    g.tq = tq; g.tz = tz; g.to = to;
    g.tbq = 16 * (MS::P_NIN / 256) * sb_bytes(tq); g.tbz = 16 * (MS::P_NIN / 256) * sb_bytes(tz);
    g.slotb = g.tbq > g.tbz ? g.tbq : g.tbz;
    g.ns = OFF_PRED / g.slotb < P_SLOTS ? OFF_PRED / g.slotb : P_SLOTS;
    if (g.ns & 1) --g.ns;
    g.orow = (MS::O_NIN / 256) * sb_bytes(to);
    g.orb = to == 8 ? MS::O_Q8_SMEM_CH * 2 * sb_bytes(8) : g.orow; g.ors = one_row_stride(g.orb);
    g.ored = (16 * g.ors + 127) & ~127; g.ox = g.ored + o_redb_s<MS>(rc);
    return g;
}

static_assert(OFF_REC >= 16 * one_row_stride(MidA3b::O_Q8_SMEM_CH * 2 * 272), "rec above A3B Q8_0 out tile");
static_assert(make_geo_s<MidA3b>(14, 14, 14, 8).ox <= OFF_PERM && make_geo_s<MidA3b>(8, 8, 8, 8).ox <= OFF_PERM &&
              make_geo_s<MidA3b>(23, 21, 12, 8).ox <= OFF_PERM, "A3B 8-column red below the tail");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
template <class MS>
__device__ __forceinline__ float ab_one_g_s(const DecRecArgs& a, int head, bool is_beta, int t, int lane) {
    const float4* xt = reinterpret_cast<const float4*>(a.x + (size_t) t * a.n_embd);
    const uint4* w_g = reinterpret_cast<const uint4*>((is_beta ? a.w_beta : a.w_alpha) + (size_t) head * a.n_embd);
    float4 xa[MS::NJ], xb[MS::NJ];
    uint4 wv[MS::NJ];
#pragma unroll
    for (int q = 0; q < MS::NJ; ++q) {
        const int j = lane + 32 * q;
        xa[q] = ldca128(xt + 2 * j);
        xb[q] = ldca128(xt + 2 * j + 1);
        wv[q] = __ldg(w_g + j);
    }
    float v = 0.0f;
#pragma unroll
    for (int q = 0; q < MS::NJ; ++q) {
        const uint4 w = wv[q];
        v = fmaf(__uint_as_float(w.x << 16), xa[q].x, v); v = fmaf(__uint_as_float(w.x & 0xffff0000u), xa[q].y, v);
        v = fmaf(__uint_as_float(w.y << 16), xa[q].z, v); v = fmaf(__uint_as_float(w.y & 0xffff0000u), xa[q].w, v);
        v = fmaf(__uint_as_float(w.z << 16), xb[q].x, v); v = fmaf(__uint_as_float(w.z & 0xffff0000u), xb[q].y, v);
        v = fmaf(__uint_as_float(w.w << 16), xb[q].z, v); v = fmaf(__uint_as_float(w.w & 0xffff0000u), xb[q].w, v);
    }
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (is_beta) return 1.0f / (1.0f + __expf(-v));
    const float u = v + a.dt[head];
    const float sp = u > 20.0f ? u : log1pf(__expf(u));
    return sp * a.ssm_a[head];
}
#endif

// the kernel's argument record
struct MP {
    Geo geo;
    int T;                               // window rows (the instance's TM when TM <= RXT)
    const uint8_t* xq;                   // the first read's q8_1 rows
    const uint8_t *wq, *wz, *wo;
    DecRecArgs rec;
    const SegRow* segs;                  // batch window: per-row segment table (null: one sequence at rec.state)
    size_t state_off;                    // batch window: layer offset in floats from segs[t].gdn
    float *qkv, *z;                      // the pair's outputs
    float* bo;                           // the output projection's result
    float* abv;                          // the rec heads' alpha/beta [R_HV][2 XT]
    unsigned* cnt;                       // [2][NCTR] hand-off counters, then the arrival ticket
    unsigned par;                        // the counter set of this launch
    int pair_only;                       // bench: stop after the pair
    TmaDesc stm;                         // rec state [S rows][R_HV * S], box S x S
    unsigned long long* stamps;          // bench: [launch][CTA][point] phase times
    int lay;                             // bench: the launch's index in the stamp buffer
};
// the stamp points
enum { ST_ENTRY, ST_WAIT, ST_TILE0, ST_PAIR_REL = ST_TILE0 + 7, ST_PZ_REL = ST_PAIR_REL + 2, ST_PAIR_END = ST_PZ_REL + 2, ST_OUT_REQ0, ST_OUT_REQ1,
       ST_OFULL, ST_R_PAIR, ST_R_STATE, ST_R_TOKENS, ST_R_PZ, ST_R_REC, ST_O_REC, ST_O_DONE, ST_N };
static_assert(ST_N == kMidStampPts, "stamp points");
// the CTA's shared-memory tail: barriers, the IQ3_S grid, the layer's pointers and arguments
struct MPerm {
    uint64_t slot[P_SLOTS], ofull, oxbar, rbar;
    uint32_t grid[512];
    const uint8_t *lwq, *lwz, *lwo, *lyq;
    float* lbo;
    const float* seg_st[XT];
    int32_t seg_r0[XT];
    DecRecArgs ra;
    Geo geo;
    int vb;   // logical CTA id (arrival ticket)
};
static_assert(sizeof(MPerm) <= 4096, "perm");

template <class MS>
__device__ __forceinline__ void m_tile(const MP& p, const MPerm& L, int tile, const uint8_t*& src, int& bytes, int& type, float*& y, int& n_out, int& row0) {
    if (tile < MS::P_NTQ) { src = L.lwq + (size_t) tile * L.geo.tbq; bytes = L.geo.tbq; type = L.geo.tq; y = p.qkv; n_out = MS::P_NQ; row0 = tile * 16; }
    else { const int t = tile - MS::P_NTQ; src = L.lwz + (size_t) t * L.geo.tbz; bytes = L.geo.tbz; type = L.geo.tz; y = p.z; n_out = MS::P_NZ; row0 = t * 16; }
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// tile k of this CTA (k < ns: issued at the start) into slot k % ns
template <class MS>
__device__ __forceinline__ void m_fill(const MP& p, MPerm& P, const PSplit& ps, int k, char* sm) {
    const uint8_t* s; int by, ty, no, r0; float* y;
    m_tile<MS>(p, P, ps.tile(k), s, by, ty, y, no, r0);
    const int sl = k % P.geo.ns;
    mbar_expect_tx(&P.slot[sl], by);
    bulk_w2s(sm + (size_t) sl * P.geo.slotb, s, by, &P.slot[sl]);
}
#endif

__device__ __forceinline__ void stamp_at(const MP& p, int b, int pt) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    p.stamps[((size_t) p.lay * kMidStampCtas + b) * kMidStampPts + pt] = t;
}

template <int N>
__device__ __forceinline__ float conv_silu_seg(const float (&hist)[3], const float (&w)[4], const float (&xv)[N], int t, int j) {
    const float v0 = j == 0 ? hist[0] : j == 1 ? hist[1] : j == 2 ? hist[2] : xv[t >= 3 ? t - 3 : 0];
    const float v1 = j == 0 ? hist[1] : j == 1 ? hist[2] : xv[t >= 2 ? t - 2 : 0];
    const float v2 = j == 0 ? hist[2] : xv[t >= 1 ? t - 1 : 0];
    const float sum = fmaf(xv[t], w[3], fmaf(v2, w[2], fmaf(v0, w[0], v1 * w[1])));
    return sum / (1.0f + __expf(-sum));
}

// TM: the window's rows, or (TM > RXT) their bound, the rows then read from p.T
template <class MS, int TM, int FQ, int FZ, int FO, bool ST>
__global__ void __launch_bounds__(CT, 1) k_mid(const __grid_constant__ MP p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int T = TM <= RXT ? TM : p.T;
#define STP(cond, pt) do { if constexpr (ST) { if (cond) stamp_at(p, b, pt); } } while (0)
    extern __shared__ __align__(128) char sm_dyn[];
    char* sm = sm_dyn;
    MPerm& P = *reinterpret_cast<MPerm*>(sm + OFF_PERM);
    RecS& RS_ = *reinterpret_cast<RecS*>(sm + OFF_REC);
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, G = gridDim.x;
    unsigned tk = 0;
    if (tid == 0) tk = atomicInc(&p.cnt[2 * NCTR], (unsigned) (G - 1));   // arrival ticket; wraps, never cleared
#if __CUDA_ARCH__ >= 900
    if (tid == 0) {
        for (int s = 0; s < P_SLOTS; ++s) mbar_init(&P.slot[s], 1);
        mbar_init(&P.ofull, 1); mbar_init(&P.oxbar, 1); mbar_init(&P.rbar, 1);
    }
#endif
    {   // the layer's arguments: one batch of independent loads, issued before any bulk copy
        constexpr int NR = (int) (sizeof(DecRecArgs) / 4);
        static_assert(NR <= CT, "argument batch");
        int v = 0;
        if (tid < NR) v = reinterpret_cast<const int*>(&p.rec)[tid];
        for (int i = tid; i < 512; i += CT) P.grid[i] = iq3s_grid[i];
        if (tid < NR) reinterpret_cast<int*>(&P.ra)[tid] = v;
        if (tid == 0) { P.geo = p.geo; P.lwq = p.wq; P.lwz = p.wz; P.lwo = p.wo; P.lyq = static_cast<const uint8_t*>(p.rec.yq); P.lbo = p.bo; }
    }
    if (tid == 0) P.vb = (int) (tk % (unsigned) G);
    __syncthreads();
    const int b = P.vb;
    STP(tid == 0, ST_ENTRY);
    unsigned PH = 0;   // mbarrier parities (PB_*)
    unsigned* c = p.cnt + (size_t) p.par * NCTR;
    // the full-size grid keeps its tuned split; a smaller one (fewer SMs) deals the tiles round-robin, puts the rec heads on
    // the last min(heads, G) CTAs (a CTA takes several heads when there are fewer) and gives a CTA several out tiles
    const bool full = MS::USE_PRT3 && G == MS::R_CTA0 + MS::R_HV;
    const PSplit ps = full ? p_split(b, G, -3)
                           : PSplit{b, G, (b < MS::P_NT ? (MS::P_NT - 1 - b) / G + 1 : 0), 0, -1};
    const int mine = ps.n;
    const int rec_n = G < MS::R_HV ? G : MS::R_HV, rec0 = G - rec_n;
    const bool rec_role = b >= rec0;
    const int n_heads = rec_role ? (MS::R_HV - (b - rec0) + rec_n - 1) / rec_n : 0;
    constexpr int O_TILES = MS::O_NOUT / 16;
    const int n_out = b < O_TILES ? (O_TILES - b + G - 1) / G : 0;
    const bool out_role = n_out > 0;
    // the weights do not depend on the first read: the CTA's first pair tiles and the rec head's state and conv history
    // are requested before the grid dependency wait
#if __CUDA_ARCH__ >= 900
    if (tid == 0) { pfence(); for (int k = 0; k < P.geo.ns && k < mine; ++k) m_fill<MS>(p, P, ps, k, sm); }
    if (rec_role && p.segs == nullptr && tid == 96) {
        const int head = b - rec0, qh = head % MS::R_HK, qk = S * MS::R_HK;
        const float* st0 = p.rec.state;
        const float* hist = st0 + (size_t) S * MS::R_HV * S;
        pf_l2(st0 + (size_t) head * S * S, (size_t) S * S * 4);
        pf_l2(hist + (size_t) qh * S * 3, (size_t) S * 3 * 4);
        pf_l2(hist + (size_t) (qk + qh * S) * 3, (size_t) S * 3 * 4);
        pf_l2(hist + (size_t) (2 * qk + head * S) * 3, (size_t) S * 3 * 4);
    }
    // the out tile `ot` (16 rows) into the tile region; the next one is prefetched to L2
    auto out_req = [&](int ot) {
        pfence();
        STP(true, ST_OUT_REQ0);
        mbar_expect_tx(&P.ofull, 16 * P.geo.orb);
        for (int r = 0; r < 16; ++r) bulk_w2s(sm + r * P.geo.ors, P.lwo + (size_t) (ot * 16 + r) * P.geo.orow, P.geo.orb, &P.ofull);
        if constexpr (FO == 8) for (int r = 0; r < 16; ++r) if (P.geo.orow > P.geo.orb) pf_l2(P.lwo + (size_t) (ot * 16 + r) * P.geo.orow + P.geo.orb, P.geo.orow - P.geo.orb);   // the row tails
        if (ot + G < O_TILES) pf_l2(P.lwo + (size_t) ((ot + G) * 16) * P.geo.orow, (size_t) 16 * P.geo.orow);
        STP(true, ST_OUT_REQ1);
    };
#else
    auto m_fill_ada = [&](int k, int ltid) {
        const uint8_t* s; int by, ty, no, r0; float* y;
        m_tile<MS>(p, P, ps.tile(k), s, by, ty, y, no, r0);
        char* dst = sm + (size_t) (k % P.geo.ns) * P.geo.slotb;
        for (int o = 16 * ltid; o < by; o += 16 * 256) hc_cp16(dst + o, s + o);
    };
    {
        const int gi0 = wp >> 3, ltid0 = tid & 255, ns_g = P.geo.ns >> 1;
        for (int j = 0; j < ns_g; ++j) {
            const int k = gi0 + 2 * j;
            if (k < mine) m_fill_ada(k, ltid0);
            hc_cp_commit();
        }
    }
    if (rec_role && p.segs == nullptr && wp == 3) {
        const int head = b - rec0, qh = head % MS::R_HK, qk = S * MS::R_HK;
        const float* st0 = p.rec.state;
        const float* hist = st0 + (size_t) S * MS::R_HV * S;
        if (lane == 0) {
            prefetch_l2_lines(hist + (size_t) qh * S * 3, (size_t) S * 3 * 4);
            prefetch_l2_lines(hist + (size_t) (qk + qh * S) * 3, (size_t) S * 3 * 4);
            prefetch_l2_lines(hist + (size_t) (2 * qk + head * S) * 3, (size_t) S * 3 * 4);
        }
    }
    auto out_req_ada = [&](int ot) {
        STP(tid == 0, ST_OUT_REQ0);
        const int units = P.geo.orb >> 4;
        for (int q = tid; q < 16 * units; q += CT) {
            const int r = q / units, o = (q - r * units) << 4;
            hc_cp16(sm + r * P.geo.ors + o, P.lwo + (size_t) (ot * 16 + r) * P.geo.orow + o);
        }
        hc_cp_commit();
        if constexpr (FO == 8 && MS::O_Q8_SMEM_CH < MS::O_NIN / 512) {
            const int tail = P.geo.orow - P.geo.orb, tr = (tail + 127) >> 7;
            if (tr > 0 && tid < 16 * tr) {
                const int r = tid / tr, o = (tid - r * tr) << 7;
                if (o < tail) asm volatile("prefetch.global.L2 [%0];" ::"l"(P.lwo + (size_t) (ot * 16 + r) * P.geo.orow + P.geo.orb + o) : "memory");
            }
        }
        if (ot + G < O_TILES) {
            const char* nxt = (const char*) (P.lwo + (size_t) ((ot + G) * 16) * P.geo.orow);
            for (size_t o = 128 * (size_t) tid; o < (size_t) 16 * P.geo.orow; o += 128 * CT)
                asm volatile("prefetch.global.L2 [%0];" ::"l"(nxt + o) : "memory");
        }
        STP(tid == 0, ST_OUT_REQ1);
    };
#endif
    pdl_wait();
    STP(tid == 0, ST_WAIT);
    if (b == 0 && tid == 0) for (int k = 0; k < NCTR; ++k) p.cnt[(1 - p.par) * NCTR + k] = 0;   // the set the next launch uses
    pdl_launch_dependents();
    // ======== pair
    {
        const int gi = wp >> 3, lw = wp & 7, ltid = tid & 255, g = lane >> 2, t = lane & 3;
        const int hb = lw & 3, n = hb & 1, nchunk = MS::P_NIN / 512, nb32 = MS::P_NIN / 32;
        static_assert(XT <= kMaxCols && 8 * 16 * kMaxCols == 1024, "gred holds 8 warps x 16 rows x kMaxCols floats per group");
        float* gred = reinterpret_cast<float*>(sm + OFF_PRED) + gi * 1024;
        XFrag xs[3];
#pragma unroll
        for (int j = 0; j < 3; ++j)
            if (mine > 0 && (lw >> 2) + 2 * j < nchunk) pair_xfrag_cg(xs[j], (lw >> 2) + 2 * j, hb, g, t, p.xq, nb32, T);
        // the rec heads' alpha/beta (job = head * 2T + 2t + beta), dealt over the CTAs of the second group
        auto ab_jobs = [&]() {
            const int j0 = full ? (b - Q3_0) * 8 : b * 8, js = full ? 320 : G * 8;
            for (int j = j0 + lw; j < MS::R_HV * 2 * T; j += js) {
                const int head = j / (2 * T), r = j % (2 * T);
                const float v = ab_one_g_s<MS>(P.ra, head, r & 1, r >> 1, lane);
                if (lane == 0) p.abv[head * 2 * XT + r] = v;
            }
            barn(2 + gi, 256);
        };
        const bool no_qkv = gi >= mine || ps.tile(gi) >= MS::P_NTQ;   // no qkv tile in this group
        if (!full && gi == 1 && no_qkv) ab_jobs();
        if (ltid == 0 && no_qkv) { STP(true, ST_PAIR_REL + gi); redrel(&c[C_PAIR]); }
        for (int k = gi; k < mine; k += 2) {
            const int ns = P.geo.ns, slot = k % ns;
            const uint8_t* s; int by, ty, no, row0; float* y;
            m_tile<MS>(p, P, ps.tile(k), s, by, ty, y, no, row0);
#if __CUDA_ARCH__ >= 900
            mwait(&P.slot[slot], ((PH >> (PB_SLOT + slot)) ^ (unsigned) (k / ns)) & 1u);   // slot uses before tile k: k / ns
#else
            if ((ns >> 1) == 2) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            barn(2 + gi, 256);
#endif
            const uint8_t* sl = reinterpret_cast<const uint8_t*>(sm) + (size_t) slot * P.geo.slotb;
            const int row_bytes = (MS::P_NIN / 256) * sb_bytes(ty);
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            by_tq_tz<FQ, FZ>(ty, P.geo.tq, [&](auto TY) { pair_terms_xr<decltype(TY)::value>(acc, sl + g * row_bytes, sl + (g + 8) * row_bytes, lw, hb, n, t, nchunk, xs, P.grid); });
            float* rw = gred + lw * 16 * kMaxCols;
            rw[g * kMaxCols + 2 * t] = acc[0];
            rw[g * kMaxCols + 2 * t + 1] = acc[1];
            rw[(g + 8) * kMaxCols + 2 * t] = acc[2];
            rw[(g + 8) * kMaxCols + 2 * t + 1] = acc[3];
            barn(2 + gi, 256);
            STP(ltid == 0, ST_TILE0 + k);
            const bool qrel = ps.tile(k) < MS::P_NTQ && (k + 2 >= mine || ps.tile(k + 2) >= MS::P_NTQ);   // this group's last qkv tile
#if __CUDA_ARCH__ >= 900
            if (ltid == 0 && k + ns < mine && !qrel) { pfence(); m_fill<MS>(p, P, ps, k + ns, sm); }   // the slot's next tile
#else
            if (!qrel) {
                if (k + ns < mine) m_fill_ada(k + ns, ltid);
                if ((ns >> 1) == 2 || k + ns < mine) hc_cp_commit();
            }
#endif
            if (ltid < 16 * kMaxCols) {
                const int row = ltid / kMaxCols, col = ltid % kMaxCols;
                if (col < T) {
                    const float* rr2 = gred + row * kMaxCols + col;
                    constexpr int WS = 16 * kMaxCols;
                    const float v = ((rr2[0] + rr2[4 * WS]) + (rr2[WS] + rr2[5 * WS])) + ((rr2[2 * WS] + rr2[6 * WS]) + (rr2[3 * WS] + rr2[7 * WS]));
                    y[(size_t) col * no + row0 + row] = v;
                }
            }
            barn(2 + gi, 256);
            if (gi == 1 && (full ? (b >= Q3_0 && b < Q3_0 + 40 && k == 1) : qrel)) ab_jobs();
            if (ltid == 0 && qrel) { STP(true, ST_PAIR_REL + gi); redrel(&c[C_PAIR]); }
#if __CUDA_ARCH__ >= 900
            if (ltid == 0 && k + ns < mine && qrel) { pfence(); m_fill<MS>(p, P, ps, k + ns, sm); }   // after the release
#else
            if (qrel) {
                if (k + ns < mine) m_fill_ada(k + ns, ltid);
                if ((ns >> 1) == 2 || k + ns < mine) hc_cp_commit();
            }
#endif
        }
#if __CUDA_ARCH__ < 900
        hc_cp_wait();
#endif
        if (ltid == 0) { STP(true, ST_PZ_REL + gi); redrel(&c[C_PZ]); }
        // every slot's uses by both groups
        for (int k = 0; k < mine; ++k) PH ^= 1u << (PB_SLOT + k % P.geo.ns);
        if (p.segs != nullptr && tid < T) {
            const SegRow sr = p.segs[tid];
            P.seg_st[tid] = sr.gdn + p.state_off;
            P.seg_r0[tid] = sr.row0;
        }
        cbar();
        STP(tid == 0, ST_PAIR_END);
    }
    if (p.pair_only != 0) return;
    // ======== out tile into smem (the pair's ring is free; rec lives above it)
#if __CUDA_ARCH__ >= 900
    if (out_role && !rec_role && tid == 32) out_req(b);
#else
    if (out_role && !rec_role) out_req_ada(b);
#endif
    // ======== rec (the heads over the last CTAs; rec_rank's code with RecS)
    for (int hi = 0; hi < n_heads; ++hi) {
        const DecRecArgs& a = P.ra;
        const int head = b - rec0 + hi * rec_n, rank = tid / 128, ltid = tid % 128, rg = ltid / 32, bid = 8 + rank, col = rank * 32 + lane;
        const int qh = head % a.h_k, qk = S * a.h_k, value_dim = S * a.h_v, Cc = a.C;
        const int cq = qh * S + ltid, ck = qk + qh * S + ltid, cv = 2 * qk + head * S + col;
        const float* const st0 = p.segs != nullptr ? global_ptr(P.seg_st[0]) : global_ptr(a.state);
        float wq[4], wk[4], wv[4], hq[3], hk[3], hv[3];
        {
            const float* hist = st0 + (size_t) S * a.h_v * S;
#pragma unroll
            for (int j = 0; j < 4; ++j) { wq[j] = __ldg(a.conv_w + cq * 4 + j); wk[j] = __ldg(a.conv_w + ck * 4 + j); wv[j] = __ldg(a.conv_w + cv * 4 + j); }
#pragma unroll
            for (int j = 0; j < 3; ++j) { hq[j] = hist[cq * 3 + j]; hk[j] = hist[ck * 3 + j]; hv[j] = hist[cv * 3 + j]; }
        }
        if (p.segs != nullptr) {   // warm any later segments' head state into L2 before spinning on C_PAIR
            for (int t = 1; t < T; ++t)
                if (P.seg_r0[t] == t) {
                    const float* pf_p = global_ptr(P.seg_st[t]) + ((size_t) (tid >> 2) * a.h_v + head) * S + (tid & 3) * 32;
                    asm volatile("prefetch.global.L2 [%0];" ::"l"(pf_p) : "memory");
                }
        }
        const float gam = __ldg(a.gamma + col);
        if (tid == 0) spin_ge(&c[C_PAIR], (unsigned) (2 * G));
        cbar();
        STP(tid == 0, ST_R_PAIR);
        if (rg == 0 && lane < 2 * T) {   // every rank's copy of the head's alpha/beta (computed in the pair phase)
            const float v = __uint_as_float(ldca32(p.abv + head * 2 * XT + lane));
            ((lane & 1) ? RS_.b[rank] : RS_.g[rank])[lane >> 1] = v;
        }
        float xq[TM], xk[TM], xv[TM], zz[TM];
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            xq[t] = t < T ? a.qkv[(size_t) t * Cc + cq] : 0.0f;
            xk[t] = t < T ? a.qkv[(size_t) t * Cc + ck] : 0.0f;
            xv[t] = t < T && rg == 1 ? a.qkv[(size_t) t * Cc + cv] : 0.0f;
            zz[t] = 0.0f;
        }
        // the state tile: after the hop and the qkv loads (an in-flight 64 KB copy delays this SM's loads and polls)
#if __CUDA_ARCH__ >= 900
        if (p.segs == nullptr && tid == 0) { pfence(); mbar_expect_tx(&P.rbar, S * S * 4); tma_2d(sm, reinterpret_cast<const CUtensorMap*>(&p.stm), head * S, 0, &P.rbar); }
#else
        {
            const uint8_t* st_base = reinterpret_cast<const uint8_t*>(st0 + (size_t) head * S);
            const size_t st_stride = (size_t) a.h_v * S * 4;
#pragma unroll
            for (int sp = 0; sp < 8; ++sp) {
                const int sr = 16 * sp + wp;
                hc_cp16(sm + (sr * 512 + 16 * lane), st_base + (size_t) sr * st_stride + 16 * lane);
            }
            hc_cp_commit();
        }
#endif
        float yq[TM], yk[TM], yv[TM];   // yv: rank's value columns (rg 1), held for the second half's staging
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t >= T) break;
            int j_seg = t;
            if (p.segs != nullptr) {
                const int r0 = P.seg_r0[t];
                j_seg = t - r0;
                if (t > 0 && j_seg == 0) {
                    const float* hist = global_ptr(P.seg_st[t]) + (size_t) S * a.h_v * S;
#pragma unroll
                    for (int j = 0; j < 3; ++j) { hq[j] = hist[cq * 3 + j]; hk[j] = hist[ck * 3 + j]; hv[j] = hist[cv * 3 + j]; }
                }
            }
            yq[t] = conv_silu_seg(hq, wq, xq, t, j_seg);
            yk[t] = conv_silu_seg(hk, wk, xk, t, j_seg);
            float sq = yq[t] * yq[t], sk = yk[t] * yk[t];
            for (int o = 16; o > 0; o >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, o); sk += __shfl_xor_sync(0xffffffffu, sk, o); }
            if (lane == 0) { RS_.part[rank][0][t][rg] = sq; RS_.part[rank][1][t][rg] = sk; }
            if (rg == 1) {
                yv[t] = conv_silu_seg(hv, wv, xv, t, j_seg);
                if (t < RXT) RS_.v[rank][t][lane] = yv[t];
                a.h[(size_t) t * Cc + cv] = yv[t];
            }
        }
        barn(bid, 128);
        const bool write_qk = rank == 0 && head < a.h_k;
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t >= T) break;
            const float ssq = RS_.part[rank][0][t][0] + RS_.part[rank][0][t][1] + RS_.part[rank][0][t][2] + RS_.part[rank][0][t][3];
            const float ssk = RS_.part[rank][1][t][0] + RS_.part[rank][1][t][1] + RS_.part[rank][1][t][2] + RS_.part[rank][1][t][3];
            yq[t] *= rsqrtf(ssq + a.eps);
            yk[t] *= rsqrtf(ssk + a.eps);
            if (rank == 0 && t < RXT) { RS_.qn[t][ltid] = yq[t]; RS_.kn[t][ltid] = yk[t]; }
            if (write_qk) { a.h[(size_t) t * Cc + cq] = yq[t]; a.h[(size_t) t * Cc + ck] = yk[t]; }
        }
        if (ltid < T) {
            if (rank == 0) a.gate[(size_t) ltid * a.h_v + head] = RS_.g[rank][ltid];
            if (rank == 1) a.beta[(size_t) ltid * a.h_v + head] = RS_.b[rank][ltid];
        }
#if __CUDA_ARCH__ >= 900
        if (p.segs == nullptr) MW(&P.rbar, PB_REC);   // the state tile (tensor copy issued above)
#else
        hc_cp_wait();
        cbar();
#endif
        STP(tid == 0, ST_R_STATE);
        float sreg[RPG];
#if __CUDA_ARCH__ >= 900
        if (p.segs != nullptr) {
            const float* base = st0 + ((size_t) (rg * RPG) * a.h_v + head) * S + col;
            const size_t row_stride = (size_t) a.h_v * S;
#pragma unroll
            for (int r = 0; r < RPG; ++r) sreg[r] = __ldg(&base[r * row_stride]);
        } else
#endif
        {
            const float* stile = reinterpret_cast<const float*>(sm);
#pragma unroll
            for (int r = 0; r < RPG; ++r) sreg[r] = stile[(rg * RPG + r) * S + col];
        }
        cbar();   // the state tile is consumed (the out tile lands there); also the ranks' qn/kn
#if __CUDA_ARCH__ >= 900
        if (out_role && hi == n_heads - 1 && tid == 32) out_req(b);
#else
        if (out_role && hi == n_heads - 1) out_req_ada(b);
#endif
        float wsum_t = 0.0f;
        for (int t = 0; t < T; ++t) {
            if (TM > RXT && t == RXT) {   // the second half's q/k/v into the staging rows, once every rank has read the first's
                cbar();
#pragma unroll
                for (int u = RXT; u < TM; ++u) {
                    if (u >= T) break;
                    if (rank == 0) { RS_.qn[u - RXT][ltid] = yq[u]; RS_.kn[u - RXT][ltid] = yk[u]; }
                    if (rg == 1) RS_.v[rank][u - RXT][lane] = yv[u];
                }
                cbar();
            }
            if (p.segs != nullptr && t > 0 && P.seg_r0[t] == t) {
                const float* base = global_ptr(P.seg_st[t]) + ((size_t) (rg * RPG) * a.h_v + head) * S + col;
                const size_t row_stride = (size_t) a.h_v * S;
#pragma unroll
                for (int r = 0; r < RPG; ++r) sreg[r] = __ldg(&base[r * row_stride]);
            }
            const int ts = TM > RXT && t >= RXT ? t - RXT : t;   // the token's staging row
            const float gg = __expf(RS_.g[rank][t]);
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) kv = fmaf(sreg[r], RS_.kn[ts][rg * RPG + r], kv);
            RS_.red_kv[rank][rg][lane] = kv;
            barn(bid, 128);
            const float kv_col = RS_.red_kv[rank][0][lane] + RS_.red_kv[rank][1][lane] + RS_.red_kv[rank][2][lane] + RS_.red_kv[rank][3][lane];
            const float delta = (RS_.v[rank][ts][lane] - gg * kv_col) * RS_.b[rank][t];
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                sreg[r] = fmaf(gg, sreg[r], RS_.kn[ts][rg * RPG + r] * delta);
                o = fmaf(sreg[r], RS_.qn[ts][rg * RPG + r], o);
            }
            RS_.red_o[rank][rg][lane] = o;
            barn(bid, 128);
            if (rg == 0)
                RS_.oc[rank][t][lane] = (RS_.red_o[rank][0][lane] + RS_.red_o[rank][1][lane] + RS_.red_o[rank][2][lane] + RS_.red_o[rank][3][lane]) * rsqrtf((float) S);
        }
        if (rg == 0)   // the sums of squares after the chain (the same butterfly per token)
            for (int t = 0; t < T; ++t) {
                const float sq_part = sq32(RS_.oc[rank][t][lane]);
                if (lane == t) wsum_t = sq_part;
            }
        if (rg == 0 && lane < T) RS_.wsum[lane][rank] = wsum_t;
        STP(tid == 0, ST_R_TOKENS);
        if (tid == 0) spin_ge(&c[C_PZ], (unsigned) (2 * G));
        cbar();
        STP(tid == 0, ST_R_PZ);
        if (rg == 0)
#pragma unroll
            for (int t = 0; t < TM; ++t) zz[t] = t < T ? a.z[(size_t) t * value_dim + head * S + col] : 0.0f;
        if (rg == 0) {
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                if (t >= T) break;
                const float ss = RS_.wsum[t][0] + RS_.wsum[t][1] + RS_.wsum[t][2] + RS_.wsum[t][3];
                norm_q8(a, t, head, a.h_v, rank, lane, RS_.oc[rank][t][lane], ss, gam, zz[t]);
            }
        }
        cbar();
        if (tid == 0) { STP(true, ST_R_REC); redrel(&c[C_REC]); }
    }
    // ======== out (dense_tc_one<type, O_NLW logical warps> on 16 warps)
    if (out_role) {
        const int g = lane >> 2, t = lane & 3, nb32 = MS::O_NIN / 32;
        const int ors = P.geo.ors, osb = sb_bytes(P.geo.to);
        constexpr int RC = o_rc(TM);
        constexpr bool oxs_fixed = FO != 0 && TM <= RXT && make_geo_s<MS>(23, 23, FO, RC).ox + TM * (MS::O_NIN / 32) * kQ81 <= OFF_PERM;
        const bool oxs = FO != 0 && TM <= RXT ? oxs_fixed : P.geo.ox + T * nb32 * kQ81 <= OFF_PERM;   // x staged in smem (else read from L2 through L1)
        const uint8_t* xsm = oxs ? reinterpret_cast<const uint8_t*>(sm + P.geo.ox) : P.lyq;
        float* red = reinterpret_cast<float*>(sm + P.geo.ored);
#if __CUDA_ARCH__ >= 900
        if (oxs) {
            if (tid == 0) hop_copy(&c[C_REC], MS::R_HV, sm + P.geo.ox, P.lyq, (unsigned) (T * nb32 * kQ81), &P.oxbar);
            MW(&P.oxbar, PB_OX);
        } else {
            if (tid == 0) spin_ge(&c[C_REC], MS::R_HV);
            cbar();
        }
#else
        if (tid == 0) spin_ge(&c[C_REC], MS::R_HV);
        cbar();
        if (oxs) {
            const int nwords = (T * nb32 * kQ81) >> 2;
            uint32_t* dst_x = reinterpret_cast<uint32_t*>(sm + P.geo.ox);
            const uint32_t* src_x = reinterpret_cast<const uint32_t*>(P.lyq);
            for (int q = tid; q < nwords; q += CT) dst_x[q] = ldca32(src_x + q);
        }
#endif
        STP(tid == 0, ST_O_REC);
#pragma unroll 1
        for (int oj = 0; oj < n_out; ++oj) {
        const int ot = b + oj * G;
#if __CUDA_ARCH__ >= 900
        MW(&P.ofull, PB_OW);
#else
        hc_cp_wait();
        cbar();
#endif
        STP(tid == 0, ST_OFULL);
        const uint8_t* slot = reinterpret_cast<const uint8_t*>(sm);
        if constexpr (FO == 8) {
            // Q8_0: the warp order of the one-kernel projection it replaces (dense_tc's 1024-value chunks over two warp
            // groups): warp 4 * ks + hb adds its half super-block of the 512-value chunks 2 j + ks in order
            if (wp < 8) {
                const int hb = wp & 3, ks = wp >> 2, sbi = hb >> 1, n = hb & 1;
                const uint8_t* rowA = slot + g * ors + sbi * osb;
                const uint8_t* rowB = slot + (g + 8) * ors + sbi * osb;
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
                for (int j = 0; j < MS::O_NIN / 1024; ++j) {
                    const int cch = 2 * j + ks;
                    XFrag xf;
#pragma unroll
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const int k = 16 * cch + 4 * hb + k4;
                        xf.b0[k4] = xf.b1[k4] = 0;
                        if (g < T) {
                            const uint8_t* xb = xsm + ((size_t) g * nb32 + k) * kQ81;
                            if (oxs) {
                                xf.b0[k4] = *(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                                xf.b1[k4] = *(reinterpret_cast<const unsigned int*>(xb + 20) + t);
                            } else {
                                xf.b0[k4] = ldca32(xb + 4 + 4 * t);
                                xf.b1[k4] = ldca32(xb + 20 + 4 * t);
                            }
                        }
#pragma unroll
                        for (int e2 = 0; e2 < 2; ++e2) {
                            const int col = 2 * t + e2;
                            const uint8_t* xd = xsm + ((size_t) col * nb32 + k) * kQ81;
                            xf.d8[k4][e2] = col < T ? (oxs ? __low2float(*reinterpret_cast<const half2*>(xd)) : __half2float(__ushort_as_half(ldca16(xd)))) : 0.0f;
                        }
                    }
                    constexpr int SB = Fmt<8>::SB;
                    const uint8_t* pp[2] = {rowA + cch * 2 * SB, rowB + cch * 2 * SB};
                    if constexpr (MS::O_Q8_SMEM_CH < MS::O_NIN / 512) {
                        if (cch >= MS::O_Q8_SMEM_CH) {   // past the smem part: this CTA's rows in the weights (prefetched to L2)
                            const uint8_t* gw = P.lwo + (size_t) (ot * 16) * P.geo.orow + sbi * osb + cch * 2 * SB;
                            pp[0] = gw + (size_t) g * P.geo.orow; pp[1] = gw + (size_t) (g + 8) * P.geo.orow;
                        }
                    }
                    half_sb_terms<8>(acc, pp, n, t, xf, 0u, 0u, 0u, 0u, P.grid);
                }
                float* rw = red + wp * 16 * RC;
                if (2 * t + 1 < RC) {
                    rw[g * RC + 2 * t] = acc[0];
                    rw[g * RC + 2 * t + 1] = acc[1];
                    rw[(g + 8) * RC + 2 * t] = acc[2];
                    rw[(g + 8) * RC + 2 * t + 1] = acc[3];
                }
            }
        } else {
            for (int lw = wp; lw < MS::O_NLW; lw += 16) {
                const int hb = lw & 3, sbi = hb >> 1, n = hb & 1;
                const uint8_t* rowA = slot + g * ors + sbi * osb;
                const uint8_t* rowB = slot + (g + 8) * ors + sbi * osb;
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                XFrag xf[2];
    #pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int cch = (lw >> 2) + cc * (MS::O_NLW / 4);
    #pragma unroll
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const int k = 16 * cch + 4 * hb + k4;
                        xf[cc].b0[k4] = xf[cc].b1[k4] = 0;
                        if (g < T) {
                            const uint8_t* xb = xsm + ((size_t) g * nb32 + k) * kQ81;
                            if (oxs) {
                                xf[cc].b0[k4] = *(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                                xf[cc].b1[k4] = *(reinterpret_cast<const unsigned int*>(xb + 20) + t);
                            } else {
                                xf[cc].b0[k4] = ldca32(xb + 4 + 4 * t);
                                xf[cc].b1[k4] = ldca32(xb + 20 + 4 * t);
                            }
                        }
    #pragma unroll
                        for (int e2 = 0; e2 < 2; ++e2) {
                            const int col = 2 * t + e2;
                            const uint8_t* xd = xsm + ((size_t) col * nb32 + k) * kQ81;
                            xf[cc].d8[k4][e2] = col < T ? (oxs ? __low2float(*reinterpret_cast<const half2*>(xd)) : __half2float(__ushort_as_half(ldca16(xd)))) : 0.0f;
                        }
                    }
                }
                by_to<FO>(P.geo.to, [&](auto TY) {
                    constexpr int TT = decltype(TY)::value, SB = Fmt<TT>::SB;
                    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                    if constexpr (TT == 23) {
                        const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
                        t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3];
                    }
    #pragma unroll
                    for (int cc = 0; cc < 2; ++cc) {
                        const int cch = (lw >> 2) + cc * (MS::O_NLW / 4);
                        const uint8_t* const pp[2] = {rowA + cch * 2 * SB, rowB + cch * 2 * SB};
                        half_sb_terms<TT>(acc, pp, n, t, xf[cc], t0, t1, t2, t3, P.grid);
                    }
                });
                float* rw = red + lw * 16 * RC;
                if (2 * t + 1 < RC) {
                    rw[g * RC + 2 * t] = acc[0];
                    rw[g * RC + 2 * t + 1] = acc[1];
                    rw[(g + 8) * RC + 2 * t] = acc[2];
                    rw[(g + 8) * RC + 2 * t + 1] = acc[3];
                }
            }
        }
        cbar();
#if __CUDA_ARCH__ >= 900
        if (oj + 1 < n_out && tid == 32) out_req(ot + G);   // the tile region is free
#else
        if (oj + 1 < n_out) out_req_ada(ot + G);   // the tile region is free
#endif
        if (tid < 16 * RC) {
            const int row = tid / RC, col = tid % RC;
            if (col < T) {
                constexpr int WS = 16 * RC;
                const float* rr2 = red + row * RC + col;
                float bov;
                if constexpr (FO == 8) {   // ((hb0 + hb1) + hb2) + hb3 per warp group, then the groups
                    bov = (((rr2[0] + rr2[WS]) + rr2[2 * WS]) + rr2[3 * WS]) + (((rr2[4 * WS] + rr2[5 * WS]) + rr2[6 * WS]) + rr2[7 * WS]);
                } else {
                    float h[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float v = rr2[q * WS];
#pragma unroll
                        for (int j = 1; j < MS::O_NLW / 4; ++j) v += rr2[(4 * j + q) * WS];
                        h[q] = v;
                    }
                    bov = (h[0] + h[1]) + (h[2] + h[3]);
                }
                P.lbo[(size_t) col * MS::O_NOUT + ot * 16 + row] = bov;
            }
        }
        cbar();   // the reduction has read this tile's partial sums
        }
        STP(tid == 0, ST_O_DONE);
    }
#undef STP
#endif
}

}  // namespace mkc

namespace basalt::kernels {
namespace {
using namespace mkmid;

struct MidDev {
    bool checked = false, ok = false;
    int major = 0;
    int sms = 0;               // device SM count
    unsigned* cnt = nullptr;   // [2][NCTR] hand-off counters, then the arrival ticket
    float* abv = nullptr;
};
MidDev g_mid[16];
MidDev& mid_dev() {
    int dev = 0;
    cudaGetDevice(&dev);
    static MidDev none;
    if (dev < 0 || dev >= 16) return none;
    return g_mid[dev];
}

template <class MS>
int mid_default_ctas(const MidDev& d) {
    constexpr int kMax = MS::R_CTA0 + MS::R_HV;
    return d.sms < kMax ? d.sms : kMax;
}
constexpr int kMidMinCtas = 16;
using MFn = void (*)(MP);
bool type_ok(int t) { return t == 8 || t == 12 || t == 13 || t == 14 || t == 21 || t == 23; }
// Q8_0 output has its own FO == 8 instances (not built for stamping)
bool types_ok(const MidChainArgs& a) {
    if (!type_ok(a.type_q) || !type_ok(a.type_z) || !type_ok(a.type_o)) return false;
    return a.type_o != 8 || a.stamps == nullptr;
}

// One kernel per (window rows, projection types) for the projection type triples of the packs, and the generic ones (the
// types picked at run time, with FO == 8 split out for Q8_0 output) for any other.
#define MID_TRIPLES X(14, 14, 14) X(14, 14, 8) X(8, 8, 14) X(23, 21, 12) X(8, 8, 8)
template <class MS, int T>
MFn mid_pick_t(int q, int z, int o) {
#define X(a, b, c) if (q == a && z == b && o == c) return k_mid<MS, T, a, b, c, false>;
    MID_TRIPLES
#undef X
    if (o == 8) return k_mid<MS, T, 0, 0, 8, false>;
    return k_mid<MS, T, 0, 0, 0, false>;
}
// the stamping instances (bench only): (14, 14, 14) and the generic one
template <class MS, int T>
MFn mid_pick_st(int q, int z, int o) {
    if (q == 14 && z == 14 && o == 14) return k_mid<MS, T, 14, 14, 14, true>;
    return k_mid<MS, T, 0, 0, 0, true>;
}
// a window of more than RXT rows: one instance per type triple, the rows at run time
template <class MS>
MFn mid_pick(int T, int q, int z, int o, bool st = false) {
    switch (T) {
        case 1: return st ? mid_pick_st<MS, 1>(q, z, o) : mid_pick_t<MS, 1>(q, z, o);
        case 2: return st ? mid_pick_st<MS, 2>(q, z, o) : mid_pick_t<MS, 2>(q, z, o);
        case 3: return st ? mid_pick_st<MS, 3>(q, z, o) : mid_pick_t<MS, 3>(q, z, o);
        case 4: return st ? mid_pick_st<MS, 4>(q, z, o) : mid_pick_t<MS, 4>(q, z, o);
        default: return st ? mid_pick_st<MS, XT>(q, z, o) : mid_pick_t<MS, XT>(q, z, o);
    }
}

template <class MS>
bool mid_setup_attrs() {
    bool ok = true;
    for (const int t : {1, 2, 3, 4, XT}) {
        if (!ok) break;
        ok = cudaFuncSetAttribute((const void*) mid_pick<MS>(t, 0, 0, 0), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX) == cudaSuccess;
        if (ok) ok = cudaFuncSetAttribute((const void*) mid_pick<MS>(t, 0, 0, 8), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX) == cudaSuccess;
        if (ok) ok = cudaFuncSetAttribute((const void*) mid_pick<MS>(t, 0, 0, 0, true), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX) == cudaSuccess;
        if (ok) ok = cudaFuncSetAttribute((const void*) mid_pick<MS>(t, 14, 14, 14, true), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX) == cudaSuccess;
#define X(a, b, c) if (ok) ok = cudaFuncSetAttribute((const void*) mid_pick<MS>(t, a, b, c), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX) == cudaSuccess;
        MID_TRIPLES
#undef X
    }
    return ok;
}
}  // namespace

void mid_chain_init() {
    MidDev& d = mid_dev();
    if (d.checked) return;
    d.checked = true;
    int dev = 0, optin = 0, sms = 0, major = 0, minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    const char* env_ada = std::getenv("BASALT_ADA_MID_CHAIN");
    const bool ada_disabled = env_ada && env_ada[0] == '0' && env_ada[1] == '\0';
    const bool arch_ok = major >= 9 || (major == 8 && minor == 9 && !ada_disabled);
    if (!arch_ok || !hc_fused_supported() || sms < kMidMinCtas || optin < SMEM_MAX) {
        basalt::log::warn("basalt", "mid_chain: device not covered (compute capability %d.%d, %d SMs, %d B optin smem; need 8.9 or 9.x+, %d, %d): the unfused kernels run",
                          major, minor, sms, optin, kMidMinCtas, SMEM_MAX);
        return;
    }
    d.major = major;
    d.sms = sms;
    wait_abort_init();
    unsigned long long* const word = wait_abort_device_word();
    bool ok = cudaMalloc((void**) &d.cnt, (2 * NCTR + 1) * 4) == cudaSuccess &&
              cudaMemset(d.cnt, 0, (2 * NCTR + 1) * 4) == cudaSuccess &&
              cudaMalloc((void**) &d.abv, (size_t) MidFlash::R_HV * 2 * XT * 4) == cudaSuccess &&
              cudaMemcpyToSymbol(mkb_word, &word, sizeof word) == cudaSuccess &&
              mid_setup_attrs<MidFlash>() && mid_setup_attrs<MidA3b>();
    cudaDeviceSynchronize();
    d.ok = ok && cudaGetLastError() == cudaSuccess;
    if (!d.ok) {
        basalt::log::error("basalt", "mid_chain: FATAL: kernel initialisation failed on a covered device (%s)", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
}

int mid_chain_ring_slots(int type_q, int type_z, int type_o) {
    return basalt::models::qwen4exp::shape_index() == basalt::models::qwen4exp::kA3bShape
               ? make_geo_s<MidA3b>(type_q, type_z, type_o, 4).ns
               : make_geo_s<MidFlash>(type_q, type_z, type_o, 4).ns;
}

bool mid_chain_supported(const MidChainArgs& a) {
    const MidDev& d = mid_dev();
    const bool is_flash = a.rec.n_embd == MidFlash::P_NIN && a.rec.h_v == MidFlash::R_HV &&
                          a.rec.h_k == MidFlash::R_HK && a.rec.C == MidFlash::R_C;
    const bool is_a3b = a.rec.n_embd == MidA3b::P_NIN && a.rec.h_v == MidA3b::R_HV &&
                        a.rec.h_k == MidA3b::R_HK && a.rec.C == MidA3b::R_C;
    if (!is_flash && !is_a3b) return false;
    const int def_ctas = is_a3b ? mid_default_ctas<MidA3b>(d) : mid_default_ctas<MidFlash>(d);
    const int eff_ctas = a.ctas > 0 ? a.ctas : def_ctas;
    const bool q8_out_ok = a.type_o != 8 || (a.type_q == 8 && a.type_z == 8) || eff_ctas >= a.rec.n_embd / 16;
    const bool state_ok = a.segs != nullptr ? (a.state_off & 3) == 0 : (a.rec.state != nullptr && ((uintptr_t) a.rec.state & 15) == 0);
    return d.ok && a.ctas >= 0 && a.ctas <= def_ctas && (a.ctas == 0 || a.ctas >= kMidMinCtas) && a.T >= 1 && a.T <= kMidChainMaxT && types_ok(a) && q8_out_ok &&
           a.xq != nullptr && a.bo != nullptr && a.rec.yq != nullptr && a.rec.qkv != nullptr && a.rec.z != nullptr &&
           ((uintptr_t) a.wq & 15) == 0 && ((uintptr_t) a.wz & 15) == 0 && ((uintptr_t) a.wo & 15) == 0 &&
           state_ok && ((uintptr_t) a.xq & 3) == 0 && a.rec.nk == 0;
}

template <class MS>
static void mid_chain_launch(const MidChainArgs& a, MidDev& d, void* stream) {
    MP p{};
    p.geo = make_geo_s<MS>(a.type_q, a.type_z, a.type_o, o_rc(a.T));
    p.T = a.T;
    p.xq = static_cast<const uint8_t*>(a.xq);
    p.wq = static_cast<const uint8_t*>(a.wq);
    p.wz = static_cast<const uint8_t*>(a.wz);
    p.wo = static_cast<const uint8_t*>(a.wo);
    p.rec = a.rec;
    p.segs = a.segs;
    p.state_off = a.state_off;
    p.qkv = const_cast<float*>(a.rec.qkv);
    p.z = const_cast<float*>(a.rec.z);
    p.bo = a.bo;
    p.abv = d.abv;
    p.cnt = d.cnt;
    p.pair_only = a.pair_only ? 1 : 0;
    p.stamps = a.stamps;
    p.lay = a.ord;
    if (d.major >= 9 && a.segs == nullptr) {
        CUtensorMap stm_map;
        if (!tmap_2d(&stm_map, a.rec.state, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, (uint64_t) MS::R_HV * S, S, (uint64_t) MS::R_HV * S * 4, S, S)) {
            basalt::log::error("basalt", "mid_chain: the state's tensor map failed");
            std::exit(1);
        }
        std::memcpy(&p.stm, &stm_map, sizeof stm_map);
    }
    // consecutive launches of a graph alternate between two counter sets; the first zeroes both, the others clear the
    // set the next one uses once their predecessor has completed (see the kernel)
    p.par = (unsigned) (a.ord & 1);
    if (a.ord == 0) cudaMemsetAsync(d.cnt, 0, (2 * NCTR + 1) * 4, (cudaStream_t) stream);
    const int ctas = a.ctas > 0 ? a.ctas : mid_default_ctas<MS>(d);
    launch_pdl(mid_pick<MS>(a.T, a.type_q, a.type_z, a.type_o, a.stamps != nullptr), dim3((unsigned) ctas), dim3(CT), (size_t) SMEM_MAX, (cudaStream_t) stream, p);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "mid_chain: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void mid_chain(const MidChainArgs& a, void* stream) {
    MidDev& d = mid_dev();
    if (!mid_chain_supported(a)) {
        basalt::log::error("basalt", "mid_chain: unsupported arguments or device");
        std::exit(1);
    }
    if (a.rec.n_embd == MidA3b::P_NIN) mid_chain_launch<MidA3b>(a, d, stream);
    else mid_chain_launch<MidFlash>(a, d, stream);
}

}  // namespace basalt::kernels
