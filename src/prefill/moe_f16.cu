// src/prefill/moe_f16.cu - the prompt path's NVFP4 experts on the fp16 tensor cores (include/basalt/prefill/moe_f16.hpp).
//
// A block (256 threads, eight warps) takes kRows rows of one expert and one tile of kN output columns, over K in stages of
// 64 values (one NVFP4 block a weight row): the A rows (fp16, 128 bytes a stage, chunks swizzled) and the B rows' blocks
// (36 bytes) stream through shared memory with cp.async, two stages deep. The warps split 2 x 4: warp w takes m16 tiles
// 4 (w / 4) .. + 3 of the block's rows and B rows 32 (w % 4) .. + 31 (four n8 tiles; the gate/up product's are 16
// features' gate rows, then their up rows).
// In an NVFP4 block, sub-block s's byte j holds values j (low nibble) and j + 8 (high), so thread (g, c) of a k16 step s
// takes bytes 2c and 2c + 1 of sub-block s: values 2c, 2c + 1 are its b0, 2c + 8, 2c + 9 its b1, the k positions of
// mma.m16n8k16 as they are. A code becomes fp16 by its bits (sign to bit 15, exponent and mantissa to bits 9..11: the value
// times 2^-14), times 2^7, times its scale times 2^7: every step exact, the weight unrounded in fp16.
#include "basalt/prefill/moe_f16.hpp"

#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::prefill::f16 {
namespace {

constexpr int kN = 128, kK = 64, kThreads = 256;
constexpr int kST = 2;                           // two stages of cp.async
static_assert(kRows == 128 && kN == 128 && kThreads == 256, "the load and fragment maps below");

// The weight formats by ggml type, a K stage (64 values) of a B row: NVFP4 (40) one block, 4 UE4M3 scales then 32 code
// bytes, padded to 40 in shared memory (its words on distinct banks); Q8_0 (8) two blocks of an fp16 scale and 32 int8
// codes, 68 bytes unpadded (17 words, odd, so 8 rows land on 8 banks; two stages of 25 KB keep two blocks an SM).
template <int T> struct Fmt;
template <> struct Fmt<40> { static constexpr int kStageBytes = 36, kBRow = 40, kWords = 9; };
template <> struct Fmt<8> { static constexpr int kStageBytes = 68, kBRow = 68, kWords = 17; };
template <int T, int M_TILE> __host__ __device__ constexpr int stage_bytes() { return M_TILE * kK * 2 + kN * Fmt<T>::kBRow; }
template <int T, int M_TILE> __host__ __device__ constexpr int smem_bytes() { return kST * stage_bytes<T, M_TILE>(); }

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill f16 %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Args {
    const uint8_t* base;
    size_t stride;
    const unsigned long long* table;
    size_t w_off, tail_off;
    int64_t row_bytes;   // a weight row's bytes
    int K, half;         // K values; the gate/up product's features (its up rows start there)
    int n;
    int dense_rows;      // > 0: one matrix at base, its rows [0, dense_rows) in blocks of kM (bounds and blk_off unused)
    int n_out;           // the down product's output columns (B rows past them are loaded clamped and not stored)
    const int32_t* bounds;
    const int32_t* blk_off;
    int block_rows;      // 128 or 64
    const __half* a;
    const int8_t* a_i8;
    const float* a_scales_i8;
    const int32_t* ids;
    int64_t lda;
    float cg, cu;
    __half* h;
    int8_t* h_i8;
    float* h_scales_i8;
    int64_t ld_h;
    float* dst;
    __half* dst16;   // the down product's rows in fp16 instead (null: dst)
    const int32_t* dst_ids;
    int64_t ld_dst;
};

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(s)), "l"(g));
}
__device__ __forceinline__ void cp4(void* s, const void* g) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(s)), "l"(g));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2(uint32_t (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_s8(int32_t (&d)[4], const uint32_t (&a)[2], uint32_t b0) {
    int32_t z = 0;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0), "r"(z));
}
__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ __half2 u2h(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ float scale1_half_f32(uint8_t x) {
    const uint8_t b = x & 0x7Fu;
    if (b == 0x7Fu) return 0.0f;
    const __half_raw r = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) b, __NV_E4M3);
    return 0.5f * __half2float(*reinterpret_cast<const __half*>(&r));
}
// Unpack 4 E2M1 nibbles packed in low or high nibble of 4 bytes into exact 2 * E2M1 signed int8 bytes (with -0.0 -> 0).
__device__ __forceinline__ uint32_t nvfp4_4_to_i8x4(uint32_t u, int hi_nib) {
    const uint32_t v = (u >> (hi_nib ? 4 : 0)) & 0x0F0F0F0Fu;
    const uint32_t m = v & 0x07070707u;
    const uint32_t m4 = (v >> 2) & 0x01010101u;
    const uint32_t d57 = m4 & v;
    const uint32_t d67 = m4 & (v >> 1);
    const uint32_t d7 = d57 & d67;
    const uint32_t mag = m + d57 + ((d67 + d7) << 1);
    const uint32_t sgn = ((v & (m + 0x07070707u)) >> 3) & 0x01010101u;
    const uint32_t mask = sgn * 0xFFu;
    return (mag ^ mask) + sgn;
}
// two UE4M3 scales (the low 16 bits) as fp16 times 2^7: bit 7 ignored, 0x7F as 0 (as the decode kernels read them)
__device__ __forceinline__ __half2 scale2(uint32_t x) {
    const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (x & 0x7F7Fu), __NV_E4M3);
    const __half2 s = __hmax2(u2h((uint32_t) r.x | ((uint32_t) r.y << 16)), __float2half2_rn(0.0f));   // NaN (0x7F) -> 0
    return __hmul2(s, __float2half2_rn(128.0f));
}

// A block's loads, a thread's share: A rows tid / 8 + 32 i (chunk tid % 8) where they lie in the block's m16 tiles, and
// B row tid / 2 (words 0..4 or 5..8 of its block)
template <int M_TILE>
struct Loads {
    static constexpr int kAIters = M_TILE / 32;
    const __half* arow[kAIters];
    bool aon[kAIters];
    const uint8_t* bsrc;
    int br, bw0, bwn;
};
template <int T, int M_TILE>
__device__ __forceinline__ void load_stage(uint8_t* st, const Loads<M_TILE>& l, int kt, int tid) {
    constexpr int kAStage = M_TILE * kK * 2;
#pragma unroll
    for (int i = 0; i < Loads<M_TILE>::kAIters; ++i) {
        const int r = tid / 8 + 32 * i, c = (tid & 7) ^ (r & 7);
        if (l.aon[i]) cp16(st + r * 128 + c * 16, l.arow[i] + kt * kK);
    }
    const uint8_t* s = l.bsrc + (size_t) kt * Fmt<T>::kStageBytes;
    uint8_t* d = st + kAStage + l.br * Fmt<T>::kBRow;
    for (int j = 0; j < l.bwn; ++j) cp4(d + 4 * (l.bw0 + j), s + 4 * (l.bw0 + j));
}

// One stage's products of a warp with C m16 tiles holding the expert's rows (0..kAccM).
template <int C, int T, int M_TILE>
__device__ __forceinline__ void stage_mma(float (&acc)[M_TILE / 32][4][4], const uint8_t* st, int warp, int lane, __half2 p7) {
    constexpr int kAStage = M_TILE * kK * 2;
    constexpr int kBRow = Fmt<T>::kBRow;
    constexpr int kMPerWm = M_TILE / 2;
    constexpr int kAccM = M_TILE / 32;
    const int wm = warp >> 2, wn = warp & 3, gq = lane >> 2, cq = lane & 3;
    const uint8_t* bq = st + kAStage + (32 * wn + gq) * kBRow;   // n8 tile t's row at bq + 8 t kBRow
    uint32_t w4[4];   // NVFP4: the row's four UE4M3 scales; Q8_0: its two blocks' fp16 scales
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        if constexpr (T == 40) {
            w4[t] = *reinterpret_cast<const uint32_t*>(bq + 8 * t * kBRow);
        } else {
            w4[t] = (uint32_t) *reinterpret_cast<const uint16_t*>(bq + 8 * t * kBRow) |
                    ((uint32_t) *reinterpret_cast<const uint16_t*>(bq + 8 * t * kBRow + 34) << 16);
        }
    }
    const uint8_t* ab = st + (kMPerWm * wm + (lane & 15)) * 128;
    const int sw = lane & 7, hl = lane >> 4;
    const auto bfrag1 = [&](int ks, int t, uint32_t (&bf)[2]) {   // n8 tile t's B fragment of step ks
        if constexpr (T == 40) {
            const __half2 s2 = scale2(w4[t] >> (16 * (ks >> 1)));
            const __half2 sv = (ks & 1) ? __high2half2(s2) : __low2half2(s2);
            const uint32_t u = *reinterpret_cast<const uint16_t*>(bq + 8 * t * kBRow + 4 + 8 * ks + 2 * cq);
            const uint32_t y = __byte_perm(u, 0u, 0x1404u);   // [0, byte 2c, 0, byte 2c + 1]
            const uint32_t r1 = (y & 0x80008000u) | ((y >> 3) & 0x0E000E00u);         // values 2c + 8, 2c + 9
            const uint32_t r0 = ((y << 4) & 0x80008000u) | ((y << 1) & 0x0E000E00u);  // values 2c, 2c + 1
            bf[0] = h2u(__hmul2(__hmul2(u2h(r0), p7), sv));
            bf[1] = h2u(__hmul2(__hmul2(u2h(r1), p7), sv));
        } else {
            // block ks / 2 of the stage, its values 16 (ks % 2) + 2c, + 1 and + 8, + 9: each pair of int8 codes as fp16
            // 1152 + q by its bits ([q ^ 0x80, 0x64] a half), minus 1152 exactly, then times the block's scale (one
            // rounding: the weight as Marlin's W8A16 kernels have it)
            const int b = ks >> 1;
            const __half2 d2 = b ? __high2half2(u2h(w4[t])) : __low2half2(u2h(w4[t]));
            const uint8_t* q = bq + 8 * t * kBRow + 34 * b + 2 + 16 * (ks & 1) + 2 * cq;
            const __half2 k1152 = __float2half2_rn(1152.0f);
            const uint32_t x0 = __byte_perm((uint32_t) *reinterpret_cast<const uint16_t*>(q), 0x64u, 0x4140u) ^ 0x00800080u;
            const uint32_t x1 = __byte_perm((uint32_t) *reinterpret_cast<const uint16_t*>(q + 8), 0x64u, 0x4140u) ^ 0x00800080u;
            bf[0] = h2u(__hmul2(__hsub2(u2h(x0), k1152), d2));
            bf[1] = h2u(__hmul2(__hsub2(u2h(x1), k1152), d2));
        }
    };
    uint32_t af[2][kAccM][4], bf[2][4][2];
#pragma unroll
    for (int g = 0; g < C; ++g) ldsm_x4(af[0][g], ab + g * 2048 + ((hl ^ sw) << 4));
#pragma unroll
    for (int t = 0; t < 4; ++t) bfrag1(0, t, bf[0][t]);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int cur = ks & 1, nxt = cur ^ 1;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g < C) {
#pragma unroll
                for (int t = 0; t < 4; ++t) mma16816(acc[g][t], af[cur][g], bf[cur][t][0], bf[cur][t][1]);
            }
            if (ks < 3) {
                if (g < C) ldsm_x4(af[nxt][g], ab + g * 2048 + (((2 * (ks + 1) + hl) ^ sw) << 4));
                bfrag1(ks + 1, g, bf[nxt][g]);
            }
        }
    }
}

// two blocks an SM (at most 128 registers, two stages): sixteen warps hide each other's waits better than eight
template <bool SWIGLU, int T, int M_TILE>
__global__ void __launch_bounds__(kThreads, 2) moe_f16_kernel(Args a) {
    extern __shared__ __align__(128) uint8_t smem[];
    constexpr int kStage = stage_bytes<T, M_TILE>();
    constexpr int kMPerWm = M_TILE / 2;
    constexpr int kAccM = M_TILE / 32;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, cq = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;
    const int nt = (int) blockIdx.x, mb = (int) blockIdx.y;
    int e = 0, row0, rows;
    if (a.dense_rows > 0) {
        row0 = mb * M_TILE;
        rows = min(M_TILE, a.dense_rows - row0);
        if (rows <= 0) return;
    } else {
        if (mb >= a.blk_off[a.n]) return;
        int lo = 0, hi = a.n;   // the expert: the last e with blk_off[e] <= mb
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.blk_off[mid] <= mb) lo = mid;
            else hi = mid;
        }
        e = lo;
        row0 = a.bounds[e] + (mb - a.blk_off[e]) * M_TILE;
        rows = min(M_TILE, a.bounds[e + 1] - row0);
    }
    const int mtiles = (rows + 15) >> 4;
    const int cw = min(max(mtiles - kAccM * wm, 0), kAccM);   // this warp's m16 tiles with rows
    const uint8_t* blob = a.table != nullptr && a.table[e] ? (const uint8_t*) a.table[e] : a.base + (size_t) e * a.stride;
    Loads<M_TILE> l;
#pragma unroll
    for (int i = 0; i < Loads<M_TILE>::kAIters; ++i) {
        const int rr = tid / 8 + 32 * i;
        const int r = row0 + min(rr, rows - 1);
        l.arow[i] = a.a + (size_t) (a.ids != nullptr ? a.ids[r] : r) * a.lda + 8 * (tid & 7);
        l.aon[i] = rr < 16 * mtiles;
    }
    l.br = tid >> 1;
    int wrow;
    if constexpr (SWIGLU) {
        const int q = l.br & 31, t = q >> 3;
        const int f = nt * 64 + 16 * (l.br >> 5) + 8 * (t & 1) + (q & 7);
        wrow = t >= 2 ? a.half + f : f;
    } else {
        wrow = min(nt * kN + l.br, a.n_out - 1);   // a column tile past the output: a real row, not stored
    }
    l.bsrc = blob + a.w_off + (size_t) wrow * a.row_bytes;
    constexpr int kW0 = (Fmt<T>::kWords + 1) / 2;   // the row's words: the even thread the first kW0, the odd the rest
    l.bw0 = (tid & 1) ? kW0 : 0;
    l.bwn = (tid & 1) ? Fmt<T>::kWords - kW0 : kW0;
    float acc[kAccM][4][4];
#pragma unroll
    for (int g = 0; g < kAccM; ++g)
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[g][t][0] = acc[g][t][1] = acc[g][t][2] = acc[g][t][3] = 0.0f;
    const int nk = a.K / kK;
    const __half2 p7 = __float2half2_rn(128.0f);
#pragma unroll
    for (int s = 0; s < kST - 1; ++s) {
        if (s < nk) load_stage<T, M_TILE>(smem + s * kStage, l, s, tid);
        cp_commit();
    }
    for (int kt = 0; kt < nk; ++kt) {
        cp_wait<kST - 2>();
        __syncthreads();
        if (kt + kST - 1 < nk) load_stage<T, M_TILE>(smem + ((kt + kST - 1) % kST) * kStage, l, kt + kST - 1, tid);
        cp_commit();
        const uint8_t* st = smem + (kt % kST) * kStage;
        if constexpr (kAccM == 4) {
            switch (cw) {
                case 4: stage_mma<4, T, M_TILE>(acc, st, warp, lane, p7); break;
                case 3: stage_mma<3, T, M_TILE>(acc, st, warp, lane, p7); break;
                case 2: stage_mma<2, T, M_TILE>(acc, st, warp, lane, p7); break;
                case 1: stage_mma<1, T, M_TILE>(acc, st, warp, lane, p7); break;
                default: break;
            }
        } else {
            switch (cw) {
                case 2: stage_mma<2, T, M_TILE>(acc, st, warp, lane, p7); break;
                case 1: stage_mma<1, T, M_TILE>(acc, st, warp, lane, p7); break;
                default: break;
            }
        }
    }
    cp_wait<0>();
    if constexpr (SWIGLU) {
        // NVFP4: the blob's tail {s_gate, s_up, s_down, -}; Q8_0 has none
        float4 t4 = make_float4(1.0f, 1.0f, 1.0f, 0.0f);
        if constexpr (T == 40) t4 = *reinterpret_cast<const float4*>(blob + a.tail_off);
#pragma unroll
        for (int g = 0; g < kAccM; ++g)
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int r = kMPerWm * wm + 16 * g + gq + 8 * hr;
                if (r >= rows) continue;
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    float v[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float gg = acc[g][t][2 * hr + j] * t4.x, uu = acc[g][t + 2][2 * hr + j] * t4.y;
                        if (a.cg > 0.0f)
                            v[j] = __fmul_rn(__fmul_rn(a.cg * tanhf(gg / a.cg), 1.0f / (1.0f + expf(-gg))), a.cu * tanhf(uu / a.cu)) * t4.z;
                        else
                            v[j] = gg / (1.0f + __expf(-gg)) * uu * t4.z;
                    }
                    const int f = nt * 64 + 16 * wn + 8 * t + 2 * cq;
                    *reinterpret_cast<__half2*>(a.h + (size_t) (row0 + r) * a.ld_h + f) = __floats2half2_rn(v[0], v[1]);
                }
            }
    } else {
#pragma unroll
        for (int g = 0; g < kAccM; ++g)
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int r = kMPerWm * wm + 16 * g + gq + 8 * hr;
                if (r >= rows) continue;
                const int dr = a.dst_ids != nullptr ? a.dst_ids[row0 + r] : row0 + r;
                const int c0 = nt * kN + 32 * wn + 2 * cq;   // n_out is even: a pair is stored whole or not at all
                const size_t o = (size_t) dr * a.ld_dst + c0;
                if (a.dst16 != nullptr) {
#pragma unroll
                    for (int t = 0; t < 4; ++t)
                        if (c0 + 8 * t < a.n_out)
                            *reinterpret_cast<__half2*>(a.dst16 + o + 8 * t) = __floats2half2_rn(acc[g][t][2 * hr], acc[g][t][2 * hr + 1]);
                } else {
#pragma unroll
                    for (int t = 0; t < 4; ++t)
                        if (c0 + 8 * t < a.n_out)
                            *reinterpret_cast<float2*>(a.dst + o + 8 * t) = make_float2(acc[g][t][2 * hr], acc[g][t][2 * hr + 1]);
                }
            }
    }
}

template <int M_TILE> __host__ __device__ constexpr int stage_bytes_i8() { return M_TILE * kK + M_TILE * 16 + kN * 40; }
template <int M_TILE> __host__ __device__ constexpr int smem_bytes_i8() { return kST * stage_bytes_i8<M_TILE>(); }

template <int M_TILE>
struct LoadsI8 {
    static constexpr int kAIters = M_TILE / 64;
    const int8_t* arow[kAIters];
    bool aon[kAIters];
    const float* asc_row;
    bool aon_sc;
    const uint8_t* bsrc;
    int br, bw0, bwn;
};

template <int M_TILE>
__device__ __forceinline__ void load_stage_i8(uint8_t* st, const LoadsI8<M_TILE>& l, int kt, int tid) {
#pragma unroll
    for (int i = 0; i < LoadsI8<M_TILE>::kAIters; ++i) {
        const int r = (tid >> 2) + 64 * i, c = (tid & 3) ^ ((r >> 1) & 3);
        if (l.aon[i]) cp16(st + r * 64 + c * 16, l.arow[i] + kt * kK);
    }
    if (l.aon_sc) cp16(st + M_TILE * kK + tid * 16, l.asc_row + kt * 4);
    const uint8_t* s = l.bsrc + (size_t) kt * 36;
    uint8_t* d = st + M_TILE * kK + M_TILE * 16 + l.br * 40;
    for (int j = 0; j < l.bwn; ++j) cp4(d + 4 * (l.bw0 + j), s + 4 * (l.bw0 + j));
}

template <int C, int M_TILE>
__device__ __forceinline__ void stage_mma_i8(float (&acc)[M_TILE / 32][4][4], const uint8_t* st, int warp, int lane) {
    constexpr int kAScaleOff = M_TILE * kK;
    constexpr int kBOff = kAScaleOff + M_TILE * 16;
    constexpr int kMPerWm = M_TILE / 2;
    const int wm = warp >> 2, wn = warp & 3, gq = lane >> 2, cq = lane & 3;
    const uint8_t* bq = st + kBOff + (32 * wn + gq) * 40;
    const uint8_t* bs0 = st + kBOff + (32 * wn + 2 * cq) * 40;
    const uint8_t* bs1 = st + kBOff + (32 * wn + 2 * cq + 1) * 40;
    const float* asc = reinterpret_cast<const float*>(st + kAScaleOff);
    const uint8_t* ab = st + (kMPerWm * wm + (lane & 15)) * 64;
    const int rsh = (lane >> 1) & 3;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        uint32_t bf[4];
        float sb0[4], sb1[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t u = *reinterpret_cast<const uint32_t*>(bq + 8 * t * 40 + 4 + 8 * ks + 4 * (cq & 1));
            bf[t] = nvfp4_4_to_i8x4(u, cq >> 1);
            sb0[t] = scale1_half_f32(bs0[8 * t * 40 + ks]);
            sb1[t] = scale1_half_f32(bs1[8 * t * 40 + ks]);
        }
#pragma unroll
        for (int g = 0; g < C; ++g) {
            uint32_t af[2];
            ldsm_x2(af, ab + g * 1024 + (ks ^ rsh) * 16);
            const int ra = kMPerWm * wm + 16 * g + gq;
            const float sa0 = asc[ra * 4 + ks], sa1 = asc[(ra + 8) * 4 + ks];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                int32_t d[4];
                mma16816_s8(d, af, bf[t]);
                acc[g][t][0] += (sa0 * sb0[t]) * (float) d[0];
                acc[g][t][1] += (sa0 * sb1[t]) * (float) d[1];
                acc[g][t][2] += (sa1 * sb0[t]) * (float) d[2];
                acc[g][t][3] += (sa1 * sb1[t]) * (float) d[3];
            }
        }
    }
}

template <bool SWIGLU, int M_TILE>
__global__ void __launch_bounds__(kThreads, M_TILE == 64 ? 2 : 1) moe_int8_kernel(Args a) {
    extern __shared__ __align__(128) uint8_t smem[];
    constexpr int kStage = stage_bytes_i8<M_TILE>();
    constexpr int kMPerWm = M_TILE / 2;
    constexpr int kAccM = M_TILE / 32;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, cq = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;
    const int nt = (int) blockIdx.x, mb = (int) blockIdx.y;
    int e = 0, row0, rows;
    if (a.dense_rows > 0) {
        row0 = mb * M_TILE;
        rows = min(M_TILE, a.dense_rows - row0);
        if (rows <= 0) return;
    } else {
        if (mb >= a.blk_off[a.n]) return;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.blk_off[mid] <= mb) lo = mid;
            else hi = mid;
        }
        e = lo;
        row0 = a.bounds[e] + (mb - a.blk_off[e]) * M_TILE;
        rows = min(M_TILE, a.bounds[e + 1] - row0);
    }
    const int mtiles = (rows + 15) >> 4;
    const int cw = min(max(mtiles - kAccM * wm, 0), kAccM);
    const uint8_t* blob = a.table != nullptr && a.table[e] ? (const uint8_t*) a.table[e] : a.base + (size_t) e * a.stride;
    LoadsI8<M_TILE> l;
#pragma unroll
    for (int i = 0; i < LoadsI8<M_TILE>::kAIters; ++i) {
        const int rr = (tid >> 2) + 64 * i;
        const int r = row0 + min(rr, rows - 1);
        l.arow[i] = a.a_i8 + (size_t) (a.ids != nullptr ? a.ids[r] : r) * a.lda + 16 * (tid & 3);
        l.aon[i] = rr < 16 * mtiles;
    }
    const int r_sc = row0 + min(tid, rows - 1);
    l.asc_row = a.a_scales_i8 + (size_t) (a.ids != nullptr ? a.ids[r_sc] : r_sc) * (a.lda / 16);
    l.aon_sc = tid < M_TILE && tid < 16 * mtiles;
    l.br = tid >> 1;
    int wrow;
    if constexpr (SWIGLU) {
        const int q = l.br & 31, t = q >> 3;
        const int f = nt * 64 + 16 * (l.br >> 5) + 8 * (t & 1) + (q & 7);
        wrow = t >= 2 ? a.half + f : f;
    } else {
        wrow = min(nt * kN + l.br, a.n_out - 1);
    }
    l.bsrc = blob + a.w_off + (size_t) wrow * a.row_bytes;
    constexpr int kW0 = (Fmt<40>::kWords + 1) / 2;
    l.bw0 = (tid & 1) ? kW0 : 0;
    l.bwn = (tid & 1) ? Fmt<40>::kWords - kW0 : kW0;
    float acc[kAccM][4][4];
#pragma unroll
    for (int g = 0; g < kAccM; ++g)
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[g][t][0] = acc[g][t][1] = acc[g][t][2] = acc[g][t][3] = 0.0f;
    const int nk = a.K / kK;
#pragma unroll
    for (int s = 0; s < kST - 1; ++s) {
        if (s < nk) load_stage_i8<M_TILE>(smem + s * kStage, l, s, tid);
        cp_commit();
    }
    for (int kt = 0; kt < nk; ++kt) {
        cp_wait<kST - 2>();
        __syncthreads();
        if (kt + kST - 1 < nk) load_stage_i8<M_TILE>(smem + ((kt + kST - 1) % kST) * kStage, l, kt + kST - 1, tid);
        cp_commit();
        const uint8_t* st = smem + (kt % kST) * kStage;
        if constexpr (kAccM == 4) {
            switch (cw) {
                case 4: stage_mma_i8<4, M_TILE>(acc, st, warp, lane); break;
                case 3: stage_mma_i8<3, M_TILE>(acc, st, warp, lane); break;
                case 2: stage_mma_i8<2, M_TILE>(acc, st, warp, lane); break;
                case 1: stage_mma_i8<1, M_TILE>(acc, st, warp, lane); break;
                default: break;
            }
        } else {
            switch (cw) {
                case 2: stage_mma_i8<2, M_TILE>(acc, st, warp, lane); break;
                case 1: stage_mma_i8<1, M_TILE>(acc, st, warp, lane); break;
                default: break;
            }
        }
    }
    cp_wait<0>();
    if constexpr (SWIGLU) {
        const float4 t4 = *reinterpret_cast<const float4*>(blob + a.tail_off);
#pragma unroll
        for (int g = 0; g < kAccM; ++g)
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int r = kMPerWm * wm + 16 * g + gq + 8 * hr;
                float vals[4];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float gg = acc[g][t][2 * hr + j] * t4.x, uu = acc[g][t + 2][2 * hr + j] * t4.y;
                        if (a.cg > 0.0f)
                            vals[2 * t + j] =
                                __fmul_rn(__fmul_rn(a.cg * tanhf(gg / a.cg), 1.0f / (1.0f + expf(-gg))), a.cu * tanhf(uu / a.cu)) * t4.z;
                        else
                            vals[2 * t + j] = gg / (1.0f + __expf(-gg)) * uu * t4.z;
                    }
                }
                float am = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                const float d = am > 0.0f ? am / 127.0f : 0.0f;
                const float inv = d > 0.0f ? 1.0f / d : 0.0f;
                if (r < rows) {
                    const int f_base = nt * 64 + 16 * wn;
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const int c0 = min(max(__float2int_rn(vals[2 * t] * inv), -127), 127);
                        const int c1 = min(max(__float2int_rn(vals[2 * t + 1] * inv), -127), 127);
                        const uint16_t pair = (uint16_t) ((uint8_t) (int8_t) c0) | ((uint16_t) ((uint8_t) (int8_t) c1) << 8);
                        *reinterpret_cast<uint16_t*>(a.h_i8 + (size_t) (row0 + r) * a.ld_h + f_base + 8 * t + 2 * cq) = pair;
                    }
                    if (cq == 0) a.h_scales_i8[(size_t) (row0 + r) * (a.ld_h / 16) + f_base / 16] = d;
                }
            }
    } else {
#pragma unroll
        for (int g = 0; g < kAccM; ++g)
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int r = kMPerWm * wm + 16 * g + gq + 8 * hr;
                if (r >= rows) continue;
                const int dr = a.dst_ids != nullptr ? a.dst_ids[row0 + r] : row0 + r;
                const int c0 = nt * kN + 32 * wn + 2 * cq;
                const size_t o = (size_t) dr * a.ld_dst + c0;
                if (a.dst16 != nullptr) {
#pragma unroll
                    for (int t = 0; t < 4; ++t)
                        if (c0 + 8 * t < a.n_out)
                            *reinterpret_cast<__half2*>(a.dst16 + o + 8 * t) = __floats2half2_rn(acc[g][t][2 * hr], acc[g][t][2 * hr + 1]);
                } else {
#pragma unroll
                    for (int t = 0; t < 4; ++t)
                        if (c0 + 8 * t < a.n_out)
                            *reinterpret_cast<float2*>(a.dst + o + 8 * t) = make_float2(acc[g][t][2 * hr], acc[g][t][2 * hr + 1]);
                }
            }
    }
}

// blk_off[0..n]: the exclusive prefix sum of each expert's blocks of M_TILE rows (one block of 1024 threads)
__global__ void plan_kernel(const int32_t* __restrict__ bounds, int n, int block_rows, int32_t* __restrict__ blk_off) {
    __shared__ int32_t s[1024];
    const int i = (int) threadIdx.x;
    const int v = i < n ? (bounds[i + 1] - bounds[i] + block_rows - 1) / block_rows : 0;
    s[i] = v;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        const int add = i >= o ? s[i - o] : 0;
        __syncthreads();
        s[i] += add;
        __syncthreads();
    }
    if (i < n) blk_off[i + 1] = s[i];
    if (i == 0) blk_off[0] = 0;
}

__global__ void tokens_kernel(const float* __restrict__ x, int64_t cols, int64_t ld, __half* __restrict__ xh) {
    const int64_t r = blockIdx.x;
    const float2* src = reinterpret_cast<const float2*>(x + r * ld);
    __half2* d = reinterpret_cast<__half2*>(xh + r * cols);
    for (int64_t i = threadIdx.x; i < cols / 2; i += blockDim.x) d[i] = __float22half2_rn(src[i]);
}

__global__ void tokens_int8_kernel(const float* __restrict__ x, int64_t cols, int64_t ld,
                                   int8_t* __restrict__ xq, float* __restrict__ xs) {
    const int64_t r = blockIdx.x;
    const float* src = x + r * ld;
    int8_t* dst = xq + r * cols;
    float* sd = xs + r * (cols / 16);
    const int tid = (int) threadIdx.x, lane16 = tid & 15;
    const int64_t nblk = cols / 16;
    for (int64_t b0 = 0; b0 < nblk; b0 += (blockDim.x >> 4)) {
        const int64_t blk = b0 + (tid >> 4);
        const bool active = blk < nblk;
        const float v = active ? src[blk * 16 + lane16] : 0.0f;
        float am = fabsf(v);
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off, 16));
        if (active) {
            const float d = am > 0.0f ? am / 127.0f : 0.0f;
            const float inv = d > 0.0f ? 1.0f / d : 0.0f;
            dst[blk * 16 + lane16] = (int8_t) min(max(__float2int_rn(v * inv), -127), 127);
            if (lane16 == 0) sd[blk] = d;
        }
    }
}

}  // namespace

void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream, int block_rows) {
    if (n <= 0 || n > 1024 || (block_rows != 128 && block_rows != 64)) {
        basalt::log::error("basalt", "prefill f16: %d experts (1 .. 1024), block_rows %d", n, block_rows);
        std::exit(1);
    }
    plan_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(bounds, n, block_rows, blk_off);
    ck(cudaGetLastError(), "plan_blocks");
}

void tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, uint16_t* xh, void* stream) {
    if (rows <= 0) return;
    if (cols % 2 != 0 || ld % 2 != 0) {
        basalt::log::error("basalt", "prefill f16: token rows of %lld values, %lld apart (even)", (long long) cols, (long long) ld);
        std::exit(1);
    }
    tokens_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, cols, ld, reinterpret_cast<__half*>(xh));
    ck(cudaGetLastError(), "tokens");
}

void tokens_int8(const float* x, int64_t rows, int64_t cols, int64_t ld, int8_t* xq, float* xs, void* stream) {
    if (rows <= 0) return;
    if (cols % 16 != 0) {
        basalt::log::error("basalt", "prefill int8: token rows of %lld values (multiple of 16)", (long long) cols);
        std::exit(1);
    }
    tokens_int8_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, cols, ld, xq, xs);
    ck(cudaGetLastError(), "tokens_int8");
}

void run(const Product& p, void* stream) {
    if (p.dense_rows > 0 ? p.n != 1 : p.n <= 0 || p.blocks <= 0) return;
    const int64_t n_cols = p.swiglu ? p.w_rows / 2 : p.w_rows;
    if ((p.type != 40 && p.type != 8) || (p.block_rows != 128 && p.block_rows != 64) || p.w_cols % kK != 0 ||
        n_cols % (p.swiglu ? 64 : 2) != 0 || p.lda % 8 != 0 ||
        (p.swiglu ? p.h == nullptr || p.dense_rows > 0 : p.dst == nullptr && p.dst_f16 == nullptr)) {
        basalt::log::error("basalt", "prefill f16: a %lld x %lld product of type %d it has no tiles for", (long long) p.w_rows,
                           (long long) p.w_cols, p.type);
        std::exit(1);
    }
    Args a{};
    a.base = p.base;
    a.stride = p.stride;
    a.table = p.table;
    a.w_off = p.w_off;
    a.tail_off = p.tail_off;
    a.row_bytes = p.type == 40 ? p.w_cols / 64 * 36 : p.w_cols / 32 * 34;
    a.block_rows = p.block_rows;
    a.dense_rows = p.dense_rows;
    a.n_out = (int) n_cols;
    a.K = (int) p.w_cols;
    a.half = (int) (p.w_rows / 2);
    a.n = p.n;
    a.bounds = p.bounds;
    a.blk_off = p.blk_off;
    a.a = reinterpret_cast<const __half*>(p.a);
    a.ids = p.ids;
    a.lda = p.lda;
    a.cg = p.gate_softcap;
    a.cu = p.up_softcap;
    a.h = reinterpret_cast<__half*>(p.h);
    a.ld_h = p.ld_h;
    a.dst = p.dst;
    a.dst16 = reinterpret_cast<__half*>(p.dst_f16);
    a.dst_ids = p.dst_ids;
    a.ld_dst = p.ld_dst;
    const int64_t row_blocks = p.dense_rows > 0 ? (p.dense_rows + p.block_rows - 1) / p.block_rows : p.blocks;
    const dim3 grid((unsigned) (p.swiglu ? n_cols / 64 : (n_cols + kN - 1) / kN), (unsigned) row_blocks);
    static bool attr[64] = {};   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !attr[dev]) {
        ck(cudaFuncSetAttribute(moe_f16_kernel<true, 40, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<40, 128>()), "smem");
        ck(cudaFuncSetAttribute(moe_f16_kernel<false, 40, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<40, 128>()), "smem");
        ck(cudaFuncSetAttribute(moe_f16_kernel<true, 8, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<8, 128>()), "smem");
        ck(cudaFuncSetAttribute(moe_f16_kernel<false, 8, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<8, 128>()), "smem");
        ck(cudaFuncSetAttribute(moe_f16_kernel<true, 40, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<40, 64>()), "smem");
        ck(cudaFuncSetAttribute(moe_f16_kernel<false, 40, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<40, 64>()), "smem");
        ck(cudaFuncSetAttribute(moe_f16_kernel<true, 8, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<8, 64>()), "smem");
        ck(cudaFuncSetAttribute(moe_f16_kernel<false, 8, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<8, 64>()), "smem");
        attr[dev] = true;
    }
    cudaStream_t s = (cudaStream_t) stream;
    if (p.block_rows == 64) {
        if (p.type == 40) {
            if (p.swiglu) moe_f16_kernel<true, 40, 64><<<grid, kThreads, smem_bytes<40, 64>(), s>>>(a);
            else moe_f16_kernel<false, 40, 64><<<grid, kThreads, smem_bytes<40, 64>(), s>>>(a);
        } else {
            if (p.swiglu) moe_f16_kernel<true, 8, 64><<<grid, kThreads, smem_bytes<8, 64>(), s>>>(a);
            else moe_f16_kernel<false, 8, 64><<<grid, kThreads, smem_bytes<8, 64>(), s>>>(a);
        }
    } else {
        if (p.type == 40) {
            if (p.swiglu) moe_f16_kernel<true, 40, 128><<<grid, kThreads, smem_bytes<40, 128>(), s>>>(a);
            else moe_f16_kernel<false, 40, 128><<<grid, kThreads, smem_bytes<40, 128>(), s>>>(a);
        } else {
            if (p.swiglu) moe_f16_kernel<true, 8, 128><<<grid, kThreads, smem_bytes<8, 128>(), s>>>(a);
            else moe_f16_kernel<false, 8, 128><<<grid, kThreads, smem_bytes<8, 128>(), s>>>(a);
        }
    }
    ck(cudaGetLastError(), "run");
}

void run_int8(const Product& p, void* stream) {
    if (p.dense_rows > 0 ? p.n != 1 : p.n <= 0 || p.blocks <= 0) return;
    const int64_t n_cols = p.swiglu ? p.w_rows / 2 : p.w_rows;
    if (p.type != 40 || (p.block_rows != 128 && p.block_rows != 64) || p.w_cols % kK != 0 ||
        n_cols % (p.swiglu ? 64 : 2) != 0 || p.lda % 64 != 0 || p.a_i8 == nullptr || p.a_scales_i8 == nullptr ||
        (p.swiglu ? p.h_i8 == nullptr || p.h_scales_i8 == nullptr || p.ld_h % 64 != 0 || p.dense_rows > 0
                  : p.dst == nullptr && p.dst_f16 == nullptr)) {
        basalt::log::error("basalt", "prefill int8: a %lld x %lld product of type %d it has no tiles for", (long long) p.w_rows,
                           (long long) p.w_cols, p.type);
        std::exit(1);
    }
    Args a{};
    a.base = p.base;
    a.stride = p.stride;
    a.table = p.table;
    a.w_off = p.w_off;
    a.tail_off = p.tail_off;
    a.row_bytes = p.w_cols / 64 * 36;
    a.block_rows = p.block_rows;
    a.dense_rows = p.dense_rows;
    a.n_out = (int) n_cols;
    a.K = (int) p.w_cols;
    a.half = (int) (p.w_rows / 2);
    a.n = p.n;
    a.bounds = p.bounds;
    a.blk_off = p.blk_off;
    a.a_i8 = p.a_i8;
    a.a_scales_i8 = p.a_scales_i8;
    a.ids = p.ids;
    a.lda = p.lda;
    a.cg = p.gate_softcap;
    a.cu = p.up_softcap;
    a.h_i8 = p.h_i8;
    a.h_scales_i8 = p.h_scales_i8;
    a.ld_h = p.ld_h;
    a.dst = p.dst;
    a.dst16 = reinterpret_cast<__half*>(p.dst_f16);
    a.dst_ids = p.dst_ids;
    a.ld_dst = p.ld_dst;
    const int64_t row_blocks = p.dense_rows > 0 ? (p.dense_rows + p.block_rows - 1) / p.block_rows : p.blocks;
    const dim3 grid((unsigned) (p.swiglu ? n_cols / 64 : (n_cols + kN - 1) / kN), (unsigned) row_blocks);
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !attr[dev]) {
        ck(cudaFuncSetAttribute(moe_int8_kernel<true, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes_i8<128>()), "smem_i8");
        ck(cudaFuncSetAttribute(moe_int8_kernel<false, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes_i8<128>()), "smem_i8");
        ck(cudaFuncSetAttribute(moe_int8_kernel<true, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes_i8<64>()), "smem_i8");
        ck(cudaFuncSetAttribute(moe_int8_kernel<false, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes_i8<64>()), "smem_i8");
        attr[dev] = true;
    }
    cudaStream_t s = (cudaStream_t) stream;
    if (p.block_rows == 64) {
        if (p.swiglu) moe_int8_kernel<true, 64><<<grid, kThreads, smem_bytes_i8<64>(), s>>>(a);
        else moe_int8_kernel<false, 64><<<grid, kThreads, smem_bytes_i8<64>(), s>>>(a);
    } else {
        if (p.swiglu) moe_int8_kernel<true, 128><<<grid, kThreads, smem_bytes_i8<128>(), s>>>(a);
        else moe_int8_kernel<false, 128><<<grid, kThreads, smem_bytes_i8<128>(), s>>>(a);
    }
    ck(cudaGetLastError(), "run_int8");
}

int blocks_per_sm(int type, bool swiglu) {
    int n = 0;
    if (type == 40) {
        cudaFuncSetAttribute(moe_f16_kernel<true, 40, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<40, 128>());
        cudaFuncSetAttribute(moe_f16_kernel<false, 40, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<40, 128>());
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &n, swiglu ? moe_f16_kernel<true, 40, 128> : moe_f16_kernel<false, 40, 128>, kThreads, smem_bytes<40, 128>());
    } else {
        cudaFuncSetAttribute(moe_f16_kernel<true, 8, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<8, 128>());
        cudaFuncSetAttribute(moe_f16_kernel<false, 8, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<8, 128>());
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &n, swiglu ? moe_f16_kernel<true, 8, 128> : moe_f16_kernel<false, 8, 128>, kThreads, smem_bytes<8, 128>());
    }
    return n;
}

}  // namespace basalt::prefill::f16
