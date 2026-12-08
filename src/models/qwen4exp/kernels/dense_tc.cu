// src/models/qwen4exp/kernels/dense_tc.cu - see include/basalt/models/qwen4exp/kernels/dense_tc.hpp.
//
// A tile is 16 MT rows; its 512-value chunks (two super-blocks of each row) are one ring slot each.  Warp w of a
// tile takes m-tile (w / 4) % MT (16 rows) and half super-block w % 4 of every chunk (4 blocks of 32 values, whose
// weight words it loads once: Q6_K and Q5_K share their high bits, Q4_K / Q5_K pairs share their bytes).  One mma per
// block (two for Q6_K's 16-value scales; Q8_0's codes are the A operand as stored) gives the exact integer dots of 16 rows x 8 columns, and each lane adds its
// four (row, column) terms in a fixed order: blocks in ascending order within the half super-block, chunks in order.
// The four warps of an m-tile are then added in order.  The result does not depend on MT.  KS = 2: the chunk is 1024
// values and warp group w / (4 MT) takes its half; the groups' sums are added in order after their own.
//
// Persistent: block b takes tiles b, b + G, ...; their chunks stream through one ring of S slots (16-byte cp.async
// per thread, issued S - 1 chunks ahead across tile boundaries, the first ones before the grid dependency wait:
// weights are constant).  The q8_1 columns are read through L1.
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/core/device.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/ptx_shfl.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int kMaxCols = 8;      // columns per MMA fragment group (also read by mid_chain.cu / qsa_mid.cu)
constexpr int kDtcMaxCols = 32;  // up to four 8-column groups (CG = 1, 2, 4)
constexpr int kQ81 = 36;   // bytes of a q8_1 block: half2 (d, d * sum), 32 codes

template<int TYPE> struct Fmt;
template<> struct Fmt<8> { static constexpr int SB = 272; };   // eight 34-byte Q8_0 blocks
template<> struct Fmt<12> { static constexpr int SB = 144; };
template<> struct Fmt<13> { static constexpr int SB = 176; };
template<> struct Fmt<14> { static constexpr int SB = 210; };
template<> struct Fmt<23> { static constexpr int SB = 136; };
template<> struct Fmt<21> { static constexpr int SB = 110; };
template<> struct Fmt<11> { static constexpr int SB = 110; };
template<> struct Fmt<42> { static constexpr int SB = 72; };   // four 64-value Q2_0 blocks
// the int8-row form: a row's codes alone (256 a super-block), its FP32 scale past the matrix's codes, applied to the sum
template<> struct Fmt<kNativeI8Row> { static constexpr int SB = 256; };

// a staged row of a slot: two super-blocks from the 16-byte unit holding their first byte, padded to an odd number
// of 16-byte units so the eight rows a load touches fall in different banks
__host__ __device__ constexpr int row_stride(int sb) {
    const int r = (2 * sb + 15 + 15) & ~15;
    return ((r / 16) & 1) ? r : r + 16;
}

// a row's bytes rounded up to an odd number of 16-byte units (row_bytes is a multiple of 16)
__host__ __device__ constexpr int one_row_stride(int row_bytes) {
    return ((row_bytes / 16) & 1) ? row_bytes : row_bytes + 16;
}

__device__ __align__(4) int8_t dtc_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                1,    13,   25,  38,  53,  69,  89,  113};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#if __CUDA_ARCH__ < 900
__device__ __forceinline__ void dtc_async16(uint8_t* dst, const uint8_t* src, int bytes) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(dst);
    if (bytes == 16)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa), "l"(src) : "memory");
    else {
        // Partial transactions use exact word loads; no 16-byte read crosses the matrix end.
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t value = 0;
            if (4 * q < bytes)
                asm volatile("ld.global.u32 %0, [%1];" : "=r"(value) : "l"(src + 4 * q) : "memory");
            asm volatile("st.shared.u32 [%0], %1;" ::"r"(sa + 4 * q), "r"(value) : "memory");
        }
    }
}

// Every thread commits and waits its own copies before the CTA makes the slot visible.
__device__ __forceinline__ void dtc_copy_rows_async(uint8_t* dst, const uint8_t* src, int rows,
                                                   int row_bytes, int stride, const uint8_t* end) {
    const int tid = threadIdx.x, nt = blockDim.x;
    if (stride == row_bytes) {
        const int bytes = rows * row_bytes;
        for (int o = 16 * tid; o < bytes; o += 16 * nt) {
            const size_t remaining = (size_t) (end - (src + o));
            const int valid = remaining < 16 ? (int) remaining : 16;
            dtc_async16(dst + o, src + o, min(valid, bytes - o));
        }
    } else {
        const int units = row_bytes / 16;
        for (int q = tid; q < rows * units; q += nt) {
            const int row = q / units, o = 16 * (q % units);
            const uint8_t* read = src + (size_t) row * row_bytes + o;
            const size_t remaining = (size_t) (end - read);
            dtc_async16(dst + row * stride + o, read, remaining < 16 ? (int) remaining : 16);
        }
    }
}
#endif

__device__ __forceinline__ void mma_k32(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ void mma_k16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t ld32_b2(const uint8_t* p) {   // 2-byte aligned
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) q[0] | ((uint32_t) q[1] << 16);
}
__device__ __forceinline__ int byte_of(uint32_t w, int b) { return (int) ((w >> (8 * b)) & 0xffu); }
__device__ __forceinline__ int sbyte_of(uint32_t w, int b) { return (int) (int8_t) (uint8_t) (w >> (8 * b)); }
// eight 4-bit codes to their int8 codebook values: .x the low nibbles, .y the high ones
__device__ __forceinline__ uint2 iq4_lookup(uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t sel = 0x32103210 | ((q4 & 0x88888888) >> 1);
    const uint32_t r0 = __byte_perm(__byte_perm(t0, t1, q4), __byte_perm(t2, t3, q4), sel);
    const uint32_t r1 = __byte_perm(__byte_perm(t0, t1, q4 >> 16), __byte_perm(t2, t3, q4 >> 16), sel >> 16);
    return make_uint2(__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531));
}

// IQ3_S: the grid word g with byte j negated where bit j of nib is set
__device__ __forceinline__ uint32_t iq3s_signed(uint32_t g, uint32_t nib) {
    const uint32_t b = (nib * 0x204081u) & 0x01010101u;   // bit j of nib to bit 0 of byte j
    const uint32_t m = (b << 8) - b;                      // 0xff in those bytes
    return (g ^ m) + b;
}

// The column data of a warp's four blocks: column g's codes 4t.. (b0) and 16 + 4t.. (b1), and the q8_1 scales of
// columns 2t and 2t + 1.
struct XFrag {
    uint32_t b0[4], b1[4];
    float d8[4][2];
};

// Half super-block n (blocks 4n..4n + 3) of the super-blocks at p[0] (row g) and p[1] (row g + 8): the four
// (row, column) terms added to acc.
template<int TYPE>
__device__ __forceinline__ void half_sb_terms(float (&acc)[4], const uint8_t* const (&p)[2], int n, int t,
                                              const XFrag& x, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                              const uint32_t* grid = nullptr) {
    if constexpr (TYPE == 12 || TYPE == 13) {
        uint32_t qw[2][4], hw[2][2], sw[2][3];
        float2 dm[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* qs = p[h] + (TYPE == 12 ? 16 : 48) + 64 * n;
#pragma unroll
            for (int i = 0; i < 4; ++i) qw[h][i] = ld32(qs + 16 * i + 4 * t);   // pairs 2n, 2n + 1: words 4t, 16 + 4t
            if constexpr (TYPE == 13) {
                hw[h][0] = ld32(p[h] + 16 + 4 * t);
                hw[h][1] = ld32(p[h] + 32 + 4 * t);
            }
#pragma unroll
            for (int i = 0; i < 3; ++i) sw[h][i] = ld32(p[h] + 4 + 4 * i);
            dm[h] = __half22float2(*reinterpret_cast<const half2*>(p[h]));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = 4 * n + i, pp = i >> 1, sh = 4 * (i & 1);
            uint32_t lo[2], hi[2];
            float f1[2], f2[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                lo[h] = (qw[h][2 * pp] >> sh) & 0x0f0f0f0fu;
                hi[h] = (qw[h][2 * pp + 1] >> sh) & 0x0f0f0f0fu;
                if constexpr (TYPE == 13) {
                    lo[h] |= ((hw[h][0] >> j) & 0x01010101u) << 4;
                    hi[h] |= ((hw[h][1] >> j) & 0x01010101u) << 4;
                }
                int sc, m;   // get_scale_min_k4
                if (n == 0) {
                    sc = byte_of(sw[h][0], i) & 63;
                    m = byte_of(sw[h][1], i) & 63;
                } else {
                    sc = (byte_of(sw[h][2], i) & 0xF) | ((byte_of(sw[h][0], i) >> 6) << 4);
                    m = (byte_of(sw[h][2], i) >> 4) | ((byte_of(sw[h][1], i) >> 6) << 4);
                }
                f1[h] = dm[h].x * (float) sc;
                f2[h] = dm[h].y * (float) m;
            }
            int d[4];
            mma_k32(d, lo[0], lo[1], hi[0], hi[1], x.b0[i], x.b1[i]);
            // the code sums of columns 2t and 2t + 1 (column g's from lanes 4g..4g + 3)
            int is = __dp4a(0x01010101, (int) x.b0[i], __dp4a(0x01010101, (int) x.b1[i], 0));
            is += ptx_shfl_xor_sync(0xffffffffu, is, 1);
            is += ptx_shfl_xor_sync(0xffffffffu, is, 2);
            const int isum[2] = {ptx_shfl_sync(0xffffffffu, is, 8 * t), ptx_shfl_sync(0xffffffffu, is, 8 * t + 4)};
#pragma unroll
            for (int q = 0; q < 4; ++q)
                acc[q] += x.d8[i][q & 1] * (f1[q >> 1] * (float) d[q] - f2[q >> 1] * (float) isum[q & 1]);
        }
    } else if constexpr (TYPE == 14) {
        uint32_t lw[2][4], hw[2][2], sw[2][2];
        float dd[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = p[h] + 64 * n;
            const uint8_t* qh = p[h] + 128 + 32 * n;
#pragma unroll
            for (int i = 0; i < 4; ++i) lw[h][i] = ld32_b2(ql + 16 * i + 4 * t);
            hw[h][0] = ld32_b2(qh + 4 * t);
            hw[h][1] = ld32_b2(qh + 16 + 4 * t);
            sw[h][0] = ld32_b2(p[h] + 192 + 8 * n);
            sw[h][1] = ld32_b2(p[h] + 196 + 8 * n);
            dd[h] = __half2float(*reinterpret_cast<const __half*>(p[h] + 208));
        }
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 4; ++i) {   // block 4n + i: ql bytes 32 (i & 1) + .., nibble i >> 1, qh bits 2i
            const int sh = 4 * (i >> 1), sq = 2 * i, li = 2 * (i & 1);
            uint32_t lo[2], hi[2];
            int sc0[2], sc1[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                lo[h] = __vsub4(((lw[h][li] >> sh) & 0x0f0f0f0fu) | (((hw[h][0] >> sq) & 0x03030303u) << 4),
                                0x20202020u);
                hi[h] = __vsub4(((lw[h][li + 1] >> sh) & 0x0f0f0f0fu) | (((hw[h][1] >> sq) & 0x03030303u) << 4),
                                0x20202020u);
                sc0[h] = sbyte_of(sw[h][i >> 1], 2 * (i & 1));
                sc1[h] = sbyte_of(sw[h][i >> 1], 2 * (i & 1) + 1);
            }
            int e0[4], e1[4];
            mma_k16(e0, lo[0], lo[1], x.b0[i]);
            mma_k16(e1, hi[0], hi[1], x.b1[i]);
#pragma unroll
            for (int q = 0; q < 4; ++q)
                part[q] += x.d8[i][q & 1] * (float) (sc0[q >> 1] * e0[q] + sc1[q >> 1] * e1[q]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[q] += dd[q >> 1] * part[q];
    } else if constexpr (TYPE == 11) {   // Q3_K: hmask[32], qs[64], scales[12], d; 2-byte aligned
        uint32_t qw[2][2], hw[2][2], sc[2][2];
        float dd[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            qw[h][0] = ld32_b2(p[h] + 32 + 32 * n + 4 * t);   // values 4t.. of every block of the half
            qw[h][1] = ld32_b2(p[h] + 48 + 32 * n + 4 * t);   // values 16 + 4t..
            hw[h][0] = ld32_b2(p[h] + 4 * t);
            hw[h][1] = ld32_b2(p[h] + 16 + 4 * t);
            const uint32_t a0 = ld32_b2(p[h] + 96), a1 = ld32_b2(p[h] + 100), a2 = ld32_b2(p[h] + 104);
            // the half's eight 6-bit scales (ggml's aux[2n], aux[2n + 1])
            sc[h][0] = ((n ? a0 >> 4 : a0) & 0x0f0f0f0fu) | (((a2 >> (4 * n)) & 0x03030303u) << 4);
            sc[h][1] = ((n ? a1 >> 4 : a1) & 0x0f0f0f0fu) | (((a2 >> (4 * n + 2)) & 0x03030303u) << 4);
            dd[h] = __half2float(*reinterpret_cast<const __half*>(p[h] + 108));
        }
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 4; ++i) {   // block 4n + i: 2-bit plane i of the half's qs, hmask bit 4n + i
            const int j = 4 * n + i;
            uint32_t lo[2], hi[2];
            int sc0[2], sc1[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                lo[h] = __vsub4(((qw[h][0] >> (2 * i)) & 0x03030303u) | (((hw[h][0] >> j) & 0x01010101u) << 2),
                                0x04040404u);
                hi[h] = __vsub4(((qw[h][1] >> (2 * i)) & 0x03030303u) | (((hw[h][1] >> j) & 0x01010101u) << 2),
                                0x04040404u);
                sc0[h] = byte_of(sc[h][i >> 1], 2 * (i & 1)) - 32;
                sc1[h] = byte_of(sc[h][i >> 1], 2 * (i & 1) + 1) - 32;
            }
            int e0[4], e1[4];
            mma_k16(e0, lo[0], lo[1], x.b0[i]);
            mma_k16(e1, hi[0], hi[1], x.b1[i]);
#pragma unroll
            for (int q = 0; q < 4; ++q)
                part[q] += x.d8[i][q & 1] * (float) (sc0[q >> 1] * e0[q] + sc1[q >> 1] * e1[q]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[q] += dd[q >> 1] * part[q];
    } else if constexpr (TYPE == kNativeI8Row) {   // 32 codes a block; 4-byte aligned
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = 4 * n + i;
            int d[4];
            mma_k32(d, ld32(p[0] + 32 * j + 4 * t), ld32(p[1] + 32 * j + 4 * t), ld32(p[0] + 32 * j + 16 + 4 * t),
                    ld32(p[1] + 32 * j + 16 + 4 * t), x.b0[i], x.b1[i]);
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[q] = fmaf(x.d8[i][q & 1], (float) d[q], acc[q]);
        }
    } else if constexpr (TYPE == 8) {   // Q8_0: d, qs[32] per block; 2-byte aligned (the odd blocks' codes 4-byte)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = 4 * n + i;
            uint32_t lo[2], hi[2];
            float dw[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {   // values 4t.. and 16 + 4t.. of block j
                const uint8_t* bp = p[h] + 34 * j;
                dw[h] = __half2float(*reinterpret_cast<const __half*>(bp));
                lo[h] = (i & 1) ? ld32(bp + 2 + 4 * t) : ld32_b2(bp + 2 + 4 * t);
                hi[h] = (i & 1) ? ld32(bp + 18 + 4 * t) : ld32_b2(bp + 18 + 4 * t);
            }
            int d[4];
            mma_k32(d, lo[0], lo[1], hi[0], hi[1], x.b0[i], x.b1[i]);
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[q] += x.d8[i][q & 1] * (dw[q >> 1] * (float) d[q]);
        }
    } else if constexpr (TYPE == 42) {   // Q2_0: four blocks of d, qs[16] (value v: 2 bits at 2 (v % 4) of byte v / 4,
                                         // code - 1); 2-byte aligned
#pragma unroll
        for (int b = 0; b < 2; ++b) {   // Q2_0 block 2n + b: the 32-value blocks 4n + 2b, 4n + 2b + 1
            float dw[2];
            uint32_t qb[2][2][2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t* bp = p[h] + 18 * (2 * n + b);
                dw[h] = __half2float(*reinterpret_cast<const __half*>(bp));
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    qb[h][k][0] = bp[2 + 8 * k + t];
                    qb[h][k][1] = bp[6 + 8 * k + t];
                }
            }
            float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int i = 2 * b + k;
                uint32_t v[2][2];
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const uint32_t q = qb[h][k][e];
                        v[h][e] = __vsub4((q | q << 6 | q << 12 | q << 18) & 0x03030303u, 0x01010101u);
                    }
                int d[4];
                mma_k32(d, v[0][0], v[1][0], v[0][1], v[1][1], x.b0[i], x.b1[i]);
#pragma unroll
                for (int q = 0; q < 4; ++q) part[q] += x.d8[i][q & 1] * (float) d[q];
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[q] += dw[q >> 1] * part[q];
        }
    } else if constexpr (TYPE == 21) {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]; 2-byte aligned
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dw[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) dw[h] = __half2float(*reinterpret_cast<const __half*>(p[h]));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ib = 4 * n + i;
            uint32_t lo[2], hi[2];
            int ls[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {   // values 4t.. and 16 + 4t.. of block ib
                const uint8_t* bp = p[h];
                const uint32_t qh = bp[66 + ib];
                const uint32_t sg = ld32_b2(bp + 74 + 4 * ib);
                lo[h] = iq3s_signed(grid[bp[2 + 8 * ib + t] | (((qh >> t) & 1u) << 8)], (sg >> (4 * t)) & 15u);
                hi[h] = iq3s_signed(grid[bp[6 + 8 * ib + t] | (((qh >> (4 + t)) & 1u) << 8)], (sg >> (16 + 4 * t)) & 15u);
                ls[h] = 1 + 2 * ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
            }
            int d[4];
            mma_k32(d, lo[0], lo[1], hi[0], hi[1], x.b0[i], x.b1[i]);
#pragma unroll
            for (int q = 0; q < 4; ++q) part[q] += x.d8[i][q & 1] * (float) (d[q] * ls[q >> 1]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[q] += dw[q >> 1] * part[q];
    } else {   // IQ4_XS
        uint32_t qw[2][4];
        int sl[2], shh[2];
        float dw[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int i = 0; i < 4; ++i) qw[h][i] = ld32(p[h] + 8 + 16 * (4 * n + i) + 4 * t);
            sl[h] = *reinterpret_cast<const uint16_t*>(p[h] + 4 + 2 * n);
            shh[h] = *reinterpret_cast<const uint16_t*>(p[h] + 2);
            dw[h] = __half2float(*reinterpret_cast<const __half*>(p[h]));
        }
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = 4 * n + i;
            uint32_t lo[2], hi[2];
            int ls[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint2 v = iq4_lookup(qw[h][i], t0, t1, t2, t3);
                lo[h] = v.x;
                hi[h] = v.y;
                ls[h] = (((sl[h] >> (4 * i)) & 0xf) | (((shh[h] >> (2 * j)) & 3) << 4)) - 32;
            }
            int d[4];
            mma_k32(d, lo[0], lo[1], hi[0], hi[1], x.b0[i], x.b1[i]);
#pragma unroll
            for (int q = 0; q < 4; ++q) part[q] += x.d8[i][q & 1] * (float) (d[q] * ls[q >> 1]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[q] += dw[q >> 1] * part[q];
    }
}
#endif

// a row's sum as stored: the int8-row form's times the row's scale (past the n_out rows of row_bytes codes)
__device__ __forceinline__ float i8row_out(float v, const uint8_t* w, int n_out, size_t row_bytes, int row) {
    return __fmul_rn(v, __ldg(reinterpret_cast<const float*>(w + (size_t) n_out * row_bytes) + row));
}
template<int TYPE>
__device__ __forceinline__ float dtc_out(float v, const uint8_t* w, int n_out, size_t row_bytes, int row) {
    if constexpr (TYPE == kNativeI8Row) return i8row_out(v, w, n_out, row_bytes, row);
    else return v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// block blk of nblk; smem: smem_bytes<TYPE, S, MT, KS, CG>() bytes, 128-byte aligned
template<int TYPE, int S, int MT, int KS, int CG = 1>
__device__ __forceinline__ void dense_tc_block(int blk, int nblk, uint8_t* smem, const uint8_t* __restrict__ w,
                                               const uint8_t* __restrict__ x, float* __restrict__ y, int n_in,
                                               int n_out, int ncols) {
    constexpr int SB = Fmt<TYPE>::SB, CB = 2 * KS * SB, RS = row_stride(KS * SB), R = 16 * MT, SLOT = R * RS;
    constexpr int NU = RS / 16, NT = MT * KS * 128, MC = 8 * CG;
    uint8_t* ring = smem;
    float* red = reinterpret_cast<float*>(smem + S * SLOT);   // [warp][row][column]
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mt = (wp >> 2) % MT, ks = wp / (4 * MT), hb = wp & 3, sbi = 2 * ks + (hb >> 1), n = hb & 1;
    const int nchunk = n_in / (512 * KS), nb32 = n_in / 32;
    const size_t row_bytes = (size_t) (n_in / 256) * SB;
    const int ntiles = (n_out + R - 1) / R;
    const int mine = blk < ntiles ? (ntiles - 1 - blk) / nblk + 1 : 0;
    const int nunits = mine * nchunk;
    auto issue = [&](int u) {   // unit u = (tile, chunk) into slot u % S
        const int tile = blk + (u / nchunk) * nblk, c = u % nchunk;
        uint8_t* dst = ring + (u % S) * SLOT;
        for (int q = tid; q < R * NU; q += NT) {
            const int r = q / NU, k = q - r * NU;
            const int row = min(tile * R + r, n_out - 1);
            const uintptr_t src = (uintptr_t) (w + (size_t) row * row_bytes + (size_t) c * CB);
            const uintptr_t a0 = src & ~(uintptr_t) 15;
            if (k * 16 < (int) (src - a0) + CB) {
#if __CUDA_ARCH__ >= 900
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             ::"r"((unsigned) __cvta_generic_to_shared(dst + r * RS + 16 * k)), "l"(a0 + 16 * k)
                             : "memory");
#else
                const uintptr_t end = (uintptr_t) w + (size_t) n_out * row_bytes;
                const size_t remaining = end - (a0 + 16 * k);
                const int bytes = remaining < 16 ? (int) remaining : 16;
                dtc_async16(dst + r * RS + 16 * k, (const uint8_t*) (a0 + 16 * k), bytes);
#endif
            }
        }
    };
    auto commit = [] { asm volatile("cp.async.commit_group;\n" ::: "memory"); };
#pragma unroll
    for (int q = 0; q < S - 1; ++q) {
        if (q < nunits) issue(q);
        commit();
    }
    pdl_wait();
    const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if constexpr (TYPE == 23) { t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3]; }
    float acc[CG][4];
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) acc[cg][0] = acc[cg][1] = acc[cg][2] = acc[cg][3] = 0.0f;
    for (int u = 0; u < nunits; ++u) {
        const int tile = blk + (u / nchunk) * nblk, c = u % nchunk;
        XFrag xf[CG];   // read before the wait: it does not depend on the slot
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            const int cb = 8 * cg;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = 16 * (KS * c + ks) + 4 * hb + i;   // the 32-value block of the columns
                xf[cg].b0[i] = xf[cg].b1[i] = 0;
                if (cb + g < ncols) {
                    const uint8_t* xb = x + ((size_t) (cb + g) * nb32 + k) * kQ81;
                    xf[cg].b0[i] = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                    xf[cg].b1[i] = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
                }
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col = cb + 2 * t + e;
                    xf[cg].d8[i][e] = col < ncols ? __low2float(__ldg(reinterpret_cast<const half2*>(
                                                        x + ((size_t) col * nb32 + k) * kQ81)))
                                                  : 0.0f;
                }
            }
        }
        asm volatile("cp.async.wait_group %0;\n" ::"n"(S - 2) : "memory");
        __syncthreads();   // unit u is in for every thread; the slot of unit u - 1 is free
        if (u + S - 1 < nunits) issue(u + S - 1);
        commit();
        const int row0 = tile * R;
        const int rA = min(row0 + 16 * mt + g, n_out - 1), rB = min(row0 + 16 * mt + g + 8, n_out - 1);
        const uint8_t* slot = ring + (u % S) * SLOT;
        const uint8_t* const p[2] = {
            slot + (16 * mt + g) * RS + ((uintptr_t) (w + (size_t) rA * row_bytes + (size_t) c * CB) & 15) + sbi * SB,
            slot + (16 * mt + g + 8) * RS + ((uintptr_t) (w + (size_t) rB * row_bytes + (size_t) c * CB) & 15) +
                sbi * SB};
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) half_sb_terms<TYPE>(acc[cg], p, n, t, xf[cg], t0, t1, t2, t3);
        if (c == nchunk - 1) {   // the tile: each m-tile's warp sums, added in warp order (hb, then ks)
            float* rw = red + wp * 16 * MC;
#pragma unroll
            for (int cg = 0; cg < CG; ++cg) {
                rw[g * MC + 8 * cg + 2 * t] = acc[cg][0];
                rw[g * MC + 8 * cg + 2 * t + 1] = acc[cg][1];
                rw[(g + 8) * MC + 8 * cg + 2 * t] = acc[cg][2];
                rw[(g + 8) * MC + 8 * cg + 2 * t + 1] = acc[cg][3];
                acc[cg][0] = acc[cg][1] = acc[cg][2] = acc[cg][3] = 0.0f;
            }
            if (u == nunits - 1) pdl_launch_dependents();
            __syncthreads();
            for (int idx = tid; idx < R * MC; idx += NT) {
                const int row = idx / MC, col = idx % MC;
                if (col < ncols && row0 + row < n_out) {
                    float v = 0.0f;
#pragma unroll
                    for (int q = 0; q < KS; ++q) {
                        const float* rr = red + ((4 * (q * MT + row / 16)) * 16 + row % 16) * MC + col;
                        const float vq = ((rr[0] + rr[16 * MC]) + rr[32 * MC]) + rr[48 * MC];
                        v = q == 0 ? vq : v + vq;
                    }
                    y[(size_t) col * n_out + row0 + row] = dtc_out<TYPE>(v, w, n_out, row_bytes, row0 + row);
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
#endif

template<int TYPE, int S, int MT, int KS, int CG = 1>
__global__ void __launch_bounds__(MT * KS * 128) dense_tc_kernel(const uint8_t* __restrict__ w,
                                                                 const uint8_t* __restrict__ x, float* __restrict__ y,
                                                                 int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ __align__(128) uint8_t smem[];
    dense_tc_block<TYPE, S, MT, KS, CG>((int) blockIdx.x, (int) gridDim.x, smem, w, x, y, n_in, n_out, ncols);
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

// Whole tiles: a 16-row tile is contiguous in memory, so it lands in one of two shared-memory slots with one bulk
// copy (the first two before the grid dependency wait).  Warp w takes half super-block w % 4 of the chunks
// w / 4, w / 4 + 2, ... in order; a row's eight warp sums are added as
// ((w0 + w4) + (w1 + w5)) + ((w2 + w6) + (w3 + w7)).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// block blk of nblk (256 threads); smem: 128 + 8 * 16 * MC * 4 + 2 tiles of 16 rs bytes, 128-byte aligned.  rs: the staged rows'
// stride - the row's bytes (one bulk copy per tile) or more (one per row, DEC_DTC2 & 32: one_row_stride)
template<int TYPE, int CG = 1>
__device__ __forceinline__ void dense_tc_tile_block(int blk, int nblk, uint8_t* smem, const uint8_t* __restrict__ w,
                                                    const uint8_t* __restrict__ x, float* __restrict__ y, int n_in,
                                                    int n_out, int ncols, int rs) {
    constexpr int SB = Fmt<TYPE>::SB, CB = 2 * SB, MC = 8 * CG;
    uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
    float* red = reinterpret_cast<float*>(smem + 128);   // [warp][row][column]
    uint8_t* slots = smem + 128 + 8 * 16 * MC * 4;
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hb = wp & 3, sbi = hb >> 1, n = hb & 1;
    const int nchunk = n_in / 512, nb32 = n_in / 32;
    const int row_bytes = (n_in / 256) * SB, tb = 16 * row_bytes, ts = 16 * rs;
    const int ntiles = (n_out + 15) / 16;
    // the whole rounds of tiles (tile blk + i nblk), then the tiles left over split by rows into parts, a part a block,
    // so the last round does not leave most SMs idle: a row's dots are its own in the mma (the other rows of the tile
    // only stale bytes never stored), so a part's rows have the bits of the whole tile's. Parts need 16-byte rows.
    const int full = ntiles >= nblk ? ntiles / nblk : 0, left = ntiles - full * nblk;
    int split = 1;
    if (left > 0 && rs == row_bytes && row_bytes % 16 == 0)
        while (split < 16 && left * split * 2 <= nblk) split *= 2;
    const int prow = 16 / split, part_tile = full * nblk + blk / split, part_lo = (blk % split) * prow;
    const bool has_part = left > 0 && blk < left * split && part_tile * 16 + part_lo < n_out;
    const int mine = full + (has_part ? 1 : 0);
    // item i: the tile, its first row and its rows (the rows past n_out are not copied, and never stored)
    auto item = [&](int i, int& tile, int& lo, int& rows) {
        if (i < full) { tile = blk + i * nblk; lo = 0; rows = min(16, n_out - tile * 16); return; }
        tile = part_tile; lo = part_lo; rows = min(prow, n_out - tile * 16 - lo);
    };
#if __CUDA_ARCH__ >= 900
    // item i into slot i & 1 by warp 0, its rows at their places in the tile
    auto issue = [&](int i) {
        int tile, lo, rows;
        item(i, tile, lo, rows);
        const uint32_t sb = (uint32_t) __cvta_generic_to_shared(slots + (size_t) (i & 1) * ts);
        const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i & 1));
        if (rs == row_bytes) {
            const uint32_t bytes = (uint32_t) ((rows * row_bytes + 15) & ~15);
            if (lane == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb), "r"(bytes) : "memory");
                asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             ::"r"(sb + (uint32_t) (lo * row_bytes)), "l"(w + (size_t) tile * tb + (size_t) lo * row_bytes),
                             "r"(bytes), "r"(bb) : "memory");
            }
        } else {
            if (lane == 0)
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb),
                             "r"((uint32_t) (rows * row_bytes)) : "memory");
            __syncwarp();
            if (lane < rows)
                asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             ::"r"(sb + (uint32_t) (lane * rs)), "l"(w + (size_t) tile * tb + (size_t) lane * row_bytes),
                             "r"((uint32_t) row_bytes), "r"(bb) : "memory");
        }
    };
    if (wp == 0) {
        if (lane == 0) {
            for (int q = 0; q < 2; ++q)
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"((uint32_t) __cvta_generic_to_shared(bar + q)));
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncwarp();
            for (int i = 0; i < 2 && i < mine; ++i) issue(i);
    }
    __syncthreads();
#else
    auto issue = [&](int i) {
        int tile, lo, rows;
        item(i, tile, lo, rows);
        if (rows > 0)
            dtc_copy_rows_async(slots + (size_t) (i & 1) * ts + (size_t) lo * rs,
                                w + (size_t) tile * tb + (size_t) lo * row_bytes,
                                rows, row_bytes, rs, w + (size_t) n_out * row_bytes);
    };
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (i < mine) issue(i);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
#endif
    pdl_wait();
    const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if constexpr (TYPE == 23) { t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3]; }
    for (int i = 0; i < mine; ++i) {
        int tile, lo, rows;
        item(i, tile, lo, rows);
        const int row0 = tile * 16;
#if __CUDA_ARCH__ >= 900
        {
            uint32_t done = 0;
            const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i & 1)), par = (uint32_t) (i >> 1) & 1u;
            do {
                asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                             " selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bb), "r"(par) : "memory");
            } while (!done);
        }
#else
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
#endif
        const uint8_t* slot = slots + (size_t) (i & 1) * ts;
        // rows past n_out read the slot's stale bytes: finite or not, they are never stored
        const uint8_t* rowA = slot + g * rs + sbi * SB;
        const uint8_t* rowB = slot + (g + 8) * rs + sbi * SB;
        float acc[CG][4];
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) acc[cg][0] = acc[cg][1] = acc[cg][2] = acc[cg][3] = 0.0f;
        for (int c = wp >> 2; c < nchunk; c += 2) {
            const uint8_t* const p[2] = {rowA + c * CB, rowB + c * CB};
#pragma unroll
            for (int cg = 0; cg < CG; ++cg) {
                const int cb = 8 * cg;
                XFrag xf;
#pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int k = 16 * c + 4 * hb + k4;
                    xf.b0[k4] = xf.b1[k4] = 0;
                    if (cb + g < ncols) {
                        const uint8_t* xb = x + ((size_t) (cb + g) * nb32 + k) * kQ81;
                        xf.b0[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                        xf.b1[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
                    }
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int col = cb + 2 * t + e;
                        xf.d8[k4][e] = col < ncols ? __low2float(__ldg(reinterpret_cast<const half2*>(
                                                         x + ((size_t) col * nb32 + k) * kQ81)))
                                                   : 0.0f;
                    }
                }
                half_sb_terms<TYPE>(acc[cg], p, n, t, xf, t0, t1, t2, t3);
            }
        }
        float* rw = red + wp * 16 * MC;
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            rw[g * MC + 8 * cg + 2 * t] = acc[cg][0];
            rw[g * MC + 8 * cg + 2 * t + 1] = acc[cg][1];
            rw[(g + 8) * MC + 8 * cg + 2 * t] = acc[cg][2];
            rw[(g + 8) * MC + 8 * cg + 2 * t + 1] = acc[cg][3];
        }
        if (i == mine - 1) pdl_launch_dependents();
        __syncthreads();   // the slot is read and the warp sums are in
#if __CUDA_ARCH__ >= 900
        if (wp == 0 && i + 2 < mine) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + 2);
        }
#else
        if (i + 2 < mine) issue(i + 2);
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
        for (int idx = tid; idx < 16 * MC; idx += 256) {
            const int row = idx / MC, col = idx % MC;
            if (col < ncols && row >= lo && row < lo + rows) {
                const float* rr = red + row * MC + col;
                constexpr int WS = 16 * MC;   // one warp's sums
                const float v = ((rr[0] + rr[4 * WS]) + (rr[WS] + rr[5 * WS])) +
                                ((rr[2 * WS] + rr[6 * WS]) + (rr[3 * WS] + rr[7 * WS]));
                y[(size_t) col * n_out + row0 + row] = dtc_out<TYPE>(v, w, n_out, row_bytes, row0 + row);
            }
        }
        __syncthreads();   // the sums are read
    }
#if __CUDA_ARCH__ < 900
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}
#endif

template<int TYPE, int CG = 1>
__global__ void __launch_bounds__(256) dense_tc_tile_kernel(const uint8_t* __restrict__ w,
                                                           const uint8_t* __restrict__ x, float* __restrict__ y,
                                                           int n_in, int n_out, int ncols, int rs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ __align__(128) uint8_t smem[];
    dense_tc_tile_block<TYPE, CG>((int) blockIdx.x, (int) gridDim.x, smem, w, x, y, n_in, n_out, ncols, rs);
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

// One tile per block (DEC_DTC2 & 2, where every tile has a block of its own): the 16 rows land by one bulk copy
// each, issued before the grid dependency wait, and NW warps share its chunks: warp w takes half super-block
// w % 4 of the chunks w / 4, w / 4 + NW / 4, ...  A row's sums: per half super-block the warp groups in order, then
// (hb0 + hb1) + (hb2 + hb3).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// tile blk / split, its rows (blk % split) 16 / split on (a row's dots are its own in the mma, the tile's other rows
// stale bytes never stored, so a part's rows have the whole tile's bits); smem: one_smem_bytes<TYPE, NW, CG>(n_in) bytes,
// 128-byte aligned
template<int TYPE, int NW, int CG = 1>
__device__ __forceinline__ void dense_tc_one_block(int blk, int split, uint8_t* smem, const uint8_t* __restrict__ w,
                                                   const uint8_t* __restrict__ x, float* __restrict__ y, int n_in,
                                                   int n_out, int ncols) {
    constexpr int SB = Fmt<TYPE>::SB, CB = 2 * SB, NG = NW / 4, MC = 8 * CG;
    uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
    uint8_t* slot = smem + 128;
    float* red = reinterpret_cast<float*>(slot);   // [warp][row][column], over the rows once they are read
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hb = wp & 3, sbi = hb >> 1, n = hb & 1;
    const int nchunk = n_in / 512, nb32 = n_in / 32;
    const int row_bytes = (n_in / 256) * SB, rs = one_row_stride(row_bytes);
    const int row0 = blk / split * 16, lo = blk % split * (16 / split), rows = min(16 / split, n_out - row0 - lo);
    const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar);
    uint32_t* grid = reinterpret_cast<uint32_t*>(slot + max(NW * 16 * MC * 4, 16 * rs));   // IQ3_S: the codebook
    if constexpr (TYPE == 21)
        for (int i = tid; i < 512; i += NW * 32) grid[i] = iq3s_grid[i];
#if __CUDA_ARCH__ >= 900
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bb));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        // rows past n_out are not copied (and never stored)
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb),
                         "r"((uint32_t) (max(rows, 0) * row_bytes)) : "memory");
    }
    __syncthreads();
    if (tid >= lo && tid < lo + rows)   // one bulk copy per row, at a stride that spreads the rows over the banks
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     ::"r"((uint32_t) __cvta_generic_to_shared(slot + tid * rs)),
                     "l"(w + (size_t) (row0 + tid) * row_bytes), "r"((uint32_t) row_bytes), "r"(bb) : "memory");
#else
    if (rows > 0)
        dtc_copy_rows_async(slot + (size_t) lo * rs, w + (size_t) (row0 + lo) * row_bytes, rows, row_bytes, rs,
                            w + (size_t) n_out * row_bytes);
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    pdl_wait();
    const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if constexpr (TYPE == 23) { t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3]; }
    // the first chunk's column data while the tile lands
    auto load_x_cg = [&](XFrag& xfc, int c, int cg) {
        const int cb = 8 * cg;
#pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
            const int k = 16 * c + 4 * hb + k4;
            xfc.b0[k4] = xfc.b1[k4] = 0;
            if (cb + g < ncols) {
                const uint8_t* xb = x + ((size_t) (cb + g) * nb32 + k) * kQ81;
                xfc.b0[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                xfc.b1[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int col = cb + 2 * t + e;
                xfc.d8[k4][e] = col < ncols ? __low2float(__ldg(reinterpret_cast<const half2*>(
                                                  x + ((size_t) col * nb32 + k) * kQ81)))
                                            : 0.0f;
            }
        }
    };
    XFrag xf0;
    int c = wp >> 2;
    if constexpr (CG == 1) {
        if (c < nchunk) load_x_cg(xf0, c, 0);
    }
#if __CUDA_ARCH__ >= 900
    {
        uint32_t done = 0;
        do {
            asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                         " selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bb), "r"(0u) : "memory");
        } while (!done);
    }
#else
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
#endif
    pdl_launch_dependents();
    // rows past n_out read the slot's stale bytes: finite or not, they are never stored
    const uint8_t* rowA = slot + g * rs + sbi * SB;
    const uint8_t* rowB = slot + (g + 8) * rs + sbi * SB;
    float acc[CG][4];
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) acc[cg][0] = acc[cg][1] = acc[cg][2] = acc[cg][3] = 0.0f;
    if constexpr (CG == 1) {
        for (; c < nchunk; c += NG) {
            XFrag xn;
            if (c + NG < nchunk) load_x_cg(xn, c + NG, 0);
            const uint8_t* const p[2] = {rowA + c * CB, rowB + c * CB};
            half_sb_terms<TYPE>(acc[0], p, n, t, xf0, t0, t1, t2, t3, grid);
            xf0 = xn;
        }
    } else {
        for (; c < nchunk; c += NG) {
            const uint8_t* const p[2] = {rowA + c * CB, rowB + c * CB};
            if constexpr (CG <= 2) {
#pragma unroll
                for (int cg = 0; cg < CG; ++cg) {
                    XFrag xfc;
                    load_x_cg(xfc, c, cg);
                    half_sb_terms<TYPE>(acc[cg], p, n, t, xfc, t0, t1, t2, t3, grid);
                }
            } else {
#pragma unroll 1
                for (int cg = 0; cg < CG; ++cg) {
                    XFrag xfc;
                    load_x_cg(xfc, c, cg);
                    half_sb_terms<TYPE>(acc[cg], p, n, t, xfc, t0, t1, t2, t3, grid);
                }
            }
        }
    }
    __syncthreads();   // the rows are read
    float* rw = red + wp * 16 * MC;
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) {
        rw[g * MC + 8 * cg + 2 * t] = acc[cg][0];
        rw[g * MC + 8 * cg + 2 * t + 1] = acc[cg][1];
        rw[(g + 8) * MC + 8 * cg + 2 * t] = acc[cg][2];
        rw[(g + 8) * MC + 8 * cg + 2 * t + 1] = acc[cg][3];
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * MC; idx += NW * 32) {
        const int row = idx / MC, col = idx % MC;
        if (col < ncols && row >= lo && row < lo + rows) {
            constexpr int WS = 16 * MC;   // one warp's sums
            const float* rr = red + row * MC + col;
            float h[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float v = rr[q * WS];
#pragma unroll
                for (int j = 1; j < NG; ++j) v += rr[(4 * j + q) * WS];
                h[q] = v;
            }
            y[(size_t) col * n_out + row0 + row] = dtc_out<TYPE>((h[0] + h[1]) + (h[2] + h[3]), w, n_out, row_bytes, row0 + row);
        }
    }
}
#endif

template<int TYPE, int NW, int CG = 1>
__global__ void __launch_bounds__(NW * 32) dense_tc_one_kernel(const uint8_t* __restrict__ w,
                                                              const uint8_t* __restrict__ x, float* __restrict__ y,
                                                              int n_in, int n_out, int ncols, int split) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ __align__(128) uint8_t smem[];
    dense_tc_one_block<TYPE, NW, CG>((int) blockIdx.x, split, smem, w, x, y, n_in, n_out, ncols);
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

template<int TYPE, int NW, int CG = 1>
constexpr int one_smem_bytes(int n_in) {
    return 128 + std::max(NW * 16 * (8 * CG) * 4, 16 * one_row_stride((n_in / 256) * Fmt<TYPE>::SB)) +
           (TYPE == 21 ? 2048 : 0);
}

// Two matrices of one input in one launch (dense_tc_pair): whole 16-row tiles as in dense_tc_tile_block, the first
// matrix's tiles then the second's, each tile with its own format; a tile's arithmetic is dense_tc_tile_block's.
struct PairMat {
    const uint8_t* w;
    float* y;
    int type, n_out;
};
__host__ __device__ constexpr int sb_bytes(int type) {
    return type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : type == 21 ? 110 : type == 8 ? 272 :
           type == kNativeI8Row ? 256 : 136;
}
// with Q3_K, Q2_0 and Q8_0 (dense_tc_pair_kernel's LQ build)
__host__ __device__ constexpr int sb_bytes_lq(int type) {
    return type == 11 ? 110 : type == 42 ? 72 : type == 8 ? 272 : sb_bytes(type);
}
template<bool LQ>
__host__ __device__ constexpr int pair_sb(int type) {
    if constexpr (LQ) return sb_bytes_lq(type);
    else return sb_bytes(type);
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
template<int TYPE, int CG = 1>
__device__ __forceinline__ void pair_terms(float (&acc)[CG][4], const uint8_t* rowA, const uint8_t* rowB, int wp, int hb,
                                           int n, int g, int t, const uint8_t* __restrict__ x, int nb32, int nchunk,
                                           int ncols, const uint32_t* grid) {
    constexpr int CB = 2 * Fmt<TYPE>::SB;
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if constexpr (TYPE == 23) {
        const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
        t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3];
    }
    rowA += (hb >> 1) * Fmt<TYPE>::SB;
    rowB += (hb >> 1) * Fmt<TYPE>::SB;
    for (int c = wp >> 2; c < nchunk; c += 2) {
        const uint8_t* const p[2] = {rowA + c * CB, rowB + c * CB};
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            const int cb = 8 * cg;
            XFrag xf;
#pragma unroll
            for (int k4 = 0; k4 < 4; ++k4) {
                const int k = 16 * c + 4 * hb + k4;
                xf.b0[k4] = xf.b1[k4] = 0;
                if (cb + g < ncols) {
                    const uint8_t* xb = x + ((size_t) (cb + g) * nb32 + k) * kQ81;
                    xf.b0[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                    xf.b1[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
                }
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col = cb + 2 * t + e;
                    xf.d8[k4][e] = col < ncols ? __low2float(__ldg(reinterpret_cast<const half2*>(
                                                     x + ((size_t) col * nb32 + k) * kQ81)))
                                               : 0.0f;
                }
            }
            half_sb_terms<TYPE>(acc[cg], p, n, t, xf, t0, t1, t2, t3, grid);
        }
    }
}

// the x fragments of chunk c (as pair_terms loads them)
__device__ __forceinline__ void pair_xfrag(XFrag& xf, int c, int hb, int g, int t, const uint8_t* __restrict__ x,
                                           int nb32, int ncols) {
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
        const int k = 16 * c + 4 * hb + k4;
        xf.b0[k4] = xf.b1[k4] = 0;
        if (g < ncols) {
            const uint8_t* xb = x + ((size_t) g * nb32 + k) * kQ81;
            xf.b0[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
            xf.b1[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int col = 2 * t + e;
            xf.d8[k4][e] = col < ncols ? __low2float(__ldg(reinterpret_cast<const half2*>(
                                             x + ((size_t) col * nb32 + k) * kQ81)))
                                       : 0.0f;
        }
    }
}

// pair_terms with the warp's (at most 3) chunks' x fragments held in registers across tiles
template<int TYPE>
__device__ __forceinline__ void pair_terms_xr(float (&acc)[4], const uint8_t* rowA, const uint8_t* rowB, int wp,
                                              int hb, int n, int t, int nchunk, const XFrag (&xs)[3],
                                              const uint32_t* grid) {
    constexpr int CB = 2 * Fmt<TYPE>::SB;
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if constexpr (TYPE == 23) {
        const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
        t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3];
    }
    rowA += (hb >> 1) * Fmt<TYPE>::SB;
    rowB += (hb >> 1) * Fmt<TYPE>::SB;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int c = (wp >> 2) + 2 * j;
        if (c >= nchunk) break;
        const uint8_t* const p[2] = {rowA + c * CB, rowB + c * CB};
        half_sb_terms<TYPE>(acc, p, n, t, xs[j], t0, t1, t2, t3, grid);
    }
}

// block blk of nblk (256 threads); smem: 128 + 8 * 16 * MC * 4 (DB: 2x) + 2048 (IQ3_S grid) + 2 slots of the larger tile.  XR:
// the x fragments in registers (n_in <= 3072, CG == 1); DB: two warp-sum buffers, one barrier per tile less; LQ: Q3_K and Q2_0
// tiles too (a build of their own, so the other formats' kernels stay as they were)
template<bool XR, bool DB, bool LQ, int CG = 1>
__device__ __forceinline__ void dense_tc_pair_block(int blk, int nblk, uint8_t* smem, PairMat m0, PairMat m1,
                                                    const uint8_t* __restrict__ x, int n_in, int ncols) {
    static_assert(!XR || CG == 1, "XR holds a single column group in registers");
    constexpr int MC = 8 * CG;
    uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
    constexpr int RB = (DB ? 2 : 1) * 8 * 16 * MC * 4;
    float* red0 = reinterpret_cast<float*>(smem + 128);   // [buffer][warp][row][column]
    uint32_t* grid = reinterpret_cast<uint32_t*>(smem + 128 + RB);
    uint8_t* slots = smem + 128 + RB + 2048;
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hb = wp & 3, n = hb & 1;
    const int nchunk = n_in / 512, nb32 = n_in / 32;
    const int nt0 = (m0.n_out + 15) / 16, ntiles = nt0 + (m1.n_out + 15) / 16;
    const int tb0 = 16 * (n_in / 256) * pair_sb<LQ>(m0.type), tb1 = 16 * (n_in / 256) * pair_sb<LQ>(m1.type);
    const int slot_bytes = tb0 > tb1 ? tb0 : tb1;
    const int mine = blk < ntiles ? (ntiles - 1 - blk) / nblk + 1 : 0;
    if (m0.type == 21 || m1.type == 21)
        for (int i = tid; i < 512; i += 256) grid[i] = iq3s_grid[i];
#if __CUDA_ARCH__ >= 900
    auto issue = [&](int i) {
        const int tile = blk + i * nblk;
        const bool second = tile >= nt0;
        const PairMat m = second ? m1 : m0;
        const int lt = second ? tile - nt0 : tile;
        const int row_bytes = (n_in / 256) * pair_sb<LQ>(m.type);
        const int rows = min(16, m.n_out - lt * 16);
        const uint32_t bytes = (uint32_t) ((rows * row_bytes + 15) & ~15);
        const uint32_t sb = (uint32_t) __cvta_generic_to_shared(slots + (size_t) (i & 1) * slot_bytes);
        const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i & 1));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb), "r"(bytes) : "memory");
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     ::"r"(sb), "l"(m.w + (size_t) lt * 16 * row_bytes), "r"(bytes), "r"(bb) : "memory");
    };
    if (tid == 0) {
        for (int q = 0; q < 2; ++q)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"((uint32_t) __cvta_generic_to_shared(bar + q)));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
            for (int i = 0; i < 2 && i < mine; ++i) issue(i);
    }
    __syncthreads();
#else
    auto issue = [&](int i) {
        const int tile = blk + i * nblk;
        const bool second = tile >= nt0;
        const PairMat m = second ? m1 : m0;
        const int lt = second ? tile - nt0 : tile;
        const int row_bytes = (n_in / 256) * pair_sb<LQ>(m.type);
        const int rows = min(16, m.n_out - lt * 16);
        dtc_copy_rows_async(slots + (size_t) (i & 1) * slot_bytes,
                            m.w + (size_t) lt * 16 * row_bytes, rows, row_bytes, row_bytes,
                            m.w + (size_t) m.n_out * row_bytes);
    };
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (i < mine) issue(i);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
#endif
    pdl_wait();
    XFrag xs[3];
    if constexpr (XR) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
            if ((wp >> 2) + 2 * j < nchunk) pair_xfrag(xs[j], (wp >> 2) + 2 * j, hb, g, t, x, nb32, ncols);
    }
    for (int i = 0; i < mine; ++i) {
        const int tile = blk + i * nblk;
        const bool second = tile >= nt0;
        const PairMat m = second ? m1 : m0;
        const int row0 = (second ? tile - nt0 : tile) * 16;
        const int row_bytes = (n_in / 256) * pair_sb<LQ>(m.type);
#if __CUDA_ARCH__ >= 900
        {
            uint32_t done = 0;
            const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i & 1)), par = (uint32_t) (i >> 1) & 1u;
            do {
                asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                             " selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bb), "r"(par) : "memory");
            } while (!done);
        }
#else
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
#endif
        const uint8_t* slot = slots + (size_t) (i & 1) * slot_bytes;
        const uint8_t* rowA = slot + g * row_bytes;
        const uint8_t* rowB = slot + (g + 8) * row_bytes;
        float acc[CG][4];
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) acc[cg][0] = acc[cg][1] = acc[cg][2] = acc[cg][3] = 0.0f;
        if constexpr (XR && LQ) {
            switch (m.type) {
                case 12: pair_terms_xr<12>(acc[0], rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 13: pair_terms_xr<13>(acc[0], rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 14: pair_terms_xr<14>(acc[0], rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 21: pair_terms_xr<21>(acc[0], rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 11: pair_terms_xr<11>(acc[0], rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 42: pair_terms_xr<42>(acc[0], rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 8: pair_terms_xr<8>(acc[0], rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case kNativeI8Row: pair_terms_xr<kNativeI8Row>(acc[0], rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                default: pair_terms_xr<23>(acc[0], rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
            }
        } else if constexpr (XR) {
            switch (m.type) {
                case 12: pair_terms_xr<12>(acc[0], rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 13: pair_terms_xr<13>(acc[0], rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 14: pair_terms_xr<14>(acc[0], rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 21: pair_terms_xr<21>(acc[0], rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                default: pair_terms_xr<23>(acc[0], rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
            }
        } else if constexpr (LQ) {
            switch (m.type) {
                case 12: pair_terms<12, CG>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 13: pair_terms<13, CG>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 14: pair_terms<14, CG>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 21: pair_terms<21, CG>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 11: pair_terms<11, CG>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 42: pair_terms<42, CG>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 8: pair_terms<8, CG>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case kNativeI8Row: pair_terms<kNativeI8Row, CG>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                default: pair_terms<23, CG>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
            }
        } else {
            switch (m.type) {
                case 12: pair_terms<12, CG>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 13: pair_terms<13, CG>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 14: pair_terms<14, CG>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 21: pair_terms<21, CG>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                default: pair_terms<23, CG>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
            }
        }
        float* red = red0 + (DB ? (i & 1) * 8 * 16 * MC : 0);
        float* rw = red + wp * 16 * MC;
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            rw[g * MC + 8 * cg + 2 * t] = acc[cg][0];
            rw[g * MC + 8 * cg + 2 * t + 1] = acc[cg][1];
            rw[(g + 8) * MC + 8 * cg + 2 * t] = acc[cg][2];
            rw[(g + 8) * MC + 8 * cg + 2 * t + 1] = acc[cg][3];
        }
        if (i == mine - 1) pdl_launch_dependents();
        __syncthreads();   // the slot is read and the warp sums are in
#if __CUDA_ARCH__ >= 900
        if (tid == 0 && i + 2 < mine) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + 2);
        }
#else
        if (i + 2 < mine) issue(i + 2);
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
        for (int idx = tid; idx < 16 * MC; idx += 256) {
            const int row = idx / MC, col = idx % MC;
            if (col < ncols && row0 + row < m.n_out) {
                const float* rr = red + row * MC + col;
                constexpr int WS = 16 * MC;   // one warp's sums
                const float v = ((rr[0] + rr[4 * WS]) + (rr[WS] + rr[5 * WS])) +
                                ((rr[2 * WS] + rr[6 * WS]) + (rr[3 * WS] + rr[7 * WS]));
                m.y[(size_t) col * m.n_out + row0 + row] =
                    LQ && m.type == kNativeI8Row ? i8row_out(v, m.w, m.n_out, row_bytes, row0 + row) : v;
            }
        }
        if (!DB) __syncthreads();   // the sums are read (DB: the next tile writes the other buffer)
    }
#if __CUDA_ARCH__ < 900
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}
#endif

template<bool XR, bool DB, bool LQ, int CG = 1>
__global__ void __launch_bounds__(256) dense_tc_pair_kernel(PairMat m0, PairMat m1, const uint8_t* __restrict__ x,
                                                            int n_in, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ __align__(128) uint8_t smem[];
    dense_tc_pair_block<XR, DB, LQ, CG>((int) blockIdx.x, (int) gridDim.x, smem, m0, m1, x, n_in, ncols);
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

// A matrix into L2 for a later kernel: bulk prefetches, then the next kernel let in; the grid ends only after the
// kernel before it (pdl_wait), so a dependent's pdl_wait still covers that kernel.
__global__ void __launch_bounds__(32) dense_tc_l2_kernel(const uint8_t* __restrict__ w, size_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
        const size_t n16 = bytes / 16, lo = (size_t) blockIdx.x * n16 / gridDim.x * 16,
                     hi = (size_t) (blockIdx.x + 1) * n16 / gridDim.x * 16;
        for (size_t o = lo; o < hi; o += 65536) {
            const unsigned sz = (unsigned) (hi - o < 65536 ? hi - o : 65536);
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(w + o), "r"(sz) : "memory");
        }
    }
    pdl_launch_dependents();
    pdl_wait();
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const size_t n128 = bytes / 128, lo = (size_t) blockIdx.x * n128 / gridDim.x * 128,
                 hi = (size_t) (blockIdx.x + 1) * n128 / gridDim.x * 128;
    for (size_t o = lo + (size_t) threadIdx.x * 128; o < hi; o += 32 * 128)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(w + o) : "memory");
    pdl_launch_dependents();
    pdl_wait();
#endif
}

// The int8-row form for a window of more columns than one mma takes: one launch, each 16-row tile (or a matrix pair's
// tiles) read once into shared memory, and every column group of 8 over it by a warp of its own. A warp keeps the
// partial sums of all the roles of the layout the window's shape takes alone (dense_tc_tile_block's eight warps,
// dense_tc_one_block's 24, dense_tc_block's 4 or 8) - role (hb, q) takes the 32-value blocks 16 u + 4 hb + i of the
// 512-value chunks u = q mod Q, in order - and adds them in that layout's order, so every column has the bits of a
// launch of its columns alone (and of one column alone).
enum WideTree { kWideTile = 0, kWideOne = 1, kWideS1 = 2, kWideS2 = 3 };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
template<int Q, int TREE>
__device__ __forceinline__ float wide_tree(const float (&r)[4][Q]) {
    if constexpr (TREE == kWideTile) {
        return ((r[0][0] + r[0][1]) + (r[1][0] + r[1][1])) + ((r[2][0] + r[2][1]) + (r[3][0] + r[3][1]));
    } else if constexpr (TREE == kWideOne) {
        float h[4];
#pragma unroll
        for (int hb = 0; hb < 4; ++hb) {
            float v = r[hb][0];
#pragma unroll
            for (int q = 1; q < Q; ++q) v += r[hb][q];
            h[hb] = v;
        }
        return (h[0] + h[1]) + (h[2] + h[3]);
    } else if constexpr (TREE == kWideS1) {
        return ((r[0][0] + r[1][0]) + r[2][0]) + r[3][0];
    } else {
        const float v0 = ((r[0][0] + r[1][0]) + r[2][0]) + r[3][0];
        const float v1 = ((r[0][1] + r[1][1]) + r[2][1]) + r[3][1];
        return v0 + v1;
    }
}
#endif
// The same contract as dense_tc_wide_kernel without the partial-sum exchange: a warp is one column group and keeps all four
// hb lane groups' sums of the layout's Q roles itself, so its tree runs on its own registers and a tile's warps never wait on
// each other. Faster where the layout has many roles (kWideOne's 24: 2.1x on the 4096-in shape, 2.1x on the 512-out one); the
// layouts of two roles keep the exchange form, whose four times as many warps hide the weight reads better.
template<int Q, int TREE, int NW>
__global__ void __launch_bounds__(NW * 32) dense_tc_wide_nb_kernel(PairMat m0, PairMat m1, const uint8_t* __restrict__ x,
                                                               int n_in, int ncols, int nslot) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
    uint8_t* slots = smem + 128;
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int blk = (int) blockIdx.x, nblk = (int) gridDim.x;
    const int nchunk = n_in / 512, nb32 = n_in / 32, row_bytes = n_in, stride = n_in + 16, tb = 16 * stride;
    const int nt0 = (m0.n_out + 15) / 16, ntiles = nt0 + (m1.n_out + 15) / 16;
    const int mine = blk < ntiles ? (ntiles - 1 - blk) / nblk + 1 : 0;
    const size_t xrow = (size_t) nb32 * kQ81;
    const int ngroups = (ncols + 7) / 8;
#if __CUDA_ARCH__ >= 900
    auto issue = [&](int i) {   // tile i of the block into slot i % nslot (the rows past n_out not copied)
        const int tile = blk + i * nblk;
        const bool second = tile >= nt0;
        const PairMat& m = second ? m1 : m0;
        const int lt = second ? tile - nt0 : tile;
        const int nr = min(16, m.n_out - lt * 16);
        const uint32_t sb = (uint32_t) __cvta_generic_to_shared(slots + (size_t) (i % nslot) * tb);
        const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i % nslot));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb), "r"((uint32_t) (nr * row_bytes)) : "memory");
        // a row each into a padded stride: the eight rows a fragment read takes sit in different banks
        for (int r = 0; r < nr; ++r)
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         ::"r"(sb + (uint32_t) (r * stride)), "l"(m.w + (size_t) (lt * 16 + r) * row_bytes), "r"((uint32_t) row_bytes), "r"(bb) : "memory");
    };
    if (tid == 0) {
        for (int q = 0; q < nslot; ++q)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"((uint32_t) __cvta_generic_to_shared(bar + q)));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < nslot && i < mine; ++i) issue(i);
    }
    __syncthreads();
#else
    auto issue = [&](int i) {
        const int tile = blk + i * nblk;
        const bool second = tile >= nt0;
        const PairMat m = second ? m1 : m0;
        const int lt = second ? tile - nt0 : tile;
        const int nr = min(16, m.n_out - lt * 16);
        if (nr > 0)
            dtc_copy_rows_async(slots + (size_t) (i % nslot) * tb, m.w + (size_t) (lt * 16) * row_bytes, nr,
                                row_bytes, stride, m.w + (size_t) m.n_out * row_bytes);
    };
    for (int i = 0; i < nslot; ++i) {
        if (i < mine) issue(i);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
#endif
    pdl_wait();
    for (int i = 0; i < mine; ++i) {
        const int tile = blk + i * nblk;
        const bool second = tile >= nt0;
        const PairMat& m = second ? m1 : m0;
        const int row0 = (second ? tile - nt0 : tile) * 16;
#if __CUDA_ARCH__ >= 900
        {
            uint32_t done = 0;
            const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i % nslot)), par = (uint32_t) (i / nslot) & 1u;
            do {
                asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                             " selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bb), "r"(par) : "memory");
            } while (!done);
        }
#else
        if (nslot == 2) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
#endif
        // rows past n_out read the slot's stale bytes: finite or not, they are never stored
        const uint8_t* rowA = slots + (size_t) (i % nslot) * tb + g * stride;
        const uint8_t* rowB = rowA + 8 * stride;
        const float* scale = reinterpret_cast<const float*>(m.w + (size_t) m.n_out * row_bytes);
        // a warp is a column group of 8: it keeps the partial sums of all four 32-value block lane groups hb of each of
        // the layout's Q chunk roles, so the tree runs in its own registers and the warps never wait on each other
        for (int cg = wp; cg < ngroups; cg += NW) {
            const int nc = min(8, ncols - cg * 8);
            const int gcl = min(g, nc - 1);
            const uint8_t* xg = x + (size_t) cg * 8 * xrow;
            float acc[4][Q][4];
#pragma unroll
            for (int h = 0; h < 4; ++h)
#pragma unroll
                for (int q = 0; q < Q; ++q)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[h][q][e] = 0.0f;
            for (int u0 = 0; u0 < nchunk; u0 += Q) {
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    const int u = u0 + q;
                    if (u >= nchunk) break;
#pragma unroll
                    for (int hb = 0; hb < 4; ++hb)
#pragma unroll
                        for (int i4 = 0; i4 < 4; ++i4) {
                            const int k = 16 * u + 4 * hb + i4;
                            // columns past nc read the last column's data: they only feed output columns that are not stored
                            const uint8_t* xb = xg + ((size_t) gcl * nb32 + k) * kQ81;
                            const uint32_t b0 = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                            const uint32_t b1 = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
                            float d8[2];
#pragma unroll
                            for (int e = 0; e < 2; ++e)
                                d8[e] = __low2float(__ldg(reinterpret_cast<const half2*>(
                                    xg + ((size_t) min(2 * t + e, nc - 1) * nb32 + k) * kQ81)));
                            int d[4];
                            mma_k32(d, ld32(rowA + 32 * k + 4 * t), ld32(rowB + 32 * k + 4 * t),
                                    ld32(rowA + 32 * k + 16 + 4 * t), ld32(rowB + 32 * k + 16 + 4 * t), b0, b1);
#pragma unroll
                            for (int e = 0; e < 4; ++e) acc[hb][q][e] = fmaf(d8[e & 1], (float) d[e], acc[hb][q][e]);
                        }
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float r[4][Q];
#pragma unroll
                for (int h = 0; h < 4; ++h)
#pragma unroll
                    for (int q = 0; q < Q; ++q) r[h][q] = acc[h][q][e];
                const int row = row0 + g + (e >= 2 ? 8 : 0), col = 2 * t + (e & 1);
                if (col < nc && row < m.n_out)
                    m.y[(size_t) (cg * 8 + col) * m.n_out + row] = __fmul_rn(wide_tree<Q, TREE>(r), __ldg(scale + row));
            }
        }
        if (i == mine - 1) pdl_launch_dependents();
        __syncthreads();   // every warp is done with the slot
#if __CUDA_ARCH__ >= 900
        if (tid == 0 && i + nslot < mine) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + nslot);
        }
#else
        if (i + nslot < mine) issue(i + nslot);
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    }
#if __CUDA_ARCH__ < 900
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

template<int Q, int TREE, int NW>
__global__ void __launch_bounds__(NW * 32) dense_tc_wide_kernel(PairMat m0, PairMat m1, const uint8_t* __restrict__ x,
                                                               int n_in, int ncols, int nslot) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
    float* part = reinterpret_cast<float*>(smem + 128);
    uint8_t* slots = smem + 128 + NW * Q * 512;
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int blk = (int) blockIdx.x, nblk = (int) gridDim.x;
    const int nchunk = n_in / 512, nb32 = n_in / 32, row_bytes = n_in, stride = n_in + 16, tb = 16 * stride;
    const int nt0 = (m0.n_out + 15) / 16, ntiles = nt0 + (m1.n_out + 15) / 16;
    const int mine = blk < ntiles ? (ntiles - 1 - blk) / nblk + 1 : 0;
    const size_t xrow = (size_t) nb32 * kQ81;
    const int ngroups = (ncols + 7) / 8;
#if __CUDA_ARCH__ >= 900
    auto issue = [&](int i) {   // tile i of the block into slot i % nslot (the rows past n_out not copied)
        const int tile = blk + i * nblk;
        const bool second = tile >= nt0;
        const PairMat& m = second ? m1 : m0;
        const int lt = second ? tile - nt0 : tile;
        const int nr = min(16, m.n_out - lt * 16);
        const uint32_t sb = (uint32_t) __cvta_generic_to_shared(slots + (size_t) (i % nslot) * tb);
        const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i % nslot));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb), "r"((uint32_t) (nr * row_bytes)) : "memory");
        // a row each into a padded stride: the eight rows a fragment read takes sit in different banks
        for (int r = 0; r < nr; ++r)
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         ::"r"(sb + (uint32_t) (r * stride)), "l"(m.w + (size_t) (lt * 16 + r) * row_bytes), "r"((uint32_t) row_bytes), "r"(bb) : "memory");
    };
    if (tid == 0) {
        for (int q = 0; q < nslot; ++q)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"((uint32_t) __cvta_generic_to_shared(bar + q)));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < nslot && i < mine; ++i) issue(i);
    }
    __syncthreads();
#else
    auto issue = [&](int i) {
        const int tile = blk + i * nblk;
        const bool second = tile >= nt0;
        const PairMat m = second ? m1 : m0;
        const int lt = second ? tile - nt0 : tile;
        const int nr = min(16, m.n_out - lt * 16);
        if (nr > 0)
            dtc_copy_rows_async(slots + (size_t) (i % nslot) * tb, m.w + (size_t) (lt * 16) * row_bytes, nr,
                                row_bytes, stride, m.w + (size_t) m.n_out * row_bytes);
    };
    for (int i = 0; i < nslot; ++i) {
        if (i < mine) issue(i);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
#endif
    pdl_wait();
    for (int i = 0; i < mine; ++i) {
        const int tile = blk + i * nblk;
        const bool second = tile >= nt0;
        const PairMat& m = second ? m1 : m0;
        const int row0 = (second ? tile - nt0 : tile) * 16;
#if __CUDA_ARCH__ >= 900
        {
            uint32_t done = 0;
            const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i % nslot)), par = (uint32_t) (i / nslot) & 1u;
            do {
                asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                             " selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bb), "r"(par) : "memory");
            } while (!done);
        }
#else
        if (nslot == 2) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
#endif
        // rows past n_out read the slot's stale bytes: finite or not, they are never stored
        const uint8_t* rowA = slots + (size_t) (i % nslot) * tb + g * stride;
        const uint8_t* rowB = rowA + 8 * stride;
        const float* scale = reinterpret_cast<const float*>(m.w + (size_t) m.n_out * row_bytes);
        // a warp is one 32-value block lane group hb of one column group; the four hb warps of a group hand their
        // partial sums over shared memory and each finishes one of the four values a thread holds
        const int hb = wp & 3, gslot = wp >> 2;
        for (int cg0 = 0; cg0 < ngroups; cg0 += NW / 4) {
            const int cg = cg0 + gslot;
            const bool act = cg < ngroups;
            const int nc = min(8, ncols - cg * 8);
            if (act) {
                const uint8_t* xg = x + (size_t) cg * 8 * xrow;
                float acc[Q][4];
#pragma unroll
                for (int q = 0; q < Q; ++q)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[q][e] = 0.0f;
                for (int u0 = 0; u0 < nchunk; u0 += Q) {
#pragma unroll
                    for (int q = 0; q < Q; ++q) {
                        const int u = u0 + q;
                        if (u >= nchunk) break;
#pragma unroll
                        for (int i4 = 0; i4 < 4; ++i4) {
                            const int k = 16 * u + 4 * hb + i4;
                            uint32_t b0 = 0, b1 = 0;
                            if (g < nc) {
                                const uint8_t* xb = xg + ((size_t) g * nb32 + k) * kQ81;
                                b0 = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                                b1 = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
                            }
                            float d8[2];
#pragma unroll
                            for (int e = 0; e < 2; ++e) {
                                const int col = 2 * t + e;
                                d8[e] = col < nc ? __low2float(__ldg(reinterpret_cast<const half2*>(
                                                       xg + ((size_t) col * nb32 + k) * kQ81)))
                                                 : 0.0f;
                            }
                            int d[4];
                            mma_k32(d, ld32(rowA + 32 * k + 4 * t), ld32(rowB + 32 * k + 4 * t),
                                    ld32(rowA + 32 * k + 16 + 4 * t), ld32(rowB + 32 * k + 16 + 4 * t), b0, b1);
#pragma unroll
                            for (int e = 0; e < 4; ++e) acc[q][e] = fmaf(d8[e & 1], (float) d[e], acc[q][e]);
                        }
                    }
                }
#pragma unroll
                for (int q = 0; q < Q; ++q)
#pragma unroll
                    for (int e = 0; e < 4; ++e) part[((wp * Q + q) * 4 + e) * 32 + lane] = acc[q][e];
            }
            __syncthreads();
            if (act) {
                const int e = hb;   // this warp finishes value e
                float r[4][Q];
#pragma unroll
                for (int h = 0; h < 4; ++h)
#pragma unroll
                    for (int q = 0; q < Q; ++q) r[h][q] = part[((((gslot * 4 + h) * Q + q) * 4) + e) * 32 + lane];
                const int row = row0 + g + (e >= 2 ? 8 : 0), col = 2 * t + (e & 1);
                if (col < nc && row < m.n_out)
                    m.y[(size_t) (cg * 8 + col) * m.n_out + row] = __fmul_rn(wide_tree<Q, TREE>(r), __ldg(scale + row));
            }
            __syncthreads();   // the partial sums are free again
        }
        if (i == mine - 1) pdl_launch_dependents();
        __syncthreads();   // every warp is done with the slot
#if __CUDA_ARCH__ >= 900
        if (tid == 0 && i + nslot < mine) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + nslot);
        }
#else
        if (i + nslot < mine) issue(i + nslot);
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    }
#if __CUDA_ARCH__ < 900
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

template<int TYPE, int S, int MT, int KS, int CG = 1>
size_t smem_bytes() {
    return (size_t) S * 16 * MT * row_stride(KS * Fmt<TYPE>::SB) + (size_t) MT * KS * 4 * 16 * (8 * CG) * 4;
}

int sm_count() {
    static const int n = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v;
    }();
    return n;
}

#ifndef FZ_DEV_ONLY   // host side: another translation unit (the mid chain) takes only the device code
// The dynamic shared-memory opt-in of a launch family is applied once per device (a layer split launches these from
// several threads, one per card). A failed opt-in is fatal: the launch would otherwise fail later as invalid.
static int opt_in_device(const char* who) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        basalt::log::error("basalt", "%s: device %d out of range", who, dev);
        std::abort();
    }
    return dev;
}
static void opt_in_check(cudaError_t e, const char* who) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: shared-memory opt-in failed: %s", who, cudaGetErrorString(e));
        std::abort();
    }
}

// The live configuration: DEC_DTC2 2 | 4 | 8 | 16 and DEC_PAIR 2 | 4 | 16 (see src/core/verify/).
constexpr int g_pair = 22;

template<int TYPE, int S, int MT, int KS, int CG = 1>
void launch_s_cg(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const size_t smem = smem_bytes<TYPE, S, MT, KS, CG>();
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("dense_tc");
    if (!attr[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(dense_tc_kernel<TYPE, S, MT, KS, CG>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "dense_tc");
        attr[dev].store(true, std::memory_order_release);
    }
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dense_tc_kernel<TYPE, S, MT, KS, CG>, MT * KS * 128, smem);
    if (occ < 1) occ = 1;
    const int ntiles = (n_out + 16 * MT - 1) / (16 * MT);
    const int grid = ntiles < occ * sm_count() ? ntiles : occ * sm_count();
    launch_pdl(dense_tc_kernel<TYPE, S, MT, KS, CG>, dim3((unsigned) grid), dim3(MT * KS * 128), smem, s,
               (const uint8_t*) w, (const uint8_t*) x, y, n_in, n_out, ncols);
}

template<int TYPE, int S, int MT, int KS>
void launch_s(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    if (ncols <= 8) launch_s_cg<TYPE, S, MT, KS, 1>(w, x, y, n_in, n_out, ncols, s);
    else if (ncols <= 16) launch_s_cg<TYPE, S, MT, KS, 2>(w, x, y, n_in, n_out, ncols, s);
    else launch_s_cg<TYPE, S, MT, KS, 4>(w, x, y, n_in, n_out, ncols, s);
}

template<int TYPE, int CG = 1>
void launch_tile_cg(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const int row_bytes = (n_in / 256) * Fmt<TYPE>::SB;
    const int rs = row_bytes;
    const int smem = 128 + 8 * 16 * (8 * CG) * 4 + 2 * 16 * rs;
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("dense_tc_tile");
    if (!attr[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(dense_tc_tile_kernel<TYPE, CG>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024), "dense_tc_tile");
        attr[dev].store(true, std::memory_order_release);
    }
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dense_tc_tile_kernel<TYPE, CG>, 256, smem);
    if (occ < 1) occ = 1;
    const int ntiles = (n_out + 15) / 16;
    const int grid = ntiles < occ * sm_count() ? ntiles : occ * sm_count();
    launch_pdl(dense_tc_tile_kernel<TYPE, CG>, dim3((unsigned) grid), dim3(256), (size_t) smem, s, (const uint8_t*) w,
               (const uint8_t*) x, y, n_in, n_out, ncols, rs);
}

template<int TYPE>
void launch_tile(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    if (ncols <= 8) launch_tile_cg<TYPE, 1>(w, x, y, n_in, n_out, ncols, s);
    else if (ncols <= 16) launch_tile_cg<TYPE, 2>(w, x, y, n_in, n_out, ncols, s);
    else launch_tile_cg<TYPE, 4>(w, x, y, n_in, n_out, ncols, s);
}

// the one-tile path takes the shape: a tile per SM of the planning card (core::plan_sms), so a later stage on a smaller
// card takes the main card's path (the two paths round differently)
template<int TYPE>
bool one_ok(const void* w, int n_in, int n_out) {
    return ((uintptr_t) w & 15) == 0 && (n_in / 256) * Fmt<TYPE>::SB % 16 == 0 &&
           (n_out + 15) / 16 <= basalt::core::plan_sms() && one_smem_bytes<TYPE, 24, 2>(n_in) <= 99 * 1024;
}

template<int TYPE, int NW, int CG = 1>
void launch_one_cg(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s, int split_override = 0) {
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("dense_tc_one");
    if (!attr[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(dense_tc_one_kernel<TYPE, NW, CG>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024), "dense_tc_one");
        attr[dev].store(true, std::memory_order_release);
    }
    // the tiles split by rows over up to twice the SMs: fewer bytes a block, so the copies land sooner
    const int ntiles = (n_out + 15) / 16;
    int split = split_override > 0 ? split_override : 1;
    // (a one-column window keeps a block a tile: the split's extra blocks only cost it)
    if (split_override <= 0 && ncols > 1)
        while (split < 8 && ntiles * split * 2 <= 2 * sm_count()) split *= 2;
    launch_pdl(dense_tc_one_kernel<TYPE, NW, CG>, dim3((unsigned) (ntiles * split)), dim3(NW * 32),
               (size_t) one_smem_bytes<TYPE, NW, CG>(n_in), s, (const uint8_t*) w, (const uint8_t*) x, y, n_in, n_out,
               ncols, split);
}

template<int TYPE, int NW>
void launch_one(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s, int split_override = 0) {
    if (ncols <= 8) launch_one_cg<TYPE, NW, 1>(w, x, y, n_in, n_out, ncols, s, split_override);
    else launch_one_cg<TYPE, NW, 2>(w, x, y, n_in, n_out, ncols, s, split_override);
}

// The layout follows the shape alone (never the column count): where every 16-row tile has a block of its own and fits
// in shared memory, one bulk copy per row, issued before the grid dependency wait; else whole 16-row tiles where two
// fit in shared memory and the weights are 16-byte aligned; else 16-row tiles in 512-value chunks, and where those
// leave SMs idle, two warp groups per tile taking alternate 512-value halves of 1024.
template<int TYPE>
DenseTcLayout layout_of(const void* w, int n_in, int n_out) {
    if (one_ok<TYPE>(w, n_in, n_out)) return DenseTcLayout::one;
    if (TYPE == 21) return DenseTcLayout::none;   // IQ3_S takes only the one-tile path
    if (((uintptr_t) w & 15) == 0 && 2 * 16 * (n_in / 256) * Fmt<TYPE>::SB <= 90 * 1024) return DenseTcLayout::tile;
    return n_in % 1024 == 0 && (n_out + 15) / 16 < sm_count() ? DenseTcLayout::split2 : DenseTcLayout::split1;
}

template<int TYPE>
bool cg4_fits(const void* w, int n_in, int n_out) {
    const DenseTcLayout l = layout_of<TYPE>(w, n_in, n_out);
    if (l == DenseTcLayout::tile) return 128 + 8 * 16 * 32 * 4 + 2 * 16 * (n_in / 256) * Fmt<TYPE>::SB <= 99 * 1024;
    if (l == DenseTcLayout::split2) return smem_bytes<TYPE, 3, 1, 2, 4>() <= 99 * 1024;
    if (l == DenseTcLayout::split1) return smem_bytes<TYPE, 3, 1, 1, 4>() <= 99 * 1024;
    return false;
}

inline int dtc_step_for(int type, const void* w, int n_in, int n_out) {
    switch (type) {
        case 12: return cg4_fits<12>(w, n_in, n_out) ? 32 : 16;
        case 13: return cg4_fits<13>(w, n_in, n_out) ? 32 : 16;
        case 14: return cg4_fits<14>(w, n_in, n_out) ? 32 : 16;
        case 21: return cg4_fits<21>(w, n_in, n_out) ? 32 : 16;
        case 11: return cg4_fits<11>(w, n_in, n_out) ? 32 : 16;
        case 42: return cg4_fits<42>(w, n_in, n_out) ? 32 : 16;
        case 8: return cg4_fits<8>(w, n_in, n_out) ? 32 : 16;
        case kNativeI8Row: return cg4_fits<kNativeI8Row>(w, n_in, n_out) ? 32 : 16;
        default: return cg4_fits<23>(w, n_in, n_out) ? 32 : 16;
    }
}

template<int TYPE>
void launch(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const DenseTcLayout l = layout_of<TYPE>(w, n_in, n_out);
    if (l == DenseTcLayout::one) {
        launch_one<TYPE, 24>(w, x, y, n_in, n_out, ncols, s);
        return;
    }
    if constexpr (TYPE == 21) {
        basalt::log::error("basalt", "dense_tc: IQ3_S n_in %d n_out %d needs the one-tile path", n_in, n_out);
        std::exit(1);
    } else {
        if (l == DenseTcLayout::tile) launch_tile<TYPE>(w, x, y, n_in, n_out, ncols, s);
        else if (l == DenseTcLayout::split2) launch_s<TYPE, 3, 1, 2>(w, x, y, n_in, n_out, ncols, s);
        else launch_s<TYPE, 3, 1, 1>(w, x, y, n_in, n_out, ncols, s);
    }
}

// the wide int8-row launch (dense_tc_wide_nb_kernel) of one matrix (m1.n_out 0) or a pair; the tree as the shape takes
// it alone
template<int Q, int TREE, int NW>
void launch_wide_nb(PairMat m0, PairMat m1, const void* x, int n_in, int ncols, cudaStream_t s) {
    const int tb = 16 * (n_in + 16), pb = 0, nslot = 128 + 2 * tb <= 99 * 1024 ? 2 : 1;
    const int smem = 128 + pb + nslot * tb;
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("dense_tc_wide");
    if (!attr[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(dense_tc_wide_nb_kernel<Q, TREE, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024),
                     "dense_tc_wide");
        attr[dev].store(true, std::memory_order_release);
    }
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dense_tc_wide_nb_kernel<Q, TREE, NW>, NW * 32, smem);
    if (occ < 1) occ = 1;
    const int ntiles = (m0.n_out + 15) / 16 + (m1.n_out + 15) / 16;
    const int grid = ntiles < occ * sm_count() ? ntiles : occ * sm_count();
    launch_pdl(dense_tc_wide_nb_kernel<Q, TREE, NW>, dim3((unsigned) grid), dim3(NW * 32), (size_t) smem, s, m0, m1,
               (const uint8_t*) x, n_in, ncols, nslot);
}
template<int Q, int TREE, int NW>
void launch_wide(PairMat m0, PairMat m1, const void* x, int n_in, int ncols, cudaStream_t s) {
    const int tb = 16 * (n_in + 16), pb = NW * Q * 512, nslot = 2 * (128 + pb + tb + 1024) <= 100 * 1024 ? 1 : 128 + pb + 2 * tb <= 99 * 1024 ? 2 : 1;
    const int smem = 128 + pb + nslot * tb;
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("dense_tc_wide");
    if (!attr[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(dense_tc_wide_kernel<Q, TREE, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024),
                     "dense_tc_wide");
        attr[dev].store(true, std::memory_order_release);
    }
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dense_tc_wide_kernel<Q, TREE, NW>, NW * 32, smem);
    if (occ < 1) occ = 1;
    const int ntiles = (m0.n_out + 15) / 16 + (m1.n_out + 15) / 16;
    const int grid = ntiles < occ * sm_count() ? ntiles : occ * sm_count();
    launch_pdl(dense_tc_wide_kernel<Q, TREE, NW>, dim3((unsigned) grid), dim3(NW * 32), (size_t) smem, s, m0, m1,
               (const uint8_t*) x, n_in, ncols, nslot);
}
// whether two blocks (the partial sums' bytes pb, a weight tile) fit in a SM's shared memory: the narrower block then
// overlaps one block's barriers with the other's work
bool two_ctas(int pb, int n_in) { return 2 * (128 + pb + 16 * (n_in + 16) + 1024) <= 100 * 1024; }
// the int8-row form takes the wide launch past kMaxCols columns where its tile fits in shared memory
bool wide_ok(int type, const void* w, const void* x, int n_in) {
    return type == kNativeI8Row && n_in % 512 == 0 && 128 + 24 * 1024 + 16 * (n_in + 16) <= 99 * 1024 && ((uintptr_t) w & 15) == 0 &&
           ((uintptr_t) x & 3) == 0;
}
// one matrix: the tree of the layout launch<kNativeI8Row> picks for the shape
void launch_wide_one(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const PairMat m0{(const uint8_t*) w, y, kNativeI8Row, n_out}, m1{(const uint8_t*) w, y, kNativeI8Row, 0};
    if (one_ok<kNativeI8Row>(w, n_in, n_out)) return launch_wide_nb<6, kWideOne, 4>(m0, m1, x, n_in, ncols, s);   // (24 roles a warp: no shared-memory exchange)
    if (2 * 16 * (n_in / 256) * Fmt<kNativeI8Row>::SB <= 90 * 1024) return two_ctas(2 * 8 * 512, n_in) ? launch_wide<2, kWideTile, 8>(m0, m1, x, n_in, ncols, s)
                                                         : launch_wide<2, kWideTile, 16>(m0, m1, x, n_in, ncols, s);
    const bool few = (n_out + 15) / 16 < sm_count();
    if (n_in % 1024 == 0 && few) return launch_wide<2, kWideS2, 16>(m0, m1, x, n_in, ncols, s);
    launch_wide<1, kWideS1, 16>(m0, m1, x, n_in, ncols, s);
}

#endif
}  // namespace
#ifndef FZ_DEV_ONLY   // host side: another translation unit (the mid chain) takes only the device code

namespace {
bool ada_dense_tc_enabled() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static thread_local int known[64] = {};
    if (!known[dev]) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
        const char* value = std::getenv("BASALT_ADA_DENSE_TC");
        const bool disabled = value && value[0] == '0' && value[1] == '\0';
        known[dev] = major >= 9 || (major == 8 && minor == 9 && !disabled) ? 1 : -1;
    }
    return known[dev] == 1;
}
}  // namespace

bool dense_tc_supported(int t, int n_in) noexcept {
    if (!ada_dense_tc_enabled()) return false;
    return n_in > 0 && n_in % 512 == 0 &&
           (t == 12 || t == 13 || t == 14 || t == 23 || t == 11 || t == 42 || t == 8 || t == kNativeI8Row);
}

bool dense_tc_supported(int t, int n_in, int n_out, const void* w) noexcept {
    if (!ada_dense_tc_enabled()) return false;
    if (t == 21) return n_in > 0 && n_in % 512 == 0 && n_out > 0 && one_ok<21>(w, n_in, n_out);
    return dense_tc_supported(t, n_in);
}

bool dense_tc_type_on(int t) noexcept {
    if (!ada_dense_tc_enabled()) return false;
    if (t == kNativeI8Row) return true;
    constexpr int m = 255;   // Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_S, Q3_K, Q2_0, Q8_0
    return (m & (t == 12 ? 1 : t == 13 ? 2 : t == 14 ? 4 : t == 23 ? 8 : t == 21 ? 16 : t == 11 ? 32 : t == 42 ? 64 : t == 8 ? 128 : 0)) != 0;
}

DenseTcLayout dense_tc_layout(int type, int n_in, int n_out, const void* w) noexcept {
    if (!dense_tc_supported(type, n_in, n_out, w) || !dense_tc_type_on(type)) return DenseTcLayout::none;
    switch (type) {
        case 12: return layout_of<12>(w, n_in, n_out);
        case 13: return layout_of<13>(w, n_in, n_out);
        case 14: return layout_of<14>(w, n_in, n_out);
        case 21: return layout_of<21>(w, n_in, n_out);
        case 11: return layout_of<11>(w, n_in, n_out);
        case 42: return layout_of<42>(w, n_in, n_out);
        case 8: return layout_of<8>(w, n_in, n_out);
        default: return layout_of<23>(w, n_in, n_out);
    }
}

static void dense_tc_tile(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!dense_tc_supported(type, n_in, n_out, w) || ncols < 1 || ncols > kDtcMaxCols || n_out < 1 || ((uintptr_t) w & 3) != 0 ||
        ((uintptr_t) x & 3) != 0) {
        basalt::log::error("basalt", "dense_tc: type %d n_in %d n_out %d ncols %d not supported", type, n_in, n_out, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    switch (type) {
        case 12: launch<12>(w, x, y, n_in, n_out, ncols, s); break;
        case 13: launch<13>(w, x, y, n_in, n_out, ncols, s); break;
        case 14: launch<14>(w, x, y, n_in, n_out, ncols, s); break;
        case 21: launch<21>(w, x, y, n_in, n_out, ncols, s); break;
        case 11: launch<11>(w, x, y, n_in, n_out, ncols, s); break;
        case 42: launch<42>(w, x, y, n_in, n_out, ncols, s); break;
        case 8: launch<8>(w, x, y, n_in, n_out, ncols, s); break;
        case kNativeI8Row: launch<kNativeI8Row>(w, x, y, n_in, n_out, ncols, s); break;
        default: launch<23>(w, x, y, n_in, n_out, ncols, s); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "dense_tc: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

// A window of more columns than kDtcMaxCols runs in tiles of kDtcMaxCols columns, each column its own dots (the weights
// come from L2 after the first tile): a column's bits do not depend on its tile.
void dense_tc(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    // int8-row weights: every window width in dense_sk's tiles, so a row's bits do not depend on the window it is in
    if (type == kNativeI8Row && dense_sk_supported(n_in, ncols, n_out, 0, w, nullptr, x)) {
        dense_sk(w, y, n_out, nullptr, nullptr, 0, x, n_in, ncols, stream);
        return;
    }
    if (ncols > kMaxCols && wide_ok(type, w, x, n_in) && dense_tc_supported(type, n_in, n_out, w)) {
        launch_wide_one(w, x, y, n_in, n_out, ncols, (cudaStream_t) stream);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            basalt::log::error("basalt", "dense_tc wide: %s", cudaGetErrorString(e));
            std::exit(1);
        }
        return;
    }
    const size_t xrow = (size_t) (n_in / 32) * 36;   // a q8_1 row
    const int step = ncols > 16 ? dtc_step_for(type, w, n_in, n_out) : 16;
    for (int c0 = 0; c0 < std::max(ncols, 1); c0 += step)
        dense_tc_tile(type, w, (const uint8_t*) x + (size_t) c0 * xrow, y + (size_t) c0 * n_out, n_in, n_out,
                      std::min(step, ncols - c0), stream);
}

static void dense_tc_mid_out_tile(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!ada_dense_tc_enabled() || n_in <= 0 || n_in % 1024 != 0 || ncols < 1 || ncols > kDtcMaxCols || n_out < 1 ||
        ((uintptr_t) w & 15) != 0 || ((uintptr_t) x & 3) != 0) {
        basalt::log::error("basalt", "dense_tc_mid_out: type %d n_in %d n_out %d ncols %d not supported", type, n_in, n_out, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    if (type == 8) {
        launch_s<8, 3, 1, 2>(w, x, y, n_in, n_out, ncols, s);
    } else {
        switch (type) {
            case 12: launch_one<12, 24>(w, x, y, n_in, n_out, ncols, s, 1); break;
            case 13: launch_one<13, 24>(w, x, y, n_in, n_out, ncols, s, 1); break;
            case 14: launch_one<14, 24>(w, x, y, n_in, n_out, ncols, s, 1); break;
            case 21: launch_one<21, 24>(w, x, y, n_in, n_out, ncols, s, 1); break;
            case 11: launch_one<11, 24>(w, x, y, n_in, n_out, ncols, s, 1); break;
            case 42: launch_one<42, 24>(w, x, y, n_in, n_out, ncols, s, 1); break;
            case kNativeI8Row: launch_one<kNativeI8Row, 24>(w, x, y, n_in, n_out, ncols, s, 1); break;
            default: launch_one<23, 24>(w, x, y, n_in, n_out, ncols, s, 1); break;
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "dense_tc_mid_out: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void dense_tc_mid_out(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    const int step = 16;
    const size_t xrow = (size_t) (n_in / 32) * 36;
    for (int c0 = 0; c0 < std::max(ncols, 1); c0 += step)
        dense_tc_mid_out_tile(type, w, (const uint8_t*) x + (size_t) c0 * xrow, y + (size_t) c0 * n_out, n_in, n_out,
                              std::min(step, ncols - c0), stream);
}

bool dense_tc_pair_supported(int t0, int t1, int n_in) noexcept {
    if (!ada_dense_tc_enabled()) return false;
    auto ok = [&](int t) {
        return t == 12 || t == 13 || t == 14 || t == 21 || t == 23 || t == 11 || t == 42 || t == 8 || t == kNativeI8Row;
    };
    if (!ok(t0) || !ok(t1) || n_in <= 0 || n_in % 512 != 0) return false;
    const int tb = 16 * (n_in / 256) * std::max(sb_bytes_lq(t0), sb_bytes_lq(t1));
    return 128 + 8 * 16 * kMaxCols * 4 + 2048 + 2 * tb <= 99 * 1024;
}

static void dense_tc_pair_tile(int t0, const void* w0, float* y0, int n_out0, int t1, const void* w1, float* y1, int n_out1,
                               const void* x_q8_1, int n_in, int ncols, void* stream) {
    if (!dense_tc_pair_supported(t0, t1, n_in) || ncols < 1 || ncols > kDtcMaxCols || n_out0 < 1 || n_out1 < 1 ||
        ((uintptr_t) w0 & 15) != 0 || ((uintptr_t) w1 & 15) != 0 || ((uintptr_t) x_q8_1 & 3) != 0) {
        basalt::log::error("basalt", "dense_tc_pair: types %d/%d n_in %d not supported", t0, t1, n_in);
        std::exit(1);
    }
    const int mc = ncols <= 8 ? 8 : (ncols <= 16 ? 16 : 32);
    int smem = 128 + 8 * 16 * mc * 4 + 2048 + 2 * 16 * (n_in / 256) * std::max(sb_bytes_lq(t0), sb_bytes_lq(t1));
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("dense_tc_pair");
    if (!attr[dev].load(std::memory_order_acquire)) {
        // The type is spelled out because some front ends cannot deduce it from a braced list of these kernel
        // pointers. The instantiations in a fixed order.
        void (*const pair_kernels[])(PairMat, PairMat, const uint8_t*, int, int) = {
            dense_tc_pair_kernel<false, false, false, 1>, dense_tc_pair_kernel<true, false, false, 1>,
            dense_tc_pair_kernel<true, true, false, 1>, dense_tc_pair_kernel<false, false, true, 1>,
            dense_tc_pair_kernel<true, false, true, 1>, dense_tc_pair_kernel<true, true, true, 1>,
            dense_tc_pair_kernel<false, false, false, 2>, dense_tc_pair_kernel<false, false, true, 2>,
            dense_tc_pair_kernel<false, false, false, 4>};
        for (auto k : pair_kernels)
            opt_in_check(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024),
                         "dense_tc_pair");
        attr[dev].store(true, std::memory_order_release);
    }
    auto lq_type = [](int t) { return t == 11 || t == 42 || t == 8 || t == kNativeI8Row; };
    const bool lq = lq_type(t0) || lq_type(t1);
    // each warp's x fragments in registers across its tiles, and two warp-sum buffers where the block is alone on its
    // SM either way
    const bool xr = ncols <= 8 && (g_pair & 2) && n_in <= 3072;
    auto kern = !lq && ncols > 16 ? dense_tc_pair_kernel<false, false, false, 4>
              : ncols > 8  ? (lq ? dense_tc_pair_kernel<false, false, true, 2> : dense_tc_pair_kernel<false, false, false, 2>)
                           : lq ? (xr ? dense_tc_pair_kernel<true, false, true, 1> : dense_tc_pair_kernel<false, false, true, 1>)
                                : (xr ? dense_tc_pair_kernel<true, false, false, 1> : dense_tc_pair_kernel<false, false, false, 1>);
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 256, smem);
    if (ncols <= 8 && xr && (g_pair & 4) && occ == 1 && smem + 4096 <= 99 * 1024) {
        kern = lq ? dense_tc_pair_kernel<true, true, true, 1> : dense_tc_pair_kernel<true, true, false, 1>;
        smem += 4096;
    }
    if (occ < 1) occ = 1;
    const int ntiles = (n_out0 + 15) / 16 + (n_out1 + 15) / 16;
    const int grid = ntiles < occ * sm_count() ? ntiles : occ * sm_count();
    const PairMat m0{(const uint8_t*) w0, y0, t0, n_out0}, m1{(const uint8_t*) w1, y1, t1, n_out1};
    launch_pdl(kern, dim3((unsigned) grid), dim3(256), (size_t) smem, (cudaStream_t) stream, m0, m1,
               (const uint8_t*) x_q8_1, n_in, ncols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "dense_tc_pair: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void dense_tc_pair(int t0, const void* w0, float* y0, int n_out0, int t1, const void* w1, float* y1, int n_out1,
                   const void* x_q8_1, int n_in, int ncols, void* stream) {
    if (t0 == kNativeI8Row && t1 == kNativeI8Row && dense_sk_supported(n_in, ncols, n_out0, n_out1, w0, w1, x_q8_1)) {
        dense_sk(w0, y0, n_out0, w1, y1, n_out1, x_q8_1, n_in, ncols, stream);
        return;
    }
    if (ncols > kMaxCols && t0 == kNativeI8Row && t1 == kNativeI8Row && wide_ok(t0, w0, x_q8_1, n_in) &&
        wide_ok(t1, w1, x_q8_1, n_in) && dense_tc_pair_supported(t0, t1, n_in)) {
        const PairMat m0{(const uint8_t*) w0, y0, t0, n_out0}, m1{(const uint8_t*) w1, y1, t1, n_out1};
        if (two_ctas(2 * 8 * 512, n_in)) launch_wide<2, kWideTile, 8>(m0, m1, x_q8_1, n_in, ncols, (cudaStream_t) stream);
        else launch_wide<2, kWideTile, 16>(m0, m1, x_q8_1, n_in, ncols, (cudaStream_t) stream);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            basalt::log::error("basalt", "dense_tc_pair wide: %s", cudaGetErrorString(e));
            std::exit(1);
        }
        return;
    }
    auto lq_type = [](int t) { return t == 11 || t == 42 || t == 8 || t == kNativeI8Row; };
    const bool lq = lq_type(t0) || lq_type(t1);
    const int tb = 16 * (n_in / 256) * std::max(sb_bytes_lq(t0), sb_bytes_lq(t1));
    const int step = !lq && 128 + 8 * 16 * kDtcMaxCols * 4 + 2048 + 2 * tb <= 99 * 1024 ? kDtcMaxCols
                   : 128 + 8 * 16 * 16 * 4 + 2048 + 2 * tb <= 99 * 1024 ? 16 : kMaxCols;
    const size_t xrow = (size_t) (n_in / 32) * 36;
    for (int c0 = 0; c0 < std::max(ncols, 1); c0 += step)
        dense_tc_pair_tile(t0, w0, y0 + (size_t) c0 * n_out0, n_out0, t1, w1, y1 + (size_t) c0 * n_out1, n_out1,
                           (const uint8_t*) x_q8_1 + (size_t) c0 * xrow, n_in, std::min(step, ncols - c0), stream);
}

void dense_tc_l2_prefetch(const void* w, size_t bytes, void* stream) {
    if (((uintptr_t) w & 15) != 0 || bytes < 16) return;
    launch_pdl(dense_tc_l2_kernel, dim3(16), dim3(32), 0, (cudaStream_t) stream, (const uint8_t*) w, bytes);
}

int dense_tc_pair_mask() { return g_pair; }

int dense_tc_mask() { return 29; }   // DEC_DTC 1 | 4 | 8 | 16 (see src/core/verify/)

#endif
}  // namespace basalt::kernels
