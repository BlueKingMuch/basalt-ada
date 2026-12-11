// include/basalt/kernels/narrow_bf16.cuh - FP8 E4M3 and FP4 E2M1 codes as bf16x2 for a kernel's mma operands.  Device
// code only (no kernel): include from a .cu.
//
// Every E4M3 and E2M1 value is exact in bf16.  `cvt.rn.bf16x2.e4m3x2` and `cvt.rn.bf16x2.e2m1x2` (one instruction
// each) need PTX ISA 9.2, CUDA 13.2: the ptxas of CUDA 13.0 and 13.1 rejects them.  There the codes go to f16x2
// (`cvt.rn.f16x2.*`, also exact) and each half widens through f32 to bf16, which gives the same bits, NaNs included.
// tests/kernels/narrow_bf16_parity.cu compares the two ways on every input.
#pragma once

#include <cuda_runtime.h>

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define BASALT_CVT_BF16X2_NARROW 1
#else
#define BASALT_CVT_BF16X2_NARROW 0
#endif

// Ada (sm_89) converts E4M3 in hardware only to f16x2 and has no E2M1 conversion (sm_100a / sm_120a) and no bf16 mul
// (sm_90): there the E2M1 codes index their exact f16 bits, and a bf16 product is an fma with -0. Both
// give the bits of the instructions they replace.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
#define BASALT_NARROW_SOFT 1
#else
#define BASALT_NARROW_SOFT 0
#endif

namespace basalt::kernels {

/// f16x2 as bf16x2, for values bf16 holds exactly (each half through f32)
__device__ __forceinline__ unsigned f16x2_bf16x2(unsigned f) {
    unsigned h;
    asm("{\n"
        ".reg .f16 l, u;\n"
        ".reg .f32 a, b;\n"
        "mov.b32 {l, u}, %1;\n"
        "cvt.f32.f16 a, l;\n"
        "cvt.f32.f16 b, u;\n"
        "cvt.rn.bf16x2.f32 %0, b, a;\n"
        "}\n"
        : "=r"(h)
        : "r"(f));
    return h;
}

/// Two E4M3 bytes (low byte first) converted exactly to f16.
__device__ __forceinline__ unsigned e4m3x2_f16x2(unsigned x) {
    unsigned d;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(d) : "h"((unsigned short) x));
    return d;
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 through f16x2
__device__ __forceinline__ unsigned e4m3x2_bf16x2_via_f16(unsigned x) {
    return f16x2_bf16x2(e4m3x2_f16x2(x));
}

/// The high bytes of the eight f16 magnitudes of E2M1. Their low bytes are all zero.
__device__ __forceinline__ void e2m1x8_f16x2_soft(unsigned w, unsigned (&f)[4]) {
    const unsigned low = 0x3e3c3800u, high = 0x46444240u;
    const unsigned signs_lo = __byte_perm(w << 4, w, 0x5140);
    const unsigned signs_hi = __byte_perm(w << 4, w, 0x7362);
    const unsigned lo = __byte_perm(low, high, w & 0x7777) | (signs_lo & 0x80808080u);
    const unsigned hi = __byte_perm(low, high, (w >> 16) & 0x7777) | (signs_hi & 0x80808080u);
    f[0] = __byte_perm(0, lo, 0x5040);
    f[1] = __byte_perm(0, lo, 0x7060);
    f[2] = __byte_perm(0, hi, 0x5040);
    f[3] = __byte_perm(0, hi, 0x7060);
}

/// bf16x2 a * b (exact products only: the codes times their scales)
__device__ __forceinline__ unsigned bf16x2_mul_exact(unsigned a, unsigned b) {
    unsigned d;
#if BASALT_NARROW_SOFT
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
#else
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
#endif
    return d;
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 through f16x2
__device__ __forceinline__ void e2m1x8_bf16x2_via_f16(unsigned w, unsigned (&h)[4]) {
    unsigned f[4];
#if BASALT_NARROW_SOFT
    // The bf16 compatibility route expands each magnitude through a scaled half.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned b = w >> (8 * i);
        const unsigned p = ((b & 0x7u) << 9) | ((b & 0x8u) << 12) | ((b & 0x70u) << 21) | ((b & 0x80u) << 24);
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(f[i]) : "r"(p), "r"(0x74007400u));
    }
#else
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
        : "r"(w));
#endif
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = f16x2_bf16x2(f[i]);
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 (exact)
__device__ __forceinline__ unsigned e4m3x2_bf16x2(unsigned x) {
#if BASALT_CVT_BF16X2_NARROW && !BASALT_NARROW_SOFT
    unsigned h;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(v));
    return h;
#else
    return e4m3x2_bf16x2_via_f16(x);
#endif
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 times the bf16x2 scale sc (exact:
/// a code times a UE4M3 scale has at most five significant bits)
__device__ __forceinline__ void e2m1x8_bf16x2_scaled(unsigned w, unsigned sc, unsigned (&h)[4]) {
#if BASALT_CVT_BF16X2_NARROW && !BASALT_NARROW_SOFT
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 t3, b3;\n"
        "mul.rn.bf16x2 %0, t0, %5;\n"
        "mul.rn.bf16x2 %1, t1, %5;\n"
        "mul.rn.bf16x2 %2, t2, %5;\n"
        "mul.rn.bf16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w), "r"(sc));
#else
    unsigned t[4];
    e2m1x8_bf16x2_via_f16(w, t);
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = bf16x2_mul_exact(t[i], sc);
#endif
}

}  // namespace basalt::kernels
