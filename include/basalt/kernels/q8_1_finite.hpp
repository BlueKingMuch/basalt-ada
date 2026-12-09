// include/basalt/kernels/q8_1_finite.hpp - the q8_1 activation block's scale and sum, kept finite.
//
// A q8_1 block stores its scale d = amax / 127 and the sum of its 32 raw activations as fp16. A sum past 65504 (one
// massive-activation dimension among 32 values is enough) rounds to inf, and d does past amax = 8.3M; the dot
// products then read inf * 0 = NaN, and a NaN in the residual ends as one token repeated.
// Clamped to the largest finite half, such a block gives an approximate product instead of NaN, and the values are held to the int8 range they then exceed. Every block that was finite before is stored bit for
// bit as before: values in (65504, 65520) round to 65504 anyway, and a finite block's |x / d| is at most 127. A NaN
// stays NaN (the comparisons are false for it), so DBG_NAN still sees one.
#pragma once

#include <cuda_fp16.h>

namespace basalt::kernels {

constexpr float kHalfMax = 65504.0f;

/// Bit-exact IEEE-754 round-to-nearest-even reciprocal (1.0f / x) without emitting nvcc's out-of-line
/// $__cuda_sm20_rcp_rn_f32_slowpath CALL.REL.NOINC subroutine in translation units compiled without fast-math.
__device__ __forceinline__ float q8_1_frcp_rn(const float x) {
#if defined(__CUDA_ARCH__)
    const unsigned ax = __float_as_uint(x) & 0x7fffffffu;
    if (ax >= 0x01800000u && ax < 0x7e800000u) {
        float y;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        const float e1 = __fmaf_rn(-x, y, 1.0f);
        const float q = __fmaf_rn(y, e1, y);
        const float e2 = __fmaf_rn(-x, q, 1.0f);
        return __fmaf_rn(y, e2, q);
    }
    if (ax == 0u || ax >= 0x7f800000u) {
        float y;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
    const float s = (ax < 0x01800000u) ? 16777216.0f : 5.9604644775390625e-8f;
    const float xs = __fmul_rn(x, s);
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(xs));
    const float e1 = __fmaf_rn(-xs, y, 1.0f);
    float q = __fmaf_rn(y, e1, y);
    const float e2 = __fmaf_rn(-xs, q, 1.0f);
    q = __fmaf_rn(y, e2, q);
    return __fmul_rn(q, s);
#else
    return 1.0f / x;
#endif
}

/// Bit-exact IEEE-754 round-to-nearest-even float division (Karp-Markstein) without emitting nvcc's out-of-line
/// $__cuda_sm3x_div_rn_noftz_f32_slowpath CALL.REL.NOINC subroutine in translation units compiled without fast-math.
__device__ __forceinline__ float q8_1_fdiv_rn(const float a, const float b) {
#if defined(__CUDA_ARCH__)
    const unsigned ua = __float_as_uint(a) & 0x7fffffffu;
    const unsigned ub = __float_as_uint(b) & 0x7fffffffu;
    if (ua >= 0x01800000u && ua < 0x7e000000u && ub >= 0x01800000u && ub < 0x7d800000u) {
        float y;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(b));
        const float e = __fmaf_rn(-b, y, 1.0f);
        y = __fmaf_rn(e, y, y);
        const float q = __fmul_rn(a, y);
        const float rem = __fmaf_rn(-b, q, a);
        return __fmaf_rn(y, rem, q);
    }
    if (ua == 0u || ub == 0u || ua >= 0x7f800000u || ub >= 0x7f800000u) {
        float r;
        asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
        return r;
    }
    const float sa = (ua < 0x01800000u) ? 16777216.0f : (ua > 0x7d800000u ? 0.00390625f : 1.0f);
    const float sa_inv = (ua < 0x01800000u) ? 5.9604644775390625e-8f : (ua > 0x7d800000u ? 256.0f : 1.0f);
    const float sb = (ub < 0x01800000u) ? 16777216.0f : (ub > 0x7d000000u ? 0.00390625f : 1.0f);
    const float as = __fmul_rn(a, sa), bs = __fmul_rn(b, sb);
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(bs));
    const float e = __fmaf_rn(-bs, y, 1.0f);
    y = __fmaf_rn(e, y, y);
    float q = __fmul_rn(as, y);
    const float rem = __fmaf_rn(-bs, q, as);
    q = __fmaf_rn(y, rem, q);
    return __fmul_rn(q, __fmul_rn(sa_inv, sb));
#else
    return a / b;
#endif
}

__device__ __forceinline__ float q8_1_finite(const float v) {
    return fabsf(v) > kHalfMax ? copysignf(kHalfMax, v) : v;
}

/// The block's quantized value of `xi` for the (finite) scale `d`; `amax` = 0 is an all-zero block.
__device__ __forceinline__ int8_t q8_1_quant(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(q8_1_fdiv_rn(xi, d));
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

__device__ __forceinline__ half2 q8_1_ds(const float d, const float sum) {
    return make_half2(__float2half(q8_1_finite(d)), __float2half(q8_1_finite(sum)));
}

}  // namespace basalt::kernels
