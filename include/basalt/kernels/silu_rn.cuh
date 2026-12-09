// include/basalt/kernels/silu_rn.cuh - bit-exact IEEE-754 round-to-nearest-even SiLU and Sigmoid without out-of-line
// $__cuda_sm3x_div_rn_noftz_f32_slowpath / $__cuda_sm20_rcp_rn_f32_slowpath ABI calls in non-fast-math translation units.
#pragma once

#include <cmath>

namespace basalt::kernels {

/// Bit-exact IEEE-754 RN `1.0f / (1.0f + __expf(-v))` exploiting `d = 1 + __expf(-v) >= 1.0f`.
__device__ __forceinline__ float sigmoid_expf_rn(const float v) {
#if defined(__CUDA_ARCH__)
    const float d = 1.0f + __expf(-v);
    if (__builtin_expect(d < 8.507059173e37f, 1)) {
        float y;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(d));
        const float e1 = __fmaf_rn(-d, y, 1.0f);
        const float q = __fmaf_rn(y, e1, y);
        const float e2 = __fmaf_rn(-d, q, 1.0f);
        return __fmaf_rn(y, e2, q);
    }
    if (!(d <= 3.402823466e38f)) {
        float y;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(d));
        return y;
    }
    const float ds = __fmul_rn(d, 0.0625f);
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(ds));
    const float e1 = __fmaf_rn(-ds, y, 1.0f);
    const float q = __fmaf_rn(y, e1, y);
    const float e2 = __fmaf_rn(-ds, q, 1.0f);
    return __fmul_rn(__fmaf_rn(y, e2, q), 0.0625f);
#else
    return 1.0f / (1.0f + std::exp(-v));
#endif
}

/// Bit-exact IEEE-754 RN `x / (1.0f + __expf(-x))` exploiting `d = 1 + __expf(-x) >= 1.0f`.
__device__ __forceinline__ float silu_expf_rn(const float x) {
#if defined(__CUDA_ARCH__)
    const float d = 1.0f + __expf(-x);
    if (__builtin_expect(x > -85.0f && x < 8.507059173e37f && x != 0.0f, 1)) {
        float y;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(d));
        const float e = __fmaf_rn(-d, y, 1.0f);
        y = __fmaf_rn(e, y, y);
        const float q = __fmul_rn(x, y);
        const float rem = __fmaf_rn(-d, q, x);
        return __fmaf_rn(y, rem, q);
    }
    if (!(x == x)) return x + x;
    if (x == 0.0f || x >= 8.507059173e37f) return x;
    if (!(d <= 3.402823466e38f)) return !(x >= -3.402823466e38f) ? (x - x) : -0.0f;
    const float xs = __fmul_rn(x, 0.00390625f);
    const float ds = __fmul_rn(d, 0.00390625f);
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(ds));
    const float e = __fmaf_rn(-ds, y, 1.0f);
    y = __fmaf_rn(e, y, y);
    const float q = __fmul_rn(xs, y);
    const float rem = __fmaf_rn(-ds, q, xs);
    return __fmaf_rn(y, rem, q);
#else
    return x / (1.0f + std::exp(-x));
#endif
}

}  // namespace basalt::kernels
