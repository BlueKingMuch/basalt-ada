// src/models/inkling2/kernels/vq4.cuh - `--kv k8v4`'s value rows (kernels.hpp): the 128-point Walsh-Hadamard rotation of a
// head held by one warp (four values a lane, value 4 lane + u in register u), the 4-bit rounding of a rotated head row and
// the reads of its codes. Shared by the decode and the prompt preparation and attention.
#pragma once

#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>

#include <cstdint>

namespace basalt::models::inkling2::vq4 {

static_assert(kHeadDim == 128 && kVq4HeadBytes == 72, "a head row of four blocks of 32 and 64 code bytes");

// x H of a warp's head: the in-register index bits 0 and 1, then the lane bits 2 .. 6, scaled by 1/sqrt(128) at the end
// (orthonormal, so the transform is its own inverse)
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float p = __shfl_xor_sync(0xffffffffu, v[u], h);
            v[u] = (lane & h) ? p - v[u] : v[u] + p;
        }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) v[u] = __fmul_rn(v[u], kHadamard128);
}

// The rotated head row of a warp's four values a lane into `row` (kVq4HeadBytes, 8-byte aligned): lanes 8b .. 8b + 7 hold
// block b. ggml's q4_0 rounding: d = (the value of largest magnitude, ties to the larger value in every lane) / -8,
// code = clamp(trunc(x / d + 8.5), 0, 15); the scale is kept in fp16.
__device__ __forceinline__ void store_row(uint8_t* row, int lane, const float (&in)[4]) {
    float v[4] = {in[0], in[1], in[2], in[3]};
    fwht128(v, lane);
    float amax = fabsf(v[0]), mval = v[0];
#pragma unroll
    for (int u = 1; u < 4; ++u) {
        const float a = fabsf(v[u]);
        if (a > amax || (a == amax && v[u] > mval)) {
            amax = a;
            mval = v[u];
        }
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o);
        const float m = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && m > mval)) {
            amax = a;
            mval = m;
        }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    uint32_t q[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int c = __float2int_rz(__fmaf_rn(v[u], id, 8.5f));
        q[u] = (uint32_t) (c < 0 ? 0 : (c > 15 ? 15 : c));
    }
    *reinterpret_cast<uint16_t*>(row + 8 + 2 * lane) = (uint16_t) (q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12));
    if ((lane & 7) == 0) reinterpret_cast<__half*>(row)[lane >> 3] = __float2half_rn(d);
}

// Values col .. col + 15 of a head row (col a multiple of 16) as fp32.
__device__ __forceinline__ void load16(const uint8_t* row, int col, float (&f)[16]) {
    const float d = __half2float(reinterpret_cast<const __half*>(row)[col >> 5]);
    const uint2 c = *reinterpret_cast<const uint2*>(row + 8 + (col >> 1));
    const uint32_t w[2] = {c.x, c.y};
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) f[8 * i + j] = (float) ((int) ((w[i] >> (4 * j)) & 15u) - 8) * d;
}

}  // namespace basalt::models::inkling2::vq4
