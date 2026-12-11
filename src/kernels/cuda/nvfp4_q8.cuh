#pragma once
// The grouped kernels' exact NVFP4 sub-block product and q8_1 activation block. The quantizer
// follows llama.cpp's ggml CUDA quantizer (MIT, see THIRD_PARTY_LICENSES).

#include "basalt/kernels/ptx_shfl.cuh"
#include "basalt/kernels/q8_1_finite.hpp"

#define GGML_COMMON_DECL_CUDA
#include "basalt/ggml/ggml_common.h"

namespace basalt::kernels {
namespace {

// NVFP4's UE4M3 sub-block scale as ggml decodes it (half the value, kvalues_fp4 being doubled; 0 and 0x7F as 0, bit 7
// ignored), built from its bits: exact, and the same float as the CPU tier's nvfp4_scale.
__device__ __forceinline__ float nvfp4_scale_dev(uint32_t x) {
    const uint32_t v = x & 0x7F;
    const uint32_t e = v >> 3, m = v & 7;
    const float r = e == 0 ? (float) m * (1.0f / 1024.0f) : __uint_as_float(((e + 119) << 23) | (m << 20));
    return v == 0x7F ? 0.0f : r;   // v == 0 gives 0 above
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t nvfp4_frag_s8(const block_nvfp4* b, int iqs, int t) {
    const uint32_t q4 = reinterpret_cast<const uint32_t*>(b->qs)[2 * iqs + (t & 1)];
    const uint32_t nibs = (t & 2) ? ((q4 >> 4) & 0x0F0F0F0Fu) : (q4 & 0x0F0F0F0Fu);
    const uint32_t sel = (nibs & 0x0Fu) | ((nibs >> 4) & 0xF0u) | ((nibs >> 8) & 0xF00u) | ((nibs >> 12) & 0xF000u);
    const uint32_t lo = __byte_perm(0x03020100u, 0x0c080604u, sel);
    const uint32_t hi = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
    return __byte_perm(lo, hi, 0x3210u | ((sel & 0x8888u) >> 1));
}

__device__ __forceinline__ void mma_s8_k16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}
#endif

// value i of a q8_1 row set (the warp holds block i / 32, lane = i % 32)
template<bool Q5_DOWN = false>
__device__ __forceinline__ void q8_1_store(const float xi, block_q8_1* __restrict__ y, const long long i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, ptx_shfl_xor_sync(0xffffffffu, amax, o));
        if constexpr (!Q5_DOWN) sum += ptx_shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(q8_1_fdiv_rn(amax, 127.0f));   // q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if constexpr (Q5_DOWN) {
        const int sumq = __reduce_add_sync(0xffffffffu, (int) q);
        if (iqs == 0) y[ib].ds = __halves2half2(__float2half(d), __short_as_half((short) sumq));
    } else if (iqs == 0) y[ib].ds = q8_1_ds(d, sum);
}

}  // namespace
}  // namespace basalt::kernels
