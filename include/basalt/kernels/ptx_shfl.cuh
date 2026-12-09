#pragma once

#include <cstdint>

// Inline-PTX warp-shuffle helpers matching <sm_30_intrinsics.hpp> semantics while
// guaranteeing inlining without out-of-line ABI calls ($__cuda_sm70_shflsync_*_p)
// or caller stack-frame setup in high-register kernels under CUDA 13+.

static __device__ __forceinline__ unsigned int ptx_shfl_xor_sync(unsigned int mask, unsigned int var, int lane_mask,
                                                                 int width = 32) {
#if defined(__CUDA_ARCH__)
    unsigned int ret;
    const unsigned int c = ((32u - static_cast<unsigned int>(width)) << 8) | 0x1fu;
    if (__builtin_constant_p(mask) && mask == 0xffffffffu) {
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, %3, 0xffffffff;"
                     : "=r"(ret)
                     : "r"(var), "r"(static_cast<unsigned int>(lane_mask)), "r"(c));
    } else {
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, %3, %4;"
                     : "=r"(ret)
                     : "r"(var), "r"(static_cast<unsigned int>(lane_mask)), "r"(c), "r"(mask));
    }
    return ret;
#else
    return __shfl_xor_sync(mask, var, lane_mask, width);
#endif
}

static __device__ __forceinline__ int ptx_shfl_xor_sync(unsigned int mask, int var, int lane_mask, int width = 32) {
    return static_cast<int>(ptx_shfl_xor_sync(mask, static_cast<unsigned int>(var), lane_mask, width));
}

static __device__ __forceinline__ float ptx_shfl_xor_sync(unsigned int mask, float var, int lane_mask, int width = 32) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(ptx_shfl_xor_sync(mask, __float_as_uint(var), lane_mask, width));
#else
    return __shfl_xor_sync(mask, var, lane_mask, width);
#endif
}

static __device__ __forceinline__ unsigned int ptx_shfl_up_sync(unsigned int mask, unsigned int var, unsigned int delta,
                                                                int width = 32) {
#if defined(__CUDA_ARCH__)
    unsigned int ret;
    const unsigned int c = (32u - static_cast<unsigned int>(width)) << 8;
    if (__builtin_constant_p(mask) && mask == 0xffffffffu) {
        asm volatile("shfl.sync.up.b32 %0, %1, %2, %3, 0xffffffff;"
                     : "=r"(ret)
                     : "r"(var), "r"(delta), "r"(c));
    } else {
        asm volatile("shfl.sync.up.b32 %0, %1, %2, %3, %4;"
                     : "=r"(ret)
                     : "r"(var), "r"(delta), "r"(c), "r"(mask));
    }
    return ret;
#else
    return __shfl_up_sync(mask, var, delta, width);
#endif
}

static __device__ __forceinline__ int ptx_shfl_up_sync(unsigned int mask, int var, unsigned int delta, int width = 32) {
    return static_cast<int>(ptx_shfl_up_sync(mask, static_cast<unsigned int>(var), delta, width));
}

static __device__ __forceinline__ float ptx_shfl_up_sync(unsigned int mask, float var, unsigned int delta,
                                                         int width = 32) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(ptx_shfl_up_sync(mask, __float_as_uint(var), delta, width));
#else
    return __shfl_up_sync(mask, var, delta, width);
#endif
}

static __device__ __forceinline__ unsigned int ptx_shfl_down_sync(unsigned int mask, unsigned int var,
                                                                  unsigned int delta, int width = 32) {
#if defined(__CUDA_ARCH__)
    unsigned int ret;
    const unsigned int c = ((32u - static_cast<unsigned int>(width)) << 8) | 0x1fu;
    if (__builtin_constant_p(mask) && mask == 0xffffffffu) {
        asm volatile("shfl.sync.down.b32 %0, %1, %2, %3, 0xffffffff;"
                     : "=r"(ret)
                     : "r"(var), "r"(delta), "r"(c));
    } else {
        asm volatile("shfl.sync.down.b32 %0, %1, %2, %3, %4;"
                     : "=r"(ret)
                     : "r"(var), "r"(delta), "r"(c), "r"(mask));
    }
    return ret;
#else
    return __shfl_down_sync(mask, var, delta, width);
#endif
}

static __device__ __forceinline__ int ptx_shfl_down_sync(unsigned int mask, int var, unsigned int delta,
                                                         int width = 32) {
    return static_cast<int>(ptx_shfl_down_sync(mask, static_cast<unsigned int>(var), delta, width));
}

static __device__ __forceinline__ float ptx_shfl_down_sync(unsigned int mask, float var, unsigned int delta,
                                                           int width = 32) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(ptx_shfl_down_sync(mask, __float_as_uint(var), delta, width));
#else
    return __shfl_down_sync(mask, var, delta, width);
#endif
}

static __device__ __forceinline__ unsigned int ptx_shfl_sync(unsigned int mask, unsigned int var, int src_lane,
                                                             int width = 32) {
#if defined(__CUDA_ARCH__)
    unsigned int ret;
    const unsigned int c = ((32u - static_cast<unsigned int>(width)) << 8) | 0x1fu;
    if (__builtin_constant_p(mask) && mask == 0xffffffffu) {
        asm volatile("shfl.sync.idx.b32 %0, %1, %2, %3, 0xffffffff;"
                     : "=r"(ret)
                     : "r"(var), "r"(static_cast<unsigned int>(src_lane)), "r"(c));
    } else {
        asm volatile("shfl.sync.idx.b32 %0, %1, %2, %3, %4;"
                     : "=r"(ret)
                     : "r"(var), "r"(static_cast<unsigned int>(src_lane)), "r"(c), "r"(mask));
    }
    return ret;
#else
    return __shfl_sync(mask, var, src_lane, width);
#endif
}

static __device__ __forceinline__ int ptx_shfl_sync(unsigned int mask, int var, int src_lane, int width = 32) {
    return static_cast<int>(ptx_shfl_sync(mask, static_cast<unsigned int>(var), src_lane, width));
}

static __device__ __forceinline__ float ptx_shfl_sync(unsigned int mask, float var, int src_lane, int width = 32) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(ptx_shfl_sync(mask, __float_as_uint(var), src_lane, width));
#else
    return __shfl_sync(mask, var, src_lane, width);
#endif
}

static __device__ __forceinline__ unsigned int ptx_ballot_sync(unsigned int mask, int pred) {
#if defined(__CUDA_ARCH__)
    unsigned int ret;
    if (__builtin_constant_p(mask) && mask == 0xffffffffu) {
        asm volatile("{\n\t"
                     ".reg .pred %%p;\n\t"
                     "setp.ne.b32 %%p, %1, 0;\n\t"
                     "vote.sync.ballot.b32 %0, %%p, 0xffffffff;\n\t"
                     "}"
                     : "=r"(ret)
                     : "r"(pred));
    } else {
        asm volatile("{\n\t"
                     ".reg .pred %%p;\n\t"
                     "setp.ne.b32 %%p, %1, 0;\n\t"
                     "vote.sync.ballot.b32 %0, %%p, %2;\n\t"
                     "}"
                     : "=r"(ret)
                     : "r"(pred), "r"(mask));
    }
    return ret;
#else
    return __ballot_sync(mask, pred);
#endif
}

static __device__ __forceinline__ int ptx_all_sync(unsigned int mask, int pred) {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 800
    if (__builtin_constant_p(mask) && mask == 0xffffffffu) {
        unsigned int ret;
        const unsigned int b = pred != 0 ? 1u : 0u;
        asm volatile("redux.sync.and.b32 %0, %1, 0xffffffff;" : "=r"(ret) : "r"(b));
        return static_cast<int>(ret);
    }
#endif
    int ret;
    asm volatile("{\n\t"
                 ".reg .pred %%p, %%q;\n\t"
                 "setp.ne.b32 %%p, %1, 0;\n\t"
                 "vote.sync.all.pred %%q, %%p, %2;\n\t"
                 "selp.b32 %0, 1, 0, %%q;\n\t"
                 "}"
                 : "=r"(ret)
                 : "r"(pred), "r"(mask));
    return ret;
#else
    return __all_sync(mask, pred);
#endif
}

static __device__ __forceinline__ int ptx_any_sync(unsigned int mask, int pred) {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 800
    if (__builtin_constant_p(mask) && mask == 0xffffffffu) {
        unsigned int ret;
        const unsigned int b = pred != 0 ? 1u : 0u;
        asm volatile("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(ret) : "r"(b));
        return static_cast<int>(ret);
    }
#endif
    int ret;
    asm volatile("{\n\t"
                 ".reg .pred %%p, %%q;\n\t"
                 "setp.ne.b32 %%p, %1, 0;\n\t"
                 "vote.sync.any.pred %%q, %%p, %2;\n\t"
                 "selp.b32 %0, 1, 0, %%q;\n\t"
                 "}"
                 : "=r"(ret)
                 : "r"(pred), "r"(mask));
    return ret;
#else
    return __any_sync(mask, pred);
#endif
}

static __device__ __forceinline__ void ptx_syncwarp(unsigned int mask = 0xffffffffu) {
#if defined(__CUDA_ARCH__)
    if (__builtin_constant_p(mask) && mask == 0xffffffffu) {
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    } else {
        asm volatile("bar.warp.sync %0;" ::"r"(mask) : "memory");
    }
#else
    __syncwarp(mask);
#endif
}

static __device__ __forceinline__ unsigned int ptx_uniform_u32(unsigned int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned int u;
    asm("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(u) : "r"(v));
    return u;
#else
    return v;
#endif
}

static __device__ __forceinline__ int ptx_uniform_i32(int v) {
    return static_cast<int>(ptx_uniform_u32(static_cast<unsigned int>(v)));
}
