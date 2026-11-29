// include/basalt/kernels/global_ptr.cuh - pointers the compiler keeps in the global state space.
//
// A load or store through a pointer whose state space the compiler cannot see (an address read out of a table, a select
// of two pointers, a pointer read from a struct the kernel copied to its stack) is a generic one: PTX ld / st without
// .global, SASS LD / ST instead of LDG / STG. A generic access may alias the kernel's shared memory, so the compiler keeps
// it in order with the shared stores and barriers around it; in the MMQ expert product that halved the speed of the Q8_0
// products (2026-11-24). CUDA 13.2, 13.3 and 13.4 behave alike here.
//
// Both helpers take the number as an address of the global window (cvta.global), which the compiler then places there;
// it costs no instruction (a global address is the same number in the generic space) and keeps a null pointer null.
// Use them only for pointers into global memory: a shared or local address would be read as a global one.
// (__builtin_assume(__isGlobal(p)) works too, but makes a null pointer undefined behaviour.)
// `ptx_generic.py`, `ptx_generic_origins.py` and `sass_survey.py` in the measurements count such accesses in a build.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace basalt::kernels {

/// The device address `a` (a table entry, an integer parameter, a word read from shared memory) as a pointer into
/// global memory.
template <class T>
__device__ __forceinline__ T* global_at(unsigned long long a) {
    return static_cast<T*>(__cvta_global_to_generic(static_cast<size_t>(a)));
}

/// `p`, which points into global memory (or is null), kept there: after a select between pointers, a pointer read from
/// a struct the compiler copied to the stack, or a load it cannot place.
template <class T>
__device__ __forceinline__ T* global_ptr(T* p) {
    return global_at<T>(reinterpret_cast<unsigned long long>(p));
}

}  // namespace basalt::kernels
