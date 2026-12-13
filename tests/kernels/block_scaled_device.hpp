// These tests link a single architecture-specific block-scaled prefill image.
#pragma once

#include <cuda_runtime.h>

#include <cstdio>

namespace basalt::test {

inline int block_scaled_device(int* devices = nullptr) {
    int count = 0;
    const auto rc = cudaGetDeviceCount(&count);
    if (rc == cudaErrorNoDevice || (rc == cudaSuccess && count == 0)) return 77;
    int device = 0;
    cudaDeviceProp props{};
    if (rc != cudaSuccess || cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&props, device) != cudaSuccess) return 1;
    if (devices != nullptr) *devices = count;
    const int cc = props.major * 10 + props.minor;
    if (cc == BASALT_TEST_IMAGE_CC) return 0;
    std::printf("block-scaled prefill requires sm_%da, device is sm_%d\n", BASALT_TEST_IMAGE_CC, cc);
    return 77;
}

}  // namespace basalt::test
