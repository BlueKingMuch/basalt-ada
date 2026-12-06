#pragma once

#include <string>

namespace basalt::models::qwen4exp::cli {

// Batch windows (several slots' rows in one window) run on INT8 or K8V5 K/V (resident or streamed), or on resident FP16
// and resident compact formats (K8V4, Q4_0, NVFP4) with segment attention. Streamed compact/FP16 formats without segment
// attention take turns on the verifier's solo windows.
inline bool kv_has_batch_kernels(const std::string& kv, int kv_resident) {
    if (kv == "int8" || kv == "k8v5") return true;
    if (kv_resident != 0) return false;
    return kv == "fp16" || kv == "k8v4" || kv == "q4_0" || kv == "nvfp4";
}

}  // namespace basalt::models::qwen4exp::cli
