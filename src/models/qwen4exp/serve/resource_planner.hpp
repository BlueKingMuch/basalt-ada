#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

inline double equilibrium_pcie_fraction(double misses, double cpu_ms, double pcie_ms, double other_bus_ms) {
    if (misses <= 0.0 || cpu_ms <= 0.0 || pcie_ms <= 0.0) return 0.0;
    return std::clamp((misses * cpu_ms - other_bus_ms) / (misses * (cpu_ms + pcie_ms)), 0.0, 1.0);
}

inline bool gdn_promotion_pays(double transfer_ms, double expert_ms, int64_t remaining, double copy_ms) {
    return (transfer_ms - expert_ms) * remaining > copy_ms;
}

inline bool draft_pays(double kept, double window_ms, double expert_ms, double plain_tokens_per_ms) {
    return window_ms > 0.0 && kept > (window_ms + expert_ms) * plain_tokens_per_ms;
}

}  // namespace basalt::models::qwen4exp::serve
