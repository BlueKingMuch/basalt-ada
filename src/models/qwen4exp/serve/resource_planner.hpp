#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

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

struct DecodeQuantum {
    int windows = 0;
    double ring_tps = 0.0;
    double quantum_tps = 0.0;
};

inline DecodeQuantum decode_quantum(int active, int resident, int64_t remaining, double ring_ms,
                                     double step_ms, double swap_ms) {
    DecodeQuantum result;
    if (active <= resident || resident <= 0 || remaining < 1 || ring_ms <= 0.0 || step_ms <= 0.0) return result;
    result.ring_tps = 1000.0 * active / ring_ms;
    // The full remaining run is the horizon. Each waiting group gets an equal share of it.
    // Balance swap time per step against the accumulation of waiting time over that horizon.
    const int groups = (active + resident - 1) / resident;
    const double pause_share = (double) remaining / groups;
    const int windows = (int) std::min<double>((double) remaining,
        std::max(1.0, std::ceil(std::sqrt(swap_ms / step_ms * pause_share))));
    result.quantum_tps = 1000.0 * resident * windows / (step_ms * windows + swap_ms);
    if (result.quantum_tps > result.ring_tps) result.windows = windows;
    return result;
}

inline bool quantum_has_slot(const std::vector<int>& slots, int slot) {
    return std::find(slots.begin(), slots.end(), slot) != slots.end();
}

inline void quantum_refresh(const std::vector<int>& active, std::vector<int>& waiting, std::vector<int>& running) {
    const auto left = [&](int slot) { return !quantum_has_slot(active, slot); };
    std::erase_if(waiting, left);
    std::erase_if(running, left);
    for (int slot : active)
        if (!quantum_has_slot(waiting, slot) && !quantum_has_slot(running, slot)) waiting.push_back(slot);
}

inline void quantum_rotate(int width, std::vector<int>& waiting, std::vector<int>& running) {
    waiting.insert(waiting.end(), running.begin(), running.end());
    running.assign(waiting.begin(), waiting.begin() + width);
    waiting.erase(waiting.begin(), waiting.begin() + width);
}

}  // namespace basalt::models::qwen4exp::serve
