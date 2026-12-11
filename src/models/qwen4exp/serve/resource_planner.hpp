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

struct PrefillCost {
    double fixed_ms;
    double token_ms;

    double ms(int64_t rows) const { return fixed_ms + rows * token_ms; }
};

inline bool verify_read_pays(int64_t rows, int segment, double verify_ms, PrefillCost prefill) {
    return rows > 0 && segment > 0 && verify_ms > 0.0 &&
           (1 + (rows - 1) / segment) * verify_ms <= prefill.ms(rows);
}

// Fit elapsed chunk time against its rows. An observed single width cannot distinguish
// fixed cost from marginal cost. Use the resident bandwidth floor to anchor that fit.
struct PrefillTiming {
    double rows = 0.0;
    double elapsed = 0.0;
    double row_variance = 0.0;
    double covariance = 0.0;

    void observe(double chunk_rows, double ms) {
        if (chunk_rows <= 0.0 || ms <= 0.0) return;
        const double weight = rows > 0.0 ? 0.125 : 1.0;
        const double dx = chunk_rows - rows;
        const double dy = ms - elapsed;
        row_variance = (1.0 - weight) * (row_variance + weight * dx * dx);
        covariance = (1.0 - weight) * (covariance + weight * dx * dy);
        rows += weight * dx;
        elapsed += weight * dy;
    }

    PrefillCost estimate(PrefillCost prior, double fixed_floor_ms = 0.0) const {
        if (rows == 0.0) return prior;
        // An affine model learned over very similar sizes should stay close to the physical slope.
        constexpr double grid_variance = 256.0 * 256.0;
        const double slope = (covariance + grid_variance * prior.token_ms) / (row_variance + grid_variance);
        if (fixed_floor_ms > 0.0) {
            const double fitted_fixed_ms = std::max(fixed_floor_ms, elapsed - rows * slope);
            const double confidence = row_variance / (row_variance + grid_variance);
            const double fixed_ms = std::lerp(prior.fixed_ms, fitted_fixed_ms, confidence);
            return {fixed_ms, elapsed > fixed_ms ? (elapsed - fixed_ms) / rows : prior.token_ms};
        }
        const double token_ms = std::clamp(slope, std::min(prior.token_ms, elapsed / rows), elapsed / rows);
        return {std::max(0.0, elapsed - rows * token_ms), token_ms};
    }
};

// A pause of duration t adds t/2 of mean wait to the arrivals during the pause. Their rate is
// slots/decode_ms. Include that accumulated wait and the request's own elapsed time per token.
inline double interleaved_prefill_price(int64_t rows, int active, double decode_ms, PrefillCost cost) {
    const double ms = cost.ms(rows);
    return ms * (1.0 + active * ms / (2.0 * decode_ms)) / rows;
}

template <class Price>
int64_t interleaved_prefill_rows(int64_t rows, int64_t cap, Price&& price) {
    int64_t best = 256;
    double best_price = INFINITY;
    for (int64_t chunk = 256; chunk <= cap && chunk - 256 < rows; chunk += 256) {
        const double candidate = price(std::min(rows, chunk));
        if (candidate < best_price) {
            best = chunk;
            best_price = candidate;
        }
    }
    return best;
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
