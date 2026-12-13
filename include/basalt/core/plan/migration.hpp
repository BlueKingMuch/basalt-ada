#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core::plan {

// Index 0 is the primary card. Each peer has a separate service price,
// transfer budget and refill cost. Negative indices never name a device.
struct Migration {
    static constexpr int host = -1, busy = -2;
    struct Lane {
        size_t root = 0;
        double bytes_ms = 0, occupied_bytes = 0, tail_per_hit_ms = 0;
        double launch_ms = 0, interference_ms_per_byte = 0;
        // Only an explicit user limit can further reduce the physical budget.
        int limit = -1;
        bool exclusive = false;
        // A separate peer link can refill throughout the primary's
        // eviction, refill and publication, up to the next decision.
        double cycle_ms = 0;
    };
    struct Window {
        double cover_ms = 0, useful_windows = 0, host_per_hit_ms = 0;
        std::vector<Lane> lanes;
    };
    struct Move {
        size_t in, out;
        int from, to;
        double net_ms;
    };

    // Flattened expert indices. Each route is a Bernoulli event per
    // window, regardless of how many rows selected the same expert.
    void reset(const std::vector<size_t>& layer_bytes, size_t experts);
    // A profile may inform rank only while it predicts live routing.
    void profile(const std::vector<int32_t>& ranks, size_t slots);
    void prompt(const std::vector<uint32_t>& hist, int64_t tokens);
    void observe(const std::vector<float>& before, const std::vector<float>& after, double retain);
    std::vector<Move> select(const Window& window, const std::vector<int>& location) const;

private:
    struct Evidence { float rank = 0, check = 0, prior = 0, profile = 0; };
    std::vector<Evidence> evidence_;
    std::vector<size_t> classes_, sizes_;
    double weight_ = 0, squares_ = 0;
    double coverage_ = 0, predicted_ = 0, trials_ = 0;
    bool validation_ = false;
};

}  // namespace basalt::core::plan
