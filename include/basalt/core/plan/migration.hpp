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
        // Exposed time per byte of an exchange that takes the place of the
        // serving path's own host memory reads.
        double host_ms_per_byte = 0;
    };
    // Every exchange reads or writes the host memory that also serves the
    // expert reads of the CPU. host_bytes_ms is the joint rate of that
    // memory, host_busy_bytes_ms what the serving path moves through it
    // while its pool works and host_duty the share of the time it does.
    // With no joint rate measured every byte takes the place of one.
    struct Window {
        double cover_ms = 0, useful_windows = 0, host_per_hit_ms = 0;
        std::vector<Lane> lanes;
        double host_bytes_ms = 0, host_busy_bytes_ms = 0, host_duty = 0;
    };
    struct Move {
        size_t in, out;
        int from, to;
        double net_ms;
    };

    // Flattened expert indices. Each route is a Bernoulli event per
    // window, regardless of how many rows selected the same expert.
    void reset(const std::vector<size_t>& layer_bytes, size_t experts);
    void prompt(const std::vector<uint32_t>& hist, int64_t tokens);
    void observe(const std::vector<float>& before, const std::vector<float>& after,
                 double retain, double reuse_retain);
    // Mark only published primary evictions. Location and both independent
    // observations are checked again before any peer transfer.
    void evicted(size_t i) { evidence_[i].evicted = evidence_[i].reuse.rank > 0; }
    uint64_t confirmed_victims() const { return confirmed_victims_; }
    std::vector<Move> select(const Window& window, const std::vector<int>& location,
                             const std::vector<int32_t>& primary_slots = {});

private:
    struct Probability { float rank = 0, check = 0; };
    struct Evidence {
        Probability current, reuse;
        float prompt = 0;
        bool evicted = false;
    };
    struct Samples {
        double mass = 0, squares = 0;
        double update(double retain);
    };
    struct History {
        Samples rank, check;
        double previous = 1;
        double update(bool validation, double retain);
    };
    std::vector<Evidence> evidence_;
    std::vector<size_t> classes_, sizes_;
    History current_, reuse_;
    uint64_t confirmed_victims_ = 0;
    bool validation_ = false;
};

}  // namespace basalt::core::plan
