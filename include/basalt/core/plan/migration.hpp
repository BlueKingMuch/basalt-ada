#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::core::plan {

// Inclusion probabilities per routing row. Each layer sums to the router's
// top-k. A profile belongs to one prefix, independent of its physical slot.
class SessionDemand {
public:
    struct Profile {
        std::vector<float> p;
        double mass = 0;
    };
    struct Active { const Profile* profile; int rows; };
    struct Forecast {
        std::vector<float> hit, variance;
    };

    void reset(size_t layers, size_t experts, size_t k,
               const std::vector<std::pair<int32_t, int32_t>>& order = {});
    size_t size() const { return population_.size(); }
    double recurrence() const { return recurrence_; }
    // A long prompt supplies the exponentially weighted suffix separately.
    // The population always sees all actual routes, in token units.
    void observe(Profile& slot, const std::vector<uint32_t>& counts, int64_t rows, bool prompt,
                 const std::vector<float>& suffix = {});
    void predict(const std::vector<Active>& hot, Forecast& out) const;
    size_t bytes() const;
    void save(const Profile& slot, uint8_t* dst) const;
    bool load(Profile& slot, const uint8_t* src, size_t bytes) const;

private:
    size_t experts_ = 0, k_ = 0;
    double recurrence_ = 0, rows_ = 0;
    std::vector<double> population_;
};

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
