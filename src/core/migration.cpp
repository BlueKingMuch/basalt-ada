#include "basalt/core/plan/migration.hpp"

#include <algorithm>
#include <cmath>
#include <map>

namespace basalt::core::plan {

void Migration::reset(const std::vector<size_t>& layer_bytes, size_t experts) {
    *this = {};
    for (size_t bytes : layer_bytes) {
        const auto it = std::find(sizes_.begin(), sizes_.end(), bytes);
        classes_.insert(classes_.end(), experts, it - sizes_.begin());
        if (it == sizes_.end()) sizes_.push_back(bytes);
    }
    evidence_.resize(classes_.size());
}

void Migration::profile(const std::vector<int32_t>& ranks, size_t slots) {
    coverage_ = predicted_ = trials_ = 0;
    for (auto& e : evidence_) e.profile = 0;
    if (!slots || slots >= ranks.size() || ranks.size() != evidence_.size()) return;
    for (size_t i = 0; i < ranks.size(); ++i) {
        const size_t rank = (size_t) ranks[i];
        if (rank >= slots) continue;
        // Probability that this slot outranks a uniform draw from the
        // entire profile. Preserve its order even when both ranks are idle.
        evidence_[i].profile = (float) (ranks.size() - rank) / ranks.size();
        coverage_ += 1;
    }
    coverage_ /= ranks.size();
}

void Migration::prompt(const std::vector<uint32_t>& hist, int64_t tokens) {
    if (tokens <= 0 || hist.size() != evidence_.size()) return;
    // At most one observation of prior weight. Never evidence of recurrence.
    for (size_t i = 0; i < hist.size(); ++i) evidence_[i].prior = (float) hist[i] / tokens;
}

void Migration::observe(const std::vector<float>& before, const std::vector<float>& after, double retain) {
    if (before.size() != evidence_.size() || after.size() != evidence_.size()) return;
    const float r = (float) (retain * retain);  // each fold sees every other window
    if (validation_) {
        weight_ = weight_ * r + 1;
        squares_ = squares_ * r * r + 1;
        for (size_t i = 0; i < after.size(); ++i)
            evidence_[i].check = evidence_[i].check * r + (after[i] > before[i]);
    } else {
        size_t active = 0, profiled = 0;
        for (size_t i = 0; i < after.size(); ++i) {
            auto& e = evidence_[i];
            const bool hit = after[i] > before[i];
            e.rank = e.rank * r + hit;
            e.prior *= r;
            active += hit;
            profiled += hit && e.profile > 0;
        }
        predicted_ = r * predicted_ + profiled;
        trials_ = r * trials_ + active;
    }
    validation_ = !validation_;
}

namespace {
struct Budget {
    std::vector<double> free;
    std::vector<int> limit;
    std::map<size_t, double> shared;
    const std::vector<Migration::Lane>& lanes;

    explicit Budget(const Migration::Window& w) : lanes(w.lanes) {
        for (const auto& lane : lanes) {
            const double bytes = lane.bytes_ms * (lane.cycle_ms > 0 ? lane.cycle_ms : w.cover_ms);
            free.push_back(bytes - lane.occupied_bytes);
            limit.push_back(lane.limit);
            shared[lane.root] = std::max(shared[lane.root], bytes);
        }
        for (const auto& lane : lanes) shared[lane.root] -= lane.occupied_bytes;
    }

    // Peer promotions also need the peer link for the displaced primary
    // expert. The two directions of an exclusive eviction run serially.
    double room(int from, int to, size_t bytes) const {
        const auto available = [&](int i) {
            double n = std::min(free[i], shared.at(lanes[i].root)) / bytes;
            if (i && lanes[i].exclusive) n /= 2;
            return limit[i] < 0 ? n : std::min(n, (double) limit[i]);
        };
        double n = available(to);
        if (from != Migration::host) {
            n = std::min(n, available(from));
            if (lanes[from].root == lanes[to].root)
                n = std::min(n, shared.at(lanes[to].root) / bytes / (lanes[from].exclusive ? 3 : 2));
        }
        return std::max(0.0, n);
    }

    void spend(int i, size_t bytes) {
        const double traffic = i && lanes[i].exclusive ? 2.0 * bytes : bytes;
        free[i] -= traffic;
        shared[lanes[i].root] -= traffic;
        if (limit[i] > 0) --limit[i];
    }
};

struct Route {
    size_t format;
    int from, to;
    double gain, fee;   // ms per unit probability and ms per exchange
    double value() const { return gain - fee; }
};
}  // namespace

std::vector<Migration::Move> Migration::select(const Window& w, const std::vector<int>& location) const {
    std::vector<Move> moves;
    if (!weight_ || w.cover_ms <= 0 || w.useful_windows <= 0 || location.size() != evidence_.size()) return moves;
    Budget budget(w);
    std::vector<Route> routes;
    for (size_t c = 0; c < sizes_.size(); ++c) {
        if (!sizes_[c]) continue;
        const auto add = [&](int from, int to, double price) {
            if (price <= 0 || budget.room(from, to, sizes_[c]) < 1) return;
            const auto cost = [&](int i) {
                const auto& lane = w.lanes[i];
                return lane.launch_ms + lane.interference_ms_per_byte * sizes_[c];
            };
            const double fee = cost(to) + (from == host ? 0 : cost(from));
            if (price * w.useful_windows > fee)
                routes.push_back({c, from, to, price * w.useful_windows, fee});
        };
        for (int i = 0; i < (int) w.lanes.size(); ++i) {
            add(host, i, w.host_per_hit_ms - w.lanes[i].tail_per_hit_ms);
            if (i) add(i, 0, w.lanes[i].tail_per_hit_ms);
        }
    }
    if (routes.empty()) return moves;
    // Rank once per size class and direction. Spend on the most valuable
    // paths first, then re-pair the remaining slots on independent paths.
    std::stable_sort(routes.begin(), routes.end(), [&](const Route& a, const Route& b) {
        return a.value() / sizes_[a.format] > b.value() / sizes_[b.format];
    });
    std::vector<uint8_t> taken(location.size());
    struct Entry { float score; size_t id; };
    std::vector<Entry> hot, cold;
    hot.reserve(location.size());
    cold.reserve(location.size());
    // Use the fraction of misses avoided versus a uniform placement.
    // The ranking fold alone determines this prior. A stale profile cannot
    // manufacture evidence of recurrence on the validation fold.
    const float trust = trials_ && coverage_ < 1
        ? (float) (std::max(0.0, predicted_ / trials_ - coverage_) / (1 - coverage_)) : 0;
    const double inv_n = squares_ / (weight_ * weight_);
    for (const auto& path : routes) {
        const size_t bytes = sizes_[path.format];
        const double room = budget.room(path.from, path.to, bytes);
        if (room < 1) continue;
        hot.clear();
        cold.clear();
        for (size_t i = 0; i < location.size(); ++i) {
            if (taken[i] || classes_[i] != path.format) continue;
            const auto& e = evidence_[i];
            const float score = e.rank + e.prior + trust * e.profile;
            if (location[i] == path.from && e.rank > 0) hot.push_back({score, i});
            if (location[i] == path.to) cold.push_back({score, i});
        }
        const size_t n = (size_t) std::min(room, (double) std::min(hot.size(), cold.size()));
        if (!n) continue;
        std::partial_sort(hot.begin(), hot.begin() + n, hot.end(), [](auto a, auto b) {
            return a.score != b.score ? a.score > b.score : a.id < b.id;
        });
        std::partial_sort(cold.begin(), cold.begin() + n, cold.end(), [](auto a, auto b) {
            return a.score != b.score ? a.score < b.score : a.id < b.id;
        });

        // Select the prefix on held-out windows. Include zeros and losing
        // pairs in its uncertainty: filtering them first would turn random
        // scans into apparent wins. The variance penalty grows with the
        // choice set. No balance carries over from a failed proposal.
        const double penalty = 2 * std::log1p((double) hot.size() * routes.size());
        const auto prob = [&](size_t i) { return std::min(1.0, evidence_[i].check / weight_); };
        double sum = 0, variance = 0, best = 0;
        size_t count = 0;
        for (size_t j = 0; j < n && hot[j].score > cold[j].score; ++j) {
            const double a = prob(hot[j].id), b = prob(cold[j].id);
            sum += (a - b) * path.gain - path.fee;
            // A single validation sample has no empirical variance.
            // Use the Bernoulli posterior variance with a uniform prior.
            const auto uncertainty = [&](double p) {
                const double mean = (p + inv_n) / (1 + 2 * inv_n);
                return mean * (1 - mean) / (1 + 3 * inv_n);
            };
            variance += uncertainty(a) + uncertainty(b);
            const double net = sum - path.gain * std::sqrt(penalty * variance * inv_n);
            if (net > best) { count = j + 1; best = net; }
        }
        for (size_t j = 0; j < count; ++j) {
            const size_t in = hot[j].id, out = cold[j].id;
            const double net = (prob(in) - prob(out)) * path.gain - path.fee;
            if (net <= 0) continue;
            moves.push_back({in, out, path.from, path.to, net});
            taken[in] = taken[out] = 1;
            budget.spend(path.to, bytes);
            if (path.from != host) budget.spend(path.from, bytes);
        }
    }
    return moves;
}

}  // namespace basalt::core::plan
