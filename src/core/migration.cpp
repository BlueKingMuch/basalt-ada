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

void Migration::prompt(const std::vector<uint32_t>& hist, int64_t tokens) {
    if (tokens <= 0 || hist.size() != evidence_.size()) return;
    // Prompt probabilities are per token. They only break equal ranks,
    // never contribute to window probabilities or validation.
    for (size_t i = 0; i < hist.size(); ++i)
        evidence_[i].prompt = std::min(1.0f, (float) hist[i] / tokens);
}

double Migration::Samples::update(double retain) {
    mass = mass * retain + 1;
    squares = squares * retain * retain + 1;
    return 1 / mass;
}

double Migration::History::update(bool validation, double retain) {
    // Each fold sees every other window, potentially of different widths.
    const double r = previous * retain;
    previous = retain;
    return (validation ? check : rank).update(r);
}

void Migration::observe(const std::vector<float>& before, const std::vector<float>& after,
                        double retain, double reuse_retain) {
    if (before.size() != evidence_.size() || after.size() != evidence_.size()) return;
    const float current = (float) current_.update(validation_, retain);
    const float reuse = (float) reuse_.update(validation_, reuse_retain);
    // Normalized, exponentially weighted means of Bernoulli observations.
    // The sample mass affects only the update rate and uncertainty.
    const auto sample = validation_ ? &Probability::check : &Probability::rank;
    for (size_t i = 0; i < after.size(); ++i) {
        const float hit = after[i] > before[i];
        auto& e = evidence_[i];
        float& p = e.current.*sample;
        float& q = e.reuse.*sample;
        p += current * (hit - p);
        q += reuse * (hit - q);
    }
    validation_ = !validation_;
}

namespace {
struct Budget {
    std::vector<double> free;
    std::vector<int> limit;
    std::map<size_t, double> shared;
    const Migration::Window& window;
    const std::vector<Migration::Lane>& lanes;

    explicit Budget(const Migration::Window& w) : window(w), lanes(w.lanes) {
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

    // A lane copies at its link rate. The host memory carries that beside
    // the serving path only up to the rate its pool leaves free, so the
    // shadow free of interference is the smaller of the link's and the
    // memory's. The share of a lane's bytes past it displaces pool reads,
    // for the part of the time the pool works.
    double displaced(int i) const {
        double over = 1;
        if (window.host_bytes_ms > 0 && lanes[i].bytes_ms > 0)
            over = std::clamp((window.host_busy_bytes_ms + lanes[i].bytes_ms - window.host_bytes_ms) / lanes[i].bytes_ms,
                              0.0, 1.0);
        return std::clamp(window.host_duty, 0.0, 1.0) * over;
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
    bool victim;
    double value() const { return gain - fee; }
};
}  // namespace

std::vector<Migration::Move> Migration::select(const Window& w, const std::vector<int>& location,
                                               const std::vector<int32_t>& primary_slots) {
    std::vector<Move> moves;
    if (!current_.check.mass || w.cover_ms <= 0 || w.useful_windows <= 0 || location.size() != evidence_.size()) return moves;
    bool evicted = false;
    for (size_t i = 0; i < location.size(); ++i) {
        if (location[i] > 0 && evidence_[i].evicted) ++confirmed_victims_;
        if (location[i] >= 0) evidence_[i].evicted = false;
        evicted |= evidence_[i].evicted;
    }
    Budget budget(w);
    std::vector<Route> routes;
    for (size_t c = 0; c < sizes_.size(); ++c) {
        if (!sizes_[c]) continue;
        const auto add = [&](int from, int to, double price) {
            if (price <= 0 || budget.room(from, to, sizes_[c]) < 1) return;
            const auto cost = [&](int i) {
                const auto& lane = w.lanes[i];
                return lane.launch_ms +
                       (lane.interference_ms_per_byte + budget.displaced(i) * lane.host_ms_per_byte) * sizes_[c];
            };
            const double fee = cost(to) + (from == host ? 0 : cost(from));
            const double gain = price * w.useful_windows;
            if (gain <= fee) return;
            // Give displaced primary experts first access to the peer's
            // budget at the same price. Idle victims cannot pass validation.
            if (evicted && to > 0) routes.push_back({c, from, to, gain, fee, true});
            routes.push_back({c, from, to, gain, fee, false});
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
    struct Entry { float probability, prompt; size_t id; };
    std::vector<Entry> hot, cold;
    hot.reserve(location.size());
    cold.reserve(location.size());
    for (const auto& path : routes) {
        const size_t bytes = sizes_[path.format];
        const double room = budget.room(path.from, path.to, bytes);
        if (room < 1) continue;
        // Peer slots retain a longer working set. Both sides of an
        // exchange use the same observation period and probability unit.
        const auto period = path.to ? &Evidence::reuse : &Evidence::current;
        const auto& samples = (path.to ? reuse_ : current_).check;
        const double inv_n = samples.squares / (samples.mass * samples.mass);
        hot.clear();
        cold.clear();
        for (size_t i = 0; i < location.size(); ++i) {
            if (taken[i] || classes_[i] != path.format) continue;
            const auto& e = evidence_[i];
            const float p = (e.*period).rank;
            if (location[i] == path.from && p > 0 && (!path.to || path.victim == e.evicted))
                hot.push_back({p, e.prompt, i});
            if (location[i] == path.to) cold.push_back({p, e.prompt, i});
        }
        const size_t n = (size_t) std::min(room, (double) std::min(hot.size(), cold.size()));
        if (!n) continue;
        std::partial_sort(hot.begin(), hot.begin() + n, hot.end(), [](auto a, auto b) {
            if (a.probability != b.probability) return a.probability > b.probability;
            return a.prompt != b.prompt ? a.prompt > b.prompt : a.id < b.id;
        });
        // Identical unseen probabilities should not empty entire layers
        // in index order. Follow physical slot order only for exact ties.
        const bool primary = !path.to && primary_slots.size() == location.size();
        std::partial_sort(cold.begin(), cold.begin() + n, cold.end(), [&](auto a, auto b) {
            if (a.probability != b.probability) return a.probability < b.probability;
            if (a.prompt != b.prompt) return a.prompt < b.prompt;
            if (primary && !a.probability) return primary_slots[a.id] > primary_slots[b.id];
            return a.id < b.id;
        });

        // Select the prefix on held-out windows. Include zeros and losing
        // pairs in its uncertainty: filtering them first would turn random
        // scans into apparent wins. The variance penalty grows with the
        // choice set. No balance carries over from a failed proposal.
        const double penalty = 2 * std::log1p((double) hot.size() * routes.size());
        const auto prob = [&](size_t i) { return (double) (evidence_[i].*period).check; };
        double sum = 0, variance = 0, best = 0;
        size_t count = 0;
        for (size_t j = 0; j < n && hot[j].probability > cold[j].probability; ++j) {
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
