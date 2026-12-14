#include "basalt/core/plan/migration.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>

namespace basalt::core::plan {

void SessionDemand::reset(size_t layers, size_t experts, size_t k,
                          const std::vector<std::pair<int32_t, int32_t>>& order) {
    *this = {};
    if (!k || k > experts) return;
    experts_ = experts;
    k_ = k;
    rows_ = recurrence_ = (double) experts / k;
    population_.assign(layers * experts, 1);
    if (order.empty()) return;
    // The file carries ranks, not frequencies. Give one recurrence of
    // pseudo-counts per layer, with an unranked tail and no zero priors.
    std::vector<size_t> seen(layers);
    for (auto [l, e] : order) {
        if ((size_t) l >= layers || (size_t) e >= experts) continue;
        double& weight = population_[(size_t) l * experts + e];
        if (weight == 1) weight = 1 + (experts - seen[l]++) / recurrence_;
    }
    for (size_t l = 0; l < layers; ++l) {
        auto* p = population_.data() + l * experts;
        const double mean = std::accumulate(p, p + experts, 0.0) / experts;
        const double peak = *std::max_element(p, p + experts);
        const double scale = peak > mean ? std::min(1 / mean, (recurrence_ - 1) / (peak - mean)) : 0;
        for (size_t e = 0; e < experts; ++e) p[e] = 1 + (p[e] - mean) * scale;
    }
}

void SessionDemand::observe(Profile& slot, const std::vector<uint32_t>& counts, int64_t rows,
                            bool prompt, const std::vector<float>& suffix) {
    if (rows <= 0 || counts.size() != size() || !size()) return;
    if (slot.p.empty()) {
        slot.p.resize(size());
        for (size_t i = 0; i < size(); ++i) slot.p[i] = (float) (population_[i] / rows_);
        slot.mass = recurrence_;
    }
    double old = slot.mass, prior = 0, add = (double) rows;
    if (prompt) {
        // Limit inherited inertia even on a continuation of a long turn.
        const double keep = std::exp(-rows / recurrence_);
        old = std::min(old, recurrence_) * keep;
        add = recurrence_ * (1 - keep);
    } else {
        // Score the prediction before incorporating any of these rows.
        // A surprised prior falls back to one uniform recurrence. Feeding
        // the population back here could reintroduce the very same prompt.
        double got = 0, expected = 0;
        for (size_t i = 0; i < size(); ++i) {
            got += counts[i] * slot.p[i];
            expected += slot.p[i] * slot.p[i];
        }
        const double keep = expected > 0 ? std::min(1.0, got / (rows * expected)) : 0;
        old *= keep;
        prior = (1 - keep) * recurrence_;
    }
    slot.mass = old + prior + add;
    const float a = (float) (old / slot.mass), b = (float) (prior / (slot.mass * recurrence_));
    const float c = (float) (add / (rows * slot.mass));
    for (size_t i = 0; i < size(); ++i) {
        const float hits = suffix.empty() ? (float) counts[i] : suffix[i];
        slot.p[i] = a * slot.p[i] + b + c * hits;
        population_[i] += counts[i];
    }
    rows_ += rows;
}

void SessionDemand::predict(const std::vector<Active>& hot, Forecast& out) const {
    // Propagate variances through the product. This form also covers p=1
    // and never divides by a vanishing survival probability.
    out.hit.assign(size(), 0);
    out.variance.assign(size(), 0);
    for (const auto& [slot, rows] : hot) {
        if (rows <= 0) continue;
        const bool observed = slot && !slot->p.empty();
        const float inv = (float) (1 / ((observed ? slot->mass : recurrence_) + 1));
        for (size_t i = 0; i < size(); ++i) {
            const float p = observed ? slot->p[i] : (float) (population_[i] / rows_);
            const float miss = std::max(0.0f, 1 - p);
            float slope = 1, base = miss;
            for (int n = rows - 1; n; n >>= 1) {
                if (n & 1) slope *= base;
                base *= base;
            }
            const float survive = miss * slope;
            const float d = (1 - out.hit[i]) * rows * slope;
            out.variance[i] = survive * survive * out.variance[i] + d * d * p * miss * inv;
            out.hit[i] += (1 - out.hit[i]) * (1 - survive);
        }
    }
}

namespace {
constexpr uint32_t demand_version = 1;
constexpr size_t demand_header = sizeof(uint32_t) + sizeof(double);
constexpr double units = UINT16_MAX;
}  // namespace

size_t SessionDemand::bytes() const { return size() ? demand_header + size() * sizeof(uint16_t) : 0; }

void SessionDemand::save(const Profile& slot, uint8_t* dst) const {
    if (!size()) return;
    std::memcpy(dst, &demand_version, sizeof(demand_version));
    std::memcpy(dst + sizeof(demand_version), &slot.mass, sizeof(slot.mass));
    dst += demand_header;
    // Round cumulative probabilities to preserve exactly k * UINT16_MAX
    // units per layer, including across repeated checkpoint restores.
    for (size_t l = 0; l < size(); l += experts_) {
        double sum = 0;
        for (size_t i = l; i < l + experts_; ++i)
            sum += slot.p.empty() ? population_[i] / rows_ : slot.p[i];
        const double scale = units * k_ / sum;
        double carry = 0;
        for (size_t i = l; i < l + experts_; ++i) {
            carry += scale * (slot.p.empty() ? population_[i] / rows_ : slot.p[i]);
            const auto v = (uint16_t) std::clamp(std::round(carry), 0.0, units);
            std::memcpy(dst + i * sizeof(v), &v, sizeof(v));
            carry -= v;
        }
    }
}

bool SessionDemand::load(Profile& slot, const uint8_t* src, size_t len) const {
    if (!size() || len < bytes()) return false;
    uint32_t version;
    double mass;
    std::memcpy(&version, src, sizeof(version));
    std::memcpy(&mass, src + sizeof(version), sizeof(mass));
    if (version != demand_version || !std::isfinite(mass) || mass < 0) return false;
    src += demand_header;
    Profile copy;
    copy.mass = mass;
    copy.p.resize(size());
    for (size_t l = 0; l < size(); l += experts_) {
        uint64_t sum = 0;
        for (size_t i = l; i < l + experts_; ++i) {
            uint16_t v;
            std::memcpy(&v, src + i * sizeof(v), sizeof(v));
            copy.p[i] = (float) (v / units);
            sum += v;
        }
        if (sum != k_ * UINT16_MAX) return false;
    }
    slot = mass ? std::move(copy) : Profile{};
    return true;
}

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
                return lane.launch_ms + lane.interference_ms_per_byte * sizes_[c];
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
