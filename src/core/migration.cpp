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
                            bool prompt, int64_t rem_tokens, const std::vector<float>& suffix) {
    if (rows <= 0 || counts.size() != size() || !size()) return;
    if (slot.p.empty()) {
        slot.p.resize(size());
        for (size_t i = 0; i < size(); ++i) slot.p[i] = (float) (population_[i] / rows_);
        slot.mass = recurrence_;
        slot.prior = (float) recurrence_;
    }
    double old = slot.mass, prior = 0, add = (double) rows;
    if (prompt) {
        // Limit inherited inertia even on a continuation of a long turn.
        const double keep = std::exp(-rows / recurrence_);
        old = std::min(old, recurrence_) * keep;
        add = recurrence_ * (1 - keep);
    } else {
        // Count only surprise beyond the sampling noise of the score
        // sum(count * p). A deterministic prediction has zero variance.
        double got = 0, squared = 0, routed = 0, predicted = 0, variance = 0;
        for (size_t i = 0; i < size(); ++i) {
            const double p = slot.p[i];
            got += counts[i] * p;
            routed += counts[i];
            predicted += p;
            squared += p * p;
            variance += p * p * p * std::max(0.0, 1 - p);
        }
        const double mean = predicted ? routed * squared / predicted : 0;
        const double margin = std::sqrt(2 * std::log1p(old) * rows * variance);
        old *= mean ? std::clamp((got + margin) / mean, 0.0, 1.0) : 0;
        // Beyond the geometric horizon the update is a row-weighted
        // moving average. Only refill missing evidence after a shift.
        const double horizon = std::sqrt(recurrence_ * std::max(recurrence_, (double) rem_tokens));
        old = std::min(old, std::max(0.0, horizon - add));
        prior = std::max(0.0, recurrence_ - (old + add));
    }
    slot.prior = (float) (slot.prior * (old / slot.mass) + prior);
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

void SessionDemand::Prompt::add(const std::vector<uint32_t>& all, const std::vector<uint32_t>& last,
                                int64_t n, int64_t tail) {
    counts.resize(all.size());
    suffix.resize(all.size());
    for (size_t i = 0; i < all.size(); ++i) {
        counts[i] += all[i];
        if (tail) suffix[i] += last[i];
    }
    rows += n;
    recent += tail;
}

void SessionDemand::finish_prompt(Profile& slot, Prompt& part) {
    if (!part.rows) return;
    // Integrate over two intervals of the whole part. Rounding or
    // weighting an image and the surrounding text separately would let
    // the number of prefill calls change an otherwise identical prefix.
    std::vector<float> weighted;
    const auto rows = part.rows, recent = part.recent;
    if (recent && recent < rows) {
        const double share = std::expm1(-recent / recurrence_) / std::expm1(-rows / recurrence_);
        weighted.resize(size());
        for (size_t i = 0; i < size(); ++i)
            weighted[i] = (float) (rows * (share * part.suffix[i] / recent +
                                           (1 - share) * (part.counts[i] - part.suffix[i]) / (rows - recent)));
    }
    observe(slot, part.counts, rows, true, 0, weighted);
    part = {};
}

namespace {
float power(float base, int n) {
    float result = 1;
    for (; n > 0; n >>= 1) {
        if (n & 1) result *= base;
        base *= base;
    }
    return result;
}
}  // namespace

void SessionDemand::predict(const std::vector<Active>& hot, Forecast& out) const {
    // Propagate variances through the product. This form also covers p=1
    // and never divides by a vanishing survival probability.
    out.hit.assign(size(), 0);
    out.variance.assign(size(), 0);
    for (const auto& [slot, rows] : hot) {
        if (rows <= 0) continue;
        const bool observed = slot && !slot->p.empty();
        // The fixed population pseudo-counts contribute to the mean but
        // have no sampling variance conditional on the prior. One new row
        // is the predictive unit, including at the end of a prompt.
        const double mass = observed ? slot->mass : recurrence_;
        const double fixed = observed ? slot->prior : recurrence_;
        const float inv = (float) ((1 - fixed / (mass + 1)) / (mass + 1));
        for (size_t i = 0; i < size(); ++i) {
            const float p = observed ? slot->p[i] : (float) (population_[i] / rows_);
            const float miss = std::max(0.0f, 1 - p);
            const float slope = power(miss, rows - 1);
            const float survive = miss * slope;
            const float d = (1 - out.hit[i]) * rows * slope;
            out.variance[i] = survive * survive * out.variance[i] + d * d * p * miss * inv;
            out.hit[i] += (1 - out.hit[i]) * (1 - survive);
        }
    }
}

namespace {
constexpr uint32_t demand_version = 1;
constexpr size_t demand_header = sizeof(uint32_t) + sizeof(double) + sizeof(float);
constexpr double units = UINT16_MAX;
}  // namespace

size_t SessionDemand::bytes() const { return size() ? demand_header + size() * sizeof(uint16_t) : 0; }

void SessionDemand::save(const Profile& slot, uint8_t* dst) const {
    if (!size()) return;
    std::memcpy(dst, &demand_version, sizeof(demand_version));
    std::memcpy(dst + sizeof(demand_version), &slot.mass, sizeof(slot.mass));
    std::memcpy(dst + sizeof(demand_version) + sizeof(slot.mass), &slot.prior, sizeof(slot.prior));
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
    Profile copy;
    std::memcpy(&copy.prior, src + sizeof(version) + sizeof(mass), sizeof(copy.prior));
    if (!(copy.prior >= 0 && copy.prior <= (float) mass)) return false;
    src += demand_header;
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
    experts_ = experts;
    for (size_t bytes : layer_bytes) {
        const auto it = std::find(sizes_.begin(), sizes_.end(), bytes);
        classes_.insert(classes_.end(), experts, it - sizes_.begin());
        if (it == sizes_.end()) sizes_.push_back(bytes);
    }
    evicted_.resize(classes_.size());
}

void Migration::finish_parked(double total, double peak, int rows, const std::vector<float>& recent) {
    if (total <= 0) {
        parked = recent;
        return;
    }
    // A longer queue splits one returning session's weight among more
    // prefixes. Recency and a returning prefix can refer to the same hit.
    const float scale = (float) (peak / total);
    for (size_t i = 0; i < parked.size(); ++i) {
        const float miss = std::max(0.0f, 1 - parked[i] * scale);
        parked[i] = std::max(1 - power(miss, rows), i < recent.size() ? recent[i] : 0.0f);
    }
}

void Migration::price_wake(Window& w, const std::vector<int>& location, double memory_bytes_ms, bool exchange) const {
    if (w.lanes.empty() || location.size() != classes_.size() || forecast.hit.size() != location.size()) return;
    // The preceding window can be fully covered even when the restored
    // working set needs more host traffic than fits under its own work.
    auto& main = w.lanes.front();
    if (main.bytes_ms > 0) {
        double core_bytes = 0, host_bytes = 0, misses = 0;
        for (size_t i = 0; i < location.size(); ++i) {
            const double p = forecast.hit[i], bytes = p * sizes_[classes_[i]];
            core_bytes += bytes;
            if (location[i] == host) {
                host_bytes += bytes;
                misses += p;
            }
        }
        const double cover = std::max(w.cover_ms, memory_bytes_ms > 0 ? core_bytes / memory_bytes_ms : 0);
        const double uncovered = std::max(0.0, host_bytes / main.bytes_ms - cover);
        if (misses > 0) w.host_per_hit_ms = std::max(w.host_per_hit_ms, uncovered / misses);
    }
    // Keep the budget at one observed window. Pinned one-way copies
    // overlap the read. Only a return trip serializes both directions.
    for (size_t i = 0; i < w.lanes.size(); ++i) {
        auto& lane = w.lanes[i];
        lane.cycle_ms = 0;
        if (lane.bytes_ms <= 0 || !(i ? lane.exclusive : exchange)) continue;
        lane.interference_ms_per_byte += 2 / lane.bytes_ms;
        if (!i) {
            lane.bytes_ms /= 2;
            lane.occupied_bytes /= 2;
        }
    }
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

struct Background {
    double count = 0, sum = 0, squares = 0, noise = 0;

    void update(double p, double variance, int sign = 1) {
        count += sign;
        sum += sign * p;
        squares += sign * p * p;
        noise += sign * variance;
    }

    bool dispersed() const {
        return count > 1 && count * squares - sum * sum > (count - 1) * noise;
    }
};

struct Route {
    size_t format;
    int from, to;
    double gain, fee, exposure;   // ms per hit, ms per exchange, fraction at risk until refill
    bool victim;
    double value() const { return gain - fee; }
};
}  // namespace

std::vector<Migration::Move> Migration::select(const Window& w, const std::vector<int>& location,
                                               const std::vector<int32_t>& primary_slots) {
    std::vector<Move> moves;
    if (location.empty() || location.size() != classes_.size() || forecast.hit.size() != location.size() ||
        forecast.variance.size() != location.size() || w.cover_ms <= 0 || w.useful_windows <= 0) return moves;
    bool evicted = false;
    Background population;
    std::vector<double> mean(location.size() / experts_);
    for (size_t layer = 0; layer < mean.size(); ++layer) {
        const size_t start = layer * experts_;
        for (size_t i = start; i < start + experts_; ++i) {
            population.update(forecast.hit[i], forecast.variance[i]);
            mean[layer] += forecast.hit[i];
            if (location[i] > 0 && evicted_[i]) ++confirmed_victims_;
            if (location[i] >= 0) evicted_[i] = false;
            evicted |= evicted_[i];
        }
        mean[layer] /= experts_;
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
            // A displaced expert cannot return until eviction and refill
            // have both published. Charge at most the remaining lifetime.
            const double exposure = (std::min(2.0, w.useful_windows) * price + fee) / gain;
            if (to && evicted) routes.push_back({c, from, to, gain, fee, exposure, true});
            routes.push_back({c, from, to, gain, fee, exposure, false});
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
    struct Entry { double probability; size_t id; };
    std::vector<Entry> hot, cold;
    std::vector<std::pair<double, size_t>> bounds;
    hot.reserve(location.size());
    cold.reserve(location.size());
    for (const auto& path : routes) {
        const size_t bytes = sizes_[path.format];
        const double room = budget.room(path.from, path.to, bytes);
        if (room < 1) continue;
        hot.clear();
        cold.clear();
        double lowest = 1;
        for (size_t i = 0; i < location.size(); ++i) {
            if (location[i] != path.to || taken[i] || classes_[i] != path.format) continue;
            const double p = forecast.hit[i], protection = parked.empty() ? 0 : parked[i];
            const double hold = p + (1 - p) * protection * path.exposure;
            cold.push_back({hold, i});
            lowest = std::min(lowest, hold);
        }
        if (cold.empty()) continue;
        Background background;
        size_t sources = 0;
        for (size_t i = 0; i < location.size(); ++i) {
            if (location[i] != path.from || taken[i] || classes_[i] != path.format) continue;
            ++sources;
            const double p = forecast.hit[i];
            // Only above-average working-set victims get first claim.
            if (path.to && path.victim != (evicted_[i] && p > mean[i / experts_])) continue;
            // Keep the unranked tail in the noise estimate. Truncating
            // it at the lowest resident biases the background itself.
            background.update(p, forecast.variance[i]);
            if (p > lowest) hot.push_back({p, i});
        }
        const size_t n = (size_t) std::min(room, (double) std::min(hot.size(), cold.size()));
        if (!n) continue;
        std::partial_sort(hot.begin(), hot.begin() + n, hot.end(), [](auto a, auto b) {
            if (a.probability != b.probability) return a.probability > b.probability;
            return a.id < b.id;
        });
        // Identical unseen probabilities should not empty entire layers
        // in index order. Follow physical slot order only for exact ties.
        const bool primary = !path.to && primary_slots.size() == location.size();
        std::partial_sort(cold.begin(), cold.begin() + n, cold.end(), [&](auto a, auto b) {
            if (a.probability != b.probability) return a.probability < b.probability;
            if (!parked.empty() && parked[a.id] != parked[b.id]) return parked[a.id] < parked[b.id];
            if (primary) return primary_slots[a.id] > primary_slots[b.id];
            return a.id < b.id;
        });

        const auto profit = [&](size_t j) {
            return (hot[j].probability - cold[j].probability) * path.gain - path.fee;
        };
        if (profit(0) <= 0) continue;

        // Only the first n ranks can move. The whole unselected suffix
        // still contributes noise. Exclude residents already clearly hotter
        // than the incoming candidate. Only bounds crossed by this prefix
        // need sorting, and each crosses the decreasing threshold once.
        bounds.clear();
        for (size_t j = 0; j < cold.size(); ++j) {
            const size_t i = cold[j].id;
            const double v = forecast.variance[i];
            const double lower = cold[j].probability - std::sqrt(v);
            if (lower > hot.front().probability) continue;
            background.update(cold[j].probability, v);
            if (lower > hot[n - 1].probability) bounds.emplace_back(lower, j);
        }
        std::sort(bounds.begin(), bounds.end());

        // Charge both full pools, even on the priority path. Once the
        // matched background is noise, each further pair must pay its
        // own uncertainty without borrowing evidence from earlier ranks.
        const double from = 2 * std::log1p((double) sources * routes.size());
        const double to = 2 * std::log1p((double) cold.size() * routes.size());
        double sum = 0, variance = 0, best = 0;
        size_t count = 0;
        bool pool = population.dispersed();
        for (size_t j = 0; j < n; ++j) {
            const double gain = profit(j);
            if (gain <= 0) break;
            while (!bounds.empty() && bounds.back().first > hot[j].probability) {
                const size_t k = bounds.back().second;
                if (k >= j) background.update(cold[k].probability, forecast.variance[cold[k].id], -1);
                bounds.pop_back();
            }
            const double in = from * forecast.variance[hot[j].id];
            const double out = to * forecast.variance[cold[j].id];
            pool = pool && background.dispersed();
            if (!pool && gain <= path.gain * (std::sqrt(in) + std::sqrt(out))) break;
            background.update(hot[j].probability, forecast.variance[hot[j].id], -1);
            background.update(cold[j].probability, forecast.variance[cold[j].id], -1);
            sum += gain;
            variance += in + out;
            const double net = sum - path.gain * std::sqrt(variance);
            if (net > best) { count = j + 1; best = net; }
        }
        for (size_t j = 0; j < count; ++j) {
            const size_t in = hot[j].id, out = cold[j].id;
            moves.push_back({in, out, path.from, path.to, profit(j)});
            taken[in] = taken[out] = 1;
            budget.spend(path.to, bytes);
            if (path.from != host) budget.spend(path.from, bytes);
        }
    }
    return moves;
}

}  // namespace basalt::core::plan
