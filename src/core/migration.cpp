#include "basalt/core/plan/migration.hpp"
#include "basalt/core/plan/layer_ledger.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>

namespace basalt::core::plan {

std::vector<SeedSlots> seed_experts(const std::vector<SeedLayer>& layers, int experts, int floor, bool copies,
                                    const std::vector<std::pair<int32_t, int32_t>>& order) {
    // Keep stride-compatible reserves for the peer and RAM even when a
    // profile puts the entire head of the ranking in a single layer.
    struct Group {
        int main = 0, ram = 0;
        struct Block { int peer = 0, excess = 0; };
        std::map<int, Block> blocks;
        std::vector<int> ids;
    };
    std::map<std::pair<uint64_t, uint64_t>, Group> groups;
    std::vector<Group*> group;
    std::vector<Group::Block*> block;
    for (const auto& layer : layers) {
        auto& g = groups[{layer.bytes, layer.stride}];
        g.ids.push_back((int) group.size());
        group.push_back(&g);
        g.main += copies ? std::min(layer.main, layer.ram) : layer.main;
        g.ram += layer.ram;
        auto& b = g.blocks[layer.block];
        block.push_back(&b);
        b.peer += layer.peer;
        b.excess += experts - floor - layer.peer;
    }
    std::vector<SeedSlots> slots(layers.size());
    std::vector<uint8_t> taken(layers.size() * experts);
    for (auto [l, e] : order) {
        auto& g = *group[l];
        auto& b = *block[l];
        auto& v = copies ? slots[l].ram : slots[l].main;
        const bool extra = !copies || (int) v.size() >= floor;
        if (!g.main || (extra && !b.excess) || (int) v.size() >= experts - (copies ? 0 : floor)) continue;
        --g.main;
        if (extra) --b.excess;
        if (copies) --g.ram;
        v.push_back(l * experts + e);
        taken[v.back()] = 1;
    }
    for (auto [l, e] : order) {
        const int id = l * experts + e;
        auto& s = slots[l];
        if (!block[l]->peer || taken[id] ||
            (int) (s.main.size() + s.peer.size()) + std::max(floor, (int) s.ram.size()) >= experts) continue;
        --block[l]->peer;
        s.peer.push_back(id);
        taken[id] = 1;
    }
    // Reserve the floor before assigning the remainder by global rank.
    for (bool reserve : {true, false})
        for (auto [l, e] : order) {
            const int id = l * experts + e;
            if (!group[l]->ram || taken[id] || (reserve && (int) slots[l].ram.size() >= floor)) continue;
            --group[l]->ram;
            slots[l].ram.push_back(id);
            taken[id] = 1;
        }
    // Keep each logical layer contiguous where possible. Only overflow
    // crosses a physical boundary, preserving long prompt copies.
    for (auto& [key, g] : groups) {
        const auto pack = [&](auto ids, auto capacity, bool peer) {
            std::map<int, std::vector<int>> extra;
            for (int l : g.ids) {
                auto& v = slots[l].*ids;
                auto& dst = extra[peer ? layers[l].block : 0];
                const size_t n = layers[l].*capacity;
                if (v.size() <= n) continue;
                dst.insert(dst.end(), v.begin() + n, v.end());
                v.resize(n);
            }
            for (int l : g.ids) {
                auto& v = slots[l].*ids;
                auto& src = extra[peer ? layers[l].block : 0];
                const size_t n = layers[l].*capacity - v.size();
                if (n > src.size()) return false;
                v.insert(v.end(), src.end() - n, src.end());
                src.resize(src.size() - n);
                std::sort(v.begin(), v.end());
            }
            return true;
        };
        if ((!copies && !pack(&SeedSlots::main, &SeedLayer::main, false)) ||
            !pack(&SeedSlots::peer, &SeedLayer::peer, true) || !pack(&SeedSlots::ram, &SeedLayer::ram, false)) return {};
    }
    return slots;
}

void SessionDemand::reset(size_t layers, size_t experts, size_t k,
                          const std::vector<std::pair<int32_t, int32_t>>& order) {
    *this = {};
    if (!k || k > experts) return;
    experts_ = experts;
    k_ = k;
    votes_ = recurrence_ = (double) experts / k;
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

bool Migration::Cadence::due(int experts, int top_k, bool busy, bool vacancies) const {
    const int interval = std::max(4, experts / std::max(1, 2 * top_k));
    return vacancies || (!busy && (dirty || moved || rows >= interval));
}

void SessionDemand::Slot::accumulate(int rows, int64_t cohort, int64_t remaining) {
    if (rows <= 0) return;
    unflushed_rows += rows;
    cohort_rows += cohort;
    last_remaining = remaining;
}

// The remaining tokens stay: a forecast right after a flush still sizes
// the slot's next window by them.
void SessionDemand::Slot::flush(SessionDemand& demand, bool prompting, bool keep) {
    if (!unflushed_rows) return;
    demand.observe(profile, counts, unflushed_rows, prompting, last_remaining, {}, (double) cohort_rows / unflushed_rows);
    if (prompting && keep) keep_read(counts, unflushed_rows);
    std::fill(counts.begin(), counts.end(), 0);
    unflushed_rows = cohort_rows = 0;
}

void SessionDemand::Slot::keep_read(const std::vector<uint32_t>& routes, int64_t rows) {
    if (read_counts.empty()) read_counts.resize(routes.size());
    for (size_t i = 0; i < routes.size(); ++i) read_counts[i] += routes[i];
    read_rows += rows;
}

void SessionDemand::log_routes(const std::vector<Segment>& active, int layer, const int32_t* ids, int rows) {
    if (active.empty() || !experts_ || (size_t) layer >= size() / experts_ || rows <= 0) return;
    logged_.resize(experts_);
    const size_t base = (size_t) layer * experts_;
    auto* credited = active.front().slot->counts.data() + base;
    int row = 0;
    for (const auto& s : active) {
        auto* counts = s.slot->counts.data() + base;
        const int stop = std::min(rows, row + s.rows);
        for (; row < stop; ++row)
            for (size_t j = 0; j < k_; ++j) {
                const size_t e = (size_t) ids[row * k_ + j];
                if (e >= experts_) continue;
                if (!logged_[e]) {
                    --credited[e];
                    logged_[e] = 1;
                }
                ++counts[e];
            }
    }
    for (size_t i = 0; i < row * k_; ++i)
        if ((size_t) ids[i] < experts_) logged_[ids[i]] = 0;
}

void SessionDemand::observe(Profile& slot, const std::vector<uint32_t>& counts, int64_t rows,
                            bool prompt, int64_t rem_tokens, const std::vector<float>& suffix, double cohort) {
    if (rows <= 0 || counts.size() != size() || !size()) return;
    if (slot.p.empty()) {
        slot.p.resize(size());
        for (size_t i = 0; i < size(); ++i) slot.p[i] = (float) (population_[i] / votes_);
        slot.mass = recurrence_;
        slot.prior = (float) recurrence_;
    }
    const double shared = std::min(1.0, slot.prior / slot.mass);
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
        // Divide a single inherited recurrence among the rows of the
        // cohort. Real observations still belong to their own session.
        const double interval = recurrence_ / std::max(1.0, cohort);
        if (slot.prior > (float) interval) old = std::min(old, interval / shared);
        const double horizon = std::sqrt(recurrence_ * std::max(recurrence_, (double) rem_tokens));
        old = std::min(old, std::max(0.0, horizon - add));
        prior = std::max(0.0, interval - (old + add));
    }
    slot.prior = (float) (shared * old + prior + (prompt ? add : 0));
    slot.mass = old + prior + add;
    // A turn votes as its inherited fraction gives way to actual decode
    // rows. Without replenishment these differences telescope to one.
    const double vote = prompt ? 0 : shared * add / slot.mass;
    const float a = (float) (old / slot.mass), b = (float) (prior / (slot.mass * recurrence_));
    const float c = (float) (add / (rows * slot.mass));
    for (size_t i = 0; i < size(); ++i) {
        const float hits = suffix.empty() ? (float) counts[i] : suffix[i];
        slot.p[i] = a * slot.p[i] + b + c * hits;
        population_[i] += (vote / rows) * counts[i];
    }
    votes_ += vote;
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

void SessionDemand::route(Prompt& part, int layer, const int32_t* ids, int rows, int used) const {
    if (!size() || (size_t) layer >= size() / experts_ || rows <= 0 || used <= 0 || !ids) return;
    if (part.weighted.empty()) {
        part.counts.resize(size());
        part.weighted.resize(size());
        part.layer_rows.resize(size() / experts_);
    }
    const size_t base = layer * experts_;
    const double keep = std::exp(-rows / recurrence_), step = std::exp(-1 / recurrence_);
    for (size_t e = 0; e < experts_; ++e) part.weighted[base + e] *= keep;
    double weight = 1 - step;
    for (int t = rows; t-- > 0; weight *= step) {
        for (int j = 0; j < used; ++j) {
            const size_t e = (size_t) ids[(size_t) t * used + j];
            if (e >= experts_) continue;
            ++part.counts[base + e];
            part.weighted[base + e] += weight;
        }
    }
    part.layer_rows[layer] += rows;
    part.rows = std::max(part.rows, part.layer_rows[layer]);
}

void SessionDemand::finish_prompt(Profile& slot, Prompt& part) {
    if (!part.rows) return;
    // Integrate over two intervals of the whole part. Rounding or
    // weighting an image and the surrounding text separately would let
    // the number of prefill calls change an otherwise identical prefix.
    std::vector<float> weighted;
    const auto rows = part.rows, recent = part.recent;
    if (!part.weighted.empty()) {
        weighted.resize(size());
        for (size_t l = 0; l < part.layer_rows.size(); ++l) {
            const double mass = -std::expm1(-part.layer_rows[l] / recurrence_);
            for (size_t i = l * experts_; i < (l + 1) * experts_; ++i) {
                const double prior = slot.p.empty() ? population_[i] / votes_ : slot.p[i];
                weighted[i] = (float) (rows * (mass ? part.weighted[i] / mass : prior));
            }
        }
    } else if (recent && recent < rows) {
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

void SessionDemand::predict_window(const Active* hot, size_t count, bool correlated, Forecast& out) const {
    // Propagate variances through the product. This form also covers p=1
    // and never divides by a vanishing survival probability.
    out.hit.assign(size(), 0);
    out.variance.assign(size(), 0);
    out.sampling.assign(size(), 0);
    out.common.assign(correlated ? size() : 0, 0);
    auto& common = out.common;
    const double scale = 1 / votes_;
    for (size_t j = 0; j < count; ++j) {
        const auto& [slot, rows] = hot[j];
        if (rows <= 0) continue;
        const bool observed = slot && !slot->p.empty() && slot->mass > 0;
        const double mass = observed ? slot->mass : recurrence_;
        const double shared = observed ? std::min(1.0, slot->prior / mass) : 1;
        // For a beta posterior whose mean has variance v * p(1-p),
        // total variance is p(1-p) * ((1-v)/(mass+1) + v). Propagate
        // the shared loading before squaring it. Only the dispersion
        // test conditions on the inherited mean as fixed.
        // Only answers sharpen the population. Under maximal coupling
        // min(p, pop) of the hit mass can share that precision. Excess
        // mass, including a common header, keeps its original uncertainty.
        const double base = shared * shared / (votes_ + 1);
        const double extra = shared * shared / (recurrence_ + 1) - base;
        const float noise = (float) ((1 - mass * shared / (mass + 1)) / (mass + 1));
        const auto variance = [&](double p, size_t i) {
            const double excess = std::max(0., p - population_[i] * scale) / std::max(p, std::numeric_limits<double>::min());
            return base + excess * extra;
        };
        // One observed row has no survival product or common term.
        if (count == 1 && rows == 1 && !correlated && observed) {
            for (size_t i = 0; i < size(); ++i) {
                const float p = slot->p[i], miss = std::max(0.0f, 1 - p);
                const double v = variance(p, i);
                out.variance[i] = p * miss * (float) ((1 - v) / (mass + 1) + v);
                out.sampling[i] = p * miss * noise;
                out.hit[i] = 1 - miss;
            }
            return;
        }
        for (size_t i = 0; i < size(); ++i) {
            const float p = observed ? slot->p[i] : (float) (population_[i] / votes_);
            const float miss = std::max(0.0f, 1 - p);
            const double v = variance(p, i);
            const float inv = (float) ((1 - v) / (mass + 1) + (common.empty() ? v : 0));
            const float slope = power(miss, rows - 1);
            const float survive = miss * slope;
            const float d = (1 - out.hit[i]) * rows * slope;
            out.variance[i] = survive * survive * out.variance[i] + d * d * p * miss * inv;
            out.sampling[i] = survive * survive * out.sampling[i] + d * d * p * miss * noise;
            if (!common.empty()) common[i] = survive * common[i] + d * std::sqrt(p * miss * (float) v);
            out.hit[i] += (1 - out.hit[i]) * (1 - survive);
        }
    }
}

void SessionDemand::predict(const std::vector<Active>& hot, Forecast& out, size_t width) const {
    if (!width || width > hot.size()) width = hot.size();
    predict_window(hot.data(), width, hot.size() > 1, out);
    if (width < hot.size()) {
        // Disjoint windows do not share expert reads. Their independent
        // variances add, but the error of their common prior adds linearly.
        Forecast part;
        for (size_t start = width; start < hot.size(); start += width) {
            predict_window(hot.data() + start, std::min(width, hot.size() - start), true, part);
            for (size_t i = 0; i < size(); ++i) {
                out.hit[i] += part.hit[i];
                out.variance[i] += part.variance[i];
                out.sampling[i] += part.sampling[i];
                out.common[i] += part.common[i];
            }
        }
        const float scale = 1.0f / (1 + (hot.size() - 1) / width);
        for (size_t i = 0; i < size(); ++i) {
            out.hit[i] *= scale;
            out.variance[i] *= scale * scale;
            out.sampling[i] *= scale * scale;
            out.common[i] *= scale;
        }
    }
    for (size_t i = 0; i < out.common.size(); ++i) {
        out.common[i] *= out.common[i];
        out.variance[i] += out.common[i];
    }
}

namespace {
constexpr uint32_t demand_version = 1;
constexpr size_t demand_header = sizeof(uint32_t) + sizeof(double) + sizeof(float);
constexpr double units = UINT16_MAX;
}  // namespace

std::vector<int32_t> SessionDemand::peer_order(const std::vector<Active>& hot, const std::vector<float>& parked,
                                                 const std::vector<uint8_t>& eligible,
                                                 const std::vector<std::pair<int32_t, int32_t>>& evicted) const {
    // Include one population row even when every live slot has a profile.
    auto rows = hot;
    rows.push_back({nullptr, 1});
    Forecast f;
    predict(rows, f);
    std::vector<int32_t> order;
    for (size_t i = 0; i < size(); ++i) {
        if (!eligible[i]) continue;
        order.push_back((int32_t) i);
        if (i < parked.size()) f.hit[i] += (1 - f.hit[i]) * parked[i];
    }
    // A displaced primary weight also competes for its former share of the next row.
    for (const auto& entry : evicted) {
        const auto i = (size_t) entry.first;
        if (i < size()) f.hit[i] += (1 - f.hit[i]) * (float) (population_[i] / votes_);
    }
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return f.hit[a] > f.hit[b]; });
    return order;
}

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
        const auto probability = [&](size_t i) {
            return std::clamp(slot.p.empty() ? population_[i] / votes_ : slot.p[i], 0., 1.);
        };
        for (size_t i = l; i < l + experts_; ++i) sum += probability(i);
        // A skipped route leaves missing probability. Distribute that
        // mass among the remaining choices without exceeding one per id.
        const double missing = sum < k_ && sum < experts_ ? (k_ - sum) / (experts_ - sum) : 0;
        const double scale = sum > k_ ? units * k_ / sum : units;
        double carry = 0;
        for (size_t i = l; i < l + experts_; ++i) {
            const double p = probability(i);
            carry += scale * (p + (1 - p) * missing);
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

void Migration::Refill::age(double keep) {
    blocked_ms *= keep;
    copy_ms *= keep;
    fraction = 0;
}

void Migration::Refill::finish(double elapsed_ms) {
    blocked_ms += std::min(pending_ms, elapsed_ms);
    copy_ms += elapsed_ms;
    pending_ms = 0;
}

double Migration::Refill::cost(double transfer_ms) const {
    if (transfer_ms <= 0) return 0;
    // The current load gives the prior for one transfer. Evidence
    // specific to a refill is conditional on time actually copying,
    // not the duration of all the quiet windows between refills.
    const double observed = (blocked_ms + fraction * transfer_ms) / (copy_ms + transfer_ms);
    return transfer_ms * std::max(fraction, observed);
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

void Migration::regularize(std::vector<Hinge>& layers, size_t producers, double windows) {
    if (!producers || windows <= 0) return;
    for (size_t d = 0; d < producers; ++d) {
        // A layer in which this producer served nothing has no share.
        double count = 0, mean = 0, spread = 0;
        for (size_t i = d; i < layers.size(); i += producers) {
            if (layers[i].service_ms <= 0) continue;
            ++count;
            mean += layers[i].share;
        }
        if (count < 2) continue;
        mean /= count;
        for (size_t i = d; i < layers.size(); i += producers)
            if (layers[i].service_ms > 0) spread += (layers[i].share - mean) * (layers[i].share - mean);
        spread /= count - 1;
        // Method of moments: a share from n windows scatters by
        // mean (1 - mean) / n around the common value on its own.
        const double noise = mean * (1 - mean) / windows;
        const double real = spread > noise ? 1 - noise / spread : 0;
        for (size_t i = d; i < layers.size(); i += producers)
            if (layers[i].service_ms > 0) layers[i].share = mean + real * (layers[i].share - mean);
    }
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
        const size_t stride = w.lanes.size(), layers = location.size() / experts_;
        const bool layered = w.layers.size() == layers * stride;
        double core_bytes = 0, host_bytes = 0, misses = 0;
        for (size_t l = 0; l < layers; ++l) {
            double core = 0, missed = 0;
            for (size_t i = l * experts_; i < (l + 1) * experts_; ++i) {
                const double p = forecast.hit[i], bytes = p * sizes_[classes_[i]];
                core_bytes += bytes;
                core += bytes;
                if (location[i] == host) {
                    host_bytes += bytes;
                    misses += p;
                    missed += bytes;
                }
            }
            if (!layered) continue;
            // The same forecast per layer. Its misses wait on the link
            // wherever they exceed that layer's own cover.
            auto& hinge = w.layers[l * stride];
            const double cover = std::max(hinge.cover_ms, memory_bytes_ms > 0 ? core / memory_bytes_ms : 0);
            const double service = missed / main.bytes_ms;
            if (service - cover > hinge.exposed_ms) hinge = {cover, service, service - cover, 0, 1, 1};
        }
        if (layered) w.host_ms_per_byte = std::max(w.host_ms_per_byte, 1 / main.bytes_ms);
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

    double disk_free;
    int disk_limit;
    std::vector<double> direct_free;

    explicit Budget(const Migration::Window& w)
        : lanes(w.lanes), disk_free(w.disk_bytes_ms * w.cover_ms - w.disk_occupied_bytes), disk_limit(w.disk_limit) {
        for (const auto& lane : lanes) {
            const double bytes = lane.bytes_ms * (lane.cycle_ms > 0 ? lane.cycle_ms : w.cover_ms);
            free.push_back(bytes - lane.occupied_bytes);
            limit.push_back(lane.limit);
            shared[lane.root] = std::max(shared[lane.root], bytes);
        }
        for (const auto& lane : lanes) shared[lane.root] -= lane.occupied_bytes;
        for (size_t i = 1; i < lanes.size(); ++i) {
            if (lanes[i].p2p_bytes_ms <= 0) continue;
            if (direct_free.empty()) direct_free.resize(lanes.size());
            direct_free[i] = lanes[i].p2p_bytes_ms * w.cover_ms;
        }
    }

    // One exchange places both the incoming weight and its victim.
    // The pair shares slot limits with refills but uses no host budget.
    int direct_peer(int from, int to) const {
        const int peer = to == 0 ? from : from == 0 ? to : 0;
        return peer > 0 && lanes[peer].p2p_bytes_ms > 0 ? peer : 0;
    }

    // Peer promotions also need the peer link for the displaced primary
    // expert. The two directions of an exclusive eviction run serially.
    double room(int from, int to, size_t bytes) const {
        if (from == Migration::disk) {
            const double n = std::max(0.0, disk_free / bytes);
            return disk_limit < 0 ? n : std::min(n, (double) disk_limit);
        }
        if (const int peer = direct_peer(from, to)) {
            double n = direct_free[peer] / bytes;
            for (int i : {0, peer}) if (limit[i] >= 0) n = std::min(n, (double) limit[i]);
            return n;
        }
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

    void spend(int from, int to, size_t bytes) {
        if (from == Migration::disk) {
            disk_free -= bytes;
            if (disk_limit > 0) --disk_limit;
            return;
        }
        const int peer = direct_peer(from, to);
        if (peer) direct_free[peer] -= bytes;
        for (int i : {to, from}) {
            if (i < 0) continue;
            if (!peer) {
                const double traffic = i && lanes[i].exclusive ? 2.0 * bytes : bytes;
                free[i] -= traffic;
                shared[lanes[i].root] -= traffic;
            }
            if (limit[i] > 0) --limit[i];
        }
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
    double rise, fall;            // ms one hit adds to the source's producer, and to a peer target's
    double value() const { return gain - fee; }
};

// Relief shortens only the windows that waited for this producer, and
// never by more than they waited. A load costs in those windows at once.
// In the others it first uses up their slack.
using Hinge = Migration::Hinge;
double burden(const Hinge& h, double ms) { return h.share * ms + std::max(0.0, (1 - h.share) * ms - h.slack_ms); }

// Exposed time saved per window when hit probability p joins the target
// tier at layer a and q leaves it at layer b. Within one layer only the
// difference moves, so a hotter expert relieves the layer it stays in.
// A hit saves its own service at most, and no more than the layer was
// late in the windows that waited: lead holds that mean per account.
double exchange(std::vector<Hinge>& hinges, const std::vector<double>& lead, size_t stride, const Route& r, size_t a,
                double p, size_t b, double q, bool commit = false) {
    struct { size_t index; double ms, hit_ms; } changes[4];
    int n = 0;
    const auto add = [&](size_t index, double ms, double hit_ms) {
        for (int i = 0; i < n; ++i)
            if (changes[i].index == index) { changes[i].ms += ms; return; }
        changes[n++] = {index, ms, hit_ms};
    };
    const size_t source = r.from < 0 ? 0 : (size_t) r.from;
    if (p) add(a * stride + source, -p * r.rise, r.rise);
    if (q) add(b * stride + source, q * r.rise, r.rise);
    if (r.to > 0 && p) add(a * stride + r.to, p * r.fall, r.fall);
    if (r.to > 0 && q) add(b * stride + r.to, -q * r.fall, r.fall);
    double saved = 0;
    for (int i = 0; i < n; ++i) {
        auto& hinge = hinges[changes[i].index];
        const double ms = changes[i].ms;
        if (ms < 0) {
            const double part = std::min(1.0, lead[changes[i].index] / changes[i].hit_ms);
            const double relief = std::min(hinge.share * -ms * part, hinge.exposed_ms);
            saved += relief;
            if (!commit) continue;
            hinge.exposed_ms -= relief;
            hinge.slack_ms += -ms - relief;
        } else {
            const double cost = burden(hinge, ms);
            saved -= cost;
            if (!commit) continue;
            hinge.slack_ms = std::max(0.0, hinge.slack_ms - (ms - cost));
            hinge.exposed_ms += cost;
        }
        hinge.service_ms = std::max(0.0, hinge.service_ms + ms);
    }
    return saved;
}
}  // namespace

std::vector<Migration::Move> Migration::select(const Window& w, const std::vector<int>& location,
                                               const std::vector<int32_t>& primary_slots) {
    std::vector<Move> moves;
    settled_ = w.layers;
    settled_disk_ = w.disk_layers;
    if (location.empty() || location.size() != classes_.size() || forecast.hit.size() != location.size() ||
        forecast.variance.size() != location.size() || w.cover_ms <= 0 || w.useful_windows <= 0) return moves;
    const size_t layers = location.size() / experts_;
    const bool card_layers = !settled_.empty() && settled_.size() == layers * w.lanes.size();
    const bool disk_layers = settled_disk_.size() == layers;
    bool evicted = false;
    std::vector<uint8_t> disk_class;
    if ((!forecast.sampling.empty() && forecast.sampling.size() != location.size()) ||
        (!forecast.common.empty() && forecast.common.size() != location.size())) return moves;
    const auto& noise = forecast.sampling.empty() ? forecast.variance : forecast.sampling;
    // Build the size-class lists in the population pass. Every route
    // can then visit only its own endpoints, in the original ID order.
    const size_t bucket_count = w.lanes.size() + 2;
    by_location_.resize(sizes_.size() * bucket_count);
    for (auto& list : by_location_) list.clear();
    const auto bucket = [&](size_t format, int tier) -> auto& {
        return by_location_[format * bucket_count + (tier == disk ? 0 : tier == host ? 1 : 2 + tier)];
    };
    Background population;
    std::vector<double> mean(layers);
    for (size_t layer = 0; layer < mean.size(); ++layer) {
        const size_t start = layer * experts_;
        const auto format = classes_[start];
        auto* lists = by_location_.data() + format * bucket_count;
        for (size_t i = start; i < start + experts_; ++i) {
            population.update(forecast.hit[i], noise[i]);
            mean[layer] += forecast.hit[i];
            const int tier = location[i];
            confirmed_victims_ += (tier > 0) & evicted_[i];
            evicted_[i] &= tier < 0;
            evicted |= evicted_[i];
            if (tier >= host && tier < (int) w.lanes.size()) lists[tier + 2].push_back(i);
            else if (tier == disk && w.disk_bytes_ms > 0) {
                lists[0].push_back(i);
                if (disk_class.empty()) disk_class.resize(sizes_.size());
                disk_class[format] = 1;
            }
        }
        mean[layer] /= experts_;
    }
    // Mean lead of each producer in the windows that waited for it.
    const auto leads = [](const std::vector<Hinge>& hinges, bool layered) {
        std::vector<double> result(layered ? hinges.size() : 0, INFINITY);
        for (size_t i = 0; i < result.size(); ++i)
            if (hinges[i].waited > 0) result[i] = hinges[i].exposed_ms / hinges[i].waited;
        return result;
    };
    const auto card_lead = leads(settled_, card_layers);
    const auto disk_lead = leads(settled_disk_, disk_layers);
    Budget budget(w);
    std::vector<Route> routes;
    for (size_t c = 0; c < sizes_.size(); ++c) {
        if (!sizes_[c]) continue;
        const auto add = [&](int from, int to, double rise, double fall) {
            const double price = rise - fall;
            if (price <= 0 || budget.room(from, to, sizes_[c]) < 1) return;
            const auto cost = [&](int i) {
                const auto& lane = w.lanes[i];
                const double copy = lane.bytes_ms > 0 ? sizes_[c] / lane.bytes_ms : 0;
                return lane.launch_ms + lane.interference_ms_per_byte * sizes_[c] +
                       lane.refill.cost(lane.exclusive ? 2 * copy : copy);
            };
            double fee;
            if (from == disk)
                fee = w.disk_launch_ms + sizes_[c] / w.disk_bytes_ms + sizes_[c] * w.disk_interference_ms_per_byte;
            else if (const int peer = budget.direct_peer(from, to))
                fee = w.lanes[peer].launch_ms + sizes_[c] / w.lanes[peer].p2p_bytes_ms;
            else
                fee = cost(to) + (from == host ? 0 : cost(from));
            const double gain = price * w.useful_windows;
            if (gain <= fee) return;
            // A displaced expert cannot return until eviction and refill
            // have both published. Charge at most the remaining lifetime.
            const double exposure = (std::min(2.0, w.useful_windows) * price + fee) / gain;
            if (to > 0 && evicted) routes.push_back({c, from, to, gain, fee, exposure, true, rise, fall});
            routes.push_back({c, from, to, gain, fee, exposure, false, rise, fall});
        };
        // With layers a hit costs its tier's service for these bytes, and
        // the primary's own cover grows by each expert it takes over.
        const double bytes = (double) sizes_[c];
        if (!disk_class.empty() && disk_class[c]) {
            const double read = w.disk_ms_per_byte > 0 ? bytes * w.disk_ms_per_byte :
                                w.disk_per_hit_ms > 0 ? w.disk_per_hit_ms : bytes / w.disk_bytes_ms;
            add(disk, host, read, 0);
        }
        const double missed = card_layers ? w.host_ms_per_byte * bytes : w.host_per_hit_ms;
        const double own = card_layers ? w.lanes.front().service_ms_per_byte * bytes : 0;
        for (int i = 0; i < (int) w.lanes.size(); ++i) {
            const double served = card_layers ? w.lanes[i].service_ms_per_byte * bytes : w.lanes[i].tail_per_hit_ms;
            if (!i) { add(host, 0, missed + own, card_layers ? 0 : served); continue; }
            add(host, i, missed, served);
            if (!w.lanes[i].host_only) add(i, 0, served + own, 0);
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
    struct Pair { size_t in, out; double gain, in_variance, out_variance; };
    std::vector<Entry> hot, cold;
    std::vector<Pair> pairs;
    std::vector<std::pair<double, size_t>> bounds;
    // A pool's runs: one in all, or one per layer under hinges. Each is
    // ordered up to sorted and consumed up to next.
    struct Runs {
        std::vector<size_t> next, sorted, end, of_layer;
        size_t step = 0;
    } warm, cool;
    std::vector<size_t> rank;
    std::vector<Hinge> trial;
    std::vector<double> value, cost;
    std::vector<uint8_t> stale_value, stale_cost;
    hot.reserve(location.size());
    cold.reserve(location.size());
    for (const auto& path : routes) {
        const bool read = path.from == disk;
        auto& settled = read ? settled_disk_ : settled_;
        const auto& lead = read ? disk_lead : card_lead;
        const size_t stride = read ? 1 : w.lanes.size();
        const bool layered = read ? disk_layers : card_layers;
        const size_t bytes = sizes_[path.format];
        const double room = budget.room(path.from, path.to, bytes);
        if (room < 1) continue;
        hot.clear();
        cold.clear();
        double lowest = 1;
        const int peer = std::max(path.from, path.to);
        const size_t first = peer > 0 ? std::min(w.lanes[peer].first_layer, layers) * experts_ : 0;
        const size_t end = peer > 0 ? std::min(w.lanes[peer].end_layer, layers) * experts_ : location.size();
        for (size_t i : bucket(path.format, path.to)) {
            if (i >= end) break;
            if (i < first || taken[i]) continue;
            const double p = forecast.hit[i], protection = parked.empty() ? 0 : parked[i];
            double hold = p + (1 - p) * protection * path.exposure;
            if (path.to == 0 && i < w.disk_fallback.size() && w.disk_fallback[i])
                hold += p * bytes * w.disk_ms_per_byte * w.useful_windows / path.gain;
            cold.push_back({hold, i});
            lowest = std::min(lowest, hold);
        }
        if (cold.empty()) continue;
        Background background;
        size_t sources = 0;
        const size_t source = path.from < 0 ? 0 : (size_t) path.from;
        size_t layer = first / experts_, limit = first + experts_;
        for (size_t i : bucket(path.format, path.from)) {
            if (i >= end) break;
            if (i < first || taken[i]) continue;
            if (i >= limit) {
                layer = i / experts_;
                limit = (layer + 1) * experts_;
            }
            ++sources;
            const double p = forecast.hit[i];
            // Only above-average working-set victims get first claim.
            if (path.to > 0 && path.victim != (evicted_[i] && p > mean[layer])) continue;
            // Keep the unranked tail in the noise estimate. Truncating
            // it at the lowest resident biases the background itself.
            background.update(p, noise[i]);
            // At one price a source must beat a resident. A layer's hinge
            // can gain from any source, but only while that layer waits.
            if (layered ? settled[layer * stride + source].exposed_ms > 0 : p > lowest) hot.push_back({p, i});
        }
        // With a disk tier the source is itself a ranked subset. A wide
        // spread among the destination's residents cannot justify pooling
        // the search errors of a flat source. Keep testing its unselected
        // tail as each real arrival leaves the pool.
        const bool ranked_source = !disk_class.empty() && disk_class[path.format];
        Background source_pool = background;
        const size_t n = (size_t) std::min(room, (double) std::min(hot.size(), cold.size()));
        if (!n) continue;
        const auto hotter = [](const Entry& a, const Entry& b) {
            if (a.probability != b.probability) return a.probability > b.probability;
            return a.id < b.id;
        };
        // Identical unseen probabilities should not empty entire layers
        // in index order. Follow physical slot order only for exact ties.
        const bool primary = !path.to && primary_slots.size() == location.size();
        const auto colder = [&](const Entry& a, const Entry& b) {
            if (a.probability != b.probability) return a.probability < b.probability;
            if (!parked.empty() && parked[a.id] != parked[b.id]) return parked[a.id] < parked[b.id];
            if (primary) return primary_slots[a.id] > primary_slots[b.id];
            return a.id < b.id;
        };
        // One price ranks the whole pool. Hinges rank each layer by
        // itself, since only the layer decides what its next expert is
        // worth. A run orders an even share of the budget at first and
        // the next such share only when a layer really gives that many.
        const auto order = [&](std::vector<Entry>& pool, auto before, size_t from, size_t count, size_t last) {
            const size_t stop = std::min(from + count, last);
            std::partial_sort(pool.begin() + from, pool.begin() + stop, pool.begin() + last, before);
            return stop;
        };
        const auto runs = [&](std::vector<Entry>& pool, auto before, Runs& r) {
            r.next.clear();
            r.end.clear();
            r.of_layer.assign(layered ? layers : 0, SIZE_MAX);
            for (size_t first = 0, last; first < pool.size(); first = last) {
                last = pool.size();
                if (layered) {
                    const size_t layer = pool[first].id / experts_, limit = (layer + 1) * experts_;
                    for (last = first + 1; last < pool.size() && pool[last].id < limit;) ++last;
                    r.of_layer[layer] = r.next.size();
                }
                r.next.push_back(first);
                r.end.push_back(last);
            }
            r.step = (n + r.next.size() - 1) / r.next.size();
            r.sorted.resize(r.next.size());
            for (size_t i = 0; i < r.next.size(); ++i) r.sorted[i] = order(pool, before, r.next[i], r.step, r.end[i]);
        };
        const auto take = [&](std::vector<Entry>& pool, auto before, Runs& r, size_t i) {
            const size_t taken = r.next[i]++;
            if (r.next[i] == r.sorted[i] && r.sorted[i] < r.end[i]) r.sorted[i] = order(pool, before, r.next[i], r.step, r.end[i]);
            return taken;
        };
        runs(hot, hotter, warm);
        runs(cold, colder, cool);
        // Each run starts with its hottest candidate.
        double top = 0;
        for (size_t first : warm.next) top = std::max(top, hot[first].probability);

        // Charge both full pools, even on the priority path. Once the
        // matched background is noise, each further pair must pay its
        // own uncertainty without borrowing evidence from earlier ranks.
        const double from = 2 * std::log1p((double) sources * routes.size());
        const double to = 2 * std::log1p((double) cold.size() * routes.size());

        // Pair the most valuable admission with the cheapest eviction
        // while each layer's remaining overhang and slack still pay for
        // it. Hinges also turn each probability margin into the time it
        // would cost if the forecast were off by that much. A layer's
        // next candidate changes its worth only when that layer's
        // accounts do.
        // An evicted expert's active demand goes through its layer's
        // hinge. Its protection is charged beside it: a prefix that
        // returns brings its own load, not this window's slack.
        const double per_window = path.gain / w.useful_windows;
        const auto premium = [&](const Entry& e) { return (e.probability - forecast.hit[e.id]) * per_window; };
        pairs.clear();
        if (layered) {
            trial = settled;
            value.assign(warm.next.size(), 0);
            cost.assign(cool.next.size(), 0);
            stale_value.assign(warm.next.size(), 1);
            stale_cost.assign(cool.next.size(), 1);
        }
        for (size_t j = 0; j < n; ++j) {
            size_t a = 0, b = 0;
            if (layered) {
                a = b = SIZE_MAX;
                for (size_t r = 0; r < warm.next.size(); ++r) {
                    if (warm.next[r] == warm.end[r]) continue;
                    const Entry& e = hot[warm.next[r]];
                    if (stale_value[r]) value[r] = exchange(trial, lead, stride, path, e.id / experts_, e.probability, 0, 0);
                    stale_value[r] = 0;
                    if (a == SIZE_MAX || value[r] > value[a] || (value[r] == value[a] && hotter(e, hot[warm.next[a]]))) a = r;
                }
                for (size_t r = 0; r < cool.next.size(); ++r) {
                    if (cool.next[r] == cool.end[r]) continue;
                    const Entry& e = cold[cool.next[r]];
                    if (stale_cost[r])
                        cost[r] = premium(e) - exchange(trial, lead, stride, path, 0, 0, e.id / experts_, forecast.hit[e.id]);
                    stale_cost[r] = 0;
                    if (b == SIZE_MAX || cost[r] < cost[b] || (cost[r] == cost[b] && colder(e, cold[cool.next[b]]))) b = r;
                }
                if (a == SIZE_MAX || b == SIZE_MAX) break;
            }
            const Entry& in = hot[warm.next[a]];
            const Entry& out = cold[cool.next[b]];
            double gain = (in.probability - out.probability) * path.gain - path.fee;
            double in_variance = from * forecast.variance[in.id], out_variance = to * forecast.variance[out.id];
            if (layered) {
                const size_t la = in.id / experts_, lb = out.id / experts_;
                const double leaving = forecast.hit[out.id];
                const double saved = exchange(trial, lead, stride, path, la, in.probability, lb, leaving);
                gain = (saved - premium(out)) * w.useful_windows - path.fee;
                if (gain <= 0) break;
                // Stress the signed load change, not a second probability.
                // Beyond zero the same producer takes on work. Its burden
                // slope is at least the relief slope, even at a short lead.
                const double less = in.probability - std::sqrt(in_variance);
                const double more = leaving + std::sqrt(out_variance);
                in_variance = (saved - exchange(trial, lead, stride, path, la, less, lb, leaving)) * w.useful_windows;
                out_variance = (saved - exchange(trial, lead, stride, path, la, in.probability, lb, more)) * w.useful_windows;
                in_variance *= in_variance;
                out_variance *= out_variance;
                exchange(trial, lead, stride, path, la, in.probability, lb, leaving, true);
                for (size_t layer : {la, lb}) {
                    if (warm.of_layer[layer] != SIZE_MAX) stale_value[warm.of_layer[layer]] = 1;
                    if (cool.of_layer[layer] != SIZE_MAX) stale_cost[cool.of_layer[layer]] = 1;
                }
            }
            if (gain <= 0) break;
            const size_t admitted = take(hot, hotter, warm, a);
            pairs.push_back({admitted, take(cold, colder, cool, b), gain, in_variance, out_variance});
        }
        if (pairs.empty()) continue;

        // Only the paired ranks can move. The whole unselected suffix
        // still contributes noise. Exclude residents already clearly hotter
        // than the incoming candidate. Only bounds crossed by this prefix
        // need sorting, and each crosses the decreasing threshold once.
        double reach = 1;
        rank.assign(cold.size(), SIZE_MAX);
        for (size_t j = 0; j < pairs.size(); ++j) {
            rank[pairs[j].out] = j;
            reach = std::min(reach, hot[pairs[j].in].probability);
        }
        bounds.clear();
        for (size_t k = 0; k < cold.size(); ++k) {
            const double v = forecast.variance[cold[k].id];
            // The refill premium affects the price, not routing dispersion.
            const double p = forecast.hit[cold[k].id];
            const double lower = p - std::sqrt(v);
            if (lower > top) continue;
            background.update(p, noise[cold[k].id]);
            if (lower > reach) bounds.emplace_back(lower, k);
        }
        std::sort(bounds.begin(), bounds.end());

        // A hinge already states its gains and margins in time.
        const double unit = layered ? 1 : path.gain;
        double sum = 0, variance = 0, inherited = 0;
        // An error shared by the cohort can also move a whole ranked
        // block together. Only the conditional part diversifies.
        const auto shared = [&](size_t id, double risk) {
            const double v = forecast.variance[id];
            return !forecast.common.empty() && v > 0 ? risk * std::min(1.0, forecast.common[id] / v) : 0.0;
        };
        size_t count = 0;
        bool pool = population.dispersed();
        reach = top;
        for (size_t j = 0; j < pairs.size(); ++j) {
            const Pair& pair = pairs[j];
            const Entry& in = hot[pair.in];
            const Entry& out = cold[pair.out];
            reach = std::min(reach, in.probability);
            while (!bounds.empty() && bounds.back().first > reach) {
                const size_t k = bounds.back().second;
                if (rank[k] >= j) background.update(forecast.hit[cold[k].id], noise[cold[k].id], -1);
                bounds.pop_back();
            }
            pool = pool && background.dispersed() && (!ranked_source || source_pool.dispersed());
            // Ranking selects positive errors. Sharing the search penalty
            // requires positive excess signal power in each pair even
            // before correcting for the number of choices.
            const double risk = pair.in_variance / from + pair.out_variance / to;
            if (pair.gain * pair.gain <= unit * unit * risk) break;
            if (!pool) {
                const double margin = std::sqrt(pair.in_variance) + std::sqrt(pair.out_variance);
                if (j != count || pair.gain <= unit * margin) break;
            }
            background.update(in.probability, noise[in.id], -1);
            if (ranked_source) source_pool.update(in.probability, noise[in.id], -1);
            const double p = forecast.hit[out.id], v = forecast.variance[out.id];
            if (p - std::sqrt(v) <= reach) background.update(p, noise[out.id], -1);

            // Close the shortest self-supporting block. A later rank
            // cannot share either its surplus or its variance.
            sum += pair.gain;
            const double a = shared(in.id, pair.in_variance), b = shared(out.id, pair.out_variance);
            variance += (pair.in_variance - a) + (pair.out_variance - b);
            inherited += std::sqrt(a + b);
            if (sum > unit * std::sqrt(variance + inherited * inherited)) {
                count = j + 1;
                sum = variance = inherited = 0;
            }
        }
        for (size_t j = 0; j < count; ++j) {
            const Entry& in = hot[pairs[j].in];
            const Entry& out = cold[pairs[j].out];
            moves.push_back({in.id, out.id, path.from, path.to, pairs[j].gain});
            taken[in.id] = taken[out.id] = 1;
            budget.spend(path.from, path.to, bytes);
            // The next route and the next decision see what is left.
            if (layered)
                exchange(settled, lead, stride, path, in.id / experts_, in.probability, out.id / experts_,
                         forecast.hit[out.id], true);
        }
    }
    return moves;
}

double LayerLedger::record(Migration::Hinge& sum, double& volume, Migration::Hinge& price, double keep,
                           const Sample& s) const {
    const double exposed = std::min(s.cost_ms, s.lead_ms);
    sum.cover_ms = sum.cover_ms * keep + s.cover_ms;
    sum.service_ms = sum.service_ms * keep + s.service_ms;
    sum.exposed_ms = sum.exposed_ms * keep + exposed;
    sum.slack_ms = sum.slack_ms * keep + (exposed > 0 ? 0 : std::max(0.0, s.spare_ms));
    sum.share = sum.share * keep + (exposed > 0 ? s.volume : 0);
    sum.waited = sum.waited * keep + (exposed > 0);
    volume = volume * keep + s.volume;
    price = {sum.cover_ms / windows, sum.service_ms / windows, sum.exposed_ms / windows,
             sum.slack_ms / windows, volume > 0 ? sum.share / volume : 0, sum.waited / windows};
    if (exposed > price.exposed_ms) {
        price.exposed_ms = exposed;
        price.slack_ms = 0;
        price.waited = 1;
    }
    return exposed;
}

void LayerLedger::observe(Migration::Window& w, double keep, double head_ms) {
    const size_t stride = w.lanes.size(), layers = routed.size();
    if (!stride || !layers) return;
    if (sums.size() != layers * stride) {
        sums.assign(layers * stride, {});
        bytes.assign(sums.size(), 0);
        reads.assign(layers, {});
        read_bytes.assign(layers, 0);
        windows = squares = 0;
    }
    windows = windows * keep + 1;
    squares = squares * keep * keep + 1;
    w.layers.resize(sums.size());
    w.disk_layers.resize(layers);
    w.cover_ms = head_ms;
    for (auto& lane : w.lanes) {
        lane.occupied_bytes = 0;
        lane.refill.age(keep);
    }
    seen.begin(Phase::Decode, seen.slots, seen.rows);
    seen.wall_ms = head_ms;
    auto& main = w.lanes.front();
    for (size_t l = 0; l < layers; ++l) {
        auto& m = seen.layer(l);
        const auto& r = routed[l];
        const double local = r.main * main.service_ms_per_byte;
        const double stage = duration(r.staged, main.bytes_ms);
        m.staged(r.staged, stage, stage - local);
        m.cover_ms = std::max(local, stage) + r.staged * main.service_ms_per_byte;
        const double cpu = r.pool_ms > 0 ? r.pool_ms : r.host * w.host_ms_per_byte;
        m.cpu(cpu, cpu - m.cover_ms);
        const double io = r.read_ms > 0 ? r.read_ms : r.disk * w.disk_ms_per_byte;
        if (io > 0) m.peer(Migration::disk, io, io - m.cover_ms);
        if (r.lane) {
            auto& p = w.lanes[r.lane];
            p.occupied_bytes += r.peer_fetch;
            const double service = std::max(r.peer * p.service_ms_per_byte, duration(r.peer_fetch, p.bytes_ms))
                                 + r.peer_fetch * p.service_ms_per_byte;
            m.peer((int) r.lane, service, service - m.cover_ms);
        }
        const auto join = m.join();
        m.wait_ms = join.first_ms;
        // Charge covered staging as occupied bytes. The exposed tail
        // is outside the core interval and cannot fund more copies.
        main.occupied_bytes += std::min(local, stage) * main.bytes_ms;
        seen.host.record(r.staged, stage, m.staged_exposed_ms);
        seen.wall_ms += m.cover_ms + m.wait_ms;
        w.cover_ms += m.cover_ms - m.staged_exposed_ms;
        const auto charge = [&](int id, double n, double service, double price, Migration::Hinge& sum,
                                double& volume, Migration::Hinge& h) {
            const bool last = id == join.last;
            const double lead = (last ? join.marginal_ms() : 0) + (id == -1 ? m.staged_exposed_ms : 0);
            const double others = last ? join.second_ms : join.first_ms;
            const double exposed = record(sum, volume, h, keep, {m.cover_ms, service, m.cover_ms + others - service,
                                                                 lead, n * price, n});
            if (id > 0) {
                w.lanes[id].refill.pending_ms += lead - exposed;
                w.lanes[id].refill.fraction += exposed;
            }
        };
        const size_t base = l * stride;
        charge(-1, r.host + r.staged + r.peer_fetch, std::max(cpu, stage), w.host_ms_per_byte,
               sums[base], bytes[base], w.layers[base]);
        charge(Migration::disk, r.disk, io, w.disk_ms_per_byte, reads[l], read_bytes[l], w.disk_layers[l]);
        for (size_t d = 1; d < stride; ++d) {
            const double service = d == r.lane ? m.peers.back().service_ms : 0;
            charge((int) d, d == r.lane ? r.peer : 0, service, w.lanes[d].service_ms_per_byte,
                   sums[base + d], bytes[base + d], w.layers[base + d]);
        }
    }
    main.interference_ms_per_byte = duration(duration(seen.host.exposed.ms, seen.wall_ms), main.bytes_ms);
    for (auto& lane : w.lanes) lane.refill.fraction = duration(lane.refill.fraction, w.cover_ms);
    Migration::regularize(w.layers, stride, windows * windows / squares);
    Migration::regularize(w.disk_layers, 1, windows * windows / squares);
    std::fill(routed.begin(), routed.end(), Routes{});
}

// A layer ends max(0, service - cover) late. Its mean over windows hides
// that hinge: a layer that never waits gains nothing from another expert,
// and one with cover to spare can lose experts for free only up to that
// spare. Keep, per layer and producer, the mean overhang that only this
// producer could remove and the mean growth it could absorb, smoothed
// over the routing recurrence like the demand they are priced against.
void LayerLedger::observe(Migration::Window& w, double keep, const std::vector<Observation::Layer>& clocks,
                          size_t layers, const std::vector<int>& devices, const std::vector<double>& memory,
                          bool replay) {
    const size_t stride = w.lanes.size(), tiers = stride + 1;
    // A graph that rang no layer timed nothing. Replay never reads clocks.
    if (!replay && std::none_of(clocks.begin(), clocks.end(), [](const auto& l) { return l.cover_ms > 0; })) return;
    if (sums.size() != layers * stride) {
        sums.assign(layers * stride, {});
        bytes.assign(layers * stride, 0);
        rate_ms.assign(tiers, 0);
        rate_bytes.assign(tiers, 0);
        windows = squares = 0;
        w.layers.assign(layers * stride, {});
    }
    windows = windows * keep + 1;
    squares = squares * keep * keep + 1;
    // A peer's clocks name its card. The primary's own share is the cover.
    const auto lane_of = [&](int device) {
        for (size_t d = 1; d < stride && d < devices.size(); ++d)
            if (devices[d] == device) return d;
        return stride;
    };
    // A hit's own cost comes from the whole window, where every tier has
    // enough routes to measure it. The pool and a staged copy serve the
    // host's experts side by side. Unmeasured tiers start from topology.
    for (size_t d = 0; d < tiers; ++d) {
        rate_ms[d] *= keep;
        rate_bytes[d] *= keep;
        for (size_t l = 0; l < layers; ++l) rate_bytes[d] += tier_bytes[l * tiers + d];
    }
    for (size_t l = 0; !replay && l < clocks.size() && l < layers; ++l) {
        const auto& m = clocks[l];
        rate_ms[0] += std::max(m.cpu_ms, m.staged_ms);
        rate_ms[stride] += std::max(0.0, m.cover_ms - m.staged_exposed_ms);
        for (const auto& p : m.peers)
            if (const size_t d = lane_of(p.device); d < stride) rate_ms[d] += p.service_ms;
    }
    const auto rate = [&](size_t d, double bytes_ms) {
        if (!replay && rate_bytes[d] > 0 && rate_ms[d] > 0) return rate_ms[d] / rate_bytes[d];
        return bytes_ms > 0 ? 1 / bytes_ms : 0;
    };
    w.host_ms_per_byte = rate(0, w.lanes[0].bytes_ms);
    for (size_t d = 1; d < stride; ++d) w.lanes[d].service_ms_per_byte = rate(d, memory[d]);
    w.lanes[0].service_ms_per_byte = rate(stride, memory[0]);

    std::vector<double> service(stride), tail(stride);
    pool_ms *= keep;
    pool_bytes *= keep;
    pool_late *= keep;
    for (size_t l = 0; l < layers; ++l) {
        const double* routes = tier_bytes.data() + l * tiers;
        double cover = 0, staged = 0, staged_exposed = 0;
        std::fill(service.begin(), service.end(), 0.0);
        std::fill(tail.begin(), tail.end(), 0.0);
        if (replay) {
            // The primary reads its own share from VRAM while the host's
            // crosses the link and each peer reads its own memory.
            cover = memory[0] > 0 ? routes[stride] / memory[0] : 0;
            service[0] = w.lanes[0].bytes_ms > 0 ? routes[0] / w.lanes[0].bytes_ms : 0;
            for (size_t d = 1; d < stride; ++d) service[d] = memory[d] > 0 ? routes[d] / memory[d] : 0;
            for (size_t d = 0; d < stride; ++d) tail[d] = std::max(0.0, service[d] - cover);
        } else if (l < clocks.size()) {
            const auto& m = clocks[l];
            cover = m.cover_ms;
            staged = m.staged_ms;
            staged_exposed = m.staged_exposed_ms;
            service[0] = m.cpu_ms;
            tail[0] = m.cpu_tail_ms;
            for (const auto& p : m.peers)
                if (const size_t d = lane_of(p.device); d < stride) { service[d] = p.service_ms; tail[d] = p.tail_ms; }
        }
        // Producers run side by side. Only the last one holds the layer,
        // and only for its lead over the next. A staged copy holds the
        // device itself and adds to whatever the host's rows cost.
        size_t last = 0;
        double first = 0, second = 0;
        for (size_t d = 0; d < stride; ++d) {
            if (tail[d] > first) { second = first; first = tail[d]; last = d; }
            else second = std::max(second, tail[d]);
        }
        if (!replay && l < clocks.size()) {
            const double pool = std::max(0.0, routes[0] - (double) clocks[l].staged_bytes);
            pool_ms += clocks[l].cpu_ms;
            pool_bytes += pool;
            if (!last && first > second) pool_late += pool;
        }
        for (size_t d = 0; d < stride; ++d) {
            const double others = d == last ? second : first;
            const double lead = (d == last ? first - second : 0) + (d ? 0 : staged_exposed);
            const double cost = routes[d] * (d ? w.lanes[d].service_ms_per_byte : w.host_ms_per_byte);
            const double exposed = record(sums[l * stride + d], bytes[l * stride + d], w.layers[l * stride + d], keep,
                                          {cover, d ? service[d] : std::max(service[d], staged),
                                           cover + others - service[d], lead, cost, routes[d]});
            // Only the part beyond the routed work can be due to a
            // queued refill. Discard it unless a timed copy confirms it.
            if (d && !replay) w.lanes[d].refill.pending_ms += lead - exposed;
        }
    }
    // Decayed means weigh recent windows more. Their evidence is that of
    // (sum of weights)^2 / (sum of squared weights) equal windows.
    Migration::regularize(w.layers, stride, windows * windows / squares);
}

void LayerLedger::remap(Migration::Window& w, std::vector<size_t> from, size_t previous) {
    const size_t width = from.size();
    from.push_back(previous);
    const auto move = [&](auto& data, size_t extra) {
        if (data.empty()) return;
        const size_t stride = previous + extra, rows = data.size() / stride;
        auto old = std::move(data);
        data.assign(rows * (width + extra), {});
        for (size_t row = 0; row < rows; ++row)
            for (size_t i = 0; i < width + extra; ++i)
                if (from[i] < stride) data[row * (width + extra) + i] = old[row * stride + from[i]];
    };
    move(w.layers, 0);
    move(sums, 0);
    move(bytes, 0);
    move(tier_bytes, 1);
    move(rate_bytes, 1);
    move(rate_ms, 1);
}

void LayerLedger::settle(Migration::Window& w, const Migration& migration) {
    const auto debit = [&](auto& book, auto& prices, const auto& left) {
        if (left.size() != book.size() || prices.size() != book.size()) return;
        for (size_t i = 0; i < left.size(); ++i) {
            auto& sum = book[i];
            const auto& h = left[i];
            const auto& was = prices[i];
            sum.service_ms = std::max(0.0, sum.service_ms + (h.service_ms - was.service_ms) * windows);
            sum.exposed_ms = std::max(0.0, sum.exposed_ms + (h.exposed_ms - was.exposed_ms) * windows);
            sum.slack_ms = std::max(0.0, sum.slack_ms + (h.slack_ms - was.slack_ms) * windows);
        }
        prices = left;
    };
    debit(sums, w.layers, migration.settled());
    debit(reads, w.disk_layers, migration.settled_disk());
}

}  // namespace basalt::core::plan
