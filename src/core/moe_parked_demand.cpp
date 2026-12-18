// src/core/moe_parked_demand.cpp - see include/basalt/core/moe/parked_demand.hpp.
#include "basalt/core/moe/parked_demand.hpp"

#include "basalt/core/conversation_cache.hpp"

#include <algorithm>

namespace basalt::core::moe {

ParkedDemand::Clock ParkedDemand::Clock::read(bool replay, double row_ms) {
    return {replay, row_ms, replay ? 0 : conversation_monotonic_ns()};
}

void ParkedDemand::protect(plan::Migration& migration, const plan::SessionDemand& demand,
                           const ConversationCache* parked, size_t offset, double refill_ms, const Clock& clock,
                           int rows, const std::vector<float>& recent) {
    auto& score = migration.parked;
    if (!parked || !parked->size() || !demand.size() || !(refill_ms > 0)) {
        profiles_.clear();
        score = recent;
        return;
    }
    // The RAM queue is in admission order. Merge it with the decoded
    // profiles, dropping departures and unpacking each new admission once.
    score.assign(demand.size(), 0);
    double total = 0, peak = 0;
    auto it = profiles_.begin();
    for (const auto& entry : parked->entries()) {
        while (it != profiles_.end() && it->first < entry.park_id) it = profiles_.erase(it);
        if (it == profiles_.end() || it->first != entry.park_id) {
            it = profiles_.try_emplace(it, entry.park_id);
            const auto& bytes = entry.live.state_a;
            if (bytes.size() >= offset + demand.bytes()) demand.load(it->second, bytes.data() + offset, demand.bytes());
        }
        const auto& profile = (it++)->second;
        if (!profile.mass) continue;
        const double idle = clock.replay ? (parked->epoch() - entry.parked_epoch) * clock.row_ms
                                         : (clock.now_ns - entry.parked_at) / 1e6;
        const double exact = refill_ms / (idle + refill_ms);
        const double weight = round_ ? (double) (float) exact : exact;
        total += weight;
        peak = std::max(peak, weight);
        const float share = (float) weight;
        for (size_t i = 0; i < score.size(); ++i) score[i] += share * profile.p[i];
    }
    profiles_.erase(it, profiles_.end());
    migration.finish_parked(total, peak, rows, recent);
}

}  // namespace basalt::core::moe
