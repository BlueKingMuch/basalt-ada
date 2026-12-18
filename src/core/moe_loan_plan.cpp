// src/core/moe_loan_plan.cpp - see include/basalt/core/moe/loan_plan.hpp.
#include "basalt/core/moe/loan_plan.hpp"

#include <algorithm>
#include <limits>
#include <map>

namespace basalt::core::moe {

LoanSplit split_loan(const std::vector<LentEntry>& lent, int64_t first) {
    LoanSplit s;
    for (const LentEntry& x : lent) (x.second >= first ? s.again : s.back).push_back(x);
    return s;
}

int64_t plan_routed_trades(const float* use, const int32_t* slot, const uint8_t* in_ram, const uint8_t* lent_out,
                           int32_t n, int64_t first, std::vector<RoutedTrade>& out) {
    int64_t routed = 0;
    std::vector<int32_t> hot, cold;
    for (int32_t ex = 0; ex < n; ++ex) {
        if (slot[ex] >= first) {
            if (use[ex] <= 0.0f) continue;
            ++routed;
            if (lent_out == nullptr || lent_out[ex] == 0 || in_ram[ex] != 0) hot.push_back(ex);
        } else if (slot[ex] >= 0 && in_ram[ex] != 0) {
            cold.push_back(ex);
        }
    }
    if (hot.empty() || cold.empty()) return routed;
    std::sort(hot.begin(), hot.end(), [&](int32_t a, int32_t b) { return use[a] > use[b]; });
    std::sort(cold.begin(), cold.end(), [&](int32_t a, int32_t b) {
        return use[a] != use[b] ? use[a] < use[b] : slot[a] > slot[b];   // then physical slot order
    });
    for (size_t k = 0; k < hot.size() && k < cold.size() && use[hot[k]] > use[cold[k]]; ++k)
        out.push_back({hot[k], cold[k], slot[hot[k]], slot[cold[k]], lent_out != nullptr && lent_out[hot[k]] != 0});
    return routed;
}

std::vector<LentEntry> guided_refill(const std::vector<LentEntry>& lent, const std::vector<int32_t>& original,
                                     const std::vector<uint64_t>& bytes, const std::vector<uint32_t>& counts,
                                     int64_t prompt_tokens, const std::vector<float>& usage, int64_t experts, int64_t top_k) {
    auto out = lent;
    if (counts.size() != original.size() || bytes.size() != counts.size() || prompt_tokens <= 0 ||
        experts <= 0 || top_k <= 0 || counts.size() % experts || (!usage.empty() && usage.size() != counts.size()))
        return out;

    // Each decoded row contributes top_k hits per layer. Its decay applies
    // equally to the hits and the number of rows behind them. Pool the two
    // rates with their observed row masses, including zero-hit experts.
    std::vector<double> rate(counts.size());
    for (size_t base = 0; base < counts.size(); base += experts) {
        double hits = 0;
        if (!usage.empty())
            for (size_t i = base; i < base + experts; ++i) hits += usage[i];
        const double rows = prompt_tokens + hits / top_k;
        for (size_t i = base; i < base + experts; ++i)
            rate[i] = (counts[i] + (usage.empty() ? 0.0 : usage[i])) / rows;
    }
    struct Group { std::vector<size_t> tail, available; };
    std::map<uint64_t, Group> groups;
    for (size_t j = 0; j < lent.size(); ++j) {
        const auto size = bytes[lent[j].first];
        if (size) groups[size].tail.push_back(j);
    }
    for (size_t i = 0; i < original.size(); ++i)
        if (original[i] < 0 && rate[i] > 0 && groups.count(bytes[i])) groups[bytes[i]].available.push_back(i);
    for (auto& entry : groups) {
        auto& [tail, available] = entry.second;
        std::stable_sort(tail.begin(), tail.end(), [&](size_t a, size_t b) {
            return rate[lent[a].first] < rate[lent[b].first];
        });
        std::stable_sort(available.begin(), available.end(), [&](size_t a, size_t b) { return rate[a] > rate[b]; });
        for (size_t j = 0; j < std::min(tail.size(), available.size()); ++j) {
            auto& target = out[tail[j]].first;
            if (rate[available[j]] <= rate[target]) break;
            target = (int32_t) available[j];
        }
    }
    return out;
}

bool own_buffers_fit(uint64_t free_bytes, uint64_t reserve_bytes, uint64_t need_bytes) {
    return need_bytes > 0 && free_bytes > reserve_bytes && need_bytes <= free_bytes - reserve_bytes;
}

int64_t cache_slots_for(uint64_t need, int64_t slots, int64_t bytes, const uint64_t* offsets, uint64_t blob) {
    if (need == 0) return 0;
    if (offsets != nullptr) {   // sized slots: from the end until they hold `need`
        if (slots <= 0 || bytes <= 0 || need > (uint64_t) bytes) return slots + 1;
        int64_t k = 0;
        while (k < slots && (uint64_t) (bytes - (int64_t) offsets[slots - k]) < need) ++k;
        return k;
    }
    if ((int64_t) blob <= 0) return slots + 1;
    return (int64_t) ((need - 1) / blob + 1);
}

int64_t request_chunk(int64_t tokens, int64_t max_chunk) {
    if (tokens <= 0 || max_chunk <= 0) return 0;
    const int64_t rounded = tokens > std::numeric_limits<int64_t>::max() - (kChunkGrid - 1)
                                ? tokens
                                : ((tokens + (kChunkGrid - 1)) / kChunkGrid) * kChunkGrid;
    return std::min(max_chunk, rounded);
}

}  // namespace basalt::core::moe
