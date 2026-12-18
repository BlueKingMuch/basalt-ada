#pragma once

#include "basalt/core/moe/loan_plan.hpp"
#include "basalt/core/plan/rates.hpp"
#include <limits>

namespace basalt::core::plan {

// Free memory excludes the reusable allocation. A loan is a contiguous
// cache suffix and cannot be combined with a private allocation.
struct PrefillBudget {
    uint64_t free = 0, reusable = 0, floor = 0, spare_clock = 0, idle_clock = 0;
    int64_t slots = 0, min_keep = -1;
    double picked = 0, layout_ms = 0, refill_ms_per_byte = 0;
    int64_t rounds = 0;
    bool reproducible = false;

    uint64_t shortfall(uint64_t bytes) const {
        const auto room = free + reusable;
        return bytes > room ? bytes - room + floor : floor - std::min(floor, room - bytes);
    }
};

struct PrefillLoan {
    int64_t slots = 0;
    uint64_t payload = 0;
    double miss_ms = 0;  // expected decode misses per window
};

struct PrefillLayout {
    int64_t chunk = 0, head = 0;
    int stages = 0;
    uint64_t bytes = 0, reclaim = 0;
    PrefillLoan loan;
    double core_ms = 0, kv_ms = 0, stream_bytes = 0, stream_ms = 0;
    double refill_ms = 0, rewarm_ms = 0, tail_ms = 0;
    double total_ms() const { return core_ms + kv_ms + stream_ms + refill_ms + rewarm_ms + tail_ms; }
    uint64_t loan_cost_bytes() const {
        const double bytes = loan.payload + std::ceil(stream_bytes);
        constexpr auto max = (std::numeric_limits<uint64_t>::max)();
        return bytes >= (double) max ? max : (uint64_t) bytes;
    }
};

// The caller supplies the topology-only core and link rates in reproducible
// mode. Size a chunk once, then price both KV pipeline depths and both
// backing stores. The grid includes every rounded equal division of the read.
template <class Size, class Tail>
PrefillLayout choose_prefill_layout(const PrefillCost& cost, const PrefillBudget& budget,
                                    int64_t pos, int64_t tokens, int64_t cap, int64_t head,
                                    bool fixed, Size&& size, Tail&& tail) {
    PrefillLayout best;
    if (pos < 0 || tokens <= 0 || cap <= 0) return best;
    const auto consider = [&](const PrefillLayout& p) {
        if (!std::isfinite(p.total_ms())) return;
        if (!best.chunk || p.total_ms() < best.total_ms() ||
            (p.total_ms() == best.total_ms() && p.bytes < best.bytes)) best = p;
    };
    constexpr auto grid = moe::kChunkGrid;
    const auto limit = fixed || tokens >= cap ? cap : std::min(cap, ((tokens - 1) / grid + 1) * grid);
    for (auto chunk = limit; chunk > 0; chunk = (chunk - 1) / grid * grid) {
        const auto layout = size(chunk);
        const auto first = tokens > chunk && head > 0 && head < chunk ? head : 0;
        for (int stages = 1; stages <= layout.stages; ++stages) {
            PrefillLayout p;
            p.chunk = chunk;
            p.head = first;
            p.stages = stages;
            p.bytes = stages == 1 ? layout.single().bytes : layout.bytes;
            if (!p.bytes) continue;
            const auto reclaim = budget.shortfall(p.bytes);
            const auto loan = budget.min_keep >= 0 ? tail(p.bytes) : PrefillLoan{};
            const bool can_lend = loan.slots > 0 && loan.slots <= budget.slots - budget.min_keep;
            if (reclaim > budget.spare_clock && !can_lend) continue;
            double unions = 0;
            for (int64_t at = 0; at < tokens;) {
                const auto n = std::min(tokens - at, at == 0 && first ? first : chunk);
                const double core = cost.core_ms(n, pos + at);
                p.core_ms += core;
                p.kv_ms += cost.kv_exposed_ms(core, cost.history_bytes(pos + at), stages);
                if (can_lend && budget.picked > 0)
                    unions += budget.picked < 1 ? -std::expm1(n * std::log1p(-budget.picked)) : 1.0;
                at += n;
            }
            if (reclaim <= budget.spare_clock) {
                auto own = p;
                own.reclaim = reclaim;
                own.rewarm_ms = cost.transfer_ms(reclaim - std::min(reclaim, budget.idle_clock));
                consider(own);
            }
            if (can_lend) {
                p.loan = loan;
                p.stream_bytes = unions * loan.payload;
                p.stream_ms = cost.transfer_ms(p.stream_bytes);
                p.refill_ms = budget.reproducible ? cost.transfer_ms(loan.payload)
                    : budget.layout_ms + (budget.refill_ms_per_byte > 0 ? budget.refill_ms_per_byte * loan.payload
                                                                          : cost.transfer_ms(loan.payload));
                p.tail_ms = budget.rounds * (budget.reproducible ? cost.transfer_ms(loan.payload * budget.picked)
                                                                 : loan.miss_ms);
                consider(p);
            }
        }
        if (fixed) break;
    }
    return best;
}

}  // namespace basalt::core::plan
