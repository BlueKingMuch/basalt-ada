// include/basalt/core/moe/parked_demand.hpp - what the conversations parked in RAM may route when they return.
#pragma once

#include "basalt/core/plan/migration.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

namespace basalt::core {
class ConversationCache;
}

namespace basalt::core::moe {

// A parked conversation weighs refill / (idle + refill): the chance that it
// returns before the primary cache could have been refilled once. Its
// profile is decoded once per park, merged in the cache's admission order,
// and forgotten when the conversation leaves the cache.
class ParkedDemand {
public:
    // How long a conversation has been idle. Replay counts the rows routed
    // since it parked, at row_ms each, and never reads a clock.
    struct Clock {
        bool replay = false;
        double row_ms = 0;
        uint64_t now_ns = 0;
        static Clock read(bool replay, double row_ms);
    };
    // round: each weight is rounded to float before the queue's total and
    // peak add it up, as one serving path has always priced it. Replay keeps
    // either path bit for bit.
    explicit ParkedDemand(bool round = false) : round_(round) {}

    // Writes migration.parked for `rows` routed rows per window. The profile
    // sits `offset` bytes into each parked conversation's first running
    // state. Without a parked conversation, a demand or a refill time the
    // recent hits stand in.
    void protect(plan::Migration& migration, const plan::SessionDemand& demand, const ConversationCache* parked,
                 size_t offset, double refill_ms, const Clock& clock, int rows, const std::vector<float>& recent);
    void clear() { profiles_.clear(); }
    size_t decoded() const { return profiles_.size(); }

private:
    std::map<uint64_t, plan::SessionDemand::Profile> profiles_;
    bool round_ = false;
};

}  // namespace basalt::core::moe
