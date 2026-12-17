// Arena transfer for sessions with mapped positional caches and fixed-size running state.
#pragma once

#include "basalt/core/kv_tier_pool.hpp"
#include "basalt/model/adapter.hpp"

namespace basalt::model {

template<class Base>
class KvTierSession : public Base {
    virtual bool mapped_cells(int64_t pos, core::KvTierView& view, std::string& err) = 0;
    virtual void cells_restored(int64_t pos) = 0;

protected:
    core::NvmeCleanTracker clean_;

public:
    bool direct_arena_kv_capable() const override { return true; }

    Result park_direct_arena(core::ConversationStore& store, const core::ConversationCheckpoint& live,
                             const std::vector<core::ConversationCheckpoint>& checkpoints, bool cvec,
                             bool& parked) override {
        core::KvTierView view;
        std::string err;
        parked = mapped_cells((int64_t) live.ids.size(), view, err) &&
                 view.park(store, clean_, live, checkpoints, cvec, err);
        return parked ? Result{} : Result{Status::Error, err};
    }
    Result restore_direct_arena(core::ConversationStore& store, const core::ConversationStore::Match& match,
                                core::ConversationCheckpoint& live, std::vector<core::ConversationCheckpoint>& checkpoints,
                                bool& cvec) override {
        if (const auto r = this->kv_back(match.tokens); !r.ok()) return r;
        core::KvTierView view;
        std::string err;
        if (!mapped_cells(match.tokens, view, err) ||
            !view.resume(store, clean_, match, this->running_bytes(), live, checkpoints, cvec, err))
            return {Status::Error, err};
        cells_restored(match.tokens);
        return {};
    }
};

}  // namespace basalt::model
