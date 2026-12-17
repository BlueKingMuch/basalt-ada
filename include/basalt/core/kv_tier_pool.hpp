// Mapped session cells exposed to the arena for the duration of a synchronous transfer.
#pragma once

#include "basalt/core/conversation_store.hpp"

namespace basalt::core {

class NvmeCleanTracker {
    int64_t extent_ = 0;
    std::vector<uint64_t> keys_;

public:
    void invalidate_from(int64_t pos) {
        const size_t keep = pos > 0 && extent_ ? (size_t) (pos / extent_) : 0;
        if (keep < keys_.size()) keys_.resize(keep);
    }
    void mark(int64_t extent, std::vector<uint64_t> keys) {
        extent_ = extent;
        keys_ = std::move(keys);
    }
    const std::vector<uint64_t>* keys(int64_t extent) const { return extent == extent_ ? &keys_ : nullptr; }
};

/// The model owns the mappings and fences their streams. Only the unfinished pooled key can extend
/// past the mapped bytes. The arena represents its missing suffix with zeros.
struct KvTierLayer : ConversationStore::DirectKvLayer {
    int device = -1;   // host memory for a negative device
    uint8_t* plane[5] = {};   // K, V, their scales, pooled keys
    size_t pooled_bytes = 0;
};

struct KvTierView {
    std::vector<KvTierLayer> layers;

    bool park(ConversationStore& store, NvmeCleanTracker& clean, const ConversationCheckpoint& live,
              const std::vector<ConversationCheckpoint>& checkpoints, bool cvec, std::string& err) const;
    bool resume(ConversationStore& store, NvmeCleanTracker& clean, const ConversationStore::Match& match,
                size_t state_bytes, ConversationCheckpoint& live, std::vector<ConversationCheckpoint>& checkpoints,
                bool& cvec, std::string& err) const;
};

}  // namespace basalt::core
