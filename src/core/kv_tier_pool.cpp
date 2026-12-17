#include "basalt/core/kv_tier_pool.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::core {
namespace {

using Layout = ConversationStore::DirectKvLayer;

bool compatible(const Layout& a, const Layout& b) {
    return a.format == b.format && a.cells == b.cells && a.page_size == b.page_size &&
           a.heads == b.heads && a.head_dim == b.head_dim && a.pooled_rows == b.pooled_rows &&
           a.idx_dim == b.idx_dim && a.rate_row == b.rate_row &&
           std::equal(a.rate_cell, a.rate_cell + 4, b.rate_cell);
}

bool valid(const KvTierLayer& l, int64_t positions, int64_t extent, std::string& err) {
    if (positions <= 0 || l.page_size <= 0 || extent % l.page_size || l.cells < positions ||
        l.cells % l.page_size || l.cells - positions >= l.page_size) {
        err = "incompatible arena cell or page count";
        return false;
    }
    for (int k = 0; k < 5; ++k) {
        const uint64_t rate = k < 4 ? l.rate_cell[k] : l.rate_row;
        const int64_t units = k < 4 ? l.cells : l.pooled_rows;
        if (rate && (!l.plane[k] || units <= 0 || (uint64_t) units > SIZE_MAX / rate)) {
            err = "invalid arena plane";
            return false;
        }
    }
    return true;
}

template<bool down, class Byte>
bool transfer(const KvTierLayer& l, int k, int64_t first, int64_t count, Byte* host, std::string& err) {
    const int64_t units = k < 4 ? l.cells : l.pooled_rows;
    const size_t rate = k < 4 ? l.rate_cell[k] : l.rate_row;
    if (first < 0 || count < 0 || first > units || count > units - first || !rate) {
        err = "arena slice outside mapped layer";
        return false;
    }
    const size_t offset = first * rate;
    size_t bytes = count * rate;
    if (k == 4) {
        const size_t mapped = std::min(bytes, l.pooled_bytes - std::min(offset, l.pooled_bytes));
        if constexpr (down) std::memset(host + mapped, 0, bytes - mapped);
        bytes = mapped;
    }
    if (!bytes) return true;
    uint8_t* plane = l.plane[k] + offset;
    void* dst = plane;
    const void* src = host;
    if constexpr (down) { dst = host; src = plane; }
    if (l.device < 0) {
        std::memcpy(dst, src, bytes);
        return true;
    }
    const OnDevice on(l.device);
    const auto status = device_copy(dst, src, bytes, down ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice);
    if (status == cudaSuccess) return true;
    err = std::string("arena cell transfer: ") + cudaGetErrorString(status);
    return false;
}

}  // namespace

bool KvTierView::park(ConversationStore& store, NvmeCleanTracker& clean, const ConversationCheckpoint& live,
                      const std::vector<ConversationCheckpoint>& checkpoints, bool cvec, std::string& err) const {
    ConversationStore::DirectArenaPark req;
    for (const auto& layer : layers) {
        if (!valid(layer, (int64_t) live.ids.size(), store.extent_cells(), err)) return false;
        req.layers.push_back(layer);
    }
    req.live = live;
    req.checkpoints = checkpoints;
    req.cvec = cvec;
    req.clean_ekeys = clean.keys(store.extent_cells());
    req.read_kv_fallback = [this](size_t i, int k, int64_t at, int64_t n, uint8_t* dst, std::string& e) {
        return transfer<true>(layers[i], k, at, n, dst, e);
    };
    req.read_pooled = [this](size_t i, int64_t at, int64_t n, uint8_t* dst, std::string& e) {
        return transfer<true>(layers[i], 4, at, n, dst, e);
    };
    std::vector<uint64_t> keys;
    if (!store.put_arena_direct(std::move(req), &keys, err)) return false;
    clean.mark(store.extent_cells(), std::move(keys));
    return true;
}

bool KvTierView::resume(ConversationStore& store, NvmeCleanTracker& clean, const ConversationStore::Match& match,
                        size_t state_bytes, ConversationCheckpoint& live, std::vector<ConversationCheckpoint>& checkpoints,
                        bool& cvec, std::string& err) const {
    ConversationStore::DirectArenaResume req;
    req.prepare = [&](int64_t pos, const ConversationCheckpoint& saved, const ConversationCheckpoint* root,
                      const std::vector<Layout>& meta, std::vector<Layout>& targets, std::string& e) {
        if (saved.state_a.size() != state_bytes || (root && root->state_a.size() != state_bytes) ||
            meta.size() != layers.size()) {
            e = "arena checkpoint size or layer count mismatch";
            return false;
        }
        for (size_t i = 0; i < layers.size(); ++i) {
            if (!valid(layers[i], pos, store.extent_cells(), e)) return false;
            if (!compatible(meta[i], layers[i])) {
                e = "arena layer geometry mismatch";
                return false;
            }
            targets.push_back(layers[i]);
        }
        clean.invalidate_from(0);
        return true;
    };
    req.write_kv_fallback = [this](size_t i, int k, int64_t at, int64_t n, const uint8_t* src, std::string& e) {
        return transfer<false>(layers[i], k, at, n, src, e);
    };
    req.write_pooled = [this](size_t i, int64_t at, int64_t n, const uint8_t* src, std::string& e) {
        return transfer<false>(layers[i], 4, at, n, src, e);
    };
    if (!store.load_arena_direct(match, req, err)) return false;
    clean.mark(store.extent_cells(), std::move(req.loaded_ekeys));
    clean.invalidate_from(match.tokens);
    live = std::move(req.live);
    checkpoints = std::move(req.checkpoints);
    cvec = req.cvec;
    return true;
}

}  // namespace basalt::core
