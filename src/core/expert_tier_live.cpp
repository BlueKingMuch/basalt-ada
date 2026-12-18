// Live changes run on the serving thread between windows. A block keeps its
// layers across drains, even when its free memory changes on reattach.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

namespace basalt::core {

int ExpertTier::peer_local(int layer, int index) const {
    return policy::local_slot(blocks_, (int) peer_owner_[layer].size(), layer, index);
}

int ExpertTier::peer_width() const {
    size_t width = 0;
    for (const auto& layer : peer_owner_) width = std::max(width, layer.size());
    return (int) width;
}

bool ExpertTier::open_peer_slots(size_t c, int per_layer, uint64_t keep, std::string& err) {
    auto& p = *peers_[c];
    std::vector<int64_t> sizes;
    uint64_t largest = 0;
    for (int l = blocks_.lo[c]; l < blocks_.hi[c]; ++l) {
        const auto bytes = s_.layers[l].blob_bytes;
        sizes.insert(sizes.end(), per_layer, (int64_t) bytes);
        largest = std::max(largest, bytes);
    }
    if (!largest || !p.open_slots(sizes, err)) return false;
    for (int l = blocks_.lo[c]; l < blocks_.hi[c]; ++l) peer_owner_[l].assign(per_layer, -1);

    const uint64_t stride = (largest + 255) / 256 * 256;
    const int n = (int) policy::slots_beside(p.room(), keep, stride, std::min<int64_t>(n_expert_, p.capacity()));
    std::string why;
    if (n && !p.open_scratch(n, largest, why))
        basalt::log::warn(s_.area.c_str(), "peer GPU %d fetch scratch unavailable: %s", p.device(), why.c_str());
    return true;
}

std::vector<model::ModelSession::PeerState> ExpertTier::peer_state() const {
    std::vector<model::ModelSession::PeerState> result;
    for (size_t c = 0; c < peers_.size(); ++c) {
        const auto& live = live_peers_[c];
        const auto& p = peers_[c];
        const size_t slots = p ? (size_t) p->cache().slots() : 0;
        result.push_back({s_.gpus.cards[c + 1].device, live.reserve_mib, slots, live.resident,
                          slots - live.resident, p ? (uint64_t) p->cache().mapped_bytes() : 0,
                          p != nullptr, slots > live.resident});
    }
    return result;
}

void ExpertTier::release_seed(const Seed& seed) {
    seeding_[(size_t) seed.layer * n_expert_ + seed.expert] = 0;
    if (seed.place >= 0) ram_busy_[seed.place] &= ~Seeding;
}

void ExpertTier::close_seed(size_t c) {
    auto& live = live_peers_[c];
    for (const Seed& seed : live.pending) release_seed(seed);
    live.pending.clear();
    live.mark = -1;
    if (live.reader && live.reader->busy()) release_seed(live.cold);
    live.reader.reset();   // the file worker owns the staging until its read completes
    if (live.stage) cudaFreeHost(live.stage);
    live.stage = nullptr;
}

bool ExpertTier::drain_peer(size_t c, std::string& err) {
    auto& p = peers_[c];
    if (!p) return true;
    if (!p->finish(nullptr, err) || !p->read_wait(err)) return false;
    close_seed(c);
    // Discard the device homes. The immutable pack backs every former owner.
    // In particular, do not issue the remaining pieces of a queued swap.
    std::erase_if(peer_moves_, [&](const PeerMove& m) {
        if ((size_t) layer_card_[m.layer] != c) return false;
        ram_busy_[ram_idx_[m.in]] &= ~Moving;
        if (!m.copy) {
            if (m.retired) ram_idx_[m.out] = -1;
            ram_busy_[m.place] &= ~Moving;
            return_spare(m.place);
        }
        return true;
    });
    if (fetch_peer_ == p.get()) fetch_peer_ = nullptr;
    for (int l = blocks_.lo[c]; l < blocks_.hi[c]; ++l) peer_owner_[l].clear();
    const int dev = p->device();
    if (shares_[c]) shares_[c]->close_device();
    p->close();   // includes the scratch fetch stream
    std::erase_if(fetching_, [&](const FetchSource& f) {
        if (f.peer != p.get()) return false;
        ram_busy_[f.place] &= ~PeerFetch;
        return true;
    });
    p.reset();
    live_peers_[c].resident = 0;
    const OnDevice on(dev);
    cudaMemPool_t pool;
    if (cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess) cudaMemPoolTrimTo(pool, 0);
    (void) cudaGetLastError();
    return true;
}

model::Result ExpertTier::change_peer(int device, bool attach, int64_t reserve_mib) {
    size_t c = 0;
    while (c < peers_.size() && s_.gpus.cards[c + 1].device != device) ++c;
    if (c == peers_.size()) return {model::Status::Refused, "unknown peer"};
    if (attach == (peers_[c] != nullptr)) return {};
    observe_demand();
    cadence_.dirty = true;
    const auto start = std::chrono::steady_clock::now();
    std::string err;
    if (!attach) {
        if (!drain_peer(c, err)) return {model::Status::Error, err};
    } else {
        const int64_t reserve = reserve_mib < 0 ? s_.peer_reserve_mib : reserve_mib;
        if ((uint64_t) reserve > (UINT64_MAX >> 20)) return {model::Status::Refused, "invalid peer reserve"};
        const uint64_t keep = (uint64_t) reserve << 20;
        // Only this block changes. Size it after the actual execution and prompt buffers.
        uint64_t unit = 0;
        std::map<uint64_t, int> counts, room;
        for (int l = blocks_.lo[c]; l < blocks_.hi[c]; ++l) {
            const auto bytes = s_.layers[l].blob_bytes;
            unit += (bytes + 255) / 256 * 256;
            ++counts[bytes];
            room[bytes] += n_expert_;
        }
        for (int idx : owner_)
            if (idx >= 0 && layer_card_[idx / n_expert_] == (int) c) --room[s_.layers[idx / n_expert_].blob_bytes];
        int64_t most = n_expert_;
        for (auto [bytes, n] : counts) most = std::min<int64_t>(most, room[bytes] / n);
        const bool opened = peer_card(c + 1, device, err);
        const int n = opened ? (int) policy::slots_beside(peer_room(c + 1), keep, unit, most) : 0;
        if (!n || !open_peer_slots(c, n, keep, err)) {
            std::string ignored;
            drain_peer(c, ignored);
            if (err.empty()) err = "no room for a peer block above the reserve";
            return {model::Status::Refused, err};
        }
        live_peers_[c].reserve_mib = reserve;
        fill_share_rates();
    }
    publish_slots();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    basalt::log::info("basalt peer", "CUDA%d %s slots=%lld ms=%.2f", device, attach ? "attached" : "drained",
                      peers_[c] ? (long long) peers_[c]->cache().slots() : 0, ms);
    return {};
}

bool ExpertTier::refill_peer(size_t c, std::string& err) {
    auto& live = live_peers_[c];
    auto& p = *peers_[c];
    const int lo = blocks_.lo[c], layers = blocks_.hi[c] - lo;
    const size_t slots = (size_t) p.cache().slots();
    auto& link = live.refill_h2d;
    if (link <= 0) link = s_.gpus.cards[c + 1].h2d;
    if (!live.pending.empty()) {
        if (!p.read_ready(live.mark)) return true;
        double bytes, ms;
        if (!s_.reproducible && link <= 0 && p.copy_time(bytes, ms)) {
            link = bytes * 1e3 / ms;
            for (int l = lo; l < lo + layers; ++l) rates_[l].link1 = link;
            basalt::log::info("basalt peer", "CUDA%d refill link %.2f GB/s", p.device(), link / 1e9);
        }
        for (const Seed& seed : live.pending) {
            p.admit(seed.layer, seed.expert, seed.slot);
            const int width = (int) peer_owner_[lo].size();
            peer_owner_[lo + seed.slot / width][seed.slot % width] = seed.layer * n_expert_ + seed.expert;
            release_seed(seed);
            ++live.resident;
        }
        live.pending.clear();
        if (live.resident == slots) {
            close_seed(c);
            return true;
        }
    }

    // One outstanding slice per link. The latency budget bounds the DMA a
    // drain can encounter. A single blob is the minimum useful transaction.
    const double slice = std::chrono::duration<double>(std::chrono::milliseconds(40)).count();
    const double budget = rates_[lo].link1 * slice;
    std::map<uint64_t, std::vector<int>> vacancies;
    for (int l = lo; l < lo + layers; ++l)
        for (int s = 0; s < (int) peer_owner_[l].size(); ++s)
            if (peer_owner_[l][s] < 0) vacancies[s_.layers[l].blob_bytes].push_back(peer_local(l, s));

    // Re-evaluate the live cohort and returning prefixes at each slice.
    std::vector<uint8_t> eligible(res_.size());
    if (!live.reader || !live.reader->busy()) {
        for (int l = lo; l < lo + layers; ++l)
            for (int e = 0; e < n_expert_; ++e) {
                const int idx = l * n_expert_ + e, place = ram_idx_[idx];
                eligible[idx] = !seeding_[idx] && !held(l, e) && (place < 0 || !ram_busy_[place]);
            }
    } else if (!live.reader->ready()) return true;
    std::vector<plan::SessionDemand::Active> hot;
    for (const auto& s : active_) hot.push_back({&s.slot->profile, s.rows});
    protect_parked(std::max(1, (int) ledger_.seen.rows));
    auto order = demand_.peer_order(hot, migration_.parked, eligible, {});
    if (hot.empty()) std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return observed_[a] > observed_[b];
    });
    std::stable_partition(order.begin(), order.end(), [&](int idx) { return ram_idx_[idx] >= 0; });
    auto it = order.begin();
    uint64_t sent = 0;
    while (live.resident + live.pending.size() < slots) {
        Seed seed{};
        uint64_t bytes;
        const uint8_t* src = nullptr;
        if (live.reader && live.reader->busy()) {
            if (!live.reader->ready()) break;
            if (!live.reader->wait(err)) {
                release_seed(live.cold);
                return false;
            }
            seed = live.cold;
            bytes = s_.layers[seed.layer].blob_bytes;
            src = live.stage;
        } else {
            while (it != order.end() && vacancies[s_.layers[*it / n_expert_].blob_bytes].empty()) ++it;
            if (it == order.end()) break;
            const int idx = *it++, l = idx / n_expert_;
            const size_t base = (size_t) l * n_expert_;
            bytes = s_.layers[l].blob_bytes;
            if (sent && sent + bytes > budget) break;
            auto& free = vacancies[bytes];
            seed = {l, idx % n_expert_, free.back(), ram_idx_[idx]};
            free.pop_back();
            if (seed.place < 0) {
                // A RAM-starved block can still make progress without a file
                // fault on the serving thread or an eviction from the RAM pool.
                if (sent) break;
                if (!live.reader) {
                    live.reader = std::make_unique<FileReads>();
                    if (!live.reader->open(s_.path, s_.fd, err)) return false;
                    const auto largest = *std::max_element(ram_stride_.begin(), ram_stride_.end());
                    if (cudaHostAlloc(&live.stage, largest, cudaHostAllocPortable) != cudaSuccess) {
                        (void) cudaGetLastError();
                        err = "cannot pin the peer refill buffer";
                        return false;
                    }
                }
                live.cold = seed;
                seeding_[base + seed.expert] = 1;
                live.reader->start({{file_offset(l, seed.expert), bytes, live.stage}});
                break;
            }
            seeding_[base + seed.expert] = 1;
            ram_busy_[seed.place] |= Seeding;
            src = blob_of(l, seed.expert);
        }
        // The drained start deliberately skipped the startup H2D probe. Its first
        // real blob calibrates the remaining slices without any extra traffic.
        const int slot = seed.slot;
        if (link <= 0) p.sample_slot_in(slot, src, bytes);
        else p.slot_in(slot, src, 0, bytes);
        live.pending.push_back(seed);
        sent += bytes;
        if (link <= 0 || seed.place < 0) break;   // one sample or one file staging buffer
    }
    if (!live.pending.empty()) live.mark = p.mark_in();
    return true;
}

bool ExpertTier::refill_peers() {
    bool more = false;
    for (size_t c = 0; c < peers_.size(); ++c) {
        if (!peers_[c] || live_peers_[c].resident == (size_t) peers_[c]->cache().slots()) continue;
        std::string err;
        if (!refill_peer(c, err)) {
            basalt::log::warn("basalt peer", "refill failed: %s", err.c_str());
            if (!drain_peer(c, err)) basalt::log::error("basalt peer", "%s", err.c_str());
            publish_slots();
        }
        more |= peers_[c] && live_peers_[c].resident < (size_t) peers_[c]->cache().slots();
    }
    return more;
}

}  // namespace basalt::core
