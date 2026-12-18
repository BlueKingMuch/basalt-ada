// tests/core/moe_convergence_test.cpp - the MoE tiers' shared bookkeeping in core::moe against the copies each
// serving path kept before it: the batch engine's and the expert tier's. The `before` namespace holds those copies as
// they were at 1f2e42e02, inputs made explicit; every comparison is bit for bit.
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/moe/lanes.hpp"
#include "basalt/core/moe/parked_demand.hpp"
#include "basalt/core/plan/migration.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using basalt::core::ConversationCache;
using basalt::core::SavedConversation;
using basalt::core::moe::ParkedDemand;
using basalt::core::plan::Migration;
using basalt::core::plan::SessionDemand;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

uint64_t g_rng = 0;
uint64_t next_u64() {   // splitmix64: the same sequence on every compiler
    uint64_t z = (g_rng += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
uint64_t below(uint64_t n) { return next_u64() % n; }
double uniform() { return (double) (next_u64() >> 11) * 0x1.0p-53; }

template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

namespace before {
using Profiles = std::map<uint64_t, SessionDemand::Profile>;

// QfnEngine::protect_parked: float weights, the recent hits as the floor.
void qfn(Migration& migration_, Profiles& parked_profiles_, const SessionDemand& demand_,
         const ConversationCache* conversations_, size_t kHeadBytes, double link, int64_t mapped, bool reproducible,
         double row_ms, uint64_t clock, int rows, const std::vector<float>& recent_hit_) {
    auto& score = migration_.parked;
    if (!conversations_ || !conversations_->size() || !demand_.size() || link <= 0 || !mapped) {
        parked_profiles_.clear();
        score = recent_hit_;
        return;
    }
    const double refill = mapped / link;
    const auto now = reproducible ? 0 : clock;
    score.assign(demand_.size(), 0);
    double total = 0, peak = 0;
    auto it = parked_profiles_.begin();
    for (const auto& entry : conversations_->entries()) {
        while (it != parked_profiles_.end() && it->first < entry.park_id) it = parked_profiles_.erase(it);
        if (it == parked_profiles_.end() || it->first != entry.park_id) {
            it = parked_profiles_.try_emplace(it, entry.park_id);
            const auto& bytes = entry.live.state_a;
            if (bytes.size() >= kHeadBytes + demand_.bytes())
                demand_.load(it->second, bytes.data() + kHeadBytes, bytes.size() - kHeadBytes);
        }
        const auto& parked = (it++)->second;
        if (!parked.mass) continue;
        const double idle = reproducible ? (conversations_->epoch() - entry.parked_epoch) * row_ms
                                         : (now - entry.parked_at) / 1e6;
        const float weight = (float) (refill / (idle + refill));
        total += weight;
        peak = std::max(peak, (double) weight);
        for (size_t i = 0; i < score.size(); ++i) score[i] += weight * parked.p[i];
    }
    parked_profiles_.erase(it, parked_profiles_.end());
    migration_.finish_parked(total, peak, rows, recent_hit_);
}

// ExpertTier::protect_parked: double weights, no recent hits.
void tier(Migration& migration_, Profiles& parked_, const SessionDemand& demand_,
          const ConversationCache* conversations_, size_t profile_offset_, double refill, bool reproducible,
          double row_ms, uint64_t clock, int rows) {
    auto& score = migration_.parked;
    if (!conversations_ || !conversations_->size() || !refill) {
        parked_.clear();
        score.clear();
        return;
    }
    const auto now = reproducible ? 0 : clock;
    double total = 0, peak = 0;
    score.assign(demand_.size(), 0);
    auto it = parked_.begin();
    for (const auto& entry : conversations_->entries()) {
        while (it != parked_.end() && it->first < entry.park_id) it = parked_.erase(it);
        if (it == parked_.end() || it->first != entry.park_id) {
            it = parked_.try_emplace(it, entry.park_id);
            const auto& buf = entry.live.state_a;
            if (buf.size() >= profile_offset_ + demand_.bytes())
                demand_.load(it->second, buf.data() + profile_offset_, demand_.bytes());
        }
        const auto& p = (it++)->second;
        if (!p.mass) continue;
        const double idle = reproducible ? (conversations_->epoch() - entry.parked_epoch) * row_ms
                                         : (now - entry.parked_at) / 1e6;
        const double weight = refill / (idle + refill);
        total += weight;
        peak = std::max(peak, weight);
        for (size_t i = 0; i < score.size(); ++i) score[i] += (float) weight * p.p[i];
    }
    parked_.erase(it, parked_.end());
    migration_.finish_parked(total, peak, rows, {});
}

// QfnEngine::migration_note after its own counters, and QfnEngine::layer_note.
std::string prices(const Migration& migration_, const Migration::Window& prices_, const std::vector<int64_t>& swaps) {
    std::ostringstream s;
    s << " peer_victims=" << migration_.confirmed_victims() << " cover_ms=" << prices_.cover_ms
      << " host_ms=" << prices_.host_per_hit_ms;
    for (size_t i = 0; i < prices_.lanes.size(); ++i) {
        const auto& lane = prices_.lanes[i];
        if (i) s << " peer" << i << "=" << swaps[i - 1] << " tail_ms=" << lane.tail_per_hit_ms;
        s << " GBps=" << lane.bytes_ms / 1e6 << " launch_ms=" << lane.launch_ms;
    }
    const size_t stride = prices_.lanes.size();
    if (!prices_.layers.empty() && stride) {
        size_t waiting = 0;
        double exposed = 0, slack = 0;
        for (size_t i = 0; i < prices_.layers.size(); i += stride) {
            waiting += prices_.layers[i].exposed_ms > 0;
            exposed += prices_.layers[i].exposed_ms;
            slack += prices_.layers[i].slack_ms;
        }
        s << " host_layers=" << waiting << "/" << prices_.layers.size() / stride << " exposed_ms=" << exposed
          << " slack_ms=" << slack << " host_us_per_MiB=" << prices_.host_ms_per_byte * 1048576e3
          << " cover_us_per_MiB=" << prices_.lanes.front().service_ms_per_byte * 1048576e3;
    }
    return s.str();
}

std::string layers(const Migration::Window& prices_, const std::vector<int32_t>& host_res, int64_t n_expert) {
    std::ostringstream s;
    const size_t stride = prices_.lanes.size(), layers = stride ? prices_.layers.size() / stride : 0;
    if (!layers || host_res.size() != layers * (size_t) n_expert) return {};
    const auto list = [&](const char* name, auto value) {
        s << " " << name << "=";
        for (size_t l = 0; l < layers; ++l) s << (l ? "," : "") << value(l);
    };
    s << "layers" << std::fixed << std::setprecision(0);
    list("primary", [&](size_t l) {
        return std::count_if(host_res.begin() + l * n_expert, host_res.begin() + (l + 1) * n_expert,
                             [](int32_t slot) { return slot >= 0; });
    });
    for (size_t d = 0; d < stride; ++d) {
        const std::string tier = d ? "peer" + std::to_string(d) : "host";
        list((tier + "_exposed_us").c_str(), [&](size_t l) { return prices_.layers[l * stride + d].exposed_ms * 1e3; });
        list((tier + "_slack_us").c_str(), [&](size_t l) { return prices_.layers[l * stride + d].slack_ms * 1e3; });
        list((tier + "_share_pct").c_str(), [&](size_t l) { return prices_.layers[l * stride + d].share * 1e2; });
        list((tier + "_waited_pct").c_str(), [&](size_t l) { return prices_.layers[l * stride + d].waited * 1e2; });
    }
    list("cover_us", [&](size_t l) { return prices_.layers[l * stride].cover_ms * 1e3; });
    return s.str();
}
}  // namespace before

// A random routing profile, saved behind `offset` bytes of model state. Some
// conversations carry none, a short one or one of another version.
SavedConversation parked_conversation(SessionDemand demand, int32_t id, size_t offset) {
    SavedConversation c;
    c.live.ids = {id, (int32_t) below(1000), (int32_t) below(1000)};
    const uint64_t kind = below(8);
    if (kind == 0) return c;
    SessionDemand::Profile p;
    std::vector<uint32_t> counts(demand.size());
    for (int n = 0; n < 4; ++n) {
        for (auto& v : counts) v = below(4) == 0 ? (uint32_t) below(3) : 0;
        demand.observe(p, counts, 1 + (int64_t) below(4), below(3) == 0);
    }
    c.live.state_a.resize(offset + demand.bytes() + (kind == 1 ? 0 : below(16)));
    for (size_t i = 0; i < offset; ++i) c.live.state_a[i] = (uint8_t) below(256);
    demand.save(p, c.live.state_a.data() + offset);
    if (kind == 2) c.live.state_a.resize(offset + demand.bytes() - 1);   // cut short: no profile
    if (kind == 3) c.live.state_a[offset] ^= 0x5a;                       // another version: no profile
    return c;
}

// The parked queue moves under both paths: admissions, departures and
// routed rows. Each step prices it with the old copies and with core::moe.
void parked_demand() {
    constexpr size_t layers = 3, experts = 16, k = 2;
    SessionDemand demand;
    demand.reset(layers, experts, k);
    int compared = 0, protected_steps = 0, decoded_most = 0;
    for (int round = 0; round < 2; ++round) {
        const bool replay = round == 0;
        for (const bool round_weights : {true, false}) {
            const size_t offset = round_weights ? 12 : 40;
            ConversationCache cache(size_t{1} << 30, 64);
            before::Profiles old_profiles;
            ParkedDemand shared(round_weights);
            Migration old_migration, new_migration;
            std::vector<float> recent(demand.size());
            int32_t next_id = 1;
            for (int step = 0; step < 400; ++step) {
                const uint64_t op = below(10);
                if (op < 3 || !cache.size()) cache.put(parked_conversation(demand, next_id++, offset));
                else if (op < 5) (void) cache.take((size_t) below(cache.size()));
                else if (op < 7) cache.advance_epoch(below(64));
                for (auto& r : recent) r = below(3) == 0 ? (float) uniform() : 0.0f;
                const double link = below(16) == 0 ? 0 : 1e4 + 1e6 * uniform();
                const int64_t mapped = below(16) == 0 ? 0 : (int64_t) (1 + below(1u << 30));
                const double row_ms = replay ? 1e-3 * uniform() : 0;
                uint64_t newest = 0;
                for (const auto& e : cache.entries()) newest = std::max(newest, e.parked_at);
                const uint64_t now = newest + below(5'000'000'000ull);
                const int rows = 1 + (int) below(16);
                const ParkedDemand::Clock clock{replay, row_ms, replay ? 0 : now};
                if (round_weights) {
                    before::qfn(old_migration, old_profiles, demand, &cache, offset, link, mapped, replay, row_ms, now,
                                rows, recent);
                    shared.protect(new_migration, demand, &cache, offset, link > 0 ? mapped / link : 0, clock, rows,
                                   recent);
                } else {
                    const double refill = link > 0 ? (double) mapped / link : 0;
                    before::tier(old_migration, old_profiles, demand, &cache, offset, refill, replay, row_ms, now, rows);
                    shared.protect(new_migration, demand, &cache, offset, refill, clock, rows, {});
                }
                check(same_bits(old_migration.parked, new_migration.parked), "parked demand differs from the old copy");
                check(old_profiles.size() == shared.decoded(), "decoded profiles differ from the old copy");
                protected_steps += !new_migration.parked.empty() && new_migration.parked != recent;
                decoded_most = std::max(decoded_most, (int) shared.decoded());
                ++compared;
            }
            // Every departure is forgotten at the next merge.
            while (cache.size()) (void) cache.take(0);
            cache.put(parked_conversation(demand, next_id++, offset));
            shared.protect(new_migration, demand, &cache, offset, 1, ParkedDemand::Clock{replay, 1, 0}, 1, {});
            check(shared.decoded() == 1, "a departed conversation kept its profile");
        }
    }
    // Replay ages by routed rows, never by the clock: the same queue, an hour
    // apart on the clock, prices the same.
    ConversationCache cache(size_t{1} << 30, 8);
    for (int32_t id = 1; id <= 3; ++id) {
        auto c = parked_conversation(demand, id, 0);
        SessionDemand::Profile p;
        while (!demand.load(p, c.live.state_a.data(), c.live.state_a.size()) || !p.mass)
            c = parked_conversation(demand, id, 0);
        cache.put(std::move(c));
        cache.advance_epoch(7);
    }
    ParkedDemand a, b;
    Migration ma, mb;
    a.protect(ma, demand, &cache, 0, 2, ParkedDemand::Clock{true, 0.5, 1}, 4, {});
    b.protect(mb, demand, &cache, 0, 2, ParkedDemand::Clock{true, 0.5, 3'600'000'000'000ull}, 4, {});
    check(!ma.parked.empty() && same_bits(ma.parked, mb.parked), "replay read the clock");
    // Without parked conversations the recent hits stand in, unchanged.
    ConversationCache none(size_t{1} << 30, 8);
    const std::vector<float> recent{0.25f, 0.5f};
    a.protect(ma, demand, &none, 0, 2, ParkedDemand::Clock{false, 0, 1}, 4, recent);
    check(ma.parked == recent && a.decoded() == 0, "recent-hit fallback");
    std::printf("parked demand: %d steps bit-identical to both old copies (%d protected, up to %d profiles decoded)\n",
                compared, protected_steps, decoded_most);
}

void notes() {
    int compared = 0;
    for (int n = 0; n < 200; ++n) {
        Migration migration;
        Migration::Window w;
        const size_t lanes = 1 + below(3), layers = below(6), experts = 1 + below(8);
        w.cover_ms = uniform();
        w.host_per_hit_ms = uniform() * 1e-2;
        w.host_ms_per_byte = uniform() * 1e-7;
        for (size_t i = 0; i < lanes; ++i) {
            auto& lane = w.lanes.emplace_back();
            lane.bytes_ms = 1e7 * uniform();
            lane.launch_ms = 1e-2 * uniform();
            lane.tail_per_hit_ms = 1e-1 * uniform();
            lane.service_ms_per_byte = 1e-7 * uniform();
        }
        if (below(4)) {
            w.layers.resize(layers * lanes);
            for (auto& h : w.layers) {
                h = {uniform(), uniform(), below(2) ? uniform() : 0, uniform(), uniform(), uniform()};
            }
        }
        std::vector<int64_t> swaps;
        for (size_t i = 1; i < lanes; ++i) swaps.push_back((int64_t) below(1000));
        std::vector<int32_t> slots(below(8) ? layers * experts : experts);
        for (auto& s : slots) s = below(3) ? (int32_t) below(100) : -1;
        std::ostringstream shared;
        basalt::core::moe::write_prices(shared, migration, w, swaps);
        check(shared.str() == before::prices(migration, w, swaps), "price note differs from the old format");
        check(basalt::core::moe::layer_note(w, slots, experts) == before::layers(w, slots, (int64_t) experts),
              "layer note differs from the old format");
        ++compared;
    }
    std::printf("notes: %d price and layer notes byte-identical to the old format\n", compared);
}
}  // namespace

int main() {
    try {
        parked_demand();
        notes();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
