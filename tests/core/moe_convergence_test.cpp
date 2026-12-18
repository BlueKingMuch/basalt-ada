// tests/core/moe_convergence_test.cpp - the MoE tiers' shared bookkeeping in core::moe against the copies each
// serving path kept before it: the batch engine's and the expert tier's. The `before` namespace holds those copies as
// they were at 1f2e42e02, inputs made explicit; every comparison is bit for bit.
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/moe/lanes.hpp"
#include "basalt/core/moe/parked_demand.hpp"
#include "basalt/core/plan/layer_ledger.hpp"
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
using basalt::core::plan::LayerLedger;
using basalt::core::plan::Migration;
using basalt::core::plan::Observation;
using basalt::core::plan::Phase;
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

// core::plan::LayerLedger: routes priced at the window's rates, a read
// hinge per layer for the file.
struct RouteLedger {
    std::vector<LayerLedger::Routes> routed;
    Observation seen;
    std::vector<Migration::Hinge> sums, reads;
    std::vector<double> bytes, read_bytes;
    double windows = 0, squares = 0;

    static double duration(double n, double bytes_ms) { return bytes_ms > 0 ? n / bytes_ms : 0; }

    void observe(Migration::Window& w, double keep, double head_ms = 0) {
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
            main.occupied_bytes += std::min(local, stage) * main.bytes_ms;
            seen.host.record(r.staged, stage, m.staged_exposed_ms);
            seen.wall_ms += m.cover_ms + m.wait_ms;
            w.cover_ms += m.cover_ms - m.staged_exposed_ms;
            const auto record = [&](int id, double n, double service, double price, Migration::Hinge& sum,
                                    double& volume, Migration::Hinge& h) {
                const bool last = id == join.last;
                const double lead = (last ? join.marginal_ms() : 0) + (id == -1 ? m.staged_exposed_ms : 0);
                const double exposed = std::min(n * price, lead);
                const double others = last ? join.second_ms : join.first_ms;
                if (id > 0) {
                    w.lanes[id].refill.pending_ms += lead - exposed;
                    w.lanes[id].refill.fraction += exposed;
                }
                sum.cover_ms = sum.cover_ms * keep + m.cover_ms;
                sum.service_ms = sum.service_ms * keep + service;
                sum.exposed_ms = sum.exposed_ms * keep + exposed;
                sum.slack_ms = sum.slack_ms * keep + (exposed ? 0 : std::max(0.0, m.cover_ms + others - service));
                sum.share = sum.share * keep + (exposed ? n : 0);
                sum.waited = sum.waited * keep + (exposed > 0);
                volume = volume * keep + n;
                h = {sum.cover_ms / windows, sum.service_ms / windows, sum.exposed_ms / windows,
                     sum.slack_ms / windows, volume ? sum.share / volume : 0, sum.waited / windows};
                if (exposed > h.exposed_ms) {
                    h.exposed_ms = exposed;
                    h.slack_ms = 0;
                    h.waited = 1;
                }
            };
            const size_t base = l * stride;
            record(-1, r.host + r.staged + r.peer_fetch, std::max(cpu, stage), w.host_ms_per_byte,
                   sums[base], bytes[base], w.layers[base]);
            record(Migration::disk, r.disk, io, w.disk_ms_per_byte, reads[l], read_bytes[l], w.disk_layers[l]);
            for (size_t d = 1; d < stride; ++d) {
                const double service = d == r.lane ? m.peers.back().service_ms : 0;
                record((int) d, d == r.lane ? r.peer : 0, service, w.lanes[d].service_ms_per_byte,
                       sums[base + d], bytes[base + d], w.layers[base + d]);
            }
        }
        main.interference_ms_per_byte = duration(duration(seen.host.exposed.ms, seen.wall_ms), main.bytes_ms);
        for (auto& lane : w.lanes) lane.refill.fraction = duration(lane.refill.fraction, w.cover_ms);
        Migration::regularize(w.layers, stride, windows * windows / squares);
        Migration::regularize(w.disk_layers, 1, windows * windows / squares);
        std::fill(routed.begin(), routed.end(), LayerLedger::Routes{});
    }

    void settle(Migration::Window& w, const Migration& migration) {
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
};

// QfnEngine::LayerLedger with QfnEngine::observe_layers, the remap in
// rebuild_lanes and the settle in xq_round. peers[j] is the card of
// migration_peers_[j].
struct ClockBook {
    std::vector<Migration::Hinge> sums;
    std::vector<double> bytes, routed, rate_ms, rate_bytes;
    double windows = 0, squares = 0, pool_ms = 0, pool_bytes = 0, pool_late = 0;
};

void observe_layers(Migration::Window& prices_, ClockBook& ledger_, const std::vector<Observation::Layer>& seen,
                    int64_t n_layers, const std::vector<int>& peers, const std::vector<double>& memory_rates_,
                    bool reproducible, float fast_decay) {
    auto& w = prices_;
    auto& book = ledger_;
    const size_t stride = w.lanes.size(), tiers = stride + 1, layers = (size_t) n_layers;
    if (!reproducible && std::none_of(seen.begin(), seen.end(), [](const auto& l) { return l.cover_ms > 0; })) return;
    if (book.sums.size() != layers * stride) {
        book.sums.assign(layers * stride, {});
        book.bytes.assign(layers * stride, 0);
        book.rate_ms.assign(tiers, 0);
        book.rate_bytes.assign(tiers, 0);
        book.windows = book.squares = 0;
        w.layers.assign(layers * stride, {});
    }
    const double keep = fast_decay;
    book.windows = book.windows * keep + 1;
    book.squares = book.squares * keep * keep + 1;
    for (size_t d = 0; d < tiers; ++d) {
        book.rate_ms[d] *= keep;
        book.rate_bytes[d] *= keep;
        for (size_t l = 0; l < layers; ++l) book.rate_bytes[d] += book.routed[l * tiers + d];
    }
    for (size_t l = 0; !reproducible && l < seen.size() && l < layers; ++l) {
        const auto& m = seen[l];
        book.rate_ms[0] += std::max(m.cpu_ms, m.staged_ms);
        book.rate_ms[stride] += std::max(0.0, m.cover_ms - m.staged_exposed_ms);
        for (const auto& p : m.peers)
            for (size_t j = 0; j < peers.size(); ++j)
                if (peers[j] == p.device) book.rate_ms[j + 1] += p.service_ms;
    }
    const auto rate = [&](size_t d, double bytes_ms) {
        if (!reproducible && book.rate_bytes[d] > 0 && book.rate_ms[d] > 0) return book.rate_ms[d] / book.rate_bytes[d];
        return bytes_ms > 0 ? 1 / bytes_ms : 0;
    };
    w.host_ms_per_byte = rate(0, w.lanes[0].bytes_ms);
    for (size_t d = 1; d < stride; ++d) w.lanes[d].service_ms_per_byte = rate(d, memory_rates_[d]);
    w.lanes[0].service_ms_per_byte = rate(stride, memory_rates_[0]);

    std::vector<double> service(stride), tail(stride);
    book.pool_ms *= keep;
    book.pool_bytes *= keep;
    book.pool_late *= keep;
    for (size_t l = 0; l < layers; ++l) {
        const double* bytes = book.routed.data() + l * tiers;
        double cover = 0, staged = 0, staged_exposed = 0;
        std::fill(service.begin(), service.end(), 0.0);
        std::fill(tail.begin(), tail.end(), 0.0);
        if (reproducible) {
            cover = memory_rates_[0] > 0 ? bytes[stride] / memory_rates_[0] : 0;
            service[0] = w.lanes[0].bytes_ms > 0 ? bytes[0] / w.lanes[0].bytes_ms : 0;
            for (size_t d = 1; d < stride; ++d) service[d] = memory_rates_[d] > 0 ? bytes[d] / memory_rates_[d] : 0;
            for (size_t d = 0; d < stride; ++d) tail[d] = std::max(0.0, service[d] - cover);
        } else if (l < seen.size()) {
            const auto& m = seen[l];
            cover = m.cover_ms;
            staged = m.staged_ms;
            staged_exposed = m.staged_exposed_ms;
            service[0] = m.cpu_ms;
            tail[0] = m.cpu_tail_ms;
            for (const auto& p : m.peers)
                for (size_t j = 0; j < peers.size(); ++j)
                    if (peers[j] == p.device) { service[j + 1] = p.service_ms; tail[j + 1] = p.tail_ms; }
        }
        size_t last = 0;
        double first = 0, second = 0;
        for (size_t d = 0; d < stride; ++d) {
            if (tail[d] > first) { second = first; first = tail[d]; last = d; }
            else second = std::max(second, tail[d]);
        }
        if (!reproducible && l < seen.size()) {
            const double pool = std::max(0.0, bytes[0] - (double) seen[l].staged_bytes);
            book.pool_ms += seen[l].cpu_ms;
            book.pool_bytes += pool;
            if (!last && first > second) book.pool_late += pool;
        }
        for (size_t d = 0; d < stride; ++d) {
            const double others = d == last ? second : first;
            const double explained = bytes[d] * (d ? w.lanes[d].service_ms_per_byte : w.host_ms_per_byte);
            const double lead = (d == last ? first - second : 0) + (d ? 0 : staged_exposed);
            const double exposed = std::min(explained, lead);
            if (d && !reproducible) w.lanes[d].refill.pending_ms += lead - exposed;
            const double slack = exposed > 0 ? 0 : std::max(0.0, cover + others - service[d]);
            auto& sum = book.sums[l * stride + d];
            double& routed = book.bytes[l * stride + d];
            sum.cover_ms = sum.cover_ms * keep + cover;
            sum.service_ms = sum.service_ms * keep + (d ? service[d] : std::max(service[d], staged));
            sum.exposed_ms = sum.exposed_ms * keep + exposed;
            sum.slack_ms = sum.slack_ms * keep + slack;
            sum.share = sum.share * keep + (exposed > 0 ? bytes[d] : 0);
            sum.waited = sum.waited * keep + (exposed > 0);
            routed = routed * keep + bytes[d];
            auto& hinge = w.layers[l * stride + d];
            hinge = {sum.cover_ms / book.windows, sum.service_ms / book.windows,
                     sum.exposed_ms / book.windows, sum.slack_ms / book.windows,
                     routed > 0 ? sum.share / routed : 0, sum.waited / book.windows};
            if (exposed > hinge.exposed_ms) {
                hinge.exposed_ms = exposed;
                hinge.slack_ms = 0;
                hinge.waited = 1;
            }
        }
    }
    Migration::regularize(w.layers, stride, book.windows * book.windows / book.squares);
}

// from[i]: the former lane of lane i, `previous` lanes before.
void remap(Migration::Window& prices_, ClockBook& ledger_, std::vector<size_t> from, size_t previous) {
    const size_t width = from.size();
    from.push_back(previous);
    const auto remap = [&](auto& data, size_t extra) {
        if (data.empty()) return;
        const size_t stride = previous + extra, rows = data.size() / stride;
        auto old = std::move(data);
        data.assign(rows * (width + extra), {});
        for (size_t row = 0; row < rows; ++row)
            for (size_t i = 0; i < width + extra; ++i)
                if (from[i] < stride) data[row * (width + extra) + i] = old[row * stride + from[i]];
    };
    remap(prices_.layers, 0);
    remap(ledger_.sums, 0);
    remap(ledger_.bytes, 0);
    remap(ledger_.routed, 1);
    remap(ledger_.rate_bytes, 1);
    remap(ledger_.rate_ms, 1);
}

void settle(Migration::Window& prices_, ClockBook& ledger_, const Migration& migration_) {
    if (migration_.settled().size() != ledger_.sums.size()) return;
    const auto& left = migration_.settled();
    for (size_t i = 0; i < ledger_.sums.size(); ++i) {
        auto& sum = ledger_.sums[i];
        const auto& was = prices_.layers[i];
        sum.service_ms = std::max(0.0, sum.service_ms + (left[i].service_ms - was.service_ms) * ledger_.windows);
        sum.exposed_ms = std::max(0.0, sum.exposed_ms + (left[i].exposed_ms - was.exposed_ms) * ledger_.windows);
        sum.slack_ms = std::max(0.0, sum.slack_ms + (left[i].slack_ms - was.slack_ms) * ledger_.windows);
    }
    prices_.layers = left;
}

// QfnEngine::SlotRoutes with flush_slot_routes: the batch engine's slots.
struct SlotRoutes {
    SessionDemand::Profile profile;
    SessionDemand::Prompt part;
    std::vector<uint32_t> prompt, window;
    int64_t prompt_rows = 0, window_rows = 0, cohort_rows = 0, last_rem_tokens = 0;
};

void flush_slot_routes(SessionDemand& demand_, SlotRoutes& r, bool prompt) {
    if (!r.window_rows) return;
    demand_.observe(r.profile, r.window, r.window_rows, prompt, r.last_rem_tokens, {},
                    (double) r.cohort_rows / r.window_rows);
    if (prompt) {
        if (r.prompt.empty()) r.prompt.resize(r.window.size());
        for (size_t j = 0; j < r.window.size(); ++j) r.prompt[j] += r.window[j];
        r.prompt_rows += r.window_rows;
    }
    std::fill(r.window.begin(), r.window.end(), 0);
    r.window_rows = r.cohort_rows = 0;
}

// core::plan::SessionDemand::Slot as the expert tier's slots used it.
struct TierSlot {
    SessionDemand::Profile profile;
    std::vector<uint32_t> counts;
    int64_t unflushed_rows = 0, cohort_rows = 0, last_remaining = 0;
    void accumulate(int rows, int64_t cohort, int64_t remaining) {
        if (rows <= 0) return;
        unflushed_rows += rows;
        cohort_rows += cohort;
        last_remaining = remaining;
    }
    void flush(SessionDemand& demand, bool prompting) {
        if (!unflushed_rows) return;
        demand.observe(profile, counts, unflushed_rows, prompting, last_remaining, {},
                       (double) cohort_rows / unflushed_rows);
        std::fill(counts.begin(), counts.end(), 0);
        unflushed_rows = cohort_rows = last_remaining = 0;
    }
};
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
bool same(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }

bool same_window(const Migration::Window& a, const Migration::Window& b) {
    if (a.lanes.size() != b.lanes.size()) return false;
    for (size_t i = 0; i < a.lanes.size(); ++i) {
        const auto &x = a.lanes[i], &y = b.lanes[i];
        if (x.root != y.root || !same(x.bytes_ms, y.bytes_ms) || !same(x.occupied_bytes, y.occupied_bytes) ||
            !same(x.tail_per_hit_ms, y.tail_per_hit_ms) || !same(x.launch_ms, y.launch_ms) ||
            !same(x.interference_ms_per_byte, y.interference_ms_per_byte) || x.limit != y.limit ||
            x.exclusive != y.exclusive || !same(x.cycle_ms, y.cycle_ms) ||
            !same(x.service_ms_per_byte, y.service_ms_per_byte) || !same(x.refill.pending_ms, y.refill.pending_ms) ||
            !same(x.refill.blocked_ms, y.refill.blocked_ms) || !same(x.refill.copy_ms, y.refill.copy_ms) ||
            !same(x.refill.fraction, y.refill.fraction) || !same(x.p2p_bytes_ms, y.p2p_bytes_ms))
            return false;
    }
    return same(a.cover_ms, b.cover_ms) && same(a.useful_windows, b.useful_windows) &&
           same(a.host_per_hit_ms, b.host_per_hit_ms) && same_bits(a.layers, b.layers) &&
           same(a.host_ms_per_byte, b.host_ms_per_byte) && same(a.disk_ms_per_byte, b.disk_ms_per_byte) &&
           same_bits(a.disk_layers, b.disk_layers);
}

// A placement for the settle step: random demand over random owners.
std::vector<Migration::Move> select_some(Migration& m, const Migration::Window& w, size_t layers, size_t experts) {
    m.forecast.hit.resize(layers * experts);
    m.forecast.variance.resize(layers * experts);
    std::vector<int> location(layers * experts);
    for (size_t i = 0; i < location.size(); ++i) {
        m.forecast.hit[i] = below(3) ? (float) uniform() : 0.0f;
        m.forecast.variance[i] = below(2) ? (float) (0.1 * uniform()) : 0.0f;
        const uint64_t at = below(10);
        location[i] = at < 3 ? 0 : at < 5 && w.lanes.size() > 1 ? 1 + (int) below(w.lanes.size() - 1)
                    : at < 6 ? Migration::disk : Migration::host;
    }
    return m.select(w, location);
}

void route_ledger() {
    int windows = 0, settles = 0, moved = 0;
    for (int seq = 0; seq < 48; ++seq) {
        const size_t lanes = 1 + below(3), layers = 2 + below(8), experts = 4 + below(12);
        Migration::Window a;
        a.lanes.resize(lanes);
        for (size_t i = 0; i < lanes; ++i) {
            auto& lane = a.lanes[i];
            lane.root = i;
            lane.bytes_ms = below(8) ? 1e6 + 2e7 * uniform() : 0;
            lane.service_ms_per_byte = 1e-8 + 1e-7 * uniform();
            lane.refill.pending_ms = uniform();
            lane.refill.blocked_ms = uniform();
            lane.refill.copy_ms = uniform();
        }
        a.host_ms_per_byte = 1e-8 + 1e-7 * uniform();
        a.disk_ms_per_byte = below(2) ? 1e-7 * uniform() : 0;
        a.disk_bytes_ms = 4e6;
        a.useful_windows = 1 + 40 * uniform();
        auto b = a;
        before::RouteLedger old;
        LayerLedger shared;
        old.routed.resize(layers);
        shared.routed.resize(layers);
        Migration m;
        m.reset(std::vector<size_t>(layers, 1u << 20), experts);
        for (int step = 0; step < 64; ++step) {
            for (auto& r : old.routed) {
                r = {};
                r.main = below(4) ? below(1u << 26) : 0;
                r.host = below(3) ? below(1u << 25) : 0;
                r.disk = below(4) == 0 ? below(1u << 24) : 0;
                r.staged = below(3) == 0 ? below(1u << 24) : 0;
                r.pool_ms = below(3) == 0 ? uniform() : 0;
                r.read_ms = below(5) == 0 ? uniform() : 0;
                r.lane = lanes > 1 && below(2) ? 1 + below(lanes - 1) : 0;
                if (r.lane) {
                    r.peer = below(1u << 25);
                    r.peer_fetch = below(3) == 0 ? below(1u << 23) : 0;
                }
            }
            shared.routed = old.routed;
            old.seen.rows = shared.seen.rows = 1 + (int64_t) below(8);
            const double keep = below(8) ? std::exp(-1.0 / (1 + 64 * uniform())) : 0;
            const double head = below(3) ? uniform() : 0;
            old.observe(a, keep, head);
            shared.observe(b, keep, head);
            check(same_window(a, b) && same_bits(old.sums, shared.sums) && same_bits(old.reads, shared.reads) &&
                  same_bits(old.bytes, shared.bytes) && same_bits(old.read_bytes, shared.read_bytes) &&
                  same(old.windows, shared.windows) && same(old.squares, shared.squares),
                  "route ledger differs from the old copy");
            ++windows;
            if (below(3) == 0) {
                const auto moves = select_some(m, b, layers, experts);
                old.settle(a, m);
                shared.settle(b, m);
                check(same_window(a, b) && same_bits(old.sums, shared.sums) && same_bits(old.reads, shared.reads),
                      "route settle differs from the old copy");
                ++settles;
                moved += !moves.empty();
            }
        }
    }
    std::printf("route ledger: %d windows and %d settles (%d with moves) bit-identical to the old copy\n", windows,
                settles, moved);
}

std::vector<Observation::Layer> random_clocks(size_t layers, const std::vector<int>& devices) {
    std::vector<Observation::Layer> clocks(layers - 1 + below(3));
    const bool silent = below(12) == 0;   // a graph that rang no layer
    for (auto& m : clocks) {
        m.cover_ms = silent || below(6) == 0 ? 0 : uniform();
        m.cpu(uniform(), uniform() - 0.5);
        if (below(2)) m.staged(below(1u << 22), uniform(), uniform() - 0.3);
        for (size_t d = 0; d < devices.size(); ++d)
            if (below(2)) {
                const double service = uniform();
                m.peer(devices[d], service, service * uniform() - 0.2);
            }
        if (below(8) == 0) m.peer(99, uniform(), uniform());   // no lane of this tier
    }
    return clocks;
}

void clock_ledger() {
    int windows = 0, remaps = 0, settles = 0, moved = 0, early = 0;
    const std::vector<int> cards{3, 5, 8};
    for (int seq = 0; seq < 48; ++seq) {
        const bool replay = seq % 2;
        const size_t layers = 2 + below(8), experts = 4 + below(12);
        std::vector<int> peers;
        for (int c : cards)
            if (below(2)) peers.push_back(c);
        Migration::Window a;
        std::vector<double> memory;
        const auto fresh_lane = [&](Migration::Window& w) {
            auto& lane = w.lanes.emplace_back();
            lane.bytes_ms = below(8) ? 1e6 + 2e7 * uniform() : 0;
            lane.refill.pending_ms = uniform();
            memory.push_back(below(8) ? 1e7 + 5e8 * uniform() : 0);
        };
        for (size_t i = 0; i <= peers.size(); ++i) fresh_lane(a);
        a.useful_windows = 1 + 40 * uniform();
        a.cover_ms = 1;
        auto b = a;
        before::ClockBook old;
        LayerLedger shared;
        Migration m;
        m.reset(std::vector<size_t>(layers, 1u << 20), experts);
        for (int step = 0; step < 80; ++step) {
            if (below(10) == 0) {
                // A peer drains or attaches: surviving lanes keep their columns.
                std::vector<int> next;
                for (int c : cards)
                    if (below(2)) next.push_back(c);
                std::vector<size_t> from{0};
                for (int c : next) {
                    const auto it = std::find(peers.begin(), peers.end(), c);
                    from.push_back(it == peers.end() ? peers.size() + 2 : (size_t) (it - peers.begin()) + 1);
                }
                const size_t previous = a.lanes.size();
                auto was = std::move(a.lanes);
                auto kept = std::move(memory);
                a.lanes.clear();
                for (size_t i = 0; i < from.size(); ++i) {
                    if (from[i] < previous) {
                        a.lanes.push_back(was[from[i]]);
                        memory.push_back(kept[from[i]]);
                    } else fresh_lane(a);
                    a.lanes.back().root = 0;
                }
                b.lanes = a.lanes;
                before::remap(a, old, from, previous);
                shared.remap(b, from, previous);
                peers = next;
                check(same_window(a, b) && same_bits(old.sums, shared.sums) && same_bits(old.bytes, shared.bytes) &&
                      same_bits(old.routed, shared.tier_bytes) && same_bits(old.rate_ms, shared.rate_ms) &&
                      same_bits(old.rate_bytes, shared.rate_bytes), "clock remap differs from the old copy");
                ++remaps;
            }
            const size_t tiers = a.lanes.size() + 1;
            old.routed.assign(layers * tiers, 0);
            for (auto& v : old.routed) v = below(3) ? (double) below(1u << 25) : 0;
            shared.tier_bytes = old.routed;
            std::vector<int> devices{0};
            devices.insert(devices.end(), peers.begin(), peers.end());
            auto clocks = random_clocks(layers, devices);
            const float keep = (float) std::exp(-1.0 / (1 + 64 * uniform()));
            const double windows_before = shared.windows;
            before::observe_layers(a, old, clocks, (int64_t) layers, peers, memory, replay, keep);
            shared.observe(b, keep, clocks, layers, devices, memory, replay);
            early += shared.windows == windows_before;
            check(same_window(a, b) && same_bits(old.sums, shared.sums) && same_bits(old.bytes, shared.bytes) &&
                  same_bits(old.rate_ms, shared.rate_ms) && same_bits(old.rate_bytes, shared.rate_bytes) &&
                  same(old.windows, shared.windows) && same(old.squares, shared.squares) &&
                  same(old.pool_ms, shared.pool_ms) && same(old.pool_bytes, shared.pool_bytes) &&
                  same(old.pool_late, shared.pool_late), "clock ledger differs from the old copy");
            ++windows;
            if (below(3) == 0) {
                const auto moves = select_some(m, b, layers, experts);
                before::settle(a, old, m);
                shared.settle(b, m);
                check(same_window(a, b) && same_bits(old.sums, shared.sums), "clock settle differs from the old copy");
                ++settles;
                moved += !moves.empty();
            }
        }
    }
    std::printf("clock ledger: %d windows (%d timed nothing), %d remaps and %d settles (%d with moves) "
                "bit-identical to the old copy, live and replay\n", windows, early, remaps, settles, moved);
}

// Routes that follow the placement come to rest, under either kind of
// evidence, and stay there: zero churn at equilibrium.
void equilibrium() {
    constexpr size_t layers = 8, experts = 32, hot = 6;
    const size_t blob = 1u << 20;
    for (const bool clocks : {false, true}) {
        Migration m;
        m.reset(std::vector<size_t>(layers, blob), experts);
        m.forecast.hit.assign(layers * experts, 0);
        m.forecast.variance.assign(layers * experts, 0);
        std::vector<int> location(layers * experts, Migration::host);
        for (size_t l = 0; l < layers; ++l)
            for (size_t e = 0; e < experts; ++e) {
                const size_t i = l * experts + e;
                if (e < hot) m.forecast.hit[i] = 1;
                if (e < hot / 2 || (e >= hot && e < hot + hot / 2)) location[i] = 0;   // half hot, half cold
            }
        Migration::Window w;
        w.lanes.resize(1);
        w.lanes[0].bytes_ms = 2e7;
        w.lanes[0].service_ms_per_byte = 2e-8;
        w.host_ms_per_byte = 1e-7;
        w.useful_windows = 32;
        const std::vector<double> memory{1 / 2e-8};
        LayerLedger ledger;
        ledger.routed.resize(layers);
        int last = -1, total = 0;
        for (int window = 0; window < 300; ++window) {
            double primary = 0, host = 0;
            ledger.tier_bytes.assign(layers * 2, 0);
            for (size_t l = 0; l < layers; ++l) {
                uint64_t on = 0, off = 0;
                for (size_t e = 0; e < hot; ++e) (location[l * experts + e] == 0 ? on : off) += blob;
                ledger.routed[l].main = on;
                ledger.routed[l].host = off;
                ledger.tier_bytes[l * 2] = (double) off;
                ledger.tier_bytes[l * 2 + 1] = (double) on;
                primary += (double) on;
                host += (double) off;
            }
            if (clocks) {
                // As the batch engine prices replay: topology and routed work only.
                w.cover_ms = (primary + host) / memory[0];
                w.host_per_hit_ms = host > 0 ? blob / w.lanes[0].bytes_ms : 0;
                ledger.observe(w, std::exp(-1.0 / 32), {}, layers, {0}, memory, true);
            } else ledger.observe(w, std::exp(-1.0 / 32));
            const auto moves = m.select(w, location);
            for (const auto& v : moves) std::swap(location[v.in], location[v.out]);
            if (!moves.empty()) {
                ledger.settle(w, m);
                last = window;
                total += (int) moves.size();
            }
        }
        size_t promoted = 0;
        for (size_t l = 0; l < layers; ++l)
            for (size_t e = 0; e < hot; ++e) promoted += location[l * experts + e] == 0;
        // Hot experts move up only while the host's share still holds a
        // layer up. Covered, the rest stays: no move pays and none happens.
        check(promoted > layers * hot / 2 && last >= 0 && last < 50, "no equilibrium");
        std::printf("equilibrium (%s): %d moves until window %d (%zu of %zu hot experts on the primary), then %d "
                    "quiet windows\n", clocks ? "clocks" : "routes", total, last, promoted, layers * hot, 299 - last);
    }
}
bool same_profile(const SessionDemand::Profile& a, const SessionDemand::Profile& b) {
    return same_bits(a.p, b.p) && same(a.mass, b.mass) && std::memcmp(&a.prior, &b.prior, sizeof a.prior) == 0;
}

// The population behind a fresh profile, as a checkpoint writes it.
std::vector<uint8_t> population(const SessionDemand& demand) {
    std::vector<uint8_t> bytes(demand.bytes());
    demand.save({}, bytes.data());
    return bytes;
}

// Both serving paths' slot accounting against the shared slot: decode
// windows, verify reads, failed windows, prompt reads and their refill
// counts, forecasts right after a flush, and resets.
void slot_routes() {
    constexpr size_t layers = 3, experts = 16, k = 2;
    int ops = 0, kept = 0;
    for (int seq = 0; seq < 24; ++seq) {
        SessionDemand old_demand, new_demand;
        old_demand.reset(layers, experts, k);
        new_demand.reset(layers, experts, k);
        std::vector<before::SlotRoutes> old_slots(3);
        std::vector<SessionDemand::Slot> new_slots(3);
        const auto route = [&](std::vector<uint32_t>& a, std::vector<uint32_t>& b, int rows) {
            for (int r = 0; r < rows; ++r)
                for (size_t l = 0; l < layers; ++l)
                    for (size_t j = 0; j < k; ++j) {
                        const size_t i = l * experts + (size_t) below(experts);
                        ++a[i];
                        ++b[i];
                    }
        };
        for (int step = 0; step < 300; ++step) {
            const size_t b = (size_t) below(old_slots.size());
            auto& o = old_slots[b];
            auto& s = new_slots[b];
            const uint64_t op = below(12);
            if (op < 6) {   // a decode window or a verify read through the windows
                const bool verify = op == 5;
                const int len = 1 + (int) below(4);
                if (verify || o.window_rows > UINT32_MAX - len) before::flush_slot_routes(old_demand, o, false);
                if (verify || s.unflushed_rows > UINT32_MAX - len) s.flush(new_demand, false, true);
                o.window.resize(old_demand.size());
                s.counts.resize(new_demand.size());
                route(o.window, s.counts, len);
                if (below(16) == 0) {   // the verifier failed
                    o.window.clear();
                    o.window_rows = o.cohort_rows = 0;
                    s.counts.clear();
                    s.unflushed_rows = s.cohort_rows = 0;
                } else {
                    const int64_t cohort = len + (int64_t) below(8), remaining = (int64_t) below(600);
                    o.cohort_rows += cohort;
                    o.window_rows += len;
                    o.last_rem_tokens = remaining;
                    s.accumulate(len, cohort, remaining);
                    if (verify) {
                        before::flush_slot_routes(old_demand, o, true);
                        s.flush(new_demand, true, true);
                    }
                }
            } else if (op < 8) {   // a prompt read's own route counts
                std::vector<uint32_t> counts(old_demand.size()), tail(old_demand.size()), unused(old_demand.size());
                const int64_t rows = 1 + (int64_t) below(300), recent = (int64_t) below(rows + 1);
                route(counts, unused, (int) rows);
                for (size_t i = 0; i < counts.size(); ++i) tail[i] = counts[i] / 2;
                if (o.prompt.empty()) o.prompt.resize(counts.size());
                for (size_t i = 0; i < counts.size(); ++i) o.prompt[i] += counts[i];
                o.prompt_rows += rows;
                s.keep_read(counts, rows);
                o.part.stop = s.prompt.stop = (int64_t) below(2) ? 0 : 1 << 20;
                o.part.add(counts, tail, rows, recent);
                s.prompt.add(counts, tail, rows, recent);
                if (o.part.stop == 0) old_demand.finish_prompt(o.profile, o.part);
                if (s.prompt.stop == 0) new_demand.finish_prompt(s.profile, s.prompt);
            } else if (op < 10) {   // the prompt ends: its refill counts go
                before::flush_slot_routes(old_demand, o, false);
                old_demand.finish_prompt(o.profile, o.part);
                o.prompt.clear();
                o.prompt_rows = 0;
                s.flush(new_demand, false, true);
                new_demand.finish_prompt(s.profile, s.prompt);
                s.read_counts.clear();
                s.read_rows = 0;
            } else if (op < 11) {   // a forecast sizes the slot by its last remaining tokens
                before::flush_slot_routes(old_demand, o, false);
                s.flush(new_demand, false, true);
                check(o.last_rem_tokens == s.last_remaining, "a forecast after a flush lost the remaining tokens");
            } else {   // the slot starts a new sequence
                before::flush_slot_routes(old_demand, o, false);
                s.flush(new_demand, false, true);
                o = {};
                s = {};
            }
            kept += s.read_rows > 0;
            check(same_profile(o.profile, s.profile) && o.prompt == s.read_counts && o.prompt_rows == s.read_rows &&
                  o.window_rows == s.unflushed_rows && o.cohort_rows == s.cohort_rows &&
                  o.last_rem_tokens == s.last_remaining && o.part.rows == s.prompt.rows &&
                  population(old_demand) == population(new_demand), "slot routes differ from the old copy");
            ++ops;
        }
    }
    // The expert tier's slots never keep reads: the shared slot without keep
    // is its former slot.
    int tier_ops = 0;
    for (int seq = 0; seq < 24; ++seq) {
        SessionDemand old_demand, new_demand;
        old_demand.reset(layers, experts, k);
        new_demand.reset(layers, experts, k);
        before::TierSlot o;
        SessionDemand::Slot s;
        o.counts.resize(old_demand.size());
        s.counts.resize(new_demand.size());
        for (int step = 0; step < 200; ++step) {
            if (below(3)) {
                const int rows = (int) below(5) - 1;
                for (int r = 0; r < std::max(rows, 0); ++r)
                    for (size_t l = 0; l < layers; ++l) {
                        const size_t i = l * experts + (size_t) below(experts);
                        ++o.counts[i];
                        ++s.counts[i];
                    }
                const int64_t cohort = (int64_t) below(8), remaining = (int64_t) below(600);
                o.accumulate(rows, cohort, remaining);
                s.accumulate(rows, cohort, remaining);
            } else {
                const bool prompting = below(4) == 0;
                o.flush(old_demand, prompting);
                s.flush(new_demand, prompting);
            }
            check(same_profile(o.profile, s.profile) && o.counts == s.counts && s.read_counts.empty() &&
                  population(old_demand) == population(new_demand), "tier slot differs from the old copy");
            ++tier_ops;
        }
    }
    std::printf("slot routes: %d batch-slot and %d tier-slot steps bit-identical to the old copies "
                "(%d with prompt-read counts kept)\n", ops, tier_ops, kept);
}
}  // namespace

int main() {
    try {
        parked_demand();
        notes();
        route_ledger();
        clock_ledger();
        equilibrium();
        slot_routes();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
