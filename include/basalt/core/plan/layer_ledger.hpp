#pragma once

#include "basalt/core/plan/migration.hpp"
#include "basalt/core/plan/observation.hpp"

#include <cmath>

namespace basalt::core::plan {

// One observation per routed layer. A staged expert consumes host bandwidth
// as well as local memory. A file read precedes its pool job.
struct LayerLedger {
    struct Routes {
        uint64_t main = 0, peer = 0, host = 0, disk = 0, staged = 0, peer_fetch = 0;
        double pool_ms = 0, read_ms = 0;
        size_t lane = 0;
    };
    std::vector<Routes> routed;
    Observation seen;
    std::vector<Migration::Hinge> sums, reads;
    std::vector<double> bytes, read_bytes;
    double windows = 0, squares = 0;

    static double duration(double n, double bytes_ms) { return bytes_ms > 0 ? n / bytes_ms : 0; }

    // Lanes are indexed by the planner, independent of CUDA ordinals.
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
            // Charge covered staging as occupied bytes. The exposed tail
            // is outside the core interval and cannot fund more copies.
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
        std::fill(routed.begin(), routed.end(), Routes{});
    }

    // Only the delta belongs in the means. A transient last-window lead
    // must not become a fresh sample each time a move spends some of it.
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

}  // namespace basalt::core::plan
