#pragma once

#include "basalt/core/plan/migration.hpp"
#include "basalt/core/plan/observation.hpp"

#include <cmath>

namespace basalt::core::plan {

// The layer hinges of every MoE tier: per layer and producer, the decayed
// means behind Migration::Window::layers. Two kinds of evidence feed them.
// Routes: per layer what each tier served, priced at the window's rates,
// with a read hinge per layer for the file. Clocks: what stream events timed
// per layer, beside the bytes routed to each tier. Both take the same step
// per producer and window, weigh the windows alike and settle the moves.
struct LayerLedger {
    // One observation per routed layer. A staged expert consumes host
    // bandwidth as well as local memory. A file read precedes its pool job.
    struct Routes {
        uint64_t main = 0, peer = 0, host = 0, disk = 0, staged = 0, peer_fetch = 0;
        double pool_ms = 0, read_ms = 0;
        size_t lane = 0;
    };
    std::vector<Routes> routed;
    Observation seen;
    // A sum's share field holds the producer's bytes in windows that waited
    // for it. windows and squares sum the decay weights and their squares.
    std::vector<Migration::Hinge> sums, reads;
    std::vector<double> bytes, read_bytes;
    double windows = 0, squares = 0;
    // Clocks: the bytes routed by layer and tier, tier_bytes[layer * (lanes
    // + 1) + tier] with the host first, then each peer lane, the primary
    // last. rate_ms and rate_bytes price a tier's byte over whole windows,
    // the primary's own cover last. The pool's own time and bytes exclude
    // staged copies, and pool_late counts its bytes in layers that waited
    // for the pool itself.
    std::vector<double> tier_bytes, rate_ms, rate_bytes;
    double pool_ms = 0, pool_bytes = 0, pool_late = 0;

    static double duration(double n, double bytes_ms) { return bytes_ms > 0 ? n / bytes_ms : 0; }

    // Routes. Lanes are indexed by the planner, independent of CUDA ordinals.
    void observe(Migration::Window& w, double keep, double head_ms = 0);
    // Clocks for `layers` layers: clocks[layer] as the window's events timed
    // it, devices[d] the card of lane d (the primary first) and memory[d]
    // its memory bytes per ms. Replay prices only topology and routed work:
    // wall clocks, copy completion times and capture order never count.
    void observe(Migration::Window& w, double keep, const std::vector<Observation::Layer>& clocks, size_t layers,
                 const std::vector<int>& devices, const std::vector<double>& memory, bool replay);
    // Lanes changed: lane i continues the evidence of former lane from[i], of
    // `previous` lanes; an index past them starts afresh. The rates keep the
    // primary's own cover last.
    void remap(Migration::Window& w, std::vector<size_t> from, size_t previous);
    // Only the delta belongs in the means. A transient last-window lead
    // must not become a fresh sample each time a move spends some of it.
    void settle(Migration::Window& w, const Migration& migration);

private:
    // One producer at one layer in one window: the primary's cover, the
    // producer's service and the spare its own time left beside cover and
    // the others' tails, its lead at the join, and the time its routed work
    // (volume) explains. A lead beyond that is a queue ahead of the layer,
    // such as a refill on the same stream, not this layer's load. Returns
    // the exposed part. Where this window waited longer than the mean, the
    // price follows it, with its own lead and no slack.
    struct Sample {
        double cover_ms, service_ms, spare_ms, lead_ms, cost_ms, volume;
    };
    double record(Migration::Hinge& sum, double& volume, Migration::Hinge& price, double keep, const Sample& s) const;
};

}  // namespace basalt::core::plan
