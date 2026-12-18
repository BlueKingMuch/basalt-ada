// CPU-only cases for the window ledger and the physical placement contract.
#include "basalt/core/plan/layer_ledger.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>

namespace {
using namespace basalt::core::plan;

void check(bool ok, const char* reason) {
    if (!ok) {
        std::fprintf(stderr, "expert tier planner: %s\n", reason);
        std::exit(1);
    }
}

void seed() {
    // Layer zero monopolizes the head, but cannot take another size,
    // another peer block or the last two RAM experts of any layer.
    const std::vector<SeedLayer> layout = {
        {100, 128, 0, 1, 1, 4}, {100, 128, 0, 1, 1, 4},
        {100, 128, 1, 1, 1, 4}, {200, 256, 1, 1, 1, 4}};
    std::vector<std::pair<int32_t, int32_t>> order;
    for (int l = 0; l < 4; ++l)
        for (int e = 5; e >= 0; --e) order.emplace_back(l, e);
    for (bool copies : {true, false}) {
        const auto placed = seed_experts(layout, 6, 2, copies, order);
        check(placed.size() == layout.size(), "infeasible placement");
        std::vector<int> seen(24), pinned(4), main, peer;
        for (int l = 0; l < 4; ++l) {
            const auto& s = placed[l];
            check(s.ram.size() == 4 && s.peer.size() == 1 && s.main.size() == !copies, "capacity");
            for (int id : s.main) main.push_back(id);
            for (int id : s.peer) {
                check(layout[id / 6].block == layout[l].block, "peer block");
                peer.push_back(id);
            }
            for (int id : s.ram) ++pinned[id / 6];
            for (const auto* group : {&s.ram, &s.peer, &s.main})
                for (int id : *group)
                    check(++seen[id] == 1 && layout[id / 6].bytes == layout[l].bytes, "overlap or size");
        }
        check(*std::min_element(pinned.begin(), pinned.end()) >= 2, "RAM floor");
        if (!copies) {
            std::sort(main.begin(), main.end());
            check(main == std::vector<int>({3, 4, 5, 23}), "global primary head");
        }
        check(std::find(peer.begin(), peer.end(), 2) != peer.end(), "peer skipped global head");
        for (int id : {3, 4, 5, 23}) check(seen[id] && std::find(peer.begin(), peer.end(), id) == peer.end(), "copy reserve");
    }
    SessionDemand demand;
    demand.reset(4, 6, 2, order);
    SessionDemand::Profile empty;
    SessionDemand::Forecast forecast;
    demand.predict({{&empty, 1}}, forecast);
    check(forecast.hit[5] > forecast.hit[0], "descending pack prior");
}

void route_windows() {
    SessionDemand demand;
    demand.reset(2, 4, 2);
    auto a = std::make_shared<SessionDemand::Slot>(), b = std::make_shared<SessionDemand::Slot>();
    a->counts.resize(demand.size());
    b->counts.resize(demand.size());
    std::vector<SessionDemand::Segment> active{{a, 1, 25}, {b, 2, 47}};
    const int32_t first[] = {0, 1, 1, 2, 1, 3};
    const int32_t second[] = {2, 3, 0, 2, 2, 3};
    for (auto e : {0, 1, 2, 3}) ++a->counts[4 + e];
    demand.log_routes(active, 1, first, 3);
    for (const auto& s : active) s.slot->accumulate(s.rows, 3, s.remaining);
    active[0].rows = 2;
    active[1].rows = 1;
    for (auto e : {0, 2, 3}) ++a->counts[4 + e];
    demand.log_routes(active, 1, second, 3);
    for (const auto& s : active) s.slot->accumulate(s.rows, 3, s.remaining - s.rows);
    check(a->counts == std::vector<uint32_t>({0, 0, 0, 0, 2, 1, 2, 1}), "first slot distinct credits");
    check(b->counts == std::vector<uint32_t>({0, 0, 0, 0, 0, 2, 2, 2}), "second slot repeated IDs");
    check(a->unflushed_rows == 3 && a->cohort_rows == 6 && a->last_remaining == 23, "dispatch widths");
    check(b->unflushed_rows == 3 && b->cohort_rows == 6 && b->last_remaining == 46, "dispatch remainder");
    SessionDemand direct = demand;
    SessionDemand::Profile expected;
    direct.observe(expected, a->counts, 3, false, 23, {}, 2);
    a->flush(demand, false);
    a->flush(demand, false);
    check(a->profile.p == expected.p && a->profile.mass == expected.mass, "duplicate flush");
    // The remaining tokens stay for a forecast that follows the flush.
    check(!a->unflushed_rows && !a->cohort_rows && a->last_remaining == 23 &&
          std::accumulate(a->counts.begin(), a->counts.end(), 0) == 0 && b->counts[5] == 2, "independent flush");
}

void cadence() {
    Migration::Cadence c;
    const auto due = [&](bool busy = false, bool free = false) { return c.due(512, 16, busy, free); };
    check(due() && !due(true) && due(true, true), "dirty plan or available slot");
    c.planned(true);
    check(!due(true) && due(), "wait for the primary, then continue");
    c.planned(false);
    for (int i = 0; i < 16; ++i, ++c.rows) check(!due(), "replanned at equilibrium");
    check(due() && !due(true) && due(true, true), "half recurrence or active refill");
    c.planned(false);
    c.rows += 3;
    check(!c.due(8, 2, false, false) && !due(), "short interval");
    ++c.rows;
    check(c.due(8, 2, false, false) && !due(), "small population cadence");
    c.dirty = true;
    check(due() && !due(true), "slot change lost during transfer");
}

void free_link() {
    Migration::Window w;
    w.lanes.resize(1);
    auto& main = w.lanes.front();
    main.bytes_ms = 100;
    main.service_ms_per_byte = 0.001;
    LayerLedger ledger;
    ledger.routed.resize(1);
    auto& r = ledger.routed.front();
    r.main = 3000;
    r.staged = 100;
    r.read_ms = 40;
    r.pool_ms = 50;
    ledger.observe(w, 0);
    check(std::abs(w.cover_ms - 3.1) < 1e-6 && main.occupied_bytes == 100 &&
          main.interference_ms_per_byte == 0, "covered stage or wait billed twice");
    r.main = 1000;
    r.staged = 300;
    ledger.observe(w, 0, 0.7);
    check(std::abs(w.cover_ms - 2) < 1e-6 && main.occupied_bytes == 100, "partly exposed stage");
    check(std::abs(ledger.seen.host.exposed.ms - 2) < 1e-6 &&
          std::abs(main.interference_ms_per_byte - 0.005) < 1e-9, "direct refill competition");
    r.pool_ms = 50;
    ledger.observe(w, 0);
    check(w.cover_ms == 0 && main.occupied_bytes == 0 && main.interference_ms_per_byte == 0,
          "CPU stall or stale transfer became link credit");

    Migration m;
    m.reset({1000}, 3);
    m.forecast.hit = {0.1f, 0.2f, 0.9f};
    m.forecast.variance.resize(3);
    const std::vector<int> location{0, 0, Migration::host};
    w.layers.clear();
    w.cover_ms = 11;
    w.useful_windows = 30;
    w.host_per_hit_ms = 1;
    w.disk_ms_per_byte = 0.01;
    const auto normal = m.select(w, location);
    check(normal.size() == 1 && normal.front().out == 0, "host fallback");
    w.disk_fallback = {1, 0, 0};
    const auto costly = m.select(w, location);
    check(costly.size() == 1 && costly.front().out == 1, "missing pack read premium");
}

void redistribute() {
    constexpr size_t layers = 40, experts = 384;
    std::vector<size_t> sizes;
    std::vector<int> location;
    Migration m;
    Migration::Window w;
    LayerLedger book;
    book.routed.resize(layers);
    w.host_ms_per_byte = 1e-6;
    w.useful_windows = 48;
    w.lanes.resize(3);
    for (size_t i = 0; i < w.lanes.size(); ++i) {
        auto& lane = w.lanes[i];
        lane.root = i;
        lane.bytes_ms = i ? 1.44e6 : 12e6;
        lane.service_ms_per_byte = i ? 6e-8 : 5e-8;
        lane.host_only = true;
        if (i) {
            lane.first_layer = (i - 1) * layers / 2;
            lane.end_layer = i * layers / 2;
        }
    }
    const auto edge = [](size_t l) { return l < 6 || l >= layers - 6; };
    for (size_t l = 0; l < layers; ++l) {
        sizes.push_back(l % 2 ? 1500000 : 1000000);
        for (size_t e = 0; e < experts; ++e)
            location.push_back(e < 12 ? 0 : e < 16 ? 1 + (int) (l / (layers / 2)) : Migration::host);
    }
    m.reset(sizes, experts);
    auto& q = m.forecast;
    q.variance.assign(location.size(), 0);
    for (size_t l = 0; l < layers; ++l)
        for (size_t e = 0; e < experts; ++e)
            q.hit.push_back(edge(l) ? (e < 128 ? 0.0625f : 0.f) : (e < 8 ? 1.f : 0.f));
    for (int window = 0; window < 48; ++window) {
        for (size_t l = 0; l < layers; ++l) {
            auto& r = book.routed[l];
            r.lane = 1 + l / (layers / 2);
            r.main = sizes[l] * (edge(l) ? 1 : 8);
            r.host = sizes[l] * (edge(l) ? 7 : 0);
        }
        book.observe(w, std::exp(-1. / 48));
    }
    const auto tail = [&]() {
        double ms = 0;
        for (const auto& h : w.layers) ms += h.exposed_ms;
        return ms;
    };
    const double before = tail();
    // Independent links must both see donors, even when the primary
    // could otherwise take the entire set in a single window.
    w.lanes[0].occupied_bytes = w.cover_ms * w.lanes[0].bytes_ms - 60e6;
    const auto moves = m.select(w, location);
    int lanes[3] = {};
    for (auto v : moves) {
        const size_t a = v.in / experts, b = v.out / experts;
        check(v.to >= 0 && v.from == Migration::host && v.net_ms > 0, "direction or net");
        check(location[v.out] == v.to && location[v.in] == v.from && sizes[a] == sizes[b], "size or reuse");
        check(edge(a) && !edge(b), "U direction");
        const auto& lane = w.lanes[v.to];
        check(a >= lane.first_layer && a < lane.end_layer && b >= lane.first_layer && b < lane.end_layer, "peer block");
        std::swap(location[v.in], location[v.out]);
        ++lanes[v.to];
    }
    book.settle(w, m);
    check(lanes[0] && lanes[1] && lanes[2] && tail() < before * 0.95, "insufficient relief");
    std::printf("40 x 384: main %d, peer blocks %d/%d, exposed %.3f -> %.3f ms\n", lanes[0], lanes[1], lanes[2], before, tail());
}

void slow_peer() {
    constexpr size_t bytes = 12450000;
    Migration m;
    m.reset({bytes}, 64);
    Migration::Window w;
    w.cover_ms = 4;
    w.useful_windows = 48;
    w.lanes.resize(2);
    auto& peer = w.lanes[1];
    peer.bytes_ms = 1.44e6;
    peer.root = 1;
    peer.host_only = true;
    peer.tail_per_hit_ms = 0.03;
    peer.refill.fraction = 1;
    w.host_per_hit_ms = 0.7;
    std::vector<int> location(64, Migration::host);
    std::fill_n(location.begin(), 4, 1);
    auto& q = m.forecast;
    q.hit.resize(64);
    q.variance.resize(64);
    for (int i = 0; i < 64; ++i) q.hit[i] = 1.f / (1 + i);
    for (int i = 0; i < 100; ++i) check(m.select(w, location).empty(), "Zipf churn");
    std::rotate(q.hit.begin(), q.hit.end() - 4, q.hit.end());
    check(m.select(w, location).empty(), "single-window link");
    peer.cycle_ms = bytes / peer.bytes_ms;
    auto moves = m.select(w, location);
    check(moves.size() == 1 && moves[0].in == 4 && moves[0].net_ms > 0, "slow link missed topic switch");
    const double net = moves[0].net_ms;
    peer.occupied_bytes = bytes;
    check(m.select(w, location).empty(), "double-spent peer budget");
    peer.occupied_bytes = 0;
    for (size_t i = 0; !moves.empty(); ++i) {
        check(i < 4, "peer ping-pong");
        std::swap(location[moves[0].in], location[moves[0].out]);
        moves = m.select(w, location);
    }
    for (int i = 0; i < 100; ++i) check(m.select(w, location).empty(), "steady link churn");
    std::printf("peer %.4f ms across 4 ms windows, first net %.4f ms, steady moves 0\n", peer.cycle_ms, net);
}

void cover() {
    Migration m;
    m.reset({1000, 1000}, 16);
    Migration::Window w;
    w.lanes.resize(1);
    w.lanes[0].bytes_ms = 1e6;
    w.host_ms_per_byte = 0.001;
    w.cover_ms = 12;
    w.useful_windows = 16;
    w.layers = {{3, 1, 0, 2, 0}, {0.5, 10.5, 10, 0, 1}};
    std::vector<int> location(32, 0);
    std::fill(location.begin() + 22, location.end(), Migration::host);
    m.forecast.hit.assign(32, 0.9f);
    m.forecast.variance.resize(32);
    std::fill(m.forecast.hit.begin() + 22, m.forecast.hit.end(), 0.5f);
    m.parked.assign(32, 0);
    m.parked[0] = 1;
    m.finish_parked(1, 1, 1, {});
    const auto moves = m.select(w, location);
    check(moves.size() == 2, "wrong number at cover cliff");
    for (auto v : moves) {
        check(v.out != 0 && v.out < 16, "parked profile lost its slot");
        std::swap(location[v.in], location[v.out]);
    }
    w.layers = m.settled();
    check(std::abs(w.layers[0].slack_ms - 0.2) < 1e-6 && !w.layers[0].exposed_ms, "overspent slack");
    for (int i = 0; i < 100; ++i) check(m.select(w, location).empty(), "cover ping-pong");
}

void checkpoint() {
    SessionDemand demand;
    demand.reset(2, 32, 2, {{0, 0}, {1, 1}});
    SessionDemand::Profile p, split, restored;
    SessionDemand::Prompt whole, chunks;
    std::vector<int32_t> ids;
    for (int i = 0; i < 256; ++i) {
        ids.push_back(i < 192 ? 0 : 20);
        ids.push_back(i < 192 ? 1 : 21);
    }
    demand.route(whole, 0, ids.data(), 256, 2);
    for (int i = 0; i < 256; i += 16) demand.route(chunks, 0, ids.data() + 2 * i, 16, 2);
    demand.finish_prompt(p, whole);
    demand.finish_prompt(split, chunks);
    check(p.p[20] > 0.98 && std::abs(split.p[20] - p.p[20]) < 1e-6, "chunking or suffix");
    std::vector<uint8_t> head(demand.bytes() + 7, 42);
    demand.save(p, head.data() + 7);
    check(head[6] == 42 && demand.load(restored, head.data() + 7, demand.bytes()), "checkpoint");
    check(!demand.load(restored, head.data() + 7, demand.bytes() - 1), "truncated checkpoint");
    for (size_t i = 0; i < p.p.size(); ++i) check(std::abs(p.p[i] - restored.p[i]) < 2e-5, "round trip");
    Migration m;
    m.reset({1000, 1000}, 32);
    demand.predict({{&p, 1}, {&restored, 1}}, m.forecast, 2);
    Migration::Window w;
    w.lanes.resize(1);
    w.lanes[0].bytes_ms = 1000;
    w.layers.resize(2);
    m.price_wake(w, std::vector<int>(64, Migration::host), 1e5, false);
    check(w.layers[0].exposed_ms > 0 && m.forecast.hit[20] > p.p[20], "cohort wake");
    p.p.assign(64, 0);
    demand.save(p, head.data());
    check(demand.load(restored, head.data(), demand.bytes()), "missing routes");
}
}  // namespace

int main() {
    route_windows();
    cadence();
    seed();
    free_link();
    redistribute();
    slow_peer();
    cover();
    checkpoint();
    std::puts("expert_tier_planner_test passed");
}
