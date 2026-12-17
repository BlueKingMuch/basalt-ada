#include "basalt/core/plan/migration.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {
using basalt::core::plan::Migration;
using basalt::core::plan::SessionDemand;
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Fixture {
    Migration planner;
    Migration::Window window{1, 24, 0.06, {{0, 8000, 0, 0, 0.005}, {1, 4000, 0, 0.01, 0.004}}};
    std::vector<int> owners;
    SessionDemand demand;
    SessionDemand::Profile profile;
    std::vector<uint32_t> routes, row;
    int primary = 0, peer = 0, promoted = 0;

    explicit Fixture(size_t n) : owners(n, Migration::host), routes(n), row(n) {
        planner.reset({1000, 1000}, n / 2);
        demand.reset(2, n / 2, n / 32);
        std::fill_n(owners.begin(), n / 4, 0);
        std::fill_n(owners.begin() + n / 4, n / 4, 1);
    }
    void sample() {
        std::transform(routes.begin(), routes.end(), row.begin(), [](auto hits) { return hits != 0; });
        demand.observe(profile, row, 1, false);
        demand.predict({{&profile, 1}}, planner.forecast);
    }
    int step() {
        sample();
        const auto moves = planner.select(window, owners);
        for (auto m : moves) {
            check(m.net_ms > 0 && owners[m.in] == m.from && owners[m.out] == m.to, "conflicting moves");
            std::swap(owners[m.in], owners[m.out]);
            primary += m.to == 0;
            peer += m.to != 0;
            promoted += m.from == 1;
        }
        return (int) moves.size();
    }
};

void spans() {
    SessionDemand demand;
    demand.reset(1, 4, 1);
    auto split = demand;
    SessionDemand::Profile a, b;
    SessionDemand::Prompt whole, pieces;
    whole.add({6, 2, 1, 1}, {0, 2, 1, 1}, 10, 4);
    pieces.add({5, 0, 0, 0}, {}, 5, 0);
    pieces.add({1, 2, 0, 0}, {0, 2, 0, 0}, 3, 2);
    pieces.add({0, 0, 1, 1}, {0, 0, 1, 1}, 2, 2);
    demand.finish_prompt(a, whole);
    split.finish_prompt(b, pieces);
    check(a.p == b.p && a.mass == b.mass && !pieces.rows, "physical spans changed the logical prompt");
    check(a.p[1] > a.p[0], "the prompt suffix lost its weight");
    const int32_t ids[] = {0, 0, 0, 0, 0, 0, 1, 1, 2, 3};
    demand.route(whole, 0, ids, 10, 1);
    split.route(pieces, 0, ids, 8, 1);
    split.route(pieces, 0, ids + 8, 2, 1);
    demand.finish_prompt(a, whole);
    split.finish_prompt(b, pieces);
    check(a.p == b.p && a.p[3] > a.p[2], "streamed suffix must survive the chunk boundary");
    SessionDemand::Forecast one, many;
    demand.predict({{nullptr, 1}}, one);
    split.predict({{nullptr, 1}}, many);
    check(one.hit == many.hit, "split prompt duplicated population evidence");
}

void prediction() {
    SessionDemand demand;
    demand.reset(2, 64, 4, {{0, 0}, {0, 1}});
    SessionDemand::Profile a, b;
    SessionDemand::Forecast forecast;
    std::vector<uint32_t> x(128), y(128);
    for (int l : {0, 64}) {
        std::fill_n(x.begin() + l, 4, 20000);
        std::fill_n(y.begin() + l + 4, 4, 1);
    }
    demand.observe(a, x, 20000, true);
    check(a.mass <= demand.recurrence() && a.p.front() > 0.99, "long prompt lost its direction");
    b = a;
    demand.observe(a, y, 1, false);
    check(a.mass <= demand.recurrence() + 1 && a.p[4] > a.p[0], "domain surprise retained prompt mass");
    for (int i = 0; i < 16; ++i) demand.observe(a, y, 1, false);
    check(a.p[4] > a.p[0] && b.p.front() > 0.99, "answer did not replace prompt or crossed slots");
    demand.predict({{&a, 2}, {&b, 3}}, forecast);
    for (size_t i = 0; i < x.size(); ++i) {
        const double hit = 1 - std::pow(1 - a.p[i], 2) * std::pow(1 - b.p[i], 3);
        check(std::abs(forecast.hit[i] - hit) < 1e-6 && forecast.variance[i] >= 0, "window union");
    }
    std::vector<uint8_t> bytes(demand.bytes());
    demand.save(a, bytes.data());
    SessionDemand::Profile copy;
    check(demand.load(copy, bytes.data(), bytes.size()) && copy.mass == a.mass, "evidence restore");
    for (int l : {0, 64}) {
        double sum = 0;
        for (int i = l; i < l + 64; ++i) sum += copy.p[i];
        check(std::abs(sum - 4) < 1e-6, "checkpoint is not token normalized");
    }
    bytes[0]++;
    check(!demand.load(copy, bytes.data(), bytes.size()), "unknown profile version");
    demand.reset(48, 512, 10);
    check(demand.bytes() == 48 * 1024 + sizeof(double) + sizeof(uint32_t) + sizeof(float), "checkpoint footprint");

    // Predict before observing. Change the slot and the planned width
    // independently of the parity of the global ranking fold.
    demand.reset(2, 64, 4);
    a = b = {};
    std::vector<double> ewma(128);
    double mass = 0, local = 0, global = 0;
    for (int t = 0; t < 200; ++t) {
        const int rows = t % 3 + 1;
        auto& current = (t / 2) % 2 ? a : b;
        const auto& hits = (t / 2) % 2 ? x : y;
        demand.predict({{&current, rows}}, forecast);
        if (!(t % 2)) mass = 0.9 * 0.9 * mass + 1;
        std::vector<uint32_t> counts(128);
        for (size_t i = 0; i < hits.size(); ++i) {
            const double actual = hits[i] > 0;
            local += std::pow(actual - forecast.hit[i], 2);
            global += std::pow(actual - ewma[i], 2);
            if (!(t % 2)) ewma[i] += (actual - ewma[i]) / mass;
            counts[i] = actual ? rows : 0;
        }
        demand.observe(current, counts, rows, false);
    }
    std::printf("held-out Brier session %.8f global %.8f\n", local / 25600, global / 25600);
    check(local < global, "session forecast lost to the global window EWMA");
}

void zipf() {
    constexpr int layers = 48, experts = 512, k = 10, windows = 200;
    SessionDemand demand;
    demand.reset(layers, experts, k);
    SessionDemand::Profile slot;
    Migration planner;
    planner.reset(std::vector<size_t>(layers, 1000), experts);
    Migration::Window window{1, 24, 0.06, {{0, layers * 1000, 0, 0, 0.005}}};
    std::vector<int> owners(demand.size(), Migration::host), order(experts);
    std::vector<uint32_t> row(demand.size());
    std::vector<double> truth(experts);
    std::iota(order.begin(), order.end(), 0);
    for (int i : order) truth[i] = std::pow(i + 1, -0.85);
    const double scale = k / std::accumulate(truth.begin(), truth.end(), 0.0);
    for (auto& p : truth) p *= scale;
    check(truth.front() < 1, "invalid Zipf inclusion probabilities");
    for (int l = 0; l < layers; ++l)
        std::fill_n(owners.begin() + l * experts + experts / 2, experts / 2, 0);

    // Random systematic sampling without replacement. Each shuffled
    // interval is shorter than one and contains a point with probability
    // exactly its length. The k unit-spaced points give k distinct IDs.
    std::minstd_rand rng(77);
    const double recurrence = demand.recurrence();
    const double horizon = std::sqrt(recurrence * windows);
    double retained = recurrence, mass = recurrence;
    int first = 0, on_primary = 0;
    for (int t = 1; t <= windows; ++t) {
        std::fill(row.begin(), row.end(), 0);
        for (int l = 0; l < layers; ++l) {
            std::shuffle(order.begin(), order.end(), rng);
            double point = std::generate_canonical<double, 53>(rng);
            int drawn = 0;
            for (int i : order) {
                point -= truth[i];
                if (point < 0) {
                    point += 1;
                    row[l * experts + i] = 1;
                    ++drawn;
                }
            }
            check(drawn == k, "wrong routing width");
        }
        const int remaining = windows - t + 1;
        const double limit = std::sqrt(recurrence * std::max(recurrence, (double) remaining));
        const double old = std::min(mass, limit - 1);
        retained *= old / mass;
        mass = old + 1;
        demand.observe(slot, row, 1, false, remaining);
        check(slot.mass == mass && std::abs(slot.prior - retained) < 1e-4, "Zipf horizon or prior drift");
        demand.predict({{&slot, 1}}, planner.forecast);
        for (auto m : planner.select(window, owners)) std::swap(owners[m.in], owners[m.out]);
        on_primary = 0;
        for (int l = 0; l < layers; ++l)
            for (int i = 0; i < k; ++i) on_primary += owners[l * experts + i] == 0;
        if (!first && on_primary == layers * k) first = t;
    }

    // Average independent layers at each rank. Allow one recurrence
    // of sampling variance plus the residual bias of the initial prior.
    double error = 0, variance = 0, head = 0, expected = 0;
    for (int i : order) {
        double mean = 0;
        for (int l = 0; l < layers; ++l) mean += slot.p[l * experts + i] / layers;
        error += (mean - truth[i]) * (mean - truth[i]);
        const double bias = retained / recurrence * (1 / recurrence - truth[i]);
        variance += truth[i] * (1 - truth[i]) / (layers * recurrence) + bias * bias;
        if (i < k) { head += mean; expected += truth[i]; }
    }
    std::printf("Zipf head %.5f/%.5f squared error %.8f reference %.8f mass %.3f prior %.3f "
                "primary %d/%d first %d\n", head, expected, error, variance, slot.mass, slot.prior,
                on_primary, layers * k, first);
    check(error < variance, "stationary routing was diluted");
    check(first && first <= horizon && on_primary == layers * k, "slow Zipf admissions");
}

void periodic() {
    for (int cards : {1, 2}) {
        for (std::string_view pattern : {"ABAB", "BABA", "AABB", "ABBA"}) {
            Fixture f(128);
            if (cards == 1) f.window.lanes.resize(1);
            std::fill(f.owners.begin(), f.owners.end(), Migration::host);
            for (int base : {0, 64}) {
                std::fill_n(f.owners.begin() + base, 16, 0);
                if (cards == 2) std::fill_n(f.owners.begin() + base + 16, 16, 1);
            }
            std::vector<int> total(128);
            int misses = 0, moves = 0;
            for (int t = 0; t < 200; ++t) {
                std::fill(f.routes.begin(), f.routes.end(), 0);
                const int group = pattern[t % pattern.size()] == 'A' ? 32 : 36;
                for (int base : {0, 64}) {
                    for (int i = base + group; i < base + group + 4; ++i) {
                        ++f.routes[i];
                        ++total[i];
                        misses += f.owners[i] == Migration::host;
                    }
                }
                moves += f.step();
            }
            int active = 0, resident = 0;
            for (size_t i = 0; i < total.size(); ++i) if (total[i]) {
                check(total[i] == 100, "bad periodic workload");
                ++active;
                resident += f.owners[i] >= 0;
            }
            std::printf("GPUs=%d pattern=%s moves=%d active_on_gpu=%d/16 host=%d/1600\n",
                        cards, pattern.data(), moves, resident, misses);
            check(active == 16 && resident == 16, "periodic aliasing");
        }
    }
}

void shift() {
    Fixture f(128);
    for (int first : {64, 0}) {
        f.primary = f.peer = 0;
        std::fill(f.routes.begin(), f.routes.end(), 0);
        std::fill_n(f.routes.begin() + first, 56, 1);
        for (int i = 0; i < 20; ++i) f.step();
        check(f.primary && f.peer, "a tier froze after the topic changed");
        check(std::count(f.owners.begin() + first, f.owners.begin() + first + 56, Migration::host) == 0,
              "hot set did not converge");
        for (int i = 0; i < 80; ++i) check(!f.step(), "churn at equilibrium");
    }
    std::fill(f.routes.begin(), f.routes.end(), 0);
    for (size_t i = 0; i < f.routes.size(); ++i) f.routes[i] = f.owners[i] == 1;
    f.window.host_per_hit_ms = 0;
    for (int i = 0; i < 20; ++i) f.step();
    check(f.promoted > 0, "peer to primary starved");
}

void noise() {
    Fixture f(32768);
    std::minstd_rand rng(77);
    f.window.lanes[0].bytes_ms = 50000;
    for (int i = 0; i < 400; ++i) {
        for (auto& v : f.routes) v = rng() % 16 == 0;
        check(!f.step(), "stationary noise displaced established experts");
    }
    std::puts("noise 32768 x 400: 0 moves");
    std::fill(f.routes.begin(), f.routes.end(), 0);
    std::fill_n(f.routes.begin() + 20000, 256, 1);
    for (int i = 0; i < 10; ++i) f.step();
    check(f.primary > 0 && f.peer > 0, "noise history blocked a real shift");
    Fixture scan(2048);
    for (int i = 0; i < 16; ++i) {
        std::fill(scan.routes.begin(), scan.routes.end(), 0);
        std::fill_n(scan.routes.begin() + 1024 + i * 64, 64, 10000);
        check(!scan.step(), "single-window burst");
    }
}

void resident_noise() {
    constexpr int layers = 48, experts = 512, k = 10, arrivals = 24;
    SessionDemand demand;
    demand.reset(layers, experts, k);
    SessionDemand::Profile slot;
    Migration planner;
    planner.reset(std::vector<size_t>(layers, 1000), experts);
    Migration::Window window{1, 24, 0.06, {{0, 200000, 0, 0, 0.005}}};
    std::vector<int> owners(demand.size(), Migration::host);
    std::vector<uint32_t> row(demand.size());
    for (int l = 0; l < layers; ++l)
        std::fill_n(owners.begin() + l * experts, experts / 2, 0);

    // Keep the resident head out of the noise model. Test the same
    // realization with and without a genuine shift at the top of RAM.
    std::minstd_rand rng(77);
    auto& q = planner.forecast;
    for (int t = 0; t < 200; ++t) {
        for (auto& hit : row) hit = rng() % experts < k;
        demand.observe(slot, row, 1, false);
        demand.predict({{&slot, 1}}, q);
        auto set = [&](int i, float p) {
            q.hit[i] = p;
            q.variance[i] = (float) (p * (1 - p) / (slot.mass + 1));
        };
        for (int l = 0; l < layers; ++l)
            for (int e = 0; e < k; ++e) set(l * experts + e, 0.95f);
        check(planner.select(window, owners).empty(), "resident head licensed noise swaps");
        for (int l = 0; l < arrivals; ++l) set(l * experts + experts / 2, 0.85f);
        const auto moves = planner.select(window, owners);
        check(moves.size() == arrivals, "stationary noise followed real arrivals");
        for (auto m : moves)
            check(q.hit[m.in] == 0.85f && q.hit[m.out] < 0.95f && m.to == 0, "wrong admission");
    }
    std::puts("resident head 480, room 200 x 200: 0 false moves, 24/24 real arrivals");
}

void opportunity() {
    Fixture f(128);
    auto& q = f.planner.forecast;
    q.hit.assign(128, 0.005f);
    q.variance.assign(128, 0);
    q.hit[64] = 0.85f;
    q.hit[65] = 0.014f;  // above the global mean but below its own layer mean
    f.planner.evicted(65);
    f.window.lanes[0].limit = 0;
    f.window.lanes[1].limit = 1;
    auto moves = f.planner.select(f.window, f.owners);
    check(moves.size() == 1 && moves.front().in == 64, "cold eviction jumped the peer queue");

    f.window.lanes[0].limit = 1;
    f.window.lanes[1].limit = 0;
    f.planner.parked.assign(128, 0);
    q.hit[0] = 0;
    f.planner.parked[0] = 1;
    moves = f.planner.select(f.window, f.owners);
    check(moves.size() == 1 && moves.front().out != 0, "warm slot evicted before an unused slot");
    std::fill_n(f.planner.parked.begin(), 32, 1);
    moves = f.planner.select(f.window, f.owners);
    check(moves.size() == 1 && moves.front().out == 0, "protection froze the full cache");
    q.hit[64] = 0.04f;
    check(f.planner.select(f.window, f.owners).empty(), "refill exposure missing from the gain");
    std::puts("layer mean, parked opportunity and active override passed");
}

void restore() {
    Migration planner;
    planner.reset({1000, 2000}, 2);
    // Duplicate parked sessions cannot change the layer's total weight.
    const std::vector<float> recent{0, 0.9f, 0, 0};
    for (int copies : {1, 28}) {
        planner.parked = {0.25f * copies, 0.25f * copies, 0.5f * copies, 0};
        planner.finish_parked(copies * 0.5, 0.5, 2, recent);
        check(planner.parked == std::vector<float>({0.4375f, 0.9f, 0.75f, 0}), "parked window risk");
    }
    planner.finish_parked(0, 0, 1, recent);
    check(planner.parked == recent, "empty queue lost recent demand");

    planner.forecast.hit = {1, 0.5f, 0.75f, 0.5f};
    const std::vector<int> owners{0, 1, Migration::host, Migration::busy};
    Migration::Window w{0.25, 10, 0, {{0, 1000, 100}, {1, 500}}};
    w.lanes[1].cycle_ms = 8;
    auto read = w;
    // 4000 core bytes cover 1 ms, 1500 host bytes take 1.5 ms.
    planner.price_wake(read, owners, 4000, false);
    check(read.host_per_hit_ms == 0.5 / 0.75 && read.cover_ms == w.cover_ms, "wrong forecast or enlarged budget");
    for (const auto& lane : read.lanes)
        check(!lane.cycle_ms && !lane.interference_ms_per_byte, "charged an overlapping pinned copy");
    w.cover_ms = 1.25;
    w.lanes[1].exclusive = true;
    planner.price_wake(w, owners, 4000, true);
    check(w.host_per_hit_ms == 0.25 / 0.75 && w.lanes[0].bytes_ms == 500 && w.lanes[0].occupied_bytes == 50,
          "exchange changed forecast or missed the return trip");
    check(w.lanes[0].interference_ms_per_byte == 0.002 && w.lanes[1].interference_ms_per_byte == 0.004,
          "exchange did not price both directions");
    read.cover_ms = 2;
    planner.price_wake(read, owners, 0, false);
    check(read.host_per_hit_ms == 0.5 / 0.75, "forecast discounted the measured tail");

    // The same forecast by layer. Layer 0 misses nothing. In layer 1
    // 1500 host bytes take 1.5 ms under a measured cover of 1 ms.
    Migration::Window layered{0.25, 10, 0, {{0, 1000, 100}, {1, 500}}};
    layered.layers = {{0.5, 0.2, 0, 0.3, 0}, {}, {1, 0.9, 0.1, 0, 0.4}, {0, 0.3, 0, 0.7, 0}};
    layered.host_ms_per_byte = 0.0004;
    planner.price_wake(layered, owners, 4000, false);
    const auto& kept = layered.layers[0];
    const auto& woken = layered.layers[2];
    check(kept.exposed_ms == 0 && kept.slack_ms == 0.3 && kept.share == 0 && kept.cover_ms == 0.5,
          "a covered layer was charged for another layer's misses");
    check(woken.cover_ms == 1 && woken.service_ms == 1.5 && woken.exposed_ms == 0.5 && woken.slack_ms == 0 &&
          woken.share == 1 && woken.waited == 1, "the restored layer did not expose its misses");
    check(layered.layers[3].slack_ms == 0.7 && layered.host_ms_per_byte == 0.001 &&
          layered.host_per_hit_ms == 0.5 / 0.75, "wrong peer hinge, link price or whole-window price");
    layered.layers[2] = {2, 0.9, 0.1, 0, 0.4};
    planner.price_wake(layered, owners, 4000, false);
    check(layered.layers[2].exposed_ms == 0.1 && layered.layers[2].share == 0.4, "forecast hid a measured overhang");
    std::puts("parked normalization, recent hits and prefix prices passed");
}

void prefixes() {
    // Each improvement alone falls short of its penalty. Together they
    // cover the risk, with the highest physical slots breaking nonzero ties.
    Fixture f(128);
    f.window.lanes.resize(1);
    auto& q = f.planner.forecast;
    q.hit.assign(128, 0.1f);
    // Only the two groups in contention are uncertain. The rest of
    // the background is well measured, including at the last pair.
    q.variance.assign(128, 0);
    std::fill_n(q.variance.begin() + 64, 8, 0.01f);
    std::fill_n(q.variance.begin() + 24, 8, 0.01f);
    std::fill_n(q.hit.begin() + 64, 8, 0.4f);
    std::fill_n(q.hit.begin() + 16, 8, 1.0f);
    std::vector<int32_t> slots(128);
    std::iota(slots.begin(), slots.end(), 0);
    f.window.lanes[0].limit = 1;
    check(f.planner.select(f.window, f.owners, slots).empty(), "a single uncertain pair passed");
    f.window.lanes[0].limit = 8;
    const auto moves = f.planner.select(f.window, f.owners, slots);
    check(moves.size() == 8, "jointly profitable prefix was rejected");
    for (auto m : moves) check(m.out >= 24 && m.out < 32, "ignored the slot order of equally likely victims");
}

void victims() {
    Fixture f(128);
    f.window.lanes[0].limit = 0;
    f.window.lanes[1].bytes_ms = 4000;
    // Both groups recur, the second is a previously displaced working set.
    std::fill_n(f.routes.begin() + 64, 16, 1);
    for (int i = 0; i < 16; ++i) f.sample();
    for (size_t i = 72; i < 76; ++i) f.planner.evicted(i);
    f.planner.evicted(100);  // never used
    check(f.step() == 4, "peer did not use its available budget");
    for (int i = 72; i < 76; ++i) check(f.owners[i] == 1, "peer lost a proven primary victim");
    check(f.owners[100] == Migration::host, "unused eviction alone created evidence");
    check(f.step() == 4, "host admissions froze after victim promotion");
    check(f.planner.confirmed_victims() == 4, "counted unpublished peer victims");

    // Victims retain priority even when a host candidate ranks higher.
    Fixture near(128);
    near.window.lanes[0].limit = 0;
    near.planner.forecast.hit.assign(128, 0.1f);
    near.planner.forecast.variance.assign(128, 0);
    near.planner.forecast.hit[64] = 0.9f;
    near.planner.forecast.hit[65] = 0.8f;
    near.planner.evicted(65);
    near.window.lanes[1].limit = 1;
    const auto picked = near.planner.select(near.window, near.owners);
    check(picked.size() == 1 && picked.front().in == 65, "peer priority required a probability tie");

    // A resident working set on the peer survives a short change in topic.
    std::fill(f.routes.begin(), f.routes.end(), 0);
    std::fill_n(f.routes.begin() + 96, 8, 1);
    for (int i = 0; i < 16; ++i) f.sample();
    for (int i = 0; i < 8; ++i) f.step();
    check(f.owners[100] == 1, "a real second topic could not claim a peer slot");
}

void reuse() {
    Fixture f(128);
    f.window.lanes[0].limit = 0;
    f.window.lanes[1].bytes_ms = 4000;
    std::fill_n(f.routes.begin() + 64, 4, 1);
    for (int i = 0; i < 32; ++i) f.sample();
    for (size_t i = 64; i < 68; ++i) f.planner.evicted(i);
    std::fill(f.routes.begin(), f.routes.end(), 0);
    std::fill_n(f.routes.begin() + 80, 16, 1);
    for (int i = 0; i < 16; ++i) f.sample();
    const auto moves = f.planner.select(f.window, f.owners);
    check(moves.size() == 4, "peer budget went unused");
    for (const auto& m : moves)
        check(m.to == 1 && m.in >= 80 && m.in < 96, "old evictions outranked active demand");
    f.planner.parked.assign(128, 0);
    for (auto m : moves) f.planner.parked[m.out] = 1;
    for (auto m : f.planner.select(f.window, f.owners))
        check(!f.planner.parked[m.out], "parked evidence did not protect equal victims");
    Fixture single(128);
    std::fill_n(single.routes.begin() + 64, 24, 1000);
    single.sample();
    std::fill(single.routes.begin(), single.routes.end(), 0);
    check(!single.step(), "a single burst triggered migration");
}

void refill_price() {
    Fixture f(128);
    f.window.lanes.front().limit = 0;
    f.window.useful_windows = 2;
    auto& refill = f.window.lanes[1].refill;
    auto count = [&] { return f.planner.select(f.window, f.owners).size(); };
    auto& q = f.planner.forecast;
    q.hit.resize(f.owners.size());
    q.variance.resize(f.owners.size());
    std::fill_n(q.hit.begin() + 64, 4, 1);
    check(count() == 4, "quiet peer did not admit the working set");
    // Four 0.25 ms refills. A late join early in the cycle must
    // still count when the last window saw no transfer at all.
    refill.pending_ms = 0.75;
    refill.age(0.5);
    refill.finish(1);
    check(std::abs(refill.cost(0.25) - 0.15) < 1e-12 && !count(), "quiet window hid a burst");
    refill.pending_ms = 2;
    refill.finish(0);
    check(!refill.pending_ms && refill.blocked_ms == 0.75, "attributed an untimed wait");
    refill.age(0.5);
    refill.finish(1);
    check(count() == 4, "covered copies never restored admission");
    refill.fraction = 0.5;
    check(refill.cost(0.25) == 0.125 && !count(), "ignored current link contention");
    refill.pending_ms = 2;
    refill.finish(1);
    check(refill.blocked_ms == 1.375, "charged more than the copy time");
}

void budgets() {
    Fixture f(128);
    std::fill_n(f.routes.begin() + 64, 64, 1);
    for (int i = 0; i < 16; ++i) f.sample();
    auto count = [&] { return f.planner.select(f.window, f.owners).size(); };
    check(count() == 12, "independent links");
    f.window.lanes[1].cycle_ms = 3;
    f.window.lanes[1].occupied_bytes = 1000;
    check(count() == 19, "peer work crossed primary phases");
    f.window.lanes[1].cycle_ms = f.window.lanes[1].occupied_bytes = 0;
    f.window.lanes.push_back({2, 3000, 0, 0.02, 0.005});
    std::fill_n(f.owners.begin() + 48, 16, 2);
    check(count() == 15, "additional peer");
    f.window.lanes[2].root = f.window.lanes[1].root = 0;
    f.window.lanes[1].occupied_bytes = 1000;
    check(count() == 7, "root and existing traffic");
    f.window.lanes[0].launch_ms = 5;
    check(count() == 6, "unprofitable primary exchanges");
    f.window.host_per_hit_ms = 0;
    check(count() == 0, "zero exposed tail");
    f.window.host_per_hit_ms = 1;
    f.window.lanes[0].launch_ms = 0;
    f.planner.reset({1000, 2000}, 64);
    for (int i = 0; i < 16; ++i) f.sample();
    check(count() == 0, "incompatible sizes");
    std::fill(f.owners.begin(), f.owners.end(), 0);
    check(count() == 0, "fully resident");
}

// One card, 1000-byte experts, a host hit of 1 ms. Tests fill each
// layer's host hinge. The primary's own cover per hit is optional.
struct Layered {
    Migration planner;
    Migration::Window window{1, 24, 0.25, {{0, 64000, 0, 0, 0.005}}};
    std::vector<int> owners;
    int experts;

    Layered(int layers, int width) : owners((size_t) layers * width, 0), experts(width) {
        planner.reset(std::vector<size_t>(layers, 1000), width);
        planner.forecast.hit.assign(owners.size(), 0);
        planner.forecast.variance.assign(owners.size(), 0);
        window.layers.resize(layers);
        window.host_ms_per_byte = 0.001;
    }
    void demand(int layer, int first, int count, float p, int owner) {
        for (int i = layer * experts + first; i < layer * experts + first + count; ++i) {
            planner.forecast.hit[i] = p;
            owners[i] = owner;
        }
    }
    std::vector<Migration::Move> step() {
        auto moves = planner.select(window, owners);
        for (auto m : moves) {
            check(m.net_ms > 0 && owners[m.in] == m.from && owners[m.out] == m.to, "conflicting layer moves");
            std::swap(owners[m.in], owners[m.out]);
        }
        return moves;
    }
};

// A steep head keeps the whole population dispersed, even after the
// last real arrival. Neither that head nor a spread of refill premiums
// is evidence for an admission from the noisy tail.
void evidence_blocks() {
    constexpr int width = 512, layers = 4;
    Layered f(layers, width);
    auto& q = f.planner.forecast;
    std::vector<float> recent(f.owners.size());
    f.window.lanes.front().bytes_ms = width * 1000;
    for (int l = 0; l < layers; ++l) {
        f.window.layers[l] = {1, 11, 10, 0, 1, 1};
        for (int e = 0; e < width; ++e) {
            const int i = l * width + e;
            recent[i] = 1.0f / (e + 1);
            if (e < width / 2) q.hit[i] = std::pow(e + 1, -0.85);
            else {
                f.owners[i] = Migration::host;
                q.hit[i] = 0.015f;
                q.variance[i] = 0.01f / (2 * std::log1p(layers * width / 2));
            }
        }
    }
    // A covered layer contributes genuine, unrelated dispersion to RAM.
    f.window.layers.back() = {11, 1, 0, 10, 0};
    for (int e = width / 2; e < width; ++e)
        q.hit[(layers - 1) * width + e] = std::pow(e - width / 2 + 1, -0.85);
    f.planner.finish_parked(0, 0, 1, recent);
    for (int leaders = 1; leaders <= 3; ++leaders) {
        const int head = leaders * width - 1;
        q.hit[head] = 0.85f;
        q.variance[head] = 0.001f;
        const auto moves = f.planner.select(f.window, f.owners);
        std::printf("leaders %d, noisy tail %zu, admitted %zu\n", leaders, f.owners.size() / 2 - leaders, moves.size());
        check(moves.size() == (size_t) leaders, "tail borrowed evidence from strong admissions");
        for (auto m : moves) check(q.hit[m.in] == 0.85f, "a noisy candidate displaced a leader");
    }

    // One leader followed by a single moderate pair, then enough
    // moderate pairs for a fresh block. The joint margin of four
    // uncertain arrivals still exceeds their gain at this hinge.
    Layered h(1, width);
    h.window.layers[0] = {1, 11, 10, 0, 1, 1};
    h.demand(0, 0, width / 2, 0.0f, 0);
    h.demand(0, width / 2, width / 2, 0.015f, Migration::host);
    h.demand(0, width / 2, 1, 0.9f, Migration::host);
    auto& v = h.planner.forecast.variance;
    std::fill(v.begin() + width / 2 + 1, v.end(), 0.0001f);
    v[width / 2] = 0.01f;
    for (int limit : {2, 5}) {
        h.window.lanes.front().limit = limit;
        check(h.planner.select(h.window, h.owners).size() == 1, "clipped hinge or shared prefix margin");
    }
    h.window.lanes.front().limit = 7;
    check(h.planner.select(h.window, h.owners).size() == 7, "a new block could not stand on its own");
}

// Distinct Zipf draws without replacement. A common header has a
// different head from the answer. Each topic permutes ranks around
// the same general working set. Count each host expert once per window.
struct ShortTurns {
    static constexpr int layers = 48, width = 512, k = 10, primary = 200, peer = 54;
    static constexpr size_t blob = 2764816;
    SessionDemand demand;
    Migration planner;
    Migration::Window window{25, 0, 0.08, {{0, 12e6, 0, 0, 0.005, 0.08 / blob}, {1, 1.6e6, 0, 0.01, 0.004, 0.04 / blob}}};
    std::vector<int> owners;
    std::vector<float> recent;
    std::vector<double> cdf;
    std::minstd_rand rng{77};
    int swaps = 0, peer_swaps = 0, header = 0;
    std::vector<int> misses = std::vector<int>(layers);

    ShortTurns() {
        std::vector<std::pair<int32_t, int32_t>> order;
        for (int l = 0; l < layers; ++l) {
            for (int e = 0; e < width; ++e) {
                order.emplace_back(l, e);
                owners.push_back(e < primary ? 0 : e < primary + peer ? 1 : Migration::host);
                recent.push_back(std::pow(e + 1, -0.85));
            }
            window.layers.push_back({0.1, 1, 0.9, 0, 1, 1});
            window.layers.push_back({0.1, 0.1, 0, 0.1, 0, 0});
        }
        demand.reset(layers, width, k, order);
        planner.reset(std::vector<size_t>(layers, blob), width);
        window.host_ms_per_byte = 0.08 / blob;
        window.lanes[1].service_ms_per_byte = 0.01 / blob;
        double sum = 0;
        for (int i = 1; i <= width - k; ++i) cdf.push_back(sum += std::pow(i, -0.85));
        for (double& p : cdf) p *= k / sum;
    }

    void draw(std::vector<uint32_t>& counts, int topic, std::vector<uint8_t>* used = nullptr) {
        for (int l = 0; l < layers; ++l) {
            const double start = (double) (rng() - rng.min()) / ((double) rng.max() - rng.min() + 1);
            for (int j = 0; j < k; ++j) {
                int e = (int) (std::upper_bound(cdf.begin(), cdf.end(), start + j) - cdf.begin());
                if (topic < 0) e = width - 1 - e;
                else {
                    const int start_rank = primary + peer + topic * k;
                    if (e >= k && e < 2 * k) e += start_rank - k;
                    else if (e >= start_rank && e < start_rank + k) e -= start_rank - k;
                }
                const int id = l * width + e;
                ++counts[id];
                if (used && !(*used)[id]) {
                    (*used)[id] = 1;
                    misses[l] += owners[id] == Migration::host;
                }
            }
        }
    }

    void run(int slots, int rounds, int rows, int topic) {
        std::vector<SessionDemand::Profile> profiles(slots);
        std::vector<SessionDemand::Active> active;
        std::vector<uint32_t> common(demand.size());
        for (int i = 0; i < 6; ++i) draw(common, -1);
        for (int b = 0; b < slots; ++b) {
            auto prompt = common;
            for (int i = 6; i < 40; ++i) draw(prompt, topic + b);
            demand.observe(profiles[b], prompt, 40, true);
            active.push_back({&profiles[b], rows});
        }
        std::vector<std::vector<uint32_t>> counts(slots, std::vector<uint32_t>(demand.size()));
        std::vector<uint8_t> used(demand.size());
        for (int t = 0; t < rounds; ++t) {
            std::fill(used.begin(), used.end(), 0);
            for (int b = 0; b < slots; ++b)
                for (int j = 0; j < rows; ++j) draw(counts[b], topic + b, &used);
            const double rate = -std::expm1(-window.cover_ms * window.lanes[0].bytes_ms / (layers * primary * blob));
            for (size_t i = 0; i < recent.size(); ++i) recent[i] += rate * ((used[i] != 0) - recent[i]);
            const int left = rounds - t - 1;
            if ((t + 1) % 4) continue;
            for (int b = 0; b < slots; ++b) {
                demand.observe(profiles[b], counts[b], rows * 4, false, left, {}, slots);
                std::fill(counts[b].begin(), counts[b].end(), 0);
            }
            if (left <= 2) continue;
            const double interval = demand.recurrence() / (slots * rows);
            window.useful_windows = std::min(left - 2.0, -1 / std::expm1(-1 / std::sqrt(interval * left)));
            demand.predict(active, planner.forecast);
            planner.finish_parked(0, 0, 1, recent);
            for (auto m : planner.select(window, owners)) {
                std::swap(owners[m.in], owners[m.out]);
                if (!m.to && m.from == Migration::host) planner.evicted(m.out);
                swaps += !m.to;
                peer_swaps += m.to != 0;
                header += m.in % width >= width - k;
            }
        }
    }
};

void prior_uncertainty() {
    ShortTurns f;
    auto& d = f.demand;
    SessionDemand::Forecast cold, all, warm;
    d.predict({{nullptr, 1}}, cold);
    d.predict(std::vector<SessionDemand::Active>(16, {nullptr, 1}), all);
    const double r = d.recurrence(), p = cold.hit[0];
    const double slope = 16 * std::pow(1 - p, 15);
    const double common = slope * slope * p * (1 - p) / (r + 1);
    check(std::abs(all.common[0] - common) < 1e-6 && all.variance[0] >= common,
          "replicated prior counted as independent evidence");

    SessionDemand::Profile slot;
    std::vector<uint32_t> row(d.size());
    f.draw(row, -1);
    d.observe(slot, row, 1, true);
    d.predict({{nullptr, 1}}, warm);
    check(warm.hit == cold.hit, "a prompt contaminated the next answer prior");
    d.predict({{&slot, 1}}, warm);
    const auto uncertainty = [](const SessionDemand::Forecast& q) {
        return q.variance[0] / (q.hit[0] * (1 - q.hit[0]));
    };
    const double brief = uncertainty(warm);
    std::fill(row.begin(), row.end(), f.k);
    d.observe(slot, row, f.width, false);
    d.predict({{&slot, 1}}, warm);
    check(uncertainty(cold) > uncertainty(warm) && brief > uncertainty(warm), "inverted prior uncertainty");
    check(std::abs(uncertainty(warm) - 1.0 / (f.width + 1)) < 1e-6, "wrong conditional posterior");
    d.predict({{nullptr, 1}}, all);
    check(std::abs(all.hit[0] - (r * p + (double) f.k / f.width) / (r + 1)) < 1e-6,
          "a long answer cast more than one vote");

    SessionDemand::Profile fresh;
    for (int t = 0; t < 10; ++t) {
        std::fill(row.begin(), row.end(), 0);
        f.draw(row, 0);
        d.observe(fresh, row, 1, false, 64 - t, {}, 16);
    }
    check(fresh.prior / fresh.mass <= r / (r + 160) + 1e-6, "cohort retained a prior per slot");
    std::printf("normalized uncertainty cold %.6f brief %.6f warm %.6f, common %.6f\n",
                uncertainty(cold), brief, uncertainty(warm), common);
}

void inherited_precision() {
    SessionDemand demand;
    demand.reset(1, 16, 1);
    const double r = demand.recurrence();
    SessionDemand::Forecast cold, trained, prompt;
    std::vector<SessionDemand::Active> cohort(16, {nullptr, 1});
    demand.predict(cohort, cold);
    // Each answer votes once. Preserve the same mean so the only
    // change in the common posterior is the precision of that mean.
    std::vector<uint32_t> row(16, 1);
    for (size_t i = 0; i < row.size(); ++i) {
        SessionDemand::Profile answer;
        demand.observe(answer, row, row.size(), false);
    }
    demand.predict(cohort, trained);
    const double ratio = (r + 1) / (r + row.size() + 1);
    check(trained.hit == cold.hit && std::abs(trained.common[0] / cold.common[0] - ratio) < 1e-6,
          "the population's precision ignored real answers");

    SessionDemand::Profile slot;
    std::fill(row.begin(), row.end(), 0);
    row.front() = 1;
    demand.observe(slot, row, 1, true);
    for (auto& active : cohort) active.profile = &slot;
    demand.predict(cohort, prompt);
    const double p = slot.p[0], gradient = cohort.size() * std::pow(1 - p, cohort.size() - 1);
    const double pop = 1 / r;
    const double expected = (pop / (r + row.size() + 1) + (p - pop) / (r + 1)) * (1 - p);
    check(std::abs(prompt.common[0] - gradient * gradient * expected) < 1e-6,
          "a repeated header borrowed precision from unrelated answers");
}

void split_round() {
    SessionDemand d;
    d.reset(1, 16, 1);
    SessionDemand::Forecast one, split;
    d.predict({{nullptr, 1}}, one);
    d.predict(std::vector<SessionDemand::Active>(16, {nullptr, 1}), split, 8);
    const double p = one.hit[0], gradient = 8 * std::pow(1 - p, 7);
    const double shared = p * (1 - p) / (d.recurrence() + 1);
    const double variance = gradient * gradient * (shared + (one.variance[0] - shared) / 16);
    check(std::abs(split.hit[0] - (1 - std::pow(1 - p, 8))) < 1e-6 &&
          std::abs(split.variance[0] - variance) < 1e-6, "split round lost covariance or pooled distinct dispatches");

    SessionDemand::Profile a, b;
    std::vector<uint32_t> row(16);
    row[0] = 16;
    d.observe(a, row, 16, false);
    std::swap(row[0], row[1]);
    d.observe(b, row, 16, false);
    d.predict({{&a, 2}, {&a, 1}, {&b, 1}, {&b, 1}, {&a, 1}}, split, 2);
    check(std::abs(split.hit[0] - 2.0 / 3) < 1e-6 && std::abs(split.hit[1] - 1.0 / 3) < 1e-6 &&
          !split.variance[0] && !split.variance[1], "partial final window or deterministic hit");
}

void short_turns() {
    ShortTurns mixed;
    mixed.run(16, 64, 1, 0);
    const int missed = std::accumulate(mixed.misses.begin(), mixed.misses.end(), 0);
    std::printf("cohort 16: misses %d (%.6f per layer-row), primary %d peer %d header %d\n",
                missed, (double) missed / (16 * 64 * mixed.layers), mixed.swaps, mixed.peer_swaps, mixed.header);
    std::printf("per layer:");
    for (auto x : mixed.misses) std::printf(" %d", x);
    std::puts("");
    // Frozen count from the same deterministic stream on the old
    // planner. Require a gap larger than the scatter across layers.
    constexpr int reference = 110978;
    double scatter = 0;
    for (int x : mixed.misses) scatter += std::pow(x - (double) missed / mixed.layers, 2);
    check(missed + std::sqrt(2 * std::log(mixed.layers) * scatter) < reference, "short-turn host misses");
    check(!mixed.header && mixed.swaps > 0, "common header displaced decode experts or adaptation froze");
    ShortTurns topics;
    for (int topic : {0, 10, 0}) {
        const int before = topics.swaps;
        std::fill(topics.misses.begin(), topics.misses.end(), 0);
        for (int group = 0; group < 6; ++group) topics.run(4, 40, 2, topic);
        std::printf("cohort 4 topic %d: misses %d, primary %d\n", topic,
                    std::accumulate(topics.misses.begin(), topics.misses.end(), 0), topics.swaps - before);
        check(2 * (topics.swaps - before) < topics.layers * topics.primary, "topic rewrote half the cache");
    }
}

void attribution() {
    // Each layer routes one expert per row. A leads in layer 0 with 150
    // of 200 rows, B follows in layer 1 with 50. The windows waited 50 ms
    // in total for the host, and only one of the two layers was exposed.
    constexpr int width = 16, a = 0, b = width;
    SessionDemand demand;
    demand.reset(2, width, 1);
    SessionDemand::Profile profile;
    std::vector<uint32_t> counts(2 * width);
    counts[a] = 150;
    counts[a + 1] = 50;
    counts[b] = 50;
    counts[b + 1] = 150;
    demand.observe(profile, counts, 200, false);
    for (int exposed : {1, 0, -1}) {
        Layered f(2, width);
        demand.predict({{&profile, 1}}, f.planner.forecast);
        const auto& q = f.planner.forecast;
        check(q.hit[a] == 0.75f && q.hit[b] == 0.25f && q.variance[b] > 0, "wrong routing evidence");
        f.owners[a] = f.owners[b] = Migration::host;
        if (exposed < 0) f.window.layers.clear();
        else {
            // A is 0.75 ms of host work per window, B 0.25 ms. The exposed
            // layer waits whenever its expert is routed, 0.25 ms a window
            // on average. The other has 0.75 ms of cover left.
            const double work[2] = {0.75, 0.25};
            f.window.layers[exposed] = {work[exposed] - 0.25, work[exposed], 0.25, 0, 1, work[exposed]};
            f.window.layers[1 - exposed] = {work[1 - exposed] + 0.75, work[1 - exposed], 0, 0.75, 0};
        }
        for (int limit : {1, 2}) {
            f.window.lanes[0].limit = limit;
            const auto moves = f.planner.select(f.window, f.owners);
            if (exposed < 0) {
                check(moves.size() == (size_t) limit && moves.front().in == (size_t) a,
                      "one price for all layers no longer ranks by demand");
                continue;
            }
            // The exposed layer waited 0.25 ms per window. No expert can
            // save more than that, and the covered one saves nothing.
            const size_t expected = exposed ? b : a;
            check(moves.size() == 1 && moves.front().in == expected, "a covered expert outranked the bottleneck");
            check(!q.hit[moves.front().out], "an active slot paid for the admission");
            check(std::abs(moves.front().net_ms - (0.25 * 24 - 0.005)) < 1e-9, "sold more than the layer's overhang");
            const auto& left = f.planner.settled();
            check(left[exposed].exposed_ms < 1e-12 && left[1 - exposed].slack_ms == 0.75 &&
                  !left[1 - exposed].exposed_ms, "the layer account was not settled");
        }
    }
    std::puts("stall attribution: covered leader skipped, exposed layer chosen in both assignments");
}

void cliff() {
    // Layer 0 is covered with 2 ms to spare. Each of its residents is
    // routed in 90 % of the windows and would add 0.9 ms on the host.
    // Layer 1 waits 10 ms and has ten host candidates at 50 %.
    Layered f(2, 16);
    f.demand(0, 0, 16, 0.9f, 0);
    f.demand(1, 0, 6, 1, 0);
    f.demand(1, 6, 10, 0.5f, Migration::host);
    f.window.layers = {{3, 1, 0, 2, 0}, {0.5, 10.5, 10, 0, 1}};
    auto moves = f.step();
    check(moves.size() == 2, "a covered layer was not drained up to its slack");
    for (auto m : moves) check(m.in / 16 == 1 && m.out / 16 == 0, "wrong direction");
    auto left = f.planner.settled();
    check(std::abs(left[0].slack_ms - 0.2) < 1e-6 && !left[0].exposed_ms && std::abs(left[1].exposed_ms - 9) < 1e-6,
          "slack or overhang account");
    // The next decisions see what the first one left, however often
    // they are asked. A full price would be 0.9 ms out for 0.5 ms in.
    f.window.layers = left;
    for (int i = 0; i < 100; ++i) check(f.step().empty(), "a covered layer was drained past its slack");

    // Unused slots leave first and take no slack with them.
    Layered spare(2, 16);
    spare.demand(0, 0, 13, 0.9f, 0);
    spare.demand(1, 0, 6, 1, 0);
    spare.demand(1, 6, 10, 0.5f, Migration::host);
    spare.window.layers = f.window.layers = {{3, 1, 0, 2, 0}, {0.5, 10.5, 10, 0, 1}};
    moves = spare.step();
    check(moves.size() == 5, "cold slots and slack together");
    for (int i = 0; i < 3; ++i) check(moves[i].out >= 13 && moves[i].out < 16, "an active slot left before a cold one");
    check(std::abs(spare.planner.settled()[0].slack_ms - 0.2) < 1e-6, "cold slots consumed slack");

    // At the edge itself nothing is left to sell on either side: no
    // overhang to remove, and every eviction would be fully exposed.
    // Sampled routing must not find a profitable exchange there.
    Fixture edge(64);
    edge.window.lanes.resize(1);
    edge.window.host_ms_per_byte = 0.001;
    std::fill(edge.owners.begin(), edge.owners.end(), Migration::host);
    std::fill_n(edge.owners.begin(), 12, 0);
    std::fill_n(edge.owners.begin() + 32, 12, 0);
    std::minstd_rand rng(77);
    for (int t = 0; t < 200; ++t) {
        std::fill(edge.routes.begin(), edge.routes.end(), 0);
        // Residents recur. Host experts of layer 0 are hotter than some
        // residents of layer 1, and layer 1 has its own candidates.
        for (int i = 0; i < 12; ++i) edge.routes[i] = rng() % 10 < 9;
        for (int i = 12; i < 20; ++i) edge.routes[i] = rng() % 10 < 8;
        for (int i = 32; i < 44; ++i) edge.routes[i] = rng() % 10 < 7;
        for (int i = 44; i < 52; ++i) edge.routes[i] = rng() % 2;
        // Eight host experts at 80 % are 6.4 ms of host work, all of it
        // under the first layer's own cover and none to spare.
        edge.window.layers = {{6.4, 6.4, 0, 0, 0}, {0.5, 4.5, 4, 0, 1}};
        if (t < 100) { edge.sample(); continue; }
        check(!edge.step(), "ping-pong at the cover edge");
    }
    // The same evidence does move once the first layer really waits.
    edge.window.layers = {{2.4, 6.4, 4, 0, 1}, {0.5, 4.5, 4, 0, 1}};
    check(edge.step() > 0, "an exposed layer stayed frozen");

    // A hotter expert of the same layer relieves it by the difference.
    Layered same(1, 16);
    same.demand(0, 0, 15, 0.3f, 0);
    same.demand(0, 15, 1, 0.8f, Migration::host);
    same.window.layers = {{0.5, 2.5, 2, 0, 1}};
    moves = same.step();
    check(moves.size() == 1 && std::abs(moves.front().net_ms - (0.5 * 24 - 0.005)) < 1e-6, "exchange within a layer");
    std::puts("cover edge: drained to the slack only, 100 further decisions and 100 sampled rounds without a move");
}

void lead() {
    // The layer waits 0.2 ms for the host in every window, and a host
    // hit takes 1 ms. Whichever expert leaves the host, the window ends
    // at most 0.2 ms earlier, and only when that expert was routed.
    Layered f(2, 16);
    f.demand(0, 0, 1, 0.5f, Migration::host);
    f.demand(0, 1, 1, 0.4f, Migration::host);
    f.demand(0, 2, 1, 0.3f, Migration::host);
    f.window.layers = {{1, 1.2, 0.2, 0, 1, 1}, {2, 0, 0, 2, 0}};
    const auto moves = f.step();
    check(moves.size() == 3 && moves[0].in == 0 && moves[1].in == 1 && moves[2].in == 2, "wrong order under a short lead");
    check(std::abs(moves[0].net_ms - (0.5 * 0.2 * 24 - 0.005)) < 1e-6 && std::abs(moves[1].net_ms - (0.4 * 0.2 * 24 - 0.005)) < 1e-6,
          "a hit was paid more than the layer's lead");
    check(std::abs(moves[2].net_ms - (0.02 * 24 - 0.005)) < 1e-6 && f.planner.settled()[0].exposed_ms < 1e-9,
          "the lead was sold twice");

    // Layer 0 has cover to spare, but all its slots belong to a parked
    // prefix. Their protection is owed whatever this window's slack is.
    Layered parked(2, 16);
    parked.demand(1, 0, 15, 1, 0);
    parked.demand(1, 15, 1, 0.5f, Migration::host);
    parked.window.layers = {{6, 1, 0, 5, 0}, {1, 6, 5, 0, 1}};
    parked.planner.parked.assign(32, 0);
    std::fill_n(parked.planner.parked.begin(), 16, 1.0f);
    auto move = parked.planner.select(parked.window, parked.owners);
    // Two windows at 1 ms per hit until a refill, plus the fee of the
    // exchange that brings the expert back.
    check(move.size() == 1 && move[0].out < 16 && std::abs(move[0].net_ms - (0.5 * 24 - 2.005 - 0.005)) < 1e-6,
          "slack waived the protection of a parked prefix");
    parked.planner.parked[5] = 0;
    move = parked.planner.select(parked.window, parked.owners);
    check(move.size() == 1 && move[0].out == 5 && std::abs(move[0].net_ms - (0.5 * 24 - 0.005)) < 1e-6,
          "a protected slot left before an unused one");
    std::puts("lead and protection: a hit saves at most the layer's lead, slack does not waive a parked prefix");
}

void equilibrium() {
    // Closed loop on a fluid model. Middle layers route a few experts
    // almost always and hide 2 ms of host work under their own cover.
    // Edge layers spread the same routes over many experts and have no
    // cover to spare. Hinges follow from the placement after each round.
    constexpr int layers = 4, width = 32;
    constexpr double base[layers] = {0.2, 2, 2, 0.2}, hit_ms = 1, own_ms = 0.05;
    double stall[2] = {};
    for (int hinges : {0, 1}) {
        Layered f(layers, width);
        std::fill(f.owners.begin(), f.owners.end(), Migration::host);
        for (int l : {1, 2}) {
            f.demand(l, 0, 4, 0.9f, 0);
            f.demand(l, 4, 28, 0.0125f, Migration::host);
        }
        for (int l : {0, 3}) {
            f.demand(l, 0, 8, 0.25f, 0);
            f.demand(l, 8, 8, 0.25f, Migration::host);
        }
        f.window.lanes[0].service_ms_per_byte = own_ms / 1000;
        std::vector<int> moved(f.owners.size());
        const auto& q = f.planner.forecast.hit;
        int total = 0, last = 0;
        for (int round = 0; round < 120; ++round) {
            double waited = 0, misses = 0;
            f.window.layers.assign(layers, {});
            for (int l = 0; l < layers; ++l) {
                double cover = base[l], service = 0;
                for (int i = l * width; i < (l + 1) * width; ++i)
                    (f.owners[i] ? service : cover) += q[i] * (f.owners[i] ? hit_ms : own_ms);
                f.window.layers[l] = {cover, service, std::max(0.0, service - cover), std::max(0.0, cover - service),
                                      service > cover ? 1.0 : 0.0};
                waited += std::max(0.0, service - cover);
                misses += service / hit_ms;
            }
            if (round) check(waited <= stall[hinges] + 1e-12, "an exchange lengthened the windows");
            stall[hinges] = waited;
            f.window.host_per_hit_ms = waited / misses;
            if (!hinges) f.window.layers.clear();
            const auto moves = f.step();
            for (auto m : moves) check(!moved[m.in]++ && !moved[m.out]++, "an expert moved twice");
            total += (int) moves.size();
            if (!moves.empty()) last = round + 1;
        }
        std::printf("fluid layers %s: %d moves, last in round %d, waiting %.4f ms per window\n",
                    hinges ? "by hinge" : "at one price", total, last, stall[hinges]);
        check(last <= 40, "no equilibrium within 80 rounds of the end");
        // Each middle layer gives up two of its four leaders: the first
        // fits under the cover, the second costs 0.06 ms and saves 0.2625.
        if (hinges) check(total == 4 && std::abs(stall[1] - (3.4 - 4 * 0.2625 + 2 * 0.06)) < 1e-6, "wrong fluid optimum");
    }
    check(stall[1] < stall[0], "hinges did not shorten the windows");
}

void shrinkage() {
    // 48 layers of one host and one peer, each share measured over 32
    // windows. The host is exposed in 90 % of them in every layer. The
    // peer is covered in the first half of the layers and exposed in the
    // rest. Only the peer's difference is more than sampling can explain.
    constexpr int layers = 48, windows = 32;
    std::minstd_rand rng(77);
    std::vector<Migration::Hinge> hinges(2 * layers);
    double before = 0, after = 0;
    for (int l = 0; l < layers; ++l) {
        int host = 0, peer = 0;
        for (int t = 0; t < windows; ++t) {
            host += rng() % 10 < 9;
            peer += (int) (rng() % 20) < (l < layers / 2 ? 2 : 19);
        }
        hinges[2 * l] = {1, 1, 1, 0, (double) host / windows};
        hinges[2 * l + 1] = {1, 1, 1, 0, (double) peer / windows};
        before = std::max(before, std::abs(hinges[2 * l].share - 0.9));
    }
    hinges[2 * 7].service_ms = 0;   // the host served nothing in this layer
    hinges[2 * 7].share = 0;
    auto shrunk = hinges;
    Migration::regularize(shrunk, 2, windows);
    double mean = 0;
    for (int l = 0; l < layers; ++l) if (l != 7) mean += hinges[2 * l].share / (layers - 1);
    for (int l = 0; l < layers; ++l) {
        if (l != 7) after = std::max(after, std::abs(shrunk[2 * l].share - mean));
        const double peer = shrunk[2 * l + 1].share;
        check(l < layers / 2 ? peer < 0.3 : peer > 0.8, "a real difference between layers was averaged away");
        check(std::abs(peer - hinges[2 * l + 1].share) < 0.05, "a real difference between layers was shrunk");
    }
    check(!shrunk[2 * 7].share && std::abs(mean - 0.9) < 0.02, "an idle layer joined the mean");
    std::printf("layer shares over %d windows: host spread %.3f -> %.3f around %.3f, peer contrast kept\n",
                windows, before, after, mean);
    check(after < before / 3, "sampling noise survived as a price difference between layers");
    auto same = hinges;
    Migration::regularize(same, 2, 0);
    for (size_t i = 0; i < same.size(); ++i) check(same[i].share == hinges[i].share, "shrunk without evidence");
}

void seed_order() {
    constexpr int experts = 512;
    SessionDemand demand;
    demand.reset(1, experts, 1);
    std::vector<SessionDemand::Profile> sessions(16);
    std::vector<SessionDemand::Active> hot;
    for (auto& s : sessions) hot.push_back({&s, 1});
    std::vector<uint8_t> host(experts, 1);
    std::vector<float> parked(experts);
    parked.back() = 0.9f;
    host[0] = host[256] = 0;
    for (int shift : {0, 256, 0}) {
        for (auto& s : sessions) {
            s.mass = 100;
            s.p.assign(experts, 0);
            for (int i = 0; i < 128; ++i) s.p[shift + i] = 1.0f / (i + 1);
            const auto sum = std::accumulate(s.p.begin(), s.p.end(), 0.0);
            for (auto& p : s.p) p /= sum;
        }
        const auto order = demand.peer_order(hot, parked, host, {{500, 7}});
        check(order.size() == experts - 2 && order[0] == experts - 1 && order[1] == shift + 1,
              "seed ignored parked or active demand");
        check(std::find(order.begin(), order.end(), 500) < std::find(order.begin(), order.end(), 499),
              "displaced peer candidate lost priority");
        check(std::none_of(order.begin(), order.end(), [&](int i) { return !host[i]; }), "seed overlaps a resident");
        check(order == demand.peer_order(hot, parked, host, {{500, 7}}), "seed order depends on timing");
    }
    std::puts("peer seed: 16 ranked sessions, two topic shifts and parked/evicted priorities passed");
}

void uniform_hinges() {
    // Every layer waits for every producer all the time. The hinges then
    // state one price for all hits. They must reject the same noise and
    // follow the same shift as the per-hit prices, on both cards.
    Fixture f(4096), flat(4096);
    for (auto* x : {&f, &flat}) x->window.lanes[0].bytes_ms = 50000;
    f.window.host_ms_per_byte = 0.06 / 1000;
    f.window.lanes[1].service_ms_per_byte = 0.01 / 1000;
    const Migration::Hinge waiting{0, 1e6, 1e6, 0, 1};
    std::minstd_rand rng(77);
    for (int i = 0; i < 410; ++i) {
        if (i < 400) for (auto& v : f.routes) v = rng() % 16 == 0;
        else {
            std::fill(f.routes.begin(), f.routes.end(), 0);
            std::fill_n(f.routes.begin() + 2500, 256, 1);
        }
        flat.routes = f.routes;
        f.window.layers.assign(4, waiting);
        const int moves = f.step();
        check(moves == flat.step() && f.owners == flat.owners, "equally exposed layers left the common price");
        check(i >= 400 || !moves, "stationary noise moved experts between equally exposed layers");
    }
    check(f.primary > 0 && f.peer > 0, "exposed layers ignored a real shift");
    std::printf("equally exposed layers 4096 x 400: 0 moves, then %d primary and %d peer admissions as at one price\n",
                f.primary, f.peer);
}

void four_tier_noise() {
    constexpr int layers = 64, width = 512, k = 10;
    for (bool zipf : {false, true}) {
        SessionDemand demand;
        SessionDemand::Profile slot;
        demand.reset(layers, width, k);
        Migration m;
        m.reset(std::vector<size_t>(layers, 1000), width);
        Migration::Window w{1, 24, 0.06, {{0, 50000, 0, 0, 0.005}, {1, 16000, 0, 0.01, 0.004}}};
        w.disk_bytes_ms = 32000;
        w.disk_per_hit_ms = 0.12;
        std::vector<int> owners(demand.size()), order(width);
        std::vector<uint32_t> row(demand.size());
        std::vector<double> truth(width);
        std::iota(order.begin(), order.end(), 0);
        const int tiers[] = {0, 1, Migration::host, Migration::disk};
        for (size_t i = 0; i < owners.size(); ++i) owners[i] = tiers[(i % width) / (width / 4)];
        for (int i : order) truth[i] = zipf ? std::pow(i + 1, -0.85) : 1;
        const double scale = k / std::accumulate(truth.begin(), truth.end(), 0.0);
        for (double& p : truth) p *= scale;
        check(truth.front() <= 1, "invalid routing probability");

        // All four tiers already own the right ranks. Draw exactly k
        // distinct experts per layer and feed the full posterior to select.
        std::minstd_rand rng(77);
        for (int t = 0; t < 400; ++t) {
            std::fill(row.begin(), row.end(), 0);
            for (int l = 0; l < layers; ++l) {
                std::shuffle(order.begin(), order.end(), rng);
                double point = std::generate_canonical<double, 53>(rng);
                for (int i : order) {
                    point -= truth[i];
                    if (point < 0) {
                        row[l * width + i] = 1;
                        point += 1;
                    }
                }
            }
            demand.observe(slot, row, 1, false);
            demand.predict({{&slot, 1}}, m.forecast);
            check(m.select(w, owners).empty(), zipf ? "four-tier Zipf churn" : "four-tier uniform churn");
        }
        // Positive control on the same budgets and the same noisy suffix.
        for (int i : {width / 4, width / 2, 3 * width / 4}) {
            m.forecast.hit[i] = 1;
            m.forecast.variance[i] = m.forecast.sampling[i] = 0;
        }
        const auto moves = m.select(w, owners);
        check(moves.size() == 3, "noise suppressed real arrivals or borrowed their evidence");
        for (auto v : moves) check(m.forecast.hit[v.in] == 1, "noise followed a genuine arrival");
        std::printf("four tiers %s: 32768 x 400, 0 false moves, 3/3 real arrivals\n", zipf ? "Zipf" : "uniform");
    }
}

void four_tier_shift() {
    constexpr int width = 128, layers = 4, k = 3, cohort = 16, observations = 4096;
    const std::vector<size_t> sizes{1000, 2000, 2000, 1000};
    Migration m;
    m.reset(sizes, width);
    Migration::Window w{1, 64, 0.4, {{0, 8000, 0, 0, 0.005}, {1, 8000, 0, 0.08, 0.005}}};
    w.disk_bytes_ms = 16000;
    w.disk_ms_per_byte = 0.001;
    SessionDemand demand;
    demand.reset(layers, width, k);
    std::vector<SessionDemand::Profile> profiles(cohort);
    std::vector<SessionDemand::Active> hot;
    for (auto& profile : profiles) hot.push_back({&profile, 1});
    std::vector<int> owners(demand.size(), Migration::disk);
    for (int l = 0; l < layers; ++l) {
        auto end = owners.begin() + (l + 1) * width;
        std::fill(end - 48, end - 16, Migration::host);
        std::fill(end - 16, end - 8, 1);
        std::fill(end - 8, end, 0);
    }
    for (int start : {0, width / 2}) {
        // Different Zipf slopes across sessions, flatter at the edges.
        // Round cumulative counts so each layer retains k routes per row.
        for (int s = 0; s < cohort; ++s) {
            std::vector<uint32_t> counts(owners.size());
            for (int l = 0; l < layers; ++l) {
                double sum = 0, partial = 0;
                const double slope = (l == 0 || l == layers - 1 ? 0.7 : 0.9) + 0.05 * s / cohort;
                for (int e = 0; e < width; ++e) sum += std::pow(e + 1, -slope);
                int64_t previous = 0;
                for (int e = 0; e < width; ++e) {
                    partial += std::pow(e + 1, -slope);
                    const int64_t next = std::llround(partial / sum * observations * k);
                    counts[l * width + (start + e) % width] = (uint32_t) (next - previous);
                    previous = next;
                }
            }
            demand.observe(profiles[s], counts, observations, false, observations, {}, cohort);
        }
        demand.predict(hot, m.forecast);
        std::vector<int> path(owners.size());
        int last = 0, total = 0;
        for (int t = 0; t < 200; ++t) {
            // The main link is initially occupied by foreground work.
            w.lanes[0].occupied_bytes = t < 4 ? w.lanes[0].bytes_ms * w.cover_ms : 0;
            const auto moves = m.select(w, owners);
            if (!moves.empty()) last = t + 1;
            total += (int) moves.size();
            std::vector<bool> used(owners.size());
            size_t read = 0;
            for (auto v : moves) {
                check(!used[v.in] && !used[v.out] && owners[v.in] == v.from && owners[v.out] == v.to &&
                      sizes[v.in / width] == sizes[v.out / width] && v.net_ms > 0, "conflicting slot exchange");
                used[v.in] = used[v.out] = true;
                if (v.from == Migration::disk) {
                    check(v.to == Migration::host, "read bypassed RAM");
                    read += sizes[v.in / width];
                    path[v.in] = 1;
                } else if (v.from == Migration::host && v.to == 1 && path[v.in] == 1) path[v.in] = 2;
                else if (v.from == 1 && v.to == 0 && path[v.in] == 2) path[v.in] = 3;
                std::swap(owners[v.in], owners[v.out]);
            }
            check(read <= w.cover_ms * w.disk_bytes_ms, "size classes overspent the disk");
            for (size_t bytes : {1000, 2000}) {
                int main = 0, peer = 0, host = 0, disk = 0;
                for (size_t i = 0; i < owners.size(); ++i) if (sizes[i / width] == bytes) {
                    main += owners[i] == 0;
                    peer += owners[i] == 1;
                    host += owners[i] == Migration::host;
                    disk += owners[i] == Migration::disk;
                }
                check(main == 16 && peer == 16 && host == 64 && disk == 160, "class capacity drift");
            }
        }
        int chains = std::count(path.begin(), path.end(), 3);
        check(chains > 0 && last <= 100, "no complete promotion or no equilibrium");
        for (int l = 0; l < layers; ++l)
            for (int e = 0; e < 4; ++e) check(owners[l * width + start + e] == 0, "topic head missed primary");
        std::printf("four tiers c16 topic %d: %d moves, %d complete paths, last round %d, %d quiet\n",
                    start, total, chains, last, 200 - last);
    }
}

void disk_accounts() {
    constexpr int width = 16;
    Layered f(2, width);
    auto& w = f.window;
    w.lanes.push_back({1, 10000});
    w.layers.assign(4, {0, 1, 1, 0, 1, 1});
    w.disk_per_hit_ms = 1;
    w.disk_layers = {{1.5, 0.75, 0, 0.75, 0}, {0, 0.25, 0.25, 0, 1, 0.25}};
    std::fill(f.owners.begin(), f.owners.end(), Migration::host);
    f.demand(0, 0, 1, 150.f / 200, Migration::disk);
    f.demand(1, 0, 1, 50.f / 200, Migration::disk);
    check(f.step().empty(), "disk enabled without a rate");
    w.disk_bytes_ms = 10000;
    w.disk_launch_ms = 0.01;
    w.disk_interference_ms_per_byte = 0.00002;
    w.disk_occupied_bytes = 9001;
    check(f.step().empty(), "partial read budget");
    w.disk_occupied_bytes = 9000;
    const auto moves = f.step();
    check(moves.size() == 1 && moves[0].in == width && moves[0].from == Migration::disk &&
          moves[0].to == Migration::host && std::abs(moves[0].net_ms - (0.25 * 24 - 0.13)) < 1e-10,
          "covered disk leader beat exposed layer or read fee missing");
    const auto& left = f.planner.settled_disk();
    check(left[0].slack_ms == 0.75 && left[1].exposed_ms == 0 && f.planner.settled().size() == 4 &&
          f.planner.settled()[0].exposed_ms == 1, "disk changed host/peer stride or exposure");

    w.disk_layers = left;
    f.demand(1, 1, 1, 0, 0);
    f.demand(1, 2, 1, 0.5f, Migration::host);
    const auto host = f.step();
    check(host.size() == 1 && host[0].from == Migration::host && host[0].to == 0 &&
          f.planner.settled()[2].exposed_ms == 0.5 && f.planner.settled()[1].exposed_ms == 1 &&
          f.planner.settled_disk()[1].exposed_ms == 0, "host producer stride changed alongside disk");

    Layered edge(2, width);
    auto& d = edge.window;
    d.disk_bytes_ms = 10000;
    d.disk_ms_per_byte = 0.001;
    d.disk_layers = {{3, 1, 0, 2, 0}, {0.5, 10.5, 10, 0, 1}};
    edge.demand(0, 0, width, 0.9f, Migration::host);
    edge.demand(1, 0, 6, 1, Migration::host);
    edge.demand(1, 6, 10, 0.5f, Migration::disk);
    check(edge.step().size() == 2, "disk evictions crossed cover");
    d.disk_layers = edge.planner.settled_disk();
    check(std::abs(d.disk_layers[0].slack_ms - 0.2) < 1e-6 && d.disk_layers[1].exposed_ms == 9, "disk slack");
    for (int i = 0; i < 100; ++i) check(edge.step().empty(), "disk ping-pong");

    // One protected return, one unprotected slot and one in flight.
    Migration m;
    m.reset({1000}, 5);
    m.forecast.hit = {0, 0, 0, 0.5f, 0.5f};
    m.forecast.variance.resize(5);
    m.parked = {1, 0, 0, 0, 0};
    const std::vector<int> owners{Migration::host, Migration::host, Migration::busy, Migration::disk, Migration::disk};
    Migration::Window flat;
    flat.cover_ms = 1;
    flat.useful_windows = 3;
    flat.disk_bytes_ms = 4000;
    auto select = [&] { return m.select(flat, owners); };
    const auto unprotected = select();
    check(unprotected.size() == 1 && unprotected[0].out == 1, "parked host or in-flight victim");
    m.parked.clear();
    check(select().size() == 2, "default incremental disk price");
    flat.disk_limit = 1;
    check(select().size() == 1, "disk admission limit");
    flat.disk_interference_ms_per_byte = 0.001;
    check(select().empty(), "ignored host memory interference");
    std::puts("disk: covered 150/200 skipped, exposed 50/200 chosen, 100 quiet cliff rounds, wake protected");
}

void direct_peer() {
    Migration m;
    m.reset({1000}, 16);
    m.forecast.hit.assign(16, 0);
    std::fill_n(m.forecast.hit.begin(), 8, 1);
    m.forecast.variance.resize(16);
    std::vector<int> owners(16);
    std::fill_n(owners.begin(), 8, 1);
    Migration::Window w{1, 8, 0, {{0, 4000}, {0, 4000, 0, 0.1}}};
    for (auto& lane : w.lanes) lane.refill.fraction = 1;
    auto select = [&] { return m.select(w, owners); };
    const auto bounce = select();
    check(bounce.size() == 2 && std::abs(bounce.front().net_ms - 0.3) < 1e-10, "host bounce cost or root budget");
    for (auto& lane : w.lanes) lane.occupied_bytes = lane.bytes_ms;
    check(select().empty(), "busy root allowed bounce");
    w.lanes[1].p2p_bytes_ms = 8000;
    const auto direct = select();
    check(direct.size() == 8 && std::abs(direct.front().net_ms - 0.675) < 1e-10, "P2P price or host debit");
    w.lanes[1].p2p_bytes_ms = 3500;
    check(select().size() == 3, "P2P over budget");
    w.lanes[0].limit = 2;
    check(select().size() == 2, "primary limit bypassed");
    w.lanes[1].limit = 1;
    check(select().size() == 1, "peer limit bypassed");
    for (auto v : direct) {
        check(v.from == 1 && v.to == 0 && owners[v.in] == 1 && owners[v.out] == 0, "wrong P2P endpoints");
        std::swap(owners[v.in], owners[v.out]);
    }
    check(select().empty(), "P2P churn");
    std::puts("primary/peer: bounce 2 at 0.300 ms net, direct 8 at 0.675 ms net, both limits respected");
}
}  // namespace

int main() {
    try {
        direct_peer(); disk_accounts(); four_tier_shift(); four_tier_noise();
        seed_order(); spans(); prediction(); zipf(); periodic(); noise(); resident_noise();
        shift(); prefixes(); opportunity(); restore(); victims(); reuse(); budgets(); refill_price();
        attribution(); cliff(); lead(); equilibrium(); shrinkage(); uniform_hinges();
        evidence_blocks(); prior_uncertainty(); inherited_precision(); split_round(); short_turns();
    }
    catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
    return 0;
}
