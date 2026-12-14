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
}  // namespace

int main() {
    try {
        spans(); prediction(); zipf(); periodic(); noise(); resident_noise();
        shift(); prefixes(); opportunity(); restore(); victims(); reuse(); budgets();
    }
    catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
    return 0;
}
