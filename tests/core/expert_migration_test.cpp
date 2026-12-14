#include "basalt/core/plan/migration.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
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
    try { spans(); prediction(); periodic(); noise(); shift(); victims(); reuse(); budgets(); }
    catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
    return 0;
}
