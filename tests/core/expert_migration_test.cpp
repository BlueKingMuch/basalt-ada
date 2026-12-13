#include "basalt/core/plan/migration.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace {
using basalt::core::plan::Migration;
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Fixture {
    Migration planner;
    Migration::Window window{1, 24, 0.06, {{0, 8000, 0, 0, 0.005}, {1, 4000, 0, 0.01, 0.004}}};
    std::vector<int> owners;
    std::vector<float> zero, routes;
    int primary = 0, peer = 0, promoted = 0;

    explicit Fixture(size_t n) : owners(n, Migration::host), zero(n), routes(n) {
        planner.reset({1000, 1000}, n / 2);
        std::fill_n(owners.begin(), n / 4, 0);
        std::fill_n(owners.begin() + n / 4, n / 4, 1);
    }
    void sample() { planner.observe(zero, routes, 0.9); }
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

void profile() {
    Fixture f(128);
    std::vector<int32_t> rank(128);
    for (int i = 0; i < 128; ++i) rank[i] = i;
    f.planner.profile(rank, 32);
    std::fill_n(f.routes.begin() + 8, 16, 1);
    std::fill_n(f.routes.begin() + 64, 8, 1);
    for (int i = 0; i < 16; ++i) f.sample();
    check(f.step() == 8, "recurring misses must still move");
    for (int i = 0; i < 8; ++i) check(f.owners[i] == 0, "discarded predictive profile head");
    // Coverage alone says nothing: a quarter of the active set on a
    // quarter of the slots must not bias the choice of a victim.
    Fixture random(128);
    random.planner.profile(rank, 32);
    std::fill_n(random.routes.begin() + 8, 8, 1);
    std::fill_n(random.routes.begin() + 64, 24, 1);
    for (int i = 0; i < 16; ++i) random.sample();
    check(random.step() && random.owners[0] != 0, "chance-level coverage biased eviction");
    Fixture cold(128);
    cold.planner.profile(rank, 32);
    std::fill_n(cold.routes.begin() + 64, 56, 1);
    for (int i = 0; i < 20; ++i) cold.step();
    check(cold.primary && cold.peer && cold.owners[0] != 0, "stale profile pinned a cold expert");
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
    try { shift(); noise(); profile(); budgets(); }
    catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
    return 0;
}
