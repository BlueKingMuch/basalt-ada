// tests/core/miss_split_test.cpp - the CPU pool's measured price and a decode layer's misses as the equalizer's
// window (no GPU): what the waves teach, what stays at its bound until they do, and that the split the equalizer
// makes from those prices is the bus's and the pool's equilibrium, row-aware and within the cards' scratch.
#include "basalt/core/plan/miss_split.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::core::plan;

static int g_fail = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                  \
        }                                                              \
    } while (0)

namespace {

constexpr double kBlob = 12.45e6;          // an expert of the test pack
constexpr double kPool = 36.0e6;           // the pool streams this many bytes a ms with nothing beside it
constexpr double kRowMs = 0.10;            // one row's products over a blob of kBlob
constexpr double kLost = 0.20;             // a pass's share a staged expert costs the pool
constexpr double kLink0 = 13.1e9, kLink1 = 1.44e9, kMemory0 = 637.3e9, kDisk = 3.5e9;
constexpr int kJobRows = 12;

// the machine: a job takes the longer of its pass and its rows
double job_ms(double blob, int rows) { return std::max(blob / kPool, rows * kRowMs * blob / kBlob); }

bool near(double a, double b, double rel) { return std::fabs(a - b) <= rel * std::fabs(b); }

struct Wave {
    int by_rows[kJobRows + 1] = {};
    double ms = 0;
    void add(double blob, int rows, int jobs = 1) {
        by_rows[rows] += jobs;
        ms += jobs * job_ms(blob, rows);
    }
};

struct Counts {
    int main = 0, peer = 0, cpu = 0;
    int64_t main_rows = 0, cpu_rows = 0;
};

Counts count(const MultiBusEqualizer::Plan& plan, const std::vector<int64_t>& rows) {
    Counts c;
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto owner = plan.assignment[i].owner;
        if (owner == MultiBusEqualizer::Owner::MainFetch) {
            ++c.main;
            c.main_rows += rows[i];
        } else if (owner == MultiBusEqualizer::Owner::PeerFetch) {
            ++c.peer;
        } else {
            ++c.cpu;
            c.cpu_rows += rows[i];
        }
    }
    return c;
}

DecodeMisses misses() {
    DecodeMisses m;
    m.blob_bytes = kBlob;
    m.link0 = kLink0;
    m.memory0 = kMemory0;
    m.main_room = 48;
    m.row_bytes = 4.0 * 5120;
    m.job_rows = kJobRows;
    return m;
}

}  // namespace

int main() {
    std::mt19937 rng(20261217);
    std::uniform_real_distribution<double> jitter(0.97, 1.03);
    const double pass_true = kBlob / kPool, hinge_true = pass_true / kRowMs;

    // 1. Nothing measured: no price.
    {
        PoolPrice p;
        CHECK(!p.measured());
        CHECK(p.bytes_per_ms() == 0.0 && p.displaced() == 0.0);
        const int none[kJobRows + 1] = {};
        p.add(1.0, kBlob, none);                         // no job: not a wave
        Wave w;
        w.add(kBlob, 1, 3);
        p.add(0.0, kBlob, w.by_rows);                    // no time: not a wave
        CHECK(!p.measured());
    }

    // A worker wake-up or concurrent DMA must never set the pass price,
    // including the very first estimate. Recheck after calibration.
    {
        PoolPrice p;
        const int tiny[] = {0, 1}, short_wave[] = {0, 4}, full[] = {0, 6};
        const auto contaminated = [&] {
            p.add(0.95, 2.89e6, tiny);
            p.add(2, 2.89e6, short_wave, 0, 0, 12);
            p.add(3, 2.89e6, full, 0, 0, 12, true);
            p.add(4, 2.89e6, full, 1, 2, 12, true);
        };
        contaminated();
        CHECK(!p.measured());
        p.add(6 * pass_true, kBlob, full, 0, 0, 12);
        const double before = p.pass_byte_ms();
        CHECK(near(p.pass_ms(kBlob), pass_true, 1e-9));
        contaminated();
        CHECK(before == p.pass_byte_ms() && p.displaced() == 0.0);
        const int staged[] = {0, 3};
        p.add(4 * pass_true, kBlob, staged, pass_true, 1, 12);
        CHECK(p.staged.windows == 1 && p.pass_waves == 1 && p.pass_byte_ms() == before);
    }

    // 2. A machine whose first waves hold several rows and run beside transfers (a prompt before any decode): every
    //    row is priced as a pass, so the wave's own time is what the price predicts for it, and each further such
    //    wave moves that price. Nothing is called measured alone.
    {
        PoolPrice p;
        Wave w;
        w.add(kBlob, 3, 20);
        w.add(kBlob, 12, 10);
        p.add(w.ms * 1.15, kBlob, w.by_rows, 30.0, 25.0);
        CHECK(p.measured() && p.pass.units == 0.0 && p.rows_per_pass() == 1.0);
        const double predicted = 20 * p.expert_ms(kBlob, 3, kJobRows) + 10 * p.expert_ms(kBlob, 12, kJobRows);
        CHECK(near(predicted, w.ms * 1.15, 1e-9));
        CHECK(near(p.expert_ms(kBlob, 7, kJobRows), 7 * p.pass_ms(kBlob), 1e-12));   // the bound: a pass a row
        const double first = p.pass_ms(kBlob);
        p.add(w.ms * 2.0, kBlob, w.by_rows, 30.0, 25.0);
        CHECK(p.pass_ms(kBlob) > first);
        // a wave of several rows alone does not price the pass either: only one-row jobs alone do
        p.add(w.ms, kBlob, w.by_rows);
        CHECK(p.pass.units == 0.0);
        Wave one;
        one.add(kBlob, 1, 6);
        p.add(one.ms, kBlob, one.by_rows);
        CHECK(p.pass.units > 0.0 && near(p.pass_ms(kBlob), pass_true, 1e-9));
    }

    // 3. One-row waves alone give the pass; the waves with more rows then give the rows' price, first as an upper
    //    bound from the jobs a pass still covers, then from the jobs their rows bound; waves beside copies give what
    //    a staged expert costs. Blobs of another size move none of them.
    PoolPrice price;
    {
        for (int i = 0; i < 40; ++i) {
            Wave w;
            const double blob = i % 5 == 4 ? kBlob / 2 : kBlob;
            w.add(blob, 1, 1 + i % 7);
            price.add(w.ms * jitter(rng), blob, w.by_rows);
        }
        CHECK(near(price.bytes_per_ms(), kPool, 0.04));
        CHECK(near(price.pass_ms(kBlob), pass_true, 0.04) && near(price.pass_ms(kBlob / 2), pass_true / 2, 0.04));
        CHECK(price.rows_per_pass() == 1.0);   // no wave with more rows yet: a row at its bound of a pass
        // two-row jobs, which the pass still bounds on this machine: a row costs at most half a pass
        for (int i = 0; i < 6; ++i) {
            Wave w;
            w.add(kBlob, 2, 3 + i);
            price.add(w.ms * jitter(rng), kBlob, w.by_rows);
        }
        CHECK(price.rows_per_pass() >= 1.9 && price.rows_per_pass() <= hinge_true * 1.05);
        // windows of mixed jobs
        for (int i = 0; i < 60; ++i) {
            Wave w;
            for (int j = 0; j < 4 + i % 5; ++j) w.add(kBlob, 1 + (i * 7 + j * 5) % kJobRows);
            price.add(w.ms * jitter(rng), kBlob, w.by_rows);
        }
        CHECK(near(price.rows_per_pass(), hinge_true, 0.15));
        CHECK(near(price.pass_ms(kBlob), pass_true, 0.10));
        // what it predicts for experts of any rows, several jobs where a job cannot hold them
        for (int rows : {1, 2, 3, 4, 6, 9, 12, 13, 24, 30, 100}) {
            double truth = 0;
            for (int left = rows; left > 0; left -= kJobRows) truth += job_ms(kBlob, std::min(left, kJobRows));
            CHECK(near(price.expert_ms(kBlob, rows, kJobRows), truth, 0.15));
        }
        CHECK(price.displaced() == 0.0);   // no wave beside a copy yet
        const double pass_before = price.pass_ms(kBlob), rows_before = price.rows_per_pass();
        for (int i = 0; i < 60; ++i) {
            Wave w;
            w.add(kBlob, 1, 3 + i % 6);
            const double staged = 1 + i % 4, link_ms = staged * kBlob * 1e3 / kLink0;
            // the pool loses kLost of a pass per staged expert over the part of the copy it runs beside
            const double whole = w.ms + staged * kLost * pass_true;
            const double ms = whole >= link_ms ? whole : w.ms / (1.0 - staged * kLost * pass_true / link_ms);
            price.add(ms * jitter(rng), kBlob, w.by_rows, link_ms, staged);
        }
        CHECK(price.pass_ms(kBlob) == pass_before && price.rows_per_pass() == rows_before);   // such waves move neither
        // the planner takes the share at the lower end of what the waves bear out
        CHECK(price.displaced() > 0.0 && price.displaced() <= kLost * 1.05);
        CHECK(near(price.staged.mean(), kLost, 0.35));
    }

    MultiBusEqualizer solver;
    MultiBusEqualizer::Peer peer;
    std::vector<double> pool_ms;
    const double pass = price.pass_ms(kBlob), link_blob = kBlob * 1e3 / kLink0;
    const auto solve = [&](const DecodeMisses& m, const PoolPrice& p, const std::vector<int64_t>& rows) -> const MultiBusEqualizer::Plan& {
        return solver.solve(decode_window(m, p, rows, pool_ms, peer), rows);
    };

    // 4. One-row misses on one card: the count the main link takes is the two producers' equilibrium (the bus as
    //    long as the pool for what stays), within a blob, for every width, and no other count of whole experts
    //    finishes sooner (the card computes a copied expert in a fiftieth of its copy's time); a lone miss stays on
    //    the faster producer.
    {
        PoolPrice free_price = price;
        free_price.staged = {};
        for (int n = 1; n <= 48; ++n) {
            const std::vector<int64_t> rows((size_t) n, 1);
            const auto& plan = solve(misses(), free_price, rows);
            CHECK(plan.feasible());
            const Counts c = count(plan, rows);
            const double ideal = n * pass / (pass + link_blob);
            CHECK(std::fabs(c.main - ideal) <= 1.0 && c.peer == 0 && c.main + c.cpu == n);
            for (int k = 0; k <= n; ++k)
                CHECK(plan.makespan_ms <= std::max(k * link_blob, (n - k) * pass) + 1e-9);
        }
        const std::vector<int64_t> one{1};
        CHECK(count(solve(misses(), free_price, one), one).cpu == (pass < link_blob));
    }

    // 5. Rows: the experts with the most rows cross the link (one copy, many rows), the pool keeps the short ones,
    //    and it prices each by the longer of its pass and its rows: where a pass covers three rows, experts of one to
    //    three rows cost it the same, so more of them stay than a price that charged every row would keep.
    {
        const std::vector<int64_t> rows{1, 6, 1, 1, 5, 1, 2, 1};
        const auto& plan = solve(misses(), price, rows);
        CHECK(plan.feasible());
        const Counts c = count(plan, rows);
        CHECK(c.main >= 1 && c.cpu >= 1);
        CHECK(plan.assignment[1].owner == MultiBusEqualizer::Owner::MainFetch);
        int64_t least_main = INT64_MAX, most_cpu = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (plan.assignment[i].owner == MultiBusEqualizer::Owner::MainFetch) least_main = std::min(least_main, rows[i]);
            else most_cpu = std::max(most_cpu, rows[i]);
        }
        CHECK(least_main >= most_cpu);
        PoolPrice free_price = price;
        free_price.staged = {};
        const std::vector<int64_t> short_rows(12, 3), one_rows(12, 1);
        const Counts three = count(solve(misses(), free_price, short_rows), short_rows);
        const Counts ones = count(solve(misses(), free_price, one_rows), one_rows);
        CHECK(three.cpu == ones.cpu && three.cpu >= 6);   // (the cards' rows are not what bounds them here)
        const std::vector<int64_t> long_rows(12, 12);
        CHECK(count(solve(misses(), free_price, long_rows), long_rows).cpu < three.cpu);
    }

    // 6. The cards' scratch bounds what crosses: none without room, never more than the slots.
    {
        const std::vector<int64_t> rows(24, 2);
        DecodeMisses m = misses();
        m.main_room = 0;
        const auto& none = solve(m, price, rows);
        CHECK(none.feasible() && count(none, rows).cpu == 24);
        m.main_room = 3;
        const auto& three = solve(m, price, rows);
        CHECK(three.feasible() && count(three, rows).main == 3 && count(three, rows).cpu == 21);
    }

    // 7. A second card: over a link of a tenth the rate it fetches nothing for a window's misses, over one as fast as
    //    the main card's it takes its part, and never more than its scratch.
    {
        const std::vector<int64_t> rows(12, 1);
        DecodeMisses m = misses();
        m.link1 = kLink1;
        m.peer_room = 8;
        m.peer_rows = 3;
        const Counts slow = count(solve(m, price, rows), rows);
        CHECK(slow.peer == 0 && slow.main >= 1);
        m.link1 = kLink0;
        const Counts fast = count(solve(m, price, rows), rows);
        CHECK(fast.peer >= 1 && fast.main >= 1 && fast.peer + fast.main + fast.cpu == 12);
        m.peer_room = 1;
        CHECK(count(solve(m, price, rows), rows).peer <= 1);
        m.link1 = 0;   // no second card
        CHECK(count(solve(m, price, rows), rows).peer == 0);
    }

    // 8. File reads still out bound the layer from below and leave the split of the pinned misses feasible.
    {
        const std::vector<int64_t> rows(6, 1);
        DecodeMisses m = misses();
        m.reading_bytes = 2 * kBlob;
        m.disk = kDisk;
        const auto& plan = solve(m, price, rows);
        CHECK(plan.feasible());
        CHECK(plan.makespan_ms >= 2 * kBlob * 1e3 / kDisk - 1e-9);
        const Counts c = count(plan, rows);
        CHECK(c.main + c.cpu == 6);
    }

    // 9. An unmeasured pool is no producer: the caller keeps its learned count until a wave has run.
    {
        const std::vector<int64_t> rows(4, 1);
        const PoolPrice none;
        DecodeMisses m = misses();
        m.main_room = 2;   // the link alone cannot take them
        CHECK(!solve(m, none, rows).feasible());
    }

    // 10. The equalizer's own interface: a price per miss replaces the linear one for the pool, its default stays.
    {
        const std::vector<int64_t> rows{4, 1, 9, 2};
        const std::vector<double> each{0.5, 0.4, 2.0, 0.4};
        MultiBusEqualizer::Window w;
        w.whole = true;
        w.blob_bytes = kBlob;
        w.link0_bytes_ms = kLink0 / 1e3;
        w.cpu_blob_ms = 0.4;
        w.cpu_ms = each;
        const auto& plan = solver.solve(w, rows);
        CHECK(plan.feasible());
        // the nine-row expert crosses (0.95 ms), the pool keeps the rest at their own prices (1.3 ms)
        CHECK(plan.assignment[2].owner == MultiBusEqualizer::Owner::MainFetch && count(plan, rows).main == 1);
        CHECK(near(plan.cpu_ms, 1.3, 1e-9) && near(plan.makespan_ms, 1.3, 1e-9));
        const std::vector<double> wrong(3, 1.0);
        w.cpu_ms = wrong;   // not one price per miss
        CHECK(!solver.solve(w, rows).feasible());
        w.cpu_ms = {};
        w.cpu_extra_row_ms = 0.1;
        const auto& linear = solver.solve(w, rows);   // and no stale per-miss price is left behind
        CHECK(linear.feasible());
        double pool = 0;
        for (size_t i = 0; i < rows.size(); ++i)
            if (linear.assignment[i].owner == MultiBusEqualizer::Owner::CpuPool) pool += 0.4 + 0.1 * (rows[i] - 1);
        CHECK(near(linear.cpu_ms, pool, 1e-9));
    }

    if (g_fail) return 1;
    std::printf("miss_split_test: ok (pool %.2f GB/s, a pass covers %.2f rows, %.0f%% lost per staged expert)\n",
                price.bytes_per_ms() / 1e6, price.rows_per_pass(), 100.0 * price.displaced());
    return 0;
}
