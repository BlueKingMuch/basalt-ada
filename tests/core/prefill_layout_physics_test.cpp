#include "basalt/core/plan/prefill_layout.hpp"
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace basalt::core::plan;

namespace {
#define CHECK(condition) do { if (!(condition)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); std::abort(); } } while (false)

constexpr uint64_t gib(double n) { return (uint64_t) (n * (1ull << 30)); }
constexpr int64_t start = 323646, delta = 540686, cap = 16384;
constexpr uint64_t slot = 1769472;

struct Size {
    uint64_t bytes;
    int stages;
    Size single() const { return {bytes - gib(0.75), 1}; }
};

Size size_for(int64_t rows) { return {gib(1.71 + 1.6 * rows / cap), 2}; }
PrefillLoan tail(uint64_t bytes) {
    const auto count = (int64_t) ((bytes + slot - 1) / slot);
    return {count, count * slot, count * 0.001};
}

PrefillCost rates() {
    // Calibrate the synthetic sweep at the serial replay's wall time,
    // with an independent 75 us per row. The fit includes dispatch.
    PrefillCost cost{0, 0.075};
    cost.kv_page_bytes = 10 * 928;
    cost.cover = 39.0 / 40;
    cost.h2d_gbps = 24.7;
    double residual = 100123 - cost.token_ms * delta;
    for (int64_t at = 0; at < delta; at += 4096) residual -= cost.transfer_ms(cost.history_bytes(start + at));
    cost.sweep_ms = residual / ((delta + 4095) / 4096);
    return cost;
}

PrefillBudget room() {
    PrefillBudget b;
    b.floor = 668ull << 20;
    b.reusable = gib(1.89);
    b.free = b.floor + gib(1.91) - b.reusable;
    b.slots = 10240;
    b.min_keep = b.slots - 3055;
    b.picked = 8.0 / 256;
    return b;
}

PrefillLayout choose(PrefillBudget b, PrefillCost c = rates(), int64_t pos = start, int64_t tokens = delta) {
    return choose_prefill_layout(c, b, pos, tokens, cap, 0, false, size_for, tail);
}

void deep() {
    auto b = room();
    const auto loan = choose(b);
    CHECK(loan.stages == 2 && loan.chunk == 16128 && loan.loan.slots > 0 && !loan.reclaim);
    CHECK(loan.loan.payload >= loan.bytes && loan.loan.slots <= 3055);
    double serial = 0;
    for (int64_t at = 0; at < delta; at += 4096)
        serial += rates().ms(std::min<int64_t>(4096, delta - at), start + at, 1);
    std::printf("serial %.2f ms, loan %.2f ms, refill %.2f ms\n", serial, loan.total_ms(), loan.refill_ms);
    CHECK(serial - loan.total_ms() > 40000);
    // If the driver reports the same free bytes *in addition* to the
    // held buffer, the larger private allocation fits without reclaim.
    b.free += b.reusable;
    const auto own = choose(b);
    CHECK(own.stages == 2 && own.chunk == 16128 && !own.loan.slots && !own.reclaim);
}

void partial() {
    auto b = room();
    b.spare_clock = gib(1);
    CHECK(std::abs((double) b.shortfall(size_for(cap).bytes) - gib(1.4)) <= 1);
    const auto p = choose(b);
    CHECK(p.stages == 2 && p.chunk >= 11264 && p.chunk <= 12288 && !p.loan.slots);
    CHECK(p.reclaim > 0 && p.reclaim == b.shortfall(p.bytes) && p.reclaim <= b.spare_clock);
    CHECK(p.rewarm_ms == rates().transfer_ms(p.reclaim));
    b.free += p.reclaim;
    b.spare_clock -= p.reclaim;
    const auto stable = choose(b);
    CHECK(stable.chunk == p.chunk && stable.stages == 2 && !stable.reclaim);
}

void cold() {
    auto b = room();
    const auto p = choose(b, rates(), 0, 4096);
    CHECK(p.chunk == 4096 && p.stages == 1 && !p.kv_ms && !p.loan.slots);
    b.refill_ms_per_byte = 1;
    CHECK(!choose(b, rates(), 4096, 512).loan.slots);
    CHECK(!choose(b).loan.slots);
    b.min_keep = b.slots;
    const auto none = choose_prefill_layout(rates(), b, start, delta, cap, 0, true, size_for, tail);
    CHECK(!none.chunk);
    auto c = rates();
    c.kv_page_bytes = 0;
    b.free += gib(2);
    CHECK(choose(b, c).stages == 1);
}

void orthogonal() {
    auto prior = rates();
    auto truth = prior;
    truth.token_ms = 0.09;
    truth.context_ms = 2e-8;
    PrefillTiming fit;
    for (int i = 0; i < 128; ++i) {
        const int64_t pos = i % 2 ? 880000 : 4096;
        const double exposed = i % 2 ? 335 : 0;
        fit.observe(4096, truth.core_ms(4096, pos) + exposed, prior, pos, exposed);
    }
    const auto learned = fit.estimate(prior);
    CHECK(std::abs(learned.token_ms / truth.token_ms - 1) < 0.02);
    CHECK(std::abs(learned.ms(4096, 4096) / truth.ms(4096, 4096) - 1) < 0.02);
    for (int s : {1, 2})
        CHECK(std::abs(learned.ms(4096, 880000, s) / truth.ms(4096, 880000, s) - 1) < 0.03);
    CHECK(learned.ms(4096, 880000, 1) > learned.ms(4096, 880000, 2) + 300);
    prior.picked = 0.03125;
    truth.picked = prior.picked;
    PrefillTiming offload;
    for (int i = 0; i < 128; ++i)
        for (auto pos : {4096, 880000})
            for (auto n : {8, 64, 4096})
                offload.observe(n, truth.ms(n, pos, 1), prior, pos, truth.transfer_ms(truth.history_bytes(pos)));
    CHECK(std::abs(offload.estimate(prior).sweep_ms / truth.sweep_ms - 1) < 0.02);
}

void cold_start() {
    // At short separations a small scheduling error makes an unanchored
    // slope unusable at full depth. Exercise both resident and routed fits.
    for (double picked : {0.0, 8.0 / 256}) {
        PrefillCost prior{24.617, 0.09};
        prior.picked = picked;
        prior.floor_ms = 2.107;
        prior.context_cells = 1048576;
        prior.context_ms = 5.5e-8;
        auto truth = prior;
        truth.context_ms = 6.46e-8;
        constexpr int64_t n = 4096;
        PrefillTiming fit;
        for (auto pos : {0, 2048}) {
            const double noise = pos ? 25 : -25;
            fit.observe(n, truth.core_ms(n, pos) + noise, prior, pos);
        }
        const auto cold = fit.estimate(prior);
        const auto error = [&](const PrefillCost& cost, int64_t pos) {
            return std::abs(cost.core_ms(n, pos) / truth.core_ms(n, pos) - 1);
        };
        for (auto pos : {324000, 864000}) CHECK(error(cold, pos) < 0.10);
        CHECK(std::abs(cold.context_ms / prior.context_ms - 1) < 0.05);
        for (auto pos : {324000, 504000, 684000, 864000}) {
            const double wait = 335.0 * pos / 864000;
            fit.observe(n, truth.core_ms(n, pos) + wait, prior, pos, wait);
        }
        const auto deep = fit.estimate(prior);
        for (auto pos : {324000, 864000}) CHECK(error(deep, pos) < 0.01);
        CHECK(std::abs(deep.context_ms / truth.context_ms - 1) < 0.02);
        std::printf("context prior %.4g, short %.4g, deep %.4g, 864K error %.4g -> %.4g\n",
                    prior.context_ms, cold.context_ms, deep.context_ms, error(cold, 864000), error(deep, 864000));

        PrefillTiming one_depth;
        one_depth.observe(n, prior.core_ms(n, 864000), prior, 864000);
        const auto single = one_depth.estimate(prior);
        CHECK(single.context_ms == prior.context_ms);
        CHECK(std::abs(single.token_ms - prior.token_ms) < 1e-10);
    }
}

void jitter() {
    auto b = room();
    b.reproducible = true;
    b.rounds = 5;
    const auto a = choose(b);
    b.refill_ms_per_byte = 1;
    b.layout_ms = 50000;
    const auto noisy = choose_prefill_layout(rates(), b, start, delta, cap, 0, false, size_for,
        [](uint64_t n) { auto loan = tail(n); loan.miss_ms = 1e6; return loan; });
    CHECK(a.chunk == noisy.chunk && a.stages == noisy.stages && a.loan.slots == noisy.loan.slots);
    CHECK(a.total_ms() == noisy.total_ms() && a.tail_ms > 0);
}

void accounting() {
    auto b = room();
    b.free = b.reusable = 0;
    auto c = rates();
    c.page_cells = 16;
    c.kv_page_bytes *= c.page_cells;
    const auto p = choose_prefill_layout(c, b, start, 515, 512, 16, true, size_for, tail);
    CHECK(p.chunk == 512 && p.head == 16 && p.stages == 2);
    const double routed = 2 - std::pow(1 - b.picked, 16) - std::pow(1 - b.picked, 499);
    CHECK(std::abs(p.stream_bytes / p.loan.payload - routed) < 1e-12);
    CHECK(p.loan_cost_bytes() == p.loan.payload + (uint64_t) std::ceil(p.stream_bytes));
    CHECK(c.history_bytes(17) == 2 * c.kv_page_bytes);
    b.spare_clock = gib(2);
    b.free = b.floor;
    b.idle_clock = b.spare_clock;
    const auto cheap = choose(b, c, 0, 512);
    CHECK(cheap.reclaim > 0 && !cheap.rewarm_ms && !cheap.loan.slots);
}

void fuzz() {
    std::mt19937 rng(503);
    for (int i = 0; i < 1000; ++i) {
        auto b = room();
        auto c = rates();
        const int64_t pos = rng() % 1000000, tokens = 1 + rng() % 65536;
        b.free = b.floor + rng() % gib(2);
        b.reusable = rng() % gib(1);
        b.spare_clock = rng() % gib(2);
        b.idle_clock = b.spare_clock / 2;
        b.min_keep = b.slots - rng() % 3056;
        c.h2d_gbps = 0.1 + (rng() % 1000) / 10.0;
        const auto p = choose(b, c, pos, tokens);
        CHECK(std::isfinite(p.total_ms()) && p.total_ms() >= 0);
        if (!p.chunk) continue;
        if (!p.loan.slots) {
            CHECK(p.bytes + b.floor <= b.free + b.reusable + p.reclaim);
            CHECK(p.reclaim <= b.spare_clock);
        } else CHECK(!p.reclaim && b.slots - p.loan.slots >= b.min_keep);
        b.free += rng() % gib(1);
        b.spare_clock += rng() % gib(1);
        auto better = choose(b, c, pos, tokens);
        CHECK(better.chunk && better.total_ms() <= p.total_ms());
        c.h2d_gbps *= 2;
        CHECK(choose(b, c, pos, tokens).total_ms() <= better.total_ms());
    }
}
}  // namespace

int main() {
    deep();
    partial();
    cold();
    orthogonal();
    cold_start();
    jitter();
    accounting();
    fuzz();
}
