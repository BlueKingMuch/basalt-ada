// tests/program/draft_cost_test.cpp - a round's draft rows by what a row costs (CPU): the cost fit against windows a
// known cost made, from a physical prior, and the rows that give the most expected tokens a ms, across a resident MoE, a
// slot state read every window, experts served off the card, a dense model past its matrix ridge, long contexts and
// prior-only rounds (before any window is timed).
#include "program/serve/draft_cost.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

using basalt::model::VerifyCostPrior;
using basalt::program::serve::DraftCost;
using basalt::program::serve::plan_rows;
using basalt::program::serve::RowPlan;
using basalt::program::serve::SlotOffer;
using basalt::program::serve::WindowShape;

constexpr double kGbs = 1e6;   // bytes per ms in a GB/s

// what a window really costs in a test: the same terms as the model, other numbers (and a dense model's matrix ridge)
struct Truth {
    double p0 = 0, slot = 0, row = 0, expert = 0, kv_seg = 0, kv_row = 0;   // ms, ms per slot, row, expert, kv byte
    int e = 0, k = 0;
    double ridge_row = 0;          // > 0: the window takes at least this a row (a dense model's matrix rate)
    double rest0 = 0, rest_slot = 0, rest_step = 0;
    double uniq(double r) const { return e > 0 ? e * (1.0 - std::pow(1.0 - (double) k / e, r)) : 0.0; }
    double window(const WindowShape& w) const {
        const double t = p0 + slot * w.slots + row * w.rows + expert * uniq(w.rows) + kv_seg * w.kv_seg + kv_row * w.kv_row;
        return ridge_row > 0.0 ? std::max(t, ridge_row * w.rows + slot * w.slots) : t;
    }
    double rest(double n, double d) const { return rest0 + rest_slot * n + rest_step * d; }
};

uint32_t lcg_state = 12345u;
uint32_t lcg() { return (lcg_state = lcg_state * 1664525u + 1013904223u) >> 8; }   // the low bits of the LCG cycle fast
double jitter() { return 1.0 + 0.02 * ((double) (lcg() % 2001) / 1000.0 - 1.0); }   // +-2 %, deterministic

std::vector<double> joint_of(double q, int n) {
    std::vector<double> j;
    double c = 1.0;
    for (int i = 0; i < n; ++i) j.push_back(c *= q);
    return j;
}

std::vector<SlotOffer> offers(int n, double q, int most, double kv_seg = 0.0, double kv_row = 0.0) {
    std::vector<SlotOffer> s((size_t) n);
    for (auto& o : s) {
        o.rows = 1;
        o.most = most;
        o.joint = joint_of(q, most - 1);
        o.kv_seg = kv_seg;
        o.kv_row = kv_row;
    }
    return s;
}

// windows the way traffic makes them: n slots, each drafting a varying number of rows (or `fixed` rows each)
void feed(DraftCost& dc, const Truth& t, const std::vector<int>& slots, int most, int windows, double kv_seg = 0.0,
          double kv_row = 0.0, int fixed = 0) {
    for (int w = 0; w < windows; ++w) {
        const int n = slots[(size_t) w % slots.size()];
        int rows = 0;
        for (int i = 0; i < n; ++i) rows += fixed > 0 ? fixed : 1 + (int) (lcg() % (uint32_t) most);
        const WindowShape s{(double) n, (double) rows, kv_seg * n, kv_row * rows};
        dc.observe_window(s, t.window(s) * jitter());
        dc.observe_rest(n, 0.0, t.rest(n, 0.0) * jitter());
    }
}

// rounds the way serving runs them: each round's drafts (chances that vary round to round and slot to slot) planned by
// the fit, then its windows timed by the truth and fed back
void closed_loop(DraftCost& dc, const Truth& t, int n, int rounds, int cap, int group, int most) {
    for (int k = 0; k < rounds; ++k) {
        std::vector<SlotOffer> s((size_t) n);
        for (auto& o : s) {
            o.most = most;
            o.joint = joint_of(0.5 + 0.35 * (double) (lcg() % 1000u) / 1000.0, most - 1);
        }
        const RowPlan p = plan_rows(dc, s, cap, group, 64, {}, dc.next_side());
        int rows = 0;
        for (const int r : p.rows) rows += r;
        const double g = p.groups;
        for (int w = 0; w < p.groups; ++w) {
            const WindowShape ws{n / g, rows / g, 0.0, 0.0};
            dc.observe_window(ws, t.window(ws) * jitter());
        }
        dc.observe_rest(n, 0.0, t.rest(n, 0.0) * jitter());
    }
}

double drafts_per_slot(const RowPlan& p) {
    double d = 0.0;
    for (const int r : p.rows) d += r - 1;
    return p.rows.empty() ? 0.0 : d / (double) p.rows.size();
}

// the truth's tokens a ms of a plan's rows (one window per group, rows split evenly)
double true_rate(const Truth& t, const std::vector<SlotOffer>& s, const std::vector<int>& rows, int groups, bool chain = false) {
    double tok = 0.0, r = 0.0, kvs = 0.0, kvr = 0.0;
    int depth = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        tok += 1.0;
        for (int j = 0; j < rows[i] - 1; ++j) tok += s[i].joint[(size_t) j];
        r += rows[i];
        kvs += s[i].kv_seg;
        kvr += s[i].kv_row * rows[i];
        depth = std::max(depth, rows[i] - 1);
    }
    const double g = groups;
    const double ms = g * t.window({(double) s.size() / g, r / g, kvs / g, kvr / g}) + t.rest((double) s.size(), chain ? depth : 0);
    return tok / ms;
}

// the best rate over every slot drafting the same depth, under the truth, within `cap` rows and `group` rows a window
double best_uniform(const Truth& t, const std::vector<SlotOffer>& s, int most, int cap, int group) {
    double best = 0.0;
    for (int d = 0; d < most; ++d) {
        const int rows = (int) s.size() * (d + 1);
        if (rows > cap) break;
        best = std::max(best, true_rate(t, s, std::vector<int>(s.size(), d + 1), (rows + group - 1) / group));
    }
    return best;
}

VerifyCostPrior resident_prior() {
    VerifyCostPrior p;
    p.dram_bytes_ms = 637 * kGbs;
    p.flops_ms = 218.8e9;
    p.fixed_bytes = 1.5e9;
    p.slot_bytes = 180.0 * 1048576.0;
    p.row_bytes = 2e6;
    p.row_flops = 6e9;
    p.n_expert = 256;
    p.k_expert = 8;
    p.expert_bytes = 18e9 / 256.0;
    p.draft_fixed_bytes = 0.5e9;
    p.draft_slot_bytes = 4e6;
    return p;
}

Truth resident_truth() {
    Truth t;
    t.p0 = 5.0;
    t.slot = 0.30;
    t.row = 0.02;
    t.expert = 0.05;
    t.e = 256;
    t.k = 8;
    t.rest0 = 0.6;
    t.rest_slot = 0.01;
    return t;
}

void resident_moe() {
    const Truth t = resident_truth();
    DraftCost dc;
    dc.set_prior(resident_prior());
    feed(dc, t, {1, 4, 8, 16, 24, 32, 48, 64}, 8, 400);
    const auto row_class = [](int r) { return r; };
    const auto solo = offers(1, 0.75, 8);
    const RowPlan p1 = plan_rows(dc, solo, 256, 256, 64, row_class);
    check(p1.rows[0] >= 4, "resident MoE, one slot: the solo window keeps its likely drafts");
    check(true_rate(t, solo, p1.rows, p1.groups) >= 0.97 * best_uniform(t, solo, 8, 256, 256), "resident MoE, one slot: as fast as the best depth");
    const auto many = offers(48, 0.69, 8);
    const RowPlan p48 = plan_rows(dc, many, 512, 256, 64, row_class);
    check(drafts_per_slot(p48) >= 4.0, "resident MoE, 48 slots: the experts are all read, so draft rows stay cheap and slots draft deep");
    check(true_rate(t, many, p48.rows, p48.groups) >= 0.97 * best_uniform(t, many, 8, 512, 256), "resident MoE, 48 slots: as fast as the best depth");
}

void slot_state() {
    // a recurrent state read and written once a window per slot: windows of equal rows from few and from many slots
    Truth t = resident_truth();
    t.slot = 0.30;
    t.row = 0.02;
    VerifyCostPrior prior = resident_prior();
    prior.slot_bytes = 0.10 * prior.dram_bytes_ms;   // a prior that is wrong both ways: 0.10 ms a slot
    prior.row_flops = 0.10 * prior.flops_ms;         // and about 0.10 ms a row
    prior.row_bytes = 0.0;
    DraftCost dc;
    dc.set_prior(prior);
    // traffic: rows rise with slots (about 2.5 a slot), with some windows of equal rows from 8 and from 48 slots
    for (int w = 0; w < 600; ++w) {
        const int n = w % 3 == 0 ? (w % 2 ? 8 : 48) : 4 + (int) (lcg() % 61u);
        const int rows = w % 3 == 0 ? 96 : (int) std::lround(n * (2.0 + 0.1 * (lcg() % 11u)));
        const WindowShape s{(double) n, (double) rows, 0.0, 0.0};
        dc.observe_window(s, t.window(s) * jitter());
    }
    const double ps = dc.window_fit().coef(1), pr = dc.window_fit().coef(2);
    check(std::fabs(ps - 0.30) < 0.03, "slot state: the fit finds the cost a slot");
    check(std::fabs(pr - 0.02) < 0.01, "slot state: the slots' cost stays out of the cost a row");
    const double gap = dc.window_ms({64, 64, 0, 0}) - dc.window_ms({8, 64, 0, 0});
    check(std::fabs(gap - 56 * 0.30) < 2.0, "slot state: 64 rows from 64 slots cost the 56 extra slots' state over 64 rows from 8");
    // a fit on rows alone (t(R) = a + b R + c U(R)) blames the rows for what the slots cost
    basalt::program::serve::PriorFit<3> rows_only;
    const double pri[3] = {1.0, 0.1, 0.05};
    rows_only.set_prior(pri);
    lcg_state = 777u;
    for (int w = 0; w < 600; ++w) {
        const int n = 4 + (int) (lcg() % 61u);
        const int rows = (int) std::lround(n * (2.0 + 0.1 * (lcg() % 11u)));
        const WindowShape s{(double) n, (double) rows, 0.0, 0.0};
        const double f[3] = {1.0, (double) rows, t.uniq(rows)};
        rows_only.observe(f, t.window(s) * jitter());
    }
    check(rows_only.coef(1) > 3.0 * pr, "slot state: the rows-only fit takes the slots' state for a draft row's cost");
}

void offloaded_moe() {
    // most experts served off the card: each distinct expert a row adds costs a bus read, and the CPU computes each row's
    // experts it holds
    Truth t = resident_truth();
    t.expert = 0.60;
    t.row = 0.25;
    t.slot = 0.05;
    t.p0 = 10.0;
    VerifyCostPrior prior = resident_prior();
    prior.expert_card_share = 0.3;
    prior.expert_off_ms = 0.8;
    prior.row_flops = 0.2 * prior.flops_ms;
    prior.slot_bytes = 0.05 * prior.dram_bytes_ms;
    DraftCost dc;
    dc.set_prior(prior);
    feed(dc, t, {1, 2, 4, 8, 16}, 8, 400);
    const auto row_class = [](int r) { return r; };
    const auto many = offers(16, 0.69, 8), solo = offers(1, 0.69, 8);
    const RowPlan p16 = plan_rows(dc, many, 256, 256, 64, row_class), p1 = plan_rows(dc, solo, 256, 256, 64, row_class);
    DraftCost res;
    res.set_prior(resident_prior());
    feed(res, resident_truth(), {1, 2, 4, 8, 16}, 8, 400);
    const RowPlan r16 = plan_rows(res, many, 256, 256, 64, row_class), r1 = plan_rows(res, solo, 256, 256, 64, row_class);
    check(drafts_per_slot(p16) < drafts_per_slot(r16), "offloaded MoE, 16 slots: fewer drafts a slot than the same slots on resident experts");
    // a lone slot's draft row brings about k new experts, each a bus read: the solo window is held shortest
    check(drafts_per_slot(p1) < drafts_per_slot(r1) && drafts_per_slot(p1) <= drafts_per_slot(p16),
          "offloaded MoE, one slot: its draft rows each add new experts off the card, so it drafts least");
    check(true_rate(t, many, p16.rows, p16.groups) >= 0.97 * best_uniform(t, many, 8, 256, 256), "offloaded MoE, 16 slots: as fast as the best depth");
    check(true_rate(t, solo, p1.rows, p1.groups) >= 0.97 * best_uniform(t, solo, 8, 256, 256), "offloaded MoE, one slot: as fast as the best depth");
}

void dense_ridge() {
    // a dense model: memory bound below its matrix ridge (a row costs little), compute bound past it
    Truth t;
    t.p0 = 8.0;
    t.row = 0.002;
    t.slot = 0.01;
    t.ridge_row = 0.12;
    t.rest0 = 0.3;
    VerifyCostPrior prior;
    prior.dram_bytes_ms = 637 * kGbs;
    prior.flops_ms = 218.8e9;
    prior.fixed_bytes = 8.0 * prior.dram_bytes_ms;
    prior.row_flops = 0.002 * prior.flops_ms;
    prior.slot_bytes = 0.01 * prior.dram_bytes_ms;
    DraftCost dc;
    dc.set_prior(prior);
    const auto row_class = [](int r) { return r; };
    closed_loop(dc, t, 4, 300, 256, 256, 8);   // a few slots: their windows stay below the ridge
    const auto few = offers(4, 0.69, 8);
    const RowPlan p4 = plan_rows(dc, few, 256, 256, 64, row_class);
    check(drafts_per_slot(p4) >= 5.0, "dense, 4 slots below the ridge: a row costs little, slots draft deep");
    closed_loop(dc, t, 64, 600, 512, 256, 8);   // many slots: past the ridge every row pays its matrix work
    const auto many = offers(64, 0.69, 8);
    const RowPlan p64 = plan_rows(dc, many, 512, 256, 64, row_class);
    check(drafts_per_slot(p64) < drafts_per_slot(p4), "dense, 64 slots past the ridge: fewer drafts a slot");
    check(true_rate(t, many, p64.rows, p64.groups) >= 0.97 * best_uniform(t, many, 8, 512, 256), "dense, 64 slots: as fast as the best depth");
}

void long_context() {
    // a slot's window reads its context's keys per row (a sparse selection and an indexer), or once for its segment
    VerifyCostPrior prior = resident_prior();
    prior.kv_row_bytes = 10 * 2 * 256 * 1.625;   // selected cells' K and V over ten attention layers
    prior.kv_row_cells = 2051;
    prior.kv_scan_bytes = 10 * 128.0;           // the indexer's pooled keys
    Truth t = resident_truth();
    t.kv_row = 1.0 / prior.dram_bytes_ms;
    DraftCost dc;
    dc.set_prior(prior);
    const double r4 = prior.kv_row(4096), r128 = prior.kv_row(131072);
    feed(dc, t, {16}, 8, 200, 0.0, r4);
    feed(dc, t, {16}, 8, 200, 0.0, r128);
    const auto row_class = [](int r) { return r; };
    const auto s4 = offers(16, 0.69, 8, 0.0, r4), s128 = offers(16, 0.69, 8, 0.0, r128);
    const RowPlan a = plan_rows(dc, s4, 256, 256, 64, row_class), b = plan_rows(dc, s128, 256, 256, 64, row_class);
    check(drafts_per_slot(b) < drafts_per_slot(a), "long context, reads per row: fewer drafts a slot at 128K than at 4K");
    check(true_rate(t, s128, b.rows, b.groups) >= 0.97 * best_uniform(t, s128, 8, 256, 256), "long context, reads per row: as fast as the best depth");
    // the same context read once for a slot's segment: a draft row adds no reads, so long slots draft as deep
    VerifyCostPrior seg = resident_prior();
    seg.kv_seg_bytes = 10 * 2 * 256 * 1.625;
    Truth ts = resident_truth();
    ts.kv_seg = 1.0 / seg.dram_bytes_ms;
    DraftCost ds;
    ds.set_prior(seg);
    const double g4 = seg.kv_segment(4096), g128 = seg.kv_segment(131072);
    feed(ds, ts, {16}, 8, 200, g4, 0.0);
    feed(ds, ts, {16}, 8, 200, g128, 0.0);
    const RowPlan c = plan_rows(ds, offers(16, 0.69, 8, g4, 0.0), 256, 256, 64, row_class);
    const RowPlan d = plan_rows(ds, offers(16, 0.69, 8, g128, 0.0), 256, 256, 64, row_class);
    check(drafts_per_slot(d) >= drafts_per_slot(c), "long context, reads per segment: slots at 128K draft at least as deep as at 4K");
}

void floor_and_ceiling() {
    // a lone slot whose first windows had no drafts (one row each): the rounds still learn what a draft row costs and draft
    Truth t = resident_truth();
    DraftCost dc;
    dc.set_prior(resident_prior());
    for (int w = 0; w < 8; ++w) dc.observe_window({1, 1, 0, 0}, t.window({1, 1, 0, 0}) * jitter());
    closed_loop(dc, t, 1, 200, 256, 256, 8);
    const auto solo = offers(1, 0.75, 8);
    const RowPlan p = plan_rows(dc, solo, 256, 256, 64, {});
    check(p.rows[0] >= 4 && true_rate(t, solo, p.rows, 1) >= 0.97 * best_uniform(t, solo, 8, 256, 256),
          "floor: a lone slot timed only without drafts learns its drafts pay");
    // 48 slots whose prior takes a row for free while each costs 0.2 ms: the rounds leave the row cap and find the cost
    Truth dear = resident_truth();
    dear.row = 0.20;
    DraftCost dd;
    dd.set_prior(resident_prior());
    closed_loop(dd, dear, 48, 400, 256, 256, 8);
    const auto many = offers(48, 0.69, 8);
    const RowPlan q = plan_rows(dd, many, 256, 256, 64, {});
    check(std::fabs(dd.window_fit().coef(2) - 0.20) < 0.04 && true_rate(dear, many, q.rows, 1) >= 0.97 * best_uniform(dear, many, 8, 256, 256),
          "ceiling: rounds held at the row cap by a cheap prior learn a row's real cost");
}

void prior_only() {
    // no window timed yet: the prior alone prices the rows, the same every time
    DraftCost a, b;
    a.set_prior(resident_prior());
    b.set_prior(resident_prior());
    const auto row_class = [](int r) { return r <= 64 ? r : r / 16 * 16; };
    std::vector<SlotOffer> s = offers(24, 0.7, 8);
    for (size_t i = 0; i < s.size(); ++i) s[i].joint = joint_of(0.5 + 0.02 * (double) i, 7);
    const RowPlan p = plan_rows(a, s, 512, 256, 64, row_class);
    bool same = true;
    for (int k = 0; k < 8; ++k) same = same && plan_rows(a, s, 512, 256, 64, row_class).rows == p.rows && plan_rows(b, s, 512, 256, 64, row_class).rows == p.rows;
    check(same, "prior only: every plan of the same drafts is the same");
    check(a.window_fit().windows() == 0 && std::fabs(a.window_fit().coef(1) - resident_prior().slot_ms()) < 1e-12,
          "prior only: the coefficients are the prior's");
    int total = 0;
    for (const int r : p.rows) total += r;
    check(drafts_per_slot(p) > 0.0 && row_class(total) == total, "prior only: the slots draft, and the round's rows are a row count the model runs");
}

void groups_and_classes() {
    const auto row_class = [](int r) { return r <= 64 ? r : r / 16 * 16; };
    // 64 slots of likely drafts: two windows read the weights twice; worth it only when the weights are cheap
    VerifyCostPrior heavy = resident_prior();
    heavy.fixed_bytes = 30.0 * heavy.dram_bytes_ms;
    heavy.n_expert = heavy.k_expert = 0;
    heavy.row_flops = 0.01 * heavy.flops_ms;
    heavy.row_bytes = 0.0;
    heavy.slot_bytes = 0.05 * heavy.dram_bytes_ms;
    DraftCost h;
    h.set_prior(heavy);
    const auto s = offers(64, 0.95, 8);
    const RowPlan ph = plan_rows(h, s, 512, 256, 64, row_class);
    check(ph.groups == 1, "groups: dear weights, 64 slots: one window of the group's rows");
    VerifyCostPrior light = heavy;
    light.fixed_bytes = 0.2 * light.dram_bytes_ms;
    DraftCost l;
    l.set_prior(light);
    const RowPlan pl = plan_rows(l, s, 512, 256, 64, row_class);
    check(pl.groups == 2 && drafts_per_slot(pl) > drafts_per_slot(ph), "groups: cheap weights, 64 likely slots: two windows and deeper drafts");
    int total = 0;
    for (const int r : ph.rows) total += r;
    check(total <= 256 && row_class(total) == total, "groups: one window's rows are a row count the model runs");
    // a slot's own bound and its drafts bound its window
    std::vector<SlotOffer> b = offers(3, 0.9, 8);
    b[1].most = 2;
    b[2].joint.resize(1);
    const RowPlan pb = plan_rows(l, b, 512, 256, 64, row_class);
    check(pb.rows[1] <= 2 && pb.rows[2] <= 2, "bounds: a window takes at most its most rows and its drafts");
    // a prompt read's forced rows stay whole
    std::vector<SlotOffer> rd = offers(2, 0.9, 8);
    rd[0].rows = rd[0].most = 8;
    rd[0].joint.clear();
    const RowPlan pr = plan_rows(l, rd, 512, 256, 64, row_class);
    check(pr.rows[0] == 8, "bounds: a slot reading its prompt keeps its forced rows");
}

void chain_drafter() {
    // a chain drafter takes a step per draft: a deeper window costs drafting time a block drafter does not pay
    VerifyCostPrior block = resident_prior(), chain = resident_prior();
    chain.draft_chain = true;
    chain.draft_step_bytes = 1.5 * chain.dram_bytes_ms;   // 1.5 ms a step
    DraftCost b, c;
    b.set_prior(block);
    c.set_prior(chain);
    const auto row_class = [](int r) { return r; };
    const auto s = offers(8, 0.75, 8);
    const RowPlan pb = plan_rows(b, s, 256, 256, 64, row_class), pc = plan_rows(c, s, 256, 256, 64, row_class);
    int db = 0, dcm = 0;
    for (const int r : pb.rows) db = std::max(db, r - 1);
    for (const int r : pc.rows) dcm = std::max(dcm, r - 1);
    check(dcm < db, "chain drafter: its steps cost, so its windows stop shallower than a block drafter's");
    // a chain's window depth is the deepest slot's: slots draft to a common depth rather than one slot deep
    bool even = true;
    for (const int r : pc.rows) even = even && std::abs(r - pc.rows[0]) <= 1;
    check(even, "chain drafter: equal slots draft to the same depth");
}

void brute_force() {
    // two and three slots of uneven chances, priced by the prior: the greedy plan is as good as every allocation
    DraftCost dc;
    dc.set_prior(resident_prior());
    bool ok = true;
    for (int trial = 0; trial < 40; ++trial) {
        const int n = 2 + trial % 2;
        std::vector<SlotOffer> s((size_t) n);
        for (auto& o : s) {
            o.most = 5;
            double c = 1.0;
            for (int j = 0; j < 4; ++j) o.joint.push_back(c *= 0.3 + 0.7 * (double) (lcg() % 1000u) / 1000.0);
        }
        const RowPlan p = plan_rows(dc, s, 64, 64, 64, {});
        const auto rate = [&](const std::vector<int>& rows) {
            double tok = 0.0, r = 0.0;
            for (int i = 0; i < n; ++i) {
                tok += 1.0;
                for (int j = 0; j < rows[(size_t) i] - 1; ++j) tok += s[(size_t) i].joint[(size_t) j];
                r += rows[(size_t) i];
            }
            return tok / (dc.window_ms({(double) n, r, 0.0, 0.0}) + dc.rest_ms(n, 0.0));
        };
        double best = 0.0;
        std::vector<int> rows((size_t) n, 1);
        const std::function<void(int)> walk = [&](int i) {
            if (i == n) {
                best = std::max(best, rate(rows));
                return;
            }
            for (int r = 1; r <= 5; ++r) {
                rows[(size_t) i] = r;
                walk(i + 1);
            }
        };
        walk(0);
        ok = ok && rate(p.rows) >= 0.999 * best;
    }
    check(ok, "the plan is within 0.1 % of the best of every allocation (2 and 3 slots, 4 drafts each)");
}

void deepseek41_ssd_long_context() {
    // 384-expert top-8 MLA + 2-level DSA MoE with 4-tier SSD spill and a 1.5 ms 5-token block drafter at 129K context:
    // sporadic SSD O_DIRECT miss spikes on T=2..5 windows must never lock a solo slot into T=1 (0 drafts), and flat
    // MLA/DSA verify latency at 129K keeps >= 3 drafts/window active.
    VerifyCostPrior prior;
    prior.dram_bytes_ms = 637.3 * kGbs;
    prior.fixed_bytes = 7.77e9;
    prior.slot_bytes = 38.0 * 4.0 * 2.0 * 512.0 * sizeof(float);
    prior.row_bytes = 4.0 * 41.0 * 20480.0 * sizeof(float) + 2.0 * 129280.0 * sizeof(float);
    prior.n_expert = 384;
    prior.k_expert = 8;
    prior.expert_bytes = 40.0 * 12.45 * 1048576.0;
    prior.expert_card_share = 0.75;
    prior.expert_off_ms = prior.expert_bytes / (36.0 * kGbs);
    prior.kv_seg_win_cells = 128;
    prior.kv_seg_win_bytes = 41.0 * 528.0;
    prior.kv_row_cells = 512;
    prior.kv_row_bytes = 38.0 * 288.0;
    prior.kv_scan_bytes = 4.0 * 40.0;
    prior.draft_chain = false;
    prior.draft_fixed_bytes = 2.41e9;
    prior.draft_slot_bytes = 3.0 * 128.0 * 512.0 * 2.0;

    DraftCost dc;
    dc.set_prior(prior);
    constexpr int64_t kCtx = 129261;
    const double kv_seg = prior.kv_segment(kCtx), kv_row = prior.kv_row(kCtx);
    for (int w = 0; w < 120; ++w) {
        const int r = 1 + (w % 6);
        const double spike = (r >= 2 && w % 7 == 0) ? 65.0 : 0.0;   // sporadic NVMe O_DIRECT file-miss spike
        const double win_ms = (78.0 + 13.0 * (r - 1) + spike) * jitter();
        dc.observe_window({1.0, (double) r, kv_seg, kv_row * r}, win_ms);
        dc.observe_rest(1.0, 0.0, 1.55 * jitter());
    }
    std::vector<SlotOffer> solo(1);
    solo[0].rows = 1;
    solo[0].most = 6;
    solo[0].kv_seg = kv_seg;
    solo[0].kv_row = kv_row;
    double all = 1.0;
    const double step_acc[5] = {0.82, 0.76, 0.70, 0.63, 0.56};
    for (double p : step_acc) solo[0].joint.push_back(all *= p);
    const RowPlan p0 = plan_rows(dc, solo, 64, 64, 64, [](int r) { return r; }, 0);
    const RowPlan p_hi = plan_rows(dc, solo, 64, 64, 64, [](int r) { return r; }, 1);
    check(p0.rows[0] >= 4 && p_hi.rows[0] >= 3,
          "deepseek41 129K SSD-spilled block drafter: keeps >= 3 drafts/window despite sporadic SSD miss spikes");
}

}  // namespace

int run_draft_cost_test() {
    resident_moe();
    slot_state();
    offloaded_moe();
    dense_ridge();
    long_context();
    floor_and_ceiling();
    prior_only();
    groups_and_classes();
    chain_drafter();
    brute_force();
    deepseek41_ssd_long_context();
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
