// src/program/serve/draft_cost.hpp - how many draft rows a round verifies: what a window of N slots and R rows costs,
// fitted against the windows the rounds ran from a physical prior, and the rows that give the most expected tokens a ms
// (header-only, no GPU).
//
// A verify window costs t = p0 + p_slot N + p_row R + p_moe U(R) + p_kvs C_seg + p_kvr C_row: the weights every row
// shares, each slot's own state, each row's own work, the U(R) = E (1 - (1 - k / E)^R) distinct experts R rows of
// different sequences route to (E experts, k a row; 0 for a dense model), and the cached keys and values the slots read
// once for their segment (C_seg bytes) or once per row (C_row bytes). The round's time outside its windows (the commit,
// the drafter's pass, the host's work) is r0 + r_slot N + r_step D, D the drafts of the deepest window: a block drafter
// makes every slot's block in one pass whatever the window keeps, a chain drafter takes a step per draft.
//
// Within a round the slots are set, so p0, p_slot N, the segment reads and the time outside the windows are the round's
// fixed cost: a draft row pays only its own row, the distinct experts it adds and its own reads. The rows are taken
// greedily by chance a ms they add, and the round keeps the prefix with the most expected tokens a ms; a round of more
// rows than one window holds also weighs running them as two or more windows, each reading the weights and its experts.
//
// Both fits are non-negative least squares on relative errors, older windows fading, drawn toward the prior scaled to the
// windows' measured level, each term of which is known to within a window's whole time: a cost axis the windows do not
// vary (the slots and rows rising together, a context that stays short) keeps the prior's proportions instead of taking
// whatever the other axes leave. Rounds price a prefix's rows beyond their own one standard error above the fit and
// below it in turn (never below the round without drafts): where the windows have not shown what a row costs, the rounds
// run narrower and wider windows around the fit's choice, which shows it; once known, both price alike. Before any
// window, and under --reproducible, the prior alone prices the rows.
// The least-squares fit follows NInfer (Apache-2.0), src/models/common/speculative/cost_model.cpp.
#pragma once

#include "basalt/model/verify_cost.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace basalt::program::serve {

/// One window as the cost model sees it: its slots, rows and cached-cell bytes (once a segment, once a row).
struct WindowShape {
    double slots = 0, rows = 0;
    double kv_seg = 0, kv_row = 0;
};

/// A decayed non-negative least-squares fit of a time against K features, drawn toward a prior, with the standard error
/// of what it predicts.
template <int K>
class PriorFit {
public:
    static constexpr double kKeep = 0.99;   ///< an old window's weight fades by this a window: the fit follows the
                                            ///< windows near where the rounds run now

    void set_prior(const double (&p)[K]) {
        for (int j = 0; j < K; ++j) prior_[j] = coef_[j] = std::max(0.0, p[j]);
        solve();
    }
    void observe(const double (&f)[K], double ms) {
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        double g[K];
        for (int j = 0; j < K; ++j) g[j] = f[j] / ms;   // relative error: every window weighs the same whatever its cost
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < K; ++j) m_[i][j] = kKeep * m_[i][j] + g[i] * g[j];
            v_[i] = kKeep * v_[i] + g[i];
        }
        w_ = kKeep * w_ + 1.0;
        ++n_;
        solve();
    }
    double predict(const double (&f)[K]) const {
        double t = 0.0;
        for (int j = 0; j < K; ++j) t += coef_[j] * f[j];
        return t;
    }
    /// The standard error of predict(d), d a difference of two windows' features (0 before any window).
    double sd(const double (&d)[K]) const {
        double q = 0.0;
        for (int i = 0; i < K; ++i) {
            if (!on_[i]) continue;
            for (int j = 0; j < K; ++j)
                if (on_[j]) q += d[i] / s_[i] * inv_[i][j] * d[j] / s_[j];
        }
        return q > 0.0 ? std::sqrt(sig2_ * q) : 0.0;
    }
    double coef(int j) const { return coef_[j]; }
    double prior(int j) const { return prior_[j]; }
    double level() const { return level_; }
    double noise() const { return std::sqrt(sig2_); }
    int64_t windows() const { return n_; }

private:
    void solve() {
        // the prior's level: the one factor that fits the windows best with the prior's proportions
        double fit = 0.0, q = 0.0;
        for (int i = 0; i < K; ++i) {
            fit += v_[i] * prior_[i];
            for (int j = 0; j < K; ++j) q += prior_[i] * m_[i][j] * prior_[j];
        }
        level_ = n_ > 0 && q > 0.0 && fit > 0.0 ? fit / q : 1.0;
        // columns scaled to unit RMS, so a coefficient is the share of a window's time its term explains, the prior's
        // known to within the whole time (a standard deviation of 1): against windows of relative variance sig2, the
        // prior weighs sig2 (a = the windows' normal matrix plus that, c the right side). A column the windows never
        // filled keeps the scaled prior.
        const double prior_w = std::max(sig2_, kNoiseFloor);
        double tau[K], a[K][K], c[K], x[K] = {};
        for (int j = 0; j < K; ++j) {
            tau[j] = level_ * prior_[j];
            s_[j] = w_ > 0.0 && m_[j][j] > 0.0 ? std::sqrt(m_[j][j] / w_) : 0.0;
        }
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < K; ++j)
                a[i][j] = s_[i] > 0.0 && s_[j] > 0.0 ? m_[i][j] / (s_[i] * s_[j]) + (i == j ? prior_w : 0.0) : 0.0;
            c[i] = s_[i] > 0.0 ? v_[i] / s_[i] + prior_w * s_[i] * tau[i] : 0.0;
        }
        // non-negative least squares by active sets (Lawson-Hanson): solve on the free columns, a negative one leaves
        // the set at zero, a zero one whose gradient pulls it up joins again
        for (int j = 0; j < K; ++j) on_[j] = s_[j] > 0.0;
        for (int iter = 0; iter < 4 * K; ++iter) {
            double y[K] = {};
            if (!invert_free(a, on_, inv_)) break;
            for (int i = 0; i < K; ++i)
                for (int j = 0; j < K; ++j) y[i] += on_[i] && on_[j] ? inv_[i][j] * c[j] : 0.0;
            int worst = -1;
            for (int j = 0; j < K; ++j)
                if (on_[j] && y[j] < 0.0 && (worst < 0 || y[j] < y[worst])) worst = j;
            if (worst >= 0) {
                on_[worst] = false;
                continue;
            }
            for (int j = 0; j < K; ++j) x[j] = on_[j] ? y[j] : 0.0;
            int join = -1;
            double pull = 1e-12;
            for (int j = 0; j < K; ++j) {
                if (on_[j] || s_[j] <= 0.0) continue;
                double g = c[j];
                for (int k = 0; k < K; ++k) g -= a[j][k] * x[k];
                if (g > pull) {
                    pull = g;
                    join = j;
                }
            }
            if (join < 0) break;
            on_[join] = true;
        }
        (void) invert_free(a, on_, inv_);
        for (int j = 0; j < K; ++j) coef_[j] = s_[j] > 0.0 ? x[j] / s_[j] : tau[j];
        // the windows' relative residual variance; with no more windows than coefficients, nothing is known yet
        double rss = w_;
        for (int i = 0; i < K; ++i) {
            rss -= 2.0 * v_[i] * coef_[i];
            for (int j = 0; j < K; ++j) rss += coef_[i] * m_[i][j] * coef_[j];
        }
        sig2_ = n_ == 0 ? 0.0 : w_ > K ? std::max(kNoiseFloor, rss / (w_ - K)) : 1.0;
    }
    static constexpr double kNoiseFloor = 1e-6;   ///< a timed window's relative variance is never below a clock's
    /// inv = the inverse of a on the columns `on` (zero elsewhere), by Gauss-Jordan with partial pivoting
    static bool invert_free(const double (&a)[K][K], const bool (&on)[K], double (&inv)[K][K]) {
        int idx[K], n = 0;
        for (int j = 0; j < K; ++j)
            if (on[j]) idx[n++] = j;
        double m[K][2 * K];
        for (int r = 0; r < n; ++r)
            for (int q = 0; q < 2 * n; ++q) m[r][q] = q < n ? a[idx[r]][idx[q]] : (q - n == r ? 1.0 : 0.0);
        for (int col = 0; col < n; ++col) {
            int piv = col;
            for (int r = col + 1; r < n; ++r)
                if (std::fabs(m[r][col]) > std::fabs(m[piv][col])) piv = r;
            if (!(std::fabs(m[piv][col]) > 0.0)) return false;
            if (piv != col)
                for (int q = 0; q < 2 * n; ++q) std::swap(m[col][q], m[piv][q]);
            const double d = m[col][col];
            for (int q = 0; q < 2 * n; ++q) m[col][q] /= d;
            for (int r = 0; r < n; ++r) {
                if (r == col || m[r][col] == 0.0) continue;
                const double f = m[r][col];
                for (int q = 0; q < 2 * n; ++q) m[r][q] -= f * m[col][q];
            }
        }
        for (int i = 0; i < K; ++i)
            for (int j = 0; j < K; ++j) inv[i][j] = 0.0;
        for (int r = 0; r < n; ++r)
            for (int q = 0; q < n; ++q) inv[idx[r]][idx[q]] = m[r][n + q];
        return true;
    }
    double m_[K][K] = {}, v_[K] = {}, w_ = 0.0;
    double prior_[K] = {}, coef_[K] = {}, s_[K] = {}, inv_[K][K] = {};
    bool on_[K] = {};
    double level_ = 1.0, sig2_ = 1.0;
    int64_t n_ = 0;
};

/// The cost of a round's windows and of its time outside them.
class DraftCost {
public:
    void set_prior(const basalt::model::VerifyCostPrior& p) {
        prior_ = p;
        e_ = p.n_expert;
        k_ = p.k_expert;
        lq_ = e_ > 0 && k_ > 0 && k_ < e_ ? std::log1p(-(double) k_ / (double) e_) : 0.0;
        const double kv = p.mem_ms(1.0);
        const double w[6] = {p.fixed_ms(), p.slot_ms(), p.row_ms(), p.expert_ms(), kv, kv};
        win_.set_prior(w);
        const double r[3] = {p.draft_fixed_ms(), p.draft_slot_ms(), p.draft_chain ? p.draft_step_ms() : 0.0};
        rest_.set_prior(r);
        chain_ = p.draft_chain;
        set_ = true;
    }
    bool ready() const { return set_; }
    bool chain() const { return chain_; }
    const basalt::model::VerifyCostPrior& prior() const { return prior_; }
    /// The distinct experts `rows` rows of different sequences route to (0 for a dense model).
    double uniq(double rows) const {
        if (e_ <= 0 || k_ <= 0 || rows <= 0.0) return 0.0;
        if (k_ >= e_) return (double) e_;
        return (double) e_ * -std::expm1(rows * lq_);
    }
    /// The features of `groups` windows sharing the shape's slots, rows and reads evenly.
    void features(const WindowShape& w, int groups, double (&f)[6]) const {
        const double g = std::max(1, groups);
        f[0] = g;
        f[1] = w.slots;
        f[2] = w.rows;
        f[3] = g * uniq(w.rows / g);
        f[4] = w.kv_seg;
        f[5] = w.kv_row;
    }
    double window_ms(const WindowShape& w) const { return windows_ms(w, 1); }
    double windows_ms(const WindowShape& w, int groups) const {
        double f[6];
        features(w, groups, f);
        return win_.predict(f);
    }
    /// The standard error of the difference between two rounds' windows (b's minus a's).
    double windows_sd(const WindowShape& a, int ga, const WindowShape& b, int gb) const {
        double fa[6], fb[6], d[6];
        features(a, ga, fa);
        features(b, gb, fb);
        for (int j = 0; j < 6; ++j) d[j] = fb[j] - fa[j];
        return win_.sd(d);
    }
    double rest_ms(double slots, double depth) const {
        const double f[3] = {1.0, slots, depth};
        return rest_.predict(f);
    }
    void observe_window(const WindowShape& w, double ms) {
        double f[6];
        features(w, 1, f);
        win_.observe(f, ms);
    }
    void observe_rest(double slots, double depth, double ms) {
        const double f[3] = {1.0, slots, depth};
        rest_.observe(f, ms);
    }
    const PriorFit<6>& window_fit() const { return win_; }
    const PriorFit<3>& rest_fit() const { return rest_; }
    /// The side of the fit a round prices its extra rows on: above and below in turn once windows were measured, else 0.
    int next_side() { return win_.windows() == 0 ? 0 : (++sides_ & 1) ? 1 : -1; }
    std::string describe() const {
        char b[600];
        std::snprintf(b, sizeof b,
                      "t = %.3f + %.4f N + %.4f R + %.4f U(R) + %.3g kv_seg + %.3g kv_row ms, noise %.1f%% (prior %.3f + %.4f N + "
                      "%.4f R + %.4f U(R), level %.2f, %lld windows); outside the windows %.3f + %.4f N + %.4f D ms (prior %.3f + "
                      "%.4f N + %.4f D, %lld rounds)",
                      win_.coef(0), win_.coef(1), win_.coef(2), win_.coef(3), win_.coef(4), win_.coef(5), 100.0 * win_.noise(),
                      win_.prior(0), win_.prior(1), win_.prior(2), win_.prior(3), win_.level(), (long long) win_.windows(),
                      rest_.coef(0), rest_.coef(1), rest_.coef(2), rest_.prior(0), rest_.prior(1), rest_.prior(2),
                      (long long) rest_.windows());
        return b;
    }

private:
    basalt::model::VerifyCostPrior prior_{};
    PriorFit<6> win_;
    PriorFit<3> rest_;
    int e_ = 0, k_ = 0;
    double lq_ = 0.0;
    bool chain_ = false, set_ = false;
    int64_t sides_ = 0;
};

/// A slot's window before the round's rows are shared out.
struct SlotOffer {
    int rows = 1;                ///< rows it takes without drafts: its anchor, or the prompt rows it reads
    int most = 1;                ///< the most rows its window may hold
    std::vector<double> joint;   ///< joint[j]: the chance its drafts 0..j are all kept (non-increasing)
    double kv_seg = 0, kv_row = 0;   ///< cached-cell bytes its window reads once, and once per row
};

/// The rows of a round: each slot's window, the windows' groups, and what the cost model expects of them.
struct RowPlan {
    std::vector<int> rows;
    int groups = 1;
    double tokens = 0, ms = 0;
};

/// The rows of every slot's window that give the round the most expected tokens a ms (each base row counts one token, a
/// draft row the chance that it and the drafts before it are kept), within `cap` rows in all, `group_rows` rows and
/// `group_segs` windows a group. With one group the round's total is a row count the model runs as it stands
/// (`row_class(R) == R`); with more, groups split the rows evenly. `side`: the rows beyond the round's own priced at the
/// fit (0), a standard error above it (1) or below it (-1).
inline RowPlan plan_rows(const DraftCost& cost, const std::vector<SlotOffer>& slots, int cap, int group_rows, int group_segs,
                         const std::function<int(int)>& row_class, int side = 0) {
    RowPlan best;
    const int n = (int) slots.size();
    best.rows.resize((size_t) n);
    int base = 0, most = 0;
    double kv_seg = 0.0, kv_row0 = 0.0;
    for (int i = 0; i < n; ++i) {
        const SlotOffer& s = slots[(size_t) i];
        best.rows[(size_t) i] = s.rows;
        base += s.rows;
        most += std::max(s.rows, s.most);
        kv_seg += s.kv_seg;
        kv_row0 += s.kv_row * s.rows;
    }
    if (n == 0) return best;
    group_rows = std::max(1, group_rows);
    group_segs = std::max(1, group_segs);
    const auto ceil_div = [](int a, int b) { return (a + b - 1) / b; };
    const int g_lo = std::max({1, ceil_div(base, group_rows), ceil_div(n, group_segs)});
    const int g_hi = std::max(g_lo, std::min(ceil_div(std::max(cap, base), group_rows), ceil_div(most, group_rows)));
    const double rest_slope = cost.chain() ? std::max(0.0, cost.rest_ms(0.0, 1.0) - cost.rest_ms(0.0, 0.0)) : 0.0;
    const double rest0 = cost.rest_ms(n, 0.0);
    const double kv_row_c = cost.window_fit().coef(5);
    const WindowShape base_shape{(double) n, (double) base, kv_seg, kv_row0};
    best.groups = g_lo;
    best.tokens = base;
    best.ms = cost.windows_ms(base_shape, g_lo) + rest0;
    const double base_ms = best.ms;
    double best_rate = best.ms > 0.0 ? best.tokens / best.ms : 0.0;
    bool have = g_lo > 1 || !row_class || row_class(base) == base;
    std::vector<int> rows((size_t) n), order;
    for (int g = g_lo; g <= g_hi; ++g) {
        const int limit = std::max(base, std::min(cap, g * group_rows));
        for (int i = 0; i < n; ++i) rows[(size_t) i] = slots[(size_t) i].rows;
        order.clear();
        int r = base, depth = 0;
        double tok = base, kv_row = kv_row0;
        const auto round_ms = [&](int rr, double kvr, int d) {
            return cost.windows_ms({(double) n, (double) rr, kv_seg, kvr}, g) + rest0 + rest_slope * d;
        };
        double now = round_ms(r, kv_row, depth);
        const auto consider = [&](int prefix) {
            const bool fits = g > 1 || !row_class || row_class(r) == r;
            if (!fits || now <= 0.0) return;
            // what the rows and windows beyond the round's own add, priced on the round's side of the fit
            double ms = now;
            if (side != 0) {
                const double sd = cost.windows_sd(base_shape, g_lo, {(double) n, (double) r, kv_seg, kv_row}, g);
                ms = side > 0 ? now + sd : std::max(base_ms, now - sd);
            }
            const double rate = tok / ms;
            if (!have || rate > best_rate) {
                have = true;
                best_rate = rate;
                best.groups = g;
                best.tokens = tok;
                best.ms = ms;
                for (int i = 0; i < n; ++i) best.rows[(size_t) i] = slots[(size_t) i].rows;
                for (int k = 0; k < prefix; ++k) ++best.rows[(size_t) order[(size_t) k]];
            }
        };
        consider(0);
        while (r < limit) {
            const double common = round_ms(r + 1, kv_row, depth) - now;
            int pick = -1;
            double pick_score = 0.0, pick_add = 0.0;
            for (int i = 0; i < n; ++i) {
                const SlotOffer& s = slots[(size_t) i];
                const int j = rows[(size_t) i] - s.rows;   // the draft this slot's next row verifies
                if (rows[(size_t) i] >= s.most || j >= (int) s.joint.size() || !(s.joint[(size_t) j] > 0.0)) continue;
                const double add = common + kv_row_c * s.kv_row + (j + 1 > depth ? rest_slope * (j + 1 - depth) : 0.0);
                const double score = add > 0.0 ? s.joint[(size_t) j] / add : INFINITY;
                if (pick < 0 || score > pick_score) {
                    pick = i;
                    pick_score = score;
                    pick_add = add;
                }
            }
            if (pick < 0) break;
            const SlotOffer& s = slots[(size_t) pick];
            const int j = rows[(size_t) pick] - s.rows;
            ++rows[(size_t) pick];
            order.push_back(pick);
            ++r;
            tok += s.joint[(size_t) j];
            kv_row += s.kv_row;
            depth = std::max(depth, j + 1);
            now += pick_add;
            consider((int) order.size());
        }
    }
    return best;
}

}  // namespace basalt::program::serve
