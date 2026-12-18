#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace basalt::core::plan {

// A time per unit over windows of very different sizes. Each window weighs by its own amount, the latest as much
// as all before it, so a window with little work moves the rate little.
struct WindowRate {
    double ms = 0.0;
    double units = 0.0;

    void add(double window_ms, double window_units) {
        if (window_ms <= 0.0 || window_units <= 0.0) return;
        const double weight = units > 0.0 ? 0.5 : 1.0;
        ms += weight * (window_ms - ms);
        units += weight * (window_units - units);
    }
    double per_unit() const { return units > 0.0 ? ms / units : 0.0; }
};

// The pool's expert reads and the staged copies draw on one host memory. A copy holds its link rate and the pool
// reads at what the memory has left: each staged expert costs the pool a share of its own time for that expert.
// The share is a property of the host, so every window whose pool and copies ran together counts, by the staged
// work it held. One disturbed window must not end staging, which would end the measurement with it: the planner
// takes the share at the lower end of what the windows bear out, two standard errors below their mean. While they
// have shown little, staging goes on and shows more.
struct StagedLoss {
    int windows = 0;
    double work = 0.0;    // the staged experts' own pool time, had the pool computed them
    double lost = 0.0;    // the pool's time beyond its own for the experts it computed
    double work2 = 0.0;
    double lost2 = 0.0;
    double cross = 0.0;

    // Copies that outlast the pool overlap it only with their first part.
    void observe(double pool_ms, double jobs, double link_ms, double staged, double cpu_free_ms) {
        if (pool_ms <= 0.0 || jobs <= 0.0 || link_ms <= 0.0 || staged <= 0.0 || cpu_free_ms <= 0.0) return;
        const double w = staged * std::min(1.0, pool_ms / link_ms) * cpu_free_ms;
        const double l = pool_ms - jobs * cpu_free_ms;
        ++windows;
        work += w;
        lost += l;
        work2 += w * w;
        lost2 += l * l;
        cross += l * w;
    }
    bool measured() const { return windows >= 2 && work > 0.0; }
    double mean() const { return work > 0.0 ? std::clamp(lost / work, 0.0, 1.0) : 0.0; }
    double share() const {
        if (!measured()) return 0.0;
        const double m = lost / work;
        const double rss = std::max(0.0, lost2 - 2.0 * m * cross + m * m * work2);
        const double se = std::sqrt(rss * windows / (windows - 1)) / work;
        return std::clamp(m - 2.0 * se, 0.0, 1.0);
    }
};

// cpu_ms is the pool's time per missed expert with no copy beside it and displaced the share of it a staged expert
// still costs the pool. Work the device does on the window's stream ahead of the join counts as bus time, like the
// other traffic of the link.
inline double equilibrium_pcie_fraction(double misses, double cpu_ms, double pcie_ms, double other_bus_ms,
                                        double displaced = 0.0) {
    if (misses <= 0.0 || cpu_ms <= 0.0 || pcie_ms <= 0.0) return 0.0;
    const double saved_ms = cpu_ms * (1.0 - std::clamp(displaced, 0.0, 1.0));
    if (saved_ms <= 0.0) return 0.0;
    return std::clamp((misses * cpu_ms - other_bus_ms) / (misses * (saved_ms + pcie_ms)), 0.0, 1.0);
}

// The windows a round of `slots` takes when one holds `rows` rows.
inline int round_windows(int slots, int rows) {
    return rows > 0 ? std::max(1, (slots + rows - 1) / rows) : 1;
}

// A CPU wait in one layer does not hide a transfer that outlasts the CPU on the whole window.
// Count only the part still available after GPU work and exposed staging.
inline double state_cover_ms(double cpu, double tail, double gpu, double staged) {
    return std::clamp(cpu - gpu - staged, 0.0, tail);
}

// Removing one transfer only saves the part of the shared link's work beyond the competing producer.
inline double state_exposed_ms(double transfer_ms, double other_ms, double cover_ms) {
    return std::clamp(other_ms + transfer_ms - cover_ms, 0.0, transfer_ms);
}

inline bool state_promotion_pays(double exposed_ms, double expert_ms, int64_t remaining, double kept,
                               double copy_ms, double read_saved_ms = 0.0) {
    const double windows = std::max<int64_t>(0, remaining) / std::max(1.0, kept);
    return read_saved_ms + (exposed_ms - expert_ms) * windows > copy_ms;
}

// Each drafter needs at least one row beyond its anchor.
inline int draft_ring_budget(int slots, int rows, int eligible) {
    return std::min(eligible, std::max(0, rows - slots));
}

inline int rings_to_keep(int pooled, uint64_t ring_bytes, int64_t deficit) {
    if (deficit <= 0 || !ring_bytes) return pooled;
    return pooled - (int) std::min<uint64_t>(pooled, 1 + (deficit - 1) / ring_bytes);
}

// Largest prefix of the active set that fits without displacing another allocation.
// A smaller working set alone leaves the high-water mark unchanged.
template <class Growth>
int32_t clock_free_target(int32_t live, int32_t want, uint64_t room, Growth&& growth) {
    if (want <= live || !room) return live;
    if (growth(want) <= room) return want;
    while (live < want) {
        const auto mid = live + (want - live + 1) / 2;
        if (growth(mid) <= room) live = mid;
        else want = mid - 1;
    }
    return live;
}

inline bool draft_pays(double kept, double window_ms, double expert_ms, double plain_tokens_per_ms) {
    return window_ms > 0.0 && kept > (window_ms + expert_ms) * plain_tokens_per_ms;
}

// The rate (kept tokens per ms) of the clean decode rounds of one kind, with its spread (Welford's running variance),
// so a choice between two kinds waits until their difference stands out of the rounds' own noise.
struct RoundRate {
    int rounds = 0;
    double mean = 0.0;      // tokens per ms
    double m2 = 0.0;        // sum of squared deviations from the mean
    double round_ms = 0.0;  // mean wall time of a round

    void add(double round_kept, double ms) {
        if (ms <= 0.0) return;
        const double rate = round_kept / ms;
        ++rounds;
        const double d = rate - mean;
        mean += d / rounds;
        m2 += d * (rate - mean);
        round_ms += (ms - round_ms) / rounds;
    }
    bool sampled() const { return rounds >= 2; }   // a spread needs two rounds
    double mean_var() const { return rounds >= 2 ? m2 / (rounds - 1) / rounds : INFINITY; }
    // Older rounds count half as much against what follows, their mean and spread kept.
    void fade() {
        if (rounds < 4) return;
        const int kept = rounds / 2;
        m2 *= (double) (kept - 1) / (rounds - 1);
        rounds = kept;
    }
};

enum class DraftChoice { Draft, Plain, SamplePlain };

// Whether the rounds of one width draft. Drafting is sampled first (it is the configured default), then plain rounds,
// and the kinds alternate until the drafts' rate, their expert tail charged to each round, differs from the plain rate
// by more than two standard errors.  The faster kind then runs; both kinds are sampled afresh after as many rounds as
// the last decision took, the span doubling each time the same kind wins again, so a sample taken in a transient (a
// capture, a burst of rejected drafts) never decides for good.
struct DraftEvidence {
    RoundRate draft;
    RoundRate plain;
    int winner = -1;        // 1 drafts, 0 plain, -1 undecided
    int since_probe = 0;
    int probe_period = 0;

    void observe(bool drafted, double kept, double ms) { (drafted ? draft : plain).add(kept, ms); }

    DraftChoice choose(double expert_ms) {
        if (!draft.sampled()) return DraftChoice::Draft;
        if (!plain.sampled()) return DraftChoice::SamplePlain;
        const double drafted = draft.mean * draft.round_ms / (draft.round_ms + std::max(0.0, expert_ms));
        const double se = std::sqrt(draft.mean_var() + plain.mean_var());
        const bool tied = std::abs(drafted - plain.mean) <= 2.0 * se;
        if (tied && winner < 0)
            return draft.mean_var() >= plain.mean_var() ? DraftChoice::Draft : DraftChoice::SamplePlain;
        // Keep the previous winner during a tie, but still count this round toward the next probe.
        const int now = tied ? winner : (drafted > plain.mean ? 1 : 0);
        if (now != winner) {
            probe_period = draft.rounds + plain.rounds;
            winner = now;
            since_probe = 0;
        } else if (++since_probe >= probe_period) {
            probe_period *= 2;
            since_probe = 0;
            draft = RoundRate{};
            plain = RoundRate{};
            return DraftChoice::Draft;
        }
        return now == 1 ? DraftChoice::Draft : DraftChoice::Plain;
    }
};

// A round of more slots than the device-planned tail holds runs as several device-planned windows or as one
// host-planned window, by the tokens a ms the rounds of each kind gave. The two rates differ by less than a round's
// own spread, and a change of kind costs rounds of its own (the peer's kernels start anew, the staged share
// settles). So the kinds are sampled in turn in blocks of equal length, the device-planned windows first, and the
// length doubles while the rates stay within their noise. A few rounds do not show that noise: the two standard
// errors that hold for many widen to Student's quantile at Welch's degrees of freedom (Abramowitz and Stegun
// 26.7.5). The faster kind then runs for as many rounds as the decision took. After that the other kind runs a
// short block again, against rounds that count half as much as what follows. The span doubles each time the same
// kind wins again, and rates that have moved into each other's noise are sampled in turn as at first.
struct WindowEvidence {
    RoundRate device;
    RoundRate host;
    int winner = -1;        // 1 device-planned windows, 0 one host-planned window, -1 sampling
    bool sampling = true;   // the kind the current block samples
    bool probing = false;   // that block tests a standing winner
    int block = 0;          // its rounds
    int left = 0;           // those still to plan
    int since_probe = 0;
    int probe_period = 0;

    void observe(bool split, double kept, double ms) { (split ? device : host).add(kept, ms); }

    static double errors(double a, double b, int na, int nb) {
        const double shared = a * a / (na - 1) + b * b / (nb - 1);
        if (!(shared > 0.0)) return 2.0;
        const double v = (a + b) * (a + b) / shared;
        const double z = 2.0, z3 = z * z * z, z5 = z3 * z * z, z7 = z5 * z * z;
        return z + (z3 + z) / (4.0 * v) + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * v * v) +
               (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * v * v * v);
    }
    // 1 or 0 once the rates differ by more than their noise, else -1.
    int faster() const {
        if (!device.sampled() || !host.sampled()) return -1;
        const double a = device.mean_var(), b = host.mean_var();
        if (std::abs(device.mean - host.mean) <= errors(a, b, device.rounds, host.rounds) * std::sqrt(a + b)) return -1;
        return device.mean > host.mean ? 1 : 0;
    }

    bool split() {
        if (winner >= 0 && !probing) {
            if (++since_probe < probe_period) return winner == 1;
            device.fade();
            host.fade();
            probing = true;
            sampling = winner != 1;
            block = 0;
        }
        if (block == 0) block = left = 2;   // a spread needs two rounds
        if (left > 0) {
            --left;
            return sampling;
        }
        const int now = faster();
        if (probing) {
            probing = false;
            since_probe = 0;
            if (now == winner) probe_period *= 2;
            else if (now >= 0) probe_period = device.rounds + host.rounds;
            winner = now;
            if (now >= 0) return now == 1;
            sampling = true;   // within the noise again: both kinds in turn, in longer blocks
        } else if (sampling) {
            sampling = false;
            left = block - 1;
            return false;
        } else if (now >= 0) {
            winner = now;
            probe_period = device.rounds + host.rounds;
            since_probe = 0;
            return now == 1;
        }
        block *= 2;
        sampling = true;
        left = block - 1;
        return true;
    }
};

// A partial verify window still reads the dense weights once. Scale
// only the remaining per-row work when its width has not been measured.
struct VerifyReadTiming {
    double fixed_ms = 0.0, full_decode_ms = 0.0;
    std::vector<double> ms;

    void observe(int n, double elapsed) {
        if (n <= 0 || elapsed <= 0.0) return;
        if ((size_t) n >= ms.size()) ms.resize(n + 1);
        ms[n] = ms[n] > 0.0 ? (ms[n] + elapsed) / 2.0 : elapsed;
    }

    int widest() const { return ms.empty() ? 0 : (int) ms.size() - 1; }

    double window(int width) const {
        if (width <= 0 || ms.empty()) return 0.0;
        if (width <= widest() && ms[width] > 0.0) return ms[width];
        return fixed_ms + std::max(0.0, ms.back() - fixed_ms) * width / widest();
    }

    // A cold header can include one-time setup. Prefer a measured
    // full-width pass over extrapolating that setup to every row.
    double full_window(int segment) const {
        return widest() < segment && full_decode_ms > 0.0 ? full_decode_ms : window(segment);
    }

    double read_ms(int64_t rows, int segment, double full) const {
        if (rows <= 0 || segment <= 0 || full <= 0.0) return 0.0;
        const int tail = (int) (rows % segment);
        double total = (rows / segment) * full;
        if (tail) {
            const double base = std::min(full, fixed_ms);
            total += tail <= widest() && ms[tail] > 0.0 ? ms[tail] : base + (full - base) * tail / segment;
        }
        return total;
    }
};

// Dense weights and dispatch are paid once per physical chunk. Only
// routed experts scale with the union. Loan costs are outside the fit.
struct PrefillCost {
    double sweep_ms = 0.0, token_ms = 0.0;
    double picked = 0.0, floor_ms = 0.0, peer_token_ms = 0.0, copy_ms = 0.0;
    int64_t full_rows = 0;
    double full_transfer_ms = 0.0;
    double context_ms = 0.0;  // per row and historical cell
    uint64_t kv_page_bytes = 0;  // all streamed layers
    int64_t page_cells = 1;
    double h2d_gbps = 0.0, cover = 0.0;
    int64_t context_cells = 0;  // depth of one full-context prior sample

    double transfer_ms(double bytes) const {
        return h2d_gbps > 0 ? bytes / (1e6 * h2d_gbps) : 0.0;
    }
    double history_bytes(int64_t pos) const {
        return pos > 0 ? (double) kv_page_bytes * (1 + (pos - 1) / page_cells) : 0.0;
    }

    double fraction(int64_t rows) const {
        if (rows <= 0) return 0.0;
        if (full_rows > 0 && rows >= full_rows) return 1.0;
        return picked > 0.0 && picked < 1.0 ? -std::expm1(rows * std::log1p(-picked)) : 1.0;
    }
    double core_ms(int64_t rows, int64_t pos) const {
        const bool full = full_rows > 0 && rows >= full_rows;
        return floor_ms + rows * context_ms * pos +
               std::max({sweep_ms * fraction(rows) + rows * token_ms,
                         rows * peer_token_ms, full ? full_transfer_ms : 0.0});
    }
    double kv_exposed_ms(double core, double offcard_bytes, int stages) const {
        return std::max(0.0, transfer_ms(offcard_bytes) - (stages == 2 ? cover * core : 0.0));
    }
    double ms(int64_t rows, int64_t pos = 0, int stages = 2) const {
        const double core = core_ms(rows, pos);
        return copy_ms + core + kv_exposed_ms(core, history_bytes(pos), stages);
    }
};

inline uint64_t parking_shortfall(uint64_t want, uint64_t room, uint64_t spare_clock) {
    const uint64_t shortfall = want - std::min(want, room);
    return shortfall - std::min(shortfall, spare_clock);
}

// Value both sides in ms per decode window. A chunk pays its own
// dense pass and routed union. A mandatory allocation only needs to
// preserve the smallest viable loan.
inline double loan_loss_ms(const PrefillCost& cost, int64_t before, int64_t after, double rows_per_window,
                           int64_t pos = 0, int stages = 2) {
    if (after >= before || before <= 0 || rows_per_window <= 0) return 0;
    if (after <= 0) return INFINITY;
    return rows_per_window * std::max(0.0, cost.ms(after, pos, stages) / after - cost.ms(before, pos, stages) / before);
}

template <class Price>
int32_t clock_paid_target(int32_t live, int32_t want, double saved_ms, Price&& price) {
    // At a segment boundary the whole segment leaves. Try the largest
    // affordable prefix even if the last page would lose a full sweep.
    while (live < want) {
        const int32_t mid = live + (want - live + 1) / 2;
        if (price(mid) < saved_ms) live = mid;
        else want = mid - 1;
    }
    return live;
}

inline bool verify_read_pays(int64_t rows, int segment, double full, const PrefillCost& prefill,
                             const VerifyReadTiming& timing = {}) {
    const double verify = timing.read_ms(rows, segment, full);
    return verify > 0.0 && verify <= prefill.ms(rows);
}

enum class PrefillRead { Local, Peer, Cached };

inline PrefillRead prefill_regime(bool delta, int64_t rows, int64_t peer_rows) {
    return delta ? PrefillRead::Cached : rows <= peer_rows ? PrefillRead::Peer : PrefillRead::Local;
}

// Fit (constant, union, rows, rows * position). Each chunk pays the intercept,
// even if it routes only a small fraction of a sweep.
struct PrefillTiming {
    double n = 0, u = 0, r = 0, t = 0;
    double uu = 0, ur = 0, rr = 0, ut = 0, rt = 0;

    double z = 0, uz = 0, rz = 0, zz = 0, zt = 0;
    int64_t min_pos = INT64_MAX, max_pos = 0;

    void observe(int64_t rows, double wall_ms, const PrefillCost& cost, int64_t pos = 0, double kv_exposed_ms = 0) {
        const double ms = std::max(0.0, wall_ms - kv_exposed_ms);
        if (rows <= 0 || pos < 0 || ms <= 0.0 || !std::isfinite(ms)) return;
        const double f = cost.fraction(rows), m = (double) rows, work = m * pos;
        min_pos = std::min(min_pos, pos);
        max_pos = std::max(max_pos, pos);
        z += work;
        uz += f * work;
        rz += m * work;
        zz += work * work;
        zt += work * ms;
        ++n;
        u += f;
        r += m;
        t += ms;
        uu += f * f;
        ur += f * m;
        rr += m * m;
        ut += f * ms;
        rt += m * ms;
    }

    PrefillCost estimate(PrefillCost prior) const {
        if (!n) return prior;
        // Fit deviations from the indexer prior. One sweep's worth of
        // rows at full depth anchors the context column, so a short
        // calibration interval has little leverage on a long read.
        const double recurrence = prior.picked > 0 ? 1.0 / prior.picked : 1.0;
        const double scale = prior.token_ms > 0 ? std::max(recurrence, prior.sweep_ms / prior.token_ms) : recurrence;
        const double z0 = scale * prior.context_cells;
        const auto fit = [&](double anchor, double inv) {
            auto out = prior;
            const double fixed = prior.floor_ms + (prior.picked == 0.0 ? prior.sweep_ms : 0.0);
            const double target = zt - zz * anchor - z * fixed;
            const double rows = r - rz * z * inv, row2 = rr - rz * rz * inv;
            const double row_ms = rt - rz * anchor - r * fixed - rz * target * inv;
            if (prior.picked == 0.0) {
                if (row2 > 0) out.token_ms = std::max(0.0, row_ms / row2);
            } else {
                // Anchor dispatch, union and row work with one prior sweep.
                const double unions = u - uz * z * inv;
                const double residual = t - z * anchor - n * fixed - z * target * inv;
                const double x = ut - uz * anchor - u * fixed - uz * target * inv + prior.sweep_ms;
                const double y = row_ms + scale * scale * prior.token_ms;
                const auto solve = [&](double weight) {
                    const double a = uu - uz * uz * inv + 1.0 - weight * unions * unions;
                    const double b = row2 + scale * scale - weight * rows * rows;
                    const double c = ur - uz * rz * inv - weight * unions * rows;
                    const double d = x - weight * unions * residual, e = y - weight * rows * residual;
                    const double det = a * b - c * c;
                    out.sweep_ms = (b * d - c * e) / det;
                    out.token_ms = (a * e - c * d) / det;
                    if (out.sweep_ms < 0) {
                        out.sweep_ms = 0;
                        out.token_ms = std::max(0.0, e / b);
                    } else if (out.token_ms < 0) {
                        out.token_ms = 0;
                        out.sweep_ms = std::max(0.0, d / a);
                    }
                };
                const double weight = 1.0 / (n - z * z * inv + 1);
                solve(weight);
                const double setup = (residual - unions * out.sweep_ms - rows * out.token_ms) * weight;
                if (setup < 0.0) solve(0.0);
                else out.floor_ms += setup;
            }
            out.context_ms = anchor + (zt - zz * anchor - z * out.floor_ms - uz * out.sweep_ms - rz * out.token_ms) * inv;
            return out;
        };
        // One depth cannot separate row and attention work. Keep the
        // known slope in that case, and refit at zero for a negative one.
        const double inv = min_pos < max_pos && zz > 0 ? 1.0 / (zz + z0 * z0) : 0.0;
        const auto out = fit(prior.context_ms, inv);
        return out.context_ms >= 0.0 ? out : fit(0.0, 0.0);
    }
};

// A pause of duration t adds t/2 of mean wait to the arrivals during the pause. Their rate is
// slots/decode_ms. Include that accumulated wait and the request's own elapsed time per token.
inline double interleaved_prefill_price(int64_t rows, int active, double decode_ms, PrefillCost cost) {
    const double ms = cost.ms(rows);
    return ms * (1.0 + active * ms / (2.0 * decode_ms)) / rows;
}

// For resident weights, minimizing the elapsed and accumulated waiting
// time per row above gives (rows * token_ms)^2 = sweep^2 + 2*sweep*horizon/active.
// Preserve that service interval for the entire cycle, including decode.
inline double resident_service_ms(double sweep, int active, double horizon) {
    return sweep + std::sqrt(sweep * (sweep + 2.0 * horizon / active));
}

template <class Price>
int64_t interleaved_prefill_rows(int64_t rows, int64_t cap, int64_t peer_rows, Price&& price) {
    const int64_t limit = std::min(rows, cap);
    int64_t best = 0;
    double best_price = INFINITY;
    const auto consider = [&](int64_t chunk) {
        const double candidate = price(chunk);
        if (candidate < best_price) {
            best = chunk;
            best_price = candidate;
        }
    };
    // Size scratch on its allocation grid, but dispatch the actual row count.
    if (peer_rows > 0 && peer_rows < limit) consider(peer_rows);
    for (int64_t chunk = 256; chunk < limit; chunk += 256) consider(chunk);
    consider(limit);
    return best;
}

// Between completions, another round costs the prompt round_ms and
// amortizes the next pause over one more window per active stream.
// Minimize r * round_ms + waiting(r) * next_ms / r. Its only minima
// are at a completion or adjacent to the stationary point.
struct DecodeService {
    std::vector<int64_t> finish;
    double round_ms;

    DecodeService(const std::vector<int64_t>& remaining, double kept, double ms) : round_ms(ms) {
        for (auto n : remaining)
            if (n > 0) finish.push_back((int64_t) std::ceil(n / std::max(1.0, kept)));
        std::sort(finish.begin(), finish.end());
    }

    struct Turn { int64_t rounds; double delay_ms; };
    Turn turn(double next_ms) const {
        if (finish.empty() || next_ms <= 0.0) return {};
        Turn best{1, INFINITY};
        const auto consider = [&](int64_t rounds, size_t waiting) {
            const double delay = rounds * round_ms + waiting * next_ms / rounds;
            if (delay < best.delay_ms) best = {rounds, delay};
        };
        int64_t first = 1;
        for (size_t i = 0; i < finish.size(); ++i) {
            const auto waiting = finish.size() - i;
            if (first < finish[i] && (i == 0 || finish[i] != finish[i - 1])) {
                const double r = round_ms > 0 ? std::sqrt(waiting * next_ms / round_ms) : 1.0;
                const auto lo = (int64_t) std::clamp(r, (double) first, (double) (finish[i] - 1));
                consider(lo, waiting);
                if (lo + 1 < finish[i]) consider(lo + 1, waiting);
            }
            if (i + 1 == finish.size() || finish[i + 1] != finish[i]) {
                consider(finish[i], waiting - 1);
                if (i + 1 < finish.size()) first = finish[i] + 1;
            }
        }
        return best;
    }
};

struct DecodeQuantum {
    int windows = 0;
    double ring_tps = 0.0;
    double quantum_tps = 0.0;
};

inline DecodeQuantum decode_quantum(int active, int resident, int64_t remaining, double ring_ms,
                                     double step_ms, double swap_ms) {
    DecodeQuantum result;
    if (active <= resident || resident <= 0 || remaining < 1 || ring_ms <= 0.0 || step_ms <= 0.0) return result;
    result.ring_tps = 1000.0 * active / ring_ms;
    // The full remaining run is the horizon. Each waiting group gets an equal share of it.
    // Balance swap time per step against the accumulation of waiting time over that horizon.
    const int groups = (active + resident - 1) / resident;
    const double pause_share = (double) remaining / groups;
    const int windows = (int) std::min<double>((double) remaining,
        std::max(1.0, std::ceil(std::sqrt(swap_ms / step_ms * pause_share))));
    result.quantum_tps = 1000.0 * resident * windows / (step_ms * windows + swap_ms);
    if (result.quantum_tps > result.ring_tps) result.windows = windows;
    return result;
}

inline bool quantum_has_slot(const std::vector<int>& slots, int slot) {
    return std::find(slots.begin(), slots.end(), slot) != slots.end();
}

inline void quantum_refresh(const std::vector<int>& active, std::vector<int>& waiting, std::vector<int>& running) {
    const auto left = [&](int slot) { return !quantum_has_slot(active, slot); };
    std::erase_if(waiting, left);
    std::erase_if(running, left);
    for (int slot : active)
        if (!quantum_has_slot(waiting, slot) && !quantum_has_slot(running, slot)) waiting.push_back(slot);
}

inline void quantum_rotate(int width, std::vector<int>& waiting, std::vector<int>& running) {
    waiting.insert(waiting.end(), running.begin(), running.end());
    running.assign(waiting.begin(), waiting.begin() + width);
    waiting.erase(waiting.begin(), waiting.begin() + width);
}

}  // namespace basalt::core::plan
