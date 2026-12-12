#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace basalt::models::qwen4exp::serve {

inline double equilibrium_pcie_fraction(double misses, double cpu_ms, double pcie_ms, double other_bus_ms) {
    if (misses <= 0.0 || cpu_ms <= 0.0 || pcie_ms <= 0.0) return 0.0;
    return std::clamp((misses * cpu_ms - other_bus_ms) / (misses * (cpu_ms + pcie_ms)), 0.0, 1.0);
}

// A running mean and its spread (Welford), so a difference between two of them is taken only once it stands out of
// their own noise.
struct MeanVar {
    double n = 0.0, mean = 0.0, m2 = 0.0;

    void add(double x) {
        n += 1.0;
        const double d = x - mean;
        mean += d / n;
        m2 += d * (x - mean);
    }
    bool sampled() const { return n >= 2.0; }
    double mean_var() const { return n >= 2.0 ? m2 / (n - 1.0) / n : INFINITY; }
};

// A peer tier's adaptation round: what its link and the windows measured.  Times in ms, bytes in bytes.
struct PeerSwapInputs {
    double link_bytes_ms = 0.0;       // host -> peer rate the link reaches: the start's probe, then the swaps' own copies
    double blob_bytes = 0.0;          // one expert
    double cycle_ms = 0.0;            // wall time from one round to the next
    double traffic_ms = 0.0;          // the link time the peer's own windows take in a cycle (their rows in)
    double in_flight = 0.0;           // the tier's copies still queued from earlier rounds
    double stall = 1.0;               // window ms lost per ms a copy is in flight (its upper bound; 1 until measured)
    double cpu_expert_ms = 0.0;       // the pool's time for one routed CPU expert of a window (measured)
    double horizon_windows = 0.0;     // the windows the running requests still decode
    double windows_per_round = 1.0;   // windows between rounds
    double decay = 0.0;               // the usage counts' decay after a round
    bool exclusive = false;           // the evicted expert goes back over the link first (--peer-exclusive)
};

// One swap's link time: the incoming expert's copy, and with --peer-exclusive the evicted one's copy before it on the
// same stream.
inline double peer_swap_link_ms(const PeerSwapInputs& in) {
    if (in.link_bytes_ms <= 0.0) return INFINITY;
    return (in.exclusive ? 2.0 : 1.0) * in.blob_bytes / in.link_bytes_ms;
}

// The copies a round may queue: what the link moves in the cycle beside the windows' own traffic, less what earlier
// rounds still have queued, so no round's copies are still waiting when the next round plans (0 when one swap's
// copies outlast the cycle).
inline int peer_swap_budget(const PeerSwapInputs& in) {
    const double per = peer_swap_link_ms(in);
    if (!(per > 0.0) || !std::isfinite(per) || in.cycle_ms <= 0.0) return 0;
    const double free_ms = in.cycle_ms - std::max(0.0, in.traffic_ms);
    return (int) std::max(0.0, std::floor(free_ms / per) - std::max(0.0, in.in_flight));
}

// The routing rate (entries per window) a usage count stands for, taken before its round's decay: a count gains the
// round's entries and keeps `decay` of itself each round, so in a steady state it is the entries of a round / (1 - decay).
inline double peer_usage_rate(double u, const PeerSwapInputs& in) {
    return std::max(0.0, u) * (1.0 - in.decay) / std::max(1.0, in.windows_per_round);
}

// The decay per round of the peer planner's own routing counts: their evidence spans the windows a swap is to pay back
// over (the requests' remaining windows), never fewer than the shared counts' (`decay`): a swap whose copy costs many
// windows' savings is made on as long an evidence.
inline double peer_count_decay(double windows_per_round, double horizon_windows, double decay) {
    const double w = std::max(1.0, windows_per_round);
    if (horizon_windows <= w) return decay;
    return std::max(decay, 1.0 - w / horizon_windows);
}

// The windows a swap may count on to pay back: the requests' remaining windows, but no more than the counts' own
// evidence spans (a count forgets a round's entries by `decay` each round: windows_per_round / (1 - decay)), since a
// routing seen only over that span may be a passing one.
inline double peer_swap_horizon(const PeerSwapInputs& in) {
    const double span = std::max(1.0, in.windows_per_round) / std::max(1.0 - in.decay, 1e-9);
    return std::min(std::max(0.0, in.horizon_windows), span);
}

// What an expert of count u_in taking the peer slot of one of count u_out (negative: a second copy of an expert CUDA0
// holds, serving nothing) gains, in ms: the CPU time the swap saves over its horizon (peer_swap_horizon) less its cost,
// the windows its copies stall and the host memory it reads (with --peer-exclusive writes too), each blob at most what
// the pool takes to read it.  An expert routed in a window costs the pool one expert's time however many of the
// window's rows route to it: its chance to be routed in a window at rate r is 1 - e^-r, so a count that is already
// routed in nearly every window gains little by rising further.  -INFINITY while the difference does not stand out of
// the counts' Poisson noise (an entry count of rate r decayed by d each round has variance r / (1 - d^2), its mean
// r / (1 - d)).
inline double peer_swap_net_ms(double u_in, double u_out, const PeerSwapInputs& in) {
    const double a = std::max(0.0, u_in), b = std::max(0.0, u_out);
    if (a - b <= 2.0 * std::sqrt((a + b) / (1.0 + in.decay))) return -INFINITY;
    const double p_in = 1.0 - std::exp(-peer_usage_rate(a, in)), p_out = 1.0 - std::exp(-peer_usage_rate(b, in));
    const double saved = (p_in - p_out) * in.cpu_expert_ms * peer_swap_horizon(in);
    const double cost = std::max(0.0, in.stall) * peer_swap_link_ms(in) + (in.exclusive ? 2.0 : 1.0) * in.cpu_expert_ms;
    return saved - cost;
}

// Whether that swap should be made: its gain is positive.
inline bool peer_swap_pays(double u_in, double u_out, const PeerSwapInputs& in) {
    return peer_swap_net_ms(u_in, u_out, in) > 0.0;
}

inline bool gdn_promotion_pays(double transfer_ms, double expert_ms, int64_t remaining, double copy_ms) {
    return (transfer_ms - expert_ms) * remaining > copy_ms;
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

struct PrefillCost {
    double fixed_ms;
    double token_ms;

    double ms(int64_t rows) const { return fixed_ms + rows * token_ms; }
};

inline bool verify_read_pays(int64_t rows, int segment, double verify_ms, PrefillCost prefill) {
    return rows > 0 && segment > 0 && verify_ms > 0.0 &&
           (1 + (rows - 1) / segment) * verify_ms <= prefill.ms(rows);
}

// Fit elapsed chunk time against its rows. An observed single width cannot distinguish
// fixed cost from marginal cost. Use the resident bandwidth floor to anchor that fit.
struct PrefillTiming {
    double rows = 0.0;
    double elapsed = 0.0;
    double row_variance = 0.0;
    double covariance = 0.0;

    void observe(double chunk_rows, double ms) {
        if (chunk_rows <= 0.0 || ms <= 0.0) return;
        const double weight = rows > 0.0 ? 0.125 : 1.0;
        const double dx = chunk_rows - rows;
        const double dy = ms - elapsed;
        row_variance = (1.0 - weight) * (row_variance + weight * dx * dx);
        covariance = (1.0 - weight) * (covariance + weight * dx * dy);
        rows += weight * dx;
        elapsed += weight * dy;
    }

    PrefillCost estimate(PrefillCost prior, double fixed_floor_ms = 0.0) const {
        if (rows == 0.0) return prior;
        // An affine model learned over very similar sizes should stay close to the physical slope.
        constexpr double grid_variance = 256.0 * 256.0;
        const double slope = (covariance + grid_variance * prior.token_ms) / (row_variance + grid_variance);
        if (fixed_floor_ms > 0.0) {
            const double fitted_fixed_ms = std::max(fixed_floor_ms, elapsed - rows * slope);
            const double confidence = row_variance / (row_variance + grid_variance);
            const double fixed_ms = std::lerp(prior.fixed_ms, fitted_fixed_ms, confidence);
            return {fixed_ms, elapsed > fixed_ms ? (elapsed - fixed_ms) / rows : prior.token_ms};
        }
        const double token_ms = std::clamp(slope, std::min(prior.token_ms, elapsed / rows), elapsed / rows);
        return {std::max(0.0, elapsed - rows * token_ms), token_ms};
    }
};

// A pause of duration t adds t/2 of mean wait to the arrivals during the pause. Their rate is
// slots/decode_ms. Include that accumulated wait and the request's own elapsed time per token.
inline double interleaved_prefill_price(int64_t rows, int active, double decode_ms, PrefillCost cost) {
    const double ms = cost.ms(rows);
    return ms * (1.0 + active * ms / (2.0 * decode_ms)) / rows;
}

template <class Price>
int64_t interleaved_prefill_rows(int64_t rows, int64_t cap, Price&& price) {
    int64_t best = 256;
    double best_price = INFINITY;
    for (int64_t chunk = 256; chunk <= cap && chunk - 256 < rows; chunk += 256) {
        const double candidate = price(std::min(rows, chunk));
        if (candidate < best_price) {
            best = chunk;
            best_price = candidate;
        }
    }
    return best;
}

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

}  // namespace basalt::models::qwen4exp::serve
