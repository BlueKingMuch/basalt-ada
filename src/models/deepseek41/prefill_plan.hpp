// src/models/deepseek41/prefill_plan.hpp - how big a prompt chunk the free device memory can carry, and when the
// compressed caches give memory back. Free of CUDA so a CPU test can drive it.
#pragma once

#include "models/deepseek41/context_policy.hpp"

#include "basalt/core/plan/multi_bus.hpp"
#include "basalt/prefill/peer_share.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace basalt::models::deepseek41::prefillp {

constexpr int kMaxChunk = 16384;
constexpr int kWideChunk = 32768;
constexpr int kSingleChunkMax = 65535;              // row grids have a 16-bit Y dimension
inline int single_chunk_cap(int n) {
    return n > kWideChunk && n <= kSingleChunkMax ? (n + 255) / 256 * 256 : 0;
}
constexpr int kHomeChunk = 8192;                   // the chunk a prompt keeps at the full context beside a tier's homes
constexpr int kMinChunk = 256;
constexpr int kGridChunk = 4096;                   // the canonical grid of a slot's prompt reads: its chunks end at multiples of it
constexpr uint64_t kMargin = 1ull << 30;           // left free after a long prompt's workspaces
constexpr uint64_t kShortMargin = 1ull << 28;      // ... and after a short one's, whose memory the tier plans for
constexpr uint64_t kVisionRoom = 3ull << 29;       // the image encoder's buffers, when the pack carries one
constexpr int64_t kKeepPositions = 32768;          // a new sequence keeps the caches of this many positions
constexpr uint64_t kTrimBytes = 256ull << 20;      // ... and gives back the rest only when it is at least this much
constexpr int64_t kStageRows = 16384;              // (token, slot) rows one expert launch handles
constexpr int kStageExperts = 32;                  // experts staged per launch, two launches in flight
constexpr int kEmbedRows = 512;                    // token embeddings a chunk stages in host RAM at a time
constexpr int kEngramRows = 2048;                  // tokens of Engram rows a chunk dequantizes in host RAM at a time
constexpr int kAheadSlots = 6;                     // staged groups of experts in flight in a long chunk
constexpr int kShareRows = 2048;                   // tokens of a chunk whose layers the CPU pool shares (its host buffers)
constexpr int kShortPrompt = 2048;                 // a prompt this short takes no staged groups and reads beside a tier's copies
constexpr int kShortChunk = 1024;                  // ... in chunks of this many tokens
constexpr double kPreRouteCycles = 4.3e6;           // main card SM-cycles a token takes in a layer before its routing (measured)

/// The first position that stops a read's rows short of the last layers. Each layer past `skip_layer` looks one window further
/// back through its own window rows, and every row reaches the compressed rows of `skip_layer` anyway.
inline int64_t far_below(int64_t stop, int n_layers, int skip_layer, int window) {
    return stop - (int64_t) (n_layers - skip_layer) * (window - 1) - window;
}
/// Rows from here on hold what a full read would at every layer's window, for any token from here on: the state is saved or
/// resumed only at a read's stop, and one window back from it at most.
inline int64_t whole_from(int64_t stop, int window) { return stop > window ? stop - window : 0; }
inline bool may_save(int64_t pos, int64_t whole) { return pos >= whole; }
/// `held`: the positions read. Forward and the start need nothing behind them.
inline bool may_resume(int64_t pos, int64_t held, int64_t whole) { return pos == 0 || pos >= held || pos >= whole; }

/// Sources are disjoint, including RAM copies currently promoted to the main card.
/// Rates are bytes/s, product rows/s and aggregate SM cycles/s.
struct Layer {
    int vram = 0, peer = 0, ram = 0, file = 0;
    double blob = 0, memory = 0, disk = 0, cpu = 0;
    /// The pool beyond `cpu`, its bytes a second in passes over blobs: the rows a pass covers (a job takes the longer
    /// of its pass and its rows' products; one row, each further one another pass, until the pool has shown more),
    /// and the share of a pass each expert staged beside the pool costs it.
    double cpu_pass_rows = 1, cpu_lost = 0;
    prefill::ShareRates gpu;
    double peer_mass = 0, ram_mass = 0, file_mass = 0;  // fractions of routes
    int reopening = 0;
    double reopening_mass = 0;
    std::vector<double> vram_p, ram_p, file_p;          // per-expert per-token route incidence
    std::vector<double> step_vram_p, step_ram_p;        // after finish_prompt reopens extension copies
};

/// The preceding chunk sampled file routes without promoting them into RAM. A step
/// gives back its workspace first, so price the same hottest pinned copies that
/// finish_prompt will put in the extension. Another chunk keeps those copies lent.
struct PromptRoutes {
    int main = 0, peer = 0, file = 0;
    std::vector<int> pinned;

    bool apply(Layer& l, int copies) {
        int host = 0;
        for (int h : pinned) host += h;
        const double total = main + peer + file + host;
        if (!total) return false;
        l.peer_mass = peer / total;
        l.file_mass = file / total;
        l.ram_mass = host / total;
        l.reopening = std::min(copies, (int) pinned.size());
        std::sort(pinned.rbegin(), pinned.rend());
        int moved = 0;
        for (int i = 0; i < l.reopening; ++i) moved += pinned[i];
        l.reopening_mass = moved / total;
        return true;
    }
};

/// The model sizes the prompt workspaces depend on.
struct Dims {
    std::vector<Layer> layers;
    int share_rows = 0;               // tokens of a chunk the CPU pool's buffers hold (0: no pool share)
    int cpu_job_rows = 1;             // rows one CPU job takes over its blob; an expert of more rows is several jobs
    int64_t n_embd = 0, n_used = 0, n_expert = 0, n_ff_exp = 0;
    int64_t hc_coef = 24, hc_splits = 8, engram_cols = 0;
    uint64_t expert_blob_bytes = 0;   // the largest expert
    uint64_t engram_row_bytes = 0;    // one token's raw Engram rows, staged for the card to expand
    uint64_t attn_fixed_bytes = 0, attn_token_bytes = 0;   // the batched attention's workspaces
};

inline double seconds(double work, double rate) { return rate > 0 ? work / rate : 0; }

/// Each expert can occur at most once per token. Price the union over tokens, separately
/// for each population so the cold tail does not inherit the frequency of a VRAM hit.
inline double distinct(int n, double routes, int tokens) {
    return n ? n * (1 - std::pow(1 - std::min(1.0, routes / n), tokens)) : 0;
}

inline double expected_distinct(const std::vector<double>& probs, int n, double routes, int tokens) {
    if (tokens <= 0 || n <= 0) return 0;
    if (probs.empty()) return distinct(n, routes, tokens);
    double sum = 0;
    for (double p : probs)
        if (p > 0) sum += 1.0 - std::pow(1.0 - std::min(1.0, p), tokens);
    return sum;
}

struct Cost {
    double routed = 0, ahead = 0;
    bool stream() const { return ahead < routed; }
};

/// What a layer's other experts ask of the producers that share its RAM experts.
struct Fixed {
    double main_blobs = 0, main_rows = 0;   ///< the main card's own experts and the file's: blobs it reads, rows it computes
    double file_blobs = 0;                  ///< of those, read from the file and staged over the main card's link
    double peer_rows = 0;                   ///< rows of the second card's own experts
    int64_t cpu_rows = 0;                   ///< rows the pool's buffers hold (0: the pool takes none)
    bool peer = false;                      ///< a second card shares the layer
};

/// The pool's time for an expert of `rows` rows of a layer, alone: its jobs of at most `job_rows` rows, each the longer
/// of a pass over the blob and its rows' products.
inline double pool_expert_ms(const Layer& l, int64_t rows, int job_rows) {
    if (l.cpu <= 0 || rows <= 0) return 0;
    const double pass = l.blob * 1e3 / l.cpu, covers = std::max(1.0, l.cpu_pass_rows);
    const auto job = [&](double r) { return pass * std::max(1.0, r / covers); };
    if (job_rows <= 0 || rows <= job_rows) return job((double) rows);
    return (double) (rows / job_rows) * job(job_rows) + (rows % job_rows ? job((double) (rows % job_rows)) : 0.0);
}

/// One layer's routed RAM experts over the main card's link, the second card's and the CPU pool, by what each takes
/// for them (core::plan::MultiBusEqualizer): a link by an expert's blob whatever its rows, the cards by the rows, the
/// pool by pool_expert_ms. The file experts of the layer are read while the others run, cross the main link behind them
/// and are computed there. The experts with the most rows go to the cards. The same split prices a chunk before it is
/// read (expected rows) and shares out a layer once it is routed (its rows).
struct RamShare {
    core::plan::MultiBusEqualizer solver;
    core::plan::MultiBusEqualizer::Peer peer;
    std::vector<double> pool_ms;

    const core::plan::MultiBusEqualizer::Plan& split(const Layer& l, double in_row, double out_row, int job_rows,
                                                     std::span<const int64_t> rows, const Fixed& f) {
        core::plan::MultiBusEqualizer::Window w;
        w.whole = true;
        w.blob_bytes = l.blob;
        w.link0_bytes_ms = l.gpu.link0 / 1e3;
        w.other_link0_ms = l.gpu.link0 > 0 ? f.file_blobs * l.blob * 1e3 / l.gpu.link0 : 0.0;
        w.vram0_bytes_ms = l.memory / 1e3;
        w.gpu0_rows_ms = l.gpu.rows0 / 1e3;
        w.resident_blobs = std::llround(f.main_blobs);
        w.resident_rows = std::llround(f.main_rows);
        w.in_row_bytes = in_row;
        w.out_row_bytes = out_row;
        if (f.peer && l.gpu.link1 > 0 && l.gpu.rows1 > 0) {
            peer = {};
            peer.link_bytes_ms = l.gpu.link1 / 1e3;
            peer.rows_ms = l.gpu.rows1 / 1e3;
            peer.resident_rows = std::llround(f.peer_rows);
            w.peers = std::span<const core::plan::MultiBusEqualizer::Peer>(&peer, 1);
        }
        pool_ms.clear();
        if (f.cpu_rows > 0 && l.cpu > 0) {
            w.cpu_blob_ms = l.blob * 1e3 / l.cpu;
            for (const int64_t r : rows) pool_ms.push_back(pool_expert_ms(l, r, job_rows));
            w.cpu_ms = pool_ms;
            w.max_cpu_rows = f.cpu_rows;
            w.displaced_share = l.cpu_lost;
        }
        if (f.file_blobs > 0 && l.disk > 0) {
            w.nvme_bytes = f.file_blobs * l.blob;
            w.nvme_bytes_ms = l.disk / 1e3;
        }
        return solver.solve(w, rows);
    }
};

/// The rows each RAM expert a chunk routes is expected to take, for the forecast's split: an expert more likely routed
/// than not at its expected rows, the unlikely ones' expected number at one row each.
inline void expected_rows(const std::vector<double>& probs, int n, double routes, int tokens, std::vector<int64_t>& rows) {
    rows.clear();
    if (tokens <= 0 || n <= 0) return;
    if (probs.empty()) {
        const int64_t count = std::llround(distinct(n, routes, tokens));
        if (count > 0) rows.assign((size_t) count, std::max<int64_t>(1, std::llround(tokens * routes / count)));
        return;
    }
    double rare = 0;
    for (double p : probs) {
        if (p <= 0) continue;
        const double q = std::min(1.0, p), routed = 1.0 - std::pow(1.0 - q, tokens);
        if (routed >= 0.5) rows.push_back(std::max<int64_t>(1, std::llround(tokens * q)));
        else rare += routed;
    }
    rows.insert(rows.end(), (size_t) std::llround(rare), 1);
}

inline Cost prompt_cost(const Dims& d, const int* layer_tokens, int layer_lo, int n_layers, int fallback_tokens = 0) {
    Cost cost;
    RamShare share;
    std::vector<int64_t> rows;
    const int end = std::min<int>((int) d.layers.size(), layer_lo + std::max(0, n_layers));
    for (int il = std::max(0, layer_lo); il < end; ++il) {
        const Layer& l = d.layers[(size_t) il];
        const int tokens = layer_tokens ? layer_tokens[il - layer_lo] : fallback_tokens;
        if (tokens <= 0) continue;
        const auto& g = l.gpu;
        const double k = (double) d.n_used, pairs = tokens * k;
        const double lead = seconds(tokens * kPreRouteCycles, g.sm_hz0);
        const double file = expected_distinct(l.file_p, l.file, k * l.file_mass, tokens);
        const double local = expected_distinct(l.vram_p, l.vram, k * std::max(0., 1 - l.ram_mass - l.file_mass - l.peer_mass), tokens);
        const double in = d.n_embd * 36. / 32, out = d.n_embd * 4.;
        // A routed batch shares the RAM experts it routes between the links and the pool as plan_share will (the same
        // split over the rows they are expected to take), reads its file experts meanwhile and stages them as they
        // land: behind the last read stands the copy of what landed with it, one expert where the link outruns the
        // file and a whole launch where it does not.
        {
            expected_rows(l.ram_p, l.ram, k * l.ram_mass, tokens, rows);
            Fixed f;
            f.main_blobs = local + file;
            f.main_rows = std::max(0., pairs * (1 - l.ram_mass - l.peer_mass));
            f.file_blobs = file;
            f.peer_rows = pairs * l.peer_mass;
            f.cpu_rows = tokens <= d.share_rows ? (int64_t) d.share_rows * d.n_used : 0;
            f.peer = true;
            const auto* plan = &share.split(l, in, out, d.cpu_job_rows, rows, f);
            if (!plan->feasible()) plan = &share.split(l, in, out, d.cpu_job_rows, {}, f);   // no priced path for them: unbounded
            const double tail = g.link0 > l.disk && l.disk > 0 ? 1 : kStageExperts;
            const double tail_h2d = seconds(std::min<double>(file, tail) * l.blob, g.link0);
            cost.routed += lead + std::max(plan->makespan_ms / 1e3, seconds(file * l.blob, l.disk) + tail_h2d);
        }
        // A stream stages every expert of the layer before its routing is known (the next layer's reads start under
        // this one's products), so the pool, which is shared out by rows, takes none of them.
        {
            const double files = l.file, host = l.ram;
            const double peer = pairs * l.peer_mass;
            const double ram_rows = std::max(0., pairs * l.ram_mass);
            const double each = host > 0 ? ram_rows / host : 0;
            const int taken = prefill::peer_take(g, std::vector<int64_t>((size_t) host, std::llround(each)),
                std::llround(pairs - peer - ram_rows), files * l.blob, std::llround(peer), l.blob, in, out, lead);
            const double far = peer + taken * each;
            const double peer_s = std::max(seconds(taken * l.blob + far * (in + out), g.link1), seconds(far, g.rows1));
            const double ram_s = seconds((host - taken) * l.blob + far * out, g.link0);
            const double h2d = seconds(files * l.blob, g.link0), disk = seconds(files * l.blob, l.disk);
            const double mmq = std::max(seconds(pairs - far, g.rows0),
                                        seconds((local + host - taken + files) * l.blob, l.memory));
            cost.ahead += std::max({lead + std::max(peer_s, mmq), disk, ram_s + h2d});
        }
    }
    return cost;
}

inline Cost prompt_cost(const Dims& d, int tokens) {
    return prompt_cost(d, nullptr, 0, (int) d.layers.size(), tokens);
}

/// Before the first timed window, use the actual links, the pool's share of misses and
/// the distinct reads of a window. A newly read file expert can serve later windows until
/// the RAM tier turns over. Count no reuse beyond the number of rows it can cover.
inline double step_window_seconds(const Dims& d, int width, int tokens) {
    double time = 0;
    for (const Layer& l : d.layers) {
        const double k = (double) d.n_used;
        const double host = l.ram_mass - l.reopening_mass;
        const auto& vp = !l.step_vram_p.empty() ? l.step_vram_p : l.vram_p;
        const auto& rp = !l.step_ram_p.empty() ? l.step_ram_p : l.ram_p;
        const double local = expected_distinct(vp, l.vram + l.reopening, k * std::max(0., 1 - host - l.peer_mass - l.file_mass), width);
        const double ram = expected_distinct(rp, l.ram - l.reopening, k * host, width);
        const double peer = width * k * l.peer_mass;
        const double traffic = k * (host + l.file_mass);
        const int span = traffic > 0 ? std::max(width, (int) std::min<double>(tokens, l.ram / traffic)) : width;
        const double file = expected_distinct(l.file_p, l.file, k * l.file_mass, span) * width / span;
        const double disk = seconds(file * l.blob, l.disk);
        const double pool = seconds((ram + file) * l.blob, l.cpu + l.gpu.link0 + l.gpu.link1);
        const double far = seconds(peer * d.n_embd * (4 + 36. / 32), l.gpu.link1);
        const double main = std::max(seconds(local * l.blob, l.memory), seconds(width * k - peer, l.gpu.rows0));
        time += seconds(width * kPreRouteCycles, l.gpu.sm_hz0) + std::max({disk, pool, far, main});
    }
    return time;
}

inline int short_capacity(int tokens) {
    int cap = kMinChunk;
    while (cap < std::min(tokens, kShortChunk)) cap *= 2;
    return cap;
}

struct PromptTimes {
    double step, chunk;
    bool prefer_step() const { return step <= chunk; }
};

inline PromptTimes prompt_times(const Dims& d, int tokens, int width, double measured_window_s, double restore_s) {
    const int eff_w = std::min(std::max(tokens, 1), width);
    const int windows = 1 + (tokens - 1) / width;
    double window = measured_window_s > 0 ? measured_window_s : step_window_seconds(d, eff_w, tokens);
    if (measured_window_s > 0 && eff_w < width) {
        const double full = step_window_seconds(d, width, width);
        if (full > 0) window = measured_window_s * (step_window_seconds(d, eff_w, tokens) / full);
    }
    const int cap = tokens <= kShortPrompt ? short_capacity(tokens) : kMaxChunk;
    const int passes = 1 + (tokens - 1) / cap;
    const Cost cost = prompt_cost(d, 1 + (tokens - 1) / passes);
    return {windows * window, passes * std::min(cost.routed, cost.ahead) + restore_s};
}

/// Device bytes that grow with the chunk: streams and scratch rows, router outputs, the expert inputs, the experts' rows
/// with their row map, the chunk's q8 input buffer, and the attention's positions and selected rows.
inline uint64_t per_token_bytes(const Dims& d) {
    const uint64_t n = (uint64_t) d.n_embd;
    // 11*n = x (4n) + kv_dev/x2/attn/moe (5n) + cur/sh (1n) + normed/sum (1n), matching prefill.cpp's aliased scratch.
    return 4 * (11 * n + (uint64_t) d.hc_coef * 3 + (uint64_t) d.n_expert + 16 + (uint64_t) d.engram_cols +
                (uint64_t) d.n_used * (n + 2) + (uint64_t) d.hc_splits * (uint64_t) (d.hc_coef + 1)) +
           n * 36 / 32 + d.attn_token_bytes + d.engram_row_bytes;
}

/// (token, slot) rows one expert launch of a chunk handles.
inline int64_t stage_rows(int64_t n_used, int chunk) {
    const int64_t rows = (int64_t) chunk * n_used, least = (int64_t) kMinChunk * n_used;
    const int64_t capacity = std::max<int64_t>(kStageRows, chunk);
    return rows < least ? least : rows > capacity ? capacity : rows;
}

/// Device bytes that do not: the expert launch buffers and the staged blobs, the attention's sub-chunk buffers.
inline uint64_t fixed_bytes(const Dims& d, int chunk) {
    const uint64_t R = (uint64_t) stage_rows(d.n_used, chunk);
    const uint64_t q8 = (uint64_t) d.n_embd * R * 36 / 32 + (uint64_t) d.n_ff_exp * R * 36 / 32;
    return q8 + R * (uint64_t) d.n_ff_exp * 8 + 2 * (d.expert_blob_bytes * kStageExperts + R * 4) + d.attn_fixed_bytes;
}

inline uint64_t workspace_bytes(const Dims& d, int chunk) { return fixed_bytes(d, chunk) + per_token_bytes(d) * (uint64_t) chunk; }

/// Device bytes of the long chunks' staged groups of experts, ahead of their products.
inline uint64_t ahead_bytes(const Dims& d) { return kAheadSlots * d.expert_blob_bytes * kStageExperts; }

struct Fit {
    int chunk = 0;       ///< tokens per chunk; 0 when even the least does not fit
    std::string error;
};

/// What a chunk of `chunk` tokens takes on the device for a prompt of `tokens`: its workspaces and, in a long one, the staged groups.
inline uint64_t chunk_bytes(const Dims& d, int chunk, int tokens) {
    return workspace_bytes(d, chunk) + (prompt_cost(d, std::min(chunk, tokens)).stream() ? ahead_bytes(d) : 0);
}

/// The compact path keeps the residual in place and reuses one Engram piece.
inline uint64_t compact_saving(const Dims& d, int chunk) {
    if (chunk <= kEngramRows) return 0;
    return sizeof(float) * (4 * (uint64_t)d.n_embd * chunk
         + (5 * (uint64_t)d.n_embd + (uint64_t)std::max<int64_t>(d.engram_cols, 1))
           * (chunk - kEngramRows));
}

/// The extra-wide path also shares the projection temporary between non-overlapping uses.
inline uint64_t single_chunk_bytes(const Dims& d, int cap, int tokens) {
    return chunk_bytes(d, cap, tokens) - compact_saving(d, cap)
           - 3 * sizeof(float) * (uint64_t)d.n_embd * cap;
}

/// The largest chunk a prompt of `tokens` can use (halving from `max_chunk`, never below `min_chunk`) that leaves `margin` free.
inline Fit plan_chunk(const Dims& d, uint64_t free_bytes, uint64_t margin, int tokens, int max_chunk = kMaxChunk, int min_chunk = kMinChunk) {
    Fit f;
    for (int c = max_chunk; c >= min_chunk; c /= 2) {
        if (c / 2 >= tokens && c / 2 >= min_chunk) continue;   // half of it holds the prompt
        if (chunk_bytes(d, c, tokens) + margin <= free_bytes) {
            f.chunk = c;
            return f;
        }
    }
    f.error = "not enough free device memory to read this prompt: " + std::to_string(free_bytes >> 20) +
              " MiB free, the prompt workspaces need " + std::to_string((chunk_bytes(d, min_chunk, tokens) + margin) >> 20) +
              " MiB at the smallest chunk (a smaller --max-context or a smaller expert tier leaves more)";
    return f;
}

constexpr int kCapStep = 256;   // a planned capacity is a multiple of this many tokens

/// A capacity holding an even share of a prompt of `tokens` over `passes` passes.
inline int even_cap(int tokens, int passes) {
    const int share = (tokens + passes - 1) / passes;
    return std::max(kMinChunk, (share + kCapStep - 1) / kCapStep * kCapStep);
}

/// The capacity for a prompt of `tokens` that reads it in the fewest passes the free memory allows: the largest multiple
/// of kCapStep up to `max_cap` whose workspaces leave `margin` free sets the number of passes, then the capacity shrinks
/// to an even share of the prompt. Every pass reads each expert it routes to once, however many tokens it carries, so
/// fewer and equal passes read less than full chunks and a short remainder.
inline Fit plan_even_chunk(const Dims& d, uint64_t free_bytes, uint64_t margin, int tokens, int max_cap = kWideChunk) {
    Fit f;
    const auto fits = [&](int c) { return chunk_bytes(d, c, tokens) + margin <= free_bytes; };
    if (tokens < 1 || !fits(kMinChunk)) {
        f.error = "not enough free device memory to read this prompt: " + std::to_string(free_bytes >> 20) +
                  " MiB free, the prompt workspaces need " + std::to_string((chunk_bytes(d, kMinChunk, tokens) + margin) >> 20) +
                  " MiB at the smallest chunk (a smaller --max-context or a smaller expert tier leaves more)";
        return f;
    }
    // the largest fitting multiple of kCapStep in [kMinChunk, hi]: the workspaces grow with the capacity
    const int hi = std::max(kMinChunk, std::min(max_cap / kCapStep * kCapStep, even_cap(tokens, 1)));
    int lo = kMinChunk / kCapStep, up = hi / kCapStep;
    if (fits(up * kCapStep)) lo = up;
    while (up - lo > 1) {   // fits(lo), !fits(up)
        const int m = (lo + up) / 2;
        if (fits(m * kCapStep)) lo = m;
        else up = m;
    }
    const int largest = lo * kCapStep;
    f.chunk = even_cap(tokens, (tokens + largest - 1) / largest);
    return f;
}

/// The capacity one pass more takes, when the workspaces of `cap` did not fit after all.
inline int next_even_cap(int tokens, int cap) {
    const int passes = (tokens + cap - 1) / cap + 1;
    const int next = even_cap(tokens, passes);
    return next < cap ? next : cap - kCapStep;
}

/// Positions the caches keep when a new sequence starts with `backed` positions mapped: all of them when giving the
/// rest back would free little, else `kKeepPositions`.
inline int64_t keep_positions(int64_t backed, const std::vector<int>& ratios, CacheFormat f) {
    if (backed <= kKeepPositions) return backed;
    return ctxp::cache_bytes(backed, ratios, f) - ctxp::cache_bytes(kKeepPositions, ratios, f) >= kTrimBytes ? kKeepPositions : backed;
}

/// Indices into `layers` of the Engram layers a chunk running layers 0..n_run-1 applies, in layer order.
/// Picture rows (`picture_rows == true`) skip Engram completely, so none are staged or timed.
inline std::vector<size_t> engram_layer_order(const std::vector<int>& layers, int n_run, bool picture_rows) {
    std::vector<size_t> order;
    if (picture_rows) return order;
    for (size_t k = 0; k < layers.size(); ++k)
        if (layers[k] >= 0 && layers[k] < n_run) order.push_back(k);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return layers[a] < layers[b]; });
    return order;
}

}  // namespace basalt::models::deepseek41::prefillp
