// include/basalt/core/moe/loan_plan.hpp - the residency-table side of a prompt loan from an expert cache.
//
// A prompt read can lay its buffers in the tail of an expert cache, in whole slots. A loan that does not cover the next
// one gives back the entries the next loan leaves alone and keeps the rest; before a loan (or the KV) takes the cache's
// last slots, the experts there the decoding slots routed lately trade places with less-routed ones below. A slot a
// loan still holds has the prompt path's buffers in it, not its expert, so a trade never reads it: that expert comes
// from its RAM copy. Plain tables in, decisions out; no engine state.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::core::moe {

/// A residency-table entry the prompt path borrowed: (layer * n_expert + expert, cache slot).
using LentEntry = std::pair<int32_t, int32_t>;

/// A loan that does not cover the next one, laid out from slot `first`: `again` holds the entries the next loan takes
/// again (their slots still hold the prompt path's buffers), `back` the ones it gives back (refilled now).
struct LoanSplit {
    std::vector<LentEntry> again, back;
};
LoanSplit split_loan(const std::vector<LentEntry>& lent, int64_t first);

/// One trade before a loan or the KV takes the cache's slots from `first` on: `hot`, an expert there that the decoding
/// slots routed lately, takes slot `to` below `first` from `cold`, a less-routed expert of its layer with a RAM copy,
/// which takes `hot`'s slot `from`.  `from_ram`: `from` holds no expert (a loan still out laid its buffers there), so
/// `hot`'s bytes come from its RAM copy.
struct RoutedTrade {
    int32_t hot = 0, cold = 0, from = 0, to = 0;
    bool from_ram = false;
};

/// The trades of one layer of `n` experts: `use` their recent routing, `slot` their cache slots (negative: none),
/// `in_ram` whether each has a RAM copy, `lent_out` (null: none) whether each one's slot belongs to a loan still out.
/// The routed experts from `first` on (one whose slot is lent out only with a RAM copy) trade, most-routed first, with
/// the least-routed RAM-backed experts below `first` while the hot one is routed more.  Appends to `out`; returns the
/// routed experts from `first` on.
int64_t plan_routed_trades(const float* use, const int32_t* slot, const uint8_t* in_ram, const uint8_t* lent_out,
                           int32_t n, int64_t first, std::vector<RoutedTrade>& out);

/// Only RAM-backed slots and candidates have a nonzero byte class. Select strictly hotter replacements, preserving the
/// original ordering of slots.
std::vector<LentEntry> guided_refill(const std::vector<LentEntry>& lent, const std::vector<int32_t>& original,
                                     const std::vector<uint64_t>& bytes, const std::vector<uint32_t>& counts,
                                     int64_t prompt_tokens, const std::vector<float>& usage, int64_t experts, int64_t top_k);

/// Whether a prompt read beside decoding slots can lay its buffers in memory of its own instead of lending cache
/// slots: `need` bytes must fit in the card's free memory with `reserve` bytes left free after it.  Then no expert
/// leaves the cache for the read, and the decoding slots compute every expert where they did before it.
bool own_buffers_fit(uint64_t free_bytes, uint64_t reserve_bytes, uint64_t need_bytes);

/// The prompt path reads chunks of whole steps of this many tokens.
inline constexpr int64_t kChunkGrid = 256;

/// How many of a cache's last slots `need` bytes take. With sized slots (`offsets[s]`: where slot s starts, `bytes`: the
/// end of the `slots` usable now) from the end until the tail holds `need`, else in whole blobs of `blob` bytes. More
/// than `slots` when the cache cannot hold `need`.
int64_t cache_slots_for(uint64_t need, int64_t slots, int64_t bytes, const uint64_t* offsets, uint64_t blob);

/// One card's chunk request rounded up to the chunk grid, capped at `max_chunk`.
int64_t request_chunk(int64_t tokens, int64_t max_chunk);

/// The largest multiple of the chunk grid in [0, ceiling] that `ok` accepts.  `ok` is monotone: false once too large.
template <class Ok>
int64_t biggest_chunk(int64_t ceiling, Ok&& ok) {
    if (ceiling < kChunkGrid) return 0;
    int64_t lo = 1, hi = ceiling / kChunkGrid, best = 0;   // n = T / grid, and ok() is monotone in n
    while (lo <= hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (ok(mid * kChunkGrid)) { best = mid * kChunkGrid; lo = mid + 1; } else hi = mid - 1;
    }
    return best;
}

}  // namespace basalt::core::moe
