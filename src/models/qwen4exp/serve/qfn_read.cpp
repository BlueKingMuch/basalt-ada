// src/models/qwen4exp/serve/qfn_read.cpp - how Flash-Next lends the prompt path its buffers: slots of the expert cache, or
// memory of its own, and gives them back.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_read.hpp"

namespace basalt::models::qwen4exp::serve {

namespace {
// The ring depth of a read laid out for an idle card: deeper than any chunk needs, so the layout takes its own.
constexpr int kFullRing = 1 << 20;
}  // namespace

// the batched path's slots are lent just before its first run and given back (refilled) before a window
// reads - so the windows always see the whole expert cache - or once the prompt is read
// Every participant gives its loan back here: the rows it lent are refilled into the same slots from the
// arena, the residency table is restored, and one upload puts it on every device.  A stage refills through
// its own cache and its own device - a slot refilled into the wrong cache would leave that stage's cache
// holding an expert it does not own, which is silent and produces plausible tokens.
// (split in two halves so a layer split can queue every stage's copies before it waits for any)
bool QfnRead::refill_issue(PfPart& p, std::string& e, bool assign) {
    const basalt::core::OnDevice on(p.dev);
    for (const auto& [i, slot] : p.lent) {   // queued, one wait
        const uint8_t* b = rt_.srcp->blob(i / rt_.g.n_expert, i % rt_.g.n_expert);
        const int64_t nb = (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(i / rt_.g.n_expert);
        if (b == nullptr || !(p.cache->fill_slot_queued(slot, b, e, nb)))
            return false;
        if (assign) rt_.host_res[(size_t) i] = slot;
    }
    return true;
}

bool QfnRead::refill_wait(PfPart& p, std::string& e) {
    const basalt::core::OnDevice on(p.dev);
    if (!p.cache->sync_queued(e)) return false;
    p.lent.clear();
    p.lent_chunk = 0;
    return true;
}

bool QfnRead::refill_one(PfPart& p, std::string& e) {
    if (p.lent.empty()) return true;
    if (ov_copied) {
        for (const auto& [i, slot] : p.lent) rt_.host_res[(size_t) i] = slot;
        p.lent.clear();
        p.lent_chunk = 0;
        ov_copied = false;
        return true;
    }
    return refill_issue(p, e) && refill_wait(p, e);
}

// the memory a read beside the decoding slots holds its buffers in, given back: Prefill exposes no wait for the
// prompt path's streams of its own, and another stream (a draft layer's K/V work during the read) may still read
// rows from the region
void QfnRead::free_own(PfPart& p) {
    if (p.own == nullptr) return;
    const basalt::core::OnDevice on(p.dev);
    (void) cudaDeviceSynchronize();
    (void) cudaFree(p.own);
    p.own = nullptr;
    p.own_bytes = 0;
    p.own_now = false;
    p.first_now = -1;   // laid out again at the next loan
}

// with several stages every stage's copies go out first (each card on its own link), then each is waited
// for - the same copies into the same slots, so the same cache; one stage: refill_one exactly.
bool QfnRead::refill(std::string& e) {
    const auto start = Clock::now();
    const bool copied = ov_copied;
    uint64_t bytes = 0;
    int64_t n_lent = 0, n_parts = 0;
    for (PfPart& p : rt_.pf_parts)
        if (!p.lent.empty()) {
            n_lent += (int64_t) p.lent.size();
            ++n_parts;
            for (const auto& entry : p.lent)
                bytes += basalt::kernels::cpu::expert_layout().blob_bytes(entry.first / rt_.g.n_expert);
        }
    if (n_parts > 1) {
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_issue(p, e)) return false;
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_wait(p, e)) return false;
    } else {
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_one(p, e)) return false;
    }
    if (n_parts > 0) {
        rt_.res_upload();
        refill_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (bytes > 0 && !copied) {
            const double rate = refill_ms / bytes;
            rt_.refill_ms_per_byte_ = rt_.refill_ms_per_byte_ > 0.0 ? (rt_.refill_ms_per_byte_ + rate) / 2.0 : rate;
        }
        basalt::log::info("basalt resource", "prefill refill experts=%lld bytes=%llu ms=%.3f",
                          (long long) n_lent, (unsigned long long) (copied ? 0 : bytes), refill_ms);
    }
    ov_copied = false;
    return true;
}

double QfnEngine::prefill_copy_ms(int64_t rows, int64_t end) {
    auto& p = pf_parts[0];
    const basalt::core::OnDevice on(p.dev);
    const int64_t chunk = serve_loans::request_chunk(rows, read_cap());
    const uint64_t need = basalt::prefill::Prefill::bytes_needed(g, *p.ses, chunk, end, 1);
    size_t free = 0, total = 0;
    if (p.own_bytes >= need) return 0.0;
    if (basalt::core::gpu_mem_info(&free, &total) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0.0;
    }
    const uint64_t floor = ((uint64_t) std::max<int64_t>(0, o.vram_reserve_mib) << 20) + (128ull << 20);
    const auto clock = prefill_clock_floor();
    if (own_buffers_fit(free + p.own_bytes + (clock > 0 ? prefill_clock_bytes(clock) : 0), floor, need)) return 0.0;
    return prefill_refill_ms(need);
}

int64_t QfnEngine::prefill_read_cap(int64_t rows, int64_t pos, bool interleaved) {
    const int64_t cap = read_cap();
    if (!interleaved) return cap;
    if (basalt::core::exp_flag("b7b_legacy_prefill", 0) != 0) return std::min<int64_t>(cap, 1024);
    if (!online_prefill()) return cap;
    prepare_prefill_rates();
    const auto cost = prefill_cost(pos == 0 ? PrefillRead::Cold : PrefillRead::Interleaved);
    const int active = std::clamp(slots_running_, 1, (int) decode_step_ms_.size() - 1);
    const double decode_ms = std::max(step_ms(active), verify_read_ms(false) / S);
    // Resident decode is closed-loop: pending tokens do not arrive at the one-window rate during a pause.
    // Price the delay relative to the shortest remaining decode, shared among the active requests.
    const double pause_ms = every_expert_vram()
                                ? decode_ms * std::max(1.0, (double) prefill_decode_remaining_ / active)
                                : decode_ms;
    if (pf_parts.size() != 1 || pf_parts[0].first < 0)
        return interleaved_prefill_rows(rows, cap, [&](int64_t chunk) {
            return interleaved_prefill_price(chunk, active, pause_ms, cost);
        });

    auto& p = pf_parts[0];
    const basalt::core::OnDevice on(p.dev);
    size_t free = 0, total = 0;
    if (basalt::core::gpu_mem_info(&free, &total) != cudaSuccess) (void) cudaGetLastError();
    const uint64_t floor = ((uint64_t) std::max<int64_t>(0, o.vram_reserve_mib) << 20) + (128ull << 20);
    const auto clock = prefill_clock_floor();
    const uint64_t free_room = free + p.own_bytes + (clock > 0 ? prefill_clock_bytes(clock) : 0);
    int64_t first = p.first;
    if (src.complement_ready())
        first = std::max(first, xcache.full_slots() - src.resident_lent_slots());
    const uint64_t loan_room = first < p.cache->slots() ? part_bytes(p, (int32_t) first) : 0;
    basalt::prefill::Prefill::set_ring_depth(kRingDecoding);
    const auto chunk = interleaved_prefill_rows(rows, cap, [&](int64_t chunk_rows) {
        const auto padded = serve_loans::request_chunk(chunk_rows, cap);
        const auto need = basalt::prefill::Prefill::bytes_needed(g, *p.ses, padded,
                                                                 pos < 0 ? 0 : pos + chunk_rows, 1);
        auto priced = cost;
        if (p.own_bytes < need && !own_buffers_fit(free_room, floor, need)) {
            if (need > loan_room) return INFINITY * 1.0;
            // A transient loan is restored before the next decode round. Charge its refill and
            // price recently routed experts in the loan tail at the measured cost of a miss.
            const auto first_loan = p.cache->slots() - serve_loans::cache_slots_for(*p.cache, need);
            double hits = 0.0;
            for (size_t j = 0; j < host_res.size() && j < decode_usage_.size(); ++j)
                if (host_res[j] >= first_loan) hits += decode_usage_[j];
            priced.fixed_ms += prefill_refill_ms(need) + hits * miss_ms_;
        }
        return interleaved_prefill_price(chunk_rows, active, pause_ms, priced);
    });
    basalt::prefill::Prefill::set_ring_depth(kFullRing);
    basalt::log::info("basalt resource", "prefill plan pos=%lld remaining=%lld active=%d chunk=%lld fixed_ms=%.3f token_ms=%.6f verify_ms=%.3f",
                      (long long) pos, (long long) rows, active, (long long) chunk,
                      cost.fixed_ms, cost.token_ms, verify_read_ms(false));
    return chunk;
}

// What a read of `tokens` tokens on an idle card lacks for buffers of its own (lend's own-memory test, its chunk at the
// full ring depth): the free memory it wants beyond what the card has.  0 where lend would not take memory of its own.
uint64_t QfnEngine::read_room_wanted(int slot, int64_t tokens, bool window_eligible, uint64_t* loan_cost_bytes) {
    if (loan_cost_bytes != nullptr) *loan_cost_bytes = (std::numeric_limits<uint64_t>::max)();
    if (tokens <= 0 || pf_parts.size() != 1 || !stages.empty() || pf_parts[0].first < 0) return 0;
    static const bool keep_loan = basalt::core::exp_flag("beside_loan", 0) == 1;
    if (keep_loan) return 0;
    PfPart& p = pf_parts[0];
    if (window_eligible && o.short_read < 0 && auto_short_read(-1, tokens, slot_state(slot).gdn_tier2)) return 0;
    if (window_eligible && o.short_read > 0) {
        if (tokens <= o.short_read) return 0;
        if (tokens <= 512 && p.own == nullptr && !ss.ple.ready() && !src.complement_ready()) return 0;
    }
    const int64_t cap = prefill_read_cap(tokens, -1, slots_running_ > 0);
    const basalt::core::OnDevice on(p.dev);
    const bool thin_ring = slots_running_ > 0 || (xcache.full_slots() > 0 && xcache.slots() == xcache.full_slots());
    basalt::prefill::Prefill::set_ring_depth(thin_ring ? kRingDecoding : kFullRing);
    struct RingReset { ~RingReset() { basalt::prefill::Prefill::set_ring_depth(kFullRing); } } ring_reset;
    const int64_t want = serve_loans::one_card_chunks(tokens, cap, true, o.prefill_auto_fit).first;
    const uint64_t need = want > 0 ? basalt::prefill::Prefill::bytes_needed(g, *p.ses, want) : 0;
    if (need == 0 || p.own_bytes >= need) return 0;
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    // the held region goes back before a bigger one is taken (lend), so its bytes count as free
    const uint64_t free_now = (uint64_t) free_b + (p.own != nullptr ? p.own_bytes : 0);
    const uint64_t floor = ((uint64_t) std::max<int64_t>(0, o.vram_reserve_mib) << 20) + (128ull << 20);
    if (own_buffers_fit(free_now, floor, need)) return 0;
    if (loan_cost_bytes != nullptr && src.complement_ready()) {
        const int64_t ram_lent_avail =
            std::max<int64_t>(0, src.resident_lent_slots() - (xcache.full_slots() - xcache.slots()));
        if (part_slots(p, want) <= ram_lent_avail) {
            const uint64_t n_chunks = (uint64_t) std::max<int64_t>(1, (tokens + want - 1) / want);
            const uint64_t umax = (std::numeric_limits<uint64_t>::max)();
            *loan_cost_bytes = need <= umax / n_chunks ? need * n_chunks : umax;
        }
    }
    return floor + need - std::min<uint64_t>(free_now, floor + need);
}

// lend the slots `tokens` batched prompt tokens need: the prompt path's buffers for min(chunk, tokens
// rounded up to 256), laid out in the last of the slots it may borrow - per participant, out of that
// participant's own cache, and marking only that participant's own layers
// `chunk` > 0: that chunk (a split read's), its first one `head` tokens (0: none)
bool QfnRead::lend(int64_t tokens, std::string& e, int64_t chunk, int64_t head, int64_t pos0, int64_t pos_end) {
    // whether the slots decode while this part is read: it decides the layout, and read_part() reads the part alone
    // when it is false.  On a layer split the read is always exclusive so the windows wait and the loan sizes as on
    // an idle engine.
    beside_ = false;   // a read owns the card: the slots wait for it (the shared engine reads one prompt at a time)
    if (rt_.pf_parts.empty()) return true;                     // its own buffers: nothing to lend
    // the ring depth this read's layout uses; every size computed below (and the layout) follows it, and
    // the full depth is restored on the way out for the sizing done elsewhere
    const bool all_resident = rt_.xcache.full_slots() > 0 && rt_.xcache.slots() == rt_.xcache.full_slots();
    const bool thin_ring = beside_ || rt_.slots_running_ > 0 || all_resident;
    basalt::prefill::Prefill::set_ring_depth(thin_ring ? rt_.kRingDecoding : kFullRing);
    struct RingReset { ~RingReset() { basalt::prefill::Prefill::set_ring_depth(kFullRing); } } ring_reset;
    // what this segment needs, capped by the configured chunk: a request lends only what its own
    // prompt needs, so a large chunk costs a short prompt nothing
    // A bare `auto` reads a prompt in equal chunks of at most this many tokens: past a few thousand tokens
    // a chunk's cost per token stops falling (its experts stream once whatever its size) and then rises
    // with the chunk, so the rule is the fewest equal parts of at most this size, never a small tail.
    // `auto:N` and a fixed N keep the operator's number.  (Chunking changes the GEMM tiles and so the rounding of
    // a prompt's K/V; the answers can differ from another chunking by greedy near-ties.)
    int64_t cap = rt_.read_cap();
    if (rt_.read_others_ && basalt::core::exp_flag("b7b_legacy_prefill", 0) != 0) cap = std::min<int64_t>(cap, 1024);
    // Loan limits beside decoding slots: the loan stays within kLendCapDecoding slots (they keep their experts in
    // the cache) and takes only slots whose expert has a RAM copy (a lent slot is refilled from RAM, never read
    // from the file, while the slots decode).  A read that runs alone, on an idle engine or while the slots wait
    // for it, lends as an idle engine does and may refill lent slots from the file: a chunk cut to the RAM copies
    // (few when RAM is short or the KV has taken the cache's tail) would stream the experts again every few
    // hundred tokens, and the waiting slots would wait for all of it.  A loan under kBesideChunkFloor is not worth
    // sharing the card for: the part reads alone, below.
    int64_t loan_lim = std::numeric_limits<int64_t>::max();
    if (beside_) {
        loan_lim = rt_.kLendCapDecoding;
        // the RAM-backed slots are the cache's last ones: those still live after the KV took its share
        if (rt_.src.complement_ready())
            loan_lim = std::min<int64_t>(loan_lim, std::max<int64_t>(0, rt_.src.resident_lent_slots() -
                                                                         (rt_.xcache.full_slots() - rt_.xcache.slots())));
    }
    if (loan_lim != std::numeric_limits<int64_t>::max() && !rt_.pf_parts.empty() && rt_.pf_parts[0].first >= 0) {
        // the loan must hold a chunk worth sharing the card: one under the floor streams a chunk's experts again for
        // fewer tokens than the slots' windows cost, so the part reads alone then, in the full ring, and they wait
        beside_ = rt_.part_slots(rt_.pf_parts[0], rt_.kBesideChunkFloor) <= loan_lim;
        if (beside_) {
            const int64_t lc = std::max<int64_t>(256, engine_local::biggest_chunk(cap, [&](int64_t t) {
                return rt_.part_slots(rt_.pf_parts[0], t) <= loan_lim;
            }));
            cap = std::min(cap, lc);
        } else {
            basalt::prefill::Prefill::set_ring_depth((rt_.slots_running_ > 0 || all_resident) ? rt_.kRingDecoding : kFullRing);
        }
    }
    auto [want_full, head_tok] = serve_loans::one_card_chunks(tokens, cap, !beside_ && rt_.stages.empty(),
                                                           rt_.o.prefill_auto_fit);
    // When external PLE runs in Direct NVMe mode on an `auto` read, start with a compact Chunk 0 so Layer 1's initial
    // cold O_DIRECT wait shrinks while subsequent chunks overlap 100% of their SSD gathers behind GPU compute.
    // Gated strictly on PleIo::Direct so RAM-backed PLE never splits a prompt unnecessarily, and only allows adding an
    // extra chunk (`!compact_in_base`) when every expert is resident in local VRAM (hybrid RAM/SSD tiers stream
    // offloaded experts once per chunk, so adding a chunk there costs far more than the Layer-1 PLE wait).
    const bool ple_direct = rt_.ss.ple.ready() && rt_.ss.ple.table != nullptr &&
                            rt_.ss.ple.table->mode() == basalt::kernels::PleIo::Direct;
    const bool every_expert_vram = rt_.g.n_layers > 0 && rt_.g.n_expert > 0 &&
                                   rt_.xcache.slots() >= rt_.g.n_layers * rt_.g.n_expert;
    if (!beside_ && rt_.stages.empty() && rt_.o.prefill_auto_fit && ple_direct && tokens >= 6144 && head_tok == 0) {
        const int64_t base_chunks = (tokens + cap - 1) / cap;
        const int64_t min_head = ((tokens - (base_chunks - 1) * cap + 255) / 256) * 256;
        const bool compact_in_base = base_chunks >= 2 && min_head <= 4096;
        if (every_expert_vram || base_chunks >= 2) {
            const int64_t ple_head = (compact_in_base || !every_expert_vram)
                                         ? std::min(cap, std::max<int64_t>(2048, min_head))
                                         : 2048;
            const int64_t rem = tokens - ple_head;
            const int64_t rem_parts = (compact_in_base || !every_expert_vram)
                                          ? (base_chunks - 1)
                                          : std::max<int64_t>(1, (rem + cap - 1) / cap);
            const int64_t body = serve_loans::request_chunk((rem + rem_parts - 1) / rem_parts, cap);
            if (ple_head < body) {
                want_full = body;
                head_tok = ple_head;
            }
        }
    }
    // a chunk the read must have: a split read's, or the one the read this continues had (if it fits)
    const int64_t fixed_chunk = chunk > 0 ? chunk : (resumed_chunk > 0 && resumed_chunk <= cap) ? resumed_chunk : 0;
    if (fixed_chunk > 0) {
        want_full = fixed_chunk;
        head_tok = chunk > 0 ? head : 0;
    }
    rt_.sp.set_head_chunk(head_tok);
    int64_t want = want_full;
    if (want <= 0) {
        e = "prefill: cannot lend buffers for an empty request segment";
        return false;
    }
    bool any = false;
    int ring_now = (int) basalt::prefill::Prefill::ring_slots_for(want);
    const int64_t kv_cells_end = pos_end > 0 ? pos_end : 0;
    const bool kv_la_on = basalt::core::exp_flag("kv_lookahead", 1.0) != 0.0;
    // Use 2 stages only when lookahead is enabled and at least one chunk of the read has p0 > 0
    // (pos0 > 0, or a multi-chunk cold read whose later chunks have p0 > 0); single-chunk cold reads
    // at pos0 == 0 copy 0 historical KV blocks and save one stage of VRAM with 1 stage.
    auto kv_stages_for = [&](int64_t cur_want, int64_t cur_head) -> int {
        if (!kv_la_on) return 1;
        if (pos0 < 0) return 2;
        const bool multi_chunk = (cur_head > 0 && tokens > cur_head) || (cur_want > 0 && tokens > cur_want);
        return (pos0 > 0 || multi_chunk) ? 2 : 1;
    };
    auto kv_layout_ok = [&](const PfPart& p, int64_t cells_end, int want_st) -> bool {
        if (p.ses == nullptr || p.ses->qsa_states == nullptr) return true;
        const basalt::core::QsaState& q0 = p.ses->qsa_states[p.ses->qsa_primary()];
        if (q0.kv_mode != 1) return true;
        const int64_t ps = std::max<int64_t>(1, basalt::kernels::qsa_real_shapes().page_size);
        const int64_t max_cells = q0.n_pages * ps;
        const int64_t need_cells = cells_end > 0
                                       ? std::clamp<int64_t>(((cells_end + ps - 1) / ps) * ps, ps, max_cells)
                                       : max_cells;
        return p.sp->kv_stage_cells() >= need_cells && p.sp->kv_stage_count() == want_st;
    };
    // `--exp beside_loan=1`: a read beside the decoding slots lends cache slots even when the card has room for its
    // buffers of its own, so the two ways are measured on one binary
    static const bool keep_loan = basalt::core::exp_flag("beside_loan", 0) == 1;
    for (PfPart& p : rt_.pf_parts) {
        if (p.first < 0) continue;
        // A read lends nothing when the card has room for its buffers of its own: its layout then sits outside the
        // cache, so no expert leaves its slot, nothing is refilled after the prompt and every window computes it
        // where it lies.  (The loan's guard, `move_routed_below`, needs the adaptive tier's usage table, which does not exist
        // when every expert is resident - the same case in which the card has room.)  One prompt path only: with
        // stages the read is exclusive and lends as idle.
        if (!keep_loan && (beside_ || rt_.stages.empty()) && rt_.pf_parts.size() == 1) {
            const basalt::core::OnDevice on_own(p.dev);
            const int want_kv_st = kv_stages_for(want, head_tok);
            // the exact bytes of this chunk's layout at the ring depth set above (`part_slots` rounds them to slots)
            const uint64_t need = basalt::prefill::Prefill::bytes_needed(rt_.g, *p.ses, want, kv_cells_end, want_kv_st);
            size_t free_b = 0, total_b = 0;        // the free memory the fit test read; 0 when it did not read it
            bool mem_read = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
            if (!mem_read) (void) cudaGetLastError();   // a refused read of the free memory: this code's own error
            const uint64_t reserve = (uint64_t) std::max<int64_t>(0, rt_.o.vram_reserve_mib) << 20;
            // the headroom the slots' cells and any other allocation need while the read runs
            const uint64_t own_floor = reserve + (beside_ ? (256ull << 20) : (128ull << 20));
            if (rt_.read_others_ && rt_.online_prefill() && mem_read && p.lent.empty() && p.own_bytes < need &&
                !own_buffers_fit(free_b + p.own_bytes, own_floor, need)) {
                const uint64_t shortfall = own_floor + need - (free_b + p.own_bytes);
                if (!rt_.reclaim_prefill_clock(shortfall, e)) return false;
                mem_read = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
                if (!mem_read) (void) cudaGetLastError();
            }
            // Check `want` first; if it does not fit, try 1 KV stage before halving down to >= 512 (rounded to 256)
            // so the read stays in memory of its own rather than borrowing/evicting resident expert cache slots (`p.lent`).
            int64_t try_want = want;
            uint64_t try_need = need;
            int try_kv_st = want_kv_st;
            if (p.own_bytes < need) {
                const uint64_t avail = (uint64_t) free_b + (p.own != nullptr ? p.own_bytes : 0);
                int64_t cw = want;
                for (;;) {
                    const int c_st_pref = kv_stages_for(cw, cw == want ? head_tok : 0);
                    bool fitted = false;
                    for (int c_st = c_st_pref; c_st >= 1; --c_st) {
                        const uint64_t cneed =
                            (cw == want && c_st == want_kv_st)
                                ? need
                                : basalt::prefill::Prefill::bytes_needed(rt_.g, *p.ses, cw, kv_cells_end, c_st);
                        if (p.own != nullptr && p.own_bytes >= cneed) {
                            try_want = cw;
                            try_need = cneed;
                            try_kv_st = c_st;
                            fitted = true;
                            break;
                        }
                        if (mem_read && own_buffers_fit(avail, own_floor, cneed)) {
                            if (p.own != nullptr) free_own(p);
                            void* ptr = nullptr;
                            const bool kept = cudaMalloc(&ptr, (size_t) cneed) == cudaSuccess;
                            if (!kept) (void) cudaGetLastError();   // a refused malloc: this code's own error
                            if (kept) {
                                p.own = ptr;
                                p.own_bytes = cneed;
                                try_want = cw;
                                try_need = cneed;
                                try_kv_st = c_st;
                                basalt::log::info("basalt batch", "a read keeps its buffers in %.2f "
                                                     "GiB of memory of its own and lends no cache slot",
                                                  (double) cneed / 1073741824.0);
                                fitted = true;
                                break;
                            }
                        }
                    }
                    if (fitted) break;
                    if (chunk > 0 || cw <= 512) break;
                    const int64_t next = (cw / 2) & ~int64_t{255};
                    if (next < 512 || next >= cw) break;
                    cw = next;
                }
            }
            if (p.own != nullptr && p.own_bytes >= try_need) {   // the region holds this chunk: the layout sits on it
                const int try_ring =
                    try_want == want ? ring_now : (int) basalt::prefill::Prefill::ring_slots_for(try_want);
                if (try_want < want) rt_.sp.set_head_chunk(0);
                // the adaptive tier's copies in flight land before the read starts, as on the loan path
                rt_.ba_join();
                if (!rt_.xq_drain()) { e = "an adaptive refill failed"; return false; }
                // an earlier part of this prompt was read alone with a loan out: it goes back, table and all
                if (!p.lent.empty()) {
                    if (!refill_one(p, e)) return false;
                    rt_.res_upload();
                }
                if (!p.own_now || try_want != p.sp->chunk() || p.sp->ring_depth() != try_ring ||
                    !kv_layout_ok(p, kv_cells_end, try_kv_st)) {
                    if (!p.sp->relayout(try_want, p.own, try_need, e, kv_cells_end, try_kv_st)) {
                        // the layout did not bind on the region: restore original chunk/head and lend cache slots below
                        if (try_want < want) rt_.sp.set_head_chunk(head_tok);
                        basalt::log::warn("basalt batch", "a read cannot lay its buffers "
                                             "out in memory of its own (%s): lending cache slots", e.c_str());
                        free_own(p);
                        e.clear();
                    } else {
                        if (try_want < want) head_tok = 0;
                        want = try_want;
                        ring_now = try_ring;
                        p.own_now = true;
                        p.first_now = -1;   // no cache layout: the next loan from the cache always relayouts
                    }
                } else {
                    if (try_want < want) head_tok = 0;
                    want = try_want;
                    ring_now = try_ring;
                }
                if (p.own_now) {
                    p.lent_chunk = 0;
                    continue;   // nothing is lent: no table entry moves, nothing to upload, no slot to move out
                }
            } else if (p.own != nullptr) {
                free_own(p);
            }
            // the card has no room for the buffers, or their layout did not bind: the read lends cache slots below
            // the line below carries the sizes: a refused read of the free memory shows 0.00 and must leave no error
            basalt::log::info("basalt batch", "a read lends cache slots for a part of "
                                 "%lld tokens (chunk %lld): its buffers need %.2f GiB, %.2f GiB is free and %.2f GiB "
                                 "of it stays free",
                              (long long) tokens, (long long) want, (double) need / 1073741824.0,
                              (double) free_b / 1073741824.0, (double) own_floor / 1073741824.0);
        }
        int kv_st = kv_stages_for(want, head_tok);
        int64_t slots_need = serve_loans::cache_slots_for(
            *p.cache, basalt::prefill::Prefill::bytes_needed(rt_.g, *p.ses, want, kv_cells_end, kv_st));
        if (kv_st == 2 && p.cache->slots() - slots_need < p.first) {
            const int64_t slots_1 = serve_loans::cache_slots_for(
                *p.cache, basalt::prefill::Prefill::bytes_needed(rt_.g, *p.ses, want, kv_cells_end, 1));
            if (p.cache->slots() - slots_1 >= p.first) {
                kv_st = 1;
                slots_need = slots_1;
            }
        }
        const int32_t first = std::max<int32_t>(p.first, (int32_t) (p.cache->slots() - slots_need));
        std::vector<serve_loans::LentEntry> again;   // taken again: their slots hold no expert
        if (!p.lent.empty()) {
            if (want <= p.lent_chunk && p.sp->ring_depth() == ring_now && !ov_copied &&
                kv_layout_ok(p, kv_cells_end, kv_st) &&
                (fixed_chunk <= 0 || want == p.sp->chunk()))
                continue;   // its loan covers this (a fixed chunk must be the layout's)
            // the slots the new loan takes again are not refilled first (their experts would be
            // overwritten by the new layout): only their table entries go back, and the loop that follows
            // lends them again; the new loan's refill brings their experts back after the prompt
            if (!ov_copied) {
                serve_loans::LoanSplit split = serve_loans::split_loan(p.lent, first);
                for (const auto& [i, slot] : split.again) rt_.host_res[(size_t) i] = slot;
                again = std::move(split.again);
                p.lent = std::move(split.back);
            }
            // only this participant's loan goes back: `refill` would return the other participants'
            // loans too, and their buffers are still laid out in their caches - marking those slots
            // resident again would hand the next window a prompt buffer in place of an expert
            if (!refill_one(p, e)) return false;
        }
        const basalt::core::OnDevice on(p.dev);
        if (beside_ && &p == &rt_.pf_parts[0] && p.lent.empty()) {
            rt_.ba_join();   // no adaptive copy lands in a slot it moves
            if (!rt_.xq_drain()) { e = "an adaptive refill failed"; return false; }
            if (!rt_.move_routed_below(first, "prompt loan", e, &again)) return false;
            any = true;
        }
        if (want != p.sp->chunk() || first != p.first_now || p.sp->ring_depth() != ring_now ||
            !kv_layout_ok(p, kv_cells_end, kv_st)) {
            if (!p.sp->relayout(want, p.cache->device_slot(first), rt_.part_bytes(p, first), e, kv_cells_end, kv_st)) {
                if (kv_st == 2) {
                    e.clear();
                    kv_st = 1;
                    if (!p.sp->relayout(want, p.cache->device_slot(first), rt_.part_bytes(p, first), e, kv_cells_end, 1))
                        return false;
                } else {
                    return false;
                }
            }
            free_own(p);   // the layout has left its own memory
            p.first_now = first;
        }
        size_t count = 0;
        uint64_t bytes = 0;
        for (int64_t l = p.lb; l < p.le; ++l)              // this participant's layers only
            for (int64_t ex = 0; ex < rt_.g.n_expert; ++ex) {
                const size_t i = (size_t) (l * rt_.g.n_expert + ex);
                if (rt_.host_res[i] >= first) {
                    p.lent.emplace_back((int32_t) i, rt_.host_res[i]);
                    bytes += basalt::kernels::cpu::expert_layout().blob_bytes(l);
                    ++count;
                    rt_.host_res[i] = basalt::core::kNotResident;
                    any = true;
                }
            }
        p.lent_chunk = want;
        if (count > 0)
            basalt::log::info("basalt resource", "prefill loan experts=%zu bytes=%llu", count, (unsigned long long) bytes);
    }
    if (any) rt_.res_upload();
    return true;
}


bool QfnRead::read(int64_t a0, int64_t b0, const std::function<void(int64_t)>& progress, std::string& e) {
    progress_ = progress;
    // the drafter's K/V of each chunk's rows, which the prompt path hands over after the chunk
    const auto on_chunk = [this](const float* R_rows, int64_t T, int64_t p0, std::string& ce) -> bool {
        std::vector<int32_t> nxt((size_t) T);
        for (int64_t t = 0; t < T; ++t) nxt[(size_t) t] = (int32_t) ids[(size_t) (p0 + t + 1)];
        // batched through the prompt path when it can (one GPU: a layer split's drafter is on the last stage)
        const bool batched = rt_.mtp_on && !rt_.multi_gpu && rt_.sp.draft_kv(rt_.mtp, R_rows, nxt.data(), T, p0, ce);
        if (!ce.empty() || (rt_.mtp_on && !batched && !rt_.mtp.prefill(R_rows, nxt.data(), T, p0, ce))) return false;
        if (rt_.df_on && rt_.dflash2.has_rings(rt_.df_read_sess)) {   // the block drafter's context: the chunk's last rows, the ones its window can still reach
            const int64_t nt = rt_.sp.dflash2_tap_rows(T);
            if (!rt_.dflash2.commit(1, rt_.df_read_sess, 0, (int) nt, p0 + T - nt, nullptr, ce)) return false;
        }
        if (progress_) progress_(p0 + T);
        basalt::core::progress_at("reading the prompt (batched), done up to token", p0 + T);
        basalt::core::progress_beat();
        return true;
    };
    basalt::prefill::Prefill& head = rt_.multi_gpu ? rt_.stages.back()->sp : rt_.sp;
    head.on_chunk = on_chunk;
    const SplitPlan split = split_plan(a0, b0, rt_.read_no_split_ ? "the read has pictures or the slot's own position table" : nullptr);
    const auto start = Clock::now();
    bool ok = lend(b0 - a0, e, split.chunk, split.head, a0, b0);
    if (ok && rt_.pf_parts.size() == 1 && !rt_.pf_parts[0].lent.empty()) {
        loan_layout_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        rt_.loan_layout_ms_ = rt_.loan_layout_ms_ > 0.0 ? (rt_.loan_layout_ms_ + loan_layout_ms) / 2.0 : loan_layout_ms;
    }
    bool ran = true;
    if (ok) {
        if (split.chunk > 0) ok = read_split(a0, b0, split, ran, e);
        else ok = read_part(a0, b0, e);
        if (!ok && !ran) {   // the split could not start: the main card reads the part
            basalt::log::warn("basalt serve", "%s; read on CUDA0", e.c_str());
            e.clear();
            ok = read_part(a0, b0, e);
        }
    }
    head.on_chunk = nullptr;
    return ok;
}

// the whole part on the main card, in the prompt path's own chunks
bool QfnRead::read_part(int64_t a0, int64_t b0, std::string& e) {
    // no window runs meanwhile, so the CPU pool is free: it takes its share of the streamed experts
    const bool lend_pool = !rt_.multi_gpu && !rt_.o.no_pool;
    if (lend_pool) { rt_.sp.set_cpu_pool(&rt_.pool); rt_.sp.set_cpu_share(rt_.o.prefill_cpu_share); }
    const bool ok = rt_.sp.run(ids + a0, b0 - a0, a0, e);
    if (lend_pool) rt_.sp.set_cpu_pool(nullptr);
    return ok;
}

void QfnEngine::release_kept_own() {
    QfnRead rd(*this, nullptr, nullptr, 0);
    for (PfPart& p : pf_parts) rd.free_own(p);
}

bool QfnRead::finish(std::string& e) {
    if (!refill(e)) return false;
    // a read's own memory goes back: the elastic KV prices its ceiling on the free VRAM, so between requests it must not hold any
    if (!rt_.keep_own_)
        for (PfPart& p : rt_.pf_parts) free_own(p);
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
