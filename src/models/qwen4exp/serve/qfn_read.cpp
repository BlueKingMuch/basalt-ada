// src/models/qwen4exp/serve/qfn_read.cpp - how Flash-Next lends the prompt path its buffers: slots of the expert cache, or
// memory of its own, and gives them back.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_read.hpp"
#include <mutex>
#include <optional>

namespace basalt::models::qwen4exp::serve {

QfnRead::~QfnRead() {
    if (rt_.held_read_ != this) return;
    std::string err;
    if (!rt_.return_prefill(err))
        basalt::log::error("basalt resource", "prefill unwind: %s", err.c_str());
    rt_.held_read_ = nullptr;
}

bool QfnEngine::return_prefill(std::string& err, bool final) {
    if (!held_read_) return true;
    auto& read = *held_read_;
    if (final) read.span_end_ = read.end_;  // the remainder will run as verify windows
    basalt::core::plan::LoanGuard guard([&] {
        if (!read.close_read(std::exchange(final, false), read.begin_, read.end_ - read.begin_, err)) return false;
        held_read_ = nullptr;
        return true;
    });
    return guard.close();
}

bool QfnRead::covers(int64_t start, int64_t end) const {
    const auto& p = rt_.pf_parts.front();
    if (start != end_ || end > span_end_ || end - start > p.sp->chunk()) return false;
    const auto layout = basalt::prefill::Prefill::plan(rt_.g, *p.ses, p.sp->chunk(), end, 0, rt_.read_depth());
    return layout.covers(*p.sp) || layout.single().covers(*p.sp);
}

double QfnRead::tail_ms() const {
    double hits = 0;
    for (const auto& entry : rt_.pf_parts.front().lent)
        if ((size_t) entry.first < rt_.decode_usage_.size()) hits += rt_.decode_usage_[entry.first];
    return hits * rt_.miss_ms_;
}

bool QfnRead::keep_tail() const {
    if (rounds_ <= 0 || end_ >= span_end_ || rt_.o.reproducible || rt_.pf_parts.size() != 1 ||
        rt_.multi_gpu || rt_.ver.zero_doorbell()) return false;
    const auto& p = rt_.pf_parts.front();
    if (p.lent.empty()) return false;
    if (rt_.src.complement_ready())
        for (const auto& [i, slot] : p.lent)
            if (!rt_.src.has_resident(i / rt_.g.n_expert, i % rt_.g.n_expert)) return false;
    const auto bytes = rt_.part_bytes(p, p.first_now);
    return basalt::core::plan::keep_loan(rounds_, tail_ms(), rt_.prefill_refill_ms(bytes));
}

// Only publish restored slots after the last participant has drained its copies.
bool QfnRead::publish(std::string& e) {
    const auto put = [&](int32_t* dst) {
        if (!dst) return true;
        const auto status = rt_.res_put(dst);
        if (status == cudaSuccess) return true;
        e = std::string("prefill: residency upload failed: ") + cudaGetErrorString(status);
        return false;
    };
    bool ok = put(rt_.d_res);
    for (auto& st : rt_.stages) {
        const basalt::core::OnDevice on(st->dev);
        if (!put(st->d_res)) ok = false;
    }
    return ok;
}

// Count the managed arenas, including alignment tails. Driver allocations
// outside these pools are not loans. Room for a private buffer is sampled
// once by the fit test, after any CLOCK reclaim, and includes reusable bytes.
bool QfnRead::snapshot(basalt::core::plan::Pools& out) const {
    const auto cache = [&](int dev, const basalt::core::ExpertCache& c) {
        const auto mapped = c.mapped_bytes(), live = c.bytes();
        return mapped >= live && out.vram[dev].add(live, mapped - live, 0);
    };
    if (!cache(0, rt_.xcache) || !out.vram[0].add(0, rt_.ver.gdn_ring_mapped_bytes(), room_)) return false;
    for (auto& st : rt_.stages)
        if (!cache(st->dev, st->cache)) return false;
    if (rt_.peer.valid() && !cache(rt_.peer.device(), rt_.peer.cache())) return false;
    for (auto& peer : rt_.xpeers)
        if (peer->valid() && !cache(peer->device(), peer->cache())) return false;
    const auto [pinned, free] = rt_.src.pinned_pool();
    return free <= pinned && out.pinned.add(pinned - free, basalt::core::qsa_kv_host_bytes(), free) && out.valid();
}

bool QfnEngine::PfPart::Release::operator()(void* ptr, bool* synced) const {
    const basalt::core::OnDevice on(device);
    // Draft and staging streams can still be reading the last chunk.
    const auto sync = cudaDeviceSynchronize();
    const auto freed = cudaFree(ptr);
    if (synced) *synced = sync == cudaSuccess;
    if (sync == cudaSuccess && freed == cudaSuccess) return true;
    basalt::log::error("basalt resource", "prefill buffer release: sync=%s free=%s",
                       cudaGetErrorString(sync), cudaGetErrorString(freed));
    return freed == cudaSuccess;
}

bool QfnEngine::PfPart::release_own() {
    if (!own) return true;
    bool synced = false;
    if (!own.get_deleter()(own.get(), &synced)) return false;
    (void) own.release();
    own_bytes = 0;
    own_now = false;
    first_now = -1;
    return synced;
}

bool QfnRead::refill(std::string& e) {
    const auto start = Clock::now();
    uint64_t bytes = 0;
    size_t count = 0;
    struct Copy { Clock::time_point start; uint64_t bytes = 0; };
    std::map<int, Copy> copies;
    const auto issue = [&](PfPart& p) {
        auto& copy = copies[p.dev];
        copy.start = Clock::now();
        const basalt::core::OnDevice on(p.dev);
        for (const auto& [i, slot] : p.lent) {
            const auto layer = i / rt_.g.n_expert;
            const auto* b = rt_.srcp->blob(layer, i % rt_.g.n_expert);
            const auto size = basalt::kernels::cpu::expert_layout().blob_bytes(layer);
            if (!b) { e = "prefill: missing expert during refill"; return false; }
            if (!p.cache->fill_slot_queued(slot, b, e, (int64_t) size)) return false;
            bytes += size;
            copy.bytes += size;
            ++count;
        }
        return true;
    };
    const auto wait = [&](PfPart& p) {
        const basalt::core::OnDevice on(p.dev);
        if (!p.cache->sync_queued(e)) return false;
        const auto& copy = copies.at(p.dev);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - copy.start).count();
        auto& link = p.dev > 0 ? return_work_.peer(p.dev) : return_work_.host;
        link.record(copy.bytes, ms, ms);
        return true;
    };
    if (!basalt::core::plan::return_slots(rt_.pf_parts, rt_.host_res, issue, wait, [&] { return publish(e); }))
        return false;
    if (bytes) {
        const double refill_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const double rate = refill_ms / bytes;
        rt_.refill_ms_per_byte_ = rt_.refill_ms_per_byte_ > 0.0 ? (rt_.refill_ms_per_byte_ + rate) / 2.0 : rate;
        basalt::log::info("basalt resource", "prefill refill experts=%zu bytes=%llu ms=%.3f",
                          count, (unsigned long long) bytes, refill_ms);
    }
    return true;
}

bool QfnRead::return_prompt(std::string& e) {
    if (!final_text_ || end_ != span_end_ || rt_.o.reproducible || !rt_.batch_adapt ||
        rt_.pf_parts.size() != 1 || rt_.pf_parts.front().lent.empty() ||
        (rt_.sp.should_stop && rt_.sp.should_stop())) return refill(e);
    const auto& routes = rt_.routes_[slot_];
    if (!routes.read_rows) return refill(e);
    auto& p = rt_.pf_parts.front();
    const auto& layout = basalt::kernels::cpu::expert_layout();
    const auto n = rt_.g.n_expert;
    std::vector<uint64_t> sizes(original_.size());
    for (auto l = p.lb; l < p.le; ++l)
        for (int64_t ex = 0; ex < n; ++ex) {
            const size_t i = (size_t) (l * n + ex);
            if (rt_.host_res[i] != basalt::core::kNotResident ||
                (rt_.src.complement_ready() && !rt_.src.has_resident(l, ex)) ||
                (rt_.peer.valid() && rt_.peer.has(l, ex))) continue;
            bool remote = false;
            for (const auto& peer : rt_.xpeers) remote |= peer->valid() && peer->has(l, ex);
            if (!remote) sizes[i] = layout.blob_bytes(l);
        }
    auto next = guided_refill(p.lent, original_, sizes, routes.read_counts, routes.read_rows,
                              rt_.drive.d.usage, n, rt_.g.n_expert_used);
    auto expected = original_;
    uint64_t before = 0, after = 0;
    size_t changes = 0;
    for (size_t j = 0; j < next.size(); ++j) {
        const auto old = p.lent[j].first, pick = next[j].first;
        if (old == pick) continue;
        before += sizes[old];
        after += sizes[pick];
        expected[old] = basalt::core::kNotResident;
        expected[pick] = next[j].second;
        ++changes;
    }
    if (before != after) { e = "prefill: incompatible refill sizes"; return false; }
    // A failed publish may already have written the host table. Restore
    // the masked entries and let the outer guard retry the original loan.
    p.lent.swap(next);
    bool committed = false;
    basalt::core::plan::LoanGuard rollback([&] {
        if (!committed) {
            for (auto [i, slot] : p.lent) rt_.host_res[i] = basalt::core::kNotResident;
            p.lent.swap(next);
        }
        return true;
    });
    if (!refill(e)) return false;
    committed = true;
    original_.swap(expected);
    basalt::log::info("basalt resource", "prefill guided replacements=%zu bytes=%llu extra_bytes=%lld",
                      changes, (unsigned long long) after, (long long) (after - before));
    return true;
}

bool QfnRead::close_read(bool success, int64_t pos, int64_t rows, std::string& e) {
    if (!success) {
        // A cancelled run can leave writes on the compute and copy streams.
        for (auto& p : rt_.pf_parts) {
            const basalt::core::OnDevice on(p.dev);
            if (!p.lent.empty()) (void) cudaDeviceSynchronize();
            p.first_now = -1;
        }
    }
    const bool restored = success ? return_prompt(e) : refill(e);
    if ((!success || !restored || rt_.read_others_) && !rt_.release_kept_own()) {
        e = "prefill: private buffer release failed";
        return false;
    }
    if (!restored) return false;
    for (const auto& p : rt_.pf_parts) {
        if (!p.lent.empty() || (p.own != nullptr) != (p.own_bytes != 0) ||
            ((!success || rt_.read_others_) && p.own)) {
            e = "prefill: buffer still in use after return";
            return false;
        }
    }
    for (const auto& st : rt_.pstages)
        if (!st->lent.empty()) { e = "prefill: tier loan still outstanding"; return false; }
    if (!original_.empty()) {
        if (rt_.host_res != original_) { e = "prefill: host residency changed during refill"; return false; }
        std::vector<int32_t> mirror(original_.size());
        const auto check = [&](const int32_t* d) {
            if (!d) return true;
            if (cudaMemcpy(mirror.data(), d, mirror.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
                mirror == original_) return true;
            e = "prefill: restored device residency does not match host";
            return false;
        };
        if (!check(rt_.d_res)) return false;
        for (auto& st : rt_.stages) {
            const basalt::core::OnDevice on(st->dev);
            if (!check(st->d_res)) return false;
        }
    }
    if (before_.vram.empty()) return true;
    const auto active = pools_;
    basalt::core::plan::Pools after;
    if (!active.valid() || !loans_.settle() || pools_ != before_ || !snapshot(after) || after != pools_) {
        e = "prefill: pool balance changed during refill";
        return false;
    }
    const auto report = [&](int dev, const auto& start, const auto& held, const auto& end) {
        const auto drift = end.free >= start.free ? end.free - start.free : start.free - end.free;
        basalt::log::info("basalt resource",
            "pool pos=%lld rows=%lld interleaved=%d ok=%d device=%d capacity=%llu resident=%llu scratch=%llu "
            "taken=%llu loaned=%llu free_before=%llu free=%llu drift=%llu resident_held=%llu free_held=%llu completed=%d",
            (long long) pos, (long long) rows, (int) (rt_.read_others_ || rt_.held_read_ == this), (int) (end == start), dev,
            (unsigned long long) end.capacity, (unsigned long long) end.resident, (unsigned long long) end.scratch,
            (unsigned long long) held.loaned, (unsigned long long) end.loaned, (unsigned long long) start.free,
            (unsigned long long) end.free, (unsigned long long) drift, (unsigned long long) held.resident,
            (unsigned long long) held.free, (int) success);
    };
    for (const auto& [dev, pool] : after.vram) report(dev, before_.vram.at(dev), active.vram.at(dev), pool);
    report(-1, before_.pinned, active.pinned, after.pinned);
    return true;
}

std::pair<int64_t, int64_t> QfnEngine::read_chunks(int64_t tokens, int64_t cap) const {
    auto [want_full, head_tok] = serve_loans::one_card_chunks(tokens, cap, stages.empty(), o.prefill_auto_fit);
    // When external PLE runs in Direct NVMe mode on an `auto` read, start with a compact Chunk 0 so Layer 1's initial
    // cold O_DIRECT wait shrinks while subsequent chunks overlap 100% of their SSD gathers behind GPU compute.
    // Gated strictly on PleIo::Direct so RAM-backed PLE never splits a prompt unnecessarily, and only allows adding an
    // extra chunk (`!compact_in_base`) when every expert is resident in local VRAM (hybrid RAM/SSD tiers stream
    // offloaded experts once per chunk, so adding a chunk there costs far more than the Layer-1 PLE wait).
    const bool ple_direct = ss.ple.ready() && ss.ple.table != nullptr &&
                            ss.ple.table->mode() == basalt::kernels::PleIo::Direct;
    const bool every_expert_vram = g.n_layers > 0 && g.n_expert > 0 &&
                                   xcache.slots() >= g.n_layers * g.n_expert;
    if (stages.empty() && o.prefill_auto_fit && ple_direct && tokens >= 6144 && head_tok == 0) {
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
    return {want_full, head_tok};
}

// One snapshot per decision. Prefix sums over the actual cache suffix
// exclude alignment and empty slots from both streaming and refill.
struct QfnEngine::ReadPlanner {
    using Loan = core::plan::PrefillLoan;
    using Plan = core::plan::PrefillLayout;
    QfnEngine& rt;
    PfPart& part;
    core::plan::PrefillBudget budget;
    // A residency update can change owners without moving the vector.
    // Compare its contents, and track RAM home changes independently.
    int64_t prepare_suffix() {
        auto& p = part;
        auto& cache = p.suffix;
        const auto& g = rt.g;
        const bool held = rt.held_read_ != nullptr;
        const auto& locations = held ? rt.held_read_->original_ : rt.host_res;
        const bool mirrored = rt.src.complement_ready();
        const auto places = rt.src.places_generation();
        const double miss_ms = rt.o.reproducible ? 0.0 : rt.miss_ms_;
        const auto usage = miss_ms > 0 ? rt.decode_usage_generation_ : 0;
        if (cache.slots == budget.slots && cache.first == p.first && cache.held == held &&
            cache.mirrored == mirrored && cache.places == places && cache.usage == usage &&
            cache.miss_ms == miss_ms && cache.owners == locations) return cache.min_keep;

        cache.slots = budget.slots;
        cache.first = cache.min_keep = p.first;
        cache.held = held;
        cache.mirrored = mirrored;
        cache.places = places;
        cache.usage = usage;
        cache.miss_ms = miss_ms;
        cache.owners = locations;
        // The original resident_lent_slots() suffix can grow or change
        // owners after a shrink, so verify each current home directly.
        auto& suffix = cache.sums;
        suffix.assign((size_t) std::max<int64_t>(0, budget.slots - p.first) + 1, Loan{});
        for (int64_t l = p.lb; l < p.le; ++l) {
            const auto payload = basalt::kernels::cpu::expert_layout().blob_bytes(l);
            for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                const size_t i = (size_t) (l * g.n_expert + ex);
                const auto slot = locations[i];
                if (slot < cache.min_keep || slot >= budget.slots) continue;
                if (mirrored && !rt.src.has_resident(l, ex)) {
                    cache.min_keep = slot + 1;
                    continue;
                }
                auto& item = suffix[(size_t) (budget.slots - slot)];
                item.payload += payload;
                if (miss_ms > 0 && i < rt.decode_usage_.size())
                    item.miss_ms += std::min(1.0f, rt.decode_usage_[i]) * miss_ms;
            }
        }
        for (size_t i = 1; i < suffix.size(); ++i) {
            suffix[i].slots = (int64_t) i;
            suffix[i].payload += suffix[i - 1].payload;
            suffix[i].miss_ms += suffix[i - 1].miss_ms;
        }
        return cache.min_keep;
    }

    ReadPlanner(QfnEngine& engine, PfPart& p, int64_t pos, uint64_t grow = 0) : rt(engine), part(p) {
        rt.prepare_prefill_rates();
        const auto& g = rt.g;
        budget.reproducible = rt.o.reproducible;
        budget.picked = g.n_expert > 0 ? (double) g.n_expert_used / g.n_expert : 0;
        budget.layout_ms = rt.loan_layout_ms_;
        budget.refill_ms_per_byte = rt.refill_ms_per_byte_;
        budget.slots = p.cache->slots();
        budget.min_keep = prepare_suffix();
        if (!rt.stages.empty() || rt.pf_parts.size() != 1 || core::exp_flag("beside_loan", 0) == 1) return;
        size_t free = 0, total = 0;
        if (core::gpu_mem_info(&free, &total) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        budget.free = free;
        budget.reusable = p.own_bytes;
        budget.floor = ((uint64_t) std::max<int64_t>(0, rt.o.vram_reserve_mib) << 20) + rt.pool_headroom() + grow;
        const auto floor = rt.prefill_clock_floor();
        if (floor > 0 && p.lent.empty()) {
            budget.spare_clock = rt.prefill_clock_bytes(floor);
            const auto page = basalt::kernels::qsa_real_shapes().page_size;
            const auto working = std::max<int64_t>(rt.qsa_working_pages_, (pos + page - 1) / page);
            budget.idle_clock = rt.prefill_clock_bytes(std::max(floor, working));
        }
    }

    Loan tail(uint64_t bytes) const {
        const auto count = serve_loans::cache_slots_for(*part.cache, bytes);
        const auto& suffix = part.suffix.sums;
        return (size_t) count < suffix.size() ? suffix[(size_t) count] : Loan{};
    }

    ReadLayout layout(int64_t chunk, int64_t end) const {
        return basalt::prefill::Prefill::plan(rt.g, *part.ses, chunk, end, 0, rt.read_depth());
    }

    Plan choose(const PrefillCost& cost, int64_t pos, int64_t tokens, int64_t cap, int64_t head, bool fixed) const {
        return core::plan::choose_prefill_layout(cost, budget, pos, tokens, cap, head, fixed,
            [&](int64_t chunk) { return layout(chunk, pos + tokens); },
            [&](uint64_t bytes) { return tail(bytes); });
    }
};

// The verify comparison uses the entire alternative, including each
// additional sweep if scratch pressure would split a read.
double QfnEngine::prefill_read_ms(int64_t pos, int64_t rows, bool delta, uint64_t grow) {
    const auto cost = read_cost(rows, delta);
    if (pf_parts.empty() || pf_parts[0].first < 0 || !stages.empty()) return cost.ms(rows, pos, sp.kv_stage_count());
    if (held_read_ && held_read_->covers(pos, pos + rows)) return cost.ms(rows, pos, sp.kv_stage_count());
    auto& p = pf_parts.front();
    const core::OnDevice on(p.dev);
    ReadPlanner planner(*this, p, pos, grow);
    const auto cap = read_cap();
    const auto [body, head] = read_chunks(rows, cap);
    const auto plan = planner.choose(cost, pos, rows, head ? body : cap, head, false);
    return plan.chunk ? plan.total_ms() : INFINITY;
}

basalt::model::PrefillSchedule QfnEngine::prefill_read_cap(int64_t rows, int64_t pos,
                                                           const std::vector<int64_t>& remaining, uint64_t grow) {
    const int64_t cap = read_cap();
    if (remaining.empty()) return {(int) cap, 0};
    if (basalt::core::exp_flag("b7b_legacy_prefill", 0) != 0) return {(int) std::min<int64_t>(cap, 1024), 1};
    if (!online_prefill()) return {(int) cap, 1};
    prepare_prefill_rates();
    const auto edge = sp.peer_routed_rows_max();
    const auto local = prefill_cost(PrefillRead::Local, false);
    const auto routed = edge > 0 ? prefill_cost(PrefillRead::Peer, true) : local;
    const auto& cost = [&](int64_t n) -> const PrefillCost& { return n <= edge ? routed : local; };
    const int active = (int) remaining.size();
    const bool sampled = !o.reproducible && evidence_slots_ == active && draft_round_kept_ > 0 && draft_round_ms_ > 0;
    const double kept = sampled ? (double) draft_round_kept_ / active : 1.0;
    const double step = o.reproducible ? 0.0 : step_ms(active);
    const double decode_ms = std::max(step, verify_read_ms(false) / S);
    DecodeService service(remaining, kept, sampled ? draft_round_ms_ : decode_ms);
    const bool resident = every_expert_vram();
    // A single short acceptance can exaggerate the remaining time. Use
    // the measured throughput of the cohort as well when the width agrees.
    double token_ms = std::min(decode_ms, service.round_ms / kept);
    if (resident && !o.reproducible && bt_tokens > 0 && bt_run > 0 && bt_slotwin == active * bt_windows)
        token_ms = std::min(token_ms, bt_run * active / bt_tokens);
    const double horizon = token_ms * std::max(1.0, (double) *std::min_element(remaining.begin(), remaining.end()) / active);
    // With a peer, protect the service interval achievable at its buffer
    // boundary. A wider local chunk may win if it also fits that interval.
    // Without one, balance marginal row work against a single sweep.
    const auto minimum = std::min(rows, serve_loans::request_chunk(1, cap));
    const double pass = local.floor_ms + local.sweep_ms;
    const double interval = resident ? resident_service_ms(pass, active, horizon)
                          : edge > 0 ? routed.ms(std::min({rows, cap, edge}), pos)
                                     : std::max(local.ms(minimum, pos), pass + std::hypot(pass, service.round_ms));
    PfPart* p = pf_parts.size() == 1 && pf_parts[0].first >= 0 ? &pf_parts[0] : nullptr;
    std::optional<ReadPlanner> planner;
    if (p) planner.emplace(*this, *p, pos, grow);
    const auto* held = p ? held_read_ : nullptr;
    const auto held_payload = held ? planner->tail(part_bytes(*p, p->first_now)).payload : 0;
    const double held_return = held ? prefill_refill_ms(held_payload) : 0.0;
    double best = INFINITY;
    int64_t rounds = 0;
    const auto chunk = interleaved_prefill_rows(rows, cap, edge, [&](int64_t n) -> double {
        const auto& c = cost(n);
        const int64_t next = std::min(n, rows - n);
        const auto turn = service.turn(next ? cost(next).ms(next, pos + n) : 0.0);
        const auto gaps = (rows - 1) / n;
        const auto last = rows - gaps * n;
        const bool reuse = held && held->covers(pos, pos + n);
        int stages = sp.kv_stage_count();
        double refill = 0, tail = 0, extra = 0;
        if (reuse) {
            refill = held_return;
            tail = turn.rounds * held->tail_ms();
        } else if (planner) {
            planner->budget.rounds = turn.rounds;
            const auto plan = planner->choose(c, pos, rows, serve_loans::request_chunk(n, cap), 0, true);
            if (!plan.chunk) return INFINITY;
            stages = plan.stages;
            refill = plan.refill_ms;
            tail = plan.tail_ms;
            extra = plan.rewarm_ms + plan.stream_ms;
        }
        const double ms = c.ms(n, pos, stages);
        const double available = resident ? std::max(c.ms(minimum, pos, stages), interval - turn.rounds * service.round_ms)
                                          : interval;
        if (ms > available) return INFINITY;
        // A held suffix pays once at the end. When the decoder cannot
        // run with a masked cache it must be restored in every gap.
        const bool keep = !o.reproducible && !multi_gpu && !ver.zero_doorbell() && turn.rounds > 0;
        double price = extra + refill + gaps * (turn.delay_ms + (keep ? std::min(refill, tail) : refill));
        if (!reuse) price += (1 + active) * held_return;
        for (int64_t i = 0; i <= gaps; ++i) {
            const auto count = i == gaps ? last : n;
            const auto pause = cost(count).ms(count, pos + i * n, stages);
            price += pause;
            if (resident) price += active * pause * pause / (2.0 * horizon);
            else for (auto finish : service.finish)
                if (i == 0 || (turn.rounds && finish > i * turn.rounds)) price += pause;
        }
        if (price < best) { best = price; rounds = turn.rounds; }
        return price;
    });
    basalt::log::info("basalt resource",
                      "prefill plan pos=%lld remaining=%lld active=%d chunk=%lld peer_max=%lld sweep_ms=%.3f "
                      "token_ms=%.6f interval_ms=%.3f round_ms=%.3f rounds=%lld floor_ms=%.3f",
                      (long long) pos, (long long) rows, active, (long long) chunk, (long long) edge,
                      cost(chunk).sweep_ms, cost(chunk).token_ms, interval, service.round_ms, (long long) rounds,
                      cost(chunk).floor_ms);
    return {(int) chunk, rounds};
}

// Compare this slot's read after its pending KV growth with the best
// layout it could use if idle conversations returned enough memory.
uint64_t QfnEngine::read_room_wanted(int slot, int64_t pos, int64_t tokens, bool window_eligible, uint64_t* loan_cost_bytes) {
    if (loan_cost_bytes) *loan_cost_bytes = (std::numeric_limits<uint64_t>::max)();
    if (tokens <= 0 || pf_parts.size() != 1 || !stages.empty() || pf_parts[0].first < 0 ||
        core::exp_flag("beside_loan", 0) == 1) return 0;
    auto& p = pf_parts.front();
    const auto grow = slot_grow_bytes(slot, pos + tokens);
    if (window_eligible && o.short_read < 0 && auto_short_read(pos, tokens, slot_state(slot).gdn_tier2, pos > 0, grow))
        return 0;
    if (window_eligible && o.short_read > 0) {
        if (tokens <= o.short_read) return 0;
        if (tokens <= 512 && p.own == nullptr && !ss.ple.ready() && !src.complement_ready()) return 0;
    }
    const auto schedule = slots_running_ > 0 ? prefill_read_cap(tokens, pos, prefill_decode_remaining_, grow)
                                             : basalt::model::PrefillSchedule{};
    const auto limit = schedule.rows > 0 ? schedule.rows : read_cap();
    const auto [body, head] = read_chunks(tokens, limit);
    const auto cap = head ? body : limit;
    const core::OnDevice on(p.dev);
    ReadPlanner planner(*this, p, pos, grow);
    if (!planner.budget.free && !planner.budget.reusable) return 0;
    planner.budget.rounds = schedule.rounds;
    const auto cost = read_cost(tokens, pos > 0);
    const auto current = planner.choose(cost, pos, tokens, cap, head, false);
    const auto budget = planner.budget;
    planner.budget.free += planner.layout(cap, pos + tokens).bytes + budget.floor;
    planner.budget.min_keep = -1;
    const auto ideal = planner.choose(cost, pos, tokens, cap, head, false);
    if (!ideal.chunk || (current.chunk && current.total_ms() <= ideal.total_ms())) return 0;
    if (loan_cost_bytes && current.chunk) {
        if (current.loan.slots) *loan_cost_bytes = current.loan_cost_bytes();
        else *loan_cost_bytes = (uint64_t) ((current.total_ms() - ideal.total_ms()) * cost.h2d_gbps * 1e6);
    }
    return parking_shortfall(budget.floor + ideal.bytes, budget.free + budget.reusable, budget.spare_clock);
}

// lend the slots `tokens` batched prompt tokens need: the prompt path's buffers for min(chunk, tokens
// rounded up to 256), laid out in the last of the slots it may borrow - per participant, out of that
// participant's own cache, and marking only that participant's own layers
// `chunk` > 0: that chunk (a split read's), its first one `head` tokens (0: none)
bool QfnRead::lend(int64_t tokens, std::string& e, int64_t chunk, int64_t head, int64_t pos0, int64_t pos_end) {
    if (rt_.pf_parts.empty()) return true;
    int64_t cap = rt_.read_cap();
    if (rt_.read_others_ && basalt::core::exp_flag("b7b_legacy_prefill", 0) != 0) cap = std::min<int64_t>(cap, 1024);
    auto [want_full, head_tok] = rt_.read_chunks(tokens, cap);
    if (chunk > 0) { want_full = chunk; head_tok = head; }
    rt_.sp.set_head_chunk(head_tok);
    const int64_t want = want_full;
    if (want <= 0) {
        e = "prefill: cannot lend buffers for an empty request segment";
        return false;
    }
    bool any = false;
    const bool pipeline = rt_.pf_parts.size() > 1 || !rt_.stages.empty();
    for (PfPart& p : rt_.pf_parts) {
        if (p.first < 0) continue;
        const core::OnDevice on(p.dev);
        if (!p.lent.empty()) { e = "prefill: previous loan still outstanding"; return false; }
        if (!pipeline) {
            rt_.ba_join();
            if (!rt_.xq_drain()) { e = "an adaptive refill failed"; return false; }
        }
        QfnEngine::ReadPlanner planner(rt_, p, pos0);
        auto& budget = planner.budget;
        budget.rounds = rt_.read_others_ ? rounds_ : 0;
        const bool fixed = chunk > 0 || pipeline;
        const auto limit = fixed || budget.rounds > 0 || head_tok ? want : cap;
        const auto end = budget.rounds > 0 ? std::max(pos_end, span_end_) : pos_end;
        const auto cost = rt_.read_cost(tokens, delta_);
        const auto choose = [&] {
            return planner.choose(cost, pos0, end - pos0, limit, head_tok, fixed || budget.rounds > 0);
        };
        auto plan = choose();
        uint64_t reclaimed = 0;
        const auto room = [&] { return budget.free + budget.reusable; };
        uint64_t sampled_room = room();
        while (plan.chunk && !plan.loan.slots) {
            if (plan.reclaim) {
                if (!rt_.reclaim_prefill_clock(plan.reclaim, e)) return false;
                reclaimed += plan.reclaim;
                size_t free = 0, total = 0;
                if (core::gpu_mem_info(&free, &total) != cudaSuccess) {
                    (void) cudaGetLastError();
                    free = 0;
                }
                budget.free = free;
                budget.spare_clock = 0;
                sampled_room = room();
                if (budget.shortfall(plan.bytes)) { plan = choose(); continue; }
            }
            if (p.own_bytes >= plan.bytes && budget.free >= budget.floor) break;
            if (!p.release_own()) { e = "prefill: private buffer release failed"; return false; }
            budget.free += std::exchange(budget.reusable, 0);
            void* ptr = nullptr;
            const auto status = cudaMalloc(&ptr, (size_t) plan.bytes);
            if (status == cudaSuccess) {
                p.own.reset(ptr);
                p.own_bytes = plan.bytes;
                break;
            }
            (void) cudaGetLastError();
            if (status != cudaErrorMemoryAllocation) {
                e = std::string("prefill: private allocation failed: ") + cudaGetErrorString(status);
                return false;
            }
            // Fragmentation can invalidate the driver estimate. Exclude
            // this allocation and larger ones, then reprice all sources.
            budget.free = budget.floor + plan.bytes - 1;
            budget.spare_clock = 0;
            plan = choose();
        }
        if (!plan.chunk) { e = "prefill: no layout fits private memory or the backed cache tail"; return false; }
        auto layout = planner.layout(plan.chunk, end);
        if (plan.stages == 1) layout = layout.single();
        if (layout.bytes != plan.bytes) { e = "prefill: layout size changed"; return false; }
        if (!pipeline) {
            rt_.sp.set_head_chunk(plan.head);
            room_ = sampled_room;
        }
        // CLOCK changes precede the transaction. Its free pool includes
        // reusable bytes even when we just replaced the allocation.
        if (before_.vram.empty()) {
            core::plan::Pools start;
            if (!snapshot(start)) { e = "prefill: invalid pool geometry"; return false; }
            before_ = pools_ = start;
        }
        basalt::log::info("basalt resource",
            "prefill layout pos=%lld rows=%lld chunk=%lld head=%lld stages=%d bytes=%llu clock=%llu "
            "loan=%llu core_ms=%.3f kv_ms=%.3f stream_ms=%.3f refill_ms=%.3f rewarm_ms=%.3f tail_ms=%.3f",
            (long long) pos0, (long long) tokens, (long long) plan.chunk, (long long) plan.head, plan.stages,
            (unsigned long long) layout.bytes, (unsigned long long) reclaimed, (unsigned long long) plan.loan.payload,
            plan.core_ms, plan.kv_ms, plan.stream_ms, plan.refill_ms, plan.rewarm_ms, plan.tail_ms);
        if (!plan.loan.slots) {
            if (!p.own_now || !layout.covers(*p.sp)) {
                p.first_now = -1;
                p.own_now = false;
                if (!p.sp->relayout(layout, p.own.get(), p.own_bytes, e)) return false;
                p.own_now = true;
            }
            if (!loans_.take(pools_.vram.at(0), 0, p.own_bytes)) {
                e = "prefill: private buffer loan exceeds free bytes";
                return false;
            }
            continue;
        }
        const auto first = (int32_t) (p.cache->slots() - plan.loan.slots);
        if (!p.release_own()) { e = "prefill: private buffer release failed"; return false; }
        p.lent.reserve((size_t) plan.loan.slots);
        if (first != p.first_now || !layout.covers(*p.sp)) {
            p.first_now = -1;
            if (!p.sp->relayout(layout, p.cache->device_slot(first), rt_.part_bytes(p, first), e)) return false;
            p.first_now = first;
        }
        if (!loans_.take(pools_.vram.at(std::max(0, p.dev)), rt_.part_bytes(p, first), 0)) {
            e = "prefill: cache loan exceeds backing storage";
            return false;
        }
        if (original_.empty()) original_ = rt_.host_res;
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
        if (count > 0)
            basalt::log::info("basalt resource", "prefill loan experts=%zu bytes=%llu", count, (unsigned long long) bytes);
    }
    return !any || publish(e);
}


bool QfnRead::read(int64_t a0, int64_t b0, const std::function<void(int64_t)>& progress, std::string& e,
                   basalt::model::PrefillYield* interrupt) {
    // A compatible tail still contains scratch. No expert has been
    // republished, and a smaller last chunk can use the same layout.
    const auto start = Clock::now();
    return_work_ = {};
    const bool reuse = rt_.held_read_ == this && covers(a0, b0);
    if (!reuse && rt_.held_read_ == this && !rt_.return_prefill(e)) return false;
    if (!reuse) {
        before_ = {};
        pools_ = {};
        original_.clear();
        room_ = 0;
        begin_ = a0;
    }
    end_ = b0;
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
    // Pipelines may complete a position on another thread or finish a
    // kept chunk locally. Count its rows once and union its wall interval.
    struct Chunk {
        QfnEngine::Observation sample;
        Clock::time_point begin, end;
    };
    std::map<int64_t, Chunk> chunks;
    std::mutex mutex;
    const auto collect = [&](int64_t pos, auto begin, auto end, const auto& work) {
        std::lock_guard lock(mutex);
        auto& c = chunks[pos];
        if (!c.sample.rows) {
            c.begin = begin;
            c.sample.begin(work.phase, work.slots, work.rows);
            c.sample.tokens = work.tokens;
        }
        c.begin = std::min(c.begin, begin);
        c.end = std::max(c.end, end);
        c.sample.merge_work(work);
        c.sample.wall_ms = std::chrono::duration<double, std::milli>(c.end - c.begin).count();
    };
    const auto each = [&](auto fn) {
        fn(rt_.sp);
        for (auto& st : rt_.stages) fn(st->sp);
        for (auto& st : rt_.pstages) fn(st->sp);
    };
    bool success = false;
    basalt::core::plan::LoanGuard guard([&] {
        each([](auto& sp) { sp.on_sample = nullptr; });
        head.on_chunk = nullptr;
        head.interrupt_after = nullptr;
        progress_ = {};
        if (success && keep_tail()) {
            rt_.held_read_ = this;
            basalt::log::info("basalt resource", "prefill held pos=%lld rounds=%lld slots=%zu",
                              (long long) end_, (long long) rounds_, rt_.pf_parts.front().lent.size());
            return true;
        }
        if (!close_read(success, begin_, b0 - begin_, e)) return false;
        rt_.held_read_ = nullptr;
        return true;
    });
    each([&](auto& sp) { sp.on_sample = collect; });
    head.on_chunk = on_chunk;
    const SplitPlan split = reuse ? SplitPlan{} : split_plan(a0, b0, rt_.read_no_split_ ? "the read has pictures or the slot's own position table" : nullptr);
    const auto layout_start = Clock::now();
    bool ok = reuse || lend(b0 - a0, e, split.chunk, split.head, a0, b0);
    if (!reuse && ok && rt_.pf_parts.size() == 1 && !rt_.pf_parts[0].lent.empty()) {
        loan_layout_ms = std::chrono::duration<double, std::milli>(Clock::now() - layout_start).count();
        rt_.loan_layout_ms_ = rt_.loan_layout_ms_ > 0.0 ? (rt_.loan_layout_ms_ + loan_layout_ms) / 2.0 : loan_layout_ms;
    }
    bool ran = true;
    if (ok && rt_.batch_adapt) {
        slot_ = rt_.df_read_sess;
        rt_.split_hist.clear();
        rt_.split_suffix.clear();
        rt_.split_hist_tokens = 0;
        const int64_t recurrence = (rt_.g.n_expert + rt_.g.n_expert_used - 1) / rt_.g.n_expert_used;
        const auto stop = std::max(b0, rt_.routes_[slot_].prompt.stop);
        suffix_start_ = std::max(a0, stop - recurrence);
        rt_.sp.route_hist_reset(suffix_start_);
    }
    if (ok) {
        if (split.chunk > 0) ok = read_split(a0, b0, split, ran, e);
        else {
            // Merely request a short return here. The serving thread handles the
            // command only after finish(), route accounting and the pool guard.
            if (interrupt && !rt_.multi_gpu && !rt_.o.peer_devices.empty()) {
                head.interrupt_after = [&](int64_t done) {
                    if (!interrupt->requested((int) done, (int) head.chunk())) return false;
                    interrupt->tokens = (int) done;
                    end_ = b0 = a0 + done;
                    rounds_ = 0;
                    return true;
                };
            }
            ok = read_part(a0, b0, e);
        }
        if (!ok && !ran) {   // the split could not start: the main card reads the part
            basalt::log::warn("basalt serve", "%s; read on CUDA0", e.c_str());
            e.clear();
            ok = read_part(a0, b0, e);
        }
    }
    // Drain the shared counters before another slot can start a read. A
    // retained loan still belongs to this slot across interleaved chunks.
    if (ok && rt_.batch_adapt) {
        auto& counts = rt_.split_hist;
        auto& tail = rt_.split_suffix;
        if (!rt_.sp.route_hist_take(counts, tail, rt_.split_hist_tokens) || rt_.split_hist_tokens != b0 - a0) {
            e = "prefill: missing route counts";
            return false;
        }
        auto& routes = rt_.routes_[slot_];
        const int64_t rows = b0 - a0;
        routes.keep_read(counts, rows);
        if (rt_.demand_.size()) {
            routes.prompt.add(counts, tail, rows, std::max<int64_t>(0, b0 - suffix_start_));
            if (b0 >= routes.prompt.stop) rt_.demand_.finish_prompt(routes.profile, routes.prompt);
        }
        if (rt_.conversations_) rt_.conversations_->advance_epoch(rows);
    }
    // Physical chunks can straddle the peer boundary. Learn before adding
    // layout and refill traffic to the first and last trace records.
    if (ok && !rt_.multi_gpu && !split.chunk && (span_end_ > a0 || rt_.every_expert_vram()))
        for (const auto& entry : chunks)
            rt_.observe_prefill_read(entry.second.sample, entry.first, delta_ && chunks.size() == 1);
    success = ok;
    if (!guard.close()) { success = false; return false; }
    if (ok && !chunks.empty()) {
        chunks.begin()->second.begin = start;
        auto& last_chunk = chunks.rbegin()->second;
        last_chunk.end = Clock::now();
        last_chunk.sample.merge_work(return_work_);
        for (auto& entry : chunks) {
            auto& c = entry.second;
            c.sample.wall_ms = std::chrono::duration<double, std::milli>(c.end - c.begin).count();
            rt_.record_observation(c.sample, true);
        }
    }
    return ok;
}

// the whole part on the main card, in the prompt path's own chunks
bool QfnRead::read_part(int64_t a0, int64_t b0, std::string& e) {
    // no window runs meanwhile, so the CPU pool is free: it takes its share of the streamed experts
    const bool lend_pool = !rt_.multi_gpu && !rt_.o.no_pool;
    if (lend_pool) { rt_.sp.set_cpu_pool(&rt_.pool); rt_.sp.set_cpu_share(rt_.o.prefill_cpu_share); }
    basalt::core::plan::LoanGuard pool([&] {
        if (lend_pool) rt_.sp.set_cpu_pool(nullptr);
        return true;
    });
    return rt_.sp.run(ids + a0, b0 - a0, a0, e);
}

bool QfnEngine::release_kept_own() {
    bool ok = true;
    for (PfPart& p : pf_parts) if (!p.release_own()) ok = false;
    return ok;
}

bool QfnRead::finish(std::string& e) {
    const bool ok = rt_.return_prefill(e) && refill(e);
    if ((!ok || !rt_.keep_own_) && !rt_.release_kept_own()) {
        e = "prefill: private buffer release failed";
        return false;
    }
    return ok;
}

}  // namespace basalt::models::qwen4exp::serve
