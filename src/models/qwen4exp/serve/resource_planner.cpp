// Allocate memory at decode boundaries from the time each allocation saves on subsequent windows.
#include "resource_planner.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "qfn_engine.hpp"

namespace basalt::models::qwen4exp::serve {

namespace {
constexpr double bytes_per_gbps_ms = 1e6;

double transfer_ms(uint64_t bytes, double gbps) {
    return gbps > 0.0 ? bytes / (gbps * bytes_per_gbps_ms) : 0.0;
}

// Weight the latest window equally with the previous estimate. Both rates are actual observations.
void observe(double& mean, double sample) {
    mean = mean > 0.0 ? (mean + sample) / 2.0 : sample;
}
}  // namespace

bool QfnEngine::every_expert_vram() const {
    return g.dense() || xcache.slots() >= g.n_layers * g.n_expert;
}

bool QfnEngine::online_prefill() const {
    return o.prefill_auto_fit && basalt::core::exp_flag("b7b_legacy_prefill", 0) == 0;
}

PrefillCost QfnEngine::prefill_cost(PrefillRead read, bool with_peer) const {
    const bool resident = every_expert_vram();
    const auto& layout = basalt::kernels::cpu::expert_layout();
    uint64_t all_bytes = 0, host_bytes = 0, peer_bytes = 0;
    int64_t host_count = 0, peer_count = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const auto blob = layout.blob_bytes(l);
        all_bytes += blob * g.n_expert;
        if (resident) continue;
        for (int64_t e = 0; e < g.n_expert; ++e) {
            const size_t j = (size_t) (l * g.n_expert + e);
            if (j < host_res.size() && host_res[j] >= 0) continue;
            if (with_peer && peer.valid() && peer.has(l, e)) {
                peer_bytes += blob;
                ++peer_count;
            } else {
                host_bytes += blob;
                ++host_count;
            }
        }
    }
    const double link = !o.reproducible && decode_link_gbps() > 0 ? decode_link_gbps() : prefill_link_gbps_;
    const double cpu_share = !o.no_pool && pool.active_workers() > 0 ? o.prefill_cpu_share : 0.0;
    const double streamed_ms = transfer_ms((uint64_t) (host_bytes * (1.0 - cpu_share)), link);
    const double cpu_ms = o.reproducible ? 0.0 : cpu_miss_ms_ * host_count * cpu_share;
    const double peer_ms = memory_rates_.size() > 1 && memory_rates_[1] > 0 ? peer_bytes / memory_rates_[1] : 0.0;
    const double vram_ms = transfer_ms(all_bytes - host_bytes - peer_bytes, prefill_vram_gbps_);
    const double work = g.n_layers * g.n_embd * (3.0 * g.n_ff * (1 + (g.dense() ? 0 : g.n_expert_used)) +
                                                  4.0 * g.n_embd);
    PrefillCost prior{std::max({streamed_ms, cpu_ms, peer_ms, vram_ms}),
                      work / (std::max(1.0, prefill_sm_hz_) * 64e-3)};
    prior.floor_ms = transfer_ms(prefill_dense_weight_bytes, prefill_vram_gbps_);
    prior.h2d_gbps = link;
    auto shape = basalt::kernels::qsa_real_shapes();
    shape.n_head_kv = g.n_head_kv;
    shape.head_dim = g.head_dim;
    prior.page_cells = shape.page_size;
    prior.context_cells = o.max_context;
    // The BF16 scorer in qsa_select.cu shares a pooled key across eight
    // m16 query-head tiles. The wide scorer loads a key per query.
    // Each block writes one FP32 score that the radix selector reads.
    const double queries = g.idx_key_dim == shape.idx_dim && g.idx_q_heads > 0
                               ? 8.0 * 16 / g.idx_q_heads : 1.0;
    for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
        const auto& st = ss.qsa_states[ss.qsa_ord0 + j];
        if (g.idx_block > 0 && prefill_vram_gbps_ > 0) {
            const auto key = g.idx_key_dim * (st.idx_pooled_bf16 ? sizeof(uint16_t) : sizeof(float));
            prior.context_ms += (key / queries + 2 * sizeof(float)) /
                                (g.idx_block * prefill_vram_gbps_ * bytes_per_gbps_ms);
        }
        if (st.kv_mode == 1)
            prior.kv_page_bytes += basalt::kernels::kv_block_bytes(shape, basalt::core::qsa_kv_format(st));
    }
    if (g.n_layers > 0 && basalt::core::exp_flag("kv_lookahead", 1) != 0)
        prior.cover = (g.n_layers - 1.0) / g.n_layers;
    if (!resident) {
        prior.picked = (double) g.n_expert_used / g.n_expert;
        if (!with_peer) {
            prior.full_rows = basalt::prefill::Prefill::full_stream_rows_min();
            prior.full_transfer_ms = transfer_ms(host_bytes, link);
        }
    }
    if (peer_count && prices_.lanes.size() > 1 && prices_.lanes[1].bytes_ms > 0) {
        const double result_bytes = peer_count * prior.picked * g.n_embd * sizeof(float);
        prior.peer_token_ms = result_bytes / prices_.lanes[1].bytes_ms;
    }
    return o.reproducible ? prior : prefill_timing_[!resident][(int) read].estimate(prior);
}

PrefillCost QfnEngine::read_cost(int64_t rows, bool delta) const {
    const auto limit = sp.peer_routed_rows_max();
    // Only single-chunk continuations feed the cached-read estimator.
    return prefill_cost(prefill_regime(delta && rows <= read_cap(), rows, limit), rows <= limit);
}

void QfnEngine::observe_prefill_read(const Observation& sample, int64_t pos, bool delta) {
    if (o.reproducible) return;
    if (!delta) prefill_work_rows_ += sample.rows;
    const auto read = prefill_regime(delta, sample.rows, sp.peer_routed_rows_max());
    const bool resident = every_expert_vram();
    PrefillCost basis;
    if (!resident) {
        basis.picked = (double) g.n_expert_used / g.n_expert;
        if (sample.rows > sp.peer_routed_rows_max()) basis.full_rows = basalt::prefill::Prefill::full_stream_rows_min();
    }
    // On a resident model the loan is priced separately. For offload
    // keep the ordinary expert sweep and remove only the KV wait.
    const auto& transfer = resident ? sample.host : sample.kv_history;
    prefill_timing_[!resident][(int) read].observe(sample.rows, sample.wall_ms, basis, pos, transfer.exposed.ms);
}

double QfnEngine::verify_read_ms(bool tier2) const {
    const int segment = tier2 ? 1 : S;
    const auto& timing = verify_read_timing_[tier2];
    const double measured = timing.full_window(segment);
    if (measured > 0.0 && (timing.widest() == segment || !every_expert_vram())) return measured;
    // step_ms excludes exposed ring traffic. A serialized host read pays it on each row.
    const double gdn = tier2 ? transfer_ms(g.n_gdn_layers() * basalt::core::gdn_rec_bytes(g, ss.gdn_bf16),
                                           o.reproducible ? main_link_gbps : decode_link_gbps()) : 0.0;
    const double decode = o.reproducible ? 0.0 : step_ms(1);
    if (decode > 0.0) return decode * segment + gdn;
    auto prior = read_cost(segment, false);
    if (!g.dense()) prior.picked = (double) g.n_expert_used / g.n_expert;
    const double routed = prior.sweep_ms * prior.fraction(segment);
    return std::max(prior.token_ms * segment, timing.fixed_ms + routed) + gdn;
}

bool QfnEngine::auto_short_read(int64_t pos, int64_t rows, bool tier2, bool delta, uint64_t grow) {
    prepare_prefill_rates();
    const double verify = verify_read_timing_[tier2].read_ms(rows, tier2 ? 1 : S, verify_read_ms(tier2));
    return verify > 0.0 && verify <= prefill_read_ms(pos, rows, delta, grow);
}

double QfnEngine::prefill_refill_ms(uint64_t bytes) const {
    if (o.reproducible) return transfer_ms(bytes, prefill_link_gbps_);
    return loan_layout_ms_ + (refill_ms_per_byte_ > 0.0 ? bytes * refill_ms_per_byte_
                                                       : transfer_ms(bytes, decode_link_gbps()));
}

void QfnEngine::observe_verify_read(bool tier2, int rows, double ms) {
    if (!o.reproducible) verify_read_timing_[tier2].observe(rows, ms);
}

void QfnEngine::prepare_prefill_rates() {
    if (prefill_sm_hz_ > 0.0) return;
    int dev = 0;
    (void) cudaGetDevice(&dev);
    const basalt::core::DeviceRates rates = basalt::core::device_rates(dev);
    prefill_sm_hz_ = std::max(1.0, rates.sm_hz);
    prefill_vram_gbps_ = rates.mem_bytes / 1e9;
    prefill_link_gbps_ = main_link_gbps > 0 ? main_link_gbps : rates.link_bytes / 1e9;
    for (auto& timing : verify_read_timing_)
        timing.fixed_ms = transfer_ms(prefill_dense_weight_bytes, prefill_vram_gbps_);
}

// The slots every captured resolve counts on. Above them the pool holds copies of pages the pinned host arena holds
// too: a window that selects one the pool gave up reads it from there again.
int64_t QfnEngine::clock_min_cells() const {
    if (ss.qsa_states == nullptr || ss.qsa_alloc == 0) return 0;
    const auto& main = ss.qsa_states[ss.qsa_primary()];
    return main.clock_arena != nullptr && main.clock_min_slots > 0 ? main.clock_min_slots : 0;
}

// What the pool keeps against an optional taker (a prompt read's own buffers, the surplus a KV grow takes first): the
// pages the round in flight reads through its slots' next windows. Counted from the slots as they are now, not kept
// from the last plan: a slot whose conversation left the card since then asks for none.
int64_t QfnEngine::prefill_clock_floor() {
    const int64_t least = clock_min_cells();
    if (!o.kv_resident_auto || o.reproducible || least == 0) return 0;
    const int64_t page = (int64_t) basalt::kernels::qsa_real_shapes().page_size;
    int64_t pages = 0;
    for (const int b : planned_slots_) {
        const int64_t backed = basalt::core::session_kv_cells(slot_state(b));
        if (backed <= 0) continue;
        const int64_t end = (size_t) b < qsa_window_end_.size() ? qsa_window_end_[(size_t) b] : backed;
        pages += (std::max<int64_t>(0, end) + page - 1) / page;
    }
    return std::clamp<int64_t>(pages, least, ss.qsa_states[ss.qsa_primary()].clock_arena->cells());
}

uint64_t QfnEngine::prefill_clock_bytes(int64_t cells) const {
    if (cells <= 0) return 0;  // no elastic pool or reclaim disabled
    uint64_t bytes = 0;
    for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
        const auto& arena = *ss.qsa_states[ss.qsa_ord0 + j].clock_arena;
        const auto keep = arena.bytes_for(cells);
        if (arena.mapped_bytes() > keep) bytes += arena.mapped_bytes() - keep;
    }
    return bytes;
}

bool QfnEngine::reclaim_prefill_clock(uint64_t bytes, std::string& err) {
    return reclaim_clock_to(prefill_clock_floor(), bytes, err);
}

bool QfnEngine::clock_gives(int64_t short_bytes, std::string& err) {
    err.clear();
    const int64_t least = clock_min_cells();
    const uint64_t spare = least > 0 ? prefill_clock_bytes(least) : 0;
    if (short_bytes <= 0 || spare == 0) return false;
    if (!reclaim_clock_to(least, std::min<uint64_t>(spare, (uint64_t) short_bytes), err, "required")) return false;
    return prefill_clock_bytes(least) < spare;
}

bool QfnEngine::reclaim_clock_to(int64_t floor_cells, uint64_t bytes, std::string& err, const char* what) {
    int64_t lo = floor_cells;
    bytes = std::min(bytes, prefill_clock_bytes(lo));
    if (bytes == 0) return true;
    const auto live = ss.qsa_states[ss.qsa_primary()].clock_arena->cells();
    int64_t hi = live;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (prefill_clock_bytes(mid) >= bytes) lo = mid;
        else hi = mid - 1;
    }
    if (!commit_settle(err) || !kv_drain(err)) return false;
    const auto reclaimed = prefill_clock_bytes(lo);
    for (int64_t j = 0; j < ss.qsa_alloc; ++j)
        if (!basalt::core::qsa_resize_clock(ss.qsa_states[ss.qsa_ord0 + j], (int32_t) lo, err)) return false;
    clock_trial_from_ = 0;
    clock_warming_ = false;
    regrow_due_ = true;
    basalt::log::info("basalt resource", "%s CLOCK %lld -> %lld slots, reclaimed %llu bytes", what,
                      (long long) live, (long long) lo, (unsigned long long) reclaimed);
    return true;
}

void QfnEngine::observe_decode_window(int rows, int slots, int tier2, double ms) {
    auto& d = drive.d;
    const auto& layout = basalt::kernels::cpu::expert_layout();
    const int64_t cpu_misses = d.multi_misses - last_cpu_misses_;
    const int64_t bus_misses = d.pcie_experts - last_pcie_misses_;
    const double cpu_ms = d.ms_run - last_ms_run_;
    const double reach_ms = ver.ms_wait - last_ms_wait_;
    const double link = decode_link_gbps();
    const double h2d = gdn_h2d_gbps_ > 0.0 ? gdn_h2d_gbps_ : link;
    const double d2h = gdn_d2h_gbps_ > 0.0 ? gdn_d2h_gbps_ : link;
    const uint64_t ring_bytes = tier2 * g.n_gdn_layers() * basalt::core::gdn_rec_bytes(g, ss.gdn_bf16);
    const double ring_ms = std::max(transfer_ms(ring_bytes, h2d), transfer_ms(ring_bytes, d2h));
    const double slack = gdn_cover_ms(window_.cpu_ms, window_.cpu_tail_ms, window_.gpu_core_ms,
                                      window_.host.exposed.ms);
    // Learn overlap from windows carrying the ring. A ringless window alone cannot validate a demotion.
    if (!verify_read_ && tier2 > 0) {
        if (gdn_cover_ms_.size() <= (size_t) slots) gdn_cover_ms_.resize(slots + 1, -1.0);
        auto& cover = gdn_cover_ms_[slots];
        cover = cover < 0.0 ? slack : (cover + slack) / 2.0;
    }
    const double exposed = gdn_exposed_ms(ring_ms, 0.0, slack);
    if (slots > 0 && slots < (int) decode_step_ms_.size() && ms > exposed)
        observe(decode_step_ms_[(size_t) slots], (ms - exposed) * slots / rows);
    // Only the same single-slot device pass can stand in for a full
    // verify read. A host ring incurs a transfer on every row.
    if (!verify_read_ && !o.reproducible && !tier2 && slots == 1 && rows == S && !every_expert_vram())
        observe(verify_read_timing_[false].full_decode_ms, ms);
    ++measured_windows_;
    if (cpu_misses > 0 && cpu_ms > 0.0) observe(cpu_miss_ms_, cpu_ms / cpu_misses);
    if (bus_misses > 0 && measured_link_ms_ > 0.0)
        observe(pcie_miss_ms_, measured_link_ms_ / bus_misses);
    else if (bus_misses > 0 && reach_ms > 0.0)
        observe(pcie_miss_ms_, reach_ms / bus_misses);
    // A window past the device-planned tail's rows: the pool's own time per expert comes from those without a staged
    // copy, what a copy costs the pool from the others. The window's pool time leaves out the wait for a peer's rows,
    // which ms_run holds there.
    const bool host = past_tail(rows);
    auto& plan = staged_plan_[host];
    if (cpu_misses + bus_misses > 0) observe(plan.misses, (double) (cpu_misses + bus_misses));
    if (host) {
        if (cpu_misses > 0 && window_.cpu_ms > 0.0) {
            if (bus_misses == 0) plan.cpu_free.add(window_.cpu_ms, (double) cpu_misses);
            else if (measured_link_ms_ > 0.0) {
                staged_link_.add(measured_link_ms_, (double) bus_misses);
                staged_loss_.observe(window_.cpu_ms, (double) cpu_misses, measured_link_ms_, (double) bus_misses,
                                     plan.cpu_free.per_unit());
            }
        }
        observe(plan.chain_ms, std::max(0.0, window_.join_ms - measured_link_ms_));
    }
    static const bool trace = basalt::core::exp_flag("resource_trace", 0) != 0;
    if (trace)
        basalt::log::info("basalt resource",
            "host rows=%d slots=%d plan=%s jobs=%lld staged=%lld pool_ms=%.3f run_ms=%.3f link_ms=%.3f join_ms=%.3f "
            "wall_ms=%.3f free_ms=%.5f chain_ms=%.3f displaced=%.4f displaced_mean=%.4f pcie_ms=%.5f share=%.4f",
            rows, slots, host ? "host" : "device", (long long) cpu_misses, (long long) bus_misses, window_.cpu_ms,
            cpu_ms, measured_link_ms_, window_.join_ms, ms, plan.cpu_free.per_unit(), plan.chain_ms,
            staged_loss_.share(), staged_loss_.mean(), staged_link_.per_unit(), d.live_pcie_fraction);
    const double bus_ms = pcie_miss_ms_ > 0.0 ? pcie_miss_ms_ : transfer_ms(layout.max_blob, decode_link_gbps());
    if (cpu_miss_ms_ > 0.0)
        miss_ms_ = bus_ms > 0.0 ? cpu_miss_ms_ * bus_ms / (cpu_miss_ms_ + bus_ms) : cpu_miss_ms_;

    if (!verify_read_ && prior_usage_.size() == d.usage.size()) {
        for (size_t j = 0; j < d.usage.size(); ++j) {
            const float count = std::max(0.0f, d.usage[j] - prior_usage_[j]);
            decode_usage_[j] = (decode_usage_[j] + count) / 2.0f;
        }
        ++decode_usage_generation_;
    }
}

double QfnEngine::step_ms(int slots) const {
    // Interpolate between sampled widths. With only one side sampled, use its measured per-row rate.
    int lo = slots, hi = slots;
    while (lo > 0 && decode_step_ms_[(size_t) lo] <= 0.0) --lo;
    while (hi < (int) decode_step_ms_.size() && decode_step_ms_[(size_t) hi] <= 0.0) ++hi;
    if (lo == hi) return decode_step_ms_[(size_t) lo];
    if (lo == 0) return hi < (int) decode_step_ms_.size() ? decode_step_ms_[(size_t) hi] * slots / hi : 0.0;
    if (hi == (int) decode_step_ms_.size()) return decode_step_ms_[(size_t) lo] * slots / lo;
    return decode_step_ms_[(size_t) lo] +
           (decode_step_ms_[(size_t) hi] - decode_step_ms_[(size_t) lo]) * (slots - lo) / (hi - lo);
}

double QfnEngine::loan_price_ms(int64_t larger, int64_t smaller) {
    if (smaller >= larger || chunk_full <= 0 || pf_parts.size() != 1 || pf_parts[0].first < 0 ||
        o.reproducible || every_expert_vram()) return 0;
    // Use the very same layout, decode floor and lending fraction as relend().
    // At the peer boundary a larger local chunk is a different regime.
    const int64_t edge = sp.peer_routed_rows_max();
    const int64_t reference = edge > 0 ? std::min(edge, chunk_full) : chunk_full;
    int64_t after = 0, before = 0;
    loan_plan(smaller, after);
    if (after >= reference) return 0;
    loan_plan(larger, before);
    before = std::min(reference, before);
    if (after >= before) return 0;
    prepare_prefill_rates();
    // Before observing a cold read, amortize one sweep over the
    // current cohort. Use the actual cold-row/window mix thereafter.
    const double rows = prefill_work_rows_ > 0 ? prefill_work_rows_ / std::max<double>(1, bt_windows)
                                               : before / std::max(1.0, migration_remaining_);
    int64_t pos = 0;
    for (const int slot : planned_slots_)
        if ((size_t) slot < qsa_window_end_.size()) pos = std::max(pos, qsa_window_end_[slot]);
    return loan_loss_ms(read_cost(before, false), before, after, rows, pos, sp.kv_stage_count());
}

double QfnEngine::expert_tail_ms(uint64_t bytes, bool more) {
    if (!xcache.segmented() || bytes == 0) return 0.0;
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return INFINITY;
    const uint64_t reserve = (uint64_t) o.vram_reserve_mib << 20;
    const uint64_t free_room = free_b > reserve ? free_b - reserve : 0;
    if (more && bytes <= free_room) return 0.0;
    const auto gran = basalt::core::vmm::granularity();
    if (gran == 0) return INFINITY;
    const uint64_t mapped = xcache.mapped_bytes();
    const uint64_t drop = more ? bytes - free_room : bytes;
    const int64_t first = xcache.slots_after_shrink(mapped > drop ? (mapped - drop) / gran * gran : 0);
    if (more && (first < cache_floor_slots() || ver.zero_doorbell())) return INFINITY;
    double hits = 0.0;
    if (more) {
        for (size_t j = 0; j < host_res.size() && j < decode_usage_.size(); ++j)
            if (host_res[j] >= first) hits += decode_usage_[j];
        return hits * miss_ms_ + loan_price_ms(xcache.slots(), first);
    } else {
        const int64_t last = xcache.slots_within(std::min<uint64_t>(mapped + bytes, xcache.full_bytes()));
        for (const auto& [j, slot] : vram_evicted)
            if (slot < last && (size_t) j < decode_usage_.size()) hits += decode_usage_[(size_t) j];
        return hits * miss_ms_ + loan_price_ms(last, xcache.slots());
    }
}

// A verify window's physics: the dense weights once, each slot's GDN state read by the window and read and written by its
// commit, each row's activations and logits, the routed experts by where they are served (an off-card one at the measured
// price of a miss), and each row's QSA reads: the K and V of the cells it selects and the pooled indexer keys of the whole
// context. The block drafter reads each drafting slot's rings once a pass.
bool QfnEngine::verify_cost_prior(int b, basalt::model::VerifyCostPrior& p) {
    if (!batch_spec) return false;
    prepare_prefill_rates();
    if (!(prefill_vram_gbps_ > 0.0)) return false;
    p = {};
    p.dram_bytes_ms = prefill_vram_gbps_ * 1e6;
    p.fixed_bytes = (double) prefill_dense_weight_bytes;
    p.slot_bytes = 3.0 * (double) g.n_gdn_layers() * (double) basalt::core::gdn_rec_bytes(g, ss.gdn_bf16);
    p.row_bytes = 4.0 * (double) g.n_layers * (double) g.hc_dim() * sizeof(float) + 2.0 * (double) n_vocab * sizeof(float);
    if (!g.dense()) {
        const auto& layout = basalt::kernels::cpu::expert_layout();
        p.n_expert = (int) g.n_expert;
        p.k_expert = (int) g.n_expert_used;
        for (int64_t l = 0; l < g.n_layers; ++l) p.expert_bytes += (double) layout.blob_bytes(l);
        if (!every_expert_vram()) {
            const basalt::program::serve::LookupCounts c = lookup_counts();
            p.expert_card_share = c.lookups > 0 ? (double) c.hits / (double) c.lookups
                                                : (double) xcache.slots() / (double) (g.n_layers * g.n_expert);
            p.expert_off_ms = (double) g.n_layers * (miss_ms_ > 0.0 ? miss_ms_ : transfer_ms(layout.max_blob, decode_link_gbps()));
        }
    }
    const basalt::core::SessionState& u = slot_state(b);
    const int64_t cells = int64_t{1} << 16;
    uint64_t kv = 0;
    for (int64_t j = 0; u.qsa_states != nullptr && j < u.qsa_alloc; ++j)
        if (const basalt::core::KvArena* a = u.qsa_states[u.qsa_ord0 + j].kv_arena) kv += a->bytes_for(cells);
    p.kv_row_bytes = kv > 0 ? (double) kv / (double) cells : 2.0 * (double) (g.n_qsa_layers() * g.n_head_kv * g.head_dim);
    p.kv_row_cells = g.idx_top_k + g.idx_block - 1;
    p.kv_scan_bytes = (double) (g.n_qsa_layers() * g.idx_key_dim) * sizeof(float) / (double) g.idx_block;
    p.draft_chain = mtp_on && !df_on;
    if (df_on) p.draft_slot_bytes = (double) dflash2.ring_set_bytes();
    return true;
}

bool QfnEngine::plan_clock(int64_t working_pages, double qsa_ms, bool changed, std::string& err) {
    if (ss.qsa_states == nullptr || ss.qsa_alloc == 0) return true;
    auto& main = ss.qsa_states[ss.qsa_primary()];
    if (main.clock_arena == nullptr) return true;
    const auto& arena = *main.clock_arena;
    const int32_t live = (int32_t) arena.cells();
    const int32_t want = (int32_t) std::clamp<int64_t>(working_pages, main.clock_min_slots, main.n_slots);
    int32_t target = live;
    if (changed) {
        clock_retry_ = true;
        clock_trial_from_ = 0;
        clock_warming_ = false;
    }
    const auto growth = [&](int32_t cells) {
        uint64_t bytes = 0;
        for (int64_t j = 0; j < ss.qsa_alloc; ++j)
            bytes += ss.qsa_states[ss.qsa_ord0 + j].clock_arena->grow_bytes(cells);
        return bytes;
    };
    bool trial = false;
    if (clock_trial_from_ > 0) {
        if (clock_warming_) {
            clock_warming_ = false;
            return true;
        }
        // Only a paid trial with a displaced cache tail has a consumer for its rollback.
        if (clock_before_ms_ - qsa_ms <= clock_price_ms_ && !vram_evicted.empty() &&
            xcache.mapped_bytes() < xcache.full_bytes() && prefill_clock_bytes(clock_trial_from_) > 0) {
            target = clock_trial_from_;
            clock_retry_ = false;
        }
        clock_trial_from_ = 0;
    } else if (live < want && clock_retry_) {
        int64_t room = room_above_reserve();
        if (every_expert_vram() && !pf_parts.empty() && o.prefill_chunk > 0) {
            // At startup a single cold chunk needs no lookahead. A
            // continuation must leave room for the historical prefix.
            int64_t pos = 0;
            for (const int b : planned_slots_)
                if ((size_t) b < qsa_window_end_.size()) pos = std::max(pos, qsa_window_end_[b]);
            const auto chunk = read_cap();
            const auto need = basalt::prefill::Prefill::plan(g, ss, chunk, pos + chunk, pos ? 0 : 1, read_depth()).bytes;
            room -= std::max<int64_t>(0, (int64_t) need - (int64_t) pf_parts[0].own_bytes);
        }
        target = clock_free_target(live, want, std::max<int64_t>(0, room), growth);
        if (target == live && !changed && qsa_ms > 0.0 && !every_expert_vram()) {
            // With a competing tail, try only the measured missed pages.
            auto shape = basalt::kernels::qsa_real_shapes();
            shape.n_head_kv = g.n_head_kv;
            shape.head_dim = g.head_dim;
            const auto bytes = basalt::kernels::kv_block_bytes(shape, basalt::core::qsa_kv_format(main));
            const auto missing = (int64_t) (qsa_ms * decode_link_gbps() * bytes_per_gbps_ms / (bytes * ss.qsa_alloc));
            const auto probe = (int32_t) std::min<int64_t>(want, live + std::max<int64_t>(1, missing));
            const auto price = [&](int32_t cells) { return expert_tail_ms(growth(cells) + pool_headroom(), true); };
            target = price(probe) < qsa_ms ? probe : clock_paid_target(live, probe, qsa_ms, price);
            trial = true;
        }
    }
    if (target == live) return true;
    const uint64_t add = growth(target);
    if (add > 0) {
        const double cost = trial ? expert_tail_ms(add + pool_headroom(), true) : 0.0;
        if (trial && cost >= qsa_ms) return true;
        if (!graph_room(add, err, "QSA CLOCK pool", nullptr, true)) {
            if (!kv_short) return false;
            err.clear();
            return true;
        }
        clock_price_ms_ = cost;
        clock_before_ms_ = qsa_ms;
        clock_trial_from_ = trial && cost > 0.0 ? live : 0;
        clock_warming_ = clock_trial_from_ > 0;
    }
    if (!commit_settle(err) || !kv_drain(err)) return false;
    for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
        if (basalt::core::qsa_resize_clock(ss.qsa_states[ss.qsa_ord0 + j], target, err)) continue;
        if (add == 0 || err.rfind(basalt::core::kKvNoVram, 0) != 0) return false;
        basalt::log::warn("basalt resource", "QSA CLOCK growth deferred: %s", err.c_str());
        err.clear();
        for (int64_t k = 0; k < j; ++k)
            if (!basalt::core::qsa_resize_clock(ss.qsa_states[ss.qsa_ord0 + k], live, err)) return false;
        clock_retry_ = false;
        clock_trial_from_ = 0;
        clock_warming_ = false;
        return cache_regrow(err);
    }
    if (add == 0 && !cache_regrow(err)) return false;
    round_dirty_ = true;
    basalt::log::info("basalt resource", "QSA CLOCK %d -> %lld slots, miss %.2f ms/window, expert tail %.2f ms/window",
                      live, (long long) arena.cells(), qsa_ms, clock_price_ms_);
    return true;
}

// A prompt read is serialized at admission. Compare the cheaper host path (single rows or a
// batched prompt) with the wide verify read before the slot is zeroed and its view is built.
bool QfnEngine::admit_gdn(int b, const basalt::model::PrefillRequest& r, std::string& err) {
    auto& s = slot_state(b);
    if (!s.gdn_tier2 || !s.gdn_device_arena || drive.d.live_pcie_fraction < 0.0 || r.beside) return true;
    const int64_t rows = std::max<int64_t>(r.n_tokens, r.text_remaining);
    if (rows <= 0 || S <= 1 || !read_windows_ok(r.pos, r.pos + r.n_tokens)) return true;
    prepare_prefill_rates();
    const int64_t windows = 1 + (rows - 1) / S;
    const double wide = verify_read_timing_[false].read_ms(rows, S, verify_read_ms(false));
    const double batch = prefill_read_ms(r.pos, rows, r.cached_prefix);
    const double host = std::min(verify_read_timing_[true].read_ms(rows, 1, verify_read_ms(true)), batch);
    const double saved = o.short_read < 0 || rows <= o.short_read ? std::max(0.0, host - wide) : 0.0;
    const auto& arena = *s.gdn_device_arena;
    const uint64_t add = arena.grow_bytes(arena.max_cells());
    const double price = expert_tail_ms(add + (ver.zero_doorbell() ? 0 : pool_headroom()), true);
    const double copy = r.pos == 0 ? 0.0 : transfer_ms(add, gdn_h2d_gbps_ > 0 ? gdn_h2d_gbps_ : decode_link_gbps());
    if (add > (uint64_t) room_above_reserve() && !gdn_promotion_pays(0, price, windows, 1, copy, saved)) return true;
    if (!commit_settle(err) || !ver.wait_commit(err)) return false;
    if (!graph_room(add, err, "GDN admission", &s, true)) {
        if (!kv_short) return false;
        kv_short = false;
        err.clear();
        return true;
    }
    if (!migrate_gdn(b, false, err, r.pos == 0)) return false;
    basalt::log::info("basalt resource", "slot %d GDN Tier-1 before read, saved %.2f ms, expert tail %.2f ms/window",
                      b, saved, price);
    return true;
}

bool QfnEngine::plan_decode_round(std::vector<int>& slots, const std::vector<int64_t>& remaining, std::string& err) {
    auto& d = drive.d;
    if (bslot_ss.empty()) return true;
    prefill_decode_remaining_ = remaining;
    // The migration horizon: the windows the running requests' remaining tokens take, at the tokens a slot kept a
    // batch window lately (one when not measured: then an upper bound)
    const double kept_per_window = bt_slotwin > 0 ? std::max(1.0, (double) bt_tokens / (double) bt_slotwin) : 1.0;
    migration_remaining_ = remaining.empty() ? 0.0
                  : (double) std::accumulate(remaining.begin(), remaining.end(), int64_t{0}) / (double) remaining.size() /
                        kept_per_window;
    qsa_working_pages_ = 0;
    uint64_t gdn_bus_bytes = 0;
    const size_t page = basalt::kernels::qsa_real_shapes().page_size;
    for (int b : slots) {
        const auto& s = slot_state(b);
        const auto cells = (size_t) b < qsa_window_end_.size() ? qsa_window_end_[b] : basalt::core::session_kv_cells(s);
        qsa_working_pages_ += (std::max<int64_t>(0, cells) + page - 1) / page;
        if (s.gdn_tier2) gdn_bus_bytes += s.gdn_alloc * basalt::core::gdn_rec_bytes(g, s.gdn_bf16);
    }
    if (held_read_ && gdn_bus_bytes) {
        const auto host = std::count_if(slots.begin(), slots.end(),
                                         [&](int b) { return slot_state(b).gdn_host_backed(); });
        if (ver.gdn_ring_grows((int) host) && !return_prefill(err)) return false;
    }
    if (d.live_pcie_fraction < 0.0) return true;
    if (!df2_flush(err) || !commit_settle(err)) return false;

    const bool changed = planned_slots_ != slots;
    // Only consecutive probes of the same group can reuse the released drafter context.
    if (df_on && (changed || !plain_sample_)) dflash2.forget_samples();
    planned_slots_ = slots;
    // The last round scores its width when it ran alone since that plan, captured no graph and moved no state:
    // a capture, a migration or a fresh drafter ring is a one-off cost, not what a round of its kind costs.
    const int n = (int) slots.size();
    const bool clean = rounds_since_plan_ == 1 && !round_dirty_ && ver.batch_captures() == evidence_captures_;
    const auto planned = Clock::now();
    // A round of more slots than the device-planned tail holds runs as one host-planned window or as device-planned
    // windows of the tail's rows, whichever gave more tokens a ms of the whole round. The time between a round's
    // windows and the state a kind moves are its own cost and count. A capture does not, and a quantum runs a
    // part of the slots and scores neither.
    const bool wide = ver.dm_rows() > 0 && !ver.zero_doorbell() && n > ver.dm_rows();
    if (window_evidence_.size() <= (size_t) std::max(n, evidence_slots_))
        window_evidence_.resize((size_t) std::max(n, evidence_slots_) + 1);
    if (rounds_since_plan_ == 1 && ver.batch_captures() == evidence_captures_ && evidence_wide_ &&
        quantum_width_ == 0 && draft_round_kept_ > 0)
        window_evidence_[(size_t) evidence_slots_].observe(
            split_rounds_, (double) draft_round_kept_, std::chrono::duration<double, std::milli>(planned - planned_at_).count());
    if (wide) {
        const bool was = split_rounds_;
        split_rounds_ = window_evidence_[(size_t) n].split();
        const auto& ev = window_evidence_[(size_t) n];
        if (was != split_rounds_ || !evidence_wide_)
            basalt::log::info("basalt resource",
                "rounds of %d slots: %s, device-planned %.1f tok/s over %d rounds, host-planned %.1f over %d",
                n, split_rounds_ ? "device-planned windows" : "one host-planned window", 1000.0 * ev.device.mean,
                ev.device.rounds, 1000.0 * ev.host.mean, ev.host.rounds);
    } else {
        split_rounds_ = false;
    }
    evidence_wide_ = wide;
    planned_at_ = planned;
    if (df_on || mtp_on) {
        if (draft_evidence_.size() <= (size_t) std::max(n, evidence_slots_))
            draft_evidence_.resize((size_t) std::max(n, evidence_slots_) + 1);
        if (clean && evidence_slots_ > 0 && draft_round_ms_ > 0.0 && draft_round_kept_ > 0 &&
            evidence_drafts_ == (draft_round_offered_ > 0))
            draft_evidence_[(size_t) evidence_slots_].observe(evidence_drafts_, (double) draft_round_kept_, draft_round_ms_);
        DraftEvidence& ev = draft_evidence_[(size_t) n];
        int eligible = 0;
        for (size_t i = 0; df_on && i < slots.size(); ++i)
            if (remaining[i] > 1 && !slot_state(slots[i]).gdn_tier2) ++eligible;
        const uint64_t ring_bytes = df_on ? dflash2.ring_set_bytes() * df_budget(n, eligible) : 0;
        const double tail = ev.draft.sampled() && ev.plain.sampled() ? expert_tail_ms(ring_bytes, false) : 0.0;
        // The width can support drafts even when everyone is on their last token.
        const DraftChoice choice = (!df_on || df_budget(n, n) > 0) ? ev.choose(tail) : DraftChoice::Plain;
        live_draft_ = choice == DraftChoice::Draft;
        plain_sample_ = choice == DraftChoice::SamplePlain;
        evidence_drafts_ = live_draft_;
    }
    evidence_slots_ = n;
    evidence_captures_ = ver.batch_captures();
    rounds_since_plan_ = 0;
    round_dirty_ = false;
    draft_round_ms_ = 0.0;
    draft_round_kept_ = draft_round_offered_ = 0;

    uint64_t misses = 0;
    double miss_bytes = 0.0;
    auto shape = basalt::kernels::qsa_real_shapes();
    shape.n_head_kv = g.n_head_kv;
    shape.head_dim = g.head_dim;
    for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
        const auto& st = ss.qsa_states[ss.qsa_ord0 + j];
        if (st.clock_arena == nullptr) continue;
        misses += basalt::kernels::kv_stream_counters(st.map).misses;
        miss_bytes = basalt::kernels::kv_block_bytes(shape, basalt::core::qsa_kv_format(st));
    }

    const double link = decode_link_gbps();
    const double h2d = gdn_h2d_gbps_ > 0.0 ? gdn_h2d_gbps_ : link;
    const double d2h = gdn_d2h_gbps_ > 0.0 ? gdn_d2h_gbps_ : link;
    const double qsa_ms = transfer_ms((uint64_t) (miss_bytes * (misses >= last_qsa_misses_ ? misses - last_qsa_misses_ : 0)), link);
    last_qsa_misses_ = misses;
    const double gdn_ms = std::max(transfer_ms(gdn_bus_bytes, h2d), transfer_ms(gdn_bus_bytes, d2h));
    if (!ver.zero_doorbell() && cpu_miss_ms_ > 0.0 && link > 0.0) {
        const double blob_ms = transfer_ms(basalt::kernels::cpu::expert_layout().max_blob, link);
        double share = 0.0;
        if (wide && !split_rounds_) {
            // A round run whole past the device-planned tail's rows waits for its pool and for the staged fetch on
            // its own stream alike. It samples the pool alone first: the pool's own time is what a staged expert is
            // weighed against, with what its copy still costs the pool and the device's work ahead of the join.
            const auto& plan = staged_plan_[1];
            const double cpu = plan.cpu_free.per_unit();
            if (cpu > 0.0)
                share = equilibrium_pcie_fraction(plan.misses, cpu,
                                                  staged_link_.units > 0.0 ? staged_link_.per_unit() : blob_ms,
                                                  qsa_ms + gdn_ms + plan.chain_ms, staged_loss_.share());
        } else {
            // A window the tail holds stages on a stream of its own. It weighs a staged expert against the pool's
            // measured time per miss, the copies beside it included.
            share = equilibrium_pcie_fraction(staged_plan_[0].misses, cpu_miss_ms_,
                                              pcie_miss_ms_ > 0.0 ? pcie_miss_ms_ : blob_ms, qsa_ms + gdn_ms);
        }
        const int units = (int) std::lround(256.0 * share);
        if (units != d.pcie_num && !ver.set_staged_fraction(units / 256.0)) {
            err = "updating the live PCIe share failed";
            return false;
        }
        d.pcie_num = units;
        d.live_pcie_fraction = units / 256.0;
        o.pcie_frac = d.live_pcie_fraction;
    }

    if (!plan_clock(qsa_working_pages_, qsa_ms, changed, err)) return false;
    if (h2d <= 0.0 || d2h <= 0.0 || measured_windows_ == 0) return true;
    if (quantum_width_ > 0) {
        if (!plan_quantum(slots, remaining, err)) return false;
        if (quantum_width_ > 0) return true;
    }

    const bool sampled = slots.size() < gdn_cover_ms_.size() && gdn_cover_ms_[slots.size()] >= 0;
    const double cover = sampled ? gdn_cover_ms_[slots.size()] : 0.0;
    const double kept = sampled && window_.phase == basalt::core::plan::Phase::Decode && window_.slots == (int) slots.size()
                          ? std::max(1.0, (double) window_.tokens / window_.slots) : 1.0;
    double ring = gdn_ms;
    uint64_t released = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
        auto& s = slot_state(slots[i]);
        if (s.gdn_device_arena == nullptr || basalt::core::session_kv_cells(s) <= 0 ||
            (s.gdn_device_home && !s.gdn_tier2)) continue;
        const uint64_t bytes = s.gdn_alloc * basalt::core::gdn_rec_bytes(g, s.gdn_bf16);
        const uint64_t device_bytes = s.gdn_device_arena->bytes_for(s.gdn_device_arena->max_cells());
        const double transfer = std::max(transfer_ms(bytes, h2d), transfer_ms(bytes, d2h));
        const double window_saved = gdn_exposed_ms(transfer, s.gdn_tier2 ? ring - transfer : ring, cover);
        const auto charge = device_bytes + (ver.zero_doorbell() ? 0 : pool_headroom());
        const double price = s.gdn_tier2 ? expert_tail_ms(charge, true)
            : expert_tail_ms(released + device_bytes, false) - expert_tail_ms(released, false);
        if (s.gdn_tier2) {
            if ((!sampled || !gdn_promotion_pays(window_saved, price, remaining[i], kept, transfer_ms(bytes, h2d))) &&
                device_bytes > (uint64_t) room_above_reserve()) continue;
        } else {
            // Demotion must also pay for restoring the displaced experts.
            if (!sampled || !std::isfinite(price) || !gdn_promotion_pays(price, window_saved, remaining[i],
                    kept, transfer_ms(bytes, d2h) + transfer_ms(device_bytes, link)) ||
                device_bytes <= (uint64_t) room_above_reserve()) continue;
        }
        if (!s.gdn_tier2 && !kv_drain(err)) return false;
        if (s.gdn_tier2 && !graph_room(device_bytes, err, "GDN Tier-1 promotion", &s, true)) {
            if (!kv_short) return false;
            err.clear();
            continue;
        }
        if (!migrate_gdn(slots[i], !s.gdn_tier2, err)) return false;
        ring = std::max(0.0, ring + (s.gdn_tier2 ? transfer : -transfer));
        if (s.gdn_tier2) released += device_bytes;
        basalt::log::info("basalt resource", "slot %d GDN Tier-%d, ring %.2f ms/window, expert tail %.2f ms/window",
                          slots[i], s.gdn_tier2 ? 2 : 1, window_saved, price);
    }
    const int tier2 = (int) std::count_if(slots.begin(), slots.end(),
                                         [&](int b) { return slot_state(b).gdn_tier2; });
    if (released > 0 && !cache_regrow(err)) return false;
    if (tier2 == 0 && ver.gdn_ring_mapped_bytes() > 0) {
        if (!return_prefill(err) || !ver.trim_gdn_ring(0, err) || !cache_regrow(err)) return false;
    }
    // Never split a group on the first observation of a new width or to avoid a covered transfer.
    if (slots.size() <= (size_t) ver.max_t() && (changed || !sampled || ring <= cover)) return true;
    return plan_quantum(slots, remaining, err);
}

bool QfnEngine::migrate_gdn(int b, bool tier2, std::string& err, bool discard) {
    auto& s = slot_state(b);
    if (s.gdn_tier2 == tier2) return true;
    finish_window(err);
    double copy_ms = 0.0;
    if (!basalt::core::slot_gdn_migrate(s, tier2, adapt_stream, copy_ms, err, discard)) return false;
    round_dirty_ = true;
    if (copy_ms > 0.0) {
        const uint64_t bytes = s.gdn_alloc * basalt::core::gdn_rec_bytes(g, s.gdn_bf16);
        observe(tier2 ? gdn_d2h_gbps_ : gdn_h2d_gbps_, bytes / (copy_ms * bytes_per_gbps_ms));
    }
    return true;
}

bool QfnEngine::plan_quantum(std::vector<int>& slots, const std::vector<int64_t>& remaining, std::string& err) {
    const int active = (int) slots.size();
    const int resident = (int) std::count_if(slots.begin(), slots.end(),
                                            [&](int b) { return !slot_state(b).gdn_tier2; });
    const int width = quantum_width_ > 0 ? std::min(active, quantum_width_) : resident;
    const double link = decode_link_gbps();
    const double h2d = gdn_h2d_gbps_ > 0.0 ? gdn_h2d_gbps_ : link;
    const double d2h = gdn_d2h_gbps_ > 0.0 ? gdn_d2h_gbps_ : link;
    const uint64_t state_bytes = ss.gdn_alloc * basalt::core::gdn_rec_bytes(g, ss.gdn_bf16);
    const double in = transfer_ms(state_bytes, h2d);
    const double out = transfer_ms(state_bytes, d2h);
    const double cover = active < (int) gdn_cover_ms_.size() ? std::max(0.0, gdn_cover_ms_[active]) : 0.0;
    const double exposed = gdn_exposed_ms((active - width) * std::max(in, out), 0.0, cover);
    const double ring = step_ms(active) + exposed;
    const double swap = std::min(width, active - width) * (in + out);
    const int64_t horizon = remaining.empty() ? 0 : *std::min_element(remaining.begin(), remaining.end());
    const bool movable = std::all_of(slots.begin(), slots.end(),
                                    [&](int b) { return slot_state(b).gdn_device_arena != nullptr; });
    const bool needed = active > ver.max_t() || exposed > 0.0;
    const DecodeQuantum choice = movable && needed ? decode_quantum(active, width, horizon, ring, step_ms(width), swap)
                                                   : DecodeQuantum{};
    if (choice.windows <= 0) {
        if (quantum_width_ > 0)
            basalt::log::info("basalt resource", "ring mode, active %d, Tier-1 %d, ring %.1f tok/s, quantum %.1f tok/s",
                              active, resident, choice.ring_tps, choice.quantum_tps);
        quantum_width_ = quantum_size_ = quantum_left_ = 0;
        quantum_group_.clear();
        quantum_fifo_.clear();
        return true;
    }

    quantum_refresh(slots, quantum_fifo_, quantum_group_);
    if (quantum_left_ <= 0 || (int) quantum_group_.size() != width) {
        quantum_rotate(width, quantum_fifo_, quantum_group_);
        const auto start = Clock::now();
        if (!kv_drain(err)) return false;
        int demoted = 0, promoted = 0;
        for (int b : slots)
            if (!quantum_has_slot(quantum_group_, b) && !slot_state(b).gdn_tier2) {
                if (!migrate_gdn(b, true, err)) return false;
                ++demoted;
            }
        if (ver.gdn_ring_mapped_bytes() > 0 && !ver.trim_gdn_ring(0, err)) return false;
        for (int b : quantum_group_)
            if (slot_state(b).gdn_tier2) {
                auto& arena = *slot_state(b).gdn_device_arena;
                if (!graph_room(arena.grow_bytes(arena.max_cells()), err, "GDN quantum") ||
                    !migrate_gdn(b, false, err)) return false;
                ++promoted;
            }
        const double swap_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        quantum_size_ = quantum_left_ = choice.windows;
        basalt::log::info("basalt resource",
                          "quantum mode, active %d, Tier-1 %d, Q %d, ring %.1f tok/s, quantum %.1f tok/s, "
                          "GDN %d out %d in in %.2f ms, KV copy 0 B",
                          active, width, choice.windows, choice.ring_tps, choice.quantum_tps, demoted, promoted, swap_ms);
    }
    quantum_width_ = width;
    quantum_left_ = std::min(quantum_left_, choice.windows) - 1;
    live_draft_ = plain_sample_ = false;
    slots = quantum_group_;
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
