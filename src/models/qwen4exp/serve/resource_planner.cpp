// Allocate memory at decode boundaries from the time each allocation saves on subsequent windows.
#include "resource_planner.hpp"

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

bool QfnEngine::observe_decode_window(int rows, double ms, std::string&) {
    auto& d = drive.d;
    const auto& layout = basalt::kernels::cpu::expert_layout();
    const int64_t cpu_misses = d.multi_misses - last_cpu_misses_;
    const int64_t bus_misses = d.pcie_experts - last_pcie_misses_;
    const double cpu_ms = d.ms_run - last_ms_run_;
    const double reach_ms = ver.ms_wait - last_ms_wait_;
    last_cpu_misses_ = d.multi_misses;
    last_pcie_misses_ = d.pcie_experts;
    last_ms_run_ = d.ms_run;
    last_ms_wait_ = ver.ms_wait;
    last_decode_ms_ = ms;
    decode_rows_ = rows;
    ++measured_windows_;

    if (cpu_misses > 0 && cpu_ms > 0.0) observe(cpu_miss_ms_, cpu_ms / cpu_misses);
    // Wide windows have exact counts of staged blobs. Device-planned windows contribute their CPU count
    // and use the measured copy bandwidth until a wider window samples the staged transfer directly.
    if (bus_misses > 0 && reach_ms > 0.0 && layout.max_blob > 0) {
        const double blob = (double) layout.max_blob;
        const double dma = transfer_ms((uint64_t) (blob * bus_misses), decode_link_gbps());
        observe(pcie_miss_ms_, std::min(reach_ms, dma > 0.0 ? dma : reach_ms) / bus_misses);
    }
    const double bus_ms = pcie_miss_ms_ > 0.0 ? pcie_miss_ms_ : transfer_ms(layout.max_blob, decode_link_gbps());
    if (cpu_miss_ms_ > 0.0)
        miss_ms_ = bus_ms > 0.0 ? cpu_miss_ms_ * bus_ms / (cpu_miss_ms_ + bus_ms) : cpu_miss_ms_;

    if (prior_usage_.size() == d.usage.size()) {
        for (size_t j = 0; j < d.usage.size(); ++j) {
            const float count = std::max(0.0f, d.usage[j] - prior_usage_[j]);
            decode_usage_[j] = (decode_usage_[j] + count) / 2.0f;
        }
    }
    return true;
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
    for (size_t j = 0; j < host_res.size() && j < decode_usage_.size(); ++j)
        if (host_res[j] >= first) hits += decode_usage_[j];
    if (!more) {
        hits = 0.0;
        const int64_t last = xcache.slots_within(std::min<uint64_t>(mapped + bytes, xcache.full_bytes()));
        for (const auto& [j, slot] : vram_evicted)
            if (slot < last && (size_t) j < decode_usage_.size()) hits += decode_usage_[(size_t) j];
    }
    return hits * miss_ms_;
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
    if (want < live && arena.bytes_for(want) < arena.mapped_bytes()) {
        target = want;
    } else if (clock_trial_from_ > 0) {
        if (clock_warming_) {
            clock_warming_ = false;
            return true;
        }
        if (clock_before_ms_ - qsa_ms <= clock_price_ms_) {
            target = clock_trial_from_;
            clock_retry_ = false;
        }
        clock_trial_from_ = 0;
    } else if (clock_retry_ && live < want && qsa_ms > 0.0 && !changed) {
        // Try the VMM extents that cover the measured missed working set, then keep them only
        // if the subsequent miss time falls by more than those extents cost in expert misses.
        const auto shape = basalt::kernels::qsa_real_shapes();
        const auto bytes = basalt::kernels::kv_block_bytes(shape, main.kv_k8v5 ? basalt::kernels::kKvK8V5 : basalt::kernels::kKvInt8);
        const auto missing_pages = (int64_t) (qsa_ms * decode_link_gbps() * bytes_per_gbps_ms / (bytes * ss.qsa_alloc));
        target = (int32_t) std::min<int64_t>(want, live + std::max<int64_t>(1, missing_pages));
    }
    if (target == live) return true;
    uint64_t add = 0;
    for (int64_t j = 0; j < ss.qsa_alloc; ++j)
        add += ss.qsa_states[ss.qsa_ord0 + j].clock_arena->grow_bytes(target);
    if (add > 0) {
        const double cost = expert_tail_ms(add, true);
        if (cost >= qsa_ms) return true;
        if (!graph_room(add, err, "QSA CLOCK pool")) {
            if (!kv_short) return false;
            err.clear();
            return true;
        }
        clock_price_ms_ = cost;
        clock_before_ms_ = qsa_ms;
        clock_trial_from_ = live;
        clock_warming_ = true;
    }
    if (!commit_settle(err) || !kv_drain(err)) return false;
    for (int64_t j = 0; j < ss.qsa_alloc; ++j)
        if (!basalt::core::qsa_resize_clock(ss.qsa_states[ss.qsa_ord0 + j], target, err)) return false;
    if (add == 0 && !cache_regrow(err)) return false;
    basalt::log::info("basalt resource", "QSA CLOCK %d -> %lld slots, miss %.2f ms/window, expert tail %.2f ms/window",
                      live, (long long) arena.cells(), qsa_ms, clock_price_ms_);
    return true;
}

bool QfnEngine::plan_decode_round(std::vector<int>& slots, const std::vector<int64_t>& remaining, std::string& err) {
    auto& d = drive.d;
    if (d.live_pcie_fraction < 0.0 || bslot_ss.empty()) return true;
    if (!df2_flush(err) || !commit_settle(err)) return false;

    const bool changed = planned_slots_ != slots;
    planned_slots_ = slots;
    if (df_on || mtp_on) {
        if (changed) {
            live_draft_ = false;
            nondraft_rate_ = 0.0;
        } else if (draft_round_ms_ > 0.0 && draft_round_kept_ > 0) {
            if (nondraft_rate_ <= 0.0 && draft_round_offered_ == 0) {
                nondraft_rate_ = draft_round_kept_ / draft_round_ms_;
                live_draft_ = true;
            } else if (draft_round_offered_ > 0) {
                const uint64_t ring_bytes = df_on ? dflash2.ring_set_bytes() * slots.size() : 0;
                live_draft_ = draft_pays((double) draft_round_kept_, draft_round_ms_,
                                         expert_tail_ms(ring_bytes, false), nondraft_rate_);
            }
        }
        draft_round_ms_ = 0.0;
        draft_round_kept_ = draft_round_offered_ = 0;
    }
    if (decode_usage_.size() != d.usage.size()) decode_usage_.assign(d.usage.size(), 0.0f);
    prior_usage_ = d.usage;
    int64_t working_pages = 0;
    uint64_t gdn_bus_bytes = 0;
    const size_t page = basalt::kernels::qsa_real_shapes().page_size;
    for (int b : slots) {
        const auto& s = slot_state(b);
        working_pages += (std::max<int64_t>(0, basalt::core::session_kv_cells(s)) + page - 1) / page;
        if (s.gdn_tier2) gdn_bus_bytes += s.gdn_alloc * basalt::core::gdn_rec_bytes(g, s.gdn_bf16);
    }

    uint64_t misses = 0;
    double miss_bytes = 0.0;
    auto shape = basalt::kernels::qsa_real_shapes();
    shape.n_head_kv = g.n_head_kv;
    shape.head_dim = g.head_dim;
    for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
        const auto& st = ss.qsa_states[ss.qsa_ord0 + j];
        if (st.clock_arena == nullptr) continue;
        misses += basalt::kernels::kv_stream_counters(st.map).misses;
        miss_bytes = basalt::kernels::kv_block_bytes(shape, st.kv_k8v5 ? basalt::kernels::kKvK8V5 : basalt::kernels::kKvInt8);
    }

    const double link = decode_link_gbps();
    const double h2d = gdn_h2d_gbps_ > 0.0 ? gdn_h2d_gbps_ : link;
    const double d2h = gdn_d2h_gbps_ > 0.0 ? gdn_d2h_gbps_ : link;
    const double qsa_ms = transfer_ms((uint64_t) (miss_bytes * (misses >= last_qsa_misses_ ? misses - last_qsa_misses_ : 0)), link);
    last_qsa_misses_ = misses;
    const double gdn_ms = std::max(transfer_ms(gdn_bus_bytes, h2d), transfer_ms(gdn_bus_bytes, d2h));
    if (!ver.zero_doorbell() && cpu_miss_ms_ > 0.0 && link > 0.0) {
        double n = 0.0;
        for (size_t j = 0; j < host_res.size() && j < decode_usage_.size(); ++j)
            if (host_res[j] < 0) n += decode_usage_[j];
        const double bus = pcie_miss_ms_ > 0.0 ? pcie_miss_ms_
            : transfer_ms(basalt::kernels::cpu::expert_layout().max_blob, link);
        const double share = equilibrium_pcie_fraction(n, cpu_miss_ms_, bus, qsa_ms + gdn_ms);
        const int units = (int) std::lround(256.0 * share);
        if (units != d.pcie_num && !ver.set_staged_fraction(units / 256.0)) {
            err = "updating the live PCIe share failed";
            return false;
        }
        d.pcie_num = units;
        d.live_pcie_fraction = units / 256.0;
        o.pcie_frac = d.live_pcie_fraction;
    }

    if (!plan_clock(working_pages, qsa_ms, changed, err)) return false;
    if (h2d <= 0.0 || d2h <= 0.0 || measured_windows_ == 0) return true;
    bool released = false;
    for (size_t i = 0; i < slots.size(); ++i) {
        auto& s = slot_state(slots[i]);
        if (s.gdn_device_arena == nullptr || basalt::core::session_kv_cells(s) <= 0) continue;
        const uint64_t bytes = s.gdn_alloc * basalt::core::gdn_rec_bytes(g, s.gdn_bf16);
        const uint64_t device_bytes = s.gdn_device_arena->bytes_for(s.gdn_device_arena->max_cells());
        const double window_saved = std::max(transfer_ms(bytes, h2d), transfer_ms(bytes, d2h));
        const double price = expert_tail_ms(device_bytes, s.gdn_tier2);
        if (s.gdn_tier2 ? !gdn_promotion_pays(window_saved, price, remaining[i], transfer_ms(bytes, h2d))
                        : price <= window_saved) continue;
        if (!s.gdn_tier2 && !kv_drain(err)) return false;
        if (s.gdn_tier2 && !graph_room(device_bytes, err, "GDN Tier-1 promotion")) {
            if (!kv_short) return false;
            err.clear();
            continue;
        }
        solo_leave(err);
        double copy_ms = 0.0;
        if (!basalt::core::slot_gdn_migrate(s, !s.gdn_tier2, adapt_stream, copy_ms, err)) return false;
        if (copy_ms > 0.0) observe(s.gdn_tier2 ? gdn_d2h_gbps_ : gdn_h2d_gbps_, bytes / (copy_ms * bytes_per_gbps_ms));
        released = released || s.gdn_tier2;
        basalt::log::info("basalt resource", "slot %d GDN Tier-%d, copy %.2f ms, ring %.2f ms/window, expert tail %.2f ms/window",
                          slots[i], s.gdn_tier2 ? 2 : 1, copy_ms, window_saved, price);
    }
    const int tier2 = (int) std::count_if(slots.begin(), slots.end(),
                                         [&](int b) { return slot_state(b).gdn_tier2; });
    if (released && !cache_regrow(err)) return false;
    if (tier2 == 0 && ver.gdn_ring_mapped_bytes() > 0) {
        if (!ver.trim_gdn_ring(0, err) || !cache_regrow(err)) return false;
    }
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
