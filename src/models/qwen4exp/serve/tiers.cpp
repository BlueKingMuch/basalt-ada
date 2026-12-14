// src/models/qwen4exp/serve/tiers.cpp - tiers operations for the persistent engine.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_engine.hpp"
#include "basalt/platform/dynlib.hpp"

namespace basalt::models::qwen4exp::serve {

namespace {
bool sync_event(cudaEvent_t ev, const char* what) {
    const cudaError_t e = cudaEventSynchronize(ev);
    if (e != cudaSuccess) {
        basalt::log::error("basalt serve", "%s: %s", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}
}  // namespace

void QfnEngine::res_upload() {
    if (d_res != nullptr)
        res_put(d_res);
    for (auto& st : stages) {
        const basalt::core::OnDevice on(st->dev);
        res_put(st->d_res);
    }
}

namespace {
// NVML topology levels below HOSTBRIDGE share a PCIe switch. Keep all
// cards on one budget if the driver cannot establish independent paths.
void root_groups(const std::vector<int>& devices, std::vector<basalt::core::plan::Migration::Lane>& lanes) {
    if (devices.size() < 2) return;
    const auto lib = basalt::platform::DynLib::open_nvml();
    if (!lib) return;
    const auto init = lib.sym<int (*)()>("nvmlInit_v2");
    const auto shut = lib.sym<int (*)()>("nvmlShutdown");
    const auto handle = lib.sym<int (*)(const char*, void**)>("nvmlDeviceGetHandleByPciBusId_v2");
    const auto ancestor = lib.sym<int (*)(void*, void*, int*)>("nvmlDeviceGetTopologyCommonAncestor");
    if (!init || !shut || !handle || !ancestor || init()) return;
    std::vector<void*> cards(devices.size());
    std::vector<size_t> roots(devices.size());
    bool ok = true;
    for (size_t i = 0; i < devices.size() && ok; ++i) {
        std::string id;
        ok = basalt::core::device_pci_bus_id(devices[i], id) && !handle(id.c_str(), &cards[i]);
        roots[i] = i;
        for (size_t j = 0; j < i && ok; ++j) {
            int level = 0;
            constexpr int host_bridge = 30;  // NVML_TOPOLOGY_HOSTBRIDGE
            ok = !ancestor(cards[i], cards[j], &level);
            if (level < host_bridge) { roots[i] = roots[j]; break; }
        }
    }
    shut();
    if (ok) for (size_t i = 0; i < devices.size(); ++i) lanes[i].root = roots[i];
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void sample_rate(double& estimate, double value) {
    if (value > 0) estimate = estimate > 0 ? (estimate + value) / 2 : value;
}
}  // namespace

void QfnEngine::reset_migration() {
    if (!adapt_fast || drive.d.usage.empty() || all_experts_resident) return;
    std::vector<size_t> bytes;
    for (int64_t l = 0; l < g.n_layers; ++l) bytes.push_back(basalt::kernels::cpu::expert_layout().blob_bytes(l));
    migration_.reset(bytes, g.n_expert);
    recent_hit_.assign(drive.d.usage.size(), 0);
    prices_ = {};
    learned_windows_ = planned_windows_ = 0;
    migration_peers_.clear();
    int primary = 0;
    cudaGetDevice(&primary);
    std::vector<int> devices{primary};
    prices_.lanes.push_back({});
    prices_.lanes.front().bytes_ms = main_link_gbps * 1e6;
    prices_.lanes.front().limit = o.adapt_swaps_set ? o.adapt_swaps : -1;
    const auto add = [&](basalt::core::PeerExperts& p, size_t index) {
        if (!p.valid()) return;
        devices.push_back(p.device());
        migration_peers_.push_back(&p);
        auto& lane = prices_.lanes.emplace_back();
        if (index < o.peer_link_gbps.size()) lane.bytes_ms = o.peer_link_gbps[index] * 1e6;
        lane.limit = o.peer_adapt_swaps;
        lane.exclusive = p.exclusive();
    };
    add(peer, 0);
    for (size_t i = 0; i < xpeers.size(); ++i) add(*xpeers[i], i + 1);
    root_groups(devices, prices_.lanes);
    memory_rates_.clear();
    for (size_t i = 0; i < devices.size(); ++i) {
        const auto rates = basalt::core::device_rates(devices[i]);
        auto& lane = prices_.lanes[i];
        if (lane.bytes_ms <= 0) lane.bytes_ms = rates.link_bytes / 1000;
        memory_rates_.push_back(rates.mem_bytes / 1000);
        basalt::log::info("basalt migration", "device=%d root=%zu link_GBps=%.3f", devices[i], lane.root, lane.bytes_ms / 1e6);
    }
}

void QfnEngine::observe_migration(const basalt::core::plan::Traffic& exposed_stage) {
    // Smooth over the geometric mean of the routing recurrence interval
    // and the remaining request lifetime. A large batch revisits sooner.
    const auto& usage = drive.d.usage;
    const double recurrence = std::max(1.0, g.n_expert / ((double) window_.rows * g.n_expert_used));
    const double span = std::sqrt(recurrence * std::max(recurrence, migration_remaining_));
    fast_decay = o.adapt_decay_set ? o.adapt_decay : (float) std::exp(-1 / span);
    const bool new_cycle = learned_windows_ == planned_windows_;
    ++learned_windows_;

    std::vector<size_t> hits(migration_peers_.size());
    const auto& layout = basalt::kernels::cpu::expert_layout();
    double bytes = 0, host_bytes = 0;
    size_t host = 0;
    for (size_t i = 0; i < usage.size(); ++i) {
        if (usage[i] <= prior_usage_[i]) continue;
        const double blob = layout.blob_bytes(i / g.n_expert);
        bytes += blob;
        if (host_res[i] >= 0) continue;
        size_t j = 0;
        for (; j < hits.size(); ++j)
            if (migration_peers_[j]->residency()[i] >= 0) { ++hits[j]; break; }
        if (j == hits.size()) { ++host; host_bytes += blob; }
    }
    auto& w = prices_;
    auto& main = w.lanes.front();
    // In replay mode use only topology and routed work. Wall clocks,
    // copy completion times and capture order must not affect placement.
    if (o.reproducible) {
        w.cover_ms = memory_rates_[0] > 0 ? bytes / memory_rates_[0] : 0;
        w.host_per_hit_ms = host && main.bytes_ms > 0 ? host_bytes / host / main.bytes_ms : 0;
        for (size_t i = 1; i < w.lanes.size(); ++i)
            w.lanes[i].tail_per_hit_ms = memory_rates_[i] > 0 ? layout.max_blob / memory_rates_[i] : 0;
    } else {
        const auto& obs = window_;
        w.cover_ms = obs.gpu_core_ms;
        // The stage tail was already subtracted from gpu_core_ms.
        // Only the covered share competes with refills during that span.
        main.occupied_bytes = obs.host.bytes_during_core(exposed_stage);
        const double cpu = std::min(obs.cpu_tail_ms, obs.host.marginal_ms);
        w.host_per_hit_ms = host ? (cpu + exposed_stage.ms) / host : 0;
        // An exchange also consumes host memory bandwidth. Price its
        // overlap with the measured CPU duty cycle at the exposed rate.
        const double ram = host_bytes && obs.wall_ms > 0
            ? cpu / host_bytes * std::min(1.0, obs.cpu_ms / obs.wall_ms) : 0;
        main.interference_ms_per_byte = ram * (src.complement_ready() ? 2 : 1);
        // A window past the device-planned tail's rows fetches its staged
        // experts on its own stream. A refill shares the link with that
        // fetch for the part of the window it holds up a layer.
        const double link = decode_link_gbps() * 1e6;
        if (past_tail((int) obs.rows) && link > 0 && obs.wall_ms > 0)
            main.interference_ms_per_byte += exposed_stage.ms / obs.wall_ms / link;
        for (size_t i = 0; i < hits.size(); ++i) {
            auto& lane = w.lanes[i + 1];
            // A common uplink is priced one window at a time alongside
            // the main card. Otherwise integrate actual service and traffic
            // over the entire interval since the last placement decision.
            if (new_cycle || lane.root == main.root) lane.cycle_ms = lane.occupied_bytes = 0;
            lane.cycle_ms += obs.gpu_core_ms;
            lane.tail_per_hit_ms = 0;
            lane.interference_ms_per_byte = ram * (lane.exclusive ? 2 : 1);
            for (const auto& p : obs.peers) {
                if (p.device != migration_peers_[i]->device()) continue;
                lane.occupied_bytes += p.link.covered.bytes + p.link.exposed.bytes;
                // Peer refills compete with the serving kernel. Price the
                // transfer time only for the fraction of this window for
                // which the peer alone held up the layer join.
                const double exposed = std::min(p.link.exposed.ms, p.link.marginal_ms);
                if (lane.bytes_ms > 0 && obs.wall_ms > 0)
                    lane.interference_ms_per_byte += exposed / obs.wall_ms / lane.bytes_ms;
                if (hits[i]) lane.tail_per_hit_ms = exposed / hits[i];
            }
        }
    }
    // Decay by the fraction of the primary cache that could have been
    // refilled during this window. A request boundary does not reset it.
    const double service = w.cover_ms * main.bytes_ms;
    const auto mapped = xcache.mapped_bytes();
    if (mapped > 0 && service > 0) {
        const float step = (float) -std::expm1(-service / mapped);
        for (size_t i = 0; i < usage.size(); ++i) {
            const float hit = usage[i] > prior_usage_[i];
            recent_hit_[i] += step * (hit - recent_hit_[i]);
        }
    }
}

std::string QfnEngine::migration_note() const {
    std::ostringstream s;
    s << "migration primary=" << ba_swaps << " ms=" << ba_ms
      << " peer_victims=" << migration_.confirmed_victims() << " cover_ms=" << prices_.cover_ms
      << " host_ms=" << prices_.host_per_hit_ms;
    for (size_t i = 0; i < prices_.lanes.size(); ++i) {
        const auto& lane = prices_.lanes[i];
        if (i) s << " peer" << i << "=" << migration_peers_[i - 1]->swaps() << " tail_ms=" << lane.tail_per_hit_ms;
        s << " GBps=" << lane.bytes_ms / 1e6 << " launch_ms=" << lane.launch_ms;
    }
    return s.str();
}

void QfnEngine::apply_pending(bool wait) {
    if (peer.valid()) {
        if (!wait) peer.apply_pending(wait);
        else if (peer_landing) { peer.apply_pending(true); peer_landing = false; }
        else if (peer.has_pending()) { peer.issue_pending(true); peer_landing = true; }
    }
    for (size_t q = 0; q < xpeers.size(); ++q) {
        basalt::core::PeerExperts& x = *xpeers[q];
        if (!x.valid()) continue;
        if (!wait) x.apply_pending(wait);
        else if (xlanding[q]) { x.apply_pending(true); xlanding[q] = 0; }
        else if (x.has_pending()) { x.issue_pending(true); xlanding[q] = 1; }
    }
}

double QfnEngine::expected_kept() const {
    const bool draft = S > 1 && (df_on ? !df_cobatch_no_draft() : draft_cells());
    return draft && bt_slotwin ? std::max(1.0, (double) bt_tokens / bt_slotwin) : 1;
}

int QfnEngine::expected_rows(int64_t remaining) const {
    const int width = remaining > 0 ? (int) std::min<int64_t>(remaining, S) : S;
    return std::clamp((int) std::lround(expected_kept()), 1, std::max(1, width));
}

void QfnEngine::protect_parked(int64_t remaining) {
    auto& score = migration_.parked;
    const double link = prices_.lanes.empty() ? 0 : prices_.lanes.front().bytes_ms;
    if (!conversations_ || !conversations_->size() || !demand_.size() || link <= 0 || !xcache.mapped_bytes()) {
        parked_profiles_.clear();
        score = recent_hit_;
        return;
    }
    const double refill = xcache.mapped_bytes() / link;
    // In replay, one logical tick is the service time of a routed row
    // using the device's memory bandwidth. Waiting on the user costs zero.
    const auto now = o.reproducible ? 0 : basalt::core::conversation_monotonic_ns();
    double row_ms = 0;
    if (o.reproducible && memory_rates_[0] > 0) {
        const auto& layout = basalt::kernels::cpu::expert_layout();
        for (int l = 0; l < g.n_layers; ++l) row_ms += layout.blob_bytes(l) * g.n_expert_used / memory_rates_[0];
    }
    // The RAM queue is in admission order. Merge it with the decoded
    // profiles, dropping departures and unpacking each new admission once.
    score.assign(demand_.size(), 0);
    double total = 0, peak = 0;
    auto it = parked_profiles_.begin();
    for (const auto& entry : conversations_->entries()) {
        while (it != parked_profiles_.end() && it->first < entry.park_id) it = parked_profiles_.erase(it);
        if (it == parked_profiles_.end() || it->first != entry.park_id) {
            it = parked_profiles_.try_emplace(it, entry.park_id);
            const auto& bytes = entry.live.state_a;
            if (bytes.size() >= kHeadBytes + demand_.bytes())
                demand_.load(it->second, bytes.data() + kHeadBytes, bytes.size() - kHeadBytes);
        }
        const auto& parked = (it++)->second;
        if (!parked.mass) continue;
        const double idle = o.reproducible ? (conversations_->epoch() - entry.parked_epoch) * row_ms
                                           : (now - entry.parked_at) / 1e6;
        const float weight = (float) (refill / (idle + refill));
        total += weight;
        peak = std::max(peak, (double) weight);
        for (size_t i = 0; i < score.size(); ++i) score[i] += weight * parked.p[i];
    }
    parked_profiles_.erase(it, parked_profiles_.end());
    migration_.finish_parked(total, peak, expected_rows(remaining), recent_hit_);
}

// Both sides of the KV restore already fence the cards. Reuse those
// publication boundaries if the preceding request left a copy in flight.
// Never drain a new eviction merely to start a wakeup.
bool QfnEngine::resume_fence(std::string& err) {
    if (!resume_.remaining) return true;
    if (xq_stage) {
        if (xq_stage == 2 && std::any_of(xq.begin(), xq.end(), [](const auto& x) { return x.source > 0; }))
            return true;  // leave synchronous peer reassignment to its ordinary boundary
        if (!xq_advance()) { err = "pending prefix exchange failed"; return false; }
        if (xq_stage == 2) {
            ver.flush_post_launch();
            return true;
        }
    }
    if (!wake_prefix()) { err = "prefix refill failed"; return false; }
    return true;
}

bool QfnEngine::wake_prefix() {
    const auto r = std::exchange(resume_, {});
    if (!r.remaining || held_read_ || xq_stage || every_expert_vram() || prices_.cover_ms <= 0) return true;
    std::vector<Demand::Active> hot{{&r.prefix, expected_rows(r.remaining)}};
    for (int b : r.active) {
        flush_slot_routes(b);
        hot.push_back({&routes_[b].profile, 1});
    }
    demand_.predict(hot, migration_.forecast);
    return xq_round(r.remaining);
}

bool QfnEngine::xq_round(int64_t remaining) {
    // All candidates in this round see the same mappings. A peer refill
    // owns both endpoints until it publishes, including the evict phase.
    xq.clear();
    const bool wake = remaining > 0;
    if (!wake) {
        planned_windows_ = learned_windows_;
        for (size_t i = 0; i < heat.size(); ++i) heat[i] += drive.d.usage[i];
        for (float& v : drive.d.usage) v *= fast_decay;
        // The current admission and accepted rows determine the lifetime.
        // Using the previous window's estimate could publish a short turn's
        // eviction and refill only after that turn has already ended.
        prices_.useful_windows = std::min(std::max(0.0, migration_remaining_ - 2), 1.0 / (1.0 - fast_decay));
        if (prices_.useful_windows <= 0) return true;
    }
    std::vector<int> owners(host_res.size(), Migration::host);
    for (size_t i = 0; i < owners.size(); ++i) if (host_res[i] >= 0) owners[i] = 0;
    for (size_t i = 0; i < migration_peers_.size(); ++i) {
        auto& p = *migration_peers_[i];
        auto& lane = prices_.lanes[i + 1];
        double bytes, ms;
        if (!o.reproducible && p.copy_time(bytes, ms)) sample_rate(lane.bytes_ms, bytes / ms);
        const bool busy = p.has_pending();
        lane.limit = busy ? 0 : o.peer_adapt_swaps;
        const auto& res = p.residency();
        for (size_t j = 0; j < res.size(); ++j)
            if (res[j] >= 0 && owners[j] == Migration::host) owners[j] = busy ? Migration::busy : (int) i + 1;
        if (busy) {
            for (size_t j : p.incoming()) {
                owners[j] = Migration::busy;
                lane.occupied_bytes += basalt::kernels::cpu::expert_layout().blob_bytes(j / g.n_expert);
            }
        }
    }
    protect_parked(remaining);
    Migration::Window restore;
    if (wake) {
        restore = prices_;
        restore.useful_windows = remaining / expected_kept();
        migration_.price_wake(restore, owners, memory_rates_.front(), src.complement_ready());
    }
    const auto moves = migration_.select(wake ? restore : prices_, owners, host_res);
    const auto& lay = basalt::kernels::cpu::expert_layout();
    using Exchange = basalt::core::PeerExperts::Exchange;
    std::vector<std::vector<Exchange>> peer_moves(migration_peers_.size());
    const auto start = Clock::now();
    for (const auto& m : moves) {
        const Exchange s{(int32_t) (m.in / g.n_expert), (int32_t) (m.in % g.n_expert),
                         (int32_t) (m.out / g.n_expert), (int32_t) (m.out % g.n_expert)};
        // A peer-to-primary promotion needs a blocking peer reassignment.
        // Leave it and any pageable or file-backed transfers to decode.
        if (wake && (m.from != Migration::host || !srcp->pinned(s.layer, s.in) ||
                     (src.complement_ready() && !src.complement_pinned()))) continue;
        if (m.to) {
            peer_moves[m.to - 1].push_back(s);
            continue;
        }
        const int32_t slot = host_res[m.out];
        const bool p2p = m.from > 0 && migration_peers_[m.from - 1]->exclusive() && !src.has_resident(s.layer, s.in);
        // A loanable slot must retain a RAM copy for the prompt path.
        if (p2p && src.has_resident(s.lout, s.out)) continue;
        const bool xchg = src.complement_ready() && !src.has_resident(s.lout, s.out);
        uint64_t off = 0;
        if (xchg) {
            uint8_t* dst = src.spare_take(s.lout, off);
            if (!dst) { ++xq_noplace; continue; }
            if (cudaMemcpyAsync(dst, xcache.device_slot(slot), lay.blob_bytes(s.lout),
                                cudaMemcpyDeviceToHost, adapt_stream) != cudaSuccess) {
                (void) cudaStreamSynchronize(adapt_stream);
                src.spare_return(s.lout, off);
                for (const auto& x : xq) if (x.xchg) src.spare_return(x.lout, x.off);
                xq.clear();
                return false;
            }
        }
        xq.push_back({s.layer, s.in, s.out, s.lout, slot, off, xchg, p2p, m.from});
    }
    if (!xq.empty()) {
        xq_swapped += (int64_t) xq.size();
        cudaEventRecord(adapt_ev, adapt_stream);
        xq_stage = 1;
        refill_charge_ms_ = elapsed(start);
    }
    for (size_t i = 0; i < peer_moves.size(); ++i) {
        if (peer_moves[i].empty()) continue;
        const auto queue = Clock::now();
        std::string err;
        if (!migration_peers_[i]->queue_swaps(peer_moves[i], err)) {
            basalt::log::error("basalt serve", "%s", err.c_str());
            return false;
        }
        if (!o.reproducible) sample_rate(prices_.lanes[i + 1].launch_ms, elapsed(queue) / peer_moves[i].size());
    }
    if (wake) {
        wake_pending_ = !xq.empty();
        size_t peers = 0;
        for (const auto& p : peer_moves) peers += p.size();
        if (basalt::core::exp_flag("resource_trace", 0))
            basalt::log::info("basalt demand", "wake remaining=%lld cover_ms=%.3f proposed=%zu primary=%zu peer=%zu "
                              "previous_host_ms=%.6f host_ms=%.6f", (long long) remaining, restore.cover_ms,
                              moves.size(), xq.size(), peers, prices_.host_per_hit_ms, restore.host_per_hit_ms);
    }
    return true;
}

bool QfnEngine::xq_advance() {
    if (xq_stage == 0) return true;
    ba_join();
    if (xq_stage == 2) ver.flush_post_launch();
    if (!sync_event(adapt_ev, "adaptive advance sync")) return false;
    // The transfer rate already includes time waiting for the copies.
    // Charge submission and publication on the engine thread separately.
    const auto start = Clock::now();
    if (xq_stage == 1) {
        for (size_t i = 0; i < xq.size(); ++i) {
            const XSwap& x = xq[i];
            // a peer tier that dropped its own copy of the victim this round may have landed it in RAM first: the
            // victim is in RAM then, and the place taken for it goes back
            if (x.xchg && src.has_resident(x.lout, x.out)) src.spare_return(x.lout, x.off);
            else if (x.xchg && !src.spare_land(x.lout, x.out, x.off)) {
                basalt::log::error("basalt serve", "an evicted expert has no RAM place (layer %d, expert %d)",
                             (int) x.lout, (int) x.out);
                for (size_t j = i; j < xq.size(); ++j)
                    if (xq[j].xchg) src.spare_return(xq[j].lout, xq[j].off);
                res_upload();
                xq.clear();
                xq_stage = 0;
                return false;
            }
            host_res[(size_t) x.lout * g.n_expert + x.out] = basalt::core::kNotResident;
        }
        {   // the residency uploads go ahead of the incoming copies in the copy queue
            std::string perr;
            if (!ver.dm_presync(perr)) basalt::log::warn("basalt serve", "%s", perr.c_str());
            res_upload();
            ver.dm_fence(adapt_stream);
        }
        cudaEventRecord(refill_start, adapt_stream);
        bool deferred = false;
        for (const XSwap& x : xq) {
            if (!x.p2p) { deferred = true; continue; }
            std::string perr;
            if (!migration_peers_[x.source - 1]->copy_to(x.layer, x.in, xcache.device_slot(x.slot), adapt_stream, perr)) {
                basalt::log::error("basalt serve", "%s", perr.c_str());
                return false;
            }
        }
        xq_copy_ok.assign(xq.size(), 1);
        if (deferred) {   // the RAM copies are queued once the next window is launched, and run beside it
            auto copies = [this] {
                const auto& lay2 = basalt::kernels::cpu::expert_layout();
                for (size_t idx = 0; idx < xq.size(); ++idx) {
                    const XSwap& x = xq[idx];
                    if (x.p2p) continue;
                    const uint8_t* b = srcp->blob(x.layer, x.in);
                    if (b == nullptr || cudaMemcpyAsync(xcache.device_slot(x.slot), b, (size_t) lay2.blob_bytes(x.layer),
                                                        cudaMemcpyHostToDevice, adapt_stream) != cudaSuccess) {
                        xq_copy_ok[idx] = 0;
                        basalt::log::warn("basalt serve", "adaptive swap copy failed (layer %d, slot %d): %s",
                                     (int) x.layer, (int) x.slot, cudaGetErrorString(cudaGetLastError()));
                    }
                }
                cudaEventRecord(adapt_ev, adapt_stream);
#if defined(_WIN32)
                if (basalt::core::diagnostics().zero_doorbell) (void) cudaStreamQuery(adapt_stream);
#else
                (void) cudaStreamQuery(adapt_stream);
#endif
            };
            // a copy from pageable RAM holds the calling thread until the copy runs, and a window launched ahead of it
            // waits for that thread to serve its rings: such a round's copies are queued here, before the window
            if (std::all_of(xq.begin(), xq.end(), [&](const XSwap& x) { return x.p2p || srcp->pinned(x.layer, x.in); }))
                ver.set_post_launch(std::move(copies));
            else
                copies();
        } else {
            cudaEventRecord(adapt_ev, adapt_stream);
#if defined(_WIN32)
            if (basalt::core::diagnostics().zero_doorbell) (void) cudaStreamQuery(adapt_stream);
#else
            (void) cudaStreamQuery(adapt_stream);
#endif
        }
        xq_stage = 2;
        refill_charge_ms_ += elapsed(start);
        return true;
    }
    if (!o.reproducible) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, refill_start, adapt_ev) == cudaSuccess && ms > 0) {
            double bytes = 0;
            for (const auto& x : xq) bytes += basalt::kernels::cpu::expert_layout().blob_bytes(x.layer);
            sample_rate(prices_.lanes.front().bytes_ms, bytes / ms);
        }
    }
    for (size_t i = 0; i < xq.size(); ++i) {
        const XSwap& x = xq[i];
        if (!xq_copy_ok[i]) continue;
        host_res[(size_t) x.layer * g.n_expert + x.in] = x.slot;
        // A peer promotion already gives its own slot to the victim below.
        // A host promotion leaves a RAM copy eligible for the next round.
        if (x.source == Migration::host && !migration_peers_.empty())
            migration_.evicted((size_t) x.lout * g.n_expert + x.out);
        if (x.xchg && !x.p2p) src.spare_release(x.layer, x.in);
        srcp->release(x.layer, x.in);
    }
    res_upload();
    for (size_t i = 0; i < xq.size(); ++i) {   // a promoted expert's peer slot takes the one CUDA0 gave up, from any layer
        const XSwap& x = xq[i];
        if (x.source <= 0 || (i < xq_copy_ok.size() && xq_copy_ok[i] == 0)) continue;
        std::string perr;
        if (!migration_peers_[x.source - 1]->reassign(x.layer, x.in, x.lout, x.out, srcp->blob(x.lout, x.out), perr))
            basalt::log::warn("basalt serve", "%s", perr.c_str());
    }
    if (!o.reproducible)
        sample_rate(prices_.lanes.front().launch_ms, (refill_charge_ms_ + elapsed(start)) / xq.size());
    xq.clear();
    xq_copy_ok.clear();
    wake_pending_ = false;
    xq_stage = 0;
    return true;
}

bool QfnEngine::xq_drain() {
    while (xq_stage != 0)
        if (!xq_advance()) return false;
    return true;
}

int QfnEngine::init_tiers() {
    all_experts_resident = !host_res.empty() &&
        std::all_of(host_res.begin(), host_res.end(), [](int32_t r) { return r >= 0; });
    if (o.adapt_every > 0 && o.adapt_swaps > 0 && !all_experts_resident)
        drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);

    if (!o.expert_profile_save.empty() && !all_experts_resident) {
        if (drive.d.usage.empty() || host_res.empty())
            basalt::log::warn("basalt serve", "--expert-profile-save needs the adaptive tier (--adapt-every and "
                                 "--adapt-swaps above 0) and an expert profile: nothing will be saved");
        else
            heat.assign(drive.d.usage.size(), 0.0);
    }
    profile_saved_at = Clock::now();
    adapt_stream = nullptr;
    if (cudaStreamCreateWithFlags(&adapt_stream, cudaStreamNonBlocking) != cudaSuccess) {
        basalt::log::error("basalt serve", "cannot create the refill stream");
        return 1;
    }

    adapt_ev = nullptr;
    if (!drive.d.usage.empty() && (cudaEventCreate(&adapt_ev) != cudaSuccess ||
                                   cudaEventCreate(&refill_start) != cudaSuccess)) {
        basalt::log::error("basalt serve", "cannot create the refill event");
        return 1;
    }

    // the peer's swaps land a window after their copies are queued, so no window waits for a copy
    peer_landing = false;
    xlanding = std::vector<uint8_t>(xpeers.size(), 0);

    // Evict to RAM, refill the slot, then publish the new mapping at a window boundary.
    // A non-captured or cacheless engine has no mutable graph mapping.
    adapt_fast = !multi_gpu && !host_res.empty() && !all_experts_resident;
    fast_decay = o.adapt_decay;
    reset_migration();

    peer_excl = o.peer_exclusive && peer.valid() && src.complement_ready();
    // The KV loan region still uses a single pool only for homogeneous slots.
    xq_across = xpeers.empty() && !peer_excl;
    for (int64_t l = 1; xq_across && l < g.n_layers; ++l)
        xq_across = basalt::kernels::cpu::expert_layout().blob_bytes(l) == basalt::kernels::cpu::expert_layout().blob_bytes(0);

    xq_stage = 0;   // 0 idle, 1 evictions copying to RAM, 2 incoming experts copying to their slots
    xq_swapped = 0;
    xq_noplace = 0;

    return 0;
}

}  // namespace basalt::models::qwen4exp::serve
