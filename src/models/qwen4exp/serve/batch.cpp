// src/models/qwen4exp/serve/batch.cpp - the batch slots' rounds on Flash-Next: the shared rounds (batch_round.cpp) over
// the slots' sessions (slot_session.cpp), with the elastic KV and the adaptive tier between rounds.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_session.hpp"

namespace basalt::models::qwen4exp::serve {

uint64_t QfnEngine::row_hash(int t) {
    lh_buf.resize((size_t) n_vocab);
    if (!ver.copy_logits(t, lh_buf.data())) return 0;
    uint64_t h = 1469598103934665603ull;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(lh_buf.data());
    for (size_t i = 0; i < lh_buf.size(); ++i) { h ^= w[i]; h *= 1099511628211ull; }
    return h;
}

// Before each round of the shared engine: the adaptive tier follows what all the slots' rows route (a round every
// --adapt-every windows).  Its steps are taken once their copies are done; the copies out of the RAM tier (which may read the
// experts file) are queued from a worker thread beside the windows, so no window waits for one.
bool QfnEngine::round_begin(int running, std::string& e) {
    if (!keep_own_ && reading_.empty()) {   // the buffers a read kept for the admission that followed it
        if (!release_kept_own()) { e = "prefill: private buffer release failed"; return false; }
    }
    // A terminal window or prompt lookup may have declined an already queued draft.
    drain_auto_draft();
    const Clock::time_point rb0 = Clock::now();
    if (running <= 0) {
        slots_running_ = 0;
        migration_.forecast.hit.clear();
        qsa_working_pages_ = 0;
        kv_keep_routed = false;
        last_window_end_ = Clock::time_point{};
        round_rb0_ = Clock::time_point{};
        cobatch_telemetry_note();
        planned_slots_.clear();
        draft_slots_.clear();
        quantum_fifo_.clear();
        quantum_group_.clear();
        quantum_left_ = quantum_size_ = quantum_width_ = 0;
        live_draft_ = true;
        plain_sample_ = false;
        if (df_on) dflash2.forget_samples();
        if (o.kv_resident_auto && !o.reproducible && !plan_clock(0, 0.0, true, e)) return false;
        if (regrow_due_ && (!kv_drain(e) || !cache_regrow(e))) return false;
        regrow_due_ = false;
        planner_telemetry_note();
        return true;
    }
    round_rb0_ = rb0;
    if (bt_windows >= 256) {   // the engine's share of a round and the window's, over the last 256 windows
        const double w = (double) bt_windows;
        basalt::log::info("basalt batch", "%lld windows, %.2f rows each: window %.2f ms (commit %.2f, draft %.2f), between windows %.2f ms, "
                          "round upkeep %.2f ms", (long long) bt_windows, bt_rows / w, bt_run / w, bt_commit / w, bt_draft / w,
                          bt_gap / w, bt_up / w);
        {   // the windows' host side by section, and the experts the CPU served, a window and a layer
            const auto& d = drive.d;
            const DispSnap n1{ver.ms_wait, ver.ms_pool, ver.ms_host, d.ms_plan, d.ms_actq, d.ms_jobs, d.ms_run, d.multi_misses, d.multi_entries, d.cache_hits, d.pcie_experts, d.peer_entries};
            const double L = (double) g.n_layers;
            basalt::log::info("basalt batch", "per window: GPU-reach wait %.2f ms, host per layer %.2f ms (plan %.2f, activations %.2f, jobs %.2f, CPU run %.2f), stage %.2f; "
                              "per layer: %.2f CPU experts (%.2f entries), %.2f VRAM hits, %.2f over PCIe, %.2f on the peer GPU; staged copies %.1f GB/s measured",
                              (n1.wait - bt_ds.wait) / w, (n1.pool - bt_ds.pool) / w, (n1.plan - bt_ds.plan) / w, (n1.actq - bt_ds.actq) / w,
                              (n1.jobs - bt_ds.jobs) / w, (n1.run - bt_ds.run) / w, (n1.host - bt_ds.host) / w,
                              (double) (n1.misses - bt_ds.misses) / (w * L), (double) (n1.entries - bt_ds.entries) / (w * L),
                              (double) (n1.hits - bt_ds.hits) / (w * L), (double) (n1.pcie - bt_ds.pcie) / (w * L), (double) (n1.peer - bt_ds.peer) / (w * L), link_gbps_);
            bt_ds = n1;
        }
        if (batch_adapt) basalt::log::info("basalt batch", "%s", migration_note().c_str());
        if (batch_adapt && basalt::core::exp_flag("resource_trace", 0)) {
            const std::string note = layer_note();
            if (!note.empty()) basalt::log::info("basalt batch", "%s", note.c_str());
        }
        const std::string pr = ver.profile_report();   // --profile: the window's GPU stages
        if (!pr.empty()) basalt::log::raw("basalt batch GPU stages (ms/window):%s\n", pr.c_str());
        basalt::log::info("basalt batch", "per window: %.2f slots, %.2f tokens kept, %.2f drafts offered, %.2f accepted",
                          (double) bt_slotwin / w, (double) bt_tokens / w, (double) bt_dr_off / w, (double) bt_dr_acc / w);
        if (ver.has_gdn_tier2() || ver.qsa_subslices() > 1) {
            basalt::log::info("basalt batch",
                              "co-batch state: gdn_tier2_slots=%d gdn_ring_mib=%.1f df2_rings_active=%d qsa_subslices=%d "
                              "expert_slots=%lld kv_host_mib=%.1f",
                              ver.gdn_tier2_slots(), (double) ver.gdn_ring_mapped_bytes() / 1048576.0,
                              df_on ? dflash2.active_rings() : 0, ver.qsa_subslices(),
                              (long long) xcache.slots(), (double) basalt::core::qsa_kv_host_bytes() / 1048576.0);
        }
        cobatch_telemetry_note();
        bt_slotwin = bt_tokens = bt_dr_off = bt_dr_acc = 0;
        bt_windows = bt_rows = 0;
        bt_run = bt_commit = bt_draft = bt_gap = bt_up = 0;
    }
    slots_running_ = running;
    ++rounds_since_plan_;
    kv_keep_routed = running > 1;   // a fit while slots decode keeps their routed experts
    // A ring detached from an ineligible slot stays available for a narrower round.
    if (df_on && dflash2.active_rings() > 0 && !solo() && !turns) {
        int left = df_budget(running, (int) draft_slots_.size());
        bool flushed = false;
        for (int b = 0; b < (int) bslot_ss[0].size(); ++b) {
            if (!dflash2.has_rings(b)) continue;
            const bool eligible = left > 0 && quantum_has_slot(draft_slots_, b);
            if (eligible) {
                --left;
                if (live_draft_) continue;
            }
            if (!flushed && !df2_flush(e)) return false;
            flushed = true;
            if (!dflash2.detach_rings(b, e, eligible && plain_sample_)) return false;
        }
    }
    room_take();
    apply_pending(o.reproducible);   // --reproducible: swaps in flight take their next phase at each round, not when their copies happen to be done
    // The read drained all in-flight moves before unpublishing its tail.
    // A new move must not pick a lent expert as a promotion candidate.
    if (!held_read_ && batch_adapt && (xq_stage || !every_expert_vram())) {
        const Clock::time_point ta = Clock::now();
        bool ok = true, acted = false;
        ++ba_win;
        // each step lands at its window count, whether or not the copies are done (the window waits for them): which
        // experts the GPU computes and which the CPU does round differently, so a swap landing when a copy happens to
        // finish would change a row's bits from run to run
        if (ba_job) ba_join();
        {
            if (xq_stage != 0) {
                const int was = xq_stage;
                ok = xq_advance();
                // the copies are taken here, on the windows' thread, so the next window's launch cannot reach
                // for them while the worker runs them
                if (ok && was == 1 && xq_stage == 2)
                    if (std::function<void()> copies = ver.take_post_launch()) {
                        ba_thr.run(std::move(copies));
                        ba_job = true;
                    }
                acted = true;
            }
        }
        std::string perr;
        if (ok && acted && !ver.dm_presync(perr)) basalt::log::warn("basalt serve", "%s", perr.c_str());
        if (!ok) { e = "an adaptive refill failed"; return false; }
        ba_ms += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
        if (ba_win % 2000 == 0 && ba_win > 0) {   // the swap rate and the hit rate over the last 2000 windows
            const int64_t h = drive.d.cache_hits, m = drive.d.multi_misses;
            basalt::log::info("basalt batch adapt", "window %lld: %lld swaps in %lld rounds, VRAM hits %.2f and CPU "
                                 "experts %.2f per layer-window", (long long) ba_win, (long long) (ba_swaps - ba_swaps_l),
                         (long long) (ba_rounds - ba_rounds_l), (double) (h - ba_h_l) / (2000.0 * g.n_layers),
                         (double) (m - ba_m_l) / (2000.0 * g.n_layers));
            ba_swaps_l = ba_swaps; ba_rounds_l = ba_rounds; ba_h_l = h; ba_m_l = m;
        }
    }
    planner_telemetry_note();
    bt_up += std::chrono::duration<double, std::milli>(Clock::now() - rb0).count();
    return true;
}

// The verifier already exposes every row's routing IDs to the CPU pool,
// including GPU and peer hits. Attribute them before the ring is released.
void QfnEngine::route_pool(void* user, const float* x, const int32_t* ids, int64_t rows, int64_t k,
                           float* out, int64_t layer) {
    auto& rt = *static_cast<QfnEngine*>(user);
    for (int64_t r = 0; r < rows && r < (int64_t) rt.route_slots_.size(); ++r) {
        auto* counts = rt.routes_[rt.route_slots_[r]].window.data() + layer * rt.g.n_expert;
        for (int64_t j = 0; j < k; ++j) {
            const int id = ids[r * k + j];
            if (id >= 0 && id < rt.g.n_expert) ++counts[id];
        }
    }
    rt.win_pool_fn(rt.win_pool_user, x, ids, rows, k, out, layer);
}

bool QfnEngine::route_begin(const int* slots, const int* lens, int n, std::string& err) {
    route_slots_.clear();
    for (int i = 0; i < n; ++i) {
        auto& r = routes_[slots[i]];
        if (verify_read_ || r.window_rows > UINT32_MAX - lens[i]) flush_slot_routes(slots[i]);
        r.window.resize(demand_.size());
        route_slots_.insert(route_slots_.end(), lens[i], slots[i]);
    }
    if (verify_read_) {
        prior_usage_ = drive.d.usage;
        return true;
    }
    // A placement lasts beyond this dispatch. Include the other slots
    // of a split round at their guaranteed next row.
    if (held_read_ || xq_stage || ba_win % o.adapt_every || learned_windows_ <= planned_windows_) return true;
    const auto start = Clock::now();
    std::vector<Demand::Active> hot;
    hot.reserve(std::max((size_t) n, planned_slots_.size()));
    for (int i = 0; i < n; ++i) {
        flush_slot_routes(slots[i]);
        hot.push_back({&routes_[slots[i]].profile, lens[i]});
    }
    if (planned_slots_.size() > (size_t) n) {
        for (int b : planned_slots_) {
            if ((size_t) b >= routes_.size() || std::find(slots, slots + n, b) != slots + n) continue;
            flush_slot_routes(b);
            hot.push_back({&routes_[b].profile, 1});
        }
    }
    demand_.predict(hot, migration_.forecast, n);
    const int64_t np0 = xq_noplace;
    if (!xq_round()) { err = "an adaptive refill failed"; return false; }
    ba_swaps += (int64_t) xq.size();
    ba_noplace += xq_noplace - np0;
    ++ba_rounds;
    ba_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return xq.empty() || ver.dm_presync(err);
}

// Accumulate integer counts until a forecast or a checkpoint needs the
// profile. Verify reads stay separate from the preceding decode interval.
void QfnEngine::flush_slot_routes(int b, bool prompt) {
    auto& r = routes_[b];
    if (!r.window_rows) return;
    demand_.observe(r.profile, r.window, r.window_rows, prompt, r.last_rem_tokens, {},
                    (double) r.cohort_rows / r.window_rows);
    if (prompt) {
        if (r.prompt.empty()) r.prompt.resize(r.window.size());
        for (size_t j = 0; j < r.window.size(); ++j) r.prompt[j] += r.window[j];
        r.prompt_rows += r.window_rows;
    }
    std::fill(r.window.begin(), r.window.end(), 0);
    r.window_rows = r.cohort_rows = 0;
}

void QfnEngine::route_end(const int* slots, const basalt::model::DecodeRequest* reqs, int n, bool ok) {
    if (ok && conversations_) conversations_->advance_epoch(route_slots_.size());
    if (verify_read_) drive.d.usage = prior_usage_;
    for (int i = 0; i < n; ++i) {
        auto& r = routes_[slots[i]];
        if (!ok) {
            // A failed verifier may have counted only a subset of layers.
            r.window.clear();
            r.window_rows = r.cohort_rows = 0;
            continue;
        }
        // Preserve the actual width at observation time. A checkpoint
        // or a later request can flush after the active set has changed.
        r.cohort_rows += (int64_t) route_slots_.size() + std::max<int64_t>(0, (int64_t) planned_slots_.size() - n);
        r.window_rows += reqs[i].n_tokens;
        r.last_rem_tokens = reqs[i].rem_tokens;
        if (verify_read_) flush_slot_routes(slots[i], true);
    }
}

// One window of the slots' segments on the verifier: segment i is reqs[i] in slot ss[i]'s state.  The last window's
// commit lands first; each row's pick goes to win_out.
bool QfnEngine::slot_windows(QfnSession* const* ss, const basalt::model::DecodeRequest* reqs, int n, std::string& e) {
    constexpr int MR = basalt::kernels::kVerifyMaxT;
    drain_auto_draft();
    if (!df2_flush(e) || !commit_settle(e)) return false;
    int slots[MR] = {}, lens[MR] = {};
    int64_t pos[MR] = {};
    int32_t tok[MR] = {};
    int R = 0, pen_h = 0;
    if (n < 1 || n > MR) { e = "a batch window of " + std::to_string(n) + " segments"; return false; }
    if (df_on && !verify_read_ && !df_cobatch_no_draft()) {
        for (int i = 0; i < n; ++i) {
            if (reqs[i].rem_tokens == 1) continue;
            bool fresh = false;
            if (!df_rings_optional(ss[i]->b_, reqs[i].pos, e, &fresh)) return false;
            round_dirty_ = round_dirty_ || fresh;   // a ring bound now drafts from a restored context: not yet evidence
        }
    }
    for (int i = 0; i < n; ++i) {
        const basalt::model::DecodeRequest& r = reqs[i];
        if (r.n_tokens < 1 || R + r.n_tokens > MR) { e = "a batch window of more than " + std::to_string(MR) + " rows"; return false; }
        QfnSession& s = *ss[i];
        nvme_clean_invalidate_from(s.b_, r.pos);
        slots[i] = s.b_;
        {   // the slot's draws: the request's sampling and its draw counter (greedy without one)
            basalt::kernels::SamplerParams sp;
            sp.greedy = true;
            if (r.sampling != nullptr) sp = *r.sampling;
            if (!sp.greedy && basalt::kernels::sampler_list_len(sp.top_k, (int) n_vocab) > basalt::kernels::kSamplerNarrowMax &&
                !ver.reserve_wide_sampler(e)) return false;
            ver.set_slot_sampling(s.b_, sp);
        }
        lens[i] = r.n_tokens;
        pos[i] = r.pos;
        s.r0_ = R;
        s.rows_ = r.n_tokens;
        s.pos0_ = r.pos;
        s.own_ = r.drawn_drafts;
        s.gpu_pen_ = false;
        std::copy(r.tokens, r.tokens + r.n_tokens, tok + R);
        R += r.n_tokens;
        if (r.history != nullptr || (r.use_gpu_penalty_ring && r.history_len > 0))
            pen_h = std::max(pen_h, r.history_len);
    }
    // the penalty histories, one row of pen_h per window row: zero-copy GPU ring when all penalized segments use GPU ring,
    // else tail-aligned host staging (-1 in front).
    ver.clear_gpu_penalty();
    ver.clear_fast_accept();
    if (pen_h > 0) {
        bool all_gpu_pen = (n <= basalt::kernels::kPipeMaxSegs) && pen_ring_capable() &&
                           ((size_t) R * (size_t) pen_h <= kHistSlots);
        for (int i = 0; i < n && all_gpu_pen; ++i) {
            const basalt::model::DecodeRequest& r = reqs[i];
            if (r.history_len <= 0) continue;
            if (!r.use_gpu_penalty_ring || r.n_tokens > basalt::kernels::kPipeMaxT || !pen_ring_at(ss[i]->b_).ring.ready())
                all_gpu_pen = false;
        }
        if (all_gpu_pen) {
            basalt::kernels::GpuPenaltyBatchArgs pa{};
            pa.n_segs = n;
            pa.max_pen_h = pen_h;
            for (int i = 0; i < n; ++i) {
                const basalt::model::DecodeRequest& r = reqs[i];
                if (r.use_gpu_penalty_ring && r.history_len > 0) {
                    fill_pen_seg(pa, i, ss[i]->b_, ss[i]->r0_, r.n_tokens, r.history_len);
                    ss[i]->gpu_pen_ = true;
                } else {
                    pa.row0[i] = ss[i]->r0_;
                    pa.seg_len[i] = r.n_tokens;
                    pa.pen_n[i] = 0;
                }
            }
            ver.set_gpu_penalty(pa, d_hist);
        } else {
            for (int i = 0; i < n; ++i) {
                const basalt::model::DecodeRequest& r = reqs[i];
                const int hl = (r.history != nullptr || (r.use_gpu_penalty_ring && r.history_len > 0)) ? r.history_len : 0;
                if (r.history == nullptr && r.use_gpu_penalty_ring && hl > 0) {
                    if (!reconstruct_pen_rows(ss[i]->b_, r.tokens, r.n_tokens, hl, pen_h,
                                              hist_stage.data() + (size_t) ss[i]->r0_ * (size_t) pen_h, e))
                        return false;
                    ss[i]->gpu_pen_ = true;
                } else {
                    for (int j = 0; j < r.n_tokens; ++j) {
                        int32_t* row = hist_stage.data() + (size_t) (ss[i]->r0_ + j) * (size_t) pen_h;
                        std::fill(row, row + (pen_h - hl), -1);
                        if (hl > 0) std::copy(r.history + (size_t) j * hl, r.history + (size_t) (j + 1) * hl, row + (pen_h - hl));
                    }
                }
            }
            const basalt::core::OnDevice on_h(hist_dev);
            if (basalt::core::device_copy(d_hist, hist_stage.data(), (size_t) R * (size_t) pen_h * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                e = "batch: the penalty histories could not be staged";
                return false;
            }
        }
    }
    ver.set_batch_history(pen_h > 0 ? d_hist : nullptr, pen_h);
    bool all_fast = n >= 1 && n <= basalt::kernels::kPipeMaxSegs;
    for (int i = 0; i < n && all_fast; ++i) {
        if (!reqs[i].fast_path || reqs[i].n_tokens > basalt::kernels::kPipeMaxT) all_fast = false;
    }
    if (all_fast) {
        int r0s[basalt::kernels::kPipeMaxSegs] = {};
        for (int i = 0; i < n; ++i) r0s[i] = ss[i]->r0_;
        basalt::kernels::GpuAcceptArgs aa{};
        fill_accept_args(aa, reqs, r0s, n);
        ver.set_fast_accept(aa);
    }
    drive.d.layers = 0;
    drive.d.experts = 0;
    drive.d.failed = false;
    const Clock::time_point gap_to = round_rb0_ != Clock::time_point{} ? round_rb0_ : Clock::now();
    if (last_window_end_ != Clock::time_point{} && gap_to > last_window_end_)
        bt_gap += std::chrono::duration<double, std::milli>(gap_to - last_window_end_).count();
    round_rb0_ = Clock::time_point{};
    batch_early_ = false;
    batch_early_err_.clear();
    int df_slots[MR] = {}, df_r0[MR] = {}, df_lens[MR] = {};
    int64_t df_pos[MR] = {};
    int df_n = 0;
    if (df_on && ver.df_taps_event() != nullptr && !df_cobatch_no_draft()) {
        for (int i = 0, acc = 0; i < n; ++i) {
            if (dflash2.has_rings(slots[i])) {
                df_slots[df_n] = slots[i];
                df_r0[df_n] = acc;
                df_lens[df_n] = lens[i];
                df_pos[df_n] = pos[i];
                ++df_n;
            }
            acc += lens[i];
        }
        if (df_n > 0) {
            ver.set_taps_hook([this, &df_slots, &df_r0, &df_lens, &df_pos, df_n] {
                batch_early_ = dflash2.commit_window_after(ver.df_taps_event(), df_slots, df_r0, df_lens, df_pos, df_n,
                                                           batch_early_err_);
                if (!batch_early_ && batch_early_err_.empty()) batch_early_err_ = "dflash2: the early batch commit failed";
            });
        }
    }
    if (n == 1 && all_fast && reqs[0].auto_draft && !reqs[0].logits && overlap_window_capable() &&
        !df_cobatch_no_draft() && dflash2.has_rings(slots[0])) arm_auto_draft(slots[0]);
    // Match the counters to the timed window. Admissions, skipped captures and
    // earlier windows of a split round can all change the cumulative totals.
    const auto& d = drive.d;
    if (d.live_pcie_fraction >= 0.0) {
        last_cpu_misses_ = d.multi_misses;
        last_pcie_misses_ = d.pcie_experts;
        last_ms_run_ = d.ms_run;
        last_ms_wait_ = ver.ms_wait;
        if (decode_usage_.size() != d.usage.size()) decode_usage_.assign(d.usage.size(), 0.0f);
    }
    const bool track = demand_.size() && !every_expert_vram();
    if (track && !route_begin(slots, lens, n, e)) return false;
    const bool learn = batch_adapt && !verify_read_ && !every_expert_vram();
    if (!verify_read_ && (learn || d.live_pcie_fraction >= 0.0)) prior_usage_ = d.usage;
    window_.begin(verify_read_ ? basalt::core::plan::Phase::Prefill : basalt::core::plan::Phase::Decode, n, R);
    const Clock::time_point w0 = Clock::now();
    const uint64_t captures0 = ver.batch_captures();
    const bool ok = ver.run_slot_segs(slots, lens, n, tok, pos, track ? route_pool : win_pool_fn,
                                      track ? this : win_pool_user, win_out, e);
    ver.set_post_accept_hook(nullptr);
    ver.set_taps_hook(nullptr);
    ver.clear_fast_accept();
    ver.clear_gpu_penalty();
    if (!ok || drive.d.failed || !batch_early_err_.empty()) {
        if (track) route_end(slots, reqs, n, false);
        drain_auto_draft();
        if (!batch_early_err_.empty()) e = batch_early_err_;
        for (int i = 0; i < n; ++i) ss[i]->gpu_pen_ = false;
        if (drive.d.failed && drive.d.fail) e = drive.d.fail;
        return false;
    }
    win_rows = R;
    win_segs = n;
    measure_link();
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - w0).count();
    // a window that captured its graphs times the capture, not the window: it is no sample of the step time
    const bool captured = ver.batch_captures() != captures0;
    round_dirty_ = round_dirty_ || captured;
    window_.wall_ms = ms;
    const auto staged = window_.host.exposed;
    ver.batch_work(window_);
    window_.gpu_core_ms = std::max(0.0, window_.gpu_core_ms - staged.ms);
    if (d.live_pcie_fraction >= 0.0 && !captured) {
        int tier2 = 0;
        for (int i = 0; i < n; ++i) tier2 += slot_state(slots[i]).gdn_tier2 ? 1 : 0;
        observe_decode_window(R, n, tier2, ms);
    }
    if (learn && (!captured || o.reproducible)) observe_migration(staged);
    if (track) route_end(slots, reqs, n, true);
    bt_run += ms;
    draft_round_ms_ += ms;
    ++bt_windows;
    bt_rows += R;
    last_window_end_ = Clock::now();
    return true;
}

// One record per committed slot window or completed prompt chunk. The
// scheduler continues to price windows with its original counters above.
void QfnEngine::record_observation(const Observation& sample, bool chunk) {
    static const bool trace = basalt::core::exp_flag("resource_trace", 0) != 0;
    if (!trace && !chunk) return;
    const auto report = [&](int device, const basalt::core::plan::Link& link) {
        basalt::log::info("basalt resource",
            "sample phase=%s slots=%d rows=%lld tokens=%lld wall_ms=%.4f gpu_ms=%.4f gpu_core_ms=%.4f "
            "cpu_ms=%.4f cpu_tail_ms=%.4f "
            "link=%d covered_bytes=%llu exposed_bytes=%llu covered_ms=%.4f exposed_ms=%.4f",
            sample.phase == basalt::core::plan::Phase::Decode ? "decode" : "prefill", sample.slots,
            (long long) sample.rows, (long long) sample.tokens, sample.wall_ms, sample.gpu_ms, sample.gpu_core_ms, sample.cpu_ms,
            sample.cpu_tail_ms, device, (unsigned long long) link.covered.bytes,
            (unsigned long long) link.exposed.bytes, link.covered.ms, link.exposed.ms);
    };
    report(-1, sample.host);
    for (const auto& p : sample.peers) report(p.device, p.link);
    const auto idle = [&](const auto& tier) {
        if (tier.valid() && std::none_of(sample.peers.begin(), sample.peers.end(),
                [&](const auto& p) { return p.device == tier.device(); })) report(tier.device(), {});
    };
    idle(peer);
    for (const auto& p : xpeers) idle(*p);
}

void QfnEngine::measure_link() {
    const std::vector<int32_t>& fg = drive.d.fetch_groups;
    measured_link_ms_ = 0.0;
    const bool live = drive.d.live_pcie_fraction >= 0.0;
    const bool price = !o.reproducible &&
        (live || win_rows > (ver.dm_rows() > 0 ? ver.dm_rows() : basalt::kernels::kVerifyDmMaxT));
    if (fg.empty() || (!price && std::none_of(fg.begin(), fg.end(), [](int n) { return n > 0; }))) return;
    std::vector<unsigned long long> st;
    if (!ver.link_stamps(st)) return;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    double bytes = 0.0, ns = 0.0;
    for (size_t l = 0; l < fg.size() && 2 * l + 1 < st.size(); ++l) {
        if (fg[l] <= 0 || st[2 * l] == 0 || st[2 * l + 1] <= st[2 * l]) continue;
        const uint64_t payload = (uint64_t) fg[l] * lay.blob_bytes((int64_t) l);
        const double ms = (st[2 * l + 1] - st[2 * l]) * 1e-6;
        const double exposed = ver.staged_tail_ms(l, st[2 * l + 1], ms);
        window_.host.record(payload, ms, exposed);
        window_.layer(l).staged(payload, ms, exposed);
        bytes += (double) payload;
        ns += (double) (st[2 * l + 1] - st[2 * l]);
    }
    if (!price || ns <= 0.0 || bytes <= 0.0 || (!live && bytes < 24e6)) return;
    if (live) measured_link_ms_ = ns / 1e6;
    const double rate = bytes / ns;
    if (link_n_ == 0) link_gbps_ = rate;
    else if (live) link_gbps_ = (link_gbps_ + rate) / 2.0;
    else link_gbps_ += 0.05 * (rate - link_gbps_);
    ++link_n_;
    drive.d.bus_gbps = link_gbps_;
    if (drive.d.live_pcie_fraction < 0.0 && link_n_ % 64 == 0) ver.set_staged_link(link_gbps_);
}

// The last window's commit, when it ran beside the drafts, lands (once).
bool QfnEngine::commit_settle(std::string& e) {
    if (!commit_open) return true;
    commit_open = false;
    const Clock::time_point c0 = Clock::now();
    const bool ok = ver.commit_slots_end(e);
    bt_commit += std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    return ok;
}

bool QfnEngine::window_parts(basalt::core::WindowParts& p) const {
    // both chains' stages: the dedup guards against the two chains overlapping or a chain cycling (ver_same can be
    // its own next with split_same), so no Verifier is summed twice and a cycle stops the walk instead of looping
    const basalt::core::Verifier* seen[16];
    int n_seen = 0;
    const auto add = [&](const basalt::core::Verifier* v) {
        for (int i = 0; i < n_seen; ++i) {
            if (seen[i] == v) return false;
        }
        if (n_seen == 16) return false;
        seen[n_seen++] = v;
        p.gpu_wait_ms += v->ms_wait;
        p.cpu_offload_ms += v->ms_pool;
        p.host_ms += v->ms_host;
        p.launch_ms += v->ms_launch;
        return true;
    };
    for (const basalt::core::Verifier* v = &ver; v != nullptr && add(v); v = v->next_stage()) {}
    for (const basalt::core::Verifier* v = &ver_b; v != nullptr && add(v); v = v->next_stage()) {}
    // the side time is not the verifier chains' own: take it from the shared clock's side totals so the gap lines
    // show measured side time instead of 0
    const basalt::core::window_clock::Totals w = basalt::core::window_clock::read();
    p.side_gpu_wait_ms = (double) w.side_gpu_wait / 1e6;
    p.side_cpu_ms = (double) w.side_cpu / 1e6;
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
