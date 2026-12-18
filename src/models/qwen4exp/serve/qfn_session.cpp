// src/models/qwen4exp/serve/qfn_session.cpp - a slot as a session of the shared engine: its windows on the verifier, its kept
// rows committed at once, its drafts from the drafter's store of the slot, its cells, state and prompt reads.
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_session.hpp"

namespace basalt::models::qwen4exp::serve {

basalt::model::PrefillSchedule QfnSession::prefill_schedule(int64_t pos, int64_t rows, bool delta,
                                                            const std::vector<int64_t>& remaining) const {
    if (remaining.empty() || e_.solo() || e_.turns || !e_.stages.empty()) return {};
    if (e_.o.short_read < 0 && e_.auto_short_read(pos, rows, e_.slot_state(b_).gdn_tier2, delta)) return {};
    return e_.prefill_read_cap(rows, pos, remaining);
}

using basalt::model::Result;
using basalt::model::Status;

Result QfnSession::prepare() {
    // The last deferred checkpoint and graph buffers have now been paid
    // for. Only the primary owns the shared pool, even with many owners.
    if (b_ != 0 || !e_.o.kv_resident_auto || !e_.every_expert_vram() || !e_.clock_min_cells()) return {};
    std::string err;
    const auto& st = e_.ss.qsa_states[e_.ss.qsa_primary()];
    if (!e_.plan_clock(st.n_slots, 0, true, err)) return {Status::Error, err};
    basalt::log::info("basalt serve", "KV streaming: %lld of %lld cells per QSA layer in VRAM at READY (shared CLOCK)",
                      (long long) st.clock_arena->cells() * basalt::kernels::qsa_real_shapes().page_size,
                      (long long) e_.o.max_context);
    return {};
}

namespace {
// stable insertion sort for the few slots a window holds
template <class Less>
void sort_small(int* v, int n, Less less) {
    for (int i = 1; i < n; ++i) {
        const int x = v[i];
        int j = i;
        for (; j > 0 && less(x, v[j - 1]); --j) v[j] = v[j - 1];
        v[j] = x;
    }
}
}  // namespace

void QfnSession::reset() {
    std::erase(e_.quantum_fifo_, b_);
    std::erase(e_.quantum_group_, b_);
    cum_ = basalt::core::DraftCumAdapt(e_.draft_table());
    rule_ = {};
    if (e_.mtp_on && e_.batch_spec) e_.mtp.drop_rows(b_);
    acc_ = 0.6;
    since_draft_ = 0;
    n_dr_ = 0;
    take_i_ = -1;
}

// a start without slots (a KV format whose windows cannot batch) runs the verifier's solo windows: no batch rows
// A window of more rows than the device-planned expert tail holds plans its experts on the host, which costs a round more
// than its drafts return: drafts fill a round up to the device-planned rows, past them a slot takes one row.
// With every expert resident (the zero-doorbell graph) no row is host-planned: drafts fill the whole window, and slots whose
// whole draft windows fill two windows or more run as that many full windows a round (a window reads every expert once,
// so a draft row it holds costs little; one window would cut each slot to a few rows).
int QfnSession::round_rows(int slots) const {
    return e_.round_rows(slots, batch_rows(), max_window());
}

// the batch windows' row counts captured at the start (QfnEngine::warm_batch_graphs): every count up to
// kBatchGraphDense, then multiples of kBatchGraphStep
int QfnSession::window_rows_class(int rows) const {
    if (!e_.batch_graphs_warm || rows <= QfnEngine::kBatchGraphDense) return rows;
    return std::max(QfnEngine::kBatchGraphDense, rows / QfnEngine::kBatchGraphStep * QfnEngine::kBatchGraphStep);
}

// one group a round (batch_groups): no split from measured times, especially when zero_doorbell() or dm_active() >= 80% resident
bool QfnSession::measured_rounds() const {
    if (e_.ver.zero_doorbell() ||
        (e_.ver.dm_active() && e_.xcache.full_slots() > 0 && e_.xcache.slots() * 10 >= e_.xcache.full_slots() * 8))
        return basalt::core::exp_flag("qfn_ar_measured", 0) != 0;
    return basalt::core::exp_flag("qfn_ar_measured", 0) != 0;
}

// a window whose experts the host plans holds at most kVerifyHostMaxT rows (the host dispatch's tables)
int QfnSession::batch_rows() const {
    if (e_.solo() || e_.turns) return 0;
    if (e_.split_rounds_ && !e_.ver.zero_doorbell()) return e_.split_window_rows();
    return std::min(e_.ver.zero_doorbell() ? basalt::kernels::kVerifyMaxT : basalt::kernels::kVerifyHostMaxT, e_.ver.max_t());
}
int QfnSession::max_window() const {
    if (!e_.solo() && (!e_.live_draft_ || e_.slot_state(b_).gdn_tier2)) return 1;
    return e_.solo() ? (e_.mtp_on || e_.df_on ? e_.S : 1) : e_.batch_spec ? e_.S : 1;
}
int64_t QfnSession::batch_context() const { return e_.slot_cap[(size_t) b_]; }
basalt::model::BatchShared& QfnSession::batch_shared() { return e_.slot_shared; }
cudaStream_t QfnSession::batch_stream() const { return e_.ver.stream(); }

// the last window's commit lands before this window's rows are staged
bool QfnSession::batch_reserve(const basalt::model::DecodeRequest& r, std::string& err) {
    if (!e_.commit_settle(err)) return false;
    return r.pos > 0 || e_.zero_slot(b_, err);
}

bool QfnSession::batch_forward(const basalt::model::BatchView& v, std::string& err) {
    QfnSession* ss[basalt::kernels::kVerifyMaxT] = {};
    if (v.n > basalt::kernels::kVerifyMaxT) { err = "a batch of more slots than the verifier's window"; return false; }
    for (int i = 0; i < v.n; ++i) ss[i] = static_cast<QfnSession*>(v.ss[i]);
    return e_.slot_windows(ss, v.reqs, v.n, err);
}

void QfnSession::batch_take(const basalt::model::BatchView& v, int i) {
    const basalt::model::DecodeRequest& r = v.reqs[i];
    if (r.logits != nullptr) e_.ver.copy_logits(r0_ + rows_ - 1, r.logits);
}

// the window's picks are on the host already (the verifier draws every row with the slot's sampling)
const int32_t* QfnSession::batch_draw(const basalt::model::BatchView& v, int i, std::string&) {
    return e_.win_out + r0_ + rows_ - v.head[i];
}

Result QfnSession::decode_window(const basalt::model::DecodeRequest& r) {
    QfnSession* self = this;
    std::string err;
    if (solo_now()) {
        if (e_.turns && !e_.solo_enter(b_, r.pos))
            return {Status::Error, "qwen4exp: the slot's solo windows could not start"};
        return e_.solo_window(b_, r);
    }
    if (!batch_reserve(r, err)) return {Status::Error, err};
    if (!e_.slot_windows(&self, &r, 1, err)) return {Status::Error, err};
    if (r.row_tokens != nullptr) std::copy(e_.win_out, e_.win_out + r.n_tokens, r.row_tokens);
    if (r.next_token != nullptr) *r.next_token = e_.win_out[r.n_tokens - 1];
    if (r.logits != nullptr && !e_.ver.copy_logits(r.n_tokens - 1, r.logits)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

// The rows each segment of the last window keeps: the drafter's length rule and draft share learn from them, then the
// commit, beside the drafts when they follow (draft_batch waits for it), else at once.
Result QfnSession::decode_kept(basalt::model::ModelSession* const* sessions, const int* kept, int n) {
    if (solo_now()) return e_.solo_kept(kept[0]);
    QfnEngine& rt = e_;
    if (n != rt.win_segs) return {Status::Error, "qwen4exp: the kept rows do not match the last window's segments"};
    int nk[basalt::kernels::kVerifyMaxT] = {};
    for (int i = 0; i < n; ++i) {
        QfnSession& s = *static_cast<QfnSession*>(sessions[i]);
        if (kept[i] < 1 || kept[i] > s.rows_) return {Status::Error, "qwen4exp: a kept row count out of range"};
        nk[i] = s.kept_ = kept[i];
        const int a = kept[i] - 1, Tw = s.rows_;
        if (Tw > 1 && s.own_) s.cum_.observe(s.dp_, Tw - 1, a);
        if (Tw > 1) s.acc_ = 0.8 * s.acc_ + 0.2 * ((double) a / (double) (Tw - 1));
        if (rt.mtp_on && rt.solo_rule_on_) {
            if (n == 1) rt.observe_chain(s.rule_, s.own_, Tw, kept[i], s.r0_, rt.win_out + s.r0_);
            else { s.rule_.next_pos = -1; s.rule_.current = {}; }
        }
        rt.bt_slotwin += 1;
        rt.draft_round_kept_ += kept[i];
        rt.draft_round_offered_ += Tw - 1;
        rt.bt_tokens += kept[i];
        rt.bt_dr_off += Tw - 1;
        rt.bt_dr_acc += a;
        if (rt.logit_hash)
            for (int e = 0; e < kept[i]; ++e)
                basalt::log::raw("LH %d %lld %016llx\n", s.b_, (long long) (s.pos0_ + e), (unsigned long long) rt.row_hash(s.r0_ + e));
    }
    {
        basalt::kernels::GpuPenaltyBatchArgs up{};
        int up_n = 0;
        const int32_t* d_tok = rt.ver.device_tokens();
        const cudaStream_t pst = rt.ver.tail_stream();
        const basalt::core::OnDevice on_h(rt.pen_ring_device());
        auto flush_up = [&] {
            if (up_n > 0) {
                up.n_segs = up_n;
                basalt::kernels::gpu_penalty_ring_update(up, d_tok, nullptr, pst);
                up_n = 0;
            }
        };
        for (int i = 0; i < n; ++i) {
            QfnSession& s = *static_cast<QfnSession*>(sessions[i]);
            if (!s.gpu_pen_) continue;
            s.gpu_pen_ = false;
            if (kept[i] > 0 && kept[i] <= basalt::kernels::kPipeMaxT && d_tok != nullptr) {
                rt.fill_pen_seg(up, up_n++, s.b_, s.r0_, kept[i], 0);
                if (up_n == basalt::kernels::kPipeMaxSegs) flush_up();
            }
        }
        flush_up();
    }
    std::string err;
    if (rt.df_on && !rt.batch_early_ && !rt.df_cobatch_no_draft()) {   // the block drafter's context takes kept rows of ringed slots
        int sb[basalt::kernels::kVerifyMaxT], r0[basalt::kernels::kVerifyMaxT], nn[basalt::kernels::kVerifyMaxT];
        int64_t p0[basalt::kernels::kVerifyMaxT];
        int dn = 0;
        for (int i = 0; i < n; ++i) {
            const QfnSession& s = *static_cast<QfnSession*>(sessions[i]);
            if (!rt.dflash2.has_rings(s.b_)) continue;
            sb[dn] = s.b_; r0[dn] = s.r0_; nn[dn] = s.kept_; p0[dn] = s.pos0_;
            ++dn;
        }
        if (dn > 0 && !rt.dflash2.commit_window(sb, r0, nn, p0, dn, rt.ver.stream(), err)) return {Status::Error, err};
    }
    const Clock::time_point c0 = Clock::now();
    if (rt.batch_spec) {
        if (!rt.ver.commit_slots_begin(nk, err)) return {Status::Error, err};
        rt.commit_open = true;
    } else if (!rt.ver.commit_slots(nk, err)) {
        return {Status::Error, err};
    }
    rt.bt_commit += std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    for (int i = 0; i < n; ++i) rt.window_.tokens += kept[i];
    rt.record_observation(rt.window_);
    return {};
}

Result QfnSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (solo_now()) return e_.solo_draft(anchor, pos, n);
    basalt::model::ModelSession* self = this;
    return draft_batch(&self, &anchor, &pos, &n, 1);
}

// Only a hook actually run by fast acceptance owns a pending result. A residency change can disable it at launch.
void QfnEngine::arm_auto_draft(int slot) {
    ver.set_post_accept_hook([this, slot](std::string& err) {
        if (!dflash2.draft_cond_from_accept(slot, ver.accept_out(), host_yield_d_, ver.stream(), err)) return false;
        auto_draft_pending_ = true;
        return true;
    });
}

Result QfnEngine::draft_block(int slot, int32_t anchor, int64_t pos, int32_t* ids, float* prob, int cap, int& n) {
    const auto stream = ver.stream();
    std::string err;
    n = 0;
    const bool ready = dflash2.has_rings(slot);
    if (ready && !auto_draft_pending_ && !dflash2.draft(slot, anchor, pos, stream, err)) return {Status::Error, err};
    const bool flushed = ver.commit_flush(err);
    if (solo_hook_) (*solo_hook_)();
    if (!flushed || !ready) {
        drain_auto_draft();
        return flushed ? Result{} : Result{Status::Error, err};
    }
    if (auto_draft_pending_) {
        auto_draft_pending_ = false;
        bool ran = false;
        n = dflash2.take_cond(stream, ids, prob, cap, ran);
        if (dflash2.has_draft_vocab()) dflash2.note_anchor(anchor);
        if (ran && dflash2.last_pub_anchor() == anchor && dflash2.last_pub_pos() == pos) return {};
        if (!dflash2.draft(slot, anchor, pos, stream, err)) return {Status::Error, err};
    }
    n = dflash2.take(stream, ids, prob, cap);
    return {};
}

void QfnEngine::observe_chain(MtpRule& rule, bool own, int rows, int keep, int row0, const int32_t* picks) {
    rule.adapt.observe(own ? rows - 1 : 0, own ? keep - 1 : 0);
    rule.adapt.use_top1 = solo_rule_.adapt.use_top1;
    if (rule.adapt.use_top1 && rows == 1) {
        float lp[basalt::kernels::kLogprobStride];
        if (ver.row_logprobs(row0, 1, picks, 1, lp, true)) rule.adapt.top1 = expf(lp[3]);
    }
}

// One chain reads its segment directly. Only the slot that drew it learns its cost and owns its deferred rows.
Result QfnEngine::draft_chain(MtpRule& rule, float th, int store, const float* rows, int T,
                              const int32_t* picks, int64_t p, int a, int32_t* ids, float* prob, int& n) {
    std::string err, ce;
    n = 0;
    bool flushed = true;
    auto launched = [this, &ce, &flushed, hook = solo_hook_] {
        flushed = ver.commit_flush(ce);
        if (hook) (*hook)();
    };
    if (solo_rule_on_) {
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - rule.start).count();
        if (!o.reproducible && p == rule.next_pos && !round_dirty_) rule.adapt.observe_ms(rule.skipped ? 0 : T, ms);
        rule.start = now;
        rule.next_pos = p + a + 1;
        rule.adapt.fill(rule.current);
        rule.skipped = solo_skip_on_ && mtp.can_defer() && basalt::core::DraftRuleAdapt::skip_drafts(rule.current, S_mtp);
        if (rule.skipped) {
            if (!mtp.defer_rows(store, rows, picks, a + 1, p, err)) return {Status::Error, err};
            launched();
            if (!mtp.idle(err)) return {Status::Error, err};
            return flushed ? Result{} : Result{Status::Error, ce};
        }
    }
    if (mtp.can_defer() && mtp.kept_end(store) != p) mtp.drop_rows(store);
    if (!mtp.flush(store, err)) return {Status::Error, err};
    if (const int32_t* top = ver.top_ids()) mtp.note_candidates(top, (a + 1) * basalt::core::Verifier::kTopIds);
    mtp.set_cum_th(th);
    mtp.set_host_th(th);
    if (solo_rule_on_) mtp.set_rule(&rule.current);
    mtp.set_launch_hook(launched);
    const bool drafted = mtp.draft_from(rows, T, picks, p, a, ids, err, prob, &n);
    mtp.set_launch_hook(nullptr);
    mtp.set_rule(nullptr);
    mtp.set_host_th(-1.0f);
    if (!drafted) return {Status::Error, err};
    if (!flushed || !ver.commit_flush(ce)) return {Status::Error, ce};
    return {};
}

// The next windows' drafts of the slots that go on, beside the last window's commit.
// When not every slot can verify drafts (the window holds as many rows as slots), the slots likeliest to use
// them draft and the others only advance their draft K/V.
Result QfnSession::draft_batch(basalt::model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int*, int count) {
    constexpr int MR = basalt::kernels::kVerifyMaxT;
    QfnEngine& rt = e_;
    if (count == 1 && solo_now()) return rt.solo_draft(anchors[0], pos[0], 1);
    if (!rt.batch_spec) return {Status::NotImplemented, "qwen4exp: the slots draft nothing"};
    if (count < 1 || count > MR) return {Status::Error, "qwen4exp: drafts for more slots than a window holds"};
    QfnSession* ss[MR] = {};
    for (int i = 0; i < count; ++i) {
        ss[i] = static_cast<QfnSession*>(peers[i]);
        if (pos[i] != ss[i]->pos0_ + ss[i]->kept_)
            return {Status::Error, "qwen4exp: drafts after a window the slot did not keep (slot " + std::to_string(ss[i]->b_) + ", asked " + std::to_string((long long) pos[i]) + ", window " + std::to_string((long long) ss[i]->pos0_) + "+" + std::to_string(ss[i]->kept_) + ", " + std::to_string(i) + " of " + std::to_string(count) + ")"};
    }
    const Clock::time_point d0 = Clock::now();
    std::string err;
    const auto finish_draft = [&]() -> Result {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
        rt.bt_draft += ms;
        rt.draft_round_ms_ += ms;
        if (!rt.commit_settle(err)) return {Status::Error, err};
        return {};
    };
    if (count == 1 && rt.live_draft_ && !rt.slot_state(ss[0]->b_).gdn_tier2 &&
        (!rt.df_on || !rt.df_cobatch_no_draft())) {
        QfnSession& s = *ss[0];
        const int a = s.kept_ - 1;
        int32_t* picks = rt.win_out + s.r0_;
        const int32_t anchor = anchors ? anchors[0] : picks[a];
        s.take_i_ = -1;
        s.since_draft_ = 0;
        if (rt.df_on) {
            const Result r = rt.draft_block(s.b_, anchor, pos[0], s.dr_, s.dp_, (int) std::size(s.dr_), s.n_dr_);
            if (!r.ok()) return r;
        } else {
            if (!rt.mtp.use_store(s.b_, err)) return {Status::Error, err};
            // The last survivor of a group can start inside the verifier's residual buffer. Stage that
            // segment out of the way before the chain reads it back at row zero.
            const float* rows = rt.ver.final_R_all();
            if (s.r0_ != 0) {
                rows = rt.mtp.keep_rows(rows + (size_t) s.r0_ * rt.g.hc * rt.g.n_embd, s.rows_, err);
                if (!rows) return {Status::Error, err};
            }
            rt.mtp.set_ple_session(&rt.slot_state(s.b_));
            picks[a] = anchor;
            const Result r = rt.draft_chain(s.rule_, s.cum_.th(), s.b_, rows, s.rows_, picks,
                                            s.pos0_, a, s.dr_, s.dp_, s.n_dr_);
            rt.mtp.set_ple_session(rt.rsp != nullptr ? rt.rsp : &rt.ss);
            if (!r.ok()) return r;
        }
        return finish_draft();
    }
    rt.drain_auto_draft();
    int ord[MR];
    for (int i = 0; i < count; ++i) ord[i] = i;
    sort_small(ord, count, [&](int x1, int x2) {
        return ss[x1]->acc_ + 0.05 * (double) ss[x1]->since_draft_ > ss[x2]->acc_ + 0.05 * (double) ss[x2]->since_draft_;
    });
    const int nfull = rt.live_draft_ ? std::min(count, MR - count) : 0;
    if (rt.df_on) {   // the block drafter: each slot's kept rows join its context, then a block from its anchor
        const cudaStream_t st = rt.ver.stream();
        // every drafting slot's block in one call of the drafter (its passes)
        int sb[MR];
        int32_t an[MR];
        int64_t ps[MR];
        QfnSession* dss[MR];
        int nd = 0;
        bool deferred = false;
        const bool no_draft = rt.df_cobatch_no_draft();
        for (int ci = 0; ci < count; ++ci) {
            QfnSession& s = *ss[ord[ci]];
            s.n_dr_ = 0;
            s.take_i_ = -1;
            if (!no_draft && !rt.slot_state(s.b_).gdn_tier2 && ci < nfull) {
                bool fresh_ring = false;
                if (!rt.dflash2.has_rings(s.b_)) {
                    if (!rt.df_rings_optional(s.b_, pos[ord[ci]], err, &fresh_ring)) return {Status::Error, err};
                }
                // A slot that just re-acquired a ring mid-conversation (pos > 0) has 0 committed context in the ring:
                // skip drafting on this first window (W=1) so the next window's commit seeds its context cleanly.
                if (rt.dflash2.has_rings(s.b_) && !(fresh_ring && pos[ord[ci]] > 0)) {
                    sb[nd] = s.b_;
                    an[nd] = anchors != nullptr ? anchors[ord[ci]] : rt.win_out[s.r0_ + s.kept_ - 1];
                    ps[nd] = pos[ord[ci]];
                    dss[nd] = &s;
                    ++nd;
                    s.since_draft_ = 0;
                } else {
                    ++s.since_draft_;
                }
            } else {
                ++s.since_draft_;
            }
        }
        if (nd > 0) {
            if (!rt.dflash2.draft_batch(sb, an, ps, nd, st, err)) return {Status::Error, err};
            if (count == 1 && rt.solo_hook_) (*rt.solo_hook_)();
            // --exp dflash2_batch_check: each slot drafted again alone; the drafts that differ from the batch's, logged
            static const bool check = basalt::core::exp_flag("dflash2_batch_check", 0) != 0;
            // the drafts stay in the pinned buffer for draft_end to read (the first read waits for the GPU), so the
            // host's per-slot work between the windows runs while the drafter does
            for (int di = 0; di < nd; ++di) {
                QfnSession& s = *dss[di];
                if (check) s.n_dr_ = rt.dflash2.take_batch(di, st, s.dr_, s.dp_, (int) std::size(s.dr_));
                else s.take_i_ = di;
            }
            deferred = !check;
            if (check && nd > 1) {
                static int64_t seen = 0, differ = 0, slots = 0, slots_differ = 0;
                for (int di = 0; di < nd; ++di) {
                    QfnSession& s = *dss[di];
                    int32_t ids[MR];
                    float conf[MR];
                    if (!rt.dflash2.draft(sb[di], an[di], ps[di], st, err)) return {Status::Error, err};
                    const int n = rt.dflash2.take(st, ids, conf, MR);
                    int d = 0;
                    for (int k = 0; k < std::min(n, s.n_dr_); ++k) d += ids[k] != s.dr_[k];
                    seen += n;
                    differ += d;
                    ++slots;
                    slots_differ += d > 0;
                }
                if (slots % 256 < (int64_t) nd)
                    basalt::log::info("basalt batch", "dflash2 batch check: %lld of %lld drafts differ from the slot's own "
                                      "draft (%lld of %lld slots)", (long long) differ, (long long) seen,
                                      (long long) slots_differ, (long long) slots);
            }
        }
        if (!deferred) {
            if (nd == 0 && count == 1 && rt.solo_hook_) (*rt.solo_hook_)();
            return finish_draft();
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
        rt.bt_draft += ms;
        rt.draft_round_ms_ += ms;
        return {};
    }
    const float* Rw = rt.mtp.keep_rows(rt.ver.final_R_all(), rt.win_rows, err);
    if (Rw == nullptr) return {Status::Error, err};
    const int64_t HCN = (int64_t) rt.g.hc * rt.g.n_embd;
    if (count >= 1 && rt.mtp.batch_seg_ok()) {
        int32_t picks_buf[MR][MR] = {};
        basalt::core::MtpSeqReq reqs[MR] = {};
        const int want = std::max(0, std::min(rt.S_mtp - 1, basalt::core::kMtpChainMax - 1));
        for (int ci = 0; ci < count; ++ci) {
            QfnSession& s = *ss[ord[ci]];
            for (int r = 0; r < s.rows_ && r < MR; ++r) picks_buf[ci][r] = rt.win_out[s.r0_ + r];
            if (anchors != nullptr && s.kept_ > 0 && s.kept_ <= MR) picks_buf[ci][s.kept_ - 1] = anchors[ord[ci]];
            s.n_dr_ = 0;
            basalt::core::MtpSeqReq& rq = reqs[ci];
            rq.id = s.b_;
            rq.R_rows = Rw + (size_t) s.r0_ * HCN;
            rq.row0 = s.r0_;
            rq.tokens = picks_buf[ci];
            rq.p = s.pos0_;
            rq.ple_ss = rt.bslot_ss[0][(size_t) s.b_].get();
            if (!rt.slot_state(s.b_).gdn_tier2 && ci < nfull && want > 0) {
                rq.T = s.rows_;
                rq.a = s.kept_ - 1;
                rq.want_drafts = want;
                rq.cum_th = s.cum_.th();
                rq.drafts = s.dr_;
                rq.probs = s.dp_;
                rq.n_drafts = &s.n_dr_;
                s.since_draft_ = 0;
            } else {
                rq.T = s.kept_;
                rq.a = s.kept_ - 1;
                rq.want_drafts = 0;
                ++s.since_draft_;
            }
        }
        if (!rt.mtp.draft_seqs(reqs, count, err)) return {Status::Error, err};
    } else {
        for (int ci = 0; ci < count; ++ci) {
            QfnSession& s = *ss[ord[ci]];
            const float* rows = Rw + (size_t) s.r0_ * HCN;
            int32_t picks[MR] = {};
            for (int r = 0; r < s.rows_; ++r) picks[r] = rt.win_out[s.r0_ + r];
            if (anchors != nullptr && s.kept_ > 0 && s.kept_ <= MR) picks[s.kept_ - 1] = anchors[ord[ci]];
            rt.mtp.set_ple_session(rt.bslot_ss[0][(size_t) s.b_].get());
            s.n_dr_ = 0;
            if (!rt.slot_state(s.b_).gdn_tier2 && ci < nfull) {
                rt.mtp.set_cum_th(s.cum_.th());
                int nd = 0;
                if (!rt.mtp.draft_seq(s.b_, rows, s.rows_, picks, s.pos0_, s.kept_ - 1, s.dr_, err, s.dp_, &nd))
                    return {Status::Error, err};
                s.n_dr_ = nd;
                s.since_draft_ = 0;
            } else {
                ++s.since_draft_;
                if (!rt.mtp.defer_rows(s.b_, rows, picks, s.kept_, s.pos0_, err)) return {Status::Error, err};
            }
        }
        rt.mtp.set_ple_session(rt.rsp != nullptr ? rt.rsp : &rt.ss);
        if (!rt.mtp.idle(err)) return {Status::Error, err};   // (the kept rows are copied)
    }
    if (count == 1 && rt.solo_hook_) (*rt.solo_hook_)();
    return finish_draft();
}

// every draft the chain made (a lookup proposal is matched against the first)
Result QfnSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    if (solo_now()) return e_.solo_draft_end(ids, conf, max_n, n);
    if (take_i_ >= 0) {   // the block drafter's pass: the first read waits for the GPU, then the last window's commit lands
        n_dr_ = e_.dflash2.take_batch(take_i_, e_.ver.stream(), dr_, dp_, (int) std::size(dr_));
        take_i_ = -1;
        std::string err;
        if (!e_.commit_settle(err)) return {Status::Error, err};
    }
    n = std::min(n_dr_, max_n);
    std::copy(dr_, dr_ + n, ids);
    std::copy(dp_, dp_ + n, conf);
    return {};
}

// the drafts the draft-length rule keeps, as the chain applied it, within the drafter's windows
int QfnSession::own_window(const float* chance, int n) const {
    if (!e_.solo() && (!e_.live_draft_ || e_.slot_state(b_).gdn_tier2)) return 1;
    const int cap = e_.df_on ? e_.S : e_.S_mtp;
    const auto& rule = solo_now() ? e_.solo_rule_.current : rule_.current;
    if (rule.on && e_.mtp_on) return basalt::core::DraftRuleAdapt::window(rule, chance, n, cap);
    int T = 1;
    const basalt::core::DraftCumAdapt& cum = solo_now() ? e_.solo_cum_ : cum_;
    while (T < cap && T - 1 < n && cum.keep(chance, T - 1)) ++T;
    return T;
}

Result QfnSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (solo_now()) return e_.ver.row_logprobs(row0, n, picks, top, out) ? Result{} : Result{Status::Error, "logprobs: the head logits read failed"};
    if (row0 < 0 || row0 + n > rows_) return {Status::Error, "qwen4exp: logprobs of rows outside the slot's window"};
    if (!e_.ver.row_logprobs(r0_ + row0, n, picks, top, out)) return {Status::Error, "logprobs: the head logits read failed"};
    return {};
}

Result QfnSession::copy_logits(int row, float* out) {
    if (solo_now()) return e_.ver.copy_logits(row, out) ? Result{} : Result{Status::Error, "qwen4exp: the logits read failed"};
    if (row < 0 || row >= rows_ || !e_.ver.copy_logits(r0_ + row, out)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

Result QfnSession::resample_row(int row, const float* bias, int32_t& token) {
    if (solo_now()) {
        std::string err;
        const std::vector<float> b(bias, bias + e_.n_vocab);
        if (!e_.ver.resample_row(row, e_.solo_pos_, b, token, err)) return {Status::Error, err};
        return {};
    }
    if (row < 0 || row >= rows_) return {Status::Error, "qwen4exp: a draw outside the slot's window"};
    const std::vector<float> b(bias, bias + e_.n_vocab);
    std::string err;
    if (!e_.ver.resample_row(r0_ + row, pos0_, b, token, err)) return {Status::Error, err};
    e_.win_out[r0_ + row] = token;
    return {};
}


Result QfnSession::set_logit_bias(const float* bias) {
    if (e_.turns) return e_.slot_bias(b_, bias);   // each slot's own bias, set before its window
    if (solo_now()) return e_.solo_bias(bias);
    // the verifier's bias is one for every row of a window, so a slot cannot take its own beside the others
    if (bias != nullptr) return {Status::NotImplemented, "this model takes no logit_bias"};
    return {};
}

// ---- the cells and the running state

Result QfnSession::kv_back(int64_t positions) { return e_.slot_kv_back(b_, positions); }

void QfnSession::kv_trim(int64_t positions) { e_.slot_kv_trim(b_, positions); }

std::string QfnSession::kv_pool_line() const { return e_.kv_line(b_); }

int64_t QfnSession::kv_bytes() const { return e_.slot_kv_bytes(b_); }

uint64_t QfnSession::kv_room_wanted(int64_t positions) { return e_.slot_room_wanted(b_, positions); }

uint64_t QfnSession::prompt_room_wanted(int64_t pos, int64_t tokens, bool window_eligible, uint64_t* loan_cost_bytes) {
    return e_.read_room_wanted(b_, pos, tokens, window_eligible, loan_cost_bytes);
}

void QfnSession::kv_room_take() { e_.room_take(); }

int64_t QfnSession::kv_ceiling() { return e_.kv_ceiling(); }

void QfnSession::prepare_resume(const uint8_t* data, size_t bytes, int64_t remaining,
                                const std::vector<int>& active, bool cells) {
    auto& r = e_.resume_;
    r = {};
    if (!e_.demand_.size() || bytes < e_.kHeadBytes || remaining <= 0 ||
        !e_.demand_.load(r.prefix, data + e_.kHeadBytes, bytes - e_.kHeadBytes) || !r.prefix.mass) return;
    r.active = active;
    r.remaining = remaining;
    // With incoming cells, wait for their existing idle fence before
    // issuing copies. Without cells the running-state copy is next.
    if (!cells && !e_.wake_prefix()) basalt::log::warn("basalt demand", "prefix refill failed");
}

size_t QfnSession::running_bytes() const { return e_.running_bytes(b_); }

Result QfnSession::running_state(int64_t pos, bool save, basalt::core::RunningState& s) {
    e_.drain_auto_draft();
    std::string err;
    if (!e_.slot_running_state(b_, pos, save, s, err)) return {Status::Error, err};
    return {};
}

Result QfnSession::running_restored(int64_t pos, const uint8_t* head) {
    e_.drain_auto_draft();
    std::string err;
    if (!e_.slot_running_restored(b_, pos, head, err)) return {Status::Error, err};
    return {};
}

size_t QfnSession::cells_bytes(int64_t positions) const { return e_.slot_cells_bytes(b_, positions); }

Result QfnSession::save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) {
    e_.drain_auto_draft();
    std::string err;
    if (!e_.slot_save_cells(b_, kv, positions, err)) return {Status::Error, err};
    return {};
}

Result QfnSession::restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t positions) {
    e_.drain_auto_draft();
    std::string err;
    if (!e_.slot_restore_cells(b_, kv, positions, err)) return {Status::Error, err};
    return {};
}

bool QfnSession::direct_arena_kv_capable() const { return e_.slot_direct_arena_kv_capable(b_); }

Result QfnSession::park_direct_arena(basalt::core::ConversationStore& store,
                                     const basalt::core::ConversationCheckpoint& live,
                                     const std::vector<basalt::core::ConversationCheckpoint>& checkpoints, bool cvec,
                                     bool& parked) {
    e_.drain_auto_draft();
    std::string err;
    if (!e_.slot_park_direct_arena(b_, store, live, checkpoints, cvec, parked, err)) return {Status::Error, err};
    return {};
}

Result QfnSession::restore_direct_arena(basalt::core::ConversationStore& store,
                                        const basalt::core::ConversationStore::Match& match,
                                        basalt::core::ConversationCheckpoint& live_out,
                                        std::vector<basalt::core::ConversationCheckpoint>& checkpoints_out,
                                        bool& cvec_out) {
    e_.drain_auto_draft();
    std::string err;
    if (!e_.slot_restore_direct_arena(b_, store, match, live_out, checkpoints_out, cvec_out, err))
        return {Status::Error, err};
    return {};
}

Result QfnSession::set_history(const int32_t* tokens, int64_t n) {
    e_.slot_set_history(b_, tokens, n);
    return {};
}

Result QfnSession::sync_penalty_ring(const int32_t* tokens, int64_t n) {
    std::string err;
    if (!e_.slot_sync_pen_ring(b_, tokens, n, err)) return {Status::Error, err};
    return {};
}

Result QfnSession::rollback_penalty_ring(int64_t target_len, bool& exact_ok) {
    std::string err;
    if (!e_.slot_rollback_pen_ring(b_, target_len, exact_ok, err)) return {Status::Error, err};
    return {};
}

Result QfnSession::rollback_speculative_window(int64_t target_pos, int64_t target_ids_len) {
    return e_.rollback_speculative_window(b_, target_pos, target_ids_len);
}

QfnEngine::SlotPenRing& QfnEngine::pen_ring_at(int b) {
    const int n_slots = bslot_ss.empty() ? 1 : std::max(1, (int) bslot_ss[0].size());
    const int need = std::max(n_slots, b >= 0 ? b + 1 : 1);
    if ((int) pen_rings.size() < need) pen_rings.resize((size_t) need);
    const int idx = (b >= 0 && b < (int) pen_rings.size()) ? b : 0;
    pen_rings[(size_t) idx].dev = pen_ring_device();
    return pen_rings[(size_t) idx];
}

bool QfnEngine::slot_sync_pen_ring(int b, const int32_t* toks, int64_t n, std::string& e) {
    if (!pen_ring_capable()) {
        e = "GPU penalty ring unavailable";
        return false;
    }
    SlotPenRing& sp = pen_ring_at(b);
    const basalt::core::OnDevice on_h(sp.dev);
    return sp.ring.seed(toks, n, pen_ring_stream(), e);
}

bool QfnEngine::slot_rollback_pen_ring(int b, int64_t target_len, bool& exact_ok, std::string& e) {
    exact_ok = false;
    SlotPenRing& sp = pen_ring_at(b);
    if (!sp.ring.ready()) return true;
    const basalt::core::OnDevice on_h(sp.dev);
    return basalt::kernels::gpu_penalty_ring_rollback(sp.ring, target_len, pen_ring_stream(), exact_ok, e);
}

bool QfnEngine::slot_rollback_pen_ring_delta(int b, int32_t delta, bool& exact_ok, std::string& e) {
    exact_ok = false;
    if (delta <= 0) {
        exact_ok = true;
        return true;
    }
    SlotPenRing& sp = pen_ring_at(b);
    if (!sp.ring.ready()) return true;
    const basalt::core::OnDevice on_h(sp.dev);
    if (cudaStreamSynchronize(pen_ring_stream()) != cudaSuccess) {
        e = "GPU penalty ring sync failed";
        return false;
    }
    int64_t cur_len = 0;
    if (basalt::core::device_copy(&cur_len, sp.ring.d_len, sizeof(int64_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        e = "GPU penalty ring len copy failed";
        return false;
    }
    const int64_t target_len = std::max<int64_t>(0, cur_len - (int64_t) delta);
    return basalt::kernels::gpu_penalty_ring_rollback(sp.ring, target_len, pen_ring_stream(), exact_ok, e);
}

void QfnEngine::fill_pen_seg(basalt::kernels::GpuPenaltyBatchArgs& pa, int seg, int b, int r0, int T, int hn) {
    const SlotPenRing& sp = pen_ring_at(b);
    pa.row0[seg] = r0;
    pa.seg_len[seg] = T;
    pa.pen_n[seg] = hn;
    pa.d_ring[seg] = sp.ring.d_ring;
    pa.d_len[seg] = sp.ring.d_len;
    pa.d_undo_tok[seg] = sp.ring.d_undo_tok;
    pa.d_undo_old_len[seg] = sp.ring.d_undo_old_len;
    pa.d_undo_count[seg] = sp.ring.d_undo_count;
    pa.d_undo_head[seg] = sp.ring.d_undo_head;
}

bool QfnEngine::reconstruct_pen_rows(int b, const int32_t* win_tok, int T, int hn, int pen_stride, int32_t* dst,
                                     std::string& e) {
    SlotPenRing& sp = pen_ring_at(b);
    if (!sp.ring.ready()) {
        e = "GPU penalty ring not ready";
        return false;
    }
    const basalt::core::OnDevice on_h(sp.dev);
    if (cudaStreamSynchronize(pen_ring_stream()) != cudaSuccess) {
        e = "GPU penalty ring sync failed";
        return false;
    }
    int64_t len = 0;
    if (basalt::core::device_copy(&len, sp.ring.d_len, sizeof(int64_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        e = "GPU penalty ring len copy failed";
        return false;
    }
    const int cap = basalt::kernels::kPenaltyRingCap;
    const int take = (int) std::min<int64_t>(len, cap);
    std::vector<int32_t> ring_h((size_t) cap, -1);
    if (take > 0 &&
        basalt::core::device_copy(ring_h.data(), sp.ring.d_ring, (size_t) cap * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        e = "GPU penalty ring buffer copy failed";
        return false;
    }
    std::vector<int32_t> linear((size_t) take);
    const int64_t start = len - take;
    for (int j = 0; j < take; ++j) linear[(size_t) j] = ring_h[(size_t) ((start + j) & (cap - 1))];
    std::vector<int32_t> tmp((size_t) T * (size_t) hn);
    basalt::kernels::penalty_rows(linear.data(), (int64_t) take, win_tok, T, hn, tmp.data());
    for (int j = 0; j < T; ++j) {
        int32_t* row = dst + (size_t) j * (size_t) pen_stride;
        std::fill(row, row + (pen_stride - hn), -1);
        std::copy(tmp.data() + (size_t) j * hn, tmp.data() + (size_t) (j + 1) * hn, row + (pen_stride - hn));
    }
    return true;
}

void QfnEngine::fill_accept_args(basalt::kernels::GpuAcceptArgs& aa, const basalt::model::DecodeRequest* reqs,
                                 const int* row0, int n) {
    aa.n_segs = n;
    aa.n_eos = std::min(reqs[0].n_eos, basalt::kernels::kPipeMaxEos);
    for (int e = 0; e < aa.n_eos; ++e) aa.eos_ids[e] = (int32_t) reqs[0].eos_ids[e];
    for (int i = 0; i < n; ++i) {
        aa.row0[i] = row0[i];
        aa.len[i] = reqs[i].n_tokens;
        aa.pos0[i] = reqs[i].pos;
        aa.rem_tokens[i] = std::max<int64_t>(1, reqs[i].rem_tokens);
    }
}

// ---- the prompt

// The session owns any tail retained across synchronous chunks.
Result QfnSession::prefill_chunk(const basalt::model::PrefillRequest& r) {
    e_.drain_auto_draft();
    std::string err;
    if ((!reading_ && !e_.admit_gdn(b_, r, err)) || (r.pos == 0 && !e_.zero_slot(b_, err))) {
        (void) e_.release_kept_own();
        return {Status::Error, err};
    }
    if (!reading_ && e_.batch_adapt) {
        auto& routes = e_.routes_[b_];
        e_.flush_slot_routes(b_);
        e_.demand_.finish_prompt(routes.profile, routes.prompt);
        routes.read_counts.clear();
        routes.read_rows = 0;
    }
    reading_ = true;
    const int64_t stopped = e_.slot_read(b_, r, err, this);
    if (stopped == 0) return {};
    if (stopped == QfnEngine::kReadRefused) return {Status::Refused, err};
    if (r.stop && r.stop()) return {};   // the engine ends a cancelled read
    return {Status::Error, err};
}

bool QfnSession::prefill_mixed_embeddings() const {
    static const bool blocks = basalt::core::exp_flag("image_blocks", 0) != 0;   // each picture a read of its own, to check against
    return !e_.mrope_host.empty() && !blocks;
}

void QfnSession::end_prompt() {
    if (!reading_) return;
    reading_ = false;
    std::string err;
    if (!e_.read_finish(b_, err)) basalt::log::warn("basalt serve", "the prompt path's buffers: %s", err.c_str());
    prompt_read_.reset();
    // the prompt's pictures are read: the slot's text cells rotate by the shifted identity rows, and its range of the
    // image position table is the next picture read's
    if (!e_.mrope_host.empty()) {
        const QfnEngine::SlotVision& sv = e_.vis_slot[(size_t) b_];
        (void) e_.vis_set(b_, VisFold{sv.fold}, std::vector<VisImg>(sv.imgs), false, err);
    }
    if (e_.batch_adapt) {
        auto& routes = e_.routes_[b_];
        e_.flush_slot_routes(b_);
        e_.demand_.finish_prompt(routes.profile, routes.prompt);
        routes.read_counts.clear();
        routes.read_rows = 0;
    }
}

Result QfnSession::prepare_decode_round(std::vector<int>& slots, const std::vector<int64_t>& remaining) {
    std::string err;
    if (!e_.plan_decode_round(slots, remaining, err)) return {Status::Error, err};
    if (e_.df_on) {
        e_.draft_slots_.clear();
        // A quantum can reorder the slots and disables drafting. Otherwise remaining is in slot order.
        if (e_.live_draft_ || e_.plain_sample_) {
            for (size_t i = 0; i < slots.size(); ++i)
                if (remaining[i] > 1 && !e_.slot_state(slots[i]).gdn_tier2) e_.draft_slots_.push_back(slots[i]);
        }
    }
    return {};
}

Result QfnSession::round_begin(int running) {
    std::string err;
    if (!e_.round_begin(running, err)) return {Status::Error, err};
    return {};
}

// ---- the engine's facts

Result QfnSession::probe_env(basalt::program::ProbeEnv& env) { return e_.probe_env(env); }

Result QfnSession::set_low_memory(bool low, int64_t& expert_slots) {
    std::string err;
    if (!e_.sleep_cache(low, expert_slots, err)) return {Status::Error, err};
    return {};
}

Result QfnSession::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    std::string err;
    if (!e_.vram_reserve(mib, expert_slots, err)) return {Status::Error, err};
    return {};
}

QfnSession::ExpertCounts QfnSession::expert_counts() const {
    const basalt::program::serve::LookupCounts c = e_.lookup_counts_now();
    ExpertCounts o;
    o.hits = c.hits;
    o.lookups = c.lookups;
    o.offloaded = c.offloaded;
    o.files = c.files;
    return o;
}

std::vector<QfnSession::CardExperts> QfnSession::experts_by_card() const { return e_.cards_experts(); }

bool QfnSession::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    return e_.expert_map(total, homes, routed);
}

std::string QfnSession::info_words() const { return e_.info_words(); }

}  // namespace basalt::models::qwen4exp::serve
