// src/models/qwen4exp/serve/qfn_session.cpp - a slot as a session of the shared engine: its windows on the verifier, its kept
// rows committed at once, its drafts from the drafter's store of the slot, its cells, state and prompt reads.
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_session.hpp"

#include <cstdlib>

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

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
    cum_ = basalt::core::DraftCumAdapt{};
    cum_.df2 = e_.mtp.is_dflash2();
    acc_ = 0.6;
    since_draft_ = 0;
    n_dr_ = 0;
}

// a start without slots (a KV format whose windows cannot batch) runs the verifier's solo windows: no batch rows
// A window of more rows than the device-planned expert tail holds plans its experts on the host, which costs a round more
// than its drafts return: drafts fill a round up to the device-planned rows, past them a slot takes one row.
int QfnSession::round_rows(int slots) const {
    if (e_.ver.all_resident_on()) {
        const int ar_cap = (int) basalt::core::exp_flag("qfn_ar_batch_rows", 20);
        return std::min(batch_rows(), std::max(slots, ar_cap));
    }
    return std::min(batch_rows(), std::max(slots, basalt::kernels::kVerifyDmMaxT));
}

bool QfnSession::measured_rounds() const {
    const bool keep_spec = e_.ver.all_resident_on() ||
                           (e_.ver.dm_active() && e_.xcache.full_slots() > 0 &&
                            e_.xcache.slots() * 10 >= e_.xcache.full_slots() * 8);
    return basalt::core::exp_flag("qfn_ar_measured", keep_spec ? 0 : 1) != 0;
}

int QfnSession::short_spec_cap(int cap) const {
    return e_.ver.all_resident_on() ? cap : std::min(cap, 16);
}

int QfnSession::batch_rows() const { return e_.solo() || e_.turns ? 0 : std::min(basalt::kernels::kVerifyMaxT, e_.ver.max_t()); }
int QfnSession::max_window() const { return e_.solo() ? (e_.mtp_on ? e_.S : 1) : e_.batch_spec ? e_.S : 1; }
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
    for (int i = 0; i < v.n; ++i) {
        ss[i] = static_cast<QfnSession*>(v.ss[i]);   // the driver checked they are this model's
        ss[i]->solo_win_ = false;                    // (a slot that ran alone before runs in this window's rows now)
    }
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
    // a lone running slot takes the verifier's solo windows (captured graphs, no segment tables): faster than a batch window of one
    solo_win_ = e_.solo() || e_.solo_enter(b_, r.pos);
    if (solo_win_) return e_.solo_window(b_, r);
    if (e_.turns) return {Status::Error, "qwen4exp: the slot's solo windows could not start (no room for their graphs?)"};
    if (r.pos == 0 && !e_.commit_settle(err)) return {Status::Error, err};
    if (r.pos == 0 && !e_.zero_slot(b_, err)) return {Status::Error, err};
    if (!e_.slot_windows(&self, &r, 1, err)) return {Status::Error, err};
    if (r.row_tokens != nullptr) std::copy(e_.win_out, e_.win_out + r.n_tokens, r.row_tokens);
    if (r.next_token != nullptr) *r.next_token = e_.win_out[r.n_tokens - 1];
    if (r.logits != nullptr && !e_.ver.copy_logits(r.n_tokens - 1, r.logits)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

// The rows each segment of the last window keeps: the drafter's length rule and draft share learn from them, then the
// commit, beside the drafts when they follow (draft_batch waits for it), else at once.
Result QfnSession::decode_kept(basalt::model::ModelSession* const* sessions, const int* kept, int n) {
    if (static_cast<QfnSession*>(sessions[0])->solo_now()) return e_.solo_kept(kept[0]);
    QfnEngine& rt = e_;
    if (n != rt.win_segs) return {Status::Error, "qwen4exp: the kept rows do not match the last window's segments"};
    int nk[basalt::kernels::kVerifyMaxT] = {};
    for (int i = 0; i < n; ++i) {
        QfnSession& s = *static_cast<QfnSession*>(sessions[i]);
        if (kept[i] < 1 || kept[i] > s.rows_) return {Status::Error, "qwen4exp: a kept row count out of range"};
        nk[i] = s.kept_ = kept[i];
        const int a = kept[i] - 1, Tw = s.rows_;
        if (Tw > 1 && s.own_) {
            s.cum_.df2 = rt.mtp.is_dflash2();
            s.cum_.observe(s.dp_, Tw - 1, a);
        }
        if (Tw > 1) s.acc_ = 0.8 * s.acc_ + 0.2 * ((double) a / (double) (Tw - 1));
        rt.bt_slotwin += 1;
        rt.bt_tokens += kept[i];
        rt.bt_dr_off += Tw - 1;
        rt.bt_dr_acc += a;
        if (rt.logit_hash)
            for (int e = 0; e < kept[i]; ++e)
                basalt::log::raw("LH %d %lld %016llx\n", s.b_, (long long) (s.pos0_ + e), (unsigned long long) rt.row_hash(s.r0_ + e));
    }
    if (rt.mtp_on && rt.mtp.is_dflash2() && !rt.in_read_windows_) {
        rt.df2_batch_pend_n_ = n;
        for (int i = 0; i < n; ++i) {
            const QfnSession& s = *static_cast<const QfnSession*>(sessions[i]);
            rt.df2_batch_pend_[i] = {s.b_, s.r0_, s.kept_, s.pos0_};
        }
    }
    std::string err;
    const Clock::time_point c0 = Clock::now();
    if (rt.batch_spec) {
        if (!rt.ver.commit_slots_begin(nk, err)) return {Status::Error, err};
        rt.commit_open = true;
    } else if (!rt.ver.commit_slots(nk, err)) {
        return {Status::Error, err};
    }
    rt.bt_commit += std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    return {};
}

Result QfnSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (solo_now()) return e_.solo_draft(anchor, pos, n);
    basalt::model::ModelSession* self = this;
    return draft_batch(&self, &anchor, &pos, &n, 1);
}

// The next windows' drafts of the slots that go on, on their resident draft K/V stores, beside the last window's
// commit.  When not every slot can verify drafts (the window holds as many rows as slots), the slots likeliest to use
// them draft and the others only advance their draft K/V.
Result QfnSession::draft_batch(basalt::model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int*, int count) {
    constexpr int MR = basalt::kernels::kVerifyMaxT;
    QfnEngine& rt = e_;
    if (count == 1 && static_cast<QfnSession*>(peers[0])->solo_now()) return rt.solo_draft(anchors[0], pos[0], 1);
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
    if (rt.mtp.is_dflash2()) rt.mtp.set_ver_tap(rt.ver.df2_tap(), rt.ver.df2_tap_stride_rows());
    int ord[MR];
    for (int i = 0; i < count; ++i) ord[i] = i;
    sort_small(ord, count, [&](int x1, int x2) {
        return ss[x1]->acc_ + 0.05 * (double) ss[x1]->since_draft_ > ss[x2]->acc_ + 0.05 * (double) ss[x2]->since_draft_;
    });
    const int nfull = std::min(count, MR - count);
    const float* Rw = rt.mtp.keep_rows(rt.ver.final_R_all(), rt.win_rows, err);
    if (Rw == nullptr) return {Status::Error, err};
    const int64_t HCN = (int64_t) rt.g.hc * rt.g.n_embd;
    int32_t picks_buf[MR][MR] = {};
    auto fill_picks = [&](int ci, const QfnSession& s) {
        for (int r = 0; r < s.rows_ && r < MR; ++r) picks_buf[ci][r] = rt.win_out[s.r0_ + r];
        if (anchors != nullptr && s.kept_ > 0 && s.kept_ <= MR) picks_buf[ci][s.kept_ - 1] = anchors[ord[ci]];
    };
    if (count >= 1 && rt.mtp.batch_seg_ok()) {
        basalt::core::MtpSeqReq reqs[MR] = {};
        const int want = std::max(0, std::min(rt.S_mtp - 1, basalt::core::kMtpChainMax - 1));
        int req_n = count;
        for (int ci = 0; ci < count; ++ci) {
            QfnSession& s = *ss[ord[ci]];
            fill_picks(ci, s);
            s.cum_.df2 = rt.mtp.is_dflash2();
            s.n_dr_ = 0;
            basalt::core::MtpSeqReq& rq = reqs[ci];
            rq.id = s.b_;
            rq.R_rows = Rw + (size_t) s.r0_ * HCN;
            rq.row0 = s.r0_;
            rq.tokens = picks_buf[ci];
            rq.p = s.pos0_;
            rq.ple_ss = rt.bslot_ss[0][(size_t) s.b_].get();
            if (ci < nfull && want > 0) {
                rq.T = s.rows_;
                rq.a = s.kept_ - 1;
                if (rt.mtp.is_dflash2()) {
                    if (count >= 4) {
                        rq.want_drafts = std::min(want, rt.ver.all_resident_on() ? 5 : 4);
                    } else if (count >= 2) {
                        rq.want_drafts =
                            (s.cum_.th() < basalt::core::draft_cum_base() * 0.88f) ? want : std::min(want, rt.ver.all_resident_on() ? 6 : 4);
                    } else {
                        rq.want_drafts = want;
                    }
                } else {
                    rq.want_drafts = want;
                }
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
        // Any DFlash2 slot from the window that finished its turn (not in `peers`) catches up its kept rows here too.
        if (rt.mtp.is_dflash2() && rt.df2_batch_pend_n_ > 0) {
            for (int pi = 0; pi < rt.df2_batch_pend_n_ && req_n < MR; ++pi) {
                const QfnEngine::Df2Pend& p = rt.df2_batch_pend_[pi];
                bool seen = false;
                for (int ci = 0; ci < count; ++ci)
                    if (ss[ci]->b_ == p.b) { seen = true; break; }
                if (!seen && p.kept > 0) {
                    basalt::core::MtpSeqReq& rq = reqs[req_n++];
                    rq.id = p.b;
                    rq.R_rows = Rw + (size_t) p.r0 * HCN;
                    rq.row0 = p.r0;
                    rq.T = p.kept;
                    rq.a = p.kept - 1;
                    rq.p = p.pos0;
                    rq.want_drafts = 0;
                }
            }
            rt.df2_batch_pend_n_ = 0;
        }
        if (!rt.mtp.draft_seqs(reqs, req_n, err)) return {Status::Error, err};
    } else {
        for (int ci = 0; ci < count; ++ci) {
            QfnSession& s = *ss[ord[ci]];
            fill_picks(ci, s);
            s.cum_.df2 = rt.mtp.is_dflash2();
            const float* rows = Rw + (size_t) s.r0_ * HCN;
            const int32_t* picks = picks_buf[ci];
            rt.mtp.set_ple_session(rt.bslot_ss[0][(size_t) s.b_].get());
            if (rt.mtp.is_dflash2() && rt.mtp.dflash2())
                rt.mtp.dflash2()->set_ple_session(rt.bslot_ss[0][(size_t) s.b_].get());
            s.n_dr_ = 0;
            if (ci < nfull) {
                rt.mtp.set_cum_th(s.cum_.th());
                if (rt.mtp.is_dflash2() && rt.mtp.dflash2()) rt.mtp.dflash2()->set_cum_th(s.cum_.th());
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
        rt.mtp.set_ple_session(&rt.ss);
        if (rt.mtp.is_dflash2() && rt.mtp.dflash2()) rt.mtp.dflash2()->set_ple_session(&rt.ss);
        if (!rt.mtp.idle(err)) return {Status::Error, err};   // (the kept rows are copied)
    }
    rt.bt_draft += std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
    if (!rt.commit_settle(err)) return {Status::Error, err};
    return {};
}

// every draft the chain made (a lookup proposal is matched against the first)
Result QfnSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    if (solo_now()) return e_.solo_draft_end(ids, conf, max_n, n);
    n = std::min(n_dr_, max_n);
    std::copy(dr_, dr_ + n, ids);
    std::copy(dp_, dp_ + n, conf);
    return {};
}

// the drafts the draft-length rule keeps, as the chain applied it, within the drafter's windows
int QfnSession::own_window(const float* chance, int n) const {
    int T = 1;
    float th = solo_now() ? e_.solo_cum_.th() : cum_.th();
    const bool is_df2 = cum_.df2 || e_.mtp.is_dflash2();
    if (is_df2 && e_.ver.all_resident_on() && !e_.solo() && e_.slots_running_ > 1) th *= 0.78f;
    while (T < e_.S_mtp && T - 1 < n &&
           (is_df2 ? basalt::core::draft_keep_df2(chance, T - 1, th)
                   : basalt::core::draft_keep(chance, T - 1, th)))
        ++T;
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

void QfnSession::kv_room_take() { e_.room_take(); }

int64_t QfnSession::kv_ceiling() { return e_.kv_ceiling(); }

size_t QfnSession::running_bytes() const { return e_.running_bytes(b_); }

Result QfnSession::running_state(int64_t pos, bool save, basalt::core::RunningState& s) {
    std::string err;
    if (!e_.slot_running_state(b_, pos, save, s, err)) return {Status::Error, err};
    return {};
}

Result QfnSession::running_restored(int64_t pos, const uint8_t* head) {
    std::string err;
    if (!e_.slot_running_restored(b_, pos, head, err)) return {Status::Error, err};
    return {};
}

size_t QfnSession::cells_bytes(int64_t positions) const { return e_.slot_cells_bytes(b_, positions); }

Result QfnSession::save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) {
    std::string err;
    if (!e_.slot_save_cells(b_, kv, positions, err)) return {Status::Error, err};
    return {};
}

Result QfnSession::restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t positions) {
    std::string err;
    if (!e_.slot_restore_cells(b_, kv, positions, err)) return {Status::Error, err};
    return {};
}

Result QfnSession::set_history(const int32_t* tokens, int64_t n) {
    e_.slot_set_history(b_, tokens, n);
    return {};
}

// ---- the prompt

// Positions [pos, pos + n) read into the slot, on the main card (or across the cards): the prompt path's buffers are
// lent from the expert cache for the part and stay lent until end_prompt, while the read goes on in more parts.
Result QfnSession::prefill_chunk(const basalt::model::PrefillRequest& r) {
    std::string err;
    if (r.pos == 0 && !e_.zero_slot(b_, err)) return {Status::Error, err};
    if (!reading_ && !e_.drive.d.usage.empty() && e_.stages.empty()) e_.sp.route_hist_reset();   // counts this prompt's routing for the usage seed
    reading_ = true;
    const int64_t stopped = e_.slot_read(b_, r, err, this);
    if (stopped == 0) return {};
    if (r.stop && r.stop()) return {};   // the engine ends a cancelled read
    return {Status::Error, err};
}

void QfnSession::end_prompt() {
    if (!reading_) return;
    reading_ = false;
    std::string err;
    if (!e_.read_finish(b_, err)) basalt::log::warn("basalt serve", "the prompt path's buffers: %s", err.c_str());
    // a request decoded alone starts its adaptation from the experts its own prompt routed to
    if (!e_.drive.d.usage.empty() && e_.stages.empty()) {
        std::vector<uint32_t> hist;
        int64_t hist_tokens = 0;
        if (e_.sp.route_hist_take(hist, hist_tokens) && e_.slots_running_ <= 1)
            seed_usage_from_prompt(e_.drive.d.usage, hist, hist_tokens, e_.host_res, e_.g.n_expert, e_.peer);
    }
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
