// src/models/qwen4exp/serve/qfn_solo.cpp - a start without slots (a KV format whose attention cannot run batch windows): the
// one conversation's windows run on the verifier's solo path, its kept rows commit at once, and the draft layer drafts from
// the window's rows, all behind the same session hooks as a slot.
#include "basalt/kernels/logprobs.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_session.hpp"

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

bool QfnEngine::solo_enter(int b, int64_t pos) {
    (void) pos;
    if (!live_draft_ || solo_off_ || bslot_ss.empty() || !stages.empty() || slot_state(b).gdn_tier2 ||
        ((slots_running_ > 1 || read_others_) && !turns)) return false;
    std::string e;
    if (solo_bound_ != nullptr && solo_b_ == b) return true;
    if (!commit_settle(e) || !ver.wait_commit(e)) return false;
    // the slot's own state under the solo windows: a view carrying it, slot 0's too (bound to the solo session itself, a slot-0
    // window differs from the same window in a batch)
    if (solo_bound_ != nullptr) solo_leave(e);
    make_view(rviews[(size_t) b], b);
    basalt::core::SessionState* view = &rviews[(size_t) b];
    // the shared solo graph set (or up to kSoloSets) takes device memory: with the elastic KV it comes out of the expert
    // cache, as a batch window's does
    if (!ver.has_solo_set(view)) {
        constexpr int kSoloSets = 4;
        constexpr uint64_t kSoloGraphBytes = 48ull << 20;
        const int sets = ver.solo_set_count();
        bool fresh = sets < kSoloSets;
        if (fresh) {
            size_t fb = 0, tb = 0;
            basalt::core::gpu_mem_info(&fb, &tb);
            fresh = (kv_floor > 0 || (int64_t) fb >= ((int64_t) o.vram_reserve_mib << 20) + (int64_t) kSoloGraphBytes + (208ll << 20)) &&
                    graph_room(kSoloGraphBytes, e);
        }
        if ((!fresh && sets == 0) || !ver.warm_session(view, e, fresh)) {
            if (!e.empty()) basalt::log::warn("basalt serve", "slot %d's solo windows: %s", b, e.c_str());
            return false;
        }
    }
    if (!ver.bind_session(view, e) || (mtp_on && batch_spec && !mtp.use_store(b, e))) return false;
    if (mtp_on) mtp.set_ple_session(view);
    solo_bound_ = view;
    solo_b_ = b;
    return true;
}

// The first slot's solo windows' graphs captured at the start, the first conversation's room for them made
// then, so no prompt's first window waits on them: the same graphs the first window would capture.
void QfnEngine::warm_solo_graphs() {
    if (!solo_enter(0, 0)) return;
    std::string e;
    solo_leave(e);
}

// the batch windows run again: the verifier on the stage's own session, the PLE window the solo commits advanced back in the slot
void QfnEngine::solo_leave(std::string& e) {
    last_window_end_ = Clock::time_point{};
    round_rb0_ = Clock::time_point{};
    drain_auto_draft();
    (void) df2_flush(e);
    if (solo_bound_ == nullptr) {   // without slot sessions the windows ran on the main session: their commit lands now
        if (solo()) (void) ver.wait_commit(e);
        return;
    }
    (void) ver.wait_commit(e);
    if (solo_bound_ != &ss) {
        basalt::core::SessionState& t = slot_state(solo_b_);
        t.ple_prev[0] = solo_bound_->ple_prev[0];
        t.ple_prev[1] = solo_bound_->ple_prev[1];
        t.ple_token = solo_bound_->ple_token;
    }
    (void) ver.bind_session(&ss, e);
    if (mtp_on) mtp.set_ple_session(&ss);
    solo_bound_ = nullptr;
    solo_b_ = -1;
}

Result QfnEngine::solo_window(int b, const basalt::model::DecodeRequest& r) {
    constexpr int MR = basalt::kernels::kVerifySegMaxT;
    last_window_end_ = Clock::time_point{};
    round_rb0_ = Clock::time_point{};
    std::string e;
    if (r.n_tokens < 1 || r.n_tokens > MR) return {Status::Error, "a window of " + std::to_string(r.n_tokens) + " rows"};
    if (!df_rings_optional(b, r.pos, e)) return {kv_short ? Status::Refused : Status::Error, e};
    drain_auto_draft();
    ver.set_post_accept_hook(nullptr);
    if (!df2_flush(e)) return {Status::Error, e};
    if (r.pos == 0 && (!commit_settle(e) || !ver.wait_commit(e) || !zero_slot(b, e))) return {Status::Error, e};
    nvme_clean_invalidate_from(b, r.pos);
    if (r.pos == 0 && solo_bound_ != nullptr && solo_bound_ != &ss) make_view(*solo_bound_, b);   // (zeroed: the view's PLE window too)
    if (bslot_ss.empty()) {   // a start without slots has no round to run these
        if (mtp_on && !mtp.use_main(e)) return {Status::Error, e};
        if (!round_begin(1, e)) return {Status::Error, e};
    } else if (solo_bound_ != &ss && solo_bound_ != &rviews[(size_t) b]) {
        return {Status::Error, "qwen4exp: a solo window of a slot that is not bound"};
    }
    basalt::kernels::SamplerParams sp;
    sp.greedy = true;
    if (r.sampling != nullptr) sp = *r.sampling;
    ver.set_sampling(sp);
    // a list longer than the top_k kernels keep is sampled through sorted rows: their buffers before the window
    if (!sp.greedy && basalt::kernels::sampler_list_len(sp.top_k, (int) n_vocab) > basalt::kernels::kSamplerNarrowMax &&
        (!ver.reserve_wide_sampler(e) || (pipe_on && !ver_b.reserve_wide_sampler(e))))
        return {Status::Error, e};
    // the penalty histories: zero-copy GPU ring when fast-path + <= kPenaltyRingCap, else host rows
    const int hn = (r.history != nullptr || (r.use_gpu_penalty_ring && r.history_len > 0)) ? r.history_len : 0;
    solo_gpu_pen_ = false;
    ver.clear_gpu_penalty();
    ver.clear_fast_accept();
    if (hn > 0) {
        const int pen_slot = bslot_ss.empty() ? 0 : b;
        if (r.use_gpu_penalty_ring && r.n_tokens <= basalt::kernels::kPipeMaxT && pen_ring_capable() &&
            (size_t) r.n_tokens * (size_t) hn <= kHistSlots && pen_ring_at(pen_slot).ring.ready()) {
            basalt::kernels::GpuPenaltyBatchArgs pa{};
            pa.n_segs = 1;
            pa.max_pen_h = hn;
            fill_pen_seg(pa, 0, pen_slot, 0, r.n_tokens, hn);
            ver.set_gpu_penalty(pa, d_hist);
            solo_gpu_pen_ = true;
            solo_gpu_pen_slot_ = pen_slot;
        } else {
            const int32_t* hsrc = r.history;
            std::vector<int32_t> fallback_hist;
            if (hsrc == nullptr) {
                fallback_hist.assign((size_t) r.n_tokens * (size_t) hn, -1);
                if (!reconstruct_pen_rows(pen_slot, r.tokens, r.n_tokens, hn, hn, fallback_hist.data(), e))
                    return {Status::Error, e};
                hsrc = fallback_hist.data();
            }
            const int rows = r.n_tokens;
            for (int j = 0; j < rows; ++j) {
                int32_t* row = hist_stage.data() + (size_t) j * (size_t) hn;
                std::copy(hsrc + (size_t) j * hn, hsrc + (size_t) (j + 1) * hn, row);
            }
            const basalt::core::OnDevice on_h(hist_dev);
            if (basalt::core::device_copy(d_hist, hist_stage.data(), (size_t) rows * (size_t) hn * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
                return {Status::Error, "the penalty histories could not be staged"};
        }
    }
    ver.set_history(hn > 0 ? d_hist : nullptr, hn);
    if (turns && bias_any_ && bias_bound_ != b) {   // the slots share the verifier: its bias is the window's slot's
        static const std::vector<float> none;
        const std::vector<float>& v = (size_t) b < slot_bias_.size() ? slot_bias_[(size_t) b] : none;
        if (!ver.set_logit_bias(v, e)) return {Status::Error, e};
        bias_bound_ = b;
    }
    {   // the slot's rows of the image position table, as its batch windows read them; a solo request drafts on the
        // main sequence, which takes the same rows
        const int32_t ro = vis_rope_offset(b);
        ver.set_solo_rope_offset(ro);
        if (pipe_on) ver_b.set_solo_rope_offset(ro);
        if (mtp_on) mtp.set_rope_offset(mtp.main_store(), ro);
    }
    drive.d.layers = 0;
    drive.d.experts = 0;
    drive.d.failed = false;
    // the block drafter's commit of the window's rows starts from the graph's taps event, beside the window's head
    solo_early_ = false;
    solo_early_err_.clear();
    if (df_on && ver.df_taps_event() != nullptr) {
        const int sess = solo_b_ >= 0 ? solo_b_ : 0, n = r.n_tokens;
        const int64_t pos = r.pos;
        if (dflash2.has_rings(sess)) {
            ver.set_taps_hook([this, sess, n, pos] {
                solo_early_ = dflash2.commit_after(ver.df_taps_event(), sess, n, pos, ver.stream(), solo_early_err_);
                if (!solo_early_ && solo_early_err_.empty()) solo_early_err_ = "dflash2: the early commit failed";
            });
        }
    }
    if (r.fast_path && r.n_tokens <= basalt::kernels::kPipeMaxT) {
        basalt::kernels::GpuAcceptArgs aa{};
        const int row0 = 0;
        fill_accept_args(aa, &r, &row0, 1);
        ver.set_fast_accept(aa);
    }
    const int df_sess = solo_b_ >= 0 ? solo_b_ : 0;
    const bool auto_draft = r.auto_draft && r.fast_path && !r.logits && overlap_window_capable() &&
                            dflash2.has_rings(df_sess) && r.n_tokens <= basalt::kernels::kPipeMaxT;
    if (auto_draft) {
        const uint32_t* hy = host_yield_d_;
        ver.set_post_accept_hook([this, df_sess, hy](std::string& he) {
            return dflash2.draft_cond_from_accept(df_sess, ver.accept_out(), hy, ver.stream(), he);
        });
    }
    const bool ran = ver.run(r.n_tokens, r.tokens, r.pos, win_pool_fn, win_pool_user, solo_out, e);
    ver.set_post_accept_hook(nullptr);
    ver.set_taps_hook(nullptr);
    ver.clear_fast_accept();
    ver.clear_gpu_penalty();
    solo_auto_draft_pending_ = ran && auto_draft;
    if (!ran || drive.d.failed) {
        solo_gpu_pen_ = false;
        if (drive.d.failed && drive.d.fail) e = drive.d.fail;
        return {Status::Error, e};
    }
    if (!solo_early_err_.empty()) return {Status::Error, solo_early_err_};
    solo_T_ = r.n_tokens;
    solo_pos_ = r.pos;
    solo_own_ = r.drawn_drafts;
    if (r.row_tokens != nullptr) std::copy(solo_out, solo_out + r.n_tokens, r.row_tokens);
    if (r.next_token != nullptr) *r.next_token = solo_out[r.n_tokens - 1];
    if (r.logits != nullptr && !ver.copy_logits(r.n_tokens - 1, r.logits)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

// the rows the request keeps: the draft length rule learns from them, then they commit: the commit graph goes out once the
// drafts' kernels are launched (solo_draft), or before whatever needs it first, so the draft runs ahead of it
Result QfnEngine::solo_kept(int keep) {
    std::string e;
    solo_kept_ = keep;
    if (solo_gpu_pen_) {
        solo_gpu_pen_ = false;
        if (ver.gpu_pen_updated()) {
            const int32_t fkeep = ver.last_fast_commit_keep();
            if (keep >= 0 && fkeep > keep) {
                bool exact_ok = false;
                if (!slot_rollback_pen_ring_delta(solo_gpu_pen_slot_, fkeep - keep, exact_ok, e))
                    return {Status::Error, e};
            }
        } else if (keep > 0 && keep <= basalt::kernels::kPipeMaxT) {
            const basalt::core::OnDevice on_h(pen_ring_device());
            basalt::kernels::GpuPenaltyBatchArgs up{};
            up.n_segs = 1;
            up.max_pen_h = 0;
            fill_pen_seg(up, 0, solo_gpu_pen_slot_, 0, keep, 0);
            basalt::kernels::gpu_penalty_ring_update(up, ver.device_tokens(), nullptr, ver.tail_stream());
        }
    }
    if (solo_T_ > 1 && solo_own_) solo_cum_.observe(solo_conf_, solo_T_ - 1, keep - 1);
    if (solo_rule_on_) solo_rule_.observe(solo_own_ ? solo_T_ - 1 : 0, solo_own_ ? keep - 1 : 0);
    if (solo_rule_on_ && solo_rule_.use_top1 && solo_T_ == 1) {   // a window without drafts: the target's confidence
        float lp[basalt::kernels::kLogprobStride];
        if (ver.row_logprobs(0, 1, solo_out, 1, lp, true)) solo_rule_.top1 = expf(lp[3]);
    }
    // the block drafter's context takes every window's kept rows, drafted after or not (only when slot holds rings)
    if (const int sess = solo_b_ >= 0 ? solo_b_ : 0;
        df_on && !solo_early_ && dflash2.has_rings(sess) && !dflash2.commit(0, sess, 0, keep, solo_pos_, ver.stream(), e))
        return {Status::Error, e};
    if (!ver.commit_defer(keep, e)) return {Status::Error, e};
    return {};
}

// the draft layer takes the window's rows and drafts on from the last row kept
Result QfnEngine::solo_draft(int32_t anchor, int64_t pos, int n) {
    (void) n;
    std::string e;
    solo_n_ = 0;
    if (df_on) return solo_draft_block(anchor, pos);
    if (!mtp_on) return {Status::NotImplemented, "this model has no drafter"};
    const int a = solo_kept_ - 1;
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    solo_out[a] = anchor;
    mtp.set_cum_th(solo_cum_.th());
    mtp.set_host_th(solo_cum_.th());
    if (solo_rule_on_) {
        // a round runs from one draft's start to the next's: its chain and the window it drew, priced by that
        // window's rows (timed from window start to window start, a window's drafts would price the one before it)
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - solo_w0_).count();
        if (solo_dpos_ >= 0 && solo_pos_ == solo_dpos_ && solo_T_ > 0 && ms < 50.0)
            solo_rule_.observe_ms(solo_skipped_ ? 0 : solo_T_, ms);
        solo_w0_ = now;
        solo_dpos_ = pos;
        solo_rule_.fill(solo_rule_now_);
        if (solo_skip_on_ && mtp.can_defer() && basalt::core::DraftRuleAdapt::skip_drafts(solo_rule_now_, S_mtp)) {
            // no drafts: the kept rows wait in the main sequence's store for the next round that drafts (NInfer's
            // bypass), and the commit goes out now
            solo_skipped_ = true;
            if (!mtp.defer_rows(mtp.main_store(), ver.final_R_all(), solo_out, a + 1, solo_pos_, e) || !mtp.idle(e))
                return {Status::Error, e};
            std::string fe;
            const bool flushed = ver.commit_flush(fe);
            if (solo_hook_ != nullptr) (*solo_hook_)();
            if (!flushed) return {Status::Error, fe};
            return {};
        }
        solo_skipped_ = false;
        if (solo_skip_on_ && mtp.can_defer()) {   // the skipped rounds' rows, when they lead up to this window
            const int ms_id = mtp.main_store();
            if (mtp.kept_end(ms_id) != solo_pos_) mtp.drop_rows(ms_id);
            else if (!mtp.flush(ms_id, e)) return {Status::Error, e};
        }
        mtp.set_rule(&solo_rule_now_);
    }
    if (const int32_t* top = ver.top_ids()) mtp.note_candidates(top, (a + 1) * basalt::core::Verifier::kTopIds);
    std::string ce;
    bool flushed = true;
    mtp.set_launch_hook([this, &ce, &flushed, hook = solo_hook_] {
        flushed = ver.commit_flush(ce);
        if (hook != nullptr) (*hook)();
    });
    const bool drafted = mtp.draft_from(ver.final_R_all(), solo_T_, solo_out, solo_pos_, a, solo_draft_, e, solo_conf_, &solo_chain_);
    mtp.set_launch_hook(nullptr);
    mtp.set_rule(nullptr);   // (a batch window's chains keep the threshold)
    if (!drafted) return {Status::Error, e};
    if (!flushed || !ver.commit_flush(ce)) return {Status::Error, ce};
    solo_n_ = solo_chain_;
    return {};
}

// the block drafter: the window's kept rows join its context, then one block from the anchor
Result QfnEngine::solo_draft_block(int32_t anchor, int64_t pos) {
    std::string e, ce;
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    const int sess = solo_b_ >= 0 ? solo_b_ : 0;
    const cudaStream_t s = ver.stream();
    if (!dflash2.has_rings(sess)) {
        const bool flushed = ver.commit_flush(ce);
        if (solo_hook_ != nullptr) (*solo_hook_)();
        if (!flushed) return {Status::Error, ce};
        solo_n_ = 0;
        return {};
    }
    if (solo_auto_draft_pending_) {
        solo_auto_draft_pending_ = false;
        const bool flushed = ver.commit_flush(ce);
        if (solo_hook_ != nullptr) (*solo_hook_)();
        if (!flushed) {
            dflash2.drain_cond(s);
            return {Status::Error, ce};
        }
        bool ran = false;
        const int got = dflash2.take_cond(s, solo_draft_, solo_conf_, basalt::core::kMtpChainMax, ran);
        if (dflash2.has_draft_vocab()) dflash2.note_anchor(anchor);
        if (ran && dflash2.last_pub_anchor() == anchor && dflash2.last_pub_pos() == pos) {
            solo_n_ = got;
            return {};
        }
        if (!dflash2.draft(sess, anchor, pos, s, e)) return {Status::Error, e};
        solo_n_ = dflash2.take(s, solo_draft_, solo_conf_, basalt::core::kMtpChainMax);
        return {};
    }
    if (!dflash2.draft(sess, anchor, pos, s, e))
        return {Status::Error, e};
    const bool flushed = ver.commit_flush(ce);
    if (solo_hook_ != nullptr) (*solo_hook_)();
    if (!flushed) return {Status::Error, ce};
    solo_n_ = dflash2.take(s, solo_draft_, solo_conf_, basalt::core::kMtpChainMax);
    return {};
}

Result QfnEngine::rollback_speculative_window(int b, int64_t target_pos, int64_t target_ids_len) {
    nvme_clean_invalidate_from(b, target_pos);
    (void) target_ids_len;
    drain_auto_draft();
    std::string e;
    if (!ver.wait_commit(e)) return {Status::Error, e};
    return {};
}

Result QfnEngine::solo_draft_end(int32_t* ids, float* conf, int max_n, int& n) {
    n = std::min(solo_n_, max_n);
    std::copy(solo_draft_, solo_draft_ + n, ids);
    std::copy(solo_conf_, solo_conf_ + n, conf);
    return {};
}

Result QfnEngine::slot_bias(int b, const float* bias) {
    if ((size_t) b >= slot_bias_.size()) slot_bias_.resize((size_t) b + 1);
    std::vector<float>& v = slot_bias_[(size_t) b];
    v.clear();
    if (bias != nullptr) {
        v.resize((size_t) n_vocab);
        if (cudaMemcpy(v.data(), bias, v.size() * sizeof(float), cudaMemcpyDefault) != cudaSuccess) {
            v.clear();
            return {Status::Error, "the logit bias could not be read"};
        }
        bias_any_ = true;
    }
    bias_bound_ = -2;   // the next window sets its slot's
    return {};
}

Result QfnEngine::solo_bias(const float* bias) {
    std::string e;
    std::vector<float> b;
    if (bias != nullptr) {
        b.resize((size_t) n_vocab);
        if (cudaMemcpy(b.data(), bias, b.size() * sizeof(float), cudaMemcpyDefault) != cudaSuccess)
            return {Status::Error, "the logit bias could not be read"};
    }
    if (!ver.set_logit_bias(b, e)) return {Status::Error, e};
    return {};
}

}  // namespace basalt::models::qwen4exp::serve
