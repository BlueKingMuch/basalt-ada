// src/models/qwen4exp/decode/mtp/lifecycle.cpp - see include/basalt/models/qwen4exp/decode/mtp.hpp.
#include "common.hpp"

namespace basalt::core {

using namespace mtp_detail;

MtpDrafter::~MtpDrafter() {
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (cs2_) cudaStreamSynchronize(cs2_);
    if (cs3_) cudaStreamSynchronize(cs3_);
    if (ev_done_) cudaEventDestroy(ev_done_);
    for (auto& e : prefill_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : prefill_dev_exec_) if (e) cudaGraphExecDestroy(e);
    if (pf_dev_) cudaFree(pf_dev_);
    for (size_t id = 0; id < stores_.size(); ++id) {
        if (id < store_arenas_.size() && store_arenas_[id]) continue;
        for (void* a : stores_[id]) if (a) cudaFree(a);
    }
    store_arenas_.clear();
    if (rstage_) cudaFree(rstage_);
    if (rkeep_) cudaFree(rkeep_);
    if (own_R_) cudaFree(own_R_);
    if (relay_) cudaFree(relay_);
    for (float* r : pend_R_) if (r) cudaFree(r);
    for (auto& row : round_exec_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    for (auto& row : step_exec_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    for (auto& row : cond_exec_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    for (auto& e : batch_catchup_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& row : batch_step0_exec_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    for (auto& row : batch_step_exec_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    if (cs_) cudaStreamDestroy(cs_);
    if (cs2_) cudaStreamDestroy(cs2_);
    if (cs3_) cudaStreamDestroy(cs3_);
    if (ev_pf_) cudaEventDestroy(ev_pf_);
    if (ev_pfj_) cudaEventDestroy(ev_pfj_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    if (dense_) cudaFree(dense_);
    if (experts_) cudaFree(experts_);
    qsa_state_release(st_);
    if (state_arena_) cudaFree(state_arena_);
    if (arena_) cudaFree(arena_);
    if (head_logits_) cudaFree(head_logits_);
    if (dhead_) cudaFree(dhead_);
    if (q4_) cudaFree(q4_);
    if (screen_) cudaFree(screen_);
    if (screen_scr_) cudaFree(screen_scr_);
    if (dvocab_) cudaFree(dvocab_);
    if (dxids_) cudaFree(dxids_);
    if (top_scratch_) cudaFree(top_scratch_);
    if (proxy_) cudaFree(proxy_);
    if (proxy_scratch_) cudaFree(proxy_scratch_);
    if (gstamp_) cudaFree(gstamp_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_row_, h_out_, h_prob_, h_qseg_, diag_};
    for (void* h : hosts) if (h) cudaFreeHost(h);
}

bool MtpDrafter::plan_dflash2_bytes(const FileRange& range, int n_stores, uint64_t& out, std::string& err) {
    return basalt::models::qwen4exp::QwenDflash2::plan_bytes(range, n_stores, out, err);
}

bool MtpDrafter::load_dflash2(const FileRange& range, const ModelGeometry& g, int max_t, LoadPlan& reads,
                              std::string& err, int64_t window) {
    g_ = &g;
    max_t_ = max_t;
    window_ = window;
    df2_ = std::make_unique<basalt::models::qwen4exp::QwenDflash2>();
    df2_->set_stores(n_stores_);
    df2_->set_prompt_len(prompt_len_);
    if (!df2_->load(range, g, max_t, reads, err, window)) {
        df2_.reset();
        return false;
    }
    device_ = df2_->device();
    vram_ = df2_->vram_bytes();
    return true;
}

void MtpDrafter::set_ver_tap(const float* tap, int64_t stride_rows) {
    if (df2_) df2_->set_ver_tap(tap, stride_rows);
}

void MtpDrafter::set_prompt_len(int64_t n) {
    prompt_len_ = n;
    if (df2_) df2_->set_prompt_len(n);
}

void MtpDrafter::set_cum_th(float th) {
    cum_th_ = th;
    if (df2_) df2_->set_cum_th(th);
}

void MtpDrafter::set_ple_session(SessionState* s) {
    ple_ss_ = s;
    if (df2_) df2_->set_ple_session(s);
}

void MtpDrafter::set_max_drafts(int k) {
    max_drafts_ = k;
    if (df2_) df2_->set_max_drafts(k);
}

void MtpDrafter::set_launch_hook(std::function<void()> fn) {
    if (df2_) df2_->set_launch_hook(std::move(fn));
    else launch_hook_ = std::move(fn);
}

bool MtpDrafter::snapshot_main(std::string& err) {
    if (df2_) return true;
    return n_stores_ == 0 || (use_main(err) && (st_.kv_mode != 2 || ring_to_host(err)));
}

void MtpDrafter::wrote(int64_t lo, int64_t hi) {
    if (df2_) df2_->wrote(lo, hi);
    else note_cells(lo, hi);
}

int64_t MtpDrafter::first_needed() const {
    if (df2_) return df2_->first_needed();
    return (window_ > 0 && prompt_len_ > 0) ? prompt_len_ - window_ - 64 : 0;
}

bool MtpDrafter::idle(std::string& err) {
    if (df2_) return df2_->idle(err);
    const OnDevice on_device(device_);
    cs_busy_ = false;
    if (cs_ && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "mtp: its stream failed"; return false; }
    return true;
}

}
