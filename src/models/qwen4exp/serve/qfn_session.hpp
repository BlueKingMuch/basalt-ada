// src/models/qwen4exp/serve/qfn_session.hpp - a Flash-Next slot as a session of the shared engine: its windows on the engine's
// verifier over the slot's own state, its cells and running state, its prompt reads and its drafts.
#pragma once

#include "qfn_read.hpp"

namespace basalt::models::qwen4exp::serve {

class QfnSession final : public basalt::model::BatchSession {
public:
    QfnSession(QfnEngine& e, int b) : e_(e), b_(b) {}
    int slot() const { return b_; }

    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override;
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override;
    void end_prompt() override;
    void admissions_follow(bool more) override { e_.keep_own_ = more; }
    basalt::model::PrefillSchedule prefill_schedule(int64_t pos, int64_t rows, bool delta,
                                                     const std::vector<int64_t>& remaining) const override;
    bool prefill_window_absolute() const override { return !e_.online_prefill(); }
    int prefill_alone_rows() const override { return 0; }
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }
    basalt::model::Result prepare() override;
    int batch_rows() const override;
    int round_rows(int slots) const override;
    int window_rows_class(int rows) const override;
    bool timed_windows() const override { return false; }
    bool measured_rounds() const override;
    uint64_t compile_events() const override { return e_.ver.batch_captures(); }
    bool full_draft_windows() const override { return true; }
    bool verify_cost_prior(basalt::model::VerifyCostPrior& p) override { return e_.verify_cost_prior(b_, p); }
    basalt::model::Result round_begin(int running) override;
    basalt::model::Result prepare_decode_round(std::vector<int>& slots, const std::vector<int64_t>& remaining) override;
    basalt::model::Result decode_kept(basalt::model::ModelSession* const* sessions, const int* kept, int n) override;
    int max_window() const override;
    int own_window(const float* chance, int n) const override;
    bool copy_drafts() const override { return max_window() > 1; }   // a window of one row has nothing to copy
    basalt::model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    void set_draft_launch_hook(const std::function<void()>* hook) override { e_.solo_hook_ = hook; }
    basalt::model::Result draft_batch(basalt::model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                                      const int* n, int count) override;
    basalt::model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    basalt::model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    basalt::model::Result copy_logits(int row, float* out) override;
    basalt::model::Result resample_row(int row, const float* bias, int32_t& token) override;
    basalt::model::Result set_logit_bias(const float* bias) override;
    bool window_parts(basalt::core::WindowParts& p) const override { return e_.window_parts(p); }
    bool slot_logit_bias() const override { return e_.turns; }

    // the cells and the running state
    basalt::model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    int64_t kv_bytes() const override;
    uint64_t kv_room_wanted(int64_t positions) override;
    uint64_t prompt_room_wanted(int64_t pos, int64_t tokens, bool window_eligible = true, uint64_t* loan_cost_bytes = nullptr) override;
    void kv_room_take() override;
    int64_t kv_ceiling() override;
    void bind_conversations(basalt::core::ConversationCache* cache) override { e_.conversations_ = cache; }
    void prepare_resume(const uint8_t* data, size_t bytes, int64_t remaining,
                        const std::vector<int>& active, bool cells) override;
    size_t running_bytes() const override;
    basalt::model::Result running_state(int64_t pos, bool save, basalt::core::RunningState& s) override;
    basalt::model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override;
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override;
    bool direct_arena_kv_capable() const override;
    basalt::model::Result park_direct_arena(basalt::core::ConversationStore& store,
                                            const basalt::core::ConversationCheckpoint& live,
                                            const std::vector<basalt::core::ConversationCheckpoint>& checkpoints,
                                            bool cvec, bool& parked) override;
    basalt::model::Result restore_direct_arena(basalt::core::ConversationStore& store,
                                               const basalt::core::ConversationStore::Match& match,
                                               basalt::core::ConversationCheckpoint& live_out,
                                               std::vector<basalt::core::ConversationCheckpoint>& checkpoints_out,
                                               bool& cvec_out) override;
    int64_t disk_row_cells() const override { return basalt::kernels::qsa_real_shapes().idx_block; }
    basalt::model::Result set_history(const int32_t* tokens, int64_t n) override;
    bool gpu_penalty_ring_capable() const override { return e_.pen_ring_capable(); }
    basalt::model::Result sync_penalty_ring(const int32_t* tokens, int64_t n) override;
    basalt::model::Result rollback_penalty_ring(int64_t target_len, bool& exact_ok) override;
    bool overlap_window_capable() const override { return e_.overlap_window_capable(); }
    void set_host_yield_flag(const uint32_t* dev_flag, const uint32_t* host_flag) override {
        e_.set_host_yield_flag(dev_flag, host_flag);
    }
    basalt::model::Result rollback_speculative_window(int64_t target_pos, int64_t target_ids_len) override;

    // pictures
    bool reads_patches() const override;
    basalt::model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                       basalt::model::ImageGrid& grid) override;
    basalt::model::Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override;
    void images_done() override;
    basalt::model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, basalt::model::ImageGrid grid) override;
    bool prefill_mixed_embeddings() const override;

    // the engine's facts
    basalt::model::Result probe_env(basalt::program::ProbeEnv& env) override;
    basalt::model::Result probe_command(const std::string& line) override { return e_.probe_command(line); }
    basalt::model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    std::vector<PeerState> peer_state() const override;
    basalt::model::Result change_peer(int dev, bool attach, int64_t reserve) override;
    bool refill_peers() override;
    basalt::model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override;
    ExpertCounts expert_counts() const override;
    KvStreamCounts kv_stream_counts() const override {
        KvStreamCounts out;
        for (size_t k = 0; k <= e_.stages.size(); ++k) {
            const basalt::core::SessionState& u = e_.stage_state(k, b_);
            if (u.qsa_states == nullptr || u.qsa_alloc <= 0) continue;
            const basalt::core::OnDevice on(k == 0 ? 0 : e_.stages[k - 1]->dev);
            for (int64_t j = 0; j < u.qsa_alloc; ++j) {
                const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
                if (st.kv_mode != 1 || st.map.ctl == nullptr) continue;
                const basalt::kernels::KvStreamCounters c = basalt::kernels::kv_stream_counters(st.map);
                out.active = true;
                out.lookups += c.lookups;
                out.misses += c.misses;
                out.calls += c.calls;
                out.overflow = out.overflow || c.overflow;
            }
        }
        return out;
    }
    std::vector<CardExperts> experts_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;

    /// A new request in the slot: its drafter's length rule and draft share start over.
    void reset();

protected:
    const char* batch_name() const override { return "qwen4exp"; }
    int64_t batch_context() const override;
    basalt::model::BatchShared& batch_shared() override;
    cudaStream_t batch_stream() const override;
    bool batch_reserve(const basalt::model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const basalt::model::BatchView&, basalt::model::GraphLru<basalt::core::CapturedGraph>::Key&, std::string&) override {
        return true;
    }
    bool batch_forward(const basalt::model::BatchView& v, std::string& err) override;
    bool batch_captured() const override { return false; }
    void batch_take(const basalt::model::BatchView& v, int i) override;
    const int32_t* batch_draw(const basalt::model::BatchView& v, int i, std::string& err) override;

private:
    friend class QfnEngine;
    QfnEngine& e_;
    const int b_;
    // its segment of the last window: first row, rows, position, whether the drafts were its drafter's, the rows kept
    int r0_ = 0, rows_ = 0, kept_ = 0;
    int64_t pos0_ = 0;
    bool own_ = false;
    // the drafter's side: the draft-length rule, the share of drafts accepted and the windows since it last drafted (who
    // takes a draft chain when not every slot can), the drafts it made and their probabilities
    basalt::core::DraftCumAdapt cum_{e_.draft_table()};
    double acc_ = 0.6;
    int64_t since_draft_ = 0;
    int32_t dr_[basalt::spec::DraftPolicy::kMaxT] = {};
    float dp_[basalt::spec::DraftPolicy::kMaxT] = {};
    int n_dr_ = 0;
    int take_i_ = -1;   // the block drafter's drafts of this slot are still in the pass's pinned buffer (draft_end reads them)
    bool solo_now() const { return e_.solo() || e_.turns; }
    QfnEngine::MtpRule rule_{};
    std::unique_ptr<QfnRead> prompt_read_;
    bool reading_ = false;   ///< a prompt read of this slot is open (its parts after the first, end_prompt)
    bool gpu_pen_ = false;   ///< the last batch window used GPU penalty ring for this slot
};

}  // namespace basalt::models::qwen4exp::serve
