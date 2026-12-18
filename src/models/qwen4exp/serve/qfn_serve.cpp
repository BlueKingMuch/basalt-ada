// src/models/qwen4exp/serve/qfn_serve.cpp - Flash-Next's engine handed to the shared server: the slots' sessions, the model they
// belong to, and the checks that run in place of serving.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/model/batch_check.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "../../../program/serve/session_engine.hpp"
#include "qfn_session.hpp"

namespace basalt::models::qwen4exp::serve {

namespace {

// The engine's face as a loaded model: what the shared server asks of a model besides its sessions.  The start itself ran
// before (the engine's own placement of every byte), so plan and attach have nothing left to do.
class QfnModel final : public basalt::model::LoadedModel {
public:
    QfnModel(int64_t n_vocab, int64_t n_embd, int64_t n_layers) {
        desc_.arch = "qwen4exp";
        desc_.n_vocab = n_vocab;
        desc_.n_embd = n_embd;
        desc_.n_layers = n_layers;
    }
    const basalt::model::ModelDesc& desc() const override { return desc_; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override {
        return {basalt::model::Status::Error, "qwen4exp starts through its own load"};
    }
    basalt::model::Result attach(const basalt::model::LoadRequest&, std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override {
        return {basalt::model::Status::Error, "qwen4exp starts through its own load"};
    }

private:
    basalt::model::ModelDesc desc_;
};

}  // namespace

int QfnEngine::init_slots() {
    rviews = std::vector<basalt::core::SessionState>((size_t) std::max(o.batch, 1));
    sviews.assign(stages.size(), std::vector<basalt::core::SessionState>((size_t) std::max(o.batch, 1)));
    vis_slot.assign((size_t) std::max(o.batch, 1), SlotVision{});
    commit_open = false;
    // the real MTP drafts in the batch windows (a draft K/V per slot)
    batch_spec = ((mtp_on && mtp.main_store() > 0) || df_on) && o.batch > 0;
    S_all = S;
    bt_draft = 0;
    bt_slotwin = 0;
    bt_dr_off = 0;
    bt_dr_acc = 0;
    // concur9_logit_hash: a hash of the head logits of every accepted row, on stderr
    logit_hash = basalt::core::exp_flag("concur9_logit_hash", 0) != 0;
    solo_rule_on_ = basalt::core::exp_flag("mtp_rule", 0) != 0;
    solo_skip_on_ = solo_rule_on_ && basalt::core::exp_flag("mtp_skip", 0) != 0;
    solo_rule_.adapt.use_top1 = solo_rule_on_ && basalt::core::exp_flag("mtp_top1", 0) != 0;
    // adaptive tier rounds in the batch windows (routing counts from every row of every slot)
    batch_adapt = adapt_fast && !drive.d.usage.empty();
    if (batch_adapt) routes_.resize((size_t) std::max(o.batch, 1));
    ba_win = ba_swaps = ba_rounds = ba_swaps_l = ba_rounds_l = ba_h_l = ba_m_l = ba_noplace = 0;
    ba_ms = 0;
    ba_job = false;
    bt_run = bt_commit = bt_wait0 = bt_pool0 = 0;
    bt_miss0 = bt_hits0 = bt_pcie0 = 0;
    bt_windows = bt_rows = bt_tokens = 0;
    bt_start = Clock::now();
    drive.d.plan = ver.plan_sink();
    drive.d.pcie_num = std::max(0, std::min(256, (int) (o.pcie_frac * 256.0 + 0.5)));
    drive.d.fixed_costs = o.reproducible;
    // (the idle link; the windows measure what the copies reach beside the pool)
    drive.d.bus_gbps = main_link_gbps;   // the probe seeds it; the batch windows' own copies then set it (QfnEngine::measure_link)
    ver.set_staged_link(main_link_gbps > 0.0 ? main_link_gbps : basalt::kernels::kStagedLinkGBps);
    if (o.kv_resident_auto && !o.reproducible && !o.diag_fixed_experts) {
        if (drive.d.usage.empty()) drive.d.usage.resize((size_t) (g.n_layers * g.n_expert));
        // Start with a CPU-only sample. The probed link seeds the transfer cost until a window measures it.
        if (!ver.set_staged_fraction(0.0)) return 1;
        o.pcie_frac = 0.0;
        drive.d.pcie_num = 0;
        drive.d.live_pcie_fraction = 0.0;
    }
    return 0;
}

// All single-sequence widths use the same graph keys as the first request. With every expert
// resident, use spare memory to warm the larger row classes too. Stop before displacing routed experts.
void QfnEngine::warm_batch_graphs() {
    if (ver.n_slots() == 0) return;
    for (size_t stage = 0; stage <= stages.size(); ++stage) {
        const basalt::core::OnDevice on(stage == 0 ? 0 : stages[stage - 1]->dev);
        auto& v = stage == 0 ? ver : stages[stage - 1]->ver;
        if (!v.n_slots()) continue;
        const auto t0 = Clock::now();
        const int single = v.solo_max_t();
        const int limit = v.zero_doorbell() ? v.max_t() : single;
        int n = 0, last = 0;
        size_t used = 0, step = v.kBatchGraphBytes, total = 0;
        std::string why;
        for (int R = 1; R <= limit; ++R) {
            if (R > single && R > kBatchGraphDense && R % kBatchGraphStep != 0) continue;
            size_t before = 0, after = 0;
            if (basalt::core::gpu_mem_info(&before, &total) != cudaSuccess) break;
            const size_t reserve = (size_t) o.vram_reserve_mib << 20;
            // The pool already leaves graph headroom. Once a pair has been captured, price the
            // next one at the largest measured allocation. Keep the headroom for future variants.
            if (before <= reserve + step + pool_headroom()) {
                // graph_room counts only positive free space above the reserve. Startup
                // allocations may already have used part of it on a fully occupied card.
                const size_t need = step + (before < reserve ? reserve - before : 0);
                if (R > single || !v.graph_room_free || !v.graph_room_free(need) ||
                    !v.graph_room || !v.graph_room(need, why) ||
                    basalt::core::gpu_mem_info(&before, &total) != cudaSuccess || before < reserve + step) break;
            }
            if (!v.capture_batch_rows(R, why)) break;
            last = R;
            ++n;
            if (basalt::core::gpu_mem_info(&after, &total) != cudaSuccess) break;
            const size_t bytes = before > after ? before - after : 0;
            used += bytes;
            if (bytes) step = n == 1 ? bytes : std::max(step, bytes);
        }
        if (stage == 0) batch_graphs_warm = last == v.max_t() ||
            (last >= kBatchGraphDense && last + kBatchGraphStep > v.max_t());
        basalt::log::info("basalt serve", "stage %zu batch window and commit graphs: %d widths to %d (single %d/%d), "
                          "%.1f MiB in %.2f s%s%s", stage, n, last, std::min(last, single), single,
                          (double) used / 1048576.0, std::chrono::duration<double>(Clock::now() - t0).count(),
                          last < limit ? ", remaining widths on demand " : "", why.c_str());
    }
}

bool QfnEngine::warm_prompt_path(QfnSession& s, std::string& err) {
    if (solo() || turns || !stages.empty() || o.prefill_chunk <= 0 || kv_floor <= 0) return true;
    const auto t0 = Clock::now();
    const std::vector<float> usage = drive.d.usage;   // the warm prompts' routing must not seed the first request's adaptation
    // a pass of `n` tokens: only when its cells fit beside the cache as it is (no expert leaves the cache for them)
    const int64_t cells0 = basalt::core::session_kv_cells(slot_state(0));
    int64_t read_n[2] = {0, 0};
    int k = 0;
    const auto pass = [&](int64_t n) {
        while (n > 1024 && slot_room_wanted(0, n) > 0) n -= 256;
        read_n[k++ & 1] = n;
        if (slot_room_wanted(0, n) > 0) return false;
        std::vector<int32_t> ids((size_t) n);
        uint32_t x = 12345u;
        for (int32_t& t : ids) {   // a small band of ordinary ids: the PLE rows stay in a few pages
            x = x * 1664525u + 1013904223u;
            t = (int32_t) (1000 + (x >> 8) % 4000);
        }
        basalt::model::PrefillRequest r;
        r.tokens = ids.data();
        r.n_tokens = (int) (n - 1);
        r.pos = 0;
        r.total_tokens = (int) (n - 1);
        r.rows_after = 0;
        const basalt::model::Result kb = s.kv_back(n);
        bool ok = kb.ok() && s.prefill_chunk(r).ok();
        s.end_prompt();
        // Release can unmap the GDN state as well as the KV pages. Reset while the slot
        // is backed, even if the internal prompt only made it through part of its prefill.
        if (kb.ok() && (!df2_flush(err) || !zero_slot(0, err))) return false;
        s.reset();
        return kv_release(slot_state(0), cells0, err) && ok;
    };
    const int64_t cap = o.max_context - 2;   // (the slot's cells end there)
    const int64_t n1 = std::min<int64_t>(o.prefill_chunk + 1, cap), n2 = std::min<int64_t>(o.prefill_chunk / 2 + 257, cap);
    const bool a = pass(n1);
    const bool b = err.empty() && pass(n2);
    drive.d.usage = usage;
    const auto rc = cudaDeviceSynchronize();
    if (rc != cudaSuccess && err.empty()) err = cudaGetErrorString(rc);
    if (!err.empty()) return false;
    basalt::log::info("basalt serve", "prompt path warmed by two internal prompts of %lld and %lld tokens (%s) in %.1f s",
                      (long long) read_n[0], (long long) read_n[1], a && b ? "both read" : "one or both skipped",
                      std::chrono::duration<double>(Clock::now() - t0).count());
    return true;
}

int QfnEngine::serve() {
    const int n = std::max(o.batch, 1);
    basalt::model::Started started;
    started.model = std::make_unique<QfnModel>(n_vocab, g.n_embd, g.n_layers);
    for (int b = 0; b < n; ++b) started.sessions.push_back(std::make_unique<QfnSession>(*this, b));
    const basalt::model::ModelAdapter* adapter = basalt::model::find_adapter("qwen4exp");
    if (adapter == nullptr) {
        basalt::log::error("basalt serve", "the qwen4exp adapter is not registered");
        return 1;
    }
    if (o.diag_batch_check) return batch_check(started);
    if (turns) warm_solo_graphs();
    auto& first = static_cast<QfnSession&>(*started.sessions[0]);
    std::string why;
    if (!warm_prompt_path(first, why)) {
        basalt::log::error("basalt serve", "restoring slot 0 after warm-up: %s", why.c_str());
        return 1;
    }
    // Calibrate prompt reads before reserving permanent graph memory. Once an
    // expert tail has been unmapped, slot_room_wanted includes its replacement
    // cost even for a prompt that fits in the cells already backed on slot 0.
    // Calibration prompts are not observations of the serving population.
    if (batch_adapt) {
        demand_.reset(g.n_layers, g.n_expert, g.n_expert_used, o.expert_profile.empty()
                      ? std::vector<std::pair<int32_t, int32_t>>{} : profile);
    }
    prefill_work_rows_ = 0;
    for (auto& tier : prefill_timing_)
        for (auto& timing : tier) timing = {};
    for (auto& timing : verify_read_timing_) {
        timing.ms.clear();
        timing.full_decode_ms = 0;
    }
    warm_batch_graphs();
    const int code = basalt::program::serve::run_session(o, model_file, *adapter, started);
    at_exit();
    return code;
}

// --diag-batch-check: the shared batch check over the slots' sessions (model/batch_check.hpp) in place of serving
int QfnEngine::batch_check(basalt::model::Started& started) {
    if (started.sessions.size() < 2) {
        basalt::log::error("basalt batch", "the batch check needs --max-running 2 or more slots");
        return 1;
    }
    std::vector<basalt::model::ModelSession*> ss;
    for (const auto& s : started.sessions) ss.push_back(s.get());
    const std::vector<int32_t> prompt(o.tokens.begin(), o.tokens.end());
    basalt::model::BatchCheck bc;
    basalt::model::Result r = basalt::model::check_batch(ss.data(), (int) ss.size(), prompt, (int) std::max<int64_t>(o.max_new, 4), n_vocab, bc);
    if (std::string ce; r.ok() && !commit_settle(ce)) r = {basalt::model::Status::Error, ce};
    std::printf("%s", bc.report.c_str());
    std::fflush(stdout);
    basalt::log::info("basalt batch", "%s", bc.report.c_str());
    if (!r.ok()) {
        basalt::log::error("basalt batch", "%s", r.message.c_str());
        return 1;
    }
    std::printf("batch check: %d windows compared, %d differ: %s\n", bc.compared, bc.differ, bc.differ ? "FAILED" : "PASSED");
    return bc.differ ? 1 : 0;
}

}  // namespace basalt::models::qwen4exp::serve
