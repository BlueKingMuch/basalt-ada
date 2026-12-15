#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/diag.hpp"
#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    if (hand_in_ == nullptr && !rows_in_place_ && df2_tap_bf16_ != nullptr && df2_tap_cap_ > 0) {
        df2_keep0_ = std::max<int64_t>(pos0, pos0 + n - df2_tap_cap_);
        for (Prefill* np = next_; np != nullptr; np = np->next_) np->df2_keep0_ = df2_keep0_;
    }
    Run run(*this, tokens, n, pos0, err);
    return run.execute();
}

bool Prefill::Run::execute() {
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    owner.rows_in_place_ = false;
    if (m.hist_on && !rows_in_place) m.hist_tokens += n;   // a kept chunk's tokens counted in the run that kept it
    // Kick off Chunk 0's PLE gather immediately since all prompt token IDs are already known: overlaps NVMe O_DIRECT
    // reads with mmq::iota, cuBLAS PLE product warmup, QSA step-table preparation, token embedding gather, and blk.0.
    if (ple_on && n > 0 && !ple_next.valid()) {
        ple_next = std::async(std::launch::async, [this, b = ple_buf] {
            return ple_gather(0, b, ple_next_err);
        });
    }
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * K, m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    // cuBLAS's PLE products load a kernel on their first launch at a new row count: the sub-batch sizes this prompt reaches
    // that the start did not warm (a chunk's short last sub-batch) are warmed on a thread beside the first chunk
    if (ple_batch) {
        const int64_t hd = basalt::kernels::ple_hc_dim();
        const int64_t sb_max = (int64_t) (m.region_bytes / ((uint64_t) (3 * hd + N + 4) * 4 + (uint64_t) N * 2 + 4096));
        for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
            const int64_t cl = chunk_len(c0), sb = std::min(cl, sb_max);
            for (const int64_t rows : {sb, cl % sb})
                if (rows > 0 && rows != 4096 && rows != 16384 && rows != 32768) basalt::prefill::Gemm::warm_ple_products(rows);
        }
    }
    for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        Chunk chunk(*this, c0);
        if (owner.on_sample) {
            const size_t index = timings.size();
            if (index == m.copy_times.size()) m.copy_times.emplace_back();
            chunk.timing = &timings.emplace_back(chunk.p0, chunk.T, m.cs, m.copy_times[index]);
        }
        if (!chunk.execute()) return false;
        const int flow = chunk.finish();
        if (flow < 0) return false;
        if (chunk.timing) chunk.timing->finish = Clock::now();
        if (flow > 0) break;
        const int64_t done = c0 + chunk.T;
        if (done < n && owner.interrupt_after && owner.interrupt_after(done)) {
            if (m.hist_on && !rows_in_place) m.hist_tokens -= n - done;
            break;
        }
    }
    return finish();
}

bool Prefill::Run::finish() {
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    m.kv_stage_used_live[0] = m.kv_stage_used_live[1] = false;
    static const bool tp_check = basalt::core::exp_flag("qsa_two_pass_check", 0) != 0 &&
                                 basalt::core::exp_flag("qsa_select_3x", 0) == 0;
    if (tp_check) log_two_pass_counts(m.cs);
    owner.stats_.ms_total += ms_since(t_start);
    for (auto& t : timings) {
        t.collect();
        owner.on_sample(t.pos, t.begin, t.finish, t.sample);
    }
    return true;
}

bool Prefill::Run::Chunk::execute() {
    core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);
    ++owner.stats_.chunks;
    prof.mark(m.cs, kProfInputs);
    if (!inputs()) return false;
    if (!start_stream()) return false;
    m.ahead_layer[0] = m.ahead_layer[1] = m.guess_layer = -1;
    for (int64_t l = LB; l < LE; ++l) {
        if (!m.kv_lookahead_step(l, threaded_issue, err, timing)) return false;
        if (!layer(l)) return false;
    }
    if (timing) timing->last.record(m.cs);
    prof.mark(m.cs, kProfCount);
    return true;
}

}  // namespace basalt::prefill
