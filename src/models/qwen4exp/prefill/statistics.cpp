#include "basalt/core/device_copy.hpp"
#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <vector>

namespace basalt::prefill {
using namespace detail;

void Prefill::route_hist_reset(int64_t suffix_start) {
    Impl& m = *impl_;
    if (m.g == nullptr) return;
    {
        const core::OnDevice od(m.device);
        if (m.hist == nullptr) {
            m.hist_n = m.g->n_layers * m.g->n_expert;
            if (cudaMalloc((void**) &m.hist, (size_t) m.hist_n * 2 * sizeof(uint32_t)) != cudaSuccess) { m.hist = nullptr; m.hist_on = false; }
            else m.owned.push_back(m.hist);
        }
        if (m.hist != nullptr) {
            cudaStreamSynchronize(m.cs);
            cudaMemset(m.hist, 0, (size_t) m.hist_n * 2 * sizeof(uint32_t));
        }
        m.hist_tokens = 0;
        m.suffix_start = suffix_start;
        m.hist_on = m.hist != nullptr;
    }
    if (next_ != nullptr) next_->route_hist_reset(suffix_start);
}

bool Prefill::route_hist_take(std::vector<uint32_t>& out, std::vector<uint32_t>& suffix, int64_t& tokens) {
    Impl& m = *impl_;
    if (!m.hist_on) return false;
    m.hist_on = false;
    {
        const core::OnDevice od(m.device);
        cudaStreamSynchronize(m.cs);
        std::vector<uint32_t> h((size_t) m.hist_n * 2);
        if (basalt::core::device_copy(h.data(), m.hist, (size_t) m.hist_n * 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        const size_t n = (size_t) m.hist_n;
        if (out.size() != n) out.assign(n, 0);
        if (suffix.size() != n) suffix.assign(n, 0);
        for (size_t i = 0; i < n; ++i) {
            out[i] += h[i];
            suffix[i] += h[n + i];
        }
        tokens = std::max(tokens, m.hist_tokens);
    }
    if (next_ != nullptr) return next_->route_hist_take(out, suffix, tokens);
    return true;
}

void Prefill::set_ple_warm(const int64_t* tokens, int64_t run_pos0, int64_t from, int64_t to) {
    Impl& m = *impl_;
    m.warm.stop.store(true, std::memory_order_release);
    if (m.warm.fut.valid()) m.warm.fut.wait();
    m.warm.stop.store(false, std::memory_order_relaxed);
    m.warm.pending = false;
    if (m.ss == nullptr || !m.ss->ple.ready() || m.ss->ple.table == nullptr || from < 2) return;
    const int64_t cap = (int64_t) (m.ss->ple.table->cache_rows() / (2 * basalt::kernels::PLE_N_HEADS));
    to = std::min(to, from + cap);
    if (to <= from) return;
    m.warm.tok.assign(tokens + from - 2, tokens + to);
    m.warm.run_pos0 = run_pos0;
    m.warm.to = to;
    m.warm.pending = true;
}

}  // namespace basalt::prefill
