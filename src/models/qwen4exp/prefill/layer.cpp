#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/kernels/dflash2_kernels.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::layer(int64_t l) {
    core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
    if (owner.on_layer && LB == 0 && owner.next_ == nullptr) owner.on_layer(l, g.n_layers, T, p0);
    core::progress_at("reading the prompt (batched): layer", l, p0);   // a stall names layer and chunk
    const core::LayerView v(*m.wt, l);
    if (l == 1 && ple_on) prof.mark(m.cs, kProfPleGpu);
    if (l == std::max<int64_t>(LB, 1) && !ple_land()) return false;   // the PLE rows, read from layer 1 on
    if (l == 1 && LB == 0 && ple_on) copy_ahead(1);
    // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
    if (!ple_layer(l)) return false;
    for (int half = 0; half < 2; ++half) {
        m.gemm.reset_act_cache();
        prof.mark(m.cs, kProfHcRead);
        // ---- the hyper-connection read of this half
        const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
        const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                          su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
        const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                              *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
        if (!wn || !wd || !wu || !wi) return false;
        if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs);
        normed = false;
        if (wu->kind != core::WeightKind::Bf16InF32 || !wu->data || wu->ne1 != D || wu->ne0 != LR) {
            err = "prefill: " + su + " is not a resident BF16 tensor of the hc shape";
            return false;
        }
        // Fuse [w_down; w_inject] into one GEMM into idle `m.gated` ([T, ld_hc]), reading xn16 from DRAM only once.
        const int64_t ld_hc = (LR + HC + 15) & ~int64_t{15};
        if (D >= ld_hc && bf16_proj2(m.gemm, wd, wi, m.xn16, m.gated, T, ld_hc)) {
            gr_silu_split(m.gated, m.lo16, m.inj, T, m.cs, ld_hc);
            up_mix(m.gemm, (const uint16_t*) wu->data, m.lo16, m.gated, m.R, m.grs, (const float*) wn->data,
                   half == 0 ? nullptr : m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
        } else {
            if (!bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err)) return false;
            gr_silu(m.lo, m.lo16, T, m.cs);
            up_mix(m.gemm, (const uint16_t*) wu->data, m.lo16, m.gated, m.R, m.grs, (const float*) wn->data,
                   half == 0 ? nullptr : m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
            if (!bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err)) return false;
        }

        if (half == 0 && !core::is_qsa_layer(g, l)) {
            if (!gdn(v)) return false;
        } else if (half == 0) {
            if (!qsa(v)) return false;
        } else {
            if (!moe(l, v)) return false;
        }
        prof.mark(m.cs, kProfHcWrite);
        // ---- the hyper-connection write of this half; fused with the next half's norm when nothing else
        // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
        // control vector)
        const int64_t nl = half == 0 ? l : l + 1;
        const bool fuse = nl < LE && !(half == 1 && nl == 1 && ple_on) &&
                          !(half == 1 && basalt::kernels::cvec().covers(l));
        const core::WeightRef* wnn = nullptr;
        if (fuse) {
            const core::LayerView vn(*m.wt, nl);
            wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
            if (!wnn) return false;
        }
        if (wnn) {
            gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs);
            normed = true;
        } else {
            gr_write(m.R, m.bo, m.inj, HC, T, m.cs);
        }
        if (half == 1 && basalt::kernels::cvec().covers(l))   // --control-vector-scaled
            basalt::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
        int df2_slot = -1;
        if (half == 1 && owner.df2_tap_bf16_ != nullptr) {
            for (int k = 0; k < 5; ++k) {
                if (owner.df2_targets_[(size_t) k] == l) {
                    df2_slot = k;
                    break;
                }
            }
        }
        if (df2_slot >= 0) {
            const int64_t r0 = std::max<int64_t>(0, owner.df2_keep0_ - p0);
            if (r0 < T) {
                const int64_t off = std::max<int64_t>(0, p0 + r0 - owner.df2_keep0_);
                const int64_t rows = std::min<int64_t>(T - r0, owner.df2_tap_cap_ - off);
                if (rows > 0) {
                    basalt::models::qwen4exp::dflash2_pack_prefill_tap_bf16(
                        m.R + (size_t) r0 * (size_t) D, (int) HC, (int) rows, df2_slot,
                        owner.df2_tap_bf16_ + (size_t) off * (size_t) basalt::models::qwen4exp::kDf2Targets *
                                                  (size_t) g.n_embd,
                        m.cs, (int) g.n_embd);
                }
            }
        }
    }
    return true;
}

}  // namespace basalt::prefill
