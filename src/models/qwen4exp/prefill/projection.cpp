#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include <string>

namespace basalt::prefill {
using namespace detail;

namespace detail {
// The hc up product and the mix: one kernel from kUpMixMinT tokens up (the gate rows never reach memory), else the
// product into `gated` and gr_mix_r.  The same bits either way.
template <class RT>
void up_mix(Gemm& gm, const uint16_t* w_up, const uint16_t* lo16, float* gated, const RT* R, const float* rs,
            const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    if (T >= kUpMixMinT) {
        if (T <= 256) {
            basalt::kernels::Hc8View v;
            if (basalt::kernels::hc8_view(w_up, v) && v.owned && v.rows == D && v.cols == LR &&
                gr_up_mix_hc8(lo16, v.q, v.s, v.srow, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h))
                return;
        }
        const uint16_t* w = gm.bf16_rows(w_up, D, LR);
        if (w != nullptr && gr_up_mix(lo16, w, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h)) return;
    }
    gm.bf16_w(lo16, w_up, gated, T, D, LR);
    gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h);
}
template void up_mix<float>(Gemm&, const uint16_t*, const uint16_t*, float*, const float*, const float*, const float*,
                            float*, uint16_t*, uint16_t*, int64_t, void*);
template void up_mix<uint16_t>(Gemm&, const uint16_t*, const uint16_t*, float*, const uint16_t*, const float*,
                               const float*, float*, uint16_t*, uint16_t*, int64_t, void*);

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
bool dense_proj(Gemm& gm, bool native, const core::LayerView& v, const uint16_t* X, int64_t T,
                std::initializer_list<DenseOut> outs, std::string& err, prefill::i8::Epilogue epi, bool act_bf16) {
    Gemm::I8Out o[5];
    int n = 0;
    int64_t K = 0;
    for (const DenseOut& p : outs) {
        if (native ? p.w->native_data == nullptr : p.w->i8 == nullptr) {
            err = "prefill: " + v.name(p.suffix) +
                  (native ? " has no GGUF blocks (the pack has no dense_i8 section)" : " has no int8 copy (the pack's dense_i8 section)");
            return false;
        }
        if (n == 5 || (K != 0 && p.w->ne0 != K)) {
            err = "prefill: " + v.name(p.suffix) + " does not fit one product with the others";
            return false;
        }
        K = p.w->ne0;
        o[n++] = {p.w->i8, p.w->i8_scales, p.w->ne1, p.Y, p.ldy};
    }
    if (!native) {
        gm.i8_multi(X, act_bf16 ? 2 : 1, T, K, o, n, epi);
        return true;
    }
    // native GGUF blocks (Q6_K, Q8_0): each weight dequantized to FP16 once, against the FP16 rows (or BF16 when act_bf16)
    if (X == nullptr) {
        err = "prefill: " + v.name(outs.begin()->suffix) + ": a native product needs its FP16 rows";
        return false;
    }
    for (const DenseOut& p : outs) {
        if (epi == prefill::i8::Epilogue::StoreBF16)
            gm.native_bf16(X, p.w->native_type, p.w->native_data, static_cast<uint16_t*>(p.Y), T, p.w->ne1, p.w->ne0,
                           p.ldy, act_bf16);
        else {
            if (act_bf16) {
                err = "prefill: " + v.name(p.suffix) + ": act_bf16 is only supported with StoreBF16";
                return false;
            }
            gm.native(X, p.w->native_type, p.w->native_data, static_cast<float*>(p.Y), T, p.w->ne1, p.w->ne0, p.ldy);
        }
    }
    return true;
}
bool native_proj2(Gemm& gm, const core::WeightRef* w1, const core::WeightRef* w2, const uint16_t* X, float* Y,
                  int64_t T, int64_t ldy) {
    if (!w1 || !w2 || !w1->native_data || !w2->native_data || w1->ne0 != w2->ne0) return false;
    return gm.native2(X, w1->native_type, w1->native_data, w1->ne1, w2->native_type, w2->native_data, w2->ne1, Y, T,
                      w1->ne0, ldy);
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy) {
    if (w->i8 != nullptr) {
        gm.i8(X, 2, w->i8, w->i8_scales, Y, T, w->ne1, w->ne0, ldy);
        return true;
    }
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    gm.bf16_w(X, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy);
    return true;
}
bool bf16_proj2(Gemm& gm, const core::WeightRef* w1, const core::WeightRef* w2, const uint16_t* X, float* Y,
                int64_t T, int64_t ldy) {
    if (!w1 || !w2 || w1->kind != core::WeightKind::Bf16InF32 || w2->kind != core::WeightKind::Bf16InF32 || !w1->data ||
        !w2->data || w1->ne0 != w2->ne0)
        return false;
    const int64_t n1 = w1->ne1 > 0 ? w1->ne1 : 1, n2 = w2->ne1 > 0 ? w2->ne1 : 1;
    if (((n1 + n2) & 7) != 0 || (ldy > 0 && (ldy & 7) != 0)) return false;
    return gm.bf16_w2(X, (const uint16_t*) w1->data, n1, (const uint16_t*) w2->data, n2, Y, T, w1->ne0, ldy);
}

}

}  // namespace basalt::prefill
