// src/models/qwen4exp/kernels/fused_gr.cu - see include/basalt/models/qwen4exp/kernels/fused_gr.hpp.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "smem_opt_in.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "basalt/log.hpp"

#include "basalt/models/qwen4exp/shape.hpp"

namespace basalt::kernels {
using models::qwen4exp::kFlash;
using models::qwen4exp::kMoe;
using models::qwen4exp::kMoeShape;
using models::qwen4exp::kA3b;
using models::qwen4exp::kA3bShape;
using models::qwen4exp::kShapeCount;
using models::qwen4exp::shape_index;
static_assert(kShapeCount == 3, "each shape has its own copy of this file's code below and a case in each entry point");

// the code once for each shape: Flash-Next's copy is the code it always had, the others have their own widths
#define Q4_NS q4_flash
#define Q4_SHAPE kFlash
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_moe
#define Q4_SHAPE kMoe
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_a3b
#define Q4_SHAPE kA3b
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

namespace {
__global__ void gr_tap_mean_kernel(const float* __restrict__ r_post, float* __restrict__ tap_mean, int n_embd) {
    const int j = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= n_embd) return;
    float sr = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) sr += r_post[(size_t) c * n_embd + j];
    tap_mean[j] = sr * 0.25f;
}
}  // namespace

// the entry points, to the active shape's copy (windows above kFusedGrMaxT tile in chunks of kFusedGrMaxT)
void fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf, int stamp_i0) {
    if (n_tok < 1 || n_tok > kVerifyMaxT || a == nullptr || xn_scratch == nullptr) {
        basalt::log::error("basalt", "fused_gr_read_multi: invalid arguments");
        std::exit(1);
    }
    for (int t0 = 0; t0 < n_tok; t0 += kFusedGrMaxT) {
        const int ct = n_tok - t0 < kFusedGrMaxT ? n_tok - t0 : kFusedGrMaxT;
        unsigned long long* const sb = (t0 + ct >= n_tok) ? stamp_buf : nullptr;
        switch (shape_index()) {
            case kMoeShape: q4_moe::fused_gr_read_multi(a + t0, ct, xn_scratch, stream, sb, stamp_i0); break;
            case kA3bShape: q4_a3b::fused_gr_read_multi(a + t0, ct, xn_scratch, stream, sb, stamp_i0); break;
            default: q4_flash::fused_gr_read_multi(a + t0, ct, xn_scratch, stream, sb, stamp_i0);
        }
    }
    const int n_embd = models::qwen4exp::active_shape().embd;
    for (int t = 0; t < n_tok; ++t) {
        if (a[t].tap_mean != nullptr) {
            const float* rp = a[t].apply ? a[t].R_out : a[t].R;
            gr_tap_mean_kernel<<<(unsigned) ((n_embd + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
                rp, a[t].tap_mean, n_embd);
        }
    }
}
bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    switch (shape_index()) {
        case kMoeShape: return q4_moe::fused_gr_supported(n_embd, hc, hc_lr);
        case kA3bShape: return q4_a3b::fused_gr_supported(n_embd, hc, hc_lr);
        default: return q4_flash::fused_gr_supported(n_embd, hc, hc_lr);
    }
}
void fused_gr_read(const FusedGrArgs& a, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::fused_gr_read(a, stream); break;
        case kA3bShape: q4_a3b::fused_gr_read(a, stream); break;
        default: q4_flash::fused_gr_read(a, stream);
    }
    if (a.tap_mean != nullptr) {
        const int n_embd = models::qwen4exp::active_shape().embd;
        const float* rp = a.apply ? a.R_out : a.R;
        gr_tap_mean_kernel<<<(unsigned) ((n_embd + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
            rp, a.tap_mean, n_embd);
    }
}
int fused_gr_variant() {
    switch (shape_index()) {
        case kMoeShape: return q4_moe::fused_gr_variant();
        case kA3bShape: return q4_a3b::fused_gr_variant();
        default: return q4_flash::fused_gr_variant();
    }
}
void fused_gr_check() {
    switch (shape_index()) {
        case kMoeShape: q4_moe::fused_gr_check(); break;
        case kA3bShape: q4_a3b::fused_gr_check(); break;
        default: q4_flash::fused_gr_check();
    }
}

}  // namespace basalt::kernels
