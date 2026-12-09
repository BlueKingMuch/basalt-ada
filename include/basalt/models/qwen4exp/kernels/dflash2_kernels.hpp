#pragma once
// include/basalt/models/qwen4exp/kernels/dflash2_kernels.hpp - Qwen3.8-Flash-Next / Qwen4-35B-A3B DFlash 2 block-diffusion drafter CUDA kernels.

#include "basalt/kernels/window_segs.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::qwen4exp {

constexpr int kDf2Width = 2560;
constexpr int kDf2WidthA3b = 2048;
constexpr int kDf2Block = 8;
constexpr int kDf2Drafts = kDf2Block - 1;
#ifndef BASALT_QWEN4EXP_KDF2TARGETS_DEFINED
#define BASALT_QWEN4EXP_KDF2TARGETS_DEFINED
inline constexpr int kDf2Targets = 5;
#endif
constexpr int kDf2MaxLayers = 8;
constexpr int kDf2Heads = 32;
constexpr int kDf2KvHeads = 8;
constexpr int kDf2HeadsA3b = 16;
constexpr int kDf2KvHeadsA3b = 2;
constexpr int kDf2HeadDim = 128;
constexpr int kDf2Q = kDf2Heads * kDf2HeadDim;          // 4096
constexpr int kDf2KV = kDf2KvHeads * kDf2HeadDim;       // 1024
constexpr int kDf2FFN = 7680;
constexpr int kDf2FFNA3b = 6144;
constexpr int kDf2ConvGroup = 16;
constexpr int kDf2ConvGroups = kDf2Width / kDf2ConvGroup;  // 160
constexpr int kDf2Dyn = 4 * kDf2ConvGroups;             // 640
constexpr int kDf2Rank = 256;
constexpr int kDf2TopK = 16;
constexpr int kDf2Rescore = 64;

struct Df2CommitSegs {
    const basalt::kernels::WindowSegs* at_d = nullptr;
    void* k[kDf2MaxLayers] = {};
    void* v[kDf2MaxLayers] = {};
};

struct Df2BatchKv {
    uint16_t* k[kDf2Block] = {};
    uint16_t* v[kDf2Block] = {};
};

struct Df2CommitSlot {
    uint16_t* k = nullptr;
    uint16_t* v = nullptr;
    int64_t pos0 = 0;
    int32_t row0 = 0;
    int32_t n = 0;
};

struct Df2CommitNorms {
    const float* k_norm[kDf2MaxLayers] = {};
};

/// Gathers the five slot-major target feature taps (tap + slot * tap_stride + r * width, slot = 0..4)
/// of `rows` rows into BF16 [rows][5 * width] activations for Tensor Core wgemm.
void dflash2_pack_tap_bf16(const float* tap, int64_t tap_stride, int rows, void* act_bf16, void* stream,
                           int width = kDf2Width);

/// Averages the `hc` hyper-connection streams of prefill residual `R` ([rows][hc][width]) and writes
/// BF16 into column block `slot` (0..4) of `dst_bf16` ([rows][5 * width]).
void dflash2_pack_prefill_tap_bf16(const float* R, int hc, int rows, int slot, void* dst_bf16, void* stream,
                                   int width = kDf2Width);

/// Splits fc.weight ([width][5 * width] Q8_0) into 5 contiguous [width][width] Q8_0 submatrices.
void dflash2_split_fc_q8(const void* fc_q8_full, void* fc_q8_parts, void* stream, int width = kDf2Width);

/// Fills [count][block][width] block inputs: slot t = 0 receives `anchor_emb + s * width`;
/// slots t = 1..block-1 receive `mask_emb`.
void dflash2_block_inputs_batch(const float* anchor_emb, const float* mask_emb, int block, int count, float* x,
                                void* stream, int width = kDf2Width);

/// Group-16 dynamic 2-tap causal convolution (pre-sublayer half) quantized to BF16 (and optional FP32).
void dflash2_conv2_pack(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block, int count,
                        void* act_bf16, float* y_opt, void* stream, int width = kDf2Width);

/// Group-16 dynamic 2-tap causal convolution (post-sublayer half) added onto `x`.
void dflash2_conv2_add(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block, int count,
                       float* x, void* stream, int width = kDf2Width);

/// Fused post-sublayer conv2 residual add + next sublayer RMSNorm + BF16 pack (`z` and `xn_out` must not alias).
void dflash2_conv2_add_norm_pack(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block,
                                 int count, float* x, const float* norm_w, float eps, void* act_bf16, float* xn_out,
                                 void* stream, int width = kDf2Width);

/// Fused residual add + RMSNorm + BF16 pack (`x += res`, `act_bf16 = bf16(rms_norm(x, norm_w))`).
void dflash2_rms_norm_add_pack(const float* res, const float* norm_w, float eps, int rows, float* x, void* act_bf16,
                               float* xn_out, void* stream, int width = kDf2Width);

/// Fused SwiGLU + BF16 pack (`act_bf16 = bf16(silu(gate) * up)`, optional FP32 `h_opt`).
void dflash2_swiglu_pack(const float* gate, const float* up, int rows, int ff, void* act_bf16, float* h_opt,
                         void* stream);

/// Batched QK RMSNorm + NeoX RoPE + ring KV write across `count` active sequences (meta[2*s+1] = pos0[s]).
void dflash2_block_qk_prep_batch(const float* q, const float* kb, const float* vb, const float* q_norm, const float* k_norm,
                                 float eps, float rope_base, const int32_t* meta, int block, int count, float* q_out,
                                 const Df2BatchKv& kv, int64_t cap, void* stream, int n_head = kDf2Heads,
                                 int n_head_kv = kDf2KvHeads);

/// Fused draft-row RMSNorm (rows 1..n_drafts) + BF16 pack and/or Q8_1 pack (and optional FP32 output `hd_opt`).
void dflash2_norm_draft_pack(const float* x, const float* norm_w, float eps, int block, int count, int n_drafts,
                             void* act_bf16, void* hq_q8_1, float* hd_opt, void* stream, int width = kDf2Width);

/// Commits K/V rows (`k_norm` RMSNorm + NeoX RoPE at `pos[t]`) into segment ring KV stores.
void dflash2_kv_commit_batch(const float* kb, const float* vb, const float* k_norm, float eps, float rope_base,
                             const int32_t* pos, const Df2CommitSegs& segs, int64_t cap, int rows, void* stream,
                             int n_head_kv = kDf2KvHeads);

/// Commits K/V rows across `count` session slots described in device `slots_dev[0..count-1]` in a single launch.
void dflash2_kv_commit_slots(const float* kb, const float* vb, const float* k_norm, float eps, float rope_base,
                             const Df2CommitSlot* slots_dev, int count, int max_n, int64_t cap, void* stream,
                             int n_head_kv = kDf2KvHeads);

/// Commits K/V rows (`[n_layers][rows_stride][n_head_kv * 128]`) across `n_layers` (`<= kDf2MaxLayers`) and `count`
/// session slots (`slots_dev[l * count + s]`) in a single launch.
void dflash2_kv_commit_slots_layers(const float* kb, const float* vb, const Df2CommitNorms& norms, int n_layers,
                                    int rows_stride, float eps, float rope_base, const Df2CommitSlot* slots_dev,
                                    int count, int max_n, int64_t cap, void* stream, int n_head_kv = kDf2KvHeads);

size_t dflash2_top16_scratch_bytes(int max_rows, int n_vocab);

/// Exact or head-rescored Top-16 candidate extraction + optional full-vocab tail LSE (`tail_lse_out`).
/// When `head_q8 == nullptr`, top-16 candidates are extracted directly from `logits` with no rescore stage.
void dflash2_top16(const float* logits, int n_vocab, float softcap, const void* head_q8, bool head_planes, const void* hq,
                   int rows, void* scratch, size_t scratch_bytes, int32_t* cand_out, float* tail_lse_out, void* stream,
                   int width = kDf2Width);

/// Bilinear candidate-path selector over `count` sequences with full-vocab calibrated acceptance confidence.
void dflash2_select(const int32_t* meta, int meta_stride, const int32_t* cand, const float* tail_lse, const float* g,
                    const void* pred_bf16, const void* succ_bf16, int count, int n_drafts, float softcap,
                    int32_t* ids_out, int ids_stride, float* conf_out, int conf_stride, void* stream);

/// Copies `n_words` 32-bit words on SMs (`dst` and/or `src` may be mapped host memory) without using the DMA Copy Engine.
void dflash2_copy_words(void* dst, const void* src, int n_words, void* stream);

/// Computes the FP32 mean across `hc` mHC residual streams in `R` (`[rows][hc][width]`) and writes to `dst` (`[rows][dst_ld]`).
void dflash2_tap_mean_f32(const float* R, int hc, int rows, int width, float* dst, int64_t dst_ld, void* stream);

}  // namespace basalt::models::qwen4exp
