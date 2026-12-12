// include/basalt/prefill/moe_f16.hpp - the prompt path's NVFP4 and Q8_0 products on the fp16 tensor cores, for a card
// without the FP4 block-scaled ones (Ada). Weights stay in the pack's blocks, read in place from each expert's blob (or
// its card copy elsewhere, or a dense matrix); an NVFP4 code times its UE4M3 scale is exact in fp16, a Q8_0 code times its
// fp16 scale is rounded to fp16 once. The activations go in as fp16, the sums in fp32. A layer's experts run in one
// launch per product: blocks of kRows rows of one expert by the output's column tiles.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::f16 {

constexpr int kRows = 128;   // rows of one expert a block takes

/// The most blocks plan_blocks can give for `rows` rows over n experts.
inline int64_t max_blocks(int64_t rows, int n, int block_rows = kRows) { return (rows + block_rows - 1) / block_rows + n; }

/// blk_off[0..n]: the first block of each of the n experts of `bounds` (n + 1 row bounds on the device; n <= 1024), then
/// the total. One small launch (`block_rows`: 128 or 64).
void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream, int block_rows = kRows);

/// Each of `rows` rows of x (`ld` floats apart) rounded to fp16, `cols` values a row, into xh [rows][cols].
void tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, uint16_t* xh, void* stream);

/// Per-16-value INT8 activation quantizer (`cols` a multiple of 16): `xq` [rows][cols] int8, `xs` [rows][cols / 16] float.
void tokens_int8(const float* x, int64_t rows, int64_t cols, int64_t ld, int8_t* xq, float* xs, void* stream);

/// Per-row FP8 E4M3 activation quantizers (`cols` a multiple of 16): `xq` [rows][cols] E4M3, `xs` [rows] float (`amax / 448`).
void tokens_e4m3(const float* x, int64_t rows, int64_t cols, int64_t ld, uint8_t* xq, float* xs, void* stream);
void tokens_e4m3_f16(const uint16_t* x, int64_t rows, int64_t cols, int64_t ld, uint8_t* xq, float* xs, void* stream);
/// Same as tokens_e4m3_f16 over the device-bounded span `[bounds[0], bounds[n])` (`max_rows` upper bound for grid sizing).
void tokens_e4m3_f16_span(const uint16_t* x, const int32_t* bounds, int n, int64_t max_rows, int64_t cols, int64_t ld,
                          uint8_t* xq, float* xs, void* stream);

constexpr int kPlanBlockThreads = 1024;   // CUDA hardware max threads per CTA for single-block prefix scan
constexpr int kPtrParamPack = 256;        // 2 KiB __grid_constant__ pointer pack per launch slice
/// Copies `n` host device-blob pointers into `dst[0..n)` asynchronously via kernel parameters (no host sync).
void put_ptr_table(unsigned long long* dst, int n, const uint8_t* const* host_ptrs, void* stream);

/// Per-16-value FP8 E4M3 activation quantizer (`cols` a multiple of 16): `xq` [rows][cols] E4M3, `xs` [rows][cols / 16] float (`amax_16 / 448`).
void tokens_e4m3_sub16(const float* x, int64_t rows, int64_t cols, int64_t ld, uint8_t* xq, float* xs, void* stream);

/// n experts' products in one launch. Expert j's blob lies at table[j] when the table has it (a card copy elsewhere),
/// else at base + j * stride; its matrix of NVFP4 rows [w_rows][w_cols] starts w_off bytes in. Its rows
/// [bounds[j], bounds[j + 1]) read fp16 row ids[r] of `a` (null: row r), lda values apart.
/// - `swiglu` (the gate/up product: the matrix holds w_rows / 2 gate rows, then as many up rows): h [rows][w_rows / 2]
///   gets the tail-scaled SwiGLU of the blob's 16-byte tail {s_gate, s_up, s_down, -} at tail_off, as mmq::swiglu has it
///   (softcapped with gate_softcap > 0), in fp16.
/// - else (the down product): dst row dst_ids[r] (null: r) gets the plain product in fp32 (s_down rides in H), or
///   dst_f16 in fp16 when set.
/// w_cols a multiple of 64; the down product's w_rows even, the gate/up product's features (w_rows / 2) a multiple of
/// 64 (a block's column tile: 64 features, their gate and up rows).
/// - `type`: the weights' ggml type, NVFP4 (40, the blob's FP32 scale tail applied) or Q8_0 (8: each code times its
///   block's fp16 scale rounded to fp16, as Marlin's W8A16 kernels take them; no tail).
/// - `dense_rows` > 0: one matrix at base (n = 1), rows [0, dense_rows) of `a`, no bounds or blk_off: a dense product.
struct Product {
    int type = 40;
    int block_rows = kRows;   // 128 or 64
    int dense_rows = 0;
    const uint8_t* base = nullptr;
    size_t stride = 0;
    const unsigned long long* table = nullptr;
    size_t w_off = 0;
    int64_t w_rows = 0, w_cols = 0;
    int n = 0;
    const int32_t* bounds = nullptr;
    const int32_t* blk_off = nullptr;   // plan_blocks
    int64_t blocks = 0;                 // max_blocks(rows, n, block_rows)
    const uint16_t* a = nullptr;
    const int8_t* a_i8 = nullptr;
    const float* a_scales_i8 = nullptr;
    const uint8_t* a_e4m3 = nullptr;
    const float* a_scales_e4m3 = nullptr;
    const int32_t* ids = nullptr;
    int64_t lda = 0;
    bool swiglu = false;
    size_t tail_off = 0;
    float gate_softcap = 0.0f, up_softcap = 0.0f;
    uint16_t* h = nullptr;
    int8_t* h_i8 = nullptr;
    float* h_scales_i8 = nullptr;
    uint8_t* h_e4m3 = nullptr;
    float* h_scales_e4m3 = nullptr;
    int stages = 2;   // cp.async stages for run_e4m3 (2 or 3; 2 leaves 46 KB L1/SM and beats 3)
    int64_t ld_h = 0;
    float* dst = nullptr;
    uint16_t* dst_f16 = nullptr;
    const int32_t* dst_ids = nullptr;
    int64_t ld_dst = 0;
};
void run(const Product& p, void* stream);

/// Opt-in Ada NVFP4 -> INT8 (`m16n8k16.s8`, 2 * E2M1 exact weights, per-16 INT8 activations) MoE prefill product.
void run_int8(const Product& p, void* stream);

/// Ada NVFP4 -> FP8 E4M3 (`m16n8k32.f32.e4m3.e4m3.f32`, E2M1 * UE4M3 weights, per-row E4M3 activations) MoE prefill product.
void run_e4m3(const Product& p, void* stream);

/// Ada NVFP4 -> FP8 E4M3 short-K (`m16n8k16.f32.e4m3.e4m3.f32`, exact E2M1 -> E4M3 weights, per-16 UE4M3 FP32 rescale;
/// `per16_act=true` uses per-16 E4M3 activation scales and fuses exact per-16 H quantization into SwiGLU).
void run_e4m3_k16(const Product& p, void* stream, bool per16_act = true);

/// Blocks a multiprocessor holds of the kernel for weights of `type` (40, 8), swiglu or not (for the tests).
int blocks_per_sm(int type, bool swiglu);
int blocks_per_sm_e4m3(bool swiglu, int stages = 3);

}  // namespace basalt::prefill::f16
