// tests/models/qwen4exp/qsa_idx_bf16_test.cu - GPU unit & integration test for B5.1 native BF16 idx_pooled:
//  1) Indexer writers (append, append_batch, commit_layers, commit_seg, qsa_dec_kv_post, qsa_dec_kv_post_seg,
//     qsa_copy_dead_to_pooled): FP32 tail & dead bit-identical, BF16 pooled bit-identical to RN-BF16(FP32 pooled).
//  2) BF16 MMA scorers (qsa_block_scores_bf16, qsa_block_scores_seg_bf16) including FP32 tail block n_bid:
//     0.0 diff (bitwise identical scores) and 100% identical Top-2048 ids vs FP32-stored idx_pooled!
//  3) Fallback scorers (qsa_block_scores rg & plain, qsa_block_scores_seg rg & plain, qsa_block_scores_wide,
//     qsa_block_scores_tc): bitwise identical to scoring BF16-expanded FP32 keys + exact FP32 dead tail.
//  4) QsaState + conversation_snapshot (+32 format bit, half pooled bytes, mismatch rejection) +
//     DirectArenaPark/DirectArenaResume (strict=true zero-copy PREADV/PWRITEV + clean_on_nvme with BF16 pooled).
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/kv_host_arena.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::core;
using namespace basalt::kernels;

namespace {

int g_failures = 0;
#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

uint16_t host_f32_to_bf16_rn(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof u);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t) ((u + 0x7fffu + lsb) >> 16);
}

float host_bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

float det_val(uint64_t seed) {
    uint64_t x = seed * 6364136223846793005ull + 1442695040888963407ull;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    const int32_t s = (int32_t) (x & 0xFFFFu) - 32768;
    return (float) s * (1.0f / 16384.0f);
}

void remove_dir(const std::string& dir) {
    std::vector<basalt::platform::DirFile> files;
    if (basalt::platform::list_files(dir, files))
        for (const auto& f : files) basalt::platform::remove_file(dir + "/" + f.name);
    basalt::platform::remove_file(dir);
}

// 1 & 2. Indexer writers + bit-exact BF16 MMA & fallback scorer parity (128-wide + 256-wide).
void test_writers_and_scorers() {
    const QsaShapes s = qsa_real_shapes();
    const int64_t D = s.idx_dim;       // 128
    const int64_t R = s.idx_block;     // 4
    const int64_t H = s.idx_n_head;    // 4
    const int64_t n_cells = 4111;      // > 2051 (triggers non-identity top-k), n_cells % 4 == 3 (non-empty tail!)
    const int64_t max_cells = 4200;
    const int64_t max_blocks = max_cells / R + 2;
    const int64_t stride = D * 12;     // interleaved stride (1536 elements), matching QsaKvGroup
    const int64_t cap = qsa_selection_width(kTopkMaxCells, s);
    const RopeScaling scaling{};

    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreate(&stream) == cudaSuccess);

    std::vector<float> h_raw((size_t) (n_cells * D));
    std::vector<float> h_gamma((size_t) D);
    for (size_t i = 0; i < h_raw.size(); ++i) h_raw[i] = det_val(100 + i);
    for (size_t i = 0; i < h_gamma.size(); ++i) h_gamma[i] = 0.5f + 0.5f * std::fabs(det_val(900000 + i));

    float *d_raw = nullptr, *d_gamma = nullptr;
    CHECK(cudaMalloc(&d_raw, h_raw.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    struct IdxState {
        float *tail = nullptr, *dead = nullptr, *pooled = nullptr;
        int32_t* block_pos = nullptr;
        bool bf16 = false;
        size_t pooled_bytes = 0;
        void alloc(int64_t max_blocks_, int64_t stride_, int64_t D_, int64_t R_, bool bf16_) {
            bf16 = bf16_;
            pooled_bytes = (size_t) max_blocks_ * (size_t) stride_ * (bf16 ? sizeof(uint16_t) : sizeof(float));
            CHECK(cudaMalloc(&tail, (size_t) ((R_ - 1) * D_) * sizeof(float)) == cudaSuccess);
            CHECK(cudaMalloc(&dead, (size_t) D_ * sizeof(float)) == cudaSuccess);
            CHECK(cudaMalloc(&pooled, pooled_bytes) == cudaSuccess);
            CHECK(cudaMalloc(&block_pos, sizeof(int32_t)) == cudaSuccess);
            zero();
        }
        void zero() {
            CHECK(cudaMemset(tail, 0, (size_t) (3 * 128) * sizeof(float)) == cudaSuccess);
            CHECK(cudaMemset(dead, 0, (size_t) 128 * sizeof(float)) == cudaSuccess);
            CHECK(cudaMemset(pooled, 0, pooled_bytes) == cudaSuccess);
            CHECK(cudaMemset(block_pos, 0, sizeof(int32_t)) == cudaSuccess);
        }
        void free() {
            cudaFree(tail); cudaFree(dead); cudaFree(pooled); cudaFree(block_pos);
            tail = dead = pooled = nullptr; block_pos = nullptr;
        }
    };

    IdxState st_f32, st_bf16, st_f32_one, st_bf16_one;
    st_f32.alloc(max_blocks, stride, D, R, false);
    st_bf16.alloc(max_blocks, stride, D, R, true);
    st_f32_one.alloc(max_blocks, stride, D, R, false);
    st_bf16_one.alloc(max_blocks, stride, D, R, true);

    // A. append_batch on [0, n_cells) with FP32 vs BF16
    {
        const QsaIndexerBuffers b32{st_f32.tail, st_f32.dead, st_f32.pooled, stride, st_f32.block_pos, false};
        const QsaIndexerBuffers b16{st_bf16.tail, st_bf16.dead, st_bf16.pooled, stride, st_bf16.block_pos, true};
        native_qsa_indexer_append_batch(d_raw, n_cells, 0, 0, d_gamma, qsa_rms_eps(), b32, s, max_cells, scaling, stream);
        native_qsa_indexer_append_batch(d_raw, n_cells, 0, 0, d_gamma, qsa_rms_eps(), b16, s, max_cells, scaling, stream);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    }

    // Verify tail & dead are bitwise identical and BF16 pooled == RN_BF16(FP32 pooled)
    std::vector<float> h_tail32((size_t) (3 * D)), h_tail16((size_t) (3 * D));
    std::vector<float> h_dead32((size_t) D), h_dead16((size_t) D);
    CHECK(cudaMemcpy(h_tail32.data(), st_f32.tail, h_tail32.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(h_tail16.data(), st_bf16.tail, h_tail16.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(h_dead32.data(), st_f32.dead, h_dead32.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(h_dead16.data(), st_bf16.dead, h_dead16.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(std::memcmp(h_tail32.data(), h_tail16.data(), h_tail32.size() * 4) == 0);
    CHECK(std::memcmp(h_dead32.data(), h_dead16.data(), h_dead32.size() * 4) == 0);

    const int64_t check_rows = n_cells / R + 1;
    std::vector<float> h_p32((size_t) (check_rows * stride));
    std::vector<uint16_t> h_p16((size_t) (check_rows * stride));
    CHECK(cudaMemcpy(h_p32.data(), st_f32.pooled, h_p32.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(h_p16.data(), st_bf16.pooled, h_p16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    int mismatch_batch = 0;
    for (int64_t r = 0; r < check_rows; ++r) {
        for (int64_t d = 0; d < D; ++d) {
            const uint16_t want = host_f32_to_bf16_rn(h_p32[(size_t) (r * stride + d)]);
            if (h_p16[(size_t) (r * stride + d)] != want) ++mismatch_batch;
        }
    }
    CHECK(mismatch_batch == 0);

    // B. Token-by-token native_qsa_indexer_append on first 25 tokens (covering cell 0, block completions, tail)
    int32_t* d_pos = nullptr;
    CHECK(cudaMalloc(&d_pos, sizeof(int32_t)) == cudaSuccess);
    for (int32_t pos = 0; pos < 25; ++pos) {
        CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess);
        const QsaIndexerBuffers b32{st_f32_one.tail, st_f32_one.dead, st_f32_one.pooled, stride, st_f32_one.block_pos, false};
        const QsaIndexerBuffers b16{st_bf16_one.tail, st_bf16_one.dead, st_bf16_one.pooled, stride, st_bf16_one.block_pos, true};
        native_qsa_indexer_append(d_raw + pos * D, d_pos, 0, d_gamma, qsa_rms_eps(), b32, s, max_cells, scaling, stream);
        native_qsa_indexer_append(d_raw + pos * D, d_pos, 0, d_gamma, qsa_rms_eps(), b16, s, max_cells, scaling, stream);
    }
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    std::vector<uint16_t> h_p16_one((size_t) (7 * stride));
    CHECK(cudaMemcpy(h_p16_one.data(), st_bf16_one.pooled, h_p16_one.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    int mismatch_one = 0;
    for (int64_t r = 0; r < 6; ++r) {
        for (int64_t d = 0; d < D; ++d) {
            if (h_p16_one[(size_t) (r * stride + d)] != h_p16[(size_t) (r * stride + d)]) ++mismatch_one;
        }
    }
    CHECK(mismatch_one == 0);
    // Spare row 6 must equal RN_BF16(dead)
    for (int64_t d = 0; d < D; ++d) CHECK(h_p16_one[(size_t) (6 * stride + d)] == host_f32_to_bf16_rn(h_dead32[(size_t) d]));

    // C. qsa_copy_dead_to_pooled check (zero row 7, copy FP32 dead -> BF16 row 7)
    {
        uint16_t* dst_row = reinterpret_cast<uint16_t*>(st_bf16_one.pooled) + 7 * stride;
        CHECK(cudaMemsetAsync(dst_row, 0, (size_t) D * sizeof(uint16_t), stream) == cudaSuccess);
        qsa_copy_dead_to_pooled(dst_row, st_bf16_one.dead, D, true, stream);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        std::vector<uint16_t> got((size_t) D);
        CHECK(cudaMemcpy(got.data(), dst_row, got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int64_t d = 0; d < D; ++d) CHECK(got[(size_t) d] == host_f32_to_bf16_rn(h_dead32[(size_t) d]));
    }

    // D. commit_layers & commit_seg + qsa_dec_kv_post / qsa_dec_kv_post_seg (part=2 indexer only)
    {
        const int n_tok = 6;   // appends positions 25..30 (completes block 6 at pos 27, writes spare at row 7)
        float* d_tail_snap = nullptr;
        int32_t* d_cpos = nullptr;
        CHECK(cudaMalloc(&d_tail_snap, (size_t) (3 * D) * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_cpos, (size_t) n_tok * sizeof(int32_t)) == cudaSuccess);
        CHECK(cudaMemcpy(d_tail_snap, st_bf16_one.tail, (size_t) (3 * D) * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess);
        int32_t h_cpos[6] = {25, 26, 27, 28, 29, 30};
        CHECK(cudaMemcpy(d_cpos, h_cpos, sizeof(h_cpos), cudaMemcpyHostToDevice) == cudaSuccess);

        // First test qsa_dec_kv_post (part=2, indexer only) on st_bf16_one
        int32_t* d_steps_c = nullptr;
        CHECK(cudaMalloc(&d_steps_c, (size_t) n_tok * kStepCount * sizeof(int32_t)) == cudaSuccess);
        std::vector<int32_t> h_steps_c((size_t) n_tok * kStepCount);
        for (int i = 0; i < n_tok; ++i) qsa_step_fill(h_steps_c.data() + i * kStepCount, h_cpos[i], s);
        CHECK(cudaMemcpy(d_steps_c, h_steps_c.data(), h_steps_c.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);

        QsaDecKvPost kp{};
        kp.steps = d_steps_c;
        kp.idx_raw = d_raw + 25 * D;
        kp.idx_k_norm = d_gamma;
        kp.tail = st_bf16_one.tail;
        kp.dead = st_bf16_one.dead;
        kp.pooled = st_bf16_one.pooled;
        kp.pooled_stride = (int) stride;
        kp.block_pos = st_bf16_one.block_pos;
        kp.tail_snap = d_tail_snap;
        kp.max_cells = (int) max_cells;
        kp.eps = qsa_rms_eps();
        kp.part = 2;
        kp.pooled_bf16 = true;
        qsa_dec_kv_post(kp, n_tok, s, scaling, stream);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);

        std::vector<uint16_t> got_row6((size_t) D), got_row7((size_t) D);
        CHECK(cudaMemcpy(got_row6.data(), reinterpret_cast<const uint16_t*>(st_bf16_one.pooled) + 6 * stride,
                         (size_t) D * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(got_row7.data(), reinterpret_cast<const uint16_t*>(st_bf16_one.pooled) + 7 * stride,
                         (size_t) D * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int64_t d = 0; d < D; ++d) {
            CHECK(got_row6[(size_t) d] == h_p16[(size_t) (6 * stride + d)]);
            CHECK(got_row7[(size_t) d] == host_f32_to_bf16_rn(h_dead32[(size_t) d]));
        }

        // Now test commit_layers restoring from tail_snap and re-appending positions 25..28 (4 kept)
        CHECK(cudaMemset(reinterpret_cast<uint16_t*>(st_bf16_one.pooled) + 6 * stride, 0, (size_t) D * sizeof(uint16_t)) == cudaSuccess);
        QsaCommitLayers cl{};
        cl.n_layers = 1;
        cl.n_tok = 4;
        cl.pos = d_cpos;
        cl.epsilon = qsa_rms_eps();
        cl.layer[0].raw = d_raw + 25 * D;
        cl.layer[0].tail_snap = d_tail_snap;
        cl.layer[0].gamma = d_gamma;
        cl.layer[0].tail = st_bf16_one.tail;
        cl.layer[0].dead = st_bf16_one.dead;
        cl.layer[0].pooled = st_bf16_one.pooled;
        cl.layer[0].block_pos = st_bf16_one.block_pos;
        cl.layer[0].max_cells = (int) max_cells;
        cl.layer[0].pooled_stride = (int) stride;
        cl.layer[0].pooled_bf16 = true;
        native_qsa_indexer_commit_layers(cl, s, scaling, stream);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(cudaMemcpy(got_row6.data(), reinterpret_cast<const uint16_t*>(st_bf16_one.pooled) + 6 * stride,
                         (size_t) D * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int64_t d = 0; d < D; ++d) CHECK(got_row6[(size_t) d] == h_p16[(size_t) (6 * stride + d)]);

        // Now test qsa_dec_kv_post_seg (part=2) + commit_seg
        CHECK(cudaMemset(reinterpret_cast<uint16_t*>(st_bf16_one.pooled) + 6 * stride, 0, (size_t) D * sizeof(uint16_t)) == cudaSuccess);
        QsaSegSlot h_slot{};
        h_slot.tail = st_bf16_one.tail;
        h_slot.dead = st_bf16_one.dead;
        h_slot.pooled = st_bf16_one.pooled;
        h_slot.tail_snap = d_tail_snap;
        h_slot.block_pos = st_bf16_one.block_pos;
        h_slot.max_cells = (int32_t) max_cells;
        h_slot.pooled_stride = (int32_t) stride;
        h_slot.pooled_bf16 = true;
        QsaSeg h_seg{0, 0, 4, 0};
        QsaSeg h_rows[4] = {{0, 0, 4, 0}, {0, 0, 4, 0}, {0, 0, 4, 0}, {0, 0, 4, 0}};
        QsaSegSlot* d_slot = nullptr;
        QsaSeg *d_seg = nullptr, *d_rows = nullptr;
        CHECK(cudaMalloc(&d_slot, sizeof(QsaSegSlot)) == cudaSuccess);
        CHECK(cudaMalloc(&d_seg, sizeof(QsaSeg)) == cudaSuccess);
        CHECK(cudaMalloc(&d_rows, sizeof(h_rows)) == cudaSuccess);
        CHECK(cudaMemcpy(d_slot, &h_slot, sizeof(QsaSegSlot), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_seg, &h_seg, sizeof(QsaSeg), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_rows, h_rows, sizeof(h_rows), cudaMemcpyHostToDevice) == cudaSuccess);

        QsaSegCommit sc{};
        sc.n_layers = 1;
        sc.n_seg = 1;
        sc.segs = d_seg;
        sc.pos = d_cpos;
        sc.pos_stride = 4;
        sc.epsilon = qsa_rms_eps();
        sc.layer[0] = {d_slot, d_raw + 25 * D, d_gamma};
        native_qsa_indexer_commit_seg(sc, s, scaling, stream);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(cudaMemcpy(got_row6.data(), reinterpret_cast<const uint16_t*>(st_bf16_one.pooled) + 6 * stride,
                         (size_t) D * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int64_t d = 0; d < D; ++d) CHECK(got_row6[(size_t) d] == h_p16[(size_t) (6 * stride + d)]);

        // Also test qsa_dec_kv_post_seg part=2
        CHECK(cudaMemcpy(st_bf16_one.tail, d_tail_snap, (size_t) (3 * D) * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess);
        CHECK(cudaMemset(reinterpret_cast<uint16_t*>(st_bf16_one.pooled) + 6 * stride, 0, (size_t) D * sizeof(uint16_t)) == cudaSuccess);
        QsaSegTable tab{d_slot, d_rows, d_seg, 4, 1};
        qsa_dec_kv_post_seg(kp, tab, 4, s, scaling, true, stream);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(cudaMemcpy(got_row6.data(), reinterpret_cast<const uint16_t*>(st_bf16_one.pooled) + 6 * stride,
                         (size_t) D * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int64_t d = 0; d < D; ++d) CHECK(got_row6[(size_t) d] == h_p16[(size_t) (6 * stride + d)]);

        cudaFree(d_slot); cudaFree(d_seg); cudaFree(d_rows);
        cudaFree(d_tail_snap); cudaFree(d_cpos); cudaFree(d_steps_c);
    }

    // E. Bit-exact BF16 MMA scorer parity: qsa_block_scores_bf16 (FP32 pooled vs BF16 pooled) + Top-2048 ids!
    constexpr int64_t nq = 12;
    std::vector<float> h_q((size_t) (nq * H * D));
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = det_val(500000 + i);
    std::vector<int32_t> h_steps((size_t) (nq * kStepCount));
    for (int64_t q = 0; q < nq; ++q) {
        const int64_t pos = n_cells - nq + q;   // spans block boundaries & non-empty tails (mod 4 = 0,1,2,3)
        qsa_step_fill(h_steps.data() + q * kStepCount, pos, s);
    }
    float* d_q = nullptr;
    int32_t* d_steps = nullptr;
    float *d_sc32 = nullptr, *d_sc16 = nullptr;
    int32_t *d_ids32 = nullptr, *d_ids16 = nullptr;
    CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_steps, h_steps.size() * sizeof(int32_t)) == cudaSuccess);
    CHECK(cudaMalloc(&d_sc32, (size_t) (nq * max_blocks) * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_sc16, (size_t) (nq * max_blocks) * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_ids32, (size_t) (nq * cap) * sizeof(int32_t)) == cudaSuccess);
    CHECK(cudaMalloc(&d_ids16, (size_t) (nq * cap) * sizeof(int32_t)) == cudaSuccess);
    CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);

    CHECK(qsa_block_scores_bf16_ready(s));
    CHECK(qsa_block_scores_seg_bf16_ready(s));
    CHECK(cudaMemsetAsync(d_sc32, 0, (size_t) (nq * max_blocks) * sizeof(float), stream) == cudaSuccess);
    CHECK(cudaMemsetAsync(d_sc16, 0, (size_t) (nq * max_blocks) * sizeof(float), stream) == cudaSuccess);
    const int64_t active = n_cells / R + 1;
    CHECK(qsa_block_scores_bf16(st_f32.pooled, stride, st_f32.dead, d_q, d_steps, nq, max_blocks, s, d_sc32, stream, active, false, false));
    CHECK(qsa_block_scores_bf16(st_bf16.pooled, stride, st_bf16.dead, d_q, d_steps, nq, max_blocks, s, d_sc16, stream, active, false, true));
    qsa_block_topk(d_sc32, d_steps, nq, max_blocks, cap, s, d_ids32, stream, active);
    qsa_block_topk(d_sc16, d_steps, nq, max_blocks, cap, s, d_ids16, stream, active);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);

    std::vector<float> h_sc32((size_t) (nq * max_blocks)), h_sc16((size_t) (nq * max_blocks));
    std::vector<int32_t> h_ids32((size_t) (nq * cap)), h_ids16((size_t) (nq * cap));
    CHECK(cudaMemcpy(h_sc32.data(), d_sc32, h_sc32.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(h_sc16.data(), d_sc16, h_sc16.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(h_ids32.data(), d_ids32, h_ids32.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(h_ids16.data(), d_ids16, h_ids16.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);

    int bf16_score_diffs = 0, bf16_id_diffs = 0;
    for (int64_t q = 0; q < nq; ++q) {
        const int64_t nb = h_steps[(size_t) (q * kStepCount + kStepNBid)] + 1;
        for (int64_t b = 0; b < nb; ++b) {
            if (std::memcmp(&h_sc32[(size_t) (q * max_blocks + b)], &h_sc16[(size_t) (q * max_blocks + b)], sizeof(float)) != 0)
                ++bf16_score_diffs;
        }
        const int64_t w = h_steps[(size_t) (q * kStepCount + kStepWidth)];
        for (int64_t j = 0; j < w; ++j) {
            if (h_ids32[(size_t) (q * cap + j)] != h_ids16[(size_t) (q * cap + j)]) ++bf16_id_diffs;
        }
    }
    CHECK(bf16_score_diffs == 0);
    CHECK(bf16_id_diffs == 0);

    // F. Bit-exact segmented BF16 MMA scorer parity: qsa_block_scores_seg_bf16 (2 slots, different lengths)
    {
        QsaSegSlot h_slots32[2]{}, h_slots16[2]{};
        for (int k = 0; k < 2; ++k) {
            h_slots32[k].dead = st_f32.dead; h_slots32[k].pooled = st_f32.pooled;
            h_slots32[k].pooled_stride = (int32_t) stride; h_slots32[k].pooled_bf16 = false;
            h_slots16[k].dead = st_bf16.dead; h_slots16[k].pooled = st_bf16.pooled;
            h_slots16[k].pooled_stride = (int32_t) stride; h_slots16[k].pooled_bf16 = true;
        }
        std::vector<QsaSeg> h_rows(nq);
        for (int64_t q = 0; q < nq; ++q) h_rows[(size_t) q] = {(int32_t) (q < 6 ? 0 : 1), (int32_t) (q < 6 ? 0 : 6), 6, 0};
        QsaSegSlot *d_sl32 = nullptr, *d_sl16 = nullptr;
        QsaSeg* d_rows = nullptr;
        CHECK(cudaMalloc(&d_sl32, sizeof(h_slots32)) == cudaSuccess);
        CHECK(cudaMalloc(&d_sl16, sizeof(h_slots16)) == cudaSuccess);
        CHECK(cudaMalloc(&d_rows, h_rows.size() * sizeof(QsaSeg)) == cudaSuccess);
        CHECK(cudaMemcpy(d_sl32, h_slots32, sizeof(h_slots32), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_sl16, h_slots16, sizeof(h_slots16), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_rows, h_rows.data(), h_rows.size() * sizeof(QsaSeg), cudaMemcpyHostToDevice) == cudaSuccess);

        QsaSegTable t32{d_sl32, d_rows, nullptr, (int) nq, 2};
        QsaSegTable t16{d_sl16, d_rows, nullptr, (int) nq, 2};
        CHECK(cudaMemsetAsync(d_sc32, 0, (size_t) (nq * max_blocks) * sizeof(float), stream) == cudaSuccess);
        CHECK(cudaMemsetAsync(d_sc16, 0, (size_t) (nq * max_blocks) * sizeof(float), stream) == cudaSuccess);
        CHECK(qsa_block_scores_seg_bf16(t32, d_q, d_steps, nq, max_blocks, s, d_sc32, stream, false, false));
        CHECK(qsa_block_scores_seg_bf16(t16, d_q, d_steps, nq, max_blocks, s, d_sc16, stream, false, true));
        qsa_block_topk(d_sc32, d_steps, nq, max_blocks, cap, s, d_ids32, stream, active);
        qsa_block_topk(d_sc16, d_steps, nq, max_blocks, cap, s, d_ids16, stream, active);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);

        CHECK(cudaMemcpy(h_sc32.data(), d_sc32, h_sc32.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(h_sc16.data(), d_sc16, h_sc16.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(h_ids32.data(), d_ids32, h_ids32.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(h_ids16.data(), d_ids16, h_ids16.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        int seg_diffs = 0, seg_id_diffs = 0;
        for (int64_t q = 0; q < nq; ++q) {
            const int64_t nb = h_steps[(size_t) (q * kStepCount + kStepNBid)] + 1;
            for (int64_t b = 0; b < nb; ++b)
                if (std::memcmp(&h_sc32[(size_t) (q * max_blocks + b)], &h_sc16[(size_t) (q * max_blocks + b)], sizeof(float)) != 0)
                    ++seg_diffs;
            const int64_t w = h_steps[(size_t) (q * kStepCount + kStepWidth)];
            for (int64_t j = 0; j < w; ++j)
                if (h_ids32[(size_t) (q * cap + j)] != h_ids16[(size_t) (q * cap + j)]) ++seg_id_diffs;
        }
        CHECK(seg_diffs == 0);
        CHECK(seg_id_diffs == 0);

        // G. Fallback warp scorers: compare BF16 pooled against BF16-expanded FP32 pooled (must be 0.0 bitwise!)
        std::vector<float> h_pexp((size_t) (check_rows * stride), 0.0f);
        for (size_t i = 0; i < h_p16.size(); ++i) h_pexp[i] = host_bf16_to_f32(h_p16[i]);
        float* d_pexp = nullptr;
        CHECK(cudaMalloc(&d_pexp, (size_t) (max_blocks * stride) * sizeof(float)) == cudaSuccess);
        CHECK(cudaMemset(d_pexp, 0, (size_t) (max_blocks * stride) * sizeof(float)) == cudaSuccess);
        CHECK(cudaMemcpy(d_pexp, h_pexp.data(), h_pexp.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        // 1) qsa_block_scores RG path (nq = 6, active_blocks = -1)
        qsa_block_scores(d_pexp, stride, st_f32.dead, d_q, d_steps, 6, max_blocks, s, d_sc32, stream, -1, false, false);
        qsa_block_scores(st_bf16.pooled, stride, st_bf16.dead, d_q, d_steps, 6, max_blocks, s, d_sc16, stream, -1, false, true);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(cudaMemcpy(h_sc32.data(), d_sc32, (size_t) (6 * max_blocks) * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(h_sc16.data(), d_sc16, (size_t) (6 * max_blocks) * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        int rg_diffs = 0;
        for (int64_t q = 0; q < 6; ++q)
            for (int64_t b = 0; b <= h_steps[(size_t) (q * kStepCount + kStepNBid)]; ++b)
                if (std::memcmp(&h_sc32[(size_t) (q * max_blocks + b)], &h_sc16[(size_t) (q * max_blocks + b)], 4) != 0) ++rg_diffs;
        CHECK(rg_diffs == 0);

        // 2) qsa_block_scores plain kernel path (active_blocks > 0)
        qsa_block_scores(d_pexp, stride, st_f32.dead, d_q, d_steps, nq, max_blocks, s, d_sc32, stream, active, false, false);
        qsa_block_scores(st_bf16.pooled, stride, st_bf16.dead, d_q, d_steps, nq, max_blocks, s, d_sc16, stream, active, false, true);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(cudaMemcpy(h_sc32.data(), d_sc32, h_sc32.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(h_sc16.data(), d_sc16, h_sc16.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        int plain_diffs = 0;
        for (int64_t q = 0; q < nq; ++q)
            for (int64_t b = 0; b <= h_steps[(size_t) (q * kStepCount + kStepNBid)]; ++b)
                if (std::memcmp(&h_sc32[(size_t) (q * max_blocks + b)], &h_sc16[(size_t) (q * max_blocks + b)], 4) != 0) ++plain_diffs;
        CHECK(plain_diffs == 0);

        // 3) qsa_block_scores_seg (RG path, nq = 12)
        h_slots32[0].pooled = d_pexp; h_slots32[1].pooled = d_pexp;
        CHECK(cudaMemcpy(d_sl32, h_slots32, sizeof(h_slots32), cudaMemcpyHostToDevice) == cudaSuccess);
        qsa_block_scores_seg(t32, d_q, d_steps, nq, max_blocks, s, d_sc32, stream, false);
        qsa_block_scores_seg(t16, d_q, d_steps, nq, max_blocks, s, d_sc16, stream, false);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(cudaMemcpy(h_sc32.data(), d_sc32, h_sc32.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(h_sc16.data(), d_sc16, h_sc16.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        int seg_rg_diffs = 0;
        for (int64_t q = 0; q < nq; ++q)
            for (int64_t b = 0; b <= h_steps[(size_t) (q * kStepCount + kStepNBid)]; ++b)
                if (std::memcmp(&h_sc32[(size_t) (q * max_blocks + b)], &h_sc16[(size_t) (q * max_blocks + b)], 4) != 0) ++seg_rg_diffs;
        CHECK(seg_rg_diffs == 0);

        // 4) qsa_block_scores_tc (3xTF32)
        CHECK(qsa_block_scores_tc(d_pexp, stride, st_f32.dead, d_q, d_steps, nq, max_blocks, s, d_sc32, stream, active, false));
        CHECK(qsa_block_scores_tc(st_bf16.pooled, stride, st_bf16.dead, d_q, d_steps, nq, max_blocks, s, d_sc16, stream, active, true));
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(cudaMemcpy(h_sc32.data(), d_sc32, h_sc32.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(h_sc16.data(), d_sc16, h_sc16.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        int tc_diffs = 0;
        for (int64_t q = 0; q < nq; ++q)
            for (int64_t b = 0; b <= h_steps[(size_t) (q * kStepCount + kStepNBid)]; ++b)
                if (std::memcmp(&h_sc32[(size_t) (q * max_blocks + b)], &h_sc16[(size_t) (q * max_blocks + b)], 4) != 0) ++tc_diffs;
        CHECK(tc_diffs == 0);

        cudaFree(d_pexp); cudaFree(d_sl32); cudaFree(d_sl16); cudaFree(d_rows);
    }

    // H. Wide scorer (idx_dim = 256)
    {
        QsaShapes sw = s;
        sw.idx_dim = 256;
        const int64_t nw_blocks = 128, nw_stride = 512, nw_q = 4;
        std::vector<uint16_t> h_w16((size_t) (nw_blocks * nw_stride), 0);
        std::vector<float> h_w32((size_t) (nw_blocks * nw_stride), 0.0f);
        std::vector<float> h_wdead(256), h_wq((size_t) (nw_q * H * 256));
        for (size_t i = 0; i < h_w16.size(); ++i) {
            h_w16[i] = host_f32_to_bf16_rn(det_val(700000 + i));
            h_w32[i] = host_bf16_to_f32(h_w16[i]);
        }
        for (size_t i = 0; i < h_wdead.size(); ++i) h_wdead[i] = det_val(800000 + i);
        for (size_t i = 0; i < h_wq.size(); ++i) h_wq[i] = det_val(850000 + i);
        std::vector<int32_t> h_ws((size_t) (nw_q * kStepCount));
        for (int64_t q = 0; q < nw_q; ++q) qsa_step_fill(h_ws.data() + q * kStepCount, 400 + q, sw);

        float *d_w32 = nullptr, *d_w16 = nullptr, *d_wd = nullptr, *d_wq = nullptr, *d_ws32 = nullptr, *d_ws16 = nullptr;
        int32_t* d_wst = nullptr;
        CHECK(cudaMalloc(&d_w32, h_w32.size() * 4) == cudaSuccess);
        CHECK(cudaMalloc(&d_w16, h_w16.size() * 2) == cudaSuccess);
        CHECK(cudaMalloc(&d_wd, h_wdead.size() * 4) == cudaSuccess);
        CHECK(cudaMalloc(&d_wq, h_wq.size() * 4) == cudaSuccess);
        CHECK(cudaMalloc(&d_wst, h_ws.size() * 4) == cudaSuccess);
        CHECK(cudaMalloc(&d_ws32, (size_t) (nw_q * nw_blocks) * 4) == cudaSuccess);
        CHECK(cudaMalloc(&d_ws16, (size_t) (nw_q * nw_blocks) * 4) == cudaSuccess);
        CHECK(cudaMemcpy(d_w32, h_w32.data(), h_w32.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_w16, h_w16.data(), h_w16.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_wd, h_wdead.data(), h_wdead.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_wq, h_wq.data(), h_wq.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_wst, h_ws.data(), h_ws.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);

        qsa_block_scores_wide(d_w32, nw_stride, d_wd, d_wq, d_wst, nw_q, nw_blocks, sw, d_ws32, stream, 110, false);
        qsa_block_scores_wide(d_w16, nw_stride, d_wd, d_wq, d_wst, nw_q, nw_blocks, sw, d_ws16, stream, 110, true);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        std::vector<float> o32((size_t) (nw_q * nw_blocks)), o16((size_t) (nw_q * nw_blocks));
        CHECK(cudaMemcpy(o32.data(), d_ws32, o32.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(o16.data(), d_ws16, o16.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        int wdiffs = 0;
        for (int64_t q = 0; q < nw_q; ++q)
            for (int64_t b = 0; b <= h_ws[(size_t) (q * kStepCount + kStepNBid)]; ++b)
                if (std::memcmp(&o32[(size_t) (q * nw_blocks + b)], &o16[(size_t) (q * nw_blocks + b)], 4) != 0) ++wdiffs;
        CHECK(wdiffs == 0);
        cudaFree(d_w32); cudaFree(d_w16); cudaFree(d_wd); cudaFree(d_wq); cudaFree(d_wst); cudaFree(d_ws32); cudaFree(d_ws16);
    }

    st_f32.free(); st_bf16.free(); st_f32_one.free(); st_bf16_one.free();
    cudaFree(d_raw); cudaFree(d_gamma); cudaFree(d_pos);
    cudaFree(d_q); cudaFree(d_steps); cudaFree(d_sc32); cudaFree(d_sc16); cudaFree(d_ids32); cudaFree(d_ids16);
    cudaStreamDestroy(stream);
}

// 3 & 4. QsaState + conversation_snapshot (+32 format bit & -50% pooled size) + DirectArenaPark/Resume (strict=true).
void test_snapshot_and_direct_arena() {
    ModelGeometry g{};
    g.n_layers = 4;
    g.qsa_interval = 4;
    g.n_head = 24;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.n_rot = 64;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.idx_block = 4;
    g.idx_top_k = 2048;

    const int64_t max_cells = 32768;   // > 20480 min resident -> kv_mode == 1
    qsa_set_kv_int8(true);
    qsa_set_kv_resident(20480);
    qsa_set_kv_elastic(8192);
    qsa_set_kv_lazy(false);
    qsa_set_kv_group(nullptr);

    // Default auto in kv_mode == 1 on sm_80+ must enable BF16 idx_pooled!
    qsa_set_idx_pooled_bf16(-1);
    CHECK(qsa_idx_pooled_bf16_enabled(1));
    CHECK(!qsa_idx_pooled_bf16_enabled(2));

    // Allocate BF16 QsaState (kv_mode == 1, elastic) and FP32 QsaState for format comparison.
    qsa_set_idx_pooled_bf16(1);
    const uint64_t b16_sz = qsa_state_bytes(g, max_cells, true);
    void* buf16 = nullptr;
    CHECK(cudaMalloc(&buf16, b16_sz) == cudaSuccess);
    QsaState st16{};
    CHECK(qsa_state_init(g, max_cells, buf16, st16) > 0);
    CHECK(st16.kv_mode == 1 && st16.idx_pooled_bf16);

    qsa_set_idx_pooled_bf16(0);
    const uint64_t b32_sz = qsa_state_bytes(g, max_cells, true);
    void* buf32 = nullptr;
    CHECK(cudaMalloc(&buf32, b32_sz) == cudaSuccess);
    QsaState st32{};
    CHECK(qsa_state_init(g, max_cells, buf32, st32) > 0);
    CHECK(st32.kv_mode == 1 && !st32.idx_pooled_bf16);
    qsa_set_idx_pooled_bf16(-1);

    // Fill BF16 state (4400 tokens -> 4 sealed extents of 1024 + 304 tail)
    const int64_t T1 = 4400;
    const int64_t pooled_rows = T1 / 4 + 1;
    std::vector<uint16_t> h_p16((size_t) (pooled_rows * g.idx_key_dim));
    for (size_t i = 0; i < h_p16.size(); ++i) h_p16[i] = host_f32_to_bf16_rn(det_val(300000 + i));
    CHECK(cudaMemcpy(st16.idx_pooled, h_p16.data(), h_p16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    const size_t k_bytes = (size_t) T1 * (size_t) g.n_head_kv * (size_t) g.head_dim;
    const size_t sc_bytes = (size_t) T1 * (size_t) g.n_head_kv * (size_t) (g.head_dim / 64) * 2u;
    for (size_t i = 0; i < k_bytes; ++i) {
        st16.host.k_q[i] = (int8_t) ((i * 7 + 13) & 0x7F);
        st16.host.v_q[i] = (int8_t) ((i * 11 + 5) & 0x7F);
    }
    for (size_t i = 0; i < sc_bytes / 2; ++i) {
        st16.host.k_scale[i] = (uint16_t) (0x3C00u + (i & 0xFFu));
        st16.host.v_scale[i] = (uint16_t) (0x3800u + (i & 0xFFu));
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    // Check conversation_kv_save / restore / format bit +32 / mismatch rejection
    ConversationKv img16{};
    std::string err;
    CHECK(conversation_kv_save(img16, st16, g, T1, true, err));
    CHECK((img16.format & 32) != 0);
    CHECK(img16.pooled.size() == (size_t) pooled_rows * (size_t) g.idx_key_dim * sizeof(uint16_t));
    // Must refuse restoring BF16 snapshot into FP32 state!
    CHECK(!conversation_kv_validate(img16, st32, g, T1, true, err));
    // Zero st16 pooled & host, restore & verify bitwise
    CHECK(cudaMemset(st16.idx_pooled, 0, h_p16.size() * sizeof(uint16_t)) == cudaSuccess);
    std::memset(st16.host.k_q, 0, k_bytes);
    CHECK(conversation_kv_restore(img16, st16, g, T1, true, err));
    uint64_t fp = 0;
    CHECK(conversation_kv_verify(img16, st16, g, T1, true, fp, err));

    // DirectArenaPark / DirectArenaResume (strict=true, E=1024, ib=4, rate_row=256 B -> 65536 B = 16 * 4096 B!)
    const std::string dir = basalt::platform::temp_dir() + "/basalt_qsa_idx_bf16_test_" +
                            std::to_string(basalt::platform::process_id());
    remove_dir(dir);
    std::vector<int32_t> ids((size_t) T1);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (1000 + i * 3);

    auto make_desc = [&](int64_t upto) {
        ConversationStore::DirectKvLayer dl{};
        dl.format = 1 + 32;   // INT8 + BF16 idx_pooled
        dl.cells = ((upto + 3) / 4) * 4;
        dl.heads = g.n_head_kv;
        dl.head_dim = g.head_dim;
        dl.page_size = 4;
        dl.pooled_rows = upto / 4 + 1;
        dl.idx_dim = g.idx_key_dim;
        dl.rate_cell[0] = (uint64_t) g.n_head_kv * (uint64_t) g.head_dim;
        dl.rate_cell[1] = (uint64_t) g.n_head_kv * (uint64_t) g.head_dim;
        dl.rate_cell[2] = (uint64_t) g.n_head_kv * (uint64_t) (g.head_dim / 64) * 2u;
        dl.rate_cell[3] = (uint64_t) g.n_head_kv * (uint64_t) (g.head_dim / 64) * 2u;
        dl.rate_row = (uint64_t) g.idx_key_dim * sizeof(uint16_t);
        dl.host_ptr[0] = st16.host.k_q;
        dl.host_ptr[1] = st16.host.v_q;
        dl.host_ptr[2] = st16.host.k_scale;
        dl.host_ptr[3] = st16.host.v_scale;
        return dl;
    };

    std::string bka_path;
    std::vector<uint64_t> ekeys1;
    {
        ConversationStore store;
        store.set_row_cells(4);
        ConversationStore::ArenaConfig cfg;
        cfg.path = dir;
        cfg.arena_bytes = 128ull << 20;
        cfg.unit_bytes = 8ull << 20;
        cfg.extent_cells = 1024;
        cfg.max_bytes_per_day = 0;
        cfg.strict = true;
        CHECK(store.open_arena(cfg, 88851ull, err));
        bka_path = store.arena_path();

        ConversationStore::DirectArenaPark req;
        req.cvec = true;
        req.live.ids = ids;
        req.live.source = ConversationCheckpoint::kTurnEnd;
        req.live.state_a.assign(16384, 0x5A);
        req.checkpoints = {req.live};
        req.layers = {make_desc(T1)};
        req.read_pooled = [&](size_t, int64_t r0, int64_t rc, uint8_t* dst, std::string& ce) -> bool {
            const cudaError_t e = cudaMemcpy(dst, reinterpret_cast<const uint16_t*>(st16.idx_pooled) + r0 * g.idx_key_dim,
                                             (size_t) (rc * g.idx_key_dim) * sizeof(uint16_t), cudaMemcpyDeviceToHost);
            if (e != cudaSuccess) { ce = cudaGetErrorString(e); return false; }
            return true;
        };
        CHECK(store.put_arena_direct(std::move(req), &ekeys1, err));
        CHECK(ekeys1.size() == 4);

        // Second park with clean_ekeys must skip all 4 sealed extents!
        ConversationStore::DirectArenaPark req2;
        req2.cvec = true;
        req2.live.ids = ids;
        req2.live.source = ConversationCheckpoint::kTurnEnd;
        req2.live.state_a.assign(16384, 0x5A);
        req2.checkpoints = {req2.live};
        req2.layers = {make_desc(T1)};
        req2.clean_ekeys = &ekeys1;
        req2.read_pooled = [&](size_t, int64_t r0, int64_t rc, uint8_t* dst, std::string& ce) -> bool {
            const cudaError_t e = cudaMemcpy(dst, reinterpret_cast<const uint16_t*>(st16.idx_pooled) + r0 * g.idx_key_dim,
                                             (size_t) (rc * g.idx_key_dim) * sizeof(uint16_t), cudaMemcpyDeviceToHost);
            if (e != cudaSuccess) { ce = cudaGetErrorString(e); return false; }
            return true;
        };
        std::vector<uint64_t> ekeys2;
        const uint64_t w_before = store.arena_stats().written_extent;
        CHECK(store.put_arena_direct(std::move(req2), &ekeys2, err));
        CHECK(store.arena_stats().written_extent == w_before);
        CHECK(store.arena_stats().clean_skips == 4);
    }

    // Zero device pooled & host K/V, then zero-copy PREADV resume!
    CHECK(cudaMemset(st16.idx_pooled, 0, h_p16.size() * sizeof(uint16_t)) == cudaSuccess);
    std::memset(st16.host.k_q, 0, k_bytes);
    std::memset(st16.host.v_q, 0, k_bytes);
    {
        ConversationStore store;
        store.set_row_cells(4);
        ConversationStore::ArenaConfig cfg;
        cfg.path = bka_path;
        cfg.arena_bytes = 0;
        cfg.unit_bytes = 8ull << 20;
        cfg.extent_cells = 1024;
        cfg.strict = true;
        CHECK(store.open_arena(cfg, 88851ull, err));
        std::vector<int32_t> prompt = ids;
        prompt.push_back(-1);
        const auto m = store.best(prompt.data(), prompt.size(), {}, true);
        CHECK(m.tokens == T1);

        ConversationStore::DirectArenaResume res;
        res.prepare = [&](int64_t pos, const ConversationCheckpoint&, const ConversationCheckpoint*,
                          const std::vector<ConversationStore::DirectKvLayer>& meta,
                          std::vector<ConversationStore::DirectKvLayer>& targets, std::string&) {
            CHECK(meta.size() == 1 && (meta[0].format & 32) != 0 && meta[0].rate_row == (uint64_t) g.idx_key_dim * 2u);
            targets = {make_desc(pos)};
            return true;
        };
        res.write_pooled = [&](size_t, int64_t r0, int64_t rc, const uint8_t* src, std::string& ce) -> bool {
            const cudaError_t e = cudaMemcpy(reinterpret_cast<uint16_t*>(st16.idx_pooled) + r0 * g.idx_key_dim, src,
                                             (size_t) (rc * g.idx_key_dim) * sizeof(uint16_t), cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { ce = cudaGetErrorString(e); return false; }
            return true;
        };
        CHECK(store.load_arena_direct(m, res, err));
        CHECK(res.zero_copy_extents == 4);
        CHECK(res.loaded_ekeys == ekeys1);
    }

    // Verify restored BF16 idx_pooled & host K/V match original bit-for-bit!
    uint64_t fp2 = 0;
    CHECK(conversation_kv_verify(img16, st16, g, T1, true, fp2, err));
    CHECK(fp2 == fp);

    remove_dir(dir);
    qsa_state_release(st16);
    qsa_state_release(st32);
    cudaFree(buf16);
    cudaFree(buf32);
    qsa_set_kv_elastic(0);
    qsa_set_kv_resident(0);
    qsa_set_kv_int8(false);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::fprintf(stderr, "qsa_idx_bf16_test: no CUDA device\n");
        return 77;
    }
    test_writers_and_scorers();
    test_snapshot_and_direct_arena();
    if (g_failures > 0) {
        std::fprintf(stderr, "qsa_idx_bf16_test: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("qsa_idx_bf16_test: PASSED\n");
    return 0;
}
