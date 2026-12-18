#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/kv_host_arena.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_two_pass.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <exception>
#include <string>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::qsa(const core::LayerView& v) {
    // ======================= QSA =======================
    const core::QsaState& st = ss.qsa_states[qsa_index];
    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                          *wik = need(v, "indexer.k_proj.weight", err),
                          *wiq = need(v, "indexer.q_proj.weight", err),
                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                          *wiqn = need(v, "indexer.q_norm.weight", err),
                          *wikn = need(v, "indexer.k_norm.weight", err);
    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
    // the indexer's products read the int8 copies the first product's plane holds, or are BF16 matrices of their own
    const bool idx_i8 = wiq->i8 != nullptr && wik->i8 != nullptr;
    auto indexer_bf16 = [&]() {
        return bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err) &&
               bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err);
    };
    prof.mark(m.cs, kProfQsaProj);
    if (m.qsa_bf16) {
        // q_full, K and V leave the product as BF16 rows; the indexer's two products reuse the plane the first one
        // filled and stay FP32 (their rows are small)
        const bool qkv_ok = dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T,
                                       {{"attn_q.weight", wq, m.Qfb}, {"attn_k.weight", wk, m.Kb}, {"attn_v.weight", wv, m.Vb}},
                                       err, i8::Epilogue::StoreBF16);
        if (!qkv_ok || !(idx_i8 ? dense_proj(m.gemm, false, v, nullptr, T, {{"indexer.q_proj.weight", wiq, m.q_idx},
                                                                             {"indexer.k_proj.weight", wik, m.idx_raw}}, err)
                                 : indexer_bf16()))
            return false;
        prof.mark(m.cs, kProfQsaAttn);
        if (!st.kv_k8v5)
            norm_rope(m.Kb, 512, 256, m.Kb, 512, 256, (const float*) wkn->data, T, 2, 256, EPS, p0,
                      basalt::kernels::rope_scaling(), m.cs);
    } else {
        if (idx_i8) {
            if (!dense_proj(m.gemm, false, v, m.mixed_h, T,
                            {{"attn_q.weight", wq, m.Qf}, {"attn_k.weight", wk, m.Kc}, {"attn_v.weight", wv, m.Vc},
                             {"indexer.q_proj.weight", wiq, m.q_idx}, {"indexer.k_proj.weight", wik, m.idx_raw}}, err))
                return false;
        } else if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T,
                               {{"attn_q.weight", wq, m.Qf}, {"attn_k.weight", wk, m.Kc}, {"attn_v.weight", wv, m.Vc}}, err) ||
                   !indexer_bf16()) {
            return false;
        }
        prof.mark(m.cs, kProfQsaAttn);
        norm_rope(m.Kc, 512, 256, m.Kc, 512, 256, (const float*) wkn->data, T, 2, 256, EPS, p0,
                  basalt::kernels::rope_scaling(), m.cs);
    }
    // KV streaming: this layer's cells [0, p0) come in from the host copy to the staging pool, and the
    // chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident blocks.
    // With double-buffered lookahead active, m.copy has already streamed [0, p0) into m.stage[stage_buf]
    // during the preceding GDN layers; m.cs only waits on kv_stage_filled[stage_buf].
    const bool staged = st.kv_mode == 1;
    const int local_q = (int) (qsa_index - m.kv_la.qsa_base);
    const bool la_here = staged && m.kv_la.active && local_q >= 0 && local_q < (int) m.kv_la.layer_buf.size() &&
                         m.kv_la.layer_buf[(size_t) local_q] >= 0;
    const int stage_buf = la_here ? m.kv_la.layer_buf[(size_t) local_q] : 0;
    basalt::kernels::KvHostPools& cur_stage = m.stage[stage_buf];
    if (staged) {
        if (p0 + T > m.stage_cells) {
            err = "prefill: KV staging pool (" + std::to_string(m.stage_cells) +
                  " cells) is too small for prompt end " + std::to_string(p0 + T);
            return false;
        }
        if (la_here) {
            if (threaded_issue) {
                const int want_filled = m.kv_la.layer_ord[(size_t) local_q] + 1;
                while (m.a_kv_filled.load(std::memory_order_acquire) < want_filled) {
                    if (a_stop.load(std::memory_order_acquire)) {
                        err = "prefill: KV lookahead transfer stopped early";
                        return false;
                    }
                    std::this_thread::yield();
                }
            }
            if (timing) timing->kv.need(m.cs, (size_t) m.kv_la.layer_ord[(size_t) local_q]);
            if (cudaStreamWaitEvent(m.cs, m.kv_stage_filled[stage_buf], 0) != cudaSuccess) {
                err = std::string("prefill: KV lookahead wait failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        } else if (p0 > 0) {
            const auto blocks = (p0 + s.page_size - 1) / s.page_size;
            const auto fmt = core::qsa_kv_format(st);
            if (timing) {
                auto& copy = timing->work.emplace_back(m.cs, blocks * basalt::kernels::kv_block_bytes(s, fmt), -1, true);
                copy.history = true;
            }
            basalt::kernels::kv_stage_from_host(pools_of(cur_stage, m.ident_table), st.host, fmt, blocks, s, m.cs,
                                                st.host_arena != nullptr ? st.host_arena->chunk_pages() : 0);
            if (timing) timing->work.back().end.record(m.cs);
        }
    }
    // The append kernels write the host mirror directly. This measures
    // service including packing rather than a separate DMA operation.
    const bool mirror = timing && st.host.present() && !st.kv_hybrid;
    if (mirror) {
        const auto page = basalt::kernels::kv_block_bytes(s, core::qsa_kv_format(st));
        timing->work.emplace_back(m.cs, T * (page / s.page_size), -1, true);
    }
    const basalt::kernels::KvHostPools* host_w = &st.host;
    if (m.qsa_bf16) {   // INT8 / FP16 KV, or fused norm + RoPE + FWHT + K8V5 append
        if (st.kv_k8v5) {
            if (!norm_rope_fwht_append_k8v5_bf16(m.Kb, 512, 256, m.Vb, 512, 256, (const float*) wkn->data, T, 2, 256,
                                                 EPS, p0, basalt::kernels::rope_scaling(), st.page_table, s.page_size,
                                                 st.k_q80, st.v_q51, m.cs, host_w, staged ? &cur_stage : nullptr)) {
                err = "prefill: " + v.name("attn_k.weight") + ": fused k8v5 BF16 norm/rope/append did not run";
                return false;
            }
        } else {
            kv_append(m.Kb, m.Vb, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                      host_w, staged ? &cur_stage : nullptr);
        }
    } else if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
        basalt::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                  st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs, nullptr,   // mode 0: no host mirror
                  staged ? &cur_stage : nullptr);
        basalt::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, m.cs,
                                      nullptr, staged ? &cur_stage : nullptr);
    } else {
        if (st.kv_rot) {   // rotated K and V (kv_q4.hpp), the queries below too, the output back
            basalt::kernels::fwht256_inplace_cuda(m.Kc, T * 2, m.cs);
            basalt::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
        }
        if (st.kv_k8v5)
            basalt::kernels::kv_append_k8v5(st.k_q80, st.v_q51, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                            st.host.k_q80, st.host.v_q51,
                                            staged ? cur_stage.k_q80 : nullptr, staged ? cur_stage.v_q51 : nullptr);
        else if (st.kv_q4)
            basalt::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                          host_w, staged ? &cur_stage : nullptr, st.kv_fp4);
        else
            kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                      host_w, staged ? &cur_stage : nullptr);
    }
    if (mirror) timing->work.back().end.record(m.cs);
    // q from q_full's q halves, normed and rotated (and FWHT-rotated when K8V5 BF16)
    if (m.qsa_bf16) {
        if (st.kv_k8v5) {
            if (!norm_rope_fwht_q_bf16(m.Qfb, NH * 512, 512, m.qb, ZV, 256, (const float*) wqn->data, T, NH, 256, EPS,
                                       p0, basalt::kernels::rope_scaling(), m.cs)) {
                err = "prefill: " + v.name("attn_q.weight") + ": fused k8v5 BF16 Q norm/rope/fwht did not run";
                return false;
            }
        } else {
            norm_rope(m.Qfb, NH * 512, 512, m.qb, ZV, 256, (const float*) wqn->data, T, NH, 256, EPS, p0,
                      basalt::kernels::rope_scaling(), m.cs);
        }
    } else {
        norm_rope(m.Qf, NH * 512, 512, m.q, ZV, 256, (const float*) wqn->data, T, NH, 256, EPS, p0,
                  basalt::kernels::rope_scaling(), m.cs);
        if (st.kv_rot) basalt::kernels::fwht256_inplace_cuda(m.q, T * NH, m.cs);
    }
    norm_rope(m.q_idx, IDXQ, IDXD, m.q_idx, IDXQ, IDXD, (const float*) wiqn->data, T, 4, IDXD, EPS, p0,
              basalt::kernels::rope_scaling(), m.cs);
    // the indexer appends, token by token; then scores + selection for many queries at once:
    // a query reads completed blocks (final once completed) and `dead` for its own tail block
    const basalt::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_pooled_stride,
                                                st.idx_block_pos, st.idx_pooled_bf16};
    // the chunk's appends in three launches instead of one per token (the same end state:
    // the queries below read it only after the whole chunk is appended).
    try {
        basalt::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                         EPS, ib, s, st.max_cells,
                                                         basalt::kernels::rope_scaling(), m.cs);
    } catch (const std::exception& e) {
        // which state this ran on, so a call that names the wrong one says so: the layer, its QSA ordinal, the
        // session's layer range and cells, and the state's own cells.
        err = std::string("prefill indexer: layer ") + std::to_string(v.layer()) + " (state " +
              std::to_string(qsa_index) + " of session [" + std::to_string(ss.layer_lo) + ", " +
              std::to_string(ss.layer_hi) + ") cells " + std::to_string(ss.max_cells) + ", states " +
              std::to_string(ss.qsa_ord0) + " +" + std::to_string(ss.qsa_alloc) + ", state cells " +
              std::to_string(st.max_cells) + "): " + e.what();
        return false;
    }
    // A call whose last query has two_pass::kMinBlocks blocks or more takes the two-pass scores (qsa_two_pass.hpp):
    // qsa_block_topk returns the cells it returns from the 3xTF32 row.  Its scratch is m.attn, which the attention below
    // writes and nothing reads before; the key norms are this layer's and chunk's (the appends above are complete).
    // --exp qsa_select_3x=1 scores every call in 3xTF32; --exp qsa_two_pass_check=1 compares each two-pass call with
    // the 3xTF32 scores and ids of the same queries (the counts are logged at the prompt's end).
    namespace tp = basalt::kernels::two_pass;
    static const bool tp_off = basalt::core::exp_flag("qsa_select_3x", 0) != 0;
    static const bool tp_check = !tp_off && basalt::core::exp_flag("qsa_two_pass_check", 0) != 0;
    const uint64_t tp_bytes = m.attn_bytes;
    const int64_t tp_nbid = (int64_t) m.steps_host[(size_t) ((T - 1) * basalt::kernels::kStepCount +
                                                             basalt::kernels::kStepNBid)];
    // the two-pass keys are prepared once, for a card where the BF16 scorer declines
    bool tp_ok = false, tp_tried = false;
    // The BF16 scorer's rows are as wide as the chunk's last query reaches, not as wide as the longest context the start
    // allows: the scores scratch (sel_batch rows of max_blocks) holds proportionally more queries a call, so a short
    // context scores and selects wide windows (full grids, few launches) where a long one keeps its rows.  Every
    // kernel takes the row stride as a parameter and writes only below the query's own block count: the ids do not change.
    int64_t sel_win = m.sel_batch, sel_stride = m.max_blocks;
    if (basalt::kernels::qsa_block_scores_bf16_ready(s)) {
        const int64_t cols = std::min<int64_t>(m.max_blocks, (tp_nbid + 2 + 63) / 64 * 64);
        // a window's scores stay in the L2 between the scorer and the select (96 MB on the 5090)
        constexpr int64_t kWindowScoreBytes = 24ll << 20;
        const int64_t rows = std::min((m.sel_batch * m.max_blocks) / cols, kWindowScoreBytes / (cols * 4)) / 256 * 256;
        if (rows > m.sel_batch) {
            sel_win = std::min<int64_t>(rows, 4096);
            sel_stride = cols;
        }
    }
    for (int64_t t0 = 0; t0 < T; t0 += sel_win) {
        const int64_t nb = std::min(sel_win, T - t0);
        const int32_t* steps0 = m.steps_dev + t0 * basalt::kernels::kStepCount;
        // the grid reaches the batch's last query's n_bid (they rise with the position)
        const int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * basalt::kernels::kStepCount +
                                                                basalt::kernels::kStepNBid)] + 1;
        // the scores in BF16 MMA (NInfer's indexer scorer); a card without tensor cores keeps the FP32 scorers
        const bool bf_call = basalt::kernels::qsa_block_scores_bf16(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + t0 * IDXQ,
                                                                    steps0, nb, sel_stride, s, m.sel_scores, m.cs,
                                                                    active, false, st.idx_pooled_bf16);
        if (!bf_call && !tp_tried) {
            tp_tried = true;
            tp_ok = !tp_off && IDXD == 128 && tp_nbid + 1 >= tp::kMinBlocks &&
                    basalt::kernels::qsa_two_pass_keys(st.idx_pooled, st.idx_pooled_stride, tp_nbid, m.sel_batch, sel_stride, m.attn,
                                                       tp_bytes, m.cs, st.idx_pooled_bf16);
        }
        const bool tp_call = !bf_call && tp_ok && active >= tp::kMinBlocks &&
                             basalt::kernels::qsa_block_scores_two_pass(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + t0 * IDXQ,
                                                                        steps0, nb, m.sel_batch, sel_stride, s,
                                                                        m.sel_scores, m.attn, tp_bytes, m.cs, active,
                                                                        st.idx_pooled_bf16);
        // the scores on tensor cores (3xTF32: FP32-level, not bitwise)
        if (!bf_call && !tp_call && !basalt::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + t0 * IDXQ,
                                                                         steps0, nb, sel_stride, s, m.sel_scores,
                                                                         m.cs, active, st.idx_pooled_bf16))
            basalt::kernels::qsa_block_scores(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + t0 * IDXQ, steps0, nb,
                                              sel_stride, s, m.sel_scores, m.cs, active, false, st.idx_pooled_bf16);
        // the partitioned radix select (NInfer's) where m.attn is free (not the two-pass scores' scratch); the same ids
        if (!(bf_call && basalt::kernels::qsa_block_topk_part(m.sel_scores, steps0, nb, sel_stride, m.cap, s,
                                                              m.sel_ids + t0 * m.cap, m.attn, tp_bytes, m.cs, active)))
            basalt::kernels::qsa_block_topk(m.sel_scores, steps0, nb, sel_stride, m.cap, s,
                                            m.sel_ids + t0 * m.cap, m.cs, active);
        if (tp_call && tp_check) {
            // this stage's own buffers, on its own card (a layer split runs one Prefill per card), freed with m.owned
            if (m.tp_ref_sc == nullptr) {
                float* sc = nullptr;
                int32_t* ids = nullptr;
                const bool ok =
                    cudaMalloc((void**) &sc, (size_t) m.sel_batch * (size_t) m.max_blocks * sizeof(float)) == cudaSuccess &&
                    cudaMalloc((void**) &ids, (size_t) m.sel_batch * (size_t) m.cap * sizeof(int32_t)) == cudaSuccess;
                if (sc) m.owned.push_back(sc);
                if (ids) m.owned.push_back(ids);
                if (!ok) {
                    err = "qsa_two_pass_check: no room for its buffers";
                    return false;
                }
                m.tp_ref_sc = sc;
                m.tp_ref_ids = ids;
            }
            float* const ref_sc = m.tp_ref_sc;
            int32_t* const ref_ids = m.tp_ref_ids;
            if (!basalt::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + t0 * IDXQ, steps0, nb,
                                                      m.max_blocks, s, ref_sc, m.cs, active, st.idx_pooled_bf16)) {
                err = "qsa_two_pass_check: the tensor-core scorer did not run";
                return false;
            }
            basalt::kernels::qsa_block_topk(ref_sc, steps0, nb, m.max_blocks, m.cap, s, ref_ids, m.cs, active);
            if (!basalt::kernels::qsa_two_pass_check(m.sel_scores, m.sel_ids + t0 * m.cap, ref_sc, ref_ids, steps0, nb,
                                                     m.sel_batch, m.max_blocks, m.cap, m.attn, m.cs)) {
                static std::atomic<bool> said{false};
                if (!said.exchange(true))
                    basalt::log::warn("basalt prefill", "qsa_two_pass_check: %lld blocks are too many to check",
                                      (long long) m.max_blocks);
            }
        }
    }
    // debugging aid: BASALT_QSA_DUMP=path appends each chunk's selection (qsa layer, p0, T, cap, then T x cap ids) for a
    // comparison against another implementation's selected cells
    if (const char* dump = std::getenv("BASALT_QSA_DUMP")) {
        std::vector<int32_t> ids((size_t) (T * m.cap));
        cudaStreamSynchronize((cudaStream_t) m.cs);
        if (cudaMemcpy(ids.data(), m.sel_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess) {
            if (FILE* f = std::fopen(dump, "ab")) {
                const int64_t head[4] = {(int64_t) qsa_index, p0, (int64_t) T, (int64_t) m.cap};
                std::fwrite(head, sizeof head, 1, f);
                std::fwrite(ids.data(), sizeof(int32_t), ids.size(), f);
                std::fclose(f);
            }
        }
    }
    basalt::kernels::QsaAttnPools pools = staged ? pools_of(cur_stage, m.ident_table)
                                                 : core::qsa_attn_pools(st);
    pools.kv_fp4 = st.kv_fp4;
    // the whole chunk on tensor cores, one block per (query, KV head), FP32-level
    // accuracy but not bitwise (qsa_prompt_attn.hpp). Q4_0 KV (or a shape it does not take): the
    // decode kernel, 32 queries at a time (K8V4 runs the tensor kernel's mode 3: INT8 K,
    // V dequantized from its q4_0 blocks to fp16 at gather)
    // INT8 / FP16 KV without the rotation: the gate runs in the attention kernel's epilogue
    // 16 query heads (Qwen4-35B-A3B, Qwen4-MoE): the block-union kernel, its unions in m.attn (free on the gated path)
    // the union path's epilogue also writes the o-projection's int8 activations into the bound plane
    void* plane = !g.native_dense ? m.gemm.i8_plane() : nullptr;
    if (m.qsa_bf16 && (!basalt::kernels::qsa_prompt_attn_union_bf16(
                                               m.qb, pools, m.sel_ids, m.steps_dev, m.cap, s, m.Qfb, m.attn_h, T, m.attn,
                                               tp_bytes, m.cs, (int8_t*) plane,
                                               plane != nullptr ? i8::plane_scales(plane, T, ZV) : nullptr))) {
        err = "prefill: " + v.name("attn_output.weight") + ": the union attention did not run on the BF16 rows";
        return false;
    }
    const bool rows_i8 = (m.qsa_bf16 && plane != nullptr) || (!m.qsa_bf16 && !st.kv_rot && !st.kv_hybrid && plane != nullptr &&
                         basalt::kernels::qsa_prompt_attn_union(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, nullptr,
                                                                m.Qf, m.attn_h, T, m.attn, tp_bytes, m.cs,
                                                                (int8_t*) plane, i8::plane_scales(plane, T, ZV)));
    const bool gated = m.qsa_bf16 || rows_i8 ||
                       (!st.kv_rot && !st.kv_hybrid &&
                        (basalt::kernels::qsa_prompt_attn_union(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, nullptr,
                                                                m.Qf, m.attn_h, T, m.attn, tp_bytes, m.cs) ||
                         basalt::kernels::qsa_prompt_attn_gated(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.Qf,
                                                               m.attn_h, T, m.cs)));
    if (!gated) {
        if (!basalt::kernels::qsa_prompt_attn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.attn, T, m.cs))
            for (int64_t t0 = 0; t0 < T; t0 += m.attn_batch) {
                const int64_t nb = std::min(m.attn_batch, T - t0);
                basalt::kernels::qsa_decode_attn_batch(m.q + t0 * ZV, pools, m.sel_ids + t0 * m.cap,
                                                       m.steps_dev + t0 * basalt::kernels::kStepCount, m.cap,
                                                       s, m.attn_scratch, m.attn + t0 * ZV, nb, m.cs);
            }
        if (st.kv_rot || st.kv_hybrid) basalt::kernels::fwht256_inplace_cuda(m.attn, T * NH, m.cs);
        gate_attn(m.attn, m.Qf, m.attn_h, T, m.cs);
    }
    if (staged) {
        if (!m.ensure_kv_stage_events()) {
            err = "prefill: could not create KV staging events";
            return false;
        }
        if (cudaEventRecord(m.kv_stage_used[stage_buf], m.cs) != cudaSuccess) {
            err = std::string("prefill: KV staging release event failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        m.kv_stage_used_live[stage_buf] = true;
        if (la_here) {
            if (threaded_issue) (void) cudaStreamQuery(m.cs);
            m.a_kv_done.store(m.kv_la.layer_ord[(size_t) local_q] + 1, std::memory_order_release);
        }
    }
    prof.mark(m.cs, kProfQsaOut);
    // the o-projection: from the plane the attention filled (rows_i8), else from its FP16 rows
    if (!dense_proj(m.gemm, g.native_dense, v, rows_i8 ? nullptr : m.attn_h, T, {{"attn_output.weight", wo, m.bo}}, err,
                    i8::Epilogue::StoreBF16))
        return false;
    ++qsa_index;
    return true;
}

void log_two_pass_counts(cudaStream_t cs) {
    namespace tp = basalt::kernels::two_pass;
    unsigned long long c[tp::kStatCount] = {};
    if (!basalt::kernels::qsa_two_pass_stats(c, true, cs) || c[tp::kStCalls] == 0) return;
    const unsigned long long sparse = c[tp::kStQueries], kept = sparse - c[tp::kStFull];
    basalt::log::info("basalt prefill", "two-pass QSA select: %llu calls, %llu queries (%llu blocks) in single-pass TF32, "
                      "%llu blocks again in 3xTF32 (%.1f a query, max %llu), %llu queries flagged (%llu 16-query tiles "
                      "in full), %llu selecting every cell; candidates %.0f a query (max %llu)",
                      c[tp::kStCalls], sparse, c[tp::kStBlocks], c[tp::kStBand],
                      kept ? (double) c[tp::kStBand] / (double) kept : 0.0, c[tp::kStBandMax], c[tp::kStFull],
                      c[tp::kStFullTiles], c[tp::kStIdentity], kept ? (double) c[tp::kStCand] / (double) kept : 0.0,
                      c[tp::kStCandMax]);
    if (c[tp::kChkQueries] == 0) return;
    const uint32_t rb = (uint32_t) c[tp::kChkRatioMax];
    float ratio = 0.0f;
    std::memcpy(&ratio, &rb, 4);
    basalt::log::info("basalt prefill", "two-pass check: %llu queries, %llu with ids not the 3xTF32 scorer's (%llu ids); "
                      "scored again: %llu of %llu blocks not the 3xTF32 score bit for bit; kept: %llu of %llu "
                      "single-pass scores outside the bound, the largest |S1 - S3| / bound %.4g",
                      c[tp::kChkQueries], c[tp::kChkIdQueries], c[tp::kChkIdEntries], c[tp::kChkRescoredDiff],
                      c[tp::kChkRescored], c[tp::kChkKeptOut], c[tp::kChkKept], (double) ratio);
}

}  // namespace basalt::prefill
