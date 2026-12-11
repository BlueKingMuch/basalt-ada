#include "common.hpp"
#include "basalt/core/diag.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/native_rope.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_mid.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"

namespace basalt::core {
using namespace verify_detail;

bool Verifier::WindowRecorder::qsa(int64_t l, const LayerView& v, bool read_q8) {
    using namespace basalt::kernels;
    const int n = T;
    float* xm = v_.mixed_;
    // ======================= QSA =======================
    const int64_t qi = qsa_idx[(size_t) l];
    const QsaState& st = ss.qsa_states[qi];
    const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                    *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                    *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                    *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                    *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
    if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
    if (!native_of(wq, v.name("attn_q.weight"), err) || !native_of(wk, v.name("attn_k.weight"), err) ||
        !native_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
        return false;
    auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
        native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, cs);
        native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), pos, cs);
    };
    float* idx_raw = v_.idx_raw_L_ + (size_t) qi * MT * ID;
    // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the window's rows each
    // - row-wise identical arithmetic
    const bool qb = n > 1 && (!st.kv_q4 || v_.batch_rec_);
    // the K norm + RoPE, the INT8 (or a resident FP16 / streamed K8V5 batch window's) appends, the tail snapshot and the
    // indexer appends of the group's rows in one launch, the same bits
    const bool fp16_batch = v_.batch_rec_ && !st.kv_int8 && !st.kv_rot && !st.kv_hybrid && !st.kv_k8v5 && !st.kv_q4 &&
                            st.kv_mode == 0;
    const bool k8v5_batch = v_.batch_rec_ && st.kv_k8v5 && st.kv_mode == 1;
    const bool fused_pre = (((st.kv_int8 || fp16_batch) && !st.kv_rot && !st.kv_hybrid && !st.kv_q4) || k8v5_batch) &&
                           qsa_dec_fused_supported(s);
    // Compact resident K/V (--kv k8v5, k8v4, q4_0, nvfp4) in the same prelude: rotation + block pack in one launch.
    const bool fused_q4 = !fused_pre && st.kv_mode == 0 &&
                          ((st.kv_q4 && st.kv_rot && st.host.k_q4 == nullptr) || st.kv_k8v5 || st.kv_hybrid) &&
                          qsa_dec_fused_supported(s);
    auto kv_post_args = [&] {
        QsaDecKvPost kp;
        kp.kcur = v_.kcur_; kp.vcur = v_.vcur_; kp.pos_k = pos_k;
        kp.k_norm = (const float*) wkn->data; kp.steps = v_.step_;
        kp.k_q = st.k_q; kp.v_q = st.v_q; kp.k_scale = st.k_scale; kp.v_scale = st.v_scale;
        if (st.kv_k8v5) { kp.k_q80 = st.k_q80; kp.v_q51 = st.v_q51; }
        else if (st.kv_hybrid) { kp.v_q4 = st.v_q4; kp.kv_fp4 = false; }
        else if (st.kv_q4) { kp.k_q4 = st.k_q4; kp.v_q4 = st.v_q4; kp.kv_fp4 = st.kv_fp4; }
        kp.k_pool = st.k_pool; kp.v_pool = st.v_pool;
        kp.page_table = st.page_table; kp.host = st.host;
        kp.idx_raw = idx_raw; kp.idx_k_norm = (const float*) wikn->data;
        kp.tail = st.idx_tail; kp.dead = st.idx_dead; kp.pooled = st.idx_pooled; kp.pooled_stride = (int) st.idx_pooled_stride; kp.block_pos = st.idx_block_pos;
        kp.tail_snap = v_.batch_rec_ ? v_.tail_snap_b_ : v_.tail_snap_ + (size_t) qi * TS;
        kp.max_cells = (int) st.max_cells; kp.eps = EPS; kp.pooled_bf16 = st.idx_pooled_bf16;
        return kp;
    };
    // a batch window's rows are different sequences: the per-slot pointers come from the layer's table
    const QsaSegTable seg_tab{v_.batch_rec_ ? v_.d_qslots_[(size_t) qi] : nullptr, v_.d_qrows_, v_.d_qsegs_, (int) n, (int) n};
    // Keep FP32 block scoring in decode by default so T>=5 speculative windows select the exact same top-k QSA blocks
    // as T=1..4 (BF16 rounding flips top-512 block ties and downstream MoE top-10 routing); opt-in via --exp qsa_dec_bf16=1.
    static const bool dec_bf16 = basalt::core::exp_flag("qsa_dec_bf16", 0) != 0;
    auto run_scores = [&](cudaStream_t stream) {
        if (v_.batch_rec_) {
            if (!(n >= 24 && dec_bf16 &&
                  qsa_block_scores_seg_bf16(seg_tab, v_.qidx_, v_.step_, n, v_.max_blocks_, s, v_.scores_, stream, true,
                                            st.idx_pooled_bf16)))
                qsa_block_scores_seg(seg_tab, v_.qidx_, v_.step_, n, v_.max_blocks_, s, v_.scores_, stream, true);
        } else {
            PdlScope pb(pdl);   // after the indexer query post
            if (!(n >= 5 && dec_bf16 &&
                  qsa_block_scores_bf16(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, v_.qidx_, v_.step_, n,
                                        v_.max_blocks_, s, v_.scores_, stream, -1, true, st.idx_pooled_bf16)))
                qsa_block_scores(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, v_.qidx_, v_.step_, n,
                                 v_.max_blocks_, s, v_.scores_, stream, -1, true, st.idx_pooled_bf16);
        }
    };
    auto run_topk = [&](cudaStream_t stream) {
        PdlScope pt(pdl);   // after the scores kernel
        if (!(v_.max_blocks_ > 33792 &&
              qsa_block_topk_part(v_.scores_, v_.step_, n, v_.max_blocks_, v_.cap_, s, v_.sel_, v_.attn_scratch_,
                                  (uint64_t) n * (uint64_t) v_.attn_scratch_floats_ * sizeof(float), stream, -1)))
            qsa_block_topk(v_.scores_, v_.step_, n, v_.max_blocks_, v_.cap_, s, v_.sel_, stream);
    };
    auto kv_post = [&](const QsaDecKvPost& a, cudaStream_t q) {
        if (v_.batch_rec_) qsa_dec_kv_post_seg(a, seg_tab, (int) n, s, rope_scaling(), st.kv_int8, q);
        else qsa_dec_kv_post(a, n, s, rope_scaling(), q);
    };
    auto q_post_args = [&] {
        QsaDecQPost qp;
        qp.q_full = v_.qfull_; qp.qcur = v_.qcur_; qp.pos_q = v_.pos_;
        qp.q_norm = (const float*) wqn->data; qp.q_idx = v_.qidx_; qp.pos_i = pos_i;
        qp.idx_q_norm = (const float*) wiqn->data; qp.eps = EPS;
        qp.rot = (fused_q4 && st.kv_rot) || k8v5_batch;   // k8v5 / q4_0 / nvfp4 store rotated keys; k8v4 keeps K unrotated
        return qp;
    };
    // K, V and the indexer key/query each on a branch of their own, beside the query (one row: the
    // multi-row GEMV is the one-row one)
    const bool qsaf_wide = ((fused_pre && (qb || n == 1)) || fused_q4) && v_.qs_[0] != nullptr;
    // the query projection's query rows first; its gate rows, which only the merge reads, beside the selection and the
    // attention chunks
    const bool qhalf = qsaf_wide && !v_.batch_rec_ && n <= 8 && N == 2560 &&
                       qsa_qproj_half_supported(wq->native_type, wq->native_data, (int) N, (int) (NH * 2 * HD));
    // The selection on branches of its own: the indexer key and its appends on one, the indexer query with its norm and
    // RoPE on another (before V, which only the attention waits for), then the scores and the top-k. They need neither
    // the query projection nor K/V, so they run beside them (the query projection takes the longest). The K/V appends
    // gate the attention chunks; all join before them.
    if (qsaf_wide) {
        {
            PdlScope ps(pdl);   // after the hc read
            if (!read_q8) native_quantize_q8_1(xm, v_.xq_, (int) N, n, cs);
        }
        cudaEventRecord(v_.qev_[0], cs);
        for (cudaStream_t q : v_.qs_) cudaStreamWaitEvent(q, v_.qev_[0], 0);
        auto launch_wq = [&] {
            PdlScope pq(pdl);   // after the q8_1 kernel
            if (qhalf)
                qsa_qproj_half(wq->native_type, wq->native_data, v_.xq_, v_.qfull_, (int) N, (int) (NH * 2 * HD), n, 0,
                               0, cs);
            else
                dense_proj(8, wq->native_type, wq->native_data, v_.xq_, v_.qfull_, (int) N, (int) (NH * 2 * HD), n, cs);
        };
        // --exp qsa_kv_after_q=1: K and V start after the query projection. Their GEMMs cannot share an SM with its
        // tiles; queued beside it they may hold back the selection's small kernels. The same bits.
        static const bool kv_after_q = basalt::core::exp_flag("qsa_kv_after_q", 0) != 0;
        if (kv_after_q) {
            launch_wq();
            cudaEventRecord(v_.qev_[0], cs);
        }
        {
            PdlScope pz(pdl, true);
            bf16_gemv_fp32_mmvf_multi(v_.mixed_, N, (const uint16_t*) wiq->data, v_.qidx_,
                                      IQ * ID, N, IQ * ID, n, v_.qs_[1]);
        }
        {
            QsaDecQPost qi2 = q_post_args();
            qi2.part = 2;
            qsa_dec_q_post(qi2, n, s, rope_scaling(), v_.qs_[1]);
        }
        cudaEventRecord(v_.qev_[4], v_.qs_[1]);
        if (kv_after_q) cudaStreamWaitEvent(v_.qs_[1], v_.qev_[0], 0);
        {
            PdlScope pz(pdl, true);
            dense_proj(32, wv->native_type, wv->native_data, v_.xq_, v_.vcur_, (int) N, (int) (NKV * HD),
                       n, v_.qs_[1]);
        }
        cudaEventRecord(v_.qev_[1], v_.qs_[1]);
        {
            PdlScope pz(pdl, true);
            bf16_gemv_fp32_mmvf_multi(v_.mixed_, N, (const uint16_t*) wik->data, idx_raw, ID, N, ID,
                                      n, v_.qs_[2]);
        }
        {
            QsaDecKvPost ia = kv_post_args();
            ia.part = 2;
            kv_post(ia, v_.qs_[2]);
        }
        cudaStreamWaitEvent(v_.qs_[2], v_.qev_[4], 0);
        run_scores(v_.qs_[2]);
        run_topk(v_.qs_[2]);
        cudaEventRecord(v_.qev_[2], v_.qs_[2]);
        if (kv_after_q) cudaStreamWaitEvent(v_.qs_[0], v_.qev_[0], 0);
        {
            PdlScope pz(pdl, true);
            dense_proj(32, wk->native_type, wk->native_data, v_.xq_, v_.kcur_, (int) N, (int) (NKV * HD),
                       n, v_.qs_[0]);
        }
        cudaStreamWaitEvent(v_.qs_[0], v_.qev_[1], 0);
        {
            QsaDecKvPost ka = kv_post_args();
            ka.part = 1;
            kv_post(ka, v_.qs_[0]);
        }
        cudaEventRecord(v_.qev_[3], v_.qs_[0]);
        if (!kv_after_q) launch_wq();
        for (int i = 7; i <= 9; ++i) stamp(l, i);
        {
            QsaDecQPost qp1 = q_post_args();
            qp1.part = 1;
            qsa_dec_q_post(qp1, n, s, rope_scaling(), cs);
        }
        if (qhalf) {   // the gate rows on the K branch, its appends done; the merge waits for them
            cudaEventRecord(v_.qev_[0], cs);
            cudaStreamWaitEvent(v_.qs_[0], v_.qev_[0], 0);
            {
                PdlScope pg(false);
                qsa_qproj_half(wq->native_type, wq->native_data, v_.xq_, v_.qfull_, (int) N, (int) (NH * 2 * HD), n, 1,
                               0, v_.qs_[0]);
            }
            cudaEventRecord(v_.qev_[1], v_.qs_[0]);
        }
        cudaStreamWaitEvent(cs, v_.qev_[3], 0);
        cudaStreamWaitEvent(cs, v_.qev_[2], 0);
    } else {
    {
        PdlScope ps(pdl);   // after the hc read, up to the K/V norms
        if (!read_q8) native_quantize_q8_1(xm, v_.xq_, (int) N, n, cs);
        if (qb) bf16_gemv_fp32_mmvf_multi(v_.mixed_, N, (const uint16_t*) wik->data, idx_raw, ID, N, ID, n, cs);
        else for (int t = 0; t < T; ++t)
            bf16_gemv_fp32_mmvf(v_.mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, cs);
        stamp(l, 7);
        dense_proj(32, wk->native_type, wk->native_data, v_.xq_, v_.kcur_, (int) N, (int) (NKV * HD), n, cs);
        dense_proj(32, wv->native_type, wv->native_data, v_.xq_, v_.vcur_, (int) N, (int) (NKV * HD), n, cs);
    }
    if (fused_pre || fused_q4) {
        kv_post(kv_post_args(), cs);
        stamp(l, 8);
        stamp(l, 9);
    } else {
        if (qb) norm_rope(v_.kcur_, wkn, (int) (n * NKV), (int) HD, pos_k);
        else for (int t = 0; t < T; ++t) norm_rope(v_.kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, v_.pos_ + t * NH);
        if (st.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp)
            fwht256_inplace_cuda(v_.kcur_, (int64_t) n * NKV, cs);
            fwht256_inplace_cuda(v_.vcur_, (int64_t) n * NKV, cs);
        } else if (st.kv_hybrid) {   // K8V4: only V is rotated
            fwht256_inplace_cuda(v_.vcur_, (int64_t) n * NKV, cs);
        }
        stamp(l, 8);
        copy_from_mapped(v_.tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, cs);
        for (int t = 0; t < T; ++t) {
                                    const int32_t* step_t = v_.step_ + t * kStepCount;
            if (st.kv_k8v5)   // K8V5: both sides rotated above, Q8_0 K blocks and Q5_1 V blocks
                kv_append_k8v5_step(st.k_q80, st.v_q51, st.page_table, step_t,
                                    v_.kcur_ + t * NKV * HD, v_.vcur_ + t * NKV * HD, s, cs,
                                    st.host.k_q80, st.host.v_q51);
            else if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t,
                                  v_.kcur_ + t * NKV * HD, v_.kcur_ + t * NKV * HD, s, cs, nullptr);
                kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, v_.vcur_ + t * NKV * HD,
                                  v_.vcur_ + t * NKV * HD, s, cs, nullptr);
            } else if (st.kv_q4)
                kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, v_.kcur_ + t * NKV * HD,
                                  v_.vcur_ + t * NKV * HD, s, cs, &st.host, st.kv_fp4);
            else if (st.kv_int8)
                kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t,
                                  v_.kcur_ + t * NKV * HD, v_.vcur_ + t * NKV * HD, s, cs, &st.host);
            else
                kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, v_.kcur_ + t * NKV * HD,
                               v_.vcur_ + t * NKV * HD, s, cs, &st.host);
        }
        for (int t = 0; t < T; ++t) {
            const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_pooled_stride, st.idx_block_pos,
                                       st.idx_pooled_bf16};
            native_qsa_indexer_append(idx_raw + t * ID, v_.step_ + t * kStepCount + kStepPos, 0,
                                      (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                      rope_scaling(), cs, pos_k + t * NKV);
        }
    }
    stamp(l, 9);
    {
        PdlScope pq(pdl2 && fused_pre && qb);   // PDL2: after the K/V post kernel
        dense_proj(8, wq->native_type, wq->native_data, v_.xq_, v_.qfull_, (int) N,
                   (int) (NH * 2 * HD), n, cs);
        if ((fused_pre || fused_q4) && (qb || fused_q4))
            bf16_gemv_fp32_mmvf_multi(v_.mixed_, N, (const uint16_t*) wiq->data, v_.qidx_,
                                      IQ * ID, N, IQ * ID, n, cs);
    }
    if (fused_pre || fused_q4) {   // the query split, norms, RoPEs (and the rotation, for q4_0) in one launch
        if (qb || fused_q4) {}   // the indexer query projection ran above
        else for (int t = 0; t < T; ++t)
            bf16_gemv_fp32_mmvf(v_.mixed_ + t * N, (const uint16_t*) wiq->data, v_.qidx_ + t * IQ * ID, (int) N,
                                (int) (IQ * ID), cs);
        qsa_dec_q_post(q_post_args(), n, s, rope_scaling(), cs);
    } else if (qb) {
        if (cudaMemcpy2DAsync(v_.qcur_, (size_t) HD * 4, v_.qfull_, (size_t) HD * 2 * 4,
                              (size_t) HD * 4, (size_t) (n * NH), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
            err = "verify: the q/gate split failed";
            return false;
        }
        norm_rope(v_.qcur_, wqn, (int) (n * NH), (int) HD, v_.pos_);
        if (st.kv_rot) fwht256_inplace_cuda(v_.qcur_, (int64_t) n * NH, cs);   // <Hq, Hk> = <q, k>
        bf16_gemv_fp32_mmvf_multi(v_.mixed_, N, (const uint16_t*) wiq->data, v_.qidx_, IQ * ID,
                                  N, IQ * ID, n, cs);
        norm_rope(v_.qidx_, wiqn, (int) (n * IQ), (int) ID, pos_i);
    } else {
    for (int t = 0; t < T; ++t) {
        float* qc = v_.qcur_ + t * NH * HD;
        if (cudaMemcpy2DAsync(qc, (size_t) HD * 4, v_.qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4,
                              (size_t) HD * 4, (size_t) NH, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
            err = "verify: the q/gate split failed";
            return false;
        }
        norm_rope(qc, wqn, (int) NH, (int) HD, v_.pos_ + t * NH);
        if (st.kv_rot) fwht256_inplace_cuda(qc, NH, cs);   // <Hq, Hk> = <q, k>
    }
    for (int t = 0; t < T; ++t) {
        float* qx = v_.qidx_ + t * IQ * ID;
        bf16_gemv_fp32_mmvf(v_.mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), cs);
        norm_rope(qx, wiqn, (int) IQ, (int) ID, v_.pos_ + t * NH);
    }
    }
    }
    stamp(l, 10);
    bool gated_merge = false;   // the fused chunks and their merge both run, and the merge applies the gate
    bool chunk_attn = false;    // the fused chunks run (the gate, if any, is the caller's)
    bool attn_q8 = false;   // the merge wrote the q8_1 rows
    if (v_.batch_rec_) {   // each row selects and attends over its own slot's K/V, from the layer's table
        if (!qsaf_wide) {   // else on the selection's branch
            run_scores(cs);
            run_topk(cs);
        }
        stamp(l, 11);
        // KV streaming: resolve and attend in bounded sub-waves whenever the batch's worst-case distinct
        // top-k page demand exceeds the shared Tier-1 CLOCK pool (0 B extra VRAM, statically captured in graph).
        const int seg_kv_mode = st.kv_k8v5 ? 7 : st.kv_hybrid ? 3 : st.kv_q4 ? (st.kv_fp4 ? 6 : 5) : st.kv_int8 ? 1 : 0;
        const bool rot_out = st.kv_rot || st.kv_hybrid;
        gated_merge = true;
        attn_q8 = true;
        if (v_.batch_stream_ && st.n_slots > 0) {
            const int max_blocks_per_row = (int) kv_stream_row_pages(s, v_.cap_);
            const int64_t avail_slots = st.clock_min_slots > 0 ? st.clock_min_slots
                                                              : std::max<int64_t>(max_blocks_per_row, st.n_slots - 256);
            // (one wave when the live pool holds every page the window's slots can select: Verifier::stage_batch)
            const int sub_w = v_.stream_one_wave_ ? n : std::max(1, (int) (avail_slots / max_blocks_per_row));
            const int waves = n > sub_w ? (n + sub_w - 1) / sub_w : 1;
            if (waves > v_.qsa_subslices_) v_.qsa_subslices_ = waves;
            if (n > sub_w) {
                stamp(l, 12);
                for (int r0 = 0; r0 < n; r0 += sub_w) {
                    const int sub_n = std::min(sub_w, n - r0);
                    kv_stream_resolve_seg(seg_tab, v_.sel_, v_.step_, v_.cap_, s, cs, r0, sub_n);
                    qsa_dec_attn_seg(v_.qcur_, seg_tab, seg_kv_mode, v_.sel_, v_.step_, v_.cap_, s, v_.attn_scratch_,
                                     v_.attn_, sub_n, cs, v_.qfull_, v_.attn32_, v_.xq_, rot_out, r0);
                }
            } else {
                kv_stream_resolve_seg(seg_tab, v_.sel_, v_.step_, v_.cap_, s, cs);
                stamp(l, 12);
                qsa_dec_attn_seg(v_.qcur_, seg_tab, seg_kv_mode, v_.sel_, v_.step_, v_.cap_, s, v_.attn_scratch_,
                                 v_.attn_, n, cs, v_.qfull_, v_.attn32_, v_.xq_, rot_out);
            }
        } else {
            if (v_.batch_stream_) kv_stream_resolve_seg(seg_tab, v_.sel_, v_.step_, v_.cap_, s, cs);
            stamp(l, 12);
            qsa_dec_attn_seg(v_.qcur_, seg_tab, seg_kv_mode, v_.sel_, v_.step_, v_.cap_, s, v_.attn_scratch_,
                             v_.attn_, n, cs, v_.qfull_, v_.attn32_, v_.xq_, rot_out);
        }
    } else {
    if (!qsaf_wide) {   // else on the selection's branch
        run_scores(cs);
        run_topk(cs);
    }
    stamp(l, 11);
    // KV streaming: the n selections' blocks resident (device-side, inside the graph)
    // (one wave when the live pool holds every page the window can select: Verifier::solo_wave_fits)
    const int sub_w = st.clock_min_slots > 0 && !v_.solo_one_wave_ ? 1 : n;
    const QsaAttnPools pools = qsa_attn_pools(st);
    const bool rot_out = st.kv_rot || st.kv_hybrid;
    // staged chunks (or tensor-core verify_attn) and the gate in the merge; rotated caches (k8v5 / k8v4 / q4_0 / nvfp4)
    // apply the orthonormal 256-point Hadamard rotation in the merge CTA right before gating and Q8_1 quantization.
    gated_merge = qsa_dec_attn_supported(pools, s) && (!rot_out || fused_q4 || st.kv_k8v5);
    chunk_attn = gated_merge;
    attn_q8 = gated_merge;
    const size_t q8_stride = native_q8_1_bytes((int) (NH * HD));
    for (int r = 0; r < n; r += sub_w) {
        const auto* ids = v_.sel_ + r * v_.cap_;
        const auto* steps = v_.step_ + r * kStepCount;
        const auto row = r * NH * HD;
        const int rows = std::min(sub_w, n - r);
        qsa_kv_resolve(st, *v_.g_, ids, steps, rows, v_.cap_, cs);
        if (r == 0) stamp(l, 12);
        PdlScope pa(pdl);   // the chunks after the top-k, the merge after them
        if (chunk_attn)
            qsa_dec_attn(v_.qcur_ + row, pools, ids, steps, v_.cap_, s,
                         v_.attn_scratch_, v_.attn_ + row, rows, cs,
                         v_.qfull_ + 2 * row, v_.attn32_ + row,
                         v_.xq_ + r * q8_stride, qhalf ? (void*) v_.qev_[1] : nullptr, rot_out);
        else
            qsa_decode_attn_batch(v_.qcur_ + row, pools, ids, steps, v_.cap_, s,
                                  v_.attn_scratch_, v_.attn_ + row, rows, cs);
    }
    }
    stamp(l, 13);
    if ((st.kv_rot || st.kv_hybrid) && !gated_merge) fwht256_inplace_cuda(v_.attn_, (int64_t) n * NH, cs);   // back: H^-1 = H
    if (qhalf && !chunk_attn) cudaStreamWaitEvent(cs, v_.qev_[1], 0);
    if (gated_merge) {}   // the merge wrote attn32_
    else if (qb) native_qsa_gate_apply(v_.attn_, v_.qfull_, v_.attn32_,
                                  (int) (n * NH), (int) HD, cs);
    else
    for (int t = 0; t < T; ++t) {
        native_qsa_gate_apply(v_.attn_ + t * NH * HD, v_.qfull_ + t * NH * 2 * HD, v_.attn32_ + t * NH * HD,
                              (int) NH, (int) HD, cs);
    }
    stamp(l, 14);
    PdlScope ps(pdl);   // after the gate kernel
    if (!attn_q8) native_quantize_q8_1(v_.attn32_, v_.xq_, (int) (NH * HD), n, cs);
    dense_proj(16, wo->native_type, wo->native_data, v_.xq_, v_.bo_, (int) (NH * HD), (int) N, n, cs);
    return true;
}

}  // namespace basalt::core
