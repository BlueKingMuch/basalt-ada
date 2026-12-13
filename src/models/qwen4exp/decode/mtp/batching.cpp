#include "common.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/core/spin_wait.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"

namespace basalt::core {

using namespace mtp_detail;

const float* MtpDrafter::keep_rows(const float* R_rows, int rows, std::string& err) {
    static_assert(MtpDrafter::kBatchCatchupMax >= basalt::kernels::kVerifyMaxT);
    if (df2_) { (void) rows; (void) err; return R_rows; }
    if (rkeep_ == nullptr || rows > basalt::kernels::kVerifyMaxT) { err = "mtp: no room to keep the window rows"; return nullptr; }
    const OnDevice on_device(device_);
    if (cudaMemcpyAsync(rkeep_, R_rows, (size_t) rows * (size_t) (g_->hc * g_->n_embd) * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
        err = "mtp: keeping the window rows failed";
        return nullptr;
    }
    return rkeep_;
}

bool MtpDrafter::draft_seq(int id, const float* R_rows, int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts,
                           std::string& err, float* probs, int* n_drafts) {
    if (!flush(id, err) || !use_store(id, err)) return false;
    const OnDevice on_device(device_);
    const size_t bytes = (size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float);
    if (R_rows != window_R_) {   // through a copy: the rows may overlap the ones the graphs read
        if (rstage_ == nullptr) { err = "mtp: no row staging"; return false; }
        if (cudaMemcpyAsync(rstage_, R_rows, bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
            cudaMemcpyAsync((void*) window_R_, rstage_, bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
            err = "mtp: staging the window rows failed";
            return false;
        }
    }
    return draft_rows(T, tokens, p, a, drafts, err, probs, n_drafts);
}

bool MtpDrafter::flush(int id, std::string& err) {
    if (id < 0 || id >= (int) pend_tok_.size() || pend_tok_[(size_t) id].empty()) return true;
    std::vector<int32_t> tk;
    tk.swap(pend_tok_[(size_t) id]);
    if (!use_store(id, err)) return false;
    return prefill_cur(pend_R_[(size_t) id], tk.data(), (int64_t) tk.size(), pend_cell0_[(size_t) id], err);
}

bool MtpDrafter::defer_rows(int id, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err) {
    if (id < 0 || id >= (int) pend_tok_.size()) { err = "mtp: no such K/V store"; return false; }
    std::vector<int32_t>& tk = pend_tok_[(size_t) id];
    if (!tk.empty() && (pend_cell0_[(size_t) id] + (int64_t) tk.size() != cell0 || (int64_t) tk.size() + n > kPendRows)) {
        if (!flush(id, err)) return false;
    }
    if (n > kPendRows) return catch_up(id, R_rows, next_tokens, n, cell0, err);
    const OnDevice on_device(device_);
    const size_t HCN = (size_t) (g_->hc * g_->n_embd);
    if (tk.empty()) pend_cell0_[(size_t) id] = cell0;
    if (cudaMemcpyAsync(pend_R_[(size_t) id] + tk.size() * HCN, R_rows, (size_t) n * HCN * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
        err = "mtp: keeping the window rows failed";
        return false;
    }
    tk.insert(tk.end(), next_tokens, next_tokens + n);
    return true;
}

bool MtpDrafter::catch_up(int id, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err) {
    if (!flush(id, err) || !use_store(id, err)) return false;
    return prefill_cur(R_rows, next_tokens, n, cell0, err);
}

namespace {

bool finish_batch_capture(cudaStream_t cs, bool ok, cudaGraphExec_t& exec, const char* what, std::string& err) {
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess || cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("mtp: ") + what + " capture: " + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphDestroy(graph);
    cudaGraphUpload(exec, cs);
    cudaStreamSynchronize(cs);
    return true;
}

}  // namespace

bool MtpDrafter::batch_seg_ok() const {
    if (df2_) return n_stores_ > 0;
    if (n_stores_ <= 0 || d_qslots_ == nullptr || st_.kv_mode != 0 || st_.kv_q4 ||
        (st_.kv_rot && !st_.kv_k8v5) || diag_ != nullptr)
        return false;
    const basalt::kernels::QsaShapes s = shapes_of(*g_);
    return basalt::kernels::qsa_dec_fused_supported(s) &&
           basalt::kernels::qsa_dec_attn_supported(qsa_attn_pools(st_), s);
}

bool MtpDrafter::record_batch_catchup(int T, std::string& err) {
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const QsaShapes s = shapes_of(g);
    const bool hcf = hc_fused_supported() &&
                     (basalt::models::qwen4exp::shape_is_flash() ||
                      basalt::models::qwen4exp::shape_index() == basalt::models::qwen4exp::kA3bShape);
    try {
        copy_i32x3_from_mapped(tok_, m_tok_, T, step_, m_step_, (int64_t) T * 4, pos_, m_pos_, (int64_t) T * NH, cs_);
        copy_i32_from_mapped((int32_t*) d_qrows_, (const int32_t*) m_qseg_, (int64_t) (2 * kQsaSegMaxRows) * 4, cs_);
        const WeightRef* we = wt_->find("token_embd.weight");
        if (!we) { err = "mtp: token_embd.weight is missing"; return false; }
        fork(cs_);
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok_, T, emb_, cs2_);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            embedding_gather_dev(codes, scales, offsets, tok_, T, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                 (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems),
                                 emb_, cs2_);
        }
        native_qsa_rms_norm_weighted(emb_, f32("pre_fc_norm_embedding.weight"), en_, (int) N, T, EPS, cs2_);
        native_quantize_q8_1(en_, xq2_, (int) N, T, cs2_);
        native_mmvq(GGML_Q8_0, q8("fc_embedding.weight"), xq2_, e2_, (int) N, (int) N, T, cs2_);
        record_hidden(Rin_, T, xq_, cs_);
        join(cs_);
        // Write catch-up residual, inject, and mixed into Rin_, inj2_, bo_ so Step 0 can gather anchor rows into
        // disjoint R_, inj_, mixed_ in one launch.
        add_streams_broadcast(h2_, e2_, Rin_, N, (int) HC, T, cs_);
        bool q8_done = false;
        {
            FusedGrArgs fa[kVerifyMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = Rin_ + (size_t) t * HC * N; fa[t].R_out = Rin_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                fa[t].w_down = hc("attn_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = hc("attn_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj2_ + t * HC; fa[t].mixed = bo_ + t * N;
            }
            if (hcf) {
                HcFusedArgs h = hcf_args(fa, T, xn_, (int) N);
                if (hc_fused_q8_rows_ok()) { h.xq = xq_; q8_done = true; }
                hc_fused_read(h, cs_);
            } else {
                fused_gr_read_multi(fa, T, xn_, cs_);
            }
        }
        if (!q8_done) native_quantize_q8_1(bo_, xq_, (int) N, T, cs_);
        native_mmvq(GGML_Q8_0, q8("self_attn.k_proj.weight"), xq_, kcur_, (int) N, (int) (NKV * HD), T, cs_);
        native_mmvq(GGML_Q8_0, q8("self_attn.v_proj.weight"), xq_, vcur_, (int) N, (int) (NKV * HD), T, cs_);
        QsaDecKvPost kp;
        kp.kcur = kcur_; kp.vcur = vcur_; kp.pos_k = pos_; kp.pos_stride = (int) NH;
        kp.k_norm = f32("self_attn.k_norm.weight"); kp.steps = step_; kp.eps = EPS; kp.kv_fp4 = st_.kv_fp4;
        const QsaSegTable qt{d_qslots_, d_qrows_, d_qsegs_, T, T};
        qsa_dec_kv_post_seg(kp, qt, T, s, rope_scaling(), st_.kv_int8 || st_.kv_k8v5, cs_);
    } catch (const std::exception& e) {
        err = std::string("mtp batch catchup: ") + e.what();
        return false;
    }
    return true;
}

bool MtpDrafter::record_batch_tail(int S, std::string& err) {
    (void) err;
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss_->k, NH = g.n_head, HD = g.head_dim;
    const QsaShapes s = shapes_of(g);
    const bool hcf = hc_fused_supported() &&
                     (basalt::models::qwen4exp::shape_is_flash() ||
                      basalt::models::qwen4exp::shape_index() == basalt::models::qwen4exp::kA3bShape);
    const QsaSegTable qt{d_qslots_, d_qrows_, d_qsegs_, S, S};
    const int seg_kv_mode = st_.kv_k8v5 ? 7 : st_.kv_hybrid ? 3 : st_.kv_q4 ? (st_.kv_fp4 ? 6 : 5) : st_.kv_int8 ? 1 : 0;
    const bool rot_out = st_.kv_rot || st_.kv_hybrid;
    qsa_dec_attn_seg(qcur_, qt, seg_kv_mode, ident_, step_, cap_, s, attn_scratch_, attn_, S, cs_, qfull_, attn32_,
                     (void*) xq_, rot_out);
    native_mmvq(GGML_Q8_0, q8("self_attn.o_proj.weight"), xq_, bo_, (int) (NH * HD), (int) N, S, cs_);
    bool routed = false;
    {
        FusedGrArgs fa[kFusedGrMaxT];
        for (int t = 0; t < S; ++t) {
            fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
            fa[t].bo_prev = bo_ + t * N; fa[t].inj_prev = inj_ + t * HC;
            fa[t].w_norm = f32("mlp_hyper_connection.hc_norm.weight");
            fa[t].w_down = hc("mlp_hyper_connection.input_mix_weight_down.weight");
            fa[t].w_up = hc("mlp_hyper_connection.input_mix_weight_up.weight");
            fa[t].w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
            fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
            fa[t].inject_out = inj2_ + t * HC; fa[t].mixed = mixed_ + t * N;
        }
        if (hcf) {
            HcFusedArgs h = hcf_args(fa, S, xn_, (int) N);
            if (g.norm_topk &&
                ((basalt::models::qwen4exp::shape_is_flash() && g.n_expert == 512 && K == 10) ||
                 (basalt::models::qwen4exp::shape_index() == basalt::models::qwen4exp::kA3bShape && g.n_expert == 256 &&
                  K == 8 && !hc_fp8_mix_has(h.w_down)))) {
                h.w_router = bf16("mlp.gate.weight"); h.logits = logits_; h.ids = ids_; h.weights = w_;
                routed = true;
            }
            hc_fused_read(h, cs_);
        } else {
            fused_gr_read_multi(fa, S, xn_, cs_);
        }
    }
    fork(cs_);
    for (int t = 0; t < S && !routed; ++t) {
        bf16_gemv_fp32_mmvf(mixed_ + t * N, bf16("mlp.gate.weight"), logits_ + t * g.n_expert, (int) N, (int) g.n_expert,
                            cs_);
        if (native_router_supported(g.n_expert, K) && g.norm_topk)
            native_router(logits_ + t * g.n_expert, ids_ + t * K, w_ + t * K, (int) g.n_expert, (int) K, cs_);
        else
            router_top10(logits_ + t * g.n_expert, 1, (int) g.n_expert, (int) K, ids_ + t * K, w_ + t * K, cs_, g.norm_topk);
    }
    moe_group_resident(ids_, (int) (S * K), (int) K, experts_, (int64_t) basalt::kernels::cpu::q2_blob_bytes(g.n_embd, g.n_ff), grp_ptr_, grp_start_,
                       grp_counts_, hit_dst_, hit_slot_, cs_);
    quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) S * N, cs_);
    moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) S * K, (int64_t) S * K, hit_xq_,
                   hit_xs_, hit_scratch_, parts_, cs_);
    NativeSharedWeights nsw;
    nsw.gate_type = GGML_Q8_0; nsw.gate_data = q8("mlp.shared_expert.gate_proj.weight");
    nsw.up_type = GGML_Q8_0; nsw.up_data = q8("mlp.shared_expert.up_proj.weight");
    nsw.down_type = GGML_Q8_0; nsw.down_data = q8("mlp.shared_expert.down_proj.weight");
    nsw.q8_1 = xq2_;
    shared_expert_multi(S, mixed_, nsw, bf16("mlp.shared_expert_gate.weight"), sh_gate_, sh_up_, sh_g_, shared_, N,
                        g.n_ff, cs2_);
    join(cs_);
    native_moe_combine_multi(parts_, w_, shared_, y_, N, K, S, cs_);
    bool mixer_q8 = false;
    {
        FusedGrArgs fa[kFusedGrMaxT];
        for (int t = 0; t < S; ++t) {
            fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
            fa[t].bo_prev = y_ + t * N; fa[t].inj_prev = inj2_ + t * HC;
            fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
            fa[t].w_down = hc("hyper_connection_mixer.input_mix_weight_down.weight");
            fa[t].w_up = hc("hyper_connection_mixer.input_mix_weight_up.weight");
            fa[t].w_inject = nullptr; fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
            fa[t].mixed = sample_ + t * N;
        }
        if (hcf) {
            HcFusedArgs h = hcf_args(fa, S, xn_, (int) N);
            if (hc_fused_q8_rows_ok()) { h.xq = xq_; mixer_q8 = true; }
            hc_fused_read(h, cs_);
        } else {
            fused_gr_read_multi(fa, S, xn_, cs_);
        }
    }
    if (!mixer_q8 && !head_->i8()) native_quantize_q8_1(sample_, xq_, (int) N, S, cs_);
    const bool sub = dvocab_ != nullptr;
    const int64_t nv = sub ? (tier_ == 0 ? n_tier1_ : n_dvocab_) : n_vocab_;
    const size_t x_col = native_q8_1_bytes((int) N, 1);
    if (sub && proxy_ != nullptr && nv == n_tier1_) {
        bool all_ok = true;
        for (int u = 0; u < S && all_ok; ++u) {
            const uint8_t* xqu = xq_ + (size_t) u * x_col;
            int* oid = m_out_ + u;
            float* opr = m_prob_ + u;
            all_ok = head_->type() == 13
                         ? q5k_proxy_top1(proxy_, dhead_, xqu, (int) nv, n_tier1_, dvocab_, oid, opr, proxy_scratch_, cs_)
                     : head_->type() == GGML_Q8_0
                         ? q80_proxy_top1(proxy_, head_->weights(), xqu, (int) nv, n_tier1_, dvocab_, oid, opr,
                                          proxy_scratch_, cs_, true)
                         : q6k_proxy_top1(proxy_, rows_mapped_ ? head_->weights() : (const void*) dhead_, xqu, (int) nv,
                                          n_tier1_, dvocab_, oid, opr, proxy_scratch_, cs_, rows_mapped_);
        }
        if (all_ok) return true;
    }
    if (head_->type() == 13 && top_scratch_ != nullptr) {
        bool all_ok = true;
        for (int u = 0; u < S && all_ok; ++u)
            all_ok = q5k_head_top1(sub ? dhead_ : head_->weights(), xq_ + (size_t) u * x_col,
                                   head_logits_ + (size_t) u * (size_t) nv, (int) N, (int) nv, sub ? dvocab_ : nullptr,
                                   m_out_ + u, m_prob_ + u, top_scratch_, cs_);
        if (all_ok) return true;
    }
    if (head_->i8() != nullptr) {
        w8a8_quantize(sample_, xq_, (int) N, S, cs_);
        if (sub)
            w8a8_head_rows(head_->i8(), (int) N, (int) n_vocab_, dvocab_, (int) nv, xq_, S, head_logits_, cs_);
        else
            w8a8_head(head_->i8(), (int) N, (int) n_vocab_, xq_, S, head_logits_, cs_);
    } else if (q4_ != nullptr) {
        native_mmvq(2, q4_, xq_, head_logits_, (int) N, (int) nv, S, cs_);
    } else if (rows_mapped_ && head_->type() == GGML_Q8_0) {
        for (int u = 0; u < S; ++u)
            q80_mmvq_rows(head_->weights(), dvocab_, xq_ + (size_t) u * x_col, head_logits_ + (size_t) u * (size_t) nv,
                          (int) N, (int) nv, cs_);
    } else if (rows_mapped_) {
        for (int u = 0; u < S; ++u)
            native_q6_k_mmvq_rows(head_->weights(), dvocab_, xq_ + (size_t) u * x_col,
                                  head_logits_ + (size_t) u * (size_t) nv, (int) N, (int) nv, cs_);
    } else if (head_->type() == 13 && q5k_head_supported((int) N, S)) {
        q5k_head_mmvq(sub ? dhead_ : head_->weights(), xq_, head_logits_, (int) N, (int) nv, S, cs_);
    } else if (head_->planes() && !sub) {
        q80p_mmvq(head_->weights(), xq_, head_logits_, (int) N, (int) nv, S, cs_);
    } else {
        native_mmvq(head_->type(), sub ? dhead_ : head_->weights(), xq_, head_logits_, (int) N, (int) nv, S, cs_);
    }
    if (sub && n_xcap_ > 0)
        for (int u = 0; u < S; ++u)
            q5k_head_mask_unmapped(head_logits_ + (size_t) u * (size_t) nv + (size_t) xbase_, dvocab_ + xbase_,
                                   (int) n_xcap_, cs_);
    if (!sample_greedy_top_prob(head_logits_, S, (int) nv, sub ? dvocab_ : nullptr, m_out_, m_prob_, cs_)) {
        SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        // The host treats a nonnegative ID as the completion signal. Keep local IDs private
        // until their probability and vocabulary lookup have finished on this stream.
        sample_tokens(head_logits_, S, (int) nv, nullptr, 0, sp, out_ids_, cs_);
        row_top_prob(head_logits_, S, (int) nv, out_ids_, m_prob_, cs_);
        if (sub) map_ids(out_ids_, dvocab_, S, cs_);
        copy_i32_from_mapped(m_out_, out_ids_, S, cs_);
    }
    return true;
}

bool MtpDrafter::record_batch_step0(int S, std::string& err) {
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, NH = g.n_head, HD = g.head_dim;
    const QsaShapes s = shapes_of(g);
    const int64_t off = batch_max_t_;
    try {
        copy_i32_from_mapped(step_, m_step_ + off * 4, (int64_t) S * 4, cs_);
        copy_i32_from_mapped(pos_, m_pos_ + off * NH, (int64_t) S * NH, cs_);
        copy_i32_from_mapped((int32_t*) d_qrows_, (const int32_t*) (m_qseg_ + 2 * kQsaSegMaxRows),
                             (int64_t) (2 * kQsaSegMaxRows) * 4, cs_);
        native_quantize_q8_1(mixed_, xq_, (int) N, S, cs_);
        if (S == 1)
            native_q8_0_mmvq_stream(q8("self_attn.q_proj.weight"), xq_, qfull_, (int) N, (int) (NH * 2 * HD), cs_);
        else
            native_mmvq(GGML_Q8_0, q8("self_attn.q_proj.weight"), xq_, qfull_, (int) N, (int) (NH * 2 * HD), S, cs_);
        QsaDecQPost qp;
        qp.q_full = qfull_; qp.qcur = qcur_; qp.pos_q = pos_; qp.q_norm = f32("self_attn.q_norm.weight"); qp.eps = EPS;
        qp.rot = st_.kv_rot;
        qsa_dec_q_post(qp, S, s, rope_scaling(), cs_);
        if (window_ > 0) window_ids(step_, S, (int) window_, ident_, cap_, cs_);
        return record_batch_tail(S, err);
    } catch (const std::exception& e) {
        err = std::string("mtp batch step0: ") + e.what();
        return false;
    }
}

bool MtpDrafter::record_batch_step(int S, std::string& err) {
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const QsaShapes s = shapes_of(g);
    const bool hcf = hc_fused_supported() &&
                     (basalt::models::qwen4exp::shape_is_flash() ||
                      basalt::models::qwen4exp::shape_index() == basalt::models::qwen4exp::kA3bShape);
    const int64_t off = batch_max_t_ + kMtpBatchMaxS;
    try {
        copy_i32x3_from_mapped(tok_, m_tok_, S, step_, m_step_ + off * 4, (int64_t) S * 4, pos_, m_pos_ + off * NH,
                               (int64_t) S * NH, cs_);
        copy_i32_from_mapped((int32_t*) d_qrows_, (const int32_t*) (m_qseg_ + 4 * kQsaSegMaxRows),
                             (int64_t) (2 * kQsaSegMaxRows) * 4, cs_);
        const WeightRef* we = wt_->find("token_embd.weight");
        if (!we) { err = "mtp: token_embd.weight is missing"; return false; }
        fork(cs_);
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok_, S, emb_, cs2_);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            embedding_gather_dev(codes, scales, offsets, tok_, S, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                 (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems),
                                 emb_, cs2_);
        }
        native_qsa_rms_norm_weighted(emb_, f32("pre_fc_norm_embedding.weight"), en_, (int) N, S, EPS, cs2_);
        native_quantize_q8_1(en_, xq2_, (int) N, S, cs2_);
        native_mmvq(GGML_Q8_0, q8("fc_embedding.weight"), xq2_, e2_, (int) N, (int) N, S, cs2_);
        record_hidden(R_, S, xq_, cs_);
        join(cs_);
        add_streams_broadcast(h2_, e2_, R_, N, (int) HC, S, cs_);
        bool q8_done = false;
        {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < S; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                fa[t].w_down = hc("attn_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = hc("attn_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj_ + t * HC; fa[t].mixed = mixed_ + t * N;
            }
            if (hcf) {
                HcFusedArgs h = hcf_args(fa, S, xn_, (int) N);
                if (hc_fused_q8_rows_ok()) { h.xq = xq_; q8_done = true; }
                hc_fused_read(h, cs_);
            } else {
                fused_gr_read_multi(fa, S, xn_, cs_);
            }
        }
        if (!q8_done) native_quantize_q8_1(mixed_, xq_, (int) N, S, cs_);
        fork(cs_);
        native_mmvq(GGML_Q8_0, q8("self_attn.k_proj.weight"), xq_, kcur_, (int) N, (int) (NKV * HD), S, cs2_);
        native_mmvq(GGML_Q8_0, q8("self_attn.v_proj.weight"), xq_, vcur_, (int) N, (int) (NKV * HD), S, cs2_);
        QsaDecKvPost kp;
        kp.kcur = kcur_; kp.vcur = vcur_; kp.pos_k = pos_; kp.pos_stride = (int) NH;
        kp.k_norm = f32("self_attn.k_norm.weight"); kp.steps = step_; kp.eps = EPS; kp.kv_fp4 = st_.kv_fp4;
        const QsaSegTable qt{d_qslots_, d_qrows_, d_qsegs_, S, S};
        qsa_dec_kv_post_seg(kp, qt, S, s, rope_scaling(), st_.kv_int8 || st_.kv_k8v5, cs2_);
        if (S == 1)
            native_q8_0_mmvq_stream(q8("self_attn.q_proj.weight"), xq_, qfull_, (int) N, (int) (NH * 2 * HD), cs_);
        else
            native_mmvq(GGML_Q8_0, q8("self_attn.q_proj.weight"), xq_, qfull_, (int) N, (int) (NH * 2 * HD), S, cs_);
        QsaDecQPost qp;
        qp.q_full = qfull_; qp.qcur = qcur_; qp.pos_q = pos_; qp.q_norm = f32("self_attn.q_norm.weight"); qp.eps = EPS;
        qp.rot = st_.kv_rot;
        qsa_dec_q_post(qp, S, s, rope_scaling(), cs_);
        if (window_ > 0) window_ids(step_, S, (int) window_, ident_, cap_, cs_);
        join(cs_);
        return record_batch_tail(S, err);
    } catch (const std::exception& e) {
        err = std::string("mtp batch step: ") + e.what();
        return false;
    }
}

bool MtpDrafter::capture_batch_catchup(int T, std::string& err) {
    if (T < 1 || T > batch_max_t_) { err = "mtp: batch catchup rows out of range"; return false; }
    cudaGraphExec_t& exec = batch_catchup_exec_[T];
    if (exec) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const bool ok = record_batch_catchup(T, err);
    return finish_batch_capture(cs_, ok, exec, "batch catchup", err);
}

bool MtpDrafter::capture_batch_step0(int S, std::string& err) {
    if (S < 1 || S > kMtpBatchMaxS) { err = "mtp: batch step0 slots out of range"; return false; }
    cudaGraphExec_t& exec = batch_step0_exec_[tier_][S];
    if (exec) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const bool ok = record_batch_step0(S, err);
    return finish_batch_capture(cs_, ok, exec, "batch step0", err);
}

bool MtpDrafter::capture_batch_step(int S, std::string& err) {
    if (S < 1 || S > kMtpBatchMaxS) { err = "mtp: batch step slots out of range"; return false; }
    cudaGraphExec_t& exec = batch_step_exec_[tier_][S];
    if (exec) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const bool ok = record_batch_step(S, err);
    return finish_batch_capture(cs_, ok, exec, "batch step", err);
}

bool MtpDrafter::draft_seqs(MtpSeqReq* reqs, int count, std::string& err) {
    if (count <= 0) return true;
    if (df2_) return df2_->draft_seqs(reqs, count, err);
    if (!batch_seg_ok()) {
        SessionState* const saved_ple = ple_ss_;
        const float saved_th = cum_th_;
        for (int i = 0; i < count; ++i) {
            MtpSeqReq& r = reqs[i];
            if (r.n_drafts) *r.n_drafts = 0;
            if (r.want_drafts > 0) {
                set_ple_session(r.ple_ss ? r.ple_ss : saved_ple);
                set_cum_th(r.cum_th);
                if (!draft_seq(r.id, r.R_rows, r.T, r.tokens, r.p, r.a, r.drafts, err, r.probs, r.n_drafts)) {
                    set_ple_session(saved_ple);
                    set_cum_th(saved_th);
                    return false;
                }
            } else if (!defer_rows(r.id, r.R_rows, r.tokens, r.T, r.p, err)) {
                set_ple_session(saved_ple);
                set_cum_th(saved_th);
                return false;
            }
        }
        set_ple_session(saved_ple);
        set_cum_th(saved_th);
        return true;
    }
    // Chunk into groups of at most kMtpBatchMaxS drafting slots and at most batch_max_t_ catch-up rows.
    {
        int s_cnt = 0, r_cnt = 0;
        for (int i = 0; i < count; ++i) {
            const int kept = reqs[i].want_drafts > 0 ? reqs[i].a + 1 : reqs[i].T;
            const int ds = reqs[i].want_drafts > 0 ? 1 : 0;
            if (i > 0 && (i >= basalt::kernels::kVerifyMaxT || s_cnt + ds > kMtpBatchMaxS || r_cnt + kept > batch_max_t_)) {
                return draft_seqs(reqs, i, err) && draft_seqs(reqs + i, count - i, err);
            }
            s_cnt += ds;
            r_cnt += kept;
        }
    }
    const OnDevice on_device(device_);
    // Flush any pending deferred rows that cannot fold contiguously within batch_max_t_.
    int base_rows = 0;
    for (int i = 0; i < count; ++i) base_rows += reqs[i].want_drafts > 0 ? reqs[i].a + 1 : reqs[i].T;
    bool fold_pend[basalt::kernels::kVerifyMaxT] = {};
    int extra_rows = 0;
    for (int i = 0; i < count; ++i) {
        const int id = reqs[i].id;
        if (id < 0 || id >= n_stores_) { err = "mtp: batch slot out of range"; return false; }
        const auto& pk = pend_tok_[(size_t) id];
        if (pk.empty()) continue;
        if (pend_cell0_[(size_t) id] + (int64_t) pk.size() == reqs[i].p &&
            base_rows + extra_rows + (int) pk.size() <= batch_max_t_) {
            fold_pend[i] = true;
            extra_rows += (int) pk.size();
        } else if (!flush(id, err)) {
            return false;
        }
    }
    // Ensure st_ holds main_store() so all batch slots' latest pages live in stores_[id].
    if (cur_ != main_store() && !use_main(err)) return false;

    const Clock::time_point t0 = Clock::now();
    using namespace basalt::kernels;
    const int64_t N = g_->n_embd, HC = g_->hc, HCN = HC * N, NH = g_->n_head;
    auto note_store = [&](int id, int64_t lo, int64_t hi) -> bool {
        hi = std::min(hi, st_.max_cells);
        if (hi <= lo) return true;
        int64_t& end = store_hi_[(size_t) id];
        end = lo + 4 * (int64_t) max_t_ + 64 < end ? hi : std::max(end, hi);
        if ((size_t) id < store_arenas_.size() && store_arenas_[(size_t) id]) {
            KvArena& ar = *store_arenas_[(size_t) id];
            const int64_t need = std::min(end, ar.max_cells());
            if (ar.cells() < need && !ar.map(need, err)) return false;
        }
        return true;
    };
    auto put_step_pos = [&](int row, int64_t cell, int id) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        const int32_t mcell = (int32_t) (slot_mrope_off(id) + cell);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = mcell;
    };

    if (n_xcap_ > 0) {
        for (int i = 0; i < count; ++i) {
            const int upto = reqs[i].want_drafts > 0 ? reqs[i].a : reqs[i].T - 1;
            for (int t = 0; t <= upto && t < reqs[i].T; ++t) ctx_note(reqs[i].tokens[t]);
        }
        ctx_flush(cs_);
    }
    if (!tier2_.empty()) {
        for (int i = 0; i < count; ++i) {
            const int upto = reqs[i].want_drafts > 0 ? reqs[i].a : reqs[i].T - 1;
            for (int t = 0; t <= upto && t < reqs[i].T; ++t) {
                const int32_t tk = reqs[i].tokens[t];
                if (tk >= 0 && tk < (int32_t) tier2_.size() && tier2_[(size_t) tk]) tier2_recent_ = 32;
            }
        }
        tier_ = tier2_recent_ > 0 ? 1 : 0;
        if (tier2_recent_ > 0) --tier2_recent_;
    }

    for (int i = 0; i < 6 * kQsaSegMaxRows; ++i) h_qseg_[i] = QsaSeg{-1, 0, 0, 0};

    int total_T = 0;
    int anchor_row[kMtpBatchMaxS] = {};
    int act_req[kMtpBatchMaxS] = {};
    int S0 = 0;
    for (int i = 0; i < count; ++i) {
        MtpSeqReq& r = reqs[i];
        if (r.n_drafts) *r.n_drafts = 0;
        const int id = r.id;
        const int kept = r.want_drafts > 0 ? r.a + 1 : r.T;
        if (kept < 1 || kept > r.T) { err = "mtp: batch kept count out of range"; return false; }
        const int seg_r0 = total_T;
        int seg_len = 0;
        if (fold_pend[i]) {
            std::vector<int32_t>& pk = pend_tok_[(size_t) id];
            const int np = (int) pk.size();
            const int64_t c0 = pend_cell0_[(size_t) id];
            if (cudaMemcpyAsync(Rin_ + (size_t) total_T * HCN, pend_R_[(size_t) id], (size_t) np * HCN * sizeof(float),
                                cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                err = "mtp: copying deferred rows failed";
                return false;
            }
            for (int j = 0; j < np; ++j) {
                h_tok_[total_T + j] = pk[(size_t) j];
                put_step_pos(total_T + j, c0 + j, id);
            }
            total_T += np;
            seg_len += np;
            pk.clear();
            if (!note_store(id, c0, r.p + kept + max_t_ + 1)) return false;
        } else {
            if (!note_store(id, r.p, r.p + kept + (r.want_drafts > 0 ? max_t_ + 1 : 0))) return false;
        }
        if (cudaMemcpyAsync(Rin_ + (size_t) total_T * HCN, r.R_rows, (size_t) kept * HCN * sizeof(float),
                            cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
            err = "mtp: staging batch rows failed";
            return false;
        }
        for (int j = 0; j < kept; ++j) {
            h_tok_[total_T + j] = r.tokens[j];
            put_step_pos(total_T + j, r.p + j, id);
        }
        total_T += kept;
        seg_len += kept;
        for (int j = 0; j < seg_len; ++j) h_qseg_[seg_r0 + j] = QsaSeg{id, seg_r0, seg_len, 0};
        h_qseg_[kQsaSegMaxRows + i] = QsaSeg{id, seg_r0, seg_len, 0};
        if (r.want_drafts > 0) {
            anchor_row[S0] = total_T - 1;
            act_req[S0] = i;
            ++S0;
        }
    }

    if (!capture_batch_catchup(total_T, err)) return false;
    if (S0 > 0 && !capture_batch_step0(S0, err)) return false;

    // Stage Step 0 records ahead of launch so catch-up + anchor gather + Step 0 enqueue back-to-back.
    int max_steps = 0;
    float slot_th[kMtpBatchMaxS] = {};
    int slot_max[kMtpBatchMaxS] = {};
    struct PleTrack {
        SessionState* ss = nullptr;
        int32_t prev[2] = {0, 0};
        bool on = false;
        void prefetch(int32_t tok) {
            if (!on || tok < 0) return;
            uint32_t rows16[PLE_N_HEADS];
            ngram_rows(&tok, prev, 1, ss->ple.consts, rows16);
            prev[0] = prev[1];
            prev[1] = tok;
            ss->ple.table->prefetch_rows(rows16);
        }
    } ple[kMtpBatchMaxS];

    for (int u = 0; u < S0; ++u) {
        const MtpSeqReq& r = reqs[act_req[u]];
        put_step_pos(batch_max_t_ + u, r.p + r.a, r.id);
        h_qseg_[2 * kQsaSegMaxRows + u] = QsaSeg{r.id, u, 1, 0};
        h_qseg_[3 * kQsaSegMaxRows + u] = QsaSeg{r.id, u, 1, 0};
        ((volatile int32_t*) h_out_)[u] = -1;
        slot_th[u] = r.cum_th >= 0.0f ? r.cum_th : draft_cum_base();
        slot_max[u] = std::min({r.want_drafts, max_t_ - 1, max_drafts_});
        max_steps = std::max(max_steps, slot_max[u]);
        SessionState* pss = r.ple_ss ? r.ple_ss : (ple_ss_ ? ple_ss_ : ss_);
        ple[u].ss = pss;
        ple[u].on = pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr;
        if (ple[u].on) {
            ple[u].prev[0] = pss->ple_prev[0];
            ple[u].prev[1] = pss->ple_prev[1];
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);

    if (cudaGraphLaunch(batch_catchup_exec_[total_T], cs_) != cudaSuccess) {
        err = std::string("mtp batch catchup: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }

    auto wait_outs = [&](int S) {
        for (int u = 0; u < S; ++u) {
            uint32_t spins = 0;
            SpinWait spin;
            while (((volatile int32_t*) h_out_)[u] < 0) {
                spin();
                if ((++spins & (spin.yielding() ? 63u : 1023u)) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
            }
        }
        basalt::platform::load_fence();
    };

    int nd[kMtpBatchMaxS] = {};
    float pr[kMtpBatchMaxS][kMtpChainMax] = {};

    if (S0 > 0 && max_steps > 0) {
        WordCopyList wcl{};
        for (int u = 0; u < S0; ++u) {
            const int ar = anchor_row[u];
            for (int c = 0; c < (int) HC; ++c)
                wcl.e[wcl.n++] = {(const int32_t*) (Rin_ + (size_t) ar * HCN + (size_t) c * N),
                                  (int32_t*) (R_ + (size_t) u * HCN + (size_t) c * N), (int) N};
            wcl.e[wcl.n++] = {(const int32_t*) (inj2_ + (size_t) ar * HC), (int32_t*) (inj_ + (size_t) u * HC), (int) HC};
            wcl.e[wcl.n++] = {(const int32_t*) (bo_ + (size_t) ar * N), (int32_t*) (mixed_ + (size_t) u * N), (int) N};
        }
        word_copy_list(wcl, cs_);
        if (cudaGraphLaunch(batch_step0_exec_[tier_][S0], cs_) != cudaSuccess) {
            err = std::string("mtp batch step0: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        (void) cudaStreamQuery(cs_);
        run_launch_hook();
        for (int u = 0; u < S0; ++u) {
            const MtpSeqReq& r = reqs[act_req[u]];
            ple[u].prefetch(r.tokens[r.a]);
        }
        wait_outs(S0);
        int cur_u[kMtpBatchMaxS];
        int S_cur = S0;
        for (int u = 0; u < S0; ++u) {
            cur_u[u] = u;
            MtpSeqReq& r = reqs[act_req[u]];
            const int32_t tok = ((volatile int32_t*) h_out_)[u];
            const float p0 = ((volatile float*) h_prob_)[u];
            r.drafts[0] = tok;
            pr[u][0] = p0;
            if (r.probs) r.probs[0] = p0;
            nd[u] = 1;
        }

        for (int j = 1; j < max_steps; ++j) {
            int next_u[kMtpBatchMaxS];
            int S_next = 0;
            for (int pos_u = 0; pos_u < S_cur; ++pos_u) {
                const int u = cur_u[pos_u];
                if (j < slot_max[u] && draft_keep(pr[u], j - 1, slot_th[u])) {
                    if (S_next != pos_u) {
                        if (cudaMemcpyAsync(R_ + (size_t) S_next * HCN, R_ + (size_t) pos_u * HCN,
                                            (size_t) HCN * sizeof(float), cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                            err = "mtp: compacting batch residual failed";
                            return false;
                        }
                    }
                    next_u[S_next++] = u;
                }
            }
            if (S_next == 0) break;
            if (!capture_batch_step(S_next, err)) return false;
            for (int i = 4 * kQsaSegMaxRows; i < 6 * kQsaSegMaxRows; ++i) h_qseg_[i] = QsaSeg{-1, 0, 0, 0};
            for (int ns = 0; ns < S_next; ++ns) {
                const int u = next_u[ns];
                const MtpSeqReq& r = reqs[act_req[u]];
                h_tok_[ns] = r.drafts[j - 1];
                put_step_pos(batch_max_t_ + kMtpBatchMaxS + ns, r.p + r.a + j, r.id);
                h_qseg_[4 * kQsaSegMaxRows + ns] = QsaSeg{r.id, ns, 1, 0};
                h_qseg_[5 * kQsaSegMaxRows + ns] = QsaSeg{r.id, ns, 1, 0};
                ((volatile int32_t*) h_out_)[ns] = -1;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (cudaGraphLaunch(batch_step_exec_[tier_][S_next], cs_) != cudaSuccess) {
                err = std::string("mtp batch step: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            (void) cudaStreamQuery(cs_);
            for (int ns = 0; ns < S_next; ++ns) {
                const int u = next_u[ns];
                ple[u].prefetch(reqs[act_req[u]].drafts[j - 1]);
            }
            wait_outs(S_next);
            for (int ns = 0; ns < S_next; ++ns) {
                const int u = next_u[ns];
                MtpSeqReq& r = reqs[act_req[u]];
                const int32_t tok = ((volatile int32_t*) h_out_)[ns];
                const float pj = ((volatile float*) h_prob_)[ns];
                r.drafts[j] = tok;
                pr[u][j] = pj;
                if (r.probs) r.probs[j] = pj;
                nd[u] = j + 1;
                cur_u[ns] = u;
            }
            S_cur = S_next;
        }
        for (int u = 0; u < S0; ++u) {
            if (nd[u] > 0 && draft_keep(pr[u], nd[u] - 1, slot_th[u]))
                ple[u].prefetch(reqs[act_req[u]].drafts[nd[u] - 1]);
        }
    } else {
        run_launch_hook();
    }

    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("mtp batch draft: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    for (int u = 0; u < S0; ++u) {
        MtpSeqReq& r = reqs[act_req[u]];
        for (int j = nd[u]; j < max_t_ - 1; ++j) {
            r.drafts[j] = 0;
            if (r.probs) r.probs[j] = 0.0f;
        }
        if (r.n_drafts) *r.n_drafts = nd[u];
    }
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}


}
