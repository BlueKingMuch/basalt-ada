// tests/models/qwen4exp/kernels/dflash2_parity.cpp - CPU reference parity for qwen4exp DFlash 2 kernels
// across both Flash-Next (2560, 32, 8) and Qwen4-35B-A3B (2048, 16, 2) geometries.

#include "basalt/models/qwen4exp/kernels/dflash2_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::qwen4exp;
using basalt::kernels::FusedGrArgs;

namespace {

uint16_t f2bf16_host(float v) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

float bf16f_host(uint16_t u) {
    uint32_t x = (uint32_t) u << 16;
    float f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

float fp16f_host(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, sizeof(h));
    return __half2float(h);
}

template <class T>
void upload(T* dst, const std::vector<T>& src) {
    if (cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) std::abort();
}

template <class T>
std::vector<T> download(const T* src, size_t n) {
    std::vector<T> out(n);
    if (cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) std::abort();
    return out;
}

void* dmalloc(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) std::abort();
    return p;
}

bool check_close(const std::string& name, const std::vector<float>& got, const std::vector<float>& ref, float tol) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL %s: size %zu vs %zu\n", name.c_str(), got.size(), ref.size());
        return false;
    }
    float max_diff = 0.f;
    size_t bad_idx = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float d = std::fabs(got[i] - ref[i]);
        if (!std::isfinite(got[i]) || d > max_diff) {
            max_diff = d;
            bad_idx = i;
        }
    }
    if (!std::isfinite(max_diff) || max_diff > tol) {
        std::fprintf(stderr, "FAIL %s: max_diff=%.6g > tol=%.6g at %zu (got=%.6g ref=%.6g)\n", name.c_str(), max_diff,
                     tol, bad_idx, got[bad_idx], ref[bad_idx]);
        return false;
    }
    std::printf("PASS %-36s max_diff=%.6g\n", name.c_str(), max_diff);
    return true;
}

bool test_pack_and_split(std::mt19937& rng, int W) {
    const std::string tag = "[" + std::to_string(W) + "]";
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    const int rows = 3, stride_rows = 5;
    const int64_t tap_stride = (int64_t) stride_rows * W;
    std::vector<float> tap((size_t) kDf2Targets * tap_stride);
    for (float& v : tap) v = dist(rng);

    float* d_tap = (float*) dmalloc(tap.size() * sizeof(float));
    uint16_t* d_bf16 = (uint16_t*) dmalloc((size_t) rows * kDf2Targets * W * sizeof(uint16_t));
    upload(d_tap, tap);
    dflash2_pack_tap_bf16(d_tap, tap_stride, rows, d_bf16, nullptr, W);
    auto got = download(d_bf16, (size_t) rows * kDf2Targets * W);
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < kDf2Targets; ++s) {
            for (int c = 0; c < W; ++c) {
                const uint16_t exp = f2bf16_host(tap[(size_t) s * tap_stride + (size_t) r * W + c]);
                if (got[(size_t) r * kDf2Targets * W + (size_t) s * W + c] != exp) {
                    std::fprintf(stderr, "FAIL pack_tap_bf16%s mismatch\n", tag.c_str());
                    return false;
                }
            }
        }
    }
    std::printf("PASS %-36s exact\n", ("pack_tap_bf16" + tag).c_str());

    const int hc = 4;
    std::vector<float> R((size_t) rows * hc * W);
    for (float& v : R) v = dist(rng);
    float* d_R = (float*) dmalloc(R.size() * sizeof(float));
    upload(d_R, R);
    if (cudaMemset(d_bf16, 0, (size_t) rows * kDf2Targets * W * 2) != cudaSuccess) std::abort();
    for (int s = 0; s < kDf2Targets; ++s) dflash2_pack_prefill_tap_bf16(d_R, hc, rows, s, d_bf16, nullptr, W);
    got = download(d_bf16, (size_t) rows * kDf2Targets * W);
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < kDf2Targets; ++s) {
            for (int c = 0; c < W; ++c) {
                const float* p = &R[((size_t) r * hc) * W + c];
                const float mean = 0.25f * ((p[0] + p[W]) + (p[2 * W] + p[3 * W]));
                if (got[(size_t) r * kDf2Targets * W + (size_t) s * W + c] != f2bf16_host(mean)) {
                    std::fprintf(stderr, "FAIL pack_prefill_tap_bf16%s mismatch\n", tag.c_str());
                    return false;
                }
            }
        }
    }
    std::printf("PASS %-36s exact\n", ("pack_prefill_tap_bf16" + tag).c_str());

    const int hb = W / 32;
    const size_t n_blocks = (size_t) W * kDf2Targets * hb;
    std::vector<uint8_t> fc_src(n_blocks * 34);
    for (size_t i = 0; i < fc_src.size(); ++i) fc_src[i] = (uint8_t) (i * 131u + 7u);
    uint8_t* d_fc_src = (uint8_t*) dmalloc(fc_src.size());
    uint8_t* d_fc_dst = (uint8_t*) dmalloc(fc_src.size());
    upload(d_fc_src, fc_src);
    dflash2_split_fc_q8(d_fc_src, d_fc_dst, nullptr, W);
    auto fc_got = download(d_fc_dst, fc_src.size());
    for (int row = 0; row < W; ++row) {
        for (int p = 0; p < kDf2Targets; ++p) {
            const size_t s_off = ((size_t) row * kDf2Targets * hb + (size_t) p * hb) * 34;
            const size_t d_off = (((size_t) p * W + row) * hb) * 34;
            if (std::memcmp(&fc_src[s_off], &fc_got[d_off], (size_t) hb * 34) != 0) {
                std::fprintf(stderr, "FAIL split_fc_q8%s mismatch\n", tag.c_str());
                return false;
            }
        }
    }
    std::printf("PASS %-36s exact\n", ("split_fc_q8" + tag).c_str());

    cudaFree(d_tap);
    cudaFree(d_bf16);
    cudaFree(d_R);
    cudaFree(d_fc_src);
    cudaFree(d_fc_dst);
    return true;
}

bool test_conv_and_norm(std::mt19937& rng, int W) {
    const std::string tag = "[" + std::to_string(W) + "]";
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    const int count = 2, block = kDf2Block, rows = count * block, n_drafts = 5;
    const int conv_groups = W / kDf2ConvGroup;
    const int dyn_dim = 4 * conv_groups;

    std::vector<float> anchor((size_t) count * W), mask(W);
    std::vector<float> z((size_t) rows * W);
    std::vector<float> dyn((size_t) rows * dyn_dim);
    std::vector<float> base(4 * W);
    std::vector<float> x0((size_t) rows * W), nw(W);
    for (float& v : anchor) v = dist(rng);
    for (float& v : mask) v = dist(rng);
    for (float& v : z) v = dist(rng);
    for (float& v : dyn) v = dist(rng);
    for (float& v : base) v = dist(rng);
    for (float& v : x0) v = dist(rng);
    for (float& v : nw) v = dist(rng);

    float* d_anc = (float*) dmalloc(anchor.size() * 4);
    float* d_msk = (float*) dmalloc(mask.size() * 4);
    float* d_in = (float*) dmalloc(x0.size() * 4);
    float* d_z = (float*) dmalloc(z.size() * 4);
    float* d_dyn = (float*) dmalloc(dyn.size() * 4);
    float* d_base = (float*) dmalloc(base.size() * 4);
    float* d_x1 = (float*) dmalloc(x0.size() * 4);
    float* d_x2 = (float*) dmalloc(x0.size() * 4);
    float* d_nw = (float*) dmalloc(nw.size() * 4);
    float* d_y = (float*) dmalloc(x0.size() * 4);
    float* d_xn = (float*) dmalloc(x0.size() * 4);
    uint16_t* d_bf = (uint16_t*) dmalloc(x0.size() * 2);
    void* d_hq = dmalloc((size_t) count * n_drafts * (W / 32) * 36);
    float* d_hd = (float*) dmalloc((size_t) count * n_drafts * W * 4);

    upload(d_anc, anchor);
    upload(d_msk, mask);
    upload(d_z, z);
    upload(d_dyn, dyn);
    upload(d_base, base);
    upload(d_x1, x0);
    upload(d_x2, x0);
    upload(d_nw, nw);

    dflash2_block_inputs_batch(d_anc, d_msk, block, count, d_in, nullptr, W);
    auto in_got = download(d_in, x0.size());
    for (int s = 0; s < count; ++s) {
        for (int t = 0; t < block; ++t) {
            const float* exp = (t == 0) ? (&anchor[(size_t) s * W]) : mask.data();
            if (std::memcmp(&in_got[((size_t) s * block + t) * W], exp, (size_t) W * 4) != 0) {
                std::fprintf(stderr, "FAIL block_inputs_batch%s mismatch\n", tag.c_str());
                return false;
            }
        }
    }
    std::printf("PASS %-36s exact\n", ("block_inputs_batch" + tag).c_str());

    dflash2_conv2_pack(d_z, d_dyn, dyn_dim, d_base, block, count, d_bf, d_y, nullptr, W);
    auto y_got = download(d_y, x0.size());
    std::vector<float> y_ref(x0.size());
    for (int r = 0; r < rows; ++r) {
        const int t = r % block;
        for (int c = 0; c < W; ++c) {
            const int g = c / kDf2ConvGroup;
            float acc = (base[c] + dyn[(size_t) r * dyn_dim + g]) * z[(size_t) r * W + c];
            if (t > 0)
                acc += (base[W + c] + dyn[(size_t) r * dyn_dim + conv_groups + g]) * z[(size_t) (r - 1) * W + c];
            y_ref[(size_t) r * W + c] = acc;
        }
    }
    if (!check_close("conv2_pack" + tag, y_got, y_ref, 1e-6f)) return false;

    dflash2_conv2_add(d_z, d_dyn, dyn_dim, d_base, block, count, d_x1, nullptr, W);
    dflash2_conv2_add_norm_pack(d_z, d_dyn, dyn_dim, d_base, block, count, d_x2, d_nw, 1e-6f, d_bf, d_xn, nullptr, W);
    auto x1 = download(d_x1, x0.size()), x2 = download(d_x2, x0.size()), xn = download(d_xn, x0.size());
    if (x1 != x2) {
        std::fprintf(stderr, "FAIL conv2_add vs conv2_add_norm_pack%s residual not bitwise equal!\n", tag.c_str());
        return false;
    }
    std::printf("PASS %-36s bitwise\n", ("conv2_add_vs_fused_norm" + tag).c_str());

    std::vector<float> xn_ref(x0.size());
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int c = 0; c < W; ++c) ss += (double) x1[(size_t) r * W + c] * x1[(size_t) r * W + c];
        const float inv = (float) (1.0 / std::sqrt(ss / W + 1e-6));
        for (int c = 0; c < W; ++c) xn_ref[(size_t) r * W + c] = x1[(size_t) r * W + c] * inv * nw[c];
    }
    if (!check_close("conv2_add_norm_pack_xn" + tag, xn, xn_ref, 1e-5f)) return false;

    dflash2_norm_draft_pack(d_x1, d_nw, 1e-6f, block, count, n_drafts, d_bf, d_hq, d_hd, nullptr, W);
    auto hd_got = download(d_hd, (size_t) count * n_drafts * W);
    std::vector<float> hd_ref((size_t) count * n_drafts * W);
    for (int s = 0; s < count; ++s) {
        for (int d = 0; d < n_drafts; ++d) {
            const int in_r = s * block + 1 + d;
            const int out_r = s * n_drafts + d;
            for (int c = 0; c < W; ++c) hd_ref[(size_t) out_r * W + c] = xn_ref[(size_t) in_r * W + c];
        }
    }
    if (!check_close("norm_draft_pack" + tag, hd_got, hd_ref, 1e-5f)) return false;

    cudaFree(d_anc);
    cudaFree(d_msk);
    cudaFree(d_in);
    cudaFree(d_z);
    cudaFree(d_dyn);
    cudaFree(d_base);
    cudaFree(d_x1);
    cudaFree(d_x2);
    cudaFree(d_nw);
    cudaFree(d_y);
    cudaFree(d_xn);
    cudaFree(d_bf);
    cudaFree(d_hq);
    cudaFree(d_hd);
    return true;
}

bool test_qk_and_kv_commit(std::mt19937& rng, int H, int KVH) {
    const std::string tag = "[" + std::to_string(H) + "x" + std::to_string(KVH) + "]";
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    const int count = 2, block = kDf2Block, rows = count * block, cap = 64;
    const int Q = H * kDf2HeadDim, KV = KVH * kDf2HeadDim;
    const float eps = 1e-6f, rope_base = 10000000.0f;

    std::vector<float> q((size_t) rows * Q), kb((size_t) rows * KV), vb((size_t) rows * KV);
    std::vector<float> qn(kDf2HeadDim), kn(kDf2HeadDim);
    for (float& v : q) v = dist(rng);
    for (float& v : kb) v = dist(rng);
    for (float& v : vb) v = dist(rng);
    for (float& v : qn) v = 0.5f + std::fabs(dist(rng));
    for (float& v : kn) v = 0.5f + std::fabs(dist(rng));
    std::vector<int32_t> meta = {3, 10, 9, 30};

    float* d_q = (float*) dmalloc(q.size() * 4);
    float* d_kb = (float*) dmalloc(kb.size() * 4);
    float* d_vb = (float*) dmalloc(vb.size() * 4);
    float* d_qn = (float*) dmalloc(qn.size() * 4);
    float* d_kn = (float*) dmalloc(kn.size() * 4);
    int32_t* d_meta = (int32_t*) dmalloc(meta.size() * 4);
    float* d_qout = (float*) dmalloc(q.size() * 4);
    uint16_t* d_k0 = (uint16_t*) dmalloc((size_t) cap * KV * 2);
    uint16_t* d_v0 = (uint16_t*) dmalloc((size_t) cap * KV * 2);
    uint16_t* d_k1 = (uint16_t*) dmalloc((size_t) cap * KV * 2);
    uint16_t* d_v1 = (uint16_t*) dmalloc((size_t) cap * KV * 2);
    uint16_t* d_kc = (uint16_t*) dmalloc((size_t) cap * KV * 2);
    uint16_t* d_vc = (uint16_t*) dmalloc((size_t) cap * KV * 2);
    cudaMemset(d_k0, 0, (size_t) cap * KV * 2);
    cudaMemset(d_v0, 0, (size_t) cap * KV * 2);
    cudaMemset(d_k1, 0, (size_t) cap * KV * 2);
    cudaMemset(d_v1, 0, (size_t) cap * KV * 2);
    cudaMemset(d_kc, 0, (size_t) cap * KV * 2);
    cudaMemset(d_vc, 0, (size_t) cap * KV * 2);

    upload(d_q, q);
    upload(d_kb, kb);
    upload(d_vb, vb);
    upload(d_qn, qn);
    upload(d_kn, kn);
    upload(d_meta, meta);

    Df2BatchKv kv{};
    kv.k[0] = d_k0;
    kv.v[0] = d_v0;
    kv.k[1] = d_k1;
    kv.v[1] = d_v1;
    dflash2_block_qk_prep_batch(d_q, d_kb, d_vb, d_qn, d_kn, eps, rope_base, d_meta, block, count, d_qout, kv, cap,
                                nullptr, H, KVH);

    // Commit first sequence's 8 rows via kv_commit_batch at positions 10..17 and verify bitwise match on K/V!
    std::vector<int32_t> pos(block);
    for (int t = 0; t < block; ++t) pos[t] = meta[1] + t;
    int32_t* d_pos = (int32_t*) dmalloc(pos.size() * 4);
    upload(d_pos, pos);
    Df2CommitSegs segs{};
    segs.k[0] = d_kc;
    segs.v[0] = d_vc;
    dflash2_kv_commit_batch(d_kb, d_vb, d_kn, eps, rope_base, d_pos, segs, cap, block, nullptr, KVH);

    auto q_got = download(d_qout, q.size());
    auto k0_got = download(d_k0, (size_t) cap * KV);
    auto v0_got = download(d_v0, (size_t) cap * KV);
    auto kc_got = download(d_kc, (size_t) cap * KV);
    auto vc_got = download(d_vc, (size_t) cap * KV);
    if (k0_got != kc_got || v0_got != vc_got) {
        std::fprintf(stderr, "FAIL kv_commit_batch vs block_qk_prep_batch%s mismatch\n", tag.c_str());
        return false;
    }

    std::vector<float> q_ref(q.size());
    for (int r = 0; r < rows; ++r) {
        const int s = r / block, t = r % block;
        const int p = meta[2 * s + 1] + t;
        for (int h = 0; h < H; ++h) {
            const float* src = &q[((size_t) r * H + h) * kDf2HeadDim];
            double ss = 0.0;
            for (int d = 0; d < kDf2HeadDim; ++d) ss += (double) src[d] * src[d];
            const float inv = (float) (1.0 / std::sqrt(ss / kDf2HeadDim + eps));
            float normed[kDf2HeadDim];
            for (int d = 0; d < kDf2HeadDim; ++d) normed[d] = src[d] * inv * qn[d];
            for (int i = 0; i < 64; ++i) {
                const float freq = (float) std::pow((double) rope_base, -2.0 * (double) i / (double) kDf2HeadDim);
                const float ang = (float) p * freq;
                const float cs = std::cos(ang), sn = std::sin(ang);
                q_ref[((size_t) r * H + h) * kDf2HeadDim + i] = normed[i] * cs - normed[i + 64] * sn;
                q_ref[((size_t) r * H + h) * kDf2HeadDim + i + 64] = normed[i] * sn + normed[i + 64] * cs;
            }
        }
    }
    if (!check_close("block_qk_prep_and_kv_commit" + tag, q_got, q_ref, 2e-5f)) return false;

    // Verify 5-layer fused dflash2_kv_commit_slots_layers matches 5 separate dflash2_kv_commit_slots launches bitwise!
    {
        constexpr int kL = 5, kSlots = 2;
        std::vector<float> kbL((size_t) kL * rows * KV), vbL((size_t) kL * rows * KV), knL((size_t) kL * kDf2HeadDim);
        for (float& v : kbL) v = dist(rng);
        for (float& v : vbL) v = dist(rng);
        for (float& v : knL) v = 0.5f + std::abs(dist(rng));
        float* d_kbL = (float*) dmalloc(kbL.size() * 4);
        float* d_vbL = (float*) dmalloc(vbL.size() * 4);
        float* d_knL = (float*) dmalloc(knL.size() * 4);
        upload(d_kbL, kbL);
        upload(d_vbL, vbL);
        upload(d_knL, knL);

        const size_t ring_elems = (size_t) kL * kSlots * cap * KV;
        uint16_t* d_rk_ref = (uint16_t*) dmalloc(ring_elems * 2);
        uint16_t* d_rv_ref = (uint16_t*) dmalloc(ring_elems * 2);
        uint16_t* d_rk_fus = (uint16_t*) dmalloc(ring_elems * 2);
        uint16_t* d_rv_fus = (uint16_t*) dmalloc(ring_elems * 2);

        std::vector<Df2CommitSlot> h_ref(kL * kSlots), h_fus(kL * kSlots);
        Df2CommitNorms norms{};
        for (int l = 0; l < kL; ++l) {
            norms.k_norm[l] = d_knL + (size_t) l * kDf2HeadDim;
            for (int si = 0; si < kSlots; ++si) {
                const size_t off = ((size_t) (l * kSlots + si)) * cap * KV;
                const int64_t p0 = si == 0 ? 11 : 47;
                const int32_t r0 = si == 0 ? 0 : block;
                const int32_t n_s = si == 0 ? 5 : 7;
                h_ref[l * kSlots + si] = {d_rk_ref + off, d_rv_ref + off, p0, r0, n_s};
                h_fus[l * kSlots + si] = {d_rk_fus + off, d_rv_fus + off, p0, r0, n_s};
            }
        }
        Df2CommitSlot* d_sref = (Df2CommitSlot*) dmalloc(h_ref.size() * sizeof(Df2CommitSlot));
        Df2CommitSlot* d_sfus = (Df2CommitSlot*) dmalloc(h_fus.size() * sizeof(Df2CommitSlot));
        upload(d_sref, h_ref);
        upload(d_sfus, h_fus);

        for (int l = 0; l < kL; ++l) {
            dflash2_kv_commit_slots(d_kbL + (size_t) l * rows * KV, d_vbL + (size_t) l * rows * KV, norms.k_norm[l],
                                    eps, rope_base, d_sref + l * kSlots, kSlots, 7, cap, nullptr, KVH);
        }
        dflash2_kv_commit_slots_layers(d_kbL, d_vbL, norms, kL, rows, eps, rope_base, d_sfus, kSlots, 7, cap, nullptr,
                                       KVH);

        auto rk_ref_h = download(d_rk_ref, ring_elems);
        auto rv_ref_h = download(d_rv_ref, ring_elems);
        auto rk_fus_h = download(d_rk_fus, ring_elems);
        auto rv_fus_h = download(d_rv_fus, ring_elems);
        cudaFree(d_kbL);
        cudaFree(d_vbL);
        cudaFree(d_knL);
        cudaFree(d_rk_ref);
        cudaFree(d_rv_ref);
        cudaFree(d_rk_fus);
        cudaFree(d_rv_fus);
        cudaFree(d_sref);
        cudaFree(d_sfus);
        if (rk_ref_h != rk_fus_h || rv_ref_h != rv_fus_h) {
            std::fprintf(stderr, "FAIL kv_commit_slots_layers vs 5x kv_commit_slots%s mismatch\n", tag.c_str());
            return false;
        }
    }

    cudaFree(d_q);
    cudaFree(d_kb);
    cudaFree(d_vb);
    cudaFree(d_qn);
    cudaFree(d_kn);
    cudaFree(d_meta);
    cudaFree(d_qout);
    cudaFree(d_k0);
    cudaFree(d_v0);
    cudaFree(d_k1);
    cudaFree(d_v1);
    cudaFree(d_kc);
    cudaFree(d_vc);
    cudaFree(d_pos);
    return true;
}

bool test_top_select(std::mt19937& rng, int W) {
    const std::string tag = "[" + std::to_string(W) + "]";
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    const int count = 2, n_drafts = 4, n_vocab = 16384;
    const int rows = count * n_drafts;

    std::vector<float> logits((size_t) rows * n_vocab);
    std::vector<float> g((size_t) rows * kDf2Rank);
    std::vector<uint16_t> pred((size_t) n_vocab * kDf2Rank), succ((size_t) n_vocab * kDf2Rank);
    for (float& v : logits) v = dist(rng) * 3.f;
    for (float& v : g) v = dist(rng) * 0.25f;
    for (uint16_t& u : pred) u = f2bf16_host(dist(rng) * 0.2f);
    for (uint16_t& u : succ) u = f2bf16_host(dist(rng) * 0.2f);
    std::vector<int32_t> meta = {5, 100, 12, 200};

    float* d_logits = (float*) dmalloc(logits.size() * 4);
    float* d_g = (float*) dmalloc(g.size() * 4);
    uint16_t* d_pred = (uint16_t*) dmalloc(pred.size() * 2);
    uint16_t* d_succ = (uint16_t*) dmalloc(succ.size() * 2);
    int32_t* d_meta = (int32_t*) dmalloc(meta.size() * 4);
    const size_t sb = dflash2_top16_scratch_bytes(rows, n_vocab);
    void* d_scr = dmalloc(sb);
    int32_t* d_cand = (int32_t*) dmalloc((size_t) rows * 2 * kDf2TopK * 4);
    float* d_lse = (float*) dmalloc((size_t) rows * 2 * 4);
    int32_t* d_ids = (int32_t*) dmalloc((size_t) count * n_drafts * 4);
    float* d_conf = (float*) dmalloc((size_t) count * n_drafts * 4);

    upload(d_logits, logits);
    upload(d_g, g);
    upload(d_pred, pred);
    upload(d_succ, succ);
    upload(d_meta, meta);

    dflash2_top16(d_logits, n_vocab, 0.0f, nullptr, false, nullptr, rows, d_scr, sb, d_cand, d_lse, nullptr, W);
    dflash2_select(d_meta, 2, d_cand, d_lse, d_g, d_pred, d_succ, count, n_drafts, 0.0f, d_ids, n_drafts, d_conf,
                   n_drafts, nullptr);
    auto ids_got = download(d_ids, (size_t) count * n_drafts);
    auto conf_got = download(d_conf, (size_t) count * n_drafts);

    std::vector<float> conf_ref((size_t) count * n_drafts);
    for (int s = 0; s < count; ++s) {
        int32_t prev = meta[2 * s];
        for (int d = 0; d < n_drafts; ++d) {
            const int r = s * n_drafts + d;
            std::vector<std::pair<float, int>> all(n_vocab);
            for (int v = 0; v < n_vocab; ++v) all[v] = {-logits[(size_t) r * n_vocab + v], v};
            std::partial_sort(all.begin(), all.begin() + kDf2TopK, all.end());
            float best = -INFINITY;
            int bi = -1;
            std::vector<float> sc16(kDf2TopK);
            double tail_sum = 0.0;
            std::vector<bool> in16(n_vocab, false);
            for (int k = 0; k < kDf2TopK; ++k) {
                const int id = all[k].second;
                in16[id] = true;
                double dot = 0.0;
                for (int j = 0; j < kDf2Rank; ++j)
                    dot += (double) bf16f_host(pred[(size_t) prev * kDf2Rank + j]) * g[(size_t) r * kDf2Rank + j] *
                           bf16f_host(succ[(size_t) id * kDf2Rank + j]);
                sc16[k] = logits[(size_t) r * n_vocab + id] + (float) dot;
                if (sc16[k] > best || (sc16[k] == best && id < bi)) {
                    best = sc16[k];
                    bi = id;
                }
            }
            double z = 0.0;
            for (int k = 0; k < kDf2TopK; ++k) z += std::exp((double) sc16[k] - best);
            for (int v = 0; v < n_vocab; ++v)
                if (!in16[v]) tail_sum += std::exp((double) logits[(size_t) r * n_vocab + v] - best);
            conf_ref[(size_t) r] = (float) (1.0 / (z + tail_sum));
            if (ids_got[(size_t) r] != bi) {
                std::fprintf(stderr, "FAIL select%s id mismatch at (%d,%d): got %d vs %d\n", tag.c_str(), s, d,
                             ids_got[(size_t) r], bi);
                return false;
            }
            prev = bi;
        }
    }
    if (!check_close("select_confidence" + tag, conf_got, conf_ref, 1e-4f)) return false;

    cudaFree(d_logits);
    cudaFree(d_g);
    cudaFree(d_pred);
    cudaFree(d_succ);
    cudaFree(d_meta);
    cudaFree(d_scr);
    cudaFree(d_cand);
    cudaFree(d_lse);
    cudaFree(d_ids);
    cudaFree(d_conf);
    return true;
}

bool test_fused_gr_tap_mean(std::mt19937& rng, int shape_idx) {
    const int prev_shape = active_shape_index_ref();
    active_shape_index_ref() = shape_idx;
    const Shape& sh = active_shape();
    const std::string tag = "[" + std::to_string(sh.embd) + "]";
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    const int n_tok = 3, hc = 4, n_embd = sh.embd, lr = sh.lr, D = hc * n_embd;
    std::vector<float> R((size_t) n_tok * D), bo((size_t) n_tok * n_embd), injp((size_t) n_tok * hc);
    std::vector<float> wn(D);
    std::vector<uint16_t> wd((size_t) lr * D), wu((size_t) D * lr), wi((size_t) hc * D);
    for (float& v : R) v = dist(rng);
    for (float& v : bo) v = dist(rng);
    for (float& v : injp) v = dist(rng);
    for (float& v : wn) v = dist(rng);
    for (uint16_t& u : wd) u = f2bf16_host(dist(rng) * 0.05f);
    for (uint16_t& u : wu) u = f2bf16_host(dist(rng) * 0.05f);
    for (uint16_t& u : wi) u = f2bf16_host(dist(rng) * 0.05f);

    float* d_R = (float*) dmalloc(R.size() * 4);
    float* d_bo = (float*) dmalloc(bo.size() * 4);
    float* d_injp = (float*) dmalloc(injp.size() * 4);
    float* d_wn = (float*) dmalloc(wn.size() * 4);
    uint16_t* d_wd = (uint16_t*) dmalloc(wd.size() * 2);
    uint16_t* d_wu = (uint16_t*) dmalloc(wu.size() * 2);
    uint16_t* d_wi = (uint16_t*) dmalloc(wi.size() * 2);
    float* d_lo = (float*) dmalloc((size_t) n_tok * lr * 4);
    float* d_rs = (float*) dmalloc((size_t) n_tok * hc * 4);
    float* d_injo = (float*) dmalloc((size_t) n_tok * hc * 4);
    float* d_mix = (float*) dmalloc((size_t) n_tok * n_embd * 4);
    float* d_xn = (float*) dmalloc((size_t) n_tok * D * 4);
    float* d_tap = (float*) dmalloc((size_t) n_tok * n_embd * 4);

    upload(d_R, R);
    upload(d_bo, bo);
    upload(d_injp, injp);
    upload(d_wn, wn);
    upload(d_wd, wd);
    upload(d_wu, wu);
    upload(d_wi, wi);

    std::vector<FusedGrArgs> args((size_t) n_tok);
    for (int t = 0; t < n_tok; ++t) {
        args[(size_t) t] = {
            d_R + (size_t) t * D,
            d_R + (size_t) t * D,
            true,
            d_bo + (size_t) t * n_embd,
            d_injp + (size_t) t * hc,
            d_wn,
            d_wd,
            d_wu,
            d_wi,
            1e-6f,
            d_lo + (size_t) t * lr,
            d_rs + (size_t) t * hc,
            d_injo + (size_t) t * hc,
            d_mix + (size_t) t * n_embd,
            d_tap + (size_t) t * n_embd,
        };
    }
    basalt::kernels::fused_gr_read_multi(args.data(), n_tok, d_xn, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) std::abort();
    active_shape_index_ref() = prev_shape;
    auto got = download(d_tap, (size_t) n_tok * n_embd);

    std::vector<float> ref((size_t) n_tok * n_embd);
    for (int t = 0; t < n_tok; ++t) {
        for (int d = 0; d < n_embd; ++d) {
            float sr = 0.f;
            for (int c = 0; c < hc; ++c) {
                const float g = 2.f / (1.f + std::exp(-injp[(size_t) t * hc + c] / (float) hc));
                sr += R[(size_t) t * D + (size_t) c * n_embd + d] + bo[(size_t) t * n_embd + d] * g;
            }
            ref[(size_t) t * n_embd + d] = sr / (float) hc;
        }
    }
    const bool ok = check_close("fused_gr_tap_mean" + tag, got, ref, 1e-5f);

    cudaFree(d_R);
    cudaFree(d_bo);
    cudaFree(d_injp);
    cudaFree(d_wn);
    cudaFree(d_wd);
    cudaFree(d_wu);
    cudaFree(d_wi);
    cudaFree(d_lo);
    cudaFree(d_rs);
    cudaFree(d_injo);
    cudaFree(d_mix);
    cudaFree(d_xn);
    cudaFree(d_tap);
    return ok;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::printf("SKIP: no CUDA GPU\n");
        return 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major < 8) {
        std::printf("SKIP: requires SM 8.0+\n");
        return 77;
    }
    std::mt19937 rng(42);
    for (const auto& [w, h, kvh, sh] : std::vector<std::tuple<int, int, int, int>>{
             {kDf2Width, kDf2Heads, kDf2KvHeads, kFlashShape},
             {kDf2WidthA3b, kDf2HeadsA3b, kDf2KvHeadsA3b, kA3bShape}}) {
        if (!test_pack_and_split(rng, w)) return 1;
        if (!test_conv_and_norm(rng, w)) return 1;
        if (!test_qk_and_kv_commit(rng, h, kvh)) return 1;
        if (!test_top_select(rng, w)) return 1;
        if (!test_fused_gr_tap_mean(rng, sh)) return 1;
    }
    return 0;
}
