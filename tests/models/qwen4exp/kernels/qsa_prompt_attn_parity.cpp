// tests/models/qwen4exp/kernels/qsa_prompt_attn_parity.cpp - the tensor-core prompt attention (qsa_prompt_attn.hpp)
// against the FP32 kernel it replaces (`qsa_decode_attn_batch`) and an FP64 host reference (GPU, synthetic, no model).
//
// Int8, FP16 and Q4_0 pools with random codes, scales and queries; selections shaped like the prompt path's (the 2,051
// widest, a recent window plus older cells that drift slowly from one query to the next, so neighbours share most
// of them as they do in a real prompt; short contexts take every cell). Checks:
//   1. against FP64, the new kernel's error is no larger than a small multiple of the old kernel's (both FP32 math);
//      int8 and fp16 KV take FP16 q and p (FP32 accumulation) and are bounded at 1.5e-3 of the output scale instead;
//   2. the new and old outputs agree to a relative 1e-4 of the output scale (int8 and fp16 KV: 2e-3);
//   3. a query's output is bitwise the same when it is computed in a different batch at a different position (nine
//      sub-batches: off the tile grid, a batch of one, the chunk's tail);
//   4. int8 and fp16 KV: the gated entry (`qsa_prompt_attn_gated`) is bitwise the new kernel followed by the prompt
//      path's `gate_attn`;
// then times both over a prompt chunk (the old one in batches of 32, as src/models/qwen4exp/prefill/qsa.cpp calls it).
// Usage: qsa_prompt_attn_parity [context=32768] [queries=2048] [reps=5]
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/kernels/kv_k8v5.cuh"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
float h2f(uint16_t b) { __half h; *reinterpret_cast<uint16_t*>(&h) = b; return __half2float(h); }
uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }
uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
void host_fwht256(double (&vec)[256]) {
    for (double& x : vec) x *= 1.0 / 16.0;
    for (int h = 1; h < 256; h <<= 1) {
        for (int i = 0; i < 256; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                const double u = vec[i + j], v = vec[i + j + h];
                vec[i + j] = u + v;
                vec[i + j + h] = u - v;
            }
        }
    }
}

int run_k8v5() {
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head_kv = 2;
    s.n_head = 16;
    s.head_dim = 256;
    s.idx_block = 4;
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t ctx = 8192, nq = 16;
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    const int64_t kstride = (int64_t) k::kv8_key_bytes((uint64_t) HD);
    const int64_t vstride = (int64_t) k::kv8_value_bytes((uint64_t) HD);
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> byte(0, 255), q8c(-127, 127), q5c(0, 31);
    std::uniform_real_distribution<float> kd(0.005f, 0.03f), vm(-0.4f, 0.4f);

    std::vector<uint8_t> kq80((size_t) (rows * kstride), 0), vq51((size_t) (rows * vstride), 0);
    for (int64_t r = 0; r < rows; ++r) {
        for (int b = 0; b < 8; ++b) {
            k::block_q8_0_kv kb{};
            kb.d = f2h(kd(rng));
            for (int e = 0; e < 32; ++e) kb.qs[e] = (int8_t) q8c(rng);
            std::memcpy(kq80.data() + r * kstride + b * sizeof(kb), &kb, sizeof(kb));

            k::block_q5_1_kv vb{};
            vb.d = f2h(kd(rng));
            vb.m = f2h(vm(rng));
            uint32_t qh = 0;
            for (int e = 0; e < 32; ++e) {
                const int code = q5c(rng);
                if (code & 16) qh |= 1u << e;
                if (e < 16) vb.qs[e] = (uint8_t) (code & 15);
                else vb.qs[e - 16] |= (uint8_t) ((code & 15) << 4);
            }
            for (int j = 0; j < 4; ++j) vb.qh[j] = (uint8_t) (qh >> (8 * j));
            std::memcpy(vq51.data() + r * vstride + b * sizeof(vb), &vb, sizeof(vb));
        }
    }
    auto k8_val = [&](int64_t row, int64_t d) {
        k::block_q8_0_kv kb{};
        std::memcpy(&kb, kq80.data() + row * kstride + (d / 32) * sizeof(kb), sizeof(kb));
        return (double) kb.qs[d % 32] * h2f(kb.d);
    };
    auto v5_val = [&](int64_t row, int64_t d) {
        k::block_q5_1_kv vb{};
        std::memcpy(&vb, vq51.data() + row * vstride + (d / 32) * sizeof(vb), sizeof(vb));
        const int e = (int) (d % 32);
        const uint32_t qh = (uint32_t) vb.qh[0] | ((uint32_t) vb.qh[1] << 8) | ((uint32_t) vb.qh[2] << 16) |
                            ((uint32_t) vb.qh[3] << 24);
        const int code = ((vb.qs[e & 15] >> (e < 16 ? 0 : 4)) & 15) | (int) (((qh >> e) & 1u) << 4);
        return h2f(vb.d) * (double) code + h2f(vb.m);
    };

    std::vector<int32_t> table(pages);
    for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
    std::shuffle(table.begin(), table.end(), rng);

    const int64_t cap = k::qsa_selection_width(ctx, s);
    std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
    // Tile 0 (q = 0..7): shared 64 cells (16 blocks <= ULIMIT) -> union_attn_kernel unless BASALT_QSA_UNION_CAP=1.
    for (int64_t i = 0; i < 8; ++i) {
        steps[i * k::kStepCount + k::kStepWidth] = 64;
        for (int64_t c = 0; c < 64; ++c) ids[i * cap + c] = (int32_t) c;
    }
    // Tile 1 (q = 8..15): 200 disjoint 4-cell blocks per query (1600 blocks > ULIMIT) -> split_d_kernel.
    for (int64_t i = 8; i < 16; ++i) {
        const int64_t q_loc = i - 8;
        steps[i * k::kStepCount + k::kStepWidth] = 800;
        for (int64_t blk = 0; blk < 200; ++blk) {
            const int64_t cell0 = (q_loc + blk * 8) * 4;
            for (int r = 0; r < 4; ++r) ids[i * cap + blk * 4 + r] = (int32_t) (cell0 + r);
        }
    }

    std::vector<float> q((size_t) (nq * NH * HD)), qf((size_t) (nq * NH * 2 * HD));
    for (auto& x : q) x = nd(rng) * 1.5f;
    for (auto& x : qf) x = nd(rng) * 2.0f;
    std::vector<uint16_t> q_bf(q.size()), qf_bf(qf.size());
    for (size_t i = 0; i < q.size(); ++i) q_bf[i] = f2bf(q[i]);
    for (size_t i = 0; i < qf.size(); ++i) qf_bf[i] = f2bf(qf[i]);

    k::QsaAttnPools pl;
    pl.k_q80 = up(kq80);
    pl.v_q51 = up(vq51);
    pl.page_table = up(table);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const float* d_q = up(q);
    const float* d_qf = up(qf);
    const uint16_t* d_q_bf = up(q_bf);
    const uint16_t* d_qf_bf = up(qf_bf);
    const uint64_t sc_bytes = k::qsa_prompt_union_scratch_bytes(nq);
    void* d_scratch = nullptr;
    float *d_attn = nullptr, *d_q_scales = nullptr;
    uint16_t *d_o16_f32 = nullptr, *d_o16_bf = nullptr;
    int8_t* d_q_codes = nullptr;
    ck(cudaMalloc(&d_scratch, sc_bytes), "k8v5 scratch");
    ck(cudaMalloc(&d_attn, (size_t) nq * NH * HD * sizeof(float)), "k8v5 attn");
    ck(cudaMalloc(&d_o16_f32, (size_t) nq * NH * HD * sizeof(uint16_t)), "k8v5 o16 f32");
    ck(cudaMalloc(&d_o16_bf, (size_t) nq * NH * HD * sizeof(uint16_t)), "k8v5 o16 bf");
    ck(cudaMalloc(&d_q_codes, (size_t) nq * NH * HD * sizeof(int8_t)), "k8v5 q_codes");
    ck(cudaMalloc(&d_q_scales, (size_t) nq * sizeof(float)), "k8v5 q_scales");

    if (!k::qsa_prompt_attn_union(d_q, pl, d_ids, d_steps, cap, s, d_attn, nullptr, nullptr, nq, d_scratch, sc_bytes,
                                  nullptr) ||
        !k::qsa_prompt_attn_union(d_q, pl, d_ids, d_steps, cap, s, nullptr, d_qf, d_o16_f32, nq, d_scratch, sc_bytes,
                                  nullptr) ||
        !k::qsa_prompt_attn_union_bf16(d_q_bf, pl, d_ids, d_steps, cap, s, d_qf_bf, d_o16_bf, nq, d_scratch, sc_bytes,
                                       nullptr, d_q_codes, d_q_scales)) {
        std::fprintf(stderr, "qsa_prompt_attn_union refused k8v5 pools\n");
        std::exit(2);
    }
    ck(cudaDeviceSynchronize(), "k8v5 run");

    std::vector<float> h_attn((size_t) nq * NH * HD), h_q_scales((size_t) nq);
    std::vector<uint16_t> h_o16_f32((size_t) nq * NH * HD), h_o16_bf((size_t) nq * NH * HD);
    std::vector<int8_t> h_q_codes((size_t) nq * NH * HD);
    ck(cudaMemcpy(h_attn.data(), d_attn, h_attn.size() * sizeof(float), cudaMemcpyDeviceToHost), "down attn");
    ck(cudaMemcpy(h_o16_f32.data(), d_o16_f32, h_o16_f32.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "down o16 f32");
    ck(cudaMemcpy(h_o16_bf.data(), d_o16_bf, h_o16_bf.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "down o16 bf");
    ck(cudaMemcpy(h_q_codes.data(), d_q_codes, h_q_codes.size() * sizeof(int8_t), cudaMemcpyDeviceToHost), "down q_codes");
    ck(cudaMemcpy(h_q_scales.data(), d_q_scales, h_q_scales.size() * sizeof(float), cudaMemcpyDeviceToHost), "down q_scales");

    auto ref_for = [&](bool is_bf) {
        double max_err = 0.0, max_scale = 0.0;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t w = steps[i * k::kStepCount + k::kStepWidth];
            const int32_t* sel = ids.data() + i * cap;
            for (int64_t h = 0; h < NH; ++h) {
                const int64_t kvh = h / (NH / NKV);
                std::vector<double> sco((size_t) w);
                double mx = -1e300;
                for (int64_t c = 0; c < w; ++c) {
                    const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                    double a = 0.0;
                    for (int64_t d = 0; d < HD; ++d) {
                        const double qv = is_bf ? (double) bf2f(q_bf[(i * NH + h) * HD + d])
                                                : (double) q[(i * NH + h) * HD + d];
                        a += qv * k8_val(row, d);
                    }
                    sco[c] = a / 16.0;
                    mx = std::max(mx, sco[c]);
                }
                double l = 0.0;
                for (auto& x : sco) { x = std::exp(x - mx); l += x; }
                double out[256] = {};
                for (int64_t d = 0; d < HD; ++d) {
                    double a = 0.0;
                    for (int64_t c = 0; c < w; ++c) {
                        const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                        a += sco[c] * v5_val(row, d);
                    }
                    out[d] = a / l;
                }
                host_fwht256(out);
                for (int64_t d = 0; d < HD; ++d) {
                    const size_t at = (size_t) ((i * NH + h) * HD + d);
                    const double r = out[d];
                    if (!is_bf) {
                        max_scale = std::max(max_scale, std::fabs(r));
                        max_err = std::max(max_err, std::fabs((double) h_attn[at] - r));
                    }
                    const double gv = is_bf ? (double) bf2f(qf_bf[(i * NH + h) * 512 + 256 + d])
                                            : (double) qf[(i * NH + h) * 512 + 256 + d];
                    const double rg = r / (1.0 + std::exp(-gv));
                    max_scale = std::max(max_scale, std::fabs(rg));
                    const double got_g = (double) h2f(is_bf ? h_o16_bf[at] : h_o16_f32[at]);
                    max_err = std::max(max_err, std::fabs(got_g - rg));
                }
            }
        }
        return std::pair<double, double>{max_err, max_scale};
    };

    const auto [err_f32, scale_f32] = ref_for(false);
    const auto [err_bf, scale_bf] = ref_for(true);

    bool rowq_ok = true;
    for (int64_t i = 0; i < nq; ++i) {
        float amax = 0.0f;
        for (int64_t j = 0; j < NH * HD; ++j) amax = std::max(amax, std::fabs(h2f(h_o16_bf[i * NH * HD + j])));
        const float expected_scale = amax / 127.0f;
        if (std::fabs(h_q_scales[i] - expected_scale) > 1e-6f * std::max(1.0f, expected_scale)) rowq_ok = false;
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int64_t j = 0; j < NH * HD; ++j) {
            const float scaled = h2f(h_o16_bf[i * NH * HD + j]) * inv;
            const int qexp = (int) std::max(-127.0f, std::min(127.0f, std::nearbyintf(scaled)));
            if (std::abs((int) h_q_codes[i * NH * HD + j] - qexp) > 1) rowq_ok = false;
        }
    }

    const bool ok = err_f32 <= 3e-3 * scale_f32 && err_bf <= 3e-3 * scale_bf && rowq_ok;
    const char* cap_env = std::getenv("BASALT_QSA_UNION_CAP");
    std::printf("%s k8v5 union+splitD (cap=%s): BF=false err %.3g (scale %.3g); BF=true err %.3g (scale %.3g); rowq=%s\n",
                ok ? "PASS" : "FAIL", cap_env ? cap_env : "1280", err_f32, scale_f32, err_bf, scale_bf,
                rowq_ok ? "ok" : "FAIL");

    cudaFree((void*) pl.k_q80); cudaFree((void*) pl.v_q51); cudaFree((void*) pl.page_table);
    cudaFree((void*) d_ids); cudaFree((void*) d_steps); cudaFree((void*) d_q); cudaFree((void*) d_qf);
    cudaFree((void*) d_q_bf); cudaFree((void*) d_qf_bf); cudaFree(d_scratch); cudaFree(d_attn);
    cudaFree(d_o16_f32); cudaFree(d_o16_bf); cudaFree(d_q_codes); cudaFree(d_q_scales);
    return ok ? 0 : 1;
}

int run(int fmt, int64_t ctx, int64_t nq, int reps) {   // fmt 1 int8, 0 fp16, 2 q4_0
    if (fmt == 2) {   // mode 4 (Q4_0 KV) needs int8 tensor cores: without them the dispatcher keeps the old kernel
        int dev = 0, major = 0;
        ck(cudaGetDevice(&dev), "device");
        ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc");
        if (major < 8) {
            std::printf("SKIP q4_0 ctx %lld: the tensor-core kernel takes Q4_0 KV with int8 tensor cores only (this device: compute capability major %d)\n",
                        (long long) ctx, major);
            return 0;
        }
    }
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    std::mt19937 rng(1234 + fmt);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.005f, 0.03f);
    // pools; page table a shuffled permutation (the readers must follow it)
    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ks, vs, kh, vh;
    std::vector<uint8_t> k4, v4;   // q4_0: 8 blocks of {fp16 d, 16 code bytes} per row (kv_q4.hpp)
    constexpr int64_t B4 = 18, ROW4 = 8 * B4;
    if (fmt == 2) {
        std::uniform_int_distribution<int> byte(0, 255);
        // the scales as a q4_0 pool holds them: signed (ggml's d = max / -8) and spread over two decades, so a chunk's
        // cells mix signs and magnitudes (a positive-only bound on them overflowed FP16 on real K/V)
        std::uniform_real_distribution<float> lg(std::log(0.01f), std::log(1.0f));
        auto sc4 = [&](std::mt19937& r) { return std::exp(lg(r)) * (byte(r) & 1 ? -1.0f : 1.0f); };
        k4.resize(rows * ROW4); v4.resize(rows * ROW4);
        for (auto* pool : {&k4, &v4})
            for (int64_t b = 0; b < rows * 8; ++b) {
                const uint16_t d = f2h(sc4(rng));
                std::memcpy(pool->data() + b * B4, &d, 2);
                for (int j = 0; j < 16; ++j) (*pool)[b * B4 + 2 + j] = (uint8_t) byte(rng);
            }
    } else if (fmt == 1) {
        kq.resize(rows * HD); vq.resize(rows * HD); ks.resize(rows * 4); vs.resize(rows * 4);
        for (auto& x : kq) x = (int8_t) code(rng);
        for (auto& x : vq) x = (int8_t) code(rng);
        for (auto& x : ks) x = f2h(sc(rng));
        for (auto& x : vs) x = f2h(sc(rng));
    } else {
        kh.resize(rows * HD); vh.resize(rows * HD);
        for (auto& x : kh) x = f2h(nd(rng) * 1.5f);
        for (auto& x : vh) x = f2h(nd(rng));
    }
    std::vector<int32_t> table(pages);
    for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
    std::shuffle(table.begin(), table.end(), rng);
    // queries at positions ctx - nq .. ctx - 1
    const int64_t cap = k::qsa_selection_width(ctx, s);
    std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
    std::vector<float> q((size_t) (nq * NH * HD));
    for (auto& x : q) x = nd(rng) * 2.0f;
    std::vector<int32_t> old_cells;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t pos = ctx - nq + i, nkv = pos + 1;
        const int64_t w = k::qsa_selection_width(nkv, s);
        int32_t* sel = ids.data() + i * cap;
        steps[i * k::kStepCount + k::kStepWidth] = (int32_t) w;
        if (w == nkv) {
            for (int64_t c = 0; c < w; ++c) sel[c] = (int32_t) c;
            continue;
        }
        const int64_t recent = 512, older = w - recent;
        if ((int64_t) old_cells.size() != older) {   // the older cells: a set that drifts ~3% per query
            std::vector<int32_t> all((size_t) (nkv - recent));
            for (int64_t c = 0; c < nkv - recent; ++c) all[c] = (int32_t) c;
            std::shuffle(all.begin(), all.end(), rng);
            old_cells.assign(all.begin(), all.begin() + older);
        } else {
            std::uniform_int_distribution<int64_t> pick(0, older - 1), any(0, nkv - recent - 1);
            for (int r = 0; r < older / 32; ++r) {
                const int32_t c = (int32_t) any(rng);
                if (std::find(old_cells.begin(), old_cells.end(), c) == old_cells.end()) old_cells[pick(rng)] = c;
            }
        }
        std::vector<int32_t> v(old_cells);
        for (int64_t c = nkv - recent; c < nkv; ++c) v.push_back((int32_t) c);
        std::sort(v.begin(), v.end());
        std::copy(v.begin(), v.end(), sel);
    }
    k::QsaAttnPools pl;
    if (fmt == 2) { pl.k_q4 = up(k4); pl.v_q4 = up(v4); }
    else if (fmt == 1) { pl.k_q = up(kq); pl.v_q = up(vq); pl.k_scale = up(ks); pl.v_scale = up(vs); }
    else { pl.k_pool = up(kh); pl.v_pool = up(vh); }
    // a q4_0 value: block d / 32 of the row, element j = d % 32 in the low nibble of byte j (j < 16), else the high
    // nibble of byte j - 16, minus 8, times the block's scale
    auto q4v = [&](const std::vector<uint8_t>& pool, int64_t row, int64_t d) {
        const uint8_t* blk = pool.data() + row * ROW4 + (d / 32) * B4;
        uint16_t sc;
        std::memcpy(&sc, blk, 2);
        const int j = (int) (d % 32);
        const int code = j < 16 ? (blk[2 + j] & 0x0F) : (blk[2 + j - 16] >> 4);
        return (double) (code - 8) * h2f(sc);
    };
    pl.page_table = up(table);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const float* d_q = up(q);
    float *d_old = nullptr, *d_new = nullptr, *scratch = nullptr;
    const int64_t batch = 32;
    ck(cudaMalloc(&d_old, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&d_new, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&scratch, batch * k::qsa_decode_attn_scratch_floats(cap, s) * 4), "malloc");
    auto old_run = [&]() {
        for (int64_t t0 = 0; t0 < nq; t0 += batch)
            k::qsa_decode_attn_batch(d_q + t0 * NH * HD, pl, d_ids + t0 * cap, d_steps + t0 * k::kStepCount, cap, s,
                                     scratch, d_old + t0 * NH * HD, std::min(batch, nq - t0), nullptr);
    };
    auto new_run = [&]() {
        if (!k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_new, nq, nullptr)) {
            std::fprintf(stderr, "qsa_prompt_attn_batch refused the pools\n");
            std::exit(2);
        }
    };
    old_run();
    new_run();
    ck(cudaDeviceSynchronize(), "run");
    std::vector<float> o((size_t) (nq * NH * HD)), nw(o.size());
    ck(cudaMemcpy(o.data(), d_old, o.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(nw.data(), d_new, nw.size() * 4, cudaMemcpyDeviceToHost), "down");
    // 1. FP64 reference on a sample of queries
    double err_old = 0, err_new = 0, ref_scale = 0;
    for (int64_t i = 0; i < nq; i += std::max<int64_t>(1, nq / 16)) {
        const int64_t w = steps[i * k::kStepCount + k::kStepWidth];
        const int32_t* sel = ids.data() + i * cap;
        for (int64_t h = 0; h < NH; ++h) {
            const int64_t kvh = h / (NH / NKV);
            std::vector<double> sco((size_t) w);
            double mx = -1e300;
            for (int64_t c = 0; c < w; ++c) {
                const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                double a = 0;
                for (int64_t d = 0; d < HD; ++d) {
                    const double kv = fmt == 2 ? q4v(k4, row, d)
                                      : fmt == 1 ? (double) kq[row * HD + d] * h2f(ks[row * 4 + d / 64]) : h2f(kh[row * HD + d]);
                    a += (double) q[(i * NH + h) * HD + d] * kv;
                }
                sco[c] = a / 16.0;
                mx = std::max(mx, sco[c]);
            }
            double l = 0;
            for (auto& x : sco) { x = std::exp(x - mx); l += x; }
            for (int64_t d = 0; d < HD; ++d) {
                double a = 0;
                for (int64_t c = 0; c < w; ++c) {
                    const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                    const double vv = fmt == 2 ? q4v(v4, row, d)
                                      : fmt == 1 ? (double) vq[row * HD + d] * h2f(vs[row * 4 + d / 64]) : h2f(vh[row * HD + d]);
                    a += sco[c] * vv;
                }
                const double r = a / l;
                const size_t at = (size_t) ((i * NH + h) * HD + d);
                ref_scale = std::max(ref_scale, std::fabs(r));
                err_old = std::max(err_old, std::fabs(o[at] - r));
                err_new = std::max(err_new, std::fabs(nw[at] - r));
            }
        }
    }
    // 2. new vs old everywhere
    double diff = 0, scale = 0;
    for (size_t i = 0; i < o.size(); ++i) {
        diff = std::max(diff, (double) std::fabs(o[i] - nw[i]));
        scale = std::max(scale, (double) std::fabs(o[i]));
    }
    // 3. speed
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms_old = 0, ms_new = 0;
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) old_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_old, e0, e1);
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) new_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_new, e0, e1);
    // 3. batch independence: queries [at, at + m) computed as their own batch, at offsets off the kernel's tile
    // grid, a batch of one, and the chunk's tail
    bool same = true;
    const int64_t subs[][2] = {{5, 37}, {1, 1}, {3, 1}, {7, 13}, {17, 16}, {nq / 2 + 1, 65}, {nq - 7, 7}, {nq - 1, 1}, {0, 129}};
    for (const auto& sb : subs) {
        const int64_t at = sb[0], m = std::min<int64_t>(sb[1], nq - at);
        if (at < 0 || m <= 0) continue;
        float* d_sub = nullptr;
        ck(cudaMalloc(&d_sub, m * NH * HD * 4), "malloc");
        if (!k::qsa_prompt_attn_batch(d_q + at * NH * HD, pl, d_ids + at * cap, d_steps + at * k::kStepCount, cap, s, d_sub,
                                      m, nullptr))
            std::exit(2);
        std::vector<float> sub((size_t) (m * NH * HD));
        ck(cudaMemcpy(sub.data(), d_sub, sub.size() * 4, cudaMemcpyDeviceToHost), "down");
        const bool eq = std::memcmp(sub.data(), nw.data() + at * NH * HD, sub.size() * 4) == 0;
        if (!eq) std::printf("  batch of %lld queries from %lld differs from the full chunk\n", (long long) m, (long long) at);
        same &= eq;
        cudaFree(d_sub);
    }
    // 4. the gate fused into the epilogue
    bool gate_same = true;
    if (fmt <= 1) {
        std::vector<float> qf((size_t) (nq * NH * 2 * HD));
        for (auto& x : qf) x = 3.0f * nd(rng);
        const float* d_qf = up(qf);
        uint16_t *d_a = nullptr, *d_b = nullptr;
        ck(cudaMalloc(&d_a, nq * NH * HD * 2), "malloc");
        ck(cudaMalloc(&d_b, nq * NH * HD * 2), "malloc");
        if (!k::qsa_prompt_attn_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_a, nq, nullptr)) {
            std::fprintf(stderr, "qsa_prompt_attn_gated refused the pools\n");
            std::exit(2);
        }
        basalt::prefill::gate_attn(d_new, d_qf, d_b, nq, nullptr);
        std::vector<uint16_t> ga((size_t) (nq * NH * HD)), gb(ga.size());
        ck(cudaMemcpy(ga.data(), d_a, ga.size() * 2, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(gb.data(), d_b, gb.size() * 2, cudaMemcpyDeviceToHost), "down");
        const bool eq = ga == gb;
        if (!eq) std::printf("  the gated entry differs from attention + gate_attn\n");
        gate_same = eq;
        cudaFree((void*) d_qf); cudaFree(d_a); cudaFree(d_b);
    }
    const bool ok1 = fmt <= 1 ? err_new <= 1.5e-3 * ref_scale : err_new <= std::max(4.0 * err_old, 1e-6 * ref_scale);
    const bool ok2 = (fmt <= 1 ? diff <= 2e-3 * scale : diff <= 1e-4 * scale) && same && gate_same;
    std::printf("%s %s ctx %lld, %lld queries: vs FP64 old %.3g new %.3g (output scale %.3g); new vs old %.3g (%.2g of "
                "scale); batch-independent %s; %.3f -> %.3f ms per chunk (%.2fx)\n",
                ok1 && ok2 ? "PASS" : "FAIL", fmt == 2 ? "q4_0" : fmt == 1 ? "int8" : "fp16", (long long) ctx, (long long) nq, err_old,
                err_new, ref_scale, diff, diff / scale, same ? "yes" : "NO", ms_old / reps, ms_new / reps, ms_old / ms_new);
    cudaFree((void*) d_ids); cudaFree((void*) d_steps); cudaFree((void*) d_q); cudaFree(d_old); cudaFree(d_new);
    cudaFree(scratch);
    cudaFree((void*) pl.k_q); cudaFree((void*) pl.v_q); cudaFree((void*) pl.k_scale); cudaFree((void*) pl.v_scale);
    cudaFree((void*) pl.k_pool); cudaFree((void*) pl.v_pool); cudaFree((void*) pl.page_table);
    cudaFree((void*) pl.k_q4); cudaFree((void*) pl.v_q4);
    return ok1 && ok2 ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const int64_t ctx = argc > 1 ? std::atoll(argv[1]) : 32768;
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 2048;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 5;
    int fails = 0;
    fails += run(1, ctx, nq, reps);
    fails += run(0, ctx, nq, reps);   // FP16 KV
    fails += run(2, ctx, nq, reps);   // Q4_0 KV (mode 4)
    fails += run(2, 1500, std::min<int64_t>(nq, 1500), reps);
    fails += run(1, 1500, std::min<int64_t>(nq, 1500), reps);   // short context: the selection is every cell
    fails += run(1, 2100, std::min<int64_t>(nq, 256), reps);    // the identity-to-sparse edge
    fails += run_k8v5();
    std::printf("FAILURES: %d\n", fails);
    return fails;
}
