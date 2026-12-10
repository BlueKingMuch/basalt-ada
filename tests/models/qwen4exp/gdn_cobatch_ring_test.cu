// tests/models/qwen4exp/gdn_cobatch_ring_test.cu - B6.2b verification for hybrid Tier-1 VRAM + Tier-2 host-backed
// 3-layer rolling GDN ring co-batching (c = 32 / c = 64, zero graph recapture, bit-exact parity vs pure VRAM,
// Prefill staging, checkpoint round-trip, and zero-leak KvHostArena release).
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/decode/kv_host_arena.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt::core;
using namespace basalt::kernels;

namespace {

int g_fail = 0;
#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                         \
            ++g_fail;                                                                           \
        }                                                                                       \
    } while (0)

#define CUDA_OK(call)                                                                           \
    do {                                                                                        \
        const cudaError_t _e = (call);                                                          \
        if (_e != cudaSuccess) {                                                                \
            std::printf("CUDA FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, #call,                \
                        cudaGetErrorString(_e));                                                \
            ++g_fail;                                                                           \
            return;                                                                             \
        }                                                                                       \
    } while (0)

void fill_f32(std::mt19937& rng, std::vector<float>& v, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float& x : v) x = dist(rng);
}

void fill_bf16_u16(std::mt19937& rng, std::vector<uint16_t>& v, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (uint16_t& x : v) x = __bfloat16_as_ushort(__float2bfloat16_rn(dist(rng)));
}

void test_hybrid_cobatch_ring(const char* name, int n_embd, int h_k, int h_v, int n_layers,
                              int n_slots, int k_vram, bool bf16) {
    constexpr int S_DIM = 128;
    const int C = (2 * h_k + h_v) * S_DIM;
    const int ZV = h_v * S_DIM;
    const size_t s_elems = (size_t) S_DIM * (size_t) h_v * (size_t) S_DIM;
    const size_t s_bytes = bf16 ? s_elems * sizeof(uint16_t) : s_elems * sizeof(float);
    const size_t s_words = s_bytes / sizeof(float);
    const size_t c_floats = (size_t) C * 3u;
    const size_t c_bytes = c_floats * sizeof(float);
    const int n_ov = n_slots - k_vram;
    CHECK(n_ov > 0 && n_ov <= kGdnRingMaxSlots);

    std::mt19937 rng(42 + n_embd + n_slots + (bf16 ? 1000 : 0) + n_layers * 17);

    // Shared per-layer weights + activations across n_layers
    const int R = n_slots;
    std::vector<float> h_qkv((size_t) n_layers * R * C);
    std::vector<float> h_x((size_t) n_layers * R * n_embd);
    std::vector<float> h_z((size_t) n_layers * R * ZV);
    std::vector<float> h_conv_w((size_t) n_layers * C * 4);
    std::vector<uint16_t> h_wa((size_t) n_layers * h_v * n_embd);
    std::vector<uint16_t> h_wb((size_t) n_layers * h_v * n_embd);
    std::vector<float> h_dt((size_t) n_layers * h_v);
    std::vector<float> h_sa((size_t) n_layers * h_v);
    std::vector<float> h_gamma((size_t) n_layers * S_DIM);
    fill_f32(rng, h_qkv, -0.5f, 0.5f);
    fill_f32(rng, h_x, -0.4f, 0.4f);
    fill_f32(rng, h_z, -0.5f, 0.5f);
    fill_f32(rng, h_conv_w, -0.3f, 0.3f);
    fill_bf16_u16(rng, h_wa, -0.05f, 0.05f);
    fill_bf16_u16(rng, h_wb, -0.05f, 0.05f);
    fill_f32(rng, h_dt, -0.2f, 0.2f);
    fill_f32(rng, h_sa, -0.8f, -0.1f);
    fill_f32(rng, h_gamma, 0.5f, 1.5f);

    float *d_qkv = nullptr, *d_x = nullptr, *d_z = nullptr, *d_conv_w = nullptr;
    uint16_t *d_wa = nullptr, *d_wb = nullptr;
    float *d_dt = nullptr, *d_sa = nullptr, *d_gamma = nullptr;
    float *d_h_ref = nullptr, *d_g_ref = nullptr, *d_b_ref = nullptr, *d_o_ref = nullptr, *d_y_ref = nullptr;
    float *d_h_hyb = nullptr, *d_g_hyb = nullptr, *d_b_hyb = nullptr, *d_o_hyb = nullptr, *d_y_hyb = nullptr;
    uint8_t *d_yq_ref = nullptr, *d_yq_hyb = nullptr;
    const size_t yq_bytes = (size_t) R * (size_t) (ZV / 32) * 36u;

    CUDA_OK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_z, h_z.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_conv_w, h_conv_w.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_wa, h_wa.size() * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_wb, h_wb.size() * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_sa, h_sa.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_conv_w, h_conv_w.data(), h_conv_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wa, h_wa.data(), h_wa.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wb, h_wb.data(), h_wb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_sa, h_sa.data(), h_sa.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_OK(cudaMalloc(&d_h_ref, (size_t) n_layers * R * C * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_g_ref, (size_t) n_layers * R * h_v * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_b_ref, (size_t) n_layers * R * h_v * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_o_ref, (size_t) R * ZV * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_y_ref, (size_t) n_layers * R * ZV * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_yq_ref, yq_bytes));
    CUDA_OK(cudaMalloc(&d_h_hyb, (size_t) n_layers * R * C * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_g_hyb, (size_t) n_layers * R * h_v * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_b_hyb, (size_t) n_layers * R * h_v * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_o_hyb, (size_t) R * ZV * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_y_hyb, (size_t) n_layers * R * ZV * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_yq_hyb, yq_bytes));

    // Per-slot initial states (identical between ref and hybrid)
    std::vector<float*> ref_s(n_slots, nullptr), ref_c(n_slots, nullptr);
    std::vector<float*> hyb_s(n_slots, nullptr), hyb_c(n_slots, nullptr);
    std::vector<KvHostArena*> hyb_host(n_slots, nullptr);
    std::vector<uint8_t> init_s((size_t) n_layers * s_bytes);
    std::vector<float> init_c((size_t) n_layers * c_floats);
    std::string err;

    for (int b = 0; b < n_slots; ++b) {
        if (bf16) {
            std::vector<uint16_t> tmp((size_t) n_layers * s_elems);
            fill_bf16_u16(rng, tmp, -0.25f, 0.25f);
            std::memcpy(init_s.data(), tmp.data(), init_s.size());
        } else {
            std::vector<float> tmp((size_t) n_layers * s_elems);
            fill_f32(rng, tmp, -0.25f, 0.25f);
            std::memcpy(init_s.data(), tmp.data(), init_s.size());
        }
        fill_f32(rng, init_c, -0.3f, 0.3f);

        CUDA_OK(cudaMalloc(&ref_s[b], init_s.size()));
        CUDA_OK(cudaMalloc(&ref_c[b], c_bytes * (size_t) n_layers));
        CUDA_OK(cudaMemcpy(ref_s[b], init_s.data(), init_s.size(), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(ref_c[b], init_c.data(), c_bytes * (size_t) n_layers, cudaMemcpyHostToDevice));

        CUDA_OK(cudaMalloc(&hyb_c[b], c_bytes * (size_t) n_layers));
        CUDA_OK(cudaMemcpy(hyb_c[b], init_c.data(), c_bytes * (size_t) n_layers, cudaMemcpyHostToDevice));
        if (b < k_vram) {
            CUDA_OK(cudaMalloc(&hyb_s[b], init_s.size()));
            CUDA_OK(cudaMemcpy(hyb_s[b], init_s.data(), init_s.size(), cudaMemcpyHostToDevice));
        } else {
            auto* ha = new KvHostArena();
            CHECK(ha->open({s_bytes}, n_layers, 1, 0, err, n_layers));
            CHECK(ha->map(n_layers, err));
            hyb_host[b] = ha;
            hyb_s[b] = reinterpret_cast<float*>(ha->array(0));
            std::memcpy(hyb_s[b], init_s.data(), init_s.size());
        }
    }

    // 3-layer rolling VRAM ring in VMM KvArena: [n_ov][3][s_bytes]
    KvArena ring_arena;
    const size_t ring_slot_bytes = 3u * s_bytes;
    CHECK(ring_arena.open({ring_slot_bytes}, n_ov, 1, err));
    CHECK(ring_arena.mapped_bytes() == 0);
    CHECK(ring_arena.map(n_ov, err));
    float* d_ring = reinterpret_cast<float*>(ring_arena.array(0));

    SegRow *h_seg_ref = nullptr, *d_seg_ref = nullptr;
    SegRow *h_seg_hyb = nullptr, *d_seg_hyb = nullptr;
    GdnRingPlan *h_plan = nullptr, *m_plan = nullptr, *d_plan = nullptr;
    CUDA_OK(cudaHostAlloc(&h_seg_ref, (size_t) R * sizeof(SegRow), cudaHostAllocMapped));
    CUDA_OK(cudaHostAlloc(&h_seg_hyb, (size_t) R * sizeof(SegRow), cudaHostAllocMapped));
    CUDA_OK(cudaMalloc(&d_seg_ref, (size_t) R * sizeof(SegRow)));
    CUDA_OK(cudaMalloc(&d_seg_hyb, (size_t) R * sizeof(SegRow)));
    CUDA_OK(cudaHostAlloc(&h_plan, sizeof(GdnRingPlan), cudaHostAllocMapped));
    CUDA_OK(cudaHostGetDevicePointer(&m_plan, h_plan, 0));
    CUDA_OK(cudaMalloc(&d_plan, sizeof(GdnRingPlan)));

    cudaStream_t cs = nullptr, h2d_cs = nullptr, d2h_cs = nullptr;
    cudaEvent_t ev_start = nullptr, ev_loaded[3] = {}, ev_done[3] = {}, ev_stored[3] = {};
    CUDA_OK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    CUDA_OK(cudaStreamCreateWithFlags(&h2d_cs, cudaStreamNonBlocking));
    CUDA_OK(cudaStreamCreateWithFlags(&d2h_cs, cudaStreamNonBlocking));
    CUDA_OK(cudaEventCreateWithFlags(&ev_start, cudaEventDisableTiming));
    for (int i = 0; i < 3; ++i) {
        CUDA_OK(cudaEventCreateWithFlags(&ev_loaded[i], cudaEventDisableTiming));
        CUDA_OK(cudaEventCreateWithFlags(&ev_done[i], cudaEventDisableTiming));
        CUDA_OK(cudaEventCreateWithFlags(&ev_stored[i], cudaEventDisableTiming));
    }

    // Capture the hybrid multi-layer 3-layer rolling ring graph ONCE and replay across 3 different membership patterns!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_OK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    CUDA_OK(cudaMemcpyAsync(d_plan, m_plan, sizeof(GdnRingPlan), cudaMemcpyDefault, cs));
    CUDA_OK(cudaEventRecord(ev_start, cs));
    CUDA_OK(cudaStreamWaitEvent(h2d_cs, ev_start, 0));
    gdn_ring_load(d_plan, d_ring, s_bytes, ring_slot_bytes, 0, 0, h2d_cs);
    CUDA_OK(cudaEventRecord(ev_loaded[0], h2d_cs));
    if (n_layers >= 2) {
        gdn_ring_load(d_plan, d_ring, s_bytes, ring_slot_bytes, 1, 1, h2d_cs);
        CUDA_OK(cudaEventRecord(ev_loaded[1], h2d_cs));
    }
    for (int l = 0; l < n_layers; ++l) {
        const int stg = l % 3;
        DecRecArgs ra;
        ra.qkv = d_qkv + (size_t) l * R * C;
        ra.conv_w = d_conv_w + (size_t) l * C * 4;
        ra.x = d_x + (size_t) l * R * n_embd;
        ra.w_alpha = d_wa + (size_t) l * h_v * n_embd;
        ra.w_beta = d_wb + (size_t) l * h_v * n_embd;
        ra.dt = d_dt + (size_t) l * h_v;
        ra.ssm_a = d_sa + (size_t) l * h_v;
        ra.z = d_z + (size_t) l * R * ZV;
        ra.gamma = d_gamma + (size_t) l * S_DIM;
        ra.h = d_h_hyb + (size_t) l * R * C;
        ra.gate = d_g_hyb + (size_t) l * R * h_v;
        ra.beta = d_b_hyb + (size_t) l * R * h_v;
        ra.o = d_o_hyb;
        ra.y = d_y_hyb + (size_t) l * R * ZV;
        ra.yq = d_yq_hyb;
        ra.C = C; ra.n_embd = n_embd; ra.h_k = h_k; ra.h_v = h_v;
        ra.eps = 1e-6f; ra.gate_act = GdnGate::Sigmoid;
        ra.single_in_place = true;
        ra.early_trigger = false;
        ra.seg_conv_off = (size_t) l * c_floats;
        ra.state_bf16 = bf16;
        ra.ring_layer = d_ring + (size_t) stg * s_words;
        ra.ring_slot_stride = ring_slot_bytes / sizeof(float);

        dec_gdn_rec_seg_conv(ra, d_seg_hyb, (size_t) l * s_words, R, 1, R, cs);
        CUDA_OK(cudaStreamWaitEvent(cs, ev_loaded[stg], 0));
        dec_gdn_rec_seg_rec(ra, d_seg_hyb, (size_t) l * s_words, R, 1, R, cs);
        CUDA_OK(cudaEventRecord(ev_done[stg], cs));
        CUDA_OK(cudaStreamWaitEvent(d2h_cs, ev_done[stg], 0));
        gdn_ring_store(d_plan, d_ring, s_bytes, ring_slot_bytes, l, stg, d2h_cs);
        CUDA_OK(cudaEventRecord(ev_stored[stg], d2h_cs));
        if (l + 2 < n_layers) {
            const int nxt = (l + 2) % 3;
            if (l + 2 >= 3) CUDA_OK(cudaStreamWaitEvent(h2d_cs, ev_stored[nxt], 0));
            gdn_ring_load(d_plan, d_ring, s_bytes, ring_slot_bytes, l + 2, nxt, h2d_cs);
            CUDA_OK(cudaEventRecord(ev_loaded[nxt], h2d_cs));
        }
        dec_gdn_rec_norm(ra, R, cs);
    }
    CUDA_OK(cudaStreamWaitEvent(cs, ev_stored[(n_layers - 1) % 3], 0));
    CUDA_OK(cudaStreamEndCapture(cs, &graph));
    CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_OK(cudaGraphDestroy(graph));

    // Step 0: all n_slots active (0..n_slots-1)
    // Step 1: Tier-1 only (n_ov == 0 -> instant no-op in ring kernels)
    // Step 2: reversed slot order (proves zero graph recapture with arbitrary dynamic membership!)
    for (int step = 0; step < 3; ++step) {
        std::vector<int> order;
        if (step == 0) {
            for (int b = 0; b < n_slots; ++b) order.push_back(b);
        } else if (step == 1) {
            for (int b = 0; b < k_vram; ++b) order.push_back(b);
        } else {
            for (int b = n_slots - 1; b >= 0; --b) order.push_back(b);
        }

        h_plan->n_ov = 0;
        for (int r = 0; r < R; ++r) {
            h_seg_ref[r] = SegRow{};
            h_seg_hyb[r] = SegRow{};
            h_seg_ref[r].j = 1;
            h_seg_hyb[r].j = 1;
        }
        for (int idx = 0; idx < (int) order.size(); ++idx) {
            const int b = order[(size_t) idx];
            SegRow sr{};
            sr.gdn = ref_s[b];
            sr.gdn_conv = ref_c[b];
            sr.row0 = idx; sr.j = 0; sr.n = 1; sr.n_keep = 1; sr.slot = b; sr.pos = step;
            sr.ring_slot = -1;
            h_seg_ref[idx] = sr;

            SegRow sh = sr;
            sh.gdn = hyb_s[b];
            sh.gdn_conv = hyb_c[b];
            if (b >= k_vram) {
                const int ov = h_plan->n_ov++;
                sh.ring_slot = ov;
                h_plan->host_base[ov] = (uint64_t) reinterpret_cast<uintptr_t>(hyb_s[b]);
            }
            h_seg_hyb[idx] = sh;
        }
        CUDA_OK(cudaMemcpy(d_seg_ref, h_seg_ref, (size_t) R * sizeof(SegRow), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_seg_hyb, h_seg_hyb, (size_t) R * sizeof(SegRow), cudaMemcpyHostToDevice));

        // Pure VRAM reference execution
        for (int l = 0; l < n_layers; ++l) {
            DecRecArgs ra;
            ra.qkv = d_qkv + (size_t) l * R * C;
            ra.conv_w = d_conv_w + (size_t) l * C * 4;
            ra.x = d_x + (size_t) l * R * n_embd;
            ra.w_alpha = d_wa + (size_t) l * h_v * n_embd;
            ra.w_beta = d_wb + (size_t) l * h_v * n_embd;
            ra.dt = d_dt + (size_t) l * h_v;
            ra.ssm_a = d_sa + (size_t) l * h_v;
            ra.z = d_z + (size_t) l * R * ZV;
            ra.gamma = d_gamma + (size_t) l * S_DIM;
            ra.h = d_h_ref + (size_t) l * R * C;
            ra.gate = d_g_ref + (size_t) l * R * h_v;
            ra.beta = d_b_ref + (size_t) l * R * h_v;
            ra.o = d_o_ref;
            ra.y = d_y_ref + (size_t) l * R * ZV;
            ra.yq = d_yq_ref;
            ra.C = C; ra.n_embd = n_embd; ra.h_k = h_k; ra.h_v = h_v;
            ra.eps = 1e-6f; ra.gate_act = GdnGate::Sigmoid;
            ra.single_in_place = true;
            ra.early_trigger = false;
            ra.seg_conv_off = (size_t) l * c_floats;
            ra.state_bf16 = bf16;
            dec_gdn_rec_seg_split(ra, d_seg_ref, (size_t) l * s_words, R, 1, R, cs);
        }

        // Captured hybrid 3-layer rolling ring graph launch (zero recapture!)
        CUDA_OK(cudaGraphLaunch(exec, cs));

        // Conv-only commit (single_in_place = 1): verifies conv_state updates in VRAM without touching Tier-2 S
        GdnCommitSeg cr{};
        cr.rows = d_seg_ref; cr.state_off = 0; cr.state_stride = s_words;
        cr.conv_off = 0; cr.conv_stride = c_floats; cr.state_bf16 = bf16;
        cr.h = d_h_ref; cr.qkv = d_qkv; cr.gate = d_g_ref; cr.beta = d_b_ref;
        cr.h_stride = (size_t) R * C; cr.gb_stride = (size_t) R * h_v;
        cr.C = C; cr.h_k = h_k; cr.h_v = h_v; cr.n_layers = n_layers; cr.n_rows = R;
        cr.single_in_place = 1;
        gdn_commit_layers_seg(cr, cs, 16);

        GdnCommitSeg ch = cr;
        ch.rows = d_seg_hyb; ch.h = d_h_hyb; ch.gate = d_g_hyb; ch.beta = d_b_hyb;
        gdn_commit_layers_seg(ch, cs, 16);

        CUDA_OK(cudaStreamSynchronize(cs));

        // Compare active rows' outputs y across all layers (bit-exact!)
        std::vector<float> y_ref((size_t) n_layers * R * ZV), y_hyb((size_t) n_layers * R * ZV);
        CUDA_OK(cudaMemcpy(y_ref.data(), d_y_ref, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(y_hyb.data(), d_y_hyb, y_hyb.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float max_y_diff = 0.0f;
        for (int l = 0; l < n_layers; ++l) {
            for (int r = 0; r < (int) order.size(); ++r) {
                const size_t base = ((size_t) l * R + (size_t) r) * (size_t) ZV;
                for (int j = 0; j < ZV; ++j) {
                    const float d = std::fabs(y_ref[base + (size_t) j] - y_hyb[base + (size_t) j]);
                    if (d > max_y_diff) max_y_diff = d;
                }
            }
        }
        CHECK(max_y_diff == 0.0f);
    }

    // Verify ALL n_slots final S matrices and conv_states are bit-identical between pure VRAM and hybrid Tier-1/Tier-2!
    int s_mismatches = 0, c_mismatches = 0;
    std::vector<uint8_t> buf_ref((size_t) n_layers * s_bytes), buf_hyb((size_t) n_layers * s_bytes);
    std::vector<uint8_t> cref((size_t) n_layers * c_bytes), chyb((size_t) n_layers * c_bytes);
    for (int b = 0; b < n_slots; ++b) {
        CUDA_OK(cudaMemcpy(buf_ref.data(), ref_s[b], buf_ref.size(), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(buf_hyb.data(), hyb_s[b], buf_hyb.size(), cudaMemcpyDefault));
        if (buf_ref != buf_hyb) ++s_mismatches;
        CUDA_OK(cudaMemcpy(cref.data(), ref_c[b], cref.size(), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(chyb.data(), hyb_c[b], chyb.size(), cudaMemcpyDeviceToHost));
        if (cref != chyb) ++c_mismatches;
    }
    CHECK(s_mismatches == 0);
    CHECK(c_mismatches == 0);

    // Measure sustained H2D/D2H ring kernel bandwidth on full n_ov
    double h2d_gbps = 0.0, d2h_gbps = 0.0;
    if (n_slots >= 48 && !bf16 && n_layers >= 4) {
        h_plan->n_ov = n_ov;
        for (int k = 0; k < n_ov; ++k) h_plan->host_base[k] = (uint64_t) reinterpret_cast<uintptr_t>(hyb_s[k_vram + k]);
        CUDA_OK(cudaMemcpy(d_plan, h_plan, sizeof(GdnRingPlan), cudaMemcpyHostToDevice));
        cudaEvent_t t0 = nullptr, t1 = nullptr;
        CUDA_OK(cudaEventCreate(&t0));
        CUDA_OK(cudaEventCreate(&t1));
        constexpr int kIters = 8;
        CUDA_OK(cudaEventRecord(t0, cs));
        for (int it = 0; it < kIters; ++it) gdn_ring_load(d_plan, d_ring, s_bytes, ring_slot_bytes, it % n_layers, 0, cs);
        CUDA_OK(cudaEventRecord(t1, cs));
        CUDA_OK(cudaEventSynchronize(t1));
        float ms_h2d = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms_h2d, t0, t1));
        CUDA_OK(cudaEventRecord(t0, cs));
        for (int it = 0; it < kIters; ++it) gdn_ring_store(d_plan, d_ring, s_bytes, ring_slot_bytes, it % n_layers, 0, cs);
        CUDA_OK(cudaEventRecord(t1, cs));
        CUDA_OK(cudaEventSynchronize(t1));
        float ms_d2h = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms_d2h, t0, t1));
        const double xfer_gb = (double) kIters * (double) n_ov * (double) s_bytes / 1e9;
        h2d_gbps = xfer_gb / (ms_h2d / 1e3);
        d2h_gbps = xfer_gb / (ms_d2h / 1e3);
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
    }

    // Cleanup & verify ring VMM release
    CHECK(ring_arena.unmap(0, err));
    CHECK(ring_arena.mapped_bytes() == 0);
    cudaGraphExecDestroy(exec);
    cudaEventDestroy(ev_start);
    for (int i = 0; i < 3; ++i) {
        cudaEventDestroy(ev_loaded[i]);
        cudaEventDestroy(ev_done[i]);
        cudaEventDestroy(ev_stored[i]);
    }
    cudaStreamDestroy(cs);
    cudaStreamDestroy(h2d_cs);
    cudaStreamDestroy(d2h_cs);
    cudaFreeHost(h_seg_ref);
    cudaFreeHost(h_seg_hyb);
    cudaFree(d_seg_ref);
    cudaFree(d_seg_hyb);
    cudaFreeHost(h_plan);
    cudaFree(d_plan);
    for (int b = 0; b < n_slots; ++b) {
        cudaFree(ref_s[b]);
        cudaFree(ref_c[b]);
        cudaFree(hyb_c[b]);
        if (b < k_vram) cudaFree(hyb_s[b]);
        else delete hyb_host[b];
    }
    cudaFree(d_qkv); cudaFree(d_x); cudaFree(d_z); cudaFree(d_conv_w);
    cudaFree(d_wa); cudaFree(d_wb); cudaFree(d_dt); cudaFree(d_sa); cudaFree(d_gamma);
    cudaFree(d_h_ref); cudaFree(d_g_ref); cudaFree(d_b_ref); cudaFree(d_o_ref); cudaFree(d_y_ref); cudaFree(d_yq_ref);
    cudaFree(d_h_hyb); cudaFree(d_g_hyb); cudaFree(d_b_hyb); cudaFree(d_o_hyb); cudaFree(d_y_hyb); cudaFree(d_yq_hyb);

    if (h2d_gbps > 0.0) {
        std::printf("  [PASS] %s (c=%d, k_vram=%d, n_ov=%d, L=%d, %s): bit-exact (0.0 diff), ring H2D=%.2f GB/s D2H=%.2f GB/s\n",
                    name, n_slots, k_vram, n_ov, n_layers, bf16 ? "BF16" : "FP32", h2d_gbps, d2h_gbps);
    } else {
        std::printf("  [PASS] %s (c=%d, k_vram=%d, n_ov=%d, L=%d, %s): bit-exact (0.0 diff)\n",
                    name, n_slots, k_vram, n_ov, n_layers, bf16 ? "BF16" : "FP32");
    }
}

void test_session_lifecycle_and_prefill_staging() {
    const uint64_t pinned_before = kv_host_pinned_bytes();
    ModelGeometry g;   // Flash-Next default geometry
    const int64_t min_res = qsa_kv_resident_min();
    const int64_t max_cells = min_res + 16384;
    const int64_t K = 10;
    std::string err;

    qsa_set_kv_int8(true);
    qsa_set_kv_resident(min_res);
    qsa_set_kv_elastic(4096);
    gdn_set_state_bf16(0);

    // Primary solo session (Tier-1)
    SessionState solo{};
    void* solo_buf = nullptr;
    const uint64_t solo_b = session_bytes(g, max_cells, K);
    CUDA_OK(cudaMalloc(&solo_buf, solo_b));
    CHECK(session_init(g, max_cells, K, solo_buf, solo) > 0);
    session_zero(solo, g, nullptr, nullptr);
    CUDA_OK(cudaDeviceSynchronize());

    // Tier-2 lazy slot session (0 MiB permanent S VRAM, 0 B pinned host RAM at init!)
    const uint64_t t1_bytes = slot_state_bytes(g, max_cells, 0, -1, false);
    const uint64_t t2_bytes = slot_state_bytes(g, max_cells, 0, -1, true);
    CHECK(t1_bytes - t2_bytes >= (uint64_t) g.n_gdn_layers() * gdn_rec_bytes(g, false));

    KvArena slot_arena;
    CHECK(slot_arena.open({t2_bytes}, 1, max_cells, err));
    SessionState slot{};
    qsa_set_kv_lazy(true);
    CHECK(slot_state_init(g, max_cells, K, slot_arena.array(0), slot, solo, 0, -1, true) > 0);
    qsa_set_kv_lazy(false);
    slot.kv_extra.push_back(&slot_arena);

    CHECK(slot.gdn_tier2);
    CHECK(slot.gdn_host_arena != nullptr);
    CHECK(slot.gdn_host_arena->mapped_bytes() == 0);
    CHECK(session_kv_cells(slot) == 0);
    CHECK(session_kv_host_mapped_bytes(slot) == 0);

    // Map slot to 4096 cells -> pins Tier-2 GDN S (108 MiB) + QSA host K/V
    CHECK(session_kv_map(slot, 4096, err));
    const uint64_t expect_gdn_host = (uint64_t) g.n_gdn_layers() * gdn_rec_bytes(g, false);
    CHECK(slot.gdn_host_arena->mapped_bytes() == expect_gdn_host);
    CHECK(session_kv_cells(slot) >= 4096);
    CHECK(session_kv_host_mapped_bytes(slot) > expect_gdn_host);

    // Prefill staging check on layer 0: Tier-2 host S staged via VRAM scratch vs pure VRAM reference
    {
        constexpr int T = 64;
        const int HV = (int) g.ssm_v_heads;
        const int C = (int) g.ssm_conv_channels;
        const int ZV = (int) g.ssm_value_dim;
        const size_t s_bytes = (size_t) gdn_rec_bytes(g, false);
        const size_t c_bytes = (size_t) gdn_conv_bytes(g);
        std::mt19937 rng(777);
        std::vector<uint16_t> h_qkv((size_t) T * C), h_z((size_t) T * ZV);
        std::vector<float> h_cw((size_t) C * 4), h_gate((size_t) T * HV), h_beta((size_t) T * HV), h_nm(128);
        std::vector<float> h_s0(s_bytes / 4), h_c0(c_bytes / 4);
        fill_bf16_u16(rng, h_qkv, -0.4f, 0.4f);
        fill_bf16_u16(rng, h_z, -0.4f, 0.4f);
        fill_f32(rng, h_cw, -0.2f, 0.2f);
        fill_f32(rng, h_gate, -0.5f, -0.05f);
        fill_f32(rng, h_beta, 0.1f, 0.9f);
        fill_f32(rng, h_nm, 0.5f, 1.5f);
        fill_f32(rng, h_s0, -0.2f, 0.2f);
        fill_f32(rng, h_c0, -0.2f, 0.2f);

        std::memcpy(slot.gdn_layer_s(g, 0), h_s0.data(), s_bytes);
        CUDA_OK(cudaMemcpy(slot.gdn_layer_conv(g, 0), h_c0.data(), c_bytes, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(solo.gdn_layer_s(g, 0), h_s0.data(), s_bytes, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(solo.gdn_layer_conv(g, 0), h_c0.data(), c_bytes, cudaMemcpyHostToDevice));

        uint16_t *d_qkv = nullptr, *d_z = nullptr, *d_y0 = nullptr, *d_y1 = nullptr, *d_yn0 = nullptr, *d_yn1 = nullptr;
        float *d_cw = nullptr, *d_gt = nullptr, *d_bt = nullptr, *d_nm = nullptr, *d_stage = nullptr;
        void* d_work = nullptr;
        CUDA_OK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
        CUDA_OK(cudaMalloc(&d_z, h_z.size() * 2));
        CUDA_OK(cudaMalloc(&d_y0, (size_t) T * ZV * 2));
        CUDA_OK(cudaMalloc(&d_y1, (size_t) T * ZV * 2));
        CUDA_OK(cudaMalloc(&d_yn0, (size_t) T * ZV * 2));
        CUDA_OK(cudaMalloc(&d_yn1, (size_t) T * ZV * 2));
        CUDA_OK(cudaMalloc(&d_cw, h_cw.size() * 4));
        CUDA_OK(cudaMalloc(&d_gt, h_gate.size() * 4));
        CUDA_OK(cudaMalloc(&d_bt, h_beta.size() * 4));
        CUDA_OK(cudaMalloc(&d_nm, h_nm.size() * 4));
        CUDA_OK(cudaMalloc(&d_stage, s_bytes));
        CUDA_OK(cudaMalloc(&d_work, basalt::prefill::gdn_work_bytes(T, HV)));
        CUDA_OK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_z, h_z.data(), h_z.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_gt, h_gate.data(), h_gate.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_bt, h_beta.data(), h_beta.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_nm, h_nm.data(), h_nm.size() * 4, cudaMemcpyHostToDevice));

        basalt::prefill::gdn_recurrence_bf16(solo.gdn_layer_s(g, 0), solo.gdn_layer_conv(g, 0), d_qkv, d_cw, d_gt, d_bt,
                                             d_z, d_nm, 1e-6f, d_work, d_y0, T, nullptr, GdnGate::Sigmoid, nullptr,
                                             nullptr, d_yn0, nullptr, HV, nullptr, nullptr, false);
        CUDA_OK(cudaMemcpyAsync(d_stage, slot.gdn_layer_s(g, 0), s_bytes, cudaMemcpyHostToDevice, nullptr));
        basalt::prefill::gdn_recurrence_bf16(d_stage, slot.gdn_layer_conv(g, 0), d_qkv, d_cw, d_gt, d_bt, d_z, d_nm,
                                             1e-6f, d_work, d_y1, T, nullptr, GdnGate::Sigmoid, nullptr, nullptr, d_yn1,
                                             nullptr, HV, nullptr, nullptr, false);
        CUDA_OK(cudaMemcpyAsync(slot.gdn_layer_s(g, 0), d_stage, s_bytes, cudaMemcpyDeviceToHost, nullptr));
        CUDA_OK(cudaDeviceSynchronize());

        std::vector<uint16_t> yn0((size_t) T * ZV), yn1((size_t) T * ZV);
        std::vector<uint8_t> s_ref(s_bytes), s_t2(s_bytes);
        CUDA_OK(cudaMemcpy(yn0.data(), d_yn0, yn0.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(yn1.data(), d_yn1, yn1.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(s_ref.data(), solo.gdn_layer_s(g, 0), s_bytes, cudaMemcpyDeviceToHost));
        std::memcpy(s_t2.data(), slot.gdn_layer_s(g, 0), s_bytes);
        CHECK(yn0 == yn1);
        CHECK(s_ref == s_t2);

        cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_y0); cudaFree(d_y1); cudaFree(d_yn0); cudaFree(d_yn1);
        cudaFree(d_cw); cudaFree(d_gt); cudaFree(d_bt); cudaFree(d_nm); cudaFree(d_stage); cudaFree(d_work);
    }

    // Checkpoint save/restore round-trip on Tier-2 host-backed slot
    {
        ConversationCheckpoint ck;
        ck.ids.assign(128, 42);
        CHECK(conversation_checkpoint_save(ck, slot, g, err));
        std::vector<uint8_t> saved_s0(gdn_rec_bytes(g, false));
        std::memcpy(saved_s0.data(), slot.gdn_layer_s(g, 0), saved_s0.size());
        slot_state_zero(slot, g, nullptr);
        CUDA_OK(cudaDeviceSynchronize());
        bool all_zero = true;
        for (size_t i = 0; i < saved_s0.size(); ++i)
            if (reinterpret_cast<const uint8_t*>(slot.gdn_layer_s(g, 0))[i] != 0) { all_zero = false; break; }
        CHECK(all_zero);
        CHECK(conversation_checkpoint_restore(ck, slot, g, err));
        CHECK(std::memcmp(saved_s0.data(), slot.gdn_layer_s(g, 0), saved_s0.size()) == 0);
    }

    // Unmap(0) returns ALL Tier-2 host RAM via MADV_DONTNEED (0 B leak!)
    CHECK(session_kv_unmap(slot, 0, err));
    CHECK(slot.gdn_host_arena->mapped_bytes() == 0);
    CHECK(session_kv_host_mapped_bytes(slot) == 0);
    CHECK(session_kv_cells(slot) == 0);

    slot.kv_extra.erase(std::remove(slot.kv_extra.begin(), slot.kv_extra.end(), &slot_arena), slot.kv_extra.end());
    session_release(slot);
    delete[] slot.qsa_states;
    slot_arena.close();
    session_release(solo);
    delete[] solo.qsa_states;
    cudaFree(solo_buf);

    qsa_set_kv_resident(0);
    qsa_set_kv_elastic(0);
    qsa_set_kv_int8(false);
    gdn_set_state_bf16(-1);

    CHECK(kv_host_pinned_bytes() == pinned_before);
    std::printf("  [PASS] session_lifecycle_and_prefill_staging (Tier-2 S=%.1f MiB VRAM saved, 0 B host leak)\n",
                (double) (t1_bytes - t2_bytes) / 1048576.0);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("gdn_cobatch_ring_test: no GPU, skipped\n");
        return 0;
    }
    if (!kv_host_arena_supported(0)) {
        std::printf("gdn_cobatch_ring_test: KvHostArena unsupported, skipped\n");
        return 0;
    }
    std::printf("Running gdn_cobatch_ring_test...\n");
    test_hybrid_cobatch_ring("flash_c32_L6_fp32", 2560, 16, 48, 6, 32, 12, false);
    test_hybrid_cobatch_ring("flash_c64_L6_fp32", 2560, 16, 48, 6, 64, 12, false);
    test_hybrid_cobatch_ring("flash_c32_L1_fp32", 2560, 16, 48, 1, 32, 12, false);
    test_hybrid_cobatch_ring("flash_c32_L2_fp32", 2560, 16, 48, 2, 32, 12, false);
    test_hybrid_cobatch_ring("a3b_c32_L6_fp32", 2048, 16, 32, 6, 32, 16, false);
    test_hybrid_cobatch_ring("flash_c32_L6_bf16", 2560, 16, 48, 6, 32, 12, true);
    test_session_lifecycle_and_prefill_staging();
    if (g_fail > 0) {
        std::printf("gdn_cobatch_ring_test: FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("gdn_cobatch_ring_test: ALL PASS\n");
    return 0;
}
