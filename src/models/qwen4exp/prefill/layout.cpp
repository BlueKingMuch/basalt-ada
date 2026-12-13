#include "state.hpp"
#include "layout.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused_iq.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_f16.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <memory>
#include <utility>

namespace basalt::prefill {
using namespace detail;

namespace detail {
int64_t g_stream_all_min = Prefill::kStreamAllMinDefault;
double g_pinned_share = 1.0;
// Whether the fused experts' buffers apply: a chunk of a pack the fused kernels cover.
bool fused_ring() {
    const basalt::kernels::cpu::ExpertLayout& lay = basalt::kernels::cpu::expert_layout();
    if (!lay.native) return fused::enabled();
    if (!fused::requested()) return false;
    // EVERY layer: fused_layout() shrinks the MoE buffers to the fused path's needs, so a layer the native kernels do
    // not cover would run MMQ in them at the full chunk and overflow them.  A pack with such a layer keeps MMQ's
    // buffers; its covered layers still take the fused kernels.
    for (const auto& f : lay.fmt)
        if (!fused::native_supported(f.gu_type, f.d_type, f.up_type, (int) f.n_embd, (int) f.n_ff)) return false;
    return !lay.fmt.empty();
}

int64_t resident_fused_min() { return std::min<int64_t>(256, stream_all_min()); }

struct KvStageSpec {
    int64_t pages = 0;
    int64_t cells = 0;
    int count = 1;
};

bool kv_lookahead_enabled() {
    return basalt::core::exp_flag("kv_lookahead", 1.0) != 0.0;
}

KvStageSpec resolve_kv_stage(const core::SessionState& ss, const basalt::kernels::QsaShapes& s,
                             int64_t kv_cells_end, int kv_stages) {
    KvStageSpec sp;
    if (ss.qsa_states == nullptr) return sp;
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    if (q0.kv_mode != 1) return sp;
    const int64_t ps = std::max<int64_t>(1, s.page_size);
    const int64_t max_pages = std::max<int64_t>(1, q0.n_pages);
    int64_t pages = max_pages;
    if (kv_cells_end > 0) {
        pages = std::clamp<int64_t>((kv_cells_end + ps - 1) / ps, 1, max_pages);
    }
    sp.pages = pages;
    sp.cells = pages * ps;
    const bool la = kv_lookahead_enabled();
    sp.count = (kv_stages == 1 || !la) ? 1 : 2;
    return sp;
}

void take_stage_pages(Alloc& o, const core::QsaState& q0, const basalt::kernels::QsaShapes& s,
                      int64_t pages, basalt::kernels::KvHostPools& st, bool& ok) {
    st = {};
    if (q0.kv_mode != 1 || pages <= 0) return;
    const size_t rows = (size_t) pages * s.n_head_kv * s.page_size;
    if (q0.kv_k8v5) {
        st.k_q80 = o.take<uint8_t>(rows * basalt::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim), ok);
        st.v_q51 = o.take<uint8_t>(rows * basalt::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_q4) {
        st.k_q4 = o.take<uint8_t>(rows * basalt::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
        st.v_q4 = o.take<uint8_t>(rows * basalt::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_int8) {
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.v_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
    } else {
        st.k_pool = o.take<uint16_t>(rows * s.head_dim, ok);
        st.v_pool = o.take<uint16_t>(rows * s.head_dim, ok);
    }
}

// the staging pool of a streamed session: every page of one layer (same sequence in init and bytes_needed)
void take_stage(Alloc& o, const core::SessionState& ss, const basalt::kernels::QsaShapes& s,
                basalt::kernels::KvHostPools& st, bool& ok) {
    if (ss.qsa_states == nullptr) { st = {}; return; }
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    take_stage_pages(o, q0, s, q0.n_pages, st, ok);
}

KvStageSpec take_stages(Alloc& o, const core::SessionState& ss, const basalt::kernels::QsaShapes& s,
                        int64_t kv_cells_end, int kv_stages, basalt::kernels::KvHostPools (&st)[2], bool& ok) {
    st[0] = {};
    st[1] = {};
    const KvStageSpec sp = resolve_kv_stage(ss, s, kv_cells_end, kv_stages);
    if (sp.pages <= 0) return sp;
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    for (int i = 0; i < sp.count; ++i) take_stage_pages(o, q0, s, sp.pages, st[i], ok);
    return sp;
}
basalt::kernels::QsaAttnPools pools_of(const basalt::kernels::KvHostPools& h, const int32_t* table) {
    basalt::kernels::QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4; p.k_q80 = h.k_q80; p.v_q51 = h.v_q51;
    p.page_table = table;
    return p;
}

// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.  That is a large part of what a prompt token costs, which is what lets a chunk
// grow (every expert is streamed once per chunk, so a bigger chunk streams fewer bytes per token).  The sizes are
// counted with the same `take` sequence `init` uses; a mismatch makes `init` fail with "do not fit", never overlap.
// the tokens one native product runs at once, and the widest row count it has: its FP32 products' buffer
constexpr int64_t kNativeTokens = 1024;
size_t native_floats() { return (size_t) (kNativeTokens * std::max({C, 2 * ZV, N, SFF})); }
uint64_t gdn_set_bytes(size_t T, bool native_dense, size_t gdn_stage_bytes = 0) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<uint16_t>(T * C, ok); a.take<uint16_t>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<uint8_t>(gdn_work_bytes((int64_t) T, (int) HV), ok); a.take<uint16_t>(T * ZV, ok);
    if (native_dense) a.take<uint16_t>(T * ZV, ok);   // the norm's rows for a native out projection
    if (gdn_stage_bytes > 0) a.take<uint8_t>(gdn_stage_bytes, ok);
    return a.used;
}
uint64_t gdn_set_bytes(size_t T) { return gdn_set_bytes(T, false); }
// the hyper-connection's rows kept between halves: the bottleneck, and with BF16 matrices the gated rows, the
// bottleneck's BF16 image and the normed rows' BF16 image.  The hc read that ends a MoE half also sums the MoE
// combine's inputs (Dm, the slots, the router weights, the shared expert's rows, all in the MoE set), so the rows
// that read writes (the normed rows' image) sit past the MoE set; the rest is written only after it.
uint64_t hc_set_bytes(size_t T, bool hc_bf16, uint64_t moe_bytes) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * LR, ok);
    if (hc_bf16) { a.take<float>(T * D, ok); a.take<uint16_t>(T * LR, ok); }
    Alloc x; x.count_only = true;
    if (hc_bf16) x.take<uint16_t>(T * D, ok);
    Alloc e; e.count_only = true;
    e.take<float>(T * N, ok);   // the embedding rows (before the first layer), over the same bytes
    return std::max({a.used, e.used, hc_bf16 ? moe_bytes + x.used : 0});
}
// The QSA layer's rows in BF16 and the attention without an FP32 output: int8 / FP16 / K8V5 KV (only K8V5 may carry
// rotation; no hybrid, Q4, or FP4 pools) on the union kernels' geometry.  The other KV forms keep the FP32 rows and the
// decode kernels' fallbacks.
bool qsa_bf16_layout(const core::SessionState& ss, const basalt::kernels::QsaShapes& s, int64_t cap) {
    const core::QsaState& q = ss.qsa_states[ss.qsa_primary()];
    return (!q.kv_rot || q.kv_k8v5) && !q.kv_hybrid && !q.kv_q4 && !q.kv_fp4 && s.head_dim == 256 &&
           s.n_head == 8 * s.n_head_kv && s.n_head_kv <= 8 && s.idx_block == 4 && cap > 0 && cap <= 4 * 513;
}
// the bytes of `attn` on the BF16 path: the union tiles, the partitioned select's candidates, and the 512 KiB floor
// required so `qsa_block_topk_part` has at least one candidate chunk even at small T up to 2M context.
uint64_t qsa_attn_bytes(size_t T) {
    return std::max<uint64_t>({(uint64_t) T * ZV * sizeof(uint16_t),
                               basalt::kernels::qsa_prompt_union_scratch_bytes((int64_t) T) + 512, 524288ull});
}
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const basalt::kernels::QsaShapes& s, bool bf) {
    Alloc a; a.count_only = true; bool ok = true;
    if (bf) {
        a.take<uint16_t>(T * 512, ok); a.take<uint16_t>(T * 512, ok); a.take<uint16_t>(T * 2 * ZV, ok); a.take<uint16_t>(T * ZV, ok);
        a.take<float>(T * IDXD, ok); a.take<float>(T * IDXQ, ok); a.take<uint8_t>(qsa_attn_bytes(T), ok);
        a.take<uint16_t>(T * ZV, ok);
        a.take<int32_t>(T * (size_t) cap, ok);
        a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
        return a.used;
    }
    a.take<float>(T * 512, ok); a.take<float>(T * 512, ok); a.take<float>(T * 2 * ZV, ok); a.take<float>(T * ZV, ok);
    a.take<float>(T * IDXD, ok); a.take<float>(T * IDXQ, ok); a.take<float>(T * ZV, ok); a.take<uint16_t>(T * ZV, ok);
    a.take<int32_t>(T * (size_t) cap, ok);
    a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
    a.take<float>((size_t) attn_batch * basalt::kernels::qsa_decode_attn_scratch_floats(cap, s), ok);
    return a.used;
}
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const basalt::kernels::QsaShapes& s) {
    return qsa_set_bytes(T, cap, max_blocks, sel_batch, attn_batch, s, false);
}
const MmqPlan& mmq_plan() {
    static const MmqPlan plan = [] {
        MmqPlan p;
        const auto& lay = basalt::kernels::cpu::expert_layout();
        const bool on = mmq::built();
        const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
        p.fallback = !on || layers <= 0;
        for (int64_t l = 0; on && l < layers; ++l) {
            const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
            const int ut = lay.native ? lay.fmt[(size_t) l].up_type : 42;
            // a tile on every GPU for these shapes (gate+up: 1280 rows, or 640 each when their types differ; down: N
            // rows), else the FP16 path
            if (!mmq::fits(gt, ut == gt ? 2 * FF : FF) || !mmq::fits(ut, FF) || !mmq::fits(dt, N)) {
                // Q6_K experts never take the FP16 path: a build without their MMQ instance refuses the pack
                if (gt == 14 || dt == 14) {
                    basalt::log::error("basalt", "prefill: layer %lld has Q6_K experts and no MMQ kernel takes them", (long long) l);
                    std::exit(1);
                }
                p.fallback = true;
                continue;
            }
            p.layer[(size_t) l] = 1;
            p.any = true;
            p.gu_max = std::max(p.gu_max, mmq::gu_slot_bytes(gt, ut, FF, N));
            p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, FF));
        }
        return p;
    }();
    return plan;
}
// The scale slots of a group buffer (see MMQ_SCALES)
float* grp_scales(uint8_t* grp_d) { return (float*) (grp_d + MMQ_GROUP * mmq_plan().d_max + MMQ_TAIL); }
// A layout whose chunks run the fused experts (a streamed chunk of stream_all_min() tokens or more, or an all-resident
// chunk of resident_fused_min() tokens or more when `src` is false).  Its GU, H and Xq hold only the fused path's
// grouping tables, int8 H and per-token int8 activations, and Hq nothing: far less than MMQ's FP32 GU / H and per-slot
// q8_1 rows, which is what lets a bigger chunk or ring fit in the slots the prompt path borrows.  A last small chunk
// below the fused threshold still runs MMQ in the same buffers, so each keeps MMQ's size for that threshold minus 1.
bool fused_layout(size_t T, bool src) {
    if (NE < 1 || NE > f16::kPlanBlockThreads || !fused_ring() || !mmq_plan().any) return false;
    return src ? (ring_slots(T) > STAGE && (int64_t) T >= stream_all_min())
               : ((int64_t) T >= resident_fused_min());
}
// The MoE buffers MMQ and the fused path share: GU and H in floats, Xq and Hq in bytes.  Without `fused` (the
// default): MMQ's, for T tokens.
struct MoeBufs { size_t gu, h, xq, hq; };

bool fp4_tc_ok() {
#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC < 100
    return false;
#else
    static std::atomic<int> cc_major[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        (void) cudaGetLastError();
        return false;
    }
    int maj = cc_major[dev].load(std::memory_order_relaxed);
    if (maj == 0) {
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj <= 0) {
            (void) cudaGetLastError();
            return false;
        }
        cc_major[dev].store(maj, std::memory_order_relaxed);
    }
    return maj >= 10;
#endif
}

bool ada_e4m3_moe_ok() {
    if (fp4_tc_ok()) return false;
    static const int env = [] {
        const char* v = std::getenv("BASALT_QWEN4_PROMPT_E4M3");
        return v && *v ? std::atoi(v) : -1;
    }();
    if (env == 0) return false;
    static std::atomic<int> cc_ver[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        (void) cudaGetLastError();
        return false;
    }
    int cc = cc_ver[dev].load(std::memory_order_relaxed);
    if (cc == 0) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || maj <= 0) {
            (void) cudaGetLastError();
            return false;
        }
        cc = maj * 10 + min;
        cc_ver[dev].store(cc, std::memory_order_relaxed);
    }
    return cc >= 89;
}

// An NVFP4 pack's prompt experts run on the FP4 tensor cores on sm_100+: the activation planes, token scales and tile
// tables sit in Xq (the layer's token planes) and Hq (H planes).
bool fp4_pack() {
    if (!fp4_tc_ok()) return false;
    static const bool any = [] {
        const auto& lay = basalt::kernels::cpu::expert_layout();
        if (!lay.native) return false;
        for (const auto& f : lay.fmt)
            if (f.gu_type == GGML_TYPE_NVFP4 && f.d_type == GGML_TYPE_NVFP4 && f.tail != 0) return true;
        return false;
    }();
    return any;
}
size_t fp4_x_bytes(size_t tokens, int64_t /*ne*/) {
    return al256(fp4::token_bytes((int64_t) tokens, N)) + al256(tokens * sizeof(float));
}
size_t fp4_h_bytes(size_t rows) {
    return al256(fp4::a4_bytes((int64_t) rows, FF, MMQ_GROUP)) + al256(fp4::scale_count((int64_t) rows, MMQ_GROUP) * 4) +
           al256((size_t) 2 * (MMQ_GROUP + 1) * 4);
}
bool nvfp4_every_layer() {
    static const bool all = [] {
        const auto& lay = basalt::kernels::cpu::expert_layout();
        const MmqPlan& mp = mmq_plan();
        if (!lay.native || lay.fmt.empty() || !mp.any || mp.layer.size() < lay.fmt.size()) return false;
        for (size_t l = 0; l < lay.fmt.size(); ++l)
            if (!mp.layer[l] || lay.fmt[l].gu_type != GGML_TYPE_NVFP4 || lay.fmt[l].d_type != GGML_TYPE_NVFP4 ||
                lay.fmt[l].tail == 0)
                return false;
        return true;
    }();
    return all;
}
// Every layer's experts are NVFP4 on the FP4 path, so a chunk of FP4_MIN_TOKENS or more never runs MMQ.
bool fp4_every_layer() { return fp4_tc_ok() && nvfp4_every_layer(); }
bool e4m3_every_layer() {
    return ada_e4m3_moe_ok() && NE >= 1 && NE <= f16::kPlanBlockThreads && N % 128 == 0 && FF % 64 == 0 &&
           nvfp4_every_layer();
}
bool e4m3_fused_layout(size_t T, int64_t n_expert, bool src) {
    if (n_expert < 1 || n_expert > f16::kPlanBlockThreads || !fused::built() || fused_ring() || !e4m3_every_layer())
        return false;
    return src ? (ring_slots(T) > STAGE && (int64_t) T >= stream_all_min())
               : ((int64_t) T >= resident_fused_min());
}
// GPU-grouped host-sync-free flat NVFP4 layout: holds BF16 H and FP4 H planes for all T * K rows (eliminating per-layer
// cudaStreamSynchronize and CPU scatter while still shrinking total MoE scratch by removing unused GU & tiled Xq).
bool fp4_fused_layout(size_t T, bool src) {
    return NE >= 1 && NE <= f16::kPlanBlockThreads && src && fused::built() && !fused_ring() && fp4_every_layer() &&
           ring_slots(T) > STAGE && (int64_t) T >= std::max<int64_t>(stream_all_min(), FP4_MIN_TOKENS);
}
// Rows of GU and H a group's products hold at once.  The FP4 path indexes them by the group's own rows and splits a
// group above this cap (an expert has at most T rows); a chunk below FP4_MIN_TOKENS runs MMQ, which indexes them by
// the layer's absolute row, so the cap also covers that chunk's rows.
size_t group_rows_cap(size_t T) {
    if (!(fp4_every_layer() && (int64_t) T >= FP4_MIN_TOKENS)) return T * K;
    return std::min(T * K, std::max(T, (size_t) (FP4_MIN_TOKENS - 1) * K));
}
// The floats of Dm, the down products' rows.  The flat FP4 path's TMA down writes BF16 slot rows (T * K of N) and the
// slots' assignment table after them (expert_fp4.cpp); a chunk below the streamed walk's size runs MMQ's FP32 rows.
size_t dm_floats(size_t T, bool fp4_fused) {
    if (!fp4_fused || !fp4::tma_fits((int) N, (int) FF)) return T * K * N;
    const size_t ts = (size_t) std::min<int64_t>((int64_t) T, std::max<int64_t>(stream_all_min(), FP4_MIN_TOKENS) - 1);
    const size_t bf16_rows = al256(T * K * N * sizeof(uint16_t)) + al256(T * K * sizeof(int32_t));
    return std::max<size_t>(ts * K * N, (bf16_rows + 3) / 4);
}
MoeBufs moe_bufs(size_t T, int64_t n_expert, bool fused, bool fp4_fused, bool src = true) {
    if (fp4_fused) {
        // MMQ runs only on chunks below FP4_MIN_TOKENS (fp4_fused_layout guarantees fp4_every_layer());
        // chunks in [FP4_MIN_TOKENS, stream_all_min()) run Group::compute_fp4 using fp4_x_bytes/fp4_h_bytes/gr.
        const size_t qt = (size_t) std::min<int64_t>((int64_t) T, FP4_MIN_TOKENS - 1);
        const size_t gr = group_rows_cap(T);
        const size_t grp_b = al256(fused::group_bytes((int64_t) (T * K), (int) n_expert)) +
                             al256(3 * (size_t) (n_expert + 1) * sizeof(int32_t));
        const size_t gu_f = std::max<size_t>(qt * K * 2 * FF, (grp_b + 3) / 4);
        const size_t h_f = std::max({qt * K * FF, gr * FF, (T * K * FF * sizeof(uint16_t) + 3) / 4});
        const size_t xq = std::max<size_t>(mmq::q8_bytes((int64_t) (qt * K), N), fp4_x_bytes(T, n_expert));
        const size_t hq_fused = al256(fp4::a4_bytes((int64_t) (T * K), FF, (int) n_expert)) +
                                al256(fp4::scale_count((int64_t) (T * K), (int) n_expert) * sizeof(float));
        const size_t hq = std::max({mmq::q8_bytes((int64_t) (qt * K), FF), fp4_h_bytes(gr), hq_fused});
        return {gu_f, h_f, xq, hq};
    }
    if (e4m3_fused_layout(T, n_expert, src)) {
        const int64_t min_t = src ? stream_all_min() : resident_fused_min();
        const size_t ts = (size_t) std::min<int64_t>((int64_t) T, std::max<int64_t>(0, min_t - 1));
        const size_t grp_b = al256(fused::group_bytes((int64_t) (T * K), (int) n_expert)) +
                             al256((size_t) (n_expert + 1) * sizeof(int32_t)) +
                             al256((size_t) n_expert * sizeof(unsigned long long));
        const size_t gu_e = std::max<size_t>(ts * K * 2 * FF, (grp_b + 3) / 4);
        const size_t h_e = std::max<size_t>(ts * K * FF, (T * K * FF * sizeof(uint16_t) + 3) / 4);
        const size_t xq_e = std::max<size_t>(mmq::q8_bytes((int64_t) (ts * K), N),
                                             al256(T * N) + al256(T * sizeof(float)));
        const size_t hq_e = std::max<size_t>(mmq::q8_bytes((int64_t) (ts * K), FF),
                                             al256(T * K * FF) + al256(T * K * sizeof(float)));
        return {gu_e, h_e, xq_e, hq_e};
    }
    if (!fused) {
        // MMQ's int8 planes are only needed for rows a chunk below FP4_MIN_TOKENS runs; the FP4 planes cover the rest
        const size_t qt = fp4_every_layer() && (int64_t) T >= FP4_MIN_TOKENS ? (size_t) (FP4_MIN_TOKENS - 1) : T;
        const size_t gr = group_rows_cap(T);
        size_t xq = mmq::q8_bytes((int64_t) (qt * K), N), hq = mmq::q8_bytes((int64_t) (qt * K), FF);
        if (fp4_pack()) { xq = std::max(xq, fp4_x_bytes(T, n_expert)); hq = std::max(hq, fp4_h_bytes(gr)); }
        return {gr * 2 * FF, gr * FF, xq, hq};
    }
    const int64_t min_t = src ? stream_all_min() : resident_fused_min();
    const size_t ts = (size_t) std::min<int64_t>((int64_t) T, std::max<int64_t>(0, min_t - 1));   // MMQ's last small chunk
    return {std::max(ts * K * 2 * FF, (fused::group_bytes((int64_t) (T * K), (int) n_expert) + 3) / 4),
            std::max(ts * K * FF, (fused::act_bytes((int64_t) (T * K), FF) + 3) / 4),
            std::max(mmq::q8_bytes((int64_t) (ts * K), N), fused::act_bytes((int64_t) T, N)),
            mmq::q8_bytes((int64_t) (ts * K), FF)};
}
Fp4Ptrs fp4_ptrs(void* xq, void* hq, int64_t T, int64_t /*n_expert*/) {
    Fp4Ptrs p;
    uint8_t* x = (uint8_t*) xq;
    p.a4x = x;
    p.gsx = (float*) (x + al256(fp4::token_bytes(T, N)));
    uint8_t* h = (uint8_t*) hq;
    p.a4h = h;
    const size_t hrows = group_rows_cap((size_t) T);
    p.gsh = (float*) (h + al256(fp4::a4_bytes((int64_t) hrows, FF, MMQ_GROUP)));
    p.toh = (int32_t*) ((uint8_t*) p.gsh + al256(fp4::scale_count((int64_t) hrows, MMQ_GROUP) * 4));
    p.rel = p.toh + (MMQ_GROUP + 1);
    return p;
}
Fp4FusedPtrs fp4_fused_ptrs(void* xq, void* hq, void* gu, int64_t T, int64_t n_expert) {
    Fp4FusedPtrs p;
    uint8_t* x = (uint8_t*) xq;
    p.a4x = x;
    p.gsx = (float*) (x + al256(fp4::token_bytes(T, N)));
    uint8_t* h = (uint8_t*) hq;
    p.a4h = h;
    p.gsh = (float*) (h + al256(fp4::a4_bytes(T * K, FF, (int) n_expert)));
    p.grp = gu;
    uint8_t* g = (uint8_t*) gu + al256(fused::group_bytes(T * K, (int) n_expert));
    p.tile_off = (int32_t*) g;
    p.blk_off = p.tile_off + (n_expert + 1);
    p.blk_gate = p.blk_off + (n_expert + 1);
    return p;
}
E4m3FusedPtrs e4m3_fused_ptrs(void* xq, void* hq, void* h, void* gu, int64_t T, int64_t n_expert) {
    E4m3FusedPtrs p;
    uint8_t* x = (uint8_t*) xq;
    p.x_e4m3 = x;
    p.x_sc = (float*) (x + al256((size_t) T * N));
    uint8_t* hb = (uint8_t*) hq;
    p.h_e4m3 = hb;
    p.h_sc = (float*) (hb + al256((size_t) (T * K) * FF));
    p.h16 = reinterpret_cast<uint16_t*>(h);
    p.grp = gu;
    uint8_t* g = (uint8_t*) gu + al256(fused::group_bytes(T * K, (int) n_expert));
    p.blk_off = reinterpret_cast<int32_t*>(g);
    p.table = reinterpret_cast<unsigned long long*>(g + al256((size_t) (n_expert + 1) * sizeof(int32_t)));
    return p;
}
uint64_t moe_set_bytes_impl(size_t T, int64_t n_expert, bool fused, bool fp4_fused, bool src) {
    const MmqPlan& mp = mmq_plan();
    const MoeBufs mb = moe_bufs(T, n_expert, fused, fp4_fused, src);
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * n_expert, ok); a.take<float>(T * K, ok); a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    a.take<int32_t>(T * K, ok);
    if (mp.fallback) a.take<uint16_t>(T * K * N, ok);
    a.take<float>(mb.gu, ok);
    if (mp.fallback) a.take<uint16_t>(T * K * FF, ok);
    a.take<float>(dm_floats(T, fp4_fused), ok); a.take<uint16_t>(T * SFF, ok);
    a.take<uint16_t>(T * SFF, ok); a.take<uint16_t>(T * N, ok); a.take<float>(T, ok);
    if (mp.any) {
        a.take<uint8_t>(mb.xq, ok);
        a.take<float>(mb.h, ok);
        a.take<uint8_t>(mb.hq, ok);
    }
    return a.used;
}
uint64_t moe_set_bytes(size_t T, int64_t n_expert, bool fused, bool fp4_fused) {
    return moe_set_bytes_impl(T, n_expert, fused, fp4_fused, true);
}

}

bool Prefill::carve(size_t T, void* alloc, int64_t kv_cells_end, int kv_stages, int ring) {
    Impl& m = *impl_;
    Alloc& o = *static_cast<Alloc*>(alloc);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    bool ok = true;
    m.R = o.take<float>(T * D, ok);
    m.Rb = (uint16_t*) m.R;
    m.inj = o.take<float>(T * HC, ok);
    m.grs = o.take<float>(T * HC, ok);   // the row scales: written by the hc read, read by the next mix
    m.mixed = o.take<float>(T * N, ok); m.mixed_bf = o.take<uint16_t>(T * N, ok);
    m.mixed_h = o.take<uint16_t>(T * N, ok); m.bo = o.take<uint16_t>(T * N, ok);
    m.steps_dev = o.take<int32_t>(T * basalt::kernels::kStepCount, ok);
    // the int8 image of a product's activations (prefill/i8_gemm.hpp), skipped when every dense and hc product is native/BF16
    m.act_i8 = (!g.native_dense || !g.hc_bf16) ? o.take<uint8_t>(i8::plane_bytes((int64_t) T, D), ok) : nullptr;
    m.gemm.bind_i8(m.act_i8, m.act_i8 ? i8::plane_bytes((int64_t) T, D) : 0);
    if (m.g->native_dense) {   // native GGUF blocks' FP32 products, rounded to BF16 rows
        m.nat = o.take<float>(native_floats(), ok);
        m.gemm.bind_native(m.nat, (int64_t) native_floats());
    }
    basalt::kernels::QsaShapes s = basalt::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    m.cap = basalt::kernels::qsa_selection_width(basalt::kernels::kTopkMaxCells, s);
    m.max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    m.qsa_bf16 = qsa_bf16_layout(ss, s, m.cap);
    {
        // one region for the attention half's and the MoE half's scratch (see gdn_set_bytes)
        const bool has_src = m.src != nullptr;
        const bool fz = fused_layout(T, has_src);
        const bool fp4_fz = fp4_fused_layout(T, has_src);
        const MoeBufs mb = moe_bufs(T, m.g->n_expert, fz, fp4_fz, has_src);
        // the indexer's scores take as many queries a call as the region holds anyway (at least 256, at most 4096):
        // fuller grids for the scorer and the top-k, no extra memory; the ids do not depend on the batch
        const size_t gdn_stage_b = g.n_gdn_layers() > 0 ? (size_t) core::gdn_rec_bytes(g, ss.gdn_bf16) : 0;
        const uint64_t moe_bytes = moe_set_bytes_impl(T, m.g->n_expert, fz, fp4_fz, has_src);
        const uint64_t others = std::max({gdn_set_bytes(T, m.g->native_dense, gdn_stage_b), moe_bytes, hc_set_bytes(T, m.g->hc_bf16, moe_bytes)});
        m.sel_batch = 256;
        while (m.sel_batch * 2 <= std::min<int64_t>(4096, ((int64_t) T + 255) / 256 * 256) &&
               qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch * 2, m.attn_batch, s, m.qsa_bf16) <= others)
            m.sel_batch *= 2;
        const uint64_t region = std::max(others, qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch, m.attn_batch, s, m.qsa_bf16));
        uint8_t* base = o.take<uint8_t>((size_t) region, ok);
        m.region = base;
        m.region_bytes = region;
        {
            // the hyper-connection's rows are only live between one half's end and the next half's mix, when the
            // region holds no scratch, and the embedding rows before the first layer's: they sit at its start, except
            // the normed rows' image, written by the hc read that still sums the MoE set's rows (hc_set_bytes)
            Alloc h;
            h.base = base; h.cap = region; h.owned = &m.owned;
            m.lo = h.take<float>(T * LR, ok);
            if (m.g->hc_bf16) {
                m.gated = h.take<float>(T * D, ok); m.lo16 = h.take<uint16_t>(T * LR, ok);
                Alloc x;
                x.base = base + moe_bytes; x.cap = region - moe_bytes; x.owned = &m.owned;
                m.xn16 = x.take<uint16_t>(T * D, ok);
            }
            Alloc e;
            e.base = base; e.cap = region; e.owned = &m.owned;
            m.emb = e.take<float>(T * N, ok);
        }
        Alloc a;
        a.base = base; a.cap = region; a.owned = &m.owned;
        m.qkv = a.take<uint16_t>(T * C, ok); m.z = a.take<uint16_t>(T * ZV, ok); m.ab = a.take<float>(T * 2 * HV, ok);
        m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.gdn_work = a.take<uint8_t>(gdn_work_bytes((int64_t) T, (int) HV), ok);
        m.y = a.take<uint16_t>(T * ZV, ok);
        if (m.g->native_dense) m.yn = a.take<uint16_t>(T * ZV, ok);
        m.gdn_stage = gdn_stage_b > 0 ? reinterpret_cast<float*>(a.take<uint8_t>(gdn_stage_b, ok)) : nullptr;
        Alloc b;
        b.base = base; b.cap = region; b.owned = &m.owned;
        if (m.qsa_bf16) {
            m.Kb = b.take<uint16_t>(T * 512, ok); m.Vb = b.take<uint16_t>(T * 512, ok);
            m.Qfb = b.take<uint16_t>(T * 2 * ZV, ok); m.qb = b.take<uint16_t>(T * ZV, ok);
            m.idx_raw = b.take<float>(T * IDXD, ok); m.q_idx = b.take<float>(T * IDXQ, ok);
            m.attn_bytes = qsa_attn_bytes(T);
            m.attn = (float*) b.take<uint8_t>(m.attn_bytes, ok); m.attn_h = b.take<uint16_t>(T * ZV, ok);
            m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok);
            m.sel_scores = b.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
        } else {
            m.Kc = b.take<float>(T * 512, ok); m.Vc = b.take<float>(T * 512, ok); m.Qf = b.take<float>(T * 2 * ZV, ok);
            m.q = b.take<float>(T * ZV, ok); m.idx_raw = b.take<float>(T * IDXD, ok); m.q_idx = b.take<float>(T * IDXQ, ok);
            m.attn_bytes = (uint64_t) T * ZV * sizeof(float);
            m.attn = b.take<float>(T * ZV, ok); m.attn_h = b.take<uint16_t>(T * ZV, ok);
            m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok);
            m.sel_scores = b.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
            m.attn_scratch = b.take<float>((size_t) m.attn_batch * basalt::kernels::qsa_decode_attn_scratch_floats(m.cap, s), ok);
        }
        Alloc c;
        c.base = base; c.cap = region; c.owned = &m.owned;
        m.logits = c.take<float>(T * m.g->n_expert, ok); m.w = c.take<float>(T * K, ok); m.ids = c.take<int32_t>(T * K, ok);
        m.slot_dev = c.take<int32_t>(T * K, ok); m.src_dev = c.take<int32_t>(T * K, ok);
        const MmqPlan& mp = mmq_plan();
        m.Xs = mp.fallback ? c.take<uint16_t>(T * K * N, ok) : nullptr;
        m.GU = c.take<float>(mb.gu, ok);
        m.Hh = mp.fallback ? c.take<uint16_t>(T * K * FF, ok) : nullptr;
        m.Dm = c.take<float>(dm_floats(T, fp4_fz), ok);
        m.sgate = c.take<uint16_t>(T * SFF, ok); m.sup = c.take<uint16_t>(T * SFF, ok);
        m.shared = c.take<uint16_t>(T * N, ok); m.sg = c.take<float>(T, ok);
        if (mp.any) {
            m.Xq = c.take<uint8_t>(mb.xq, ok);
            m.H = c.take<float>(mb.h, ok);
            m.Hq = c.take<uint8_t>(mb.hq, ok);
        }
        if (base == nullptr) ok = false;
    }
    if (mmq_plan().fallback) {
        for (int i = 0; i < DQ; ++i) { m.dq_gu[i] = o.take<uint16_t>(2 * FF * N, ok); m.dq_d[i] = o.take<uint16_t>(N * FF, ok); }
    } else {
        for (int i = 0; i < DQ; ++i) { m.dq_gu[i] = nullptr; m.dq_d[i] = nullptr; }
    }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        m.ids_identity = o.take<int32_t>(T * K, ok);
        m.bounds_dev = o.take<int32_t>((size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2)), ok);
        m.grp_gu = o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        m.grp_d = o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL + MMQ_SCALES, ok);
        // (written at every run's start, not here: when serving, these are live expert-cache slots until a request
        // lends them - a write now would corrupt a resident expert)
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
    }
    m.ring = ring > 0 ? ring : ring_slots(T);
    for (int i = 0; i < m.ring; ++i) {
        m.stage_dev[i] = o.take<uint8_t>((size_t) MAXBLOB(), ok);
        m.stage_live[i] = false;                        // a new buffer: nothing of an earlier layout to wait for
        m.used_of[i] = i;
    }
    m.ple_emb = o.take<float>(T * N, ok);
    m.ple_norm = o.take<float>((size_t) basalt::kernels::ple_hc_dim(), ok);
    const KvStageSpec ksp = take_stages(o, ss, s, kv_cells_end, kv_stages, m.stage, ok);
    m.stage_count = ksp.count;
    m.stage_cells = ksp.cells;
    m.kv_stage_used_live[0] = m.kv_stage_used_live[1] = false;
    m.T = (int64_t) T;
    return ok;
}

bool Prefill::Layout::covers(const Prefill& path) const {
    return path.chunk() == chunk && path.ring_depth() == ring &&
           (cells == 0 || (path.kv_stage_cells() >= cells && path.kv_stage_count() == stages));
}

bool Prefill::relayout(const Layout& layout, void* borrow, uint64_t borrow_bytes, std::string& err) {
    const int64_t chunk = layout.chunk;
    Impl& m = *impl_;
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max || layout.ring <= 0 || layout.ring > RING_MAX) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess || cudaStreamSynchronize(m.copy) != cudaSuccess) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    bool ok = true;
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    void* ws = o.take<uint8_t>(GEMM_WS, ok);
    if (ok) m.gemm.rebind(gs, GEMM_SCRATCH, ws, GEMM_WS);
    if (!ok || !carve((size_t) chunk, &o, layout.end, layout.stages, layout.ring)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
    return true;
}

int64_t Prefill::chunk() const { return impl_->T; }
int64_t Prefill::kv_stage_cells() const { return impl_->stage_cells; }
int Prefill::kv_stage_count() const { return impl_->stage_count; }

void Prefill::set_pinned_share(double share) { g_pinned_share = share; }
float* Prefill::Impl::mixed32(int64_t T, void* stream) {
    if (!mixed32_ok) {
        h_to_f(mixed_h, mixed, T * N, stream);
        mixed32_ok = true;
    }
    return mixed;
}

void Prefill::set_stream_all_min(int64_t tokens) { g_stream_all_min = tokens; }
void Prefill::set_cpu_pool(kernels::cpu::ExpertPool* pool) { cpu_pool_ = pool; }
void Prefill::set_cpu_share(double share) { impl_->cpu_share_now = std::max(0.0, std::min(share, 1.0)); }
int Prefill::ring_depth() const { return impl_->ring; }
double Prefill::pinned_share() { return g_pinned_share; }

namespace { constexpr uint64_t kSizingSlack = 8u << 20; }   // alignment slack of a borrowed region

uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                               int64_t kv_cells_end, int kv_stages) {
    return plan(g, ss, chunk, kv_cells_end, kv_stages).bytes;
}

Prefill::Layout Prefill::plan(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                               int64_t kv_cells_end, int kv_stages, int depth) {
    // Count the same sequence as init, retaining the ring and resolved KV geometry for binding.
    sync_dims(g);
    const size_t T = (size_t) chunk;
    bool ok = true;
    Alloc o;
    o.count_only = true;
    o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    o.take<uint8_t>(GEMM_WS, ok);
    auto f = [&](size_t n) { o.take<float>(n, ok); };
    // `carve`'s order, buffer for buffer: R, inj, the row scales, mixed, mixed_bf, mixed_h, bo, steps, the int8
    // activations (the other hyper-connection rows live in the region).
    f(T * D);
    f(T * HC); f(T * HC); f(T * N); o.take<uint16_t>(T * N, ok); o.take<uint16_t>(T * N, ok); o.take<uint16_t>(T * N, ok);
    o.take<int32_t>(T * basalt::kernels::kStepCount, ok);
    if (!g.native_dense || !g.hc_bf16) o.take<uint8_t>(i8::plane_bytes((int64_t) T, D), ok);
    if (g.native_dense) f(native_floats());
    basalt::kernels::QsaShapes s = basalt::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    const int64_t cap = basalt::kernels::qsa_selection_width(basalt::kernels::kTopkMaxCells, s);
    const int64_t max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    const size_t gdn_stage_b = g.n_gdn_layers() > 0 ? (size_t) core::gdn_rec_bytes(g, ss.gdn_bf16) : 0;
    o.take<uint8_t>((size_t) std::max({gdn_set_bytes(T, g.native_dense, gdn_stage_b), qsa_set_bytes(T, cap, max_blocks, 256, 32, s, qsa_bf16_layout(ss, s, cap)),
                                       moe_set_bytes(T, g.n_expert, fused_layout(T, true), fp4_fused_layout(T, true)),
                                       hc_set_bytes(T, g.hc_bf16, moe_set_bytes(T, g.n_expert, fused_layout(T, true), fp4_fused_layout(T, true)))}), ok);
    if (mmq_plan().fallback) {
        for (int i = 0; i < DQ; ++i) { o.take<uint16_t>(2 * FF * N, ok); o.take<uint16_t>(N * FF, ok); }
    }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        o.take<int32_t>(T * K, ok);
        o.take<int32_t>((size_t) (2 * (g.n_expert + g.n_expert / MMQ_GROUP + 2)), ok);
        o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL + MMQ_SCALES, ok);
    }
    const int ring = ring_slots(T, depth);
    for (int i = 0; i < ring; ++i) o.take<uint8_t>((size_t) MAXBLOB(), ok);
    f(T * N);
    f((size_t) basalt::kernels::ple_hc_dim());
    basalt::kernels::KvHostPools stage[2];
    const uint64_t before = o.used;
    const auto spec = take_stages(o, ss, s, kv_cells_end, kv_stages, stage, ok);
    return {chunk, kv_cells_end, spec.cells, spec.count, ring, o.used + kSizingSlack, (o.used - before) / spec.count};
}

bool Prefill::layout_fits(const core::ModelGeometry& g, core::SessionState& ss, int64_t chunk, bool with_source,
                          uint64_t* used, uint64_t* capacity, int64_t kv_cells_end, int kv_stages, int depth) {
    sync_dims(g);
    Prefill p;
    Impl& m = *p.impl_;
    m.g = &g;
    m.ss = &ss;
    m.src = with_source ? reinterpret_cast<core::ExpertSource*>(alignof(std::max_align_t)) : nullptr;   // only tested for null
    const Layout layout = plan(g, ss, chunk, kv_cells_end, kv_stages, depth);
    const uint64_t cap = layout.bytes - kSizingSlack;   // the layout must fit the count itself
    bool ok = true;
    Alloc o;
    o.base = reinterpret_cast<uint8_t*>(uint64_t{1} << 20);   // never dereferenced
    o.cap = cap;
    o.owned = &m.owned;
    o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    o.take<uint8_t>(GEMM_WS, ok);
    ok = p.carve((size_t) layout.chunk, &o, layout.end, layout.stages, layout.ring) && layout.covers(p) && ok;
    // the hc read that ends a MoE half sums the combine's inputs while it writes the row scales and the normed rows'
    // image: those must not alias them
    const size_t T = (size_t) chunk;
    const bool fp4_fz = fp4_fused_layout(T, m.src != nullptr);
    const auto span = [](const void* p, size_t bytes) {
        return std::pair<uintptr_t, uintptr_t>{(uintptr_t) p, (uintptr_t) p + (p != nullptr ? bytes : 0)};
    };
    const std::pair<uintptr_t, uintptr_t> written[] = {span(m.grs, T * HC * 4), span(m.xn16, T * D * 2)};
    const std::pair<uintptr_t, uintptr_t> read[] = {span(m.w, T * K * 4), span(m.slot_dev, T * K * 4),
                                                    span(m.Dm, dm_floats(T, fp4_fz) * 4), span(m.shared, T * N * 2),
                                                    span(m.sg, T * 4)};
    for (const auto& a : written)
        for (const auto& b : read)
            if (a.first < b.second && b.first < a.second) ok = false;
    if (used) *used = o.used;
    if (capacity) *capacity = cap;
    return ok && o.used <= cap;
}

int64_t Prefill::ring_slots_for(int64_t chunk) { return ring_slots((size_t) chunk); }

}  // namespace basalt::prefill
