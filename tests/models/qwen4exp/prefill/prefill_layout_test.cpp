// prefill_layout_test - the prompt path's buffer layout against its sizing, without allocating device memory.
// `Prefill::bytes_needed` counts every buffer `init` carves, and the attention half's, the MoE half's and the
// hyper-connection rows' scratch share one region sized as the largest of them; `Prefill::layout_fits` carves the
// same sequence over a region of exactly that count and fails when a buffer or an aliased set overruns it.  Swept over
// chunk sizes around every threshold (the FP4 minimum, the streamed walk, the largest chunk), with and without an
// expert source, a resident and a streamed KV, the ring depths, and BF16 or 8-bit hyper-connection matrices;
// `layout_fits` also fails when the hc read that sums the MoE combine writes over the combine's inputs.  The expert
// layout is process-wide, so the layout is the argument: nvfp4 (every layer NVFP4 with a tail: the FP4 path), mixed
// (NVFP4 and K-quant layers), kquant (Q4_K / Q5_1) and q2 (no native layout, as in the IQ and Q2_0 packs).  Needs a
// CUDA device for the MMQ plan (exit 77 without).
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace {
namespace cpu = basalt::kernels::cpu;
using basalt::prefill::Prefill;

constexpr int kNvfp4 = 40, kQ4K = 12, kQ51 = 7, kIq4Xs = 23;

bool load_layout(const std::string& mode, const basalt::core::ModelGeometry& g, std::string& err) {
    if (mode == "q2") return true;   // no layout: the IQ and Q2_0 packs'
    std::ostringstream t;
    t << "# experts v6: test\n";
    uint64_t off = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        int gt = kNvfp4, dt = kNvfp4;
        if (mode == "kquant") { gt = kQ4K; dt = kQ51; }
        if (mode == "mixed" && l % 2 == 1) { gt = kQ4K; dt = kQ51; }
        if (mode == "a3b") { gt = kIq4Xs; dt = kQ4K; }
        cpu::NativeFmt f;
        if (!cpu::native_fmt(gt, dt, (int) g.n_embd, (int) g.n_ff, f, err)) return false;
        t << l << ' ' << gt << ' ' << dt << ' ' << off << ' ' << f.bytes << '\n';
        off += f.bytes * (uint64_t) g.n_expert;
    }
    return cpu::expert_layout_load_text(t.str(), g.n_layers, g.n_expert, err, g.n_embd, g.n_ff);
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const std::string mode = argc > 1 ? argv[1] : "nvfp4";
    basalt::core::ModelGeometry g;
    if (mode == "a3b") {
        basalt::models::qwen4exp::active_shape_index_ref() = basalt::models::qwen4exp::kA3bShape;
        g.n_layers = 40;
        g.n_embd = 2048;
        g.n_ff = 512;
        g.n_expert = 256;
        g.n_expert_used = 8;
        g.hc_lr = 256;
        g.ssm_v_heads = 32;
        g.ssm_k_heads = 16;
        g.ssm_conv_channels = 8192;
        g.ssm_value_dim = 4096;
        g.n_head = 16;
        g.n_head_kv = 2;
        g.head_dim = 256;
        g.ple_layer = -1;
        g.ple_dim = 0;
    }
    std::string err;
    if (!load_layout(mode, g, err)) {
        std::printf("layout %s: %s\n", mode.c_str(), err.c_str());
        return 1;
    }
    int fails = 0, cases = 0;
    uint64_t worst_headroom = ~0ull;
    for (int cfg = 0; cfg < 4; ++cfg) {
        g.native_dense = (cfg & 1) != 0;
        const bool k8v5 = (cfg & 2) != 0;
        for (int pass = 0; pass < 4; ++pass) {
            const int kv_mode = pass % 2;
            g.hc_bf16 = pass >= 2;   // BF16 hyper-connection matrices (a pack without int8 or FP8 hc rows)
            basalt::core::SessionState ss;
            basalt::core::QsaState qs;
            qs.max_cells = 300000;
            qs.kv_mode = kv_mode;
            qs.kv_k8v5 = k8v5;
            qs.kv_rot = k8v5;
            qs.kv_int8 = !k8v5;
            qs.n_pages = 1024;
            ss.qsa_states = &qs;
            for (int64_t stream_min : {int64_t{1024}, int64_t{6144}}) {
                Prefill::set_stream_all_min(stream_min);
                for (int ring : {9, 40, 256, 384}) {
                    Prefill::set_ring_depth(ring);
                    uint64_t prev_need = 0;
                    for (int64_t T : {1, 63, 256, 1023, 1024, 1025, 2048, 4096, 6143, 6144, 8192, 16384, 16385, 32768}) {
                        const uint64_t need = Prefill::bytes_needed(g, ss, T);
                        if (need < prev_need) {
                            ++fails;
                            std::printf("  FAIL non-monotone bytes_needed layout=%s native_dense=%d k8v5=%d kv_mode=%d stream_min=%lld ring=%d T=%lld: %llu < %llu\n",
                                        mode.c_str(), (int) g.native_dense, (int) k8v5, kv_mode, (long long) stream_min, ring, (long long) T,
                                        (unsigned long long) need, (unsigned long long) prev_need);
                        }
                        prev_need = need;
                        for (bool src : {true, false}) {
                            uint64_t used = 0, cap = 0;
                            const bool ok = Prefill::layout_fits(g, ss, T, src, &used, &cap);
                            ++cases;
                            if (cap >= used) worst_headroom = std::min<uint64_t>(worst_headroom, cap - used);
                            if (!ok) {
                                ++fails;
                                std::printf("  FAIL layout=%s native_dense=%d k8v5=%d kv_mode=%d hc_bf16=%d stream_min=%lld ring=%d T=%lld src=%d: used %llu of %llu\n",
                                            mode.c_str(), (int) g.native_dense, (int) k8v5, kv_mode, (int) g.hc_bf16, (long long) stream_min, ring, (long long) T, (int) src,
                                            (unsigned long long) used, (unsigned long long) cap);
                            }
                        }
                    }
                }
            }
            if (mode == "nvfp4" && !g.native_dense && !k8v5) {
                Prefill::set_ring_depth(384);
                Prefill::set_stream_all_min(1024);
                const uint64_t b1024 = Prefill::bytes_needed(g, ss, 18688);
                Prefill::set_stream_all_min(6144);
                const uint64_t b6144 = Prefill::bytes_needed(g, ss, 18688);
                ++cases;
                if (b6144 != b1024) {
                    ++fails;
                    std::printf("  FAIL nvfp4 fp4_fused bytes_needed depends on stream_min: %llu (6144) vs %llu (1024)\n",
                                (unsigned long long) b6144, (unsigned long long) b1024);
                }
            }
            ss.qsa_states = nullptr;
        }
    }
    std::printf("layout %s: %d cases, %d failed, least headroom %llu B\n", mode.c_str(), cases, fails,
                (unsigned long long) (worst_headroom == ~0ull ? 0 : worst_headroom));
    return fails ? 1 : 0;
}
