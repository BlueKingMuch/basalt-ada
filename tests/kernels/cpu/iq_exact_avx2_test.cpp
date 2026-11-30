// tests/kernels/cpu/iq_exact_avx2_test.cpp - the exact AVX2 i-quant rows bit for bit against ggml-cpu's AVX2 dots.
//
//     build/iq_exact_avx2_test [--bench]
//
// IQ1_S, IQ1_M, IQ2_XXS, IQ3_XXS and IQ4_XS rows of the DeepSeek-V4.1 geometry (gate/up rows of 5120 values, down rows
// of 2304) and of Hy4-flash's (rows of 1536) on random weights, on weights with every code bit set and every one clear,
// with saturating activations, for 1 to 8 tokens per call and row ranges that leave every pass width a remainder: every
// dot row and every gate/up row (SwiGLU limit 10 and none) must equal, bit for bit, what native_gu_rows' ggml path
// computes from ggml's single-token AVX2 dot.  `--bench`: one thread's rate per format and token count against the ggml
// dot, rows in cache and streamed from DRAM.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/iq_avx2.hpp"
#include "basalt/kernels/cpu/iq_exact_avx2.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

constexpr int MAXT = 8, MODES = 4;
constexpr float kLimit = 10.f;

// mode 0 random, 1 every code bit set, 2 random (with saturating activations), 3 every code bit clear; each block's
// fp16 scale small and finite
void fill(std::vector<uint8_t>& v, int type, uint64_t seed, int mode) {
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i + 8 <= v.size(); i += 8) {
        const uint64_t x = mode == 1 ? ~0ull : mode == 3 ? 0ull : rng();
        std::memcpy(v.data() + i, &x, 8);
    }
    const size_t bs = ggml_type_size((ggml_type) type);
    for (size_t b = 0; b + bs <= v.size(); b += bs) {
        const uint16_t d = (uint16_t) (0x2800 + (rng() & 0xff));
        if (type == 29) {   // IQ1_M: the scale's four nibbles sit on top of the four scale words (bytes 48..55)
            uint16_t sc[4];
            std::memcpy(sc, &v[b + 48], 8);
            for (int k = 0; k < 4; ++k) sc[k] = (uint16_t) ((sc[k] & 0x0fff) | (((d >> (4 * k)) & 0xf) << 12));
            std::memcpy(&v[b + 48], sc, 8);
        } else {
            std::memcpy(&v[b], &d, 2);
        }
    }
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// native_gu_rows' ggml path for one token and row (native_expert.cpp, gu_rows_ggml)
float gu_ref(ggml_vec_dot_t dot, int n, const uint8_t* gr, const uint8_t* ur, const void* a, float limit,
             float sg = 1.f, float su = 1.f, bool scaled = false) {
    float g = 0.f, u = 0.f;
    dot(n, &g, 0, gr, 0, a, 0, 1);
    dot(n, &u, 0, ur, 0, a, 0, 1);
    if (scaled) {
        g *= sg;
        u *= su;
    }
    if (limit > 0.f) {
        g = std::fmin(g, limit);
        u = std::fmax(std::fmin(u, limit), -limit);
    }
    return (g / (1.f + std::exp(-g))) * u;
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) bench |= std::string(argv[i]) == "--bench";
    if (!cpu::cpu_avx2_ok()) {
        std::printf("iq_exact_avx2_test SKIPPED: this CPU lacks AVX2\n");
        return 0;
    }
    int bad = 0;
    for (const int type : {19, 29, 16, 18, 23}) {
        const ggml_type_traits_cpu* tr = ggml_get_type_traits_cpu_avx2((ggml_type) type);
        if (tr == nullptr || tr->vec_dot == nullptr || tr->vec_dot_type != GGML_TYPE_Q8_K) {
            std::printf("type %d: no AVX2 ggml dot against Q8_K\n", type);
            return 1;
        }
        for (const int n : {5120, 2304, 1536}) {
            const int R = 27;   // odd: passes of four and of two rows both end in single rows
            const size_t row = ggml_row_size((ggml_type) type, n);
            size_t mismatches = 0, checked = 0;
            std::mt19937 rng(7 + (unsigned) type + (unsigned) n);
            for (int mode = 0; mode < MODES; ++mode) {
                std::vector<uint8_t> w(2 * R * row);   // gate rows, then up rows
                fill(w, type, 1000 + (uint64_t) type * 13 + (uint64_t) n + (uint64_t) mode, mode);
                std::vector<std::vector<uint8_t>> act(MAXT, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_K, n)));
                std::vector<float> x((size_t) n);
                for (int t = 0; t < MAXT; ++t) {
                    for (auto& v : x) v = mode == 2 ? ((rng() & 1) ? 4.f : -4.f) : (float) ((int) (rng() % 2001) - 1000) / 400.f;
                    cpu::quantize_q8_K_avx2(x.data(), act[(size_t) t].data(), n);
                }
                const void* ap[MAXT];
                for (int t = 0; t < MAXT; ++t) ap[t] = act[(size_t) t].data();
                // the reference: every token alone through ggml's dot
                constexpr float kSg = 0.73f, kSu = -1.19f;
                std::vector<float> dref((size_t) MAXT * R), gref((size_t) MAXT * R), gref0((size_t) MAXT * R), grefs((size_t) MAXT * R);
                for (int t = 0; t < MAXT; ++t)
                    for (int r = 0; r < R; ++r) {
                        float s = 0.f;
                        tr->vec_dot(n, &s, 0, w.data() + (size_t) r * row, 0, ap[t], 0, 1);
                        dref[(size_t) t * R + r] = s;
                        gref[(size_t) t * R + r] = gu_ref(tr->vec_dot, n, w.data() + (size_t) r * row,
                                                          w.data() + (size_t) (R + r) * row, ap[t], kLimit);
                        gref0[(size_t) t * R + r] = gu_ref(tr->vec_dot, n, w.data() + (size_t) r * row,
                                                           w.data() + (size_t) (R + r) * row, ap[t], 0.f);
                        grefs[(size_t) t * R + r] = gu_ref(tr->vec_dot, n, w.data() + (size_t) r * row,
                                                           w.data() + (size_t) (R + r) * row, ap[t], kLimit, kSg, kSu, true);
                    }
                for (int nt = 1; nt <= MAXT; ++nt) {
                    std::vector<float> d((size_t) nt * R), g((size_t) nt * R), g0((size_t) nt * R), gs((size_t) nt * R);
                    float* dp[MAXT];
                    float* gp[MAXT];
                    float* g0p[MAXT];
                    float* gsp[MAXT];
                    for (int t = 0; t < nt; ++t) {
                        dp[t] = d.data() + (size_t) t * R;
                        gp[t] = g.data() + (size_t) t * R;
                        g0p[t] = g0.data() + (size_t) t * R;
                        gsp[t] = gs.data() + (size_t) t * R;
                    }
                    for (const auto [a, b] : {std::pair<int, int>{0, 5}, {5, R}}) {   // two ranges: a call that starts past row 0
                        cpu::iq_exact_256_down_rows(type, w.data(), row, n, ap, nt, dp, a, b);
                        cpu::iq_exact_256_gu_rows(type, w.data(), row, (size_t) R * row, n, 1.f, 1.f, false, kLimit, ap, nt, gp, a, b);
                        cpu::iq_exact_256_gu_rows(type, w.data(), row, (size_t) R * row, n, 1.f, 1.f, false, 0.f, ap, nt, g0p, a, b);
                        cpu::iq_exact_256_gu_rows(type, w.data(), row, (size_t) R * row, n, kSg, kSu, true, kLimit, ap, nt, gsp, a, b);
                    }
                    for (int t = 0; t < nt; ++t)
                        for (int r = 0; r < R; ++r) {
                            const size_t k = (size_t) t * R + r;
                            mismatches += std::memcmp(&d[k], &dref[k], 4) != 0;
                            mismatches += std::memcmp(&g[k], &gref[k], 4) != 0;
                            mismatches += std::memcmp(&g0[k], &gref0[k], 4) != 0;
                            mismatches += std::memcmp(&gs[k], &grefs[k], 4) != 0;
                            checked += 4;
                        }
                }
            }
            std::printf("type %2d n %4d: %zu of %zu words differ from ggml's dot\n", type, n, mismatches, checked);
            bad += mismatches != 0;
        }
    }
    if (bench) {   // the limited layers' formats at their models' row widths: plain rows, then gate/up rows with the limit
        for (const auto [type, n] : {std::pair<int, int>{19, 5120}, {29, 5120}, {16, 5120}, {18, 1536}, {23, 1536}}) {
            const ggml_type_traits_cpu* tr = ggml_get_type_traits_cpu_avx2((ggml_type) type);
            const size_t row = ggml_row_size((ggml_type) type, n);
            for (const bool stream : {false, true}) {
                const int R = (stream ? (int) ((256u << 20) / row) : 32) & ~1;   // 256 MiB streamed, or 32 rows in cache
                const int H = R / 2;                                              // gate rows, then as many up rows
                std::vector<uint8_t> w((size_t) R * row);
                fill(w, type, 42, 0);
                std::vector<std::vector<uint8_t>> act(4, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_K, n)));
                std::vector<float> x((size_t) n);
                std::mt19937 rng(3);
                const void* ap[4];
                for (int t = 0; t < 4; ++t) {
                    for (auto& v : x) v = (float) ((int) (rng() % 2001) - 1000) / 400.f;
                    cpu::quantize_q8_K_avx2(x.data(), act[(size_t) t].data(), n);
                    ap[t] = act[(size_t) t].data();
                }
                std::vector<float> out((size_t) 4 * R);
                float* op[4] = {out.data(), out.data() + R, out.data() + 2 * R, out.data() + 3 * R};
                const int reps = stream ? 4 : 2000;
                for (const int nt : {1, 2, 4}) {
                    double best_g = 1e30, best_e = 1e30, best_gg = 1e30, best_ge = 1e30;
                    for (int pass = 0; pass < 3; ++pass) {
                        double t0 = now_ms();
                        for (int k = 0; k < reps; ++k)
                            for (int r = 0; r < R; ++r)
                                for (int t = 0; t < nt; ++t) tr->vec_dot(n, &op[t][r], 0, w.data() + (size_t) r * row, 0, ap[t], 0, 1);
                        best_g = std::fmin(best_g, now_ms() - t0);
                        t0 = now_ms();
                        for (int k = 0; k < reps; ++k) cpu::iq_exact_256_down_rows(type, w.data(), row, n, ap, nt, op, 0, R);
                        best_e = std::fmin(best_e, now_ms() - t0);
                        t0 = now_ms();
                        for (int k = 0; k < reps; ++k)
                            for (int r = 0; r < H; ++r)
                                for (int t = 0; t < nt; ++t)
                                    op[t][r] = gu_ref(tr->vec_dot, n, w.data() + (size_t) r * row, w.data() + (size_t) (H + r) * row, ap[t], kLimit);
                        best_gg = std::fmin(best_gg, now_ms() - t0);
                        t0 = now_ms();
                        for (int k = 0; k < reps; ++k)
                            cpu::iq_exact_256_gu_rows(type, w.data(), row, (size_t) H * row, n, 1.f, 1.f, false, kLimit, ap, nt, op, 0, H);
                        best_ge = std::fmin(best_ge, now_ms() - t0);
                    }
                    const double bytes = (double) reps * R * row;
                    std::printf("bench type %2d n %4d %s nt %d: rows ggml %6.2f GB/s, exact %6.2f GB/s (x%.2f); gate/up ggml %6.2f GB/s, "
                                "exact %6.2f GB/s of weights (x%.2f)\n", type, n, stream ? "DRAM " : "cache", nt, bytes / best_g / 1e6,
                                bytes / best_e / 1e6, best_g / best_e, bytes / best_gg / 1e6, bytes / best_ge / 1e6, best_gg / best_ge);
                }
            }
        }
    }
    std::printf("iq_exact_avx2_test: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
