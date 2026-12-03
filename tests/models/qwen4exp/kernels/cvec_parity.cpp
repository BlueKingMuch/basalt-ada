// tests/models/qwen4exp/kernels/cvec_parity.cpp - the control vector kernel (basalt/kernels/cvec.hpp) against a host reference.
//   1. project: h - s (h.v) v per stream and token, against double precision; the steered component is gone.
//   2. add: h + d.
//   3. switched off: R unchanged without a pending write; with one, R is BITWISE the write the fused read folds
//      (fused_gr_read with apply), which is what keeps a loaded-but-off vector identical to the stock engine.
//   4. a layer without a direction is untouched.

#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}

template <typename T>
void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}

void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    constexpr int64_t L = 48, N = 2560, HC = 4, LR = 320, T = 5, D = HC * N;
    constexpr int64_t kLayer = 7, kOff = 3;   // steered / not steered
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // a unit direction at kLayer with a norm-2 scaled one's s = 2; nothing at kOff
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    {
        double nrm = 0.0;
        std::vector<float> v((size_t) N);
        for (auto& x : v) { x = nd(rng); nrm += (double) x * x; }
        nrm = std::sqrt(nrm);
        for (int64_t j = 0; j < N; ++j) dir[(size_t) (kLayer * N + j)] = (float) (v[(size_t) j] / nrm);
        s[(size_t) kLayer] = 2.0f;
    }
    std::string err;
    if (!k::cvec_upload(dir, s, /*project*/ 0, 4, 44, N, HC, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    check(k::cvec().covers(kLayer) && !k::cvec().covers(kOff) && !k::cvec().covers(45), "covers(): steered layers only");

    std::vector<float> R((size_t) (T * D)), bo((size_t) (T * N)), inj((size_t) (T * HC));
    for (auto& x : R) x = nd(rng) * 3.0f;
    for (auto& x : bo) x = nd(rng);
    for (auto& x : inj) x = nd(rng);
    float* dR = dalloc<float>(R.size());
    float* dbo = dalloc<float>(bo.size());
    float* dinj = dalloc<float>(inj.size());
    up(dbo, bo);
    up(dinj, inj);

    // ---- 1. project, no pending write
    std::printf("project\n");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "project");
    {
        const auto got = down(dR, R.size());
        double worst = 0.0, worst_dot = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                const float* h = R.data() + t * D + c * N;
                const float* v = dir.data() + kLayer * N;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j) {
                    const double want = h[j] - 2.0 * dot * v[j];
                    const double g = got[(size_t) (t * D + c * N + j)];
                    worst = std::fmax(worst, std::fabs(g - want));
                    after += g * v[j];
                }
                // s = 2 reflects the component: h.v -> -h.v
                worst_dot = std::fmax(worst_dot, std::fabs(after + dot));
            }
        std::printf("    max |err| %.3g, max |h'.v + h.v| %.3g\n", worst, worst_dot);
        check(worst < 1e-4, "project matches h - s (h.v) v (s = 2)");
        check(worst_dot < 1e-3, "the component along v is reflected (s = 2)");
    }
    // s = 1 removes it
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, err)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "project s=1");
    {
        const auto got = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j) after += (double) got[(size_t) (t * D + c * N + j)] * dir[(size_t) (kLayer * N + j)];
                worst = std::fmax(worst, std::fabs(after));
            }
        std::printf("    max |h'.v| %.3g\n", worst);
        check(worst < 1e-3, "s = 1 projects the direction out");
    }

    // ---- 4. a layer without a direction
    up(dR, R);
    k::cvec_apply(dR, kOff, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "off layer");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "a layer without a direction is untouched");

    // ---- 3. switched off
    std::printf("switched off\n");
    k::cvec_set_enabled(false);
    check(!k::cvec_enabled(), "cvec_enabled() follows the switch");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "off");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "off, no pending write: R unchanged");
    {
        // the fused read's folded write, one token at a time, against the kernel's write-only pass
        std::vector<uint16_t> wd((size_t) (LR * D)), wu((size_t) (D * LR)), wi((size_t) (HC * D));
        std::vector<float> wn((size_t) D);
        auto bf = [&](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) (u >> 16); };
        for (auto& x : wd) x = bf(nd(rng) * 0.02f);
        for (auto& x : wu) x = bf(nd(rng) * 0.02f);
        for (auto& x : wi) x = bf(nd(rng) * 0.02f);
        for (auto& x : wn) x = 1.0f + 0.1f * nd(rng);
        uint16_t* dwd = dalloc<uint16_t>(wd.size());
        uint16_t* dwu = dalloc<uint16_t>(wu.size());
        uint16_t* dwi = dalloc<uint16_t>(wi.size());
        float* dwn = dalloc<float>(wn.size());
        up(dwd, wd); up(dwu, wu); up(dwi, wi); up(dwn, wn);
        float* lo = dalloc<float>(LR);
        float* rs = dalloc<float>(HC);
        float* inj_out = dalloc<float>(HC);
        float* mixed = dalloc<float>(N);
        float* dF = dalloc<float>(R.size());
        up(dF, R);
        for (int64_t t = 0; t < T; ++t) {
            k::FusedGrArgs a;
            a.R = dF + t * D; a.R_out = dF + t * D; a.apply = true;
            a.bo_prev = dbo + t * N; a.inj_prev = dinj + t * HC;
            a.w_norm = dwn; a.w_down = dwd; a.w_up = dwu; a.w_inject = dwi;
            a.lo = lo; a.rs = rs; a.inject_out = inj_out; a.mixed = mixed;
            k::fused_gr_read(a, nullptr);
        }
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        ck(cudaDeviceSynchronize(), "write only");
        const auto fused = down(dF, R.size()), mine = down(dR, R.size());
        check(std::memcmp(fused.data(), mine.data(), R.size() * 4) == 0,
              "off, pending write: bitwise the fused read's folded write");
        k::cvec_set_enabled(true);
        // on, with the write: the write, then the projection (reference from the fused result)
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        ck(cudaDeviceSynchronize(), "write+project");
        const auto both = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                const float* h = fused.data() + t * D + c * N;
                const float* v = dir.data() + kLayer * N;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                for (int64_t j = 0; j < N; ++j)
                    worst = std::fmax(worst, std::fabs(both[(size_t) (t * D + c * N + j)] - (h[j] - dot * v[j])));
            }
        std::printf("    write + project: max |err| %.3g\n", worst);
        check(worst < 1e-4, "on, pending write: the write, then the projection");
    }

    // ---- 2. add
    std::printf("add\n");
    for (int64_t j = 0; j < N; ++j) dir[(size_t) (kLayer * N + j)] *= 0.1f;   // d = 0.1 v, s = 1
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, /*add*/ 1, 4, 44, N, HC, err)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "add");
    {
        const auto got = down(dR, R.size());
        bool same = true;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c)
                for (int64_t j = 0; j < N; ++j) {
                    const size_t i = (size_t) (t * D + c * N + j);
                    same = same && got[i] == R[i] + dir[(size_t) (kLayer * N + j)];
                }
        check(same, "add is h + d in every stream (bitwise)");
    }

    // ---- 5. a prompt split's stage on another card: cvec_replicate puts the tables there, and the per-request switch
    // reaches that card too
    int devices = 0;
    ck(cudaGetDeviceCount(&devices), "device count");
    std::printf("replicate\n");
    if (devices < 2) {
        std::printf("  one device, skipped\n");
    } else {
        for (int d = 1; d < devices; ++d) {
            ck(cudaSetDevice(d), "set the stage's device");
            if (!k::cvec_replicate(err)) {
                std::fprintf(stderr, "cvec_replicate: %s\n", err.c_str());
                check(false, "cvec_replicate puts the tables on the stage's device");
                break;
            }
            check(true, "cvec_replicate puts the tables on the stage's device");
            float* dr = dalloc<float>(R.size());
            up(dr, R);
            k::cvec_apply(dr, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
            ck(cudaDeviceSynchronize(), "apply on the stage's device");
            {
                const auto got = down(dr, R.size());
                bool same = true;
                for (size_t i = 0; i < R.size(); ++i)
                    same = same && got[i] == R[i] + dir[(size_t) (kLayer * N + i % (size_t) N)];
                check(same, "the stage's device applies the same add");
            }
            k::cvec_set_enabled(false);
            up(dr, R);
            k::cvec_apply(dr, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
            ck(cudaDeviceSynchronize(), "apply off on the stage's device");
            check(std::memcmp(down(dr, R.size()).data(), R.data(), R.size() * 4) == 0,
                  "the switch reaches the stage's device (off: unchanged)");
            k::cvec_set_enabled(true);
            ck(cudaFree(dr), "free the stage device's buffer");
        }
        ck(cudaSetDevice(0), "back to the first device");
    }

    // ---- 6. 65536-token chunk launches (exceeds CUDA's 65535 gridDim.y ceiling): cvec_apply + verify_kernels gather/broadcast
    std::printf("65536-token gridDim.x\n");
    {
        constexpr int64_t T64 = 65536, N64 = 256, HC64 = 4, D64 = N64 * HC64;
        std::vector<float> dir64((size_t) (L * N64), 0.0f), s64((size_t) L, 0.0f);
        for (int64_t j = 0; j < N64; ++j) dir64[(size_t) (kLayer * N64 + j)] = 0.25f + 0.001f * (float) j;
        s64[(size_t) kLayer] = 1.0f;
        if (!k::cvec_upload(dir64, s64, /*add*/ 1, 4, 44, N64, HC64, err)) return 2;
        float* dR64 = dalloc<float>((size_t) (T64 * D64));
        float* dx64 = dalloc<float>((size_t) (T64 * N64));
        ck(cudaMemset(dR64, 0, (size_t) (T64 * D64) * sizeof(float)), "zero dR64");
        std::vector<float> x64((size_t) (T64 * N64), 0.0f);
        for (int64_t r : {int64_t(0), int64_t(65534), int64_t(65535)})
            for (int64_t j = 0; j < N64; ++j) x64[(size_t) (r * N64 + j)] = (float) (r % 13) + 0.5f * (float) j;
        up(dx64, x64);
        k::broadcast_streams(dx64, dR64, N64, (int) HC64, (int) T64, nullptr);
        k::add_streams_broadcast(dR64, dx64, dR64, N64, (int) HC64, (int) T64, nullptr);
        k::cvec_apply(dR64, kLayer, T64, D64, nullptr, 0, nullptr, 0, false, nullptr);
        ck(cudaDeviceSynchronize(), "65536-token broadcast/add/cvec");
        bool ok64 = true;
        for (int64_t r : {int64_t(0), int64_t(65534), int64_t(65535)}) {
            const auto row = down(dR64 + (size_t) r * D64, (size_t) D64);
            for (int64_t c = 0; c < HC64; ++c)
                for (int64_t j = 0; j < N64; ++j) {
                    const float want = 2.0f * x64[(size_t) (r * N64 + j)] + dir64[(size_t) (kLayer * N64 + j)];
                    if (row[(size_t) (c * N64 + j)] != want) ok64 = false;
                }
        }
        check(ok64, "broadcast_streams + add_streams_broadcast + cvec_apply at T=65536");

        // embedding_gather_dev at T=65536 (4-bit, group_elems=32, no offset)
        constexpr int64_t V64 = 16;
        constexpr int kBits = 4, kBias = -8, kGrp = 32;
        const uint64_t row_codes = (uint64_t) (N64 / (8 / kBits));
        const uint64_t row_groups = (uint64_t) (N64 / kGrp);
        std::vector<uint8_t> codes((size_t) (V64 * row_codes));
        std::vector<float> scales((size_t) (V64 * row_groups), 0.5f);
        for (size_t i = 0; i < codes.size(); ++i) codes[i] = (uint8_t) ((i * 37 + 11) & 0xff);
        std::vector<int32_t> tok64((size_t) T64);
        for (int64_t r = 0; r < T64; ++r) tok64[(size_t) r] = (int32_t) (r % V64);
        uint8_t* dcodes = dalloc<uint8_t>(codes.size());
        float* dscales = dalloc<float>(scales.size());
        int32_t* dtok64 = dalloc<int32_t>(tok64.size());
        up(dcodes, codes); up(dscales, scales); up(dtok64, tok64);
        k::embedding_gather_dev(dcodes, dscales, nullptr, dtok64, (int) T64, N64, kBits, kBias, kGrp, row_codes, row_groups,
                                dx64, nullptr);
        ck(cudaDeviceSynchronize(), "65536-token embedding_gather_dev");
        bool ok_emb = true;
        for (int64_t r : {int64_t(0), int64_t(65534), int64_t(65535)}) {
            const auto row = down(dx64 + (size_t) r * N64, (size_t) N64);
            const int32_t tok = tok64[(size_t) r];
            for (int64_t j = 0; j < N64; ++j) {
                const uint8_t b = codes[(size_t) tok * row_codes + (size_t) (j / 2)];
                const int code = (b >> ((j % 2) * 4)) & 0xf;
                const float want = (float) (code + kBias) * 0.5f;
                if (row[(size_t) j] != want) ok_emb = false;
            }
        }
        check(ok_emb, "embedding_gather_dev at T=65536");
        ck(cudaFree(dcodes), "free dcodes");
        ck(cudaFree(dscales), "free dscales");
        ck(cudaFree(dtok64), "free dtok64");
        ck(cudaFree(dx64), "free dx64");
        ck(cudaFree(dR64), "free dR64");
    }

    std::printf(g_fail ? "cvec_parity: %d FAILED\n" : "cvec_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
