// tests/core/cpu_warm_test.cpp - the CPU tier's cache warm-up (no GPU): the router scoring's vector loop against its
// portable reference, bit for bit, at every model width (2048, 2560, 5120 with 160 blocks, 8192) and expert count (256,
// 384, 512) and for rows beyond one group of eight; the ranking against a plain reference for both gates, never a
// card's expert and never more than asked; the codes' layouts; and a real pool that is stopped mid-job hundreds of
// times and still gives the complete job's picks afterwards.
#include "basalt/core/cpu_warm.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using basalt::core::CpuWarm;

static int g_fail = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                  \
        }                                                              \
    } while (0)

namespace {

// Experts 0 mod 3 on a card, 1 mod 7 nowhere in host memory, the rest in `blob`.
struct Places final : CpuWarm::Source {
    std::vector<uint8_t> blob;
    size_t stride = 0;
    mutable std::atomic<int> asked{0};
    bool on_gpu(int, int e) const override {
        asked.fetch_add(1, std::memory_order_relaxed);
        return e % 3 == 0;
    }
    const uint8_t* host_blob(int, int e) const override { return e % 7 == 1 ? nullptr : blob.data() + (size_t) e * stride; }
};

struct Case {
    int n_embd, n_expert, k, rows;
    bool f32;
    CpuWarm::Gate gate;
};

float bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float sqrt_softplus(float x) { return std::sqrt(x > 20.0f ? x : std::log1p(std::exp(x))); }

}  // namespace

int main() {
    if (!basalt::kernels::cpu::cpu_avx2_ok()) {
        std::printf("CPU lacks AVX2: cpu_warm_test SKIPPED\n");
        return 0;
    }
    std::mt19937 rng(20261217);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int kLayers = 2, kBlobs = 4, kWorkers = 5;
    constexpr size_t kBlobBytes = 96 * 1024, kDown = 64 * 1024;
    long long compared = 0;
    const Case cases[] = {
        {2048, 256, 8, 1, false, CpuWarm::Gate::Softmax},  {2560, 256, 10, 4, false, CpuWarm::Gate::Softmax},
        {5120, 384, 6, 1, true, CpuWarm::Gate::SqrtSoftplus}, {5120, 384, 6, 6, true, CpuWarm::Gate::SqrtSoftplus},
        {5120, 384, 6, 8, true, CpuWarm::Gate::SqrtSoftplus}, {5120, 384, 6, 9, true, CpuWarm::Gate::SqrtSoftplus},
        {5120, 384, 6, 16, false, CpuWarm::Gate::Softmax},  {8192, 512, 16, 3, true, CpuWarm::Gate::Softmax},
        {5120, 384, 6, 23, true, CpuWarm::Gate::SqrtSoftplus},
    };
    for (const Case& cs : cases) {
        const int NB = cs.n_embd / 32;
        CpuWarm w;
        CHECK(w.open(kLayers, cs.n_expert, cs.n_embd, cs.k, cs.rows, kBlobs, kWorkers));
        Places places;
        places.stride = kBlobBytes;
        places.blob.assign((size_t) cs.n_expert * kBlobBytes, 1);
        w.src = &places;
        w.gate = cs.gate;
        std::vector<float> router((size_t) cs.n_expert * cs.n_embd);
        std::vector<uint16_t> router_bf((size_t) cs.n_expert * cs.n_embd);
        for (int l = 0; l < kLayers; ++l) {
            for (size_t i = 0; i < router.size(); ++i) {
                router[i] = 0.05f * nd(rng);
                uint32_t u;
                std::memcpy(&u, &router[i], 4);
                router_bf[i] = (uint16_t) (u >> 16);
            }
            w.set_router(l, cs.f32 ? (const void*) router.data() : (const void*) router_bf.data(), cs.f32);
            w.set_layer(l, kBlobBytes, kDown);
            // the codes: value i in the low nibble of byte i, value i + 16 in its high nibble, within half a step
            const uint8_t* q = w.rq.data() + (size_t) l * cs.n_expert * (cs.n_embd / 2);
            const float* sc = w.rs.data() + (size_t) l * cs.n_expert * NB;
            for (int probe = 0; probe < 200; ++probe) {
                const int e = (int) (rng() % (uint32_t) cs.n_expert), b = (int) (rng() % (uint32_t) NB), i = (int) (rng() % 32u);
                const size_t at = (size_t) e * cs.n_embd + (size_t) b * 32 + i;
                const float v = cs.f32 ? router[at] : bf16(router_bf[at]);
                const uint8_t byte = q[((size_t) e * NB + b) * 16 + (size_t) (i % 16)];
                const int code = (i < 16 ? byte & 0x0f : byte >> 4) - 8;
                const float d = sc[(size_t) e * NB + b];
                CHECK(code >= -7 && code <= 7 && std::fabs((float) code * d - v) <= 0.5001f * d + 1e-12f);
            }
        }
        if (cs.gate == CpuWarm::Gate::SqrtSoftplus) {
            w.bias.resize((size_t) kLayers * cs.n_expert);
            for (float& b : w.bias) b = 0.02f * nd(rng);
        }
        // the rows: q8_1 blocks, scale then sum then codes, within half a step of the floats
        std::vector<float> x((size_t) cs.rows * cs.n_embd);
        for (float& v : x) v = nd(rng);
        std::vector<uint8_t> xq((size_t) cs.rows * CpuWarm::row_bytes(cs.n_embd));
        CpuWarm::quantize_rows(x.data(), cs.rows, cs.n_embd, xq.data());
        {   // the vector quantizer against the portable loop, bit for bit (a zero block and tiny values among them)
            std::vector<float> edge = x;
            std::fill_n(edge.begin(), 32, 0.0f);
            for (int i = 32; i < 64; ++i) edge[(size_t) i] *= 1e-30f;
            std::vector<uint8_t> a((size_t) cs.rows * CpuWarm::row_bytes(cs.n_embd), 0xee), b = a;
            CpuWarm::quantize_rows(edge.data(), cs.rows, cs.n_embd, a.data());
            CpuWarm::quantize_rows_reference(edge.data(), cs.rows, cs.n_embd, b.data());
            CHECK(a == b);
        }

        for (int layer = 0; layer < kLayers; ++layer) {
            w.arm(layer, xq.data(), cs.rows);
            CHECK(w.n_tok == cs.rows && w.n_blobs == 0);
            // the vector loop, split over the workers' ranges, against the portable loop
            std::vector<float> want((size_t) cs.rows * cs.n_expert, -1.0f);
            w.score_rows_reference(0, cs.n_expert, want.data());
            const std::atomic<bool> go{false};
            for (int wk = 0; wk < kWorkers; ++wk)
                w.score_rows(cs.n_expert * wk / kWorkers, cs.n_expert * (wk + 1) / kWorkers,
                             w.dx.data() + (size_t) wk * w.max_rows * NB, go);
            CHECK(std::memcmp(w.logits.data(), want.data(), want.size() * sizeof(float)) == 0);
            compared += (long long) want.size();
            // (and the logits are the router's: against the floats, within the two quantizations' error)
            for (int probe = 0; probe < 8; ++probe) {
                const int e = (int) (rng() % (uint32_t) cs.n_expert), t = (int) (rng() % (uint32_t) cs.rows);
                double exact = 0, norm_w = 0, norm_x = 0;
                for (int i = 0; i < cs.n_embd; ++i) {
                    const size_t at = (size_t) e * cs.n_embd + i;
                    const double wv = cs.f32 ? router[at] : bf16(router_bf[at]), xv = x[(size_t) t * cs.n_embd + i];
                    exact += wv * xv;
                    norm_w += wv * wv;
                    norm_x += xv * xv;
                }
                // (router_bf / router of the last layer set: only then is the float comparison meaningful)
                if (layer == kLayers - 1)
                    CHECK(std::fabs(w.logits[(size_t) t * cs.n_expert + e] - exact) <= 0.12 * std::sqrt(norm_w * norm_x));
            }

            // the ranking against a plain reference
            w.select();
            std::vector<double> score((size_t) cs.n_expert, 0.0);
            const float* add = w.bias.empty() ? nullptr : w.bias.data() + (size_t) layer * cs.n_expert;
            for (int t = 0; t < cs.rows; ++t) {
                std::vector<std::pair<float, int>> ranked;
                for (int e = 0; e < cs.n_expert; ++e) {
                    const float lg = w.logits[(size_t) t * cs.n_expert + e];
                    ranked.push_back({cs.gate == CpuWarm::Gate::SqrtSoftplus ? sqrt_softplus(lg) + (add ? add[e] : 0.0f) : lg, e});
                }
                std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                float sum = 0.0f;
                std::vector<float> weight((size_t) cs.k);
                for (int j = 0; j < cs.k; ++j) {
                    weight[(size_t) j] = cs.gate == CpuWarm::Gate::Softmax ? std::exp(ranked[(size_t) j].first - ranked[0].first)
                                         : ranked[(size_t) j].first - (add ? add[ranked[(size_t) j].second] : 0.0f);
                    sum += weight[(size_t) j];
                }
                for (int j = 0; j < cs.k; ++j)
                    if (ranked[(size_t) j].second % 3 != 0) score[(size_t) ranked[(size_t) j].second] += weight[(size_t) j] / sum;
            }
            std::vector<int> order;
            for (int e = 0; e < cs.n_expert; ++e)
                if (score[(size_t) e] > 0) order.push_back(e);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[(size_t) a] > score[(size_t) b]; });
            CHECK(w.n_blobs <= kBlobs);
            int at = 0;
            for (int i = 0; i < w.n_blobs; ++i) {
                const int e = w.picked[(size_t) i];
                CHECK(e % 3 != 0 && e % 7 != 1);                                   // not a card's, and in host memory
                CHECK(w.blobs[(size_t) i] == places.blob.data() + (size_t) e * kBlobBytes);
                // in the reference's order, skipping the picks host memory does not hold; ties may swap neighbours
                while (at < (int) order.size() && at < kBlobs && order[(size_t) at] % 7 == 1) ++at;
                CHECK(at < (int) order.size() && std::fabs(score[(size_t) order[(size_t) at]] - score[(size_t) e]) <= 1e-5);
                ++at;
            }
            if (!order.empty() && order[0] % 7 != 1) CHECK(w.n_blobs >= 1);
        }
        // the rows' blocks
        for (int probe = 0; probe < 100; ++probe) {
            const int t = (int) (rng() % (uint32_t) cs.rows), b = (int) (rng() % (uint32_t) NB), i = (int) (rng() % 32u);
            const uint8_t* blk = xq.data() + ((size_t) t * NB + b) * 36;
            const float v = x[(size_t) t * cs.n_embd + (size_t) b * 32 + i];
            float amax = 0;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[(size_t) t * cs.n_embd + (size_t) b * 32 + j]));
            const float d = amax / 127.0f;
            CHECK(std::fabs((float) (int8_t) blk[4 + i] * d - v) <= 0.51f * d + amax * 1e-3f);
        }
    }

    // A real pool: jobs stopped at once, after microseconds and after completion. A stop returns promptly, a stopped
    // job leaves the pool usable, and a job left to finish gives the picks of the single-threaded ranking.
    {
        constexpr int kEmbd = 5120, kExperts = 384, kRows = 6;
        constexpr size_t kBig = 4u << 20;
        basalt::kernels::cpu::ExpertPool pool(7);
        CpuWarm w;
        CHECK(w.open(1, kExperts, kEmbd, 6, kRows, kBlobs, pool.workers()));
        Places places;
        places.stride = kBig;
        places.blob.assign((size_t) kExperts * kBig / 16, 3);   // (the picks' blobs overlap: only their reads matter)
        places.stride = kBig / 16;
        w.src = &places;
        w.gate = CpuWarm::Gate::SqrtSoftplus;
        std::vector<float> router((size_t) kExperts * kEmbd);
        for (float& v : router) v = 0.05f * nd(rng);
        w.set_router(0, router.data(), true);
        w.set_layer(0, kBig / 16, kBig / 32);
        std::vector<float> x((size_t) kRows * kEmbd);
        std::vector<uint8_t> xq((size_t) kRows * CpuWarm::row_bytes(kEmbd));
        std::vector<int32_t> want;
        double worst_ms = 0;
        int finished = 0, cut = 0;
        for (int it = 0; it < 400; ++it) {
            for (float& v : x) v = nd(rng);
            CpuWarm::quantize_rows(x.data(), kRows, kEmbd, xq.data());
            // the complete job's picks, on this thread
            w.arm(0, xq.data(), kRows);
            const std::atomic<bool> go{false};
            w.score_rows(0, kExperts, w.dx.data(), go);
            w.select();
            want.assign(w.picked.begin(), w.picked.begin() + w.n_blobs);
            // the same job on the pool, stopped at some point; every other one from the float rows, which its workers
            // quantize first
            if (it % 2) {
                w.arm_rows(0, x.data(), kRows);
                std::fill(x.begin(), x.end(), 0.0f);   // next layer published before any worker woke
            } else w.arm(0, xq.data(), kRows);
            pool.idle_start(&CpuWarm::job, &w);
            const int mode = it % 4;
            if (mode == 1) std::this_thread::sleep_for(std::chrono::microseconds(it % 97));
            if (mode >= 2)
                for (int spin = 0; spin < 2000000 && w.ready.load(std::memory_order_acquire) == 0; ++spin) std::this_thread::yield();
            const bool done = w.ready.load(std::memory_order_acquire) != 0;
            const auto t0 = std::chrono::steady_clock::now();
            pool.idle_stop();
            worst_ms = std::max(worst_ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            CHECK(w.n_blobs >= 0 && w.n_blobs <= kBlobs);
            if (done) {   // ranked before the stop: the complete job's picks, and the time its ranking took
                ++finished;
                CHECK(w.ranked_ns.load() >= w.armed_ns && w.armed_ns > 0);
                CHECK(w.n_blobs == (int) want.size());
                for (int i = 0; i < w.n_blobs && i < (int) want.size(); ++i) CHECK(w.picked[(size_t) i] == want[(size_t) i]);
            } else {
                ++cut;
            }
        }
        std::printf("cpu_warm_test: 400 jobs on a pool of %d workers: %d ranked before their stop, %d cut short; the longest stop "
                    "took %.3f ms\n", pool.workers(), finished, cut, worst_ms);
        CHECK(finished > 0 && cut > 0);
        CHECK(worst_ms < 50.0);
        // a wider pool than the predictor was opened for takes part with the workers it has buffers for
        basalt::kernels::cpu::ExpertPool wide(pool.workers() + 3);
        w.arm(0, xq.data(), kRows);
        wide.idle_start(&CpuWarm::job, &w);
        for (int spin = 0; spin < 2000000 && w.ready.load(std::memory_order_acquire) == 0; ++spin) std::this_thread::yield();
        wide.idle_stop();
        CHECK(w.ready.load() != 0 && w.n_blobs == (int) want.size());
    }
    // open refuses a width that is not whole blocks
    {
        CpuWarm w;
        CHECK(!w.open(1, 16, 100, 2, 1, 1, 1) && !w.open(1, 0, 64, 2, 1, 1, 1) && w.open(1, 16, 64, 2, 1, 1, 1));
    }
    if (g_fail) return 1;
    std::printf("cpu_warm_test: ok (%lld logits bit-equal to the reference)\n", compared);
    return 0;
}
