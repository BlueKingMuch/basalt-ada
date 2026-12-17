// tests/kernels/cpu/pool_append_test.cpp - experts that join a native batch while it runs.
//
// A decode layer's experts that are still being read from the file join the batch the pool is already running for the
// others, each as its blob lands (ExpertPool::append_split_multi_native, and finish with a source of further experts).
// This drives one pool through thousands of such batches: random first waves, random later waves appended by the driver
// before its finish and by the finish's own source while a second thread "lands" blobs at random times, including ones
// that land after every published part is done. Every output must be, bit for bit, what a lone run of the same experts
// writes; a refused append (no open batch, a wrong first expert, full buffers) must leave the batch as it was. A
// watchdog turns a hang into a failure.
//
//   pool_append_test [iterations]   (default 300)
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

constexpr int kWidth = 2560, kFF = 640;
constexpr int kBlobs = 12;    // distinct expert blobs the jobs draw from
constexpr int kTokens = 6;    // activation rows

struct Source {   // the driver's view of experts that land while the batch runs
    cpu::ExpertPool* pool = nullptr;
    std::atomic<int>* landed = nullptr;   // experts [0, landed) are readable
    int total = 0, fed = 0;
    bool refused = false;
    long long asked = 0;
    static bool more(void* ctx) {
        Source& s = *(Source*) ctx;
        ++s.asked;
        const int have = s.landed->load(std::memory_order_acquire);
        if (have > s.fed) {
            if (!s.pool->append_split_multi_native(s.fed, have - s.fed)) {
                s.refused = true;
                return false;
            }
            s.fed = have;
        }
        return s.fed < s.total;
    }
};

}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 300;
    if (!cpu::cpu_avx2_ok()) {
        std::printf("CPU lacks AVX2: pool_append_test SKIPPED\n");
        return 0;
    }
    cpu::NativeFmt fmt;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_NL, kWidth, kFF, fmt, err)) {
        std::printf("pool_append_test: native_fmt: %s\n", err.c_str());
        return 1;
    }
    std::vector<std::vector<uint8_t>> blobs(kBlobs);
    std::mt19937_64 brng(11);
    for (auto& b : blobs) {
        b.resize(fmt.bytes);
        for (auto& v : b) v = (uint8_t) brng();
        auto scales = [&](size_t off, size_t len, int type) {   // a small valid fp16 scale at each block start
            const size_t bs = ggml_type_size((ggml_type) type);
            for (size_t o = 0; o + bs <= len; o += bs) {
                const uint16_t d = (uint16_t) (0x2800 + (b[off + o] & 0xff));
                std::memcpy(b.data() + off + o, &d, 2);
            }
        };
        scales(0, 2 * fmt.up_off, fmt.gu_type);
        scales(fmt.down_off, fmt.bytes - fmt.down_off, fmt.d_type);
    }
    std::vector<float> x((size_t) kTokens * kWidth);
    for (int t = 0; t < kTokens; ++t)
        for (int i = 0; i < kWidth; ++i) x[(size_t) t * kWidth + i] = 0.125f * (float) ((i * (t + 3) + 5 * t) % 23 - 11);
    // the activations are quantized per batch, row by row, as the experts that need them arrive
    std::vector<uint8_t> nact((size_t) kTokens * cpu::kNativeActBytes);

    const int kMost = cpu::ExpertPool::kMaxSplitMulti;
    std::vector<cpu::ExpertJobMulti> jobs((size_t) kMost + 8), ref_jobs((size_t) kMost + 8);
    std::vector<float> out((size_t) (kMost + 8) * cpu::MAXT * kWidth), want(out.size());
    std::vector<int> job_tok((size_t) (kMost + 8) * cpu::MAXT);
    const auto job = [&](std::vector<cpu::ExpertJobMulti>& js, std::vector<float>& dst, int e, int blob, int nt) {
        cpu::ExpertJobMulti& j = js[(size_t) e];
        j = cpu::ExpertJobMulti{};
        j.blob = blobs[(size_t) blob].data();
        j.nt = nt;
        for (int t = 0; t < nt; ++t) {
            j.nact[t] = nact.data() + (size_t) job_tok[(size_t) e * cpu::MAXT + t] * cpu::kNativeActBytes;
            j.out[t] = dst.data() + ((size_t) e * cpu::MAXT + t) * kWidth;
        }
    };

    std::atomic<long long> beat{0};
    std::atomic<bool> finished{false};
    std::thread dog([&] {
        long long last = -1;
        auto since = std::chrono::steady_clock::now();
        while (!finished.load()) {
            const long long b = beat.load();
            if (b != last) { last = b; since = std::chrono::steady_clock::now(); }
            if (std::chrono::steady_clock::now() - since > std::chrono::seconds(30)) {
                std::printf("pool_append_test: HANG (watchdog)\n");
                std::exit(2);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    });

    int bad = 0;
    long long appended = 0, by_source = 0, after_idle = 0, refused = 0;
    std::mt19937 rng(20261217);
    const auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    for (const int workers : {1, 3, 7, 12}) {
        cpu::ExpertPool pool(workers);
        for (int it = 0; it < iters; ++it) {
            // the batch: n experts, the first n0 published by start, the others in waves
            const bool wide = it % 17 == 16;
            const int n = wide ? pick(kMost - 6, kMost) : pick(2, 24);
            const int n0 = pick(1, n - 1);
            std::vector<int> blob_of((size_t) n), nt_of((size_t) n);
            for (int e = 0; e < n; ++e) {
                blob_of[(size_t) e] = pick(0, kBlobs - 1);
                nt_of[(size_t) e] = wide ? 1 : pick(1, std::min<int>(cpu::MAXT, kTokens));
                for (int t = 0; t < nt_of[(size_t) e]; ++t) job_tok[(size_t) e * cpu::MAXT + t] = (e + t) % kTokens;
            }
            // reference: every activation row, then a lone batch
            for (int t = 0; t < kTokens; ++t)
                cpu::native_quant_act(fmt, x.data() + (size_t) t * kWidth, nact.data() + (size_t) t * cpu::kNativeActBytes);
            for (int e = 0; e < n; ++e) job(ref_jobs, want, e, blob_of[(size_t) e], nt_of[(size_t) e]);
            std::fill(want.begin(), want.begin() + (size_t) n * cpu::MAXT * kWidth, 0.f);
            pool.run_split_multi_native(fmt, ref_jobs.data(), n);

            // the run under test: only the rows the published jobs read are quantized; a later wave's rows are written
            // right before its append, while the earlier jobs run
            std::fill(out.begin(), out.begin() + (size_t) n * cpu::MAXT * kWidth, 0.f);
            std::fill(nact.begin(), nact.end(), (uint8_t) 0xa5);
            bool have[kTokens] = {};
            const auto quantize_for = [&](int e0, int e1) {
                for (int e = e0; e < e1; ++e)
                    for (int t = 0; t < nt_of[(size_t) e]; ++t) {
                        const int tk = job_tok[(size_t) e * cpu::MAXT + t];
                        if (have[tk]) continue;
                        cpu::native_quant_act(fmt, x.data() + (size_t) tk * kWidth, nact.data() + (size_t) tk * cpu::kNativeActBytes);
                        have[tk] = true;
                    }
            };
            quantize_for(0, n0);
            for (int e = 0; e < n0; ++e) job(jobs, out, e, blob_of[(size_t) e], nt_of[(size_t) e]);
            if (!pool.start_split_multi_native(fmt, jobs.data(), n0)) {
                std::printf("pool_append_test: start did not leave a batch of %d running\n", n0);
                ++bad;
                continue;
            }
            // refusals leave the batch as it was
            if (pool.append_split_multi_native(n0 + 1, 1) || pool.append_split_multi_native(n0, 0) ||
                pool.append_split_multi_native(n0, kMost - n0 + 1))
                ++bad;
            // some waves from the driver before its finish
            int fed = n0;
            const int direct_to = pick(n0, n);
            while (fed < direct_to) {
                const int k = pick(1, direct_to - fed);
                if (pick(0, 3) == 0) std::this_thread::sleep_for(std::chrono::microseconds(pick(1, 300)));
                quantize_for(fed, fed + k);
                for (int e = fed; e < fed + k; ++e) job(jobs, out, e, blob_of[(size_t) e], nt_of[(size_t) e]);
                if (!pool.append_split_multi_native(fed, k)) {
                    std::printf("pool_append_test: an append of %d at %d of %d was refused\n", k, fed, n);
                    ++bad;
                    break;
                }
                fed += k;
                ++appended;
            }
            // the rest land from another thread while the driver finishes; the driver appends them as it sees them
            std::atomic<int> landed{fed};
            Source src;
            src.pool = &pool;
            src.landed = &landed;
            src.total = fed == direct_to ? n : fed;
            src.fed = fed;
            const bool late = pick(0, 2) == 0;   // land after the published parts are surely done
            std::thread reader;
            if (src.fed < src.total) {
                quantize_for(fed, n);   // (the test's reader only lands blobs: the rows are the driver's to write)
                for (int e = fed; e < n; ++e) job(jobs, out, e, blob_of[(size_t) e], nt_of[(size_t) e]);
                reader = std::thread([&, late] {
                    std::mt19937 r2((unsigned) (it * 131 + workers));
                    int at = landed.load();
                    if (late) std::this_thread::sleep_for(std::chrono::milliseconds(3));
                    while (at < n) {
                        std::this_thread::sleep_for(std::chrono::microseconds(std::uniform_int_distribution<int>(0, 400)(r2)));
                        at = std::min(n, at + std::uniform_int_distribution<int>(1, 4)(r2));
                        landed.store(at, std::memory_order_release);
                    }
                });
                pool.finish_split_multi_native(&Source::more, &src);
                reader.join();
                by_source += src.asked > 0;
                after_idle += late;
                if (src.refused) ++refused;
                if (src.fed != src.total) {
                    std::printf("pool_append_test: the source fed %d of %d experts\n", src.fed, src.total);
                    ++bad;
                }
            } else {
                pool.finish_split_multi_native();
            }
            if (pool.append_split_multi_native(n, 1)) ++bad;   // no batch is open any more
            const size_t words = (size_t) n * cpu::MAXT * kWidth;
            if (std::memcmp(out.data(), want.data(), words * sizeof(float)) != 0) {
                std::printf("pool_append_test: workers %d iteration %d: outputs differ from a lone batch (n %d, first %d)\n",
                            workers, it, n, n0);
                ++bad;
            }
            beat.fetch_add(1);
        }
    }
    finished.store(true);
    dog.join();
    std::printf("pool_append_test: %lld driver appends, %lld batches fed by their source (%lld of them after an idle wait), "
                "%lld refused; %d failures\n", appended, by_source, after_idle, refused, bad);
    if (refused) {
        std::printf("pool_append_test: FAILED (a source's append was refused within the batch's buffers)\n");
        return 1;
    }
    std::printf(bad ? "pool_append_test: FAILED\n" : "pool_append_test: PASS\n");
    return bad ? 1 : 0;
}
