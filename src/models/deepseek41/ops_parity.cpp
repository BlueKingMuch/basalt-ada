// src/models/deepseek41/ops_parity.cpp - the layer loop's copy kernels across the bus: copy_rows (the routed experts'
// rows to mapped host memory and back) and copy_words (their ids), against the source bytes, with nothing written past
// the end, at the decode geometry (5120-wide rows, windows of 1 to 8 rows, 6 ids per row) and short counts. Prints
// microbench lines.
#include "models/deepseek41/kernels/test_util.hpp"
#include "models/deepseek41/ops.hpp"
#include "basalt/core/kv_tier_pool.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::deepseek41;
using dstest::check;
using dstest::Dev;

namespace {

constexpr int kN = 5120, kMaxT = 8, kMaxWords = 64;

template <class T>
T* mapped(size_t n, T** dev) {
    T* h = nullptr;
    check(cudaHostAlloc((void**) &h, n * sizeof(T), cudaHostAllocPortable | cudaHostAllocMapped), "cudaHostAlloc");
    check(cudaHostGetDevicePointer((void**) dev, h, 0), "cudaHostGetDevicePointer");
    return h;
}

void plans(dstest::Verdict& v, cudaStream_t st) {
    constexpr int experts = 384;
    std::mt19937 rng(31);
    std::vector<uint64_t> resident(experts);
    for (int e = 0; e < experts; ++e) if (e % 3) resident[e] = (uint64_t) e << 32;
    Dev<uint64_t> table(resident);
    int cases = 0;
    for (int k : {6, 8}) for (int t : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 32, 48, 64}) {
        const int n = t * k;
        for (int mode = 0; mode < 4; ++mode) {
            std::vector<int32_t> ids(n), order, starts, dst, tok;
            std::vector<unsigned long long> ptr;
            for (auto& id : ids) {
                id = mode == 0 ? -1 : mode == 1 ? 1 : mode == 2 ? (int) (rng() % (experts + 2)) - 1 : (int) (rng() % 9) - 1;
                if (id < 0 || id >= experts || !resident[id]) continue;
                if (std::find(order.begin(), order.end(), id) == order.end()) order.push_back(id);
            }
            for (int id : order) {
                ptr.push_back(resident[id]);
                starts.push_back((int) dst.size());
                for (int j = 0; j < n; ++j) if (ids[j] == id) { dst.push_back(j); tok.push_back(j / k); }
            }
            starts.push_back((int) dst.size());
            Dev<int32_t> di(ids), ds(n + 1), ng(1), dd(n), dt(n);
            Dev<unsigned long long> dp(n);
            vram_window_plan(di.p, table.p, n, k, experts, dp.p, ds.p, ng.p, dd.p, dt.p, st);
            check(cudaStreamSynchronize(st), "window plan");
            v.expect(ng.down()[0] == (int) order.size() && std::equal(ptr.begin(), ptr.end(), dp.down().begin()) &&
                     std::equal(starts.begin(), starts.end(), ds.down().begin()) && std::equal(dst.begin(), dst.end(), dd.down().begin()) &&
                     std::equal(tok.begin(), tok.end(), dt.down().begin()), "stable resident plan over all window rows");
            ++cases;
        }
    }
    std::printf("resident window plans: %d cases through 512 routes\n", cases);
}

// A real device round trip across more extents than the store stages at once.
bool arena_roundtrip(const std::string& base) {
    using namespace basalt::core;
    constexpr int extent = 256, n = 9 * extent + 3;
    ConversationStore::ArenaConfig cfg;
    cfg.path = base + "/basalt-plan-" + std::to_string(basalt::platform::process_id());
    cfg.arena_bytes = 512ull << 20;
    cfg.unit_bytes = 1u << 20;
    cfg.extent_cells = extent;
    cfg.strict = true;
    std::string err;
    const auto test = [&]() {
        ConversationStore store;
        if (!store.open_arena(cfg, 314, err)) return false;
        ConversationCheckpoint src, dst;
        src.ids.assign(n, 19);
        src.state_a = {8, 21};
        std::vector<uint8_t> bytes((n + 1) * 64);
        std::mt19937 rng(73);
        for (auto& x : bytes) x = (uint8_t) rng();
        Dev<uint8_t> d(bytes);
        KvTierView view;
        auto& l = view.layers.emplace_back();
        check(cudaGetDevice(&l.device), "device");
        l.page_size = 4;
        l.cells = n + 1;
        l.rate_cell[0] = 64;
        l.plane[0] = d.p;
        NvmeCleanTracker clean;
        if (!view.park(store, clean, src, {}, false, err)) return false;
        check(cudaMemset(d.p, 0, bytes.size()), "clear mapped cells");
        auto ids = src.ids;
        ids.push_back(4);
        const auto match = store.best(ids.data(), ids.size(), {}, false);
        std::vector<ConversationCheckpoint> checkpoints;
        bool cvec = false;
        if (!view.resume(store, clean, match, src.state_a.size(), dst, checkpoints, cvec, err) ||
            dst.ids != src.ids || dst.state_a != src.state_a || d.down() != bytes) return false;
        return clean.keys(extent) && clean.keys(extent)->size() == 9;
    };
    const bool ok = test();
    std::vector<basalt::platform::DirFile> files;
    if (basalt::platform::list_files(cfg.path, files))
        for (const auto& f : files) basalt::platform::remove_file(cfg.path + "/" + f.name);
    basalt::platform::remove_file(cfg.path);
    std::printf("device arena round trip: %s %s\n", ok ? "same" : "FAILED", err.c_str());
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    dstest::Verdict v;
    cudaStream_t st;
    check(cudaStreamCreate(&st), "stream");
    plans(v, st);
    v.expect(arena_roundtrip(argc > 1 ? argv[1] : basalt::platform::temp_dir()), "mapped cells and state survive arena resume");
    float* dxh = nullptr;
    float* xh = mapped<float>((size_t) kMaxT * kN, &dxh);
    int32_t* dwh = nullptr;
    int32_t* wh = mapped<int32_t>(kMaxWords, &dwh);

    for (int T : {1, 2, 3, 5, 8}) {
        const std::vector<float> x = dstest::randn((size_t) T * kN, 7 + T);
        Dev<float> dx(x), back((size_t) kMaxT * kN);
        std::fill(xh, xh + (size_t) kMaxT * kN, -1.f);
        copy_rows(dx.p, dxh, T * kN, st);
        check(cudaStreamSynchronize(st), "sync");
        const bool same = std::memcmp(xh, x.data(), x.size() * sizeof(float)) == 0;
        const bool tail = std::all_of(xh + (size_t) T * kN, xh + (size_t) kMaxT * kN, [](float f) { return f == -1.f; });
        check(cudaMemsetAsync(back.p, 0, back.n * sizeof(float), st), "memset");
        copy_rows(dxh, back.p, T * kN, st);
        const std::vector<float> b = back.down();
        const bool same_back = std::memcmp(b.data(), x.data(), x.size() * sizeof(float)) == 0;
        std::printf("copy_rows T=%d: to host %s, past the end %s, back %s\n", T, same ? "same" : "DIFFER",
                    tail ? "untouched" : "WRITTEN", same_back ? "same" : "DIFFER");
        v.expect(same && tail && same_back, "copy_rows moves the rows' bytes and nothing else");
    }

    std::mt19937 g(11);
    for (int n : {1, 3, 5, 6, 18, 30, 48}) {
        std::vector<int32_t> w((size_t) n);
        for (int32_t& e : w) e = (int32_t) (g() & 0x7fffffff);
        Dev<int32_t> dw(w), back(kMaxWords);
        std::fill(wh, wh + kMaxWords, -1);
        copy_words(dw.p, dwh, n, st);
        check(cudaStreamSynchronize(st), "sync");
        const bool same = std::memcmp(wh, w.data(), w.size() * sizeof(int32_t)) == 0;
        const bool tail = std::all_of(wh + n, wh + kMaxWords, [](int32_t e) { return e == -1; });
        check(cudaMemsetAsync(back.p, 0, back.n * sizeof(int32_t), st), "memset");
        copy_words(dwh, back.p, n, st);
        const std::vector<int32_t> b = back.down();
        const bool same_back = std::memcmp(b.data(), w.data(), w.size() * sizeof(int32_t)) == 0 &&
                               std::all_of(b.begin() + n, b.end(), [](int32_t e) { return e == 0; });
        std::printf("copy_words %3d: to host %s, past the end %s, back %s\n", n, same ? "same" : "DIFFER",
                    tail ? "untouched" : "WRITTEN", same_back ? "same" : "DIFFER");
        v.expect(same && tail && same_back, "copy_words moves the words and nothing else");
    }

    Dev<float> dx((size_t) kMaxT * kN);
    for (int T : {1, 3}) {
        char name[64];
        std::snprintf(name, sizeof name, "copy_rows T=%d to host", T);
        dstest::bench_line(name, dstest::bench_stream_us([&](void* s) { copy_rows(dx.p, dxh, T * kN, s); }),
                           (double) T * kN * 4);
    }
    Dev<int32_t> dw(kMaxWords);
    dstest::bench_line("copy_words 18 to host", dstest::bench_stream_us([&](void* s) { copy_words(dw.p, dwh, 18, s); }),
                       18.0 * 4);
    cudaFreeHost(xh);
    cudaFreeHost(wh);
    cudaStreamDestroy(st);
    std::printf(v.failures ? "FAILED\n" : "PASS\n");
    return v.failures ? 1 : 0;
}
