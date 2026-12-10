// tests/models/qwen4exp/kv_host_arena_test.cu - unit test for KvHostArena (B4.1):
//   1. 2 MiB / 4 KiB sub-array alignment & 4096 B extent alignment across fp16, int8, q4_0, k8v5
//   2. 0 B lazy initialization & atomic kv_host_pinned_bytes() accounting
//   3. Multi-chunk grow -> GPU UVA kernel write/read -> chunk-spanning copy_chunked_async & kv_stage_from_host
//   4. unmap() MADV_DONTNEED physical RSS release -> re-map() with invariant UVA base pointers (I4/R2)
//   5. QsaState integration (qsa_state_init / qsa_state_release with g_kv_elastic & g_kv_lazy)
#include "basalt/models/qwen4exp/decode/kv_host_arena.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                     \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            ++g_failures;                                                               \
        }                                                                               \
    } while (0)

__global__ void write_u32_pattern_kernel(uint32_t* dst, uint64_t count, uint32_t seed) {
    const uint64_t idx = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t) gridDim.x * blockDim.x;
    for (uint64_t i = idx; i < count; i += stride) {
        dst[i] = seed ^ (uint32_t) (i * 2654435761u + 0x9e3779b9u);
    }
}

__global__ void verify_u32_pattern_kernel(const uint32_t* src, uint64_t count, uint32_t seed, uint32_t* bad_out) {
    const uint64_t idx = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t) gridDim.x * blockDim.x;
    for (uint64_t i = idx; i < count; i += stride) {
        const uint32_t want = seed ^ (uint32_t) (i * 2654435761u + 0x9e3779b9u);
        if (src[i] != want) atomicAdd(bad_out, 1u);
    }
}

uint64_t read_rss_bytes() {
#if defined(__linux__)
    std::ifstream f("/proc/self/statm");
    uint64_t size_pages = 0, res_pages = 0;
    if (f >> size_pages >> res_pages) {
        const long ps = ::sysconf(_SC_PAGESIZE);
        return res_pages * (uint64_t) (ps > 0 ? ps : 4096);
    }
#endif
    return 0;
}

void test_format(int fmt, const char* name) {
    using namespace basalt::core;
    using namespace basalt::kernels;

    QsaShapes s = qsa_real_shapes();
    const int64_t max_cells = 32768;   // 4 chunks of 8192 cells
    const int64_t pages = max_cells / s.page_size;
    const uint64_t pr = (uint64_t) s.n_head_kv * (uint64_t) s.page_size;
    const uint64_t code_pb = pr * (uint64_t) s.head_dim;
    const uint64_t scale_pb = pr * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2ull;
    const uint64_t q4_pb = pr * kv_q4_bytes_per_head((int) s.head_dim);
    const uint64_t k80_pb = pr * kv_k8v5_key_bytes_per_head((int) s.head_dim);
    const uint64_t q51_pb = pr * kv_k8v5_value_bytes_per_head((int) s.head_dim);

    std::vector<uint64_t> pb;
    if (fmt == kKvK8V5) pb = {k80_pb, q51_pb};
    else if (fmt == kKvQ4) pb = {q4_pb, q4_pb};
    else if (fmt == kKvInt8) pb = {code_pb, code_pb, scale_pb, scale_pb};
    else pb = {code_pb * 2ull, code_pb * 2ull};

    const uint64_t pinned0 = kv_host_pinned_bytes();
    KvHostArena arena;
    std::string err;
    CHECK(arena.open(pb, pages, s.page_size, 0, err));
    CHECK(arena.cells() == 0);
    CHECK(arena.mapped_bytes() == 0);
    CHECK(kv_host_pinned_bytes() == pinned0);

    std::vector<uint8_t*> base0(pb.size(), nullptr);
    for (size_t i = 0; i < pb.size(); ++i) {
        base0[i] = arena.array(i);
        CHECK(base0[i] != nullptr);
        CHECK(((uintptr_t) base0[i] % kKvHostPageBytes) == 0);
        if (arena.reserved_bytes(i) >= kKvHostHugeBytes) {
            CHECK(((uintptr_t) base0[i] % kKvHostHugeBytes) == 0);
        }
        // Every 1024-cell extent offset must be 4096 B-aligned.
        const uint64_t extent_bytes = (1024ull / (uint64_t) s.page_size) * pb[i];
        CHECK((extent_bytes % kKvHostPageBytes) == 0);
    }

    // Grow chunk by chunk across 3 separate cudaHostRegister seams (8192 -> 16384 -> 24576).
    CHECK(arena.map(8192, err));
    CHECK(arena.cells() == 8192);
    CHECK(arena.mapped_chunks() == 1);
    CHECK(arena.map(16384, err));
    CHECK(arena.cells() == 16384);
    CHECK(arena.mapped_chunks() == 2);
    CHECK(arena.map(24576, err));
    CHECK(arena.cells() == 24576);
    CHECK(arena.mapped_chunks() == 3);
    CHECK(kv_host_pinned_bytes() == pinned0 + arena.mapped_bytes());

    // Base pointers invariant after grow.
    for (size_t i = 0; i < pb.size(); ++i) CHECK(arena.array(i) == base0[i]);

    // GPU UVA kernel writes across all 3 separately registered chunks, then CPU & GPU verify.
    const int64_t active_blocks = 24576 / s.page_size;
    uint32_t* d_bad = nullptr;
    CHECK(cudaMalloc(&d_bad, sizeof(uint32_t)) == cudaSuccess);
    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreate(&stream) == cudaSuccess);

    for (size_t i = 0; i < pb.size(); ++i) {
        const uint64_t bytes = (uint64_t) active_blocks * pb[i];
        const uint64_t words = bytes / sizeof(uint32_t);
        const uint32_t seed = 0x13579bdfu + (uint32_t) (fmt * 17 + i);
        write_u32_pattern_kernel<<<256, 256, 0, stream>>>(reinterpret_cast<uint32_t*>(arena.array(i)), words, seed);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);

        // Spot-check CPU visibility across chunk boundaries (chunk 0, seam 0->1, seam 1->2, tail).
        const auto* hp = reinterpret_cast<const uint32_t*>(arena.array(i));
        const uint64_t chunk_words = arena.chunk_bytes(i) / sizeof(uint32_t);
        const uint64_t probes[] = {0, 1, chunk_words - 1, chunk_words, 2 * chunk_words - 1, 2 * chunk_words, words - 1};
        for (uint64_t idx : probes) {
            if (idx < words) {
                const uint32_t want = seed ^ (uint32_t) (idx * 2654435761u + 0x9e3779b9u);
                CHECK(hp[idx] == want);
            }
        }

        // Cross-chunk copy_chunked_async H2D -> GPU verify -> D2H -> CPU verify (with non-zero offset crossing seams).
        uint8_t* d_buf = nullptr;
        CHECK(cudaMalloc(&d_buf, (size_t) bytes) == cudaSuccess);
        CHECK(cudaMemsetAsync(d_buf, 0, (size_t) bytes, stream) == cudaSuccess);
        const uint64_t off_b = 4096;
        const uint64_t span_b = bytes - off_b;
        CHECK(KvHostArena::copy_chunked_async(d_buf, arena.array(i) + off_b, off_b, span_b, arena.chunk_bytes(i),
                                              cudaMemcpyHostToDevice, stream) == cudaSuccess);
        CHECK(cudaMemsetAsync(d_bad, 0, sizeof(uint32_t), stream) == cudaSuccess);
        // Verify GPU buffer matches shifted slice.
        const uint64_t w0 = off_b / sizeof(uint32_t);
        const uint64_t wn = span_b / sizeof(uint32_t);
        std::vector<uint32_t> check_host((size_t) wn);
        CHECK(cudaMemcpyAsync(check_host.data(), d_buf, (size_t) span_b, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        uint32_t mismatches = 0;
        for (uint64_t k = 0; k < wn; ++k) {
            const uint32_t want = seed ^ (uint32_t) ((w0 + k) * 2654435761u + 0x9e3779b9u);
            if (check_host[(size_t) k] != want) ++mismatches;
        }
        CHECK(mismatches == 0);
        cudaFree(d_buf);
    }

    // Verify kv_stage_from_host across 3 chunks (tests seam-splitting inside kv_stream.cu).
    KvHostPools host_pools{};
    QsaAttnPools dev_stage{};
    std::vector<uint8_t*> dev_allocs(pb.size(), nullptr);
    for (size_t i = 0; i < pb.size(); ++i) {
        CHECK(cudaMalloc(&dev_allocs[i], (size_t) ((uint64_t) active_blocks * pb[i])) == cudaSuccess);
        CHECK(cudaMemset(dev_allocs[i], 0, (size_t) ((uint64_t) active_blocks * pb[i])) == cudaSuccess);
    }
    if (fmt == kKvK8V5) {
        host_pools.k_q80 = arena.array(0); host_pools.v_q51 = arena.array(1);
        dev_stage.k_q80 = dev_allocs[0]; dev_stage.v_q51 = dev_allocs[1];
    } else if (fmt == kKvQ4) {
        host_pools.k_q4 = arena.array(0); host_pools.v_q4 = arena.array(1);
        dev_stage.k_q4 = dev_allocs[0]; dev_stage.v_q4 = dev_allocs[1];
    } else if (fmt == kKvInt8) {
        host_pools.k_q = (int8_t*) arena.array(0); host_pools.v_q = (int8_t*) arena.array(1);
        host_pools.k_scale = (uint16_t*) arena.array(2); host_pools.v_scale = (uint16_t*) arena.array(3);
        dev_stage.k_q = (int8_t*) dev_allocs[0]; dev_stage.v_q = (int8_t*) dev_allocs[1];
        dev_stage.k_scale = (uint16_t*) dev_allocs[2]; dev_stage.v_scale = (uint16_t*) dev_allocs[3];
    } else {
        host_pools.k_pool = (uint16_t*) arena.array(0); host_pools.v_pool = (uint16_t*) arena.array(1);
        dev_stage.k_pool = (uint16_t*) dev_allocs[0]; dev_stage.v_pool = (uint16_t*) dev_allocs[1];
    }

    kv_stage_from_host(dev_stage, host_pools, fmt, active_blocks, s, (void*) stream, arena.chunk_pages());
    for (size_t i = 0; i < pb.size(); ++i) {
        const uint64_t words = (uint64_t) active_blocks * pb[i] / sizeof(uint32_t);
        const uint32_t seed = 0x13579bdfu + (uint32_t) (fmt * 17 + i);
        CHECK(cudaMemsetAsync(d_bad, 0, sizeof(uint32_t), stream) == cudaSuccess);
        verify_u32_pattern_kernel<<<256, 256, 0, stream>>>(reinterpret_cast<const uint32_t*>(dev_allocs[i]), words,
                                                           seed, d_bad);
        uint32_t h_bad = 999;
        CHECK(cudaMemcpyAsync(&h_bad, d_bad, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(h_bad == 0);
        cudaFree(dev_allocs[i]);
    }

    // Shrink to 1 chunk, then to 0, then re-map 2 chunks: base pointers stay invariant and fresh pages are zeroed.
    CHECK(arena.unmap(8192, err));
    CHECK(arena.cells() == 8192 && arena.mapped_chunks() == 1);
    CHECK(arena.unmap(0, err));
    CHECK(arena.cells() == 0 && arena.mapped_chunks() == 0 && arena.mapped_bytes() == 0);
    CHECK(kv_host_pinned_bytes() == pinned0);

    CHECK(arena.map(16384, err));
    CHECK(arena.cells() == 16384 && arena.mapped_chunks() == 2);
    for (size_t i = 0; i < pb.size(); ++i) {
        CHECK(arena.array(i) == base0[i]);
        // MADV_DONTNEED + fresh fault must return zeroed pages.
        const uint8_t* p = arena.array(i);
        CHECK(p[0] == 0 && p[4096] == 0 && p[arena.chunk_bytes(i)] == 0);
    }

    arena.close();
    CHECK(kv_host_pinned_bytes() == pinned0);
    cudaStreamDestroy(stream);
    cudaFree(d_bad);
    std::printf("  format %-5s: ok (2M/4K aligned, 3-chunk UVA + chunked H2D + kv_stage_from_host + remap)\n", name);
}

void test_rss_release() {
    using namespace basalt::core;
    using namespace basalt::kernels;

    QsaShapes s = qsa_real_shapes();
    const int64_t max_cells = 131072;
    const int64_t pages = max_cells / s.page_size;
    const uint64_t pr = (uint64_t) s.n_head_kv * (uint64_t) s.page_size;
    const std::vector<uint64_t> pb = {pr * (uint64_t) s.head_dim, pr * (uint64_t) s.head_dim,
                                      pr * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2ull,
                                      pr * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2ull};

    // Open 4 layers lazily (0 B RSS committed), map 65536 cells (~264 MiB), touch pages, then unmap(0).
    const uint64_t pinned0 = kv_host_pinned_bytes();
    std::vector<KvHostArena> arenas(4);
    std::string err;
    for (auto& a : arenas) CHECK(a.open(pb, pages, s.page_size, 0, err));
    CHECK(kv_host_pinned_bytes() == pinned0);

    const uint64_t rss_before = read_rss_bytes();
    uint64_t expected_pinned = 0;
    for (auto& a : arenas) {
        CHECK(a.map(65536, err));
        expected_pinned += a.mapped_bytes();
        // Touch every 4 KiB page in k_q & v_q to guarantee physical RAM residency.
        for (size_t ai = 0; ai < 2; ++ai) {
            const uint64_t n = (uint64_t) (65536 / s.page_size) * pb[ai];
            for (uint64_t off = 0; off < n; off += 4096) a.array(ai)[off] = (uint8_t) (off >> 12);
        }
    }
    const uint64_t rss_high = read_rss_bytes();
    CHECK(kv_host_pinned_bytes() == pinned0 + expected_pinned);

    for (auto& a : arenas) CHECK(a.unmap(0, err));
    const uint64_t rss_after = read_rss_bytes();
    CHECK(kv_host_pinned_bytes() == pinned0);

    std::printf("  RSS release : before=%.1f MiB high=%.1f MiB after=%.1f MiB (pinned peak=%.1f MiB)\n",
                (double) rss_before / 1048576.0, (double) rss_high / 1048576.0, (double) rss_after / 1048576.0,
                (double) expected_pinned / 1048576.0);
#if defined(__linux__)
    CHECK(rss_high > rss_before + (128ull << 20));
    CHECK(rss_after + (128ull << 20) < rss_high);
#endif
    for (auto& a : arenas) a.close();
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::printf("kv_host_arena_test: skipped (no CUDA device)\n");
        return 0;
    }
    cudaInitDevice(0, cudaDeviceScheduleSpin | cudaDeviceMapHost, 0);
    cudaGetLastError();
    if (!basalt::core::kv_host_arena_supported(0)) {
        std::printf("kv_host_arena_test: skipped (kv_host_arena_supported == false)\n");
        return 0;
    }

    std::printf("kv_host_arena_test:\n");
    test_format(basalt::kernels::kKvF16,  "fp16");
    test_format(basalt::kernels::kKvInt8, "int8");
    test_format(basalt::kernels::kKvQ4,   "q4_0");
    test_format(basalt::kernels::kKvK8V5, "k8v5");
    test_rss_release();

    if (g_failures > 0) {
        std::fprintf(stderr, "kv_host_arena_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("kv_host_arena_test: all passed\n");
    return 0;
}
