// tests/models/qwen4exp/kv_tier2_tier3_zerocopy_test.cu - GPU integration test for B4:
// real KvHostArena (prefix-elastic 2 MiB / 4 KiB-aligned mmap + cudaHostRegister) + real GPU idx_pooled
// (with padded stride) <-> real KvSsdArena (put_arena_direct / load_arena_direct with strict=true).
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/decode/kv_host_arena.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::core;

namespace {

int g_failures = 0;
#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

__global__ void fill_uva_pattern(uint8_t* dst, size_t n, uint32_t seed) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = (uint8_t) (((i * 131u) ^ (seed * 37u) ^ (i >> 8)) & 0xFFu);
    }
}

__global__ void verify_uva_pattern(const uint8_t* src, size_t n, uint32_t seed, int* errs) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        const uint8_t want = (uint8_t) (((i * 131u) ^ (seed * 37u) ^ (i >> 8)) & 0xFFu);
        if (src[i] != want) atomicAdd(errs, 1);
    }
}

void remove_dir(const std::string& dir) {
    std::vector<basalt::platform::DirFile> files;
    if (basalt::platform::list_files(dir, files))
        for (const auto& f : files) basalt::platform::remove_file(dir + "/" + f.name);
    basalt::platform::remove_file(dir);
}

struct FormatSpec {
    const char* name;
    int fmt;
    uint64_t rate[4];
};

void test_format(const FormatSpec& spec, const std::string& base_dir) {
    const std::string dir = base_dir + "-" + spec.name;
    remove_dir(dir);

    constexpr int64_t kMaxCells = 16384;
    constexpr int64_t kE = 1024;
    constexpr int64_t kIb = 16;
    constexpr int64_t kPg = 4;
    constexpr int64_t kHeads = 2, kDim = 512, kIdxDim = 128;
    constexpr int64_t kIdxStride = 160;   // intentionally padded (> kIdxDim) to test cudaMemcpy2D path
    constexpr uint64_t kRateRow = (uint64_t) kIdxDim * sizeof(float);
    constexpr int64_t kT1 = 4400;         // 4 sealed extents + 304-cell tail
    constexpr int64_t kT2 = 5424;         // +1024 tokens -> 5 sealed extents
    const uint64_t kId = 777000 + (uint64_t) spec.fmt;
    constexpr uint64_t kUnitBytes = 8ull << 20;
    constexpr uint64_t kArenaBytes = 128ull << 20;

    KvHostArena arena_host;
    std::vector<uint64_t> page_bytes;
    int arr_for_kind[4] = {-1, -1, -1, -1};
    for (int k = 0; k < 4; ++k) {
        if (spec.rate[k] > 0) {
            arr_for_kind[k] = (int) page_bytes.size();
            page_bytes.push_back(spec.rate[k] * (uint64_t) kPg);
        }
    }
    std::string err;
    CHECK(arena_host.open(page_bytes, kMaxCells / kPg, kPg, 0, err));
    CHECK(arena_host.cells() == 0 && arena_host.mapped_bytes() == 0);
    void* base_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int k = 0; k < 4; ++k) {
        if (arr_for_kind[k] >= 0) {
            base_ptrs[k] = arena_host.array((size_t) arr_for_kind[k]);
            CHECK(base_ptrs[k] != nullptr && (((uintptr_t) base_ptrs[k]) % 4096u) == 0);
        }
    }

    // Allocate padded GPU idx_pooled buffer.
    const int64_t max_rows = kMaxCells / kIb + 1;
    float* d_pooled = nullptr;
    CHECK(cudaMalloc(&d_pooled, (size_t) max_rows * (size_t) kIdxStride * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemset(d_pooled, 0, (size_t) max_rows * (size_t) kIdxStride * sizeof(float)) == cudaSuccess);
    int* d_errs = nullptr;
    CHECK(cudaMalloc(&d_errs, sizeof(int)) == cudaSuccess);

    // Map T2 cells and populate st.host via GPU UVA kernels + GPU idx_pooled with deterministic values.
    CHECK(arena_host.map(kT2, err));
    CHECK(arena_host.cells() >= kT2 && arena_host.mapped_bytes() > 0);
    for (int k = 0; k < 4; ++k) {
        if (base_ptrs[k] == nullptr) continue;
        const size_t n = (size_t) kT2 * (size_t) spec.rate[k];
        fill_uva_pattern<<<128, 256>>>(static_cast<uint8_t*>(base_ptrs[k]), n, (uint32_t) (spec.fmt * 17 + k + 1));
    }
    std::vector<float> h_pooled_ref((size_t) max_rows * (size_t) kIdxDim, 0.0f);
    for (size_t i = 0; i < h_pooled_ref.size(); ++i)
        h_pooled_ref[i] = (float) ((int) ((i * 31 + spec.fmt * 7) % 1024) - 512) * 0.125f;
    CHECK(cudaMemcpy2D(d_pooled, (size_t) kIdxStride * sizeof(float), h_pooled_ref.data(),
                       (size_t) kIdxDim * sizeof(float), (size_t) kIdxDim * sizeof(float), (size_t) max_rows,
                       cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<int32_t> ids((size_t) kT2);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (500 + i * 19 + spec.fmt);

    auto make_ck = [&](size_t len, ConversationCheckpoint::Source src, uint8_t tag) {
        ConversationCheckpoint c;
        c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
        c.source = src;
        c.state_a.assign(32768, tag);
        return c;
    };
    auto make_layer_desc = [&](int64_t tokens) {
        ConversationStore::DirectKvLayer dl;
        dl.format = spec.fmt;
        dl.cells = ((tokens + kPg - 1) / kPg) * kPg;
        dl.heads = kHeads;
        dl.head_dim = kDim;
        dl.page_size = kPg;
        dl.pooled_rows = tokens / kIb + 1;
        dl.idx_dim = kIdxDim;
        for (int k = 0; k < 4; ++k) {
            dl.rate_cell[k] = spec.rate[k];
            dl.host_ptr[k] = base_ptrs[k];
        }
        dl.rate_row = kRateRow;
        return dl;
    };
    auto read_pooled_cb = [&](size_t, int64_t r0, int64_t rc, uint8_t* dst, std::string& ce) -> bool {
        const cudaError_t e = cudaMemcpy2D(dst, (size_t) kRateRow, d_pooled + (size_t) r0 * (size_t) kIdxStride,
                                           (size_t) kIdxStride * sizeof(float), (size_t) kRateRow, (size_t) rc,
                                           cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { ce = cudaGetErrorString(e); return false; }
        return true;
    };
    auto write_pooled_cb = [&](size_t, int64_t r0, int64_t rc, const uint8_t* src, std::string& ce) -> bool {
        const cudaError_t e = cudaMemcpy2D(d_pooled + (size_t) r0 * (size_t) kIdxStride,
                                           (size_t) kIdxStride * sizeof(float), src, (size_t) kRateRow,
                                           (size_t) kRateRow, (size_t) rc, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { ce = cudaGetErrorString(e); return false; }
        return true;
    };

    std::string bka_path;
    std::vector<uint64_t> ekeys_t1;
    uint64_t one_ext_bytes = 0;

    // 1. Direct-Park T1 (4400 tokens -> 4 sealed extents) straight from KvHostArena into KvSsdArena (strict=true).
    {
        ConversationStore st;
        st.set_row_cells(kIb);
        ConversationStore::ArenaConfig cfg;
        cfg.path = dir;
        cfg.arena_bytes = kArenaBytes;
        cfg.unit_bytes = kUnitBytes;
        cfg.extent_cells = (uint32_t) kE;
        cfg.max_bytes_per_day = 0;
        cfg.io_rate_bytes_per_s = 0;
        cfg.strict = true;
        CHECK(st.open_arena(cfg, kId, err));
        bka_path = st.arena_path();

        ConversationStore::DirectArenaPark req;
        req.cvec = true;
        req.live = make_ck((size_t) kT1, ConversationCheckpoint::kTurnEnd, 0xA1);
        req.checkpoints = {make_ck(1024, ConversationCheckpoint::kRoot, 0x01), req.live};
        req.layers = {make_layer_desc(kT1)};
        req.read_pooled = read_pooled_cb;
        CHECK(st.put_arena_direct(std::move(req), &ekeys_t1, err));
        CHECK(ekeys_t1.size() == 4);
        const KvSsdArenaStats ast = st.arena_stats();
        CHECK(ast.extent_count == 4 && ast.written_extent > 0);
        one_ext_bytes = ast.written_extent / 4;
    }

    // 2. Unmap KvHostArena to 0 B (physical host RAM released) and zero GPU idx_pooled.
    CHECK(arena_host.unmap(0, err));
    CHECK(arena_host.cells() == 0 && arena_host.mapped_bytes() == 0);
    CHECK(cudaMemset(d_pooled, 0, (size_t) max_rows * (size_t) kIdxStride * sizeof(float)) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    // 3. Reopen arena (strict=true), re-map KvHostArena in prepare(), zero-copy PREADV resume into KvHostArena!
    {
        ConversationStore st;
        st.set_row_cells(kIb);
        ConversationStore::ArenaConfig cfg;
        cfg.path = bka_path;
        cfg.arena_bytes = 0;
        cfg.unit_bytes = kUnitBytes;
        cfg.extent_cells = (uint32_t) kE;
        cfg.max_bytes_per_day = 0;
        cfg.io_rate_bytes_per_s = 0;
        cfg.strict = true;
        CHECK(st.open_arena(cfg, kId, err));

        std::vector<int32_t> prompt(ids.begin(), ids.begin() + (size_t) kT1);
        prompt.push_back(-5);
        const auto m = st.best(prompt.data(), prompt.size(), {}, true);
        CHECK(m.tokens == kT1);

        ConversationStore::DirectArenaResume res;
        res.prepare = [&](int64_t positions, const ConversationCheckpoint&, const ConversationCheckpoint*,
                          const std::vector<ConversationStore::DirectKvLayer>&,
                          std::vector<ConversationStore::DirectKvLayer>& targets, std::string& pe) {
            if (!arena_host.map(positions, pe)) return false;
            // Base pointers MUST stay invariant across unmap -> remap (I4/R2).
            for (int k = 0; k < 4; ++k) {
                if (arr_for_kind[k] >= 0 && arena_host.array((size_t) arr_for_kind[k]) != base_ptrs[k]) {
                    pe = "KvHostArena base pointer changed across remap";
                    return false;
                }
            }
            targets = {make_layer_desc(positions)};
            return true;
        };
        res.write_pooled = write_pooled_cb;
        CHECK(st.load_arena_direct(m, res, err));
        CHECK(res.zero_copy_extents == 4);
        CHECK(res.loaded_ekeys == ekeys_t1);

        // Verify GPU UVA reads bit-exact restored bytes from KvHostArena AND padded GPU idx_pooled matches reference!
        for (int k = 0; k < 4; ++k) {
            if (base_ptrs[k] == nullptr) continue;
            int h_errs = 0;
            CHECK(cudaMemset(d_errs, 0, sizeof(int)) == cudaSuccess);
            const size_t n = (size_t) kT1 * (size_t) spec.rate[k];
            verify_uva_pattern<<<128, 256>>>(static_cast<const uint8_t*>(base_ptrs[k]), n,
                                             (uint32_t) (spec.fmt * 17 + k + 1), d_errs);
            CHECK(cudaMemcpy(&h_errs, d_errs, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(h_errs == 0);
        }
        const int64_t got_rows = kT1 / kIb + 1;
        std::vector<float> h_pooled_got((size_t) got_rows * (size_t) kIdxDim, 0.0f);
        CHECK(cudaMemcpy2D(h_pooled_got.data(), (size_t) kIdxDim * sizeof(float), d_pooled,
                           (size_t) kIdxStride * sizeof(float), (size_t) kIdxDim * sizeof(float), (size_t) got_rows,
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(std::memcmp(h_pooled_got.data(), h_pooled_ref.data(),
                          (size_t) got_rows * (size_t) kIdxDim * sizeof(float)) == 0);

        // 4. Re-park unchanged with clean_ekeys under strict=true -> 0 extent bytes written, +4 clean_skips.
        const uint64_t ext_b4 = st.arena_stats().written_extent;
        const uint64_t skip_b4 = st.arena_stats().clean_skips;
        {
            ConversationStore::DirectArenaPark repark;
            repark.cvec = true;
            repark.live = res.live;
            repark.checkpoints = res.checkpoints;
            repark.layers = {make_layer_desc(kT1)};
            repark.clean_ekeys = &res.loaded_ekeys;
            repark.read_pooled = read_pooled_cb;
            std::vector<uint64_t> ek_re;
            CHECK(st.put_arena_direct(std::move(repark), &ek_re, err));
            CHECK(ek_re == ekeys_t1);
            CHECK(st.arena_stats().written_extent == ext_b4);
            CHECK(st.arena_stats().clean_skips - skip_b4 == 4);
        }

        // 5. Append +1024 tokens (T2 = 5424 -> 5 sealed extents): exact 1 new extent written, 4 CLEAN skipped!
        CHECK(arena_host.map(kT2, err));
        for (int k = 0; k < 4; ++k) {
            if (base_ptrs[k] == nullptr) continue;
            const size_t n = (size_t) kT2 * (size_t) spec.rate[k];
            fill_uva_pattern<<<128, 256>>>(static_cast<uint8_t*>(base_ptrs[k]), n, (uint32_t) (spec.fmt * 17 + k + 1));
        }
        CHECK(cudaMemcpy2D(d_pooled, (size_t) kIdxStride * sizeof(float), h_pooled_ref.data(),
                           (size_t) kIdxDim * sizeof(float), (size_t) kIdxDim * sizeof(float), (size_t) max_rows,
                           cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        {
            const uint64_t ext_b5 = st.arena_stats().written_extent;
            const uint64_t skip_b5 = st.arena_stats().clean_skips;
            ConversationStore::DirectArenaPark app;
            app.cvec = true;
            app.live = make_ck((size_t) kT2, ConversationCheckpoint::kTurnEnd, 0xB2);
            app.checkpoints = {make_ck(1024, ConversationCheckpoint::kRoot, 0x01), app.live};
            app.layers = {make_layer_desc(kT2)};
            app.clean_ekeys = &res.loaded_ekeys;
            app.read_pooled = read_pooled_cb;
            std::vector<uint64_t> ek_t2;
            CHECK(st.put_arena_direct(std::move(app), &ek_t2, err));
            CHECK(ek_t2.size() == 5);
            CHECK(st.arena_stats().written_extent - ext_b5 == one_ext_bytes);
            CHECK(st.arena_stats().clean_skips - skip_b5 == 4);
        }
    }

    CHECK(cudaFree(d_errs) == cudaSuccess);
    CHECK(cudaFree(d_pooled) == cudaSuccess);
    arena_host.close();
    remove_dir(dir);
    std::printf("  format %-5s: ok (4K/2M KvHostArena <-> KvSsdArena PREADV/PWRITEV zero-copy + strict=1)\n", spec.name);
}

}  // namespace

int main() {
    const std::string base = basalt::platform::temp_dir() + "/basalt-tier23-zc-" +
                             std::to_string((long long) basalt::platform::process_id());
    const uint64_t q4_per = (uint64_t) basalt::kernels::kv_q4_bytes_per_head(512);
    const uint64_t k8_per = (uint64_t) basalt::kernels::kv_k8v5_key_bytes_per_head(512);
    const uint64_t v5_per = (uint64_t) basalt::kernels::kv_k8v5_value_bytes_per_head(512);
    const FormatSpec formats[] = {
        {"fp16", 0, {2 * 512 * 2, 2 * 512 * 2, 0, 0}},
        {"int8", 1, {2 * 512, 2 * 512, 2 * (512 / 64) * 2, 2 * (512 / 64) * 2}},
        {"q4_0", 2, {2 * q4_per, 2 * q4_per, 0, 0}},
        {"k8v5", 5, {2 * k8_per, 2 * v5_per, 0, 0}},
    };
    for (const auto& f : formats) test_format(f, base);
    if (g_failures > 0) {
        std::fprintf(stderr, "kv_tier2_tier3_zerocopy_test: %d failures\n", g_failures);
        return 1;
    }
    std::printf("kv_tier2_tier3_zerocopy_test: PASS (all 4 formats)\n");
    return 0;
}
