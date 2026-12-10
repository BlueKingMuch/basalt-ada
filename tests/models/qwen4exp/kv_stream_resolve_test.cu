// tests/models/qwen4exp/kv_stream_resolve_test.cu - unit test for kv_stream_resolve, kv_stream_resolve_seg,
// multi-format slot copies (fp16, int8, q4_0/nvfp4, k8v5, hybrid k8v4), CLOCK Sink+Recent pinning (`kv_pin`),
// and 32-bit kv_ring_table.
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace k = basalt::kernels;

namespace {

constexpr int kFmtK8V4 = 4;   // hybrid K8V4 test tag (matches kv_stream.cu internal format)

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void fail_msg(const char* what) {
    ++g_fail;
    std::fprintf(stderr, "  FAIL: %s\n", what);
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    DevBuf() = default;
    explicit DevBuf(size_t n) : count(n) {
        if (n > 0) {
            ck(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
            ck(cudaMemset(ptr, 0, n * sizeof(T)), "cudaMemset");
        }
    }
    ~DevBuf() {
        if (ptr != nullptr) cudaFree(ptr);
    }
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            if (ptr != nullptr) cudaFree(ptr);
            ptr = o.ptr; count = o.count;
            o.ptr = nullptr; o.count = 0;
        }
        return *this;
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

template <typename T>
struct PinnedMappedBuf {
    T* host = nullptr;
    T* dev = nullptr;
    size_t count = 0;
    PinnedMappedBuf() = default;
    explicit PinnedMappedBuf(size_t n) : count(n) {
        if (n > 0) {
            ck(cudaHostAlloc((void**) &host, n * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
            std::memset(host, 0, n * sizeof(T));
            ck(cudaHostGetDevicePointer((void**) &dev, host, 0), "cudaHostGetDevicePointer");
        }
    }
    ~PinnedMappedBuf() {
        if (host != nullptr) cudaFreeHost(host);
    }
    PinnedMappedBuf(PinnedMappedBuf&& o) noexcept : host(o.host), dev(o.dev), count(o.count) {
        o.host = nullptr; o.dev = nullptr; o.count = 0;
    }
    PinnedMappedBuf& operator=(PinnedMappedBuf&& o) noexcept {
        if (this != &o) {
            if (host != nullptr) cudaFreeHost(host);
            host = o.host; dev = o.dev; count = o.count;
            o.host = nullptr; o.dev = nullptr; o.count = 0;
        }
        return *this;
    }
    PinnedMappedBuf(const PinnedMappedBuf&) = delete;
    PinnedMappedBuf& operator=(const PinnedMappedBuf&) = delete;
};

struct FormatRuns {
    int n = 0;
    size_t len[4] = {};
};

FormatRuns format_runs(int fmt, const k::QsaShapes& s) {
    const size_t rows = (size_t) (s.n_head_kv * s.page_size);
    FormatRuns r{};
    if (fmt == k::kKvK8V5) {
        r.n = 2;
        r.len[0] = rows * (size_t) k::kv_k8v5_key_bytes_per_head(s.head_dim);
        r.len[1] = rows * (size_t) k::kv_k8v5_value_bytes_per_head(s.head_dim);
    } else if (fmt == kFmtK8V4) {
        r.n = 3;
        r.len[0] = rows * (size_t) s.head_dim;
        r.len[1] = rows * (size_t) (s.head_dim / k::KV_Q8_GROUP) * 2;
        r.len[2] = rows * (size_t) k::kv_q4_bytes_per_head((int) s.head_dim);
    } else if (fmt == k::kKvQ4) {
        const size_t b = rows * (size_t) k::kv_q4_bytes_per_head((int) s.head_dim);
        r.n = 2;
        r.len[0] = b; r.len[1] = b;
    } else if (fmt == k::kKvInt8) {
        const size_t c = rows * (size_t) s.head_dim;
        const size_t sc = rows * (size_t) (s.head_dim / k::KV_Q8_GROUP) * 2;
        r.n = 4;
        r.len[0] = c; r.len[1] = c; r.len[2] = sc; r.len[3] = sc;
    } else {
        const size_t b = rows * (size_t) s.head_dim * 2;
        r.n = 2;
        r.len[0] = b; r.len[1] = b;
    }
    return r;
}

const char* format_name(int fmt) {
    switch (fmt) {
        case k::kKvF16:  return "fp16";
        case k::kKvInt8: return "int8";
        case k::kKvQ4:   return "q4_0/nvfp4";
        case k::kKvK8V5: return "k8v5";
        case kFmtK8V4:   return "k8v4";
        default:         return "?";
    }
}

void fill_host_pattern(uint8_t* dst, int64_t n_blocks, size_t block_bytes, uint32_t seed) {
    // 32-bit word pattern uniquely identifying (seed, block, word_offset)
    uint32_t* w = reinterpret_cast<uint32_t*>(dst);
    const size_t words_per_blk = block_bytes / 4;
    for (int64_t b = 0; b < n_blocks; ++b) {
        uint32_t h = seed ^ ((uint32_t) b * 0x9e3779b9u);
        for (size_t i = 0; i < words_per_blk; ++i) {
            h ^= h << 13;
            h ^= h >> 17;
            h ^= h << 5;
            w[(size_t) b * words_per_blk + i] = h ^ ((uint32_t) i * 0x85ebca6bu);
        }
    }
}

struct StreamSlotFixture {
    int fmt = 0;
    int64_t n_blocks = 0;
    int64_t n_slots = 0;
    FormatRuns fr{};
    std::array<DevBuf<uint8_t>, 4> vram;
    std::array<PinnedMappedBuf<uint8_t>, 4> host;
    DevBuf<int32_t> page_table, slot_block, slot_stamp, slot_ref, miss_block, miss_slot, ctl;
    k::KvStreamMap map{};
    bool resident_only = false;

    void init(int format, int64_t blocks, int64_t slots, const k::QsaShapes& s, uint32_t seed, bool res_only = false) {
        fmt = format;
        n_blocks = blocks;
        n_slots = slots;
        resident_only = res_only;
        fr = format_runs(fmt, s);
        for (int a = 0; a < fr.n; ++a) {
            vram[a] = DevBuf<uint8_t>((size_t) (res_only ? blocks : slots) * fr.len[a]);
            if (!res_only) {
                host[a] = PinnedMappedBuf<uint8_t>((size_t) blocks * fr.len[a]);
                fill_host_pattern(host[a].host, blocks, fr.len[a], seed + (uint32_t) a * 1009u);
            } else {
                std::vector<uint8_t> tmp((size_t) blocks * fr.len[a]);
                fill_host_pattern(tmp.data(), blocks, fr.len[a], seed + (uint32_t) a * 1009u);
                ck(cudaMemcpy(vram[a].ptr, tmp.data(), tmp.size(), cudaMemcpyHostToDevice), "res_only init");
            }
        }
        page_table = DevBuf<int32_t>((size_t) blocks);
        if (res_only) {
            std::vector<int32_t> id((size_t) blocks);
            for (int64_t b = 0; b < blocks; ++b) id[(size_t) b] = (int32_t) b;
            ck(cudaMemcpy(page_table.ptr, id.data(), (size_t) blocks * 4, cudaMemcpyHostToDevice), "ident pt");
            map = k::KvStreamMap{};
        } else {
            slot_block = DevBuf<int32_t>((size_t) slots);
            slot_stamp = DevBuf<int32_t>((size_t) slots);
            slot_ref   = DevBuf<int32_t>((size_t) slots);
            miss_block = DevBuf<int32_t>((size_t) slots);
            miss_slot  = DevBuf<int32_t>((size_t) slots);
            ctl        = DevBuf<int32_t>(k::kKvCtlInts);
            map.page_table = page_table.ptr;
            map.slot_block = slot_block.ptr;
            map.slot_stamp = slot_stamp.ptr;
            map.slot_ref   = slot_ref.ptr;
            map.miss_block = miss_block.ptr;
            map.miss_slot  = miss_slot.ptr;
            map.ctl        = ctl.ptr;
            map.n_blocks   = blocks;
            map.n_slots    = slots;
            k::kv_stream_reset(map, nullptr);
        }
    }

    k::QsaAttnPools attn_pools() const {
        k::QsaAttnPools p{};
        p.page_table = page_table.ptr;
        if (fmt == k::kKvK8V5) {
            p.k_q80 = vram[0].ptr; p.v_q51 = vram[1].ptr;
        } else if (fmt == kFmtK8V4) {
            p.k_q = reinterpret_cast<const int8_t*>(vram[0].ptr);
            p.k_scale = reinterpret_cast<const uint16_t*>(vram[1].ptr);
            p.v_q4 = vram[2].ptr;
        } else if (fmt == k::kKvQ4) {
            p.k_q4 = vram[0].ptr; p.v_q4 = vram[1].ptr; p.kv_fp4 = true;
        } else if (fmt == k::kKvInt8) {
            p.k_q = reinterpret_cast<const int8_t*>(vram[0].ptr);
            p.v_q = reinterpret_cast<const int8_t*>(vram[1].ptr);
            p.k_scale = reinterpret_cast<const uint16_t*>(vram[2].ptr);
            p.v_scale = reinterpret_cast<const uint16_t*>(vram[3].ptr);
        } else {
            p.k_pool = reinterpret_cast<const uint16_t*>(vram[0].ptr);
            p.v_pool = reinterpret_cast<const uint16_t*>(vram[1].ptr);
        }
        return p;
    }

    k::KvHostPools host_pools() const {
        k::KvHostPools h{};
        if (resident_only) return h;
        if (fmt == k::kKvK8V5) {
            h.k_q80 = host[0].dev; h.v_q51 = host[1].dev;
        } else if (fmt == kFmtK8V4) {
            h.k_q = reinterpret_cast<int8_t*>(host[0].dev);
            h.k_scale = reinterpret_cast<uint16_t*>(host[1].dev);
            h.v_q4 = host[2].dev;
        } else if (fmt == k::kKvQ4) {
            h.k_q4 = host[0].dev; h.v_q4 = host[1].dev;
        } else if (fmt == k::kKvInt8) {
            h.k_q = reinterpret_cast<int8_t*>(host[0].dev);
            h.v_q = reinterpret_cast<int8_t*>(host[1].dev);
            h.k_scale = reinterpret_cast<uint16_t*>(host[2].dev);
            h.v_scale = reinterpret_cast<uint16_t*>(host[3].dev);
        } else {
            h.k_pool = reinterpret_cast<uint16_t*>(host[0].dev);
            h.v_pool = reinterpret_cast<uint16_t*>(host[1].dev);
        }
        return h;
    }

    k::QsaSegSlot seg_slot() const {
        k::QsaSegSlot sl{};
        sl.page_table = page_table.ptr;
        if (fmt == k::kKvK8V5) {
            sl.k_q80 = vram[0].ptr; sl.v_q51 = vram[1].ptr;
        } else if (fmt == kFmtK8V4) {
            sl.k_q = reinterpret_cast<int8_t*>(vram[0].ptr);
            sl.k_scale = reinterpret_cast<uint16_t*>(vram[1].ptr);
            sl.v_q4 = vram[2].ptr;
        } else if (fmt == k::kKvQ4) {
            sl.k_q4 = vram[0].ptr; sl.v_q4 = vram[1].ptr; sl.kv_fp4 = true;
        } else if (fmt == k::kKvInt8) {
            sl.k_q = reinterpret_cast<int8_t*>(vram[0].ptr);
            sl.v_q = reinterpret_cast<int8_t*>(vram[1].ptr);
            sl.k_scale = reinterpret_cast<uint16_t*>(vram[2].ptr);
            sl.v_scale = reinterpret_cast<uint16_t*>(vram[3].ptr);
        } else {
            sl.k_pool = reinterpret_cast<uint16_t*>(vram[0].ptr);
            sl.v_pool = reinterpret_cast<uint16_t*>(vram[1].ptr);
        }
        sl.host = host_pools();
        sl.map = map;
        return sl;
    }

    // Verifies map bijection invariant and bit-exact slot contents against host copy for all `expected_blocks`.
    bool verify_blocks(const std::set<int32_t>& expected_blocks, const char* tag) const {
        std::vector<int32_t> pt((size_t) n_blocks), sb((size_t) n_slots);
        ck(cudaMemcpy(pt.data(), page_table.ptr, (size_t) n_blocks * 4, cudaMemcpyDeviceToHost), "verify pt");
        ck(cudaMemcpy(sb.data(), slot_block.ptr, (size_t) n_slots * 4, cudaMemcpyDeviceToHost), "verify sb");
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            const int32_t sl = pt[(size_t) bk];
            if (sl < -1 || sl >= n_slots || (sl >= 0 && sb[(size_t) sl] != bk)) {
                std::fprintf(stderr, "  FAIL [%s]: page_table[%lld]=%d breaks bijection\n", tag, (long long) bk, sl);
                ++g_fail;
                return false;
            }
        }
        for (int64_t sl = 0; sl < n_slots; ++sl) {
            const int32_t bk = sb[(size_t) sl];
            if (bk < -1 || bk >= n_blocks || (bk >= 0 && pt[(size_t) bk] != sl)) {
                std::fprintf(stderr, "  FAIL [%s]: slot_block[%lld]=%d breaks bijection\n", tag, (long long) sl, bk);
                ++g_fail;
                return false;
            }
        }
        std::array<std::vector<uint8_t>, 4> dl;
        for (int a = 0; a < fr.n; ++a) {
            dl[a].resize((size_t) n_slots * fr.len[a]);
            ck(cudaMemcpy(dl[a].data(), vram[a].ptr, dl[a].size(), cudaMemcpyDeviceToHost), "verify vram");
        }
        for (int32_t bk : expected_blocks) {
            const int32_t sl = pt[(size_t) bk];
            if (sl < 0) {
                std::fprintf(stderr, "  FAIL [%s]: selected block %d not resident\n", tag, bk);
                ++g_fail;
                return false;
            }
            for (int a = 0; a < fr.n; ++a) {
                if (std::memcmp(dl[a].data() + (size_t) sl * fr.len[a],
                                host[a].host + (size_t) bk * fr.len[a], fr.len[a]) != 0) {
                    std::fprintf(stderr, "  FAIL [%s]: data mismatch at block %d slot %d array %d\n", tag, bk, sl, a);
                    ++g_fail;
                    return false;
                }
            }
        }
        return true;
    }
};

std::vector<int32_t> make_sorted_cells(const std::set<int32_t>& blocks, int page_size) {
    std::vector<int32_t> cells;
    cells.reserve(blocks.size() * (size_t) page_size);
    for (int32_t b : blocks) {
        for (int c = 0; c < page_size; ++c) cells.push_back(b * page_size + c);
    }
    return cells;
}

void test_single_slot_formats() {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 2200, n_slots = k::kKvStreamMinSlots;   // 1024 slots < 2200 blocks -> constant eviction
    const int64_t n_kv = n_blocks * s.page_size;
    const int64_t n_q = 2, cap = 1024;
    const int formats[4] = {k::kKvF16, k::kKvInt8, k::kKvQ4, k::kKvK8V5};

    DevBuf<int32_t> d_ids((size_t) (n_q * cap)), d_steps((size_t) (n_q * k::kStepCount));

    for (int pin = 0; pin <= 1; ++pin) {
        basalt::core::diagnostics().exp["kv_pin"] = (double) pin;
        for (int fi = 0; fi < 4; ++fi) {
            const int fmt = formats[fi];
            StreamSlotFixture fix;
            fix.init(fmt, n_blocks, n_slots, s, 100u + (uint32_t) fi * 37u + (uint32_t) pin * 7u);
            std::mt19937 rng(42u + (uint32_t) fi * 13u + (uint32_t) pin);
            std::uniform_int_distribution<int32_t> dist(0, (int32_t) (n_blocks - 1));

            uint64_t exp_lookups = 0;
            constexpr int kBatches = 6;
            for (int bt = 0; bt < kBatches; ++bt) {
                std::vector<int32_t> h_ids((size_t) (n_q * cap), 0);
                std::vector<int32_t> h_steps((size_t) (n_q * k::kStepCount), 0);
                std::set<int32_t> union_blocks;
                for (int q = 0; q < n_q; ++q) {
                    std::set<int32_t> qblks;
                    while ((int) qblks.size() < 200) qblks.insert(dist(rng));
                    exp_lookups += qblks.size();
                    union_blocks.insert(qblks.begin(), qblks.end());
                    const std::vector<int32_t> cells = make_sorted_cells(qblks, (int) s.page_size);
                    std::copy(cells.begin(), cells.end(), h_ids.begin() + (size_t) q * (size_t) cap);
                    h_steps[q * k::kStepCount + k::kStepPos]   = (int32_t) (n_kv - 1);
                    h_steps[q * k::kStepCount + k::kStepNKv]   = (int32_t) n_kv;
                    h_steps[q * k::kStepCount + k::kStepNBid]  = (int32_t) (n_kv / s.idx_block);
                    h_steps[q * k::kStepCount + k::kStepWidth] = (int32_t) cells.size();
                }
                ck(cudaMemcpy(d_ids.ptr, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "single ids");
                ck(cudaMemcpy(d_steps.ptr, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "single steps");
                k::kv_stream_resolve(fix.map, fix.attn_pools(), fix.host_pools(), fmt, d_ids.ptr, d_steps.ptr, n_q, cap, s, nullptr);
                ck(cudaDeviceSynchronize(), "single sync");
                char tag[96];
                std::snprintf(tag, sizeof tag, "single %s pin=%d batch=%d", format_name(fmt), pin, bt);
                if (!fix.verify_blocks(union_blocks, tag)) break;
            }
            const k::KvStreamCounters c = k::kv_stream_counters(fix.map);
            std::printf("  single %-10s pin=%d: calls=%llu lookups=%llu misses=%llu overflow=%d\n",
                        format_name(fmt), pin, (unsigned long long) c.calls,
                        (unsigned long long) c.lookups, (unsigned long long) c.misses, (int) c.overflow);
            if (c.overflow || c.calls != kBatches || c.lookups != exp_lookups || c.misses == 0 || c.misses > c.lookups)
                fail_msg("single-slot counter mismatch");
        }
    }
}

void test_multi_slot_segments() {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 2200, n_slots = k::kKvStreamMinSlots;
    const int64_t n_kv = n_blocks * s.page_size;
    constexpr int NS = 4;
    constexpr int MAX_ROWS = 16;
    const int64_t cap = 1024;

    // Pass 0: all 4 public formats in one QsaSegTable (fp16, int8, q4_0/nvfp4, k8v5)
    // Pass 1: hybrid k8v4 + fp16 + resident-only (null map, skipped) + k8v5
    const int pass_fmts[2][NS] = {
        {k::kKvF16, k::kKvInt8, k::kKvQ4, k::kKvK8V5},
        {kFmtK8V4,  k::kKvF16,  k::kKvInt8, k::kKvK8V5},
    };
    const bool pass_res[2][NS] = {
        {false, false, false, false},
        {false, false, true,  false},
    };

    DevBuf<int32_t> d_ids((size_t) (MAX_ROWS * cap)), d_steps((size_t) (MAX_ROWS * k::kStepCount));
    DevBuf<k::QsaSegSlot> d_slots(NS);
    DevBuf<k::QsaSeg> d_segs(MAX_ROWS);

    for (int pass = 0; pass < 2; ++pass) {
        for (int pin = 0; pin <= 1; ++pin) {
            basalt::core::diagnostics().exp["kv_pin"] = (double) pin;
            std::vector<StreamSlotFixture> slots(NS);
            std::vector<k::QsaSegSlot> h_slots(NS);
            for (int i = 0; i < NS; ++i) {
                slots[i].init(pass_fmts[pass][i], n_blocks, n_slots, s,
                              500u + (uint32_t) pass * 100u + (uint32_t) i * 19u + (uint32_t) pin,
                              pass_res[pass][i]);
                h_slots[i] = slots[i].seg_slot();
            }
            ck(cudaMemcpy(d_slots.ptr, h_slots.data(), NS * sizeof(k::QsaSegSlot), cudaMemcpyHostToDevice), "seg slots");

            std::mt19937 rng(701u + (uint32_t) pass * 31u + (uint32_t) pin);
            std::uniform_int_distribution<int32_t> dist(0, (int32_t) (n_blocks - 1));
            std::array<uint64_t, NS> exp_calls{}, exp_lookups{};

            constexpr int kWins = 6;
            for (int w = 0; w < kWins; ++w) {
                std::vector<int> order = {0, 1, 2, 3};
                std::shuffle(order.begin(), order.end(), rng);
                std::vector<k::QsaSeg> h_segs(MAX_ROWS, k::QsaSeg{-1, 0, 0, 0});
                std::vector<int32_t> h_ids((size_t) (MAX_ROWS * cap), 0);
                std::vector<int32_t> h_steps((size_t) (MAX_ROWS * k::kStepCount), 0);
                std::array<std::set<int32_t>, NS> seg_union;

                int row = 0;
                for (int j = 0; j < NS; ++j) {
                    const int sl = order[j];
                    const int len = 1 + (int) (rng() % 3);   // 1..3 rows per segment
                    h_segs[j] = {sl, row, len, 0};
                    if (!pass_res[pass][sl]) ++exp_calls[sl];
                    for (int t = 0; t < len; ++t) {
                        std::set<int32_t> qblks;
                        while ((int) qblks.size() < 160) qblks.insert(dist(rng));
                        if (!pass_res[pass][sl]) exp_lookups[sl] += qblks.size();
                        seg_union[sl].insert(qblks.begin(), qblks.end());
                        const std::vector<int32_t> cells = make_sorted_cells(qblks, (int) s.page_size);
                        std::copy(cells.begin(), cells.end(), h_ids.begin() + (size_t) (row + t) * (size_t) cap);
                        int32_t* st = h_steps.data() + (row + t) * k::kStepCount;
                        st[k::kStepPos]   = (int32_t) (n_kv - 1);
                        st[k::kStepNKv]   = (int32_t) n_kv;
                        st[k::kStepNBid]  = (int32_t) (n_kv / s.idx_block);
                        st[k::kStepWidth] = (int32_t) cells.size();
                    }
                    row += len;
                }
                // Trailing unused segment slot=-1 is exercised via n_seg = NS + 2
                ck(cudaMemcpy(d_ids.ptr, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "seg ids");
                ck(cudaMemcpy(d_steps.ptr, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "seg steps");
                ck(cudaMemcpy(d_segs.ptr, h_segs.data(), h_segs.size() * sizeof(k::QsaSeg), cudaMemcpyHostToDevice), "segs");

                k::QsaSegTable tab{};
                tab.slots = d_slots.ptr;
                tab.rows = d_segs.ptr;
                tab.segs = d_segs.ptr;
                tab.n_rows = row;
                tab.n_seg = NS + 2;
                k::kv_stream_resolve_seg(tab, d_ids.ptr, d_steps.ptr, cap, s, nullptr);
                ck(cudaDeviceSynchronize(), "seg sync");

                for (int sl = 0; sl < NS; ++sl) {
                    if (pass_res[pass][sl]) continue;
                    char tag[96];
                    std::snprintf(tag, sizeof tag, "seg pass=%d slot=%d(%s) pin=%d win=%d",
                                  pass, sl, format_name(pass_fmts[pass][sl]), pin, w);
                    if (!slots[sl].verify_blocks(seg_union[sl], tag)) break;
                }
            }

            for (int sl = 0; sl < NS; ++sl) {
                if (pass_res[pass][sl]) continue;
                const k::KvStreamCounters c = k::kv_stream_counters(slots[sl].map);
                std::printf("  seg pass=%d slot=%d %-10s pin=%d: calls=%llu lookups=%llu misses=%llu overflow=%d\n",
                            pass, sl, format_name(pass_fmts[pass][sl]), pin,
                            (unsigned long long) c.calls, (unsigned long long) c.lookups,
                            (unsigned long long) c.misses, (int) c.overflow);
                if (c.overflow || c.calls != exp_calls[sl] || c.lookups != exp_lookups[sl] || c.misses == 0)
                    fail_msg("multi-slot segment counter mismatch");
            }
        }
    }
}

void test_clock_pinning_thrash() {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 4096, n_slots = k::kKvStreamMinSlots;   // 1024 slots; sink=16, recent=128 -> 144 <= 256
    const int64_t n_kv = n_blocks * s.page_size;                     // 16384 cells
    const int32_t sink_end = 16;
    const int32_t recent_lo = (int32_t) (n_blocks - 128);            // 3968..4095
    const int64_t cap = 4096;

    std::set<int32_t> hot_blocks;
    for (int32_t b = 0; b < sink_end; ++b) hot_blocks.insert(b);
    for (int32_t b = recent_lo; b < (int32_t) n_blocks; ++b) hot_blocks.insert(b);
    const std::vector<int32_t> hot_cells = make_sorted_cells(hot_blocks, (int) s.page_size);

    DevBuf<int32_t> d_ids((size_t) cap), d_steps(k::kStepCount);
    uint64_t pin0_remisses = 0, pin1_remisses = 0;

    for (int pin = 0; pin <= 1; ++pin) {
        basalt::core::diagnostics().exp["kv_pin"] = (double) pin;
        StreamSlotFixture fix;
        fix.init(k::kKvInt8, n_blocks, n_slots, s, 9001u + (uint32_t) pin);

        auto run_query = [&](const std::vector<int32_t>& cells) {
            const int32_t h_st[k::kStepCount] = {
                (int32_t) (n_kv - 1), (int32_t) n_kv, (int32_t) (n_kv / s.idx_block), (int32_t) cells.size()
            };
            ck(cudaMemcpy(d_ids.ptr, cells.data(), cells.size() * 4, cudaMemcpyHostToDevice), "thrash ids");
            ck(cudaMemcpy(d_steps.ptr, h_st, sizeof h_st, cudaMemcpyHostToDevice), "thrash steps");
            k::kv_stream_resolve(fix.map, fix.attn_pools(), fix.host_pools(), k::kKvInt8,
                                 d_ids.ptr, d_steps.ptr, 1, cap, s, nullptr);
            ck(cudaDeviceSynchronize(), "thrash sync");
        };

        // 1. Warmup: load all 16 Sink + 128 Recent blocks into VRAM
        run_query(hot_cells);
        if (!fix.verify_blocks(hot_blocks, pin ? "thrash warmup pin=1" : "thrash warmup pin=0")) return;

        // 2. Heavy middle-block random thrashing: 20 rounds x 400 random blocks in [16, 3968) (~8x pool turnover)
        std::mt19937 rng(20261210u);
        std::uniform_int_distribution<int32_t> mid_dist(sink_end, recent_lo - 1);
        for (int r = 0; r < 20; ++r) {
            std::set<int32_t> mid;
            while ((int) mid.size() < 400) mid.insert(mid_dist(rng));
            run_query(make_sorted_cells(mid, (int) s.page_size));
        }

        // Check residency of Sink + Recent right after thrashing (before re-access)
        std::vector<int32_t> pt((size_t) n_blocks);
        ck(cudaMemcpy(pt.data(), fix.page_table.ptr, (size_t) n_blocks * 4, cudaMemcpyDeviceToHost), "thrash pt");
        int sink_res = 0, recent_res = 0;
        for (int32_t b = 0; b < sink_end; ++b) sink_res += pt[(size_t) b] >= 0 ? 1 : 0;
        for (int32_t b = recent_lo; b < (int32_t) n_blocks; ++b) recent_res += pt[(size_t) b] >= 0 ? 1 : 0;

        // 3. Re-access all 144 Sink + Recent blocks and count re-misses
        const k::KvStreamCounters before = k::kv_stream_counters(fix.map);
        run_query(hot_cells);
        const k::KvStreamCounters after = k::kv_stream_counters(fix.map);
        const uint64_t remisses = after.misses - before.misses;
        if (pin == 0) pin0_remisses = remisses;
        else pin1_remisses = remisses;

        std::printf("  thrash pin=%d: after 20x400 mid-block thrash -> sink %d/%d resident, recent %d/%d resident, "
                    "re-misses=%llu, overflow=%d\n",
                    pin, sink_res, sink_end, recent_res, 128, (unsigned long long) remisses, (int) after.overflow);

        if (after.overflow) fail_msg("overflow during thrashing");
        if (!fix.verify_blocks(hot_blocks, pin ? "thrash post pin=1" : "thrash post pin=0")) return;
        if (pin == 1) {
            if (sink_res != sink_end || recent_res != 128 || remisses != 0)
                fail_msg("kv_pin=1 did not keep 100% of Sink+Recent resident with 0 re-misses");
            // 4. Anti-starvation fallback check: request 960 distinct middle blocks in one call (> n_slots - 144 = 880)
            std::set<int32_t> huge_mid;
            for (int32_t b = sink_end; b < sink_end + 960; ++b) huge_mid.insert(b);
            run_query(make_sorted_cells(huge_mid, (int) s.page_size));
            const k::KvStreamCounters fb = k::kv_stream_counters(fix.map);
            std::printf("  thrash pin=1 fallback (960 blocks > 1024-144): overflow=%d\n", (int) fb.overflow);
            if (fb.overflow) fail_msg("kv_pin=1 overflowed instead of falling back when unpinned slots exhausted");
            fix.verify_blocks(huge_mid, "thrash fallback pin=1");
        }
    }
    if (pin0_remisses == 0 || pin1_remisses != 0)
        fail_msg("expected kv_pin=0 to evict hot blocks (remisses > 0) and kv_pin=1 to have 0 re-misses");
}

void test_ring_table_32bit() {
    const int64_t n_blocks = 5000, n_slots = 1024;
    DevBuf<int32_t> d_pt((size_t) n_blocks);
    k::kv_ring_table(d_pt.ptr, n_blocks, n_slots, nullptr);
    ck(cudaDeviceSynchronize(), "ring sync");
    std::vector<int32_t> h_pt((size_t) n_blocks);
    ck(cudaMemcpy(h_pt.data(), d_pt.ptr, (size_t) n_blocks * 4, cudaMemcpyDeviceToHost), "ring d2h");
    for (int64_t b = 0; b < n_blocks; ++b) {
        if (h_pt[(size_t) b] != (int32_t) (b % n_slots)) {
            fail_msg("kv_ring_table mismatch");
            break;
        }
    }
    std::printf("  ring_table (5000 blocks, 1024 slots): ok\n");
}

}  // namespace

int main() {
    std::printf("kv_stream_resolve_test: multi-format resolve/seg + CLOCK pinning + ring\n");
    test_single_slot_formats();
    test_multi_slot_segments();
    test_clock_pinning_thrash();
    test_ring_table_32bit();
    // Restore default flag
    basalt::core::diagnostics().exp.erase("kv_pin");
    std::printf(g_fail ? "FAIL (%d)\n" : "PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
