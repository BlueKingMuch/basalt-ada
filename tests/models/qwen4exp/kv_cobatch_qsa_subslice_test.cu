// tests/models/qwen4exp/kv_cobatch_qsa_subslice_test.cu - unit test for B6.1 overflow-free QSA sub-wave
// micro-slicing across c = 64 independent >= 8K-context sequences sharing one Tier-1 CLOCK pool:
//   * both kFlash (G=12, 24 Q heads) and kA3b (G=8, 16 Q heads, tensor-core verify_attn) shapes,
//   * both INT8 (kv_mode=1) and K8V5 (kv_mode=7, rot_out=true) formats,
//   * both 64 x 1-row co-batched segments AND 16 x 4-row multi-row segments straddling sub-wave boundaries,
//   * both eager stream launch AND captured CUDA graph replay,
//   * checks bit-exact parity (0.0 max_abs_diff, memcmp == 0 on attn, attn_gated, and xq) vs solo execution
//     and guarantees kv_stream overflow == 0.
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;
namespace q4 = basalt::models::qwen4exp;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void fail(const char* what) {
    ++g_fail;
    std::fprintf(stderr, "  FAIL: %s\n", what);
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t n = 0;
    DevBuf() = default;
    explicit DevBuf(size_t count) : n(count) {
        if (count > 0) {
            ck(cudaMalloc(&ptr, count * sizeof(T)), "cudaMalloc");
            ck(cudaMemset(ptr, 0, count * sizeof(T)), "cudaMemset");
        }
    }
    ~DevBuf() { if (ptr) cudaFree(ptr); }
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), n(o.n) { o.ptr = nullptr; o.n = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            if (ptr) cudaFree(ptr);
            ptr = o.ptr; n = o.n;
            o.ptr = nullptr; o.n = 0;
        }
        return *this;
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

template <typename T>
struct PinnedMapped {
    T* host = nullptr;
    T* dev = nullptr;
    size_t n = 0;
    PinnedMapped() = default;
    explicit PinnedMapped(size_t count) : n(count) {
        if (count > 0) {
            ck(cudaHostAlloc((void**) &host, count * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
            std::memset(host, 0, count * sizeof(T));
            ck(cudaHostGetDevicePointer((void**) &dev, host, 0), "cudaHostGetDevicePointer");
        }
    }
    ~PinnedMapped() { if (host) cudaFreeHost(host); }
    PinnedMapped(PinnedMapped&& o) noexcept : host(o.host), dev(o.dev), n(o.n) { o.host = nullptr; o.dev = nullptr; o.n = 0; }
    PinnedMapped& operator=(PinnedMapped&& o) noexcept {
        if (this != &o) {
            if (host) cudaFreeHost(host);
            host = o.host; dev = o.dev; n = o.n;
            o.host = nullptr; o.dev = nullptr; o.n = 0;
        }
        return *this;
    }
    PinnedMapped(const PinnedMapped&) = delete;
    PinnedMapped& operator=(const PinnedMapped&) = delete;
};

void fill_int8_host(int8_t* kq, int8_t* vq, uint16_t* ks, uint16_t* vs, int64_t n_blocks, const k::QsaShapes& s,
                    uint32_t seed) {
    std::mt19937 rng(seed);
    const int64_t rows = n_blocks * s.n_head_kv * s.page_size;
    const int64_t nsc = s.head_dim / k::KV_Q8_GROUP;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t d = 0; d < s.head_dim; ++d) {
            kq[r * s.head_dim + d] = (int8_t) ((int) (rng() % 201) - 100);
            vq[r * s.head_dim + d] = (int8_t) ((int) (rng() % 201) - 100);
        }
        for (int64_t g = 0; g < nsc; ++g) {
            const float sk = 0.005f + 0.0005f * (float) (rng() % 40);
            const float sv = 0.005f + 0.0005f * (float) (rng() % 40);
            ks[r * nsc + g] = __half_as_ushort(__float2half(sk));
            vs[r * nsc + g] = __half_as_ushort(__float2half(sv));
        }
    }
}

void fill_k8v5_host(uint8_t* k80, uint8_t* v51, int64_t n_blocks, const k::QsaShapes& s, uint32_t seed) {
    std::mt19937 rng(seed);
    const int64_t rows = n_blocks * s.n_head_kv * s.page_size;
    const int64_t nb = s.head_dim / k::K8V5_BLOCK;
    auto* kb = reinterpret_cast<k::block_q8_0_kv*>(k80);
    auto* vb = reinterpret_cast<k::block_q5_1_kv*>(v51);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            k::block_q8_0_kv& bk = kb[r * nb + b];
            bk.d = __half_as_ushort(__float2half(0.006f + 0.0004f * (float) (rng() % 30)));
            for (int i = 0; i < k::K8V5_BLOCK; ++i) bk.qs[i] = (int8_t) ((int) (rng() % 201) - 100);

            k::block_q5_1_kv& bv = vb[r * nb + b];
            bv.d = __half_as_ushort(__float2half(0.01f + 0.0005f * (float) (rng() % 25)));
            bv.m = __half_as_ushort(__float2half(-0.15f + 0.01f * (float) (rng() % 31)));
            for (int i = 0; i < 4; ++i) bv.qh[i] = (uint8_t) (rng() & 0xffu);
            for (int i = 0; i < k::K8V5_BLOCK / 2; ++i) bv.qs[i] = (uint8_t) (rng() & 0xffu);
        }
    }
}

bool run_case(const char* label, int shape_idx, int kv_fmt, int n_seqs, int seg_len, bool use_graph, bool elastic = false) {
    q4::active_shape_index_ref() = shape_idx;
    const q4::Shape& sh = q4::kShapes[shape_idx];
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = sh.heads;
    s.n_head_kv = 2;
    s.head_dim = 256;
    s.page_size = 4;
    s.idx_top_k = 2048;

    const int n_rows = n_seqs * seg_len;
    const int64_t ctx_cells = 8192;
    const int64_t n_blocks = ctx_cells / s.page_size;   // 2048 blocks per sequence
    const int64_t cap = 2048;
    // Shared Tier-1 CLOCK pool intentionally much smaller than 64 * 512 = 32768 blocks so sub-slicing is mandatory.
    const int64_t n_slots = 4096;
    const int max_blocks_per_row = (int) ((std::max<int64_t>(s.idx_top_k, cap) + s.page_size - 1) / s.page_size) + 2;
    const int sub_w = elastic ? 1 : std::max(1, (int) ((n_slots - 256) / max_blocks_per_row));

    const bool is_k8v5 = (kv_fmt == k::kKvK8V5);
    const bool is_f16 = kv_fmt == k::kKvF16;
    const bool has_scales = !is_k8v5 && !is_f16;
    const int seg_kv_mode = is_k8v5 ? 7 : is_f16 ? 0 : 1;
    const bool rot_out = is_k8v5;

    const int64_t rows_per_blk = s.n_head_kv * s.page_size;
    const size_t blk_k_bytes = is_k8v5 ? (size_t) rows_per_blk * (size_t) k::kv_k8v5_key_bytes_per_head(s.head_dim)
                                       : (size_t) rows_per_blk * (size_t) s.head_dim * (is_f16 ? 2 : 1);
    const size_t blk_v_bytes = is_k8v5 ? (size_t) rows_per_blk * (size_t) k::kv_k8v5_value_bytes_per_head(s.head_dim)
                                       : (size_t) rows_per_blk * (size_t) s.head_dim * (is_f16 ? 2 : 1);
    const size_t blk_sc_bytes = !has_scales ? 0 : (size_t) rows_per_blk * (size_t) (s.head_dim / k::KV_Q8_GROUP) * 2;

    // Shared physical Tier-1 VRAM K/V pool + shared CLOCK residency arrays.
    DevBuf<uint8_t> pool_k(elastic ? 0 : (size_t) n_slots * blk_k_bytes);
    DevBuf<uint8_t> pool_v(elastic ? 0 : (size_t) n_slots * blk_v_bytes);
    DevBuf<uint8_t> pool_ks(elastic || !has_scales ? 0 : (size_t) n_slots * blk_sc_bytes);
    DevBuf<uint8_t> pool_vs(elastic || !has_scales ? 0 : (size_t) n_slots * blk_sc_bytes);
    basalt::core::KvArena arena;
    std::string err;
    if (elastic) {
        std::vector<uint64_t> bytes = {blk_k_bytes, blk_v_bytes};
        if (has_scales) bytes.insert(bytes.end(), {blk_sc_bytes, blk_sc_bytes});
        if (!arena.open(bytes, n_slots, 1, err)) {
            fail(err.c_str());
            return false;
        }
        // Separate the floor backing from the tail so the resize releases physical pages.
        if (!arena.map(max_blocks_per_row, err) || !arena.map(n_slots, err)) {
            fail(err.c_str());
            return false;
        }
    }

    DevBuf<int32_t> slot_block((size_t) n_slots);
    DevBuf<int32_t> slot_owner((size_t) n_slots);
    DevBuf<int32_t> slot_stamp((size_t) n_slots);
    DevBuf<int32_t> slot_ref(elastic ? 0 : (size_t) n_slots);
    DevBuf<int32_t> miss_block((size_t) n_slots);
    DevBuf<int32_t> miss_slot((size_t) n_slots);
    DevBuf<int32_t> miss_owner((size_t) n_slots);
    DevBuf<int32_t> ctl(k::kKvCtlInts);
    DevBuf<int32_t> small_block(elastic ? max_blocks_per_row : 0);
    DevBuf<int32_t> small_slot(elastic ? max_blocks_per_row : 0);
    DevBuf<int32_t> small_owner(elastic ? max_blocks_per_row : 0);

    std::vector<DevBuf<int32_t>> owner_pts;
    std::vector<int32_t*> h_owner_pts((size_t) k::kKvStreamMaxOwners, nullptr);
    std::vector<PinnedMapped<uint8_t>> host_k, host_v, host_ks, host_vs;
    owner_pts.reserve((size_t) n_seqs);
    host_k.reserve((size_t) n_seqs);
    host_v.reserve((size_t) n_seqs);
    host_ks.reserve((size_t) n_seqs);
    host_vs.reserve((size_t) n_seqs);

    for (int ow = 0; ow < n_seqs; ++ow) {
        owner_pts.emplace_back((size_t) n_blocks);
        h_owner_pts[(size_t) ow] = owner_pts.back().ptr;
        host_k.emplace_back((size_t) n_blocks * blk_k_bytes);
        host_v.emplace_back((size_t) n_blocks * blk_v_bytes);
        if (is_k8v5) {
            host_ks.emplace_back(0);
            host_vs.emplace_back(0);
            fill_k8v5_host(host_k.back().host, host_v.back().host, n_blocks, s, 0x10000u + (uint32_t) ow * 7919u);
        } else if (is_f16) {
            host_ks.emplace_back(0);
            host_vs.emplace_back(0);
            std::mt19937 rng((uint32_t) ow);
            for (auto* pool : {host_k.back().host, host_v.back().host})
                for (size_t x = 0; x < (size_t) n_blocks * blk_k_bytes / 2; ++x)
                    reinterpret_cast<uint16_t*>(pool)[x] = __half_as_ushort(__float2half((int) (rng() % 101) / 100.0f));
        } else {
            host_ks.emplace_back((size_t) n_blocks * blk_sc_bytes);
            host_vs.emplace_back((size_t) n_blocks * blk_sc_bytes);
            fill_int8_host(reinterpret_cast<int8_t*>(host_k.back().host), reinterpret_cast<int8_t*>(host_v.back().host),
                           reinterpret_cast<uint16_t*>(host_ks.back().host), reinterpret_cast<uint16_t*>(host_vs.back().host),
                           n_blocks, s, 0x20000u + (uint32_t) ow * 7919u);
        }
    }
    DevBuf<int32_t*> d_owner_pts((size_t) k::kKvStreamMaxOwners);
    ck(cudaMemcpy(d_owner_pts.ptr, h_owner_pts.data(), (size_t) k::kKvStreamMaxOwners * sizeof(int32_t*),
                  cudaMemcpyHostToDevice), "upload owner_pts");

    auto make_map = [&](int ow) {
        k::KvStreamMap m{};
        m.page_table = owner_pts[(size_t) ow].ptr;
        m.slot_block = slot_block.ptr;
        m.slot_owner = slot_owner.ptr;
        m.slot_stamp = slot_stamp.ptr;
        m.slot_ref = slot_ref.ptr;
        m.ctl = ctl.ptr;
        m.miss_block = miss_block.ptr;
        m.miss_slot = miss_slot.ptr;
        m.miss_owner = miss_owner.ptr;
        m.owner_page_tables = d_owner_pts.ptr;
        m.n_blocks = n_blocks;
        m.n_slots = n_slots;
        m.owner_id = ow;
        m.max_owners = n_seqs;
        return m;
    };

    std::vector<k::QsaSegSlot> h_slots((size_t) n_seqs);
    for (int ow = 0; ow < n_seqs; ++ow) {
        k::QsaSegSlot& sl = h_slots[(size_t) ow];
        if (is_k8v5) {
            sl.k_q80 = elastic ? arena.array(0) : pool_k.ptr;
            sl.v_q51 = elastic ? arena.array(1) : pool_v.ptr;
            sl.host.k_q80 = host_k[(size_t) ow].dev;
            sl.host.v_q51 = host_v[(size_t) ow].dev;
        } else if (is_f16) {
            sl.k_pool = reinterpret_cast<uint16_t*>(elastic ? arena.array(0) : pool_k.ptr);
            sl.v_pool = reinterpret_cast<uint16_t*>(elastic ? arena.array(1) : pool_v.ptr);
            sl.host.k_pool = reinterpret_cast<uint16_t*>(host_k[(size_t) ow].dev);
            sl.host.v_pool = reinterpret_cast<uint16_t*>(host_v[(size_t) ow].dev);
        } else {
            sl.k_q = reinterpret_cast<int8_t*>(elastic ? arena.array(0) : pool_k.ptr);
            sl.v_q = reinterpret_cast<int8_t*>(elastic ? arena.array(1) : pool_v.ptr);
            sl.k_scale = reinterpret_cast<uint16_t*>(elastic ? arena.array(2) : pool_ks.ptr);
            sl.v_scale = reinterpret_cast<uint16_t*>(elastic ? arena.array(3) : pool_vs.ptr);
            sl.host.k_q = reinterpret_cast<int8_t*>(host_k[(size_t) ow].dev);
            sl.host.v_q = reinterpret_cast<int8_t*>(host_v[(size_t) ow].dev);
            sl.host.k_scale = reinterpret_cast<uint16_t*>(host_ks[(size_t) ow].dev);
            sl.host.v_scale = reinterpret_cast<uint16_t*>(host_vs[(size_t) ow].dev);
        }
        sl.page_table = owner_pts[(size_t) ow].ptr;
        sl.map = make_map(ow);
        if (elastic) {
            sl.map.miss_capacity = max_blocks_per_row;
            sl.map.miss_block = small_block.ptr;
            sl.map.miss_slot = small_slot.ptr;
            sl.map.miss_owner = small_owner.ptr;
        }
        sl.max_cells = (int32_t) ctx_cells;
    }

    std::vector<k::QsaSeg> h_rows((size_t) n_rows), h_segs((size_t) n_rows);
    for (int r = 0; r < n_rows; ++r) h_segs[(size_t) r] = k::QsaSeg{-1, 0, 0, 0};
    for (int ow = 0; ow < n_seqs; ++ow) {
        const int first = ow * seg_len;
        h_segs[(size_t) ow] = k::QsaSeg{ow, first, seg_len, 0};
        for (int j = 0; j < seg_len; ++j) h_rows[(size_t) (first + j)] = k::QsaSeg{ow, first, seg_len, 0};
    }

    DevBuf<k::QsaSegSlot> d_slots((size_t) n_seqs);
    DevBuf<k::QsaSeg> d_rows((size_t) n_rows), d_segs((size_t) n_rows);
    ck(cudaMemcpy(d_slots.ptr, h_slots.data(), h_slots.size() * sizeof(k::QsaSegSlot), cudaMemcpyHostToDevice), "d_slots");
    ck(cudaMemcpy(d_rows.ptr, h_rows.data(), h_rows.size() * sizeof(k::QsaSeg), cudaMemcpyHostToDevice), "d_rows");
    ck(cudaMemcpy(d_segs.ptr, h_segs.data(), h_segs.size() * sizeof(k::QsaSeg), cudaMemcpyHostToDevice), "d_segs");

    // Generate deterministic queries, gate inputs, steps, and 2048 selected cells per row (512 distinct blocks each).
    std::mt19937 rng(0xB6100u + (uint32_t) shape_idx * 97u + (uint32_t) kv_fmt * 31u + (uint32_t) seg_len);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> h_q((size_t) n_rows * (size_t) s.n_head * (size_t) s.head_dim);
    std::vector<float> h_qfull((size_t) n_rows * (size_t) s.n_head * 2 * (size_t) s.head_dim);
    for (float& x : h_q) x = dist(rng);
    for (float& x : h_qfull) x = dist(rng);

    std::vector<int32_t> h_ids((size_t) n_rows * (size_t) cap, 0);
    std::vector<int32_t> h_steps((size_t) n_rows * k::kStepCount, 0);
    std::vector<int32_t> all_blks((size_t) n_blocks);
    for (int64_t b = 0; b < n_blocks; ++b) all_blks[(size_t) b] = (int32_t) b;

    for (int ow = 0; ow < n_seqs; ++ow) {
        // Test both sparse selection (n_kv = 8192, width = 2048) and short whole-prefix (n_kv = 1024, width = 1024)
        // on every 8th sequence so verify_attn exercises both all_prefix and sparse branches across sub-wave seams.
        const bool whole_prefix = (ow % 8 == 3);
        const int32_t base_nkv = whole_prefix ? 1024 : (int32_t) ctx_cells;
        for (int j = 0; j < seg_len; ++j) {
            const int r = ow * seg_len + j;
            const int32_t n_kv = whole_prefix ? (base_nkv - seg_len + 1 + j) : base_nkv;
            const int32_t width = whole_prefix ? n_kv : (int32_t) cap;
            h_steps[(size_t) r * k::kStepCount + k::kStepPos] = n_kv - 1;
            h_steps[(size_t) r * k::kStepCount + k::kStepNKv] = n_kv;
            h_steps[(size_t) r * k::kStepCount + k::kStepNBid] = n_kv / (int32_t) s.page_size;
            h_steps[(size_t) r * k::kStepCount + k::kStepWidth] = width;
            int32_t* row_ids = h_ids.data() + (size_t) r * (size_t) cap;
            if (whole_prefix) {
                for (int i = 0; i < width; ++i) row_ids[i] = i;
            } else {
                // Pick 512 distinct blocks in ascending order (each block contributes 4 contiguous cells -> 2048 cells).
                std::shuffle(all_blks.begin(), all_blks.end(), rng);
                std::vector<int32_t> pick(all_blks.begin(), all_blks.begin() + 512);
                std::sort(pick.begin(), pick.end());
                for (int bi = 0; bi < 512; ++bi) {
                    const int32_t c0 = pick[(size_t) bi] * (int32_t) s.page_size;
                    for (int off = 0; off < (int) s.page_size; ++off) row_ids[bi * (int) s.page_size + off] = c0 + off;
                }
            }
        }
    }

    DevBuf<float> d_q(h_q.size()), d_qfull(h_qfull.size());
    DevBuf<int32_t> d_ids(h_ids.size()), d_steps(h_steps.size());
    ck(cudaMemcpy(d_q.ptr, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "d_q");
    ck(cudaMemcpy(d_qfull.ptr, h_qfull.data(), h_qfull.size() * sizeof(float), cudaMemcpyHostToDevice), "d_qfull");
    ck(cudaMemcpy(d_ids.ptr, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "d_ids");
    ck(cudaMemcpy(d_steps.ptr, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "d_steps");

    const size_t scratch_per_row = (size_t) k::qsa_decode_attn_scratch_floats(cap, s);
    const size_t attn_elems = (size_t) n_rows * (size_t) s.n_head * (size_t) s.head_dim;
    const size_t xq_bytes = (size_t) k::native_q8_1_bytes((int) (s.n_head * s.head_dim), n_rows);

    DevBuf<float> d_scratch((size_t) n_rows * scratch_per_row);
    DevBuf<float> d_attn_ref(attn_elems), d_gated_ref(attn_elems);
    DevBuf<uint8_t> d_xq_ref(xq_bytes);
    DevBuf<float> d_attn_bat(attn_elems), d_gated_bat(attn_elems);
    DevBuf<uint8_t> d_xq_bat(xq_bytes);

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");

    auto reset_all_owners = [&]() {
        k::kv_stream_reset_all(make_map(0), stream);
        for (int ow = 1; ow < n_seqs; ++ow) k::kv_stream_reset_owner(make_map(ow), stream);
        ck(cudaStreamSynchronize(stream), "reset sync");
    };

    // 1. Solo reference: resolve + attend each sequence independently (always fits in n_slots = 4096).
    reset_all_owners();
    const size_t q_row = (size_t) s.n_head * (size_t) s.head_dim;
    const size_t qf_row = q_row * 2;
    const size_t xq_row = (size_t) k::native_q8_1_bytes((int) (s.n_head * s.head_dim), 1);
    for (int ow = 0; ow < n_seqs; ++ow) {
        const int r0 = ow * seg_len;
        const k::KvStreamMap m = make_map(ow);
        const k::QsaAttnPools pools = h_slots[(size_t) ow].pools();
        const k::KvHostPools host = h_slots[(size_t) ow].host;
        k::kv_stream_resolve(m, pools, host, kv_fmt, d_ids.ptr + (size_t) r0 * (size_t) cap,
                             d_steps.ptr + (size_t) r0 * k::kStepCount, seg_len, cap, s, stream);
        k::qsa_dec_attn(d_q.ptr + (size_t) r0 * q_row, pools, d_ids.ptr + (size_t) r0 * (size_t) cap,
                        d_steps.ptr + (size_t) r0 * k::kStepCount, cap, s, d_scratch.ptr,
                        d_attn_ref.ptr + (size_t) r0 * q_row, seg_len, stream,
                        d_qfull.ptr + (size_t) r0 * qf_row, d_gated_ref.ptr + (size_t) r0 * q_row,
                        d_xq_ref.ptr + (size_t) r0 * xq_row, nullptr, rot_out);
    }
    ck(cudaStreamSynchronize(stream), "solo ref sync");
    const k::KvStreamCounters ref_c = k::kv_stream_counters(make_map(0));
    if (ref_c.overflow) {
        fail("solo reference unexpectedly overflowed");
        cudaStreamDestroy(stream);
        return false;
    }

    // 2. Co-batched sub-wave micro-slicing across all 64 rows (eager or captured CUDA graph).
    reset_all_owners();
    const k::QsaSegTable seg_tab{d_slots.ptr, d_rows.ptr, d_segs.ptr, n_rows, n_rows};
    auto record_subsliced = [&](cudaStream_t st) {
        for (int r0 = 0; r0 < n_rows; r0 += sub_w) {
            const int sub_n = std::min(sub_w, n_rows - r0);
            k::kv_stream_resolve_seg(seg_tab, d_ids.ptr, d_steps.ptr, cap, s, st, r0, sub_n);
            k::qsa_dec_attn_seg(d_q.ptr, seg_tab, seg_kv_mode, d_ids.ptr, d_steps.ptr, cap, s, d_scratch.ptr,
                                d_attn_bat.ptr, sub_n, st, d_qfull.ptr, d_gated_bat.ptr, d_xq_bat.ptr, rot_out, r0);
        }
    };

    if (use_graph) {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
        record_subsliced(stream);
        ck(cudaStreamEndCapture(stream, &gr), "end capture");
        ck(cudaGraphInstantiate(&exec, gr, 0), "graph instantiate");
        cudaGraphDestroy(gr);
        // Every replay uses the same graph executable and must match the independent reference.
        const uint64_t full_bytes = arena.mapped_bytes();
        auto check_replay = [&] {
            auto equal = [&](const auto* ref, const auto* batch, size_t count) {
                std::vector<uint8_t> a(count), b(count);
                ck(cudaMemcpy(a.data(), ref, count, cudaMemcpyDeviceToHost), "reference result");
                ck(cudaMemcpy(b.data(), batch, count, cudaMemcpyDeviceToHost), "replay result");
                return a == b;
            };
            ck(cudaGraphLaunch(exec, stream), "graph launch");
            ck(cudaStreamSynchronize(stream), "graph sync");
            if (elastic && (!equal(d_attn_ref.ptr, d_attn_bat.ptr, attn_elems * sizeof(float)) ||
                            !equal(d_gated_ref.ptr, d_gated_bat.ptr, attn_elems * sizeof(float)) ||
                            !equal(d_xq_ref.ptr, d_xq_bat.ptr, xq_bytes)))
                fail("elastic graph replay differs from solo reference");
        };
        check_replay();
        if (elastic) {
            k::kv_stream_shrink_pool(make_map(0), max_blocks_per_row, stream);
            ck(cudaStreamSynchronize(stream), "shrink before unmapping");
            if (!arena.unmap(max_blocks_per_row, err) || arena.mapped_bytes() >= full_bytes) fail("pool did not unmap");
            check_replay();
            if (!arena.map(n_slots, err) || arena.mapped_bytes() != full_bytes) fail("pool did not remap");
            k::kv_stream_shrink_pool(make_map(0), (int32_t) n_slots, stream);
        }
        check_replay();
        cudaGraphExecDestroy(exec);
    } else {
        record_subsliced(stream);
        ck(cudaStreamSynchronize(stream), "eager batch sync");
    }

    const k::KvStreamCounters bat_c = k::kv_stream_counters(make_map(0));
    if (bat_c.overflow) {
        std::fprintf(stderr, "  FAIL [%s]: kv_stream overflow occurred (calls=%llu misses=%llu lookups=%llu)\n", label,
                     (unsigned long long) bat_c.calls, (unsigned long long) bat_c.misses,
                     (unsigned long long) bat_c.lookups);
        ++g_fail;
        cudaStreamDestroy(stream);
        return false;
    }

    std::vector<float> h_attn_ref(attn_elems), h_attn_bat(attn_elems);
    std::vector<float> h_gated_ref(attn_elems), h_gated_bat(attn_elems);
    std::vector<uint8_t> h_xq_ref(xq_bytes), h_xq_bat(xq_bytes);
    ck(cudaMemcpy(h_attn_ref.data(), d_attn_ref.ptr, attn_elems * sizeof(float), cudaMemcpyDeviceToHost), "D2H attn ref");
    ck(cudaMemcpy(h_attn_bat.data(), d_attn_bat.ptr, attn_elems * sizeof(float), cudaMemcpyDeviceToHost), "D2H attn bat");
    ck(cudaMemcpy(h_gated_ref.data(), d_gated_ref.ptr, attn_elems * sizeof(float), cudaMemcpyDeviceToHost), "D2H gated ref");
    ck(cudaMemcpy(h_gated_bat.data(), d_gated_bat.ptr, attn_elems * sizeof(float), cudaMemcpyDeviceToHost), "D2H gated bat");
    ck(cudaMemcpy(h_xq_ref.data(), d_xq_ref.ptr, xq_bytes, cudaMemcpyDeviceToHost), "D2H xq ref");
    ck(cudaMemcpy(h_xq_bat.data(), d_xq_bat.ptr, xq_bytes, cudaMemcpyDeviceToHost), "D2H xq bat");

    float max_diff_attn = 0.0f, max_diff_gated = 0.0f;
    size_t bad_bits = 0;
    for (size_t i = 0; i < attn_elems; ++i) {
        if (!std::isfinite(h_attn_ref[i]) || !std::isfinite(h_attn_bat[i])) {
            ++bad_bits;
            break;
        }
        max_diff_attn = std::max(max_diff_attn, std::fabs(h_attn_ref[i] - h_attn_bat[i]));
        max_diff_gated = std::max(max_diff_gated, std::fabs(h_gated_ref[i] - h_gated_bat[i]));
        if (std::memcmp(&h_attn_ref[i], &h_attn_bat[i], sizeof(float)) != 0) ++bad_bits;
        if (std::memcmp(&h_gated_ref[i], &h_gated_bat[i], sizeof(float)) != 0) ++bad_bits;
    }
    const bool xq_exact = (std::memcmp(h_xq_ref.data(), h_xq_bat.data(), xq_bytes) == 0);
    const int n_waves = (n_rows + sub_w - 1) / sub_w;

    std::printf("  [%s] rows=%d (%d segs x %d) sub_w=%d waves=%d graph=%d: overflow=%d calls=%llu misses=%llu "
                "max_diff_attn=%.1e max_diff_gated=%.1e bad_bits=%zu xq_exact=%d\n",
                label, n_rows, n_seqs, seg_len, sub_w, n_waves, use_graph ? 1 : 0, bat_c.overflow ? 1 : 0,
                (unsigned long long) bat_c.calls, (unsigned long long) bat_c.misses, (double) max_diff_attn,
                (double) max_diff_gated, bad_bits, xq_exact ? 1 : 0);

    if (max_diff_attn != 0.0f || max_diff_gated != 0.0f || bad_bits != 0 || !xq_exact) {
        fail(label);
        cudaStreamDestroy(stream);
        return false;
    }

    cudaStreamDestroy(stream);
    return true;
}

}  // namespace

int main(int argc, char**) {
    if (argc > 1) {
        if (!basalt::core::vmm::supported()) return 77;
        run_case("elastic kFlash FP16", q4::kFlashShape, k::kKvF16, 8, 1, true, true);
        run_case("elastic kFlash INT8", q4::kFlashShape, k::kKvInt8, 24, 1, true, true);
        run_case("elastic kA3b K8V5", q4::kA3bShape, k::kKvK8V5, 6, 4, true, true);
        return g_fail == 0 ? 0 : 1;
    }
    std::printf("kv_cobatch_qsa_subslice_test: testing c=64 overflow-free QSA micro-slicing\n");
    run_case("kFlash int8 64x1 eager", q4::kFlashShape, k::kKvInt8, 64, 1, false);
    run_case("kFlash int8 64x1 graph", q4::kFlashShape, k::kKvInt8, 64, 1, true);
    run_case("kFlash k8v5 64x1 graph", q4::kFlashShape, k::kKvK8V5, 64, 1, true);
    run_case("kFlash int8 16x4 straddle graph", q4::kFlashShape, k::kKvInt8, 16, 4, true);
    run_case("kA3b int8 64x1 graph", q4::kA3bShape, k::kKvInt8, 64, 1, true);
    run_case("kA3b k8v5 64x1 graph", q4::kA3bShape, k::kKvK8V5, 64, 1, true);
    run_case("kA3b k8v5 16x4 straddle graph", q4::kA3bShape, k::kKvK8V5, 16, 4, true);
    if (g_fail != 0) {
        std::fprintf(stderr, "kv_cobatch_qsa_subslice_test: FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("kv_cobatch_qsa_subslice_test: ALL PASSED\n");
    return 0;
}
