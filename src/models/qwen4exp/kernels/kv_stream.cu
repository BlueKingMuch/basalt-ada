// src/models/qwen4exp/kernels/kv_stream.cu - see include/basalt/models/qwen4exp/kernels/kv_stream.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "kv_stream: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int RT = 1024;   // the resolve block
constexpr int kKvPinSinkCells = 64;     // default Sink window pinned in CLOCK (16 blocks at page_size=4)
constexpr int kKvPinRecentCells = 512;  // default Recent window pinned in CLOCK (128 blocks at page_size=4)
constexpr int kKvK8V4 = 4;              // internal format tag for hybrid K8V4 in runs_of / runs_of_slot

void kv_pin_blocks(const QsaShapes& s, int& sink_blocks, int& recent_blocks) {
    if (basalt::core::exp_flag("kv_pin", 1.0) == 0.0 || s.page_size <= 0) {
        sink_blocks = 0;
        recent_blocks = 0;
        return;
    }
    sink_blocks = (int) ((kKvPinSinkCells + s.page_size - 1) / s.page_size);
    recent_blocks = (int) ((kKvPinRecentCells + s.page_size - 1) / s.page_size);
}

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

__host__ __device__ __forceinline__ int kv_q4_head_bytes_hd(int head_dim) {
    return (head_dim / QK4_0) * (int) sizeof(block_q4_0);
}

// Unified pool-run builder for every supported KV format (host and device callers).
__host__ __device__ __forceinline__ Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                                                 const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    if (fmt == kKvK8V5) {
        r.src[0] = (const uint8_t*) host.k_q80; r.dst[0] = (uint8_t*) slots.k_q80;
        r.len[0] = rows * (int) kv8_key_bytes((uint64_t) s.head_dim);
        r.src[1] = (const uint8_t*) host.v_q51; r.dst[1] = (uint8_t*) slots.v_q51;
        r.len[1] = rows * (int) kv8_value_bytes((uint64_t) s.head_dim);
        r.n = 2;
    } else if (fmt == kKvK8V4) {
        const int codes = rows * (int) s.head_dim;
        const int scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        const int q4 = rows * kv_q4_head_bytes_hd((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.k_scale; r.dst[1] = (uint8_t*) slots.k_scale; r.len[1] = scales;
        r.src[2] = (const uint8_t*) host.v_q4;    r.dst[2] = (uint8_t*) slots.v_q4;    r.len[2] = q4;
        r.n = 3;
    } else if (fmt == kKvQ4) {
        const int bytes = rows * kv_q4_head_bytes_hd((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvInt8) {
        const int codes = rows * (int) s.head_dim;
        const int scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
        r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
        r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
        r.n = 4;
    } else {
        const int bytes = rows * (int) s.head_dim * 2;
        r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

__host__ __device__ __forceinline__ Runs runs_of_slot(const QsaSegSlot& sl, const QsaShapes& s) {
    const int fmt = sl.k_q80 != nullptr                       ? kKvK8V5
                  : (sl.k_q != nullptr && sl.v_q4 != nullptr) ? kKvK8V4
                  : sl.k_q4 != nullptr                        ? kKvQ4
                  : sl.k_q != nullptr                         ? kKvInt8
                                                              : kKvF16;
    return runs_of(sl.pools(), sl.host, fmt, s);
}

// Block-wide exclusive prefix sum of a boolean predicate across RT = 1024 threads (32 warps); `total` is the block sum.
// Uses inline PTX vote.sync.ballot + a single-thread 32-element SMEM scan (no shfl.sync/bar.warp.sync -> 0 SASS CALLs).
__device__ __forceinline__ int block_scan_bool(bool cand, int* warp_sums, int& total) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t w = threadIdx.x >> 5;
    uint32_t mask;
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.s32 p, %1, 0;\n\t"
        "vote.sync.ballot.b32 %0, p, 0xffffffff;\n\t"
        "}"
        : "=r"(mask) : "r"(cand ? 1 : 0));
    const int excl_warp = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0u) warp_sums[w] = __popc(mask);
    __syncthreads();
    if (threadIdx.x == 0u) {
        int acc = 0;
#pragma unroll 4
        for (int wi = 0; wi < 32; ++wi) {
            acc += warp_sums[wi];
            warp_sums[wi] = acc;
        }
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = excl_warp + (w > 0u ? warp_sums[w - 1u] : 0);
    __syncthreads();
    return excl;
}

// One map's resolve by the whole block (RT threads): resolve_kernel's body, and each block's of resolve_seg_kernel.
__device__ __forceinline__ void resolve_block(const KvStreamMap& m, const int32_t* __restrict__ ids,
                                              const int32_t* __restrict__ steps, int n_q, int cap, int page_size,
                                              int sink_blocks, int recent_blocks) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    const uint32_t u_ps = (uint32_t) page_size;
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = steps[q * kStepCount + kStepWidth];
        const int32_t* qi = ids + (size_t) (uint32_t) q * (uint32_t) cap;
        for (int i = (int) threadIdx.x; i < width; i += RT) {
            const uint32_t b_u = (uint32_t) qi[i] / u_ps;
            if (i > 0 && ((uint32_t) qi[i - 1] / u_ps) == b_u) continue;   // ids are ascending: one lookup per block
            const int b = (int) b_u;
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl] = 1;
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                const int idx = atomicAdd(&s_nmiss, 1);
                if (idx < (int) m.n_slots) m.miss_block[idx] = b;
                else m.page_table[b] = -1;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);   // most threads see none: skip the shared atomic
    __syncthreads();
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses its bit as the hand passes it and is taken on the next pass.
    //    When pinning is active (sink_blocks + recent_blocks <= n / 4), resident blocks in Sink [0, sink_blocks)
    //    or Recent [total_blocks - recent_blocks, total_blocks) are shielded from eviction unless unpinned victims
    //    are completely exhausted (fallback pass prevents overflow).
    const int raw_need = s_nmiss, n = (int) m.n_slots;
    const int need = raw_need < n ? raw_need : n;
    const int n_kv = n_q > 0 ? steps[(n_q - 1) * kStepCount + kStepNKv] : 0;
    const int total_blocks = n_kv > 0 ? (int) (((uint32_t) n_kv + u_ps - 1u) / u_ps) : 0;
    const bool pin_active = (sink_blocks > 0 || recent_blocks > 0) && (sink_blocks + recent_blocks <= (n >> 2));
    const int pin_sink = pin_active ? sink_blocks : 0;
    const int pin_recent_lo = total_blocks > recent_blocks ? total_blocks - recent_blocks : 0;
    const int max_scan = pin_active ? 5 * n : 3 * n;
    int hand = m.ctl[1], got = 0;
    const uint32_t u_n = (uint32_t) n;
    for (int scanned = 0; got < need && scanned < max_scan; scanned += RT) {
        uint32_t j = (uint32_t) hand + (uint32_t) threadIdx.x;
        if (j >= u_n) j -= u_n;
        const bool mine = m.slot_stamp[j] == epoch;
        const int blk = m.slot_block[j];
        const bool enforce_pin = pin_active && (scanned < 3 * n);
        const bool pinned = enforce_pin && blk >= 0 &&
                            (blk < pin_sink || (blk >= pin_recent_lo && blk < total_blocks));
        const bool cand = !mine && !pinned && (blk < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan_bool(cand, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = (int) threadIdx.x + 1;   // the hand stops just past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = (int) j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if ((int) threadIdx.x < cut && !mine && !pinned) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        uint32_t nh = (uint32_t) hand + (uint32_t) cut;
        if (nh >= u_n) nh -= u_n;
        hand = (int) nh;
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = (int) threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < raw_need) m.ctl[3] = 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}

__global__ void __launch_bounds__(RT) resolve_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps, int n_q, int cap, int page_size,
                                                     int sink_blocks, int recent_blocks) {
    resolve_block(m, ids, steps, n_q, cap, page_size, sink_blocks, recent_blocks);
}

// Blocks blk, blk + nblk, ... of a copy: each copies one missed block's runs from the host copy into its slot, 16 B
// per thread. Fully unrolled across the 4 runs so `Runs` stays scalarized in registers with 0 stack spill.
__device__ __forceinline__ void copy_misses(const KvStreamMap& m, const Runs& r, int blk, int nblk) {
    const int need = m.ctl[2];
    for (int k = blk; k < need; k += nblk) {
        const uint64_t b = (uint64_t) (uint32_t) m.miss_block[k];
        const uint64_t sl = (uint64_t) (uint32_t) m.miss_slot[k];
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            if (a < r.n) {
                const uint32_t len = (uint32_t) r.len[a];
                const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * len);
                uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * len);
                const uint32_t n16 = len >> 4;
                for (uint32_t i = threadIdx.x; i < n16; i += blockDim.x) dst[i] = src[i];
            }
        }
    }
}

__global__ void copy_kernel(KvStreamMap m, const __grid_constant__ Runs r) { copy_misses(m, r, blockIdx.x, gridDim.x); }

// Block j: segment j's rows resolve into its slot's map.  A segment without a slot or rows, or a resident slot (null
// map), does nothing.  The segments name distinct slots, so no two blocks touch one map.
__global__ void __launch_bounds__(RT) resolve_seg_kernel(QsaSegTable t, const int32_t* __restrict__ ids,
                                                         const int32_t* __restrict__ steps, int cap, int page_size,
                                                         int sink_blocks, int recent_blocks) {
    const QsaSeg sg = t.segs[blockIdx.x];
    if (sg.slot < 0 || sg.len <= 0) return;
    KvStreamMap m = t.slots[sg.slot].map;   // its pointers global ones: read from the table they are generic
    if (m.ctl == nullptr) return;
    m.page_table = global_ptr(m.page_table); m.slot_block = global_ptr(m.slot_block); m.slot_stamp = global_ptr(m.slot_stamp);
    m.slot_ref = global_ptr(m.slot_ref); m.ctl = global_ptr(m.ctl); m.miss_block = global_ptr(m.miss_block);
    m.miss_slot = global_ptr(m.miss_slot);
    resolve_block(m, ids + (size_t) (uint32_t) sg.first * (uint32_t) cap,
                  steps + (size_t) (uint32_t) sg.first * (uint32_t) kStepCount, sg.len, cap, page_size,
                  sink_blocks, recent_blocks);
}

// Grid (copy blocks, segments): segment blockIdx.y's misses into its slot's pool.
__global__ void copy_seg_kernel(QsaSegTable t, QsaShapes s) {
    const QsaSeg sg = t.segs[blockIdx.y];
    if (sg.slot < 0 || sg.len <= 0) return;
    const QsaSegSlot& sl = t.slots[sg.slot];
    KvStreamMap m = sl.map;
    if (m.ctl == nullptr) return;
    m.ctl = global_ptr(m.ctl);
    m.miss_block = global_ptr(m.miss_block);
    m.miss_slot = global_ptr(m.miss_slot);
    Runs r = runs_of_slot(sl, s);
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        r.src[a] = global_ptr(r.src[a]);
        r.dst[a] = global_ptr(r.dst[a]);
    }
    copy_misses(m, r, blockIdx.x, gridDim.x);
}

__global__ void reset_kernel(KvStreamMap m) {
    const uint32_t i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t st = gridDim.x * blockDim.x;
    const uint32_t n_blocks = m.n_blocks > 0 ? (uint32_t) m.n_blocks : 0u;
    const uint32_t n_slots = m.n_slots > 0 ? (uint32_t) m.n_slots : 0u;
    for (uint32_t i = i0; i < n_blocks; i += st) m.page_table[i] = -1;
    for (uint32_t i = i0; i < n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < (uint32_t) kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void ring_kernel(int32_t* table, uint32_t n_blocks, uint32_t n_slots) {
    const uint32_t i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t st = gridDim.x * blockDim.x;
    for (uint32_t i = i0; i < n_blocks; i += st)
        table[i] = (int32_t) (i % n_slots);
}

}  // namespace

uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvK8V5) return rows * kv_k8v5_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                : rows * (uint64_t) s.head_dim * 2 * 2;
}

void kv_stream_reset(const KvStreamMap& m, void* stream) {
    reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    check("reset");
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream: a block's scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    // one sweep step looks at RT consecutive slots `(hand + thread) % n_slots`; with fewer slots than RT two
    // threads see the same slot and may both take it for two different misses.  The engine never streams with fewer
    // than qsa_kv_resident_min() / page_size = 5,120 slots, so this is a guard, not a limit.
    if (m.n_slots < kKvStreamMinSlots) {
        basalt::log::error("basalt", "kv_stream: %lld slots is fewer than the resolve block (%d): the clock sweep would take a "
                             "slot twice", (long long) m.n_slots, RT);
        std::exit(1);
    }
    int sink_blocks = 0, recent_blocks = 0;
    kv_pin_blocks(s, sink_blocks, recent_blocks);
    resolve_kernel<<<1, RT, 0, (cudaStream_t) stream>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.page_size,
                                                        sink_blocks, recent_blocks);
    check("resolve");
    copy_kernel<<<96, 128, 0, (cudaStream_t) stream>>>(m, runs_of(slots, host, fmt, s));
    check("copy");
}

void kv_stream_resolve_seg(const QsaSegTable& t, const int32_t* ids, const int32_t* steps, int64_t cap,
                           const QsaShapes& s, void* stream) {
    static_assert(kKvStreamMinSlots == RT, "a streamed slot's pool holds at least one sweep step");
    if (t.n_seg <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream: a block's scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    int sink_blocks = 0, recent_blocks = 0;
    kv_pin_blocks(s, sink_blocks, recent_blocks);
    // the slots' pool sizes live in the device table: the caller holds every streamed slot to kKvStreamMinSlots
    resolve_seg_kernel<<<t.n_seg, RT, 0, (cudaStream_t) stream>>>(t, ids, steps, (int) cap, (int) s.page_size,
                                                                  sink_blocks, recent_blocks);
    check("resolve seg");
    copy_seg_kernel<<<dim3(96, (unsigned) t.n_seg), 128, 0, (cudaStream_t) stream>>>(t, s);
    check("copy seg");
}

void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    if (n_blocks <= 0 || n_slots <= 0) return;
    ring_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(page_table, (uint32_t) n_blocks, (uint32_t) n_slots);
    check("ring table");
}

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync(r.dst[a] + sl * r.len[a], r.src[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("ring restore");
        b += run;
    }
}

void kv_ring_save(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1, int64_t n_slots,
                  const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);   // src: the host copy, dst: the ring
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync((void*) (r.src[a] + b * r.len[a]), r.dst[a] + sl * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("ring save");
        b += run;
    }
}

void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    if (n_blocks <= 0) return;
    const Runs r = runs_of(stage, host, fmt, s);
    for (int a = 0; a < r.n; ++a)
        if (cudaMemcpyAsync(r.dst[a], r.src[a], (size_t) (n_blocks * r.len[a]), cudaMemcpyDefault,
                            (cudaStream_t) stream) != cudaSuccess)
            check("stage");
}

KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || basalt::core::device_copy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    return r;
}

}  // namespace basalt::kernels
