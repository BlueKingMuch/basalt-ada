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

// One owner's solo resolve by the whole block (RT threads): resolve_kernel's body.
// When backed by a shared multi-owner pool (`m.slot_owner != nullptr && m.owner_page_tables != nullptr`),
// evicting a physical slot owned by another slot updates `owner_page_tables[old_owner][old_block] = -1`.
// The elastic map stores the clock reference alongside the owner. Free slots still use -1.
constexpr int kClockRef = 1 << 8;
static_assert(kKvStreamMaxOwners <= kClockRef);
__device__ __forceinline__ int clock_owner(int value) { return value < 0 ? value : value & ~kClockRef; }

__device__ __forceinline__ bool clock_referenced(const int32_t* ref, const int32_t* owner, int slot) {
    return ref != nullptr ? ref[slot] != 0 : (owner[slot] & kClockRef) != 0;
}

__device__ __forceinline__ void clock_reference(int32_t* ref, int32_t* owner, int slot, bool recent) {
    if (ref != nullptr) ref[slot] = (int) recent;
    else if (owner[slot] >= 0) owner[slot] = (owner[slot] & ~kClockRef) | (recent ? kClockRef : 0);
}

__device__ __forceinline__ void resolve_block(const KvStreamMap& m, const int32_t* __restrict__ ids,
                                              const int32_t* __restrict__ steps, int n_q, int cap, int page_size,
                                              int sink_blocks, int recent_blocks) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int warp_sums[32];
    const int n = m.ctl[10] > 0 ? m.ctl[10] : (int) m.n_slots;
    const int limit = m.miss_capacity > 0 && m.miss_capacity < n ? m.miss_capacity : n;
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    const uint32_t u_ps = (uint32_t) page_size;
    const bool shared_pool = m.slot_owner != nullptr && m.owner_page_tables != nullptr && m.max_owners > 0;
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
                clock_reference(m.slot_ref, m.slot_owner, sl, true);
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                const int idx = atomicAdd(&s_nmiss, 1);
                if (idx < limit) m.miss_block[idx] = b;
                else m.page_table[b] = -1;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);   // most threads see none: skip the shared atomic
    __syncthreads();
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses its bit as the hand passes it and is taken on the next pass.
    //    When pinning is active (sink_blocks + recent_blocks <= n / 4), resident blocks of this owner in Sink
    //    [0, sink_blocks) or Recent [total_blocks - recent_blocks, total_blocks) are shielded from eviction unless
    //    unpinned victims are completely exhausted (fallback pass prevents overflow).
    const int raw_need = s_nmiss;
    const int need = raw_need < limit ? raw_need : limit;
    const int n_kv = n_q > 0 ? steps[(n_q - 1) * kStepCount + kStepNKv] : 0;
    const int total_blocks = n_kv > 0 ? (int) (((uint32_t) n_kv + u_ps - 1u) / u_ps) : 0;
    const bool pin_active = (sink_blocks > 0 || recent_blocks > 0) && (sink_blocks + recent_blocks <= (n >> 2));
    const int pin_sink = pin_active ? sink_blocks : 0;
    const int pin_recent_lo = total_blocks > recent_blocks ? total_blocks - recent_blocks : 0;
    const int max_scan = pin_active ? 5 * n : 3 * n;
    int hand = m.ctl[1], got = 0;
    const uint32_t u_n = (uint32_t) n;
    const int sweep = n < RT ? n : RT;
    for (int scanned = 0; got < need && scanned < max_scan; scanned += sweep) {
        const bool active = (int) threadIdx.x < sweep;
        uint32_t j = (uint32_t) hand + (active ? (uint32_t) threadIdx.x : 0u);
        if (j >= u_n) j -= u_n;
        const bool mine = m.slot_stamp[j] == epoch;
        const int blk = m.slot_block[j];
        const bool enforce_pin = pin_active && (scanned < 3 * n);
        const bool owner_pin = !shared_pool || clock_owner(m.slot_owner[j]) == m.owner_id;
        const bool pinned = enforce_pin && owner_pin && blk >= 0 &&
                            (blk < pin_sink || (blk >= pin_recent_lo && blk < total_blocks));
        const bool cand = active && !mine && !pinned && (blk < 0 || !clock_referenced(m.slot_ref, m.slot_owner, (int) j));
        int total = 0;
        const int rank = block_scan_bool(cand, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = sweep;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = (int) threadIdx.x + 1;   // the hand stops just past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = (int) j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if ((int) threadIdx.x < cut && !mine && !pinned) {
            clock_reference(m.slot_ref, m.slot_owner, (int) j, false);
        }
        got += total < want ? total : want;
        uint32_t nh = (uint32_t) hand + (uint32_t) cut;
        if (nh >= u_n) nh -= u_n;
        hand = (int) nh;
        __syncthreads();
    }
    // 3. re-point the table(s); the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = (int) threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) {
            if (shared_pool) {
                const int old_ow = clock_owner(m.slot_owner[sl]);
                if (old_ow >= 0 && old_ow < m.max_owners) {
                    int32_t* old_pt = global_ptr(m.owner_page_tables[old_ow]);
                    if (old_pt != nullptr) old_pt[old] = -1;
                }
            } else {
                m.page_table[old] = -1;
            }
        }
        m.slot_block[sl] = b;
        if (shared_pool) m.slot_owner[sl] = m.owner_id;
        m.slot_stamp[sl] = epoch;
        clock_reference(m.slot_ref, m.slot_owner, sl, true);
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

// Single-CTA (<<<1, RT>>>) multi-segment resolve over one shared Tier-1 VRAM CLOCK pool.
// All active streamed segments in `t.segs[0 .. t.n_seg)` resolve together in one shared `epoch = ctl[0] + 1`,
// guaranteeing that no active segment evicts a page needed by any other active segment of the same window (`!mine`),
// and updating `owner_page_tables[old_owner][old_block] = -1` even when `old_owner` is not in the current window.
__global__ void __launch_bounds__(RT) resolve_seg_kernel(QsaSegTable t, const int32_t* __restrict__ ids,
                                                         const int32_t* __restrict__ steps, int cap, int page_size,
                                                         int sink_blocks, int recent_blocks, int row0, int n_rows) {
    __shared__ KvStreamMap s_map;
    __shared__ int s_found, s_first_seg, s_last_seg, s_active_owners;
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int s_owner_total_blocks[kKvStreamMaxOwners];
    __shared__ int warp_sums[32];

    const uint32_t u_ps = (uint32_t) page_size;
    const int slice_lo = n_rows > 0 ? row0 : 0;
    const int slice_hi = n_rows > 0 ? (row0 + n_rows) : t.n_rows;
    for (int i = (int) threadIdx.x; i < kKvStreamMaxOwners; i += RT) s_owner_total_blocks[i] = -1;
    __syncthreads();

    if (threadIdx.x == 0) {
        s_found = 0;
        s_first_seg = t.n_seg;
        s_last_seg = -1;
        s_active_owners = 0;
        s_nmiss = 0;
        s_lookups = 0;
        for (int j = 0; j < t.n_seg; ++j) {
            const QsaSeg sg = t.segs[j];
            if (sg.slot < 0 || sg.len <= 0) continue;
            const int r_lo = sg.first > slice_lo ? sg.first : slice_lo;
            const int r_hi = (sg.first + sg.len) < slice_hi ? (sg.first + sg.len) : slice_hi;
            if (r_lo >= r_hi) continue;
            const KvStreamMap sm = t.slots[sg.slot].map;
            if (sm.ctl == nullptr) continue;
            if (!s_found) {
                s_map = sm;
                s_found = 1;
            }
            if (j < s_first_seg) s_first_seg = j;
            if (j > s_last_seg) s_last_seg = j;
            const int last_row = r_hi - 1;
            const int n_kv = steps[last_row * kStepCount + kStepNKv];
            const int tb = n_kv > 0 ? (int) (((uint32_t) n_kv + u_ps - 1u) / u_ps) : 0;
            if (sm.owner_id >= 0 && sm.owner_id < kKvStreamMaxOwners) {
                if (s_owner_total_blocks[sm.owner_id] < 0) ++s_active_owners;
                if (tb > s_owner_total_blocks[sm.owner_id]) s_owner_total_blocks[sm.owner_id] = tb;
            }
        }
    }
    __syncthreads();
    if (!s_found) return;

    int32_t* const slot_block = global_ptr(s_map.slot_block);
    int32_t* const slot_owner = global_ptr(s_map.slot_owner);
    int32_t* const slot_stamp = global_ptr(s_map.slot_stamp);
    int32_t* const slot_ref   = global_ptr(s_map.slot_ref);
    int32_t* const ctl        = global_ptr(s_map.ctl);
    int32_t* const miss_block = global_ptr(s_map.miss_block);
    int32_t* const miss_slot  = global_ptr(s_map.miss_slot);
    int32_t* const miss_owner = global_ptr(s_map.miss_owner);
    int32_t** const owner_pts = global_ptr(s_map.owner_page_tables);
    const int n = ctl[10] > 0 ? ctl[10] : (int) s_map.n_slots;
    const int max_owners = s_map.max_owners;
    const bool shared_pool = slot_owner != nullptr && owner_pts != nullptr && max_owners > 0;
    const int limit = s_map.miss_capacity > 0 && s_map.miss_capacity < n ? s_map.miss_capacity : n;
    const int epoch = ctl[0] + 1;

    // 1. Walk all active streamed segments together: hits stamp this shared epoch; misses are claimed atomically.
    int lookups = 0;
    for (int j = s_first_seg; j <= s_last_seg; ++j) {
        const QsaSeg sg = t.segs[j];
        if (sg.slot < 0 || sg.len <= 0) continue;
        const int r_lo = sg.first > slice_lo ? sg.first : slice_lo;
        const int r_hi = (sg.first + sg.len) < slice_hi ? (sg.first + sg.len) : slice_hi;
        if (r_lo >= r_hi) continue;
        const QsaSegSlot& slot_entry = t.slots[sg.slot];
        if (slot_entry.map.ctl == nullptr) continue;
        int32_t* const pt = global_ptr(slot_entry.page_table);
        for (int row = r_lo; row < r_hi; ++row) {
            const int width = steps[row * kStepCount + kStepWidth];
            const int32_t* qi = ids + (size_t) (uint32_t) row * (uint32_t) cap;
            for (int i = (int) threadIdx.x; i < width; i += RT) {
                const uint32_t b_u = (uint32_t) qi[i] / u_ps;
                if (i > 0 && ((uint32_t) qi[i - 1] / u_ps) == b_u) continue;
                const int b = (int) b_u;
                ++lookups;
                const int sl = pt[b];
                if (sl >= 0) {
                    slot_stamp[sl] = epoch;
                    clock_reference(slot_ref, slot_owner, sl, true);
                } else if (sl == -1 && atomicCAS(&pt[b], -1, -2) == -1) {
                    const int idx = atomicAdd(&s_nmiss, 1);
                    if (idx < limit) {
                        miss_block[idx] = b;
                        if (miss_owner != nullptr) miss_owner[idx] = sg.slot;
                    } else {
                        pt[b] = -1;
                    }
                }
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();

    // 2. Single shared CLOCK victim sweep across all misses of this window.
    const int raw_need = s_nmiss;
    const int need = raw_need < limit ? raw_need : limit;
    const int active_k = s_active_owners > 0 ? s_active_owners : 1;
    int eff_sink = 0, eff_recent = 0;
    if ((sink_blocks > 0 || recent_blocks > 0) && active_k * (sink_blocks + recent_blocks) <= (n >> 2)) {
        eff_sink = sink_blocks;
        eff_recent = recent_blocks;
    } else if (sink_blocks > 0 && active_k * sink_blocks <= (n >> 2)) {
        eff_sink = sink_blocks;
        eff_recent = 0;
    }
    const bool pin_active = (eff_sink > 0 || eff_recent > 0);
    const int max_scan = pin_active ? 5 * n : 3 * n;
    int hand = ctl[1], got = 0;
    const uint32_t u_n = (uint32_t) n;
    const int sweep = n < RT ? n : RT;
    for (int scanned = 0; got < need && scanned < max_scan; scanned += sweep) {
        const bool active = (int) threadIdx.x < sweep;
        uint32_t j = (uint32_t) hand + (active ? (uint32_t) threadIdx.x : 0u);
        if (j >= u_n) j -= u_n;
        const bool mine = slot_stamp[j] == epoch;
        const int blk = slot_block[j];
        bool pinned = false;
        if (pin_active && scanned < 3 * n && blk >= 0) {
            const int ow = shared_pool ? clock_owner(slot_owner[j]) : s_map.owner_id;
            if (ow >= 0 && ow < kKvStreamMaxOwners) {
                const int tb = s_owner_total_blocks[ow];
                if (tb >= 0) {
                    const int recent_lo = tb > eff_recent ? tb - eff_recent : 0;
                    pinned = (blk < eff_sink) || (eff_recent > 0 && blk >= recent_lo && blk < tb);
                }
            }
        }
        const bool cand = active && !mine && !pinned && (blk < 0 || !clock_referenced(slot_ref, slot_owner, (int) j));
        int total = 0;
        const int rank = block_scan_bool(cand, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = sweep;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = (int) threadIdx.x + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            miss_slot[got + rank] = (int) j;
            slot_stamp[j] = epoch;
        } else if ((int) threadIdx.x < cut && !mine && !pinned) {
            clock_reference(slot_ref, slot_owner, (int) j, false);
        }
        got += total < want ? total : want;
        uint32_t nh = (uint32_t) hand + (uint32_t) cut;
        if (nh >= u_n) nh -= u_n;
        hand = (int) nh;
        __syncthreads();
    }

    // 3. Re-point evicted old_owner's page_table -> -1 and new_owner's page_table -> sl.
    const int placed = got < need ? got : need;
    for (int k = (int) threadIdx.x; k < need; k += RT) {
        const int b = miss_block[k];
        const int seg_slot = miss_owner != nullptr ? miss_owner[k] : t.segs[s_first_seg].slot;
        const QsaSegSlot& dst_entry = t.slots[seg_slot];
        int32_t* const new_pt = global_ptr(dst_entry.page_table);
        if (k >= placed) { new_pt[b] = -1; continue; }
        const int sl = miss_slot[k];
        const int old_blk = slot_block[sl];
        if (old_blk >= 0) {
            if (shared_pool) {
                const int old_ow = clock_owner(slot_owner[sl]);
                if (old_ow >= 0 && old_ow < max_owners) {
                    int32_t* const old_pt = global_ptr(owner_pts[old_ow]);
                    if (old_pt != nullptr) old_pt[old_blk] = -1;
                }
            } else {
                new_pt[old_blk] = -1;
            }
        }
        slot_block[sl] = b;
        if (shared_pool) slot_owner[sl] = dst_entry.map.owner_id;
        slot_stamp[sl] = epoch;
        clock_reference(slot_ref, slot_owner, sl, true);
        new_pt[b] = sl;
    }
    if (threadIdx.x == 0) {
        ctl[0] = epoch;
        ctl[1] = hand;
        ctl[2] = placed;
        if (placed < raw_need) ctl[3] = 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}

// Grid <<<96, 128>>>: copies all `placed = ctl[2]` misses of the window from each miss's owner host pools
// (`t.slots[miss_owner[k]].host`) into the shared physical slot `miss_slot[k]` (0 stack spills, 0 ABI CALLs).
__global__ void copy_seg_kernel(QsaSegTable t, QsaShapes s, int row0, int n_rows) {
    __shared__ int s_need, s_fallback_slot;
    __shared__ const int32_t* s_miss_block;
    __shared__ const int32_t* s_miss_slot;
    __shared__ const int32_t* s_miss_owner;

    const int slice_lo = n_rows > 0 ? row0 : 0;
    const int slice_hi = n_rows > 0 ? (row0 + n_rows) : t.n_rows;
    if (threadIdx.x == 0) {
        s_need = 0;
        s_fallback_slot = -1;
        s_miss_block = nullptr;
        s_miss_slot = nullptr;
        s_miss_owner = nullptr;
        for (int j = 0; j < t.n_seg; ++j) {
            const QsaSeg sg = t.segs[j];
            if (sg.slot < 0 || sg.len <= 0) continue;
            const int r_lo = sg.first > slice_lo ? sg.first : slice_lo;
            const int r_hi = (sg.first + sg.len) < slice_hi ? (sg.first + sg.len) : slice_hi;
            if (r_lo >= r_hi) continue;
            const KvStreamMap sm = t.slots[sg.slot].map;
            if (sm.ctl == nullptr) continue;
            const int32_t* const ctl = global_ptr(sm.ctl);
            s_need = ctl[2];
            s_fallback_slot = sg.slot;
            s_miss_block = global_ptr(sm.miss_block);
            s_miss_slot = global_ptr(sm.miss_slot);
            s_miss_owner = global_ptr(sm.miss_owner);
            break;
        }
    }
    __syncthreads();
    const int need = s_need;
    if (need <= 0) return;

    const int32_t* const miss_block = s_miss_block;
    const int32_t* const miss_slot = s_miss_slot;
    const int32_t* const miss_owner = s_miss_owner;
    const int fallback_slot = s_fallback_slot;

    for (int k = (int) blockIdx.x; k < need; k += (int) gridDim.x) {
        const uint64_t b = (uint64_t) (uint32_t) miss_block[k];
        const uint64_t sl = (uint64_t) (uint32_t) miss_slot[k];
        const int seg_slot = miss_owner != nullptr ? miss_owner[k] : fallback_slot;
        const QsaSegSlot& entry = t.slots[seg_slot];
        Runs r = runs_of_slot(entry, s);
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            if (a < r.n) {
                const uint8_t* const src_base = global_ptr(r.src[a]);
                uint8_t* const dst_base = global_ptr(r.dst[a]);
                const uint32_t len = (uint32_t) r.len[a];
                const uint4* src = reinterpret_cast<const uint4*>(src_base + b * len);
                uint4* dst = reinterpret_cast<uint4*>(dst_base + sl * len);
                const uint32_t n16 = len >> 4;
                for (uint32_t i = threadIdx.x; i < n16; i += blockDim.x) dst[i] = src[i];
            }
        }
    }
}

__global__ void reset_all_kernel(KvStreamMap m) {
    const uint32_t i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t st = gridDim.x * blockDim.x;
    const uint32_t n_blocks = m.n_blocks > 0 ? (uint32_t) m.n_blocks : 0u;
    const uint32_t n_slots = m.n_slots > 0 ? (uint32_t) m.n_slots : 0u;
    if (m.page_table != nullptr)
        for (uint32_t i = i0; i < n_blocks; i += st) m.page_table[i] = -1;
    for (uint32_t i = i0; i < n_slots; i += st) {
        m.slot_block[i] = -1;
        if (m.slot_owner != nullptr) m.slot_owner[i] = -1;
        m.slot_stamp[i] = -1;
        if (m.slot_ref != nullptr) m.slot_ref[i] = 0;
    }
    if (i0 < (uint32_t) kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void reset_owner_kernel(KvStreamMap m) {
    const uint32_t i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t st = gridDim.x * blockDim.x;
    const uint32_t n_blocks = m.n_blocks > 0 ? (uint32_t) m.n_blocks : 0u;
    const uint32_t n_slots = m.n_slots > 0 ? (uint32_t) m.n_slots : 0u;
    if (m.page_table != nullptr)
        for (uint32_t i = i0; i < n_blocks; i += st) m.page_table[i] = -1;
    const int32_t ow = m.owner_id;
    for (uint32_t i = i0; i < n_slots; i += st) {
        if (clock_owner(m.slot_owner[i]) == ow) {
            m.slot_owner[i] = -1;
            m.slot_block[i] = -1;
            m.slot_stamp[i] = -1;
            if (m.slot_ref != nullptr) m.slot_ref[i] = 0;
        }
    }
}

__global__ void shrink_pool_kernel(KvStreamMap m, int32_t slots) {
    const int previous = m.ctl[10] > 0 ? m.ctl[10] : (int) m.n_slots;
    for (int i = slots + (int) threadIdx.x; i < previous; i += (int) blockDim.x) {
        const int block = m.slot_block[i];
        if (block >= 0) {
            if (m.slot_owner == nullptr) {
                m.page_table[block] = -1;
            } else {
                const int owner = clock_owner(m.slot_owner[i]);
                if (owner >= 0 && owner < m.max_owners) {
                    int32_t* table = m.owner_page_tables[owner];
                    if (table != nullptr) table[block] = -1;
                }
            }
        }
        m.slot_block[i] = -1;
        if (m.slot_owner != nullptr) m.slot_owner[i] = -1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (m.ctl[1] >= slots) m.ctl[1] %= slots;
        m.ctl[10] = slots;
    }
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

void kv_stream_reset_all(const KvStreamMap& m, void* stream) {
    reset_all_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    check("reset all");
}

void kv_stream_reset_owner(const KvStreamMap& m, void* stream) {
    if (m.slot_owner == nullptr) {
        kv_stream_reset_all(m, stream);
        return;
    }
    reset_owner_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    check("reset owner");
}

void kv_stream_reset(const KvStreamMap& m, void* stream) {
    if (m.slot_owner != nullptr) kv_stream_reset_owner(m, stream);
    else kv_stream_reset_all(m, stream);
}

void kv_stream_shrink_pool(const KvStreamMap& m, int32_t new_n_slots, void* stream) {
    if (new_n_slots <= 0 || new_n_slots > m.n_slots) {
        basalt::log::error("basalt", "kv_stream: invalid active pool size %d", new_n_slots);
        std::exit(1);
    }
    shrink_pool_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(m, new_n_slots);
    check("resize pool");
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream: a block's scale run must be a multiple of 16 bytes");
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
                           const QsaShapes& s, void* stream, int row0, int n_rows) {
    if (t.n_seg <= 0 || n_rows == 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream: a block's scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    int sink_blocks = 0, recent_blocks = 0;
    kv_pin_blocks(s, sink_blocks, recent_blocks);
    // Single-CTA resolve over all active streamed segments sharing one Tier-1 CLOCK pool,
    // followed by a single 96-CTA copy pass distributing every miss from its owner's host pools.
    resolve_seg_kernel<<<1, RT, 0, (cudaStream_t) stream>>>(t, ids, steps, (int) cap, (int) s.page_size,
                                                            sink_blocks, recent_blocks, row0, n_rows);
    check("resolve seg");
    copy_seg_kernel<<<96, 128, 0, (cudaStream_t) stream>>>(t, s, row0, n_rows);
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
                        const QsaShapes& s, void* stream, int64_t chunk_blocks) {
    if (n_blocks <= 0) return;
    const Runs r = runs_of(stage, host, fmt, s);
    // Split cudaMemcpyAsync at KvHostArena chunk seams so no single transfer spans two cudaHostRegister ranges.
    const int64_t step_blocks =
        chunk_blocks > 0 ? chunk_blocks : std::max<int64_t>(1, 8192 / std::max<int64_t>(1, s.page_size));
    for (int a = 0; a < r.n; ++a) {
        for (int64_t b = 0; b < n_blocks; b += step_blocks) {
            const int64_t nb = std::min<int64_t>(step_blocks, n_blocks - b);
            const size_t off = (size_t) (b * r.len[a]);
            if (cudaMemcpyAsync(r.dst[a] + off, r.src[a] + off, (size_t) (nb * r.len[a]), cudaMemcpyDefault,
                                (cudaStream_t) stream) != cudaSuccess)
                check("stage");
        }
    }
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
