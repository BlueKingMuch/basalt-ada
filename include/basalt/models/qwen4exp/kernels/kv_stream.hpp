// include/basalt/models/qwen4exp/kernels/kv_stream.hpp - KV streaming for the QSA layers.
//
// A streamed QSA layer keeps its AUTHORITATIVE K/V in pinned, device-mapped host memory, laid out exactly as a
// fully resident pool with the identity page table would be. VRAM holds a pool of `n_slots` pages (one page =
// `page_size` = 4 cells = one indexer block, all KV heads, K and V: 4,224 B in int8), and the page table becomes a
// RESIDENCY MAP: `page_table[block]` is the slot holding that block, or -1.
//
// Every reader (`qsa_decode_attn_*`, `kv_gather_*`) is unchanged: it goes through the page table as before. What
// changes is that after the selection and before the attention, `kv_stream_resolve` makes every block the
// selection names resident - on device, inside the captured graphs:
//   1. one block of 1,024 threads walks the selected ids: a resident block gets this call's epoch and its clock
//      reference bit, a missing block is claimed once (page_table -1 -> -2) into a miss list;
//   2. the same block picks one victim slot per miss with a CLOCK sweep (second chance) that never takes a slot
//      this call uses, re-points the page table (old block -> -1, new block -> slot);
//   3. a copy kernel reads the missed blocks from the host copy (zero-copy, over PCIe) into their slots.
// Writers (`kv_append_*`) write the host copy always, and the slot only if the block is resident, so the slots
// never go stale and nothing needs invalidating - not after a rejected draft, not on a conversation-cache resume.
//
// A RING (the MTP drafter, which only ever reads its last `window` cells) uses the same host copy with a static
// table `block -> block % n_slots` and no resolve: the ring is refilled from the host copy on a resume.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace basalt::kernels {

/// The host copy of one layer's K/V: device-mapped pointers (UVA) into pinned memory, identity layout
/// `[block][kv_head][page_size][head_dim]`. All null when the layer is fully resident.
struct KvHostPools {
    uint16_t* k_pool = nullptr;   ///< fp16 mode
    uint16_t* v_pool = nullptr;
    int8_t* k_q = nullptr;        ///< int8 mode: codes
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;  ///< int8 mode: fp16 scale per 64 values
    uint16_t* v_scale = nullptr;
    uint8_t* k_q4 = nullptr;      ///< q4_0 mode (kv_q4.hpp): block_q4_0 codes, 144 B per cell and head
    uint8_t* v_q4 = nullptr;
    uint8_t* k_q80 = nullptr;     ///< k8v5 mode (kv_k8v5.hpp): block_q8_0_kv K + block_q5_1_kv V
    uint8_t* v_q51 = nullptr;
    bool present() const { return k_pool != nullptr || k_q != nullptr || k_q4 != nullptr || k_q80 != nullptr; }
};

/// The KV storage format, for the functions below that move whole blocks (`fmt`): fp16, int8 (+ scales), q4_0, k8v5.
/// (A bool `int8` argument still reads as kKvF16 / kKvInt8.)
enum KvFormat : int { kKvF16 = 0, kKvInt8 = 1, kKvQ4 = 2, kKvK8V5 = 3 };

/// Maximum number of slot owners registered in one shared Tier-1 CLOCK pool (>= kMaxBatchSlots + 1).
inline constexpr int kKvStreamMaxOwners = 128;

/// The residency map of a streamed layer, all device memory at fixed addresses (the graphs bake them in).
/// Multiple slot owners may share one physical VRAM pool (`slot_block`, `slot_owner`, `slot_stamp`, `slot_ref`,
/// `ctl`, `miss_block`, `miss_slot`, `miss_owner`, `owner_page_tables`), while each owner keeps its own fixed
/// `page_table` and `owner_id`. Legacy single-owner maps leave `slot_owner == nullptr`.
struct KvStreamMap {
    int32_t* page_table = nullptr;          ///< (n_blocks,) this owner's logical block -> physical slot, or -1
    int32_t* slot_block = nullptr;          ///< (n_slots,) shared: physical slot -> logical block, or -1
    int32_t* slot_owner = nullptr;          ///< (n_slots,) shared: physical slot -> owner_id, or -1 (null: single-owner)
    int32_t* slot_stamp = nullptr;          ///< (n_slots,) shared: the resolve epoch that last used the slot
    int32_t* slot_ref = nullptr;            ///< null for the elastic pool, which packs the reference bit into slot_owner
    int32_t* ctl = nullptr;                 ///< kKvCtlInts: epoch, hand, misses of the last call, overflow, u64 counters
    int32_t* miss_block = nullptr;          ///< (n_slots,) shared: missed logical block
    int32_t* miss_slot = nullptr;           ///< (n_slots,) shared: assigned physical slot
    int32_t* miss_owner = nullptr;          ///< (n_slots,) shared: QsaSegSlot index of each miss in resolve_seg
    int32_t** owner_page_tables = nullptr;  ///< (max_owners,) device array: owner_id -> page_table pointer
    int64_t n_blocks = 0;
    int64_t n_slots = 0;
    int32_t owner_id = 0;                   ///< this owner's index in [0, max_owners)
    int32_t max_owners = 0;                 ///< entries in owner_page_tables (0: single-owner)
    int32_t miss_capacity = 0;              ///< miss list capacity (0: n_slots)
};

inline constexpr int kKvCtlInts = 16;   ///< [0] epoch [1] hand [2] misses [3] overflow; u64 at [4] misses, [6] lookups, [8] calls; [10] active slots (0: full capacity)

/// Maximum distinct pages of one block-aligned selection and its partial tail.
inline int64_t kv_stream_row_pages(const QsaShapes& s, int64_t cap) {
    return (cap + s.page_size - 1) / s.page_size + 2;
}

inline uint64_t kv_stream_map_bytes(int64_t n_slots, int64_t miss_capacity = 0) {
    const uint64_t words = miss_capacity > 0 ? 3 * n_slots + 3 * miss_capacity : 7 * n_slots;
    return words * sizeof(int32_t) + kKvCtlInts * 4 + (uint64_t) kKvStreamMaxOwners * sizeof(int32_t*);
}

/// Full pool reset (initial pool setup or standalone single-owner map): page table all -1, all slots free, counters zero.
void kv_stream_reset_all(const KvStreamMap& m, void* stream);

/// Owner-local reset: sets this owner's page_table to -1 and frees ONLY shared pool slots owned by `m.owner_id`,
/// preserving all other owners' resident pages and shared `ctl` counters. Falls back to full reset if unshared.
void kv_stream_reset_owner(const KvStreamMap& m, void* stream);

/// Safe reset: owner-local when `m` is backed by a shared pool (`m.slot_owner != nullptr`), full reset otherwise.
void kv_stream_reset(const KvStreamMap& m, void* stream);

/// Change the active prefix at a window boundary. Invalidate evicted pages before unmapping
/// their backing. When growing, map the new backing before launching this operation.
void kv_stream_shrink_pool(const KvStreamMap& m, int32_t new_n_slots, void* stream);

/// Make every block named by the selections of `n_q` queries resident (ids [n_q][cap], width from
/// steps[q * kStepCount + kStepWidth]). Capturable. `n_slots` must hold the distinct blocks of one call
/// (n_q x (cap / page_size + 2)); a call that cannot sets ctl[3] (see `kv_stream_counters`).
void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream);

/// The static ring table `block -> block % n_slots`.
void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream);

/// Copy blocks [b0, b1) of the host copy into the pool pages `page_table` names (host-side table `phys(b)`
/// computed as `b % n_slots`: the ring restore). Not capturable.
void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream);

/// The reverse of kv_ring_restore: the ring pages of blocks [b0, b1) (`b % n_slots`, at most n_slots blocks) into
/// the host copy. Not capturable.
void kv_ring_save(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1, int64_t n_slots,
                  const QsaShapes& s, void* stream);

/// Copy the first `n_blocks` blocks of the host copy into a fully resident (identity-layout) pool: the prompt
/// path's staging of one layer. Not capturable (DMA). `chunk_blocks` splits copies at `KvHostArena` chunk seams
/// (0: default 8192-cell chunk seam) so no `cudaMemcpyAsync` crosses a `cudaHostRegister` boundary.
void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream, int64_t chunk_blocks = 0);

struct KvStreamCounters {
    uint64_t misses = 0, lookups = 0, calls = 0;
    bool overflow = false;
};
/// Synchronous read of the counters (debug and the end-of-request summary).
KvStreamCounters kv_stream_counters(const KvStreamMap& m);

/// Bytes of one block (page) of K and V together.
uint64_t kv_block_bytes(const QsaShapes& s, int fmt);

}  // namespace basalt::kernels
