// include/basalt/models/qwen4exp/decode/kv_host_arena.hpp - prefix-elastic 4K/2M-aligned Tier-2 host RAM arena.
//
// Each streamed QSA layer (`kv_mode == 1`) holds its authoritative K/V arrays (`k`, `v`, optional scales) in pinned,
// device-mapped host memory at fixed UVA base addresses so captured decode CUDA graphs remain valid across any
// map/unmap cycles (invariants I4 and R2).
//
// On Linux dGPUs with `cudaDevAttrCanUseHostPointerForRegisteredMem == 1`:
//   - Each sub-array reserves a contiguous virtual range for `max_cells` via `mmap(PROT_NONE)`, explicitly aligned
//     to 2 MiB for arrays >= 2 MiB (so `MADV_HUGEPAGE` backs physical 2 MiB THPs) and >= 4 KiB otherwise.
//   - Idle batch slots (`g_kv_lazy`) start with 0 mapped/pinned cells (0 B RSS, 0 B pinned RAM).
//   - Growing backs new chunks (`kKvHostChunkCells` = 8192 cells): `mprotect(RW)` -> `MADV_HUGEPAGE` (when >= 2 MiB)
//     -> optional GPU-local NUMA `mbind(MPOL_PREFERRED)` -> `cudaHostRegister(Mapped | Portable)`.
//   - Shrinking (only when GPU is idle) calls `cudaHostUnregister` -> `madvise(MADV_DONTNEED)` -> `mprotect(PROT_NONE)`,
//     returning physical RAM to the OS immediately while keeping base addresses invariant.
//   - Every sub-array starts on a >= 4096 B boundary and every 1024-cell extent is 4096 B-aligned for O_DIRECT PREADV/PWRITEV.
//
// IMPORTANT CUDA driver constraint: a single `cudaMemcpy` / `cudaMemcpyAsync` must never span across two separately
// `cudaHostRegister`'d chunks (`cudaErrorInvalidValue`). Use `copy_chunked_async` / `copy_chunked` for any CUDA
// memcpy touching a `KvHostArena`.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

inline constexpr uint64_t kKvHostPageBytes  = 4096;
inline constexpr uint64_t kKvHostHugeBytes  = 2ull << 20;
inline constexpr int64_t  kKvHostChunkCells = 8192;

/// True on platforms/devices where `KvHostArena` is supported (Linux + `cudaDevAttrCanUseHostPointerForRegisteredMem == 1`).
/// Caches per CUDA device ordinal (never uses a single global static across devices).
bool kv_host_arena_supported(int device = -1);

/// Live pinned Tier-2 host KV bytes tracked atomically across all `KvHostArena` instances and fallback `cudaHostAlloc`s.
uint64_t kv_host_pinned_bytes();
void kv_host_pinned_bytes_add(uint64_t bytes);
void kv_host_pinned_bytes_sub(uint64_t bytes);

class KvHostArena {
public:
    KvHostArena() = default;
    ~KvHostArena();
    KvHostArena(const KvHostArena&) = delete;
    KvHostArena& operator=(const KvHostArena&) = delete;

    /// Reserves virtual address space for `page_bytes.size()` sub-arrays covering `pages` logical pages of `page_cells`
    /// cells each. No physical RAM is committed or pinned until `map()` is called.
    bool open(const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells, int device,
              std::string& err, int64_t chunk_cells = kKvHostChunkCells);

    /// Unregisters and unmaps all chunks, then releases every virtual reservation.
    void close();

    /// Backs and pins chunks covering at least `cells` cells (clamped to `max_cells()`).
    bool map(int64_t cells, std::string& err);

    /// Unpins and releases (`MADV_DONTNEED` + `PROT_NONE`) all chunks strictly past `keep_cells`.
    /// Passing `keep_cells <= 0` releases every chunk (0 B RSS, 0 B pinned).
    bool unmap(int64_t keep_cells, std::string& err);

    bool is_open() const { return !arrays_.empty(); }
    size_t num_arrays() const { return arrays_.size(); }
    uint8_t* array(size_t i) const { return arrays_[i].base; }

    int64_t cells() const { return cells_; }
    int64_t max_cells() const { return pages_ * page_cells_; }
    int64_t pages() const { return pages_; }
    int64_t page_cells() const { return page_cells_; }
    int64_t chunk_pages() const { return chunk_pages_; }
    int64_t chunk_cells() const { return chunk_pages_ * page_cells_; }
    int64_t mapped_chunks() const { return mapped_chunks_; }
    int64_t total_chunks() const { return total_chunks_; }

    uint64_t page_bytes(size_t i) const { return arrays_[i].page_bytes; }
    uint64_t chunk_bytes(size_t i) const { return arrays_[i].chunk_bytes; }
    uint64_t reserved_bytes(size_t i) const { return arrays_[i].reserved; }

    uint64_t mapped_bytes() const { return mapped_bytes_; }
    uint64_t bytes_for(int64_t cells) const;
    uint64_t grow_bytes(int64_t cells) const;
    uint64_t shrink_bytes(int64_t keep_cells) const;

    /// Chunk-boundary-safe `cudaMemcpyAsync`: splits transfers at `chunk_bytes` seams from the host array base
    /// (`byte_off` is the byte offset of the transfer start within the host array) so no single CUDA memcpy crosses
    /// two separately `cudaHostRegister`'d chunks.
    static cudaError_t copy_chunked_async(void* dst, const void* src, uint64_t byte_off, uint64_t bytes,
                                          uint64_t chunk_bytes, cudaMemcpyKind kind, cudaStream_t stream);

    /// Synchronous chunk-boundary-safe `cudaMemcpy`.
    static cudaError_t copy_chunked(void* dst, const void* src, uint64_t byte_off, uint64_t bytes,
                                    uint64_t chunk_bytes, cudaMemcpyKind kind);

private:
    struct Array {
        uint8_t* base = nullptr;
        uint64_t page_bytes = 0;
        uint64_t chunk_bytes = 0;
        uint64_t reserved = 0;
        uint64_t align = kKvHostPageBytes;
    };

    int64_t chunks_for(int64_t cells) const;
    uint64_t chunk_span(const Array& a, int64_t ci, uint64_t& off_out) const;

    std::vector<Array> arrays_;
    int64_t pages_ = 0;
    int64_t page_cells_ = 0;
    int64_t chunk_pages_ = 0;
    int64_t total_chunks_ = 0;
    int64_t mapped_chunks_ = 0;
    int64_t cells_ = 0;
    uint64_t mapped_bytes_ = 0;
    int device_ = 0;
    int numa_node_ = -1;
};

}  // namespace basalt::core
