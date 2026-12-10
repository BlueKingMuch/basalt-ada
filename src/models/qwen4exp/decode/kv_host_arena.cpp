// src/models/qwen4exp/decode/kv_host_arena.cpp - prefix-elastic 4K/2M-aligned Tier-2 host RAM arena.
#include "basalt/models/qwen4exp/decode/kv_host_arena.hpp"
#include "basalt/core/device_copy.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <numeric>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace basalt::core {

namespace {

std::atomic<uint64_t> g_kv_host_pinned{0};

uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
}

uint64_t gcd_u64(uint64_t a, uint64_t b) {
    while (b != 0) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

uint64_t lcm_u64(uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) return 0;
    return (a / gcd_u64(a, b)) * b;
}

#if defined(__linux__)
int gpu_numa_node_linux(int dev) {
    if (dev < 0 || dev >= 16) return -1;
    static std::atomic<int> cache[16] = {
        -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2
    };
    const int cached = cache[dev].load(std::memory_order_relaxed);
    if (cached != -2) return cached;

    int res = -1;
    bool multi_numa = false;
    {
        std::ifstream f("/sys/devices/system/node/online");
        std::string line;
        if (std::getline(f, line)) {
            multi_numa = (line.find(',') != std::string::npos || line.find('-') != std::string::npos);
        }
    }
    if (multi_numa) {
        char bdf[32] = {};
        if (cudaDeviceGetPCIBusId(bdf, (int) sizeof(bdf), dev) == cudaSuccess) {
            for (char& ch : bdf) ch = (char) std::tolower((unsigned char) ch);
            const std::string path = std::string("/sys/bus/pci/devices/") + bdf + "/numa_node";
            std::ifstream nf(path);
            int node = -1;
            if (nf >> node && node >= 0 && node < 64) res = node;
        } else {
            (void) cudaGetLastError();
        }
    }
    cache[dev].store(res, std::memory_order_relaxed);
    return res;
}
#endif

}  // namespace

uint64_t kv_host_pinned_bytes() {
    return g_kv_host_pinned.load(std::memory_order_relaxed);
}

void kv_host_pinned_bytes_add(uint64_t bytes) {
    if (bytes > 0) g_kv_host_pinned.fetch_add(bytes, std::memory_order_relaxed);
}

void kv_host_pinned_bytes_sub(uint64_t bytes) {
    if (bytes == 0) return;
    uint64_t cur = g_kv_host_pinned.load(std::memory_order_relaxed);
    while (cur > 0) {
        const uint64_t next = cur >= bytes ? cur - bytes : 0;
        if (g_kv_host_pinned.compare_exchange_weak(cur, next, std::memory_order_relaxed)) break;
    }
}

bool kv_host_arena_supported(int device) {
#if defined(__linux__)
    int dev = device;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (dev < 0 || dev >= 16) return false;
    static std::atomic<int> cache[16] = {
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
    };
    const int cached = cache[dev].load(std::memory_order_relaxed);
    if (cached >= 0) return cached != 0;

    int can_use = 0;
    const cudaError_t e = cudaDeviceGetAttribute(&can_use, cudaDevAttrCanUseHostPointerForRegisteredMem, dev);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const int val = (can_use == 1) ? 1 : 0;
    cache[dev].store(val, std::memory_order_relaxed);
    return val != 0;
#else
    (void) device;
    return false;
#endif
}

KvHostArena::~KvHostArena() {
    close();
}

int64_t KvHostArena::chunks_for(int64_t cells) const {
    if (cells <= 0 || pages_ <= 0 || page_cells_ <= 0 || chunk_pages_ <= 0) return 0;
    const int64_t want_pages = std::min<int64_t>(pages_, (cells + page_cells_ - 1) / page_cells_);
    return std::min<int64_t>(total_chunks_, (want_pages + chunk_pages_ - 1) / chunk_pages_);
}

uint64_t KvHostArena::chunk_span(const Array& a, int64_t ci, uint64_t& off_out) const {
    const int64_t p0 = ci * chunk_pages_;
    const int64_t p1 = std::min<int64_t>(pages_, p0 + chunk_pages_);
    off_out = (uint64_t) p0 * a.page_bytes;
    const uint64_t raw_end = (uint64_t) p1 * a.page_bytes;
    const uint64_t end = std::min<uint64_t>(a.reserved, align_up_u64(raw_end, kKvHostPageBytes));
    return end > off_out ? (end - off_out) : 0;
}

bool KvHostArena::open(const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells, int device,
                       std::string& err, int64_t chunk_cells) {
    close();
#if !defined(__linux__)
    (void) page_bytes; (void) pages; (void) page_cells; (void) device; (void) chunk_cells;
    err = "KvHostArena: prefix-elastic host arena requires Linux mmap/mprotect";
    return false;
#else
    if (pages <= 0 || page_cells <= 0 || page_bytes.empty()) {
        err = "KvHostArena: empty layout";
        return false;
    }
    int dev = device;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "KvHostArena: cudaGetDevice failed";
        return false;
    }
    if (!kv_host_arena_supported(dev)) {
        err = "KvHostArena: device does not support host pointer identity for registered memory";
        return false;
    }

    // Ensure every chunk boundary is an exact multiple of 4096 B across all sub-arrays so mprotect /
    // cudaHostRegister ranges never overlap and every 1024-cell extent stays 4096 B-aligned.
    uint64_t min_chunk_pages = 1;
    for (uint64_t pb : page_bytes) {
        if (pb == 0) {
            err = "KvHostArena: zero page_bytes";
            return false;
        }
        const uint64_t step = kKvHostPageBytes / gcd_u64(kKvHostPageBytes, pb);
        min_chunk_pages = lcm_u64(min_chunk_pages, step);
        if (min_chunk_pages == 0 || min_chunk_pages > (uint64_t) pages) {
            min_chunk_pages = (uint64_t) pages;
            break;
        }
    }
    int64_t req_chunk_pages = chunk_cells > 0 ? std::max<int64_t>(1, (chunk_cells + page_cells - 1) / page_cells)
                                              : std::max<int64_t>(1, kKvHostChunkCells / page_cells);
    int64_t cp = (int64_t) align_up_u64((uint64_t) req_chunk_pages, min_chunk_pages);
    if (cp <= 0 || cp > pages) cp = pages;

    pages_ = pages;
    page_cells_ = page_cells;
    chunk_pages_ = cp;
    total_chunks_ = (pages_ + chunk_pages_ - 1) / chunk_pages_;
    mapped_chunks_ = 0;
    cells_ = 0;
    mapped_bytes_ = 0;
    device_ = dev;
    numa_node_ = gpu_numa_node_linux(dev);

    arrays_.reserve(page_bytes.size());
    for (uint64_t pb : page_bytes) {
        const uint64_t raw_total = pb * (uint64_t) pages_;
        const uint64_t want_min = align_up_u64(raw_total, kKvHostPageBytes);
        const uint64_t align = (want_min >= kKvHostHugeBytes) ? kKvHostHugeBytes : kKvHostPageBytes;
        const uint64_t reserved = align_up_u64(want_min, align);
        const size_t alloc_sz = (align > kKvHostPageBytes) ? (size_t) (reserved + align) : (size_t) reserved;

        void* raw = ::mmap(nullptr, alloc_sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) {
            err = std::string("KvHostArena: mmap(PROT_NONE) failed (") + std::strerror(errno) + ")";
            close();
            return false;
        }
        const uintptr_t raw_addr = (uintptr_t) raw;
        const uintptr_t aligned_addr = (raw_addr + align - 1) & ~(align - 1);
        const size_t lead = (size_t) (aligned_addr - raw_addr);
        const size_t trail = alloc_sz - lead - (size_t) reserved;
        if (lead > 0) ::munmap(raw, lead);
        if (trail > 0) ::munmap((void*) (aligned_addr + (size_t) reserved), trail);

        Array a;
        a.base = (uint8_t*) aligned_addr;
        a.page_bytes = pb;
        a.chunk_bytes = (uint64_t) chunk_pages_ * pb;
        a.reserved = reserved;
        a.align = align;
        arrays_.push_back(a);
    }
    return true;
#endif
}

bool KvHostArena::map(int64_t cells, std::string& err) {
#if !defined(__linux__)
    (void) cells;
    err = "KvHostArena: not supported on this platform";
    return false;
#else
    if (arrays_.empty()) {
        err = "KvHostArena: not open";
        return false;
    }
    const int64_t want = chunks_for(cells);
    if (want <= mapped_chunks_) return true;

    for (int64_t ci = mapped_chunks_; ci < want; ++ci) {
        size_t reg_done = 0;
        uint64_t chunk_added = 0;
        auto rollback_chunk = [&]() {
            for (size_t ai = 0; ai < reg_done; ++ai) {
                uint64_t off = 0;
                const uint64_t len = chunk_span(arrays_[ai], ci, off);
                if (len == 0) continue;
                void* ptr = arrays_[ai].base + off;
                (void) cudaHostUnregister(ptr);
                (void) ::madvise(ptr, (size_t) len, MADV_DONTNEED);
                (void) ::mprotect(ptr, (size_t) len, PROT_NONE);
            }
            if (chunk_added > 0) {
                mapped_bytes_ -= chunk_added;
                kv_host_pinned_bytes_sub(chunk_added);
            }
        };

        for (size_t ai = 0; ai < arrays_.size(); ++ai) {
            const Array& a = arrays_[ai];
            uint64_t off = 0;
            const uint64_t len = chunk_span(a, ci, off);
            if (len == 0) {
                ++reg_done;
                continue;
            }
            void* ptr = a.base + off;
            if (::mprotect(ptr, (size_t) len, PROT_READ | PROT_WRITE) != 0) {
                err = std::string("KvHostArena: mprotect(RW) failed (") + std::strerror(errno) + ")";
                rollback_chunk();
                return false;
            }
            if (len >= kKvHostHugeBytes && (((uintptr_t) ptr) % kKvHostHugeBytes) == 0) {
                (void) ::madvise(ptr, (size_t) len, MADV_HUGEPAGE);
            }
#if defined(SYS_mbind)
            if (numa_node_ >= 0 && numa_node_ < 64) {
                constexpr int kMpolPreferred = 1;
                unsigned long nodemask = 1ul << (unsigned) numa_node_;
                (void) ::syscall(SYS_mbind, ptr, (size_t) len, kMpolPreferred, &nodemask,
                                 (unsigned long) (numa_node_ + 2), 0ul);
            }
#endif
            const cudaError_t re = cudaHostRegister(ptr, (size_t) len, cudaHostRegisterMapped | cudaHostRegisterPortable);
            if (re != cudaSuccess) {
                (void) cudaGetLastError();
                (void) ::madvise(ptr, (size_t) len, MADV_DONTNEED);
                (void) ::mprotect(ptr, (size_t) len, PROT_NONE);
                err = std::string("KvHostArena: cudaHostRegister failed (") + cudaGetErrorString(re) + ")";
                rollback_chunk();
                return false;
            }
            // Verify UVA host-pointer identity (invariant R2) on first chunk of each array.
            if (ci == 0) {
                void* dp = nullptr;
                const cudaError_t pe = cudaHostGetDevicePointer(&dp, ptr, 0);
                if (pe != cudaSuccess || dp != ptr) {
                    (void) cudaGetLastError();
                    (void) cudaHostUnregister(ptr);
                    (void) ::madvise(ptr, (size_t) len, MADV_DONTNEED);
                    (void) ::mprotect(ptr, (size_t) len, PROT_NONE);
                    err = "KvHostArena: registered host memory does not preserve UVA pointer identity";
                    rollback_chunk();
                    return false;
                }
            }
            ++reg_done;
            chunk_added += len;
            mapped_bytes_ += len;
            kv_host_pinned_bytes_add(len);
        }
        mapped_chunks_ = ci + 1;
        cells_ = std::min<int64_t>(pages_, mapped_chunks_ * chunk_pages_) * page_cells_;
    }
    return true;
#endif
}

bool KvHostArena::unmap(int64_t keep_cells, std::string& err) {
#if !defined(__linux__)
    (void) keep_cells; (void) err;
    return true;
#else
    if (arrays_.empty()) return true;
    const int64_t want = chunks_for(keep_cells);
    if (want >= mapped_chunks_) return true;

    if (const cudaError_t se = cudaDeviceSynchronize(); se != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("KvHostArena: cudaDeviceSynchronize before unmap failed (") + cudaGetErrorString(se) + ")";
        return false;
    }

    for (int64_t ci = mapped_chunks_ - 1; ci >= want; --ci) {
        for (size_t ai = 0; ai < arrays_.size(); ++ai) {
            const Array& a = arrays_[ai];
            uint64_t off = 0;
            const uint64_t len = chunk_span(a, ci, off);
            if (len == 0) continue;
            void* ptr = a.base + off;
            const cudaError_t ue = cudaHostUnregister(ptr);
            if (ue != cudaSuccess) {
                (void) cudaGetLastError();
                if (err.empty()) {
                    err = std::string("KvHostArena: cudaHostUnregister failed (") + cudaGetErrorString(ue) + ")";
                }
            }
            (void) ::madvise(ptr, (size_t) len, MADV_DONTNEED);
            (void) ::mprotect(ptr, (size_t) len, PROT_NONE);
            mapped_bytes_ = mapped_bytes_ >= len ? (mapped_bytes_ - len) : 0;
            kv_host_pinned_bytes_sub(len);
        }
        mapped_chunks_ = ci;
        cells_ = std::min<int64_t>(pages_, mapped_chunks_ * chunk_pages_) * page_cells_;
    }
    return err.empty();
#endif
}

void KvHostArena::close() {
#if defined(__linux__)
    if (!arrays_.empty()) {
        std::string ign;
        (void) unmap(0, ign);
        for (const Array& a : arrays_) {
            if (a.base != nullptr && a.reserved > 0) ::munmap(a.base, (size_t) a.reserved);
        }
    }
#endif
    arrays_.clear();
    pages_ = 0;
    page_cells_ = 0;
    chunk_pages_ = 0;
    total_chunks_ = 0;
    mapped_chunks_ = 0;
    cells_ = 0;
    mapped_bytes_ = 0;
    numa_node_ = -1;
}

uint64_t KvHostArena::bytes_for(int64_t cells) const {
    const int64_t want = chunks_for(cells);
    if (want <= 0) return 0;
    uint64_t total = 0;
    for (int64_t ci = 0; ci < want; ++ci) {
        for (const Array& a : arrays_) {
            uint64_t off = 0;
            total += chunk_span(a, ci, off);
        }
    }
    return total;
}

uint64_t KvHostArena::grow_bytes(int64_t cells) const {
    const uint64_t want = bytes_for(cells);
    return want > mapped_bytes_ ? (want - mapped_bytes_) : 0;
}

uint64_t KvHostArena::shrink_bytes(int64_t keep_cells) const {
    const uint64_t want = bytes_for(keep_cells);
    return mapped_bytes_ > want ? (mapped_bytes_ - want) : 0;
}

cudaError_t KvHostArena::copy_chunked_async(void* dst, const void* src, uint64_t byte_off, uint64_t bytes,
                                            uint64_t chunk_bytes, cudaMemcpyKind kind, cudaStream_t stream) {
    if (bytes == 0) return cudaSuccess;
    if (chunk_bytes == 0) return cudaMemcpyAsync(dst, src, (size_t) bytes, kind, stream);
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    uint64_t done = 0;
    while (done < bytes) {
        const uint64_t pos = byte_off + done;
        const uint64_t to_seam = chunk_bytes - (pos % chunk_bytes);
        const uint64_t step = std::min<uint64_t>(bytes - done, to_seam);
        const cudaError_t e = cudaMemcpyAsync(d + done, s + done, (size_t) step, kind, stream);
        if (e != cudaSuccess) return e;
        done += step;
    }
    return cudaSuccess;
}

cudaError_t KvHostArena::copy_chunked(void* dst, const void* src, uint64_t byte_off, uint64_t bytes,
                                      uint64_t chunk_bytes, cudaMemcpyKind kind) {
    if (bytes == 0) return cudaSuccess;
    if (chunk_bytes == 0) return basalt::core::device_copy(dst, src, (size_t) bytes, kind);
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    uint64_t done = 0;
    while (done < bytes) {
        const uint64_t pos = byte_off + done;
        const uint64_t to_seam = chunk_bytes - (pos % chunk_bytes);
        const uint64_t step = std::min<uint64_t>(bytes - done, to_seam);
        const cudaError_t e = basalt::core::device_copy(d + done, s + done, (size_t) step, kind);
        if (e != cudaSuccess) return e;
        done += step;
    }
    return cudaSuccess;
}

}  // namespace basalt::core
