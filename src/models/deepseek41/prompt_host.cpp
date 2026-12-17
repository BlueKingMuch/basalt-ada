// src/models/deepseek41/prompt_host.cpp - see prompt_host.hpp.
#include "models/deepseek41/prompt_host.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/log.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/models/deepseek41/vision.hpp"
#include "basalt/platform/memory.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/prefill_plan.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <numeric>
#include <type_traits>

namespace basalt::models::deepseek41 {

constexpr size_t kPage = platform::DirectFile::alignment();

core::FileReads::Blob PromptHost::blob(int64_t seq, uint64_t off, uint64_t bytes) const {
    const size_t head = (kPage - (uintptr_t) ring_ % kPage) % kPage;
    return {off, bytes, ring_ + head + (seq % ring_pieces) * slot + off % kPage, true};
}

uint64_t staged_stride(const ExpertLayer& e) {
    uint64_t unit = 1;
    for (int t : {e.gu_type, e.d_type}) {
        const uint64_t bs = ggml_type_size((ggml_type) t);
        unit = unit / std::gcd(unit, bs) * bs;
    }
    return (e.blob_bytes + unit - 1) / unit * unit;
}

PromptHost::~PromptHost() {
    std::string ignored;
    reads.wait(ignored);
    const auto& io = reads.stats();
    if (io.direct_bytes || io.cached_bytes)
        basalt::log::info("basalt deepseek41", "prefill file reads %llu direct bytes, %llu cached bytes, %llu staged bytes, "
                          "%.2f ms reading, %.2f ms waiting", (unsigned long long) io.direct_bytes,
                          (unsigned long long) io.cached_bytes, (unsigned long long) io.staged_bytes,
                          io.read_us / 1e3, io.wait_us / 1e3);
    for (void* p : {(void*) ring_, (void*) hx, (void*) hrows, (void*) engram_rows})
        if (p) cudaFreeHost(p);
    platform::free_aligned(act);
}

bool PromptHost::open(const DsModel& m, int slots, bool vision, std::string& err) {
    const Geometry& g = m.geo();
    const size_t n = (size_t) g.n_embd;
    for (const ExpertLayer& e : m.pack().experts)
        device_stride = std::max<size_t>(device_stride, staged_stride(e));
    slot = (device_stride + kPage - 1) / kPage * kPage + 2 * kPage;
    share_rows = prefillp::kShareRows;
    out_rows = share_rows * g.n_used;
    auto pin = [&](auto*& p, size_t bytes, unsigned flags) {
        if (bytes == 0) return true;
        void* v = nullptr;
        if (cudaHostAlloc(&v, bytes, flags) != cudaSuccess) return false;
        p = (std::remove_reference_t<decltype(p)>) v;
        pinned_ += bytes;
        return true;
    };
    constexpr unsigned kPortable = cudaHostAllocPortable, kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
    bool ok = pin(hx, (size_t) share_rows * n * 4, kPortable) && pin(hrows, (size_t) out_rows * n * 4, kMapped);
    act = ok ? (uint8_t*) platform::alloc_aligned(kernels::cpu::kNativeActBytes * (size_t) share_rows, 64) : nullptr;
    if (!ok || !act) {
        cudaGetLastError();
        err = "deepseek41: out of host memory for the prompt path's buffers";
        return false;
    }
    bytes_ = pinned_ + kernels::cpu::kNativeActBytes * (size_t) share_rows;
    // pages written once now, so the free memory the tier reads already lacks them
    auto take = [&](auto& v, size_t count) {
        v.assign(count, 0);
        bytes_ += count * sizeof(v[0]);
    };
    take(embed, (size_t) prefillp::kEmbedRows * kHcMult * n);
    const EngramInfo& en = m.pack().engram;
    if (!en.layers.empty()) {
        const size_t cols = (size_t) en.hash.n_cols();
        // pinned: the staging pieces' H2D copies must be able to run under the layers beside them
        const size_t rows_bytes = (size_t) prefillp::kEngramRows * cols * en.row_values * sizeof(float);
        if (!pin(engram_rows, rows_bytes, kPortable)) {
            err = "deepseek41: out of host memory for the Engram staging pieces";
            return false;
        }
        bytes_ += rows_bytes;
        engram_layer = (size_t) prefillp::kWideChunk * cols * en.row_bytes;
        for (std::vector<uint8_t>& r : engram_raw) take(r, engram_layer * en.layers.size());
    }
    // a picture's decode and patch rows grow in its slot's vectors while it is read and are freed with images_done: standing
    // buffers sized for the largest picture would take RAM from the experts' homes at rest
    if (vision) images_.resize((size_t) slots);
    return true;
}

bool PromptHost::set_ring(int pieces, std::string& err) {
    if (pieces == ring_pieces) return true;
    const auto bytes = [&](int n) -> size_t { return n ? (size_t) n * slot + kPage - 1 : 0; };
    if (ring_) cudaFreeHost(ring_);
    pinned_ -= bytes(ring_pieces);
    bytes_ -= bytes(ring_pieces);
    ring_ = nullptr;
    ring_pieces = 0;
    if (pieces && cudaHostAlloc((void**) &ring_, bytes(pieces), cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        err = "deepseek41: out of host memory for the prompt path's ring";
        return false;
    }
    ring_pieces = pieces;
    pinned_ += bytes(pieces);
    bytes_ += bytes(pieces);
    return true;
}

PromptHost::Image* PromptHost::take_image() {
    return images_taken_ < (int) images_.size() ? &images_[(size_t) images_taken_++] : nullptr;
}

}  // namespace basalt::models::deepseek41
