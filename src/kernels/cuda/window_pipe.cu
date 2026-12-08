// src/kernels/cuda/window_pipe.cu - see include/basalt/kernels/window_pipe.hpp.
#include "basalt/kernels/window_pipe.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <cstdlib>

namespace basalt::kernels {
namespace {

void check_wp(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ int64_t seg_pos0(const GpuAcceptArgs& a, int sg) {
    if (a.d_prev_next_pos != nullptr) return a.d_prev_next_pos[sg];
    return a.pos0[sg];
}

__device__ __forceinline__ int64_t seg_rem(const GpuAcceptArgs& a, int sg) {
    if (a.d_prev_emit_n != nullptr) {
        const int64_t r = a.rem_tokens[sg] - (int64_t) a.d_prev_emit_n[sg];
        return r > 0 ? r : 1;
    }
    return a.rem_tokens[sg] > 0 ? a.rem_tokens[sg] : 1;
}

// Single-block kernel (n_segs warps, <= 512 threads): each warp evaluates one segment cleanly,
// __syncthreads() + __threadfence_system(), then thread 0 publishes done_epoch once.
__global__ void __launch_bounds__(kPipeMaxSegs * 32)
gpu_accept_window_kernel(const int32_t* __restrict__ win_tok, const int32_t* __restrict__ out_tok,
                         const GpuAcceptArgs a, GpuAcceptOut d_out, MappedWindowResult* m_res) {
    const int sg = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    __shared__ int32_t s_stop[kPipeMaxSegs];
    if (lane == 0 && sg < kPipeMaxSegs) s_stop[sg] = 0;
    __syncthreads();

    if (sg < a.n_segs) {
        const int r0 = a.d_row0_ovr != nullptr ? a.d_row0_ovr[sg] : a.row0[sg];
        const int n = min(a.d_len_ovr != nullptr ? a.d_len_ovr[sg] : a.len[sg], kPipeMaxT);
        const int64_t p0 = seg_pos0(a, sg);
        const int64_t rem = seg_rem(a, sg);

        if (lane < n && out_tok != nullptr) {
            const int32_t y = out_tok[r0 + lane];
            if (m_res != nullptr) m_res->outv[sg * kPipeMaxT + lane] = y;
        }
        __syncwarp();

        if (lane == 0) {
            int acc = 0;
            if (n > 1) {
                while (acc < n - 1 && win_tok[r0 + acc + 1] == out_tok[r0 + acc]) ++acc;
            }
            const int keep = acc + 1;
            int emit_n = 0;
            int stop_flag = 0;
            for (int j = 0; j <= acc; ++j) {
                const int32_t y = out_tok[r0 + j];
                ++emit_n;
                bool is_eos = false;
                for (int e = 0; e < a.n_eos; ++e) {
                    if (y == a.eos_ids[e]) { is_eos = true; break; }
                }
                if (is_eos || (int64_t) emit_n >= rem) {
                    stop_flag = 1;
                    break;
                }
            }
            const int commit_keep = stop_flag ? emit_n : keep;
            const int32_t anchor = out_tok[r0 + commit_keep - 1];
            const int64_t next_p = p0 + (int64_t) commit_keep;

            d_out.d_a[sg] = acc;
            d_out.d_keep[sg] = keep;
            d_out.d_commit_keep[sg] = commit_keep;
            d_out.d_emit_n[sg] = emit_n;
            d_out.d_stop[sg] = stop_flag;
            d_out.d_next_anchor[sg] = anchor;
            d_out.d_next_pos[sg] = next_p;
            s_stop[sg] = stop_flag;

            if (m_res != nullptr) {
                m_res->a[sg] = acc;
                m_res->keep[sg] = keep;
                m_res->commit_keep[sg] = commit_keep;
                m_res->emit_n[sg] = emit_n;
                m_res->stop_flag[sg] = stop_flag;
                m_res->next_anchor[sg] = anchor;
                m_res->next_pos[sg] = next_p;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t any_stop = 0;
        for (int s = 0; s < a.n_segs; ++s) any_stop |= s_stop[s];
        *d_out.d_any_stop = (uint32_t) any_stop;
        if (m_res != nullptr) {
            m_res->n_segs = a.n_segs;
            m_res->any_stop = any_stop;
            __threadfence_system();
            *(volatile uint32_t*) &m_res->done_epoch = a.epoch;
        }
    }
}

__global__ void gpu_penalty_ring_set_meta_kernel(int64_t* __restrict__ d_len, int64_t n,
                                                 int32_t* __restrict__ d_undo_head) {
    if (threadIdx.x == 0) {
        *d_len = n;
        *d_undo_head = 0;
    }
}

__global__ void __launch_bounds__(256)
gpu_penalty_ring_materialize_kernel(const GpuPenaltyBatchArgs a, const int32_t* __restrict__ win_tok,
                                    int32_t* __restrict__ hist_out) {
    const int row = (int) blockIdx.y;
    const int k = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= a.max_pen_h) return;

    int sg = -1;
    int t = 0;
    for (int s = 0; s < a.n_segs; ++s) {
        const int r0 = a.row0[s];
        const int sl = a.seg_len[s];
        if (row >= r0 && row < r0 + sl) {
            sg = s;
            t = row - r0;
            break;
        }
    }
    if (sg < 0) {
        hist_out[(size_t) row * (size_t) a.max_pen_h + k] = -1;
        return;
    }
    const int hl = a.pen_n[sg];
    const int32_t* ring = a.d_ring[sg];
    const int64_t* len_ptr = a.d_len[sg];
    const int left_pad = a.max_pen_h - hl;
    if (hl <= 0 || ring == nullptr || len_ptr == nullptr || k < left_pad) {
        hist_out[(size_t) row * (size_t) a.max_pen_h + k] = -1;
        return;
    }
    const int jk = k - left_pad;
    const int64_t n_tail = *len_ptr;
    const int64_t avail = n_tail + (int64_t) t + 1;
    const int take = (int) (avail < (int64_t) hl ? avail : (int64_t) hl);
    const int row_pad = hl - take;
    if (jk < row_pad) {
        hist_out[(size_t) row * (size_t) a.max_pen_h + k] = -1;
        return;
    }
    const int64_t i = avail - (int64_t) take + (int64_t) (jk - row_pad);
    const int32_t tok = i < n_tail ? ring[i & (kPenaltyRingCap - 1)] : win_tok[a.row0[sg] + (int) (i - n_tail)];
    hist_out[(size_t) row * (size_t) a.max_pen_h + k] = tok;
}

__global__ void __launch_bounds__(kPipeMaxSegs * 32)
gpu_penalty_ring_update_kernel(const GpuPenaltyBatchArgs a, const int32_t* __restrict__ win_tok,
                               const int32_t* __restrict__ d_commit_keep) {
    const int sg = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    if (sg >= a.n_segs) return;
    int32_t* ring = a.d_ring[sg];
    int64_t* len_ptr = a.d_len[sg];
    if (ring == nullptr || len_ptr == nullptr) return;
    const int keep = min(d_commit_keep != nullptr ? d_commit_keep[sg] : a.seg_len[sg], kPipeMaxT);
    if (keep <= 0) return;

    const int64_t old_len = *len_ptr;
    const int32_t h = *a.d_undo_head[sg];
    const int slot = h & (kPenaltyUndoDepth - 1);
    const int r0 = a.row0[sg];
    if (lane < keep) {
        const int64_t pos = old_len + (int64_t) lane;
        const int idx = (int) (pos & (kPenaltyRingCap - 1));
        a.d_undo_tok[sg][slot * kPipeMaxT + lane] = ring[idx];
        ring[idx] = win_tok[r0 + lane];
    }
    __syncwarp();
    if (lane == 0) {
        a.d_undo_old_len[sg][slot] = old_len;
        a.d_undo_count[sg][slot] = keep;
        *a.d_undo_head[sg] = h + 1;
        *len_ptr = old_len + (int64_t) keep;
    }
}

__global__ void gpu_penalty_ring_rollback_kernel(int32_t* ring, int64_t* len_ptr, int32_t* undo_tok,
                                                 int64_t* undo_old_len, int32_t* undo_count, int32_t* undo_head,
                                                 int64_t target_len, int32_t* d_ok) {
    if (threadIdx.x != 0) return;
    int64_t cur = *len_ptr;
    if (target_len >= cur) {
        *d_ok = target_len == cur ? 1 : 0;
        return;
    }
    int32_t h = *undo_head;
    int popped = 0;
    while (cur > target_len && popped < kPenaltyUndoDepth && h > 0) {
        const int slot = (h - 1) & (kPenaltyUndoDepth - 1);
        const int64_t old_l = undo_old_len[slot];
        const int32_t cnt = undo_count[slot];
        if (cur != old_l + (int64_t) cnt || cnt <= 0 || cnt > kPipeMaxT) break;
        const int32_t from_j = target_len > old_l ? (int32_t) (target_len - old_l) : 0;
        for (int32_t j = from_j; j < cnt; ++j) {
            const int64_t pos = old_l + (int64_t) j;
            ring[pos & (kPenaltyRingCap - 1)] = undo_tok[slot * kPipeMaxT + j];
        }
        cur = old_l + (int64_t) from_j;
        if (from_j > 0) {
            undo_count[slot] = from_j;
            break;
        }
        --h;
        ++popped;
    }
    *len_ptr = cur;
    *undo_head = h;
    *d_ok = (cur == target_len) ? 1 : 0;
}

__global__ void __launch_bounds__(kPipeMaxSegs * 32)
gpu_publish_draft_tokens_kernel(const GpuDraftPubArgs a, MappedDraftPub* m_pub) {
    const int sg = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const bool ran = (a.d_ran == nullptr || *a.d_ran != 0u);
    if (sg < a.n_segs && m_pub != nullptr) {
        const int nd = ran ? min(a.n_draft[sg], kPipeMaxT) : 0;
        if (lane == 0) {
            m_pub->n_draft[sg] = nd;
            m_pub->anchor[sg] = a.d_anchor != nullptr ? a.d_anchor[sg] : a.static_anchor[sg];
            m_pub->pos[sg] = a.d_pos != nullptr ? a.d_pos[sg] : a.static_pos[sg];
        }
        if (lane < nd) {
            const int32_t* ts = a.d_tokens[sg];
            const float* cs = a.d_conf[sg];
            m_pub->tokens[sg * kPipeMaxT + lane] = ts != nullptr ? ts[lane] : 0;
            m_pub->conf[sg * kPipeMaxT + lane] = cs != nullptr ? cs[lane] : 1.0f;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && m_pub != nullptr) {
        m_pub->n_segs = a.n_segs;
        __threadfence_system();
        *(volatile uint32_t*) &m_pub->done_epoch = a.epoch;
    }
}

__global__ void __launch_bounds__(32)
gpu_prepare_dflash2_meta_kernel(const int32_t* __restrict__ d_next_anchor, const int64_t* __restrict__ d_next_pos,
                                int block, int32_t* __restrict__ d_meta_out, bool tripled) {
    const int t = (int) threadIdx.x;
    const int32_t p0 = (int32_t) (*d_next_pos);
    if (t == 0) d_meta_out[0] = *d_next_anchor;
    if (tripled) {
        if (t < block) {
            const int32_t pt = p0 + t;
            d_meta_out[1 + 3 * t + 0] = pt;
            d_meta_out[1 + 3 * t + 1] = pt;
            d_meta_out[1 + 3 * t + 2] = pt;
        }
    } else {
        if (t == 0) d_meta_out[1] = p0;
    }
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
__global__ void gpu_set_cond_from_flags_kernel(unsigned long long handle, const uint32_t* d_any_stop,
                                                 const volatile uint32_t* m_host_yield_flag,
                                                 uint32_t* d_cond_out) {
    const bool stop = d_any_stop != nullptr && *d_any_stop != 0u;
    const bool yield = m_host_yield_flag != nullptr && *m_host_yield_flag != 0u;
    const uint32_t go = (!stop && !yield) ? 1u : 0u;
    if (d_cond_out != nullptr) *d_cond_out = go;
    cudaGraphSetConditional((cudaGraphConditionalHandle) handle, go);
}
#endif

}  // namespace

bool GpuAcceptOut::alloc(std::string& err) {
    if (d_alloc != nullptr) return true;
    // Layout: 6 * kPipeMaxSegs * int32 + 1 * uint32 (rounded up for 8B alignment) + kPipeMaxSegs * int64.
    const size_t i32_words = ((size_t) 6 * kPipeMaxSegs + 2) & ~(size_t) 1;
    const size_t bytes = i32_words * sizeof(int32_t) + (size_t) kPipeMaxSegs * sizeof(int64_t);
    if (cudaMalloc(&d_alloc, bytes) != cudaSuccess) {
        err = std::string("window_pipe: alloc GpuAcceptOut: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaMemset(d_alloc, 0, bytes) != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) {
        err = std::string("window_pipe: zero GpuAcceptOut: ") + cudaGetErrorString(cudaGetLastError());
        free();
        return false;
    }
    int32_t* p = static_cast<int32_t*>(d_alloc);
    d_a = p;            p += kPipeMaxSegs;
    d_keep = p;         p += kPipeMaxSegs;
    d_commit_keep = p;  p += kPipeMaxSegs;
    d_emit_n = p;       p += kPipeMaxSegs;
    d_stop = p;         p += kPipeMaxSegs;
    d_next_anchor = p;  p += kPipeMaxSegs;
    d_any_stop = reinterpret_cast<uint32_t*>(p);
    d_next_pos = reinterpret_cast<int64_t*>(static_cast<int32_t*>(d_alloc) + i32_words);
    return true;
}

void GpuAcceptOut::free() {
    if (d_alloc != nullptr) cudaFree(d_alloc);
    d_alloc = nullptr;
    d_a = d_keep = d_commit_keep = d_emit_n = d_stop = d_next_anchor = nullptr;
    d_any_stop = nullptr;
    d_next_pos = nullptr;
}

bool GpuPenaltyRing::alloc(std::string& err) {
    if (d_alloc != nullptr) return true;
    const size_t ring_b = (size_t) kPenaltyRingCap * sizeof(int32_t);
    const size_t undo_tok_b = (size_t) kPenaltyUndoDepth * kPipeMaxT * sizeof(int32_t);
    const size_t undo_cnt_b = (size_t) kPenaltyUndoDepth * sizeof(int32_t);
    const size_t scalars_b = 16 * sizeof(int32_t);   // 8-byte aligned tail for int64 scalars
    const size_t len_b = (1 + kPenaltyUndoDepth) * sizeof(int64_t);
    const size_t total = ring_b + undo_tok_b + undo_cnt_b + scalars_b + len_b;
    if (cudaMalloc(&d_alloc, total) != cudaSuccess) {
        err = std::string("window_pipe: alloc GpuPenaltyRing: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaMemset(d_alloc, 0, total) != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) {
        err = std::string("window_pipe: zero GpuPenaltyRing: ") + cudaGetErrorString(cudaGetLastError());
        free();
        return false;
    }
    if (cudaHostAlloc((void**) &h_stage, ring_b, cudaHostAllocDefault) != cudaSuccess) {
        err = std::string("window_pipe: alloc pinned stage: ") + cudaGetErrorString(cudaGetLastError());
        free();
        return false;
    }
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        err = std::string("window_pipe: create seed event: ") + cudaGetErrorString(cudaGetLastError());
        free();
        return false;
    }
    seed_ev_ = ev;
    seed_pending_ = false;
    uint8_t* p = static_cast<uint8_t*>(d_alloc);
    d_ring = reinterpret_cast<int32_t*>(p);          p += ring_b;
    d_undo_tok = reinterpret_cast<int32_t*>(p);      p += undo_tok_b;
    d_undo_count = reinterpret_cast<int32_t*>(p);    p += undo_cnt_b;
    d_undo_head = reinterpret_cast<int32_t*>(p);
    d_rb_ok = d_undo_head + 1;                       p += scalars_b;
    d_len = reinterpret_cast<int64_t*>(p);
    d_undo_old_len = d_len + 1;
    return true;
}

void GpuPenaltyRing::free() {
    if (seed_ev_ != nullptr) cudaEventDestroy(static_cast<cudaEvent_t>(seed_ev_));
    if (d_alloc != nullptr) cudaFree(d_alloc);
    if (h_stage != nullptr) cudaFreeHost(h_stage);
    seed_ev_ = nullptr;
    seed_pending_ = false;
    d_alloc = nullptr;
    h_stage = nullptr;
    d_ring = d_undo_tok = d_undo_count = d_undo_head = d_rb_ok = nullptr;
    d_len = d_undo_old_len = nullptr;
}

bool GpuPenaltyRing::seed(const int32_t* tokens, int64_t n, void* stream, std::string& err) {
    if (d_ring == nullptr && !alloc(err)) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (n > 0) {
        if (seed_pending_) {
            if (cudaEventSynchronize(static_cast<cudaEvent_t>(seed_ev_)) != cudaSuccess) {
                err = std::string("window_pipe: seed event sync: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            seed_pending_ = false;
        }
        const int64_t start = n > kPenaltyRingCap ? n - kPenaltyRingCap : 0;
        const int take = (int) (n - start);
        if (n <= kPenaltyRingCap) {
            std::memcpy(h_stage, tokens, (size_t) take * sizeof(int32_t));
        } else {
            for (int j = 0; j < take; ++j) {
                const int64_t idx = start + (int64_t) j;
                h_stage[idx & (kPenaltyRingCap - 1)] = tokens[idx];
            }
        }
        if (cudaMemcpyAsync(d_ring, h_stage, (size_t) take * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaEventRecord(static_cast<cudaEvent_t>(seed_ev_), st) != cudaSuccess) {
            err = std::string("window_pipe: seed copy: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        seed_pending_ = true;
    }
    gpu_penalty_ring_set_meta_kernel<<<1, 1, 0, st>>>(d_len, n, d_undo_head);
    check_wp("gpu_penalty_ring_seed");
    return true;
}

void gpu_accept_window(const int32_t* d_win_tokens, const int32_t* d_out_tokens, const GpuAcceptArgs& args,
                       const GpuAcceptOut& d_out, MappedWindowResult* m_res, void* stream) {
    if (args.n_segs < 1 || args.n_segs > kPipeMaxSegs) {
        basalt::log::error("basalt", "gpu_accept_window: n_segs out of range");
        std::exit(1);
    }
    gpu_accept_window_kernel<<<1, (unsigned) (args.n_segs * 32), 0, static_cast<cudaStream_t>(stream)>>>(
        d_win_tokens, d_out_tokens, args, d_out, m_res);
    check_wp("gpu_accept_window");
}

void gpu_penalty_ring_materialize(const GpuPenaltyBatchArgs& args, int total_rows, const int32_t* d_win_tokens,
                                  int32_t* d_hist_out, void* stream) {
    if (args.n_segs < 1 || args.n_segs > kPipeMaxSegs || args.max_pen_h <= 0 || total_rows <= 0) return;
    const dim3 grid((unsigned) ((args.max_pen_h + 255) / 256), (unsigned) total_rows);
    gpu_penalty_ring_materialize_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        args, d_win_tokens, d_hist_out);
    check_wp("gpu_penalty_ring_materialize");
}

void gpu_penalty_ring_update(const GpuPenaltyBatchArgs& args, const int32_t* d_win_tokens,
                             const int32_t* d_commit_keep, void* stream) {
    if (args.n_segs < 1 || args.n_segs > kPipeMaxSegs) return;
    gpu_penalty_ring_update_kernel<<<1, (unsigned) (args.n_segs * 32), 0, static_cast<cudaStream_t>(stream)>>>(
        args, d_win_tokens, d_commit_keep);
    check_wp("gpu_penalty_ring_update");
}

bool gpu_penalty_ring_rollback(const GpuPenaltyRing& ring, int64_t target_len, void* stream, bool& exact_ok,
                               std::string& err) {
    exact_ok = false;
    if (ring.d_ring == nullptr) { err = "gpu_penalty_ring_rollback: ring not allocated"; return false; }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    gpu_penalty_ring_rollback_kernel<<<1, 1, 0, st>>>(
        ring.d_ring, ring.d_len, ring.d_undo_tok, ring.d_undo_old_len, ring.d_undo_count, ring.d_undo_head,
        target_len, ring.d_rb_ok);
    int32_t h_ok = 0;
    if (cudaMemcpyAsync(&h_ok, ring.d_rb_ok, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        err = std::string("gpu_penalty_ring_rollback: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    exact_ok = h_ok != 0;
    return true;
}

void gpu_publish_draft_tokens(const GpuDraftPubArgs& args, MappedDraftPub* m_pub, void* stream) {
    if (args.n_segs < 1 || args.n_segs > kPipeMaxSegs || m_pub == nullptr) return;
    gpu_publish_draft_tokens_kernel<<<1, (unsigned) (args.n_segs * 32), 0, static_cast<cudaStream_t>(stream)>>>(
        args, m_pub);
    check_wp("gpu_publish_draft_tokens");
}

void gpu_prepare_dflash2_meta(const int32_t* d_next_anchor, const int64_t* d_next_pos, int block,
                              int32_t* d_meta_out, bool tripled, void* stream) {
    if (d_next_anchor == nullptr || d_next_pos == nullptr || d_meta_out == nullptr || block < 1 || block > 32) return;
    gpu_prepare_dflash2_meta_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        d_next_anchor, d_next_pos, block, d_meta_out, tripled);
    check_wp("gpu_prepare_dflash2_meta");
}

bool gpu_set_cond_from_flags(unsigned long long cond_handle, const uint32_t* d_any_stop,
                             const uint32_t* m_host_yield_flag, void* stream,
                             uint32_t* d_cond_out) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    gpu_set_cond_from_flags_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        cond_handle, d_any_stop, reinterpret_cast<const volatile uint32_t*>(m_host_yield_flag), d_cond_out);
    check_wp("gpu_set_cond_from_flags");
    return true;
#else
    (void) cond_handle; (void) d_any_stop; (void) m_host_yield_flag; (void) stream; (void) d_cond_out;
    return false;
#endif
}

bool alloc_mapped_host(size_t bytes, void** host_ptr, void** dev_ptr, std::string& err) {
    *host_ptr = nullptr;
    if (dev_ptr) *dev_ptr = nullptr;
    if (cudaHostAlloc(host_ptr, std::max<size_t>(bytes, 64), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        err = std::string("window_pipe: cudaHostAllocMapped: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    std::memset(*host_ptr, 0, std::max<size_t>(bytes, 64));
    if (dev_ptr && cudaHostGetDevicePointer(dev_ptr, *host_ptr, 0) != cudaSuccess) {
        err = std::string("window_pipe: cudaHostGetDevicePointer: ") + cudaGetErrorString(cudaGetLastError());
        cudaFreeHost(*host_ptr);
        *host_ptr = nullptr;
        return false;
    }
    return true;
}

void free_mapped_host(void* host_ptr) {
    if (host_ptr != nullptr) cudaFreeHost(host_ptr);
}

}  // namespace basalt::kernels
