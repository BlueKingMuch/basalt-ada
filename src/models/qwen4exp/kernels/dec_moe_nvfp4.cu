// Device-planned NVFP4 experts. A tile pairs eight gate and eight up rows in one integer MMA;
// four such tiles give a warp one complete SwiGLU block for the down projection.
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/kernels/global_ptr.cuh"
#include "basalt/log.hpp"
#include "../../../kernels/cuda/nvfp4_q8.cuh"

#include <algorithm>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kDmNvSubblocks = 32;  // 512 input values, the scalar row dot's 32 independent lanes
constexpr int kDmNvRowBytes = kDmNvSubblocks / 4 * sizeof(block_nvfp4);
struct DmNvTile {
    alignas(16) uint8_t weights[2][16][kDmNvRowBytes + 8];
    float sum[8][16][9];  // entry, matrix row, partial of one warp
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void dm_nvfp4_copy(DmNvTile& sm, int slot, const uint8_t* a, const uint8_t* b,
                                               int row_bytes, int first, int width) {
    const int row = threadIdx.x >> 4;
    const uint8_t* src = (row < 8 ? a : b) + (row & 7) * row_bytes + first / 4 * sizeof(block_nvfp4);
    uint8_t* dst = sm.weights[slot][row];
    const int bytes = width / 4 * sizeof(block_nvfp4);
#pragma unroll
    for (int off = 8 * (threadIdx.x & 15); off < kDmNvRowBytes; off += 128) {
        if (off < bytes)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::
                         "r"((unsigned) __cvta_generic_to_shared(dst + off)), "l"(src + off) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Scalar reference order: each warp handles one of eight sub-blocks for each of the four
// accumulators that span 32 sub-blocks. The block reduces the same sixteen-, eight-, four-,
// two- and one-lane pairs as warp_sum and row_dot_sub8.
__device__ __forceinline__ void dm_nvfp4_tile(DmNvTile& sm, const uint8_t* a, const uint8_t* b,
                                               int row_bytes, int subblocks, const block_q8_1* xg,
                                               const block_q8_1* x0, const block_q8_1* x1) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    float sums[4][4] = {};
    dm_nvfp4_copy(sm, 0, a, b, row_bytes, 0, min(kDmNvSubblocks, subblocks));
    for (int first = 0, slot = 0; first < subblocks; first += kDmNvSubblocks, slot ^= 1) {
        const int next = first + kDmNvSubblocks;
        if (next < subblocks) {
            dm_nvfp4_copy(sm, slot ^ 1, a, b, row_bytes, next, min(kDmNvSubblocks, subblocks - next));
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int sub = warp + 8 * j, k = first + sub;
            if (k >= subblocks) break;
            const auto* wa = reinterpret_cast<const block_nvfp4*>(sm.weights[slot][g]) + sub / 4;
            const auto* wb = reinterpret_cast<const block_nvfp4*>(sm.weights[slot][8 + g]) + sub / 4;
            const int s = sub & 3, y = k >> 1;
            const uint32_t av = nvfp4_frag_s8(wa, s, t), bv = nvfp4_frag_s8(wb, s, t);
            const uint32_t x = reinterpret_cast<const uint32_t*>(xg[y].qs)[4 * (s & 1) + t];
            int dot[4];
            mma_s8_k16(dot, av, bv, x);
            const float sa = nvfp4_scale_dev(wa->d[s]), sb = nvfp4_scale_dev(wb->d[s]);
            const float d0 = __low2float(x0[y].ds), d1 = __low2float(x1[y].ds);
            sums[j][0] += d0 * sa * (float) dot[0];
            sums[j][1] += d1 * sa * (float) dot[1];
            sums[j][2] += d0 * sb * (float) dot[2];
            sums[j][3] += d1 * sb * (float) dot[3];
        }
        __syncthreads();
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int col = 2 * t + (q & 1), row = g + 8 * (q >> 1);
        sm.sum[col][row][warp] = __fadd_rn(__fadd_rn(sums[0][q], sums[2][q]),
                                            __fadd_rn(sums[1][q], sums[3][q]));
    }
    __syncthreads();
}

__device__ __forceinline__ float dm_nvfp4_sum(const float* p) {
    return ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
}

__device__ __forceinline__ float dm_nvfp4_act(const NativeExpertLayout& L, float g, float u) {
    if (L.gate_softcap > 0.0f || L.up_softcap > 0.0f) {
        const float cg = L.gate_softcap > 0.0f ? L.gate_softcap * tanhf(q8_1_fdiv_rn(g, L.gate_softcap)) : g;
        const float cu = L.up_softcap > 0.0f ? L.up_softcap * tanhf(q8_1_fdiv_rn(u, L.up_softcap)) : u;
        return __fmul_rn(__fmul_rn(cg, q8_1_frcp_rn(1.0f + expf(-g))), cu);
    }
    if (L.swiglu_limit > 0.0f) {
        g = fminf(g, L.swiglu_limit);
        u = fmaxf(fminf(u, L.swiglu_limit), -L.swiglu_limit);
        return __fmul_rn(q8_1_fdiv_rn(g, 1.0f + expf(-g)), u);
    }
    return __fmul_rn(q8_1_fdiv_rn(g, 1.0f + __expf(-g)), u);
}
#endif

template<bool GU>
__global__ void __launch_bounds__(256, 3) dm_nvfp4_mma_kernel(moe::TilePlan P, NativeExpertLayout L,
                                                              const block_q8_1* xq, block_q8_1* hq, float* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ DmNvTile sm;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    constexpr int rows = GU ? 32 : 16;
    const int nx = (int) (GU ? L.n_ff : L.n_embd) / rows;
    const int groups = *P.n_groups, k = (int) (GU ? L.n_embd : L.n_ff);
    int group = 0, tile_base = 0;
    for (int item = blockIdx.x; group < groups; item += gridDim.x) {
        const int tile_index = item / nx;
        int begin = P.start[group], end = P.start[group + 1];
        while (tile_index >= tile_base + (end - begin + 7) / 8) {
            tile_base += (end - begin + 7) / 8;
            if (++group >= groups) return;
            begin = end;
            end = P.start[group + 1];
        }
        const int row = (item - tile_index * nx) * rows;
        const uint8_t* blob = global_at<const uint8_t>(P.ptr[group]);
        const float* scale = reinterpret_cast<const float*>(blob + L.bytes - 16);
        const int e = begin + 8 * (tile_index - tile_base), n = min(8, end - e);
        const auto entry = [&](int col) {
            const int at = e + min(col, n - 1);
            return xq + (size_t) (GU ? P.tok[at] : at) * (k / 32);
        };
        const block_q8_1* xg = entry(g);
        const block_q8_1* x0 = entry(2 * t);
        const block_q8_1* x1 = entry(2 * t + 1);
        if constexpr (GU) {
            float gate = 0.0f, up = 0.0f;
#pragma unroll 1
            for (int tile = 0; tile < 4; ++tile) {
                const uint8_t* a = blob + (size_t) (row + 8 * tile) * L.gu_row;
                dm_nvfp4_tile(sm, a, a + L.up_off, (int) L.gu_row, k / 16, xg, x0, x1);
                if (lane / 8 == tile) {
                    gate = dm_nvfp4_sum(sm.sum[warp][lane & 7]) * scale[0];
                    up = dm_nvfp4_sum(sm.sum[warp][8 + (lane & 7)]) * scale[1];
                }
                __syncthreads();
            }
            __shared__ block_q8_1 hidden[8];
            q8_1_store(dm_nvfp4_act(L, gate, up), hidden, threadIdx.x);
            __syncthreads();
            if (warp < n && lane < (int) sizeof(block_q8_1) / 4) {
                const size_t at = ((size_t) (e + warp) * L.n_ff + row) / 32;
                reinterpret_cast<uint32_t*>(hq + at)[lane] = reinterpret_cast<const uint32_t*>(hidden + warp)[lane];
            }
            __syncthreads();
        } else {
            const uint8_t* a = blob + L.down_off + (size_t) row * L.d_row;
            dm_nvfp4_tile(sm, a, a + 8 * L.d_row, (int) L.d_row, k / 16, xg, x0, x1);
            if (warp < n && lane < rows)
                out[(size_t) P.dst[e + warp] * L.n_embd + row + lane] = dm_nvfp4_sum(sm.sum[warp][lane]) * scale[2];
            __syncthreads();
        }
    }
#else
    __trap();
#endif
}

// A short row group leaves most of the IMMA tile's eight activation columns empty. Select the
// path on the device so a replay's routing can change without a new graph or a host count read.
__global__ void dm_nvfp4_select_kernel(moe::TilePlan P, int* selected) {
    const int groups = *P.n_groups;
    int tiles = 0;
    for (int g = threadIdx.x; g < groups; g += 32)
        tiles += (P.start[g + 1] - P.start[g] + 7) / 8;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) tiles += ptx_shfl_xor_sync(0xffffffffu, tiles, d);
    if (threadIdx.x == 0) {
        const int entries = P.start[groups] - P.start[0];
        // A routed window needs enough occupied MMA columns and ready row tiles to
        // amortize both the weight copies and the activation reductions.
        const bool mma = entries >= 32 && entries >= 6 * tiles &&
                         (entries >= 12 * groups || (entries >= 64 && entries >= 8 * groups));
        selected[0] = mma ? 0 : groups;
        selected[1] = mma ? groups : 0;
    }
}

// Keep one eighth of SM capacity for concurrent shared experts. The cached launch geometry
// depends only on the active device and kernel resources and is constant through graph replay.
struct DmNvGrid { int device = -1, gu = 0, down = 0; };

DmNvGrid dm_nvfp4_grid() {
    static thread_local DmNvGrid grids[64];
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return {};
    DmNvGrid& cached = grids[dev];
    if (cached.device == dev) return cached;
    DmNvGrid grid;
    grid.device = dev;
    int major = 0, minor = 0, sms = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
        major == 8 && minor == 9 &&
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
        int gu = 0, down = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&gu, dm_nvfp4_mma_kernel<true>, 256, 0) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&down, dm_nvfp4_mma_kernel<false>, 256, 0) == cudaSuccess) {
            grid.gu = (sms - sms / 8) * gu;
            grid.down = (sms - sms / 8) * down;
        }
    }
    cached = grid;
    return grid;
}

}  // namespace

bool dec_moe_nvfp4_ok(const NativeExpertLayout& L) {
    return L.gu_type == 40 && L.up_type == 40 && L.d_type == 40 && (L.n_ff == 512 || L.n_ff == 640) &&
           L.n_embd > 0 && L.n_embd % 128 == 0 && !L.gelu && L.div == 0 &&
           !iq_old_kernels() && !native_grouped_v1() && native_expert_phase() == 0 && dm_nvfp4_grid().gu > 0;
}

void dec_moe_nvfp4_grouped(const NativeExpertLayout& L, const moe::TilePlan& P, const void* input,
                           void* scratch, float* out, void* stream_ptr) {
    if (P.pairs <= 0) return;
    // A window capped at 32 pairs cannot amortize routing selection on scattered experts.
    if (P.pairs <= 32) {
        native_expert_grouped(L, P.ptr, P.start, P.n_groups, P.dst, P.tok, P.pairs, P.pairs,
                              input, scratch, out, stream_ptr);
        return;
    }
    const DmNvGrid grid = dm_nvfp4_grid();
    auto stream = static_cast<cudaStream_t>(stream_ptr);
    const size_t f = (size_t) P.pairs * L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    auto* hq = reinterpret_cast<block_q8_1*>(static_cast<uint8_t*>(scratch) + 3 * fa);
    // With these activation modes native_expert_grouped quantizes directly from the gate/up
    // rows. Its reserved, unused float activation buffer holds the two fixed-address counts.
    auto* selected = reinterpret_cast<int*>(static_cast<uint8_t*>(scratch) + 2 * fa);
    dm_nvfp4_select_kernel<<<1, 32, 0, stream>>>(P, selected);
    native_expert_grouped(L, P.ptr, P.start, selected, P.dst, P.tok, P.pairs, P.pairs,
                          input, scratch, out, stream, std::min(P.pairs, 8));
    const moe::TilePlan dense{P.ptr, P.start, selected + 1, P.dst, P.tok, P.pairs};
    const int gu = std::min(grid.gu, P.pairs * (int) L.n_ff / 32);
    dm_nvfp4_mma_kernel<true><<<gu, 256, 0, stream>>>(dense, L, static_cast<const block_q8_1*>(input), hq, nullptr);
    const int down = std::min(grid.down, P.pairs * (int) L.n_embd / 16);
    dm_nvfp4_mma_kernel<false><<<down, 256, 0, stream>>>(dense, L, hq, nullptr, out);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "dec_moe_nvfp4: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
