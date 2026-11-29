// tests/kernels/nvfp4_planes_test.cpp - kernels::nvfp4p::from_blocks: every value's E2M1 code and UE4M3 scale of a random
// ggml NVFP4 matrix land where nvfp4_planes.hpp says, and dequantize to the same floats as artifact/dequant.hpp's blocks;
// from_q8 into planes padded past its rows: byte for byte the planes of the matrix with zero rows appended.
// Exit 77 without a GPU.
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <random>
#include <vector>

namespace p = basalt::kernels::nvfp4p;

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    const int64_t rows = 256, K = 640;
    std::mt19937 rng(4);
    std::vector<uint8_t> blk(p::bytes(rows, K));
    for (auto& b : blk) b = (uint8_t) rng();
    for (size_t i = 0; i < blk.size(); i += 36)
        for (int s = 0; s < 4; ++s) blk[i + s] = (uint8_t) (rng() % 0x7F);
    void *d_b, *d_p;
    cudaMalloc(&d_b, blk.size());
    cudaMalloc(&d_p, blk.size());
    cudaMemcpy(d_b, blk.data(), blk.size(), cudaMemcpyHostToDevice);
    p::from_blocks(d_b, rows, K, d_p, nullptr);
    std::vector<uint8_t> pl(blk.size());
    cudaMemcpy(pl.data(), d_p, pl.size(), cudaMemcpyDeviceToHost);
    static const float e2m1[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
    int bad = 0;
    std::vector<float> ref(64);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t b = 0; b < K / 64; ++b) {
            basalt::dequantize_nvfp4(&blk[(size_t) (r * (K / 64) + b) * 36], ref.data());
            for (int v = 0; v < 64; ++v) {
                const int64_t k = b * 64 + v;
                const uint8_t byte = pl[(size_t) (r * (K / 2) + k / 2)];
                const int code = (k & 1) ? byte >> 4 : byte & 15;
                const uint8_t sc = pl[p::scale_offset(rows, K) + (size_t) p::scale_index(r, k / 16, K)];
                const float got = e2m1[code] * basalt::ue4m3_to_fp32_half(sc) * 2.0f;
                bad += got != ref[(size_t) v] && !(got == 0.0f && ref[(size_t) v] == 0.0f);
            }
        }
    // and back: the blocks bit for bit
    void* d_b2;
    cudaMalloc(&d_b2, blk.size());
    p::to_blocks(d_p, rows, K, d_b2, nullptr);
    std::vector<uint8_t> back(blk.size());
    cudaMemcpy(back.data(), d_b2, back.size(), cudaMemcpyDeviceToHost);
    const bool round = back == blk;
    std::printf("nvfp4 planes from ggml blocks: %s (%d values differ); back to blocks: %s\n",
                bad == 0 ? "same values" : "WRONG  FAIL", bad, round ? "bitwise" : "DIFFER  FAIL");

    // from_q8 of qrows Q8_0 rows into planes of 256 rows (the rest zero) against from_q8 of those rows with zero rows
    // appended up to 256 (zero rows leave the matrix's largest value, so its global scale, as it is)
    const int64_t qrows = 200, prows = p::padded_rows(qrows), qK = 2304, qrow = qK / 32 * 34;
    std::vector<uint8_t> q8((size_t) prows * qrow, 0);
    for (int64_t r = 0; r < qrows; ++r)
        for (int64_t b = 0; b < qK / 32; ++b) {
            uint8_t* blk8 = &q8[(size_t) (r * qrow + b * 34)];
            const uint16_t d = (uint16_t) (0x1400 + rng() % 0x0800);   // fp16 scales of about 1e-3 .. 4e-3
            blk8[0] = (uint8_t) d;
            blk8[1] = (uint8_t) (d >> 8);
            for (int k = 0; k < 32; ++k) blk8[2 + k] = (uint8_t) rng();
        }
    void *d_q, *d_pa, *d_pb;
    float *d_sa, *d_sb;
    cudaMalloc(&d_q, q8.size());
    cudaMalloc(&d_pa, p::bytes(prows, qK));
    cudaMalloc(&d_pb, p::bytes(prows, qK));
    cudaMalloc(&d_sa, 4);
    cudaMalloc(&d_sb, 4);
    cudaMemcpy(d_q, q8.data(), q8.size(), cudaMemcpyHostToDevice);
    cudaMemset(d_pa, 0xA5, p::bytes(prows, qK));   // the pad rows must come out zero
    p::from_q8(d_q, qrows, qK, d_pa, d_sa, nullptr, prows);
    p::from_q8(d_q, prows, qK, d_pb, d_sb, nullptr);
    std::vector<uint8_t> pa(p::bytes(prows, qK)), pb(pa.size());
    float sa = 0, sb = 0;
    cudaMemcpy(pa.data(), d_pa, pa.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(pb.data(), d_pb, pb.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(&sa, d_sa, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&sb, d_sb, 4, cudaMemcpyDeviceToHost);
    const bool padded = pa == pb && sa == sb;
    std::printf("nvfp4 planes from %lld Q8_0 rows padded to %lld: %s\n", (long long) qrows, (long long) prows,
                padded ? "bitwise the zero-row matrix's" : "DIFFER  FAIL");
    const bool ok = bad == 0 && round && padded && cudaGetLastError() == cudaSuccess;
    return ok ? 0 : 1;
}
