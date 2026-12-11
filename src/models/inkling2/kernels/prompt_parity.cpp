// src/models/inkling2/kernels/prompt_parity.cpp - the Inkling 2 prompt path's kernels at the model's geometry, each against
// a plain CPU reference (double accumulation) and against the decode kernel it stands in for: the prompt attention (window
// ring with a staged chunk, full cache; fp16, E4M3 and INT8), the router's scores as one product with the shared selection, the
// experts' sort by expert, the softcapped SwiGLU of the MMQ path, and the routed experts as MMQ products (NVFP4 and Q8_0)
// against native_expert_grouped, and the NVFP4 experts on the FP4 tensor cores (moe_fp4, activations as two FP4 terms)
// against a CPU reference that rounds the activations the same way. Rows are checked for not depending on the chunk's width or their place in it, and timed.
// Exit 77 without a GPU.
#include "basalt/core/device_copy.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/models/inkling2/prompt_kernels.hpp"
#include "basalt/prefill/moe_f16.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace basalt::models::inkling2;
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;
namespace fp4 = basalt::prefill::fp4;
namespace f16 = basalt::prefill::f16;

namespace {

constexpr int E = kWidth;
std::mt19937 rng(29);
int failures = 0;
bool g_no_bench = false;
cudaStream_t S = nullptr;   // every launch's stream (a blocking one: the copies back wait for it)

std::vector<float> randn(size_t n, float s = 1.f, float mean = 0.f) {
    std::normal_distribution<float> d(mean, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T) + 16);
    basalt::core::device_copy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    basalt::core::device_copy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
template <class T> T* zeros(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, n * sizeof(T) + 16);
    cudaMemset(p, 0, n * sizeof(T) + 16);
    return p;
}
// max |a - b| over max |b|, a and b over the same entries
void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double max_abs = 0, max_ref = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const double rel = max_abs / std::max(max_ref, 1e-30);
    const bool ok = rel <= tol && std::isfinite(max_abs);
    std::printf("%-44s max abs %.3e  max rel %.3e  %s\n", what, max_abs, rel, ok ? "ok" : "FAIL");
    failures += !ok;
}
void report(const char* what, const std::vector<float>& got, const std::vector<float>& ref, double tol) {
    report(what, got, std::vector<double>(ref.begin(), ref.end()), tol);
}
void same_bits(const char* what, const void* a, const void* b, size_t bytes) {
    const bool ok = std::memcmp(a, b, bytes) == 0;
    std::printf("%-44s %s\n", what, ok ? "bitwise" : "FAIL");
    failures += !ok;
}
uint64_t fnv(const void* data, size_t bytes) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* b = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
double time_us(const std::function<void()>& f, int n = 20) {
    f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
}
double h2d(uint16_t h) {
    __half_raw r;
    r.x = h;
    return (double) __half2float(__half(r));
}
uint16_t f2h(float f) { return __half_raw(__float2half(f)).x; }
uint8_t f2e4(float f) {
    const __nv_fp8_e4m3 q(f);
    return *reinterpret_cast<const uint8_t*>(&q);
}
double e42d(uint8_t c) {
    __nv_fp8_e4m3 q;
    *reinterpret_cast<uint8_t*>(&q) = c;
    return (double) (float) q;
}
double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// --kv k8v4's value rows on the host (kernels.hpp): x H (the orthonormal 128-point Walsh-Hadamard transform, its own
// inverse), ggml's q4_0 rounding per block of 32, four fp16 scales then two codes a byte (low nibble first)
void fwht128(double* x) {
    for (int h = 1; h < kHeadDim; h <<= 1)
        for (int i = 0; i < kHeadDim; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const double a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
    for (int i = 0; i < kHeadDim; ++i) x[i] *= 0.08838834764831845;
}
void vq4_encode(const float* v, uint8_t* row) {
    double r[kHeadDim];
    for (int i = 0; i < kHeadDim; ++i) r[i] = v[i];
    fwht128(r);
    std::memset(row, 0, kVq4HeadBytes);
    for (int blk = 0; blk < kHeadDim / kVq4Block; ++blk) {
        float amax = 0.f, mval = 0.f;
        for (int j = 0; j < kVq4Block; ++j) {
            const float x = (float) r[kVq4Block * blk + j], a = std::fabs(x);
            if (a > amax || (a == amax && x > mval)) {
                amax = a;
                mval = x;
            }
        }
        const float d = mval / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = f2h(d);
        std::memcpy(row + 2 * blk, &dh, 2);
        for (int j = 0; j < kVq4Block; ++j) {
            const int c = std::min(15, std::max(0, (int) std::trunc(std::fma((float) r[kVq4Block * blk + j], id, 8.5f))));
            row[8 + (kVq4Block * blk + j) / 2] |= (uint8_t) (c << (4 * (j & 1)));
        }
    }
}
void vq4_decode(const uint8_t* row, double* v) {
    for (int i = 0; i < kHeadDim; ++i) {
        uint16_t dh;
        std::memcpy(&dh, row + 2 * (i / kVq4Block), 2);
        const int c = (row[8 + i / 2] >> (4 * (i & 1))) & 15;
        v[i] = (c - 8) * h2d(dh);
    }
    fwht128(v);
}

// The Blackwell-only kernels (prefill::q8, the FP4 and MXFP8 block-scaled products) are built for sm_120 alone.
bool blackwell() {
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
           major == 12;
}

// ---- attention -----------------------------------------------------------------------------------------------------------

// The cache formats: fp16, E4M3 codes (fp8), INT8 codes with an fp16 scale per 64 channels (int8), NVFP4 E2M1 codes with
// an E4M3 scale per 16 channels (nvfp4).
enum Kv { kF16, kE4M3, kI8, kNvfp4 };
size_t kv_bytes(Kv kv) { return (size_t) kv_cache_row_bytes(kv == kE4M3, kv == kI8, kv == kNvfp4); }
const char* kv_name(Kv kv) { return kv == kE4M3 ? "e4m3" : kv == kI8 ? "int8" : kv == kNvfp4 ? "nvfp4" : "fp16"; }
uint32_t e2m1_code(double v) {
    const double a = std::fabs(v);
    uint32_t m;
    if (a <= 0.25) m = 0;
    else if (a < 0.75) m = 1;
    else if (a <= 1.25) m = 2;
    else if (a < 1.75) m = 3;
    else if (a <= 2.5) m = 4;
    else if (a < 3.5) m = 5;
    else if (a <= 5.0) m = 6;
    else m = 7;
    return m | (std::signbit(v) ? 8u : 0u);
}
double e2m1_value(uint32_t c) {
    static const double mag[8] = {0., .5, 1., 1.5, 2., 3., 4., 6.};
    return (c & 8u) ? -mag[c & 7u] : mag[c & 7u];
}
// One head row of kHeadDim values `x` written in format kv to `row` (kv_bytes(kv) bytes); `got` takes the values the row
// holds. INT8: each 64 channels' scale the fp16 rounding of their max |x| / 127, codes x / scale rounded to nearest even.
void put_row(Kv kv, const float* x, uint8_t* row, double* got) {
    if (kv == kNvfp4) {
        for (int grp = 0; grp < 8; ++grp) {
            float m = 0.f;
            for (int d = grp * 16; d < grp * 16 + 16; ++d) m = std::max(m, std::fabs(x[d]));
            const uint32_t sb = (uint32_t) __nv_cvt_float_to_fp8(std::max(m, 6.0f * 0.001953125f) / 6.0f, __NV_SATFINITE, __NV_E4M3);
            row[kHeadDim / 2 + grp] = (uint8_t) sb;
            const double s = e42d((uint8_t) sb);
            for (int d = grp * 16; d < grp * 16 + 16; ++d) {
                const double scaled = std::min(std::max((double) x[d] / s, -6.0), 6.0);
                const uint32_t q = e2m1_code(scaled);
                if (d % 2 == 0) row[d / 2] = (uint8_t) ((row[d / 2] & 0xf0) | q);
                else row[d / 2] = (uint8_t) ((q << 4) | (row[d / 2] & 0x0f));
                got[d] = e2m1_value(q) * s;
            }
        }
        return;
    }
    if (kv == kI8) {
        for (int grp = 0; grp < 2; ++grp) {
            float m = 0.f;
            for (int d = grp * 64; d < grp * 64 + 64; ++d) m = std::max(m, std::fabs(x[d]));
            const uint16_t sh = f2h(m / 127.f);
            const float sc = (float) h2d(sh);
            std::memcpy(row + kHeadDim + 2 * grp, &sh, 2);
            for (int d = grp * 64; d < grp * 64 + 64; ++d) {
                const int q = sc > 0.f ? std::clamp((int) std::nearbyint(x[d] / sc), -127, 127) : 0;
                row[d] = (uint8_t) (int8_t) q;
                got[d] = (double) q * sc;
            }
        }
    } else {
        for (int d = 0; d < kHeadDim; ++d) {
            if (kv == kE4M3) {
                row[d] = f2e4(x[d]);
                got[d] = e42d(row[d]);
            } else {
                const uint16_t h = f2h(x[d]);
                std::memcpy(row + 2 * d, &h, 2);
                got[d] = h2d(h);
            }
        }
    }
}

// A cache of `cap` cells ([cell][kKvHeads] rows) holding positions [lo, hi) in cell p % cap: a row per (head, position),
// the same at every place a position is stored, in format kv.
struct KeyBank {
    Kv kv = kF16;
    std::vector<uint8_t> k, v;   // [kKvHeads][positions] rows for positions [0, hi)
    std::vector<double> kd, vd;  // the values they hold, [kKvHeads][positions][kHeadDim]
    int64_t hi = 0;
    void make(Kv f, int64_t n) {
        kv = f;
        hi = n;
        const size_t rows = (size_t) kKvHeads * n;
        k.assign(rows * kv_bytes(kv), 0);
        v.assign(rows * kv_bytes(kv), 0);
        kd.resize(rows * kHeadDim);
        vd.resize(rows * kHeadDim);
        for (size_t i = 0; i < rows; ++i) {
            const std::vector<float> kf = randn(kHeadDim, 0.6f), vf = randn(kHeadDim, 1.0f);
            put_row(kv, kf.data(), &k[i * kv_bytes(kv)], &kd[i * kHeadDim]);
            put_row(kv, vf.data(), &v[i * kv_bytes(kv)], &vd[i * kHeadDim]);
        }
    }
    double key(int h, int64_t p, int d) const { return kd[((size_t) h * hi + p) * kHeadDim + d]; }
    double val(int h, int64_t p, int d) const { return vd[((size_t) h * hi + p) * kHeadDim + d]; }
    // the cache bytes of positions [lo, hi2) at p % cap
    std::vector<uint8_t> cache(bool keys, int64_t cap, int64_t lo, int64_t hi2) const {
        const size_t rb = kv_bytes(kv);
        std::vector<uint8_t> out((size_t) kKvHeads * cap * rb, 0);
        const std::vector<uint8_t>& src = keys ? k : v;
        for (int h = 0; h < kKvHeads; ++h)
            for (int64_t p = lo; p < hi2; ++p)
                std::memcpy(&out[((size_t) (p % cap) * kKvHeads + h) * rb], &src[((size_t) h * hi + p) * rb], rb);
        return out;
    }
};

void test_attention_prompt() {
    for (const Kv kv : {kF16, kE4M3, kI8, kNvfp4})
        for (const bool window : {true, false}) {
            const int R = 300;
            const int64_t pos0 = window ? 2500 : 3000;
            KeyBank kb;
            kb.make(kv, pos0 + R);
            const std::vector<float> q = randn((size_t) R * kHeads * kHeadDim, 0.8f), rs = randn((size_t) R * kHeads * kRel, 1.0f);
            const std::vector<float> sink = randn((size_t) R * kHeads, 2.0f), table = randn((size_t) kRel * kExtent, 0.3f);
            // the window layer: a ring of the window and 64 cells holding the keys before the chunk (and the chunk's first 37,
            // for the second call below), the chunk's own staged at p % 512; the full layer: one cache of every position
            const int64_t ring_cap = kExtent + 64, stage_cap = 512, full_cap = 4096;
            std::vector<uint8_t> kc, vc, ks, vs;
            if (window) {
                kc = kb.cache(true, ring_cap, std::max<int64_t>(0, pos0 + 37 - ring_cap), pos0 + 37);
                vc = kb.cache(false, ring_cap, std::max<int64_t>(0, pos0 + 37 - ring_cap), pos0 + 37);
                ks = kb.cache(true, stage_cap, pos0, pos0 + R);
                vs = kb.cache(false, stage_cap, pos0, pos0 + R);
            } else {
                kc = kb.cache(true, full_cap, 0, pos0 + R);
                vc = kb.cache(false, full_cap, 0, pos0 + R);
            }
            uint8_t *dkc = dev(kc), *dvc = dev(vc), *dks = window ? dev(ks) : dkc, *dvs = window ? dev(vs) : dvc;
            float *dq = dev(q), *drs = dev(rs), *dsink = dev(sink), *dt = dev(table);
            float* out = zeros<float>((size_t) R * kHeads * kHeadDim);
            AttnPromptArgs a;
            a.q = dq;
            a.r = drs;
            a.sink = dsink;
            a.rel_table = dt;
            a.pos0 = pos0;
            a.k_cache = dkc;
            a.v_cache = dvc;
            a.cap = window ? ring_cap : full_cap;
            a.k_chunk = dks;
            a.v_chunk = dvs;
            a.chunk_cap = window ? stage_cap : full_cap;
            a.fp8 = kv == kE4M3;
            a.int8 = kv == kI8;
            a.nvfp4 = kv == kNvfp4;
            a.window = window ? kExtent : 0;
            attention_prompt(a, R, out, S);
            const std::vector<float> got = host(out, (size_t) R * kHeads * kHeadDim);
            // the CPU reference on every 7th row
            std::vector<float> gsub;
            std::vector<double> ref;
            for (int r = 0; r < R; r += 7)
                for (int h = 0; h < kHeads; ++h) {
                    const int g = h / 3;
                    const int64_t p = pos0 + r, lo = window ? std::max<int64_t>(0, p - kExtent + 1) : 0;
                    std::vector<double> sc;
                    double m = sink[(size_t) r * kHeads + h];
                    for (int64_t key = lo; key <= p; ++key) {
                        double d = 0;
                        for (int i = 0; i < kHeadDim; ++i) d += (double) q[((size_t) r * kHeads + h) * kHeadDim + i] * kb.key(g, key, i);
                        d *= a.scale;
                        const int64_t dist = p - key;
                        if (dist < kExtent)
                            for (int i = 0; i < kRel; ++i) d += (double) rs[((size_t) r * kHeads + h) * kRel + i] * table[(size_t) i * kExtent + dist];
                        sc.push_back(d);
                        m = std::max(m, d);
                    }
                    double den = std::exp(sink[(size_t) r * kHeads + h] - m);
                    for (double& s : sc) den += (s = std::exp(s - m));
                    for (int i = 0; i < kHeadDim; ++i) {
                        double acc = 0;
                        for (int64_t key = lo; key <= p; ++key) acc += sc[(size_t) (key - lo)] * kb.val(g, key, i);
                        ref.push_back(acc / den);
                        gsub.push_back(got[((size_t) r * kHeads + h) * kHeadDim + i]);
                    }
                }
            char name[96];
            std::snprintf(name, sizeof name, "attention_prompt %s %s vs CPU", window ? "window" : "full", kv_name(kv));
            report(name, gsub, ref, 4e-3);
            {   // the output's hash: a change meant to keep the bits keeps it
                uint64_t h = 1469598103934665603ull;
                const uint8_t* b = reinterpret_cast<const uint8_t*>(got.data());
                for (size_t i = 0; i < got.size() * 4; ++i) h = (h ^ b[i]) * 1099511628211ull;
                std::printf("  output hash %016llx\n", (unsigned long long) h);
            }
            // the decode kernel on the same rows, over one cache that holds every position
            {
                const int64_t cap = window ? kExtent + R + 8 : full_cap;
                std::vector<uint8_t> dk = kb.cache(true, cap, window ? std::max<int64_t>(0, pos0 - kExtent) : 0, pos0 + R);
                std::vector<uint8_t> dv = kb.cache(false, cap, window ? std::max<int64_t>(0, pos0 - kExtent) : 0, pos0 + R);
                uint8_t *ddk = dev(dk), *ddv = dev(dv);
                std::vector<int32_t> pos(R);
                for (int r = 0; r < R; ++r) pos[r] = (int32_t) (pos0 + r);
                int32_t* dpos = dev(pos);
                AttnArgs d;
                d.q = dq;
                d.r = drs;
                d.sink = dsink;
                d.rel_table = dt;
                d.pos = dpos;
                d.k_cache = ddk;
                d.v_cache = ddv;
                d.cap = cap;
                d.fp8 = a.fp8;
                d.int8 = a.int8;
                d.nvfp4 = a.nvfp4;
                d.window = a.window;
                const int64_t max_keys = window ? kExtent : pos0 + R;
                void* scr = zeros<uint8_t>(attention_decode_scratch(8, max_keys));
                float* dout = zeros<float>((size_t) R * kHeads * kHeadDim);
                for (int r0 = 0; r0 < R; r0 += 8) {
                    AttnArgs w = d;
                    w.q = dq + (size_t) r0 * kHeads * kHeadDim;
                    w.r = drs + (size_t) r0 * kHeads * kRel;
                    w.sink = dsink + (size_t) r0 * kHeads;
                    w.pos = dpos + r0;
                    attention_decode(w, std::min(8, R - r0), max_keys, scr, dout + (size_t) r0 * kHeads * kHeadDim, S);
                }
                const std::vector<float> dec = host(dout, (size_t) R * kHeads * kHeadDim);
                std::snprintf(name, sizeof name, "  vs attention_decode (all %d rows)", R);
                report(name, got, dec, 4e-3);
                {
                    uint64_t h = 1469598103934665603ull;
                    const uint8_t* b = reinterpret_cast<const uint8_t*>(dec.data());
                    for (size_t i = 0; i < dec.size() * 4; ++i) h = (h ^ b[i]) * 1099511628211ull;
                    std::printf("  attention_decode output hash %016llx\n", (unsigned long long) h);
                }
                cudaFree(ddk);
                cudaFree(ddv);
                cudaFree(dpos);
                cudaFree(scr);
                cudaFree(dout);
            }
            // rows 37.. as their own chunk: other blocks, other key sources for positions pos0 .. pos0 + 36
            {
                AttnPromptArgs b = a;
                b.pos0 = pos0 + 37;
                b.q = dq + (size_t) 37 * kHeads * kHeadDim;
                b.r = drs + (size_t) 37 * kHeads * kRel;
                b.sink = dsink + (size_t) 37 * kHeads;
                float* out2 = zeros<float>((size_t) (R - 37) * kHeads * kHeadDim);
                attention_prompt(b, R - 37, out2, S);
                const std::vector<float> g2 = host(out2, (size_t) (R - 37) * kHeads * kHeadDim);
                same_bits("  rows 37.. as a chunk of their own", g2.data(), &got[(size_t) 37 * kHeads * kHeadDim], g2.size() * 4);
                cudaFree(out2);
            }
            if (window) {
                cudaFree(dks);
                cudaFree(dvs);
            }
            cudaFree(dkc);
            cudaFree(dvc);
            cudaFree(dq);
            cudaFree(drs);
            cudaFree(dsink);
            cudaFree(dt);
            cudaFree(out);
        }
    // long-context correctness: a 2,048-row chunk across the 4-stage far-tile pipeline and LPT tile order, in each format,
    // with non-wrapping cache capacities against CPU FP64, attention_decode (all 2,048 rows), and sub-chunk invariance
    for (const Kv kv : {kF16, kE4M3, kI8, kNvfp4})
        for (const bool window : {true, false}) {
            const int R = 2048;
            const int sub = 137;
            const int64_t pos0 = window ? 8192 : 16384;
            KeyBank kb;
            kb.make(kv, pos0 + R);
            const std::vector<float> q = randn((size_t) R * kHeads * kHeadDim, 0.8f), rs = randn((size_t) R * kHeads * kRel, 1.0f);
            const std::vector<float> sink = randn((size_t) R * kHeads, 2.0f), table = randn((size_t) kRel * kExtent, 0.3f);
            const int64_t ring_cap = kExtent + 256, stage_cap = 2048, full_cap = 32768;
            std::vector<uint8_t> kc, vc, ks, vs;
            if (window) {
                kc = kb.cache(true, ring_cap, std::max<int64_t>(0, pos0 + sub - ring_cap), pos0 + sub);
                vc = kb.cache(false, ring_cap, std::max<int64_t>(0, pos0 + sub - ring_cap), pos0 + sub);
                ks = kb.cache(true, stage_cap, pos0, pos0 + R);
                vs = kb.cache(false, stage_cap, pos0, pos0 + R);
            } else {
                kc = kb.cache(true, full_cap, 0, pos0 + R);
                vc = kb.cache(false, full_cap, 0, pos0 + R);
            }
            uint8_t *dkc = dev(kc), *dvc = dev(vc), *dks = window ? dev(ks) : dkc, *dvs = window ? dev(vs) : dvc;
            float *dq = dev(q), *drs = dev(rs), *dsink = dev(sink), *dt = dev(table);
            float* out = zeros<float>((size_t) R * kHeads * kHeadDim);
            AttnPromptArgs a;
            a.q = dq;
            a.r = drs;
            a.sink = dsink;
            a.rel_table = dt;
            a.pos0 = pos0;
            a.k_cache = dkc;
            a.v_cache = dvc;
            a.cap = window ? ring_cap : full_cap;
            a.k_chunk = dks;
            a.v_chunk = dvs;
            a.chunk_cap = window ? stage_cap : full_cap;
            a.fp8 = kv == kE4M3;
            a.int8 = kv == kI8;
            a.nvfp4 = kv == kNvfp4;
            a.window = window ? kExtent : 0;
            attention_prompt(a, R, out, S);
            const std::vector<float> got = host(out, (size_t) R * kHeads * kHeadDim);
            // CPU FP64 reference across boundary, interior, and tail rows of the 2,048-row chunk
            std::vector<float> gsub;
            std::vector<double> ref;
            for (const int r : {0, sub, 511, 1023, 1535, R - 1})
                for (int h = 0; h < kHeads; ++h) {
                    const int g = h / 3;
                    const int64_t p = pos0 + r, lo = window ? std::max<int64_t>(0, p - kExtent + 1) : 0;
                    std::vector<double> sc;
                    sc.reserve((size_t) (p - lo + 1));
                    double m = sink[(size_t) r * kHeads + h];
                    for (int64_t key = lo; key <= p; ++key) {
                        double d = 0;
                        for (int i = 0; i < kHeadDim; ++i) d += (double) q[((size_t) r * kHeads + h) * kHeadDim + i] * kb.key(g, key, i);
                        d *= a.scale;
                        const int64_t dist = p - key;
                        if (dist < kExtent)
                            for (int i = 0; i < kRel; ++i) d += (double) rs[((size_t) r * kHeads + h) * kRel + i] * table[(size_t) i * kExtent + dist];
                        sc.push_back(d);
                        m = std::max(m, d);
                    }
                    double den = std::exp(sink[(size_t) r * kHeads + h] - m);
                    for (double& s : sc) den += (s = std::exp(s - m));
                    for (int i = 0; i < kHeadDim; ++i) {
                        double acc = 0;
                        for (int64_t key = lo; key <= p; ++key) acc += sc[(size_t) (key - lo)] * kb.val(g, key, i);
                        ref.push_back(acc / den);
                        gsub.push_back(got[((size_t) r * kHeads + h) * kHeadDim + i]);
                    }
                }
            char name[112];
            std::snprintf(name, sizeof name, "attention_prompt 2048-row %s %s (pos0=%lld) vs CPU",
                          window ? "window" : "full", kv_name(kv), (long long) pos0);
            report(name, gsub, ref, 4e-3);
            {
                const int64_t cap = window ? kExtent + R + 64 : full_cap;
                std::vector<uint8_t> dk = kb.cache(true, cap, window ? std::max<int64_t>(0, pos0 - kExtent) : 0, pos0 + R);
                std::vector<uint8_t> dv = kb.cache(false, cap, window ? std::max<int64_t>(0, pos0 - kExtent) : 0, pos0 + R);
                uint8_t *ddk = dev(dk), *ddv = dev(dv);
                std::vector<int32_t> pos(R);
                for (int r = 0; r < R; ++r) pos[r] = (int32_t) (pos0 + r);
                int32_t* dpos = dev(pos);
                AttnArgs d;
                d.q = dq;
                d.r = drs;
                d.sink = dsink;
                d.rel_table = dt;
                d.pos = dpos;
                d.k_cache = ddk;
                d.v_cache = ddv;
                d.cap = cap;
                d.fp8 = a.fp8;
                d.int8 = a.int8;
                d.nvfp4 = a.nvfp4;
                d.window = a.window;
                const int64_t max_keys = window ? kExtent : pos0 + R;
                void* scr = zeros<uint8_t>(attention_decode_scratch(8, max_keys));
                float* dout = zeros<float>((size_t) R * kHeads * kHeadDim);
                for (int r0 = 0; r0 < R; r0 += 8) {
                    AttnArgs w = d;
                    w.q = dq + (size_t) r0 * kHeads * kHeadDim;
                    w.r = drs + (size_t) r0 * kHeads * kRel;
                    w.sink = dsink + (size_t) r0 * kHeads;
                    w.pos = dpos + r0;
                    attention_decode(w, std::min(8, R - r0), max_keys, scr, dout + (size_t) r0 * kHeads * kHeadDim, S);
                }
                const std::vector<float> dec = host(dout, (size_t) R * kHeads * kHeadDim);
                std::snprintf(name, sizeof name, "  vs attention_decode (all %d rows)", R);
                report(name, got, dec, 4e-3);
                cudaFree(ddk);
                cudaFree(ddv);
                cudaFree(dpos);
                cudaFree(scr);
                cudaFree(dout);
            }
            {
                AttnPromptArgs b = a;
                b.pos0 = pos0 + sub;
                b.q = dq + (size_t) sub * kHeads * kHeadDim;
                b.r = drs + (size_t) sub * kHeads * kRel;
                b.sink = dsink + (size_t) sub * kHeads;
                float* out2 = zeros<float>((size_t) (R - sub) * kHeads * kHeadDim);
                attention_prompt(b, R - sub, out2, S);
                const std::vector<float> g2 = host(out2, (size_t) (R - sub) * kHeads * kHeadDim);
                same_bits("  rows 137.. as a chunk of their own", g2.data(), &got[(size_t) sub * kHeads * kHeadDim], g2.size() * 4);
                cudaFree(out2);
            }
            if (window) {
                cudaFree(dks);
                cudaFree(dvs);
            }
            cudaFree(dkc);
            cudaFree(dvc);
            cudaFree(dq);
            cudaFree(drs);
            cudaFree(dsink);
            cudaFree(dt);
            cudaFree(out);
        }
    if (g_no_bench) return;
    // timing: a 2,048-row chunk of a window layer, and of a full layer after 8K, 32K and 128K positions, in each format
    for (const Kv kv : {kF16, kE4M3, kI8, kNvfp4})
        for (const int64_t ctx : {(int64_t) 0, (int64_t) 8192, (int64_t) 32768, (int64_t) 131072}) {
            const int R = 2048;
            const bool window = ctx == 0;
            const int64_t pos0 = window ? 8192 : ctx, cap = window ? kExtent + 8 : ctx + R;
            uint8_t* kc = zeros<uint8_t>((size_t) kKvHeads * cap * kv_bytes(kv));
            uint8_t* vc = zeros<uint8_t>((size_t) kKvHeads * cap * kv_bytes(kv));
            uint8_t* st = zeros<uint8_t>((size_t) kKvHeads * R * kv_bytes(kv));
            uint8_t* sv = zeros<uint8_t>((size_t) kKvHeads * R * kv_bytes(kv));
            const std::vector<float> q = randn((size_t) R * kHeads * kHeadDim, 0.8f), rs = randn((size_t) R * kHeads * kRel, 1.0f);
            float *dq = dev(q), *drs = dev(rs), *dsink = zeros<float>((size_t) R * kHeads), *dt = dev(randn((size_t) kRel * kExtent, 0.3f));
            float* out = zeros<float>((size_t) R * kHeads * kHeadDim);
            AttnPromptArgs a;
            a.q = dq;
            a.r = drs;
            a.sink = dsink;
            a.rel_table = dt;
            a.pos0 = pos0;
            a.k_cache = kc;
            a.v_cache = vc;
            a.cap = cap;
            a.k_chunk = window ? st : kc;
            a.v_chunk = window ? sv : vc;
            a.chunk_cap = window ? R : cap;
            a.fp8 = kv == kE4M3;
            a.int8 = kv == kI8;
            a.nvfp4 = kv == kNvfp4;
            a.window = window ? kExtent : 0;
            const double us = time_us([&] { attention_prompt(a, R, out, S); }, 10);
            double pairs = 0;   // (query, key) pairs
            for (int r = 0; r < R; ++r) pairs += window ? kExtent : (double) (pos0 + r + 1);
            const double flop = pairs * kHeads * kHeadDim * 4;
            const char* where = window ? "window" : ctx == 8192 ? "full at 8K" : ctx == 32768 ? "full at 32K" : "full at 128K";
            std::printf("  attention_prompt %s %s, 2048 rows: %.0f us (%.1f TFLOP/s of QK and PV)\n", where, kv_name(kv), us,
                        flop / us / 1e6);
            cudaFree(kc);
            cudaFree(vc);
            cudaFree(st);
            cudaFree(sv);
            cudaFree(dq);
            cudaFree(drs);
            cudaFree(dsink);
            cudaFree(dt);
            cudaFree(out);
        }
}

// ---- the prompt attention's far tiles, k8v4 values and opt-in E4M3 Q K^T (attn_prompt.cu) ---------------------------------

// test_attention_prompt_far's key bank (the one this test had before the cache formats got their own type above; kept
// so that its draws, and with them the output hashes of the logs since cee750fc, stay the same). A cache of `cap` cells
// ([cell][kKvHeads][kHeadDim]) holding positions [lo, hi) in cell p % cap: a value per (head,
// position, dim), the same at every place a position is stored. fp16 codes, or E4M3 codes.
struct FarBank {
    std::vector<float> k, v;   // [kKvHeads][positions][kHeadDim] for positions [0, hi)
    int64_t hi = 0;
    void make(int64_t n) {
        hi = n;
        k = randn((size_t) kKvHeads * n * kHeadDim, 0.6f);
        v = randn((size_t) kKvHeads * n * kHeadDim, 1.0f);
    }
    std::vector<uint8_t> v4rows;   // k8v4: each (head, position)'s value row as 4-bit codes, and the values it holds
    std::vector<double> v4vals;
    void make_v4() {
        v4rows.assign((size_t) kKvHeads * hi * kVq4HeadBytes, 0);
        v4vals.assign((size_t) kKvHeads * hi * kHeadDim, 0.0);
        for (size_t row = 0; row < (size_t) kKvHeads * hi; ++row) {
            vq4_encode(&v[row * kHeadDim], &v4rows[row * kVq4HeadBytes]);
            vq4_decode(&v4rows[row * kVq4HeadBytes], &v4vals[row * kHeadDim]);
        }
    }
    double key(bool fp8, int h, int64_t p, int d) const { return round(fp8, k[((size_t) h * hi + p) * kHeadDim + d]); }
    double val(bool fp8, int h, int64_t p, int d) const { return round(fp8, v[((size_t) h * hi + p) * kHeadDim + d]); }
    double val4(int h, int64_t p, int d) const { return v4vals[((size_t) h * hi + p) * kHeadDim + d]; }
    // the 4-bit value cache of positions [lo, hi2) at p % cap
    std::vector<uint8_t> cache_v4(int64_t cap, int64_t lo, int64_t hi2) const {
        std::vector<uint8_t> out((size_t) kKvHeads * cap * kVq4HeadBytes, 0);
        for (int h = 0; h < kKvHeads; ++h)
            for (int64_t q = lo; q < hi2; ++q)
                std::memcpy(&out[((size_t) (q % cap) * kKvHeads + h) * kVq4HeadBytes], &v4rows[((size_t) h * hi + q) * kVq4HeadBytes],
                            kVq4HeadBytes);
        return out;
    }
    static double round(bool fp8, float x) { return fp8 ? e42d(f2e4(x)) : h2d(f2h(x)); }
    // the cache bytes of positions [lo, hi2) at p % cap
    std::vector<uint8_t> cache(bool fp8, bool keys, int64_t cap, int64_t lo, int64_t hi2) const {
        const size_t el = fp8 ? 1 : 2;
        std::vector<uint8_t> out((size_t) kKvHeads * cap * kHeadDim * el, 0);
        const std::vector<float>& src = keys ? k : v;
        for (int h = 0; h < kKvHeads; ++h)
            for (int64_t p = lo; p < hi2; ++p)
                for (int d = 0; d < kHeadDim; ++d) {
                    const float x = src[((size_t) h * hi + p) * kHeadDim + d];
                    const size_t at = ((size_t) (p % cap) * kKvHeads + h) * kHeadDim + d;
                    if (fp8) {
                        out[at] = f2e4(x);
                    } else {
                        const uint16_t hv = f2h(x);
                        std::memcpy(&out[at * 2], &hv, 2);
                    }
                }
        return out;
    }
};

void test_attention_prompt_far() {
    for (const int fmt : {0, 1, 2})   // fp16, E4M3, and k8v4 (E4M3 keys, rotated 4-bit values: full layers only)
        for (const bool window : {true, false}) {
            const bool fp8 = fmt >= 1, v4 = fmt == 2;
            if (v4 && window) continue;
            const int R = 300;
            const int64_t pos0 = window ? 2500 : 3000;
            FarBank kb;
            kb.make(pos0 + R);
            if (v4) kb.make_v4();
            const std::vector<float> q = randn((size_t) R * kHeads * kHeadDim, 0.8f), rs = randn((size_t) R * kHeads * kRel, 1.0f);
            const std::vector<float> sink = randn((size_t) R * kHeads, 2.0f), table = randn((size_t) kRel * kExtent, 0.3f);
            // the window layer: a ring of the window and 64 cells holding the keys before the chunk (and the chunk's first 37,
            // for the second call below), the chunk's own staged at p % 512; the full layer: one cache of every position
            const int64_t ring_cap = kExtent + 64, stage_cap = 512, full_cap = 4096;
            std::vector<uint8_t> kc, vc, ks, vs;
            if (window) {
                kc = kb.cache(fp8, true, ring_cap, std::max<int64_t>(0, pos0 + 37 - ring_cap), pos0 + 37);
                vc = kb.cache(fp8, false, ring_cap, std::max<int64_t>(0, pos0 + 37 - ring_cap), pos0 + 37);
                ks = kb.cache(fp8, true, stage_cap, pos0, pos0 + R);
                vs = kb.cache(fp8, false, stage_cap, pos0, pos0 + R);
            } else {
                kc = kb.cache(fp8, true, full_cap, 0, pos0 + R);
                vc = v4 ? kb.cache_v4(full_cap, 0, pos0 + R) : kb.cache(fp8, false, full_cap, 0, pos0 + R);
            }
            uint8_t *dkc = dev(kc), *dvc = dev(vc), *dks = window ? dev(ks) : dkc, *dvs = window ? dev(vs) : dvc;
            float *dq = dev(q), *drs = dev(rs), *dsink = dev(sink), *dt = dev(table);
            float* out = zeros<float>((size_t) R * kHeads * kHeadDim);
            AttnPromptArgs a;
            a.q = dq;
            a.r = drs;
            a.sink = dsink;
            a.rel_table = dt;
            a.pos0 = pos0;
            a.k_cache = dkc;
            a.v_cache = dvc;
            a.cap = window ? ring_cap : full_cap;
            a.k_chunk = dks;
            a.v_chunk = dvs;
            a.chunk_cap = window ? stage_cap : full_cap;
            a.fp8 = fp8;
            a.v_q4 = v4;
            a.window = window ? kExtent : 0;
            attention_prompt(a, R, out, S);
            if (v4) rotate_heads(out, R, S);   // out of the values' rotation, as the prompt path does
            const std::vector<float> got = host(out, (size_t) R * kHeads * kHeadDim);
            // the CPU reference on every 7th row
            std::vector<float> gsub;
            std::vector<double> ref;
            for (int r = 0; r < R; r += 7)
                for (int h = 0; h < kHeads; ++h) {
                    const int g = h / 3;
                    const int64_t p = pos0 + r, lo = window ? std::max<int64_t>(0, p - kExtent + 1) : 0;
                    std::vector<double> sc;
                    double m = sink[(size_t) r * kHeads + h];
                    for (int64_t key = lo; key <= p; ++key) {
                        double d = 0;
                        for (int i = 0; i < kHeadDim; ++i) d += (double) q[((size_t) r * kHeads + h) * kHeadDim + i] * kb.key(fp8, g, key, i);
                        d *= a.scale;
                        const int64_t dist = p - key;
                        if (dist < kExtent)
                            for (int i = 0; i < kRel; ++i) d += (double) rs[((size_t) r * kHeads + h) * kRel + i] * table[(size_t) i * kExtent + dist];
                        sc.push_back(d);
                        m = std::max(m, d);
                    }
                    double den = std::exp(sink[(size_t) r * kHeads + h] - m);
                    for (double& s : sc) den += (s = std::exp(s - m));
                    for (int i = 0; i < kHeadDim; ++i) {
                        double acc = 0;
                        for (int64_t key = lo; key <= p; ++key)
                            acc += sc[(size_t) (key - lo)] * (v4 ? kb.val4(g, key, i) : kb.val(fp8, g, key, i));
                        ref.push_back(acc / den);
                        gsub.push_back(got[((size_t) r * kHeads + h) * kHeadDim + i]);
                    }
                }
            char name[96];
            std::snprintf(name, sizeof name, "attention_prompt %s %s vs CPU", window ? "window" : "full",
                          v4 ? "k8v4" : fp8 ? "e4m3" : "fp16");
            report(name, gsub, ref, 4e-3);
            {   // the output's hash: a change meant to keep the bits keeps it
                uint64_t h = 1469598103934665603ull;
                const uint8_t* b = reinterpret_cast<const uint8_t*>(got.data());
                for (size_t i = 0; i < got.size() * 4; ++i) h = (h ^ b[i]) * 1099511628211ull;
                std::printf("  output hash %016llx\n", (unsigned long long) h);
            }
            if (!window) {   // the far tiles' lazy maximum (AttnPromptArgs::lazy_max)
                AttnPromptArgs al = a;
                al.lazy_max = true;
                float* outl = zeros<float>((size_t) R * kHeads * kHeadDim);
                attention_prompt(al, R, outl, S);
                if (v4) rotate_heads(outl, R, S);
                const std::vector<float> gl = host(outl, (size_t) R * kHeads * kHeadDim);
                std::vector<float> glsub;
                for (int r = 0; r < R; r += 7)
                    for (int h = 0; h < kHeads; ++h)
                        for (int i = 0; i < kHeadDim; ++i) glsub.push_back(gl[((size_t) r * kHeads + h) * kHeadDim + i]);
                report("  lazy max vs CPU", glsub, ref, 4e-3);
                report("  lazy max vs the default", gl, got, 1e-3);
                if (fp8) {   // the next far tile converted inside the current one's halves (far_overlap)
                    AttnPromptArgs ao = a;
                    ao.far_overlap = true;
                    attention_prompt(ao, R, outl, S);
                    if (v4) rotate_heads(outl, R, S);
                    const std::vector<float> go = host(outl, (size_t) R * kHeads * kHeadDim);
                    same_bits("  far_overlap vs the default", go.data(), got.data(), got.size() * 4);
                    ao.lazy_max = true;
                    attention_prompt(ao, R, outl, S);
                    if (v4) rotate_heads(outl, R, S);
                    const std::vector<float> gol = host(outl, (size_t) R * kHeads * kHeadDim);
                    same_bits("  far_overlap + lazy max vs lazy max", gol.data(), gl.data(), gl.size() * 4);
                }
                cudaFree(outl);
            }
            // the decode kernel on the same rows, over one cache that holds every position
            {
                const int64_t cap = window ? kExtent + R + 8 : full_cap;
                std::vector<uint8_t> dk = kb.cache(fp8, true, cap, window ? std::max<int64_t>(0, pos0 - kExtent) : 0, pos0 + R);
                std::vector<uint8_t> dv = v4 ? kb.cache_v4(cap, 0, pos0 + R)
                                             : kb.cache(fp8, false, cap, window ? std::max<int64_t>(0, pos0 - kExtent) : 0, pos0 + R);
                uint8_t *ddk = dev(dk), *ddv = dev(dv);
                std::vector<int32_t> pos(R);
                for (int r = 0; r < R; ++r) pos[r] = (int32_t) (pos0 + r);
                int32_t* dpos = dev(pos);
                AttnArgs d;
                d.q = dq;
                d.r = drs;
                d.sink = dsink;
                d.rel_table = dt;
                d.pos = dpos;
                d.k_cache = ddk;
                d.v_cache = ddv;
                d.cap = cap;
                d.fp8 = fp8;
                d.v_q4 = v4;
                d.window = a.window;
                const int64_t max_keys = window ? kExtent : pos0 + R;
                void* scr = zeros<uint8_t>(attention_decode_scratch(8, max_keys));
                float* dout = zeros<float>((size_t) R * kHeads * kHeadDim);
                for (int r0 = 0; r0 < R; r0 += 8) {
                    AttnArgs w = d;
                    w.q = dq + (size_t) r0 * kHeads * kHeadDim;
                    w.r = drs + (size_t) r0 * kHeads * kRel;
                    w.sink = dsink + (size_t) r0 * kHeads;
                    w.pos = dpos + r0;
                    attention_decode(w, std::min(8, R - r0), max_keys, scr, dout + (size_t) r0 * kHeads * kHeadDim, S);
                }
                const std::vector<float> dec = host(dout, (size_t) R * kHeads * kHeadDim);
                std::snprintf(name, sizeof name, "  vs attention_decode (all %d rows)", R);
                report(name, got, dec, 4e-3);
                cudaFree(ddk);
                cudaFree(ddv);
                cudaFree(dpos);
                cudaFree(scr);
                cudaFree(dout);
            }
            // qk_fp8: the far keys' Q K^T on the E4M3 tensor cores; the reference rounds each row's query as the kernel does
            // (a power of two brings its largest magnitude to at most 448, E4M3 round to nearest) for the keys below the far
            // bound of the row's block (blocks of 64 positions start at multiples of 64)
            if (fp8 && !window) {
                AttnPromptArgs c8 = a;
                c8.qk_fp8 = true;
                float* out8 = zeros<float>((size_t) R * kHeads * kHeadDim);
                attention_prompt(c8, R, out8, S);
                if (v4) rotate_heads(out8, R, S);
                const std::vector<float> got8 = host(out8, (size_t) R * kHeads * kHeadDim);
                std::vector<float> g8;
                std::vector<double> ref8, refx;
                int64_t far_keys = 0, all_keys = 0;
                for (int r = 0; r < R; r += 7)
                    for (int h = 0; h < kHeads; ++h) {
                        const int g = h / 3;
                        const int64_t p = pos0 + r, q0 = p / 64 * 64, kfar = std::max<int64_t>(0, (q0 - kExtent + 1) / 64 * 64);
                        const float* qr = &q[((size_t) r * kHeads + h) * kHeadDim];
                        float m = 0.f;
                        for (int i = 0; i < kHeadDim; ++i) m = std::max(m, std::fabs(qr[i]));
                        float sigma = 1.f;
                        if (m > 0.f) {
                            int e = 0;
                            (void) std::frexp(448.f / m, &e);
                            sigma = std::ldexp(1.f, std::min(e - 1, 64));
                        }
                        double qq[kHeadDim];
                        for (int i = 0; i < kHeadDim; ++i) qq[i] = e42d(f2e4(qr[i] * sigma)) / sigma;
                        for (const bool rounded : {true, false}) {
                            std::vector<double> sc;
                            double mx = sink[(size_t) r * kHeads + h];
                            for (int64_t key = 0; key <= p; ++key) {
                                double d = 0;
                                const bool far = rounded && key < kfar;
                                for (int i = 0; i < kHeadDim; ++i) d += (far ? qq[i] : (double) qr[i]) * kb.key(fp8, g, key, i);
                                d *= a.scale;
                                const int64_t dist = p - key;
                                if (dist < kExtent)
                                    for (int i = 0; i < kRel; ++i) d += (double) rs[((size_t) r * kHeads + h) * kRel + i] * table[(size_t) i * kExtent + dist];
                                sc.push_back(d);
                                mx = std::max(mx, d);
                            }
                            double den = std::exp(sink[(size_t) r * kHeads + h] - mx);
                            for (double& s : sc) den += (s = std::exp(s - mx));
                            for (int i = 0; i < kHeadDim; ++i) {
                                double acc = 0;
                                for (int64_t key = 0; key <= p; ++key) acc += sc[(size_t) key] * (v4 ? kb.val4(g, key, i) : kb.val(fp8, g, key, i));
                                (rounded ? ref8 : refx).push_back(acc / den);
                                if (rounded) g8.push_back(got8[((size_t) r * kHeads + h) * kHeadDim + i]);
                            }
                        }
                        far_keys += kfar;
                        all_keys += p + 1;
                    }
                std::snprintf(name, sizeof name, "  qk_fp8 vs CPU with E4M3 queries (%.0f%% far)", 100.0 * far_keys / all_keys);
                report(name, g8, ref8, 4e-3);
                {   // the queries' rounding against the exact reference: information, not a check
                    double max_abs = 0, max_ref = 0;
                    for (size_t i = 0; i < g8.size(); ++i) {
                        max_abs = std::max(max_abs, std::fabs(g8[i] - refx[i]));
                        max_ref = std::max(max_ref, std::fabs(refx[i]));
                    }
                    std::printf("  qk_fp8 vs CPU with exact queries         max abs %.3e  max rel %.3e  (the rounding)\n", max_abs,
                                max_abs / std::max(max_ref, 1e-30));
                }
                AttnPromptArgs b8 = c8;   // rows 37.. as their own chunk: their blocks start at the same multiples of 64
                b8.pos0 = pos0 + 37;
                b8.q = dq + (size_t) 37 * kHeads * kHeadDim;
                b8.r = drs + (size_t) 37 * kHeads * kRel;
                b8.sink = dsink + (size_t) 37 * kHeads;
                float* out9 = zeros<float>((size_t) (R - 37) * kHeads * kHeadDim);
                attention_prompt(b8, R - 37, out9, S);
                if (v4) rotate_heads(out9, R - 37, S);
                const std::vector<float> g9 = host(out9, (size_t) (R - 37) * kHeads * kHeadDim);
                same_bits("  qk_fp8: rows 37.. as a chunk of their own", g9.data(), &got8[(size_t) 37 * kHeads * kHeadDim], g9.size() * 4);
                cudaFree(out8);
                cudaFree(out9);
            }
            // rows 37.. as their own chunk: other blocks, other key sources for positions pos0 .. pos0 + 36
            {
                AttnPromptArgs b = a;
                b.pos0 = pos0 + 37;
                b.q = dq + (size_t) 37 * kHeads * kHeadDim;
                b.r = drs + (size_t) 37 * kHeads * kRel;
                b.sink = dsink + (size_t) 37 * kHeads;
                float* out2 = zeros<float>((size_t) (R - 37) * kHeads * kHeadDim);
                attention_prompt(b, R - 37, out2, S);
                if (v4) rotate_heads(out2, R - 37, S);
                const std::vector<float> g2 = host(out2, (size_t) (R - 37) * kHeads * kHeadDim);
                same_bits("  rows 37.. as a chunk of their own", g2.data(), &got[(size_t) 37 * kHeads * kHeadDim], g2.size() * 4);
                cudaFree(out2);
            }
            if (window) {
                cudaFree(dks);
                cudaFree(dvs);
            }
            cudaFree(dkc);
            cudaFree(dvc);
            cudaFree(dq);
            cudaFree(drs);
            cudaFree(dsink);
            cudaFree(dt);
            cudaFree(out);
        }
    // timing, after a second of load (the card's clocks ramp up first): a chunk of the prompt's 4,096 rows in a window layer
    // (E4M3), and in a full layer after 32K (fp16, E4M3, k8v4), 128K and 384K positions (E4M3, k8v4)
    struct TCase {
        int64_t ctx;   // 0: a window layer
        int fmt;       // 0 fp16, 1 E4M3, 2 k8v4
        bool qk8 = false;   // qk_fp8
        bool lazy = false;  // lazy_max (EXPERIMENT)
        bool ovl = false;   // far_overlap (EXPERIMENT)
    };
    const TCase cases[] = {{0, 1},          {32768, 0},        {32768, 1},  {32768, 2},        {32768, 1, true},
                           {32768, 2, true}, {131072, 1},      {131072, 2}, {131072, 1, true}, {131072, 2, true},
                           {393216, 1},      {393216, 2},      {393216, 1, true}, {393216, 2, true},
                           {32768, 2, false, true}, {131072, 2, false, true}, {393216, 2, false, true},
                           {32768, 2, false, false, true}, {131072, 2, false, false, true}, {393216, 2, false, false, true},
                           {32768, 2, false, true, true}, {131072, 2, false, true, true}, {393216, 2, false, true, true},
                           {131072, 2}, {131072, 2, false, true}};
    bool warmed = false;
    for (const TCase& tc : cases) {
        const int64_t ctx = tc.ctx;
        const bool e4 = tc.fmt >= 1, v4 = tc.fmt == 2;
        const int R = 4096;
        const bool window = ctx == 0;
        const int64_t pos0 = window ? 8192 : ctx, cap = window ? kExtent + 8 : ctx + R;
        const size_t el = e4 ? 1 : 2;
        uint8_t* kc = zeros<uint8_t>((size_t) kKvHeads * cap * kHeadDim * el);
        uint8_t* vc = zeros<uint8_t>((size_t) kKvHeads * cap * (v4 ? kVq4HeadBytes : kHeadDim * el));
        uint8_t* st = zeros<uint8_t>((size_t) kKvHeads * R * kHeadDim * el);
        uint8_t* sv = zeros<uint8_t>((size_t) kKvHeads * R * kHeadDim * el);
        const std::vector<float> q = randn((size_t) R * kHeads * kHeadDim, 0.8f), rs = randn((size_t) R * kHeads * kRel, 1.0f);
        float *dq = dev(q), *drs = dev(rs), *dsink = zeros<float>((size_t) R * kHeads), *dt = dev(randn((size_t) kRel * kExtent, 0.3f));
        float* out = zeros<float>((size_t) R * kHeads * kHeadDim);
        AttnPromptArgs a;
        a.q = dq;
        a.r = drs;
        a.sink = dsink;
        a.rel_table = dt;
        a.pos0 = pos0;
        a.k_cache = kc;
        a.v_cache = vc;
        a.cap = cap;
        a.k_chunk = window ? st : kc;
        a.v_chunk = window ? sv : vc;
        a.chunk_cap = window ? R : cap;
        a.window = window ? kExtent : 0;
        a.fp8 = e4;   // zero codes: the E4M3 and 4-bit caches read as zeros like the fp16 ones
        a.v_q4 = v4;
        a.qk_fp8 = tc.qk8;
        a.lazy_max = tc.lazy;
        a.far_overlap = tc.ovl;
        const auto call = [&] {
            attention_prompt(a, R, out, S);
            if (v4) rotate_heads(out, R, S);
        };
        if (!warmed) {
            const auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1)) {
                call();
                cudaDeviceSynchronize();
            }
            warmed = true;
        }
        const double us = time_us(call, ctx >= 131072 ? 3 : 10);
        double pairs = 0;   // (query, key) pairs
        for (int r = 0; r < R; ++r) pairs += window ? kExtent : (double) (pos0 + r + 1);
        const double flop = pairs * kHeads * kHeadDim * 4;
        char what[64];
        if (window) std::snprintf(what, sizeof what, "window, e4m3");
        else std::snprintf(what, sizeof what, "full at %lldK, %s%s%s%s", (long long) (ctx / 1024), v4 ? "k8v4" : e4 ? "e4m3" : "fp16",
                           tc.qk8 ? " qk8" : "", tc.lazy ? " lazy" : "", tc.ovl ? " ovl" : "");
        std::printf("  attention_prompt %-20s %d rows: %8.0f us (%.1f TFLOP/s of QK and PV)\n", what, R, us, flop / us / 1e6);
        cudaFree(kc);
        cudaFree(vc);
        cudaFree(st);
        cudaFree(sv);
        cudaFree(dq);
        cudaFree(drs);
        cudaFree(dsink);
        cudaFree(dt);
        cudaFree(out);
    }
}

// ---- INT8 caches in a full layer: the far tiles and qk_int8, the far keys' Q K^T on the INT8 tensor cores ----------------

// The reference of qk_int8 rounds each row's query as the kernel does: by the group of 64 dims to INT8 codes of step
// max |q| / 127 (a zero group: zeros), for the keys below the far bound of the row's block (blocks of 64 positions start at
// multiples of 64). Those keys keep their exact values there (code times scale); the near keys and every value go through
// fp16, as on the far tiles' fp16 path.
void test_attention_prompt_int8() {
    {
        const int R = 300;
        const int64_t pos0 = 3000, full_cap = 4096;
        KeyBank kb;
        kb.make(kI8, pos0 + R);
        const std::vector<float> q = randn((size_t) R * kHeads * kHeadDim, 0.8f), rs = randn((size_t) R * kHeads * kRel, 1.0f);
        const std::vector<float> sink = randn((size_t) R * kHeads, 2.0f), table = randn((size_t) kRel * kExtent, 0.3f);
        const std::vector<uint8_t> kc = kb.cache(true, full_cap, 0, pos0 + R), vc = kb.cache(false, full_cap, 0, pos0 + R);
        uint8_t *dkc = dev(kc), *dvc = dev(vc);
        float *dq = dev(q), *drs = dev(rs), *dsink = dev(sink), *dt = dev(table);
        float *out = zeros<float>((size_t) R * kHeads * kHeadDim), *out8 = zeros<float>((size_t) R * kHeads * kHeadDim);
        AttnPromptArgs a;
        a.q = dq;
        a.r = drs;
        a.sink = dsink;
        a.rel_table = dt;
        a.pos0 = pos0;
        a.k_cache = dkc;
        a.v_cache = dvc;
        a.cap = full_cap;
        a.k_chunk = dkc;
        a.v_chunk = dvc;
        a.chunk_cap = full_cap;
        a.int8 = true;
        a.window = 0;
        attention_prompt(a, R, out, S);
        AttnPromptArgs c8 = a;
        c8.qk_int8 = true;
        attention_prompt(c8, R, out8, S);
        const std::vector<float> got = host(out, (size_t) R * kHeads * kHeadDim), got8 = host(out8, (size_t) R * kHeads * kHeadDim);
        const auto h16 = [](double x) { return h2d(f2h((float) x)); };   // a code times its scale, rounded to fp16
        std::vector<float> gh, g8;
        std::vector<double> refh, ref8, refx;
        int64_t far_keys = 0, all_keys = 0;
        for (int r = 0; r < R; r += 7)
            for (int h = 0; h < kHeads; ++h) {
                const int g = h / 3;
                const int64_t p = pos0 + r, q0 = p / 64 * 64, kfar = std::max<int64_t>(0, (q0 - kExtent + 1) / 64 * 64);
                const float* qr = &q[((size_t) r * kHeads + h) * kHeadDim];
                double qq[kHeadDim];
                for (int grp = 0; grp < 2; ++grp) {
                    float m = 0.f;
                    for (int i = grp * 64; i < grp * 64 + 64; ++i) m = std::max(m, std::fabs(qr[i]));
                    const float inv = m > 0.f ? 127.f / m : 0.f, step = m * (1.f / 127.f);
                    for (int i = grp * 64; i < grp * 64 + 64; ++i)
                        qq[i] = (double) std::clamp((int) std::nearbyint(qr[i] * inv), -127, 127) * (double) step;
                }
                for (int which = 0; which < 3; ++which) {   // the fp16 path, qk_int8, qk_int8's keys with exact queries
                    std::vector<double> sc;
                    double mx = sink[(size_t) r * kHeads + h];
                    for (int64_t key = 0; key <= p; ++key) {
                        const bool far = which > 0 && key < kfar;
                        double d = 0;
                        for (int i = 0; i < kHeadDim; ++i)
                            d += (far && which == 1 ? qq[i] : (double) qr[i]) * (far ? kb.key(g, key, i) : h16(kb.key(g, key, i)));
                        d *= a.scale;
                        const int64_t dist = p - key;
                        if (dist < kExtent)
                            for (int i = 0; i < kRel; ++i) d += (double) rs[((size_t) r * kHeads + h) * kRel + i] * table[(size_t) i * kExtent + dist];
                        sc.push_back(d);
                        mx = std::max(mx, d);
                    }
                    double den = std::exp(sink[(size_t) r * kHeads + h] - mx);
                    for (double& s : sc) den += (s = std::exp(s - mx));
                    for (int i = 0; i < kHeadDim; ++i) {
                        double acc = 0;
                        for (int64_t key = 0; key <= p; ++key) acc += sc[(size_t) key] * h16(kb.val(g, key, i));
                        (which == 0 ? refh : which == 1 ? ref8 : refx).push_back(acc / den);
                        if (which == 0) gh.push_back(got[((size_t) r * kHeads + h) * kHeadDim + i]);
                        if (which == 1) g8.push_back(got8[((size_t) r * kHeads + h) * kHeadDim + i]);
                    }
                }
                far_keys += kfar;
                all_keys += p + 1;
            }
        report("attention_prompt full int8 (far tiles) vs CPU", gh, refh, 4e-3);
        std::printf("  output hash %016llx\n", (unsigned long long) fnv(got.data(), got.size() * 4));
        char name[96];
        std::snprintf(name, sizeof name, "  qk_int8 vs CPU with INT8 queries (%.0f%% far)", 100.0 * far_keys / all_keys);
        report(name, g8, ref8, 4e-3);
        std::printf("  output hash %016llx\n", (unsigned long long) fnv(got8.data(), got8.size() * 4));
        {   // the queries' rounding against the exact reference, and against the fp16 path: information, not a check
            double max_abs = 0, max_ref = 0, d16 = 0, m16 = 0;
            for (size_t i = 0; i < g8.size(); ++i) {
                max_abs = std::max(max_abs, std::fabs(g8[i] - refx[i]));
                max_ref = std::max(max_ref, std::fabs(refx[i]));
            }
            for (size_t i = 0; i < got.size(); ++i) {
                d16 = std::max(d16, (double) std::fabs(got8[i] - got[i]));
                m16 = std::max(m16, (double) std::fabs(got[i]));
            }
            std::printf("  qk_int8 vs CPU with exact queries        max abs %.3e  max rel %.3e  (the rounding)\n", max_abs,
                        max_abs / std::max(max_ref, 1e-30));
            std::printf("  qk_int8 vs the fp16 path (all rows)       max abs %.3e  max rel %.3e\n", d16, d16 / std::max(m16, 1e-30));
        }
        AttnPromptArgs b8 = c8;   // rows 37.. as their own chunk: their blocks start at the same multiples of 64
        b8.pos0 = pos0 + 37;
        b8.q = dq + (size_t) 37 * kHeads * kHeadDim;
        b8.r = drs + (size_t) 37 * kHeads * kRel;
        b8.sink = dsink + (size_t) 37 * kHeads;
        float* out9 = zeros<float>((size_t) (R - 37) * kHeads * kHeadDim);
        attention_prompt(b8, R - 37, out9, S);
        const std::vector<float> g9 = host(out9, (size_t) (R - 37) * kHeads * kHeadDim);
        same_bits("  qk_int8: rows 37.. as a chunk of their own", g9.data(), &got8[(size_t) 37 * kHeads * kHeadDim], g9.size() * 4);
        for (void* x : {(void*) dkc, (void*) dvc, (void*) dq, (void*) drs, (void*) dsink, (void*) dt, (void*) out, (void*) out8, (void*) out9})
            cudaFree(x);
    }
    // timing: a chunk of the prompt's 4,096 rows in a full layer after 32K, 128K and 384K positions, the fp16 path and qk_int8
    bool warmed = false;
    for (const int64_t ctx : {(int64_t) 32768, (int64_t) 131072, (int64_t) 393216})
        for (const bool qk : {false, true}) {
            const int R = 4096;
            const int64_t cap = ctx + R;
            uint8_t* kc = zeros<uint8_t>((size_t) kKvHeads * cap * kKvInt8RowBytes);
            uint8_t* vc = zeros<uint8_t>((size_t) kKvHeads * cap * kKvInt8RowBytes);
            const std::vector<float> q = randn((size_t) R * kHeads * kHeadDim, 0.8f), rs = randn((size_t) R * kHeads * kRel, 1.0f);
            float *dq = dev(q), *drs = dev(rs), *dsink = zeros<float>((size_t) R * kHeads), *dt = dev(randn((size_t) kRel * kExtent, 0.3f));
            float* out = zeros<float>((size_t) R * kHeads * kHeadDim);
            AttnPromptArgs a;
            a.q = dq;
            a.r = drs;
            a.sink = dsink;
            a.rel_table = dt;
            a.pos0 = ctx;
            a.k_cache = kc;
            a.v_cache = vc;
            a.cap = cap;
            a.k_chunk = kc;
            a.v_chunk = vc;
            a.chunk_cap = cap;
            a.window = 0;
            a.int8 = true;   // zero codes and scales: the cache reads as zeros
            a.qk_int8 = qk;
            const auto call = [&] { attention_prompt(a, R, out, S); };
            if (!warmed) {
                const auto t0 = std::chrono::steady_clock::now();
                while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1)) {
                    call();
                    cudaDeviceSynchronize();
                }
                warmed = true;
            }
            const double us = time_us(call, ctx >= 131072 ? 3 : 10);
            double pairs = 0;
            for (int r = 0; r < R; ++r) pairs += (double) (ctx + r + 1);
            char what[64];
            std::snprintf(what, sizeof what, "full at %lldK, int8%s", (long long) (ctx / 1024), qk ? " qk8" : "");
            std::printf("  attention_prompt %-20s %d rows: %8.0f us (%.1f TFLOP/s of QK and PV)\n", what, R, us,
                        pairs * kHeads * kHeadDim * 4 / us / 1e6);
            for (void* x : {(void*) kc, (void*) vc, (void*) dq, (void*) drs, (void*) dsink, (void*) dt, (void*) out}) cudaFree(x);
        }
}

// ---- --kv i8v4 in a full layer: INT8 keys under one scale a row in 64-position blocks, rotated 4-bit values -----------

// The prompt path sets qk_int8 for these visits (the kernel refuses far keys without it): the far keys' Q K^T on the
// INT8 tensor cores, one integer sum a score, each row's query rounded by its whole row (step max |q| / 127) as its keys
// are. The reference rounds the query so for the keys below the far bound of the row's block; those keep their exact
// values (code times scale), the near keys go through fp16, the values are their 4-bit rows' (the output rotated back).
// Then rows 37.. as a chunk of their own, the decode path over the same caches (its INT8 keys on the tensor cores), and
// the time of a chunk of 4,096 rows.
void test_attention_prompt_i8v4() {
    {
        const int R = 300;
        const int64_t pos0 = 3000, cap = 4096, n = pos0 + R;
        std::vector<uint8_t> kc((size_t) i8v4_key_bytes(cap), 0), vc((size_t) kKvHeads * cap * kVq4HeadBytes, 0);
        std::vector<double> kd((size_t) kKvHeads * n * kHeadDim), vd((size_t) kKvHeads * n * kHeadDim);   // [head][position][dim]
        for (int h = 0; h < kKvHeads; ++h)
            for (int64_t p = 0; p < n; ++p) {
                const std::vector<float> kf = randn(kHeadDim, 0.6f), vf = randn(kHeadDim, 1.0f);
                double* kx = &kd[((size_t) h * n + p) * kHeadDim];
                float m = 0.f;
                for (const float x : kf) m = std::max(m, std::fabs(x));
                const uint16_t sh = f2h(m / 127.f);
                const float sc = (float) h2d(sh);
                std::memcpy(&kc[(size_t) i8v4_scale(p, h)], &sh, 2);   // the row's codes and scale in their block
                for (int d = 0; d < kHeadDim; ++d) {
                    const int c = sc > 0.f ? std::clamp((int) std::nearbyint(kf[d] / sc), -127, 127) : 0;
                    kc[(size_t) i8v4_row(p, h) + d] = (uint8_t) (int8_t) c;
                    kx[d] = (double) c * sc;
                }
                uint8_t* vr = &vc[((size_t) p * kKvHeads + h) * kVq4HeadBytes];
                vq4_encode(vf.data(), vr);
                vq4_decode(vr, &vd[((size_t) h * n + p) * kHeadDim]);
            }
        const std::vector<float> q = randn((size_t) R * kHeads * kHeadDim, 0.8f), rs = randn((size_t) R * kHeads * kRel, 1.0f);
        const std::vector<float> sink = randn((size_t) R * kHeads, 2.0f), table = randn((size_t) kRel * kExtent, 0.3f);
        uint8_t *dkc = dev(kc), *dvc = dev(vc);
        float *dq = dev(q), *drs = dev(rs), *dsink = dev(sink), *dt = dev(table);
        AttnPromptArgs a;
        a.q = dq;
        a.r = drs;
        a.sink = dsink;
        a.rel_table = dt;
        a.pos0 = pos0;
        a.k_cache = dkc;
        a.v_cache = dvc;
        a.cap = cap;
        a.k_chunk = dkc;
        a.v_chunk = dvc;
        a.chunk_cap = cap;
        a.int8 = true;
        a.v_q4 = true;
        a.window = 0;
        {   // far keys without qk_int8: refused (i8v4's far tiles take the INT8 tensor cores only)
            bool refused = false;
            float* out0 = zeros<float>((size_t) R * kHeads * kHeadDim);
            try {
                attention_prompt(a, R, out0, S);
            } catch (const std::exception&) {
                refused = true;
            }
            cudaFree(out0);
            std::printf("%-44s %s\n", "attention_prompt i8v4 without qk_int8", refused ? "refused" : "FAIL");
            failures += !refused;
        }
        a.qk_int8 = true;
        // qk_int8, and with the lazy maximum (as the prompt path runs it)
        std::vector<float> got[2];
        for (int v = 0; v < 2; ++v) {
            AttnPromptArgs c = a;
            c.lazy_max = v == 1;
            float* out = zeros<float>((size_t) R * kHeads * kHeadDim);
            attention_prompt(c, R, out, S);
            rotate_heads(out, R, S);
            got[v] = host(out, (size_t) R * kHeads * kHeadDim);
            cudaFree(out);
        }
        const auto h16 = [](double x) { return h2d(f2h((float) x)); };
        std::vector<float> g8, gl;
        std::vector<double> ref8;
        int64_t far_keys = 0, all_keys = 0;
        for (int r = 0; r < R; r += 7)
            for (int h = 0; h < kHeads; ++h) {
                const int g = h / 3;
                const int64_t p = pos0 + r, q0 = p / 64 * 64, kfar = std::max<int64_t>(0, (q0 - kExtent + 1) / 64 * 64);
                const float* qr = &q[((size_t) r * kHeads + h) * kHeadDim];
                float m = 0.f;
                for (int i = 0; i < kHeadDim; ++i) m = std::max(m, std::fabs(qr[i]));
                const float inv = m > 0.f ? 127.f / m : 0.f, step = m * (1.f / 127.f);
                double qq[kHeadDim];
                for (int i = 0; i < kHeadDim; ++i) qq[i] = (double) std::clamp((int) std::nearbyint(qr[i] * inv), -127, 127) * (double) step;
                std::vector<double> sc;
                double mx = sink[(size_t) r * kHeads + h];
                for (int64_t key = 0; key <= p; ++key) {
                    const bool far = key < kfar;
                    const double* kx = &kd[((size_t) g * n + key) * kHeadDim];
                    double d = 0;
                    for (int i = 0; i < kHeadDim; ++i) d += (far ? qq[i] : (double) qr[i]) * (far ? kx[i] : h16(kx[i]));
                    d *= a.scale;
                    const int64_t dist = p - key;
                    if (dist < kExtent)
                        for (int i = 0; i < kRel; ++i) d += (double) rs[((size_t) r * kHeads + h) * kRel + i] * table[(size_t) i * kExtent + dist];
                    sc.push_back(d);
                    mx = std::max(mx, d);
                }
                double den = std::exp(sink[(size_t) r * kHeads + h] - mx);
                for (double& s : sc) den += (s = std::exp(s - mx));
                for (int i = 0; i < kHeadDim; ++i) {
                    double acc = 0;
                    for (int64_t key = 0; key <= p; ++key) acc += sc[(size_t) key] * vd[((size_t) g * n + key) * kHeadDim + i];
                    const size_t at = ((size_t) r * kHeads + h) * kHeadDim + i;
                    ref8.push_back(acc / den);
                    g8.push_back(got[0][at]);
                    gl.push_back(got[1][at]);
                }
                far_keys += kfar;
                all_keys += p + 1;
            }
        char name[96];
        std::snprintf(name, sizeof name, "attention_prompt full i8v4 vs CPU (%.0f%% far)", 100.0 * far_keys / all_keys);
        report(name, g8, ref8, 4e-3);
        std::printf("  output hash %016llx\n", (unsigned long long) fnv(got[0].data(), got[0].size() * 4));
        report("  lazy max vs CPU", gl, ref8, 4e-3);
        report("  lazy max vs without", got[1], got[0], 1e-3);
        std::printf("  output hash %016llx\n", (unsigned long long) fnv(got[1].data(), got[1].size() * 4));
        {   // rows 37.. as their own chunk: their blocks start at the same multiples of 64
            AttnPromptArgs b = a;
            b.lazy_max = true;
            b.pos0 = pos0 + 37;
            b.q = dq + (size_t) 37 * kHeads * kHeadDim;
            b.r = drs + (size_t) 37 * kHeads * kRel;
            b.sink = dsink + (size_t) 37 * kHeads;
            float* out9 = zeros<float>((size_t) (R - 37) * kHeads * kHeadDim);
            attention_prompt(b, R - 37, out9, S);
            rotate_heads(out9, R - 37, S);
            const std::vector<float> g9 = host(out9, (size_t) (R - 37) * kHeads * kHeadDim);
            same_bits("  lazy max: rows 37.. as a chunk of their own", g9.data(), &got[1][(size_t) 37 * kHeads * kHeadDim],
                      g9.size() * 4);
            cudaFree(out9);
        }
        {   // the decode kernel on the same rows and caches, windows of 8 rows
            std::vector<int32_t> pos(R);
            for (int r = 0; r < R; ++r) pos[r] = (int32_t) (pos0 + r);
            int32_t* dpos = dev(pos);
            AttnArgs d;
            d.q = dq;
            d.r = drs;
            d.sink = dsink;
            d.rel_table = dt;
            d.pos = dpos;
            d.k_cache = dkc;
            d.v_cache = dvc;
            d.cap = cap;
            d.int8 = true;
            d.v_q4 = true;
            d.window = 0;
            void* scr = zeros<uint8_t>(attention_decode_scratch(8, n));
            float* dout = zeros<float>((size_t) R * kHeads * kHeadDim);
            for (int r0 = 0; r0 < R; r0 += 8) {
                AttnArgs w = d;
                w.q = dq + (size_t) r0 * kHeads * kHeadDim;
                w.r = drs + (size_t) r0 * kHeads * kRel;
                w.sink = dsink + (size_t) r0 * kHeads;
                w.pos = dpos + r0;
                attention_decode(w, std::min(8, R - r0), n, scr, dout + (size_t) r0 * kHeads * kHeadDim, S);
            }
            const std::vector<float> dec = host(dout, (size_t) R * kHeads * kHeadDim);
            std::snprintf(name, sizeof name, "  vs attention_decode (all %d rows)", R);
            report(name, got[1], dec, 4e-3);
            for (void* x : {(void*) dpos, scr, (void*) dout}) cudaFree(x);
        }
        for (void* x : {(void*) dkc, (void*) dvc, (void*) dq, (void*) drs, (void*) dsink, (void*) dt}) cudaFree(x);
    }
    // timing, after a second of load: a chunk of the prompt's 4,096 rows after 32K, 128K and 384K positions, as served
    // (qk_int8, the lazy maximum, the values rotated back)
    bool warmed = false;
    for (const int64_t ctx : {(int64_t) 32768, (int64_t) 131072, (int64_t) 393216}) {
        const int R = 4096;
        const int64_t cap = ctx + R;
        uint8_t* kc = zeros<uint8_t>((size_t) i8v4_key_bytes(cap));   // zero codes and scales: the cache reads as zeros
        uint8_t* vc = zeros<uint8_t>((size_t) kKvHeads * cap * kVq4HeadBytes);
        const std::vector<float> q = randn((size_t) R * kHeads * kHeadDim, 0.8f), rs = randn((size_t) R * kHeads * kRel, 1.0f);
        float *dq = dev(q), *drs = dev(rs), *dsink = zeros<float>((size_t) R * kHeads), *dt = dev(randn((size_t) kRel * kExtent, 0.3f));
        float* out = zeros<float>((size_t) R * kHeads * kHeadDim);
        AttnPromptArgs a;
        a.q = dq;
        a.r = drs;
        a.sink = dsink;
        a.rel_table = dt;
        a.pos0 = ctx;
        a.k_cache = kc;
        a.v_cache = vc;
        a.cap = cap;
        a.k_chunk = kc;
        a.v_chunk = vc;
        a.chunk_cap = cap;
        a.window = 0;
        a.int8 = true;
        a.v_q4 = true;
        a.qk_int8 = true;
        a.lazy_max = true;
        const auto call = [&] {
            attention_prompt(a, R, out, S);
            rotate_heads(out, R, S);
        };
        if (!warmed) {
            const auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1)) {
                call();
                cudaDeviceSynchronize();
            }
            warmed = true;
        }
        const double us = time_us(call, ctx >= 131072 ? 3 : 10);
        double pairs = 0;
        for (int r = 0; r < R; ++r) pairs += (double) (ctx + r + 1);
        char what[64];
        std::snprintf(what, sizeof what, "full at %lldK, i8v4 qk8 lazy", (long long) (ctx / 1024));
        std::printf("  attention_prompt %-20s %d rows: %8.0f us (%.1f TFLOP/s of QK and PV)\n", what, R, us,
                    pairs * kHeads * kHeadDim * 4 / us / 1e6);
        for (void* x : {(void*) kc, (void*) vc, (void*) dq, (void*) drs, (void*) dsink, (void*) dt, (void*) out}) cudaFree(x);
    }
}

// A chunk's staged rows into the window ring (stage_to_ring): the last `keep` positions of the chunk, cell for cell, in each
// format, past the ring's wrap; the ring's other cells untouched.
void test_stage_to_ring() {
    for (const Kv kv : {kF16, kE4M3, kI8, kNvfp4}) {
        const int R = 3000, keep = kExtent;
        const int64_t pos0 = 5000, stage_cap = 4096, ring_cap = kExtent + 8;
        KeyBank kb;
        kb.make(kv, pos0 + R);
        const std::vector<uint8_t> ks = kb.cache(true, stage_cap, pos0, pos0 + R), vs = kb.cache(false, stage_cap, pos0, pos0 + R);
        std::vector<uint8_t> kr = kb.cache(true, ring_cap, pos0 - ring_cap, pos0), vr = kb.cache(false, ring_cap, pos0 - ring_cap, pos0);
        uint8_t *dks = dev(ks), *dvs = dev(vs), *dkr = dev(kr), *dvr = dev(vr);
        stage_to_ring(dks, dvs, stage_cap, dkr, dvr, ring_cap, pos0, R, keep, (int) kv_bytes(kv), S);
        const std::vector<uint8_t> gk = host(dkr, kr.size()), gv = host(dvr, vr.size());
        // the ring before, its cells of the chunk's last `keep` positions replaced
        std::vector<uint8_t> wk = kr, wv = vr;
        const std::vector<uint8_t> nk = kb.cache(true, ring_cap, pos0 + R - keep, pos0 + R), nv = kb.cache(false, ring_cap, pos0 + R - keep, pos0 + R);
        const size_t cell = (size_t) kKvHeads * kv_bytes(kv);
        for (int64_t p = pos0 + R - keep; p < pos0 + R; ++p) {
            std::memcpy(&wk[(size_t) (p % ring_cap) * cell], &nk[(size_t) (p % ring_cap) * cell], cell);
            std::memcpy(&wv[(size_t) (p % ring_cap) * cell], &nv[(size_t) (p % ring_cap) * cell], cell);
        }
        char name[64];
        std::snprintf(name, sizeof name, "stage_to_ring %s (keys)", kv_name(kv));
        same_bits(name, gk.data(), wk.data(), wk.size());
        std::snprintf(name, sizeof name, "stage_to_ring %s (values)", kv_name(kv));
        same_bits(name, gv.data(), wv.data(), wv.size());
        cudaFree(dks);
        cudaFree(dvs);
        cudaFree(dkr);
        cudaFree(dvr);
    }
}

// ---- router ----------------------------------------------------------------------------------------------------------------

void test_router() {
    const int R = 512, NE = 128, K = 8;
    const std::vector<float> x = randn((size_t) R * E, 1.0f), gate = randn((size_t) NE * E, 0.02f), bias = randn(NE, 0.05f);
    float *dx = dev(x), *dg = dev(gate), *db = dev(bias);
    float *lg_a = zeros<float>((size_t) R * NE), *lg_b = zeros<float>((size_t) R * NE), *wa = zeros<float>((size_t) R * K), *wb = zeros<float>((size_t) R * K);
    int32_t *ia = zeros<int32_t>((size_t) R * K), *ib = zeros<int32_t>((size_t) R * K);
    bk::RouterArgs ra;
    ra.n_expert = NE;
    ra.n_embd = E;
    ra.k = K;
    ra.weight_scale = 8.f;
    ra.gate = bk::RouterGate::Sigmoid;
    bk::router(dx, dg, db, R, ra, lg_a, ia, wa, S);
    bk::f32_rows_dot(dx, dg, lg_b, R, NE, E, S);
    bk::router_select(lg_b, db, R, ra, ib, wb, S);
    cudaDeviceSynchronize();
    const std::vector<float> la = host(lg_a, (size_t) R * NE), lb = host(lg_b, (size_t) R * NE);
    std::vector<double> ref((size_t) R * NE);
    for (int r = 0; r < R; ++r)
        for (int e = 0; e < NE; ++e) {
            double s = 0;
            for (int c = 0; c < E; ++c) s += (double) x[(size_t) r * E + c] * gate[(size_t) e * E + c];
            ref[(size_t) r * NE + e] = s;
        }
    report("f32_rows_dot (router scores) vs CPU", lb, ref, 1e-5);
    report("  router's own scores vs CPU", la, ref, 1e-5);
    const std::vector<int32_t> ha = host(ia, (size_t) R * K), hb = host(ib, (size_t) R * K);
    int differ = 0;
    for (int r = 0; r < R; ++r) differ += std::memcmp(&ha[(size_t) r * K], &hb[(size_t) r * K], K * 4) != 0;
    std::printf("%-44s %d of %d rows choose other experts%s\n", "  f32_rows_dot + router_select vs router", differ, R, differ ? "" : " (none)");
    failures += differ > R / 100;
    const double us = time_us([&] { bk::f32_rows_dot(dx, dg, lg_b, R, NE, E, S); });
    std::printf("  f32_rows_dot %d x %d x %d: %.1f us (%.1f TFLOP/s)\n", R, NE, E, us, 2.0 * R * NE * E / us / 1e6);
}

// ---- the experts' sort -----------------------------------------------------------------------------------------------------

void test_sort() {
    const int R = 2048, NE = 128, K = 8, P = R * K;
    std::vector<int32_t> ids((size_t) P);
    std::vector<int> perm(NE);
    std::iota(perm.begin(), perm.end(), 0);
    for (int r = 0; r < R; ++r) {   // distinct experts a row, skewed toward the low ones
        std::shuffle(perm.begin(), perm.end(), rng);
        std::partial_sort(perm.begin(), perm.begin() + K, perm.end(), [&](int a, int b) { return (a % 37) < (b % 37); });
        for (int s = 0; s < K; ++s) ids[(size_t) r * K + s] = perm[s];
    }
    int32_t* dids = dev(ids);
    int32_t *bounds = zeros<int32_t>(NE + 1), *tok = zeros<int32_t>(P), *dst = zeros<int32_t>(P), *ex = zeros<int32_t>(P);
    void* scr = zeros<uint8_t>(bk::moe_sort_scratch(P, NE));
    bk::moe_sort(dids, R, K, NE, scr, bounds, tok, dst, ex, S);
    std::vector<int32_t> rb(NE + 1, 0), rt, rd, re;
    for (int e = 0; e < NE; ++e) {
        rb[e] = (int32_t) rt.size();
        for (int i = 0; i < P; ++i)
            if (ids[(size_t) i] == e) {
                rt.push_back(i / K);
                rd.push_back(i);
                re.push_back(e);
            }
    }
    rb[NE] = P;
    const bool ok = host(bounds, NE + 1) == rb && host(tok, P) == rt && host(dst, P) == rd && host(ex, P) == re;
    std::printf("%-44s %s\n", "moe_sort vs CPU stable sort (2,048 rows)", ok ? "exact" : "FAIL");
    failures += !ok;
    const double us = time_us([&] { bk::moe_sort(dids, R, K, NE, scr, bounds, tok, dst, ex, S); });
    std::printf("  moe_sort 2,048 rows x 8: %.1f us\n", us);

    // pairs another card computes (id -1) are left out; bounds[NE] counts the rest
    std::vector<int32_t> part = ids;
    for (size_t i = 0; i < part.size(); ++i)
        if (part[i] % 3 == 0) part[i] = -1;
    bk::moe_sort(dev(part), R, K, NE, scr, bounds, tok, dst, ex, S);
    std::vector<int32_t> pb(NE + 1, 0), pt, pd, pe;
    for (int e = 0; e < NE; ++e) {
        pb[e] = (int32_t) pt.size();
        for (int i = 0; i < P; ++i)
            if (part[(size_t) i] == e) {
                pt.push_back(i / K);
                pd.push_back(i);
                pe.push_back(e);
            }
    }
    pb[NE] = (int32_t) pt.size();
    const std::vector<int32_t> gt = host(tok, P), gd = host(dst, P), ge = host(ex, P);
    const bool ok2 = host(bounds, NE + 1) == pb && std::equal(pt.begin(), pt.end(), gt.begin()) &&
                     std::equal(pd.begin(), pd.end(), gd.begin()) && std::equal(pe.begin(), pe.end(), ge.begin());
    std::printf("%-44s %s\n", "moe_sort leaving pairs out (id -1)", ok2 ? "exact" : "FAIL");
    failures += !ok2;
}

// ---- the softcapped SwiGLU of the MMQ path ---------------------------------------------------------------------------------

void test_swiglu() {
    const int P = 4096, F = 1152, NE = 128;
    const std::vector<float> gu = randn((size_t) P * 2 * F, 3.0f);
    std::vector<float> tails((size_t) NE * 4);
    for (int e = 0; e < NE; ++e) {
        tails[(size_t) e * 4] = 0.5f + 0.01f * e;
        tails[(size_t) e * 4 + 1] = 1.5f - 0.005f * e;
        tails[(size_t) e * 4 + 2] = 0.8f + 0.002f * e;
    }
    std::vector<int32_t> rexp((size_t) P);
    for (int i = 0; i < P; ++i) rexp[(size_t) i] = (int32_t) (rng() % NE);
    float *dgu = dev(gu), *dt = dev(tails), *h = zeros<float>((size_t) P * F);
    int32_t* dre = dev(rexp);
    mmq::SwigluForm form;
    form.gate_softcap = 4.f;
    form.up_softcap = 25.f;
    form.row_expert = dre;
    mmq::swiglu(dgu, h, P, F, false, S, dt, nullptr, 0, form);
    const std::vector<float> got = host(h, (size_t) P * F);
    std::vector<double> ref((size_t) P * F);
    for (int i = 0; i < P; ++i) {
        const float* t = &tails[(size_t) rexp[(size_t) i] * 4];
        for (int f = 0; f < F; ++f) {
            const double g = (double) gu[(size_t) i * 2 * F + f] * t[0], u = (double) gu[(size_t) i * 2 * F + F + f] * t[1];
            ref[(size_t) i * F + f] = 4.0 * std::tanh(g / 4.0) * sig(g) * 25.0 * std::tanh(u / 25.0) * t[2];
        }
    }
    report("mmq::swiglu softcapped, tail by row", got, ref, 5e-5);   // the mmq library builds with -use_fast_math
    // mmq::swiglu_quantize: the q8_1 bytes of swiglu then quantize, for each down type's layout, with and without a tail
    for (const int type : {40, 8}) {
        for (const bool with_tail : {true, false}) {
            const size_t qb = mmq::q8_bytes(P, F);
            uint8_t *a = zeros<uint8_t>(qb), *b = zeros<uint8_t>(qb);
            mmq::swiglu(dgu, h, P, F, false, S, with_tail ? dt : nullptr, nullptr, 0, form);
            mmq::quantize(h, nullptr, a, type, F, F, P, S);
            mmq::swiglu_quantize(dgu, b, type, P, F, S, with_tail ? dt : nullptr, form);
            const std::vector<uint8_t> ha = host(a, qb), hb = host(b, qb);
            char name[96];
            std::snprintf(name, sizeof name, "  swiglu_quantize (%s, %s) vs the two", type == 40 ? "NVFP4" : "Q8_0",
                          with_tail ? "tail" : "no tail");
            same_bits(name, ha.data(), hb.data(), qb);
            if (with_tail && type == 40) {   // the time of one against the two
                const double t2 = time_us([&] {
                    mmq::swiglu(dgu, h, P, F, false, S, dt, nullptr, 0, form);
                    mmq::quantize(h, nullptr, a, type, F, F, P, S);
                });
                const double t1 = time_us([&] { mmq::swiglu_quantize(dgu, b, type, P, F, S, dt, form); });
                std::printf("  %d rows x %d: swiglu + quantize %.1f us, swiglu_quantize %.1f us\n", P, F, t2, t1);
            }
            cudaFree(a);
            cudaFree(b);
        }
    }
}

// ---- the routed experts ------------------------------------------------------------------------------------------------------

// n_expert blobs of `type` (NVFP4 with a random scale tail, or Q8_0) at `stride` bytes, and their dequantized weights.
struct Experts {
    bk::NativeExpertLayout L;
    size_t stride = 0;
    std::vector<uint8_t> blobs;
    std::vector<std::vector<float>> wg, wu, wd;
    std::vector<float> tail;   // [n][4]
    void make(int type, int n, int F, size_t read_past = 0) {
        const auto* tr = ggml_get_type_traits((ggml_type) type);
        L = bk::native_expert_layout(type, type, E, F);
        L.gate_softcap = 4.f;
        L.up_softcap = 25.f;
        const size_t unit = type == 40 ? 144 : 272;
        stride = (L.bytes + unit - 1) / unit * unit;
        blobs.assign((size_t) n * stride + read_past, 0);
        wg.resize(n);
        wu.resize(n);
        wd.resize(n);
        tail.assign((size_t) n * 4, 1.f);
        for (int e = 0; e < n; ++e) {
            uint8_t* b = blobs.data() + (size_t) e * stride;
            const float gs = type == 40 ? (0.25f / 2688.0f) : 1.0f;
            const float inv_gs = 1.0f / gs;
            auto put = [&](std::vector<float>& deq, int rows, int k, size_t row_bytes, uint8_t* dst) {
                std::vector<float> w = randn((size_t) rows * k, 0.05f);
                if (type == 40)
                    for (float& v : w) v *= inv_gs;
                deq.resize((size_t) rows * k);
                for (int r = 0; r < rows; ++r) {
                    tr->from_float_ref(&w[(size_t) r * k], dst + (size_t) r * row_bytes, k);
                    tr->to_float(dst + (size_t) r * row_bytes, &deq[(size_t) r * k], k);
                }
            };
            put(wg[e], F, E, L.gu_row, b);
            put(wu[e], F, E, L.up_row, b + L.up_off);
            put(wd[e], E, F, L.d_row, b + L.down_off);
            if (type == 40) {
                float* t = &tail[(size_t) e * 4];
                t[0] = (0.7f + 0.004f * e) * gs;
                t[1] = (1.3f - 0.003f * e) * gs;
                t[2] = (0.9f + 0.001f * e) * gs;
                t[3] = 0.f;
                std::memcpy(b + L.bytes - 16, t, 16);
            }
        }
    }
};

void test_experts(int type) {
    const int NE = 128, K = 8, F = 1152, R = 256, P = R * K;
    Experts ex;
    // The last MMQ down tile may read beyond the final expert, as in the resident model buffer.
    const size_t past = std::max<size_t>(16, std::max(mmq::read_past_bytes(type, E), mmq::read_past_bytes(type, F)));
    ex.make(type, NE, F, past);
    std::vector<int32_t> ids((size_t) P);
    std::vector<int> perm(NE);
    std::iota(perm.begin(), perm.end(), 0);
    for (int r = 0; r < R; ++r) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int s = 0; s < K; ++s) ids[(size_t) r * K + s] = perm[s];
    }
    const std::vector<float> w = randn((size_t) P, 0.5f, 1.f), x = randn((size_t) R * E, 1.0f);
    uint8_t* blobs = dev(ex.blobs);
    int32_t* dids = dev(ids);
    float *dw = dev(w), *dx = dev(x);
    // the prompt path: sort, q8_1 rows by expert, gate/up, softcapped SwiGLU, q8_1 H, down, the weighted sum
    int32_t *bounds = zeros<int32_t>(NE + 1), *tok = zeros<int32_t>(P), *dst = zeros<int32_t>(P), *rexp = zeros<int32_t>(P), *ident = zeros<int32_t>(P);
    void* scr = zeros<uint8_t>(bk::moe_sort_scratch(P, NE));
    void* xq = zeros<uint8_t>(mmq::q8_bytes(P, E));
    float *gu = zeros<float>((size_t) P * 2 * F), *h = zeros<float>((size_t) P * F), *y = zeros<float>((size_t) R * E);
    mmq::iota(ident, P, S);
    mmq::load(type, 2 * F);
    mmq::load(type, E);
    mmq::Context ctx;
    const uint8_t* base = blobs;                  // the experts' strided blobs,
    const unsigned long long* elsewhere = nullptr;   // and the table of the ones that lie elsewhere (null: none)
    const auto prompt = [&](int rows, const int32_t* ids_r, const float* x_r, const float* w_r, float* y_r) {
        const int pairs = rows * K;
        bk::moe_sort(ids_r, rows, K, NE, scr, bounds, tok, dst, rexp, S);
        mmq::quantize(x_r, tok, xq, type, E, E, pairs, S);
        mmq::Product p;
        p.w = base;
        p.w_table = elsewhere;
        p.type = type;
        p.w_rows = 2 * F;
        p.w_cols = E;
        p.expert_bytes = ex.stride;
        p.n = NE;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ident;
        p.total_rows = pairs;
        p.max_rows = rows;
        p.opt_rows = (pairs + NE - 1) / NE;
        p.pack = true;   // as the prompt path launches its experts
        p.dst = gu;
        p.ld_dst = 2 * F;
        ctx.run(p, S);
        mmq::SwigluForm form;
        form.gate_softcap = 4.f;
        form.up_softcap = 25.f;
        form.row_expert = rexp;
        form.tail_stride = ex.stride;   // the tails read in the blobs, as the engine reads them
        form.tail_table = elsewhere;
        form.tail_off = ex.L.bytes - 16;
        mmq::swiglu_quantize(gu, xq, type, pairs, F, S, type == 40 ? (const float*) (base + ex.L.bytes - 16) : nullptr, form);
        mmq::Product d = p;
        d.w = base + ex.L.down_off;
        d.w_off = ex.L.down_off;
        d.w_rows = E;
        d.w_cols = F;
        d.ids = dst;
        d.dst = gu;
        d.ld_dst = E;
        ctx.run(d, S);
        moe_combine(gu, w_r, rows, K, y_r, S);
    };
    prompt(R, dids, dx, dw, y);
    const std::vector<float> got = host(y, (size_t) R * E);
    // the decode path, 8 rows a window: moe_plan, native_expert_grouped, moe_combine
    std::vector<float> dec;
    {
        const int W = 8, WP = W * K;
        int32_t *start = zeros<int32_t>(WP + 2), *ng = zeros<int32_t>(4), *ddst = zeros<int32_t>(WP), *dtok = zeros<int32_t>(WP);
        unsigned long long* ptr = zeros<unsigned long long>(WP);
        std::vector<unsigned long long> table((size_t) NE);
        for (int e = 0; e < NE; ++e) table[(size_t) e] = (unsigned long long) (blobs + (size_t) e * ex.stride);
        unsigned long long* dtable = dev(table);
        void* dxq = zeros<uint8_t>(bk::native_q8_1_bytes(E, W));
        void* dscr = zeros<uint8_t>(bk::native_expert_scratch_bytes(WP, F));
        float *rows = zeros<float>((size_t) WP * E), *yd = zeros<float>((size_t) R * E);
        for (int r0 = 0; r0 < R; r0 += W) {
            basalt::kernels::moe_plan(dids + (size_t) r0 * K, W, K, NE, dtable, ptr, start, ng, ddst, dtok, S);
            bk::native_quantize_q8_1(dx + (size_t) r0 * E, dxq, E, W, S);
            bk::native_expert_grouped(ex.L, ptr, start, ng, ddst, dtok, std::min(WP, NE), WP, dxq, dscr, rows, S);
            moe_combine(rows, dw + (size_t) r0 * K, W, K, yd + (size_t) r0 * E, S);
        }
        dec = host(yd, (size_t) R * E);
        cudaFree(start);
        cudaFree(ng);
        cudaFree(ddst);
        cudaFree(dtok);
        cudaFree(ptr);
        cudaFree(dtable);
        cudaFree(dxq);
        cudaFree(dscr);
        cudaFree(rows);
        cudaFree(yd);
    }
    // the CPU reference on the first 8 rows (exact weights, fp32 activations)
    std::vector<double> ref((size_t) 8 * E, 0.0);
    for (int r = 0; r < 8; ++r)
        for (int s = 0; s < K; ++s) {
            const int e = ids[(size_t) r * K + s];
            const float* t = &ex.tail[(size_t) e * 4];
            std::vector<double> hh(F);
            for (int f = 0; f < F; ++f) {
                double g = 0, u = 0;
                for (int c = 0; c < E; ++c) {
                    g += (double) ex.wg[e][(size_t) f * E + c] * x[(size_t) r * E + c];
                    u += (double) ex.wu[e][(size_t) f * E + c] * x[(size_t) r * E + c];
                }
                g *= t[0];
                u *= t[1];
                hh[f] = 4.0 * std::tanh(g / 4.0) * sig(g) * 25.0 * std::tanh(u / 25.0);
            }
            for (int c = 0; c < E; ++c) {
                double o = 0;
                for (int f = 0; f < F; ++f) o += (double) ex.wd[e][(size_t) c * F + f] * hh[f];
                ref[(size_t) r * E + c] += (double) w[(size_t) r * K + s] * o * t[2];
            }
        }
    std::printf("  experts output hash %016llx\n", (unsigned long long) fnv(got.data(), got.size() * 4));
    char name[96];
    std::snprintf(name, sizeof name, "experts by MMQ (%s) vs CPU, 8 rows", type == 40 ? "NVFP4" : "Q8_0");
    report(name, std::vector<float>(got.begin(), got.begin() + 8 * E), ref, 2e-2);
    report("  vs the decode path's native_expert_grouped", got, dec, 5e-3);   // two q8_1 roundings of x and H
    std::vector<double> dref(ref);
    report("  (decode path vs CPU, 8 rows)", std::vector<float>(dec.begin(), dec.begin() + 8 * E), dref, 2e-2);
    // the first 100 rows as a chunk of their own
    float* y2 = zeros<float>((size_t) 100 * E);
    prompt(100, dids, dx, dw, y2);
    const std::vector<float> g2 = host(y2, (size_t) 100 * E);
    const bool same = std::memcmp(g2.data(), got.data(), g2.size() * 4) == 0;
    std::printf("%-44s %s\n", "  rows 0..99 as a chunk of their own", same ? "bitwise" : "differ (MMQ's split of K follows the chunk)");
    if (!same) report("    the difference", g2, std::vector<float>(got.begin(), got.begin() + 100 * E), 1e-5);
    // the fp16 tensor-core path (prefill/moe_f16, a card without FP4 MMA): fp16 token rows, gate/up with the SwiGLU into
    // fp16 H, down into the pairs' rows, the weighted sum
    uint16_t* xh16 = zeros<uint16_t>((size_t) 4096 * E);   // the fp16 path: NVFP4 and Q8_0 experts
    uint16_t* h16 = zeros<uint16_t>((size_t) 4096 * K * F);
    int32_t* blk = zeros<int32_t>(NE + 1);
    const auto f16_products = [&](int rows, const int32_t* bnd, const int32_t* tk, const int32_t* ds, f16::Product& g,
                                  f16::Product& d) {
        const int pairs = rows * K;
        g = f16::Product{};
        g.type = type;
        g.base = base;
        g.stride = ex.stride;
        g.table = elsewhere;
        g.w_rows = 2 * F;
        g.w_cols = E;
        g.n = NE;
        g.bounds = bnd;
        g.blk_off = blk;
        g.blocks = f16::max_blocks(pairs, NE);
        g.a = xh16;
        g.ids = tk;
        g.lda = E;
        g.swiglu = true;
        g.tail_off = ex.L.bytes - 16;
        g.gate_softcap = 4.f;
        g.up_softcap = 25.f;
        g.h = h16;
        g.ld_h = F;
        d = g;
        d.swiglu = false;
        d.w_off = ex.L.down_off;
        d.w_rows = E;
        d.w_cols = F;
        d.a = h16;
        d.ids = nullptr;
        d.lda = F;
        d.dst = gu;
        d.dst_ids = ds;
        d.ld_dst = E;
    };
    const auto prompt_f16 = [&](int rows, const int32_t* ids_r, const float* x_r, const float* w_r, float* y_r) {
        bk::moe_sort(ids_r, rows, K, NE, scr, bounds, tok, dst, rexp, S);
        f16::tokens(x_r, rows, E, E, xh16, S);
        f16::plan_blocks(bounds, NE, blk, S);
        f16::Product g, d;
        f16_products(rows, bounds, tok, dst, g, d);
        f16::run(g, S);
        f16::run(d, S);
        moe_combine(gu, w_r, rows, K, y_r, S);
    };
    std::vector<float> g16;
    {
        float* y16 = zeros<float>((size_t) R * E);
        prompt_f16(R, dids, dx, dw, y16);
        g16 = host(y16, (size_t) R * E);
        std::printf("  experts (fp16 tensor cores) output hash %016llx\n", (unsigned long long) fnv(g16.data(), g16.size() * 4));
        std::snprintf(name, sizeof name, "experts by f16 (%s) vs CPU, 8 rows", type == 40 ? "NVFP4" : "Q8_0");
        report(name, std::vector<float>(g16.begin(), g16.begin() + 8 * E), ref, 2e-2);
        report("  f16 vs MMQ's (q8_1 rows of x and H)", g16, got, 2e-2);   // MMQ's own error against the CPU
        float* y2f = zeros<float>((size_t) 100 * E);
        prompt_f16(100, dids, dx, dw, y2f);
        const std::vector<float> g2f = host(y2f, (size_t) 100 * E);
        const bool same = std::memcmp(g2f.data(), g16.data(), g2f.size() * 4) == 0;
        std::printf("%-44s %s\n", "  f16: rows 0..99 as a chunk of their own", same ? "bitwise" : "FAIL");
        failures += !same;
        {   // the down product's rows in fp16 (dst_f16) and their sum by moe_combine_f16
            bk::moe_sort(dids, R, K, NE, scr, bounds, tok, dst, rexp, S);
            f16::tokens(dx, R, E, E, xh16, S);
            f16::plan_blocks(bounds, NE, blk, S);
            f16::Product g, d;
            f16_products(R, bounds, tok, dst, g, d);
            d.dst = nullptr;
            d.dst_f16 = reinterpret_cast<uint16_t*>(gu);
            f16::run(g, S);
            f16::run(d, S);
            float* yh = zeros<float>((size_t) R * E);
            moe_combine_f16(reinterpret_cast<const uint16_t*>(gu), dw, R, K, yh, S);
            const std::vector<float> gh = host(yh, (size_t) R * E);
            report("experts by f16, fp16 down rows, vs CPU, 8 rows", std::vector<float>(gh.begin(), gh.begin() + 8 * E), ref, 2e-2);
            report("  vs fp32 down rows", gh, g16, 2e-3);
            cudaFree(yh);
        }
        if (type == 40) {
            f16::Product g, d;
            f16_products(R, bounds, tok, dst, g, d);
            const int pairs = R * K;
            {   // moe_f16 block_rows = 64 vs block_rows = 128
                int32_t* blk64 = zeros<int32_t>(NE + 1);
                float* ym64 = zeros<float>((size_t) R * E);
                float* g64_buf = zeros<float>((size_t) pairs * E);
                f16::plan_blocks(bounds, NE, blk64, S, 64);
                f16::Product g64 = g, d64 = d;
                g64.block_rows = 64;
                g64.blk_off = blk64;
                g64.blocks = f16::max_blocks(pairs, NE, 64);
                d64.block_rows = 64;
                d64.blk_off = blk64;
                d64.blocks = g64.blocks;
                d64.dst = g64_buf;
                d64.dst_f16 = nullptr;
                f16::run(g64, S);
                f16::run(d64, S);
                moe_combine(g64_buf, dw, R, K, ym64, S);
                const std::vector<float> gm64 = host(ym64, (size_t) R * E);
                report("  f16 (block_rows=64) vs block_rows=128", gm64, g16, 1e-4);
                cudaFree(g64_buf);
                cudaFree(ym64);
                cudaFree(blk64);
            }
            {   // NVFP4 -> INT8 (m16n8k16.s8) parity vs CPU double reference and vs f16
                int8_t* x_i8 = zeros<int8_t>((size_t) R * E);
                float* x_sc = zeros<float>((size_t) R * (E / 16));
                int8_t* h_i8 = zeros<int8_t>((size_t) pairs * F);
                float* h_sc = zeros<float>((size_t) pairs * (F / 16));
                float* gu_i8 = zeros<float>((size_t) pairs * E);
                float* yi8 = zeros<float>((size_t) R * E);
                f16::tokens_int8(dx, R, E, E, x_i8, x_sc, S);
                f16::Product gi8 = g, di8 = d;
                gi8.a_i8 = x_i8;
                gi8.a_scales_i8 = x_sc;
                gi8.h_i8 = h_i8;
                gi8.h_scales_i8 = h_sc;
                di8.a_i8 = h_i8;
                di8.a_scales_i8 = h_sc;
                di8.h_i8 = nullptr;
                di8.h_scales_i8 = nullptr;
                di8.dst = gu_i8;
                di8.dst_f16 = nullptr;
                f16::run_int8(gi8, S);
                f16::run_int8(di8, S);
                moe_combine(gu_i8, dw, R, K, yi8, S);
                const std::vector<float> gi8_h = host(yi8, (size_t) R * E);
                report("experts by int8 (NVFP4) vs CPU, 8 rows", std::vector<float>(gi8_h.begin(), gi8_h.begin() + 8 * E), ref, 4e-2);
                report("  int8 vs f16", gi8_h, g16, 4e-2);
                int32_t* blk64 = zeros<int32_t>(NE + 1);
                f16::plan_blocks(bounds, NE, blk64, S, 64);
                gi8.block_rows = 64;
                gi8.blk_off = blk64;
                gi8.blocks = f16::max_blocks(pairs, NE, 64);
                di8.block_rows = 64;
                di8.blk_off = blk64;
                di8.blocks = gi8.blocks;
                f16::run_int8(gi8, S);
                f16::run_int8(di8, S);
                cudaMemsetAsync(yi8, 0, (size_t) R * E * sizeof(float), S);
                moe_combine(gu_i8, dw, R, K, yi8, S);
                const std::vector<float> gi8_64 = host(yi8, (size_t) R * E);
                report("  int8 (block_rows=64) vs block_rows=128", gi8_64, gi8_h, 1e-4);
                cudaFree(blk64);
                cudaFree(yi8);
                cudaFree(gu_i8);
                cudaFree(h_sc);
                cudaFree(h_i8);
                cudaFree(x_sc);
                cudaFree(x_i8);
            }
            {   // NVFP4 -> FP8 E4M3 (m16n8k32.f32.e4m3.e4m3.f32) parity vs CPU double reference and vs f16
                uint8_t* x_f8 = zeros<uint8_t>((size_t) R * E);
                float* x_sf8 = zeros<float>((size_t) R);
                uint8_t* h_f8 = zeros<uint8_t>((size_t) pairs * F);
                float* h_sf8 = zeros<float>((size_t) pairs);
                float* gu_f8 = zeros<float>((size_t) pairs * E);
                float* yf8 = zeros<float>((size_t) R * E);
                f16::tokens_e4m3(dx, R, E, E, x_f8, x_sf8, S);
                f16::Product gf8 = g, df8 = d;
                gf8.a_e4m3 = x_f8;
                gf8.a_scales_e4m3 = x_sf8;
                gf8.stages = 3;
                df8.a_e4m3 = h_f8;
                df8.a_scales_e4m3 = h_sf8;
                df8.stages = 3;
                df8.dst = gu_f8;
                df8.dst_f16 = nullptr;
                f16::run_e4m3(gf8, S);
                f16::tokens_e4m3_f16(h16, pairs, F, F, h_f8, h_sf8, S);
                f16::run_e4m3(df8, S);
                moe_combine(gu_f8, dw, R, K, yf8, S);
                const std::vector<float> gf8_h = host(yf8, (size_t) R * E);
                report("experts by e4m3 (NVFP4, per-row H) vs CPU, 8 rows",
                       std::vector<float>(gf8_h.begin(), gf8_h.begin() + 8 * E), ref, 8.5e-2);
                report("  e4m3 (per-row H) vs f16", gf8_h, g16, 9e-2);
                // stages=2 must be bitwise identical to stages=3
                gf8.stages = 2;
                df8.stages = 2;
                cudaMemsetAsync(yf8, 0, (size_t) R * E * sizeof(float), S);
                f16::run_e4m3(gf8, S);
                f16::tokens_e4m3_f16(h16, pairs, F, F, h_f8, h_sf8, S);
                f16::run_e4m3(df8, S);
                moe_combine(gu_f8, dw, R, K, yf8, S);
                const std::vector<float> gf8_s2 = host(yf8, (size_t) R * E);
                const bool same_s2 = std::memcmp(gf8_s2.data(), gf8_h.data(), gf8_h.size() * 4) == 0;
                std::printf("%-44s %s\n", "  e4m3: stages=2 vs stages=3", same_s2 ? "bitwise" : "FAIL");
                failures += !same_s2;
                // block_rows=64 vs block_rows=128
                int32_t* blk64 = zeros<int32_t>(NE + 1);
                f16::plan_blocks(bounds, NE, blk64, S, 64);
                gf8.stages = 3;
                df8.stages = 3;
                gf8.block_rows = 64;
                gf8.blk_off = blk64;
                gf8.blocks = f16::max_blocks(pairs, NE, 64);
                df8.block_rows = 64;
                df8.blk_off = blk64;
                df8.blocks = gf8.blocks;
                cudaMemsetAsync(yf8, 0, (size_t) R * E * sizeof(float), S);
                f16::run_e4m3(gf8, S);
                f16::tokens_e4m3_f16(h16, pairs, F, F, h_f8, h_sf8, S);
                f16::run_e4m3(df8, S);
                moe_combine(gu_f8, dw, R, K, yf8, S);
                const std::vector<float> gf8_64 = host(yf8, (size_t) R * E);
                report("  e4m3 (block_rows=64) vs block_rows=128", gf8_64, gf8_h, 1e-4);
                // Fused softcap-bounded H mode (Mode 2)
                gf8.block_rows = 128;
                gf8.blk_off = blk;
                gf8.blocks = f16::max_blocks(pairs, NE, 128);
                df8.block_rows = 128;
                df8.blk_off = blk;
                df8.blocks = gf8.blocks;
                gf8.h = nullptr;
                gf8.h_e4m3 = h_f8;
                gf8.h_scales_e4m3 = h_sf8;
                cudaMemsetAsync(yf8, 0, (size_t) R * E * sizeof(float), S);
                f16::run_e4m3(gf8, S);
                f16::run_e4m3(df8, S);
                moe_combine(gu_f8, dw, R, K, yf8, S);
                const std::vector<float> gf8_fused = host(yf8, (size_t) R * E);
                report("experts by e4m3 (NVFP4, fused H) vs CPU, 8 rows",
                       std::vector<float>(gf8_fused.begin(), gf8_fused.begin() + 8 * E), ref, 1e-1);
                report("  e4m3 (fused H) vs f16", gf8_fused, g16, 1e-1);
                // QMMA.16816.F32 (k=16): exact E2M1 -> E4M3 weights, both per-row A and per-16 A
                gf8.h = h16;
                gf8.h_e4m3 = nullptr;
                gf8.h_scales_e4m3 = nullptr;
                cudaMemsetAsync(yf8, 0, (size_t) R * E * sizeof(float), S);
                f16::tokens_e4m3(dx, R, E, E, x_f8, x_sf8, S);
                f16::run_e4m3_k16(gf8, S, false);
                f16::tokens_e4m3_f16(h16, pairs, F, F, h_f8, h_sf8, S);
                f16::run_e4m3_k16(df8, S, false);
                moe_combine(gu_f8, dw, R, K, yf8, S);
                const std::vector<float> gk16_row = host(yf8, (size_t) R * E);
                report("experts by e4m3-k16 (per-row A) vs CPU, 8 rows",
                       std::vector<float>(gk16_row.begin(), gk16_row.begin() + 8 * E), ref, 8.5e-2);
                report("  e4m3-k16 (per-row A) vs f16", gk16_row, g16, 9e-2);
                float* x_sf16 = zeros<float>((size_t) R * (E / 16));
                float* h_sf16 = zeros<float>((size_t) pairs * (F / 16));
                f16::tokens_e4m3_sub16(dx, R, E, E, x_f8, x_sf16, S);
                gf8.a_scales_e4m3 = x_sf16;
                gf8.h = nullptr;
                gf8.h_e4m3 = h_f8;
                gf8.h_scales_e4m3 = h_sf16;
                df8.a_scales_e4m3 = h_sf16;
                cudaMemsetAsync(yf8, 0, (size_t) R * E * sizeof(float), S);
                f16::run_e4m3_k16(gf8, S, true);
                f16::run_e4m3_k16(df8, S, true);
                moe_combine(gu_f8, dw, R, K, yf8, S);
                const std::vector<float> gk16_p16 = host(yf8, (size_t) R * E);
                report("experts by e4m3-k16 (per-16 A) vs CPU, 8 rows",
                       std::vector<float>(gk16_p16.begin(), gk16_p16.begin() + 8 * E), ref, 6.5e-2);
                report("  e4m3-k16 (per-16 A) vs f16", gk16_p16, g16, 7e-2);
                cudaFree(h_sf16);
                cudaFree(x_sf16);
                cudaFree(blk64);
                cudaFree(yf8);
                cudaFree(gu_f8);
                cudaFree(h_sf8);
                cudaFree(h_f8);
                cudaFree(x_sf8);
                cudaFree(x_f8);
            }
        }
        cudaFree(y2f);
        cudaFree(y16);
    }
    {   // Experts read where they lie (mmq::Product::w_table, SwigluForm::tail_table), as the elastic spill's card copies are:
        // every third expert and the last one as copies in another buffer, in another order, each with zeroed bytes behind
        // it; their own places in the blobs hold 0xFF (NaN scales, were they read) behind a zeroed head. The same bits.
        const size_t room = (ex.stride + past + 255) / 256 * 256;
        std::vector<int> moved;
        for (int e = NE - 1; e >= 0; --e)
            if (e % 3 == 1 || e == NE - 1) moved.push_back(e);
        std::vector<uint8_t> left(ex.blobs), away(moved.size() * room, 0);
        for (size_t i = 0; i < moved.size(); ++i) {
            const size_t at = (size_t) moved[i] * ex.stride;
            std::memcpy(&away[i * room], &ex.blobs[at], ex.stride);
            std::memset(&left[at], 0, past);
            std::memset(&left[at + past], 0xFF, ex.stride - past);
        }
        uint8_t *dleft = dev(left), *daway = dev(away);
        std::vector<unsigned long long> tb((size_t) NE, 0);
        for (size_t i = 0; i < moved.size(); ++i) tb[(size_t) moved[i]] = (unsigned long long) (daway + i * room);
        unsigned long long* dtb = dev(tb);
        float* y3 = zeros<float>((size_t) R * E);
        base = dleft;
        elsewhere = dtb;
        prompt(R, dids, dx, dw, y3);
        base = blobs;
        elsewhere = nullptr;
        const std::vector<float> g3 = host(y3, (size_t) R * E);
        const bool same3 = std::memcmp(g3.data(), got.data(), g3.size() * 4) == 0;
        std::printf("%-44s %s (%zu of %d experts elsewhere)\n", "  experts read where they lie", same3 ? "bitwise" : "FAIL", moved.size(), NE);
        if (!same3) {
            ++failures;
            report("    the difference", g3, got, 0.0);
        }
        {   // the fp16 path reads them in place the same way (its blob pointer from the table)
            float* y3f = zeros<float>((size_t) R * E);
            base = dleft;
            elsewhere = dtb;
            prompt_f16(R, dids, dx, dw, y3f);
            base = blobs;
            elsewhere = nullptr;
            const std::vector<float> g3f = host(y3f, (size_t) R * E);
            const bool same3f = std::memcmp(g3f.data(), g16.data(), g3f.size() * 4) == 0;
            std::printf("%-44s %s\n", "  f16: experts read where they lie", same3f ? "bitwise" : "FAIL");
            failures += !same3f;
            cudaFree(y3f);
        }
        cudaFree(dleft);
        cudaFree(daway);
        cudaFree(dtb);
        cudaFree(y3);
    }
    // timing at the shape of a 2,048- and a 4,096-row chunk (the prompt's): 16,384 and 32,768 pairs over the 128 experts,
    // after a second of load; the products' output hashes (gate/up, then down) for changes meant to keep the bits. The
    // third shape (-4096) routes skewed, as a prompt does: expert e drawn with weight 1 / (e + 4), so some take a thousand
    // rows and many a few dozen.
    for (const int RRs : {2048, 4096, -4096}) {
        const bool skew = RRs < 0;
        const int RR = skew ? -RRs : RRs;
        const int PP = RR * K;
        std::vector<int32_t> big((size_t) PP);
        std::vector<double> cw(NE);
        for (int e = 0; e < NE; ++e) cw[e] = (e ? cw[e - 1] : 0.0) + 1.0 / (e + 4);
        std::uniform_real_distribution<double> ud(0.0, cw[NE - 1]);
        for (int r = 0; r < RR; ++r) {
            if (!skew) {
                std::shuffle(perm.begin(), perm.end(), rng);
                for (int s = 0; s < K; ++s) big[(size_t) r * K + s] = perm[s];
                continue;
            }
            for (int s = 0; s < K;) {
                const int e = (int) (std::lower_bound(cw.begin(), cw.end(), ud(rng)) - cw.begin());
                bool dup = false;
                for (int q = 0; q < s; ++q) dup = dup || big[(size_t) r * K + q] == e;
                if (!dup) big[(size_t) r * K + s++] = std::min(e, NE - 1);
            }
        }
        if (skew) std::printf("  skewed routing (the next two lines):\n");
        int32_t *bids = dev(big), *bb = zeros<int32_t>(NE + 1), *bt = zeros<int32_t>(PP), *bd = zeros<int32_t>(PP), *be = zeros<int32_t>(PP), *bi = zeros<int32_t>(PP);
        void* bscr = zeros<uint8_t>(bk::moe_sort_scratch(PP, NE));
        void* bxq = zeros<uint8_t>(mmq::q8_bytes(PP, E));
        float *bgu = zeros<float>((size_t) PP * 2 * F), *bh = zeros<float>((size_t) PP * F), *bx = dev(randn((size_t) RR * E, 1.f));
        std::vector<float> wv((size_t) PP);   // the pairs' weights, for the sums' timing (not from rng: the shapes after keep their draws)
        for (size_t i = 0; i < wv.size(); ++i) wv[i] = 0.5f + (float) (i % 97) / 97.f;
        float* bw = dev(wv);
        mmq::iota(bi, PP, S);
        bk::moe_sort(bids, RR, K, NE, bscr, bb, bt, bd, be, S);
        mmq::quantize(bx, bt, bxq, type, E, E, PP, S);
        mmq::Product p;
        p.w = blobs;
        p.type = type;
        p.w_rows = 2 * F;
        p.w_cols = E;
        p.expert_bytes = ex.stride;
        p.n = NE;
        p.xq = bxq;
        p.bounds = bb;
        p.ids = bi;
        p.total_rows = PP;
        p.max_rows = RR;
        p.opt_rows = PP / NE;
        p.pack = true;
        p.dst = bgu;
        p.ld_dst = 2 * F;
        {
            const auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1)) {
                ctx.run(p, S);
                cudaDeviceSynchronize();
            }
        }
        if (RR == 4096 && std::getenv("INKLING2_PARITY_PROFILE")) {   // one gate/up product for ncu --profile-from-start off
            cudaDeviceSynchronize();
            cudaProfilerStart();
            ctx.run(p, S);
            cudaDeviceSynchronize();
            cudaProfilerStop();
        }
        const double us_gu = time_us([&] { ctx.run(p, S); }, 10);
        const uint64_t h_gu = fnv(host(bgu, (size_t) PP * 2 * F).data(), (size_t) PP * 2 * F * 4);
        mmq::Product d = p;
        d.w = blobs + ex.L.down_off;
        d.w_rows = E;
        d.w_cols = F;
        d.ids = bd;
        d.dst = bgu;
        d.ld_dst = E;
        mmq::quantize(bgu, nullptr, bxq, type, F, F, PP, S);   // the gate/up rows' first F columns as H
        const double us_d = time_us([&] { ctx.run(d, S); }, 10);
        const uint64_t h_d = fnv(host(bgu, (size_t) PP * E).data(), (size_t) PP * E * 4);
        const double fl = 2.0 * PP * 2 * F * E, fd = 2.0 * PP * F * E;
        std::printf("  MMQ %s experts, %d rows: gate/up %.0f us (%.0f TOP/s), down %.0f us (%.0f TOP/s)  hashes %016llx %016llx\n",
                    type == 40 ? "NVFP4" : "Q8_0", RR, us_gu, fl / us_gu / 1e6, us_d, fd / us_d / 1e6, (unsigned long long) h_gu,
                    (unsigned long long) h_d);
        {   // the same products on the fp16 tensor cores (gate/up with its SwiGLU into H)
            f16::tokens(bx, RR, E, E, xh16, S);
            f16::plan_blocks(bb, NE, blk, S);
            f16::Product g, dd;
            f16_products(RR, bb, bt, bd, g, dd);
            dd.dst = bgu;
            const double us_g16 = time_us([&] { f16::run(g, S); }, 10);
            const uint64_t h_g16 = fnv(host(h16, (size_t) PP * F).data(), (size_t) PP * F * 2);
            const double us_d16 = time_us([&] { f16::run(dd, S); }, 10);
            const uint64_t h_d16 = fnv(host(bgu, (size_t) PP * E).data(), (size_t) PP * E * 4);
            std::printf("  f16 %s experts, %d rows: gate/up + SwiGLU %.0f us (%.0f TFLOP/s), down %.0f us (%.0f TFLOP/s)  hashes "
                        "%016llx %016llx\n", type == 40 ? "NVFP4" : "Q8_0", RR, us_g16, fl / us_g16 / 1e6, us_d16, fd / us_d16 / 1e6,
                        (unsigned long long) h_g16, (unsigned long long) h_d16);
            f16::Product dh = dd;   // the down rows in fp16
            dh.dst = nullptr;
            dh.dst_f16 = reinterpret_cast<uint16_t*>(bgu);
            const double us_dh = time_us([&] { f16::run(dh, S); }, 10);
            float* by = zeros<float>((size_t) RR * E);
            const double us_c32 = time_us([&] { moe_combine(bgu, bw, RR, K, by, S); }, 10);
            const double us_c16 = time_us([&] { moe_combine_f16(reinterpret_cast<const uint16_t*>(bgu), bw, RR, K, by, S); }, 10);
            std::printf("  f16 %s experts, %d rows: down into fp16 rows %.0f us; their sum %.0f us (fp32 rows %.0f us)\n",
                        type == 40 ? "NVFP4" : "Q8_0", RR, us_dh, us_c16, us_c32);
            if (type == 40) {
                int32_t* b64 = zeros<int32_t>(NE + 1);
                f16::plan_blocks(bb, NE, b64, S, 64);
                f16::Product g64 = g, d64 = dd;
                g64.block_rows = 64;
                g64.blk_off = b64;
                g64.blocks = f16::max_blocks(PP, NE, 64);
                d64.block_rows = 64;
                d64.blk_off = b64;
                d64.blocks = g64.blocks;
                const double us_g64 = time_us([&] { f16::run(g64, S); }, 10);
                const double us_d64 = time_us([&] { f16::run(d64, S); }, 10);
                std::printf("  f16-m64 NVFP4 experts, %d rows: gate/up + SwiGLU %.0f us (%.0f TFLOP/s), down %.0f us (%.0f TFLOP/s)\n",
                            RR, us_g64, fl / us_g64 / 1e6, us_d64, fd / us_d64 / 1e6);
                int8_t* xi8 = zeros<int8_t>((size_t) RR * E);
                float* xsc = zeros<float>((size_t) RR * (E / 16));
                int8_t* hi8 = zeros<int8_t>((size_t) PP * F);
                float* hsc = zeros<float>((size_t) PP * (F / 16));
                f16::tokens_int8(bx, RR, E, E, xi8, xsc, S);
                f16::Product gi = g, di = dd;
                gi.a_i8 = xi8;
                gi.a_scales_i8 = xsc;
                gi.h_i8 = hi8;
                gi.h_scales_i8 = hsc;
                di.a_i8 = hi8;
                di.a_scales_i8 = hsc;
                di.h_i8 = nullptr;
                di.h_scales_i8 = nullptr;
                const double us_gi = time_us([&] { f16::run_int8(gi, S); }, 10);
                const double us_di = time_us([&] { f16::run_int8(di, S); }, 10);
                std::printf("  int8-m128 NVFP4 experts, %d rows: gate/up + SwiGLU %.0f us (%.0f TOP/s), down %.0f us (%.0f TOP/s)\n",
                            RR, us_gi, fl / us_gi / 1e6, us_di, fd / us_di / 1e6);
                gi.block_rows = 64;
                gi.blk_off = b64;
                gi.blocks = g64.blocks;
                di.block_rows = 64;
                di.blk_off = b64;
                di.blocks = g64.blocks;
                const double us_gi64 = time_us([&] { f16::run_int8(gi, S); }, 10);
                const double us_di64 = time_us([&] { f16::run_int8(di, S); }, 10);
                std::printf("  int8-m64  NVFP4 experts, %d rows: gate/up + SwiGLU %.0f us (%.0f TOP/s), down %.0f us (%.0f TOP/s)\n",
                            RR, us_gi64, fl / us_gi64 / 1e6, us_di64, fd / us_di64 / 1e6);
                uint8_t* xf8 = zeros<uint8_t>((size_t) RR * E);
                float* xsf8 = zeros<float>((size_t) RR);
                uint8_t* hf8 = zeros<uint8_t>((size_t) PP * F);
                float* hsf8 = zeros<float>((size_t) PP);
                const double us_qx8 = time_us([&] { f16::tokens_e4m3(bx, RR, E, E, xf8, xsf8, S); }, 10);
                f16::Product gf8 = g, df8 = dh;
                gf8.a_e4m3 = xf8;
                gf8.a_scales_e4m3 = xsf8;
                gf8.stages = 3;
                df8.a_e4m3 = hf8;
                df8.a_scales_e4m3 = hsf8;
                df8.stages = 3;
                const double us_gf8_3 = time_us([&] { f16::run_e4m3(gf8, S); }, 10);
                const double us_qh8 = time_us([&] { f16::tokens_e4m3_f16(h16, PP, F, F, hf8, hsf8, S); }, 10);
                const double us_df8_3 = time_us([&] { f16::run_e4m3(df8, S); }, 10);
                std::printf("  e4m3-st3  NVFP4 experts, %d rows: q_x %.0f us, gate/up %.0f us (%.0f TFLOP/s), q_h %.0f us, down16 %.0f us (%.0f TFLOP/s), total %.0f us\n",
                            RR, us_qx8, us_gf8_3, fl / us_gf8_3 / 1e6, us_qh8, us_df8_3, fd / us_df8_3 / 1e6,
                            us_qx8 + us_gf8_3 + us_qh8 + us_df8_3);
                gf8.stages = 2;
                df8.stages = 2;
                const double us_gf8_2 = time_us([&] { f16::run_e4m3(gf8, S); }, 10);
                const double us_df8_2 = time_us([&] { f16::run_e4m3(df8, S); }, 10);
                std::printf("  e4m3-st2  NVFP4 experts, %d rows: gate/up %.0f us (%.0f TFLOP/s), down16 %.0f us (%.0f TFLOP/s), total %.0f us\n",
                            RR, us_gf8_2, fl / us_gf8_2 / 1e6, us_df8_2, fd / us_df8_2 / 1e6,
                            us_qx8 + us_gf8_2 + us_qh8 + us_df8_2);
                gf8.stages = 2;
                df8.stages = 2;
                gf8.h = nullptr;
                gf8.h_e4m3 = hf8;
                gf8.h_scales_e4m3 = hsf8;
                const double us_gf8_fh = time_us([&] { f16::run_e4m3(gf8, S); }, 10);
                const double us_df8_fh = time_us([&] { f16::run_e4m3(df8, S); }, 10);
                std::printf("  e4m3-fsh2 NVFP4 experts, %d rows: gate/up+q_h %.0f us (%.0f TFLOP/s), down16 %.0f us (%.0f TFLOP/s), total %.0f us\n",
                            RR, us_gf8_fh, fl / us_gf8_fh / 1e6, us_df8_fh, fd / us_df8_fh / 1e6,
                            us_qx8 + us_gf8_fh + us_df8_fh);
                gf8.h = h16;
                gf8.h_e4m3 = nullptr;
                gf8.h_scales_e4m3 = nullptr;
                const double us_gk16_r = time_us([&] { f16::run_e4m3_k16(gf8, S, false); }, 10);
                const double us_dk16_r = time_us([&] { f16::run_e4m3_k16(df8, S, false); }, 10);
                std::printf("  k16-row   NVFP4 experts, %d rows: gate/up %.0f us (%.0f TFLOP/s), down16 %.0f us (%.0f TFLOP/s), total %.0f us\n",
                            RR, us_gk16_r, fl / us_gk16_r / 1e6, us_dk16_r, fd / us_dk16_r / 1e6,
                            us_qx8 + us_gk16_r + us_qh8 + us_dk16_r);
                float* xsf16 = zeros<float>((size_t) RR * (E / 16));
                float* hsf16 = zeros<float>((size_t) PP * (F / 16));
                const double us_qx16 = time_us([&] { f16::tokens_e4m3_sub16(bx, RR, E, E, xf8, xsf16, S); }, 10);
                gf8.a_scales_e4m3 = xsf16;
                gf8.h = nullptr;
                gf8.h_e4m3 = hf8;
                gf8.h_scales_e4m3 = hsf16;
                df8.a_scales_e4m3 = hsf16;
                const double us_gk16_16 = time_us([&] { f16::run_e4m3_k16(gf8, S, true); }, 10);
                const double us_dk16_16 = time_us([&] { f16::run_e4m3_k16(df8, S, true); }, 10);
                std::printf("  k16-sub16 NVFP4 experts, %d rows: q_x16 %.0f us, gate/up+q_h %.0f us (%.0f TFLOP/s), down16 %.0f us (%.0f TFLOP/s), total %.0f us\n",
                            RR, us_qx16, us_gk16_16, fl / us_gk16_16 / 1e6, us_dk16_16, fd / us_dk16_16 / 1e6,
                            us_qx16 + us_gk16_16 + us_dk16_16);
                cudaFree(hsf16);
                cudaFree(xsf16);
                cudaFree(hsf8);
                cudaFree(hf8);
                cudaFree(xsf8);
                cudaFree(xf8);
                cudaFree(hsc);
                cudaFree(hi8);
                cudaFree(xsc);
                cudaFree(xi8);
                cudaFree(b64);
            }
            cudaFree(by);
        }
        cudaFree(bids);
        cudaFree(bb);
        cudaFree(bt);
        cudaFree(bd);
        cudaFree(be);
        cudaFree(bi);
        cudaFree(bscr);
        cudaFree(bxq);
        cudaFree(bgu);
        cudaFree(bh);
        cudaFree(bw);
        cudaFree(bx);
    }
    if (xh16) cudaFree(xh16);
    if (h16) cudaFree(h16);
    cudaFree(blk);
    cudaFree(blobs);
    cudaFree(dids);
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(bounds);
    cudaFree(tok);
    cudaFree(dst);
    cudaFree(rexp);
    cudaFree(ident);
    cudaFree(scr);
    cudaFree(xq);
    cudaFree(gu);
    cudaFree(h);
    cudaFree(y);
    cudaFree(y2);
}

// ---- the NVFP4 experts on the FP4 tensor cores (moe_fp4) ------------------------------------------------------------------------------------

float e4m3_round(float v) {
    const __nv_fp8_storage_t b = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
}
// x to the E2M1 grid, nearest, ties to the even code, saturating at 6
float e2m1_round(float x) {
    static const float grid[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float a = std::fabs(x);
    int best = 7;
    for (int i = 0; i < 7; ++i) {
        const float mid = 0.5f * (grid[i] + grid[i + 1]);
        if (a < mid || (a == mid && (i % 2) == 0)) { best = i; break; }
    }
    return std::copysign(grid[best], x);
}
// a row as the FP4 experts round it, dequantized: token scale amax / (6 * 448), per 16 values an E4M3 scale of their
// largest |value| / 6, then the same for what the first term leaves (two terms)
std::vector<float> fp4_two_round(const float* x, int cols) {
    float amax = 0.f;
    for (int i = 0; i < cols; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float g = amax * (1.0f / (6.0f * 448.0f)), inv_g = amax > 0.f ? 1.0f / g : 0.f;
    std::vector<float> out((size_t) cols);
    for (int b = 0; b < cols / 16; ++b) {
        float v[16];
        std::memcpy(v, x + 16 * b, sizeof v);
        for (int term = 0; term < 2; ++term) {
            float bm = 0.f;
            for (int i = 0; i < 16; ++i) bm = std::max(bm, std::fabs(v[i]));
            const float sd = e4m3_round(bm * inv_g * (1.0f / 6.0f));
            const float inv = sd > 0.f ? 1.0f / (sd * g) : 0.f;
            for (int i = 0; i < 16; ++i) {
                const float q = e2m1_round(v[i] * inv) * (sd * g);
                out[(size_t) 16 * b + i] = term == 0 ? q : out[(size_t) 16 * b + i] + q;
                v[i] -= q;
            }
        }
    }
    return out;
}

void test_experts_fp4() {
    const int NE = 128, K = 8, F = 1152, R = 256, P = R * K;
    Experts ex;
    ex.make(40, NE, F);
    std::vector<int32_t> ids((size_t) P);
    std::vector<int> perm(NE);
    std::iota(perm.begin(), perm.end(), 0);
    for (int r = 0; r < R; ++r) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int s = 0; s < K; ++s) ids[(size_t) r * K + s] = perm[s];
    }
    const std::vector<float> w = randn((size_t) P, 0.5f, 1.f), x = randn((size_t) R * E, 1.0f);
    uint8_t* blobs = dev(ex.blobs);
    int32_t* dids = dev(ids);
    float *dw = dev(w), *dx = dev(x);
    const int RMAX = 8192, PMAX = RMAX * K;   // the longest prompt chunk (prompt.hpp kSpillPromptChunk)
    int32_t *bounds = zeros<int32_t>(NE + 1), *tok = zeros<int32_t>(PMAX), *dst = zeros<int32_t>(PMAX), *rexp = zeros<int32_t>(PMAX);
    int32_t *toff = zeros<int32_t>(NE + 1), *boff = zeros<int32_t>(NE + 1);
    void* scr = zeros<uint8_t>(bk::moe_sort_scratch(PMAX, NE));
    void* a4x = zeros<uint8_t>(fp4::token_bytes(RMAX, 2 * E));   // two terms a row
    void* a4h = zeros<uint8_t>(fp4::a4_bytes(PMAX, 2 * F, NE));
    float *gsx = zeros<float>(RMAX), *gsh = zeros<float>(fp4::scale_count(PMAX, NE));
    float *h = zeros<float>((size_t) PMAX * F), *o = zeros<float>((size_t) PMAX * E), *y = zeros<float>((size_t) R * E);
    const auto run = [&](int rows, const int32_t* ids_r, const float* x_r, const float* w_r, float* y_r, bool combine) {
        const int pairs = rows * K;
        bk::moe_sort(ids_r, rows, K, NE, scr, bounds, tok, dst, rexp, S);
        fp4::plan_blocks(bounds, NE, toff, boff, S);
        fp4::quantize_tokens(x_r, rows, E, E, a4x, gsx, S, true);
        fp4::Product gu;
        gu.base = blobs;
        gu.stride = ex.stride;
        gu.blk_off = boff;
        gu.blocks = fp4::max_blocks(pairs, NE);
        gu.n = NE;
        gu.w_rows = 2 * F;
        gu.w_cols = E;
        gu.a4 = a4x;
        gu.gs = gsx;
        gu.bounds = bounds;
        gu.ids = tok;
        gu.tokens = rows;
        gu.swiglu = true;
        gu.tail_off = ex.L.bytes - 16;
        gu.gate_softcap = 4.f;
        gu.up_softcap = 25.f;
        gu.dst = h;
        gu.ld_dst = F;
        gu.two = true;
        fp4::run(gu, S);
        fp4::quantize(h, nullptr, bounds, toff, NE, a4h, gsh, F, F, pairs, S, true);
        fp4::Product d = gu;
        d.swiglu = false;
        d.ids = nullptr;
        d.w_off = ex.L.down_off;
        d.w_rows = E;
        d.w_cols = F;
        d.a4 = a4h;
        d.gs = gsh;
        d.tile_off = toff;
        d.dst = o;
        d.dst_ids = dst;
        d.ld_dst = E;
        fp4::run(d, S);
        if (combine) moe_combine(o, w_r, rows, K, y_r, S);
    };
    run(R, dids, dx, dw, y, true);
    const std::vector<float> got = host(y, (size_t) R * E);
    // the CPU reference on the first 8 rows: exact weights, x and H rounded to two FP4 terms
    std::vector<double> ref((size_t) 8 * E, 0.0);
    for (int r = 0; r < 8; ++r) {
        const std::vector<float> xq = fp4_two_round(&x[(size_t) r * E], E);
        for (int s = 0; s < K; ++s) {
            const int e = ids[(size_t) r * K + s];
            const float* t = &ex.tail[(size_t) e * 4];
            std::vector<float> hh(F);
            for (int f = 0; f < F; ++f) {
                double g = 0, u = 0;
                for (int c = 0; c < E; ++c) {
                    g += (double) ex.wg[e][(size_t) f * E + c] * xq[(size_t) c];
                    u += (double) ex.wu[e][(size_t) f * E + c] * xq[(size_t) c];
                }
                g *= t[0];
                u *= t[1];
                hh[f] = (float) (4.0 * std::tanh(g / 4.0) * sig(g) * 25.0 * std::tanh(u / 25.0) * t[2]);
            }
            const std::vector<float> hq = fp4_two_round(hh.data(), F);
            for (int c = 0; c < E; ++c) {
                double ov = 0;
                for (int f = 0; f < F; ++f) ov += (double) ex.wd[e][(size_t) c * F + f] * hq[(size_t) f];
                ref[(size_t) r * E + c] += (double) w[(size_t) r * K + s] * ov;
            }
        }
    }
    // a value of H on a rounding edge can take the other code, so the tolerance is a few FP4 steps of one value
    report("experts FP4 (NVFP4, two terms) vs CPU, 8 rows", std::vector<float>(got.begin(), got.begin() + 8 * E), ref, 2e-2);
    double se = 0, sr = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        se += (got[i] - ref[i]) * (got[i] - ref[i]);
        sr += ref[i] * ref[i];
    }
    const double rms = std::sqrt(se / std::max(sr, 1e-30));
    std::printf("%-44s %.3e %s\n", "  relative rms vs CPU", rms, rms < 3e-3 ? "ok" : "FAIL");
    failures += rms >= 3e-3;
    // the first 100 rows as a chunk of their own: every row's codes, chain over K and H are its own
    float* y2 = zeros<float>((size_t) 100 * E);
    run(100, dids, dx, dw, y2, true);
    const std::vector<float> g2 = host(y2, (size_t) 100 * E);
    same_bits("  rows 0..99 as a chunk of their own", g2.data(), got.data(), g2.size() * 4);
    {   // the same rows first in a chunk of the longest width
        std::vector<int32_t> ids_w((size_t) RMAX * K);
        std::copy(ids.begin(), ids.end(), ids_w.begin());
        for (int r = R; r < RMAX; ++r) {
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int s = 0; s < K; ++s) ids_w[(size_t) r * K + s] = perm[s];
        }
        std::vector<float> w_w = randn((size_t) RMAX * K, 0.5f, 1.f), x_w = randn((size_t) RMAX * E, 1.0f);
        std::copy(w.begin(), w.end(), w_w.begin());
        std::copy(x.begin(), x.end(), x_w.begin());
        int32_t* dids_w = dev(ids_w);
        float *dw_w = dev(w_w), *dx_w = dev(x_w), *yw = zeros<float>((size_t) RMAX * E);
        run(RMAX, dids_w, dx_w, dw_w, yw, true);
        const std::vector<float> gw = host(yw, (size_t) R * E);
        same_bits("  rows 0..255 first in a 8,192-row chunk", gw.data(), got.data(), gw.size() * 4);
        for (void* q : {(void*) dids_w, (void*) dw_w, (void*) dx_w, (void*) yw}) cudaFree(q);
    }
    // deterministic fp16 intermediate pipeline matches fp32 down + moe_combine and CPU double
    {
        float* yf = zeros<float>((size_t) R * E);
        bk::moe_sort(dids, R, K, NE, scr, bounds, tok, dst, rexp, S);
        fp4::plan_blocks(bounds, NE, toff, boff, S);
        fp4::quantize_tokens(dx, R, E, E, a4x, gsx, S, true);
        fp4::Product gu;
        gu.base = blobs; gu.stride = ex.stride; gu.blk_off = boff; gu.blocks = fp4::max_blocks(R * K, NE); gu.n = NE;
        gu.w_rows = 2 * F; gu.w_cols = E; gu.a4 = a4x; gu.gs = gsx; gu.bounds = bounds; gu.ids = tok; gu.tokens = R;
        auto* h16 = reinterpret_cast<uint16_t*>(h);
        gu.swiglu = true; gu.tail_off = ex.L.bytes - 16; gu.gate_softcap = 4.f; gu.up_softcap = 25.f; gu.dst_f16 = h16; gu.ld_dst = F; gu.two = true;
        fp4::run(gu, S);
        fp4::quantize_f16(h16, bounds, toff, NE, a4h, gsh, F, F, R * K, S);
        fp4::Product d = gu;
        d.swiglu = false; d.ids = nullptr; d.w_off = ex.L.down_off; d.w_rows = E; d.w_cols = F;
        auto* o16 = reinterpret_cast<uint16_t*>(o);
        d.a4 = a4h; d.gs = gsh; d.tile_off = toff; d.dst = nullptr; d.dst_f16 = o16; d.dst_ids = dst; d.ld_dst = E;
        fp4::run(d, S);
        moe_combine_f16(o16, dw, R, K, yf, S);
        const std::vector<float> gf = host(yf, (size_t) R * E);
        report("  fp16 H + fp16 down + combine_f16 vs fp32", gf, std::vector<double>(got.begin(), got.end()), 5e-3);
        report("  fp16 H + fp16 down + combine_f16 vs CPU", std::vector<float>(gf.begin(), gf.begin() + 8 * E), ref, 2e-2);
        // Chunk invariance of the fp16 pipeline: rows 0..99 alone must be bitwise identical
        float* yf2 = zeros<float>((size_t) 100 * E);
        bk::moe_sort(dids, 100, K, NE, scr, bounds, tok, dst, rexp, S);
        fp4::plan_blocks(bounds, NE, toff, boff, S);
        fp4::quantize_tokens(dx, 100, E, E, a4x, gsx, S, true);
        gu.blocks = fp4::max_blocks(100 * K, NE); gu.tokens = 100;
        fp4::run(gu, S);
        fp4::quantize_f16(h16, bounds, toff, NE, a4h, gsh, F, F, 100 * K, S);
        d.blocks = gu.blocks; d.tokens = 100;
        fp4::run(d, S);
        moe_combine_f16(o16, dw, 100, K, yf2, S);
        same_bits("  fp16 pipeline rows 0..99 alone", host(yf2, (size_t) 100 * E).data(), gf.data(), (size_t) 100 * E * 4);
        cudaFree(yf2);
        cudaFree(yf);
    }
    // timing at a 2,048-row chunk's shape: 16,384 pairs over the 128 experts
    {
        const int RT = 2048, PT = RT * K;
        std::vector<int32_t> big((size_t) PT);
        for (int r = 0; r < RT; ++r) {
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int s = 0; s < K; ++s) big[(size_t) r * K + s] = perm[s];
        }
        int32_t* bids = dev(big);
        float *bx = dev(randn((size_t) RT * E, 1.f)), *bw = dev(randn((size_t) PT, 0.5f, 1.f)), *by = zeros<float>((size_t) RT * E);
        const double us = time_us([&] { run(RT, bids, bx, bw, by, true); }, 10);
        const double fl = 2.0 * PT * 3 * F * E;
        std::printf("  FP4 experts, 2,048 rows: sort + quantize + gate/up + H + down + sum %.0f us (%.0f TOP/s)\n", us, fl / us / 1e6);
        cudaFree(bids);
        cudaFree(bx);
        cudaFree(bw);
        cudaFree(by);
    }
    for (void* p : {(void*) blobs, (void*) dids, (void*) dw, (void*) dx, (void*) bounds, (void*) tok, (void*) dst, (void*) rexp,
                    (void*) toff, (void*) boff, scr, a4x, a4h, (void*) gsx, (void*) gsh, (void*) h, (void*) o, (void*) y, (void*) y2})
        cudaFree(p);
}

// ---- the dense products ------------------------------------------------------------------------------------------------------

// Unsliced native_q8_planes_mmvq at R = 1, 17, 321, 1024 and native_q8_planes_mmvq_segments (sg.n = 3) at R = 321, 896
// against R = 1 bitwise invariance and CPU double reference.
void test_native_q8_planes_mmvq() {
    const auto* tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const int cols = E;
    const int rows_out = kProjQ + 2 * kProjKV;
    const int n_max = 1024;
    const size_t row_bytes = (size_t) cols / 32 * 34;
    std::vector<uint8_t> wq((size_t) rows_out * row_bytes);
    std::vector<float> wd((size_t) rows_out * cols);
    {
        const std::vector<float> w = randn((size_t) rows_out * cols, 0.03f);
        for (int r = 0; r < rows_out; ++r) {
            tr->from_float_ref(&w[(size_t) r * cols], wq.data() + (size_t) r * row_bytes, cols);
            tr->to_float(wq.data() + (size_t) r * row_bytes, &wd[(size_t) r * cols], cols);
        }
    }
    const std::vector<float> x = randn((size_t) n_max * cols, 1.0f);
    uint8_t *draw = dev(wq), *dpl = zeros<uint8_t>(wq.size());
    bk::wgemm::q8_planes(draw, rows_out, cols, dpl, S);
    float* dx = dev(x);
    void* dxq = zeros<uint8_t>(bk::native_q8_1_bytes(cols, n_max));
    bk::native_quantize_q8_1(dx, dxq, cols, n_max, S);
    float* dy = zeros<float>((size_t) n_max * rows_out);
    float* dy_ref = zeros<float>((size_t) n_max * rows_out);
    const size_t q8_col_bytes = bk::native_q8_1_bytes(cols, 1);
    for (int c = 0; c < n_max; ++c) {
        bk::native_q8_planes_mmvq(dpl, static_cast<const uint8_t*>(dxq) + (size_t) c * q8_col_bytes,
                                  dy_ref + (size_t) c * rows_out, cols, rows_out, 1, S);
    }
    const std::vector<float> ref_1 = host(dy_ref, (size_t) n_max * rows_out);
    std::vector<double> cpu_ref((size_t) 4 * rows_out);
    for (int r = 0; r < 4; ++r)
        for (int o = 0; o < rows_out; ++o) {
            double a = 0;
            for (int c = 0; c < cols; ++c) a += (double) wd[(size_t) o * cols + c] * x[(size_t) r * cols + c];
            cpu_ref[(size_t) r * rows_out + o] = a;
        }
    for (const int R : {1, 17, 321, 1024}) {
        bk::native_quantize_q8_1(dx, dxq, cols, R, S);
        bk::native_q8_planes_mmvq(dpl, dxq, dy, cols, rows_out, R, S);
        const std::vector<float> got = host(dy, (size_t) R * rows_out);
        char name[96];
        std::snprintf(name, sizeof name, "native_q8_planes_mmvq R=%d vs CPU (4 rows)", R);
        report(name, std::vector<float>(got.begin(), got.begin() + std::min(4, R) * rows_out),
               std::vector<double>(cpu_ref.begin(), cpu_ref.begin() + std::min(4, R) * rows_out), 2e-2);
        const bool same = std::memcmp(got.data(), ref_1.data(), (size_t) R * rows_out * sizeof(float)) == 0;
        std::printf("  native_q8_planes_mmvq R=%-4d vs R=1 invariant: %s\n", R, same ? "bitwise" : "FAIL");
        if (!same) ++failures;
    }
    // 3-segment unsliced dispatch (separate x[0], x[1], x[2] views)
    const int n_seg_max = 896;
    const std::vector<float> x0 = randn((size_t) n_seg_max * cols, 1.0f);
    const std::vector<float> x1 = randn((size_t) n_seg_max * cols, 1.0f);
    const std::vector<float> x2 = randn((size_t) n_seg_max * cols, 1.0f);
    float *dx0 = dev(x0), *dx1 = dev(x1), *dx2 = dev(x2);
    uint8_t* xq0 = zeros<uint8_t>(bk::native_q8_1_bytes(cols, n_seg_max));
    uint8_t* xq1 = zeros<uint8_t>(bk::native_q8_1_bytes(cols, n_seg_max));
    uint8_t* xq2 = zeros<uint8_t>(bk::native_q8_1_bytes(cols, n_seg_max));
    float* yq = zeros<float>((size_t) n_seg_max * kProjQ);
    float* yk = zeros<float>((size_t) n_seg_max * kProjKV);
    float* yv = zeros<float>((size_t) n_seg_max * kProjKV);
    float* yq1 = zeros<float>((size_t) n_seg_max * kProjQ);
    float* yk1 = zeros<float>((size_t) n_seg_max * kProjKV);
    float* yv1 = zeros<float>((size_t) n_seg_max * kProjKV);
    for (const int R : {321, 896}) {
        bk::native_quantize_q8_1(dx0, xq0, cols, R, S);
        bk::native_quantize_q8_1(dx1, xq1, cols, R, S);
        bk::native_quantize_q8_1(dx2, xq2, cols, R, S);
        bk::Q80Segments sg;
        sg.n = 3;
        sg.row0[0] = 0;                  sg.n_out[0] = kProjQ;  sg.x[0] = xq0; sg.y[0] = yq;
        sg.row0[1] = kProjQ;             sg.n_out[1] = kProjKV; sg.x[1] = xq1; sg.y[1] = yk;
        sg.row0[2] = kProjQ + kProjKV;   sg.n_out[2] = kProjKV; sg.x[2] = xq2; sg.y[2] = yv;
        bk::native_q8_planes_mmvq_segments(dpl, rows_out, sg, cols, R, S);
        for (int j = 0; j < 3; ++j) {
            bk::Q80Segments s1;
            s1.n = 1;
            s1.row0[0] = sg.row0[j];
            s1.n_out[0] = sg.n_out[j];
            s1.x[0] = sg.x[j];
            s1.y[0] = j == 0 ? yq1 : (j == 1 ? yk1 : yv1);
            bk::native_q8_planes_mmvq_segments(dpl, rows_out, s1, cols, R, S);
        }
        const bool same_q = host(yq, (size_t) R * kProjQ) == host(yq1, (size_t) R * kProjQ);
        const bool same_k = host(yk, (size_t) R * kProjKV) == host(yk1, (size_t) R * kProjKV);
        const bool same_v = host(yv, (size_t) R * kProjKV) == host(yv1, (size_t) R * kProjKV);
        std::printf("  native_q8_planes_mmvq_segments sg.n=3 R=%d vs 3x sg.n=1: %s\n",
                    R, (same_q && same_k && same_v) ? "bitwise" : "FAIL");
        if (!(same_q && same_k && same_v)) ++failures;
    }
    for (void* v : {(void*) draw, (void*) dpl, (void*) dx, dxq, (void*) dy, (void*) dy_ref,
                    (void*) dx0, (void*) dx1, (void*) dx2, (void*) xq0, (void*) xq1, (void*) xq2,
                    (void*) yq, (void*) yk, (void*) yv, (void*) yq1, (void*) yk1, (void*) yv1}) cudaFree(v);
}

// The Q8_0 projections on the fp16 tensor cores (prefill/moe_f16, type 8, dense_rows): each shape the prompt path has
// against an fp64 CPU reference (4 rows), against MMQ on q8_1 rows (every row), rows 0..99 as a launch of their own
// (bitwise), and both timed at a 32K prompt's chunk (3,950 rows).
void test_dense_f16() {
    test_native_q8_planes_mmvq();
    const int R = 3950;
    std::printf("  moe_f16 blocks an SM: NVFP4 %d/%d, Q8_0 %d/%d, E4M3(st3) %d/%d, E4M3(st2) %d/%d (gate/up / down)\n",
                f16::blocks_per_sm(40, true), f16::blocks_per_sm(40, false), f16::blocks_per_sm(8, true),
                f16::blocks_per_sm(8, false), f16::blocks_per_sm_e4m3(true, 3), f16::blocks_per_sm_e4m3(false, 3),
                f16::blocks_per_sm_e4m3(true, 2), f16::blocks_per_sm_e4m3(false, 2));
    const auto* tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (const int n_out : {kProj, kProjQ, kProjKV, E}) {
        const int cols = n_out == E ? kHeads * kHeadDim : E;
        const size_t row_bytes = (size_t) cols / 32 * 34;
        std::vector<uint8_t> wq((size_t) n_out * row_bytes);
        std::vector<float> wd((size_t) n_out * cols);
        {
            const std::vector<float> w = randn((size_t) n_out * cols, 0.03f);
            for (int r = 0; r < n_out; ++r) {
                tr->from_float_ref(&w[(size_t) r * cols], wq.data() + (size_t) r * row_bytes, cols);
                tr->to_float(wq.data() + (size_t) r * row_bytes, &wd[(size_t) r * cols], cols);
            }
        }
        const std::vector<float> x = randn((size_t) R * cols, 1.0f);
        uint8_t* dw = dev(wq);
        float *dx = dev(x), *y = zeros<float>((size_t) R * n_out), *ym = zeros<float>((size_t) R * n_out);
        float* y2 = zeros<float>((size_t) 100 * n_out);
        uint16_t* xh = zeros<uint16_t>((size_t) R * cols);
        f16::tokens(dx, R, cols, cols, xh, S);
        f16::Product p;
        p.type = 8;
        p.base = dw;
        p.w_rows = n_out;
        p.w_cols = cols;
        p.n = 1;
        p.dense_rows = R;
        p.a = xh;
        p.lda = cols;
        p.dst = y;
        p.ld_dst = n_out;
        f16::run(p, S);
        f16::Product p2 = p;
        p2.dense_rows = 100;
        p2.dst = y2;
        f16::run(p2, S);
        // MMQ on q8_1 rows, as the prompt path ran them
        void* xq = zeros<uint8_t>(mmq::q8_bytes(R, cols));
        int32_t *ident = zeros<int32_t>(R), *bounds = dev(std::vector<int32_t>{0, R});
        mmq::iota(ident, R, S);
        mmq::load(8, n_out);
        mmq::Context ctx;
        mmq::quantize(dx, nullptr, xq, 8, cols, cols, R, S);
        mmq::Product m;
        m.w = dw;
        m.type = 8;
        m.w_rows = n_out;
        m.w_cols = cols;
        m.expert_bytes = mmq::matrix_bytes(8, n_out, cols);
        m.n = 1;
        m.xq = xq;
        m.bounds = bounds;
        m.ids = ident;
        m.total_rows = R;
        m.max_rows = R;
        m.dst = ym;
        m.ld_dst = n_out;
        ctx.run(m, S);
        const std::vector<float> got = host(y, (size_t) R * n_out), gm = host(ym, (size_t) R * n_out), g2 = host(y2, (size_t) 100 * n_out);
        std::vector<double> ref((size_t) 4 * n_out);
        for (int r = 0; r < 4; ++r)
            for (int o = 0; o < n_out; ++o) {
                double a = 0;
                for (int c = 0; c < cols; ++c) a += (double) wd[(size_t) o * cols + c] * x[(size_t) r * cols + c];
                ref[(size_t) r * n_out + o] = a;
            }
        char name[96];
        std::snprintf(name, sizeof name, "Q8_0 product by f16, %d x %d, vs CPU (4 rows)", n_out, cols);
        report(name, std::vector<float>(got.begin(), got.begin() + 4 * n_out), ref, 2e-2);
        report("  MMQ's (q8_1 rows) vs CPU (4 rows)", std::vector<float>(gm.begin(), gm.begin() + 4 * n_out), ref, 2e-2);
        report("  f16 vs MMQ (every row)", got, gm, 3e-2);
        const bool same = std::memcmp(g2.data(), got.data(), g2.size() * 4) == 0;
        std::printf("%-44s %s\n", "  f16: rows 0..99 as a launch of their own", same ? "bitwise" : "FAIL");
        failures += !same;
        const double us_f = time_us([&] { f16::run(p, S); }, 10);
        const double us_m = time_us([&] { ctx.run(m, S); }, 10);
        const double fl = 2.0 * R * n_out * cols;
        std::printf("  %d rows: f16 %.0f us (%.0f TFLOP/s), MMQ %.0f us (%.0f TOP/s)\n", R, us_f, fl / us_f / 1e6, us_m, fl / us_m / 1e6);
        for (void* v : {(void*) dw, (void*) dx, (void*) y, (void*) ym, (void*) y2, (void*) xh, xq, (void*) ident, (void*) bounds}) cudaFree(v);
    }
}

// A Q8_0 matrix [n_out][cols] times a chunk's rows by MMQ (one group, the prompt path's form) against the decode path's
// native_q8_0_mmvq over 8 rows a call, and the controllers' BF16 products by bf16_rows_dot against bf16_gemv_fp32_mmvf_multi.
void test_dense() {
    const int R = 300;
    const auto* tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (const int n_out : {kProjQ, kProjKV, E}) {
        const int cols = n_out == E ? kHeads * kHeadDim : E;
        const size_t row_bytes = (size_t) cols / 32 * 34;
        std::vector<uint8_t> wq((size_t) n_out * row_bytes);
        std::vector<float> wd((size_t) n_out * cols);
        {
            const std::vector<float> w = randn((size_t) n_out * cols, 0.03f);
            for (int r = 0; r < n_out; ++r) {
                tr->from_float_ref(&w[(size_t) r * cols], wq.data() + (size_t) r * row_bytes, cols);
                tr->to_float(wq.data() + (size_t) r * row_bytes, &wd[(size_t) r * cols], cols);
            }
        }
        const std::vector<float> x = randn((size_t) R * cols, 1.0f);
        uint8_t* dw = dev(wq);
        float *dx = dev(x), *y = zeros<float>((size_t) R * n_out), *yd = zeros<float>((size_t) R * n_out);
        void* xq = zeros<uint8_t>(mmq::q8_bytes(R, cols));
        int32_t *ident = zeros<int32_t>(R), *bounds = dev(std::vector<int32_t>{0, R});
        mmq::iota(ident, R, S);
        mmq::load(8, n_out);
        mmq::Context ctx;
        mmq::quantize(dx, nullptr, xq, 8, cols, cols, R, S);
        mmq::Product p;
        p.w = dw;
        p.type = 8;
        p.w_rows = n_out;
        p.w_cols = cols;
        p.expert_bytes = mmq::matrix_bytes(8, n_out, cols);
        p.n = 1;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ident;
        p.total_rows = R;
        p.max_rows = R;
        p.dst = y;
        p.ld_dst = n_out;
        ctx.run(p, S);
        void* xq8 = zeros<uint8_t>(bk::native_q8_1_bytes(cols, 8));
        for (int r0 = 0; r0 < R; r0 += 8) {
            const int n = std::min(8, R - r0);
            bk::native_quantize_q8_1(dx + (size_t) r0 * cols, xq8, cols, n, S);
            bk::native_q8_0_mmvq(dw, xq8, yd + (size_t) r0 * n_out, cols, n_out, n, S);
        }
        const std::vector<float> got = host(y, (size_t) R * n_out), dec = host(yd, (size_t) R * n_out);
        std::vector<double> ref((size_t) 4 * n_out);
        for (int r = 0; r < 4; ++r)
            for (int o = 0; o < n_out; ++o) {
                double a = 0;
                for (int c = 0; c < cols; ++c) a += (double) wd[(size_t) o * cols + c] * x[(size_t) r * cols + c];
                ref[(size_t) r * n_out + o] = a;
            }
        char name[96];
        std::snprintf(name, sizeof name, "Q8_0 product by MMQ, %d x %d, vs CPU (4 rows)", n_out, cols);
        report(name, std::vector<float>(got.begin(), got.begin() + 4 * n_out), ref, 1e-2);
        report("  vs native_q8_0_mmvq (300 rows)", got, dec, 1e-2);
        const double us = time_us([&] { ctx.run(p, S); });
        std::printf("  %.1f us at 300 rows (%.0f TOP/s)\n", us, 2.0 * R * n_out * cols / us / 1e6);
        cudaFree(dw);
        cudaFree(dx);
        cudaFree(y);
        cudaFree(yd);
        cudaFree(xq);
        cudaFree(xq8);
        cudaFree(ident);
        cudaFree(bounds);
    }
    // the controllers: [rank][2E] then [2E][rank], BF16
    {
        const int rank = 64, K2 = 2 * E;
        std::vector<uint16_t> wdn((size_t) rank * K2), wup((size_t) K2 * rank);
        const std::vector<float> a = randn(wdn.size(), 0.02f), b = randn(wup.size(), 0.1f);
        auto bf = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t) ((u + 0x7FFF + ((u >> 16) & 1)) >> 16); };
        for (size_t i = 0; i < wdn.size(); ++i) wdn[i] = bf(a[i]);
        for (size_t i = 0; i < wup.size(); ++i) wup[i] = bf(b[i]);
        const std::vector<float> x = randn((size_t) R * K2, 1.0f);
        uint16_t *ddn = dev(wdn), *dup = dev(wup);
        float *dx = dev(x), *h1 = zeros<float>((size_t) R * rank), *h2 = zeros<float>((size_t) R * rank);
        float *o1 = zeros<float>((size_t) R * K2), *o2 = zeros<float>((size_t) R * K2);
        bk::bf16_rows_dot(dx, ddn, h1, R, rank, K2, S);
        bk::bf16_rows_dot(h1, dup, o1, R, K2, rank, S);
        for (int r0 = 0; r0 < R; r0 += 8) {
            const int n = std::min(8, R - r0);
            bk::bf16_gemv_fp32_mmvf_multi(dx + (size_t) r0 * K2, K2, ddn, h2 + (size_t) r0 * rank, rank, K2, rank, n, S);
        }
        for (int r0 = 0; r0 < R; r0 += 8) {
            const int n = std::min(8, R - r0);
            bk::bf16_gemv_fp32_mmvf_multi(h1 + (size_t) r0 * rank, rank, dup, o2 + (size_t) r0 * K2, K2, rank, K2, n, S);
        }
        report("controller down: bf16_rows_dot vs mmvf_multi", host(h1, (size_t) R * rank), host(h2, (size_t) R * rank), 5e-5);   // x as two tf32 terms
        report("controller up: bf16_rows_dot vs mmvf_multi", host(o1, (size_t) R * K2), host(o2, (size_t) R * K2), 1e-5);
        {   // the 8-output tiles against the one-warp form: the same chain per output
            float* h3 = zeros<float>((size_t) R * rank);
            bk::bf16_rows_dot(dx, ddn, h3, R, rank, K2, S, false);
            const std::vector<float> a = host(h1, (size_t) R * rank), b = host(h3, (size_t) R * rank);
            same_bits("controller down: tiles vs one warp", a.data(), b.data(), a.size() * 4);
            const double t_tiles = time_us([&] { bk::bf16_rows_dot(dx, ddn, h1, R, rank, K2, S); });
            const double t_warp = time_us([&] { bk::bf16_rows_dot(dx, ddn, h3, R, rank, K2, S, false); });
            std::printf("  controller down at %d rows: tiles %.1f us, one warp %.1f us\n", R, t_tiles, t_warp);
            cudaFree(h3);
        }
        {   // fused rms_norm_q8_1_prompt and attn_gate_q8_1_prompt vs unfused (rms_norm/attn_gate + mmq::quantize) through Q8_0 MMQ
            const int Rq = 2048;
            const std::vector<float> hx = randn((size_t) Rq * E, 1.0f), hw = randn(E, 0.2f, 1.0f);
            const std::vector<float> ha = randn((size_t) Rq * kHeads * kHeadDim, 1.0f), hyq = randn((size_t) Rq * kProj, 1.0f);
            float *dx2 = dev(hx), *dw2 = dev(hw), *dn = zeros<float>((size_t) Rq * E);
            float *da2 = dev(ha), *dyq2 = dev(hyq), *dg2 = zeros<float>((size_t) Rq * kHeads * kHeadDim);
            void *xq_ref = zeros<uint8_t>(mmq::q8_bytes(Rq, kHeads * kHeadDim));
            void *xq_new = zeros<uint8_t>(mmq::q8_bytes(Rq, kHeads * kHeadDim));
            const int n_out = 256;
            const auto* tr2 = ggml_get_type_traits(GGML_TYPE_Q8_0);
            const auto make_q8 = [&](int cols, std::vector<float>& w_deq) {
                const size_t rb = (size_t) cols / 32 * 34;
                std::vector<uint8_t> wq((size_t) n_out * rb);
                const std::vector<float> wf = randn((size_t) n_out * cols, 0.03f);
                w_deq.resize((size_t) n_out * cols);
                for (int r = 0; r < n_out; ++r) {
                    tr2->from_float_ref(&wf[(size_t) r * cols], &wq[(size_t) r * rb], cols);
                    tr2->to_float(&wq[(size_t) r * rb], &w_deq[(size_t) r * cols], cols);
                }
                return dev(wq);
            };
            std::vector<float> wE_deq, wO_deq;
            uint8_t *wE = make_q8(E, wE_deq), *wO = make_q8(kHeads * kHeadDim, wO_deq);
            int32_t *bnds = dev(std::vector<int32_t>{0, Rq}), *id = zeros<int32_t>(Rq);
            mmq::iota(id, Rq, S);
            mmq::Context ctx2;
            float *yref = zeros<float>((size_t) Rq * n_out), *ynew = zeros<float>((size_t) Rq * n_out);
            auto run_mmq = [&](const uint8_t* wm, void* xq, int cols, float* dst) {
                mmq::Product p;
                p.w = wm; p.type = 8; p.w_rows = n_out; p.w_cols = cols; p.expert_bytes = mmq::matrix_bytes(8, n_out, cols);
                p.n = 1; p.xq = xq; p.bounds = bnds; p.ids = id; p.total_rows = Rq; p.max_rows = Rq; p.dst = dst; p.ld_dst = n_out;
                ctx2.run(p, S);
            };
            bk::rms_norm_rows(dx2, dw2, dn, Rq, E, 1e-6f, S);
            mmq::quantize(dn, nullptr, xq_ref, 8, E, E, Rq, S);
            run_mmq(wE, xq_ref, E, yref);
            rms_norm_q8_1_prompt(dx2, dw2, Rq, 1e-6f, xq_new, S);
            run_mmq(wE, xq_new, E, ynew);
            const auto yn_host = host(ynew, (size_t) Rq * n_out);
            report("rms_norm_q8_1_prompt vs unfused (via MMQ)", yn_host, host(yref, (size_t) Rq * n_out), 2e-3);
            {   // CPU double reference (8 rows) + position invariance (rows 37..100 alone)
                std::vector<double> ref_n((size_t) 8 * n_out, 0.0);
                for (int r = 0; r < 8; ++r) {
                    double ss = 0.0;
                    for (int c = 0; c < E; ++c) ss += (double) hx[(size_t) r * E + c] * hx[(size_t) r * E + c];
                    const double inv = 1.0 / std::sqrt(ss / E + 1e-6);
                    for (int o = 0; o < n_out; ++o) {
                        double acc = 0.0;
                        for (int c = 0; c < E; ++c) acc += (double) hx[(size_t) r * E + c] * inv * hw[c] * wE_deq[(size_t) o * E + c];
                        ref_n[(size_t) r * n_out + o] = acc;
                    }
                }
                report("rms_norm_q8_1_prompt vs CPU double (8 rows)", std::vector<float>(yn_host.begin(), yn_host.begin() + 8 * n_out), ref_n, 2e-2);
                const int off_r = 37, sub_r = 64, nkb = E / 128;
                void* xq_sub = zeros<uint8_t>(mmq::q8_bytes(sub_r, E));
                rms_norm_q8_1_prompt(dx2 + (size_t) off_r * E, dw2, sub_r, 1e-6f, xq_sub, S);
                const auto full_q = host(static_cast<const uint8_t*>(xq_new), (size_t) nkb * Rq * 144);
                const auto sub_q = host(static_cast<const uint8_t*>(xq_sub), (size_t) nkb * sub_r * 144);
                std::vector<uint8_t> slice_q((size_t) nkb * sub_r * 144);
                for (int kb = 0; kb < nkb; ++kb)
                    std::memcpy(slice_q.data() + (size_t) kb * sub_r * 144,
                                full_q.data() + ((size_t) kb * Rq + off_r) * 144, (size_t) sub_r * 144);
                same_bits("  rms_norm_q8_1 rows 37..100 alone", slice_q.data(), sub_q.data(), sub_q.size());
                cudaFree(xq_sub);
            }
            const double t_n_old = time_us([&] { bk::rms_norm_rows(dx2, dw2, dn, Rq, E, 1e-6f, S); mmq::quantize(dn, nullptr, xq_ref, 8, E, E, Rq, S); });
            const double t_n_new = time_us([&] { rms_norm_q8_1_prompt(dx2, dw2, Rq, 1e-6f, xq_new, S); });
            std::printf("  rms_norm_q8_1_prompt %d rows: %.1f us vs unfused %.1f us (%.2fx)\n", Rq, t_n_new, t_n_old, t_n_old / t_n_new);

            attn_gate(da2, dyq2, Rq, dg2, S, kProj);
            mmq::quantize(dg2, nullptr, xq_ref, 8, kHeads * kHeadDim, kHeads * kHeadDim, Rq, S);
            run_mmq(wO, xq_ref, kHeads * kHeadDim, yref);
            attn_gate_q8_1_prompt(da2, dyq2, kProj, Rq, xq_new, S);
            run_mmq(wO, xq_new, kHeads * kHeadDim, ynew);
            const auto yg_host = host(ynew, (size_t) Rq * n_out);
            report("attn_gate_q8_1_prompt vs unfused (via MMQ)", yg_host, host(yref, (size_t) Rq * n_out), 2e-3);
            {   // CPU double reference (8 rows) + position invariance (rows 37..100 alone)
                constexpr int OCols = kHeads * kHeadDim;
                std::vector<double> ref_g((size_t) 8 * n_out, 0.0);
                for (int r = 0; r < 8; ++r) {
                    for (int o = 0; o < n_out; ++o) {
                        double acc = 0.0;
                        for (int c = 0; c < OCols; ++c) {
                            const double gv = 1.0 / (1.0 + std::exp(-(double) hyq[(size_t) r * kProj + kOffGate + c]));
                            acc += (double) ha[(size_t) r * OCols + c] * gv * wO_deq[(size_t) o * OCols + c];
                        }
                        ref_g[(size_t) r * n_out + o] = acc;
                    }
                }
                report("attn_gate_q8_1_prompt vs CPU double (8 rows)", std::vector<float>(yg_host.begin(), yg_host.begin() + 8 * n_out), ref_g, 2e-2);
                const int off_r = 37, sub_r = 64, nkb = OCols / 128;
                void* xq_sub = zeros<uint8_t>(mmq::q8_bytes(sub_r, OCols));
                attn_gate_q8_1_prompt(da2 + (size_t) off_r * OCols, dyq2 + (size_t) off_r * kProj, kProj, sub_r, xq_sub, S);
                const auto full_q = host(static_cast<const uint8_t*>(xq_new), (size_t) nkb * Rq * 144);
                const auto sub_q = host(static_cast<const uint8_t*>(xq_sub), (size_t) nkb * sub_r * 144);
                std::vector<uint8_t> slice_q((size_t) nkb * sub_r * 144);
                for (int kb = 0; kb < nkb; ++kb)
                    std::memcpy(slice_q.data() + (size_t) kb * sub_r * 144,
                                full_q.data() + ((size_t) kb * Rq + off_r) * 144, (size_t) sub_r * 144);
                same_bits("  attn_gate_q8_1 rows 37..100 alone", slice_q.data(), sub_q.data(), sub_q.size());
                cudaFree(xq_sub);
            }
            const double t_g_old = time_us([&] { attn_gate(da2, dyq2, Rq, dg2, S, kProj); mmq::quantize(dg2, nullptr, xq_ref, 8, kHeads * kHeadDim, kHeads * kHeadDim, Rq, S); });
            const double t_g_new = time_us([&] { attn_gate_q8_1_prompt(da2, dyq2, kProj, Rq, xq_new, S); });
            std::printf("  attn_gate_q8_1_prompt %d rows: %.1f us vs unfused %.1f us (%.2fx)\n", Rq, t_g_new, t_g_old, t_g_old / t_g_new);

            {   // one product over stacked weight rows (a window layer's [Q | K | V]) against a product a range of rows
                const int na = 96, nb = n_out - na;
                const size_t rb = (size_t) E / 32 * 34;
                float *ya = zeros<float>((size_t) Rq * na), *yb = zeros<float>((size_t) Rq * nb);
                const auto run_rows = [&](const uint8_t* wm, int n_rows, float* dst) {
                    mmq::Product p;
                    p.w = wm; p.type = 8; p.w_rows = n_rows; p.w_cols = E; p.expert_bytes = mmq::matrix_bytes(8, n_rows, E);
                    p.n = 1; p.xq = xq_new; p.bounds = bnds; p.ids = id; p.total_rows = Rq; p.max_rows = Rq; p.dst = dst; p.ld_dst = n_rows;
                    ctx2.run(p, S);
                };
                rms_norm_q8_1_prompt(dx2, dw2, Rq, 1e-6f, xq_new, S);   // xq_new held the gate's rows
                run_rows(wE, n_out, ynew);
                run_rows(wE, na, ya);
                run_rows(wE + (size_t) na * rb, nb, yb);
                const std::vector<float> all = host(ynew, (size_t) Rq * n_out), ha2 = host(ya, (size_t) Rq * na),
                                         hb2 = host(yb, (size_t) Rq * nb);
                std::vector<float> cat((size_t) Rq * n_out);
                for (int r = 0; r < Rq; ++r) {
                    std::memcpy(&cat[(size_t) r * n_out], &ha2[(size_t) r * na], (size_t) na * 4);
                    std::memcpy(&cat[(size_t) r * n_out + na], &hb2[(size_t) r * nb], (size_t) nb * 4);
                }
                // not the same bits: MMQ splits a tile's K range by the grid (stream-k), and the grid follows the matrix's rows
                report("one product over stacked rows vs a product a range", all, cat, 1e-4);
                cudaFree(ya);
                cudaFree(yb);
            }

            for (void* q : {(void*) dx2, (void*) dw2, (void*) dn, (void*) da2, (void*) dyq2, (void*) dg2,
                            xq_ref, xq_new, (void*) wE, (void*) wO, (void*) bnds, (void*) id, (void*) yref, (void*) ynew})
                cudaFree(q);
        }
        if (!blackwell()) {
            std::printf("the planes' fused norm and gate (prefill::q8): skipped, the card is not compute capability 12\n");
        } else {   // fused rms_norm_q8_planes_prompt and attn_gate_q8_planes_prompt vs unfused through prefill::q8
            namespace q8 = basalt::prefill::q8;
            const int Rq = 2048;
            constexpr int OCols = kHeads * kHeadDim;
            const std::vector<float> hx = randn((size_t) Rq * E, 1.0f), hw = randn(E, 0.2f, 1.0f);
            const std::vector<float> ha = randn((size_t) Rq * OCols, 1.0f), hyq = randn((size_t) Rq * kProj, 1.0f);
            float *dx2 = dev(hx), *dw2 = dev(hw), *dn = zeros<float>((size_t) Rq * E);
            float *da2 = dev(ha), *dyq2 = dev(hyq), *dg2 = zeros<float>((size_t) Rq * OCols);
            void *act_ref = zeros<uint8_t>(q8::act_bytes(Rq, OCols));
            void *act_new = zeros<uint8_t>(q8::act_bytes(Rq, OCols));
            const int n_out = 256;
            const auto* tr2 = ggml_get_type_traits(GGML_TYPE_Q8_0);
            struct Q8Mat { uint8_t* planes; uint16_t* sc_t; };
            const auto make_q8 = [&](int cols, std::vector<float>& w_deq) -> Q8Mat {
                const size_t rb = (size_t) cols / 32 * 34;
                std::vector<uint8_t> wq((size_t) n_out * rb);
                const std::vector<float> wf = randn((size_t) n_out * cols, 0.03f);
                w_deq.resize((size_t) n_out * cols);
                for (int r = 0; r < n_out; ++r) {
                    tr2->from_float_ref(&wf[(size_t) r * cols], &wq[(size_t) r * rb], cols);
                    tr2->to_float(&wq[(size_t) r * rb], &w_deq[(size_t) r * cols], cols);
                }
                uint8_t* raw = dev(wq);
                uint8_t* pl = zeros<uint8_t>(wq.size());
                uint16_t* sc_t = zeros<uint16_t>(q8::scale_plane_bytes(n_out, cols) / 2);
                bk::wgemm::q8_planes(raw, n_out, cols, pl, S);
                q8::transpose_scales(reinterpret_cast<const uint16_t*>(pl + (size_t) n_out * cols), n_out, cols, sc_t, S);
                cudaStreamSynchronize(S);
                cudaFree(raw);
                return {pl, sc_t};
            };
            std::vector<float> wE_deq, wO_deq;
            Q8Mat wE = make_q8(E, wE_deq), wO = make_q8(OCols, wO_deq);
            float *yref = zeros<float>((size_t) Rq * n_out), *ynew = zeros<float>((size_t) Rq * n_out);

            bk::rms_norm_rows(dx2, dw2, dn, Rq, E, 1e-6f, S);
            q8::quantize(dn, Rq, E, E, act_ref, S);
            q8::gemm(reinterpret_cast<const int8_t*>(wE.planes), wE.sc_t, n_out, E, act_ref, Rq, yref, n_out, q8::Epilogue::Store, S);
            rms_norm_q8_planes_prompt(dx2, dw2, Rq, 1e-6f, act_new, S);
            q8::gemm(reinterpret_cast<const int8_t*>(wE.planes), wE.sc_t, n_out, E, act_new, Rq, ynew, n_out, q8::Epilogue::Store, S);
            const auto yn_host = host(ynew, (size_t) Rq * n_out);
            report("rms_norm_q8_planes_prompt vs unfused (via q8::gemm)", yn_host, host(yref, (size_t) Rq * n_out), 2e-3);
            {   // CPU double reference (8 rows) + position invariance (rows 37..100 alone)
                std::vector<double> ref_n((size_t) 8 * n_out, 0.0);
                for (int r = 0; r < 8; ++r) {
                    double ss = 0.0;
                    for (int c = 0; c < E; ++c) ss += (double) hx[(size_t) r * E + c] * hx[(size_t) r * E + c];
                    const double inv = 1.0 / std::sqrt(ss / E + 1e-6);
                    for (int o = 0; o < n_out; ++o) {
                        double acc = 0.0;
                        for (int c = 0; c < E; ++c) acc += (double) hx[(size_t) r * E + c] * inv * hw[c] * wE_deq[(size_t) o * E + c];
                        ref_n[(size_t) r * n_out + o] = acc;
                    }
                }
                report("rms_norm_q8_planes_prompt vs CPU double (8 rows)", std::vector<float>(yn_host.begin(), yn_host.begin() + 8 * n_out), ref_n, 2e-2);
                const int off_r = 37, sub_r = 64;
                void* act_sub = zeros<uint8_t>(q8::act_bytes(sub_r, E));
                float* ysub = zeros<float>((size_t) sub_r * n_out);
                rms_norm_q8_planes_prompt(dx2 + (size_t) off_r * E, dw2, sub_r, 1e-6f, act_sub, S);
                q8::gemm(reinterpret_cast<const int8_t*>(wE.planes), wE.sc_t, n_out, E, act_sub, sub_r, ysub, n_out, q8::Epilogue::Store, S);
                same_bits("  rms_norm_q8_planes rows 37..100 alone", yn_host.data() + (size_t) off_r * n_out,
                          host(ysub, (size_t) sub_r * n_out).data(), (size_t) sub_r * n_out * 4);
                cudaFree(act_sub);
                cudaFree(ysub);
            }
            const double t_n_old = time_us([&] { bk::rms_norm_rows(dx2, dw2, dn, Rq, E, 1e-6f, S); q8::quantize(dn, Rq, E, E, act_ref, S); });
            const double t_n_new = time_us([&] { rms_norm_q8_planes_prompt(dx2, dw2, Rq, 1e-6f, act_new, S); });
            std::printf("  rms_norm_q8_planes_prompt %d rows: %.1f us vs unfused %.1f us (%.2fx)\n", Rq, t_n_new, t_n_old, t_n_old / t_n_new);

            attn_gate(da2, dyq2, Rq, dg2, S, kProj);
            q8::quantize(dg2, Rq, OCols, OCols, act_ref, S);
            q8::gemm(reinterpret_cast<const int8_t*>(wO.planes), wO.sc_t, n_out, OCols, act_ref, Rq, yref, n_out, q8::Epilogue::Store, S);
            attn_gate_q8_planes_prompt(da2, dyq2, kProj, Rq, act_new, S);
            q8::gemm(reinterpret_cast<const int8_t*>(wO.planes), wO.sc_t, n_out, OCols, act_new, Rq, ynew, n_out, q8::Epilogue::Store, S);
            const auto yg_host = host(ynew, (size_t) Rq * n_out);
            report("attn_gate_q8_planes_prompt vs unfused (via q8::gemm)", yg_host, host(yref, (size_t) Rq * n_out), 2e-3);
            {   // CPU double reference (8 rows) + position invariance (rows 37..100 alone)
                std::vector<double> ref_g((size_t) 8 * n_out, 0.0);
                for (int r = 0; r < 8; ++r) {
                    for (int o = 0; o < n_out; ++o) {
                        double acc = 0.0;
                        for (int c = 0; c < OCols; ++c) {
                            const double gv = 1.0 / (1.0 + std::exp(-(double) hyq[(size_t) r * kProj + kOffGate + c]));
                            acc += (double) ha[(size_t) r * OCols + c] * gv * wO_deq[(size_t) o * OCols + c];
                        }
                        ref_g[(size_t) r * n_out + o] = acc;
                    }
                }
                report("attn_gate_q8_planes_prompt vs CPU double (8 rows)", std::vector<float>(yg_host.begin(), yg_host.begin() + 8 * n_out), ref_g, 2e-2);
                const int off_r = 37, sub_r = 64;
                void* act_sub = zeros<uint8_t>(q8::act_bytes(sub_r, OCols));
                float* ysub = zeros<float>((size_t) sub_r * n_out);
                attn_gate_q8_planes_prompt(da2 + (size_t) off_r * OCols, dyq2 + (size_t) off_r * kProj, kProj, sub_r, act_sub, S);
                q8::gemm(reinterpret_cast<const int8_t*>(wO.planes), wO.sc_t, n_out, OCols, act_sub, sub_r, ysub, n_out, q8::Epilogue::Store, S);
                same_bits("  attn_gate_q8_planes rows 37..100 alone", yg_host.data() + (size_t) off_r * n_out,
                          host(ysub, (size_t) sub_r * n_out).data(), (size_t) sub_r * n_out * 4);
                cudaFree(act_sub);
                cudaFree(ysub);
            }
            const double t_g_old = time_us([&] { attn_gate(da2, dyq2, Rq, dg2, S, kProj); q8::quantize(dg2, Rq, OCols, OCols, act_ref, S); });
            const double t_g_new = time_us([&] { attn_gate_q8_planes_prompt(da2, dyq2, kProj, Rq, act_new, S); });
            std::printf("  attn_gate_q8_planes_prompt %d rows: %.1f us vs unfused %.1f us (%.2fx)\n", Rq, t_g_new, t_g_old, t_g_old / t_g_new);

            for (void* q : {(void*) dx2, (void*) dw2, (void*) dn, (void*) da2, (void*) dyq2, (void*) dg2,
                            act_ref, act_new, (void*) wE.planes, (void*) wE.sc_t, (void*) wO.planes, (void*) wO.sc_t,
                            (void*) yref, (void*) ynew})
                cudaFree(q);
        }
        {   // fused ctrl_down_prompt + ctrl_up_blend_prompt vs unfused (ctrl_pair_norm + bf16_rows_dot + ctrl_blend) and CPU
            const int Rc = 2048;
            const std::vector<float> hd = randn((size_t) Rc * E, 1.0f), hm = randn((size_t) Rc * E, 1.0f);
            float *d_dest = dev(hd), *d_msg = dev(hm), *d_pair = zeros<float>((size_t) Rc * K2);
            float *d_h_ref = zeros<float>((size_t) Rc * rank), *d_h_new = zeros<float>((size_t) Rc * rank);
            float *d_o_ref = zeros<float>((size_t) Rc * E), *d_o_new = zeros<float>((size_t) Rc * E);
            ctrl_pair_norm(d_dest, d_msg, Rc, d_pair, S);
            bk::bf16_rows_dot(d_pair, ddn, d_h_ref, Rc, rank, K2, S);
            bk::bf16_rows_dot(d_h_ref, dup, d_pair, Rc, K2, rank, S);
            ctrl_blend(d_dest, d_msg, d_pair, Rc, d_o_ref, S);
            ctrl_down_prompt(d_dest, d_msg, ddn, Rc, rank, d_h_new, S);
            ctrl_up_blend_prompt(d_dest, d_msg, d_h_new, dup, Rc, rank, d_o_new, S);
            report("ctrl_down_prompt vs unfused", host(d_h_new, (size_t) Rc * rank), host(d_h_ref, (size_t) Rc * rank), 5e-5);
            report("ctrl_up_blend_prompt vs unfused", host(d_o_new, (size_t) Rc * E), host(d_o_ref, (size_t) Rc * E), 5e-5);
            // Position invariance: slice rows [37..100) alone must give identical bits
            const int off_r = 37, sub_r = 64;
            float *d_h_sub = zeros<float>((size_t) sub_r * rank), *d_o_sub = zeros<float>((size_t) sub_r * E);
            ctrl_down_prompt(d_dest + (size_t) off_r * E, d_msg + (size_t) off_r * E, ddn, sub_r, rank, d_h_sub, S);
            ctrl_up_blend_prompt(d_dest + (size_t) off_r * E, d_msg + (size_t) off_r * E, d_h_sub, dup, sub_r, rank, d_o_sub, S);
            const auto full_o = host(d_o_new, (size_t) Rc * E), sub_o = host(d_o_sub, (size_t) sub_r * E);
            same_bits("ctrl_prompt rows 37..100 alone", full_o.data() + (size_t) off_r * E, sub_o.data(), sub_o.size() * 4);
            // CPU double reference on first 8 rows
            std::vector<double> ref_o((size_t) 8 * E);
            for (int r = 0; r < 8; ++r) {
                double sd = 0, sm = 0;
                for (int c = 0; c < E; ++c) { sd += (double) hd[(size_t) r * E + c] * hd[(size_t) r * E + c]; sm += (double) hm[(size_t) r * E + c] * hm[(size_t) r * E + c]; }
                const double id = 1.0 / std::sqrt(sd / E + 1e-6), im = 1.0 / std::sqrt(sm / E + 1e-6);
                std::vector<double> hrow(rank, 0.0);
                auto bf2d = [](uint16_t u) { uint32_t v = (uint32_t) u << 16; float f; std::memcpy(&f, &v, 4); return (double) f; };
                for (int o = 0; o < rank; ++o) {
                    double s = 0;
                    for (int c = 0; c < E; ++c) s += bf2d(wdn[(size_t) o * K2 + c]) * hd[(size_t) r * E + c] * id;
                    for (int c = 0; c < E; ++c) s += bf2d(wdn[(size_t) o * K2 + E + c]) * hm[(size_t) r * E + c] * im;
                    hrow[o] = s;
                }
                for (int c = 0; c < E; ++c) {
                    double sg = 0, sf = 0;
                    for (int o = 0; o < rank; ++o) {
                        sg += bf2d(wup[(size_t) c * rank + o]) * hrow[o];
                        sf += bf2d(wup[(size_t) (E + c) * rank + o]) * hrow[o];
                    }
                    ref_o[(size_t) r * E + c] = (1.0 - std::tanh(sf)) * hd[(size_t) r * E + c] + std::tanh(sg) * hm[(size_t) r * E + c];
                }
            }
            report("ctrl_prompt vs CPU double (8 rows)", host(d_o_new, (size_t) 8 * E), ref_o, 5e-5);
            const double t_old = time_us([&] {
                ctrl_pair_norm(d_dest, d_msg, Rc, d_pair, S);
                bk::bf16_rows_dot(d_pair, ddn, d_h_ref, Rc, rank, K2, S);
                bk::bf16_rows_dot(d_h_ref, dup, d_pair, Rc, K2, rank, S);
                ctrl_blend(d_dest, d_msg, d_pair, Rc, d_o_ref, S);
            });
            const double t_new = time_us([&] {
                ctrl_down_prompt(d_dest, d_msg, ddn, Rc, rank, d_h_new, S);
                ctrl_up_blend_prompt(d_dest, d_msg, d_h_new, dup, Rc, rank, d_o_new, S);
            });
            std::printf("  controller fused at %d rows: %.1f us vs unfused %.1f us (%.2fx)\n", Rc, t_new, t_old, t_old / t_new);
            cudaFree(d_dest); cudaFree(d_msg); cudaFree(d_pair);
            cudaFree(d_h_ref); cudaFree(d_h_new); cudaFree(d_o_ref); cudaFree(d_o_new);
            cudaFree(d_h_sub); cudaFree(d_o_sub);
        }
        cudaFree(ddn);
        cudaFree(dup);
        cudaFree(dx);
        cudaFree(h1);
        cudaFree(h2);
        cudaFree(o1);
        cudaFree(o2);
    }
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool attn_only = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--attention-only") attn_only = true;
        else if (std::string(argv[i]) == "--no-bench") g_no_bench = true;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    cudaStreamCreate(&S);
    if (attn_only) {
        test_attention_prompt();
        std::printf("inkling2_prompt_parity (attention): %d failures\n", failures);
        return failures ? 1 : 0;
    }
    if (const char* only = std::getenv("INKLING2_PARITY_ONLY"); only && std::strcmp(only, "attention") == 0) {
        test_attention_prompt_far();   // the prompt attention alone, for its timing (the hashes of the logs since cee750fc)
        test_attention_prompt_int8();
        test_attention_prompt_i8v4();
        std::printf("inkling2_prompt_parity (attention only): %d failures\n", failures);
        return failures ? 1 : 0;
    } else if (only && std::strcmp(only, "dense") == 0) {
        test_dense_f16();   // the Q8_0 projections on the fp16 tensor cores against MMQ, for their timing
        std::printf("inkling2_prompt_parity (dense only): %d failures\n", failures);
        return failures ? 1 : 0;
    } else if (only && std::strcmp(only, "experts") == 0) {
        test_experts(40);   // the NVFP4 and Q8_0 experts alone, for their timing
        test_experts(8);
        std::printf("inkling2_prompt_parity (experts only): %d failures\n", failures);
        return failures ? 1 : 0;
    }
    try {
        test_dense();
        test_dense_f16();
        test_attention_prompt();
        test_attention_prompt_far();
        test_stage_to_ring();
        test_router();
        test_sort();
        test_swiglu();
        test_experts(40);
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        if (major == 12) test_experts_fp4();   // the FP4 block-scaled tensor cores are sm_120's
        else std::printf("experts FP4: skipped, compute capability %d (the prompt reads NVFP4 experts on the fp16 tensor cores, above)\n", major);
        test_experts(8);
        test_attention_prompt_int8();   // last: its draws leave the cases above theirs
        test_attention_prompt_i8v4();   // (and these the int8 ones theirs)
    } catch (const std::exception& e) {
        std::fprintf(stderr, "inkling2_prompt_parity EXCEPTION: %s\n", e.what());
        return 1;
    }
    std::printf("inkling2_prompt_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
