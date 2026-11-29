// tests/kernels/cpu/sk_format_test.cpp - Strata's S_K formats (basalt/ggml/ggml_common.h) in the format table:
// block and type sizes, dequantize_row value for value against a literal reading of the layout, and the CPU row dot
// (each instruction set's table this CPU has) against a double reference over the dequantized row and the dequantized
// Q8_K activation. Random blocks: any byte is a valid code, the S8_K codes stay in -127 .. 127 as Strata writes them.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct Fmt {
    ggml_type t;
    const char* name;
    int bits;      // 8: signed int8 codes
    size_t block;  // bytes
};
const Fmt kFmts[] = {{GGML_TYPE_S2_K, "s2_k", 2, 70},  {GGML_TYPE_S3_K, "s3_k", 3, 102}, {GGML_TYPE_S4_K, "s4_k", 4, 134},
                     {GGML_TYPE_S5_K, "s5_k", 5, 166}, {GGML_TYPE_S6_K, "s6_k", 6, 198}, {GGML_TYPE_S8_K, "s8_k", 8, 262}};

// value j of one block, read literally from the layout comment in ggml_common.h
float literal(const Fmt& f, const uint8_t* b, int j) {
    const float D = ggml_fp16_to_fp32((ggml_fp16_t) (b[0] | b[1] << 8));
    const float step = D * ((float) b[2 + j / 64] / 255.0f);
    const uint8_t* p = b + 6;
    if (f.bits == 8) return (float) (int8_t) p[j] * step;
    int q = 0;
    const int lo2 = (p[j / 4] >> (2 * (j % 4))) & 3, lo4 = (p[j / 2] >> (4 * (j % 2))) & 15;
    switch (f.bits) {
        case 2: q = lo2; break;
        case 3: q = lo2 | ((p[64 + j / 8] >> (j % 8)) & 1) << 2; break;
        case 4: q = lo4; break;
        case 5: q = lo4 | ((p[128 + j / 8] >> (j % 8)) & 1) << 4; break;
        case 6: q = lo4 | ((p[128 + j / 4] >> (2 * (j % 4))) & 3) << 4; break;
    }
    return ((float) q - (float) ((1 << f.bits) - 1) * 0.5f) * step;
}

int check(const Fmt& f, int n, std::mt19937& rng) {
    int bad = 0;
    if (ggml_blck_size(f.t) != 256 || ggml_type_size(f.t) != f.block) {
        std::printf("FAIL %s: block %lld values, %zu bytes\n", f.name, (long long) ggml_blck_size(f.t), ggml_type_size(f.t));
        return 1;
    }
    const int nb = n / 256;
    std::vector<uint8_t> w(f.block * nb);
    std::uniform_int_distribution<int> byte(0, 255), s8(-127, 127);
    std::uniform_real_distribution<float> dist(0.0005f, 0.05f);
    for (int i = 0; i < nb; ++i) {
        uint8_t* b = w.data() + f.block * i;
        const ggml_fp16_t d = ggml_fp32_to_fp16(dist(rng));
        b[0] = (uint8_t) d;
        b[1] = (uint8_t) (d >> 8);
        for (int g = 0; g < 4; ++g) b[2 + g] = (uint8_t) (i == 0 && g == 1 ? 0 : byte(rng));   // a zero group step too
        for (size_t k = 6; k < f.block; ++k) b[k] = (uint8_t) (f.bits == 8 ? (int8_t) s8(rng) : byte(rng));
    }
    // dequantize_row, value for value
    std::vector<float> y(n);
    ggml_get_type_traits(f.t)->to_float(w.data(), y.data(), n);
    int mism = 0;
    for (int j = 0; j < n; ++j) {
        const float r = literal(f, w.data() + f.block * (j / 256), j % 256);
        if (std::memcmp(&r, &y[j], 4) != 0 && mism++ < 3) std::printf("  %s value %d: %.9g, literal %.9g\n", f.name, j, y[j], r);
    }
    if (mism) {
        std::printf("FAIL %s dequantize_row: %d of %d values differ\n", f.name, mism, n);
        ++bad;
    }
    // the row dot against a double reference
    std::normal_distribution<float> act(0.0f, 1.0f);
    std::vector<float> x(n);
    for (float& v : x) v = act(rng);
    x[7] = 9.0f;   // an outlier, so the activation's largest value quantizes to -128 or 127
    const struct ggml_type_traits_cpu* tables[2] = {ggml_get_type_traits_cpu_avx2(f.t), ggml_get_type_traits_cpu_avx512(f.t)};
    const bool has[2] = {basalt::kernels::cpu::cpu_avx2_ok(), basalt::kernels::cpu::cpu_avx512_ok()};
    const char* isa[2] = {"avx2", "avx512"};
    for (int k = 0; k < 2; ++k) {
        const struct ggml_type_traits_cpu* tc = tables[k];
        if (!has[k] || !tc || !tc->vec_dot) continue;   // the tables exist whatever the CPU; run only what it has
        const struct ggml_type_traits_cpu* tq = k == 0 ? ggml_get_type_traits_cpu_avx2(GGML_TYPE_Q8_K)
                                                       : ggml_get_type_traits_cpu_avx512(GGML_TYPE_Q8_K);
        std::vector<uint8_t> xq(ggml_row_size(GGML_TYPE_Q8_K, n));
        tq->from_float(x.data(), xq.data(), n);
        // the dequantized activation: Q8_K is {float d; int8 qs[256]; int16 bsums[16]}
        const size_t qb = ggml_type_size(GGML_TYPE_Q8_K);
        double ref = 0.0, mag = 0.0;
        for (int j = 0; j < n; ++j) {
            const uint8_t* blk = xq.data() + qb * (j / 256);
            float dq;
            std::memcpy(&dq, blk, 4);
            const double a = (double) dq * (double) (int8_t) blk[4 + j % 256];
            ref += (double) y[j] * a;
            mag += std::fabs((double) y[j] * a);
        }
        float got = 0.0f;
        tc->vec_dot(n, &got, 0, w.data(), 0, xq.data(), 0, 1);
        const double err = std::fabs((double) got - ref) / (mag > 0 ? mag : 1.0);
        if (!(err < 2e-6)) {
            std::printf("FAIL %s %s vec_dot: %.9g, reference %.9g (error %.3g of the magnitude)\n", f.name, isa[k], got, ref, err);
            ++bad;
        } else {
            std::printf("  %s %s: dot %.6g, reference %.6g, error %.2g of the magnitude\n", f.name, isa[k], got, ref, err);
        }
    }
    return bad;
}

}  // namespace

int main() {
    std::mt19937 rng(20261122);
    int bad = 0;
    for (const Fmt& f : kFmts) bad += check(f, 1536, rng) + check(f, 3072, rng);
    std::printf(bad ? "sk_format_test: %d failures\n" : "sk_format_test: all passed\n", bad);
    return bad ? 1 : 0;
}
