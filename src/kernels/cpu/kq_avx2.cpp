// src/kernels/cpu/kq_avx2.cpp - Unsloth UD-Q4_K_XL's expert rows (Q4_K gate/up, Q5_1 and Q8_0 down) for several
// tokens at once, BIT-EXACT against ggml-cpu's own dot products.
//
// ggml-cpu is built for AVX2 here (PORTABLE: GGML_AVX2=ON, GGML_AVX512=OFF), so its vec_dot for these formats
// is the __AVX2__ branch of ggml-cpu/arch/x86/quants.c: ggml_vec_dot_q4_K_q8_K, ggml_vec_dot_q5_1_q8_1,
// ggml_vec_dot_q8_0_q8_0.  The functions below are those branches with the loop over tokens moved inside the loop
// over blocks: everything that depends only on the weights (the 4-bit unpacking, the 6-bit scales and mins, the
// fifth bits, the absolute values of the Q8_0 weights, the fp16 scales) is done once per block, and every token then
// runs exactly ggml's integer chain and ggml's float operations in ggml's order - so each token's result is ggml's
// to the bit (native_expert_parity checks it), whatever the number of tokens.  Unlike the i-quant kernels
// the group size therefore never changes an answer.
//
// The gain is the weight-side work and the weight bytes, read once per verify window instead of once per token.
#include "basalt/kernels/cpu/kq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

constexpr int MAXT = 12;  // the verify window's tokens per group (kVerifyMaxT)

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}
// the fp16 pair {d, dmin} / {d, m} / {d, s} a block starts with (a union in ggml_common.h's C++ declarations)
inline float half_at(const void* block, int i) {
    ggml_half h;
    std::memcpy(&h, (const uint8_t*) block + 2 * i, 2);
    return h2f(h);
}

// ---- ggml's helpers (ggml-cpu/arch/x86/quants.c, the AVX2 / non-VNNI forms), verbatim
inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
inline __m256i bytes_from_bits_32(const uint8_t* x) {
    uint32_t x32;
    std::memcpy(&x32, x, sizeof(uint32_t));
    const __m256i shuf_mask = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101,
                                                0x0000000000000000);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int) x32), shuf_mask);
    const __m256i bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
    bytes = _mm256_or_si256(bytes, bit_mask);
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}
inline __m256i bytes_from_nibbles_32(const uint8_t* rsi) {
    const __m128i tmp = _mm_loadu_si128((const __m128i*) rsi);
    const __m256i bytes = _mm256_insertf128_si256(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4), 1);
    const __m256i lowMask = _mm256_set1_epi8(0xF);
    return _mm256_and_si256(lowMask, bytes);
}
inline __m256 sum_i16_pairs_float(const __m256i x) {
    const __m256i ones = _mm256_set1_epi16(1);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, x));
}
inline __m256 mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy) {
    return sum_i16_pairs_float(_mm256_maddubs_epi16(ax, sy));
}
alignas(32) const uint8_t k_shuffle[256] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};
inline __m256i get_scale_shuffle_k4(int i) { return _mm256_loadu_si256((const __m256i*) k_shuffle + i); }

// ---- Q4_K x Q8_K (ggml_vec_dot_q4_K_q8_K, __AVX2__)
void q4k_dot(const block_q4_K* x, int nb, const void* const* act, int nt, float* res) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc[MAXT];
    __m128 acc_m[MAXT];
    for (int t = 0; t < nt; ++t) { acc[t] = _mm256_setzero_ps(); acc_m[t] = _mm_setzero_ps(); }
    for (int i = 0; i < nb; ++i) {
        const float xd = half_at(&x[i], 0), xdmin = half_at(&x[i], 1);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                           (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        __m256i scale_l[4], scale_h[4], q4l[4], q4h[4];
        const uint8_t* q4 = x[i].qs;
        for (int j = 0; j < QK_K / 64; ++j) {
            scale_l[j] = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            scale_h[j] = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));
            const __m256i q4bits = _mm256_loadu_si256((const __m256i*) q4);
            q4 += 32;
            q4l[j] = _mm256_and_si256(q4bits, m4);
            q4h[j] = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
        }
        for (int t = 0; t < nt; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d * xd;
            const float dmin = -y->d * xdmin;
            const int8_t* q8 = y->qs;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[t]);
            __m256i sumi = _mm256_setzero_si256();
            for (int j = 0; j < QK_K / 64; ++j) {
                const __m256i q8l = _mm256_loadu_si256((const __m256i*) q8);
                q8 += 32;
                __m256i p16l = _mm256_maddubs_epi16(q4l[j], q8l);
                p16l = _mm256_madd_epi16(scale_l[j], p16l);
                const __m256i q8h = _mm256_loadu_si256((const __m256i*) q8);
                q8 += 32;
                __m256i p16h = _mm256_maddubs_epi16(q4h[j], q8h);
                p16h = _mm256_madd_epi16(scale_h[j], p16h);
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) {
        __m128 m = acc_m[t];
        m = _mm_add_ps(m, _mm_movehl_ps(m, m));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum_float_8(acc[t]) + _mm_cvtss_f32(m);
    }
}

// ---- Q5_0 x Q8_0 (ggml_vec_dot_q5_0_q8_0, __AVX2__)
constexpr int kQ50MaxBlocks = 128;
constexpr size_t kQ50PrefetchAhead = 512;

void q5_0_dot(const block_q5_0* x, int nb, const void* const* act, int nt, float* res) {
    const __m256i m_f0 = _mm256_set1_epi8((char) 0xF0);
    __m256 acc[MAXT];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const float xd = h2f(x[ib].d);
        __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        __m256i bxhi = bytes_from_bits_32(x[ib].qh);
        bxhi = _mm256_andnot_si256(bxhi, m_f0);
        qx = _mm256_or_si256(qx, bxhi);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        for (int t = 0; t < nt; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const __m256 d = _mm256_set1_ps(xd * h2f(y->d));
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256 q = mul_sum_us8_pairs_float(ax, sy);
            acc[t] = _mm256_fmadd_ps(d, q, acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = hsum_float_8(acc[t]);
}

template <int R, int NT>
inline void q5_0_pass(const uint8_t* row0, size_t row_bytes, int nb, const block_q8_0* const* y,
                      const float (*dy)[kQ50MaxBlocks], float* const* out, int r, const uint8_t*& pf) {
    const __m256i m_f0 = _mm256_set1_epi8((char) 0xF0);
    __m256 acc[R][NT];
    for (int i = 0; i < R; ++i)
        for (int t = 0; t < NT; ++t) acc[i][t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        for (const uint8_t* lim = row0 + (size_t) (ib + 1) * R * sizeof(block_q5_0) + kQ50PrefetchAhead; pf < lim; pf += 64)
            _mm_prefetch((const char*) pf, _MM_HINT_T0);
        __m256i qy[NT];
        for (int t = 0; t < NT; ++t) qy[t] = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
        for (int i = 0; i < R; ++i) {
            const block_q5_0* x = (const block_q5_0*) (row0 + (size_t) i * row_bytes) + ib;
            const float xd = h2f(x->d);
            __m256i qx = bytes_from_nibbles_32(x->qs);
            __m256i bxhi = bytes_from_bits_32(x->qh);
            bxhi = _mm256_andnot_si256(bxhi, m_f0);
            qx = _mm256_or_si256(qx, bxhi);
            const __m256i ax = _mm256_sign_epi8(qx, qx);
            for (int t = 0; t < NT; ++t) {
                const __m256 d = _mm256_set1_ps(xd * dy[t][ib]);
                const __m256 q = mul_sum_us8_pairs_float(ax, _mm256_sign_epi8(qy[t], qx));
                acc[i][t] = _mm256_fmadd_ps(d, q, acc[i][t]);
            }
        }
    }
    for (int i = 0; i < R; ++i)
        for (int t = 0; t < NT; ++t) out[t][r + i] = hsum_float_8(acc[i][t]);
}

template <int R, int NT>
void q5_0_rows(const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_0* y[NT];
    alignas(32) float dy[NT][kQ50MaxBlocks];
    for (int t = 0; t < NT; ++t) {
        y[t] = (const block_q8_0*) act[t];
        for (int ib = 0; ib < nb; ++ib) dy[t][ib] = h2f(y[t][ib].d);
    }
    const uint8_t* pf = (const uint8_t*) ((uintptr_t) (w + (size_t) r0 * row_bytes + kQ50PrefetchAhead) & ~(uintptr_t) 63);
    int r = r0;
    for (; r + R <= r1; r += R) q5_0_pass<R, NT>(w + (size_t) r * row_bytes, row_bytes, nb, y, dy, out, r, pf);
    for (; r < r1; ++r) q5_0_pass<1, NT>(w + (size_t) r * row_bytes, row_bytes, nb, y, dy, out, r, pf);
}

// ---- Q5_1 x Q8_1 (ggml_vec_dot_q5_1_q8_1, __AVX2__)
void q5_1_dot(const block_q5_1* x, int nb, const void* const* act, int nt, float* res) {
    __m256 acc[MAXT];
    float summs[MAXT];
    for (int t = 0; t < nt; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.0f; }
    for (int ib = 0; ib < nb; ++ib) {
        const __m256 dx = _mm256_set1_ps(half_at(&x[ib], 0));
        const float xm = half_at(&x[ib], 1);
        __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        __m256i bxhi = bytes_from_bits_32(x[ib].qh);
        bxhi = _mm256_and_si256(bxhi, _mm256_set1_epi8(0x10));
        qx = _mm256_or_si256(qx, bxhi);
        for (int t = 0; t < nt; ++t) {
            const block_q8_1* y = (const block_q8_1*) act[t] + ib;
            summs[t] += xm * half_at(y, 1);
            const __m256 dy = _mm256_set1_ps(half_at(y, 0));
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256 q = mul_sum_us8_pairs_float(qx, qy);
            acc[t] = _mm256_fmadd_ps(q, _mm256_mul_ps(dx, dy), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

// ---- Q8_0 x Q8_0 (ggml_vec_dot_q8_0_q8_0, __AVX2__; mul_sum_i8_pairs_float without AVX-VNNI-INT8)
void q8_0_dot(const block_q8_0* x, int nb, const void* const* act, int nt, float* res) {
    __m256 acc[MAXT];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const float xd = h2f(x[ib].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        for (int t = 0; t < nt; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const __m256 d = _mm256_set1_ps(xd * h2f(y->d));
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256 q = mul_sum_us8_pairs_float(ax, sy);
            acc[t] = _mm256_fmadd_ps(d, q, acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = hsum_float_8(acc[t]);
}

void dot_rows(int type, const uint8_t* row, int n, const void* const* act, int nt, float* res) {
    switch (type) {
        case 12: q4k_dot((const block_q4_K*) row, n / QK_K, act, nt, res); break;
        case 6: q5_0_dot((const block_q5_0*) row, n / QK5_0, act, nt, res); break;
        case 7: q5_1_dot((const block_q5_1*) row, n / QK5_1, act, nt, res); break;
        case 8: q8_0_dot((const block_q8_0*) row, n / QK8_0, act, nt, res); break;
        default: break;
    }
}

// ---- Q2_0 x Q8_0 (ggml_vec_dot_q2_0_q8_0, exact per-block int32 and float order)
inline int hsum_epi32_8(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

inline __m256i q2_0_unpack_32(const uint8_t* qs) {
    const __m256i w = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) qs));
    const __m256i lo = _mm256_or_si256(w, _mm256_slli_epi32(w, 6));
    return _mm256_and_si256(_mm256_or_si256(lo, _mm256_slli_epi32(lo, 12)),
                            _mm256_set1_epi32(0x03030303));
}

template <int NT>
void q2_0_rows(const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_0* y[NT];
    alignas(32) float dy[NT][kQ50MaxBlocks];
    for (int t = 0; t < NT; ++t) {
        y[t] = (const block_q8_0*) act[t];
        for (int ib = 0; ib < 2 * nb; ++ib) dy[t][ib] = h2f(y[t][ib].d);
    }
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_16 = _mm256_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const block_q2_0* x = (const block_q2_0*) (w + (size_t) r * row_bytes);
        float sumf[NT] = {};
        for (int i = 0; i < nb; ++i) {
            const float d0 = h2f(x[i].d);
            const __m256i u0 = q2_0_unpack_32(&x[i].qs[0]);
            const __m256i u1 = q2_0_unpack_32(&x[i].qs[8]);
            for (int t = 0; t < NT; ++t) {
                const __m256i qy0 = _mm256_loadu_si256((const __m256i*) y[t][2 * i + 0].qs);
                const __m256i qy1 = _mm256_loadu_si256((const __m256i*) y[t][2 * i + 1].qs);
                const __m256i d16_0 = _mm256_sub_epi16(_mm256_maddubs_epi16(u0, qy0), _mm256_maddubs_epi16(ones_u8, qy0));
                const __m256i d16_1 = _mm256_sub_epi16(_mm256_maddubs_epi16(u1, qy1), _mm256_maddubs_epi16(ones_u8, qy1));
                const int s0 = hsum_epi32_8(_mm256_madd_epi16(d16_0, ones_16));
                const int s1 = hsum_epi32_8(_mm256_madd_epi16(d16_1, ones_16));
                float sumi = 0.0f;
                sumi += dy[t][2 * i + 0] * s0;
                sumi += dy[t][2 * i + 1] * s1;
                sumf[t] += d0 * sumi;
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = sumf[t];
    }
}

}  // namespace

bool kq256_supported(int type) noexcept { return type == 12 || type == 6 || type == 7 || type == 8 || type == 42; }

void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    if (rows <= 0 || nt <= 0) return;
    // each row is read once per chunk of up to MAXT tokens: the router streams once per prediction
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        for (int r = 0; r < rows; ++r) {
            const uint16_t* wr = w + (size_t) r * (size_t) cols;
            __m256 acc[MAXT];
            for (int t = 0; t < m; ++t) acc[t] = _mm256_setzero_ps();
            int c = 0;
            for (; c + 8 <= cols; c += 8) {
                const __m256 wf = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (wr + c))), 16));
                for (int t = 0; t < m; ++t)
                    acc[t] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + (size_t) (t0 + t) * (size_t) cols + c), acc[t]);
            }
            for (int t = 0; t < m; ++t) {
                float s = hsum_float_8(acc[t]);
                for (int cc = c; cc < cols; ++cc) {
                    const uint32_t bits = (uint32_t) wr[cc] << 16;
                    float wf; std::memcpy(&wf, &bits, sizeof wf);
                    s = std::fma(wf, x[(size_t) (t0 + t) * (size_t) cols + cc], s);
                }
                out[(size_t) (t0 + t) * (size_t) rows + r] = s;
            }
        }
    }
}

void kq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        float g[MAXT], u[MAXT];
        for (int r = r0; r < r1; ++r) {
            dot_rows(type, blob + (size_t) r * gu_row, n, act + t0, m, g);
            dot_rows(type, blob + up_off + (size_t) r * gu_row, n, act + t0, m, u);
            // native_gu_rows' own SwiGLU expression: the same bits as the per-token ggml path
            for (int t = 0; t < m; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

void kq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    if (type == 6 && n > 0 && n % QK5_0 == 0 && n / QK5_0 <= kQ50MaxBlocks) {
        const int nb = n / QK5_0;
        for (int t0 = 0; t0 < nt; t0 += 4) {
            const int k = nt - t0 < 4 ? nt - t0 : 4;
            switch (k) {
                case 1: q5_0_rows<4, 1>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                case 2: q5_0_rows<2, 2>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                case 3: q5_0_rows<2, 3>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                default: q5_0_rows<1, 4>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            }
        }
        return;
    }
    if (type == 42 && n > 0 && n % QK2_0 == 0 && 2 * (n / QK2_0) <= kQ50MaxBlocks) {
        const int nb = n / QK2_0;
        for (int t0 = 0; t0 < nt; t0 += 4) {
            const int k = nt - t0 < 4 ? nt - t0 : 4;
            switch (k) {
                case 1: q2_0_rows<1>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                case 2: q2_0_rows<2>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                case 3: q2_0_rows<3>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                default: q2_0_rows<4>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            }
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        float s[MAXT];
        for (int r = r0; r < r1; ++r) {
            dot_rows(type, w + (size_t) r * row_bytes, n, act + t0, m, s);
            for (int t = 0; t < m; ++t) out[t0 + t][r] = s[t];
        }
    }
}

}  // namespace basalt::kernels::cpu
