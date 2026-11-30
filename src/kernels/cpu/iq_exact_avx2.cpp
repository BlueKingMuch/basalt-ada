// src/kernels/cpu/iq_exact_avx2.cpp - the i-quant expert rows of limited-SwiGLU layers in 256-bit lanes, bit for bit
// ggml-cpu's single-token dots.
//
// On CPUs without AVX-512 a layer with a SwiGLU limit (DeepSeek-V4.1) took ggml-cpu's single-token AVX2 dots, which
// decode the weights again for every token of a verify window.  Here a block is decoded once for up to four tokens and
// each token takes ggml's own integer steps on it: the integer sums are exact and land in ggml's eight int32 lanes, and
// each token's float accumulation keeps ggml's order, so every token's result is bit for bit ggml's single-token dot
// (iq_exact_avx2_test checks it).  The decode is leaner than ggml's too: grid rows load straight into vector registers,
// a block's eight scales come from one vector expression, and the IQ1_S shift term sums its eight groups at once.
//
// Formats: IQ1_S (19), IQ1_M (29), IQ2_XXS (16) here; IQ3_XXS (18) and IQ4_XS (23) through iq_avx2's exact passes.
#include "basalt/kernels/cpu/iq_exact_avx2.hpp"
#include "basalt/kernels/cpu/iq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

// ggml's hsum_float_8: the same additions in the same order
inline float hsum8(__m256 x) {
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

// Four 8-byte table rows a, b, c, d in one vector, a in the lowest lane: ggml's _mm256_set_epi64x(d, c, b, a), loaded
// into the vector registers directly instead of through four general registers.
inline __m256i rows4(const uint64_t* tab, unsigned a, unsigned b, unsigned c, unsigned d) {
    const __m128i lo = _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64((const __m128i*) (tab + a))),
                                                     (const double*) (tab + b)));
    const __m128i hi = _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64((const __m128i*) (tab + c))),
                                                     (const double*) (tab + d)));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// keven_signs_q2xs (ggml keeps it static in arch/x86/quants.c) as one u64 per 7-bit sign index: byte k is -1 when bit
// k of ksigns_iq2xs[i] is set, +1 otherwise.  `vpsignb` reads only the sign, so these are ggml's signs.  Compile-time,
// so this AVX2 file runs no static constructor on a CPU without AVX2.
struct EvenSigns {
    uint64_t v[128];
    constexpr EvenSigns() : v{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
            const int s = i | (par << 7);
            uint64_t r = 0;
            for (int k = 0; k < 8; ++k) r |= (uint64_t) (((s >> k) & 1) ? 0xFF : 0x01) << (8 * k);
            v[i] = r;
        }
    }
};
constexpr EvenSigns even_signs{};

// the rows stream from DRAM: ask for the bytes about two gate/up rows before the decode needs them
constexpr int kAhead = 2048;

// ---- IQ1_S (19): ggml_vec_dot_iq1_s_q8_K for NT tokens.  The grid indices keep ggml's scalar arithmetic: on the
// 5800X3D it beat computing all 32 in vector lanes and reading them back (3.25 against 3.05 GB/s a thread).
template <int NT, bool PreBsum = false>
inline void iq1s_dot(const uint8_t* row, int nb, const block_q8_K* const* y, const __m256i* bp, float* res) {
    __m256 accum[NT];
    float accum1[NT];
    for (int t = 0; t < NT; ++t) {
        accum[t] = _mm256_setzero_ps();
        accum1[t] = 0.f;
    }
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = row + (size_t) i * sizeof(block_iq1_s);
        _mm_prefetch((const char*) blk + kAhead, _MM_HINT_T0);
        const uint8_t* qs = blk + 2;
        const __m128i qhv = _mm_loadu_si128((const __m128i*) (blk + 34));
        // each group's scale 2 * ((qh >> 12) & 7) + 1, and the same with the sign of the group's shift term
        const __m128i ls = _mm_add_epi16(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 12), _mm_set1_epi16(7)), 1),
                                         _mm_set1_epi16(1));
        const __m128i neg = _mm_srai_epi16(qhv, 15);
        const __m256i lss = _mm256_cvtepi16_epi32(_mm_sub_epi16(_mm_xor_si128(ls, neg), neg));
        alignas(16) int16_t lsa[8];
        _mm_store_si128((__m128i*) lsa, ls);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        for (int ib = 0; ib < QK_K / 32; ib += 2) {
            const unsigned h0 = u16(blk + 34 + 2 * ib), h1 = u16(blk + 36 + 2 * ib);
            const uint8_t* q = qs + 4 * ib;
            const __m256i g1 = rows4(iq1s_grid, q[0] | ((h0 << 8) & 0x700), q[1] | ((h0 << 5) & 0x700),
                                     q[2] | ((h0 << 2) & 0x700), q[3] | ((h0 >> 1) & 0x700));
            const __m256i g2 = rows4(iq1s_grid, q[4] | ((h1 << 8) & 0x700), q[5] | ((h1 << 5) & 0x700),
                                     q[6] | ((h1 << 2) & 0x700), q[7] | ((h1 >> 1) & 0x700));
            const __m256i a1 = _mm256_sign_epi8(g1, g1), a2 = _mm256_sign_epi8(g2, g2);
            const __m256i s1 = _mm256_set1_epi16(lsa[ib]), s2 = _mm256_set1_epi16(lsa[ib + 1]);
            for (int t = 0; t < NT; ++t) {
                const int8_t* q8 = y[t][i].qs + 32 * ib;
                const __m256i y1 = _mm256_loadu_si256((const __m256i*) q8);
                const __m256i y2 = _mm256_loadu_si256((const __m256i*) (q8 + 32));
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(y1, g1)), s1);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(a2, _mm256_sign_epi8(y2, g2)), s2);
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p1, p2));
            }
        }
        const float dx = h2f(u16(blk));
        for (int t = 0; t < NT; ++t) {
            // the shift term: each group's pair of bsums times its signed scale, all eight at once (exact integers)
            const __m256i pairs =
                PreBsum ? bp[t * 32 + i] : _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*) y[t][i].bsums), ones16);
            const __m256i s8 = _mm256_mullo_epi32(pairs, lss);
            __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
            s4 = _mm_add_epi32(s4, _mm_unpackhi_epi64(s4, s4));
            const int sumi1 = _mm_cvtsi128_si32(_mm_add_epi32(s4, _mm_shuffle_epi32(s4, 1)));
            const float d = y[t][i].d * dx;
            accum[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), accum[t]);
            accum1[t] += d * sumi1;
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accum[t]) + IQ1S_DELTA * accum1[t];
}

// ---- IQ1_M (29): ggml_vec_dot_iq1_m_q8_K for NT tokens
template <int NT>
inline void iq1m_dot(const uint8_t* row, int nb, const block_q8_K* const* y, float* res) {
    const __m256i mask = _mm256_set1_epi16(0x7);
    const __m256i mone = _mm256_set1_epi16(1);
    const __m256i mone8 = _mm256_set1_epi8(1);
    const __m256i mtwo8 = _mm256_set1_epi8(2);
    // VPSHUFB cannot cross 128-bit lanes so odd shifts go to upper half
    const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);
    const __m256i dsel1 = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL, 0x0101010101010101LL, 0);
    const __m256i dsel2 = _mm256_set_epi64x(0x0707070707070707LL, 0x0606060606060606LL, 0x0505050505050505LL,
                                            0x0404040404040404LL);
    __m256 accum1[NT], accum2[NT];
    for (int t = 0; t < NT; ++t) accum1[t] = accum2[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const block_iq1_m* x = (const block_iq1_m*) (row + (size_t) i * sizeof(block_iq1_m));
        _mm_prefetch((const char*) x + kAhead, _MM_HINT_T0);
        const uint8_t* qs = x->qs;
        const uint8_t* qh = x->qh;
        uint16_t sc[4];
        std::memcpy(sc, x->scales, 8);
        iq1m_scale_t scale;
        scale.u16 = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        long long sc64;
        std::memcpy(&sc64, x->scales, 8);
        __m256i scales = _mm256_srlv_epi64(_mm256_set1_epi64x(sc64), scales_shift);
        scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);
        __m256i scales_idx1 = _mm256_set1_epi16(0x0100);
        __m256i scales_idx2 = _mm256_add_epi8(scales_idx1, _mm256_set1_epi8(8));
        __m256i sumi1[NT], sumi2[NT];
        for (int t = 0; t < NT; ++t) sumi1[t] = sumi2[t] = _mm256_setzero_si256();
        for (int ib = 0; ib < QK_K / 32; ib += 2) {
            const __m256i q1b_1 = rows4(iq1s_grid, qs[0] | (((unsigned) qh[0] << 8) & 0x700), qs[1] | (((unsigned) qh[0] << 4) & 0x700),
                                        qs[2] | (((unsigned) qh[1] << 8) & 0x700), qs[3] | (((unsigned) qh[1] << 4) & 0x700));
            const __m256i q1b_2 = rows4(iq1s_grid, qs[4] | (((unsigned) qh[2] << 8) & 0x700), qs[5] | (((unsigned) qh[2] << 4) & 0x700),
                                        qs[6] | (((unsigned) qh[3] << 8) & 0x700), qs[7] | (((unsigned) qh[3] << 4) & 0x700));
            // the shift term's signs: a nonzero byte with the group's sign bit, eight weights each
            uint32_t high_bits;
            std::memcpy(&high_bits, qh, sizeof(high_bits));
            const __m128i high = _mm_cvtsi32_si128((int) high_bits);
            const __m128i pairs = _mm_unpacklo_epi8(_mm_slli_epi16(high, 4), high);
            const __m256i signs = _mm256_or_si256(_mm256_broadcastq_epi64(pairs), mone8);
            const __m256i delta1 = _mm256_shuffle_epi8(signs, dsel1);
            const __m256i delta2 = _mm256_shuffle_epi8(signs, dsel2);
            const __m256i a1 = _mm256_sign_epi8(q1b_1, q1b_1), a2 = _mm256_sign_epi8(q1b_2, q1b_2);
            const __m256i scale1 = _mm256_shuffle_epi8(scales, scales_idx1);
            const __m256i scale2 = _mm256_shuffle_epi8(scales, scales_idx2);
            scales_idx1 = _mm256_add_epi8(scales_idx1, mtwo8);
            scales_idx2 = _mm256_add_epi8(scales_idx2, mtwo8);
            for (int t = 0; t < NT; ++t) {
                const int8_t* q8 = y[t][i].qs + 32 * ib;
                const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*) q8);
                const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*) (q8 + 32));
                const __m256i dot1 = _mm256_maddubs_epi16(a1, _mm256_sign_epi8(q8b_1, q1b_1));
                const __m256i dot2 = _mm256_maddubs_epi16(a2, _mm256_sign_epi8(q8b_2, q1b_2));
                const __m256i dot3 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_1, delta1));
                const __m256i dot4 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_2, delta2));
                const __m256i p1 = _mm256_madd_epi16(dot1, scale1);
                const __m256i p2 = _mm256_madd_epi16(dot2, scale2);
                const __m256i p3 = _mm256_madd_epi16(dot3, scale1);
                const __m256i p4 = _mm256_madd_epi16(dot4, scale2);
                sumi1[t] = _mm256_add_epi32(sumi1[t], _mm256_add_epi32(p1, p2));
                sumi2[t] = _mm256_add_epi32(sumi2[t], _mm256_add_epi32(p3, p4));
            }
            qs += 8;
            qh += 4;
        }
        const float dx = h2f(scale.u16);
        for (int t = 0; t < NT; ++t) {
            const __m256 d = _mm256_set1_ps(y[t][i].d * dx);
            accum1[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi1[t]), accum1[t]);
            accum2[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi2[t]), accum2[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accum1[t]) + IQ1M_DELTA * hsum8(accum2[t]);
}

// ---- IQ2_XXS (16): ggml_vec_dot_iq2_xxs_q8_K for NT tokens
template <int NT>
inline void iq2xxs_dot(const uint8_t* row, int nb, const block_q8_K* const* y, float* res) {
    __m256 accumf[NT];
    for (int t = 0; t < NT; ++t) accumf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = row + (size_t) i * sizeof(block_iq2_xxs);
        _mm_prefetch((const char*) blk + kAhead, _MM_HINT_T0);
        const float dx = h2f(u16(blk));
        const uint8_t* q2 = blk + 2;
        __m256i sumi1[NT], sumi2[NT];
        for (int t = 0; t < NT; ++t) sumi1[t] = sumi2[t] = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            uint32_t aux32[4];
            std::memcpy(aux32, q2, 4 * sizeof(uint32_t));
            q2 += 16;
            const uint8_t* aux8 = (const uint8_t*) aux32;
            const __m256i q2_1 = rows4(iq2xxs_grid, aux8[0], aux8[1], aux8[2], aux8[3]);
            const __m256i q2_2 = rows4(iq2xxs_grid, aux8[8], aux8[9], aux8[10], aux8[11]);
            const __m256i s2_1 = rows4(even_signs.v, (aux32[1] >> 0) & 127, (aux32[1] >> 7) & 127, (aux32[1] >> 14) & 127,
                                       (aux32[1] >> 21) & 127);
            const __m256i s2_2 = rows4(even_signs.v, (aux32[3] >> 0) & 127, (aux32[3] >> 7) & 127, (aux32[3] >> 14) & 127,
                                       (aux32[3] >> 21) & 127);
            const __m256i sc1 = _mm256_set1_epi16((short) (2 * (aux32[1] >> 28) + 1));
            const __m256i sc2 = _mm256_set1_epi16((short) (2 * (aux32[3] >> 28) + 1));
            for (int t = 0; t < NT; ++t) {
                const int8_t* q8 = y[t][i].qs + 32 * ib32;
                const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) q8);
                const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) (q8 + 32));
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(q8_1, s2_1)), sc1);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2_2, _mm256_sign_epi8(q8_2, s2_2)), sc2);
                sumi1[t] = _mm256_add_epi32(sumi1[t], p1);
                sumi2[t] = _mm256_add_epi32(sumi2[t], p2);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float d = dx * y[t][i].d;
            accumf[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1[t], sumi2[t])), accumf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = 0.125f * hsum8(accumf[t]);
}

template <int TY, int NT, bool PreBsum = false>
inline void exact_dot(const uint8_t* row, int nb, const block_q8_K* const* y, const __m256i* bp, float* res) {
    if constexpr (TY == 19) iq1s_dot<NT, PreBsum>(row, nb, y, bp, res);
    else if constexpr (TY == 29) iq1m_dot<NT>(row, nb, y, res);
    else iq2xxs_dot<NT>(row, nb, y, res);
}

template <int NT>
inline void init_bsum_pairs(int nb, const block_q8_K* const* y, __m256i bp[][32]) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int t = 0; t < NT; ++t) {
        for (int i = 0; i < nb; ++i) {
            bp[t][i] = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*) y[t][i].bsums), ones16);
        }
    }
}

template <int NT>
inline void apply_swiglu(int r, float sg, float su, bool scaled, float limit, const float* g, const float* u,
                         float* const* ff) {
    for (int t = 0; t < NT; ++t) {
        float gt = g[t], ut = u[t];
        if (scaled) {
            gt *= sg;
            ut *= su;
        }
        if (limit > 0.f) {
            gt = std::fmin(gt, limit);
            ut = std::fmax(std::fmin(ut, limit), -limit);
        }
        ff[t][r] = (gt / (1.f + std::exp(-gt))) * ut;
    }
}

// gate/up rows r0..r1 of NT tokens at once, then each token's scale, limit and SwiGLU as native_gu_rows' ggml path
// takes them
template <int TY, int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int nb, float sg, float su, bool scaled, float limit,
             const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float g[NT], u[NT];
    if constexpr (TY == 19) {
        if (nb <= 32) {
            __m256i bp[NT][32];
            init_bsum_pairs<NT>(nb, y, bp);
            for (int r = r0; r < r1; ++r) {
                exact_dot<TY, NT, true>(blob + (size_t) r * gu_row, nb, y, &bp[0][0], g);
                exact_dot<TY, NT, true>(blob + up_off + (size_t) r * gu_row, nb, y, &bp[0][0], u);
                apply_swiglu<NT>(r, sg, su, scaled, limit, g, u, ff);
            }
            return;
        }
    }
    for (int r = r0; r < r1; ++r) {
        exact_dot<TY, NT>(blob + (size_t) r * gu_row, nb, y, nullptr, g);
        exact_dot<TY, NT>(blob + up_off + (size_t) r * gu_row, nb, y, nullptr, u);
        apply_swiglu<NT>(r, sg, su, scaled, limit, g, u, ff);
    }
}

template <int TY, int NT>
void dot_rows(const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float res[NT];
    if constexpr (TY == 19) {
        if (nb <= 32) {
            __m256i bp[NT][32];
            init_bsum_pairs<NT>(nb, y, bp);
            for (int r = r0; r < r1; ++r) {
                exact_dot<TY, NT, true>(w + (size_t) r * row_bytes, nb, y, &bp[0][0], res);
                for (int t = 0; t < NT; ++t) out[t][r] = res[t];
            }
            return;
        }
    }
    for (int r = r0; r < r1; ++r) {
        exact_dot<TY, NT>(w + (size_t) r * row_bytes, nb, y, nullptr, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

// k = 1..4 tokens (four tokens' accumulators stay in registers)
template <int TY>
void gu_rows_k(int k, const uint8_t* blob, size_t gu_row, size_t up_off, int nb, float sg, float su, bool scaled,
               float limit, const void* const* act, float* const* ff, int r0, int r1) {
    switch (k) {
        case 1: gu_rows<TY, 1>(blob, gu_row, up_off, nb, sg, su, scaled, limit, act, ff, r0, r1); break;
        case 2: gu_rows<TY, 2>(blob, gu_row, up_off, nb, sg, su, scaled, limit, act, ff, r0, r1); break;
        case 3: gu_rows<TY, 3>(blob, gu_row, up_off, nb, sg, su, scaled, limit, act, ff, r0, r1); break;
        default: gu_rows<TY, 4>(blob, gu_row, up_off, nb, sg, su, scaled, limit, act, ff, r0, r1); break;
    }
}

template <int TY>
void dot_rows_k(int k, const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1) {
    switch (k) {
        case 1: dot_rows<TY, 1>(w, row_bytes, nb, act, out, r0, r1); break;
        case 2: dot_rows<TY, 2>(w, row_bytes, nb, act, out, r0, r1); break;
        case 3: dot_rows<TY, 3>(w, row_bytes, nb, act, out, r0, r1); break;
        default: dot_rows<TY, 4>(w, row_bytes, nb, act, out, r0, r1); break;
    }
}

}  // namespace

// IQ3_XXS (18) and IQ4_XS (23) take iq_avx2's exact multi-row passes.
static constexpr bool takes_row_passes(int type) noexcept { return type == 18 || type == 23; }

bool iq_exact_256_supported(int type) noexcept { return type == 19 || type == 29 || type == 16 || takes_row_passes(type); }

void iq_exact_256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                          bool scaled, float limit, const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (takes_row_passes(type)) {
        iq_exact_256_limit_gu_rows(type, blob, gu_row, up_off, n, sg, su, scaled, limit, act, nt, ff, r0, r1);
        return;
    }
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int k = nt - t0 < 4 ? nt - t0 : 4;
        switch (type) {
            case 19: gu_rows_k<19>(k, blob, gu_row, up_off, nb, sg, su, scaled, limit, act + t0, ff + t0, r0, r1); break;
            case 29: gu_rows_k<29>(k, blob, gu_row, up_off, nb, sg, su, scaled, limit, act + t0, ff + t0, r0, r1); break;
            case 16: gu_rows_k<16>(k, blob, gu_row, up_off, nb, sg, su, scaled, limit, act + t0, ff + t0, r0, r1); break;
            default: break;
        }
    }
}

void iq_exact_256_down_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                            float* const* out, int r0, int r1) {
    if (takes_row_passes(type)) {
        iq_exact_256_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
        return;
    }
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int k = nt - t0 < 4 ? nt - t0 : 4;
        switch (type) {
            case 19: dot_rows_k<19>(k, w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 29: dot_rows_k<29>(k, w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 16: dot_rows_k<16>(k, w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            default: break;
        }
    }
}

}  // namespace basalt::kernels::cpu
