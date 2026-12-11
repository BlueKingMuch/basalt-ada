// src/kernels/cpu/nvfp4_avx2_rows.inc - NVFP4 expert rows against Q8_0 activations, several tokens at once, in 256-bit
// lanes.
//
// Included by nvfp4_avx2.cpp (BASALT_NVFP4_VNNI_INT8 0, BASALT_NVFP4_VNNI 0: `vpsignb` + `vpmaddubsw` + `vpmaddwd`),
// nvfp4_avx2_dpbusd.cpp (BASALT_NVFP4_VNNI 1: the same products and four-wise sums by AVX-VNNI `vpdpbusd`) and
// nvfp4_avx2_vnni.cpp (BASALT_NVFP4_VNNI_INT8 1: AVX-VNNI-INT8 `vpdpbssd` directly on the signed bytes), which name
// the exported functions through BASALT_NVFP4_EXPORT.
//
// A weight block is decoded once for all tokens. The two FP32 FMA chains reproduce the ggml AVX2 dot:
// the same four-byte integer sums, sub-block scales and final horizontal reduction.

#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <vector>

namespace basalt::kernels::cpu {
namespace {

constexpr int kMaxN = 16384;

// Low and high halves of each 16-weight sub-block follow the two weight nibbles. Both vectors
// therefore use the same sub-block scale on corresponding four-product lanes.
struct alignas(32) TokBlk {
    __m256i ya, yb;
    __m256 d;
};

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

// the same reduction order as ggml's hsum_float_8
inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

inline float finish(__m256 lo, __m256 hi) {
    // Put both halves of each sub-block back together before ggml's even + odd reduction.
    const __m256d a = _mm256_castps_pd(lo), b = _mm256_castps_pd(hi);
    const __m256 even = _mm256_castpd_ps(_mm256_unpacklo_pd(a, b));
    const __m256 odd = _mm256_castpd_ps(_mm256_unpackhi_pd(a, b));
    return hsum8(_mm256_add_ps(even, odd));
}

// A weight half holds one four-byte dot from each of the eight independent integer lanes.
struct WeightHalf {
    __m256i w;
#if !BASALT_NVFP4_VNNI_INT8
    __m256i magnitude;
#endif
};

struct Blk {
    WeightHalf lo, hi;
    __m256 scale;
};

inline WeightHalf weights(__m256i q, __m256i mask) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_fp4));
    WeightHalf half;
    half.w = _mm256_shuffle_epi8(values, _mm256_and_si256(q, mask));
#if !BASALT_NVFP4_VNNI_INT8
    half.magnitude = _mm256_abs_epi8(half.w);
#endif
    return half;
}

inline __m256 scale_of(const block_nvfp4* x) {
    uint32_t codes;
    std::memcpy(&codes, x->d, sizeof codes);
    const __m128i mag = _mm_and_si128(_mm_cvtsi32_si128(codes), _mm_set1_epi8(127));
    const __m128i valid = _mm_andnot_si128(_mm_cmpeq_epi8(mag, _mm_set1_epi8(127)), mag);
    const __m128i repeat = _mm_setr_epi8(0, -1, 0, -1, 1, -1, 1, -1, 2, -1, 2, -1, 3, -1, 3, -1);
    const __m128i pairs = _mm_shuffle_epi8(valid, repeat);
    // Moving the exponent to the binary16 position gives the ggml scale / 128, including subnormals.
    // The corresponding factor in the activation scale is an exact power of two.
    return _mm256_cvtph_ps(_mm_slli_epi16(pairs, 7));
}

inline __m256i memory_nibbles() {
    // With eight live sums an L1 operand leaves one more YMM register available for the dots.
    constexpr uint64_t nibbles = 0x0f0f0f0f0f0f0f0fULL;
    alignas(32) static constexpr uint64_t mask[4] = {nibbles, nibbles, nibbles, nibbles};
    const uint64_t* volatile memory = mask;
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(memory));
}

inline Blk decode(const block_nvfp4* x) {
    const __m256i q = _mm256_loadu_si256((const __m256i*) x->qs);
    const __m256i mask = _mm256_set1_epi8(15);
    return {weights(q, mask), weights(_mm256_srli_epi16(q, 4), mask), scale_of(x)};
}

inline void prep_tokens(const void* const* act, int nt, int nb, TokBlk* tb) {
    for (int ib = 0; ib < nb; ++ib) {
        for (int t = 0; t < nt; ++t) {
            const auto* y = static_cast<const block_q8_0*>(act[t]);
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) y[2 * ib].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i*) y[2 * ib + 1].qs);
            TokBlk& dst = tb[(size_t) ib * nt + t];
            const __m256i even = _mm256_permute2x128_si256(y0, y1, 0x20);
            const __m256i odd = _mm256_permute2x128_si256(y0, y1, 0x31);
            dst.ya = _mm256_unpacklo_epi64(even, odd);
            dst.yb = _mm256_unpackhi_epi64(even, odd);

            dst.d = _mm256_setr_m128(_mm_set1_ps(128.f * h2f(y[2 * ib].d)),
                                     _mm_set1_ps(128.f * h2f(y[2 * ib + 1].d)));
        }
    }
}

struct DotAcc {
    __m256 a, b;
};

inline __m256 update_half(__m256 acc, __m256 scale, __m256i y, WeightHalf w) {
#if BASALT_NVFP4_VNNI_INT8
    const __m256i p = _mm256_dpbssd_epi32(_mm256_setzero_si256(), w.w, y);
#elif BASALT_NVFP4_VNNI
    const __m256i p = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w.magnitude, _mm256_sign_epi8(y, w.w));
#else
    const __m256i pairs = _mm256_maddubs_epi16(w.magnitude, _mm256_sign_epi8(y, w.w));
    const __m256i p = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
#endif
    return _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(p), acc);
}

inline void update(DotAcc& acc, const TokBlk& token, const Blk& b) {
    const __m256 scale = _mm256_mul_ps(token.d, b.scale);
    acc.a = update_half(acc.a, scale, token.ya, b.lo);
    acc.b = update_half(acc.b, scale, token.yb, b.hi);
}

#if !BASALT_NVFP4_VNNI && !BASALT_NVFP4_VNNI_INT8
// For nonzero E2M1 weight magnitudes, bit 3 selects the sign. In VPSIGNB the low
// nibble sign comes from bit 7 after shifting left by four, and the high nibble sign
// is already in place. Zero magnitudes still yield zero for either sign of the byte.
inline __m256i magnitude_mask() {
    // The mask stays in L1 so each of the four rows can keep its two FMA sums in registers.
    constexpr uint64_t bits = 0x0707070707070707ULL;
    alignas(32) static constexpr uint64_t lanes[4] = {bits, bits, bits, bits};
    static const uint64_t* const volatile address = lanes;
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(address));
}

inline void update_solo_scaled(DotAcc& acc, const TokBlk* const volatile& token, const block_nvfp4* row,
                               __m256 weight_scale) {
    const TokBlk& tk = *token;
    const __m256i q = _mm256_loadu_si256((const __m256i*) row->qs);
    const __m256 scale = _mm256_mul_ps(tk.d, weight_scale);
    const __m256i signed_values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_fp4));
    const __m256i values = signed_values;
    const WeightHalf lo{_mm256_slli_epi16(q, 4), _mm256_shuffle_epi8(values, _mm256_and_si256(q, magnitude_mask()))};
    acc.a = update_half(acc.a, scale, tk.ya, lo);
    const __m256i hi_codes = _mm256_and_si256(_mm256_srli_epi16(q, 4), magnitude_mask());
    const WeightHalf hi{q, _mm256_shuffle_epi8(values, hi_codes)};
    acc.b = update_half(acc.b, scale, tk.yb, hi);
}
#endif

inline void update_solo(DotAcc& acc, const TokBlk* const volatile& token, const block_nvfp4* row) {
#if BASALT_NVFP4_VNNI
    const __m256i q = _mm256_loadu_si256((const __m256i*) row->qs);
    const __m256 scale = _mm256_mul_ps(token->d, scale_of(row));
    acc.a = update_half(acc.a, scale, token->ya, weights(q, memory_nibbles()));
    acc.b = update_half(acc.b, scale, token->yb, weights(_mm256_srli_epi16(q, 4), memory_nibbles()));
#else
    update(acc, *token, decode(row));
#endif
}

// One token shares its packed activation across four independent weight streams.
// Named pairs keep the eight FMA chains live throughout K, including odd row tails.
template <int R>
BASALT_NOINLINE void small_dot(const block_nvfp4* const* rows, int nb, const TokBlk* tokens, float (&res)[R]) {
    DotAcc a{}, b{}, c{}, d{};
    for (int ib = 0; ib < nb; ++ib) {
        // Reload the L1-resident activation for each row so the eight sums stay in registers.
        const TokBlk* volatile tk = tokens + ib;
#if !BASALT_NVFP4_VNNI && !BASALT_NVFP4_VNNI_INT8
        if constexpr (R == 4) {
            update_solo_scaled(a, tk, rows[0] + ib, scale_of(rows[0] + ib));
            update_solo_scaled(b, tk, rows[1] + ib, scale_of(rows[1] + ib));
            update_solo_scaled(c, tk, rows[2] + ib, scale_of(rows[2] + ib));
            update_solo_scaled(d, tk, rows[3] + ib, scale_of(rows[3] + ib));
            continue;
        }
#endif
        update_solo(a, tk, rows[0] + ib);
        if constexpr (R >= 2) update_solo(b, tk, rows[1] + ib);
        if constexpr (R == 4) {
            update_solo(c, tk, rows[2] + ib);
            update_solo(d, tk, rows[3] + ib);
        }
    }
    res[0] = finish(a.a, a.b);
    if constexpr (R >= 2) res[1] = finish(b.a, b.b);
    if constexpr (R == 4) {
        res[2] = finish(c.a, c.b);
        res[3] = finish(d.a, d.b);
    }
}

template <bool Gate, int R>
inline void small_rows(const uint8_t* w, size_t stride, size_t up, int nb, float sg, float su, const SwiGlu& glu,
                       const TokBlk* tokens, float* const* out, int& r, int r1) {
    constexpr int outputs = Gate ? R / 2 : R;
    for (; r + outputs <= r1; r += outputs) {
        const block_nvfp4* rows[R];
        for (int k = 0; k < outputs; ++k) {
            const auto* base = w + (r + k) * stride;
            if constexpr (Gate) {
                rows[k] = (const block_nvfp4*) base;
                rows[k + outputs] = (const block_nvfp4*) (base + up);
            } else {
                rows[k] = (const block_nvfp4*) base;
            }
        }
        float res[R];
        small_dot<R>(rows, nb, tokens, res);
        for (int k = 0; k < outputs; ++k) {
            if constexpr (Gate) out[0][r + k] = swiglu(glu, res[k] * sg, res[k + outputs] * su);
            else out[0][r + k] = res[k] * sg;
        }
    }
}

template <int R>
void stream_dot(const block_nvfp4* const (&rows)[R], int nb, const TokBlk* tb, int nt, DotAcc* acc) {
    std::fill_n(acc, (size_t) nt * R, DotAcc{});
    // Finish this weight block across every token before advancing either row's DDR stream.
    for (int ib = 0; ib < nb; ++ib) {
        const TokBlk* tk = tb + (size_t) ib * nt;
        for (int k = 0; k < R; ++k) {
            const Blk b = decode(rows[k] + ib);
            for (int t = 0; t < nt; ++t) update(acc[(size_t) R * t + k], tk[t], b);
        }
    }
}

// Four tokens have eight live FMA chains. Finish all four products of a nibble half before decoding its partner.
template <bool High>
inline void update_four(__m256i q, __m256 scale, const TokBlk* const volatile& block,
                        __m256& a, __m256& b, __m256& c, __m256& d) {
    if constexpr (High) q = _mm256_srli_epi16(q, 4);
    const WeightHalf half = weights(q, memory_nibbles());
    const TokBlk* tk = block;
    auto one = [&](int t, __m256 sum) {
        return update_half(sum, _mm256_mul_ps(tk[t].d, scale), High ? tk[t].yb : tk[t].ya, half);
    };
    a = one(0, a);
    b = one(1, b);
    c = one(2, c);
    d = one(3, d);
}

template <int NT>
BASALT_NOINLINE void fixed_down_rows(const uint8_t* w, size_t stride, int nb, float sd,
                                     const TokBlk* tokens, float* const* out, int r0, int r1) {
    static_assert(NT == 2 || NT == 4);
    for (int r = r0; r < r1; ++r) {
        const auto* row = reinterpret_cast<const block_nvfp4*>(w + (size_t) r * stride);
        DotAcc a{}, b{}, c{}, d{};
        for (int ib = 0; ib < nb; ++ib) {
            const TokBlk* tk = tokens + (size_t) ib * NT;
            if constexpr (NT == 4) {
                const __m256i q = _mm256_loadu_si256((const __m256i*) row[ib].qs);
                const __m256 scale = scale_of(row + ib);
                const TokBlk* volatile source = tk;
                update_four<false>(q, scale, source, a.a, b.a, c.a, d.a);
                update_four<true>(q, scale, source, a.b, b.b, c.b, d.b);
            } else {
                const Blk block = decode(row + ib);
                update(a, tk[0], block);
                update(b, tk[1], block);
            }
        }
        out[0][r] = finish(a.a, a.b) * sd;
        out[1][r] = finish(b.a, b.b) * sd;
        if constexpr (NT == 4) {
            out[2][r] = finish(c.a, c.b) * sd;
            out[3][r] = finish(d.a, d.b) * sd;
        }
    }
}

struct Workspace {
    TokBlk solo[kMaxN / QK_NVFP4];
    std::vector<TokBlk> tokens;
    std::vector<DotAcc> acc;
};

Workspace& workspace() {
    static thread_local Workspace buffers;
    return buffers;
}

// A two-row block is either gate + up for the same output, or two independent down rows.
template <bool Gate, int R>
void multi_rows(const uint8_t* w, size_t stride, size_t other, int step, int nb, float sg, float su, const SwiGlu& glu,
                const TokBlk* tokens, int nt, DotAcc* acc, float* const* out, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        const auto* base = w + (size_t) r * stride;
        const block_nvfp4* rows[R];
        rows[0] = (const block_nvfp4*) base;
        if constexpr (R == 2) rows[1] = (const block_nvfp4*) (base + other);
        stream_dot(rows, nb, tokens, nt, acc);
        for (int t = 0; t < nt; ++t) {
            const DotAcc* sums = acc + (size_t) R * t;
            const float dot = finish(sums[0].a, sums[0].b) * sg;
            if constexpr (Gate) {
                out[t][r] = swiglu(glu, dot, finish(sums[1].a, sums[1].b) * su);
            } else {
                out[t][r] = dot;
                if constexpr (R == 2) out[t][r + step] = finish(sums[1].a, sums[1].b) * sg;
            }
        }
    }
}

template <bool Gate>
void stream_rows(const uint8_t* w, size_t stride, size_t up, int n, float sg, float su, const SwiGlu& glu,
                 const void* const* act, int nt, float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    const int nb = n / QK_NVFP4;
    Workspace& buf = workspace();
    if (nt == 1) {
        prep_tokens(act, nt, nb, buf.solo);
        small_rows<Gate, 4>(w, stride, up, nb, sg, su, glu, buf.solo, out, r0, r1);
        small_rows<Gate, Gate ? 2 : 1>(w, stride, up, nb, sg, su, glu, buf.solo, out, r0, r1);
        return;
    }
    const size_t token_count = (size_t) nb * nt;
    if (buf.tokens.size() < token_count) buf.tokens.resize(token_count);
    TokBlk* tokens = buf.tokens.data();
    prep_tokens(act, nt, nb, tokens);
    if constexpr (!Gate) {
        if (nt == 4) {
            fixed_down_rows<4>(w, stride, nb, sg, tokens, out, r0, r1);
            return;
        }
        if (nt == 2) {
            fixed_down_rows<2>(w, stride, nb, sg, tokens, out, r0, r1);
            return;
        }
    }
    const size_t acc_count = (size_t) nt * 2;
    if (buf.acc.size() < acc_count) buf.acc.resize(acc_count);
    DotAcc* acc = buf.acc.data();
    if constexpr (Gate) {
        multi_rows<true, 2>(w, stride, up, 0, nb, sg, su, glu, tokens, nt, acc, out, r0, r1);
    } else {
        const int half = (r1 - r0) / 2;
        multi_rows<false, 2>(w, stride, half * stride, half, nb, sg, su, glu, tokens, nt, acc, out, r0, r0 + half);
        if ((r1 - r0) % 2) multi_rows<false, 1>(w, stride, 0, 0, nb, sg, su, glu, tokens, nt, acc, out, r1 - 1, r1);
    }
}

}  // namespace

void BASALT_NVFP4_EXPORT(nvfp4_256_gu_rows)(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg,
                                            float su, const SwiGlu& glu, const void* const* act, int nt, float* const* ff,
                                            int r0, int r1) {
    stream_rows<true>(blob, gu_row, up_off, n, sg, su, glu, act, nt, ff, r0, r1);
}

void BASALT_NVFP4_EXPORT(nvfp4_256_down_rows)(const uint8_t* w, size_t row_bytes, int n, float sd,
                                              const void* const* act, int nt, float* const* out, int r0, int r1) {
    stream_rows<false>(w, row_bytes, 0, n, sd, 0, {}, act, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu
