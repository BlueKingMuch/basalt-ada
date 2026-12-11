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
#include <utility>
#include <vector>

namespace basalt::kernels::cpu {
namespace {

constexpr int kMaxN = 16384;
// Up to four gate/up tokens or two down tokens every sum stays in a YMM register for the whole row. Up to eight
// tokens a row streams on its own with a compile-time token count and its sums in L1. Wider windows decode each
// block once for every token of a row pair.
constexpr int kGateRegTokens = 4;
constexpr int kDownRegTokens = 2;
constexpr int kRegTokens = kGateRegTokens > kDownRegTokens ? kGateRegTokens : kDownRegTokens;
constexpr int kSeqTokens = 8;

// Low and high halves of each 16-weight sub-block follow the two weight nibbles. Both vectors
// therefore use the same sub-block scale on corresponding four-product lanes.
struct alignas(32) TokBlk {
    __m256i ya, yb;
    __m256 d;
};

// f(0), ..., f(N - 1) with compile-time indices: arrays of sums indexed this way stay in registers.
template <int N, class F>
inline void unrolled(F&& f) {
    [&]<int... I>(std::integer_sequence<int, I...>) { (f(std::integral_constant<int, I>{}), ...); }(
        std::make_integer_sequence<int, N>{});
}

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

#if !BASALT_NVFP4_VNNI && !BASALT_NVFP4_VNNI_INT8
// For nonzero E2M1 weight magnitudes, bit 3 selects the sign. In VPSIGNB the low
// nibble sign comes from bit 7 after shifting left by four, and the high nibble sign
// is already in place. Zero magnitudes still yield zero for either sign of the byte.
inline Blk decode_signed(const block_nvfp4* x) {
    const __m256i q = _mm256_loadu_si256((const __m256i*) x->qs);
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_fp4));
    const __m256i mask = _mm256_set1_epi8(7);
    const WeightHalf lo{_mm256_slli_epi16(q, 4), _mm256_shuffle_epi8(values, _mm256_and_si256(q, mask))};
    const WeightHalf hi{q, _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(q, 4), mask))};
    return {lo, hi, scale_of(x)};
}
#else
inline Blk decode_signed(const block_nvfp4* x) { return decode(x); }
#endif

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

// G tokens against one nibble half of a weight block: the products of that half for every token before its partner,
// so only one decoded half is live next to the 2·G sums.
template <bool High, int G>
inline void update_group(__m256i q, __m256 scale, const TokBlk* const volatile& block, DotAcc (&acc)[G]) {
    if constexpr (High) q = _mm256_srli_epi16(q, 4);
    const WeightHalf half = weights(q, memory_nibbles());
    const TokBlk* tk = block;
    unrolled<G>([&](auto t) {
        __m256& sum = High ? acc[t].b : acc[t].a;
        sum = update_half(sum, _mm256_mul_ps(tk[t].d, scale), High ? tk[t].yb : tk[t].ya, half);
    });
}

// R rows against G consecutive tokens (`nt` tokens per block in `tokens`): at most eight FP32 sums, all in YMM
// registers for the whole K loop. Every sum is one row's dot with one token, in the order of the ggml dot.
template <int R, int G>
inline void reg_dot_body(const block_nvfp4* const (&rows)[R], int nb, const TokBlk* tokens, int nt, float (&res)[R][G]) {
    static_assert(R >= 1 && G >= 1 && R * G <= 4, "eight FP32 sums at most");
    // Up to two sums per row a whole decoded block stays live; more sums take the block one nibble half at a time.
    constexpr bool halves = R * G > 2;
    DotAcc acc[R][G] = {};
    for (int ib = 0; ib < nb; ++ib) {
        const TokBlk* tk = tokens + (size_t) ib * nt;
        unrolled<R>([&](auto k) {
            if constexpr (halves) {
                const __m256i q = _mm256_loadu_si256((const __m256i*) rows[k][ib].qs);
                const __m256 scale = scale_of(rows[k] + ib);
                const TokBlk* volatile source = tk;
                update_group<false, G>(q, scale, source, acc[k]);
                update_group<true, G>(q, scale, source, acc[k]);
            } else {
                const Blk b = decode_signed(rows[k] + ib);
                unrolled<G>([&](auto t) { update(acc[k][t], tk[t], b); });
            }
        });
    }
    unrolled<R>([&](auto k) { unrolled<G>([&](auto t) { res[k][t] = finish(acc[k][t].a, acc[k][t].b); }); });
}

// One row against all NT tokens. Its own function, so the constants of the caller's other loop do not compete for
// the sums' registers.
// One row against all NT tokens. Gate/up rows call it out of line, so the constants of the caller's other loop do
// not compete for the sums' registers.
template <int NT>
inline void row_body(const block_nvfp4* row, int nb, const TokBlk* tokens, float (&res)[NT]) {
    const block_nvfp4* const rows[1] = {row};
    float sums[1][NT];
    reg_dot_body<1, NT>(rows, nb, tokens, NT, sums);
    for (int t = 0; t < NT; ++t) res[t] = sums[0][t];
}

template <int NT>
BASALT_NOINLINE void row_dot(const block_nvfp4* row, int nb, const TokBlk* tokens, float (&res)[NT]) {
    row_body<NT>(row, nb, tokens, res);
}

// Register windows. One or two gate/up tokens take the gate and up row of an output together, one down token two
// adjacent rows: two weight streams per worker. Three or four gate/up tokens and two down tokens finish one row at
// a time. The loop makes
// no calls, so no vector value has to survive one on the stack: gate leaves its scaled dots in `out` and the up
// dots in `ups` (NT per row from r0) for the SwiGLU pass.
template <bool Gate, int NT>
BASALT_NOINLINE void reg_rows(const uint8_t* w, size_t stride, size_t up, int nb, float sg, float su,
                              const TokBlk* tokens, float* const* out, float* ups, int r0, int r1) {
    static_assert(NT >= 1 && NT <= (Gate ? kGateRegTokens : kDownRegTokens));
    int r = r0;
    if constexpr (Gate && NT <= 2) {
        for (; r < r1; ++r) {
            const auto* base = w + (size_t) r * stride;
            const block_nvfp4* const rows[2] = {(const block_nvfp4*) base, (const block_nvfp4*) (base + up)};
            float res[2][NT];
            reg_dot_body<2, NT>(rows, nb, tokens, NT, res);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = res[0][t] * sg;
                ups[(size_t) (r - r0) * NT + t] = res[1][t] * su;
            }
        }
    } else if constexpr (Gate) {
        for (; r < r1; ++r) {
            const auto* base = w + (size_t) r * stride;
            float g[NT], u[NT];
            row_dot<NT>((const block_nvfp4*) base, nb, tokens, g);
            row_dot<NT>((const block_nvfp4*) (base + up), nb, tokens, u);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = g[t] * sg;
                ups[(size_t) (r - r0) * NT + t] = u[t] * su;
            }
        }
    } else {
        if constexpr (NT == 1) {
            for (; r + 2 <= r1; r += 2) {
                const block_nvfp4* const rows[2] = {(const block_nvfp4*) (w + (size_t) r * stride),
                                                    (const block_nvfp4*) (w + (size_t) (r + 1) * stride)};
                float res[2][1];
                reg_dot_body<2, 1>(rows, nb, tokens, 1, res);
                out[0][r] = res[0][0] * sg;
                out[0][r + 1] = res[1][0] * sg;
            }
        }
        for (; r < r1; ++r) {
            float d[NT];
            row_body<NT>((const block_nvfp4*) (w + (size_t) r * stride), nb, tokens, d);
            for (int t = 0; t < NT; ++t) out[t][r] = d[t] * sg;
        }
    }
}

// One row against NT tokens with a compile-time token count: each block is decoded once for every token. The
// 2·NT sums do not fit in YMM registers; the volatile pointer keeps them in the L1 workspace instead of letting the
// compiler spill copies to the stack.
template <int NT>
inline void seq_body(const block_nvfp4* row, int nb, const TokBlk* tb, DotAcc* sums) {
    std::fill_n(sums, NT, DotAcc{});
    DotAcc* volatile memory = sums;
    for (int ib = 0; ib < nb; ++ib) {
        DotAcc* acc = memory;
        const TokBlk* tk = tb + (size_t) ib * NT;
        const Blk b = decode_signed(row + ib);
        unrolled<NT>([&](auto t) { update(acc[t], tk[t], b); });
    }
}

template <int NT>
BASALT_NOINLINE void seq_dot(const block_nvfp4* row, int nb, const TokBlk* tb, DotAcc* sums) {
    seq_body<NT>(row, nb, tb, sums);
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

struct Workspace {
    TokBlk solo[kRegTokens * kMaxN / QK_NVFP4];
    std::vector<TokBlk> tokens;
    std::vector<DotAcc> acc;
    std::vector<float> ups;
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

// Up to kSeqTokens tokens: the gate row, then the up row of each output (each out of line, so its constants own
// the registers), or one down row at a time. One weight stream per worker.
template <bool Gate, int NT>
BASALT_NOINLINE void seq_rows(const uint8_t* w, size_t stride, size_t up, int nb, float sg, float su, const SwiGlu& glu,
                              const TokBlk* tokens, DotAcc* acc, float* const* out, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        const auto* base = (const block_nvfp4*) (w + (size_t) r * stride);
        if constexpr (Gate) {
            seq_dot<NT>(base, nb, tokens, acc);
            seq_dot<NT>((const block_nvfp4*) (w + (size_t) r * stride + up), nb, tokens, acc + NT);
            for (int t = 0; t < NT; ++t)
                out[t][r] = swiglu(glu, finish(acc[t].a, acc[t].b) * sg, finish(acc[NT + t].a, acc[NT + t].b) * su);
        } else {
            seq_body<NT>(base, nb, tokens, acc);
            for (int t = 0; t < NT; ++t) out[t][r] = finish(acc[t].a, acc[t].b) * sg;
        }
    }
}

template <bool Gate>
void stream_rows(const uint8_t* w, size_t stride, size_t up, int n, float sg, float su, const SwiGlu& glu,
                 const void* const* act, int nt, float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    const int nb = n / QK_NVFP4;
    Workspace& buf = workspace();
    constexpr int reg_tokens = Gate ? kGateRegTokens : kDownRegTokens;
    if (nt <= reg_tokens) {
        TokBlk* tokens = buf.solo;
        prep_tokens(act, nt, nb, tokens);
        float* ups = nullptr;
        if constexpr (Gate) {
            const size_t up_count = (size_t) (r1 - r0) * nt;
            if (buf.ups.size() < up_count) buf.ups.resize(up_count);
            ups = buf.ups.data();
        }
        unrolled<kRegTokens>([&](auto i) {
            if constexpr (i + 1 <= reg_tokens)
                if (nt == i + 1) reg_rows<Gate, i + 1>(w, stride, up, nb, sg, su, tokens, out, ups, r0, r1);
        });
        if constexpr (Gate) {
            for (int r = r0; r < r1; ++r)
                for (int t = 0; t < nt; ++t) out[t][r] = swiglu(glu, out[t][r], ups[(size_t) (r - r0) * nt + t]);
        }
        return;
    }
    const size_t token_count = (size_t) nb * nt;
    if (buf.tokens.size() < token_count) buf.tokens.resize(token_count);
    TokBlk* tokens = buf.tokens.data();
    prep_tokens(act, nt, nb, tokens);
    const size_t acc_count = (size_t) nt * 2;
    if (buf.acc.size() < acc_count) buf.acc.resize(acc_count);
    DotAcc* acc = buf.acc.data();
    if (nt <= kSeqTokens) {
        unrolled<kSeqTokens>([&](auto i) {
            if constexpr (i + 1 > reg_tokens)
                if (nt == i + 1) seq_rows<Gate, i + 1>(w, stride, up, nb, sg, su, glu, tokens, acc, out, r0, r1);
        });
        return;
    }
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
