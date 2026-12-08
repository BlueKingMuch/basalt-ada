// src/kernels/cpu/iq_avx2_rows.inc - the i-quant expert rows in 256-bit lanes, several tokens at once.
//
// Included by iq_avx2.cpp (BASALT_IQ_VNNI 0: `madd` and `add`) and iq_avx2_vnni.cpp (BASALT_IQ_VNNI 1: the AVX-VNNI
// instruction that does both), which name the exported functions through BASALT_IQ_EXPORT.  BASALT_IQ_BMI2 1 builds the
// IQ3_S and IQ2_S grid indices with `pdep`; the build without it keeps the scalar index arithmetic, since `pdep` is
// slow on some AVX2 CPUs.
// The AVX-512 kernels' (iq_avx512.cpp) multi-token scheme on the CPUs without AVX-512: each 32-value chunk is decoded once - grid lookups, one sign vector,
// one scale vector - and every token of the verify window applies them with a load, a `sign`, a `maddubs`,
// a `madd` and an `add`.  ggml-cpu's own AVX2 dot products for these formats are single-token: every token
// re-does the codebook lookups and the sign expansion.  The sign vector is ggml's bit_selector pattern
// (ggml-cpu/arch/x86/quants.c): pshufb-broadcast of each sign byte, AND with the bit selector, CMPEQ, OR
// with one, `vpsignb`.  The arithmetic is ggml's (ggml-cpu/quants.c, the `_generic` references) - only the
// order of the float additions differs.
//
// Formats: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23).  IQ1_M stays on ggml-cpu.

namespace basalt::kernels::cpu {
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// the index of the lowest set bit of a nonzero mask: the compiler's own scan
inline int lowest_bit(unsigned m) { return platform::ctz32(m); }

// 32 sign bits -> 32 bytes of -1 (bit set) / +1: ggml's bit_selector pattern, shared by all tokens.  The mask is
// broadcast to every dword, so one in-lane shuffle spreads bytes 0-1 over the low lane and 2-3 over the high one.
inline __m256i sgn_vec(uint32_t m) {
    const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int) m),
                                             _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                                              2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i sel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80);
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel);
    return _mm256_or_si256(nz, _mm256_set1_epi8(1));
}

// The two 16-value scales of one 32-value half (IQ2_XS, IQ2_S): int16 lanes 0-7 = a (values 0-15),
// 8-15 = b (values 16-31).  NOT a broadcast dword [a,b] - that would alternate the scales lane by lane.
inline __m256i sc16(int a, int b) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16((short) a)),
                                   _mm_set1_epi16((short) b), 1);
}
// One scale for the whole 32-value half (IQ2_XXS, IQ3_XXS, IQ3_S).
inline __m256i sc32(int s) { return _mm256_set1_epi16(s); }

// keven_signs_q2xs (ggml keeps it static in arch/x86/quants.c): one u64 per 7-bit sign index, byte k
// = 0xFF when bit k of ksigns_iq2xs[i] is set, 0x01 otherwise.  With this a whole 32-value sign vector
// is four scalar loads and a set_epi64x - no ksigns byte packing chain and no bit_selector expansion.
//
// Computed at COMPILE time (constexpr), so this file has no static constructor at all.  This TU is compiled
// for AVX2, and a runtime constructor here runs before main() on every CPU: a compiler may turn its variable shift
// into BMI2 `shlx` or vectorise the loop into AVX2 (`vpbroadcastb`), which faults on CPUs without them.  ksigns_iq2xs[i] is i's 7 bits plus an even-parity bit 7 (ggml_common.h); a const
// array is not usable in a constant expression, so the byte is derived the same way here, and
// native_expert_parity checks these kernels against ggml-cpu's.
struct EvenSigns {
    uint64_t v[128];
    constexpr EvenSigns() : v{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
            const int s = i | (par << 7);          // == ksigns_iq2xs[i]
            uint64_t r = 0;
            for (int k = 0; k < 8; ++k) r |= (uint64_t) (((s >> k) & 1) ? 0xFF : 0x01) << (8 * k);
            v[i] = r;
        }
    }
};
static constexpr EvenSigns even_signs{};
static_assert(even_signs.v[0] == 0x0101010101010101ull && even_signs.v[1] == 0xFF010101010101FFull,
              "keven_signs_q2xs: byte k = 0xFF when bit k of ksigns_iq2xs[i] is set");

inline float hsum8(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// ggml_cpu_dots.c's hsum_float_8, bit for bit: used by the exact multi-token down rows.
inline float hsum8_ggml(__m256 v) {
    __m128 r = _mm256_extractf128_ps(v, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(v));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

// A row's dot from its eight float lanes and the format's factor `k`. Exact: ggml's own steps, the factor after its sum
// (the lanes were scaled without it); else the lanes carry the factor already.
template <bool Exact>
inline float row_sum(__m256 v, float k) {
    if constexpr (Exact) return k * hsum8_ggml(v);
    else return hsum8(v);
}

// A gate/up row's hidden value from its two dots. Exact: optional per-expert `sg`/`su` scales when `scaled` is set, then the
// layer's SwiGLU as native_gu_rows' ggml path takes it (a `limit` > 0 caps the gate at it and clamps the up value to +-limit
// first); else the plain SwiGLU.
template <bool Exact>
inline float gu_value(float g, float u, float sg, float su, bool scaled, float limit) {
    if constexpr (Exact) {
        if (scaled) {
            g *= sg;
            u *= su;
        }
        return swiglu(SwiGlu{limit, 0.f, 0.f, false}, g, u);
    } else {
        return (g / (1.f + std::exp(-g))) * u;
    }
}

// The int16 products of a maddubs times a scale, summed in pairs into the int32 accumulator: one `madd` and one `add`,
// or the single AVX-VNNI instruction that is exactly that (no saturation in either).
inline __m256i iq_acc(__m256i acc, __m256i prod16, __m256i scale16) {
#if BASALT_IQ_VNNI
    return _mm256_dpwssd_avx_epi32(acc, prod16, scale16);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, scale16));
#endif
}

// Four-wise sums of u8 x s8 products into int32 lanes (maddubs, then madd with ones; the pair sums cannot saturate for
// the operands used here).
inline __m256i iq_dot4(__m256i u8, __m256i s8) {
#if BASALT_IQ_VNNI
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u8, s8);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), _mm256_set1_epi16(1));
#endif
}

// Software prefetch on the AVX-2 path: the pool streams the expert rows from DRAM, so ask for the bytes a few blocks
// before the decode needs them (in bytes: two gate/up rows ahead).
constexpr int prefetch_ahead = 2048;

inline void rows_ahead(const uint8_t* p) {
    if (prefetch_ahead <= 0) return;
    _mm_prefetch((const char*) p, _MM_HINT_T0);
    _mm_prefetch((const char*) p + 64, _MM_HINT_T0);
}

// ---- per format: one 32-value half (values 64*j + 32*half .. +31) -> grid magnitudes, sign vector, scales
template <int TY> struct Fmt32;

template <> struct Fmt32<16> {   // IQ2_XXS: d, qs[32] u16
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t w0 = u32(q), w1 = u32(q + 4);
        g = _mm256_set_epi64x((long long) iq2xxs_grid[w0 >> 24], (long long) iq2xxs_grid[(w0 >> 16) & 255],
                              (long long) iq2xxs_grid[(w0 >> 8) & 255], (long long) iq2xxs_grid[w0 & 255]);
        sgn = _mm256_set_epi64x((long long) even_signs.v[(w1 >> 21) & 127], (long long) even_signs.v[(w1 >> 14) & 127],
                                (long long) even_signs.v[(w1 >> 7) & 127], (long long) even_signs.v[w1 & 127]);
        sc = sc32(2 * (int) (w1 >> 28) + 1);
    }
};

template <> struct Fmt32<17> {   // IQ2_XS: d, qs[32] u16 (9-bit grid index + 7-bit sign index), scales[8]
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        uint16_t v[8];
        std::memcpy(v, b + 2 + 16 * j, 16);
        const int o = 4 * half;
        g = _mm256_set_epi64x((long long) iq2xs_grid[v[o + 3] & 511], (long long) iq2xs_grid[v[o + 2] & 511],
                              (long long) iq2xs_grid[v[o + 1] & 511], (long long) iq2xs_grid[v[o] & 511]);
        uint32_t s = 0;
        for (int l = 0; l < 4; ++l) s |= (uint32_t) ksigns_iq2xs[v[o + l] >> 9] << (8 * l);
        sgn = sgn_vec(s);
        const uint8_t sb = b[66 + 2 * j + half];
        sc = sc16(2 * (sb & 15) + 1, 2 * (sb >> 4) + 1);
    }
};

template <> struct Fmt32<22> {   // IQ2_S: d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* qs = b + 2 + 8 * j + 4 * half;
        const uint8_t h = b[66 + 2 * j + half];
#if BASALT_IQ_BMI2
        // the four 10-bit indices as 16-bit fields of one register: qs[k] | (bits 2k, 2k+1 of qh) << 8
        const uint64_t a = _pdep_u64(u32(qs), 0x00FF00FF00FF00FFull) | _pdep_u64(h, 0x0300030003000300ull);
#define G2(k) (long long) iq2s_grid[(uint16_t) (a >> (16 * (k)))]
#else
#define G2(k) (long long) iq2s_grid[qs[k] | ((h << (8 - 2 * (k))) & 0x300)]
#endif
        g = _mm256_set_epi64x(G2(3), G2(2), G2(1), G2(0));
#undef G2
        sgn = sgn_vec(u32(b + 2 + 32 + 8 * j + 4 * half));
        const uint8_t sb = b[74 + 2 * j + half];
        sc = sc16(2 * (sb & 15) + 1, 2 * (sb >> 4) + 1);
    }
};

template <> struct Fmt32<18> {   // IQ3_XXS: d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        g = _mm256_set_epi32((int) iq3xxs_grid[q[7]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[4]],
                             (int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[0]]);
        const uint32_t w = u32(b + 2 + 64 + 8 * j + 4 * half);
        sgn = _mm256_set_epi64x((long long) even_signs.v[(w >> 21) & 127], (long long) even_signs.v[(w >> 14) & 127],
                                (long long) even_signs.v[(w >> 7) & 127], (long long) even_signs.v[w & 127]);
        sc = sc32(2 * (int) (w >> 28) + 1);
    }
};

template <> struct Fmt32<21> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t h = b[66 + 2 * j + half];
#if BASALT_IQ_BMI2
        // the eight 9-bit indices as 16-bit fields of two registers: q[k] | (bit k of qh) << 8
        const uint64_t q8 = u64(q);
        const uint64_t lo = _pdep_u64(q8, 0x00FF00FF00FF00FFull) | _pdep_u64(h, 0x0100010001000100ull);
        const uint64_t hi = _pdep_u64(q8 >> 32, 0x00FF00FF00FF00FFull) | _pdep_u64(h >> 4, 0x0100010001000100ull);
#define G3(k) (int) iq3s_grid[(uint16_t) (((k) < 4 ? lo : hi) >> (16 * ((k) & 3)))]
#else
#define G3(k) (int) iq3s_grid[q[k] | ((h << (8 - (k))) & 0x100)]
#endif
        g = _mm256_set_epi32(G3(7), G3(6), G3(5), G3(4), G3(3), G3(2), G3(1), G3(0));
#undef G3
        sgn = sgn_vec(u32(b + 74 + 8 * j + 4 * half));
        const uint8_t s = b[106 + j];
        sc = sc32(half ? 2 * (s >> 4) + 1 : 2 * (s & 15) + 1);
    }
};

template <> struct Fmt32<23> {   // IQ4_XS: d, scales_h, scales_l[4], qs[128] - 136 B, 8 signed sub-scales
    // ggml's ggml_vec_dot_iq4_xs_q8_K: the same 16-value codebook as IQ4_NL, but each of the eight 32-value
    // sub-blocks carries its own 6-bit scale, read as two nibbles of scales_l[p] plus two bits of scales_h, and
    // used SIGNED as (ls - 32).  The scale therefore folds into the int16 operand of madd_epi16 instead of
    // becoming a float multiply per sub-block, and the codebook sign is carried the way iq4nl_rows does it.
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const int H = 2 * j + half;   // the eight 32-value sub-blocks, in the order the activation bytes come
        const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_iq4nl);
        const __m128i bits = _mm_loadu_si128((const __m128i*) (b + 8 + 16 * H));
        const __m128i m4 = _mm_set1_epi8(0x0f);
        const __m256i q4 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_shuffle_epi8(values, _mm_and_si128(bits, m4))),
            _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4)), 1);
        g   = _mm256_sign_epi8(q4, q4);                       // |w|, the unsigned operand of maddubs
        sgn = _mm256_sign_epi8(_mm256_set1_epi8(1), q4);      // w's sign, applied to the activation
        const int ls = ((b[4 + (H >> 1)] >> (4 * (H & 1))) & 0xf) | (((u16(b + 2) >> (2 * H)) & 3) << 4);
        sc = _mm256_set1_epi16((short) (ls - 32));
    }
};

template <int TY, int NT, bool Exact = false>
inline void row_dot(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt32<TY>::bytes;
        rows_ahead(blk + prefetch_ahead);
        __m256i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            for (int half = 0; half < 2; ++half) {
                __m256i g, sgn, sc;
                Fmt32<TY>::decode(blk, j, half, g, sgn, sc);
                const int off = 64 * j + 32 * half;
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + off));
                    const __m256i ys = _mm256_sign_epi8(yv, sgn);
                    acci[t] = iq_acc(acci[t], _mm256_maddubs_epi16(g, ys), sc);
                }
            }
        }
        const float dx = Exact ? h2f(u16(blk)) : h2f(u16(blk)) * Fmt32<TY>::K;
        for (int t = 0; t < NT; ++t)
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(acci[t]), accf[t]);
    }
    if constexpr (Exact) {
        for (int t = 0; t < NT; ++t) res[t] = Fmt32<TY>::K * hsum8_ggml(accf[t]);
    } else {
        for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
    }
}

// ---- IQ3_S (21), IQ3_XXS (18) and IQ2_S (22) a 64-value group at a time: both halves' grid indices in one
// vector, their grid rows gathered, sign bytes broadcast from the block, the block's scales decoded once, the halves
// into two accumulators.  The int32 lane sums are row_dot's, added in another order, so every float operation and its
// operands are unchanged and the output is bitwise row_dot's.

// 32 sign bits at p -> 32 bytes of -1 (bit set) / +1, as sgn_vec
inline __m256i sgn_at(const uint8_t* p, __m256i spread, __m256i bsel, __m256i one8) {
    const __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32((int) u32(p)), spread);
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(b, bsel), bsel), one8);
}

struct SgnConsts {
    __m256i spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                      2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    __m256i bsel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char) 0x80, 1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                    1, 2, 4, 8, 16, 32, 64, (char) 0x80, 1, 2, 4, 8, 16, 32, 64, (char) 0x80);
    __m256i one8 = _mm256_set1_epi8(1);
};

// one 64-value group's two halves for every token: g the grid magnitudes, s the signs, c the int16 scales
template <int NT>
inline void group_tokens(__m256i (&acc)[NT][2], const block_q8_K* const* y, int i, int off, __m256i g0, __m256i s0,
                         __m256i c0, __m256i g1, __m256i s1, __m256i c1) {
    for (int t = 0; t < NT; ++t) {
        const int8_t* yq = y[t][i].qs + off;
        acc[t][0] = iq_acc(acc[t][0], _mm256_maddubs_epi16(g0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) yq), s0)), c0);
        acc[t][1] = iq_acc(acc[t][1], _mm256_maddubs_epi16(g1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (yq + 32)), s1)), c1);
    }
}

template <int NT>
inline void block_finish(__m256 (&accf)[NT], const __m256i (&acc)[NT][2], const block_q8_K* const* y, int i, float dx) {
    for (int t = 0; t < NT; ++t)
        accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(_mm256_add_epi32(acc[t][0], acc[t][1])),
                                  accf[t]);
}

template <int NT, bool Exact = false>
inline void row_dot_iq3s(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    const SgnConsts k;
    const __m256i shl = _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1), shr = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i bit8 = _mm256_set1_epi32(0x100);
    const __m128i m4 = _mm_set1_epi8(0xf), m1 = _mm_set1_epi8(1);
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt32<21>::bytes;
        rows_ahead(blk + prefetch_ahead);
        // half 2j + h takes nibble h of scales[j], as 2 * nibble + 1
        alignas(16) int16_t scl[8];
        const __m128i s = _mm_cvtsi32_si128((int) u32(blk + 106));
        const __m128i nib = _mm_unpacklo_epi8(_mm_and_si128(s, m4), _mm_and_si128(_mm_srli_epi16(s, 4), m4));
        _mm_store_si128((__m128i*) scl, _mm_cvtepu8_epi16(_mm_add_epi8(_mm_add_epi8(nib, nib), m1)));
        __m256i acc[NT][2];
        for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            const uint8_t* q = blk + 2 + 16 * j;
            // bit k of qh[2j] (qh[2j + 1]) is bit 8 of index k of the first (second) half
            const __m256i hw = _mm256_set1_epi32((int) u16(blk + 66 + 2 * j));
            const __m256i i0 = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q)),
                                               _mm256_and_si256(_mm256_sllv_epi32(hw, shl), bit8));
            const __m256i i1 = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (q + 8))),
                                               _mm256_and_si256(_mm256_srlv_epi32(hw, shr), bit8));
            const __m256i g0 = _mm256_i32gather_epi32((const int*) iq3s_grid, i0, 4);
            const __m256i g1 = _mm256_i32gather_epi32((const int*) iq3s_grid, i1, 4);
            group_tokens<NT>(acc, y, i, 64 * j, g0, sgn_at(blk + 74 + 8 * j, k.spread, k.bsel, k.one8),
                             _mm256_set1_epi16(scl[2 * j]), g1, sgn_at(blk + 78 + 8 * j, k.spread, k.bsel, k.one8),
                             _mm256_set1_epi16(scl[2 * j + 1]));
        }
        block_finish<NT>(accf, acc, y, i, Exact ? h2f(u16(blk)) : h2f(u16(blk)) * Fmt32<21>::K);
    }
    if constexpr (Exact) {
        for (int t = 0; t < NT; ++t) res[t] = Fmt32<21>::K * hsum8_ggml(accf[t]);
    } else {
        for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
    }
}

template <int NT, bool Exact = false>
inline void row_dot_iq3xxs(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt32<18>::bytes;
        rows_ahead(blk + prefetch_ahead);
        __m256i acc[NT][2];
        for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            const uint8_t* q = blk + 2 + 16 * j;
            const uint32_t w0 = u32(blk + 66 + 8 * j), w1 = u32(blk + 70 + 8 * j);   // the halves' sign/scale words
            const __m256i g0 = _mm256_i32gather_epi32((const int*) iq3xxs_grid,
                                                      _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q)), 4);
            const __m256i g1 = _mm256_i32gather_epi32((const int*) iq3xxs_grid,
                                                      _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (q + 8))), 4);
            const __m256i s0 = _mm256_set_epi64x((long long) even_signs.v[(w0 >> 21) & 127], (long long) even_signs.v[(w0 >> 14) & 127],
                                                 (long long) even_signs.v[(w0 >> 7) & 127], (long long) even_signs.v[w0 & 127]);
            const __m256i s1 = _mm256_set_epi64x((long long) even_signs.v[(w1 >> 21) & 127], (long long) even_signs.v[(w1 >> 14) & 127],
                                                 (long long) even_signs.v[(w1 >> 7) & 127], (long long) even_signs.v[w1 & 127]);
            group_tokens<NT>(acc, y, i, 64 * j, g0, s0, sc32(2 * (int) (w0 >> 28) + 1), g1, s1, sc32(2 * (int) (w1 >> 28) + 1));
        }
        block_finish<NT>(accf, acc, y, i, Exact ? h2f(u16(blk)) : h2f(u16(blk)) * Fmt32<18>::K);
    }
    if constexpr (Exact) {
        for (int t = 0; t < NT; ++t) res[t] = Fmt32<18>::K * hsum8_ggml(accf[t]);
    } else {
        for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
    }
}

template <int NT, bool Exact = false>
inline void row_dot_iq2s(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    static const uint8_t k_sc[128] = {   // half H -> scale bytes 2H (lanes 0-7), 2H+1 (lanes 8-15)
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
        8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
        12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15 };
    const SgnConsts k;
    // lanes 0-3 take the first half's qh byte, 4-7 the second's; index k's bits 8-9 are bits 2k, 2k+1 of it
    const __m256i hsel = _mm256_setr_epi32(0, 0, 0, 0, 8, 8, 8, 8), hsh = _mm256_setr_epi32(8, 6, 4, 2, 8, 6, 4, 2);
    const __m256i m300 = _mm256_set1_epi32(0x300);
    const __m128i m4 = _mm_set1_epi8(0xf), m1 = _mm_set1_epi8(1);
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt32<22>::bytes;
        rows_ahead(blk + prefetch_ahead);
        __m128i st = _mm_set1_epi64x((long long) u64(blk + 74));
        st = _mm_unpacklo_epi8(_mm_and_si128(st, m4), _mm_and_si128(_mm_srli_epi16(st, 4), m4));
        const __m128i scales = _mm_add_epi8(_mm_slli_epi16(st, 1), m1);
        __m256i acc[NT][2];
        for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            const __m256i hw = _mm256_srlv_epi32(_mm256_set1_epi32((int) u16(blk + 66 + 2 * j)), hsel);
            const __m256i idx = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (blk + 2 + 8 * j))),
                                                _mm256_and_si256(_mm256_sllv_epi32(hw, hsh), m300));
            const __m256i g0 = _mm256_i32gather_epi64((const long long*) iq2s_grid, _mm256_castsi256_si128(idx), 8);
            const __m256i g1 = _mm256_i32gather_epi64((const long long*) iq2s_grid, _mm256_extracti128_si256(idx, 1), 8);
            group_tokens<NT>(acc, y, i, 64 * j,
                             g0, sgn_at(blk + 34 + 8 * j, k.spread, k.bsel, k.one8),
                             _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*) k_sc + 2 * j))),
                             g1, sgn_at(blk + 38 + 8 * j, k.spread, k.bsel, k.one8),
                             _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*) k_sc + 2 * j + 1))));
        }
        block_finish<NT>(accf, acc, y, i, Exact ? h2f(u16(blk)) : h2f(u16(blk)) * Fmt32<22>::K);
    }
    if constexpr (Exact) {
        for (int t = 0; t < NT; ++t) res[t] = Fmt32<22>::K * hsum8_ggml(accf[t]);
    } else {
        for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
    }
}

// ---- IQ2_XS (17) with ggml's vectorized sign decode (arch/x86/quants.c, ggml_vec_dot_iq2_xs_q8_K):
// the 7-bit sign indices never touch ksigns_iq2xs - the 8th sign bit is reconstructed by parity (two
// shifts, a xor and ggml's bit_helper pshufb) and the per-half sign vectors come out of shuffles of one
// 32-byte load.  The 8 scale bytes become all 16 half-scales with ggml's unpack trick.  The grid lookups
// stay scalar loads into set_epi64x (ggml does the same).  Every token still only pays a load, a sign,
// a maddubs, a madd and an add per half, into alternating accumulators (a single accumulator at NT >= 3).
template <int NT, bool Exact = false>
inline void row_dot_iq2xs(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    static const uint8_t bit_sel[32] = {
        1, 2, 4, 8, 16, 32, 64, (uint8_t) 0x80, 1, 2, 4, 8, 16, 32, 64, (uint8_t) 0x80,
        1, 2, 4, 8, 16, 32, 64, (uint8_t) 0x80, 1, 2, 4, 8, 16, 32, 64, (uint8_t) 0x80 };
    static const char shuf_even[32] = {   // sign bits of u16 0,1,2,3 (even bytes of the sign register)
        0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2,
        4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6 };
    static const char shuf_odd[32] = {    // sign bits of u16 4,5,6,7
        8, 8, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 10, 10,
        12, 12, 12, 12, 12, 12, 12, 12, 14, 14, 14, 14, 14, 14, 14, 14 };
    static const uint8_t bit_help[32] = {  // 0x80 when the 4-bit index has odd popcount (parity bit 7)
        0x00, (uint8_t) 0x80, (uint8_t) 0x80, 0x00, (uint8_t) 0x80, 0x00, 0x00, (uint8_t) 0x80,
        (uint8_t) 0x80, 0x00, 0x00, (uint8_t) 0x80, 0x00, (uint8_t) 0x80, (uint8_t) 0x80, 0x00,
        0x00, (uint8_t) 0x80, (uint8_t) 0x80, 0x00, (uint8_t) 0x80, 0x00, 0x00, (uint8_t) 0x80,
        (uint8_t) 0x80, 0x00, 0x00, (uint8_t) 0x80, 0x00, (uint8_t) 0x80, (uint8_t) 0x80, 0x00 };
    static const uint8_t k_sc_shuffle[128] = {  // half h -> scale bytes 2h (lanes 0-7), 2h+1 (lanes 8-15)
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
        6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
        8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
        12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
        14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15 };
    const __m256i bsel = _mm256_loadu_si256((const __m256i*) bit_sel);
    const __m256i shev = _mm256_loadu_si256((const __m256i*) shuf_even);
    const __m256i shod = _mm256_loadu_si256((const __m256i*) shuf_odd);
    const __m256i bhelp = _mm256_loadu_si256((const __m256i*) bit_help);
    const __m256i m511 = _mm256_set1_epi16(511);
    const __m128i m4 = _mm_set1_epi8(0xf), m1 = _mm_set1_epi8(1);
    const __m256i one8 = _mm256_set1_epi8(1);

    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * 74;
        rows_ahead(blk + prefetch_ahead);
        // the 8 scale bytes -> 16 half-scales of 2*s+1, interleaved [a0, b0, a1, b1, ...] (ggml's unpack)
        __m128i st = _mm_set1_epi64x((long long) u64(blk + 66));
        st = _mm_unpacklo_epi8(_mm_and_si128(st, m4), _mm_and_si128(_mm_srli_epi16(st, 4), m4));
        const __m128i scales = _mm_add_epi8(_mm_slli_epi16(st, 1), m1);
        constexpr int kAcc = NT <= 2 ? 2 : 1;
        __m256i acc[NT][kAcc];
        for (int t = 0; t < NT; ++t)
            for (int c = 0; c < kAcc; ++c) acc[t][c] = _mm256_setzero_si256();
        for (int jj = 0; jj < 2; ++jj) {   // 128 values (16 u16) per step
            const __m256i q2 = _mm256_loadu_si256((const __m256i*) (blk + 2 + 32 * jj));
            const __m256i p7 = _mm256_srli_epi16(q2, 9);              // 7 sign bits per u16, even bytes
            const __m256i p3 = _mm256_srli_epi16(q2, 13);             // sign index bits 4-6
            const __m256i fsb = _mm256_or_si256(p7,
                _mm256_shuffle_epi8(bhelp, _mm256_xor_si256(p7, p3)));  // + the parity sign bit 7
            const __m256i s01 = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(fsb)); // u16 0-7
            const __m256i s23 = _mm256_broadcastsi128_si256(_mm256_extracti128_si256(fsb, 1)); // u16 8-15
            alignas(32) uint16_t gi[16];
            _mm256_store_si256((__m256i*) gi, _mm256_and_si256(q2, m511));
            for (int h = 0; h < 4; ++h) {   // the four 32-value halves of this group
                const int H = 4 * jj + h;   // global half index -> scales byte pair
                const __m256i g = _mm256_set_epi64x((long long) iq2xs_grid[gi[4 * h + 3]],
                                                   (long long) iq2xs_grid[gi[4 * h + 2]],
                                                   (long long) iq2xs_grid[gi[4 * h + 1]],
                                                   (long long) iq2xs_grid[gi[4 * h]]);
                const __m256i sb = _mm256_shuffle_epi8(h < 2 ? s01 : s23, (h & 1) ? shod : shev);
                const __m256i sgn = _mm256_or_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(sb, bsel), bsel), one8);
                const __m256i sc = _mm256_cvtepi8_epi16(
                    _mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*) k_sc_shuffle + H)));
                const int off = 128 * jj + 32 * h;
                const int slot = kAcc == 2 ? (h & 1) : 0;
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + off));
                    const __m256i ys = _mm256_sign_epi8(yv, sgn);
                    acc[t][slot] = iq_acc(acc[t][slot], _mm256_maddubs_epi16(g, ys), sc);
                }
            }
        }
        const float dx = Exact ? h2f(u16(blk)) : h2f(u16(blk)) * 0.125f;
        for (int t = 0; t < NT; ++t) {
            const __m256i sum = kAcc == 2 ? _mm256_add_epi32(acc[t][0], acc[t][1]) : acc[t][0];
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sum), accf[t]);
        }
    }
    if constexpr (Exact) {
        for (int t = 0; t < NT; ++t) res[t] = 0.125f * hsum8_ggml(accf[t]);
    } else {
        for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
    }
}

template <int NT>
inline void row_dot_iq3xxs_m0(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    const uint32_t* const grid = iq3xxs_grid;
    const uint64_t* const es = even_signs.v;
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt32<18>::bytes;
        rows_ahead(blk + prefetch_ahead);
        __m256i acc[NT][2];
        for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            const uint8_t* q = blk + 2 + 16 * j;
            const uint64_t ww = u64(blk + 66 + 8 * j);
            const uint32_t w0 = (uint32_t) ww, w1 = (uint32_t) (ww >> 32);
            if constexpr (NT <= 2) {
                const __m256i g0 = _mm256_set_epi32((int) grid[q[7]], (int) grid[q[6]], (int) grid[q[5]], (int) grid[q[4]],
                                                    (int) grid[q[3]], (int) grid[q[2]], (int) grid[q[1]], (int) grid[q[0]]);
                const __m256i s0 = _mm256_set_epi64x((long long) es[(w0 >> 21) & 127], (long long) es[(w0 >> 14) & 127],
                                                     (long long) es[(w0 >> 7) & 127], (long long) es[w0 & 127]);
                const __m256i c0 = sc32(2 * (int) (w0 >> 28) + 1);
                const __m256i g1 = _mm256_set_epi32((int) grid[q[15]], (int) grid[q[14]], (int) grid[q[13]], (int) grid[q[12]],
                                                    (int) grid[q[11]], (int) grid[q[10]], (int) grid[q[9]], (int) grid[q[8]]);
                const __m256i s1 = _mm256_set_epi64x((long long) es[(w1 >> 21) & 127], (long long) es[(w1 >> 14) & 127],
                                                     (long long) es[(w1 >> 7) & 127], (long long) es[w1 & 127]);
                const __m256i c1 = sc32(2 * (int) (w1 >> 28) + 1);
                group_tokens<NT>(acc, y, i, 64 * j, g0, s0, c0, g1, s1, c1);
            } else {
                const __m256i g0 = _mm256_set_epi32((int) grid[q[7]], (int) grid[q[6]], (int) grid[q[5]], (int) grid[q[4]],
                                                    (int) grid[q[3]], (int) grid[q[2]], (int) grid[q[1]], (int) grid[q[0]]);
                const __m256i s0 = _mm256_set_epi64x((long long) es[(w0 >> 21) & 127], (long long) es[(w0 >> 14) & 127],
                                                     (long long) es[(w0 >> 7) & 127], (long long) es[w0 & 127]);
                const __m256i c0 = sc32(2 * (int) (w0 >> 28) + 1);
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j));
                    acc[t][0] = iq_acc(acc[t][0], _mm256_maddubs_epi16(g0, _mm256_sign_epi8(yv, s0)), c0);
                }
                const __m256i g1 = _mm256_set_epi32((int) grid[q[15]], (int) grid[q[14]], (int) grid[q[13]], (int) grid[q[12]],
                                                    (int) grid[q[11]], (int) grid[q[10]], (int) grid[q[9]], (int) grid[q[8]]);
                const __m256i s1 = _mm256_set_epi64x((long long) es[(w1 >> 21) & 127], (long long) es[(w1 >> 14) & 127],
                                                     (long long) es[(w1 >> 7) & 127], (long long) es[w1 & 127]);
                const __m256i c1 = sc32(2 * (int) (w1 >> 28) + 1);
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j + 32));
                    acc[t][1] = iq_acc(acc[t][1], _mm256_maddubs_epi16(g1, _mm256_sign_epi8(yv, s1)), c1);
                }
            }
        }
        block_finish<NT>(accf, acc, y, i, h2f(u16(blk)) * Fmt32<18>::K);
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

template <int NT>
inline void row_dot_iq3s_m0(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    const SgnConsts k;
    const __m128i m4 = _mm_set1_epi8(0xf), m1 = _mm_set1_epi8(1);
    const uint32_t* const grid = iq3s_grid;
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt32<21>::bytes;
        rows_ahead(blk + prefetch_ahead);
        alignas(16) int16_t scl[8];
        const __m128i s = _mm_cvtsi32_si128((int) u32(blk + 106));
        const __m128i nib = _mm_unpacklo_epi8(_mm_and_si128(s, m4), _mm_and_si128(_mm_srli_epi16(s, 4), m4));
        _mm_store_si128((__m128i*) scl, _mm_cvtepu8_epi16(_mm_add_epi8(_mm_add_epi8(nib, nib), m1)));
        __m256i acc[NT][2];
        for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            const uint8_t* q = blk + 2 + 16 * j;
            const uint32_t h0 = blk[66 + 2 * j];
            const uint32_t h1 = blk[67 + 2 * j];
#if BASALT_IQ_BMI2
            const uint64_t q8_0 = u64(q), q8_1 = u64(q + 8);
            const uint64_t lo0 = _pdep_u64(q8_0, 0x00FF00FF00FF00FFull) | _pdep_u64(h0, 0x0100010001000100ull);
            const uint64_t hi0 = _pdep_u64(q8_0 >> 32, 0x00FF00FF00FF00FFull) | _pdep_u64(h0 >> 4, 0x0100010001000100ull);
            const uint64_t lo1 = _pdep_u64(q8_1, 0x00FF00FF00FF00FFull) | _pdep_u64(h1, 0x0100010001000100ull);
            const uint64_t hi1 = _pdep_u64(q8_1 >> 32, 0x00FF00FF00FF00FFull) | _pdep_u64(h1 >> 4, 0x0100010001000100ull);
#define G3A(idx) (int) grid[(uint16_t) (((idx) < 4 ? lo0 : hi0) >> (16 * ((idx) & 3)))]
#define G3B(idx) (int) grid[(uint16_t) (((idx) < 4 ? lo1 : hi1) >> (16 * ((idx) & 3)))]
#else
#define G3A(idx) (int) grid[q[idx] | ((h0 << (8 - (idx))) & 0x100)]
#define G3B(idx) (int) grid[q[8 + (idx)] | ((h1 << (8 - (idx))) & 0x100)]
#endif
            const __m256i g0 = _mm256_set_epi32(G3A(7), G3A(6), G3A(5), G3A(4), G3A(3), G3A(2), G3A(1), G3A(0));
            const __m256i g1 = _mm256_set_epi32(G3B(7), G3B(6), G3B(5), G3B(4), G3B(3), G3B(2), G3B(1), G3B(0));
#undef G3A
#undef G3B
            group_tokens<NT>(acc, y, i, 64 * j,
                             g0, sgn_at(blk + 74 + 8 * j, k.spread, k.bsel, k.one8), _mm256_set1_epi16(scl[2 * j]),
                             g1, sgn_at(blk + 78 + 8 * j, k.spread, k.bsel, k.one8), _mm256_set1_epi16(scl[2 * j + 1]));
        }
        block_finish<NT>(accf, acc, y, i, h2f(u16(blk)) * Fmt32<21>::K);
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

template <int NT>
inline void row_dot_iq2s_m0(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    static const uint8_t k_sc[128] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
        8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
        12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15 };
    const SgnConsts k;
    const __m128i m4 = _mm_set1_epi8(0xf), m1 = _mm_set1_epi8(1);
    const uint64_t* const grid = iq2s_grid;
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt32<22>::bytes;
        rows_ahead(blk + prefetch_ahead);
        __m128i st = _mm_set1_epi64x((long long) u64(blk + 74));
        st = _mm_unpacklo_epi8(_mm_and_si128(st, m4), _mm_and_si128(_mm_srli_epi16(st, 4), m4));
        const __m128i scales = _mm_add_epi8(_mm_slli_epi16(st, 1), m1);
        __m256i acc[NT][2];
        for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            const uint8_t* qs = blk + 2 + 8 * j;
            const uint8_t h0 = blk[66 + 2 * j];
            const uint8_t h1 = blk[67 + 2 * j];
#if BASALT_IQ_BMI2
            const uint64_t a0 = _pdep_u64(u32(qs), 0x00FF00FF00FF00FFull) | _pdep_u64(h0, 0x0300030003000300ull);
            const uint64_t a1 = _pdep_u64(u32(qs + 4), 0x00FF00FF00FF00FFull) | _pdep_u64(h1, 0x0300030003000300ull);
#define G2A(idx) (long long) grid[(uint16_t) (a0 >> (16 * (idx)))]
#define G2B(idx) (long long) grid[(uint16_t) (a1 >> (16 * (idx)))]
#else
#define G2A(idx) (long long) grid[qs[idx] | ((h0 << (8 - 2 * (idx))) & 0x300)]
#define G2B(idx) (long long) grid[qs[4 + (idx)] | ((h1 << (8 - 2 * (idx))) & 0x300)]
#endif
            const __m256i g0 = _mm256_set_epi64x(G2A(3), G2A(2), G2A(1), G2A(0));
            const __m256i g1 = _mm256_set_epi64x(G2B(3), G2B(2), G2B(1), G2B(0));
#undef G2A
#undef G2B
            group_tokens<NT>(acc, y, i, 64 * j,
                             g0, sgn_at(blk + 34 + 8 * j, k.spread, k.bsel, k.one8),
                             _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*) k_sc + 2 * j))),
                             g1, sgn_at(blk + 38 + 8 * j, k.spread, k.bsel, k.one8),
                             _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*) k_sc + 2 * j + 1))));
        }
        block_finish<NT>(accf, acc, y, i, h2f(u16(blk)) * Fmt32<22>::K);
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

template <int TY, int NT, int M, bool Exact = false>
inline void row_dot_any(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    if constexpr (TY == 17)                          row_dot_iq2xs<NT, Exact>(row, nblocks, y, res);
    else if constexpr (TY == 21 && M == 1)           row_dot_iq3s<NT, Exact>(row, nblocks, y, res);
    else if constexpr (TY == 18 && M == 1)           row_dot_iq3xxs<NT, Exact>(row, nblocks, y, res);
    else if constexpr (TY == 22 && M == 1)           row_dot_iq2s<NT, Exact>(row, nblocks, y, res);
    else if constexpr (TY == 21 && M == 0 && !Exact) row_dot_iq3s_m0<NT>(row, nblocks, y, res);
    else if constexpr (TY == 18 && M == 0 && !Exact) row_dot_iq3xxs_m0<NT>(row, nblocks, y, res);
    else if constexpr (TY == 22 && M == 0 && !Exact) row_dot_iq2s_m0<NT>(row, nblocks, y, res);
    else                                             row_dot<TY, NT, Exact>(row, nblocks, y, res);
}

// Gathered grid rows pay on Intel performance cores and lose on efficient ones (core type 0x20 in CPUID leaf 0x1a) and on
// other vendors' cores: a hybrid part reads the calling thread's core type again every 64 calls, as the OS may move it.
// The base build never gathers.
inline bool core_gathers_fast() {
    unsigned r[4] = {0, 0, 0, 0};
    platform::cpuid(0x1a, 0, r);
    return (r[0] >> 24) != 0x20;
}

inline bool gather_here() {
#if BASALT_IQ_VNNI
    static const int kind = [] {   // 0: every core gathers fast, 1: no core does, 2: hybrid
        unsigned r[4] = {0, 0, 0, 0};
        platform::cpuid(0, 0, r);
        if (r[1] != 0x756e6547u) return 1;   // not "GenuineIntel": other vendors' gathers lose to the halves
        if (r[0] < 0x1a) return 0;
        platform::cpuid(7, 0, r);
        if (((r[3] >> 15) & 1u) != 0) return 2;
        return core_gathers_fast() ? 0 : 1;
    }();
    if (kind != 2) return kind == 0;
    thread_local int left = 0;
    thread_local bool fast = true;
    if (--left < 0) {
        fast = core_gathers_fast();
        left = 63;
    }
    return fast;
#else
    return false;
#endif
}

inline int rows_mode() { return gather_here() ? 1 : 0; }

template <int NT>
inline void row_dot_gu_iq3s_m0(const uint8_t* g_row, const uint8_t* u_row, int nblocks, const block_q8_K* const* y,
                               float* g_res, float* u_res) {
    const SgnConsts k;
    const __m128i m4 = _mm_set1_epi8(0xf), m1 = _mm_set1_epi8(1);
    const uint32_t* const grid = iq3s_grid;
    __m256 accf_g[NT], accf_u[NT];
    for (int t = 0; t < NT; ++t) {
        accf_g[t] = _mm256_setzero_ps();
        accf_u[t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* g_blk = g_row + (size_t) i * Fmt32<21>::bytes;
        const uint8_t* u_blk = u_row + (size_t) i * Fmt32<21>::bytes;
        rows_ahead(g_blk + prefetch_ahead);
        rows_ahead(u_blk + prefetch_ahead);
        alignas(16) int16_t gscl[8], uscl[8];
        {
            const __m128i s = _mm_cvtsi32_si128((int) u32(g_blk + 106));
            const __m128i nib = _mm_unpacklo_epi8(_mm_and_si128(s, m4), _mm_and_si128(_mm_srli_epi16(s, 4), m4));
            _mm_store_si128((__m128i*) gscl, _mm_cvtepu8_epi16(_mm_add_epi8(_mm_add_epi8(nib, nib), m1)));
        }
        {
            const __m128i s = _mm_cvtsi32_si128((int) u32(u_blk + 106));
            const __m128i nib = _mm_unpacklo_epi8(_mm_and_si128(s, m4), _mm_and_si128(_mm_srli_epi16(s, 4), m4));
            _mm_store_si128((__m128i*) uscl, _mm_cvtepu8_epi16(_mm_add_epi8(_mm_add_epi8(nib, nib), m1)));
        }
        __m256i acci_g[NT], acci_u[NT];
        for (int t = 0; t < NT; ++t) {
            acci_g[t] = _mm256_setzero_si256();
            acci_u[t] = _mm256_setzero_si256();
        }
        for (int H = 0; H < 8; ++H) {
            const uint8_t* gq = g_blk + 2 + 8 * H;
            const uint8_t* uq = u_blk + 2 + 8 * H;
            const uint32_t gh = g_blk[66 + H];
            const uint32_t uh = u_blk[66 + H];
#if BASALT_IQ_BMI2
            const uint64_t gq8 = u64(gq), uq8 = u64(uq);
            const uint64_t glo = _pdep_u64(gq8, 0x00FF00FF00FF00FFull) | _pdep_u64(gh, 0x0100010001000100ull);
            const uint64_t ghi = _pdep_u64(gq8 >> 32, 0x00FF00FF00FF00FFull) | _pdep_u64(gh >> 4, 0x0100010001000100ull);
            const uint64_t ulo = _pdep_u64(uq8, 0x00FF00FF00FF00FFull) | _pdep_u64(uh, 0x0100010001000100ull);
            const uint64_t uhi = _pdep_u64(uq8 >> 32, 0x00FF00FF00FF00FFull) | _pdep_u64(uh >> 4, 0x0100010001000100ull);
#define G3G(idx) (int) grid[(uint16_t) (((idx) < 4 ? glo : ghi) >> (16 * ((idx) & 3)))]
#define G3U(idx) (int) grid[(uint16_t) (((idx) < 4 ? ulo : uhi) >> (16 * ((idx) & 3)))]
#else
#define G3G(idx) (int) grid[gq[idx] | ((gh << (8 - (idx))) & 0x100)]
#define G3U(idx) (int) grid[uq[idx] | ((uh << (8 - (idx))) & 0x100)]
#endif
            if constexpr (NT <= 2) {
                const __m256i gg = _mm256_set_epi32(G3G(7), G3G(6), G3G(5), G3G(4), G3G(3), G3G(2), G3G(1), G3G(0));
                const __m256i gsgn = sgn_at(g_blk + 74 + 4 * H, k.spread, k.bsel, k.one8);
                const __m256i gsc = _mm256_set1_epi16(gscl[H]);
                const __m256i ug = _mm256_set_epi32(G3U(7), G3U(6), G3U(5), G3U(4), G3U(3), G3U(2), G3U(1), G3U(0));
                const __m256i usgn = sgn_at(u_blk + 74 + 4 * H, k.spread, k.bsel, k.one8);
                const __m256i usc = _mm256_set1_epi16(uscl[H]);
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * H));
                    acci_g[t] = iq_acc(acci_g[t], _mm256_maddubs_epi16(gg, _mm256_sign_epi8(yv, gsgn)), gsc);
                    acci_u[t] = iq_acc(acci_u[t], _mm256_maddubs_epi16(ug, _mm256_sign_epi8(yv, usgn)), usc);
                }
            } else {
                {
                    const __m256i gg = _mm256_set_epi32(G3G(7), G3G(6), G3G(5), G3G(4), G3G(3), G3G(2), G3G(1), G3G(0));
                    const __m256i gsgn = sgn_at(g_blk + 74 + 4 * H, k.spread, k.bsel, k.one8);
                    const __m256i gsc = _mm256_set1_epi16(gscl[H]);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * H));
                        acci_g[t] = iq_acc(acci_g[t], _mm256_maddubs_epi16(gg, _mm256_sign_epi8(yv, gsgn)), gsc);
                    }
                }
                {
                    const __m256i ug = _mm256_set_epi32(G3U(7), G3U(6), G3U(5), G3U(4), G3U(3), G3U(2), G3U(1), G3U(0));
                    const __m256i usgn = sgn_at(u_blk + 74 + 4 * H, k.spread, k.bsel, k.one8);
                    const __m256i usc = _mm256_set1_epi16(uscl[H]);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * H));
                        acci_u[t] = iq_acc(acci_u[t], _mm256_maddubs_epi16(ug, _mm256_sign_epi8(yv, usgn)), usc);
                    }
                }
            }
#undef G3G
#undef G3U
        }
        const float dxg = h2f(u16(g_blk)) * Fmt32<21>::K;
        const float dxu = h2f(u16(u_blk)) * Fmt32<21>::K;
        for (int t = 0; t < NT; ++t) {
            const float yd = y[t][i].d;
            accf_g[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxg * yd), _mm256_cvtepi32_ps(acci_g[t]), accf_g[t]);
            accf_u[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxu * yd), _mm256_cvtepi32_ps(acci_u[t]), accf_u[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        g_res[t] = hsum8(accf_g[t]);
        u_res[t] = hsum8(accf_u[t]);
    }
}

template <int NT>
inline void row_dot_gu_iq2s_m0(const uint8_t* g_row, const uint8_t* u_row, int nblocks, const block_q8_K* const* y,
                               float* g_res, float* u_res) {
    static const uint8_t k_sc[128] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
        8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
        12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15 };
    const SgnConsts k;
    const __m128i m4 = _mm_set1_epi8(0xf), m1 = _mm_set1_epi8(1);
    const uint64_t* const grid = iq2s_grid;
    __m256 accf_g[NT], accf_u[NT];
    for (int t = 0; t < NT; ++t) {
        accf_g[t] = _mm256_setzero_ps();
        accf_u[t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* g_blk = g_row + (size_t) i * Fmt32<22>::bytes;
        const uint8_t* u_blk = u_row + (size_t) i * Fmt32<22>::bytes;
        rows_ahead(g_blk + prefetch_ahead);
        rows_ahead(u_blk + prefetch_ahead);
        __m128i gsc_v = _mm_set1_epi64x((long long) u64(g_blk + 74));
        gsc_v = _mm_unpacklo_epi8(_mm_and_si128(gsc_v, m4), _mm_and_si128(_mm_srli_epi16(gsc_v, 4), m4));
        const __m128i gscales = _mm_add_epi8(_mm_slli_epi16(gsc_v, 1), m1);
        __m128i usc_v = _mm_set1_epi64x((long long) u64(u_blk + 74));
        usc_v = _mm_unpacklo_epi8(_mm_and_si128(usc_v, m4), _mm_and_si128(_mm_srli_epi16(usc_v, 4), m4));
        const __m128i uscales = _mm_add_epi8(_mm_slli_epi16(usc_v, 1), m1);
        __m256i acci_g[NT], acci_u[NT];
        for (int t = 0; t < NT; ++t) {
            acci_g[t] = _mm256_setzero_si256();
            acci_u[t] = _mm256_setzero_si256();
        }
        for (int H = 0; H < 8; ++H) {
            const uint8_t* gqs = g_blk + 2 + 4 * H;
            const uint8_t* uqs = u_blk + 2 + 4 * H;
            const uint8_t gh = g_blk[66 + H];
            const uint8_t uh = u_blk[66 + H];
#if BASALT_IQ_BMI2
            const uint64_t ga = _pdep_u64(u32(gqs), 0x00FF00FF00FF00FFull) | _pdep_u64(gh, 0x0300030003000300ull);
            const uint64_t ua = _pdep_u64(u32(uqs), 0x00FF00FF00FF00FFull) | _pdep_u64(uh, 0x0300030003000300ull);
#define G2G(idx) (long long) grid[(uint16_t) (ga >> (16 * (idx)))]
#define G2U(idx) (long long) grid[(uint16_t) (ua >> (16 * (idx)))]
#else
#define G2G(idx) (long long) grid[gqs[idx] | ((gh << (8 - 2 * (idx))) & 0x300)]
#define G2U(idx) (long long) grid[uqs[idx] | ((uh << (8 - 2 * (idx))) & 0x300)]
#endif
            if constexpr (NT <= 2) {
                const __m256i gg = _mm256_set_epi64x(G2G(3), G2G(2), G2G(1), G2G(0));
                const __m256i gsgn = sgn_at(g_blk + 34 + 4 * H, k.spread, k.bsel, k.one8);
                const __m256i gsc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(gscales, _mm_loadu_si128((const __m128i*) k_sc + H)));
                const __m256i ug = _mm256_set_epi64x(G2U(3), G2U(2), G2U(1), G2U(0));
                const __m256i usgn = sgn_at(u_blk + 34 + 4 * H, k.spread, k.bsel, k.one8);
                const __m256i usc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(uscales, _mm_loadu_si128((const __m128i*) k_sc + H)));
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * H));
                    acci_g[t] = iq_acc(acci_g[t], _mm256_maddubs_epi16(gg, _mm256_sign_epi8(yv, gsgn)), gsc);
                    acci_u[t] = iq_acc(acci_u[t], _mm256_maddubs_epi16(ug, _mm256_sign_epi8(yv, usgn)), usc);
                }
            } else {
                {
                    const __m256i gg = _mm256_set_epi64x(G2G(3), G2G(2), G2G(1), G2G(0));
                    const __m256i gsgn = sgn_at(g_blk + 34 + 4 * H, k.spread, k.bsel, k.one8);
                    const __m256i gsc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(gscales, _mm_loadu_si128((const __m128i*) k_sc + H)));
                    for (int t = 0; t < NT; ++t) {
                        const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * H));
                        acci_g[t] = iq_acc(acci_g[t], _mm256_maddubs_epi16(gg, _mm256_sign_epi8(yv, gsgn)), gsc);
                    }
                }
                {
                    const __m256i ug = _mm256_set_epi64x(G2U(3), G2U(2), G2U(1), G2U(0));
                    const __m256i usgn = sgn_at(u_blk + 34 + 4 * H, k.spread, k.bsel, k.one8);
                    const __m256i usc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(uscales, _mm_loadu_si128((const __m128i*) k_sc + H)));
                    for (int t = 0; t < NT; ++t) {
                        const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * H));
                        acci_u[t] = iq_acc(acci_u[t], _mm256_maddubs_epi16(ug, _mm256_sign_epi8(yv, usgn)), usc);
                    }
                }
            }
#undef G2G
#undef G2U
        }
        const float dxg = h2f(u16(g_blk)) * Fmt32<22>::K;
        const float dxu = h2f(u16(u_blk)) * Fmt32<22>::K;
        for (int t = 0; t < NT; ++t) {
            const float yd = y[t][i].d;
            accf_g[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxg * yd), _mm256_cvtepi32_ps(acci_g[t]), accf_g[t]);
            accf_u[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxu * yd), _mm256_cvtepi32_ps(acci_u[t]), accf_u[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        g_res[t] = hsum8(accf_g[t]);
        u_res[t] = hsum8(accf_u[t]);
    }
}

template <int NT>
inline void row_dot_gu_iq3xxs_m0(const uint8_t* g_row, const uint8_t* u_row, int nblocks, const block_q8_K* const* y,
                                 float* g_res, float* u_res) {
    const uint32_t* const grid = iq3xxs_grid;
    const uint64_t* const es = even_signs.v;
    __m256 accf_g[NT], accf_u[NT];
    for (int t = 0; t < NT; ++t) {
        accf_g[t] = _mm256_setzero_ps();
        accf_u[t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* g_blk = g_row + (size_t) i * Fmt32<18>::bytes;
        const uint8_t* u_blk = u_row + (size_t) i * Fmt32<18>::bytes;
        rows_ahead(g_blk + prefetch_ahead);
        rows_ahead(u_blk + prefetch_ahead);
        __m256i acci_g[NT], acci_u[NT];
        for (int t = 0; t < NT; ++t) {
            acci_g[t] = _mm256_setzero_si256();
            acci_u[t] = _mm256_setzero_si256();
        }
        for (int H = 0; H < 8; ++H) {
            const uint8_t* gq = g_blk + 2 + 8 * H;
            const uint8_t* uq = u_blk + 2 + 8 * H;
            const uint32_t gw = u32(g_blk + 66 + 4 * H);
            const uint32_t uw = u32(u_blk + 66 + 4 * H);
            const __m256i gg = _mm256_set_epi32((int) grid[gq[7]], (int) grid[gq[6]], (int) grid[gq[5]], (int) grid[gq[4]],
                                                (int) grid[gq[3]], (int) grid[gq[2]], (int) grid[gq[1]], (int) grid[gq[0]]);
            const __m256i gsgn = _mm256_set_epi64x((long long) es[(gw >> 21) & 127], (long long) es[(gw >> 14) & 127],
                                                   (long long) es[(gw >> 7) & 127], (long long) es[gw & 127]);
            const __m256i gsc = sc32(2 * (int) (gw >> 28) + 1);
            const __m256i ug = _mm256_set_epi32((int) grid[uq[7]], (int) grid[uq[6]], (int) grid[uq[5]], (int) grid[uq[4]],
                                                (int) grid[uq[3]], (int) grid[uq[2]], (int) grid[uq[1]], (int) grid[uq[0]]);
            const __m256i usgn = _mm256_set_epi64x((long long) es[(uw >> 21) & 127], (long long) es[(uw >> 14) & 127],
                                                   (long long) es[(uw >> 7) & 127], (long long) es[uw & 127]);
            const __m256i usc = sc32(2 * (int) (uw >> 28) + 1);
            for (int t = 0; t < NT; ++t) {
                const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * H));
                acci_g[t] = iq_acc(acci_g[t], _mm256_maddubs_epi16(gg, _mm256_sign_epi8(yv, gsgn)), gsc);
                acci_u[t] = iq_acc(acci_u[t], _mm256_maddubs_epi16(ug, _mm256_sign_epi8(yv, usgn)), usc);
            }
        }
        const float dxg = h2f(u16(g_blk)) * Fmt32<18>::K;
        const float dxu = h2f(u16(u_blk)) * Fmt32<18>::K;
        for (int t = 0; t < NT; ++t) {
            const float yd = y[t][i].d;
            accf_g[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxg * yd), _mm256_cvtepi32_ps(acci_g[t]), accf_g[t]);
            accf_u[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxu * yd), _mm256_cvtepi32_ps(acci_u[t]), accf_u[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        g_res[t] = hsum8(accf_g[t]);
        u_res[t] = hsum8(accf_u[t]);
    }
}

template <int NT>
inline void row_dot_gu_iq2xxs_m0(const uint8_t* g_row, const uint8_t* u_row, int nblocks, const block_q8_K* const* y,
                                 float* g_res, float* u_res) {
    const uint64_t* const grid = iq2xxs_grid;
    const uint64_t* const es = even_signs.v;
    __m256 accf_g[NT], accf_u[NT];
    for (int t = 0; t < NT; ++t) {
        accf_g[t] = _mm256_setzero_ps();
        accf_u[t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* g_blk = g_row + (size_t) i * Fmt32<16>::bytes;
        const uint8_t* u_blk = u_row + (size_t) i * Fmt32<16>::bytes;
        rows_ahead(g_blk + prefetch_ahead);
        rows_ahead(u_blk + prefetch_ahead);
        __m256i acci_g[NT], acci_u[NT];
        for (int t = 0; t < NT; ++t) {
            acci_g[t] = _mm256_setzero_si256();
            acci_u[t] = _mm256_setzero_si256();
        }
        for (int H = 0; H < 8; ++H) {
            const uint8_t* gq = g_blk + 2 + 8 * H;
            const uint8_t* uq = u_blk + 2 + 8 * H;
            if constexpr (NT <= 2) {
                const uint32_t gw0 = u32(gq), gw1 = u32(gq + 4);
                const uint32_t uw0 = u32(uq), uw1 = u32(uq + 4);
                const __m256i gg = _mm256_set_epi64x((long long) grid[gw0 >> 24], (long long) grid[(gw0 >> 16) & 255],
                                                     (long long) grid[(gw0 >> 8) & 255], (long long) grid[gw0 & 255]);
                const __m256i gsgn = _mm256_set_epi64x((long long) es[(gw1 >> 21) & 127], (long long) es[(gw1 >> 14) & 127],
                                                       (long long) es[(gw1 >> 7) & 127], (long long) es[gw1 & 127]);
                const __m256i gsc = sc32(2 * (int) (gw1 >> 28) + 1);
                const __m256i ug = _mm256_set_epi64x((long long) grid[uw0 >> 24], (long long) grid[(uw0 >> 16) & 255],
                                                     (long long) grid[(uw0 >> 8) & 255], (long long) grid[uw0 & 255]);
                const __m256i usgn = _mm256_set_epi64x((long long) es[(uw1 >> 21) & 127], (long long) es[(uw1 >> 14) & 127],
                                                       (long long) es[(uw1 >> 7) & 127], (long long) es[uw1 & 127]);
                const __m256i usc = sc32(2 * (int) (uw1 >> 28) + 1);
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * H));
                    acci_g[t] = iq_acc(acci_g[t], _mm256_maddubs_epi16(gg, _mm256_sign_epi8(yv, gsgn)), gsc);
                    acci_u[t] = iq_acc(acci_u[t], _mm256_maddubs_epi16(ug, _mm256_sign_epi8(yv, usgn)), usc);
                }
            } else {
                {
                    const uint32_t gw0 = u32(gq), gw1 = u32(gq + 4);
                    const __m256i gg = _mm256_set_epi64x((long long) grid[gw0 >> 24], (long long) grid[(gw0 >> 16) & 255],
                                                         (long long) grid[(gw0 >> 8) & 255], (long long) grid[gw0 & 255]);
                    const __m256i gsgn = _mm256_set_epi64x((long long) es[(gw1 >> 21) & 127], (long long) es[(gw1 >> 14) & 127],
                                                           (long long) es[(gw1 >> 7) & 127], (long long) es[gw1 & 127]);
                    const __m256i gsc = sc32(2 * (int) (gw1 >> 28) + 1);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * H));
                        acci_g[t] = iq_acc(acci_g[t], _mm256_maddubs_epi16(gg, _mm256_sign_epi8(yv, gsgn)), gsc);
                    }
                }
                {
                    const uint32_t uw0 = u32(uq), uw1 = u32(uq + 4);
                    const __m256i ug = _mm256_set_epi64x((long long) grid[uw0 >> 24], (long long) grid[(uw0 >> 16) & 255],
                                                         (long long) grid[(uw0 >> 8) & 255], (long long) grid[uw0 & 255]);
                    const __m256i usgn = _mm256_set_epi64x((long long) es[(uw1 >> 21) & 127], (long long) es[(uw1 >> 14) & 127],
                                                           (long long) es[(uw1 >> 7) & 127], (long long) es[uw1 & 127]);
                    const __m256i usc = sc32(2 * (int) (uw1 >> 28) + 1);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * H));
                        acci_u[t] = iq_acc(acci_u[t], _mm256_maddubs_epi16(ug, _mm256_sign_epi8(yv, usgn)), usc);
                    }
                }
            }
        }
        const float dxg = h2f(u16(g_blk)) * Fmt32<16>::K;
        const float dxu = h2f(u16(u_blk)) * Fmt32<16>::K;
        for (int t = 0; t < NT; ++t) {
            const float yd = y[t][i].d;
            accf_g[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxg * yd), _mm256_cvtepi32_ps(acci_g[t]), accf_g[t]);
            accf_u[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxu * yd), _mm256_cvtepi32_ps(acci_u[t]), accf_u[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        g_res[t] = hsum8(accf_g[t]);
        u_res[t] = hsum8(accf_u[t]);
    }
}

template <int TY, int NT>
inline void row_dot_gu(const uint8_t* g_row, const uint8_t* u_row, int nblocks, const block_q8_K* const* y,
                       float* g_res, float* u_res) {
    if constexpr (TY == 21) {
        row_dot_gu_iq3s_m0<NT>(g_row, u_row, nblocks, y, g_res, u_res);
    } else if constexpr (TY == 22) {
        row_dot_gu_iq2s_m0<NT>(g_row, u_row, nblocks, y, g_res, u_res);
    } else if constexpr (TY == 18) {
        row_dot_gu_iq3xxs_m0<NT>(g_row, u_row, nblocks, y, g_res, u_res);
    } else if constexpr (TY == 16) {
        row_dot_gu_iq2xxs_m0<NT>(g_row, u_row, nblocks, y, g_res, u_res);
    } else {
        __m256 accf_g[NT], accf_u[NT];
        for (int t = 0; t < NT; ++t) {
            accf_g[t] = _mm256_setzero_ps();
            accf_u[t] = _mm256_setzero_ps();
        }
        for (int i = 0; i < nblocks; ++i) {
            const uint8_t* g_blk = g_row + (size_t) i * Fmt32<TY>::bytes;
            const uint8_t* u_blk = u_row + (size_t) i * Fmt32<TY>::bytes;
            rows_ahead(g_blk + prefetch_ahead);
            rows_ahead(u_blk + prefetch_ahead);
            __m256i acci_g[NT], acci_u[NT];
            for (int t = 0; t < NT; ++t) {
                acci_g[t] = _mm256_setzero_si256();
                acci_u[t] = _mm256_setzero_si256();
            }
            for (int j = 0; j < 4; ++j) {
                for (int half = 0; half < 2; ++half) {
                    __m256i gg, gsgn, gsc, ug, usgn, usc;
                    Fmt32<TY>::decode(g_blk, j, half, gg, gsgn, gsc);
                    Fmt32<TY>::decode(u_blk, j, half, ug, usgn, usc);
                    const int off = 64 * j + 32 * half;
                    for (int t = 0; t < NT; ++t) {
                        const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + off));
                        acci_g[t] = iq_acc(acci_g[t], _mm256_maddubs_epi16(gg, _mm256_sign_epi8(yv, gsgn)), gsc);
                        acci_u[t] = iq_acc(acci_u[t], _mm256_maddubs_epi16(ug, _mm256_sign_epi8(yv, usgn)), usc);
                    }
                }
            }
            const float dxg = h2f(u16(g_blk)) * Fmt32<TY>::K;
            const float dxu = h2f(u16(u_blk)) * Fmt32<TY>::K;
            for (int t = 0; t < NT; ++t) {
                const float yd = y[t][i].d;
                accf_g[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxg * yd), _mm256_cvtepi32_ps(acci_g[t]), accf_g[t]);
                accf_u[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxu * yd), _mm256_cvtepi32_ps(acci_u[t]), accf_u[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            g_res[t] = hsum8(accf_g[t]);
            u_res[t] = hsum8(accf_u[t]);
        }
    }
}

template <int NT>
inline void iq4xs_half_y(const uint8_t* qptr, int16_t sc_s, __m256i abs_vals, __m256i sgn_vals,
                         __m256i m4b, __m256i nibble, const __m256i* yv, __m256i* acci) {
    const __m256i bits = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) qptr));
    const __m256i idx = _mm256_and_si256(_mm256_srlv_epi32(bits, nibble), m4b);
    const __m256i g = _mm256_shuffle_epi8(abs_vals, idx);
    const __m256i sgn = _mm256_shuffle_epi8(sgn_vals, idx);
    const __m256i sc = _mm256_set1_epi16(sc_s);
    acci[0] = iq_acc(acci[0], _mm256_maddubs_epi16(g, _mm256_sign_epi8(yv[0], sgn)), sc);
    if constexpr (NT > 1) acci[1] = iq_acc(acci[1], _mm256_maddubs_epi16(g, _mm256_sign_epi8(yv[1], sgn)), sc);
    if constexpr (NT > 2) acci[2] = iq_acc(acci[2], _mm256_maddubs_epi16(g, _mm256_sign_epi8(yv[2], sgn)), sc);
    if constexpr (NT > 3) acci[3] = iq_acc(acci[3], _mm256_maddubs_epi16(g, _mm256_sign_epi8(yv[3], sgn)), sc);
}

template <int NT>
inline void iq4xs_half_load(const uint8_t* qptr, int16_t sc_s, __m256i abs_vals, __m256i sgn_vals,
                            __m256i m4b, __m256i nibble, const block_q8_K* const* y, int i, int yoff, __m256i* acci) {
    const __m256i bits = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) qptr));
    const __m256i idx = _mm256_and_si256(_mm256_srlv_epi32(bits, nibble), m4b);
    const __m256i g = _mm256_shuffle_epi8(abs_vals, idx);
    const __m256i sgn = _mm256_shuffle_epi8(sgn_vals, idx);
    const __m256i sc = _mm256_set1_epi16(sc_s);
    for (int t = 0; t < NT; ++t)
        acci[t] = iq_acc(acci[t], _mm256_maddubs_epi16(g, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (y[t][i].qs + yoff)), sgn)), sc);
}

inline void iq4xs_unpack_scales(const uint8_t* blk, __m128i m4_128, __m128i sh_mul, __m128i sc_bias, int16_t* scl) {
    const __m128i sl_v = _mm_cvtsi32_si128((int) u32(blk + 4));
    const __m128i sl_nib = _mm_unpacklo_epi8(_mm_and_si128(sl_v, m4_128),
                                             _mm_and_si128(_mm_srli_epi16(sl_v, 4), m4_128));
    const __m128i lo4 = _mm_cvtepu8_epi16(sl_nib);
    const __m128i sh_v = _mm_set1_epi16((short) u16(blk + 2));
    const __m128i hi2 = _mm_slli_epi16(_mm_srli_epi16(_mm_mullo_epi16(sh_v, sh_mul), 14), 4);
    _mm_store_si128((__m128i*) scl, _mm_sub_epi16(_mm_or_si128(lo4, hi2), sc_bias));
}

// Exact (here and in the passes below): every row's float steps are ggml's single-token dot's, so each token's dot is that
// dot bit for bit, and a gate/up row takes the layer's SwiGLU with `limit`.
template <int R, int NT, bool Exact = false>
inline void iq4xs_gu_pass(const uint8_t* blob, size_t gu_row, size_t up_off, int nb, const block_q8_K* const* y,
                          float* const* ff, int r, float sg = 1.f, float su = 1.f, bool scaled = false, float limit = 0.f) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_iq4nl));
    const __m256i abs_vals = _mm256_sign_epi8(values, values);
    const __m256i sgn_vals = _mm256_sign_epi8(_mm256_set1_epi8(1), values);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    const __m128i m4_128 = _mm_set1_epi8(0x0f);
    const __m128i sh_mul = _mm_setr_epi16(1 << 14, 1 << 12, 1 << 10, 1 << 8, 1 << 6, 1 << 4, 1 << 2, 1);
    const __m128i sc_bias = _mm_set1_epi16(32);

    const uint8_t* g0 = blob + (size_t) r * gu_row;
    const uint8_t* u0 = g0 + up_off;
    const uint8_t* g1 = g0 + gu_row;
    const uint8_t* u1 = u0 + gu_row;

    __m256 fg0[NT], fu0[NT], fg1[NT], fu1[NT];
    for (int t = 0; t < NT; ++t) {
        fg0[t] = fu0[t] = _mm256_setzero_ps();
        if constexpr (R == 2) fg1[t] = fu1[t] = _mm256_setzero_ps();
    }

    for (int i = 0; i < nb; ++i) {
        const size_t boff = (size_t) i * 136;
        rows_ahead(g0 + boff + prefetch_ahead);
        rows_ahead(u0 + boff + prefetch_ahead);
        alignas(16) int16_t sg0[8], su0[8], sg1[8], su1[8];
        iq4xs_unpack_scales(g0 + boff, m4_128, sh_mul, sc_bias, sg0);
        iq4xs_unpack_scales(u0 + boff, m4_128, sh_mul, sc_bias, su0);
        if constexpr (R == 2) {
            rows_ahead(g1 + boff + prefetch_ahead);
            rows_ahead(u1 + boff + prefetch_ahead);
            iq4xs_unpack_scales(g1 + boff, m4_128, sh_mul, sc_bias, sg1);
            iq4xs_unpack_scales(u1 + boff, m4_128, sh_mul, sc_bias, su1);
        }

        __m256i ag0[NT], au0[NT], ag1[NT], au1[NT];
        for (int t = 0; t < NT; ++t) {
            ag0[t] = au0[t] = _mm256_setzero_si256();
            if constexpr (R == 2) ag1[t] = au1[t] = _mm256_setzero_si256();
        }

        for (int H = 0; H < 8; ++H) {
            const int qoff = 8 + 16 * H;
            const int yoff = 32 * H;
            if constexpr (NT <= 2) {
                __m256i yv[NT];
                yv[0] = _mm256_loadu_si256((const __m256i*) (y[0][i].qs + yoff));
                if constexpr (NT > 1) yv[1] = _mm256_loadu_si256((const __m256i*) (y[1][i].qs + yoff));
                iq4xs_half_y<NT>(g0 + boff + qoff, sg0[H], abs_vals, sgn_vals, m4b, nibble, yv, ag0);
                iq4xs_half_y<NT>(u0 + boff + qoff, su0[H], abs_vals, sgn_vals, m4b, nibble, yv, au0);
                if constexpr (R == 2) {
                    iq4xs_half_y<NT>(g1 + boff + qoff, sg1[H], abs_vals, sgn_vals, m4b, nibble, yv, ag1);
                    iq4xs_half_y<NT>(u1 + boff + qoff, su1[H], abs_vals, sgn_vals, m4b, nibble, yv, au1);
                }
            } else {
                iq4xs_half_load<NT>(g0 + boff + qoff, sg0[H], abs_vals, sgn_vals, m4b, nibble, y, i, yoff, ag0);
                iq4xs_half_load<NT>(u0 + boff + qoff, su0[H], abs_vals, sgn_vals, m4b, nibble, y, i, yoff, au0);
                if constexpr (R == 2) {
                    iq4xs_half_load<NT>(g1 + boff + qoff, sg1[H], abs_vals, sgn_vals, m4b, nibble, y, i, yoff, ag1);
                    iq4xs_half_load<NT>(u1 + boff + qoff, su1[H], abs_vals, sgn_vals, m4b, nibble, y, i, yoff, au1);
                }
            }
        }

        const float dxg0 = h2f(u16(g0 + boff)), dxu0 = h2f(u16(u0 + boff));
        for (int t = 0; t < NT; ++t) {
            const float yd = y[t][i].d;
            fg0[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxg0 * yd), _mm256_cvtepi32_ps(ag0[t]), fg0[t]);
            fu0[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxu0 * yd), _mm256_cvtepi32_ps(au0[t]), fu0[t]);
        }
        if constexpr (R == 2) {
            const float dxg1 = h2f(u16(g1 + boff)), dxu1 = h2f(u16(u1 + boff));
            for (int t = 0; t < NT; ++t) {
                const float yd = y[t][i].d;
                fg1[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxg1 * yd), _mm256_cvtepi32_ps(ag1[t]), fg1[t]);
                fu1[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxu1 * yd), _mm256_cvtepi32_ps(au1[t]), fu1[t]);
            }
        }
    }

    for (int t = 0; t < NT; ++t) {
        ff[t][r] = gu_value<Exact>(row_sum<Exact>(fg0[t], 1.f), row_sum<Exact>(fu0[t], 1.f), sg, su, scaled, limit);
        if constexpr (R == 2) ff[t][r + 1] = gu_value<Exact>(row_sum<Exact>(fg1[t], 1.f), row_sum<Exact>(fu1[t], 1.f), sg, su, scaled, limit);
    }
}

template <int R, int NT, bool Exact = false>
inline void iq4xs_dot_pass(const uint8_t* w, size_t row_bytes, int nb, const block_q8_K* const* y, float* const* out,
                           int r) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_iq4nl));
    const __m256i abs_vals = _mm256_sign_epi8(values, values);
    const __m256i sgn_vals = _mm256_sign_epi8(_mm256_set1_epi8(1), values);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    const __m128i m4_128 = _mm_set1_epi8(0x0f);
    const __m128i sh_mul = _mm_setr_epi16(1 << 14, 1 << 12, 1 << 10, 1 << 8, 1 << 6, 1 << 4, 1 << 2, 1);
    const __m128i sc_bias = _mm_set1_epi16(32);

    const uint8_t* r0 = w + (size_t) r * row_bytes;
    const uint8_t* r1 = r0 + row_bytes;
    const uint8_t* r2 = r1 + row_bytes;
    const uint8_t* r3 = r2 + row_bytes;

    __m256 f0[NT], f1[NT], f2[NT], f3[NT];
    for (int t = 0; t < NT; ++t) {
        f0[t] = _mm256_setzero_ps();
        if constexpr (R > 1) f1[t] = _mm256_setzero_ps();
        if constexpr (R > 2) { f2[t] = _mm256_setzero_ps(); f3[t] = _mm256_setzero_ps(); }
    }

    for (int i = 0; i < nb; ++i) {
        const size_t boff = (size_t) i * 136;
        alignas(16) int16_t s0[8], s1[8], s2[8], s3[8];
        rows_ahead(r0 + boff + prefetch_ahead);
        iq4xs_unpack_scales(r0 + boff, m4_128, sh_mul, sc_bias, s0);
        if constexpr (R > 1) { rows_ahead(r1 + boff + prefetch_ahead); iq4xs_unpack_scales(r1 + boff, m4_128, sh_mul, sc_bias, s1); }
        if constexpr (R > 2) {
            rows_ahead(r2 + boff + prefetch_ahead); iq4xs_unpack_scales(r2 + boff, m4_128, sh_mul, sc_bias, s2);
            rows_ahead(r3 + boff + prefetch_ahead); iq4xs_unpack_scales(r3 + boff, m4_128, sh_mul, sc_bias, s3);
        }

        __m256i a0[NT], a1[NT], a2[NT], a3[NT];
        for (int t = 0; t < NT; ++t) {
            a0[t] = _mm256_setzero_si256();
            if constexpr (R > 1) a1[t] = _mm256_setzero_si256();
            if constexpr (R > 2) { a2[t] = _mm256_setzero_si256(); a3[t] = _mm256_setzero_si256(); }
        }

        for (int H = 0; H < 8; ++H) {
            const int qoff = 8 + 16 * H;
            const int yoff = 32 * H;
            if constexpr (NT <= 3) {
                __m256i yv[NT];
                yv[0] = _mm256_loadu_si256((const __m256i*) (y[0][i].qs + yoff));
                if constexpr (NT > 1) yv[1] = _mm256_loadu_si256((const __m256i*) (y[1][i].qs + yoff));
                if constexpr (NT > 2) yv[2] = _mm256_loadu_si256((const __m256i*) (y[2][i].qs + yoff));
                iq4xs_half_y<NT>(r0 + boff + qoff, s0[H], abs_vals, sgn_vals, m4b, nibble, yv, a0);
                if constexpr (R > 1) iq4xs_half_y<NT>(r1 + boff + qoff, s1[H], abs_vals, sgn_vals, m4b, nibble, yv, a1);
                if constexpr (R > 2) {
                    iq4xs_half_y<NT>(r2 + boff + qoff, s2[H], abs_vals, sgn_vals, m4b, nibble, yv, a2);
                    iq4xs_half_y<NT>(r3 + boff + qoff, s3[H], abs_vals, sgn_vals, m4b, nibble, yv, a3);
                }
            } else {
                iq4xs_half_load<NT>(r0 + boff + qoff, s0[H], abs_vals, sgn_vals, m4b, nibble, y, i, yoff, a0);
                if constexpr (R > 1) iq4xs_half_load<NT>(r1 + boff + qoff, s1[H], abs_vals, sgn_vals, m4b, nibble, y, i, yoff, a1);
                if constexpr (R > 2) {
                    iq4xs_half_load<NT>(r2 + boff + qoff, s2[H], abs_vals, sgn_vals, m4b, nibble, y, i, yoff, a2);
                    iq4xs_half_load<NT>(r3 + boff + qoff, s3[H], abs_vals, sgn_vals, m4b, nibble, y, i, yoff, a3);
                }
            }
        }

        const float dx0 = h2f(u16(r0 + boff));
        for (int t = 0; t < NT; ++t)
            f0[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx0 * y[t][i].d), _mm256_cvtepi32_ps(a0[t]), f0[t]);
        if constexpr (R > 1) {
            const float dx1 = h2f(u16(r1 + boff));
            for (int t = 0; t < NT; ++t)
                f1[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx1 * y[t][i].d), _mm256_cvtepi32_ps(a1[t]), f1[t]);
        }
        if constexpr (R > 2) {
            const float dx2 = h2f(u16(r2 + boff)), dx3 = h2f(u16(r3 + boff));
            for (int t = 0; t < NT; ++t) {
                const float yd = y[t][i].d;
                f2[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx2 * yd), _mm256_cvtepi32_ps(a2[t]), f2[t]);
                f3[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx3 * yd), _mm256_cvtepi32_ps(a3[t]), f3[t]);
            }
        }
    }

    for (int t = 0; t < NT; ++t) {
        out[t][r] = row_sum<Exact>(f0[t], 1.f);
        if constexpr (R > 1) out[t][r + 1] = row_sum<Exact>(f1[t], 1.f);
        if constexpr (R > 2) { out[t][r + 2] = row_sum<Exact>(f2[t], 1.f); out[t][r + 3] = row_sum<Exact>(f3[t], 1.f); }
    }
}

template <int NT, bool Exact = false>
void iq4xs_dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out,
                    int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    constexpr int R = NT == 1 ? 4 : (NT <= 3 ? 2 : 1);
    int r = r0;
    for (; r + R <= r1; r += R) iq4xs_dot_pass<R, NT, Exact>(w, row_bytes, nb, y, out, r);
    if constexpr (R > 1) {
        for (; r < r1; ++r) iq4xs_dot_pass<1, NT, Exact>(w, row_bytes, nb, y, out, r);
    }
}

template <int NT, bool Exact = false>
void iq4xs_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   float* const* ff, int r0, int r1, float sg = 1.f, float su = 1.f, bool scaled = false, float limit = 0.f) {
    if constexpr (NT <= 4) {
        const block_q8_K* y[NT];
        for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
        const int nb = n / QK_K;
        constexpr int R = NT <= 2 ? 2 : 1;
        int r = r0;
        for (; r + R <= r1; r += R) iq4xs_gu_pass<R, NT, Exact>(blob, gu_row, up_off, nb, y, ff, r, sg, su, scaled, limit);
        if constexpr (R > 1) {
            for (; r < r1; ++r) iq4xs_gu_pass<1, NT, Exact>(blob, gu_row, up_off, nb, y, ff, r, sg, su, scaled, limit);
        }
    } else {
        constexpr int kTile = 16;
        float ub[NT][kTile];
        float* up[NT];
        for (int t = 0; t < NT; ++t) up[t] = ub[t];
        for (int a = r0; a < r1; a += kTile) {
            const int b = a + kTile < r1 ? a + kTile : r1;
            iq4xs_dot_rows<NT, Exact>(blob, gu_row, n, act, ff, a, b);
            iq4xs_dot_rows<NT, Exact>(blob + up_off + (size_t) a * gu_row, gu_row, n, act, up, 0, b - a);
            for (int t = 0; t < NT; ++t)
                for (int r = a; r < b; ++r) ff[t][r] = gu_value<Exact>(ff[t][r], ub[t][r - a], sg, su, scaled, limit);
        }
    }
}

alignas(32) constexpr uint8_t k_iq3xxs_bsel[32] = {
    1, 2, 4, 8, 16, 32, 64, 0x80, 1, 2, 4, 8, 16, 32, 64, 0x80,
    1, 2, 4, 8, 16, 32, 64, 0x80, 1, 2, 4, 8, 16, 32, 64, 0x80
};
alignas(32) constexpr uint8_t k_iq3xxs_bhelp[32] = {
    0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80,
    0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
    0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80,
    0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00
};
alignas(32) constexpr char k_iq3xxs_shuf[4][32] = {
    { 0,  0,  0,  0,  0,  0,  0,  0,  1,  1,  1,  1,  1,  1,  1,  1,
      2,  2,  2,  2,  2,  2,  2,  2,  3,  3,  3,  3,  3,  3,  3,  3},
    { 4,  4,  4,  4,  4,  4,  4,  4,  5,  5,  5,  5,  5,  5,  5,  5,
      6,  6,  6,  6,  6,  6,  6,  6,  7,  7,  7,  7,  7,  7,  7,  7},
    { 8,  8,  8,  8,  8,  8,  8,  8,  9,  9,  9,  9,  9,  9,  9,  9,
     10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11},
    {12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
     14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15}
};

inline __m128i iq3xxs_grid4(const uint32_t* grid, const uint8_t* q) {
    __m128i v = _mm_cvtsi32_si128((int) grid[q[0]]);
    v = _mm_insert_epi32(v, (int) grid[q[1]], 1);
    v = _mm_insert_epi32(v, (int) grid[q[2]], 2);
    v = _mm_insert_epi32(v, (int) grid[q[3]], 3);
    return v;
}

inline __m256i iq3xxs_grid8(const uint32_t* grid, const uint8_t* q) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(iq3xxs_grid4(grid, q)),
                                   iq3xxs_grid4(grid, q + 4), 1);
}

inline __m256i iq3xxs_unpack_block(const uint8_t* blk, __m256i bhelp, int32_t* scl) {
    const __m256i sw = _mm256_loadu_si256((const __m256i*) (blk + 66));
    _mm256_store_si256((__m256i*) scl, _mm256_or_si256(_mm256_srli_epi32(sw, 27), _mm256_set1_epi32(1)));
    const __m256i lo = _mm256_blend_epi16(sw, _mm256_slli_epi32(sw, 2), 0xAA);
    const __m256i p7 = _mm256_or_si256(_mm256_and_si256(lo, _mm256_set1_epi16(0x007F)),
                                       _mm256_and_si256(_mm256_slli_epi16(lo, 1), _mm256_set1_epi16(0x7F00)));
    const __m256i x4 = _mm256_and_si256(_mm256_xor_si256(p7, _mm256_srli_epi16(p7, 4)), _mm256_set1_epi8(0x0F));
    return _mm256_or_si256(p7, _mm256_shuffle_epi8(bhelp, x4));
}

template <int NT>
inline void iq3xxs_half_y(const uint32_t* grid, const uint8_t* q, __m256i fsb_half, __m256i shuf,
                          __m256i bsel, __m256i one8, int32_t sc_s, const __m256i* yv, __m256i* acci) {
    const __m256i g = iq3xxs_grid8(grid, q);
    const __m256i sb = _mm256_shuffle_epi8(fsb_half, shuf);
    const __m256i sgn = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, bsel), bsel), one8);
    const __m256i sc = _mm256_set1_epi16((short) sc_s);
    acci[0] = iq_acc(acci[0], _mm256_maddubs_epi16(g, _mm256_sign_epi8(yv[0], sgn)), sc);
    if constexpr (NT > 1) acci[1] = iq_acc(acci[1], _mm256_maddubs_epi16(g, _mm256_sign_epi8(yv[1], sgn)), sc);
    if constexpr (NT > 2) acci[2] = iq_acc(acci[2], _mm256_maddubs_epi16(g, _mm256_sign_epi8(yv[2], sgn)), sc);
    if constexpr (NT > 3) acci[3] = iq_acc(acci[3], _mm256_maddubs_epi16(g, _mm256_sign_epi8(yv[3], sgn)), sc);
}

template <int NT>
inline void iq3xxs_half_load(const uint32_t* grid, const uint8_t* q, __m256i fsb_half, __m256i shuf,
                             __m256i bsel, __m256i one8, int32_t sc_s, const block_q8_K* const* y, int i,
                             int yoff, __m256i* acci) {
    const __m256i g = iq3xxs_grid8(grid, q);
    const __m256i sb = _mm256_shuffle_epi8(fsb_half, shuf);
    const __m256i sgn = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, bsel), bsel), one8);
    const __m256i sc = _mm256_set1_epi16((short) sc_s);
    for (int t = 0; t < NT; ++t)
        acci[t] = iq_acc(acci[t], _mm256_maddubs_epi16(g, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (y[t][i].qs + yoff)), sgn)), sc);
}

template <int R, int NT, bool Exact = false>
inline void iq3xxs_gu_pass(const uint8_t* blob, size_t gu_row, size_t up_off, int nb, const block_q8_K* const* y,
                           float* const* ff, int r, float sg = 1.f, float su = 1.f, bool scaled = false, float limit = 0.f) {
    const uint32_t* const grid = iq3xxs_grid;
    const __m256i bsel = _mm256_load_si256((const __m256i*) k_iq3xxs_bsel);
    const __m256i bhelp = _mm256_load_si256((const __m256i*) k_iq3xxs_bhelp);
    const __m256i one8 = _mm256_set1_epi8(1);
    const float kd = Exact ? 1.f : Fmt32<18>::K;   // the format's factor on each block's scale, or after the row's sum

    const uint8_t* g0 = blob + (size_t) r * gu_row;
    const uint8_t* u0 = g0 + up_off;
    const uint8_t* g1 = g0 + gu_row;
    const uint8_t* u1 = u0 + gu_row;

    __m256 fg0[NT], fu0[NT], fg1[NT], fu1[NT];
    for (int t = 0; t < NT; ++t) {
        fg0[t] = fu0[t] = _mm256_setzero_ps();
        if constexpr (R == 2) fg1[t] = fu1[t] = _mm256_setzero_ps();
    }

    for (int i = 0; i < nb; ++i) {
        const size_t boff = (size_t) i * Fmt32<18>::bytes;
        rows_ahead(g0 + boff + prefetch_ahead);
        rows_ahead(u0 + boff + prefetch_ahead);
        alignas(32) int32_t sg0[8], su0[8], sg1[8], su1[8];
        const __m256i fg_0 = iq3xxs_unpack_block(g0 + boff, bhelp, sg0);
        const __m256i fu_0 = iq3xxs_unpack_block(u0 + boff, bhelp, su0);
        __m256i fg_1 = _mm256_setzero_si256(), fu_1 = _mm256_setzero_si256();
        if constexpr (R == 2) {
            rows_ahead(g1 + boff + prefetch_ahead);
            rows_ahead(u1 + boff + prefetch_ahead);
            fg_1 = iq3xxs_unpack_block(g1 + boff, bhelp, sg1);
            fu_1 = iq3xxs_unpack_block(u1 + boff, bhelp, su1);
        }

        if constexpr (R == 1 && NT >= 3) {
            __m256i ag0[NT], au0[NT];
            for (int t = 0; t < NT; ++t) ag0[t] = au0[t] = _mm256_setzero_si256();
            for (int half4 = 0; half4 < 2; ++half4) {
                const __m256i fg0_h = half4 == 0 ? _mm256_broadcastsi128_si256(_mm256_castsi256_si128(fg_0))
                                                 : _mm256_permute2x128_si256(fg_0, fg_0, 0x11);
                for (int sub = 0; sub < 4; ++sub) {
                    const int H = 4 * half4 + sub;
                    const __m256i shuf = _mm256_load_si256((const __m256i*) k_iq3xxs_shuf[sub]);
                    iq3xxs_half_load<NT>(grid, g0 + boff + 2 + 8 * H, fg0_h, shuf, bsel, one8, sg0[H], y, i, 32 * H, ag0);
                }
            }
            const float dxg0 = h2f(u16(g0 + boff)) * kd;
            for (int t = 0; t < NT; ++t)
                fg0[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxg0 * y[t][i].d), _mm256_cvtepi32_ps(ag0[t]), fg0[t]);

            for (int half4 = 0; half4 < 2; ++half4) {
                const __m256i fu0_h = half4 == 0 ? _mm256_broadcastsi128_si256(_mm256_castsi256_si128(fu_0))
                                                 : _mm256_permute2x128_si256(fu_0, fu_0, 0x11);
                for (int sub = 0; sub < 4; ++sub) {
                    const int H = 4 * half4 + sub;
                    const __m256i shuf = _mm256_load_si256((const __m256i*) k_iq3xxs_shuf[sub]);
                    iq3xxs_half_load<NT>(grid, u0 + boff + 2 + 8 * H, fu0_h, shuf, bsel, one8, su0[H], y, i, 32 * H, au0);
                }
            }
            const float dxu0 = h2f(u16(u0 + boff)) * kd;
            for (int t = 0; t < NT; ++t)
                fu0[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxu0 * y[t][i].d), _mm256_cvtepi32_ps(au0[t]), fu0[t]);
        } else {
            __m256i ag0[NT], au0[NT], ag1[NT], au1[NT];
            for (int t = 0; t < NT; ++t) {
                ag0[t] = au0[t] = _mm256_setzero_si256();
                if constexpr (R == 2) ag1[t] = au1[t] = _mm256_setzero_si256();
            }

            for (int half4 = 0; half4 < 2; ++half4) {
                const __m256i fg0_h = half4 == 0 ? _mm256_broadcastsi128_si256(_mm256_castsi256_si128(fg_0))
                                                 : _mm256_permute2x128_si256(fg_0, fg_0, 0x11);
                const __m256i fu0_h = half4 == 0 ? _mm256_broadcastsi128_si256(_mm256_castsi256_si128(fu_0))
                                                 : _mm256_permute2x128_si256(fu_0, fu_0, 0x11);
                const __m256i fg1_h = R == 2 ? (half4 == 0 ? _mm256_broadcastsi128_si256(_mm256_castsi256_si128(fg_1))
                                                           : _mm256_permute2x128_si256(fg_1, fg_1, 0x11))
                                             : _mm256_setzero_si256();
                const __m256i fu1_h = R == 2 ? (half4 == 0 ? _mm256_broadcastsi128_si256(_mm256_castsi256_si128(fu_1))
                                                           : _mm256_permute2x128_si256(fu_1, fu_1, 0x11))
                                             : _mm256_setzero_si256();
                for (int sub = 0; sub < 4; ++sub) {
                    const int H = 4 * half4 + sub;
                    const int qoff = 2 + 8 * H;
                    const int yoff = 32 * H;
                    const __m256i shuf = _mm256_load_si256((const __m256i*) k_iq3xxs_shuf[sub]);
                    if constexpr (NT <= 2) {
                        __m256i yv[NT];
                        yv[0] = _mm256_loadu_si256((const __m256i*) (y[0][i].qs + yoff));
                        if constexpr (NT > 1) yv[1] = _mm256_loadu_si256((const __m256i*) (y[1][i].qs + yoff));
                        iq3xxs_half_y<NT>(grid, g0 + boff + qoff, fg0_h, shuf, bsel, one8, sg0[H], yv, ag0);
                        iq3xxs_half_y<NT>(grid, u0 + boff + qoff, fu0_h, shuf, bsel, one8, su0[H], yv, au0);
                        if constexpr (R == 2) {
                            iq3xxs_half_y<NT>(grid, g1 + boff + qoff, fg1_h, shuf, bsel, one8, sg1[H], yv, ag1);
                            iq3xxs_half_y<NT>(grid, u1 + boff + qoff, fu1_h, shuf, bsel, one8, su1[H], yv, au1);
                        }
                    } else {
                        iq3xxs_half_load<NT>(grid, g0 + boff + qoff, fg0_h, shuf, bsel, one8, sg0[H], y, i, yoff, ag0);
                        iq3xxs_half_load<NT>(grid, u0 + boff + qoff, fu0_h, shuf, bsel, one8, su0[H], y, i, yoff, au0);
                        if constexpr (R == 2) {
                            iq3xxs_half_load<NT>(grid, g1 + boff + qoff, fg1_h, shuf, bsel, one8, sg1[H], y, i, yoff, ag1);
                            iq3xxs_half_load<NT>(grid, u1 + boff + qoff, fu1_h, shuf, bsel, one8, su1[H], y, i, yoff, au1);
                        }
                    }
                }
            }

            const float dxg0 = h2f(u16(g0 + boff)) * kd;
            const float dxu0 = h2f(u16(u0 + boff)) * kd;
            for (int t = 0; t < NT; ++t) {
                const float yd = y[t][i].d;
                fg0[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxg0 * yd), _mm256_cvtepi32_ps(ag0[t]), fg0[t]);
                fu0[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxu0 * yd), _mm256_cvtepi32_ps(au0[t]), fu0[t]);
            }
            if constexpr (R == 2) {
                const float dxg1 = h2f(u16(g1 + boff)) * kd;
                const float dxu1 = h2f(u16(u1 + boff)) * kd;
                for (int t = 0; t < NT; ++t) {
                    const float yd = y[t][i].d;
                    fg1[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxg1 * yd), _mm256_cvtepi32_ps(ag1[t]), fg1[t]);
                    fu1[t] = _mm256_fmadd_ps(_mm256_set1_ps(dxu1 * yd), _mm256_cvtepi32_ps(au1[t]), fu1[t]);
                }
            }
        }
    }

    constexpr float K = Fmt32<18>::K;
    for (int t = 0; t < NT; ++t) {
        ff[t][r] = gu_value<Exact>(row_sum<Exact>(fg0[t], K), row_sum<Exact>(fu0[t], K), sg, su, scaled, limit);
        if constexpr (R == 2) ff[t][r + 1] = gu_value<Exact>(row_sum<Exact>(fg1[t], K), row_sum<Exact>(fu1[t], K), sg, su, scaled, limit);
    }
}

template <int R, int NT, bool Exact = false>
inline void iq3xxs_dot_pass(const uint8_t* w, size_t row_bytes, int nb, const block_q8_K* const* y, float* const* out,
                            int r) {
    const uint32_t* const grid = iq3xxs_grid;
    const __m256i bsel = _mm256_load_si256((const __m256i*) k_iq3xxs_bsel);
    const __m256i bhelp = _mm256_load_si256((const __m256i*) k_iq3xxs_bhelp);
    const __m256i one8 = _mm256_set1_epi8(1);
    const float kd = Exact ? 1.f : Fmt32<18>::K;

    const uint8_t* r0 = w + (size_t) r * row_bytes;
    const uint8_t* r1 = r0 + row_bytes;
    const uint8_t* r2 = r1 + row_bytes;
    const uint8_t* r3 = r2 + row_bytes;

    __m256 f0[NT], f1[NT], f2[NT], f3[NT];
    for (int t = 0; t < NT; ++t) {
        f0[t] = _mm256_setzero_ps();
        if constexpr (R > 1) f1[t] = _mm256_setzero_ps();
        if constexpr (R > 2) { f2[t] = _mm256_setzero_ps(); f3[t] = _mm256_setzero_ps(); }
    }

    for (int i = 0; i < nb; ++i) {
        const size_t boff = (size_t) i * Fmt32<18>::bytes;
        alignas(32) int32_t s0[8], s1[8], s2[8], s3[8];
        rows_ahead(r0 + boff + prefetch_ahead);
        const __m256i f_0 = iq3xxs_unpack_block(r0 + boff, bhelp, s0);
        __m256i f_1 = _mm256_setzero_si256(), f_2 = _mm256_setzero_si256(), f_3 = _mm256_setzero_si256();
        if constexpr (R > 1) { rows_ahead(r1 + boff + prefetch_ahead); f_1 = iq3xxs_unpack_block(r1 + boff, bhelp, s1); }
        if constexpr (R > 2) {
            rows_ahead(r2 + boff + prefetch_ahead); f_2 = iq3xxs_unpack_block(r2 + boff, bhelp, s2);
            rows_ahead(r3 + boff + prefetch_ahead); f_3 = iq3xxs_unpack_block(r3 + boff, bhelp, s3);
        }

        __m256i a0[NT], a1[NT], a2[NT], a3[NT];
        for (int t = 0; t < NT; ++t) {
            a0[t] = _mm256_setzero_si256();
            if constexpr (R > 1) a1[t] = _mm256_setzero_si256();
            if constexpr (R > 2) { a2[t] = _mm256_setzero_si256(); a3[t] = _mm256_setzero_si256(); }
        }

        for (int half4 = 0; half4 < 2; ++half4) {
            const __m256i f0_h = half4 == 0 ? _mm256_broadcastsi128_si256(_mm256_castsi256_si128(f_0))
                                            : _mm256_permute2x128_si256(f_0, f_0, 0x11);
            const __m256i f1_h = R > 1 ? (half4 == 0 ? _mm256_broadcastsi128_si256(_mm256_castsi256_si128(f_1))
                                                     : _mm256_permute2x128_si256(f_1, f_1, 0x11))
                                       : _mm256_setzero_si256();
            const __m256i f2_h = R > 2 ? (half4 == 0 ? _mm256_broadcastsi128_si256(_mm256_castsi256_si128(f_2))
                                                     : _mm256_permute2x128_si256(f_2, f_2, 0x11))
                                       : _mm256_setzero_si256();
            const __m256i f3_h = R > 2 ? (half4 == 0 ? _mm256_broadcastsi128_si256(_mm256_castsi256_si128(f_3))
                                                     : _mm256_permute2x128_si256(f_3, f_3, 0x11))
                                       : _mm256_setzero_si256();
            for (int sub = 0; sub < 4; ++sub) {
                const int H = 4 * half4 + sub;
                const int qoff = 2 + 8 * H;
                const int yoff = 32 * H;
                const __m256i shuf = _mm256_load_si256((const __m256i*) k_iq3xxs_shuf[sub]);
                if constexpr (NT <= 3) {
                    __m256i yv[NT];
                    yv[0] = _mm256_loadu_si256((const __m256i*) (y[0][i].qs + yoff));
                    if constexpr (NT > 1) yv[1] = _mm256_loadu_si256((const __m256i*) (y[1][i].qs + yoff));
                    if constexpr (NT > 2) yv[2] = _mm256_loadu_si256((const __m256i*) (y[2][i].qs + yoff));
                    iq3xxs_half_y<NT>(grid, r0 + boff + qoff, f0_h, shuf, bsel, one8, s0[H], yv, a0);
                    if constexpr (R > 1) iq3xxs_half_y<NT>(grid, r1 + boff + qoff, f1_h, shuf, bsel, one8, s1[H], yv, a1);
                    if constexpr (R > 2) {
                        iq3xxs_half_y<NT>(grid, r2 + boff + qoff, f2_h, shuf, bsel, one8, s2[H], yv, a2);
                        iq3xxs_half_y<NT>(grid, r3 + boff + qoff, f3_h, shuf, bsel, one8, s3[H], yv, a3);
                    }
                } else {
                    iq3xxs_half_load<NT>(grid, r0 + boff + qoff, f0_h, shuf, bsel, one8, s0[H], y, i, yoff, a0);
                    if constexpr (R > 1) iq3xxs_half_load<NT>(grid, r1 + boff + qoff, f1_h, shuf, bsel, one8, s1[H], y, i, yoff, a1);
                    if constexpr (R > 2) {
                        iq3xxs_half_load<NT>(grid, r2 + boff + qoff, f2_h, shuf, bsel, one8, s2[H], y, i, yoff, a2);
                        iq3xxs_half_load<NT>(grid, r3 + boff + qoff, f3_h, shuf, bsel, one8, s3[H], y, i, yoff, a3);
                    }
                }
            }
        }

        const float dx0 = h2f(u16(r0 + boff)) * kd;
        for (int t = 0; t < NT; ++t)
            f0[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx0 * y[t][i].d), _mm256_cvtepi32_ps(a0[t]), f0[t]);
        if constexpr (R > 1) {
            const float dx1 = h2f(u16(r1 + boff)) * kd;
            for (int t = 0; t < NT; ++t)
                f1[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx1 * y[t][i].d), _mm256_cvtepi32_ps(a1[t]), f1[t]);
        }
        if constexpr (R > 2) {
            const float dx2 = h2f(u16(r2 + boff)) * kd;
            const float dx3 = h2f(u16(r3 + boff)) * kd;
            for (int t = 0; t < NT; ++t) {
                const float yd = y[t][i].d;
                f2[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx2 * yd), _mm256_cvtepi32_ps(a2[t]), f2[t]);
                f3[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx3 * yd), _mm256_cvtepi32_ps(a3[t]), f3[t]);
            }
        }
    }

    constexpr float K = Fmt32<18>::K;
    for (int t = 0; t < NT; ++t) {
        out[t][r] = row_sum<Exact>(f0[t], K);
        if constexpr (R > 1) out[t][r + 1] = row_sum<Exact>(f1[t], K);
        if constexpr (R > 2) { out[t][r + 2] = row_sum<Exact>(f2[t], K); out[t][r + 3] = row_sum<Exact>(f3[t], K); }
    }
}

template <int NT, bool Exact = false>
void iq3xxs_dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out,
                     int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    constexpr int R = NT == 1 ? 4 : (NT <= 3 ? 2 : 1);
    int r = r0;
    for (; r + R <= r1; r += R) iq3xxs_dot_pass<R, NT, Exact>(w, row_bytes, nb, y, out, r);
    if constexpr (R > 1) {
        for (; r < r1; ++r) iq3xxs_dot_pass<1, NT, Exact>(w, row_bytes, nb, y, out, r);
    }
}

template <int NT, bool Exact = false>
void iq3xxs_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                    float* const* ff, int r0, int r1, float sg = 1.f, float su = 1.f, bool scaled = false, float limit = 0.f) {
    if constexpr (NT <= 2) {
        const block_q8_K* y[NT];
        for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
        const int nb = n / QK_K;
        constexpr int R = 2;
        int r = r0;
        for (; r + R <= r1; r += R) iq3xxs_gu_pass<R, NT, Exact>(blob, gu_row, up_off, nb, y, ff, r, sg, su, scaled, limit);
        for (; r < r1; ++r) iq3xxs_gu_pass<1, NT, Exact>(blob, gu_row, up_off, nb, y, ff, r, sg, su, scaled, limit);
    } else {
        constexpr int kTile = 16;
        float ub[NT][kTile];
        float* up[NT];
        for (int t = 0; t < NT; ++t) up[t] = ub[t];
        for (int a = r0; a < r1; a += kTile) {
            const int b = a + kTile < r1 ? a + kTile : r1;
            iq3xxs_dot_rows<NT, Exact>(blob, gu_row, n, act, ff, a, b);
            iq3xxs_dot_rows<NT, Exact>(blob + up_off + (size_t) a * gu_row, gu_row, n, act, up, 0, b - a);
            for (int t = 0; t < NT; ++t)
                for (int r = a; r < b; ++r) ff[t][r] = gu_value<Exact>(ff[t][r], ub[t][r - a], sg, su, scaled, limit);
        }
    }
}

template <int TY, int NT, int M>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff,
             int r0, int r1) {
    if constexpr (TY == 23 && NT <= 8) {
        iq4xs_gu_rows<NT>(blob, gu_row, up_off, n, act, ff, r0, r1);
    } else if constexpr (TY == 18 && M == 0 && NT <= 8) {
        iq3xxs_gu_rows<NT>(blob, gu_row, up_off, n, act, ff, r0, r1);
    } else {
        const block_q8_K* y[NT];
        for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
        const int nb = n / QK_K;
        float g[NT], u[NT];
        for (int r = r0; r < r1; ++r) {
            if constexpr (M == 0 && TY != 17 && (TY != 18 ? NT <= 4 : NT <= 2)) {
                row_dot_gu<TY, NT>(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row, nb, y, g, u);
            } else {
                row_dot_any<TY, NT, M>(blob + (size_t) r * gu_row, nb, y, g);
                row_dot_any<TY, NT, M>(blob + up_off + (size_t) r * gu_row, nb, y, u);
            }
            for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

template <int TY, int NT, int M, bool Exact = false>
void dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    if constexpr (TY == 23 && NT <= 8) {
        iq4xs_dot_rows<NT, Exact>(w, row_bytes, n, act, out, r0, r1);
    } else if constexpr (TY == 18 && M == 0 && NT <= 8) {
        iq3xxs_dot_rows<NT, Exact>(w, row_bytes, n, act, out, r0, r1);
    } else {
        const block_q8_K* y[NT];
        for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
        float res[NT];
        for (int r = r0; r < r1; ++r) {
            row_dot_any<TY, NT, M, Exact>(w + (size_t) r * row_bytes, n / QK_K, y, res);
            for (int t = 0; t < NT; ++t) out[t][r] = res[t];
        }
    }
}

template <int TY, int M>
void gu_rows_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    // Eight tokens a pass decode each weight block once for all of them (a window's tokens, or a prompt's, on the
    // pool's eight-token jobs); a narrower tile decodes it again for the next tokens.
    for (int t0 = 0; t0 < nt;) {
        const int k = nt - t0 < 8 ? nt - t0 : 8;
        switch (k) {
            case 1: gu_rows<TY, 1, M>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 2: gu_rows<TY, 2, M>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 3: gu_rows<TY, 3, M>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 4: gu_rows<TY, 4, M>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 5: gu_rows<TY, 5, M>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 6: gu_rows<TY, 6, M>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 7: gu_rows<TY, 7, M>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 8: gu_rows<TY, 8, M>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            default: break;
        }
        t0 += k;
    }
}

// The exact gate/up rows of IQ3_XXS and IQ4_XS for a layer with optional per-expert `sg`/`su` scales and SwiGLU `limit`
// (0: none), four tokens at a time.
template <int TY>
void gu_rows_exact_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, bool scaled,
                      float limit, const void* const* act, float* const* ff, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int k = nt - t0 < 8 ? nt - t0 : 8;
        if constexpr (TY == 23) {
            switch (k) {
                case 1: iq4xs_gu_rows<1, true>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1, sg, su, scaled, limit); break;
                case 2: iq4xs_gu_rows<2, true>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1, sg, su, scaled, limit); break;
                case 3: iq4xs_gu_rows<3, true>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1, sg, su, scaled, limit); break;
                case 4: iq4xs_gu_rows<4, true>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1, sg, su, scaled, limit); break;
                case 5: iq4xs_gu_rows<5, true>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1, sg, su, scaled, limit); break;
                case 6: iq4xs_gu_rows<6, true>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1, sg, su, scaled, limit); break;
                case 7: iq4xs_gu_rows<7, true>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1, sg, su, scaled, limit); break;
                default: iq4xs_gu_rows<8, true>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1, sg, su, scaled, limit); break;
            }
        } else {
            switch (k) {
                case 1: iq3xxs_gu_rows<1, true>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1, sg, su, scaled, limit); break;
                case 2: iq3xxs_gu_rows<2, true>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1, sg, su, scaled, limit); break;
                case 3: iq3xxs_gu_rows<3, true>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1, sg, su, scaled, limit); break;
                case 4: iq3xxs_gu_rows<4, true>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1, sg, su, scaled, limit); break;
                case 5: iq3xxs_gu_rows<5, true>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1, sg, su, scaled, limit); break;
                case 6: iq3xxs_gu_rows<6, true>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1, sg, su, scaled, limit); break;
                case 7: iq3xxs_gu_rows<7, true>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1, sg, su, scaled, limit); break;
                default: iq3xxs_gu_rows<8, true>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1, sg, su, scaled, limit); break;
            }
        }
    }
}

template <int TY, int M, bool Exact = false>
void dot_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
                 int r1) {
    if (nt <= 0 || r0 >= r1) return;
    // Gathered M == 1 rows keep two int32 accumulators per token (acc[NT][2]), so keep them <= 4 tokens;
    // tiled 256-bit formats (IQ4_XS, IQ3_XXS) take up to 8 tokens per row tile, other single-accumulator formats up to 6.
    constexpr bool kCap4 = (M == 1);
    constexpr bool kCap8 = (TY == 23) || (TY == 18 && M == 0);
    for (int t0 = 0; t0 < nt;) {
        const int rem = nt - t0;
        const int k = kCap4 ? (rem < 4 ? rem : 4) : kCap8 ? (rem < 8 ? rem : 8) : (rem >= 7 ? 4 : rem);
        switch (k) {
            case 1: dot_rows<TY, 1, M, Exact>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 2: dot_rows<TY, 2, M, Exact>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 3: dot_rows<TY, 3, M, Exact>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 4: dot_rows<TY, 4, M, Exact>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 5:
                if constexpr (!kCap4) dot_rows<TY, 5, M, Exact>(w, row_bytes, n, act + t0, out + t0, r0, r1);
                break;
            case 6:
                if constexpr (!kCap4) dot_rows<TY, 6, M, Exact>(w, row_bytes, n, act + t0, out + t0, r0, r1);
                break;
            case 7:
                if constexpr (kCap8) dot_rows<TY, 7, M, Exact>(w, row_bytes, n, act + t0, out + t0, r0, r1);
                break;
            case 8:
                if constexpr (kCap8) dot_rows<TY, 8, M, Exact>(w, row_bytes, n, act + t0, out + t0, r0, r1);
                break;
            default: break;
        }
        t0 += k;
    }
}

// ---- IQ4_NL (type 20): 32-value blocks of 18 bytes (f16 d + 16 nibble bytes) against Q8_0 activations.
// ggml-cpu's own AVX-2 dot (ggml_vec_dot_iq4_nl_q8_0) is single-token: every token redoes the nibble ->
// kvalues_iq4nl pshufb decode.  Here each block is decoded once for all tokens, and a pass takes several rows at once:
// the rows share the tokens' activation loads and each row sums on its own chain.  The tokens' scales are converted
// once per call.  The madd build multiplies |w| by the activation signed like w; the VNNI build takes w + 128 as the
// unsigned operand and starts each four-wise sum at -128 times the activations' four-wise sum: the same integers for
// every code the Q8_0 quantizer writes (-127..127), without the two sign steps.  The arithmetic is ggml's - only the
// order of the float additions differs, and a row adds its blocks in the same order for any pass width and any number
// of tokens.
constexpr int iq4nl_max_blocks = 64;

#if BASALT_IQ_VNNI
// kvalues_iq4nl + 128: the weights as the unsigned operand of the VNNI dot
alignas(16) constexpr uint8_t iq4nl_values[16] = {1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241};
#else
const int8_t* const iq4nl_values = kvalues_iq4nl;
#endif

// R rows from row0 against NT tokens.  `pf` walks the call's bytes `prefetch_ahead` ahead of the reads, one prefetch per
// 64-byte line.
template <int R, int NT>
inline void iq4nl_pass(const uint8_t* row0, size_t row_bytes, int nb, const block_q8_0* const* y, const float* dy,
                       const __m256i* seed, float* const* out, int r, const uint8_t*& pf) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) iq4nl_values));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);   // values 0..15 in the low lane, 16..31 high
#if !BASALT_IQ_VNNI
    (void) seed;
#endif
    __m256 acc[R][NT];
    for (int i = 0; i < R; ++i)
        for (int t = 0; t < NT; ++t) acc[i][t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        for (const uint8_t* lim = row0 + (size_t) (ib + 1) * R * sizeof(block_iq4_nl) + prefetch_ahead; pf < lim; pf += 64)
            _mm_prefetch((const char*) pf, _MM_HINT_T0);
        if constexpr (R == 1 && NT > 4) {
            const uint8_t* blk = row0 + (size_t) ib * sizeof(block_iq4_nl);
            const __m256i bits = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (blk + 2)));
            const __m256i q4 = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srlv_epi32(bits, nibble), m4b));
            const __m256 dx = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i*) blk)));
#if BASALT_IQ_VNNI
            for (int t = 0; t < NT; ++t) {
                const __m256i q8_t = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                const __m256i p = _mm256_dpbusd_avx_epi32(seed[t * iq4nl_max_blocks + ib], q4, q8_t);
                const __m256 dyv_t = _mm256_broadcast_ss(dy + t * iq4nl_max_blocks + ib);
                acc[0][t] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dyv_t), _mm256_cvtepi32_ps(p), acc[0][t]);
            }
#else
            const __m256i aq = _mm256_sign_epi8(q4, q4);
            for (int t = 0; t < NT; ++t) {
                const __m256i q8_t = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                const __m256i p = iq_dot4(aq, _mm256_sign_epi8(q8_t, q4));
                const __m256 dyv_t = _mm256_broadcast_ss(dy + t * iq4nl_max_blocks + ib);
                acc[0][t] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dyv_t), _mm256_cvtepi32_ps(p), acc[0][t]);
            }
#endif
        } else {
            __m256i q8[NT];
            __m256 dyv[NT];
            for (int t = 0; t < NT; ++t) {
                q8[t] = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                dyv[t] = _mm256_broadcast_ss(dy + t * iq4nl_max_blocks + ib);
            }
            for (int i = 0; i < R; ++i) {
                const uint8_t* blk = row0 + (size_t) i * row_bytes + (size_t) ib * sizeof(block_iq4_nl);
                const __m256i bits = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (blk + 2)));
                const __m256i q4 = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srlv_epi32(bits, nibble), m4b));
                // lane 0 of the conversion is d; the other lanes hold nibble bytes and are not used
                const __m256 dx = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i*) blk)));
#if BASALT_IQ_VNNI
                for (int t = 0; t < NT; ++t) {
                    const __m256i p = _mm256_dpbusd_avx_epi32(seed[t * iq4nl_max_blocks + ib], q4, q8[t]);
                    acc[i][t] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dyv[t]), _mm256_cvtepi32_ps(p), acc[i][t]);
                }
#else
                const __m256i aq = _mm256_sign_epi8(q4, q4);   // |w|: the unsigned operand of maddubs
                for (int t = 0; t < NT; ++t) {
                    const __m256i p = iq_dot4(aq, _mm256_sign_epi8(q8[t], q4));
                    acc[i][t] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dyv[t]), _mm256_cvtepi32_ps(p), acc[i][t]);
                }
#endif
            }
        }
    }
    for (int i = 0; i < R; ++i)
        for (int t = 0; t < NT; ++t) out[t][r + i] = hsum8(acc[i][t]);
}

// Rows [r0, r1) in passes of R; n / 32 <= iq4nl_max_blocks (iq4nl256_fits).
template <int R, int NT>
void iq4nl_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, float* const* out,
                int r0, int r1) {
    const int nb = n / QK4_NL;
    alignas(32) float dy[NT * iq4nl_max_blocks];
#if BASALT_IQ_VNNI
    __m256i seed[NT * iq4nl_max_blocks];
    const __m256i bias = _mm256_set1_epi8((char) 0x80);
#else
    const __m256i* seed = nullptr;
#endif
    for (int t = 0; t < NT; ++t)
        for (int ib = 0; ib < nb; ++ib) {
            dy[t * iq4nl_max_blocks + ib] = h2f(y[t][ib].d);
#if BASALT_IQ_VNNI
            const __m256i q8 = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
            seed[t * iq4nl_max_blocks + ib] =
                _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), bias, q8));
#endif
        }
    const uint8_t* pf = (const uint8_t*) ((uintptr_t) (w + (size_t) r0 * row_bytes + prefetch_ahead) & ~(uintptr_t) 63);
    int r = r0;
    for (; r + R <= r1; r += R) iq4nl_pass<R, NT>(w + (size_t) r * row_bytes, row_bytes, nb, y, dy, seed, out, r, pf);
    for (; r < r1; ++r) iq4nl_pass<1, NT>(w + (size_t) r * row_bytes, row_bytes, nb, y, dy, seed, out, r, pf);
}

}  // namespace

void BASALT_IQ_EXPORT(iq256_gu_rows)(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    BASALT_IQ_EXPORT(iq256_gu_rows_mode)(rows_mode(), type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void BASALT_IQ_EXPORT(iq256_gu_rows_mode)(int mode, int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                                          const void* const* act, int nt, float* const* ff, int r0, int r1) {
    const int m = (type == 18 || type == 21 || type == 22) ? mode : 0;
    switch (type * 4 + m) {
        case 16 * 4: gu_rows_nt<16, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17 * 4: gu_rows_nt<17, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18 * 4: gu_rows_nt<18, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18 * 4 + 1: gu_rows_nt<18, 1>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21 * 4: gu_rows_nt<21, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21 * 4 + 1: gu_rows_nt<21, 1>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22 * 4: gu_rows_nt<22, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22 * 4 + 1: gu_rows_nt<22, 1>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 23 * 4: gu_rows_nt<23, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

void BASALT_IQ_EXPORT(iq256_rows)(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    BASALT_IQ_EXPORT(iq256_rows_mode)(rows_mode(), type, w, row_bytes, n, act, nt, out, r0, r1);
}

void BASALT_IQ_EXPORT(iq256_rows_mode)(int mode, int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                                       int nt, float* const* out, int r0, int r1) {
    const int m = (type == 18 || type == 21 || type == 22) ? mode : 0;
    switch (type * 4 + m) {
        case 16 * 4: dot_rows_nt<16, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17 * 4: dot_rows_nt<17, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18 * 4: dot_rows_nt<18, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18 * 4 + 1: dot_rows_nt<18, 1>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21 * 4: dot_rows_nt<21, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21 * 4 + 1: dot_rows_nt<21, 1>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22 * 4: dot_rows_nt<22, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22 * 4 + 1: dot_rows_nt<22, 1>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 23 * 4: dot_rows_nt<23, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

void BASALT_IQ_EXPORT(iq_exact_256_rows)(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                                         int nt, float* const* out, int r0, int r1) {
    const int m = (type == 18 || type == 21 || type == 22) ? rows_mode() : 0;
    switch (type * 4 + m) {
        case 16 * 4: dot_rows_nt<16, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17 * 4: dot_rows_nt<17, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18 * 4: dot_rows_nt<18, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18 * 4 + 1: dot_rows_nt<18, 1, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21 * 4: dot_rows_nt<21, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21 * 4 + 1: dot_rows_nt<21, 1, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22 * 4: dot_rows_nt<22, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22 * 4 + 1: dot_rows_nt<22, 1, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 23 * 4: dot_rows_nt<23, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

void BASALT_IQ_EXPORT(iq_exact_256_limit_gu_rows)(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                                                  float sg, float su, bool scaled, float limit, const void* const* act,
                                                  int nt, float* const* ff, int r0, int r1) {
    if (type == 23) gu_rows_exact_nt<23>(nt, blob, gu_row, up_off, n, sg, su, scaled, limit, act, ff, r0, r1);
    else if (type == 18) gu_rows_exact_nt<18>(nt, blob, gu_row, up_off, n, sg, su, scaled, limit, act, ff, r0, r1);
}

void BASALT_IQ_EXPORT(iq4nl256_down_rows)(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out,
                        int r0, int r1) {
    if (nt <= 0) return;
    // the tokens' block scales are held on the stack: rows of at most iq4nl_max_blocks blocks (iq4nl256_fits)
    if (n < 0 || n % QK4_NL != 0 || n / QK4_NL > iq4nl_max_blocks) {
        basalt::log::error("basalt", "iq4nl256_down_rows: rows of %d values; at most %d, in blocks of %d", n,
                           iq4nl_max_blocks * QK4_NL, QK4_NL);
        std::exit(1);
    }
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int k = nt - t0 < 8 ? nt - t0 : 8;
        const block_q8_0* y[8];
        for (int t = 0; t < k; ++t) y[t] = (const block_q8_0*) hq[t0 + t];
        switch (k) {
            case 1: iq4nl_rows<4, 1>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 2: iq4nl_rows<2, 2>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 3: iq4nl_rows<2, 3>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 4: iq4nl_rows<1, 4>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 5: iq4nl_rows<1, 5>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 6: iq4nl_rows<1, 6>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 7: iq4nl_rows<1, 7>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 8: iq4nl_rows<1, 8>(w, row_bytes, n, y, out + t0, r0, r1); break;
            default: break;
        }
    }
}

}  // namespace basalt::kernels::cpu
