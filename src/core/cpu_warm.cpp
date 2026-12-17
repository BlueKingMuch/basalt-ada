// src/core/cpu_warm.cpp - the CPU tier's cache warm-up between two layers' expert batches. See cpu_warm.hpp.
#include "basalt/core/cpu_warm.hpp"

#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/neon.hpp"
#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace basalt::core {

namespace {

// An IEEE half from a finite float, to nearest even, and back: the q8_1 rows' scales.
uint16_t to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = (int32_t) ((x >> 23) & 0xffu) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        man |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t half = man >> shift;
        const uint32_t rest = man & ((1u << shift) - 1u), mid = 1u << (shift - 1);
        if (rest > mid || (rest == mid && (half & 1u))) ++half;
        return (uint16_t) (sign | half);
    }
    uint32_t half = ((uint32_t) exp << 10) | (man >> 13);
    const uint32_t rest = man & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (half & 1u))) ++half;   // may carry into the exponent, which is the next value
    return (uint16_t) (sign | half);
}

float from_half(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16, exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
    uint32_t x;
    if (exp == 0) {
        if (man == 0) {
            x = sign;
        } else {
            int e = -1;
            uint32_t m = man;
            do {
                ++e;
                m <<= 1;
            } while ((m & 0x400u) == 0);
            x = sign | ((uint32_t) (127 - 15 - e) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000u | (man << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

float sqrt_softplus(float logit) {
    return std::sqrt(logit > 20.0f ? logit : std::log1p(std::exp(logit)));
}

#if defined(BASALT_ARCH_X86)
// One router row on G activation rows: the row's blocks are unpacked once and the G sums stay in registers (G sums,
// two unpacked halves, the row block and its products: at most fifteen of the sixteen for G = 8).
template <int G>
BASALT_TARGET_AVX2_FMA_F16C inline void row_dot(const uint8_t* row, const float* sw, int NB, const uint8_t* x, const float* dx,
                                                float* out, size_t out_stride) {
    __m256 acc[G];
    for (int t = 0; t < G; ++t) acc[t] = _mm256_setzero_ps();
    const __m128i lo4 = _mm_set1_epi8(0x0f), off = _mm_set1_epi8(8);
    for (int b = 0; b < NB; ++b) {
        const __m128i q = _mm_loadu_si128((const __m128i*) (row + (size_t) b * 16));
        const __m256i wl = _mm256_cvtepi8_epi16(_mm_sub_epi8(_mm_and_si128(q, lo4), off));
        const __m256i wh = _mm256_cvtepi8_epi16(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), lo4), off));
        const float s = sw[b];
        for (int t = 0; t < G; ++t) {
            const uint8_t* blk = x + ((size_t) t * NB + b) * 36;   // block_q8_1: half d, half s, 32 x int8
            const __m256i v = _mm256_loadu_si256((const __m256i*) (blk + 4));
            const __m256i p = _mm256_add_epi32(_mm256_madd_epi16(wl, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v))),
                                               _mm256_madd_epi16(wh, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1))));
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(s * dx[(size_t) t * NB + b]), acc[t]);
        }
    }
    for (int t = 0; t < G; ++t) {
        __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
        v = _mm_add_ps(v, _mm_movehl_ps(v, v));
        v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
        out[(size_t) t * out_stride] = _mm_cvtss_f32(v);
    }
}

// One 32-value block as q8_1: the reference's arithmetic (nearest-even codes against the half's value), eight values
// a step.
BASALT_TARGET_AVX2_FMA_F16C void quantize_block(const float* v, uint8_t* blk) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 v0 = _mm256_loadu_ps(v), v1 = _mm256_loadu_ps(v + 8), v2 = _mm256_loadu_ps(v + 16), v3 = _mm256_loadu_ps(v + 24);
    __m256 m = _mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sign, v0), _mm256_andnot_ps(sign, v1)),
                             _mm256_max_ps(_mm256_andnot_ps(sign, v2), _mm256_andnot_ps(sign, v3)));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const uint16_t dh = to_half(_mm_cvtss_f32(m4) / 127.0f);
    const float d = from_half(dh), id = d > 0.0f ? 1.0f / d : 0.0f;
    const __m256 scale = _mm256_set1_ps(id);
    const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, scale)), q1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, scale));
    const __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, scale)), q3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, scale));
    // the packs interleave the 128-bit lanes: the permute puts the eight groups of four back in order
    __m256i codes = _mm256_packs_epi16(_mm256_packs_epi32(q0, q1), _mm256_packs_epi32(q2, q3));
    codes = _mm256_permutevar8x32_epi32(codes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    codes = _mm256_max_epi8(codes, _mm256_set1_epi8(-127));
    _mm256_storeu_si256((__m256i*) (blk + 4), codes);
    // the codes' sum for the block's second half
    const __m256i lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(codes)), hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(codes, 1));
    const __m256i pairs = _mm256_madd_epi16(_mm256_add_epi16(lo, hi), _mm256_set1_epi16(1));
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(pairs), _mm256_extracti128_si256(pairs, 1));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4e));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xb1));
    const uint16_t sh = to_half(d * (float) _mm_cvtsi128_si32(s4));
    std::memcpy(blk, &dh, 2);
    std::memcpy(blk + 2, &sh, 2);
}

BASALT_TARGET_AVX2_FMA_F16C void block_scales(const uint8_t* xq, int rows, int NB, float* dx) {
    for (int t = 0; t < rows; ++t)
        for (int b = 0; b < NB; ++b) {
            uint16_t dh;
            std::memcpy(&dh, xq + ((size_t) t * NB + b) * 36, 2);
            dx[(size_t) t * NB + b] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(dh)));
        }
}
#endif

}  // namespace

bool CpuWarm::open(int layers, int experts, int embd, int top_k, int rows, int blobs_most, int workers) {
    if (layers <= 0 || experts <= 0 || embd <= 0 || embd % 32 != 0 || top_k <= 0 || rows <= 0 || blobs_most <= 0 || workers <= 0)
        return false;
    n_layers = layers;
    n_expert = experts;
    n_embd = embd;
    k = top_k;
    max_rows = rows;
    max_blobs = blobs_most;
    const size_t NB = (size_t) embd / 32;
    rq.assign((size_t) layers * experts * (embd / 2), 0);
    rs.assign((size_t) layers * experts * NB, 0.0f);
    bytes.assign((size_t) layers, 0);
    down_off.assign((size_t) layers, 0);
    dx_workers = workers;
    dx.assign((size_t) workers * rows * NB, 0.0f);
    xf.reserve((size_t) rows * embd);
    xq_own.assign((size_t) rows * row_bytes(embd), 0);
    logits.assign((size_t) rows * experts, 0.0f);
    score.assign((size_t) experts, 0.0f);
    blobs.assign((size_t) blobs_most, nullptr);
    picked.assign((size_t) blobs_most, -1);
    return true;
}

void CpuWarm::quantize_router(const void* rows, bool f32, int experts, int embd, uint8_t* q4, float* s4) {
    const int NB = embd / 32;
    const float* wf = (const float*) rows;
    const uint16_t* wb = (const uint16_t*) rows;
    for (int r = 0; r < experts; ++r)
        for (int b = 0; b < NB; ++b) {
            float v[32], amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const size_t at = (size_t) r * embd + (size_t) b * 32 + i;
                if (f32) {
                    v[i] = wf[at];
                } else {
                    const uint32_t u = (uint32_t) wb[at] << 16;
                    std::memcpy(&v[i], &u, 4);
                }
                amax = std::max(amax, std::fabs(v[i]));
            }
            const size_t blk = (size_t) r * NB + b;
            const float d = amax / 7.0f;   // value i in the low nibble of byte i, value i + 16 in its high nibble, code + 8
            s4[blk] = d;
            uint8_t* out = q4 + blk * 16;
            for (int i = 0; i < 16; ++i) {
                const long c0 = d > 0.0f ? std::lrintf(v[i] / d) : 0, c1 = d > 0.0f ? std::lrintf(v[i + 16] / d) : 0;
                out[i] = (uint8_t) ((std::clamp<long>(c0, -7, 7) + 8) | ((std::clamp<long>(c1, -7, 7) + 8) << 4));
            }
        }
}

void CpuWarm::set_router(int l, const void* rows, bool f32) {
    quantize_router(rows, f32, n_expert, n_embd, rq.data() + (size_t) l * n_expert * (n_embd / 2),
                    rs.data() + (size_t) l * n_expert * (n_embd / 32));
}

void CpuWarm::set_layer(int l, size_t blob_bytes, size_t blob_down_off) {
    bytes[(size_t) l] = blob_bytes;
    down_off[(size_t) l] = blob_down_off;
}

#if defined(BASALT_ARCH_X86)
BASALT_TARGET_AVX2_FMA_F16C void CpuWarm::quantize_rows(const float* x, int rows, int embd, uint8_t* xq) {
    const int NB = embd / 32;
    for (int t = 0; t < rows; ++t)
        for (int b = 0; b < NB; ++b)
            quantize_block(x + (size_t) t * embd + (size_t) b * 32, xq + ((size_t) t * NB + b) * 36);
}
#else
void CpuWarm::quantize_rows(const float* x, int rows, int embd, uint8_t* xq) { quantize_rows_reference(x, rows, embd, xq); }
#endif

void CpuWarm::quantize_rows_reference(const float* x, int rows, int embd, uint8_t* xq) {
    const int NB = embd / 32;
    for (int t = 0; t < rows; ++t)
        for (int b = 0; b < NB; ++b) {
            const float* v = x + (size_t) t * embd + (size_t) b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
            // the scale the scoring reads back is the half's value: the codes are taken against that
            const uint16_t dh = to_half(amax / 127.0f);
            const float d = from_half(dh), id = d > 0.0f ? 1.0f / d : 0.0f;
            uint8_t* blk = xq + ((size_t) t * NB + b) * 36;
            int sum = 0;
            for (int i = 0; i < 32; ++i) {
                const int q = (int) std::clamp<long>(std::lrintf(v[i] * id), -127, 127);
                blk[4 + i] = (uint8_t) (int8_t) q;
                sum += q;
            }
            const uint16_t sh = to_half(d * (float) sum);
            std::memcpy(blk, &dh, 2);
            std::memcpy(blk + 2, &sh, 2);
        }
}

void CpuWarm::arm(int l, const uint8_t* rows_q8, int rows) {
    layer = l;
    n_tok = std::min(rows, max_rows);
    xq = rows_q8;
    xf.clear();
    arrive.store(0, std::memory_order_relaxed);
    ready.store(0, std::memory_order_relaxed);
    ranked_ns.store(0, std::memory_order_relaxed);
    armed_ns = now_ns();
    n_blobs = 0;
}

void CpuWarm::arm_rows(int l, const float* x, int rows) {
    arm(l, xq_own.data(), rows);
    xf.assign(x, x + (size_t) n_tok * n_embd);
    rows_left.store(n_tok, std::memory_order_relaxed);
}

void CpuWarm::score_rows_reference(int e0, int e1, float* out) const {
    const int NB = n_embd / 32, pt = n_tok;
    const uint8_t* R = rq.data() + (size_t) layer * n_expert * (n_embd / 2);
    const float* S = rs.data() + (size_t) layer * n_expert * NB;
    for (int e = e0; e < e1; ++e)
        for (int t = 0; t < pt; ++t) {
            float acc[8] = {};   // the eight lanes of the vector loop, summed in its order
            for (int b = 0; b < NB; ++b) {
                const uint8_t* row = R + (size_t) e * (n_embd / 2) + (size_t) b * 16;
                const uint8_t* blk = xq + ((size_t) t * NB + b) * 36;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                const float scale = S[(size_t) e * NB + b] * from_half(dh);
                const int8_t* x = (const int8_t*) (blk + 4);
                for (int j = 0; j < 8; ++j) {
                    int p = 0;
                    for (int i = 2 * j; i < 2 * j + 2; ++i)
                        p += ((int) (row[i] & 0x0f) - 8) * x[i] + ((int) (row[i] >> 4) - 8) * x[i + 16];
                    acc[j] = std::fma((float) p, scale, acc[j]);
                }
            }
            const float l0 = acc[0] + acc[4], l1 = acc[1] + acc[5], l2 = acc[2] + acc[6], l3 = acc[3] + acc[7];
            out[(size_t) t * n_expert + e] = (l0 + l2) + (l1 + l3);
        }
}

#if defined(BASALT_ARCH_X86)
BASALT_TARGET_AVX2_FMA_F16C void CpuWarm::score_rows(int e0, int e1, float* scales, const std::atomic<bool>& stop) {
    const int NB = n_embd / 32, pt = n_tok;
    const uint8_t* R = rq.data() + (size_t) layer * n_expert * (n_embd / 2);
    const float* S = rs.data() + (size_t) layer * n_expert * NB;
    block_scales(xq, pt, NB, scales);   // once per job: no conversion is left in the rows' loop, whatever the width
    for (int e = e0; e < e1; ++e) {
        if (stop.load(std::memory_order_relaxed)) return;
        const uint8_t* row = R + (size_t) e * (n_embd / 2);
        const float* sw = S + (size_t) e * NB;
        for (int t0 = 0; t0 < pt; t0 += 8) {   // eight rows' sums at a time
            const uint8_t* x = xq + (size_t) t0 * NB * 36;
            const float* dxt = scales + (size_t) t0 * NB;
            float* out = logits.data() + (size_t) t0 * n_expert + e;
            switch (std::min(8, pt - t0)) {
                case 1: row_dot<1>(row, sw, NB, x, dxt, out, (size_t) n_expert); break;
                case 2: row_dot<2>(row, sw, NB, x, dxt, out, (size_t) n_expert); break;
                case 3: row_dot<3>(row, sw, NB, x, dxt, out, (size_t) n_expert); break;
                case 4: row_dot<4>(row, sw, NB, x, dxt, out, (size_t) n_expert); break;
                case 5: row_dot<5>(row, sw, NB, x, dxt, out, (size_t) n_expert); break;
                case 6: row_dot<6>(row, sw, NB, x, dxt, out, (size_t) n_expert); break;
                case 7: row_dot<7>(row, sw, NB, x, dxt, out, (size_t) n_expert); break;
                default: row_dot<8>(row, sw, NB, x, dxt, out, (size_t) n_expert); break;
            }
        }
    }
}
#else
void CpuWarm::score_rows(int e0, int e1, float*, const std::atomic<bool>& stop) {
    const int NB = n_embd / 32, pt = n_tok;
    const uint8_t* R = rq.data() + (size_t) layer * n_expert * (n_embd / 2);
    const float* S = rs.data() + (size_t) layer * n_expert * NB;
    float out[basalt::kernels::cpu::MAXT];
    for (int e = e0; e < e1; ++e) {
        if (stop.load(std::memory_order_relaxed)) return;
        for (int t0 = 0; t0 < pt; t0 += basalt::kernels::cpu::MAXT) {   // (the dot takes MAXT rows)
            const int n = std::min(pt - t0, basalt::kernels::cpu::MAXT);
            basalt::kernels::cpu::router_q4_dot_neon(R + (size_t) e * (n_embd / 2), S + (size_t) e * NB, NB,
                                                     xq + (size_t) t0 * NB * 36, n, out);
            for (int t = 0; t < n; ++t) logits[(size_t) (t0 + t) * n_expert + e] = out[t];
        }
    }
}
#endif

// every row's top k and their weights, summed per predicted expert that no card holds; the likeliest of them
void CpuWarm::select() {
    const int NE = n_expert, K = std::min(k, NE);
    std::fill(score.begin(), score.end(), 0.0f);
    const float* add = bias.empty() ? nullptr : bias.data() + (size_t) layer * NE;
    // The gate is monotone, so without a bias the logits rank as the scores do and only the chosen need it.
    const bool ranked_by_score = gate == Gate::SqrtSoftplus && add != nullptr;
    std::vector<int>& top = top_;
    std::vector<float>& val = val_;
    top.resize((size_t) K);
    val.resize((size_t) K);
    for (int t = 0; t < n_tok; ++t) {
        const float* lg = logits.data() + (size_t) t * NE;
        int m = 0;
        for (int e = 0; e < NE; ++e) {
            const float v = ranked_by_score ? sqrt_softplus(lg[e]) + add[e] : lg[e];
            if (m == K && v <= val[(size_t) K - 1]) continue;
            int j = m < K ? m++ : K - 1;
            while (j > 0 && val[(size_t) j - 1] < v) {
                val[(size_t) j] = val[(size_t) j - 1];
                top[(size_t) j] = top[(size_t) j - 1];
                --j;
            }
            val[(size_t) j] = v;
            top[(size_t) j] = e;
        }
        float sum = 0.0f;
        if (gate == Gate::Softmax) {
            const float first = val[0];
            for (int j = 0; j < m; ++j) sum += (val[(size_t) j] = std::exp(val[(size_t) j] - first));
        } else {   // the chosen experts' unbiased scores
            for (int j = 0; j < m; ++j) {
                const float s = ranked_by_score ? val[(size_t) j] - add[top[(size_t) j]] : sqrt_softplus(val[(size_t) j]);
                sum += (val[(size_t) j] = s);
            }
        }
        for (int j = 0; j < m; ++j) {
            const int e = top[(size_t) j];
            if (src->on_gpu(layer, e)) continue;   // a card holds it
            score[(size_t) e] += val[(size_t) j] / sum;
        }
    }
    const int most = max_blobs;
    int np = 0;
    std::vector<int>& pick = top;   // (the rows' scratch is free again)
    pick.resize((size_t) most);
    for (int e = 0; e < NE; ++e) {
        const float sc = score[(size_t) e];
        if (sc <= 0.0f) continue;
        if (np == most && sc <= score[(size_t) pick[(size_t) np - 1]]) continue;
        int j = np < most ? np++ : most - 1;
        while (j > 0 && score[(size_t) pick[(size_t) j - 1]] < sc) {
            pick[(size_t) j] = pick[(size_t) j - 1];
            --j;
        }
        pick[(size_t) j] = e;
    }
    int nb = 0;
    for (int i = 0; i < np; ++i) {
        const uint8_t* b = src->host_blob(layer, pick[(size_t) i]);
        if (b == nullptr) continue;
        picked[(size_t) nb] = pick[(size_t) i];
        blobs[(size_t) nb++] = b;
    }
    n_blobs = nb;
}

void CpuWarm::job(void* ctx, int w, int W, const std::atomic<bool>& stop) {
    CpuWarm& c = *(CpuWarm*) ctx;
    if (w >= c.dx_workers) return;   // (a pool wider than the one it was opened for: its further workers stay out)
    const int width = std::min(W, c.dx_workers);
    const size_t NB = (size_t) c.n_embd / 32;
    if (!c.xf.empty()) {   // this worker's rows into blocks, then every worker's are in
        int mine = 0;
        for (int t = w; t < c.n_tok; t += width, ++mine)
            quantize_rows(c.xf.data() + (size_t) t * c.n_embd, 1, c.n_embd, c.xq_own.data() + (size_t) t * row_bytes(c.n_embd));
        if (mine) c.rows_left.fetch_sub(mine, std::memory_order_acq_rel);
        while (c.rows_left.load(std::memory_order_acquire) > 0) {
            if (stop.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
        }
    }
    c.score_rows(c.n_expert * w / width, c.n_expert * (w + 1) / width, c.dx.data() + (size_t) w * c.max_rows * NB, stop);
    if (c.arrive.fetch_add(1, std::memory_order_acq_rel) + 1 == width) {
        if (!stop.load(std::memory_order_relaxed)) c.select();
        c.ranked_ns.store(now_ns(), std::memory_order_relaxed);
        c.ready.store(1, std::memory_order_release);
    } else {
        while (c.ready.load(std::memory_order_acquire) == 0) {
            if (stop.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
        }
    }
    // each worker's share of the top ranked blobs, in descending router weight: gate/up rows first, then down rows per
    // blob, so a read cut short by the next batch has warmed the likeliest experts first
    const int nb = c.n_blobs;
    if (nb <= 0) return;
    uint64_t x = 0;
    const size_t down = c.down_off[(size_t) c.layer], bytes = c.bytes[(size_t) c.layer];
    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t* blob = c.blobs[(size_t) bi];
        if (blob == nullptr) continue;
        for (int part = 0; part < 2; ++part) {
            const size_t r0 = part == 0 ? 0 : down, r1 = part == 0 ? down : bytes;
            const size_t per = ((r1 - r0 + (size_t) width - 1) / (size_t) width + 63) & ~(size_t) 63;
            const size_t b0 = std::min(r1, r0 + per * (size_t) w), b1 = std::min(r1, b0 + per);
            for (size_t o = b0; o < b1; o += 4096) {
                if (stop.load(std::memory_order_relaxed)) { part = 2; bi = nb; break; }
                const uint8_t* p = blob + o;
                const size_t n = std::min<size_t>(4096, b1 - o);
                for (size_t q = 0; q + 8 <= n; q += 64) x += *(const volatile uint64_t*) (p + q);
            }
        }
    }
    if (x == 0x9e3779b97f4a7c15ull) c.sink.fetch_add(x, std::memory_order_relaxed);   // keeps the loads
}

}  // namespace basalt::core
