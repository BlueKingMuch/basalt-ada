// src/models/inkling2/kernels/attn_prompt.cu - Inkling 2's prompt attention: a chunk's rows against every key before them,
// flash style on the tensor cores, with each query's relative bias over the last kExtent positions and its sink.
//
// A block takes kPos positions of the chunk and one key/value head. Its rows are the group's three query heads over those
// positions, head-major: warp w owns query head w / kWarpsPerHead of the group at 16 consecutive positions. Keys stream through shared
// memory in tiles of kKeys. S = Q K^T runs on fp16 tensor cores with fp32 accumulation. The relative bias of a warp's rows
// against a tile is one more product, R (the rows' relative states) times the band of the bias table the tile's distances
// span, moved through shared memory into the scores' layout. The softmax is online in fp32 (base 2), O += P V runs on fp16
// tensor cores with fp32 accumulation, and the sink joins the denominator at the end. A key at or after the chunk's first
// position comes from the chunk's own buffer (a full layer's cache, a sliding-window layer's stage), an earlier one from
// the cache (a window ring or the full cache).
//
// A full layer's keys farther than kExtent - 1 from every row of the block (no bias, no mask) come first, in far tiles of
// kFar keys under one barrier: the next tile's rows are requested (cp.async) while the block works on the current one, E4M3,
// INT8 and 4-bit rows into each thread's own raw slots and converted to fp16 by the same thread a tile later. Each far tile
// is worked as two of the kKeys steps above, so every row's sums and their order stay those of the kKeys tiles.
//
// With qk_fp8 (E4M3 caches) a far tile's S = Q K^T runs on the E4M3 tensor cores instead (m16n8k32): the keys go into
// shared memory as they are cached, and each row's query is scaled by the power of two that brings its largest magnitude
// to at most 448 and rounded to E4M3; the scores undo the scale exactly. Its blocks start at multiples of kPos, so which
// keys a row reads this way depends on its position alone, not on where its chunk starts.
//
// With qk_int8 (INT8 caches) a far tile's S = Q K^T runs on the INT8 tensor cores (m16n8k32 with s32 sums): the keys go
// into shared memory as they are cached, and each row's query is rounded to INT8 codes with a scale a group of 64 dims,
// the groups the keys' scales have. The sums of each group are exact integers; a score is the two groups' sums times
// the query's and the key's scales. The values and every near key stay on the fp16 path. With --kv i8v4 (one scale a key
// row, in blocks of kFar positions: kernels.hpp) a query row has one scale too, a score one sum times both, and a far
// tile is one block, its scales one run; i8v4 takes its far keys this way only.
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/models/inkling2/prompt_kernels.hpp"
#include "vq4.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::inkling2 {
namespace {

constexpr int kPos = 64;                  // positions a block
constexpr int kWarpsPerHead = kPos / 16;  // 16 positions a warp
constexpr int kWarps = 3 * kWarpsPerHead;
constexpr int kThreads = kWarps * 32;
constexpr int kKeys = 32;                 // keys a tile
constexpr int kLd = kHeadDim + 8;         // padded fp16 row of a key tile (halves): ldmatrix without bank conflicts
constexpr int kBand = 96;                 // band rows: the distances a tile spans for the block (kPos + kKeys - 1)
constexpr int kBandLd = kRel + 8;         // padded band row (halves)
constexpr int kGCols = 48;                // distances a warp's rows span against a tile (16 + kKeys - 1), whole n-tiles
constexpr int kGLd = 55;                  // padded row of the exchanged bias (floats): two-way bank conflicts at most
constexpr int kFar = 2 * kKeys;           // keys a far tile
constexpr float kLog2e = 1.4426950408889634f;
static_assert(kBand >= kPos + kKeys - 1 && kGCols >= 16 + kKeys - 1 && kGCols % 8 == 0 && kGLd >= kGCols, "band sizes");

struct KvTile {
    __half k[kKeys][kLd];
    __half v[kKeys][kLd];
};
// A tile beyond the bias's reach needs neither the band nor the exchange, so the next such tile streams into the
// exchange's room while the block works on the current one.
struct Smem {
    KvTile t0;
    __half band[kBand][kBandLd];
    union {
        KvTile t1;
        float gx[kWarps][16][kGLd];
    } u;
};
static_assert(sizeof(KvTile) <= sizeof(float) * kWarps * 16 * kGLd, "the second tile fits in the exchange");

struct FarTile {
    __half k[kFar][kLd];
    __half v[kFar][kLd];
};
// The next far tile's codes as each thread requested them. An E4M3 or INT8 slot (16 bytes) holds key or value row s / 8's
// dims 8 (s % 8) .. + 7 and 64 + 8 (s % 8) .. + 7, so that 8 threads store 128 contiguous bytes of the fp16 row. A 4-bit
// value slot (48 bytes) holds half s / kFar of row s % kFar: its two scales (bytes 0 .. 3) and its 32 code bytes (16 .. 47).
// INT8 rows bring their two fp16 scales (dims 0 .. 63, 64 .. 127) as one word, behind SmemAll (kScaleBytes): sc[0] the
// keys', sc[1] the values'. Other threads read them than the ones that requested them: every thread waits for its own
// requests and a barrier follows before the tile is converted, and there are two sets, one for the even far tiles and one
// for the odd, because a tile's scales are requested while the tile before it is converted.
constexpr int kSlotsK = kFar * 8;
constexpr int kSlotsV8 = kFar * 8;
constexpr int kSlotsV4 = kFar * 2;
constexpr int kRawBytes = (kSlotsK + kSlotsV8) * 16;
static_assert(kSlotsK * 16 + kSlotsV4 * 48 <= kRawBytes, "the 4-bit slots fit");
struct FarSmem {
    FarTile t[2];
    alignas(16) uint8_t raw[kRawBytes];
};
constexpr int kScaleBytes = 2 * 2 * kFar * 4;
// qk_fp8: the keys as cached (E4M3, a row padded to kLd8 bytes for ldmatrix without bank conflicts) beside the fp16
// values, and the values' raw slots only (as above). qk_int8: the keys' cached rows whole (their two scales behind the
// codes), and each value row's scales in the padding of the fp16 row it is converted into; --kv i8v4: the codes' rows,
// and the tile's key scales in ks (a far tile is one of its blocks).
constexpr int kLd8 = kHeadDim + 16;
static_assert(kKvInt8RowBytes == kLd8, "an INT8 key row is a far tile row");
static_assert(kFar == kI8v4Block, "an i8v4 block is a far tile");
struct FarTile8 {
    uint8_t k[kFar][kLd8];
    __half v[kFar][kLd];
    __half ks[kFar];
};
struct FarSmem8 {
    FarTile8 t[2];
    alignas(16) uint8_t raw[kSlotsV8 * 16];
};
static_assert(kSlotsV4 * 48 <= kSlotsV8 * 16 && sizeof(FarSmem8) <= sizeof(Smem), "the E4M3 far tiles fit in Smem");
union SmemAll {
    Smem near;
    FarSmem far;
    FarSmem8 far8;
};

enum class KvKind { F16, Fp8, Int8, Nvfp4 };

template <KvKind K>
struct RawKvTile {
    static constexpr int kRowB = K == KvKind::Fp8 ? kHeadDim : K == KvKind::Nvfp4 ? kKvNvfp4RowBytes : kKvInt8RowBytes;
    alignas(16) uint8_t k[kKeys][kRowB];
    alignas(16) uint8_t v[kKeys][kRowB];
};

// Keep K/V ping-pong tiles separate from the relative-bias exchange so every tile (including sliding-window and near
// tiles within kExtent) overlaps its cp.async transfer with tensor-core compute.
constexpr int kFarStages = 4;
template <KvKind K>
union PipeSmem {
    struct {
        RawKvTile<K> raw[kFarStages];
        KvTile kt[2];
    } far_q;
    struct {
        RawKvTile<K> raw[2];
        KvTile kt;
        __half band[kBand][kBandLd];
        float gx[kWarps][16][kGLd];
    } near_q;
};

template <>
union PipeSmem<KvKind::F16> {
    KvTile tf[kFarStages];
    struct {
        KvTile t0;
        KvTile t1;
        __half band[kBand][kBandLd];
        float gx[kWarps][16][kGLd];
    } near;
};

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
// Two E4M3 codes as an fp16 pair (exact).
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint16_t u) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) u, __NV_E4M3);
    return (uint32_t) h.x | ((uint32_t) h.y << 16);
}

// Eight 4-bit codes (value i in bits 4 i .. 4 i + 3 of w) as fp16 (code - 8) d, d2 = d in both halves: 1024 + code is exact
// in fp16 (0x6400 | code), minus 1032 is exact, and the product is rounded once, as (float) (code - 8) * d rounded to fp16
// is (that product is exact in fp32). Values 0 .. 7 in order.
__device__ __forceinline__ uint4 v4x8_to_h(uint32_t w, uint32_t d2) {
    const __half2 bias = __halves2half2(__ushort_as_half((unsigned short) 0x6408), __ushort_as_half((unsigned short) 0x6408));
    const __half2 dd = *reinterpret_cast<const __half2*>(&d2);
    uint32_t y[4];   // y[k]: values k and k + 4
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t h = ((w >> (4 * k)) & 0x000F000Fu) | 0x64006400u;
        const __half2 x = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&h), bias), dd);
        y[k] = *reinterpret_cast<const uint32_t*>(&x);
    }
    return make_uint4(__byte_perm(y[0], y[1], 0x5410), __byte_perm(y[2], y[3], 0x5410), __byte_perm(y[0], y[1], 0x7632),
                      __byte_perm(y[2], y[3], 0x7632));
}

// Eight INT8 codes (code i in byte i of lo, 4 + i of hi) as fp16 code * scale, s2 = the fp16 scale in both halves: 1152 +
// code is exact in fp16 (0x6400 | (code ^ 0x80)), minus 1152 is exact, and the product is rounded once, as load_tile does.
__device__ __forceinline__ uint4 i8x8_to_h(uint32_t lo, uint32_t hi, uint32_t s2) {
    const __half2 bias = __half2half2(__ushort_as_half((unsigned short) 0x6480u));
    const __half2 ss = *reinterpret_cast<const __half2*>(&s2);
    const uint32_t w[2] = {lo ^ 0x80808080u, hi ^ 0x80808080u};
    uint32_t y[4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t b = __byte_perm(w[i], 0x64646464u, j ? 0x7362u : 0x5140u);
            const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b), bias), ss);
            y[2 * i + j] = *reinterpret_cast<const uint32_t*>(&v);
        }
    return make_uint4(y[0], y[1], y[2], y[3]);
}

// One tile of keys and values into shared memory: key k0 + j at row j, zero outside [lo, hi].  fp16 tiles are requested
// (cp.async, the caller commits and waits), E4M3 tiles converted and stored before the return; with V4 the values come
// from their rotated 4-bit rows (vq4.cuh), each value (code - 8) d rounded to fp16.
template <bool FP8, bool INT8, bool V4>
__device__ __forceinline__ void load_tile(const AttnPromptArgs& a, KvTile& sm, int kvh, int64_t k0, int64_t lo, int64_t hi, int tid) {
    if constexpr (!FP8 && !INT8) {
        constexpr int kPieces = kKeys * kHeadDim / 8;   // 16-byte pieces of one tile
        for (int c = tid; c < 2 * kPieces; c += kThreads) {
            const bool isv = c >= kPieces;
            const int rem = isv ? c - kPieces : c;
            const int j = rem / (kHeadDim / 8), col = (rem % (kHeadDim / 8)) * 8;
            const int64_t key = k0 + j;
            const bool ok = key >= lo && key <= hi;
            const bool fresh = key >= a.pos0;
            const int64_t cap = fresh ? a.chunk_cap : a.cap;
            const __half* base = static_cast<const __half*>(fresh ? (isv ? a.v_chunk : a.k_chunk) : (isv ? a.v_cache : a.k_cache));
            const __half* src = base + ((size_t) (ok ? key % cap : 0) * kKvHeads + kvh) * kHeadDim + col;
            cp16(isv ? &sm.v[j][col] : &sm.k[j][col], src, ok);
        }
    } else {
        constexpr int kPieces = kKeys * kHeadDim / 16;
        for (int c = tid; c < 2 * kPieces; c += kThreads) {
            const bool isv = c >= kPieces;
            const int rem = isv ? c - kPieces : c;
            const int j = rem / (kHeadDim / 16), col = (rem % (kHeadDim / 16)) * 16;
            const int64_t key = k0 + j;
            const bool ok = key >= lo && key <= hi;
            if (V4 && isv) {
                uint32_t h[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                if (ok) {
                    const bool fresh = key >= a.pos0;
                    const int64_t cap = fresh ? a.chunk_cap : a.cap;
                    const uint8_t* base = static_cast<const uint8_t*>(fresh ? a.v_chunk : a.v_cache);
                    float f[16];
                    vq4::load16(base + ((size_t) (key % cap) * kKvHeads + kvh) * kVq4HeadBytes, col, f);
#pragma unroll
                    for (int i = 0; i < 8; ++i) h[i] = pack_h2(f[2 * i], f[2 * i + 1]);
                }
                __half* dst = &sm.v[j][col];
                *reinterpret_cast<uint4*>(dst) = make_uint4(h[0], h[1], h[2], h[3]);
                *reinterpret_cast<uint4*>(dst + 8) = make_uint4(h[4], h[5], h[6], h[7]);
                continue;
            }
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            __half sc = __float2half(1.f);   // INT8: the scale of the piece's 16 codes (one 64-channel group)
            if (ok) {
                const bool fresh = key >= a.pos0;
                const int64_t cap = fresh ? a.chunk_cap : a.cap;
                const uint8_t* base = static_cast<const uint8_t*>(fresh ? (isv ? a.v_chunk : a.k_chunk) : (isv ? a.v_cache : a.k_cache));
                if constexpr (INT8 && V4) {   // --kv i8v4: the key's row and scale in its block (a full layer's one cache)
                    const int64_t cl = key % cap;
                    u = *reinterpret_cast<const uint4*>(base + i8v4_row(cl, kvh) + col);
                    sc = *reinterpret_cast<const __half*>(base + i8v4_scale(cl, kvh));
                } else {
                    const size_t row = ((size_t) (key % cap) * kKvHeads + kvh) * (FP8 ? kHeadDim : INT8 ? kKvInt8RowBytes : 2 * kHeadDim);
                    u = *reinterpret_cast<const uint4*>(base + row + col);
                    if constexpr (INT8) sc = reinterpret_cast<const __half*>(base + row + kHeadDim)[col / 64];
                }
            }
            uint32_t h[8];
            if constexpr (FP8) {
                const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h[2 * i] = e4m3x2_to_h2((uint16_t) (w[i] & 0xFFFFu));
                    h[2 * i + 1] = e4m3x2_to_h2((uint16_t) (w[i] >> 16));
                }
            } else {
                // a code times its fp16 scale rounded once (the product is exact before it), as the decode path's values
                const uint32_t w[4] = {u.x ^ 0x80808080u, u.y ^ 0x80808080u, u.z ^ 0x80808080u, u.w ^ 0x80808080u};
                const __half2 bias = __half2half2(__ushort_as_half(0x6480u)), s2 = __half2half2(sc);   // 1152
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const uint32_t b = __byte_perm(w[i], 0x64646464u, j ? 0x7362u : 0x5140u);
                        const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b), bias), s2);
                        h[2 * i + j] = *reinterpret_cast<const uint32_t*>(&v);
                    }
            }
            __half* dst = isv ? &sm.v[j][col] : &sm.k[j][col];
            *reinterpret_cast<uint4*>(dst) = make_uint4(h[0], h[1], h[2], h[3]);
            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(h[4], h[5], h[6], h[7]);
        }
    }
}

__device__ __forceinline__ int64_t wrap_key(int64_t key, int64_t cap, bool pow2) {
    if (key < cap) return key;
    return pow2 ? (key & (cap - 1)) : (key % cap);
}

__device__ __forceinline__ uint32_t tile_slot0(int64_t k0, int64_t cap, bool pow2) {
    if (k0 < cap) return (uint32_t) k0;
    if (pow2) return (uint32_t) (k0 & (cap - 1));
    return (uint32_t) ((uint64_t) k0 % (uint32_t) cap);
}

__device__ __forceinline__ void load_tile_f16(const AttnPromptArgs& a, KvTile& sm, int kvh, int64_t k0, int64_t lo, int64_t hi,
                                              int tid, bool cap_pow2, bool chunk_pow2) {
    constexpr int kPieces = kKeys * kHeadDim / 8;
    if (k0 >= lo && k0 + kKeys - 1 <= hi && (k0 + kKeys <= a.pos0 || k0 >= a.pos0)) {
        const bool fresh = k0 >= a.pos0;
        const int64_t cap = fresh ? a.chunk_cap : a.cap;
        const uint32_t cap32 = (uint32_t) cap;
        const uint32_t s0 = tile_slot0(k0, cap, fresh ? chunk_pow2 : cap_pow2);
        const __half* kc = static_cast<const __half*>(fresh ? a.k_chunk : a.k_cache) + (size_t) kvh * kHeadDim;
        const __half* vc = static_cast<const __half*>(fresh ? a.v_chunk : a.v_cache) + (size_t) kvh * kHeadDim;
        if (s0 + kKeys <= cap32) {
#pragma unroll
            for (int c = tid; c < 2 * kPieces; c += kThreads) {
                const bool isv = c >= kPieces;
                const int rem = isv ? c - kPieces : c;
                const int j = rem >> 4, col = (rem & 15) * 8;
                const size_t off = (size_t) (s0 + (uint32_t) j) * (kKvHeads * kHeadDim) + col;
                cp16(isv ? &sm.v[j][col] : &sm.k[j][col], (isv ? vc : kc) + off, true);
            }
        } else {
#pragma unroll
            for (int c = tid; c < 2 * kPieces; c += kThreads) {
                const bool isv = c >= kPieces;
                const int rem = isv ? c - kPieces : c;
                const int j = rem >> 4, col = (rem & 15) * 8;
                uint32_t sl = s0 + (uint32_t) j;
                if (sl >= cap32) sl -= cap32;
                const size_t off = (size_t) sl * (kKvHeads * kHeadDim) + col;
                cp16(isv ? &sm.v[j][col] : &sm.k[j][col], (isv ? vc : kc) + off, true);
            }
        }
        return;
    }
    for (int c = tid; c < 2 * kPieces; c += kThreads) {
        const bool isv = c >= kPieces;
        const int rem = isv ? c - kPieces : c;
        const int j = rem >> 4, col = (rem & 15) * 8;
        const int64_t key = k0 + j;
        const bool ok = key >= lo && key <= hi;
        const bool fresh = key >= a.pos0;
        const int64_t cap = fresh ? a.chunk_cap : a.cap;
        const int64_t slot = ok ? wrap_key(key, cap, fresh ? chunk_pow2 : cap_pow2) : 0;
        const __half* base = static_cast<const __half*>(fresh ? (isv ? a.v_chunk : a.k_chunk) : (isv ? a.v_cache : a.k_cache));
        const __half* src = base + ((size_t) slot * kKvHeads + kvh) * kHeadDim + col;
        cp16(isv ? &sm.v[j][col] : &sm.k[j][col], src, ok);
    }
}

template <KvKind K>
__device__ __forceinline__ void load_raw_tile(const AttnPromptArgs& a, RawKvTile<K>& rt, int kvh, int64_t k0, int64_t lo,
                                              int64_t hi, int tid, bool cap_pow2, bool chunk_pow2) {
    constexpr int kRowB = RawKvTile<K>::kRowB;
    constexpr int kVecs = kRowB / 16;
    constexpr int kPieces = kKeys * kVecs;
    if (k0 >= lo && k0 + kKeys - 1 <= hi && (k0 + kKeys <= a.pos0 || k0 >= a.pos0)) {
        const bool fresh = k0 >= a.pos0;
        const int64_t cap = fresh ? a.chunk_cap : a.cap;
        const uint32_t cap32 = (uint32_t) cap;
        const uint32_t s0 = tile_slot0(k0, cap, fresh ? chunk_pow2 : cap_pow2);
        const uint8_t* kc = static_cast<const uint8_t*>(fresh ? a.k_chunk : a.k_cache) + (size_t) kvh * kRowB;
        const uint8_t* vc = static_cast<const uint8_t*>(fresh ? a.v_chunk : a.v_cache) + (size_t) kvh * kRowB;
        if (s0 + kKeys <= cap32) {
#pragma unroll
            for (int c = tid; c < 2 * kPieces; c += kThreads) {
                const bool isv = c >= kPieces;
                const int rem = isv ? c - kPieces : c;
                const int j = rem / kVecs, col = (rem - j * kVecs) * 16;
                const size_t off = (size_t) (s0 + (uint32_t) j) * (kKvHeads * kRowB) + col;
                cp16(isv ? &rt.v[j][col] : &rt.k[j][col], (isv ? vc : kc) + off, true);
            }
        } else {
#pragma unroll
            for (int c = tid; c < 2 * kPieces; c += kThreads) {
                const bool isv = c >= kPieces;
                const int rem = isv ? c - kPieces : c;
                const int j = rem / kVecs, col = (rem - j * kVecs) * 16;
                uint32_t sl = s0 + (uint32_t) j;
                if (sl >= cap32) sl -= cap32;
                const size_t off = (size_t) sl * (kKvHeads * kRowB) + col;
                cp16(isv ? &rt.v[j][col] : &rt.k[j][col], (isv ? vc : kc) + off, true);
            }
        }
        return;
    }
    for (int c = tid; c < 2 * kPieces; c += kThreads) {
        const bool isv = c >= kPieces;
        const int rem = isv ? c - kPieces : c;
        const int j = rem / kVecs, col = (rem - j * kVecs) * 16;
        const int64_t key = k0 + j;
        const bool ok = key >= lo && key <= hi;
        const bool fresh = key >= a.pos0;
        const int64_t cap = fresh ? a.chunk_cap : a.cap;
        const int64_t slot = ok ? wrap_key(key, cap, fresh ? chunk_pow2 : cap_pow2) : 0;
        const uint8_t* base = static_cast<const uint8_t*>(fresh ? (isv ? a.v_chunk : a.k_chunk) : (isv ? a.v_cache : a.k_cache));
        const uint8_t* src = base + ((size_t) slot * kKvHeads + kvh) * kRowB + col;
        cp16(isv ? &rt.v[j][col] : &rt.k[j][col], src, ok);
    }
}

template <KvKind K>
__device__ __forceinline__ void unpack_raw_tile(const RawKvTile<K>& rt, KvTile& sm, int tid) {
    constexpr int kPieces = kKeys * kHeadDim / 16;
#pragma unroll
    for (int c = tid; c < 2 * kPieces; c += kThreads) {
        const bool isv = c >= kPieces;
        const int rem = isv ? c - kPieces : c;
        const int j = rem >> 3, col = (rem & 7) * 16;
        const uint8_t* rptr = isv ? rt.v[j] : rt.k[j];
        __half* dst = isv ? &sm.v[j][col] : &sm.k[j][col];
        if constexpr (K == KvKind::Nvfp4) {
            const uint2 u = *reinterpret_cast<const uint2*>(rptr + col / 2);
            const __half2_raw sh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) rptr[kHeadDim / 2 + col / 16], __NV_E4M3);
            const unsigned sc_u = __byte_perm(*reinterpret_cast<const unsigned*>(&sh), *reinterpret_cast<const unsigned*>(&sh), 0x1010u);
            const __half2 k16384 = __half2half2(__ushort_as_half(0x7400u));
            const __half2 sc = *reinterpret_cast<const __half2*>(&sc_u);
            auto dec8 = [&](uint32_t codes) {
                uint32_t r[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t b = (codes >> (8 * e)) & 0xffu;
                    const uint32_t h14 = ((b & 0x08u) << 12) | ((b & 0x07u) << 9) |
                                         ((b & 0x80u) << 24) | ((b & 0x70u) << 21);
                    const __half2 v = __hmul2(__hmul2(*reinterpret_cast<const __half2*>(&h14), k16384), sc);
                    r[e] = *reinterpret_cast<const uint32_t*>(&v);
                }
                return make_uint4(r[0], r[1], r[2], r[3]);
            };
            *reinterpret_cast<uint4*>(dst) = dec8(u.x);
            *reinterpret_cast<uint4*>(dst + 8) = dec8(u.y);
        } else {
            const uint4 u = *reinterpret_cast<const uint4*>(rptr + col);
            uint32_t h[8];
            if constexpr (K == KvKind::Fp8) {
                const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h[2 * i] = e4m3x2_to_h2((uint16_t) (w[i] & 0xFFFFu));
                    h[2 * i + 1] = e4m3x2_to_h2((uint16_t) (w[i] >> 16));
                }
            } else {
                const __half sc = reinterpret_cast<const __half*>(rptr + kHeadDim)[col / 64];
                const uint32_t w[4] = {u.x ^ 0x80808080u, u.y ^ 0x80808080u, u.z ^ 0x80808080u, u.w ^ 0x80808080u};
                const __half2 bias = __half2half2(__ushort_as_half(0x6480u)), s2 = __half2half2(sc);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j2 = 0; j2 < 2; ++j2) {
                        const uint32_t b = __byte_perm(w[i], 0x64646464u, j2 ? 0x7362u : 0x5140u);
                        const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b), bias), s2);
                        h[2 * i + j2] = *reinterpret_cast<const uint32_t*>(&v);
                    }
            }
            *reinterpret_cast<uint4*>(dst) = make_uint4(h[0], h[1], h[2], h[3]);
            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(h[4], h[5], h[6], h[7]);
        }
    }
}

// The far tile of keys k0 .. k0 + kFar - 1, every one in the one cache (k_chunk == k_cache) at cell p % cap: fp16 rows
// requested straight into `dst`, E4M3, INT8 and 4-bit rows into the thread's raw slots for far_convert (INT8 rows' scales
// into sc). The caller commits.
template <bool FP8, bool INT8, bool V4>
__device__ __forceinline__ void far_issue(const AttnPromptArgs& a, FarSmem& sm, FarTile& dst, uint32_t (*sc)[kFar], int kvh,
                                          int64_t k0, int tid) {
    const int64_t c0 = k0 % a.cap;
    const auto cell = [&](int j) {
        const int64_t c = c0 + j;
        return c >= a.cap ? c - a.cap : c;
    };
    if constexpr (!FP8 && !INT8) {
        constexpr int kPieces = kFar * kHeadDim / 8;   // 16-byte pieces of the keys (and of the values)
        for (int c = tid; c < 2 * kPieces; c += kThreads) {
            const bool isv = c >= kPieces;
            const int rem = isv ? c - kPieces : c;
            const int j = rem / (kHeadDim / 8), col = (rem % (kHeadDim / 8)) * 8;
            const __half* base = static_cast<const __half*>(isv ? a.v_cache : a.k_cache);
            cp16(isv ? &dst.v[j][col] : &dst.k[j][col], base + ((size_t) cell(j) * kKvHeads + kvh) * kHeadDim + col, true);
        }
    } else {
        (void) dst;
        constexpr int kSlots = kSlotsK + (V4 ? kSlotsV4 : kSlotsV8);
        for (int c = tid; c < kSlots; c += kThreads) {
            if (!V4 || c < kSlotsK) {
                const bool isv = c >= kSlotsK;
                const int rem = isv ? c - kSlotsK : c, j = rem / 8, p = rem % 8;
                const uint8_t* row = static_cast<const uint8_t*>(isv ? a.v_cache : a.k_cache) +
                                     ((size_t) cell(j) * kKvHeads + kvh) * (INT8 ? kKvInt8RowBytes : kHeadDim);
                uint8_t* s = sm.raw + (size_t) c * 16;
                cp8(s, row + 8 * p);
                cp8(s + 8, row + 64 + 8 * p);
            } else {
                const int rem = c - kSlotsK, j = rem % kFar, h = rem / kFar;
                const uint8_t* row = static_cast<const uint8_t*>(a.v_cache) + ((size_t) cell(j) * kKvHeads + kvh) * kVq4HeadBytes;
                uint8_t* s = sm.raw + (size_t) kSlotsK * 16 + (size_t) rem * 48;
                cp4(s, row + 4 * h);
#pragma unroll
                for (int i = 0; i < 4; ++i) cp8(s + 16 + 8 * i, row + 8 + 32 * h + 8 * i);
            }
        }
        if constexpr (INT8) {
            for (int c = tid; c < 2 * kFar; c += kThreads) {
                const int isv = c / kFar, j = c % kFar;
                cp4(&sc[isv][j], static_cast<const uint8_t*>(isv ? a.v_cache : a.k_cache) +
                                     ((size_t) cell(j) * kKvHeads + kvh) * kKvInt8RowBytes + kHeadDim);
            }
        }
    }
}

// The thread's raw slots (far_issue, landed) as fp16 rows of `dst`: E4M3 codes exactly, an INT8 code times its group's
// scale and a 4-bit value (code - 8) d rounded to fp16 as vq4::load16 and load_tile do.
template <bool INT8, bool V4>
__host__ __device__ constexpr int far_slots() { return kSlotsK + (V4 ? kSlotsV4 : kSlotsV8); }
// Slot c of the raw codes (one of the converting thread's own requests) into `dst`.
template <bool INT8, bool V4>
__device__ __forceinline__ void far_convert_slot(const FarSmem& sm, FarTile& dst, const uint32_t (*sc)[kFar], int c) {
    if (!V4 || c < kSlotsK) {
        const bool isv = c >= kSlotsK;
        const int rem = isv ? c - kSlotsK : c, j = rem / 8, p = rem % 8;
        const uint4 u = *reinterpret_cast<const uint4*>(sm.raw + (size_t) c * 16);
        __half* row = isv ? dst.v[j] : dst.k[j];
        if constexpr (INT8) {
            const uint32_t sd = sc[isv ? 1 : 0][j];
            *reinterpret_cast<uint4*>(row + 8 * p) = i8x8_to_h(u.x, u.y, (sd & 0xFFFFu) * 0x10001u);
            *reinterpret_cast<uint4*>(row + 64 + 8 * p) = i8x8_to_h(u.z, u.w, (sd >> 16) * 0x10001u);
            return;
        }
        *reinterpret_cast<uint4*>(row + 8 * p) =
            make_uint4(e4m3x2_to_h2((uint16_t) (u.x & 0xFFFFu)), e4m3x2_to_h2((uint16_t) (u.x >> 16)),
                       e4m3x2_to_h2((uint16_t) (u.y & 0xFFFFu)), e4m3x2_to_h2((uint16_t) (u.y >> 16)));
        *reinterpret_cast<uint4*>(row + 64 + 8 * p) =
            make_uint4(e4m3x2_to_h2((uint16_t) (u.z & 0xFFFFu)), e4m3x2_to_h2((uint16_t) (u.z >> 16)),
                       e4m3x2_to_h2((uint16_t) (u.w & 0xFFFFu)), e4m3x2_to_h2((uint16_t) (u.w >> 16)));
    } else {
        const int rem = c - kSlotsK, j = rem % kFar, h = rem / kFar;
        const uint8_t* s = sm.raw + (size_t) kSlotsK * 16 + (size_t) rem * 48;
        const uint32_t sd = *reinterpret_cast<const uint32_t*>(s);   // the half's two fp16 scales
        const uint32_t d0 = (sd & 0xFFFFu) * 0x10001u, d1 = (sd >> 16) * 0x10001u;
        const uint4 c0 = *reinterpret_cast<const uint4*>(s + 16), c1 = *reinterpret_cast<const uint4*>(s + 32);
        const uint32_t w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i)   // word i: values 8 i .. 8 i + 7 of the half, low nibble first
            *reinterpret_cast<uint4*>(&dst.v[j][64 * h + 8 * i]) = v4x8_to_h(w[i], i < 4 ? d0 : d1);
    }
}
template <bool INT8, bool V4>
__device__ __forceinline__ void far_convert(const FarSmem& sm, FarTile& dst, const uint32_t (*sc)[kFar], int tid) {
    for (int c = tid; c < far_slots<INT8, V4>(); c += kThreads) far_convert_slot<INT8, V4>(sm, dst, sc, c);
}

__device__ __forceinline__ void mma_e4m3(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Four fp32 values as E4M3 codes, the first in the low byte (rounded to nearest, saturating at 448).
__device__ __forceinline__ uint32_t e4m3x4(float4 v) {
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x, v.y), __NV_SATFINITE, __NV_E4M3);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z, v.w), __NV_SATFINITE, __NV_E4M3);
    return lo | (hi << 16);
}
// The power of two that brings magnitude m to at most 448 (1 for m = 0), at most 2^64.
__device__ __forceinline__ float e4m3_scale(float m) {
    if (!(m > 0.f)) return 1.f;
    int e;
    (void) frexpf(448.f / m, &e);   // 448 / m = f 2^e, f in [0.5, 1)
    return ldexpf(1.f, min(e - 1, 64));
}

__device__ __forceinline__ void mma_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Four fp32 values times `inv` as INT8 codes, the first in the low byte (rounded to nearest, at most 127 in magnitude).
__device__ __forceinline__ uint32_t i8x4(float4 v, float inv) {
    const int x = max(-127, min(127, __float2int_rn(v.x * inv))), y = max(-127, min(127, __float2int_rn(v.y * inv)));
    const int z = max(-127, min(127, __float2int_rn(v.z * inv))), w = max(-127, min(127, __float2int_rn(v.w * inv)));
    return (uint32_t) (x & 0xFF) | ((uint32_t) (y & 0xFF) << 8) | ((uint32_t) (z & 0xFF) << 16) | ((uint32_t) (w & 0xFF) << 24);
}

// qk_fp8 / qk_int8: a far tile's keys k0 .. k0 + kFar - 1 into `dst` as cached (cp.async; the caller commits); an INT8
// row comes whole, its two scales behind the codes; i8v4's block (its cells never wrap) its rows' codes, then the head's
// scales of the block, one run into ks
template <bool INT8, bool V4>
__device__ __forceinline__ void far8_issue_k(const AttnPromptArgs& a, FarTile8& dst, int kvh, int64_t k0, int tid) {
    if constexpr (INT8 && V4) {
        const uint8_t* base = static_cast<const uint8_t*>(a.k_cache);
        const int64_t c0 = k0 % a.cap;
        constexpr int kRows = kFar * (kHeadDim / 16), kScales = kFar * 2 / 16;   // 16-byte pieces
        for (int c = tid; c < kRows + kScales; c += kThreads) {
            if (c < kRows) cp16(&dst.k[c / 8][16 * (c % 8)], base + i8v4_row(c0 + c / 8, kvh) + 16 * (c % 8), true);
            else cp16(reinterpret_cast<uint8_t*>(dst.ks) + 16 * (c - kRows), base + i8v4_scale(c0, kvh) + 16 * (c - kRows), true);
        }
        return;
    }
    constexpr int kP = (INT8 ? kKvInt8RowBytes : kHeadDim) / 16, kRow = INT8 ? kKvInt8RowBytes : kHeadDim;
    const int64_t c0 = k0 % a.cap;
    for (int c = tid; c < kFar * kP; c += kThreads) {
        const int j = c / kP, p = c % kP;
        int64_t cell = c0 + j;
        if (cell >= a.cap) cell -= a.cap;
        cp16(&dst.k[j][16 * p], static_cast<const uint8_t*>(a.k_cache) + ((size_t) cell * kKvHeads + kvh) * kRow + 16 * p, true);
    }
}
// ... and its values into the thread's raw slots, laid out as far_issue's value slots (the 4-bit ones on four whole
// warps: a warp's instructions cost the same with fewer lanes). INT8: each row's two scales into the padding of `into`'s
// fp16 row, the tile the rows are converted into (other threads read them: after their requesters' wait and a barrier)
template <bool INT8, bool V4>
__device__ __forceinline__ void far8_issue_v(const AttnPromptArgs& a, uint8_t* raw, FarTile8& into, int kvh, int64_t k0, int tid) {
    const int64_t c0 = k0 % a.cap;
    const auto cell = [&](int j) {
        const int64_t c = c0 + j;
        return c >= a.cap ? c - a.cap : c;
    };
    (void) into;
    if constexpr (!V4) {
        constexpr int kRow = INT8 ? kKvInt8RowBytes : kHeadDim;
        for (int c = tid; c < kSlotsV8; c += kThreads) {
            const int j = c / 8, p = c % 8;
            const uint8_t* row = static_cast<const uint8_t*>(a.v_cache) + ((size_t) cell(j) * kKvHeads + kvh) * kRow;
            cp8(raw + (size_t) c * 16, row + 8 * p);
            cp8(raw + (size_t) c * 16 + 8, row + 64 + 8 * p);
        }
        if constexpr (INT8) {
            for (int j = tid; j < kFar; j += kThreads)
                cp4(&into.v[j][kHeadDim], static_cast<const uint8_t*>(a.v_cache) + ((size_t) cell(j) * kKvHeads + kvh) * kRow + kHeadDim);
        }
    } else {
        for (int c = tid; c < kSlotsV4; c += kThreads) {
            const int j = c % kFar, h = c / kFar;
            const uint8_t* row = static_cast<const uint8_t*>(a.v_cache) + ((size_t) cell(j) * kKvHeads + kvh) * kVq4HeadBytes;
            uint8_t* s = raw + (size_t) c * 48;
            cp4(s, row + 4 * h);
#pragma unroll
            for (int i = 0; i < 4; ++i) cp8(s + 16 + 8 * i, row + 8 + 32 * h + 8 * i);
        }
    }
}
// ... and the thread's value slots, landed, as fp16 rows of `dst` (as far_convert does)
template <bool INT8, bool V4>
__device__ __forceinline__ void far8_convert_v(const uint8_t* raw, FarTile8& dst, int tid) {
    if constexpr (!V4) {
        for (int c = tid; c < kSlotsV8; c += kThreads) {
            const int j = c / 8, p = c % 8;
            const uint4 u = *reinterpret_cast<const uint4*>(raw + (size_t) c * 16);
            if constexpr (INT8) {
                const uint32_t sd = *reinterpret_cast<const uint32_t*>(&dst.v[j][kHeadDim]);
                *reinterpret_cast<uint4*>(&dst.v[j][8 * p]) = i8x8_to_h(u.x, u.y, (sd & 0xFFFFu) * 0x10001u);
                *reinterpret_cast<uint4*>(&dst.v[j][64 + 8 * p]) = i8x8_to_h(u.z, u.w, (sd >> 16) * 0x10001u);
                continue;
            }
            *reinterpret_cast<uint4*>(&dst.v[j][8 * p]) =
                make_uint4(e4m3x2_to_h2((uint16_t) (u.x & 0xFFFFu)), e4m3x2_to_h2((uint16_t) (u.x >> 16)),
                           e4m3x2_to_h2((uint16_t) (u.y & 0xFFFFu)), e4m3x2_to_h2((uint16_t) (u.y >> 16)));
            *reinterpret_cast<uint4*>(&dst.v[j][64 + 8 * p]) =
                make_uint4(e4m3x2_to_h2((uint16_t) (u.z & 0xFFFFu)), e4m3x2_to_h2((uint16_t) (u.z >> 16)),
                           e4m3x2_to_h2((uint16_t) (u.w & 0xFFFFu)), e4m3x2_to_h2((uint16_t) (u.w >> 16)));
        }
    } else {
        for (int c = tid; c < kSlotsV4; c += kThreads) {
            const int j = c % kFar, h = c / kFar;
            const uint8_t* s = raw + (size_t) c * 48;
            const uint32_t sd = *reinterpret_cast<const uint32_t*>(s);   // the half's two fp16 scales
            const uint32_t d0 = (sd & 0xFFFFu) * 0x10001u, d1 = (sd >> 16) * 0x10001u;
            const uint4 c0 = *reinterpret_cast<const uint4*>(s + 16), c1 = *reinterpret_cast<const uint4*>(s + 32);
            const uint32_t w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)   // word i: values 8 i .. 8 i + 7 of the half, low nibble first
                *reinterpret_cast<uint4*>(&dst.v[j][64 * h + 8 * i]) = v4x8_to_h(w[i], i < 4 ? d0 : d1);
        }
    }
}

// qk_fp8: S = Q K^T of a warp's 16 rows (E4M3 fragments of m16n8k32: register kk holds dims 32 kk + 4 tq .. + 3 and
// 32 kk + 16 + 4 tq .. + 3) against kKeys E4M3 key rows `kr` (kLd8 apart); ldmatrix hands lane 4 g + tq the four codes
// of key g at bytes 4 tq .. 4 tq + 3 of a 16-byte segment, which is the B fragment
__device__ __forceinline__ void qk_step8(const uint8_t (*kr)[kLd8], const uint32_t (&qf8)[kHeadDim / 32][4], float (&s)[kKeys / 8][4],
                                         int lane) {
#pragma unroll
    for (int n = 0; n < kKeys / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < kHeadDim / 32; ++kk) {
#pragma unroll
        for (int n = 0; n < kKeys / 8; n += 2) {
            unsigned b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, &kr[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 32 + ((lane >> 3) & 1) * 16]);
            mma_e4m3(s[n], qf8[kk][0], qf8[kk][1], qf8[kk][2], qf8[kk][3], b0, b1);
            mma_e4m3(s[n + 1], qf8[kk][0], qf8[kk][1], qf8[kk][2], qf8[kk][3], b2, b3);
        }
    }
}

// qk_int8: S = Q K^T of a warp's 16 rows (INT8 fragments, laid out as qk_step8's) against kKeys INT8 key rows `kr` as
// cached (128 codes, then the row's two fp16 scales): the integer sums of each group of 64 dims (exact), then each key's
// scales and the rows' (sa, sb: scale2 times the query's step, a group)
__device__ __forceinline__ void qk_stepi8(const uint8_t (*kr)[kLd8], const uint32_t (&qf8)[kHeadDim / 32][4], float (&s)[kKeys / 8][4],
                                          const float (&sa)[2], const float (&sb)[2], int lane) {
    int acc[2][kKeys / 8][4];
#pragma unroll
    for (int g2 = 0; g2 < 2; ++g2)
#pragma unroll
        for (int n = 0; n < kKeys / 8; ++n) acc[g2][n][0] = acc[g2][n][1] = acc[g2][n][2] = acc[g2][n][3] = 0;
#pragma unroll
    for (int kk = 0; kk < kHeadDim / 32; ++kk) {
#pragma unroll
        for (int n = 0; n < kKeys / 8; n += 2) {
            unsigned b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, &kr[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 32 + ((lane >> 3) & 1) * 16]);
            mma_s8(acc[kk / 2][n], qf8[kk][0], qf8[kk][1], qf8[kk][2], qf8[kk][3], b0, b1);
            mma_s8(acc[kk / 2][n + 1], qf8[kk][0], qf8[kk][1], qf8[kk][2], qf8[kk][3], b2, b3);
        }
    }
    const int tq = lane & 3;
#pragma unroll
    for (int n = 0; n < kKeys / 8; ++n) {
        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&kr[n * 8 + 2 * tq][kHeadDim]);       // the key of s[n][0], [2]
        const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&kr[n * 8 + 2 * tq + 1][kHeadDim]);   // of s[n][1], [3]
        const float k00 = __half2float(__ushort_as_half((unsigned short) (w0 & 0xFFFFu))), k01 = __half2float(__ushort_as_half((unsigned short) (w0 >> 16)));
        const float k10 = __half2float(__ushort_as_half((unsigned short) (w1 & 0xFFFFu))), k11 = __half2float(__ushort_as_half((unsigned short) (w1 >> 16)));
        const float p00 = k00 * (float) acc[0][n][0], p01 = k01 * (float) acc[1][n][0];
        const float p10 = k10 * (float) acc[0][n][1], p11 = k11 * (float) acc[1][n][1];
        const float p20 = k00 * (float) acc[0][n][2], p21 = k01 * (float) acc[1][n][2];
        const float p30 = k10 * (float) acc[0][n][3], p31 = k11 * (float) acc[1][n][3];
        s[n][0] = fmaf(sa[1], p01, sa[0] * p00);
        s[n][1] = fmaf(sa[1], p11, sa[0] * p10);
        s[n][2] = fmaf(sb[1], p21, sb[0] * p20);
        s[n][3] = fmaf(sb[1], p31, sb[0] * p30);
    }
}

// --kv i8v4: qk_stepi8 with one scale a key row (ks, the rows') and one a query row (sa, sb: scale2 times the row's
// step): one integer sum over the 128 dims, one conversion, one product a score
__device__ __forceinline__ void qk_stepi8_row(const uint8_t (*kr)[kLd8], const __half* ks, const uint32_t (&qf8)[kHeadDim / 32][4],
                                              float (&s)[kKeys / 8][4], float sa, float sb, int lane) {
    int acc[kKeys / 8][4];
#pragma unroll
    for (int n = 0; n < kKeys / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0;
#pragma unroll
    for (int kk = 0; kk < kHeadDim / 32; ++kk) {
#pragma unroll
        for (int n = 0; n < kKeys / 8; n += 2) {
            unsigned b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, &kr[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 32 + ((lane >> 3) & 1) * 16]);
            mma_s8(acc[n], qf8[kk][0], qf8[kk][1], qf8[kk][2], qf8[kk][3], b0, b1);
            mma_s8(acc[n + 1], qf8[kk][0], qf8[kk][1], qf8[kk][2], qf8[kk][3], b2, b3);
        }
    }
    const int tq = lane & 3;
#pragma unroll
    for (int n = 0; n < kKeys / 8; ++n) {
        const float k0 = __half2float(ks[n * 8 + 2 * tq]), k1 = __half2float(ks[n * 8 + 2 * tq + 1]);
        s[n][0] = (float) acc[n][0] * (sa * k0);
        s[n][1] = (float) acc[n][1] * (sa * k1);
        s[n][2] = (float) acc[n][2] * (sb * k0);
        s[n][3] = (float) acc[n][3] * (sb * k1);
    }
}

// S = Q K^T of a warp's 16 rows against kKeys key rows `kr` (fp16, kLd apart)
__device__ __forceinline__ void qk_step(const __half (*kr)[kLd], const uint32_t (&qf)[kHeadDim / 16][4], float (&s)[kKeys / 8][4],
                                        int lane) {
#pragma unroll
    for (int n = 0; n < kKeys / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < kHeadDim / 16; ++kk) {
#pragma unroll
        for (int n = 0; n < kKeys / 8; n += 2) {
            unsigned b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, &kr[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
            mma16816(s[n], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b0, b1);
            mma16816(s[n + 1], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b2, b3);
        }
    }
}

// The online softmax of the scores s (base 2, masked keys at -inf) for rows a (s[n][0..1]) and b (s[n][2..3]), then
// O += P V over kKeys value rows `vr`
__device__ __forceinline__ void softmax_pv_step(float (&s)[kKeys / 8][4], const __half (*vr)[kLd], float (&o)[kHeadDim / 8][4],
                                                float& m_a, float& m_b, float& l_a, float& l_b, int lane) {
    float mx_a = m_a, mx_b = m_b;
#pragma unroll
    for (int n = 0; n < kKeys / 8; ++n) {
        mx_a = fmaxf(mx_a, fmaxf(s[n][0], s[n][1]));
        mx_b = fmaxf(mx_b, fmaxf(s[n][2], s[n][3]));
    }
    mx_a = quad_max(mx_a);
    mx_b = quad_max(mx_b);
    const float ca = mx_a == -INFINITY ? 1.f : exp2f(m_a - mx_a), cb = mx_b == -INFINITY ? 1.f : exp2f(m_b - mx_b);
    m_a = mx_a;
    m_b = mx_b;
    float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
    for (int n = 0; n < kKeys / 8; ++n) {
        s[n][0] = s[n][0] == -INFINITY ? 0.f : exp2f(s[n][0] - m_a);
        s[n][1] = s[n][1] == -INFINITY ? 0.f : exp2f(s[n][1] - m_a);
        s[n][2] = s[n][2] == -INFINITY ? 0.f : exp2f(s[n][2] - m_b);
        s[n][3] = s[n][3] == -INFINITY ? 0.f : exp2f(s[n][3] - m_b);
        ps_a += s[n][0] + s[n][1];
        ps_b += s[n][2] + s[n][3];
    }
    l_a = l_a * ca + ps_a;
    l_b = l_b * cb + ps_b;
#pragma unroll
    for (int n = 0; n < kHeadDim / 8; ++n) {
        o[n][0] *= ca;
        o[n][1] *= ca;
        o[n][2] *= cb;
        o[n][3] *= cb;
    }
    unsigned pf[kKeys / 16][4];
#pragma unroll
    for (int j = 0; j < kKeys / 16; ++j) {
        pf[j][0] = pack_h2(s[2 * j][0], s[2 * j][1]);
        pf[j][1] = pack_h2(s[2 * j][2], s[2 * j][3]);
        pf[j][2] = pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
        pf[j][3] = pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
    }
#pragma unroll
    for (int n = 0; n < kHeadDim / 8; n += 2)
#pragma unroll
        for (int j = 0; j < kKeys / 16; ++j) {
            unsigned b0, b1, b2, b3;
            ldsm_x4_t(b0, b1, b2, b3, &vr[j * 16 + (lane & 15)][n * 8 + (lane >> 4) * 8]);
            mma16816(o[n], pf[j][0], pf[j][1], pf[j][2], pf[j][3], b0, b1);
            mma16816(o[n + 1], pf[j][0], pf[j][1], pf[j][2], pf[j][3], b2, b3);
        }
}

// AttnPromptArgs::lazy_max: softmax_pv_step for a far tile (no masked keys), with the running
// maximum moved, and O and l rescaled, only when a row of the warp passes it by more than kLazyLog2 (the warp decides at
// once, so the branch is uniform). Until then a probability exp2(s - m) stays below 2^kLazyLog2, which fp16 P holds; the
// final o / l is the same sum, only rounded differently. FlashAttention-4 rescales this way.
constexpr float kLazyLog2 = 8.f;
// The scores s come unscaled: the maximum is taken before the scale (scale2 > 0, rounding keeps the order, so it is the
// same number), and each probability is exp2(fma(s, scale2, -m)), one rounding instead of the multiply's and the
// subtraction's.
__device__ __forceinline__ void softmax_pv_far(float (&s)[kKeys / 8][4], float scale2, const __half (*vr)[kLd],
                                               float (&o)[kHeadDim / 8][4], float& m_a, float& m_b, float& l_a, float& l_b,
                                               int lane) {
    float tx_a = -INFINITY, tx_b = -INFINITY;
#pragma unroll
    for (int n = 0; n < kKeys / 8; ++n) {
        tx_a = fmaxf(tx_a, fmaxf(s[n][0], s[n][1]));
        tx_b = fmaxf(tx_b, fmaxf(s[n][2], s[n][3]));
    }
    const float mx_a = fmaxf(m_a, quad_max(tx_a) * scale2), mx_b = fmaxf(m_b, quad_max(tx_b) * scale2);
    if (__any_sync(0xffffffffu, mx_a > m_a + kLazyLog2 || mx_b > m_b + kLazyLog2)) {
        const float ca = mx_a == -INFINITY ? 1.f : exp2f(m_a - mx_a), cb = mx_b == -INFINITY ? 1.f : exp2f(m_b - mx_b);
        m_a = mx_a;
        m_b = mx_b;
        l_a *= ca;
        l_b *= cb;
#pragma unroll
        for (int n = 0; n < kHeadDim / 8; ++n) {
            o[n][0] *= ca;
            o[n][1] *= ca;
            o[n][2] *= cb;
            o[n][3] *= cb;
        }
    }
    float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
    for (int n = 0; n < kKeys / 8; ++n) {
        s[n][0] = exp2f(fmaf(s[n][0], scale2, -m_a));
        s[n][1] = exp2f(fmaf(s[n][1], scale2, -m_a));
        s[n][2] = exp2f(fmaf(s[n][2], scale2, -m_b));
        s[n][3] = exp2f(fmaf(s[n][3], scale2, -m_b));
        ps_a += s[n][0] + s[n][1];
        ps_b += s[n][2] + s[n][3];
    }
    l_a += ps_a;
    l_b += ps_b;
    unsigned pf[kKeys / 16][4];
#pragma unroll
    for (int j = 0; j < kKeys / 16; ++j) {
        pf[j][0] = pack_h2(s[2 * j][0], s[2 * j][1]);
        pf[j][1] = pack_h2(s[2 * j][2], s[2 * j][3]);
        pf[j][2] = pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
        pf[j][3] = pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
    }
#pragma unroll
    for (int n = 0; n < kHeadDim / 8; n += 2)
#pragma unroll
        for (int j = 0; j < kKeys / 16; ++j) {
            unsigned b0, b1, b2, b3;
            ldsm_x4_t(b0, b1, b2, b3, &vr[j * 16 + (lane & 15)][n * 8 + (lane >> 4) * 8]);
            mma16816(o[n], pf[j][0], pf[j][1], pf[j][2], pf[j][3], b0, b1);
            mma16816(o[n + 1], pf[j][0], pf[j][1], pf[j][2], pf[j][3], b2, b3);
        }
}

// FAR: the launch takes far tiles (a full layer whose chunk keys sit in the cache itself); without it the kernel is the
// kKeys loop alone and needs only Smem. QK8 (with FAR): the far tiles' Q K^T on the E4M3 tensor cores (FP8) or on the INT8
// ones (INT8).
template <bool FP8, bool INT8, bool V4, bool FAR, bool QK8>
__global__ void __launch_bounds__(kThreads, 1) attn_prompt_kernel(const AttnPromptArgs a, const int rows, float* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemAll& all = *reinterpret_cast<SmemAll*>(smem_raw);
    Smem& sm = all.near;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, tq = lane & 3;
    const int kvh = blockIdx.y;
    // the block's first row: the blocks with the most keys first; with QK8 at a position that is a multiple of kPos (rows
    // before the chunk are never stored)
    const int i0 = (int) (gridDim.x - 1 - blockIdx.x) * kPos - (QK8 ? (int) (a.pos0 % kPos) : 0);
    const int64_t q0 = a.pos0 + i0;
    const int head = kvh * 3 + w / kWarpsPerHead;
    const int jw = (w % kWarpsPerHead) * 16;                     // the warp's first position in the block
    const int64_t pw = q0 + jw;
    const int ia = i0 + jw + g, ib = ia + 8;                     // the thread's two rows
    const bool va = (!QK8 || ia >= 0) && ia < rows, vb = (!QK8 || ib >= 0) && ib < rows;
    const int64_t hi = a.pos0 + min(rows, i0 + kPos) - 1;        // the block's last position: its last key
    const int64_t lo = a.window > 0 ? max((int64_t) 0, q0 - a.window + 1) : 0;   // its first key

    // the rows' queries and relative states as fp16 fragments (rows outside the chunk read row 0 and are never stored)
    uint32_t qf[kHeadDim / 16][4], rf[4];
    const auto load_q16 = [&] {
        const float* qa = a.q + ((size_t) (va ? ia : 0) * kHeads + head) * kHeadDim + 2 * tq;
        const float* qb = a.q + ((size_t) (vb ? ib : 0) * kHeads + head) * kHeadDim + 2 * tq;
#pragma unroll
        for (int kk = 0; kk < kHeadDim / 16; ++kk) {
            const float2 x0 = *reinterpret_cast<const float2*>(qa + 16 * kk);
            const float2 x1 = *reinterpret_cast<const float2*>(qb + 16 * kk);
            const float2 x2 = *reinterpret_cast<const float2*>(qa + 16 * kk + 8);
            const float2 x3 = *reinterpret_cast<const float2*>(qb + 16 * kk + 8);
            qf[kk][0] = pack_h2(x0.x, x0.y);
            qf[kk][1] = pack_h2(x1.x, x1.y);
            qf[kk][2] = pack_h2(x2.x, x2.y);
            qf[kk][3] = pack_h2(x3.x, x3.y);
        }
        const float* ra = a.r + ((size_t) (va ? ia : 0) * kHeads + head) * kRel + 2 * tq;
        const float* rb = a.r + ((size_t) (vb ? ib : 0) * kHeads + head) * kRel + 2 * tq;
        rf[0] = pack_h2(ra[0], ra[1]);
        rf[1] = pack_h2(rb[0], rb[1]);
        rf[2] = pack_h2(ra[8], ra[9]);
        rf[3] = pack_h2(rb[8], rb[9]);
    };
    if constexpr (!QK8) load_q16();

    float o[kHeadDim / 8][4];
#pragma unroll
    for (int n = 0; n < kHeadDim / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.f, l_b = 0.f;
    const float scale2 = a.scale * kLog2e;

    // the far tiles: keys 0 .. kfar - 1
    const int64_t kfar = FAR ? max((int64_t) 0, (q0 - kExtent + 1) / kFar * kFar) : 0;
    if (FAR && !QK8 && kfar > 0) {
        FarSmem& fs = all.far;
        const int nt = (int) (kfar / kFar);
        uint32_t (*sc)[kFar] = reinterpret_cast<uint32_t (*)[kFar]>(smem_raw + sizeof(SmemAll));   // INT8 launches only
        far_issue<FP8, INT8, V4>(a, fs, fs.t[0], sc, kvh, 0, tid);
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
        if constexpr (FP8 || INT8) {
            if constexpr (INT8) __syncthreads();   // the scales every thread reads have landed
            far_convert<INT8, V4>(fs, fs.t[0], sc, tid);
            asm volatile("" ::: "memory");   // the slots are read before they are requested again
            if (nt > 1) {
                far_issue<FP8, INT8, V4>(a, fs, fs.t[1], sc + 2, kvh, kFar, tid);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
        }
        __syncthreads();
        // AttnPromptArgs::far_overlap (E4M3 caches): the next tile's slots are converted inside the two halves,
        // each part right after the half's Q K^T products are issued, so the conversion runs while they do, and the
        // thread's requests for the tile after go out after its last slot is read
        const bool ovl = FP8 && !INT8 && a.far_overlap;
        for (int t = 0; t < nt; ++t) {
            const FarTile& cur = fs.t[t & 1];
            FarTile& nxt = fs.t[(t + 1) & 1];   // the tile before: every warp is done with it
            if (t + 1 < nt && !ovl) {
                if constexpr (FP8 || INT8) {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    if constexpr (INT8) __syncthreads();
                    far_convert<INT8, V4>(fs, nxt, sc + 2 * ((t + 1) & 1), tid);
                    asm volatile("" ::: "memory");
                    if (t + 2 < nt) {
                        far_issue<FP8, INT8, V4>(a, fs, nxt, sc + 2 * (t & 1), kvh, (int64_t) (t + 2) * kFar, tid);
                        asm volatile("cp.async.commit_group;\n" ::: "memory");
                    }
                } else {
                    far_issue<FP8, INT8, V4>(a, fs, nxt, sc, kvh, (int64_t) (t + 1) * kFar, tid);
                    asm volatile("cp.async.commit_group;\n" ::: "memory");
                }
            }
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                float s[kKeys / 8][4];
                qk_step(cur.k + half * kKeys, qf, s, lane);
                if (ovl && t + 1 < nt) {
                    if (half == 0) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    for (int c = tid + half * kThreads; c < far_slots<INT8, V4>(); c += 2 * kThreads)
                        far_convert_slot<INT8, V4>(fs, nxt, sc, c);
                    if (half == 1 && t + 2 < nt) {
                        asm volatile("" ::: "memory");   // the slots are read before they are requested again
                        far_issue<FP8, INT8, V4>(a, fs, nxt, sc + 2 * (t & 1), kvh, (int64_t) (t + 2) * kFar, tid);
                        asm volatile("cp.async.commit_group;\n" ::: "memory");
                    }
                }
                if (a.lazy_max) {   // the scale inside
                    softmax_pv_far(s, scale2, cur.v + half * kKeys, o, m_a, m_b, l_a, l_b, lane);
                } else {
#pragma unroll
                    for (int n = 0; n < kKeys / 8; ++n)
#pragma unroll
                        for (int e = 0; e < 4; ++e) s[n][e] *= scale2;
                    softmax_pv_step(s, cur.v + half * kKeys, o, m_a, m_b, l_a, l_b, lane);
                }
            }
            if constexpr (!FP8 && !INT8) {
                if (t + 1 < nt) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();   // the next tile is complete, and every warp is done with this one
        }
    }

    if constexpr (QK8) {
        if (kfar > 0) {
            // the queries as E4M3 fragments, each row scaled to at most 448 by a power of two (inv_* undoes it); or as INT8
            // fragments, each row's group of 64 dims by its own step (si_*: scale2 times the step)
            uint32_t qf8[kHeadDim / 32][4];
            float sc_a = 0.f, sc_b = 0.f, si_a[2] = {0.f, 0.f}, si_b[2] = {0.f, 0.f};
            {
                const float* qa = a.q + ((size_t) (va ? ia : 0) * kHeads + head) * kHeadDim + 4 * tq;
                const float* qb = a.q + ((size_t) (vb ? ib : 0) * kHeads + head) * kHeadDim + 4 * tq;
                float4 xa[kHeadDim / 16], xb[kHeadDim / 16];
                float ma[2] = {0.f, 0.f}, mb[2] = {0.f, 0.f};   // by the group of 64 dims
#pragma unroll
                for (int i = 0; i < kHeadDim / 16; ++i) {   // dims 32 (i / 2) + 16 (i % 2) + 4 tq .. + 3
                    xa[i] = *reinterpret_cast<const float4*>(qa + 16 * i);
                    xb[i] = *reinterpret_cast<const float4*>(qb + 16 * i);
                    const int g2 = i / (kHeadDim / 32);
                    ma[g2] = fmaxf(ma[g2], fmaxf(fmaxf(fabsf(xa[i].x), fabsf(xa[i].y)), fmaxf(fabsf(xa[i].z), fabsf(xa[i].w))));
                    mb[g2] = fmaxf(mb[g2], fmaxf(fmaxf(fabsf(xb[i].x), fabsf(xb[i].y)), fmaxf(fabsf(xb[i].z), fabsf(xb[i].w))));
                }
                if constexpr (INT8) {
                    float ia2[2], ib2[2];
                    if constexpr (V4) {   // --kv i8v4: one step a query row, as its keys have one scale a row
                        const float xa_m = quad_max(fmaxf(ma[0], ma[1])), xb_m = quad_max(fmaxf(mb[0], mb[1]));
                        ia2[0] = ia2[1] = xa_m > 0.f ? 127.f / xa_m : 0.f;
                        ib2[0] = ib2[1] = xb_m > 0.f ? 127.f / xb_m : 0.f;
                        si_a[0] = si_a[1] = scale2 * (xa_m * (1.f / 127.f));
                        si_b[0] = si_b[1] = scale2 * (xb_m * (1.f / 127.f));
                    } else {
#pragma unroll
                        for (int g2 = 0; g2 < 2; ++g2) {
                            const float xa_m = quad_max(ma[g2]), xb_m = quad_max(mb[g2]);
                            ia2[g2] = xa_m > 0.f ? 127.f / xa_m : 0.f;
                            ib2[g2] = xb_m > 0.f ? 127.f / xb_m : 0.f;
                            si_a[g2] = scale2 * (xa_m * (1.f / 127.f));
                            si_b[g2] = scale2 * (xb_m * (1.f / 127.f));
                        }
                    }
#pragma unroll
                    for (int kk = 0; kk < kHeadDim / 32; ++kk) {
                        qf8[kk][0] = i8x4(xa[2 * kk], ia2[kk / 2]);
                        qf8[kk][1] = i8x4(xb[2 * kk], ib2[kk / 2]);
                        qf8[kk][2] = i8x4(xa[2 * kk + 1], ia2[kk / 2]);
                        qf8[kk][3] = i8x4(xb[2 * kk + 1], ib2[kk / 2]);
                    }
                } else {
                    const float sa = e4m3_scale(quad_max(fmaxf(ma[0], ma[1]))), sb = e4m3_scale(quad_max(fmaxf(mb[0], mb[1])));
#pragma unroll
                    for (int kk = 0; kk < kHeadDim / 32; ++kk) {
                        const float4 a0 = xa[2 * kk], a2 = xa[2 * kk + 1], b0 = xb[2 * kk], b2 = xb[2 * kk + 1];
                        qf8[kk][0] = e4m3x4(make_float4(a0.x * sa, a0.y * sa, a0.z * sa, a0.w * sa));
                        qf8[kk][1] = e4m3x4(make_float4(b0.x * sb, b0.y * sb, b0.z * sb, b0.w * sb));
                        qf8[kk][2] = e4m3x4(make_float4(a2.x * sa, a2.y * sa, a2.z * sa, a2.w * sa));
                        qf8[kk][3] = e4m3x4(make_float4(b2.x * sb, b2.y * sb, b2.z * sb, b2.w * sb));
                    }
                    sc_a = scale2 * (1.f / sa);
                    sc_b = scale2 * (1.f / sb);
                }
            }
            FarSmem8& fs = all.far8;
            const int nt = (int) (kfar / kFar);
            far8_issue_k<INT8, V4>(a, fs.t[0], kvh, 0, tid);
            far8_issue_v<INT8, V4>(a, fs.raw, fs.t[0], kvh, 0, tid);
            asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
            if constexpr (INT8) __syncthreads();   // the value rows' scales every thread reads have landed
            far8_convert_v<INT8, V4>(fs.raw, fs.t[0], tid);
            asm volatile("" ::: "memory");   // the slots are read before they are requested again
            if (nt > 1) {
                far8_issue_v<INT8, V4>(a, fs.raw, fs.t[1], kvh, kFar, tid);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            __syncthreads();
            for (int t = 0; t < nt; ++t) {
                const FarTile8& cur = fs.t[t & 1];
                FarTile8& nxt = fs.t[(t + 1) & 1];   // the tile before: every warp is done with it
                if (t + 1 < nt) {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");   // the values of tile t + 1
                    if constexpr (INT8) __syncthreads();
                    far8_convert_v<INT8, V4>(fs.raw, nxt, tid);
                    asm volatile("" ::: "memory");
                    far8_issue_k<INT8, V4>(a, nxt, kvh, (int64_t) (t + 1) * kFar, tid);
                    asm volatile("cp.async.commit_group;\n" ::: "memory");
                    if (t + 2 < nt) {   // INT8: its rows' scales into this tile's padding, where tile t + 2 is converted
                        far8_issue_v<INT8, V4>(a, fs.raw, fs.t[t & 1], kvh, (int64_t) (t + 2) * kFar, tid);
                        asm volatile("cp.async.commit_group;\n" ::: "memory");
                    }
                }
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    float s[kKeys / 8][4];
                    if constexpr (INT8 && V4) {   // --kv i8v4: the scores scaled already, the lazy maximum if set
                        qk_stepi8_row(cur.k + half * kKeys, cur.ks + half * kKeys, qf8, s, si_a[0], si_b[0], lane);
                        if (a.lazy_max) softmax_pv_far(s, 1.0f, cur.v + half * kKeys, o, m_a, m_b, l_a, l_b, lane);
                        else softmax_pv_step(s, cur.v + half * kKeys, o, m_a, m_b, l_a, l_b, lane);
                        continue;
                    } else if constexpr (INT8) {
                        qk_stepi8(cur.k + half * kKeys, qf8, s, si_a, si_b, lane);
                    } else {
                        qk_step8(cur.k + half * kKeys, qf8, s, lane);
#pragma unroll
                        for (int n = 0; n < kKeys / 8; ++n) {
                            s[n][0] *= sc_a;
                            s[n][1] *= sc_a;
                            s[n][2] *= sc_b;
                            s[n][3] *= sc_b;
                        }
                    }
                    softmax_pv_step(s, cur.v + half * kKeys, o, m_a, m_b, l_a, l_b, lane);
                }
                if (t + 1 < nt) {   // the keys of tile t + 1 (the values of t + 2 may still be on their way)
                    if (t + 2 < nt) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                    else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                }
                __syncthreads();
            }
        }
        load_q16();
    }

    float (*gx)[kGLd] = sm.u.gx[w];
    // a tile is far when no distance of the block's rows to its keys reaches below kExtent: no bias, no band, no exchange
    const auto far = [&](int64_t k0) { return q0 - k0 - (kKeys - 1) >= kExtent; };
    int cur = 0;          // the room the current tile is in (1: the exchange's)
    bool ready = false;   // the current tile was requested during the tile before
    for (int64_t k0 = max(lo / kKeys * kKeys, kfar); k0 <= hi; k0 += kKeys) {
        __syncthreads();   // every warp is done with the previous tile
        if (!ready) {
            cur = 0;
            load_tile<FP8, INT8, V4>(a, sm.t0, kvh, k0, lo, hi, tid);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
        // a far tile followed by a far tile: the next one is requested into the other room before this one is used
        const bool next = !FP8 && !INT8 && far(k0) && k0 + kKeys <= hi && far(k0 + kKeys);
        if (next) {
            load_tile<FP8, INT8, V4>(a, cur ? sm.t0 : sm.u.t1, kvh, k0 + kKeys, lo, hi, tid);
            asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        const KvTile& kt = cur ? sm.u.t1 : sm.t0;
        ready = next;
        if (next) cur ^= 1;
        // the bias band: row b holds the table's column d = q0 - k0 - (kKeys - 1) + b, zero outside [0, kExtent)
        if (!far(k0))
            for (int idx = tid; idx < kBand * kRel; idx += kThreads) {
                const int t = idx / kBand, b = idx % kBand;
                const int64_t d = q0 - k0 - (kKeys - 1) + b;
                sm.band[b][t] = __float2half_rn(d >= 0 && d < kExtent ? a.rel_table[(size_t) t * kExtent + d] : 0.f);
            }
        __syncthreads();

        // a warp none of whose rows sees a key of the tile skips it; one whose rows see every key needs no mask
        const int64_t p_first = pw, p_last = pw + 15;
        if (k0 > p_last || (a.window > 0 && k0 + kKeys - 1 <= p_first - a.window)) continue;
        const bool whole = k0 + kKeys - 1 <= p_first && (a.window <= 0 || k0 > p_last - a.window);

        // S = Q K^T
        float s[kKeys / 8][4];
        qk_step(kt.k, qf, s, lane);
        // the scores in base 2 with the bias: G[j][c] = r_j . table[:, pw - k0 - (kKeys - 1) + c] for the warp's rows j,
        // and key k0 + kk of row j sits at c = j - kk + kKeys - 1
        if (p_first - (k0 + kKeys - 1) < kExtent) {
            float ga[kGCols / 8][4];
#pragma unroll
            for (int nt = 0; nt < kGCols / 8; ++nt) {
                ga[nt][0] = ga[nt][1] = ga[nt][2] = ga[nt][3] = 0.f;
                unsigned b0, b1;
                ldsm_x2(b0, b1, &sm.band[jw + nt * 8 + (lane & 7)][((lane >> 3) & 1) * 8]);
                mma16816(ga[nt], rf[0], rf[1], rf[2], rf[3], b0, b1);
            }
#pragma unroll
            for (int nt = 0; nt < kGCols / 8; ++nt) {
                gx[g][nt * 8 + 2 * tq] = ga[nt][0];
                gx[g][nt * 8 + 2 * tq + 1] = ga[nt][1];
                gx[g + 8][nt * 8 + 2 * tq] = ga[nt][2];
                gx[g + 8][nt * 8 + 2 * tq + 1] = ga[nt][3];
            }
            __syncwarp();
#pragma unroll
            for (int n = 0; n < kKeys / 8; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int j = g + (e >> 1) * 8, kk = n * 8 + 2 * tq + (e & 1);
                    s[n][e] = fmaf(s[n][e], scale2, gx[j][j - kk + kKeys - 1] * kLog2e);
                }
            __syncwarp();
        } else {
#pragma unroll
            for (int n = 0; n < kKeys / 8; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) s[n][e] *= scale2;
        }
        if (!whole) {
#pragma unroll
            for (int n = 0; n < kKeys / 8; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int64_t key = k0 + n * 8 + 2 * tq + (e & 1), p = pw + g + (e >> 1) * 8;
                    if (key > p || (a.window > 0 && key <= p - a.window)) s[n][e] = -INFINITY;
                }
        }
        softmax_pv_step(s, kt.v, o, m_a, m_b, l_a, l_b, lane);
    }

    // the sink beside the keys, then the rows out
    l_a = quad_sum(l_a);
    l_b = quad_sum(l_b);
    const float sa = va ? a.sink[(size_t) ia * kHeads + head] * kLog2e : 0.f;
    const float sb = vb ? a.sink[(size_t) ib * kHeads + head] * kLog2e : 0.f;
    const float ma = fmaxf(m_a, sa), mb = fmaxf(m_b, sb);
    const float fa = exp2f(m_a - ma), fb = exp2f(m_b - mb);
    const float inv_a = fa / (l_a * fa + exp2f(sa - ma)), inv_b = fb / (l_b * fb + exp2f(sb - mb));
#pragma unroll
    for (int n = 0; n < kHeadDim / 8; ++n) {
        const int col = n * 8 + 2 * tq;
        if (va) *reinterpret_cast<float2*>(out + ((size_t) ia * kHeads + head) * kHeadDim + col) = make_float2(o[n][0] * inv_a, o[n][1] * inv_a);
        if (vb) *reinterpret_cast<float2*>(out + ((size_t) ib * kHeads + head) * kHeadDim + col) = make_float2(o[n][2] * inv_b, o[n][3] * inv_b);
    }
}

template <KvKind K>
__global__ void __launch_bounds__(kThreads, 1) attn_prompt_pipe_kernel(const AttnPromptArgs a, const int rows, float* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    PipeSmem<K>& sm = *reinterpret_cast<PipeSmem<K>*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, tq = lane & 3;
    const int n_pos_blk = (int) gridDim.x;
    const int cta = (int) blockIdx.y * n_pos_blk + (int) blockIdx.x;
    const int64_t kv_span = a.window > 0 ? min(a.pos0 + rows, (int64_t) a.window + rows) : (a.pos0 + rows);
    const int kv_grp = (kv_span <= 16384) ? kKvHeads : (kv_span <= 49152 ? 2 : 1);
    const int super = cta / (n_pos_blk * kv_grp);
    const int rem_cta = cta - super * (n_pos_blk * kv_grp);
    const int pos_blk = rem_cta / kv_grp;
    const int kvh = super * kv_grp + (rem_cta % kv_grp);
    const int i0 = (n_pos_blk - 1 - pos_blk) * kPos;
    const int64_t q0 = a.pos0 + i0;
    const int head = kvh * 3 + w / kWarpsPerHead;
    const int jw = (w % kWarpsPerHead) * 16;
    const int64_t pw = q0 + jw;
    const int ia = i0 + jw + g, ib = ia + 8;
    const bool va = ia < rows, vb = ib < rows;
    const int64_t hi = a.pos0 + min(rows, i0 + kPos) - 1;
    const int64_t lo = a.window > 0 ? max((int64_t) 0, q0 - a.window + 1) : 0;

    uint32_t qf[kHeadDim / 16][4];
    {
        const float* qa = a.q + ((size_t) (va ? ia : 0) * kHeads + head) * kHeadDim + 2 * tq;
        const float* qb = a.q + ((size_t) (vb ? ib : 0) * kHeads + head) * kHeadDim + 2 * tq;
#pragma unroll
        for (int kk = 0; kk < kHeadDim / 16; ++kk) {
            const float2 x0 = *reinterpret_cast<const float2*>(qa + 16 * kk);
            const float2 x1 = *reinterpret_cast<const float2*>(qb + 16 * kk);
            const float2 x2 = *reinterpret_cast<const float2*>(qa + 16 * kk + 8);
            const float2 x3 = *reinterpret_cast<const float2*>(qb + 16 * kk + 8);
            qf[kk][0] = pack_h2(x0.x, x0.y);
            qf[kk][1] = pack_h2(x1.x, x1.y);
            qf[kk][2] = pack_h2(x2.x, x2.y);
            qf[kk][3] = pack_h2(x3.x, x3.y);
        }
    }

    float o[kHeadDim / 8][4];
#pragma unroll
    for (int n = 0; n < kHeadDim / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.f, l_b = 0.f;
    const float scale2 = a.scale * kLog2e;
    const bool cap_pow2 = a.cap > 0 && (a.cap & (a.cap - 1)) == 0;
    const bool chunk_pow2 = a.chunk_cap > 0 && (a.chunk_cap & (a.chunk_cap - 1)) == 0;

    int64_t k_first = (lo / kKeys) * kKeys;
    if (a.window == 0) {
        const int64_t k_fast_end = min(a.pos0 - kKeys, q0 - kExtent - (kKeys - 1));
        const int n_fast = (k_fast_end >= k_first) ? (int) ((k_fast_end - k_first) / kKeys + 1) : 0;
        if (n_fast >= kFarStages) {
            if constexpr (K == KvKind::F16) {
#pragma unroll
                for (int s = 0; s < kFarStages - 1; ++s) {
                    load_tile_f16(a, sm.tf[s], kvh, k_first + (int64_t) s * kKeys, lo, hi, tid, cap_pow2, chunk_pow2);
                    asm volatile("cp.async.commit_group;\n" ::: "memory");
                }
            } else {
#pragma unroll
                for (int s = 0; s < kFarStages - 1; ++s) {
                    load_raw_tile<K>(a, sm.far_q.raw[s], kvh, k_first + (int64_t) s * kKeys, lo, hi, tid, cap_pow2, chunk_pow2);
                    asm volatile("cp.async.commit_group;\n" ::: "memory");
                }
                asm volatile("cp.async.wait_group 2;\n" ::: "memory");
                __syncthreads();
                unpack_raw_tile<K>(sm.far_q.raw[0], sm.far_q.kt[0], tid);
                load_raw_tile<K>(a, sm.far_q.raw[3], kvh, k_first + 3 * kKeys, lo, hi, tid, cap_pow2, chunk_pow2);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            for (int ti = 0; ti < n_fast; ++ti) {
                if constexpr (K == KvKind::F16) {
                    const int rem_after = min(kFarStages - 2, (n_fast - 1) - ti);
                    if (rem_after == 2) asm volatile("cp.async.wait_group 2;\n" ::: "memory");
                    else if (rem_after == 1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                    else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    __syncthreads();
                    if (ti + 3 < n_fast) {
                        load_tile_f16(a, sm.tf[(ti + 3) & 3], kvh, k_first + (int64_t) (ti + 3) * kKeys, lo, hi, tid, cap_pow2, chunk_pow2);
                        asm volatile("cp.async.commit_group;\n" ::: "memory");
                    }
                } else {
                    if (ti + 1 < n_fast) {
                        const int last_issued = min(n_fast - 1, ti + 3);
                        const int rem_after = last_issued - (ti + 1);
                        if (rem_after == 2) asm volatile("cp.async.wait_group 2;\n" ::: "memory");
                        else if (rem_after == 1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                        else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    }
                    __syncthreads();
                    if (ti + 4 < n_fast) {
                        load_raw_tile<K>(a, sm.far_q.raw[ti & 3], kvh, k_first + (int64_t) (ti + 4) * kKeys, lo, hi, tid, cap_pow2, chunk_pow2);
                        asm volatile("cp.async.commit_group;\n" ::: "memory");
                    }
                    if (ti + 1 < n_fast) {
                        unpack_raw_tile<K>(sm.far_q.raw[(ti + 1) & 3], sm.far_q.kt[(ti + 1) & 1], tid);
                    }
                }
                const KvTile& kt = [&]() -> const KvTile& {
                    if constexpr (K == KvKind::F16) return sm.tf[ti & 3];
                    else return sm.far_q.kt[ti & 1];
                }();
                float s[kKeys / 8][4];
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
                for (int kk = 0; kk < kHeadDim / 16; ++kk) {
#pragma unroll
                    for (int n = 0; n < kKeys / 8; n += 2) {
                        unsigned b0, b1, b2, b3;
                        ldsm_x4(b0, b1, b2, b3, &kt.k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                        mma16816(s[n], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b0, b1);
                        mma16816(s[n + 1], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b2, b3);
                    }
                }
                float mx_a = m_a, mx_b = m_b;
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) {
                    s[n][0] *= scale2; s[n][1] *= scale2; s[n][2] *= scale2; s[n][3] *= scale2;
                    mx_a = fmaxf(mx_a, fmaxf(s[n][0], s[n][1]));
                    mx_b = fmaxf(mx_b, fmaxf(s[n][2], s[n][3]));
                }
                mx_a = quad_max(mx_a);
                mx_b = quad_max(mx_b);
                const float ca = exp2f(m_a - mx_a), cb = exp2f(m_b - mx_b);
                m_a = mx_a;
                m_b = mx_b;
                float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) {
                    s[n][0] = exp2f(s[n][0] - m_a);
                    s[n][1] = exp2f(s[n][1] - m_a);
                    s[n][2] = exp2f(s[n][2] - m_b);
                    s[n][3] = exp2f(s[n][3] - m_b);
                    ps_a += s[n][0] + s[n][1];
                    ps_b += s[n][2] + s[n][3];
                }
                l_a = l_a * ca + ps_a;
                l_b = l_b * cb + ps_b;
#pragma unroll
                for (int n = 0; n < kHeadDim / 8; ++n) {
                    o[n][0] *= ca; o[n][1] *= ca; o[n][2] *= cb; o[n][3] *= cb;
                }
                unsigned pf[kKeys / 16][4];
#pragma unroll
                for (int j = 0; j < kKeys / 16; ++j) {
                    pf[j][0] = pack_h2(s[2 * j][0], s[2 * j][1]);
                    pf[j][1] = pack_h2(s[2 * j][2], s[2 * j][3]);
                    pf[j][2] = pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
                    pf[j][3] = pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
                }
#pragma unroll
                for (int n = 0; n < kHeadDim / 8; n += 2)
#pragma unroll
                    for (int j = 0; j < kKeys / 16; ++j) {
                        unsigned b0, b1, b2, b3;
                        ldsm_x4_t(b0, b1, b2, b3, &kt.v[j * 16 + (lane & 15)][n * 8 + (lane >> 4) * 8]);
                        mma16816(o[n], pf[j][0], pf[j][1], pf[j][2], pf[j][3], b0, b1);
                        mma16816(o[n + 1], pf[j][0], pf[j][1], pf[j][2], pf[j][3], b2, b3);
                    }
            }
            __syncthreads();
            k_first += (int64_t) n_fast * kKeys;
        }
    }

    uint32_t rf[4];
    {
        const float* ra = a.r + ((size_t) (va ? ia : 0) * kHeads + head) * kRel + 2 * tq;
        const float* rb = a.r + ((size_t) (vb ? ib : 0) * kHeads + head) * kRel + 2 * tq;
        rf[0] = pack_h2(ra[0], ra[1]);
        rf[1] = pack_h2(rb[0], rb[1]);
        rf[2] = pack_h2(ra[8], ra[9]);
        rf[3] = pack_h2(rb[8], rb[9]);
    }
    const int bt = tid / 24, bb = (tid % 24) * 4;
    static_assert(kThreads == kRel * 24 && kBand == 24 * 4, "band tile thread map");
    const auto far = [&](int64_t k0) { return q0 - k0 - (kKeys - 1) >= kExtent; };

    __half (*band)[kBandLd] = [&]() -> __half (*)[kBandLd] {
        if constexpr (K == KvKind::F16) return sm.near.band;
        else return sm.near_q.band;
    }();
    float (*gx)[kGLd] = [&]() -> float (*)[kGLd] {
        if constexpr (K == KvKind::F16) return sm.near.gx[w];
        else return sm.near_q.gx[w];
    }();

    int cur = 0;
    if (k_first <= hi) {
        if constexpr (K == KvKind::F16)
            load_tile_f16(a, sm.near.t0, kvh, k_first, lo, hi, tid, cap_pow2, chunk_pow2);
        else
            load_raw_tile<K>(a, sm.near_q.raw[0], kvh, k_first, lo, hi, tid, cap_pow2, chunk_pow2);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    for (int64_t k0 = k_first; k0 <= hi; k0 += kKeys) {
        const bool has_next = k0 + kKeys <= hi;
        if (has_next) {
            if constexpr (K == KvKind::F16)
                load_tile_f16(a, cur ? sm.near.t0 : sm.near.t1, kvh, k0 + kKeys, lo, hi, tid, cap_pow2, chunk_pow2);
            else
                load_raw_tile<K>(a, sm.near_q.raw[cur ^ 1], kvh, k0 + kKeys, lo, hi, tid, cap_pow2, chunk_pow2);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
        if (!far(k0)) {
            const int64_t d0 = q0 - k0 - (kKeys - 1) + bb;
            const float* row = a.rel_table + (size_t) bt * kExtent;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int64_t d = d0 + u;
                band[bb + u][bt] = __float2half_rn(d >= 0 && d < kExtent ? row[d] : 0.f);
            }
        }
        if (has_next) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        if constexpr (K != KvKind::F16) {
            unpack_raw_tile<K>(sm.near_q.raw[cur], sm.near_q.kt, tid);
            __syncthreads();
        }
        const KvTile& kt = [&]() -> const KvTile& {
            if constexpr (K == KvKind::F16) return cur ? sm.near.t1 : sm.near.t0;
            else return sm.near_q.kt;
        }();

        const int64_t p_first = pw, p_last = pw + 15;
        const bool active = !(k0 > p_last || (a.window > 0 && k0 + kKeys - 1 <= p_first - a.window));
        if (active) {
            const bool whole = k0 + kKeys - 1 <= p_first && (a.window <= 0 || k0 > p_last - a.window);
            float s[kKeys / 8][4];
#pragma unroll
            for (int n = 0; n < kKeys / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < kHeadDim / 16; ++kk) {
#pragma unroll
                for (int n = 0; n < kKeys / 8; n += 2) {
                    unsigned b0, b1, b2, b3;
                    ldsm_x4(b0, b1, b2, b3, &kt.k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                    mma16816(s[n], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b0, b1);
                    mma16816(s[n + 1], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b2, b3);
                }
            }
            if (p_first - (k0 + kKeys - 1) < kExtent) {
                float ga[kGCols / 8][4];
#pragma unroll
                for (int nt = 0; nt < kGCols / 8; ++nt) {
                    ga[nt][0] = ga[nt][1] = ga[nt][2] = ga[nt][3] = 0.f;
                    unsigned b0, b1;
                    ldsm_x2(b0, b1, &band[jw + nt * 8 + (lane & 7)][((lane >> 3) & 1) * 8]);
                    mma16816(ga[nt], rf[0], rf[1], rf[2], rf[3], b0, b1);
                }
#pragma unroll
                for (int nt = 0; nt < kGCols / 8; ++nt) {
                    gx[g][nt * 8 + 2 * tq] = ga[nt][0];
                    gx[g][nt * 8 + 2 * tq + 1] = ga[nt][1];
                    gx[g + 8][nt * 8 + 2 * tq] = ga[nt][2];
                    gx[g + 8][nt * 8 + 2 * tq + 1] = ga[nt][3];
                }
                __syncwarp();
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int j = g + (e >> 1) * 8, kk = n * 8 + 2 * tq + (e & 1);
                        s[n][e] = fmaf(s[n][e], scale2, gx[j][j - kk + kKeys - 1] * kLog2e);
                    }
                __syncwarp();
            } else {
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e) s[n][e] *= scale2;
            }
            if (!whole) {
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int64_t key = k0 + n * 8 + 2 * tq + (e & 1), p = pw + g + (e >> 1) * 8;
                        if (key > p || (a.window > 0 && key <= p - a.window)) s[n][e] = -INFINITY;
                    }
            }
            float mx_a = m_a, mx_b = m_b;
#pragma unroll
            for (int n = 0; n < kKeys / 8; ++n) {
                mx_a = fmaxf(mx_a, fmaxf(s[n][0], s[n][1]));
                mx_b = fmaxf(mx_b, fmaxf(s[n][2], s[n][3]));
            }
            mx_a = quad_max(mx_a);
            mx_b = quad_max(mx_b);
            float ca, cb, ps_a = 0.f, ps_b = 0.f;
            if (whole) {
                ca = exp2f(m_a - mx_a);
                cb = exp2f(m_b - mx_b);
                m_a = mx_a;
                m_b = mx_b;
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) {
                    s[n][0] = exp2f(s[n][0] - m_a);
                    s[n][1] = exp2f(s[n][1] - m_a);
                    s[n][2] = exp2f(s[n][2] - m_b);
                    s[n][3] = exp2f(s[n][3] - m_b);
                    ps_a += s[n][0] + s[n][1];
                    ps_b += s[n][2] + s[n][3];
                }
            } else {
                ca = mx_a == -INFINITY ? 1.f : exp2f(m_a - mx_a);
                cb = mx_b == -INFINITY ? 1.f : exp2f(m_b - mx_b);
                m_a = mx_a;
                m_b = mx_b;
#pragma unroll
                for (int n = 0; n < kKeys / 8; ++n) {
                    s[n][0] = s[n][0] == -INFINITY ? 0.f : exp2f(s[n][0] - m_a);
                    s[n][1] = s[n][1] == -INFINITY ? 0.f : exp2f(s[n][1] - m_a);
                    s[n][2] = s[n][2] == -INFINITY ? 0.f : exp2f(s[n][2] - m_b);
                    s[n][3] = s[n][3] == -INFINITY ? 0.f : exp2f(s[n][3] - m_b);
                    ps_a += s[n][0] + s[n][1];
                    ps_b += s[n][2] + s[n][3];
                }
            }
            l_a = l_a * ca + ps_a;
            l_b = l_b * cb + ps_b;
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) {
                o[n][0] *= ca;
                o[n][1] *= ca;
                o[n][2] *= cb;
                o[n][3] *= cb;
            }
            unsigned pf[kKeys / 16][4];
#pragma unroll
            for (int j = 0; j < kKeys / 16; ++j) {
                pf[j][0] = pack_h2(s[2 * j][0], s[2 * j][1]);
                pf[j][1] = pack_h2(s[2 * j][2], s[2 * j][3]);
                pf[j][2] = pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
                pf[j][3] = pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
            }
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; n += 2)
#pragma unroll
                for (int j = 0; j < kKeys / 16; ++j) {
                    unsigned b0, b1, b2, b3;
                    ldsm_x4_t(b0, b1, b2, b3, &kt.v[j * 16 + (lane & 15)][n * 8 + (lane >> 4) * 8]);
                    mma16816(o[n], pf[j][0], pf[j][1], pf[j][2], pf[j][3], b0, b1);
                    mma16816(o[n + 1], pf[j][0], pf[j][1], pf[j][2], pf[j][3], b2, b3);
                }
        }
        __syncthreads();
        cur ^= 1;
    }

    l_a = quad_sum(l_a);
    l_b = quad_sum(l_b);
    const float sa = va ? a.sink[(size_t) ia * kHeads + head] * kLog2e : 0.f;
    const float sb = vb ? a.sink[(size_t) ib * kHeads + head] * kLog2e : 0.f;
    const float ma = fmaxf(m_a, sa), mb = fmaxf(m_b, sb);
    const float fa = exp2f(m_a - ma), fb = exp2f(m_b - mb);
    const float inv_a = fa / (l_a * fa + exp2f(sa - ma)), inv_b = fb / (l_b * fb + exp2f(sb - mb));
#pragma unroll
    for (int n = 0; n < kHeadDim / 8; ++n) {
        const int col = n * 8 + 2 * tq;
        if (va) *reinterpret_cast<float2*>(out + ((size_t) ia * kHeads + head) * kHeadDim + col) = make_float2(o[n][0] * inv_a, o[n][1] * inv_a);
        if (vb) *reinterpret_cast<float2*>(out + ((size_t) ib * kHeads + head) * kHeadDim + col) = make_float2(o[n][2] * inv_b, o[n][3] * inv_b);
    }
}

}  // namespace

void attention_prompt(const AttnPromptArgs& a, int rows, float* out, void* stream) {
    if (rows <= 0) return;
    const bool far = a.window <= 0 && a.k_chunk == a.k_cache && a.v_chunk == a.v_cache && a.chunk_cap == a.cap;
    const bool qk8 = far && ((a.fp8 && a.qk_fp8) || (a.int8 && a.qk_int8));
    const int off = qk8 ? (int) (a.pos0 % kPos) : 0;   // qk_fp8, qk_int8: the first block starts at a multiple of kPos
    const dim3 grid((unsigned) ((rows + off + kPos - 1) / kPos), kKvHeads);
    cudaStream_t s = (cudaStream_t) stream;
    static bool sized[kOptInDevices] = {};   // the opt-in is per device
    if (bool& z = sized[opt_in_device()]; !z) {
        cudaFuncSetAttribute(attn_prompt_pipe_kernel<KvKind::Fp8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(PipeSmem<KvKind::Fp8>));
        cudaFuncSetAttribute(attn_prompt_pipe_kernel<KvKind::F16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(PipeSmem<KvKind::F16>));
        cudaFuncSetAttribute(attn_prompt_pipe_kernel<KvKind::Int8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(PipeSmem<KvKind::Int8>));
        cudaFuncSetAttribute(attn_prompt_pipe_kernel<KvKind::Nvfp4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(PipeSmem<KvKind::Nvfp4>));
        cudaFuncSetAttribute(attn_prompt_kernel<true, false, true, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(SmemAll));
        cudaFuncSetAttribute(attn_prompt_kernel<true, false, false, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(SmemAll));
        cudaFuncSetAttribute(attn_prompt_kernel<false, false, false, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(SmemAll));
        cudaFuncSetAttribute(attn_prompt_kernel<true, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        cudaFuncSetAttribute(attn_prompt_kernel<true, false, false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        cudaFuncSetAttribute(attn_prompt_kernel<false, false, false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        cudaFuncSetAttribute(attn_prompt_kernel<false, true, false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        cudaFuncSetAttribute(attn_prompt_kernel<false, true, false, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) sizeof(SmemAll) + kScaleBytes);
        cudaFuncSetAttribute(attn_prompt_kernel<true, false, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        cudaFuncSetAttribute(attn_prompt_kernel<true, false, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        cudaFuncSetAttribute(attn_prompt_kernel<false, true, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        // --kv i8v4: INT8 keys (one scale a row, in their blocks) with rotated 4-bit values
        cudaFuncSetAttribute(attn_prompt_kernel<false, true, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        cudaFuncSetAttribute(attn_prompt_kernel<false, true, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        z = true;
    }
    if (a.v_q4 && !a.fp8 && !a.int8) throw std::runtime_error("inkling2 attention_prompt: 4-bit values come with E4M3 or INT8 keys");
    if (a.v_q4 || qk8) {
        // far tiles in a full layer whose chunk keys sit in the cache itself; a sliding-window layer runs the kKeys loop alone,
        // with the smaller shared memory and so the larger L1 its bias table reads hit in
        if (a.int8 && a.v_q4) {   // --kv i8v4's full visits: far tiles only with qk_int8 (the prompt path sets it)
            if (far && !qk8) throw std::runtime_error("inkling2 attention_prompt: i8v4's far keys take the INT8 tensor cores (qk_int8)");
            if (qk8) attn_prompt_kernel<false, true, true, true, true><<<grid, kThreads, sizeof(Smem), s>>>(a, rows, out);
            else attn_prompt_kernel<false, true, true, false, false><<<grid, kThreads, sizeof(Smem), s>>>(a, rows, out);
        } else if (a.int8) {
            if (qk8) attn_prompt_kernel<false, true, false, true, true><<<grid, kThreads, sizeof(Smem), s>>>(a, rows, out);
            else if (far) attn_prompt_kernel<false, true, false, true, false><<<grid, kThreads, sizeof(SmemAll) + kScaleBytes, s>>>(a, rows, out);
            else attn_prompt_kernel<false, true, false, false, false><<<grid, kThreads, sizeof(Smem), s>>>(a, rows, out);
        } else if (qk8) {   // the E4M3 far tiles fit in Smem
            if (a.v_q4) attn_prompt_kernel<true, false, true, true, true><<<grid, kThreads, sizeof(Smem), s>>>(a, rows, out);
            else attn_prompt_kernel<true, false, false, true, true><<<grid, kThreads, sizeof(Smem), s>>>(a, rows, out);
        } else if (far) {
            if (a.v_q4) attn_prompt_kernel<true, false, true, true, false><<<grid, kThreads, sizeof(SmemAll), s>>>(a, rows, out);
            else if (a.fp8) attn_prompt_kernel<true, false, false, true, false><<<grid, kThreads, sizeof(SmemAll), s>>>(a, rows, out);
            else attn_prompt_kernel<false, false, false, true, false><<<grid, kThreads, sizeof(SmemAll), s>>>(a, rows, out);
        } else {
            if (a.v_q4) attn_prompt_kernel<true, false, true, false, false><<<grid, kThreads, sizeof(Smem), s>>>(a, rows, out);
            else if (a.fp8) attn_prompt_kernel<true, false, false, false, false><<<grid, kThreads, sizeof(Smem), s>>>(a, rows, out);
            else attn_prompt_kernel<false, false, false, false, false><<<grid, kThreads, sizeof(Smem), s>>>(a, rows, out);
        }
    } else {
        if (a.nvfp4) attn_prompt_pipe_kernel<KvKind::Nvfp4><<<grid, kThreads, sizeof(PipeSmem<KvKind::Nvfp4>), s>>>(a, rows, out);
        else if (a.int8) attn_prompt_pipe_kernel<KvKind::Int8><<<grid, kThreads, sizeof(PipeSmem<KvKind::Int8>), s>>>(a, rows, out);
        else if (a.fp8) attn_prompt_pipe_kernel<KvKind::Fp8><<<grid, kThreads, sizeof(PipeSmem<KvKind::Fp8>), s>>>(a, rows, out);
        else attn_prompt_pipe_kernel<KvKind::F16><<<grid, kThreads, sizeof(PipeSmem<KvKind::F16>), s>>>(a, rows, out);
    }
    check("attention_prompt");
}

}  // namespace basalt::models::inkling2
