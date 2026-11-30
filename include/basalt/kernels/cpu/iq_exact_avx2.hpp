// include/basalt/kernels/cpu/iq_exact_avx2.hpp - exact multi-token rows of IQ1_S, IQ1_M, IQ2_XXS, IQ3_XXS and IQ4_XS
// experts in 256-bit lanes: every token's result is bit for bit ggml-cpu's single-token AVX2 dot, the weights are decoded
// once for up to four tokens.  For the limited-SwiGLU layers on CPUs without AVX-512, where the experts took ggml's dot.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

bool iq_exact_256_supported(int ggml_type) noexcept;
/// ff[t][r] = silu(g) * u for rows [r0, r1): g = gate_r . a[t] and u = up_r . a[t] (times sg and su when `scaled`),
/// with `limit` > 0 capping g at it and clamping u to +-limit first, as native_gu_rows' ggml path does.
void iq_exact_256_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                          bool scaled, float limit, const void* const* act, int nt, float* const* ff, int r0, int r1);
/// out[t][r] = w_r . a[t] for rows [r0, r1).
void iq_exact_256_down_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                            float* const* out, int r0, int r1);
}  // namespace basalt::kernels::cpu
