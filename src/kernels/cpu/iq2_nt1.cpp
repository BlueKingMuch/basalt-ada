#include "basalt/kernels/cpu/iq_avx2.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <cmath>
#include <cstdlib>

extern "C" void phase1a_iq2_dot_nt1(const uint8_t*, int, const void*, float*);

namespace basalt::kernels::cpu {

void iq256_gu_rows_production(int, const uint8_t*, size_t, size_t, int, const void* const*,
                             int, float* const*, int, int);

void iq256_gu_rows(int type, const uint8_t* blob, size_t row, size_t up, int n,
                  const void* const* act, int nt, float* const* out, int r0, int r1) {
    static const bool enabled = [] {
        const char* value = std::getenv("BASALT_TEST_IQ2_NT1");
        return !(value && value[0] == '0' && value[1] == '\0');
    }();
    static const bool vnni = cpu_avxvnni_ok();
    if (!enabled || type != 22 || nt != 1 || vnni) {
        iq256_gu_rows_production(type, blob, row, up, n, act, nt, out, r0, r1);
        return;
    }
    const int nb = n / 256;
    for (int r = r0; r < r1; ++r) {
        float g[2], u[2];
        phase1a_iq2_dot_nt1(blob + size_t(r) * row, nb, act[0], g);
        phase1a_iq2_dot_nt1(blob + up + size_t(r) * row, nb, act[0], u);
        out[0][r] = (g[0] / (1.f + std::exp(-g[0]))) * u[0];
    }
}

} // namespace basalt::kernels::cpu
