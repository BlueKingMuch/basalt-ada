#pragma once

#include "common.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/core/cpu_warm.hpp"
#include "basalt/core/expert_source.hpp"
#include <atomic>
#include <vector>

namespace basalt::core {

// The CPU tier's cache warm-up is core::CpuWarm (basalt/core/cpu_warm.hpp): after layer l's doorbell the parked pool
// workers score layer l + 1's router on layer l's FFN input (the ring's q8_1 rows), rank the predicted experts only the
// CPU holds and read the likeliest ones into their caches. The verifier gives it its places: the shadows of the device
// residency tables and the expert source's RAM copies.
struct WarmPlaces final : CpuWarm::Source {
    const int32_t* res0 = nullptr;   ///< the armed layer's CUDA0 residency
    const int32_t* res1 = nullptr;   ///< ... and the peer's (may be null)
    ExpertSource* src = nullptr;
    bool on_gpu(int, int e) const override { return res0[e] >= 0 || (res1 != nullptr && res1[e] >= 0); }
    const uint8_t* host_blob(int layer, int e) const override { return src->resident_blob(layer, e); }
};

/// The experts a warm-up reads between two doorbells.
inline constexpr int kWarmBlobs = 4;

namespace verify_detail {
bool router_codes(const WeightTable& wt, const ModelGeometry& g, std::vector<int8_t>* q8, std::vector<float>* s8,
                  std::vector<uint8_t>* q4, std::vector<float>* s4);
bool warm_router(const std::vector<int8_t>& q, const std::vector<float>& sc, int8_t** rq, float** rs, bool defer);
}

}  // namespace basalt::core
