// include/basalt/core/moe/lanes.hpp - a MoE tier's transfer lanes: their PCIe roots and what the placement priced.
#pragma once

#include "basalt/core/plan/migration.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::core::moe {

// Cards that meet below a PCIe host bridge share one uplink, so their lanes
// share one transfer budget. Sets lanes[i].root for the card devices[i]
// from the driver's topology: a card joins the first earlier card it shares
// a switch with. Leaves every lane as it is and returns false when there is
// no second card or the driver cannot establish the paths.
bool assign_lane_roots(const std::vector<int>& devices, std::vector<plan::Migration::Lane>& lanes);

// What the placement priced last, after a tier's own counters: the victims
// it confirmed, the cover and host prices, each peer's swaps and tail per
// hit, every lane's link and launch cost and, with layer hinges, how many
// layers the host held up and the hinge rates per MiB.
inline void write_prices(std::ostream& s, const plan::Migration& migration, const plan::Migration::Window& w,
                         const std::vector<int64_t>& peer_swaps) {
    s << " peer_victims=" << migration.confirmed_victims() << " cover_ms=" << w.cover_ms
      << " host_ms=" << w.host_per_hit_ms;
    for (size_t i = 0; i < w.lanes.size(); ++i) {
        const auto& lane = w.lanes[i];
        if (i) s << " peer" << i << "=" << (i - 1 < peer_swaps.size() ? peer_swaps[i - 1] : 0) << " tail_ms=" << lane.tail_per_hit_ms;
        s << " GBps=" << lane.bytes_ms / 1e6 << " launch_ms=" << lane.launch_ms;
    }
    const size_t stride = w.lanes.size();
    if (w.layers.empty() || !stride) return;
    size_t waiting = 0;
    double exposed = 0, slack = 0;
    for (size_t i = 0; i < w.layers.size(); i += stride) {
        waiting += w.layers[i].exposed_ms > 0;
        exposed += w.layers[i].exposed_ms;
        slack += w.layers[i].slack_ms;
    }
    s << " host_layers=" << waiting << "/" << w.layers.size() / stride << " exposed_ms=" << exposed
      << " slack_ms=" << slack << " host_us_per_MiB=" << w.host_ms_per_byte * 1048576e3
      << " cover_us_per_MiB=" << w.lanes.front().service_ms_per_byte * 1048576e3;
}

// Per layer: the primary's slots next to what each producer exposed, could
// still absorb, served in windows that waited for it and waited for, and
// the primary's own cover. Empty unless primary_slots covers every layer.
inline std::string layer_note(const plan::Migration::Window& w, const std::vector<int32_t>& primary_slots,
                              size_t experts) {
    std::ostringstream s;
    const size_t stride = w.lanes.size(), layers = stride ? w.layers.size() / stride : 0;
    if (!layers || primary_slots.size() != layers * experts) return {};
    const auto list = [&](const char* name, auto value) {
        s << " " << name << "=";
        for (size_t l = 0; l < layers; ++l) s << (l ? "," : "") << value(l);
    };
    s << "layers" << std::fixed << std::setprecision(0);
    list("primary", [&](size_t l) {
        return std::count_if(primary_slots.begin() + l * experts, primary_slots.begin() + (l + 1) * experts,
                             [](int32_t slot) { return slot >= 0; });
    });
    for (size_t d = 0; d < stride; ++d) {
        const std::string tier = d ? "peer" + std::to_string(d) : "host";
        list((tier + "_exposed_us").c_str(), [&](size_t l) { return w.layers[l * stride + d].exposed_ms * 1e3; });
        list((tier + "_slack_us").c_str(), [&](size_t l) { return w.layers[l * stride + d].slack_ms * 1e3; });
        list((tier + "_share_pct").c_str(), [&](size_t l) { return w.layers[l * stride + d].share * 1e2; });
        list((tier + "_waited_pct").c_str(), [&](size_t l) { return w.layers[l * stride + d].waited * 1e2; });
    }
    list("cover_us", [&](size_t l) { return w.layers[l * stride].cover_ms * 1e3; });
    return s.str();
}

}  // namespace basalt::core::moe
