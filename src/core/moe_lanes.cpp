// src/core/moe_lanes.cpp - see include/basalt/core/moe/lanes.hpp.
#include "basalt/core/moe/lanes.hpp"

#include "basalt/core/device.hpp"
#include "basalt/platform/dynlib.hpp"

namespace basalt::core::moe {

bool assign_lane_roots(const std::vector<int>& devices, std::vector<plan::Migration::Lane>& lanes) {
    if (devices.size() < 2 || lanes.size() < devices.size()) return false;
    const auto lib = platform::DynLib::open_nvml();
    if (!lib) return false;
    const auto init = lib.sym<int (*)()>("nvmlInit_v2");
    const auto shut = lib.sym<int (*)()>("nvmlShutdown");
    const auto handle = lib.sym<int (*)(const char*, void**)>("nvmlDeviceGetHandleByPciBusId_v2");
    const auto ancestor = lib.sym<int (*)(void*, void*, int*)>("nvmlDeviceGetTopologyCommonAncestor");
    if (!init || !shut || !handle || !ancestor || init()) return false;
    std::vector<void*> cards(devices.size());
    std::vector<size_t> roots(devices.size());
    bool ok = true;
    for (size_t i = 0; i < devices.size() && ok; ++i) {
        std::string id;
        ok = device_pci_bus_id(devices[i], id) && !handle(id.c_str(), &cards[i]);
        roots[i] = i;
        for (size_t j = 0; j < i && ok; ++j) {
            int level = 0;
            constexpr int host_bridge = 30;  // NVML_TOPOLOGY_HOSTBRIDGE
            ok = !ancestor(cards[i], cards[j], &level);
            if (level < host_bridge) { roots[i] = roots[j]; break; }
        }
    }
    shut();
    if (ok) for (size_t i = 0; i < devices.size(); ++i) lanes[i].root = roots[i];
    return ok;
}

}  // namespace basalt::core::moe
