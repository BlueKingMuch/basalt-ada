#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::core::plan {

// Durations on different links may overlap. Only the two parts of one
// service interval are additive. A partially covered transfer attributes
// bytes in proportion to measured time, assigning the exact remainder.
struct Traffic {
    uint64_t bytes = 0;
    double ms = 0;

    void add(uint64_t n, double duration) {
        bytes += n;
        ms += duration;
    }
};

struct Link {
    Traffic covered, exposed;
    double marginal_ms = 0;   // time saved at the join if this producer finished earlier

    void record(uint64_t bytes, double ms, double exposed_ms) {
        if (!bytes) return;
        ms = std::max(0.0, ms);
        const double tail = std::clamp(exposed_ms, 0.0, ms);
        const uint64_t on_path = tail <= 0 ? 0 : tail == ms ? bytes : (uint64_t) (bytes * (tail / ms));
        covered.add(bytes - on_path, ms - tail);
        exposed.add(on_path, tail);
    }
    // The stage tail occupies time outside the core interval. Include
    // other traffic such as the mapped row reads executed by the kernels.
    uint64_t bytes_during_core(const Traffic& stage_tail) const {
        return covered.bytes + (exposed.bytes - stage_tail.bytes);
    }
    void merge(const Link& other) {
        covered.add(other.covered.bytes, other.covered.ms);
        exposed.add(other.exposed.bytes, other.exposed.ms);
        marginal_ms += other.marginal_ms;
    }
};

enum class Phase { Decode, Prefill };

// Producers run concurrently. Only the gap between last and penultimate
// completion can be saved by speeding up one producer, including ties.
struct ProducerJoin {
    int last = -1;
    double first_ms = 0, second_ms = 0;

    void add(int device, double tail_ms) {
        if (tail_ms > first_ms) {
            second_ms = first_ms;
            first_ms = tail_ms;
            last = device;
        } else second_ms = std::max(second_ms, tail_ms);
    }
    double marginal_ms() const { return first_ms - second_ms; }
};

struct Observation {
    Phase phase = Phase::Decode;
    int slots = 0;
    int64_t rows = 0, tokens = 0;
    // gpu_ms is the measured stream span. gpu_core_ms removes known
    // external waits from that span, leaving kernel and launch time.
    double wall_ms = 0, gpu_ms = 0, gpu_core_ms = 0, cpu_ms = 0, cpu_tail_ms = 0;
    // join_ms sums each layer's span from its ring until the device holds
    // its own share of the experts, a staged copy's wait included.
    double join_ms = 0;
    Link host;
    Link kv_history;  // subset of host, excluding append and expert copies
    struct Peer { int device; Link link; };
    std::vector<Peer> peers;
    // One expert layer of the window. A producer's tail is the part of
    // its service that the device's own share of the layer did not cover.
    // A staged copy holds up the device itself and adds to any tail.
    struct Layer {
        struct Producer { int device; double service_ms, tail_ms; };
        double cover_ms = 0, wait_ms = 0, cpu_ms = 0, cpu_tail_ms = 0;
        double staged_ms = 0, staged_exposed_ms = 0;
        uint64_t staged_bytes = 0;
        std::vector<Producer> peers;

        void reset() {
            cover_ms = wait_ms = cpu_ms = cpu_tail_ms = staged_ms = staged_exposed_ms = 0;
            staged_bytes = 0;
            peers.clear();
        }
        void cpu(double service, double tail) {
            cpu_ms += service;
            cpu_tail_ms += std::clamp(tail, 0.0, service);
        }
        void peer(int device, double service, double tail) {
            tail = std::clamp(tail, 0.0, service);
            for (auto& p : peers)
                if (p.device == device) { p.service_ms += service; p.tail_ms += tail; return; }
            peers.push_back({device, service, tail});
        }
        void staged(uint64_t bytes, double ms, double exposed) {
            staged_bytes += bytes;
            staged_ms += ms;
            staged_exposed_ms += std::clamp(exposed, 0.0, ms);
        }
        ProducerJoin join() const {
            ProducerJoin result;
            result.add(-1, cpu_tail_ms);
            for (const auto& p : peers) result.add(p.device, p.tail_ms);
            return result;
        }
        void merge(const Layer& other) {
            cover_ms += other.cover_ms;
            wait_ms += other.wait_ms;
            cpu_ms += other.cpu_ms;
            cpu_tail_ms += other.cpu_tail_ms;
            staged_ms += other.staged_ms;
            staged_exposed_ms += other.staged_exposed_ms;
            staged_bytes += other.staged_bytes;
            for (const auto& p : other.peers) peer(p.device, p.service_ms, p.tail_ms);
        }
    };
    // Indexed by model layer. A layer without measured work stays zero.
    std::vector<Layer> layers;

    void begin(Phase kind, int active, int64_t input) {
        phase = kind;
        slots = active;
        rows = input;
        tokens = 0;
        wall_ms = gpu_ms = gpu_core_ms = cpu_ms = cpu_tail_ms = join_ms = 0;
        host = {};
        kv_history = {};
        peers.clear();
        for (auto& l : layers) l.reset();
    }
    Layer& layer(size_t index) {
        if (index >= layers.size()) layers.resize(index + 1);
        return layers[index];
    }
    Link& peer(int device) {
        for (auto& p : peers) if (p.device == device) return p.link;
        return peers.emplace_back(Peer{device, {}}).link;
    }
    void gpu(double elapsed, double stalls) {
        gpu_ms += elapsed;
        gpu_core_ms += elapsed - std::clamp(stalls, 0.0, elapsed);
    }
    void cpu(double elapsed, double tail) {
        cpu_ms += elapsed;
        cpu_tail_ms += std::clamp(tail, 0.0, elapsed);
    }
    // A pipeline's stages contribute work to the same rows. The caller
    // measures the critical span and counts accepted/read tokens once.
    void merge_work(const Observation& other) {
        gpu_ms += other.gpu_ms;
        gpu_core_ms += other.gpu_core_ms;
        join_ms += other.join_ms;
        cpu(other.cpu_ms, other.cpu_tail_ms);
        host.merge(other.host);
        kv_history.merge(other.kv_history);
        for (const auto& p : other.peers) peer(p.device).merge(p.link);
        // Stages own disjoint layer ranges. Repeated chunks add up.
        for (size_t i = 0; i < other.layers.size(); ++i) layer(i).merge(other.layers[i]);
    }
};

}  // namespace basalt::core::plan
