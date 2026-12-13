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
    struct Peer { int device; Link link; };
    std::vector<Peer> peers;

    void begin(Phase kind, int active, int64_t input) {
        phase = kind;
        slots = active;
        rows = input;
        tokens = 0;
        wall_ms = gpu_ms = gpu_core_ms = cpu_ms = cpu_tail_ms = join_ms = 0;
        host = {};
        peers.clear();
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
        for (const auto& p : other.peers) peer(p.device).merge(p.link);
    }
};

}  // namespace basalt::core::plan
