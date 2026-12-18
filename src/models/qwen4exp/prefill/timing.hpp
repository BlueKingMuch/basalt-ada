#pragma once

#include "basalt/core/plan/observation.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <deque>
#include <memory>
#include <vector>

namespace basalt::prefill::detail {

// One event belongs to one point in a chunk. A producer may reuse its ring
// slot immediately after the consumer has queued the corresponding wait.
struct Mark {
    cudaEvent_t event = nullptr;
    Mark() = default;
    Mark(const Mark&) = delete;
    Mark& operator=(const Mark&) = delete;
    ~Mark() { if (event) cudaEventDestroy(event); }
    bool recorded = false;
    bool record(cudaStream_t stream) {
        recorded = (event || cudaEventCreate(&event) == cudaSuccess) &&
                   cudaEventRecord(event, stream) == cudaSuccess;
        return recorded;
    }
    double until(const Mark& end) const {
        float ms = 0;
        if (!recorded || !end.recorded || cudaEventElapsedTime(&ms, event, end.event) != cudaSuccess) return 0;
        return std::max(0.0, (double) ms);
    }
};

// A transfer on the compute stream is exposed. For a side stream, its
// suffix after the first consumer arrives is the exposed interval.
struct Service {
    Mark start, end, demand;
    uint64_t bytes;
    int device;
    bool direct, history = false;
    Service(cudaStream_t stream, uint64_t n, int dev, bool serial)
        : bytes(n), device(dev), direct(serial) { start.record(stream); }
    void collect(core::plan::Observation& sample) const {
        auto& link = history ? sample.kv_history : device < 0 ? sample.host : sample.peer(device);
        const double ms = start.until(end);
        link.record(bytes, ms, direct ? ms : demand.until(end));
    }
};

// Single producer on the copy stream, single consumer on the compute
// stream. Slots are published/released with the existing ring protocol.
// One wait for the last slot of a group covers all preceding copies.
// Keep producer and consumer logs separate until both streams are done.
struct CopyQueue {
    struct Demand { Mark ready; size_t through; };
    struct Slot { size_t through = 0; cudaEvent_t done = nullptr; };
    std::deque<Service> sent;
    std::deque<Demand> waits;
    std::vector<Slot> slots;
    size_t issued = 0, needed = 0;

    // Reuse records after the previous run drained both streams. Each
    // chunk keeps its own marks until the run collects all observations.
    void reset(size_t count) {
        slots.assign(count, {});
        issued = needed = 0;
    }
    void start(cudaStream_t stream, uint64_t bytes, int device) {
        if (issued == sent.size()) {
            sent.emplace_back(stream, bytes, device, false);
        } else {
            auto& s = sent[issued];
            s.bytes = bytes;
            s.device = device;
            s.start.record(stream);
        }
        ++issued;
    }
    // A timed copy already has a completion event. Use that very event
    // as the ring dependency. Skipped copies still need the ordinary one.
    bool publish(cudaStream_t stream, size_t slot, bool skipped = false) {
        cudaEvent_t done = nullptr;
        if (!skipped) {
            auto& end = sent[issued - 1].end;
            if (end.record(stream)) done = end.event;
        }
        slots[slot] = {issued, done};
        return done != nullptr;
    }
    cudaEvent_t need(cudaStream_t stream, size_t slot) {
        const auto [through, done] = slots[slot];
        if (through && (!needed || through > waits[needed - 1].through)) {
            if (needed == waits.size()) waits.emplace_back();
            auto& wait = waits[needed++];
            wait.through = through;
            wait.ready.record(stream);
        }
        return done;
    }
    void collect(core::plan::Observation& sample, bool history = false) const {
        size_t w = 0;
        for (size_t i = 0; i < issued; ++i) {
            while (w < needed && waits[w].through <= i) ++w;
            const auto& s = sent[i];
            auto& link = history ? sample.kv_history : s.device < 0 ? sample.host : sample.peer(s.device);
            link.record(s.bytes, s.start.until(s.end), w == needed ? 0.0 : waits[w].ready.until(s.end));
        }
    }
};

// Timing starts on the primary producer and ends on the primary return
// stream. Both timestamps therefore share an epoch even for indirect peers.
struct PeerTiming {
    struct Result { Mark start, end; uint64_t bytes; };
    Mark start, uploaded, demand;
    uint64_t input = 0, payload = 0;
    int device = -1;
    std::deque<Result> rows;
    void collect(core::plan::Observation& sample) const {
        if (rows.empty()) return;
        sample.host.record(input, start.until(uploaded), demand.until(uploaded));
        const auto& done = rows.back().start;
        sample.peer(device).record(payload, uploaded.until(done), demand.until(done));
        for (const auto& r : rows)
            sample.host.record(r.bytes, r.start.until(r.end), demand.until(r.end));
    }
};

struct ChunkTiming {
    using Clock = std::chrono::steady_clock;
    const int64_t pos;
    Clock::time_point begin = Clock::now(), finish;
    core::plan::Observation sample;
    Mark first, last;
    CopyQueue& copies;
    CopyQueue kv;
    Service* ple = nullptr;
    std::deque<Service> work;
    // The issuer can still own a callback during cancellation.
    std::vector<std::shared_ptr<PeerTiming>> peers;
    struct Cpu { Mark join, resume; double ms = 0; };
    std::deque<Cpu> cpu;
    ChunkTiming(int64_t start, int64_t rows, cudaStream_t stream, CopyQueue& queue) : pos(start), copies(queue) {
        sample.begin(core::plan::Phase::Prefill, 1, rows);
        sample.tokens = rows;
        first.record(stream);
    }
    void collect() {
        sample.wall_ms = std::chrono::duration<double, std::milli>(finish - begin).count();
        for (const auto& c : cpu) sample.cpu(c.ms, c.join.until(c.resume));
        for (const auto& s : work) s.collect(sample);
        copies.collect(sample);
        kv.collect(sample, true);
        sample.host.merge(sample.kv_history);
        for (const auto& peer : peers) peer->collect(sample);
        // Input uploads, ring dependencies, the host future and peer
        // returns join in stream order. Refills happen outside this span.
        double stalls = sample.cpu_tail_ms + sample.host.exposed.ms;
        for (const auto& peer : sample.peers) stalls += peer.link.exposed.ms;
        sample.gpu(first.until(last), stalls);
    }
};

}  // namespace basalt::prefill::detail
