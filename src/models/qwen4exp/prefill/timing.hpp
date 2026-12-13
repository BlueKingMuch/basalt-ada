#pragma once

#include "basalt/core/plan/observation.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <deque>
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
    void record(cudaStream_t stream) {
        if (!event && cudaEventCreate(&event) != cudaSuccess) return;
        (void) cudaEventRecord(event, stream);
    }
    double until(const Mark& end) const {
        float ms = 0;
        if (!event || !end.event || cudaEventElapsedTime(&ms, event, end.event) != cudaSuccess) return 0;
        return std::max(0.0, (double) ms);
    }
};

// A transfer on the compute stream is exposed. For a side stream, its
// suffix after the first consumer arrives is the exposed interval.
struct Service {
    Mark start, end, demand;
    uint64_t bytes;
    int device;
    bool direct;
    Service(cudaStream_t stream, uint64_t n, int dev, bool serial)
        : bytes(n), device(dev), direct(serial) { start.record(stream); }
    void collect(core::plan::Observation& sample) const {
        auto& link = device < 0 ? sample.host : sample.peer(device);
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
    std::deque<Service> sent;
    std::deque<Demand> waits;
    std::vector<size_t> through;

    void start(cudaStream_t stream, uint64_t bytes, int device) {
        sent.emplace_back(stream, bytes, device, false);
    }
    void publish(cudaStream_t stream, size_t slot, bool skipped = false) {
        if (!skipped) sent.back().end.record(stream);
        through[slot] = sent.size();
    }
    void need(cudaStream_t stream, size_t slot) {
        if (!through[slot] || (!waits.empty() && through[slot] <= waits.back().through)) return;
        auto& wait = waits.emplace_back();
        wait.through = through[slot];
        wait.ready.record(stream);
    }
    void collect(core::plan::Observation& sample) const {
        auto w = waits.begin();
        size_t index = 0;
        for (const auto& s : sent) {
            while (w != waits.end() && w->through <= index) ++w;
            auto& link = s.device < 0 ? sample.host : sample.peer(s.device);
            link.record(s.bytes, s.start.until(s.end), w == waits.end() ? 0.0 : w->ready.until(s.end));
            ++index;
        }
    }
};

struct ChunkTiming {
    using Clock = std::chrono::steady_clock;
    const int64_t pos;
    Clock::time_point begin = Clock::now(), finish;
    core::plan::Observation sample;
    Mark first, last;
    CopyQueue copies, kv;
    Service* ple = nullptr;
    std::deque<Service> work;
    struct Cpu { Mark join, resume; double ms = 0; };
    std::deque<Cpu> cpu;
    ChunkTiming(int64_t start, int64_t rows, cudaStream_t stream) : pos(start) {
        sample.begin(core::plan::Phase::Prefill, 1, rows);
        sample.tokens = rows;
        first.record(stream);
    }
    void collect() {
        sample.wall_ms = std::chrono::duration<double, std::milli>(finish - begin).count();
        sample.gpu_ms = first.until(last);
        for (const auto& c : cpu) sample.cpu(c.ms, c.join.until(c.resume));
        for (const auto& s : work) s.collect(sample);
        copies.collect(sample);
        kv.collect(sample);
    }
};

}  // namespace basalt::prefill::detail
