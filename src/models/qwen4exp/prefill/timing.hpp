#pragma once

#include "basalt/core/plan/observation.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <deque>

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

struct ChunkTiming {
    using Clock = std::chrono::steady_clock;
    const int64_t pos;
    Clock::time_point begin = Clock::now(), finish;
    core::plan::Observation sample;
    Mark first, last;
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
    }
};

}  // namespace basalt::prefill::detail
