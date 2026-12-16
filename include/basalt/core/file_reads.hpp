// include/basalt/core/file_reads.hpp - expert blobs read from the pack into RAM places, off the caller's thread.
//
// DirectFile can scatter straight into a page-aligned slot. For ordinary destinations only the partial pages
// and transfers with incompatible alignment need staging.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

class FileReads {
public:
    /// `bytes` of the file at `off` go to `dst`.
    struct Blob {
        uint64_t off = 0, bytes = 0;
        uint8_t* dst = nullptr;
        /// The caller owns both partial pages in full and permits overwriting their padding.
        bool padded = false;
    };

    struct Stats {
        uint64_t direct_bytes = 0, cached_bytes = 0, staged_bytes = 0;
        double read_us = 0, wait_us = 0;
    };
    /// Totals through the last wait. Read time includes work overlapped with the CPU, wait time excludes it.
    const Stats& stats() const { return total_; }

    FileReads() = default;
    ~FileReads();
    FileReads(const FileReads&) = delete;
    FileReads& operator=(const FileReads&) = delete;

    /// `path` is the file, `fd` a descriptor of it that reads through the file cache.
    bool open(const std::string& path, int fd, std::string& err);
    bool is_open() const { return thread_.joinable(); }
    /// Whether the reads go around the file cache: not on Windows, where the file is also mapped, so its reads are cached
    /// there too (the reads are asynchronous either way); a file that refused the direct open reads through `fd`.
    bool unbuffered() const { return direct_.bypasses_cache(); }

    /// Starts reading `blobs` (the previous batch was waited for). Their destinations stay untouched by the caller until `wait`.
    void start(const std::vector<Blob>& blobs);
    bool busy() const { return started_; }
    /// Poll an optional background read without joining the I/O thread.
    bool ready() {
        std::lock_guard<std::mutex> g(mu_);
        return !started_ || done_;
    }
    /// The batch has landed; false (with `err`) when a blob could not be read.
    bool wait(std::string& err);

private:
    struct Piece {
        uint8_t* dst;         ///< destination of the wanted bytes
        uint32_t skip, copy;  ///< their offset and length in the aligned request
    };
    void run();
    bool read_direct(const std::vector<Blob>& blobs);
    bool read_buffered(const std::vector<Blob>& blobs);
    bool by_cache(uint64_t off, uint8_t* dst, uint64_t bytes);

    platform::DirectFile direct_;
    int fd_ = -1;
    Stats current_, total_;
    uint8_t* stage_ = nullptr;
    size_t stage_bytes_ = 0;
    std::vector<platform::ReadRequest> requests_;
    std::vector<platform::Completion> completed_;
    std::vector<Piece> pieces_;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Blob> batch_;
    bool ready_ = false, done_ = false, ok_ = true, quit_ = false;
    bool started_ = false;        ///< caller side: a batch is out
};

}  // namespace basalt::core
