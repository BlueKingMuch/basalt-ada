// include/basalt/core/file_reads.hpp - expert blobs read from the pack into RAM places, off the caller's thread.
//
// DirectFile can scatter straight into a page-aligned slot. For ordinary destinations only the partial pages
// and transfers with incompatible alignment need staging.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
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
    /// Blob `i` of the batch out is in its destination, for the thread that started the batch and before its `wait`:
    /// it may read that blob while the others still arrive. A blob that could not be read counts as landed too, so a
    /// caller that takes them one by one ends; `wait` then reports the failure.
    bool landed(size_t i) const { return i < n_landed_ && landed_[i].load(std::memory_order_acquire) != 0; }
    /// The batch has landed; false (with `err`) when a blob could not be read.
    bool wait(std::string& err);

private:
    struct Piece {
        uint8_t* dst;         ///< destination of the wanted bytes
        uint32_t skip, copy;  ///< their offset and length in the aligned request
        uint32_t blob;        ///< the batch's blob it belongs to
    };
    void run();
    bool read_direct(const std::vector<Blob>& blobs);
    /// `rest`: only the blobs that have not landed (a direct read that gave up part way).
    bool read_buffered(const std::vector<Blob>& blobs, bool rest = false);
    void land(size_t blob) { landed_[blob].store(1, std::memory_order_release); }
    bool by_cache(uint64_t off, uint8_t* dst, uint64_t bytes);

    platform::DirectFile direct_;
    int fd_ = -1;
    Stats current_, total_;
    uint8_t* stage_ = nullptr;
    size_t stage_bytes_ = 0;
    std::vector<platform::ReadRequest> requests_;
    std::vector<platform::Completion> completed_;
    std::vector<Piece> pieces_;
    std::vector<uint32_t> left_;                        ///< [blob] its pieces still out (reader thread)
    std::unique_ptr<std::atomic<uint8_t>[]> landed_;    ///< [blob] of the batch out; written by the reader, set once
    size_t n_landed_ = 0, landed_cap_ = 0;              ///< the batch's blobs; the flags allocated (caller side)
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Blob> batch_;
    bool ready_ = false, done_ = false, ok_ = true, quit_ = false;
    bool started_ = false;        ///< caller side: a batch is out
};

}  // namespace basalt::core
