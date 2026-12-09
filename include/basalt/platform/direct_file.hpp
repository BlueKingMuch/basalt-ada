// include/basalt/platform/direct_file.hpp - unbuffered asynchronous file reads and writes.
//
// The n-gram table (26.8 GiB) stays on the SSD and out of the process's memory. A memory map cannot promise that;
// a positional read can. Linux reads it with O_DIRECT preads issued from a thread pool (submit only queues), so
// many reads are in flight and the OS file cache never holds it. Windows reads the same file with overlapped reads
// completed through an I/O completion port, with FILE_FLAG_NO_BUFFERING unless `open` is told the file is mapped
// elsewhere; the queue of reads is the same either way.
//
// `open_rw` opens a file for unbuffered reads and writes as well; `submit_writev` / `submit_readv` move one
// contiguous file range from or to a list of separate buffers as one request with one completion (Linux: kernel AIO
// `IOCB_CMD_PWRITEV` / `IOCB_CMD_PREADV`, a `pwritev` / `preadv` pool without it; Windows: one overlapped
// `WriteFile` / `ReadFile` per buffer, reported together).
//
// Contract of every request: offset, length and buffer address (every iovec base and length) are multiples of
// `alignment()` (4096 here); `submit*` rejects anything else with an error and queues nothing.
// Reads past end of file return the bytes that exist; `Completion::bytes` says how many.
// A write completes with `ok` only when every byte was written. A short transfer from the kernel (a full disk, a
// file size limit) is continued from where it stopped; if the rest fails, the completion has `ok == false`,
// `bytes` = what reached the file before the failure, and `error` = the errno (Windows: the NTSTATUS).
//
// Setting `BASALT_DIRECTFILE_NO_AIO=1` in the environment makes Linux opens use the thread pool instead of kernel
// AIO (diagnostics and tests); the request and completion contract is the same.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::platform {

struct Completion {
    uint64_t tag = 0;      ///< the caller's tag from `submit`
    uint32_t bytes = 0;    ///< bytes transferred (short only at end of file, or for a failed write)
    bool ok = false;
    int32_t error = 0;     ///< errno (Windows: NTSTATUS or Win32 error) of a failed request, 0 otherwise
};

struct ReadRequest {
    uint64_t offset = 0;
    void* buffer = nullptr;
    uint32_t length = 0;
    uint64_t tag = 0;
};

/// One buffer of a vectored request. Same layout as POSIX `struct iovec`.
struct IoVec {
    void* base = nullptr;
    size_t len = 0;
};

/// Timing of the write submissions since `open_rw`, over the last `window` timed writes. `submit` is how long the
/// issuing call blocked: `io_submit` with kernel AIO, the whole `pwritev` in the thread pool, the `WriteFile`
/// calls on Windows. `complete` runs from the start of the submission to the moment `wait` collected the
/// completion, so it includes any delay of the caller in calling `wait`. A file system that writes inside
/// `io_submit` shows `submit_median_us` close to `complete_median_us`; an asynchronous one a small fraction of it.
struct WriteTiming {
    uint64_t samples = 0;           ///< writes timed since open (all of them, not only the window)
    uint32_t window = 0;            ///< samples behind the medians (at most 128)
    double submit_median_us = 0;
    double submit_p90_us = 0;
    double submit_max_us = 0;       ///< over all samples since open
    double complete_median_us = 0;
};

class DirectFile {
public:
    DirectFile();
    ~DirectFile();
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    /// `workers` is 0 for the platform default, or 1..256 issuing threads. On Linux, if the file system rejects
    /// `O_DIRECT` with `EINVAL` (such as `tmpfs`, `FUSE`, or some `ZFS`/`overlayfs` mounts), `open` falls back to
    /// buffered reads and `bypasses_cache()` returns false.
    /// `mapped_elsewhere`: the process also maps the file or reads it through the file cache. Windows then reads it
    /// through the file cache too, because NTFS runs the unbuffered reads of a file that has a mapped view or cached
    /// reads one at a time; Linux still prefers `O_DIRECT` when the file system supports it. The alignment contract
    /// does not change.
    bool open(const std::string& path, std::string& err, int workers = 0, bool mapped_elsewhere = false);
    /// Open for unbuffered reads and writes (Linux `O_RDWR|O_DIRECT`, Windows `GENERIC_READ|GENERIC_WRITE` with
    /// `FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED|FILE_FLAG_WRITE_THROUGH`, shared for reading only). `qd` is 0 for
    /// the default (64) or 1..256: the most requests in flight at once on kernel AIO, the issuing threads
    /// otherwise; further requests wait in the queue. `create` makes a missing file (empty). Linux falls back to
    /// buffered I/O like `open` when the file system rejects `O_DIRECT`; check `bypasses_cache()`.
    bool open_rw(const std::string& path, std::string& err, int qd = 0, bool create = false);
    void close();
    bool is_open() const;
    /// Whether the open file is read around the file cache. False for `mapped_elsewhere` on Windows, or when Linux
    /// fell back to buffered reads after `O_DIRECT` returned `EINVAL`.
    bool bypasses_cache() const;
    /// Whether the file was opened with `open_rw`.
    bool writable() const;
    /// Whether requests go through kernel AIO (Linux) rather than the issuing threads.
    bool uses_kernel_aio() const;
    /// Size at open, raised by every write that ended past it (after a failed write: the size the file system
    /// reports). Reads that start at or past it complete with 0 bytes without going to the file.
    uint64_t size() const;
    static constexpr uint32_t alignment() { return 4096; }
    /// Most iovecs in one vectored request (Linux `UIO_MAXIOV`).
    static constexpr size_t max_iovecs() { return 1024; }
    /// Most bytes in one vectored request (Linux `MAX_RW_COUNT` with 4 KiB pages).
    static constexpr uint64_t max_request_bytes() { return 0x7FFFF000ull; }

    /// Queue one read. Returns false (and sets `err`) if the request could not be queued; a queued request
    /// always produces exactly one completion.
    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err);

    /// Queue `count` reads as a single batch; returns how many leading requests `[0, returned)` were queued.
    /// If `returned < count`, `err` describes why request `returned` could not be queued.
    size_t submit_batch(const ReadRequest* reqs, size_t count, std::string& err);

    /// Queue one write of the file range `[offset, offset + sum of len)` from `n` buffers (1..max_iovecs()), on a file
    /// opened with `open_rw`. The iovec array may be released when this returns; the buffers must stay valid
    /// until the completion. Returns false (and sets `err`) without queueing if the request breaks the contract.
    bool submit_writev(const IoVec* iov, size_t n, uint64_t offset, uint64_t tag, std::string& err);
    /// Queue one read of `[offset, offset + sum of len)` into `n` buffers; same rules as `submit_writev`, any open.
    bool submit_readv(const IoVec* iov, size_t n, uint64_t offset, uint64_t tag, std::string& err);

    /// Make the completed writes durable (`fdatasync` / `FlushFileBuffers`). Wait for the completions of the
    /// writes it should cover first; a write still in flight is not covered.
    bool sync(std::string& err);

    /// Wait for up to `max` completions; returns how many were written to `out`. `timeout_ms` < 0 waits
    /// forever; 0 polls. A `wake()` shows up as one completion with tag `WAKE_TAG`. Several threads may wait at
    /// once; every completion reaches exactly one of them.
    int wait(Completion* out, int max, int timeout_ms);

    /// Make a thread blocked in `wait` return (thread-safe). Hands it newly queued work.
    static constexpr uint64_t WAKE_TAG = ~0ull;
    void wake();

    /// Median of the recent write submission times in microseconds (0 before the first write); see `WriteTiming`.
    double submit_latency_us() const;
    WriteTiming write_timing() const;
    /// Bytes moved by completed requests since `open` / `open_rw` (failed writes count what reached the file).
    uint64_t bytes_written() const;
    uint64_t bytes_read() const;

    /// Allocation helpers for aligned read buffers (page-aligned, never touched by the cache manager).
    static void* alloc_aligned(size_t bytes);
    static void free_aligned(void* p);

private:
    bool finish_open(const std::string& path, std::string& err, int workers);
    bool submit_vec(const IoVec* iov, size_t n, uint64_t offset, uint64_t tag, bool write, std::string& err);
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Monotonic time in microseconds, for latency accounting.
double now_us();

}  // namespace basalt::platform
