// src/platform/direct_file.cpp - see include/basalt/platform/direct_file.hpp.
#include "basalt/platform/direct_file.hpp"

#include "basalt/platform/file.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/aio_abi.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#endif
#endif

namespace basalt::platform {

double now_us() {
    using namespace std::chrono;
    return (double) duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() / 1000.0;
}

void* DirectFile::alloc_aligned(size_t bytes) {
#if defined(_WIN32)
    // A fresh VirtualAlloc block starts at an allocation granularity boundary, so it satisfies the unbuffered
    // contract without the cache manager ever having held these pages.
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = nullptr;
    return posix_memalign(&p, alignment(), bytes) == 0 ? p : nullptr;
#endif
}

void DirectFile::free_aligned(void* p) {
    if (p == nullptr) return;
#if defined(_WIN32)
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

namespace {
/// What a queued request does. `Read` is the single-buffer read of `submit`; the vectored kinds carry their own
/// copy of the caller's iovec array.
enum class Op : uint8_t { Read, Readv, Writev };

/// A queued request: `submit` only queues it; the pool's threads (or kernel AIO) issue it.  One thread
/// issuing every read would limit the n-gram table's prompt reads to the kernel time per read, while an NVMe
/// drive serves several times that at depth.
struct Pending {
    uint64_t offset;
    void* buffer;        // Op::Read only
    uint32_t length;     // total bytes of the request
    uint64_t tag;
    Op op;
    uint32_t iov_count;  // vectored kinds: entries of `iov`
    IoVec* iov;          // vectored kinds: an owned copy (new[]), released by `release_iov` once the request is done
};

Pending read_pending(const ReadRequest& r) { return Pending{r.offset, r.buffer, r.length, r.tag, Op::Read, 0, nullptr}; }

void release_iov(Pending& p) {
    delete[] p.iov;
    p.iov = nullptr;
}

bool valid_workers(int workers, std::string& err) {
    if (workers >= 0 && workers <= 256) return true;
    err = "DirectFile: workers must be 0 (default) or 1..256";
    return false;
}

bool valid_qd(int qd, std::string& err) {
    if (qd >= 0 && qd <= 256) return true;
    err = "DirectFile: qd must be 0 (default) or 1..256";
    return false;
}

/// Check a vectored request against the alignment contract and copy its iovecs, so the caller's array may go away
/// once `submit_*` returns. Nothing is allocated when the request is rejected.
bool prepare_vec(const IoVec* iov, size_t n, uint64_t offset, uint64_t tag, bool write, Pending& out, std::string& err) {
    const uint64_t a = DirectFile::alignment();
    const std::string what = write ? "DirectFile::submit_writev: " : "DirectFile::submit_readv: ";
    if (iov == nullptr || n == 0 || n > DirectFile::max_iovecs()) {
        err = what + "needs 1.." + std::to_string(DirectFile::max_iovecs()) + " iovecs, got " + std::to_string(n);
        return false;
    }
    if (offset % a != 0) {
        err = what + "offset " + std::to_string(offset) + " is not a multiple of " + std::to_string(a);
        return false;
    }
    uint64_t total = 0;
    for (size_t i = 0; i < n; ++i) {
        if (iov[i].base == nullptr || ((uintptr_t) iov[i].base) % a != 0) {
            err = what + "iovec " + std::to_string(i) + ": buffer address is not " + std::to_string(a) + "-aligned";
            return false;
        }
        if (iov[i].len == 0 || iov[i].len % a != 0) {
            err = what + "iovec " + std::to_string(i) + ": length " + std::to_string(iov[i].len) +
                  " is not a positive multiple of " + std::to_string(a);
            return false;
        }
        total += iov[i].len;
        if (total > DirectFile::max_request_bytes()) {
            err = what + "request exceeds " + std::to_string(DirectFile::max_request_bytes()) + " bytes";
            return false;
        }
    }
    out = Pending{offset, nullptr, (uint32_t) total, tag, write ? Op::Writev : Op::Readv, (uint32_t) n, new IoVec[n]};
    std::copy(iov, iov + n, out.iov);
    return true;
}

/// The recent write submissions: how long the issuing call blocked, and how long each write took to complete.
/// Guarded by the owner's mutex.
struct WriteTimes {
    static constexpr uint32_t kWindow = 128;
    double submit[kWindow] = {};
    double complete[kWindow] = {};
    uint64_t submits = 0, completes = 0;
    double submit_max = 0;

    void add_submit(double us) {
        submit[submits++ % kWindow] = us;
        submit_max = std::max(submit_max, us);
    }
    void add_complete(double us) { complete[completes++ % kWindow] = us; }
    void reset() { *this = WriteTimes{}; }

    static double quantile(const double* ring, uint64_t pushed, double q) {
        const uint32_t n = (uint32_t) std::min<uint64_t>(pushed, kWindow);
        if (n == 0) return 0;
        std::vector<double> v(ring, ring + n);
        const size_t k = (size_t) (q * (double) (n - 1) + 0.5);
        std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
        return v[k];
    }
    WriteTiming summary() const {
        WriteTiming t;
        t.samples = submits;
        t.window = (uint32_t) std::min<uint64_t>(submits, kWindow);
        t.submit_median_us = quantile(submit, submits, 0.5);
        t.submit_p90_us = quantile(submit, submits, 0.9);
        t.submit_max_us = submit_max;
        t.complete_median_us = quantile(complete, completes, 0.5);
        return t;
    }
};
}  // namespace

#if defined(_WIN32)
// ------------------------------------------------------------------------------------------------ Windows
namespace {
/// One vectored request issued as one overlapped request per iovec. It reports one completion once every part has
/// produced its packet (or failed to start). `remaining` counts the parts plus one guard the issuing thread holds
/// until it has started all of them, so the request cannot finish while parts are still being issued.
struct VecOp {
    uint64_t tag;
    uint64_t end;          // offset + length, to raise the file size after a write
    size_t remaining;
    uint64_t bytes;
    bool ok;
    int32_t error;
    bool write;
    double t0;             // start of the submission, for the write timing
};

/// One in-flight request. The OVERLAPPED is the first member so that a completion packet's OVERLAPPED* converts
/// back to the request it belongs to.
struct Req {
    OVERLAPPED ov;
    uint64_t tag;
    VecOp* vec;            // the vectored request this is a part of, or nullptr for a plain read
    uint32_t len;          // bytes this request asked for
};

/// The completion key of a posted packet that carries no request. A `wake` is turned into a WAKE_TAG completion
/// for the caller; the nudge of an immediate completion only says the internal buffer has something in it, and
/// never reaches the caller, so `wake()` keeps its meaning. The key of a real read is the one the file was
/// associated with (0) and it always carries an OVERLAPPED.
constexpr ULONG_PTR WAKE_KEY = 1;
constexpr ULONG_PTR NUDGE_KEY = 2;
constexpr uint32_t kStatusEndOfFile = 0xC0000011u;
constexpr uint32_t kStatusIoDeviceError = 0xC0000185u;
}  // namespace

struct DirectFile::Impl {
    HANDLE file = INVALID_HANDLE_VALUE;
    bool no_buffering = false;          // opened with FILE_FLAG_NO_BUFFERING
    bool writable = false;              // opened by open_rw
    HANDLE port = nullptr;
    std::atomic<uint64_t> size{0};
    std::atomic<uint64_t> bytes_w{0}, bytes_r{0};
    std::mutex mu;                      // guards everything below
    std::deque<Req*> free_reqs;
    std::vector<Req*> all_reqs;
    std::deque<Completion> immediate;   // completions ready to hand out: a read that hit end of file or failed
                                        // without a port packet, a finished vectored request, a wake, and any that
                                        // did not fit the last wait
    std::deque<Pending> queue;          // submitted, not yet issued
    size_t inflight = 0;                // requests whose completion packet has not been retrieved yet
    WriteTimes times;
    std::condition_variable cv;
    bool stop = false;
    std::vector<std::thread> pool;

    Req* take() {
        if (free_reqs.empty()) {
            Req* r = new Req();
            all_reqs.push_back(r);
            return r;
        }
        Req* r = free_reqs.front();
        free_reqs.pop_front();
        return r;
    }

    void issue(const Pending& p) {
        Req* r;
        {
            std::lock_guard<std::mutex> lk(mu);
            r = take();
            // Counted before the read starts: a read that finishes at once can have its packet retrieved by a
            // waiter before this thread would get the chance to record it, and a count that goes past zero leaves
            // close() waiting for a packet that has already been taken.
            ++inflight;
        }
        std::memset(&r->ov, 0, sizeof r->ov);
        r->ov.Offset = (DWORD) (p.offset & 0xFFFFFFFFull);
        r->ov.OffsetHigh = (DWORD) (p.offset >> 32);
        r->tag = p.tag;
        r->vec = nullptr;
        r->len = p.length;
        if (!ReadFile(file, p.buffer, p.length, nullptr, &r->ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                std::lock_guard<std::mutex> lk(mu);
                free_reqs.push_back(r);
                --inflight;   // a read the kernel never took produces no packet
                // at or past end of file: a zero-byte completion; anything else: a failed one
                const bool eof = e == ERROR_HANDLE_EOF;
                immediate.push_back(Completion{p.tag, 0, eof, eof ? 0 : (int32_t) e});
                PostQueuedCompletionStatus(port, 0, NUDGE_KEY, nullptr);   // tell a waiter the buffer has work
                return;
            }
        }
    }

    /// One part of `op` is done (its packet arrived or it never started). The last one turns the request into a
    /// completion in the buffer; `nudge` tells a waiter about it when this does not run inside `wait`.
    void finish_part_locked(VecOp* op, bool nudge) {
        if (--op->remaining != 0) return;
        if (op->write) {
            bytes_w += op->bytes;
            times.add_complete(now_us() - op->t0);
            if (op->ok && op->end > size.load()) {
                size = op->end;
            } else if (!op->ok && op->bytes > 0) {
                // part of a failed write may have extended the file: ask the file system
                LARGE_INTEGER sz;
                if (GetFileSizeEx(file, &sz)) size = (uint64_t) sz.QuadPart;
            }
        } else {
            bytes_r += op->bytes;
        }
        immediate.push_back(Completion{op->tag, (uint32_t) op->bytes, op->ok, op->error});
        delete op;
        if (nudge) PostQueuedCompletionStatus(port, 0, NUDGE_KEY, nullptr);
    }

    /// Issue a vectored request as one overlapped ReadFile/WriteFile per iovec at consecutive offsets.
    void issue_vec(const Pending& p) {
        const bool write = p.op == Op::Writev;
        VecOp* op = new VecOp{p.tag, p.offset + p.length, (size_t) p.iov_count + 1, 0, true, 0, write, now_us()};
        uint64_t at = p.offset;
        double blocked_us = 0;
        for (uint32_t i = 0; i < p.iov_count; ++i) {
            const DWORD len = (DWORD) p.iov[i].len;
            Req* r;
            {
                std::lock_guard<std::mutex> lk(mu);
                r = take();
                ++inflight;   // counted before the request starts, as in issue()
            }
            std::memset(&r->ov, 0, sizeof r->ov);
            r->ov.Offset = (DWORD) (at & 0xFFFFFFFFull);
            r->ov.OffsetHigh = (DWORD) (at >> 32);
            r->tag = p.tag;
            r->vec = op;
            r->len = (uint32_t) len;
            const double t0 = write ? now_us() : 0;
            const BOOL started = write ? WriteFile(file, p.iov[i].base, len, nullptr, &r->ov)
                                       : ReadFile(file, p.iov[i].base, len, nullptr, &r->ov);
            if (write) blocked_us += now_us() - t0;
            if (!started) {
                const DWORD e = GetLastError();
                if (e != ERROR_IO_PENDING) {
                    std::lock_guard<std::mutex> lk(mu);
                    free_reqs.push_back(r);
                    --inflight;   // a request the kernel never took produces no packet
                    // a read part at or past end of file adds no bytes; any other failure fails the request
                    if (write || e != ERROR_HANDLE_EOF) {
                        op->ok = false;
                        if (op->error == 0) op->error = (int32_t) e;
                    }
                    finish_part_locked(op, true);
                }
            }
            at += len;
        }
        std::lock_guard<std::mutex> lk(mu);
        if (write) times.add_submit(blocked_us);
        finish_part_locked(op, true);   // drop the issuing guard
    }

    /// Retrieve the packet of every request still in flight and hand it back to the free list. A packet is
    /// queued only once the kernel has stopped writing the OVERLAPPED and the caller's buffer, so after this no
    /// late completion can land in memory the caller has released. Cancelling keeps a teardown from waiting out
    /// requests nobody wants any more; a cancelled request still produces a packet.
    void drain() {
        if (file != INVALID_HANDLE_VALUE) CancelIoEx(file, nullptr);
        if (port == nullptr) return;
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(mu);
                if (inflight == 0) return;
            }
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            OVERLAPPED* ov = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(port, &bytes, &key, &ov, INFINITE);
            // A cancelled/failed request still supplies its OVERLAPPED and must be reaped before buffers are freed.
            if (ov == nullptr) {
                if (!ok) return;
                continue;
            }
            std::lock_guard<std::mutex> lk(mu);
            Req* r = (Req*) ov;
            // the issuing threads are gone, so their guards are released: the last part frees the request
            if (r->vec != nullptr && --r->vec->remaining == 0) delete r->vec;
            r->vec = nullptr;
            free_reqs.push_back(r);
            --inflight;
        }
    }

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            if (p.op == Op::Read) issue(p);
            else issue_vec(p);
            release_iov(p);
            lk.lock();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() {
    close();
    for (Req* r : impl_->all_reqs) delete r;
    delete impl_;
}

bool DirectFile::open(const std::string& path, std::string& err, int workers, bool mapped_elsewhere) {
    close();
    if (!valid_workers(workers, err)) return false;
    // NO_BUFFERING: the cache manager never holds these pages, so the table cannot grow into RAM. It is left out for
    // a file mapped elsewhere: while a file has a mapped view or cached reads, NTFS completes its unbuffered reads one
    // at a time, and its cached reads still run side by side.
    // RANDOM_ACCESS: no read-ahead. OVERLAPPED: many reads in flight, completed through the port below.
    const DWORD buffering = mapped_elsewhere ? 0 : FILE_FLAG_NO_BUFFERING;
    impl_->no_buffering = buffering != 0;
    impl_->file = CreateFileW(to_wide_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              buffering | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (impl_->file == INVALID_HANDLE_VALUE) {
        err = "DirectFile: cannot open " + path + " (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    return finish_open(path, err, workers);
}

bool DirectFile::open_rw(const std::string& path, std::string& err, int qd, bool create) {
    close();
    if (!valid_qd(qd, err)) return false;
    // WRITE_THROUGH with NO_BUFFERING: a completed write is on the device, not in a cache. Shared for reading only, so
    // a second writer cannot open the file. Writes inside the valid data length run asynchronously; the caller
    // zero-fills a new file once, which sets the valid data length without SetFileValidData's privilege.
    impl_->no_buffering = true;
    impl_->file = CreateFileW(to_wide_path(path).c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                              create ? OPEN_ALWAYS : OPEN_EXISTING,
                              FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_WRITE_THROUGH |
                                  FILE_FLAG_RANDOM_ACCESS,
                              nullptr);
    if (impl_->file == INVALID_HANDLE_VALUE) {
        impl_->no_buffering = false;
        err = "DirectFile: cannot open " + path + " for writing (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    impl_->writable = true;
    return finish_open(path, err, qd == 0 ? 16 : qd);
}

bool DirectFile::finish_open(const std::string& path, std::string& err, int workers) {
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(impl_->file, &sz)) {
        err = "DirectFile: cannot size " + path;
        close();
        return false;
    }
    impl_->size = (uint64_t) sz.QuadPart;
    impl_->bytes_w = 0;
    impl_->bytes_r = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->times.reset();
    }
    impl_->port = CreateIoCompletionPort(impl_->file, nullptr, 0, 1);
    if (impl_->port == nullptr) {
        err = "DirectFile: CreateIoCompletionPort failed (error " + std::to_string(GetLastError()) + ")";
        close();
        return false;
    }
    const int n = workers == 0 ? 16 : workers;
    try {
        impl_->pool.reserve(n);
        for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { impl_->worker(); });
    } catch (const std::exception& e) {
        close();
        err = "DirectFile: cannot start issuing threads: " + std::string(e.what());
        return false;
    }
    return true;
}

void DirectFile::close() {
    impl_->stop_pool();   // after this no thread is left that could issue another request
    impl_->drain();       // ... and every request already in flight has finished writing
    if (impl_->port != nullptr) CloseHandle(impl_->port);
    if (impl_->file != INVALID_HANDLE_VALUE) CloseHandle(impl_->file);
    impl_->port = nullptr;
    impl_->file = INVALID_HANDLE_VALUE;
    impl_->size = 0;
    impl_->writable = false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->immediate.clear();
    for (Pending& p : impl_->queue) release_iov(p);
    impl_->queue.clear();
    impl_->inflight = 0;   // the port is gone, so no packet is left to retrieve
}

bool DirectFile::is_open() const { return impl_->file != INVALID_HANDLE_VALUE; }
bool DirectFile::bypasses_cache() const { return is_open() && impl_->no_buffering; }
bool DirectFile::writable() const { return is_open() && impl_->writable; }
bool DirectFile::uses_kernel_aio() const { return false; }
uint64_t DirectFile::size() const { return impl_->size; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    const ReadRequest req{offset, buffer, length, tag};
    return submit_batch(&req, 1, err) == 1;
}

size_t DirectFile::submit_batch(const ReadRequest* reqs, size_t count, std::string& err) {
    if (count == 0) return 0;
    if (!is_open()) { err = "DirectFile: not open"; return 0; }
    for (size_t i = 0; i < count; ++i) {
        const ReadRequest& r = reqs[i];
        if (r.offset % alignment() || r.length % alignment() || ((uintptr_t) r.buffer) % alignment() || r.length == 0) {
            err = "DirectFile: unaligned request";
            return 0;
        }
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        for (size_t i = 0; i < count; ++i) impl_->queue.push_back(read_pending(reqs[i]));
    }
    if (count == 1) impl_->cv.notify_one();
    else impl_->cv.notify_all();
    return count;
}

bool DirectFile::submit_vec(const IoVec* iov, size_t n, uint64_t offset, uint64_t tag, bool write, std::string& err) {
    Pending p{};
    if (!prepare_vec(iov, n, offset, tag, write, p, err)) return false;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->queue.push_back(p);
    }
    impl_->cv.notify_one();
    return true;
}

bool DirectFile::sync(std::string& err) {
    if (!writable()) { err = "DirectFile: sync needs a file opened with open_rw"; return false; }
    if (!FlushFileBuffers(impl_->file)) {
        err = "DirectFile: FlushFileBuffers failed (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    return true;
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    if (max <= 0) return 0;
    using clock = std::chrono::steady_clock;
    const bool timed = timeout_ms >= 0;
    const auto deadline = clock::now() + std::chrono::milliseconds(timed ? timeout_ms : 0);
    int n = 0;
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(impl_->mu);
            while (n < max && !impl_->immediate.empty()) {
                out[n++] = impl_->immediate.front();
                impl_->immediate.pop_front();
            }
        }
        if (n > 0 || !is_open()) return n;   // hand out whatever is ready rather than waiting to fill `max`
        DWORD t = INFINITE;
        if (timed) {
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - clock::now()).count();
            t = (DWORD) (left > 0 ? left : 0);
        }
        // Packets are taken in batches of up to 64 whatever `max` is: a completion that does not fit the caller's
        // array goes into the buffer for the next call, so `out` never holds more than `max` and one call leaves
        // at most one batch behind in the buffer.
        OVERLAPPED_ENTRY entries[64];
        ULONG got = 0;
        if (!GetQueuedCompletionStatusEx(impl_->port, entries, 64, &got, t, FALSE)) return n;
        bool finished_vec = false;
        {
            std::lock_guard<std::mutex> lk(impl_->mu);
            for (ULONG i = 0; i < got; ++i) {
                if (entries[i].lpOverlapped == nullptr) {
                    // The nudge of an immediate completion is already represented by the buffered completion, so it
                    // is swallowed here; only a real wake is turned into a completion of its own.
                    if (entries[i].lpCompletionKey == WAKE_KEY) {
                        Completion w{WAKE_TAG, 0, true, 0};
                        if (n < max) out[n++] = w;
                        else impl_->immediate.push_back(w);
                    }
                    continue;
                }
                Req* r = (Req*) entries[i].lpOverlapped;
                const uint32_t status = (uint32_t) r->ov.Internal;   // an NTSTATUS
                const DWORD moved = entries[i].dwNumberOfBytesTransferred;
                if (r->vec != nullptr) {
                    // A part of a vectored request: it adds its bytes, and the last part puts the request's one
                    // completion into the buffer. An unbuffered write completes whole or fails.
                    VecOp* op = r->vec;
                    op->bytes += moved;
                    const bool part_ok = op->write ? (status == 0 && moved == r->len)
                                                   : (status == 0 || status == kStatusEndOfFile);
                    if (!part_ok) {
                        op->ok = false;
                        if (op->error == 0) op->error = (int32_t) (status != 0 ? status : kStatusIoDeviceError);
                    }
                    r->vec = nullptr;
                    impl_->free_reqs.push_back(r);
                    --impl_->inflight;
                    impl_->finish_part_locked(op, false);
                    finished_vec = true;
                    continue;
                }
                Completion c;
                c.tag = r->tag;
                c.bytes = moved;
                // STATUS_END_OF_FILE is a legal short read at the table's last page.
                c.ok = status == 0 || status == kStatusEndOfFile;
                c.error = c.ok ? 0 : (int32_t) status;
                if (c.ok) impl_->bytes_r += c.bytes;
                if (n < max) out[n++] = c;
                else impl_->immediate.push_back(c);
                impl_->free_reqs.push_back(r);
                --impl_->inflight;
            }
        }
        // A batch of nothing but nudges hands the caller nothing: keep waiting until the deadline instead of
        // reporting a completion-less wait that had time left. A finished vectored request sits in the buffer and
        // is picked up at the top of the loop.
        if (n > 0) return n;
        if (finished_vec) continue;
    }
}

void DirectFile::wake() {
    if (impl_->port != nullptr) PostQueuedCompletionStatus(impl_->port, 0, WAKE_KEY, nullptr);
}

#else
// ------------------------------------------------------------------------------------------------ POSIX / Linux AIO
namespace {
Completion pread_one(int fd, bool no_buffering, const Pending& p) {
    uint32_t total = 0;
    bool ok = true;
    int32_t error = 0;
    auto* dst = static_cast<uint8_t*>(p.buffer);
    while (total < p.length) {
        const ssize_t got = ::pread(fd, dst + total, p.length - total, (off_t) (p.offset + total));
        if (got < 0) {
            if (errno == EINTR) continue;
            ok = false;
            error = errno;
            total = 0;
            break;
        }
        if (got == 0) break;   // end of file
        total += (uint32_t) got;
        if (no_buffering && (total % DirectFile::alignment()) != 0) break;   // unaligned short O_DIRECT read is EOF
    }
    return Completion{p.tag, total, ok, error};
}

/// A vectored request done with blocking preadv/pwritev, starting `skip` bytes in (the part kernel AIO already
/// transferred when it came back short). Partial transfers are continued: a read stops at end of file, a write
/// only at an error, which fails it with the bytes that reached the file.
Completion vec_one(int fd, bool no_buffering, const Pending& p, uint64_t skip) {
    const bool write = p.op == Op::Writev;
    std::vector<iovec> v(p.iov_count);
    for (uint32_t i = 0; i < p.iov_count; ++i) v[i] = iovec{p.iov[i].base, p.iov[i].len};
    size_t first = 0;
    auto advance = [&](uint64_t bytes) {
        while (bytes > 0 && first < v.size()) {
            if (bytes >= v[first].iov_len) {
                bytes -= v[first].iov_len;
                ++first;
            } else {
                v[first].iov_base = static_cast<char*>(v[first].iov_base) + bytes;
                v[first].iov_len -= (size_t) bytes;
                bytes = 0;
            }
        }
    };
    advance(skip);
    uint64_t total = skip;
    Completion c{p.tag, 0, true, 0};
    while (first < v.size()) {
        const int cnt = (int) std::min<size_t>(v.size() - first, DirectFile::max_iovecs());
        const off_t at = (off_t) (p.offset + total);
        const ssize_t got = write ? ::pwritev(fd, &v[first], cnt, at) : ::preadv(fd, &v[first], cnt, at);
        if (got < 0) {
            if (errno == EINTR) continue;
            c.ok = false;
            c.error = errno;
            if (!write) total = 0;   // as pread_one: a failed read reports no bytes
            break;
        }
        if (got == 0) {
            if (write) {   // a write that makes no progress would loop forever
                c.ok = false;
                c.error = EIO;
            }
            break;         // a read: end of file
        }
        total += (uint64_t) got;
        advance((uint64_t) got);
        if (!write && no_buffering && (total % DirectFile::alignment()) != 0) break;   // unaligned short read is EOF
    }
    c.bytes = (uint32_t) total;
    return c;
}

/// Whether `BASALT_DIRECTFILE_NO_AIO` asks for the thread pool instead of kernel AIO.
bool aio_disabled_by_env() {
    const char* v = std::getenv("BASALT_DIRECTFILE_NO_AIO");
    return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
}

#if defined(__linux__)
static_assert(sizeof(IoVec) == sizeof(iovec) && offsetof(IoVec, base) == offsetof(iovec, iov_base) &&
                  offsetof(IoVec, len) == offsetof(iovec, iov_len),
              "IoVec must match struct iovec: kernel AIO reads the copied array directly");

int sys_io_setup(unsigned nr, aio_context_t* ctxp) { return (int) ::syscall(__NR_io_setup, nr, ctxp); }
int sys_io_destroy(aio_context_t ctx) { return (int) ::syscall(__NR_io_destroy, ctx); }
int sys_io_submit(aio_context_t ctx, long nr, iocb** iocbpp) { return (int) ::syscall(__NR_io_submit, ctx, nr, iocbpp); }
int sys_io_getevents(aio_context_t ctx, long min_nr, long max_nr, io_event* events, timespec* timeout) {
    return (int) ::syscall(__NR_io_getevents, ctx, min_nr, max_nr, events, timeout);
}
#endif
}  // namespace

// On Linux O_DIRECT files, requests are submitted asynchronously in batches directly to the kernel NVMe block layer
// via native kernel AIO (`io_submit` / `io_getevents` + `eventfd`) with zero worker-thread / futex thrashing. When
// `O_DIRECT` falls back to buffered I/O (e.g. `tmpfs`), kernel AIO is unavailable, or `BASALT_DIRECTFILE_NO_AIO=1`,
// a blocking `pread` / `preadv` / `pwritev` pool is used.
struct DirectFile::Impl {
    int fd = -1;
    bool no_buffering = false;
    bool writable = false;
    std::atomic<uint64_t> size{0};
    std::atomic<uint64_t> bytes_w{0}, bytes_r{0};
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::deque<Pending> queue;
    std::deque<Completion> done;
    WriteTimes times;
    bool stop = false;
    std::vector<std::thread> pool;

    /// A request is over: count its bytes, raise the size after a write past it, release its iovecs and queue
    /// its completion. Called with `mu` held.
    void finish_locked(Pending& p, const Completion& c) {
        if (p.op == Op::Writev) {
            bytes_w += c.bytes;
            if (c.ok) {
                if (p.offset + p.length > size.load()) size = p.offset + p.length;
            } else if (c.bytes > 0) {
                // part of a failed write may have extended the file: ask the file system
                struct stat st;
                if (fstat(fd, &st) == 0) size = (uint64_t) st.st_size;
            }
        } else {
            bytes_r += c.bytes;
        }
        release_iov(p);
        done.push_back(c);
    }

    /// Do a request with blocking calls, timing it if it is a write (the issuing thread blocks for all of it).
    Completion run_blocking(const Pending& p, double* write_us) const {
        if (p.op == Op::Read) return pread_one(fd, no_buffering, p);
        const double t0 = p.op == Op::Writev ? now_us() : 0;
        const Completion c = vec_one(fd, no_buffering, p, 0);
        if (p.op == Op::Writev) *write_us = now_us() - t0;
        return c;
    }

    /// `run_blocking` from a path that holds `mu`: the write timing is recorded right away.
    void run_blocking_locked(Pending& p) {
        double us = 0;
        const Completion c = run_blocking(p, &us);
        if (p.op == Op::Writev) {
            times.add_submit(us);
            times.add_complete(us);
        }
        finish_locked(p, c);
    }

    void clear_queue_locked() {
        for (Pending& p : queue) release_iov(p);
        queue.clear();
    }

#if defined(__linux__)
    bool use_aio = false;
    aio_context_t aio_ctx = 0;
    int efd = -1;
    size_t aio_inflight = 0;
    std::vector<iocb> aio_cbs;
    std::vector<Pending> aio_pend;   // the request in each slot, until its event is harvested
    std::vector<double> aio_t0;      // start of the io_submit of a write in this slot
    std::vector<uint32_t> aio_free;

    void nudge_efd() const {
        if (efd >= 0) {
            const uint64_t one = 1;
            if (::write(efd, &one, sizeof(one)) < 0) {}
        }
    }

    void drain_efd() const {
        if (efd < 0) return;
        uint64_t cnt = 0;
        while (::read(efd, &cnt, sizeof(cnt)) > 0) {}
    }

    /// Reads must lie inside the file to go to kernel AIO; writes may extend it.
    bool aio_eligible(const Pending& p) const {
        return p.op == Op::Writev || (p.offset < size.load() && p.offset + p.length <= size.load());
    }

    void issue_aio_locked() {
        while (!queue.empty()) {
            if (!aio_eligible(queue.front())) {
                Pending p = queue.front();
                queue.pop_front();
                if (p.offset >= size.load()) finish_locked(p, Completion{p.tag, 0, true, 0});
                else run_blocking_locked(p);   // a read across the end of the file
                nudge_efd();
                continue;
            }
            if (aio_free.empty()) break;

            constexpr int kMaxBatch = 256;
            iocb* ptrs[kMaxBatch];
            Pending staged[kMaxBatch];
            uint32_t slots[kMaxBatch];
            int batch = 0;
            bool has_write = false;
            while (batch < kMaxBatch && !queue.empty() && !aio_free.empty()) {
                const Pending& cand = queue.front();
                if (!aio_eligible(cand)) break;
                const uint32_t s = aio_free.back();
                aio_free.pop_back();
                staged[batch] = cand;
                slots[batch] = s;
                queue.pop_front();

                const Pending& p = staged[batch];
                iocb& cb = aio_cbs[s];
                std::memset(&cb, 0, sizeof(iocb));
                cb.aio_fildes = (uint32_t) fd;
                if (p.op == Op::Read) {
                    cb.aio_lio_opcode = IOCB_CMD_PREAD;
                    cb.aio_buf = (uint64_t) (uintptr_t) p.buffer;
                    cb.aio_nbytes = p.length;
                } else {
                    // the kernel copies the iovec array during io_submit; it stays allocated until the event anyway
                    cb.aio_lio_opcode = p.op == Op::Writev ? IOCB_CMD_PWRITEV : IOCB_CMD_PREADV;
                    cb.aio_buf = (uint64_t) (uintptr_t) p.iov;
                    cb.aio_nbytes = p.iov_count;
                    has_write = has_write || p.op == Op::Writev;
                }
                cb.aio_offset = (int64_t) p.offset;
                cb.aio_data = s;
                cb.aio_flags = IOCB_FLAG_RESFD;
                cb.aio_resfd = (uint32_t) efd;
                aio_pend[s] = p;
                ptrs[batch] = &cb;
                ++batch;
            }
            if (batch == 0) break;

            // A file system that cannot write asynchronously does the write inside io_submit; the time spent here
            // is what WriteTiming reports as the submission time.
            const double t0 = has_write ? now_us() : 0;
            int submitted = 0;
            for (;;) {
                submitted = sys_io_submit(aio_ctx, batch, ptrs);
                if (submitted < 0 && errno == EINTR) continue;
                break;
            }
            const int submit_errno = submitted < 0 ? errno : 0;
            if (has_write && submitted > 0) {
                const double dt = now_us() - t0;
                for (int i = 0; i < submitted; ++i) {
                    if (staged[i].op != Op::Writev) continue;
                    aio_t0[slots[i]] = t0;
                    times.add_submit(dt);
                }
            }
            if (submitted == batch) {
                aio_inflight += (size_t) batch;
                continue;
            }
            // A slot handed back without an event no longer owns the iovecs of its request: the request goes back
            // to the queue (or is done right here) and releases them itself.
            if (submitted > 0) {
                aio_inflight += (size_t) submitted;
                for (int i = batch - 1; i >= submitted; --i) {
                    aio_pend[slots[i]].iov = nullptr;
                    aio_free.push_back(slots[i]);
                    queue.push_front(staged[i]);
                }
                break;
            }
            // submitted <= 0
            const int err_no = submitted < 0 ? submit_errno : EAGAIN;
            for (int i = 0; i < batch; ++i) {
                aio_pend[slots[i]].iov = nullptr;
                aio_free.push_back(slots[i]);
            }
            if (err_no == EAGAIN) {
                for (int i = batch - 1; i >= 0; --i) queue.push_front(staged[i]);
                break;
            }
            // Fallback for filesystems that accept O_DIRECT open() but decline kernel AIO io_submit.
            for (int i = 0; i < batch; ++i) run_blocking_locked(staged[i]);
            nudge_efd();
        }
    }

    void harvest_aio_locked() {
        while (aio_inflight > 0) {
            io_event evs[128];
            timespec zero{0, 0};
            const int got = sys_io_getevents(aio_ctx, 0, 128, evs, &zero);
            if (got < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (got == 0) break;
            for (int i = 0; i < got; ++i) {
                const uint32_t s = (uint32_t) evs[i].data;
                const int64_t res = evs[i].res;
                Pending p = aio_pend[s];
                aio_pend[s].iov = nullptr;
                aio_free.push_back(s);
                --aio_inflight;
                Completion c{p.tag, 0, true, 0};
                if (res < 0) {
                    c.ok = false;
                    c.error = (int32_t) -res;
                } else if (p.op == Op::Writev && (uint64_t) res < p.length) {
                    // A short write (file size limit, full disk): continue where the kernel stopped, so the
                    // completion is either the whole write or the error that stopped it.
                    c = vec_one(fd, no_buffering, p, (uint64_t) res);
                } else {
                    c.bytes = (uint32_t) res;
                }
                if (p.op == Op::Writev) times.add_complete(now_us() - aio_t0[s]);
                finish_locked(p, c);
            }
        }
        if (!queue.empty() && !aio_free.empty()) issue_aio_locked();
    }

    void close_aio() {
        if (!use_aio) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            clear_queue_locked();
            while (aio_inflight > 0) {
                io_event evs[128];
                const long want = (long) (aio_inflight < 128 ? aio_inflight : 128);
                const int got = sys_io_getevents(aio_ctx, 1, want, evs, nullptr);
                if (got < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                for (int i = 0; i < got; ++i) {
                    const uint32_t s = (uint32_t) evs[i].data;
                    release_iov(aio_pend[s]);
                    aio_free.push_back(s);
                    --aio_inflight;
                }
            }
        }
        if (aio_ctx != 0) {
            (void) sys_io_destroy(aio_ctx);   // waits for anything still in flight, so the iovecs below are free
            aio_ctx = 0;
        }
        if (efd >= 0) {
            ::close(efd);
            efd = -1;
        }
        use_aio = false;
        aio_inflight = 0;
        for (Pending& p : aio_pend) release_iov(p);
        aio_cbs.clear();
        aio_pend.clear();
        aio_t0.clear();
        aio_free.clear();
    }
#endif

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv_work.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            double write_us = 0;
            const Completion c = run_blocking(p, &write_us);
            lk.lock();
            if (p.op == Op::Writev) {
                times.add_submit(write_us);
                times.add_complete(write_us);
            }
            // only a waiter that found the list empty is blocked, so only the first completion needs to wake it
            const bool was_empty = done.empty();
            finish_locked(p, c);
            if (was_empty) cv_done.notify_all();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() { close(); delete impl_; }

bool DirectFile::open(const std::string& path, std::string& err, int workers, bool mapped_elsewhere) {
    close();
    if (!valid_workers(workers, err)) return false;
    (void) mapped_elsewhere;   // a mapping of the file does not hold up O_DIRECT reads of it here
    impl_->no_buffering = true;
    impl_->fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (impl_->fd < 0 && errno == EINVAL) {
        // File systems without O_DIRECT (such as tmpfs, FUSE, or some ZFS/overlayfs mounts) return EINVAL: fall back
        // to buffered reads and report bypasses_cache() == false.
        impl_->no_buffering = false;
        impl_->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    }
    if (impl_->fd < 0) {
        impl_->no_buffering = false;
        err = "DirectFile: cannot open " + path;
        return false;
    }
    return finish_open(path, err, workers);
}

bool DirectFile::open_rw(const std::string& path, std::string& err, int qd, bool create) {
    close();
    if (!valid_qd(qd, err)) return false;
    const int flags = O_RDWR | O_CLOEXEC | (create ? O_CREAT : 0);
    impl_->no_buffering = true;
    impl_->fd = ::open(path.c_str(), flags | O_DIRECT, 0644);
    if (impl_->fd < 0 && errno == EINVAL) {
        // as in open(): no O_DIRECT on this file system, so buffered I/O and bypasses_cache() == false
        impl_->no_buffering = false;
        impl_->fd = ::open(path.c_str(), flags, 0644);
    }
    if (impl_->fd < 0) {
        const int e = errno;
        impl_->no_buffering = false;
        err = "DirectFile: cannot open " + path + " for writing (" + std::strerror(e) + ")";
        return false;
    }
    impl_->writable = true;
    return finish_open(path, err, qd == 0 ? 64 : qd);
}

bool DirectFile::finish_open(const std::string& path, std::string& err, int workers) {
    struct stat st;
    if (fstat(impl_->fd, &st) != 0) { err = "DirectFile: cannot size " + path; close(); return false; }
    impl_->size = (uint64_t) st.st_size;
    impl_->bytes_w = 0;
    impl_->bytes_r = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->times.reset();
    }
#if defined(__linux__)
    if (impl_->no_buffering && !aio_disabled_by_env()) {
        const uint32_t cap = (uint32_t) (workers == 0 ? 512 : workers);
        aio_context_t ctx = 0;
        const int efd = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        if (efd >= 0 && sys_io_setup(cap, &ctx) == 0) {
            impl_->use_aio = true;
            impl_->aio_ctx = ctx;
            impl_->efd = efd;
            impl_->aio_inflight = 0;
            impl_->aio_cbs.resize(cap);
            impl_->aio_pend.assign(cap, Pending{0, nullptr, 0, 0, Op::Read, 0, nullptr});
            impl_->aio_t0.assign(cap, 0.0);
            impl_->aio_free.resize(cap);
            for (uint32_t i = 0; i < cap; ++i) impl_->aio_free[i] = cap - 1 - i;
            return true;
        }
        if (efd >= 0) ::close(efd);
    }
#endif
    // Fallback pool (buffered I/O, environments without kernel AIO, or BASALT_DIRECTFILE_NO_AIO): one blocking
    // call per thread.
    const int n = workers == 0 ? 256 : workers;
    try {
        impl_->pool.reserve(n);
        for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { impl_->worker(); });
    } catch (const std::exception& e) {
        close();
        err = "DirectFile: cannot start issuing threads: " + std::string(e.what());
        return false;
    }
    return true;
}

void DirectFile::close() {
#if defined(__linux__)
    impl_->close_aio();
#endif
    impl_->stop_pool();
    if (impl_->fd >= 0) ::close(impl_->fd);
    impl_->fd = -1;
    impl_->no_buffering = false;
    impl_->writable = false;
    impl_->size = 0;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->done.clear();
    impl_->clear_queue_locked();
}

bool DirectFile::is_open() const { return impl_->fd >= 0; }
bool DirectFile::bypasses_cache() const { return is_open() && impl_->no_buffering; }
bool DirectFile::writable() const { return is_open() && impl_->writable; }
bool DirectFile::uses_kernel_aio() const {
#if defined(__linux__)
    return is_open() && impl_->use_aio;
#else
    return false;
#endif
}
uint64_t DirectFile::size() const { return impl_->size; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    const ReadRequest req{offset, buffer, length, tag};
    return submit_batch(&req, 1, err) == 1;
}

size_t DirectFile::submit_batch(const ReadRequest* reqs, size_t count, std::string& err) {
    if (count == 0) return 0;
    if (!is_open()) { err = "DirectFile: not open"; return 0; }
    for (size_t i = 0; i < count; ++i) {
        const ReadRequest& r = reqs[i];
        if (r.offset % alignment() || r.length % alignment() || ((uintptr_t) r.buffer) % alignment() || r.length == 0) {
            err = "DirectFile: unaligned request";
            return 0;
        }
    }
#if defined(__linux__)
    if (impl_->use_aio) {
        std::lock_guard<std::mutex> lk(impl_->mu);
        for (size_t i = 0; i < count; ++i) impl_->queue.push_back(read_pending(reqs[i]));
        impl_->issue_aio_locked();
        return count;
    }
#endif
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        for (size_t i = 0; i < count; ++i) impl_->queue.push_back(read_pending(reqs[i]));
    }
    if (count == 1) impl_->cv_work.notify_one();
    else impl_->cv_work.notify_all();
    return count;
}

bool DirectFile::submit_vec(const IoVec* iov, size_t n, uint64_t offset, uint64_t tag, bool write, std::string& err) {
    Pending p{};
    if (!prepare_vec(iov, n, offset, tag, write, p, err)) return false;
#if defined(__linux__)
    if (impl_->use_aio) {
        // With kernel AIO this thread runs io_submit; a file system that writes synchronously blocks it here.
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->queue.push_back(p);
        impl_->issue_aio_locked();
        return true;
    }
#endif
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->queue.push_back(p);
    }
    impl_->cv_work.notify_one();
    return true;
}

bool DirectFile::sync(std::string& err) {
    if (!writable()) { err = "DirectFile: sync needs a file opened with open_rw"; return false; }
    for (;;) {
        if (::fdatasync(impl_->fd) == 0) return true;
        if (errno == EINTR) continue;
        err = std::string("DirectFile: fdatasync failed (") + std::strerror(errno) + ")";
        return false;
    }
}

void DirectFile::wake() {
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->done.push_back(Completion{WAKE_TAG, 0, true, 0});
    }
#if defined(__linux__)
    if (impl_->use_aio) {
        impl_->nudge_efd();
        return;
    }
#endif
    impl_->cv_done.notify_all();
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    if (max <= 0 || !is_open()) return 0;
#if defined(__linux__)
    if (impl_->use_aio) {
        using clock = std::chrono::steady_clock;
        const bool timed = timeout_ms >= 0;
        const auto deadline = clock::now() + std::chrono::milliseconds(timed ? timeout_ms : 0);
        std::unique_lock<std::mutex> lk(impl_->mu);
        if (impl_->done.empty()) impl_->harvest_aio_locked();
        while (impl_->done.empty() && timeout_ms != 0 && impl_->fd >= 0) {
            impl_->drain_efd();
            impl_->harvest_aio_locked();
            if (!impl_->done.empty()) break;
            int wait_ms = -1;
            if (timed) {
                const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - clock::now()).count();
                if (left <= 0) break;
                wait_ms = (int) left;
            }
            const int efd = impl_->efd;
            lk.unlock();
            pollfd pfd{efd, POLLIN, 0};
            const int pr = ::poll(&pfd, 1, wait_ms);
            lk.lock();
            if (pr < 0 && errno != EINTR) break;
            impl_->harvest_aio_locked();
        }
        int n = 0;
        while (n < max && !impl_->done.empty()) {
            out[n++] = impl_->done.front();
            impl_->done.pop_front();
        }
        // Completions left over for a caller with a small `max`: another thread may be asleep on the eventfd whose
        // count this one drained, so signal it again rather than leave them until the next event.
        if (!impl_->done.empty()) impl_->nudge_efd();
        return n;
    }
#endif
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (impl_->done.empty() && timeout_ms != 0) {
        auto ready = [&] { return !impl_->done.empty(); };
        if (timeout_ms < 0) impl_->cv_done.wait(lk, ready);
        else impl_->cv_done.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    }
    int n = 0;
    while (n < max && !impl_->done.empty()) {
        out[n++] = impl_->done.front();
        impl_->done.pop_front();
    }
    return n;
}
#endif

// ------------------------------------------------------------------------------------------------ both platforms
bool DirectFile::submit_writev(const IoVec* iov, size_t n, uint64_t offset, uint64_t tag, std::string& err) {
    if (!is_open()) { err = "DirectFile: not open"; return false; }
    if (!impl_->writable) { err = "DirectFile::submit_writev: the file was not opened with open_rw"; return false; }
    return submit_vec(iov, n, offset, tag, true, err);
}

bool DirectFile::submit_readv(const IoVec* iov, size_t n, uint64_t offset, uint64_t tag, std::string& err) {
    if (!is_open()) { err = "DirectFile: not open"; return false; }
    return submit_vec(iov, n, offset, tag, false, err);
}

WriteTiming DirectFile::write_timing() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->times.summary();
}

double DirectFile::submit_latency_us() const { return write_timing().submit_median_us; }
uint64_t DirectFile::bytes_written() const { return impl_->bytes_w.load(std::memory_order_relaxed); }
uint64_t DirectFile::bytes_read() const { return impl_->bytes_r.load(std::memory_order_relaxed); }

}  // namespace basalt::platform
