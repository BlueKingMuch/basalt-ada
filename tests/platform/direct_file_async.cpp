#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/mapped_file.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#else
#include <sys/resource.h>
#include <unistd.h>
#endif
using basalt::platform::DirectFile;
using basalt::platform::Completion;
using basalt::platform::IoVec;

static void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
struct FileCloser { void operator()(std::FILE* f) const { std::fclose(f); } };

/// Reports a call that names its own failure. Handing `error.c_str()` straight to `check` would read the string
/// before the call that fills it, and that write can move the buffer, so the message is taken after it returned.
static void call_ok(bool ok, const std::string& error, const char* what) {
    if (!ok) throw std::runtime_error(error.empty() ? std::string(what) + ": failed" : error);
}

/// A path no other run of this test holds. mkstemp is POSIX; a name unique to this process and this call is what
/// the test needs. The build directory is where CMake points it, since a temporary directory is not always
/// writable for a test run from a build tree.
static std::string temp_path() {
#if defined(BASALT_TEST_TMPDIR)
    const std::string base = BASALT_TEST_TMPDIR;
#elif defined(_WIN32)
    char dir[MAX_PATH];
    const DWORD n = GetTempPathA((DWORD) sizeof dir, dir);
    const std::string base = (n > 0 && n < (DWORD) sizeof dir) ? std::string(dir, n) : std::string(".");
#else
    const std::string base = "/tmp";
#endif
#if defined(_WIN32)
    const unsigned long owner = (unsigned long) GetCurrentProcessId();
#else
    const unsigned long owner = (unsigned long) getpid();
#endif
    static std::atomic<unsigned> seq{0};
    return base + "/basalt-direct-test-" + std::to_string(owner) + "-" + std::to_string(seq++) + ".bin";
}

/// A test file of `page_count` alignment-sized pages and an aligned buffer with spare pages for reads that start
/// past the end of it. Both are released whichever way the test leaves.
struct Fixture {
    static constexpr unsigned spare = 8;
    std::string name;
    void* memory = nullptr;
    unsigned page_count = 0;

    Fixture(unsigned pages, char value) : page_count(pages) {
        const uint32_t page = DirectFile::alignment();
        name = temp_path();
        std::ofstream f(name, std::ios::binary);
        const std::string content((size_t) page_count * page, value);
        f.write(content.data(), (std::streamsize) content.size());
        check(f.is_open() && (bool) f, ("cannot write the test file to " + name).c_str());
        memory = DirectFile::alloc_aligned((size_t) (page_count + spare) * page);
        check(memory != nullptr, "buffer allocation");
    }
    ~Fixture() {
        DirectFile::free_aligned(memory);
        std::remove(name.c_str());
    }
    /// Page `i` of the buffer. Pages at or past `page_count` are scratch for reads beyond the end of the file, so
    /// a write that belongs to no completion cannot be mistaken for the data a real read must have left.
    char* at(size_t i) const { return static_cast<char*>(memory) + i * DirectFile::alignment(); }
};

/// Two opens of one file with a bounded issuing pool: reads stay positional, stay on the open that queued them,
/// and a close leaves neither an in-flight read nor a completion behind.
static void test_bounded_opens() {
    using namespace basalt::platform;
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 12;
    Fixture fx(pages, 0);
    {
        std::ofstream output(fx.name, std::ios::binary | std::ios::trunc);
        for (unsigned i = 0; i < pages; ++i) {
            const std::string content(page, (char) ('a' + i));
            output.write(content.data(), content.size());
        }
        check((bool) output, "cannot write the test contents");
    }
    DirectFile first, second;
    std::string error;
    call_ok(first.open(fx.name, error, 1), error, "open with one worker");
    call_ok(second.open(fx.name, error, 2), error, "open with two workers");
    check(first.size() == (uint64_t) pages * page && second.size() == first.size(), "size mismatch");
    // More outstanding requests than either pool has workers, at descending offsets: an open that shared a file
    // position shows up as the data of another tag, a pool that serialized as a completion that never comes.
    for (unsigned i = 0; i < pages; ++i) {
        DirectFile& f = i % 2 ? second : first;
        call_ok(f.submit((uint64_t) (pages - 1 - i) * page, fx.at(i), page, i, error), error, "submit");
    }
    std::vector<bool> seen(pages, false);
    for (DirectFile* f : {&first, &second}) {
        unsigned received = 0;
        while (received < pages / 2) {
            Completion batch[3];
            const int n = f->wait(batch, 3, 5000);
            check(n > 0, "completion timed out");
            for (int j = 0; j < n; ++j) {
                const auto& c = batch[j];
                check(c.tag < pages && !seen[c.tag], "completion repeated or wrong");
                check(c.ok && c.bytes == page, "completion failed");
                check((c.tag % 2 == 0) == (f == &first), "completion reached the wrong open");
                seen[c.tag] = true;
                ++received;
                for (unsigned k = 0; k < page; ++k)
                    check(fx.at(c.tag)[k] == (char) ('a' + pages - 1 - c.tag), "data mismatch");
            }
        }
    }
    // The expert source reads the pack through its own handle at the same time; these reads must not move it.
    std::unique_ptr<std::FILE, FileCloser> plain(open_file_utf8(fx.name, "rb"));
    check(plain != nullptr, "cannot open the file for positional reads");
    check(fseek64(plain.get(), page + 23) == 0, "cannot position the positional reader");
    call_ok(first.submit(0, fx.at(0), page, 100, error), error, "submit beside a positional reader");
    Completion c;
    check(first.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 100 && c.bytes == page && fx.at(0)[0] == 'a',
          "read beside a positional reader failed");
    check(std::ftell(plain.get()) == (long) page + 23, "the reads moved the positional reader");
    plain.reset();
    call_ok(second.submit(0, fx.at(1), page, 101, error), error, "read after the other handle closed");
    check(second.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 101 && c.bytes == page && fx.at(1)[0] == 'a',
          "closing the other handle invalidated this open");
    for (unsigned i = 0; i < pages; ++i)
        call_ok(second.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit before drain");
    second.close();
    std::memset(fx.memory, 0, (size_t) pages * page);
    call_ok(second.open(fx.name, error, 1), error, "reopen");
    check(second.wait(&c, 1, 0) == 0, "close left stale completions");
    call_ok(second.submit((pages - 1) * page, fx.at(0), page, 200, error), error, "reopened submit");
    check(second.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 200 && c.bytes == page && fx.at(0)[0] == 'l',
          "reopened read returned incorrect data");
    second.close();
    check(!second.submit(0, fx.at(0), page, 0, error), "closed file accepted a read that cannot complete");
    check(!second.open("basalt-direct-test-no-such-file.bin", error, 1) && !second.is_open(),
          "open of a missing file accepted");
    check(!second.open(fx.name, error, -1) && !second.is_open(), "negative worker count accepted");
    check(!second.open(fx.name, error, 257) && !second.is_open(), "excessive worker count accepted");
}

/// A file the process also maps and reads through a cached descriptor, read with either open: every read completes
/// once with the file's bytes, including the short last page and reads past the end.
static void test_mapped_elsewhere() {
    using namespace basalt::platform;
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 40, tail = 123, past_end = 4;
    Fixture fx(pages + 1, 0);
    {
        std::ofstream output(fx.name, std::ios::binary | std::ios::trunc);
        for (unsigned i = 0; i < pages; ++i) {
            const std::string content(page, (char) ('A' + i % 26));
            output.write(content.data(), content.size());
        }
        const std::string last(tail, 'z');
        output.write(last.data(), last.size());
        check((bool) output, "cannot write the test contents");
    }
    const uint64_t file_bytes = (uint64_t) pages * page + tail;
    // The other users: a view whose pages are touched, and a cached descriptor that has read and stays open.
    std::string why;
    std::optional<MappedFile> view = MappedFile::open_ro(fx.name, &why);
    check(view.has_value() && view->size() == file_bytes, "cannot map the test file");
    unsigned sum = 0;
    for (uint64_t i = 0; i < file_bytes; i += page) sum += view->data()[i];
    check(sum > 0, "the mapped view reads as zeros");
    struct Fd { int fd; ~Fd() { close_fd(fd); } } cached{open_fd_utf8(fx.name)};
    check(cached.fd >= 0, "cannot open a cached descriptor");
    char head[64];
    check(pread_all(cached.fd, head, sizeof head, page + 5) && head[0] == 'B', "the cached read failed");
    for (bool mapped : {false, true}) {
        DirectFile f;
        std::string error;
        call_ok(f.open(fx.name, error, 2, mapped), error, "open beside a mapping");
        check(f.size() == file_bytes, "size mismatch beside a mapping");
        const unsigned reads = pages + 1 + past_end;   // the short last page, whole pages, then past the end
        std::memset(fx.memory, 0, (size_t) reads * page);
        for (unsigned i = 0; i < reads; ++i) {
            const unsigned at = i <= pages ? pages - i : pages + 1 + (i - pages);
            call_ok(f.submit((uint64_t) at * page, fx.at(i), page, i, error), error, "submit beside a mapping");
        }
        std::vector<bool> seen(reads, false);
        unsigned received = 0;
        while (received < reads) {
            Completion batch[8];
            const int n = f.wait(batch, 8, 5000);
            check(n > 0, "completion timed out beside a mapping");
            for (int j = 0; j < n; ++j) {
                const Completion& c = batch[j];
                check(c.tag < reads && !seen[c.tag], "completion repeated or wrong beside a mapping");
                seen[c.tag] = true;
                ++received;
                check(c.ok, "read failed beside a mapping");
                if (c.tag == 0) {
                    check(c.bytes == tail && fx.at(0)[0] == 'z' && fx.at(0)[tail - 1] == 'z', "short last page wrong");
                } else if (c.tag <= pages) {
                    const char want = (char) ('A' + (pages - c.tag) % 26);
                    check(c.bytes == page && fx.at(c.tag)[0] == want && fx.at(c.tag)[page - 1] == want,
                          "page data wrong beside a mapping");
                } else {
                    check(c.bytes == 0, "a read past the end returned bytes");
                }
            }
        }
        Completion extra;
        check(f.wait(&extra, 1, 0) == 0, "extra completion beside a mapping");
        f.close();
    }
    check(view->data()[file_bytes - 1] == 'z', "the view changed under the reads");
}

#if defined(_WIN32)
// ----------------------------------------------------------------------------------- Windows stress tests

/// The same descriptor serves concurrent positional reads without mixing offsets, including a short final sector.
static void test_unbuffered_descriptor() {
    namespace fp = basalt::platform;
    const size_t page = 4096, pages = 64;
    Fixture fx((unsigned) pages, 'x');
    std::string expected(page * pages + 17, 'z');
    for (size_t i = 0; i < pages; ++i)
        std::memset(expected.data() + i * page, (int) (i + 1), page);
    {
        std::ofstream f(fx.name, std::ios::binary | std::ios::trunc);
        f.write(expected.data(), (std::streamsize) expected.size());
        check((bool) f, "write positional fixture");
    }
    for (bool by_path : {false, true}) {
        const int cached = fp::open_fd_utf8(fx.name);
        check(cached >= 0, "open cached descriptor");
        const int fd = by_path ? fp::open_unbuffered(fx.name) : fp::open_unbuffered(cached);
        fp::close_fd(cached);
        check(fd >= 0, "open unbuffered descriptor");
        struct Close { int fd; ~Close() { fp::close_fd(fd); } } close{fd};
        std::atomic<bool> correct{true};
        std::vector<std::thread> readers;
        for (size_t w = 0; w < 8; ++w) readers.emplace_back([&, w] {
            for (int rep = 0; rep < 20; ++rep)
                for (size_t i = w; i < pages; i += 8) {
                    char* dst = fx.at(i);
                    if (fp::pread(fd, dst, page, i * page) != (int64_t) page ||
                        std::memcmp(dst, expected.data() + i * page, page) != 0) correct.store(false);
                }
        });
        for (auto& r : readers) r.join();
        check(correct.load(), "concurrent positional read bytes differ");
        check(fp::pread(fd, fx.at(pages), page, pages * page) == 17, "short final sector");
        check(std::memcmp(fx.at(pages), expected.data() + pages * page, 17) == 0, "short sector data");
        check(fp::pread(fd, fx.at(pages + 1), page, (pages + 1) * page) == 0, "read beyond EOF");
        check(fp::pread(fd, fx.memory, page, 1) == -1, "unaligned direct offset accepted");
        check(fp::pread(fd, fx.memory, 1, 0) == -1, "unaligned direct size accepted");
    }
    const int cached = fp::open_fd_utf8(fx.name);
    check(cached >= 0, "reopen cached descriptor");
    char byte = 0;
    const int64_t got = fp::pread(cached, &byte, 1, page + 1);
    fp::close_fd(cached);
    check(got == 1 && byte == expected[page + 1], "reused descriptor kept direct mode");
}

/// `close` must not return while a read can still write: a caller that abandons a prefill releases its buffers as
/// soon as close returns. No read here is ever waited on, so all of them are still queued or in flight when close
/// runs.
static void test_close_with_reads_in_flight() {
    const uint32_t page = DirectFile::alignment();
    const unsigned pages = 128;   // more than the issuers can have finished by the time close runs
    Fixture fx(pages, 'x');
    DirectFile f;
    std::string error;
    call_ok(f.open(fx.name, error), error, "open");
    for (unsigned i = 0; i < pages; ++i)
        call_ok(f.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit");
    f.close();
    check(!f.is_open(), "close left the file open");
    // No write, late completion or otherwise, may land in the caller's buffer once close has returned.
    std::memset(fx.memory, 0, (size_t) pages * page);
    Sleep(200);
    for (unsigned i = 0; i < pages; ++i)
        check(fx.at(i)[0] == 0 && fx.at(i)[page - 1] == 0, "a read wrote into the buffer after close");
    // close() reaped the requests back into the free list, so these cycles reuse them: a request handed out
    // twice would put two reads on one OVERLAPPED and lose or repeat a completion.
    for (int cycle = 0; cycle < 3; ++cycle) {
        call_ok(f.open(fx.name, error), error, "reopen");
        for (unsigned i = 0; i < pages; ++i)
            call_ok(f.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit after reopen");
        std::vector<bool> seen(pages, false);
        unsigned got = 0;
        while (got < pages) {
            Completion c[16];
            const int n = f.wait(c, 16, 1000);
            check(n > 0, "completion timeout after reopen");
            for (int i = 0; i < n; ++i) {
                check(c[i].tag < pages && !seen[c[i].tag], "wrong or repeated completion after reopen");
                seen[c[i].tag] = true; ++got;
                check(c[i].ok && c[i].bytes == page, "incorrect completion after reopen");
                check(fx.at(c[i].tag)[0] == 'x' && fx.at(c[i].tag)[page - 1] == 'x', "read data mismatch after reopen");
            }
        }
        f.close();
        Completion extra;
        check(f.wait(&extra, 1, 0) == 0, "stale completion after close");
    }
}

/// Hand the completions of a mixed workload through an array of `max` slots followed by guard slots: nothing may
/// be written outside the slots, every completion arrives exactly once, and the caller sees only the wakes it
/// asked for, never the nudge left behind by a read that finished inside the backend.
static void test_wait_bounds_and_wakes(unsigned max) {
    const uint32_t page = DirectFile::alignment();
    const unsigned pages = 24, past_end = Fixture::spare, wakes = 3;
    Fixture fx(pages, 'y');
    DirectFile f;
    std::string error;
    call_ok(f.open(fx.name, error), error, "open");
    for (unsigned i = 0; i < pages; ++i)
        call_ok(f.submit((uint64_t) i * page, fx.at(i), page, i, error), error, "submit");
    // Reads starting past the end of the file finish inside the backend rather than as a packet of their own, and
    // each still owes exactly one completion.
    const uint64_t eof_tag = 900;
    for (unsigned i = 0; i < past_end; ++i)
        call_ok(f.submit((uint64_t) (pages + 4 + i) * page, fx.at(pages + i), page, eof_tag + i, error),
                error, "submit past the end of the file");
    for (unsigned i = 0; i < wakes; ++i) f.wake();

    constexpr unsigned slots = 32;
    Completion buf[slots];
    std::vector<bool> seen(pages, false), seen_end(past_end, false);
    unsigned real = 0, ended = 0, woken = 0, empty = 0;
    while (real < pages || ended < past_end || woken < wakes) {
        for (unsigned i = 0; i < slots; ++i) buf[i] = Completion{};
        const int n = f.wait(buf, (int) max, 1000);
        check(n >= 0 && n <= (int) max, "wait returned more completions than max");
        for (unsigned i = max; i < slots; ++i)
            check(buf[i].tag == 0 && buf[i].bytes == 0 && !buf[i].ok, "wait wrote past max");
        if (n == 0) ++empty; else empty = 0;
        check(empty < 10, "wait stopped making progress");
        for (int i = 0; i < n; ++i) {
            if (buf[i].tag == DirectFile::WAKE_TAG) {
                check(buf[i].ok && buf[i].bytes == 0, "a wake completion is wrong");
                ++woken;
                continue;
            }
            if (buf[i].tag >= eof_tag && buf[i].tag < eof_tag + past_end) {
                check(!seen_end[buf[i].tag - eof_tag], "a read past the end completed twice");
                seen_end[buf[i].tag - eof_tag] = true; ++ended;
                continue;
            }
            check(buf[i].tag < pages && !seen[buf[i].tag], "wrong or repeated completion");
            seen[buf[i].tag] = true; ++real;
            check(buf[i].ok && buf[i].bytes == page, "incorrect read completion");
            check(fx.at(buf[i].tag)[0] == 'y' && fx.at(buf[i].tag)[page - 1] == 'y', "read data mismatch");
        }
    }
    check(woken == wakes, "a wake was lost or an internal nudge reached the caller");
    check(ended == past_end, "a read past the end of the file did not complete exactly once");
    Completion extra;
    check(f.wait(&extra, 1, 0) == 0, "extra completion after every one was returned");
    f.close();
}
#else
/// On file systems that reject O_DIRECT with EINVAL (such as tmpfs under /dev/shm), DirectFile falls back to buffered
/// reads, reports bypasses_cache() == false, and preserves the exact read / short-EOF / past-EOF contract.
static void test_buffered_fallback_on_tmpfs() {
    const uint32_t page = DirectFile::alignment();
    constexpr unsigned pages = 4, tail = 29;
    const std::string path = "/dev/shm/basalt-direct-tmpfs-test-" + std::to_string((unsigned long) getpid()) + ".bin";
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) return;   // /dev/shm unavailable or read-only in this environment
        for (unsigned i = 0; i < pages; ++i) {
            const std::string chunk(page, (char) ('a' + i));
            out.write(chunk.data(), (std::streamsize) chunk.size());
        }
        const std::string last(tail, 'Z');
        out.write(last.data(), (std::streamsize) last.size());
        if (!out) {
            std::remove(path.c_str());
            return;
        }
    }
    struct Cleanup {
        std::string p;
        void* mem = nullptr;
        ~Cleanup() {
            DirectFile::free_aligned(mem);
            std::remove(p.c_str());
        }
    } cleanup{path, DirectFile::alloc_aligned((size_t) (pages + 2) * page)};
    check(cleanup.mem != nullptr, "tmpfs fallback buffer allocation");
    // Only assert bypasses_cache() == false when this mount actually rejects O_DIRECT.
    const int probe = basalt::platform::open_unbuffered(path);
    const bool rejects_direct = probe < 0;
    if (probe >= 0) basalt::platform::close_fd(probe);

    DirectFile f;
    std::string error;
    call_ok(f.open(path, error, 2), error, "open on /dev/shm tmpfs");
    check(f.is_open(), "tmpfs DirectFile not open");
    check(f.size() == (uint64_t) pages * page + tail, "tmpfs DirectFile size mismatch");
    if (rejects_direct) check(!f.bypasses_cache(), "tmpfs buffered fallback reported bypasses_cache() == true");

    const unsigned reads = pages + 2;   // full pages, short last page, and one past EOF
    std::memset(cleanup.mem, 0, (size_t) reads * page);
    for (unsigned i = 0; i < reads; ++i)
        call_ok(f.submit((uint64_t) i * page, static_cast<char*>(cleanup.mem) + (size_t) i * page, page, i, error),
                error, "tmpfs submit");
    std::vector<bool> seen(reads, false);
    unsigned got = 0;
    while (got < reads) {
        Completion batch[8];
        const int n = f.wait(batch, 8, 5000);
        check(n > 0, "tmpfs completion timeout");
        for (int i = 0; i < n; ++i) {
            const Completion& c = batch[i];
            check(c.tag < reads && !seen[c.tag], "tmpfs wrong or repeated completion");
            seen[c.tag] = true;
            ++got;
            check(c.ok, "tmpfs read failed");
            const char* p = static_cast<const char*>(cleanup.mem) + (size_t) c.tag * page;
            if (c.tag < pages) {
                const char want = (char) ('a' + c.tag);
                check(c.bytes == page && p[0] == want && p[page - 1] == want, "tmpfs page data mismatch");
            } else if (c.tag == pages) {
                check(c.bytes == tail && p[0] == 'Z' && p[tail - 1] == 'Z', "tmpfs short EOF mismatch");
            } else {
                check(c.bytes == 0, "tmpfs past-EOF read returned bytes");
            }
        }
    }
    f.close();
    check(!f.is_open() && !f.bypasses_cache(), "tmpfs close left state dirty");
    std::cout << "direct_file_async: passed Linux /dev/shm buffered fallback (rejects_direct="
              << (rejects_direct ? "true" : "false") << ")\n";
}
#endif

// ----------------------------------------------------------------------------------- vectored writes and reads

/// The bytes a test expects at file page `page`: a fill that differs per page and per `seed`, with the page number
/// in front so a page that landed at the wrong offset cannot pass for the right one.
static void fill_page(char* dst, uint64_t page, unsigned seed) {
    const uint32_t size = DirectFile::alignment();
    std::memset(dst, (int) (1 + (page * 37 + seed) % 251), size);
    std::memcpy(dst, &page, sizeof page);
    std::memcpy(dst + sizeof page, &seed, sizeof seed);
}

static bool page_is(const char* src, uint64_t page, unsigned seed) {
    std::vector<char> want(DirectFile::alignment());
    fill_page(want.data(), page, seed);
    return std::memcmp(src, want.data(), want.size()) == 0;
}

/// Wait until `n` completions (wakes aside) have arrived.
static std::vector<Completion> collect(DirectFile& f, size_t n, const char* what) {
    std::vector<Completion> got;
    while (got.size() < n) {
        Completion c[16];
        const int k = f.wait(c, 16, 5000);
        check(k > 0, what);
        for (int i = 0; i < k; ++i)
            if (c[i].tag != DirectFile::WAKE_TAG) got.push_back(c[i]);
    }
    return got;
}

/// The iovecs of one request: `n` buffers of 1..3 pages that are not contiguous in memory and appear in reverse
/// memory order, so a backend that treated the list as one buffer or lost its order writes the wrong pages.
struct Scatter {
    std::vector<basalt::platform::IoVec> iov;
    std::vector<uint64_t> first_page;   // file page of the start of each iovec, relative to the request
    uint64_t pages = 0;
};

static Scatter make_scatter(char* arena, size_t arena_pages, size_t n, bool one_page_each) {
    const uint32_t page = DirectFile::alignment();
    Scatter s;
    std::vector<size_t> lens(n);
    size_t need = 0;
    for (size_t k = 0; k < n; ++k) {
        lens[k] = one_page_each ? 1 : 1 + k % 3;
        need += lens[k] + 1;   // a page of gap after each buffer
    }
    check(need <= arena_pages, "scatter arena too small");
    // memory: buffer k sits at a descending address; file: buffer k follows buffer k-1
    size_t mem = need;
    for (size_t k = 0; k < n; ++k) {
        mem -= lens[k] + 1;
        s.iov.push_back({arena + mem * page, lens[k] * page});
        s.first_page.push_back(s.pages);
        s.pages += lens[k];
    }
    return s;
}

/// Writes with 1, 5 and 64 iovecs at their own file ranges, read back by vectored reads split another way and by
/// a plain read-only open; sizes, counters and write timing follow the requests.
static void test_vectored_roundtrip() {
    using namespace basalt::platform;
    const uint32_t page = DirectFile::alignment();
    const size_t arena_pages = 512;
    Fixture fx(1, 0);   // only for the name and the cleanup; the rw open recreates the file
    std::remove(fx.name.c_str());
    char* src = static_cast<char*>(DirectFile::alloc_aligned(arena_pages * page));
    char* dst = static_cast<char*>(DirectFile::alloc_aligned(arena_pages * page));
    struct Free { char* a; char* b; ~Free() { DirectFile::free_aligned(a); DirectFile::free_aligned(b); } } free_{src, dst};
    check(src != nullptr && dst != nullptr, "vectored buffer allocation");

    DirectFile f;
    std::string error;
    check(!f.open_rw(fx.name, error, 8, false) && !f.is_open(), "open_rw of a missing file without create accepted");
    check(!f.open_rw(fx.name, error, 257, true) && !f.is_open(), "excessive qd accepted");
    call_ok(f.open_rw(fx.name, error, 8, true), error, "open_rw with create");
    check(f.is_open() && f.writable() && f.size() == 0, "a new rw file is not open, writable and empty");
    std::cout << "direct_file_async: rw open bypasses_cache=" << f.bypasses_cache()
              << " kernel_aio=" << f.uses_kernel_aio() << "\n";

    const size_t counts[] = {1, 5, 64};
    const uint64_t bases[] = {0, 8, 32};   // file page of each request
    uint64_t written = 0, read = 0, end = 0;
    for (int r = 0; r < 3; ++r) {
        const unsigned seed = 10 + r;
        Scatter w = make_scatter(src, arena_pages, counts[r], false);
        for (size_t k = 0; k < w.iov.size(); ++k)
            for (size_t j = 0; j < w.iov[k].len / page; ++j)
                fill_page(static_cast<char*>(w.iov[k].base) + j * page, bases[r] + w.first_page[k] + j, seed);
        call_ok(f.submit_writev(w.iov.data(), w.iov.size(), bases[r] * page, 100 + r, error), error, "submit_writev");
        w.iov.clear();   // the array may go away once submit returns
        const Completion c = collect(f, 1, "writev completion timed out")[0];
        check(c.tag == (uint64_t) (100 + r) && c.ok && c.error == 0 && c.bytes == w.pages * page,
              "writev completion is wrong");
        written += w.pages * page;
        end = std::max<uint64_t>(end, (bases[r] + w.pages) * page);
        check(f.size() == end, "size did not follow the writes");

        // read back with one page per iovec, in another memory layout
        Scatter rd = make_scatter(dst, arena_pages, (size_t) w.pages, true);
        std::memset(dst, 0, arena_pages * page);
        call_ok(f.submit_readv(rd.iov.data(), rd.iov.size(), bases[r] * page, 200 + r, error), error, "submit_readv");
        const Completion rc = collect(f, 1, "readv completion timed out")[0];
        check(rc.tag == (uint64_t) (200 + r) && rc.ok && rc.bytes == w.pages * page, "readv completion is wrong");
        read += w.pages * page;
        for (size_t k = 0; k < rd.iov.size(); ++k)
            check(page_is(static_cast<char*>(rd.iov[k].base), bases[r] + rd.first_page[k], seed), "readv data mismatch");
    }
    check(f.bytes_written() == written && f.bytes_read() == read, "byte counters do not match the requests");
    const WriteTiming t = f.write_timing();
    check(t.samples == 3 && t.window == 3 && t.submit_median_us >= 0 && t.complete_median_us > 0,
          "write timing did not count the writes");
    check(f.submit_latency_us() == t.submit_median_us, "submit_latency_us is not the median");
    call_ok(f.sync(error), error, "sync");
    f.close();   // Windows shares the rw handle for reading only, so the reader below needs it closed
    check(!f.is_open() && !f.writable(), "close left the rw file open");

    // the plain read path of another open sees the same bytes
    DirectFile ro;
    call_ok(ro.open(fx.name, error, 2), error, "read-only open of the written file");
    check(ro.size() == end && !ro.writable(), "read-only open size or mode");
    std::string why;
    basalt::platform::IoVec one{dst, page};
    check(!ro.submit_writev(&one, 1, 0, 1, why) && !why.empty(), "a read-only open accepted a write");
    check(!ro.sync(why), "a read-only open accepted sync");
    call_ok(ro.submit(40 * page, dst, page, 7, error), error, "plain read of a written page");
    const Completion pc = collect(ro, 1, "plain read timed out")[0];
    check(pc.ok && pc.bytes == page && page_is(dst, 40, 12), "plain read of a written page differs");
    check(ro.bytes_read() == page && ro.bytes_written() == 0, "read-only counters");
    ro.close();
    // reopen without create: the file keeps its size and data, and the counters start over
    call_ok(f.open_rw(fx.name, error, 0, false), error, "reopen rw");
    check(f.size() == end && f.bytes_written() == 0 && f.bytes_read() == 0 && f.write_timing().samples == 0,
          "reopen did not start fresh");
    f.close();
}

/// Requests that break the alignment contract are refused with a message and queue nothing.
static void test_vectored_contract() {
    using namespace basalt::platform;
    const uint32_t page = DirectFile::alignment();
    Fixture fx(4, 'q');
    DirectFile f;
    std::string error;
    IoVec good{fx.at(0), page};
    check(!f.submit_writev(&good, 1, 0, 1, error) && !error.empty(), "a closed file accepted a write");
    call_ok(f.open_rw(fx.name, error, 4), error, "open_rw");
    struct Case { IoVec v; size_t n; uint64_t offset; const char* what; };
    const Case cases[] = {
        {{fx.at(0), page}, 1, 1, "unaligned offset"},
        {{fx.at(0), page}, 1, 512, "sector- but not page-aligned offset"},
        {{fx.at(0) + 8, page}, 1, 0, "unaligned address"},
        {{fx.at(0), 100}, 1, 0, "unaligned length"},
        {{fx.at(0), 0}, 1, 0, "empty iovec"},
        {{nullptr, page}, 1, 0, "null buffer"},
        {{fx.at(0), page}, 0, 0, "no iovecs"},
        {{fx.at(0), page}, DirectFile::max_iovecs() + 1, 0, "too many iovecs"},
    };
    std::vector<IoVec> many(DirectFile::max_iovecs() + 1);
    for (const Case& c : cases) {
        for (IoVec& v : many) v = c.v;
        for (bool write : {true, false}) {
            error.clear();
            const bool queued = write ? f.submit_writev(many.data(), c.n, c.offset, 1, error)
                                      : f.submit_readv(many.data(), c.n, c.offset, 1, error);
            if (queued || error.empty()) throw std::runtime_error(std::string("accepted: ") + c.what);
        }
    }
    check(!f.submit_writev(nullptr, 1, 0, 1, error), "a null iovec array was accepted");
    Completion c;
    check(f.wait(&c, 1, 50) == 0, "a refused request produced a completion");
    check(f.bytes_written() == 0 && f.write_timing().samples == 0, "a refused request was counted");
    f.close();
}

/// Reads stop at end of file; a write cut short by a file size limit is continued and fails with what reached the
/// file (Linux, where RLIMIT_FSIZE makes the kernel return a short count).
static void test_vectored_eof_and_short_write() {
    using namespace basalt::platform;
    const uint32_t page = DirectFile::alignment();
    Fixture fx(1, 0);
    std::remove(fx.name.c_str());
    char* buf = static_cast<char*>(DirectFile::alloc_aligned(16 * page));
    struct Free { char* p; ~Free() { DirectFile::free_aligned(p); } } free_{buf};
    check(buf != nullptr, "eof buffer allocation");
    DirectFile f;
    std::string error;
    call_ok(f.open_rw(fx.name, error, 2, true), error, "open_rw");
    for (uint64_t i = 0; i < 5; ++i) fill_page(buf + i * page, i, 3);
    IoVec w[2] = {{buf, 2 * (size_t) page}, {buf + 2 * page, 3 * (size_t) page}};
    call_ok(f.submit_writev(w, 2, 0, 1, error), error, "writev of five pages");
    Completion c = collect(f, 1, "writev timed out")[0];
    check(c.ok && c.bytes == 5 * page && f.size() == 5 * page, "five-page write");

    // four pages from page 3: two exist; from page 5 and page 9: none
    std::memset(buf, 0, 16 * page);
    IoVec r[4] = {{buf, page}, {buf + 1 * page, page}, {buf + 2 * page, page}, {buf + 3 * page, page}};
    call_ok(f.submit_readv(r, 4, 3 * page, 2, error), error, "readv across the end");
    c = collect(f, 1, "readv across the end timed out")[0];
    check(c.ok && c.bytes == 2 * page && page_is(buf, 3, 3) && page_is(buf + page, 4, 3), "readv across the end");
    for (uint64_t at : {5u, 9u}) {
        call_ok(f.submit_readv(r, 4, at * page, 3, error), error, "readv past the end");
        c = collect(f, 1, "readv past the end timed out")[0];
        check(c.ok && c.bytes == 0, "readv past the end returned bytes");
    }
#if !defined(_WIN32)
    // A limit of 7 pages and a write of pages 5..8: the kernel takes two pages, the rest fails with EFBIG.
    std::signal(SIGXFSZ, SIG_IGN);
    rlimit old{};
    check(getrlimit(RLIMIT_FSIZE, &old) == 0, "getrlimit");
    if (old.rlim_max == RLIM_INFINITY || old.rlim_max >= 7 * page) {
        for (uint64_t i = 0; i < 4; ++i) fill_page(buf + i * page, 5 + i, 4);
        IoVec sw{buf, 4 * (size_t) page};
        rlimit lim = old;
        lim.rlim_cur = 7 * page;
        check(setrlimit(RLIMIT_FSIZE, &lim) == 0, "setrlimit");
        const bool queued = f.submit_writev(&sw, 1, 5 * page, 4, error);
        std::vector<Completion> got;
        if (queued) got = collect(f, 1, "short write timed out");
        check(setrlimit(RLIMIT_FSIZE, &old) == 0, "restore rlimit");
        call_ok(queued, error, "submit short write");
        c = got[0];
        check(!c.ok && c.error == EFBIG && c.bytes == 2 * page, "a short write did not fail with the bytes written");
        check(f.size() == 7 * page, "the size does not include the part of the failed write that was taken");
        std::memset(buf, 0, 4 * page);
        IoVec rr{buf, 2 * (size_t) page};
        call_ok(f.submit_readv(&rr, 1, 5 * page, 5, error), error, "read the short write back");
        c = collect(f, 1, "read of the short write timed out")[0];
        check(c.ok && c.bytes == 2 * page && page_is(buf, 5, 4) && page_is(buf + page, 6, 4),
              "the part of the short write that was taken is not in the file");
        check(f.bytes_written() == 7 * page, "bytes_written does not count the part of the short write");
        std::cout << "direct_file_async: short write continued and failed with EFBIG after 2 pages\n";
    }
    std::signal(SIGXFSZ, SIG_DFL);
#endif
    f.close();
}

/// Several threads in `wait` at once: every completion of many writes and reads reaches exactly one of them.
static void test_vectored_multithread_wait() {
    using namespace basalt::platform;
    const uint32_t page = DirectFile::alignment();
    const unsigned requests = 96, waiters = 4;
    Fixture fx(1, 0);
    std::remove(fx.name.c_str());
    char* buf = static_cast<char*>(DirectFile::alloc_aligned((size_t) requests * 2 * page));
    struct Free { char* p; ~Free() { DirectFile::free_aligned(p); } } free_{buf};
    check(buf != nullptr, "multithread buffer allocation");
    DirectFile f;
    std::string error;
    call_ok(f.open_rw(fx.name, error, 16, true), error, "open_rw");
    for (bool write : {true, false}) {
        if (write) {
            for (uint64_t i = 0; i < 2ull * requests; ++i) fill_page(buf + i * page, i, 9);
        } else {
            std::memset(buf, 0, (size_t) requests * 2 * page);
        }
        std::mutex mu;
        std::vector<int> seen(requests, 0);
        std::atomic<unsigned> received{0}, failed{0};
        std::vector<std::thread> threads;
        for (unsigned t = 0; t < waiters; ++t) threads.emplace_back([&] {
            while (received.load() < requests) {
                Completion c[3];   // a small max leaves completions behind for the other waiters
                const int n = f.wait(c, 3, 50);
                for (int i = 0; i < n; ++i) {
                    if (c[i].tag >= requests || !c[i].ok || c[i].bytes != 2 * page) { ++failed; continue; }
                    std::lock_guard<std::mutex> lk(mu);
                    ++seen[c[i].tag];
                    ++received;
                }
            }
        });
        for (unsigned i = 0; i < requests; ++i) {
            // request i: file pages 2i and 2i+1, from buffer pages 2i+1 and 2i (swapped)
            IoVec v[2] = {{buf + (2 * i + 1) * (size_t) page, page}, {buf + 2 * i * (size_t) page, page}};
            const bool ok = write ? f.submit_writev(v, 2, 2ull * i * page, i, error)
                                  : f.submit_readv(v, 2, 2ull * i * page, i, error);
            if (!ok) { ++failed; ++received; }
        }
        const auto start = std::chrono::steady_clock::now();
        while (received.load() < requests && std::chrono::steady_clock::now() - start < std::chrono::seconds(20))
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const bool finished = received.load() >= requests;
        if (!finished) received = requests;   // let the waiters leave before reporting the failure
        for (auto& t : threads) t.join();
        check(finished, "multithread wait did not receive every completion");
        check(failed.load() == 0, "a multithread request failed or completed wrongly");
        for (unsigned i = 0; i < requests; ++i) check(seen[i] == 1, "a completion reached no waiter or two");
        if (!write)
            for (unsigned i = 0; i < requests; ++i)
                // file page 2i holds buffer page 2i+1 and back, so the read restores the buffer as it was written
                check(page_is(buf + (2 * i + 1) * (size_t) page, 2 * i + 1, 9) &&
                      page_is(buf + 2 * i * (size_t) page, 2 * i, 9), "multithread readv data mismatch");
    }
    check(f.bytes_written() == 2ull * requests * page && f.bytes_read() == 2ull * requests * page,
          "multithread byte counters");
    Completion extra;
    check(f.wait(&extra, 1, 0) == 0, "extra completion after the multithread run");
    f.close();
}

int main() {
    const std::string name = temp_path();
    void* memory = DirectFile::alloc_aligned(4096 * 18);
    try {
        check(memory != nullptr, "buffer allocation");
        {
            std::ofstream f(name, std::ios::binary);
            const std::string bytes(4096 * 16 + 17, 'x');
            f.write(bytes.data(), (std::streamsize) bytes.size());
            check(f.is_open() && (bool) f, ("cannot write the test file to " + name).c_str());
        }
        DirectFile f;
        std::string error;
        call_ok(f.open(name, error), error, "open");
        const char* no_aio = std::getenv("BASALT_DIRECTFILE_NO_AIO");
        const bool want_pool = no_aio != nullptr && std::string(no_aio) == "1";
        check(!want_pool || !f.uses_kernel_aio(), "BASALT_DIRECTFILE_NO_AIO=1 left kernel AIO on");
        std::cout << "direct_file_async: backend " << (f.uses_kernel_aio() ? "kernel AIO" : "issuing threads")
                  << (want_pool ? " (BASALT_DIRECTFILE_NO_AIO=1)" : "") << "\n";
        check(!f.submit(1, memory, 4096, 0, error), "unaligned request accepted");
        for (unsigned i = 0; i < 17; ++i)
            call_ok(f.submit(i * 4096, static_cast<char*>(memory) + i * 4096, 4096, i, error), error, "submit");
        std::vector<bool> seen(17);
        unsigned count = 0;
        while (count < 17) {
            Completion c[17]; int n = f.wait(c, 17, 5000);
            check(n > 0, "completion timeout");
            for (int i = 0; i < n; ++i) {
                check(c[i].tag < 17 && !seen[c[i].tag], "wrong or repeated completion");
                seen[c[i].tag] = true; ++count;
                check(c[i].ok && c[i].bytes == (c[i].tag == 16 ? 17u : 4096u), "incorrect full/EOF completion");
                check(static_cast<char*>(memory)[c[i].tag * 4096] == 'x', "read data mismatch");
            }
        }
        std::jthread waker([&] { f.wake(); });
        Completion c; check(f.wait(&c, 1, 5000) == 1 && c.tag == DirectFile::WAKE_TAG, "wake lost");
        waker.join();
        call_ok(f.submit(0, memory, 4096, 99, error), error, "submit before close");
        f.close(); // Must drain outstanding buffer writes before returning.
        std::memset(memory, 0, 4096);
        call_ok(f.open(name, error), error, "reopen");
        check(f.wait(&c, 1, 0) == 0, "stale completion on reopen");
        call_ok(f.submit(0, memory, 4096, 100, error), error, "submit after reopen");
        check(f.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 100, "reopened read failed");
        f.close();
        test_bounded_opens();
        test_mapped_elsewhere();
        test_vectored_roundtrip();
        test_vectored_contract();
        test_vectored_eof_and_short_write();
        test_vectored_multithread_wait();
        std::cout << "direct_file_async: passed vectored writes/reads (1/5/64 iovecs), contract, EOF, short write, "
                     "multithread wait, counters\n";
#if defined(_WIN32)
        test_unbuffered_descriptor();
        test_close_with_reads_in_flight();
        const unsigned maxes[] = {1u, 2u, 3u, 7u, 17u};   // one slot and a batch across the boundary
        for (unsigned max : maxes) test_wait_bounds_and_wakes(max);
        std::cout << "direct_file_async: passed Windows close with reads in flight, waits bounded by max\n";
#else
        test_buffered_fallback_on_tmpfs();
#endif
        DirectFile::free_aligned(memory); std::remove(name.c_str());
        std::cout << "direct_file_async: passed queued reads, short EOF, wake, close drain, reopen, beside a view\n";
        return 0;
    } catch (const std::exception& e) {
        DirectFile::free_aligned(memory); std::remove(name.c_str());
        std::cerr << e.what() << '\n'; return 1;
    }
}
