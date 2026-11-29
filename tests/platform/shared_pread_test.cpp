#include "basalt/platform/file.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace f = basalt::platform;

struct Fd {
    int fd;
    explicit Fd(int f) : fd(f) {}
    ~Fd() { f::close_fd(fd); }
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
};

void check(bool good, const char* what) {
    if (!good) throw std::runtime_error(what);
}

void fixture_parity(const std::string& scratch) {
    std::mt19937 rng(91023);
    constexpr size_t size = 257913;
    std::vector<uint8_t> expected(size);
    for (auto& b : expected) b = static_cast<uint8_t>(rng());
    {
        Fd writer(f::open_write_utf8(scratch));
        check(writer.fd >= 0 && f::pwrite_all(writer.fd, expected.data(), expected.size(), 0), "write fixture");
    }
    {
        Fd a(f::open_fd_utf8(scratch)), b(f::open_shared_pread_utf8(scratch));
        check(a.fd >= 0 && b.fd >= 0 && a.fd != b.fd, "open both fixture handles");
        std::atomic<int> errors{0};
        const auto read = [&](int worker) {
            std::mt19937 random(7973 + worker);
            std::array<uint8_t, 4097> old{}, now{};
            for (int i = 0; i < 1500; ++i) {
                const size_t n = 1 + random() % old.size();
                const size_t off = random() % (expected.size() - n + 1);
                if (!f::pread_all(a.fd, old.data(), n, off) || !f::pread_all(b.fd, now.data(), n, off) ||
                    !std::equal(old.begin(), old.begin()+n, now.begin()) ||
                    !std::equal(old.begin(), old.begin()+n, expected.begin()+off))
                    ++errors;
            }
        };
        std::array<std::jthread, 4> workers{
            std::jthread(read, 0), std::jthread(read, 1), std::jthread(read, 2), std::jthread(read, 3)};
        for (auto& worker : workers) worker.join();
        check(errors == 0, "concurrent positional read mismatch");
        for (int fd : {a.fd, b.fd}) {
            std::array<uint8_t, 29> tail{};
            check(f::pread(fd, tail.data(), tail.size(), size-7) == 7, "short read count");
            check(std::equal(tail.begin(), tail.begin()+7, expected.end()-7), "short read bytes");
            check(!f::pread_all(fd, tail.data(), tail.size(), size-7), "exact read crosses EOF");
            check(f::pread(fd, tail.data(), tail.size(), size) == 0, "read at EOF");
            check(f::pread(fd, tail.data(), tail.size(), size+5) == 0, "read beyond EOF");
        }
    }
    // When a descriptor number is recycled, registrations must follow its new handle.
    {
        Fd first(f::open_fd_utf8(scratch)), second(f::open_fd_utf8(scratch));
        for (int fd : {first.fd, second.fd}) {
            std::array<uint8_t, 47> got{};
            check(fd >= 0 && f::pread_all(fd, got.data(), got.size(), 3) &&
                  std::equal(got.begin(), got.end(), expected.begin()+3), "open ordinary after close");
        }
    }
    std::printf("PASS 6000 random misaligned reads per access path, 4 concurrent callers, short reads and EOF\n");
}

void large_offset_parity(const std::string& path) {
    Fd a(f::open_fd_utf8(path)), b(f::open_shared_pread_utf8(path));
    check(a.fd >= 0 && b.fd >= 0, "open existing model read-only");
    std::FILE* const fref = f::open_file_utf8(path, "rb");
    check(fref != nullptr, "open reference model reader");
    constexpr uint64_t at = (4ull << 30) + 8197;
    std::array<uint8_t, 5440> ref{}, old{}, now{};
    const bool ref_ok = f::fseek64(fref, static_cast<int64_t>(at)) == 0 &&
        std::fread(ref.data(), 1, ref.size(), fref) == ref.size();
    std::fclose(fref);
    check(ref_ok && f::pread_all(a.fd, old.data(), old.size(), at) &&
          f::pread_all(b.fd, now.data(), now.size(), at) && ref == old && ref == now,
          "64-bit offset or model bytes mismatch");
    std::printf("PASS exact bytes past 4 GiB at %llu\n", static_cast<unsigned long long>(at));
}

int main(int argc, char** argv) try {
    check(argc == 2 || argc == 3, "usage: shared-pread-test OWNED_FIXTURE_PATH [EXISTING_MODEL]");
    fixture_parity(argv[1]);
    if (argc == 3) large_offset_parity(argv[2]);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
