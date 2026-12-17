// tests/core/file_reads_test.cpp - FileReads lands every blob byte for byte, whatever its alignment (no GPU).
#include "basalt/core/file_reads.hpp"

#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

static int g_fail = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                  \
        }                                                              \
    } while (0)

using basalt::core::FileReads;

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test.bin";
    constexpr size_t kBytes = (9u << 20) + 12345;   // not a multiple of the alignment: the last blob ends mid-page
    std::vector<uint8_t> data(kBytes);
    std::mt19937 rng(7);
    for (uint8_t& b : data) b = (uint8_t) rng();
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f && std::fwrite(data.data(), 1, data.size(), f) == data.size());
        if (f) std::fclose(f);
    }
    const int fd = basalt::platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    FileReads reads;
    std::string err;
    if (!reads.open(path, fd, err)) return 1;
    std::printf("file_reads_test: %s\n", reads.unbuffered() ? "unbuffered" : "through the file cache");

    constexpr size_t page = basalt::platform::DirectFile::alignment();
    constexpr uint8_t guard = 0xa5;
    // A caller may own both edge pages, or only the payload. Check the bytes on both sides too.
    const auto scatter = [&](size_t count, bool padded, bool paired, bool eof) {
        std::vector<std::vector<uint8_t>> dst(count);
        std::vector<FileReads::Blob> blobs;
        uint64_t expected_stage = 0, expected_io = 0;
        for (size_t i = 0; i < count; ++i) {
            const size_t len = i == 0 ? (3u << 20) + 77 : (i % 7 + 1) * page + i % page;
            const size_t off = eof ? kBytes - len : (i * 131071 + 17) % (kBytes - len - page);
            dst[i].assign(len + 4 * page, guard);
            uint8_t* base = dst[i].data() + page;
            base -= (uintptr_t) base % page;
            uint8_t* payload = base + (off + !paired) % page;
            blobs.push_back({off, len, payload, padded});
            const size_t head = off % page, tail = (off + len) % page;
            expected_io += head + len + (eof ? 0 : (page - tail) % page);
            if (!paired) expected_stage += len;
            else if (!padded) expected_stage += (page - head) % page + tail;
            else if (eof) expected_stage += tail;
        }
        const auto before = reads.stats();
        reads.start(blobs);
        CHECK(reads.wait(err));
        if (reads.unbuffered()) {
            CHECK(reads.stats().direct_bytes - before.direct_bytes == expected_io);
            CHECK(reads.stats().staged_bytes - before.staged_bytes == expected_stage);
            CHECK(reads.stats().cached_bytes == before.cached_bytes);
        }
        for (size_t i = 0; i < count; ++i) {
            const auto& b = blobs[i];
            CHECK(std::memcmp(b.dst, data.data() + b.off, b.bytes) == 0);
            uint8_t* lo = b.dst;
            uint8_t* hi = lo + b.bytes;
            if (padded) {
                lo -= b.off % page;
                if (!eof) hi += (page - (b.off + b.bytes) % page) % page;
            }
            const auto untouched = [](uint8_t x) { return x == guard; };
            CHECK(std::all_of(dst[i].data(), lo, untouched));
            CHECK(std::all_of(hi, dst[i].data() + dst[i].size(), untouched));
        }
    };
    scatter(521, true, true, false);   // more requests than a default kernel queue, no copies
    scatter(41, false, true, false);   // only the two partial pages
    scatter(1, false, false, false);   // reuse scratch for successive pieces
    scatter(37, false, false, false);
    scatter(1, true, true, true);      // short last page at EOF
    scatter(1, false, true, true);
    // A direct open failure uses the caller's cached descriptor.
    {
        FileReads cached;
        if (!cached.open(path + ".missing", fd, err)) return 1;
        CHECK(!cached.unbuffered());
        std::vector<uint8_t> dst(page + 37);
        cached.start({{11, dst.size(), dst.data()}});
        CHECK(cached.wait(err));
        CHECK(cached.stats().cached_bytes == dst.size());
        CHECK(std::memcmp(dst.data(), data.data() + 11, dst.size()) == 0);
    }

    // blobs at aligned and unaligned offsets, shorter and longer than a piece, one ending at the end of the file
    const uint64_t offs[] = {0, 4096, 1, 4095, 123457, (3u << 20) - 7, kBytes - 2500000, kBytes - 777};
    const uint64_t lens[] = {4096, 1u << 20, 2500001, 10, (1u << 20) + 1, 3333333, 2500000, 777};
    for (int round = 0; round < 3; ++round) {
        std::vector<std::vector<uint8_t>> dst;
        std::vector<FileReads::Blob> blobs;
        for (size_t i = 0; i < sizeof(offs) / sizeof(offs[0]); ++i) dst.emplace_back(lens[i], 0);
        for (size_t i = 0; i < dst.size(); ++i) blobs.push_back({offs[i], lens[i], dst[i].data()});
        reads.start(blobs);
        CHECK(reads.busy());
        CHECK(reads.wait(err));
        CHECK(!reads.busy());
        for (size_t i = 0; i < dst.size(); ++i) CHECK(std::memcmp(dst[i].data(), data.data() + offs[i], lens[i]) == 0);
    }
    // Each blob is readable from the moment it is marked landed, while the others of its batch still arrive: its
    // bytes are checked right then. Every blob is marked by the time the batch is done; a new batch starts unmarked.
    for (const bool paired : {true, false}) {
        constexpr size_t kCount = 23;
        std::vector<std::vector<uint8_t>> dst(kCount);
        std::vector<FileReads::Blob> blobs;
        for (size_t i = 0; i < kCount; ++i) {
            const size_t len = i == 5 ? 0 : (i % 3 + 1) * (1u << 19) + i * 37;   // one empty blob: it lands at once
            const size_t off = (i * 262147 + 4093) % (kBytes - len - page);
            dst[i].assign(len + 4 * page, guard);
            uint8_t* base = dst[i].data() + page;
            base -= (uintptr_t) base % page;
            blobs.push_back({off, len, base + (off + !paired) % page, paired});
        }
        CHECK(!reads.landed(0) || !reads.busy());
        reads.start(blobs);
        CHECK(!reads.landed(kCount));   // not a blob of the batch
        std::vector<uint8_t> seen(kCount, 0);
        size_t early = 0, left = kCount;
        while (left) {
            const bool done = reads.ready();   // read first: a blob seen landed after it was done is not counted early
            for (size_t i = 0; i < kCount; ++i) {
                if (seen[i] || !reads.landed(i)) continue;
                CHECK(std::memcmp(blobs[i].dst, data.data() + blobs[i].off, blobs[i].bytes) == 0);
                seen[i] = 1;
                --left;
                early += !done;
            }
            if (done && left) {   // the batch is over: every blob must be marked now
                for (size_t i = 0; i < kCount; ++i) CHECK(reads.landed(i));
            }
        }
        CHECK(reads.wait(err));
        for (size_t i = 0; i < kCount; ++i) CHECK(reads.landed(i));
        std::printf("file_reads_test: %zu of %zu blobs read while their batch was still out (%s)\n", early, kCount,
                    paired ? "in place" : "staged");
        std::vector<uint8_t> one(page);
        reads.start({{page, page, one.data()}});
        CHECK(!reads.landed(1));   // the last batch's marks are gone
        CHECK(reads.wait(err) && reads.landed(0));
    }

    // a blob past the end of the file fails the batch, and the next batch works again
    std::vector<uint8_t> past(100);
    reads.start({{kBytes - 50, 100, past.data()}});
    CHECK(!reads.wait(err));
    CHECK(reads.landed(0));   // marked all the same: a caller taking blobs one by one ends, and the wait reports it
    std::vector<uint8_t> again(5000);
    reads.start({{10, 5000, again.data()}});
    CHECK(reads.wait(err));
    CHECK(std::memcmp(again.data(), data.data() + 10, 5000) == 0);
    CHECK(reads.wait(err));   // nothing out: returns at once

    basalt::platform::close_fd(fd);
    std::remove(path.c_str());
    if (g_fail) return 1;
    std::printf("file_reads_test: ok\n");
    return 0;
}
