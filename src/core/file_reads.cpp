// src/core/file_reads.cpp - expert blobs read from the pack into RAM places, off the caller's thread.
#include "basalt/core/file_reads.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace basalt::core {
namespace {

constexpr uint64_t kPiece = 1u << 20;   // transfer granularity, independent of the number in flight
constexpr uint64_t kAlign = platform::DirectFile::alignment();

uint64_t page(uint64_t off) { return off - off % kAlign; }
uint64_t page_end(uint64_t end) { return page(end + kAlign - 1); }

}  // namespace

FileReads::~FileReads() {
    if (thread_.joinable()) {
        std::string e;
        wait(e);
        {
            std::lock_guard<std::mutex> g(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    direct_.close();
    platform::free_aligned(stage_);
}

bool FileReads::open(const std::string& path, int fd, std::string& err) {
    fd_ = fd;
    std::string why;
    if (!direct_.open(path, why, /*workers=*/0, /*mapped_elsewhere=*/true)) {
        basalt::log::warn("basalt", "file experts read through the file cache: %s", why.c_str());
    }
    try {
        thread_ = std::thread([this] { run(); });
    } catch (const std::exception& e) {
        err = std::string("cannot start the file read thread: ") + e.what();
        return false;
    }
    return true;
}

void FileReads::start(const std::vector<Blob>& blobs) {
    {
        std::lock_guard<std::mutex> g(mu_);
        // the reader is between batches: it touches the flags again only once this batch is handed over below
        if (blobs.size() > landed_cap_) {
            landed_.reset(new std::atomic<uint8_t>[blobs.size()]);
            landed_cap_ = blobs.size();
        }
        for (size_t i = 0; i < blobs.size(); ++i) landed_[i].store(0, std::memory_order_relaxed);
        n_landed_ = blobs.size();
        batch_ = blobs;
        ready_ = true;
        done_ = false;
    }
    cv_.notify_all();
    started_ = true;
}

bool FileReads::wait(std::string& err) {
    if (!started_) return true;
    const double t0 = platform::now_us();
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return done_; });
    total_.wait_us += platform::now_us() - t0;
    total_.read_us += current_.read_us;
    total_.direct_bytes += current_.direct_bytes;
    total_.cached_bytes += current_.cached_bytes;
    total_.staged_bytes += current_.staged_bytes;
    started_ = false;
    if (ok_) return true;
    ok_ = true;
    err = "cannot read an expert from the pack";
    return false;
}

void FileReads::run() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return quit_ || ready_; });
        if (quit_) return;
        ready_ = false;
        lk.unlock();
        current_ = {};
        const double t0 = platform::now_us();
        const bool ok = direct_.is_open() ? read_direct(batch_) : read_buffered(batch_);
        for (size_t i = 0; i < batch_.size(); ++i) land(i);   // whatever the outcome: no caller waits on a flag for good
        current_.read_us = platform::now_us() - t0;
        lk.lock();
        ok_ = ok;
        done_ = true;
        cv_.notify_all();
    }
}

bool FileReads::by_cache(uint64_t off, uint8_t* dst, uint64_t bytes) {
    if (!bytes) return true;
    const bool ok = platform::pread_all(fd_, dst, bytes, off);
    platform::advise_dontneed(fd_, page(off), page_end(off + bytes) - page(off));
    if (ok) current_.cached_bytes += bytes;
    return ok;
}

bool FileReads::read_buffered(const std::vector<Blob>& blobs, bool rest) {
    bool ok = true;
    for (size_t i = 0; i < blobs.size(); ++i) {
        // a landed blob may already be read by the caller: its bytes stay as they are
        if (rest && landed_[i].load(std::memory_order_relaxed) != 0) continue;
        ok = by_cache(blobs[i].off, blobs[i].dst, blobs[i].bytes) && ok;
        land(i);
    }
    return ok;
}

bool FileReads::read_direct(const std::vector<Blob>& blobs) {
    requests_.clear();
    pieces_.clear();
    left_.assign(blobs.size(), 0);
    size_t stage = 0;
    const uint64_t size = direct_.size();
    for (size_t bi = 0; bi < blobs.size(); ++bi) {
        const Blob& b = blobs[bi];
        if (!b.bytes) continue;
        if (b.off > size || b.bytes > size - b.off) return false;
        const bool paired = b.off % kAlign == (uintptr_t) b.dst % kAlign;
        const bool pad = b.padded && paired;
        const uint64_t end = b.off + b.bytes;
        const uint64_t stop = pad && page_end(end) <= size ? page_end(end) : end;
        for (uint64_t lo = pad ? page(b.off) : b.off; lo < stop;) {
            const uint64_t at = page(lo);
            // Isolate each partial page so the whole aligned interior can land in place.
            uint64_t hi = std::min(at + kPiece, stop);
            if (paired) {
                if (lo != at || page(stop) == at) hi = std::min(at + kAlign, stop);
                else hi = page(hi);
            }
            const uint32_t len = (uint32_t) (page_end(hi) - at);
            uint8_t* dst = lo < b.off ? b.dst - (b.off - lo) : b.dst + (lo - b.off);
            const bool in_place = paired && at == lo && hi - lo == len;
            requests_.push_back({at, in_place ? dst : nullptr, len, pieces_.size()});
            pieces_.push_back({dst, (uint32_t) (lo - at), (uint32_t) (hi - lo), (uint32_t) bi});
            ++left_[bi];
            if (!in_place) stage += len;
            lo = hi;
        }
    }

    // Only unmatched buffers need a full piece of scratch each. Reuse it across batches of longer reads.
    stage = std::min(stage, blobs.size() * kPiece);
    if (stage > stage_bytes_) {
        auto* p = (uint8_t*) platform::alloc_aligned(stage, kAlign);
        if (!p) return read_buffered(blobs);
        platform::free_aligned(stage_);
        stage_ = p;
        stage_bytes_ = stage;
    }
    for (size_t bi = 0; bi < blobs.size(); ++bi)
        if (!left_[bi]) land(bi);   // nothing to read
    const bool cached = !direct_.bypasses_cache();
    // A blob has landed once its last piece is in. One with a piece that could not be read stays out until the batch
    // ends, so a second attempt reads all of it.
    constexpr uint32_t kUnread = 1u << 31;
    const auto piece_done = [&](size_t i, bool read) {
        uint32_t& left = left_[pieces_[i].blob];
        if (!read) left |= kUnread;
        else if (--left == 0) land(pieces_[i].blob);
    };
    const auto retry = [&](size_t i) {
        const Piece& p = pieces_[i];
        const bool ok = by_cache(requests_[i].offset + p.skip, p.dst, p.copy);
        piece_done(i, ok);
        return ok;
    };
    bool ok = true;
    std::string err;
    for (size_t first = 0; first < requests_.size();) {
        size_t next = first, used = 0;
        for (; next < requests_.size(); ++next) {
            auto& r = requests_[next];
            if (r.buffer) continue;
            if (used + r.length > stage_bytes_) break;
            r.buffer = stage_ + used;
            used += r.length;
        }
        // DirectFile refills its own queue as completions arrive. Only staged pieces share storage.
        size_t pending = direct_.submit_batch(requests_.data() + first, next - first, err);
        for (size_t i = first + pending; i < next; ++i) ok = retry(i) && ok;
        completed_.resize(std::min<size_t>(pending, std::numeric_limits<int>::max()));
        while (pending) {
            const int n = direct_.wait(completed_.data(), (int) completed_.size(), -1);
            if (n <= 0) {
                direct_.close();   // drain writes to the destinations before retrying
                return read_buffered(blobs, /*rest=*/true);
            }
            for (int c = 0; c < n; ++c) {
                const auto& done = completed_[(size_t) c];
                if (done.tag == platform::DirectFile::WAKE_TAG) continue;
                --pending;
                const auto& r = requests_[done.tag];
                const Piece& p = pieces_[done.tag];
                if (!done.ok || done.bytes < p.skip + p.copy) {
                    ok = retry(done.tag) && ok;
                    continue;
                }
                if (cached) {
                    platform::advise_dontneed(fd_, r.offset, r.length);
                    current_.cached_bytes += done.bytes;
                } else {
                    current_.direct_bytes += done.bytes;
                }
                if (r.buffer != p.dst) {
                    std::memcpy(p.dst, (uint8_t*) r.buffer + p.skip, p.copy);
                    current_.staged_bytes += p.copy;
                }
                piece_done(done.tag, true);
            }
        }
        first = next;
    }
    return ok;
}

}  // namespace basalt::core
