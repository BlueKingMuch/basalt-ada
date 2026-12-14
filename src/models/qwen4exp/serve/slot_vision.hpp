// src/models/qwen4exp/serve/slot_vision.hpp - a slot's pictures: the rows they give the image position table, and how a
// running state's head names them.
//
// A picture's cells take (t, h, w) = (p, p + y, p + x) and the text after it continues at p + max(nx, ny), so every
// cell past a picture rotates by its cell index plus what the pictures before it add (a negative number for a grid).
// A read looks up the cells it writes, and the first cell of a block of cells that are rotated together while that
// block is still open (`open` below).  Cells under that are never looked up again, so a picture that ends at or
// below it matters to later reads only by the sum it adds: a head that cannot name every picture one by one keeps
// that sum for the oldest ones.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// A picture's rows [start, start + n) and their grid.
struct VisImg {
    int32_t start = 0, n = 0, nx = 0, ny = 0;
    bool grid() const { return nx > 0 && ny > 0 && (int64_t) nx * ny == n; }
    int64_t end() const { return (int64_t) start + n; }
    /// What the picture adds to the rotary position of every cell after it.
    int64_t shift() const { return grid() ? (int64_t) std::max(nx, ny) - n : 0; }
};

/// Pictures named by their sum only: `pictures` of them, the last one ending at cell `end`, together adding `shift`
/// to the rotary position of every cell from `end` on.
struct VisFold {
    int32_t end = 0, shift = 0, pictures = 0, reserved = 0;
};
static_assert(sizeof(VisImg) == 4 * sizeof(int32_t) && sizeof(VisFold) == sizeof(VisImg), "a head stores both as four int32");

/// The rotary shift of every text cell past all of the pictures.
inline int64_t vis_shift(const VisFold& fold, const std::vector<VisImg>& imgs) {
    int64_t shift = fold.shift;
    for (const VisImg& im : imgs) shift += im.shift();
    return shift;
}

/// One range of the image position table, (t, h, w) of cells [0, cells): the identity shifted by the pictures before
/// a cell, and a picture's own (t, h, w) = (p, p + y, p + x).  Cells below `fold.end` are not a read's.
inline void vis_table_rows(int32_t* t, int64_t cells, const VisFold& fold, const std::vector<VisImg>& imgs) {
    int64_t delta = fold.shift, c = 0;
    const auto text_to = [&](int64_t end) {
        for (; c < end && c < cells; ++c) t[c * 3] = t[c * 3 + 1] = t[c * 3 + 2] = (int32_t) (c + delta);
    };
    for (const VisImg& im : imgs) {
        text_to(im.start);
        const int64_t p = im.start + delta;
        const bool grid = im.grid();
        for (int64_t j = 0; j < im.n && c < cells; ++j, ++c) {
            t[c * 3] = (int32_t) (grid ? p : p + j);
            t[c * 3 + 1] = (int32_t) (grid ? p + j / im.nx : p + j);
            t[c * 3 + 2] = (int32_t) (grid ? p + j % im.nx : p + j);
        }
        delta += im.shift();
    }
    text_to(cells);
}

/// Whether a read that looks up cells from `open` on meets a picture's cells: the slot then reads rows of its own, not
/// the shifted identity.
inline bool vis_reads_rows(const std::vector<VisImg>& imgs, int64_t open) {
    return std::any_of(imgs.begin(), imgs.end(), [&](const VisImg& im) { return im.end() > open; });
}

/// The picture part of a running state's head: a count, then kVisHeadImages entries.  A count of 0 or more names that
/// many pictures.  A negative count -1 - k has a VisFold in the first entry and k pictures after it.
inline constexpr int kVisHeadImages = 256;
inline constexpr size_t kVisHeadBytes = sizeof(int32_t) + (size_t) kVisHeadImages * sizeof(VisImg);

/// Writes the picture part of a head at `pos`: the pictures that start before it.  While they fit and the slot holds
/// no fold they are named one by one.  Else the newest kVisHeadImages - 1 stay named and the older ones join the
/// fold; a later read looks up cells from `open` on, so a folded picture must end at or below it (false otherwise).
inline bool vis_head_pack(uint8_t* head, const VisFold& fold, const std::vector<VisImg>& imgs, int64_t pos, int64_t open,
                          std::string& e) {
    std::memset(head, 0, kVisHeadBytes);
    std::vector<VisImg> named;
    for (const VisImg& im : imgs)
        if (im.start < pos) named.push_back(im);
    uint8_t* entries = head + sizeof(int32_t);
    int32_t count = (int32_t) named.size();
    if (fold.pictures > 0 || named.size() > (size_t) kVisHeadImages) {
        const size_t keep = std::min(named.size(), (size_t) kVisHeadImages - 1);
        const size_t folded = named.size() - keep;
        VisFold f = fold;
        int64_t shift = f.shift;
        for (size_t i = 0; i < folded; ++i) {
            if (named[i].end() > open) {
                e = "running state: a picture that ends at " + std::to_string(named[i].end()) + " cannot leave the head at " +
                    std::to_string(pos);
                return false;
            }
            shift += named[i].shift();
            f.end = (int32_t) named[i].end();
            ++f.pictures;
        }
        f.shift = (int32_t) shift;
        named.erase(named.begin(), named.begin() + (std::ptrdiff_t) folded);
        count = -1 - (int32_t) keep;
        std::memcpy(entries, &f, sizeof f);
        entries += sizeof f;
    }
    std::memcpy(head, &count, sizeof count);
    if (!named.empty()) std::memcpy(entries, named.data(), named.size() * sizeof(VisImg));
    return true;
}

/// Reads what vis_head_pack wrote.
inline void vis_head_unpack(const uint8_t* head, VisFold& fold, std::vector<VisImg>& imgs) {
    int32_t count = 0;
    std::memcpy(&count, head, sizeof count);
    const uint8_t* entries = head + sizeof(int32_t);
    fold = {};
    size_t named = (size_t) std::clamp<int32_t>(count, 0, kVisHeadImages);
    if (count < 0) {
        std::memcpy(&fold, entries, sizeof fold);
        entries += sizeof fold;
        named = (size_t) std::clamp<int64_t>(-1 - (int64_t) count, 0, kVisHeadImages - 1);
    }
    imgs.resize(named);
    if (named > 0) std::memcpy(imgs.data(), entries, named * sizeof(VisImg));
}

}  // namespace basalt::models::qwen4exp::serve
