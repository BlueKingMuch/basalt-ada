// tests/models/qwen4exp/serve/slot_vision_test.cpp - a slot's rows of the image position table against the shared
// reference (basalt/vision/mrope_positions.hpp), and a running state's head over more pictures than it has entries.
// CPU only.
#include "models/qwen4exp/serve/slot_vision.hpp"

#include "basalt/vision/mrope_positions.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::models::qwen4exp::serve;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("slot vision %-72s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

constexpr int64_t kText = 5, kImagePad = 900, kVideoPad = 901;
constexpr int64_t kBlock = 4;   // cells the indexer rotates together

int64_t open_cell(int64_t pos) { return pos - pos % kBlock; }

// A conversation of `pictures` pictures and video groups of several grids with text between them, and the reference's
// positions for it.
struct Conversation {
    std::vector<int64_t> ids;
    std::vector<VisImg> imgs;
    std::vector<int32_t> want;   // cells x 3
    int64_t cells = 0;
};

Conversation conversation(int pictures) {
    static const int grids[][2] = {{26, 20}, {2, 2}, {1, 7}, {9, 1}, {3, 5}, {16, 16}, {4, 1}, {2, 3}};
    Conversation c;
    std::vector<basalt::vision::MediaGrid> media;
    for (int i = 0; i < pictures; ++i) {
        for (int t = 0; t < 1 + i % 5; ++t) c.ids.push_back(kText);
        const int nx = grids[i % 8][0], ny = grids[i % 8][1];
        c.imgs.push_back({(int32_t) c.ids.size(), nx * ny, nx, ny});
        media.push_back({(int64_t) nx * ny, nx, ny});
        // a video's groups are runs of their own between their times
        c.ids.insert(c.ids.end(), (size_t) (nx * ny), i % 3 == 2 ? kVideoPad : kImagePad);
    }
    for (int t = 0; t < 9; ++t) c.ids.push_back(kText);
    c.cells = (int64_t) c.ids.size() + 64;
    c.want.assign((size_t) c.cells * 3, -1);
    std::vector<int64_t> runs;
    const std::string err = basalt::vision::mrope_positions(c.ids.data(), (int64_t) c.ids.size(), {kImagePad, kVideoPad}, media,
                                                            c.cells, c.want.data(), runs);
    check(err.empty() && runs.size() == c.imgs.size(), std::to_string(pictures) + " pictures: the reference accepts them");
    return c;
}

bool same_from(const std::vector<int32_t>& a, const std::vector<int32_t>& b, int64_t cell) {
    return std::equal(a.begin() + cell * 3, a.end(), b.begin() + cell * 3);
}

void table_rows() {
    for (int pictures : {1, 3, 20, 256, 700}) {
        const Conversation c = conversation(pictures);
        std::vector<int32_t> got((size_t) c.cells * 3, -2);
        vis_table_rows(got.data(), c.cells, {}, c.imgs);
        check(got == c.want, std::to_string(pictures) + " pictures: the reference's positions");
        const int64_t last = (int64_t) c.ids.size() - 1;
        check(c.want[(size_t) last * 3] == last + vis_shift({}, c.imgs),
              std::to_string(pictures) + " pictures: the text past them rotates by the shift");
    }
}

// what a running state saved at `pos` gives a slot that mounts it: the same cells from the open one on
void head_at(const Conversation& c, int64_t pos, const std::string& name) {
    std::vector<VisImg> live;
    for (const VisImg& im : c.imgs)
        if (im.start < pos) live.push_back(im);
    std::vector<uint8_t> head(kVisHeadBytes, 0xa5);
    std::string err;
    const bool packed = vis_head_pack(head.data(), {}, live, pos, open_cell(pos), err);
    check(packed, name + ": saved without a refusal" + (packed ? "" : " (" + err + ")"));
    if (!packed) return;
    VisFold fold;
    std::vector<VisImg> imgs;
    vis_head_unpack(head.data(), fold, imgs);
    check((int64_t) imgs.size() + fold.pictures == (int64_t) live.size(), name + ": every picture is named or summed");
    check(vis_shift(fold, imgs) == vis_shift({}, live), name + ": the same shift");
    std::vector<int32_t> rows((size_t) c.cells * 3, -2), full((size_t) c.cells * 3, -2);
    vis_table_rows(rows.data(), c.cells, fold, imgs);
    vis_table_rows(full.data(), c.cells, {}, live);
    check(same_from(rows, full, open_cell(pos)), name + ": the same (t, h, w) from the open cell on");
    check(vis_reads_rows(imgs, open_cell(pos)) == vis_reads_rows(live, open_cell(pos)), name + ": the same choice of rows or shift");
    // saved again from the mounted slot, at once and further on, it stays what a slot that never left would save
    for (const int64_t later : {pos, (int64_t) c.ids.size() - 1}) {
        std::vector<VisImg> on = imgs, all;
        for (const VisImg& im : c.imgs) {
            if (im.start >= pos && im.start < later) on.push_back(im);
            if (im.start < later) all.push_back(im);
        }
        std::vector<uint8_t> again(kVisHeadBytes), direct(kVisHeadBytes);
        VisFold f2, f3;
        std::vector<VisImg> i2, i3;
        const bool ok = vis_head_pack(again.data(), fold, on, later, open_cell(later), err) &&
                        vis_head_pack(direct.data(), {}, all, later, open_cell(later), err);
        vis_head_unpack(again.data(), f2, i2);
        vis_head_unpack(direct.data(), f3, i3);
        std::vector<int32_t> r2((size_t) c.cells * 3), r3((size_t) c.cells * 3);
        vis_table_rows(r2.data(), c.cells, f2, i2);
        vis_table_rows(r3.data(), c.cells, f3, i3);
        check(ok && vis_shift(f2, i2) == vis_shift({}, all) && same_from(r2, r3, open_cell(later)),
              name + ": saved again at " + std::to_string(later) + " it gives the same cells");
    }
}

void heads() {
    // up to the head's entries: the pictures one by one, as a head without a fold holds them
    {
        const Conversation c = conversation(kVisHeadImages);
        const int64_t pos = (int64_t) c.ids.size() - 1;
        std::vector<uint8_t> head(kVisHeadBytes, 0xa5);
        std::string err;
        check(vis_head_pack(head.data(), {}, c.imgs, pos, open_cell(pos), err), "a full head: saved");
        int32_t count = 0;
        std::memcpy(&count, head.data(), sizeof count);
        check(count == kVisHeadImages && std::memcmp(head.data() + sizeof count, c.imgs.data(), c.imgs.size() * sizeof(VisImg)) == 0,
              "a full head: the count, then every picture");
        head_at(c, pos, "a full head");
        head_at(c, c.imgs[100].start, "a head before a picture's first row");
        head_at(c, c.imgs[100].end(), "a head at a picture's edge");
    }
    // past them: no refusal, and every cell a later read looks up is the reference's
    for (int pictures : {kVisHeadImages + 1, 700, 2000}) {
        const Conversation c = conversation(pictures);
        const std::string n = std::to_string(pictures) + " pictures";
        head_at(c, (int64_t) c.ids.size() - 1, n + ", the prompt's end");
        head_at(c, c.imgs[(size_t) pictures - 1].end(), n + ", the last picture's edge");
        head_at(c, c.imgs[(size_t) pictures / 2].end() + 1, n + ", a turn in the middle");
        head_at(c, c.imgs[(size_t) pictures - 1].start, n + ", before the last picture's rows");
    }
    // a picture is folded only once no later read looks up its cells
    {
        std::vector<VisImg> imgs;
        for (int i = 0; i <= kVisHeadImages; ++i) imgs.push_back({i * 4, 4, 2, 2});
        std::vector<uint8_t> head(kVisHeadBytes);
        std::string err;
        check(!vis_head_pack(head.data(), {}, imgs, imgs.back().start + 1, 2, err) && !err.empty(),
              "a picture a later read still looks up is not folded");
    }
    // a slot mounted where a picture reaches into the open block reads rows of its own: the shifted identity has
    // other positions in that block's first cell
    {
        const std::vector<VisImg> imgs = {{10, 12, 4, 3}};   // cells 10 .. 21
        const int64_t cells = 64;
        std::vector<int32_t> rows((size_t) cells * 3), shifted((size_t) cells * 3);
        vis_table_rows(rows.data(), cells, {}, imgs);
        for (int64_t c = 0; c < cells; ++c)
            shifted[(size_t) c * 3] = shifted[(size_t) c * 3 + 1] = shifted[(size_t) c * 3 + 2] = (int32_t) (c + vis_shift({}, imgs));
        bool right = true;
        for (const int64_t pos : {22, 23, 24, 25, 30}) {
            const int64_t open = open_cell(pos);
            const bool same = same_from(rows, shifted, open);
            right = right && vis_reads_rows(imgs, open) == !same;
        }
        check(right && vis_reads_rows(imgs, open_cell(23)) && !vis_reads_rows(imgs, open_cell(24)),
              "a picture in the open block takes the table's rows, one below it the shift");
    }
    // an empty head names nothing
    {
        std::vector<uint8_t> head(kVisHeadBytes, 0);
        VisFold fold{1, 2, 3, 0};
        std::vector<VisImg> imgs(4);
        vis_head_unpack(head.data(), fold, imgs);
        check(imgs.empty() && fold.pictures == 0 && fold.shift == 0, "a zeroed head: no pictures");
    }
}
}  // namespace

int main() {
    table_rows();
    heads();
    return failures ? 1 : 0;
}
