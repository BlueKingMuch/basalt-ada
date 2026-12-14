// tests/program/image_loan_test.cpp - the room an image encode may borrow, the elastic KV give-back order and the
// elastic KV's ceiling.
#include "basalt/program/image_loan.hpp"

#include "basalt/core/expert_cache.hpp"

#include <algorithm>
#include <cstdio>

using namespace basalt::program;

namespace {
// The segmented expert cache's bookkeeping without a GPU: the segments ExpertCache::open_segmented lays out and the
// rule its shrink, slots_after_shrink and grow share (core/expert_cache.hpp), over uniform slots of `blob` bytes.
struct SegCache {
    std::vector<int64_t> size, off;
    int64_t mapped = 0;   // segments [0, mapped) are backed
    int64_t blob = 1;
    SegCache(int64_t total, int64_t head_end, int64_t seg, int64_t gran, int64_t head_cap, int64_t blob_bytes)
        : size(basalt::core::cache_segment_sizes((uint64_t) total, (uint64_t) head_end, (uint64_t) seg, (uint64_t) gran,
                                                 (uint64_t) head_cap)), blob(blob_bytes) {
        int64_t at = 0;
        for (const int64_t n : size) { off.push_back(at); at += n; }
        mapped = (int64_t) size.size();
    }
    int64_t end(int64_t n) const { return n > 0 ? off[(size_t) n - 1] + size[(size_t) n - 1] : 0; }
    int64_t mapped_bytes() const { return end(mapped); }
    int64_t within(int64_t bytes) const { return basalt::core::cache_segments_within(off, size, bytes); }
    int64_t slots() const { return mapped_bytes() / blob; }
    int64_t slots_after_shrink(int64_t keep) const { return end(std::min(within(keep), mapped)) / blob; }
    void shrink(int64_t keep) { mapped = std::min(mapped, within(keep)); }
    void grow(int64_t want) { mapped = std::max(mapped, within(want)); }
};
}  // namespace

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

int main() {
    // every expert in RAM: the whole cache is lendable
    {
        const std::vector<int32_t> slot_of = {0, 5, -1, 9};
        CHECK(image_lend_floor(slot_of, {}, 10) == 0);
        CHECK(image_lend_floor(slot_of, {1, 1, 1, 1}, 10) == 0);
    }
    // an expert only in VRAM pins every slot up to its own
    {
        const std::vector<int32_t> slot_of = {0, 5, 7, 9};
        CHECK(image_lend_floor(slot_of, {0, 1, 1, 1}, 10) == 1);
        CHECK(image_lend_floor(slot_of, {1, 0, 1, 1}, 10) == 6);
        CHECK(image_lend_floor(slot_of, {1, 0, 0, 1}, 10) == 8);
        // a slot past the live cache (lent to the KV) does not count
        CHECK(image_lend_floor(slot_of, {1, 1, 1, 0}, 9) == 0);
        // an unplaced expert without a RAM copy does not count either
        CHECK(image_lend_floor({-1, 3}, {0, 1}, 10) == 0);
    }
    // idle sessions first, largest spare first; never below keep or the floor; nothing spare is left out
    {
        std::vector<KvHold> h(4);
        h[0] = {20000, 19000, true};    // decoding, 1000 spare
        h[1] = {40000, 8000, false};    // idle, 32000 spare
        h[2] = {4096, 100, false};      // idle at the floor: nothing
        h[3] = {12000, 2000, false};    // idle, 10000 spare
        const auto o = kv_giveback_order(h, 4096);
        CHECK(o.size() == 3);
        if (o.size() == 3) {
            CHECK(o[0].first == 1 && o[0].second == 8000);
            CHECK(o[1].first == 3 && o[1].second == 4096);
            CHECK(o[2].first == 0 && o[2].second == 19000);
        }
    }
    // a session that holds all it backs gives nothing
    {
        std::vector<KvHold> h = {{200000, 200000, false}, {28672, 30000, true}};
        CHECK(kv_giveback_order(h, 4096).empty());
    }
    // the cache's tail in granules, down to the floor: 3 MiB slots over 2 MiB granules, a shrink keeping whole
    // granules (what is left of a slot cut in two is not a slot)
    {
        const int64_t mib = 1 << 20, gran = 2 * mib, mapped = 15 * gran;
        const auto slots_after = [&](int64_t keep) { return (keep + gran - 1) / gran * gran / (3 * mib); };
        CHECK(kv_cache_spare_granules(mapped, gran, 4, slots_after) == 9);    // 4 slots need 12 MiB: 6 granules stay
        CHECK(kv_cache_spare_granules(mapped, gran, 5, slots_after) == 7);    // 15 MiB: 8 granules (16 MiB) stay
        CHECK(kv_cache_spare_granules(mapped, gran, 0, slots_after) == 15);
        CHECK(kv_cache_spare_granules(mapped, gran, 11, slots_after) == 0);   // already below the floor: nothing
        CHECK(kv_cache_spare_granules(0, gran, 0, slots_after) == 0);
    }
    // the elastic tail pays for a grow to the whole context however little VRAM is left above the reserve once
    // everything has loaded: the grow frees from the tail what it adds, and what free VRAM is short of the reserve
    // and the window graphs' headroom (kv_fit's room)
    {
        const int64_t mib = 1 << 20, gran = 2 * mib;
        const auto grow_fits = [&](int64_t kv, int64_t reserve, int64_t headroom, int64_t free_after) {
            const int64_t room = free_after - reserve - headroom;
            return kv - room <= kv_tail_bytes(kv, reserve, headroom, gran);
        };
        // #1359: one 131072-cell int8 session on a 16 GB card, 1.43 GiB unbacked, 509 MiB free under a 700 MiB reserve
        CHECK(grow_fits(1464 * mib, 700 * mib, 0, 509 * mib));
        // two slots with the window graphs' headroom, 108 MiB free under a 1 GiB reserve
        CHECK(grow_fits(11878 * mib, 1024 * mib, 112 * mib, 108 * mib));
        // nothing free at all
        CHECK(grow_fits(1464 * mib, 700 * mib, 112 * mib, 0));
        // whole granules, rounded up: a KV off the granule grid is still paid in full
        CHECK(kv_tail_bytes(3 * mib, 0, 0, gran) == 4 * mib);
        CHECK(kv_tail_bytes(3 * mib, 700 * mib, 112 * mib, gran) % gran == 0);
        // no unbacked cells: no tail
        CHECK(kv_tail_bytes(0, 700 * mib, 112 * mib, gran) == 0);
    }
    // the ceiling: each session in turn backs what the spare bytes pay for, on the 256-cell grid, up to its context
    {
        const auto linear = [](const std::vector<int64_t>& backed) {
            return [backed](size_t i, int64_t cells) { return std::max<int64_t>(cells - backed[i], 0) * 1000; };
        };
        // one session at its floor: 100000 more cells' bytes, 99840 on the grid
        std::vector<int64_t> b = {32768}, m = {262144};
        CHECK(kv_ceiling_cells(b, m, 100000LL * 1000, linear(b)) == 32768 + 99840);
        CHECK(kv_ceiling_cells(b, m, 0, linear(b)) == 32768);
        CHECK(kv_ceiling_cells(b, m, 1LL << 40, linear(b)) == 262144);   // the whole context fits
        // a context off the grid is reached whole
        m = {40000};
        CHECK(kv_ceiling_cells(b, m, 1LL << 40, linear(b)) == 40000);
        // two slots: the first fills to its context, the second takes the rest
        b = {4096, 4096};
        m = {32768, 32768};
        CHECK(kv_ceiling_cells(b, m, 40000LL * 1000, linear(b)) == 32768 + 4096 + 11264);
        // a session that is not elastic holds its whole context
        b = {-1, 4096};
        CHECK(kv_ceiling_cells(b, m, 0, linear(b)) == 32768 + 4096);
    }
    // The expert cache at the size it had when a 262144-token request stopped at 155554 positions: 2 MiB granules, a
    // 24 GiB head, the tail lent out whole (mapped == the head's end), and 4 MiB more asked for.
    {
        const int64_t mib = 1 << 20, gib = 1 << 30, gran = 2 * mib, head = 24 * gib, tail = 2262 * mib, blob = 2896 << 10;
        SegCache c(head + tail, head, gran, gran, gib, blob);
        int64_t sum = 0, head_segs = 0;
        for (size_t i = 0; i < c.size.size(); ++i) {
            CHECK(c.size[i] > 0 && c.size[i] % gran == 0 && c.size[i] <= gib);
            CHECK(c.off[i] < head || c.size[i] == gran);                       // the tail: one granule a segment
            if (c.off[i] < head) ++head_segs;
            sum += c.size[i];
        }
        CHECK(sum == head + tail && c.within(head) == head_segs && c.end(head_segs) == head);
        // from the tail's edge down: one granule, then twice the last up to 1 GiB (2 MiB .. 512 MiB, 23 of 1 GiB, and
        // the 2 MiB left over first): nine more handles than 24 of 1 GiB
        CHECK(c.size[(size_t) head_segs - 1] == gran && c.size[(size_t) head_segs - 2] == 2 * gran);
        CHECK(c.size[(size_t) head_segs - 9] == 512 * mib && c.size[(size_t) head_segs - 10] == gib);
        CHECK(c.size.front() == gran && head_segs == 24 + 9);
        c.shrink(head);
        CHECK(c.mapped_bytes() == head);
        // the rule the shrink had: a segment stays when it STARTS below `keep`. At the head's 1 GiB segments that kept
        // all of them, so the shrink freed nothing and the grow was refused with 22 GiB of experts above the floor.
        {
            const std::vector<int64_t> old_size = basalt::core::cache_segment_sizes(
                (uint64_t) (head + tail), 0, (uint64_t) gib, (uint64_t) gran, (uint64_t) gib);
            int64_t keep = 0, at = 0;
            for (const int64_t n : old_size) {
                if (at < head - 4 * mib) ++keep;
                at += n;
            }
            CHECK(keep == 24);   // every head segment: mapped_bytes() stayed 24 GiB
        }
        const int64_t predicted = c.slots_after_shrink(head - 4 * mib);
        c.shrink(head - 4 * mib);
        CHECK(c.mapped_bytes() <= head - 4 * mib);                // it frees at least what was asked
        CHECK(c.mapped_bytes() == head - 6 * mib);                // the one- and the two-granule segment
        CHECK(c.slots() == predicted && predicted < head / blob);
        // exactly at a boundary nothing more goes, and a grow to the figure a shrink was given maps nothing back
        c.shrink(head - 6 * mib);
        CHECK(c.mapped_bytes() == head - 6 * mib);
        c.grow(head - 4 * mib);
        CHECK(c.mapped_bytes() == head - 6 * mib);
        c.grow(head);
        CHECK(c.mapped_bytes() == head);
        // any figure, either direction: the same segments, never more than asked to keep
        for (int64_t keep = head - 3 * gib; keep <= head + 8 * mib; keep += 7 * mib + 4096) {
            SegCache down(head + tail, head, gran, gran, gib, blob), up = down;
            const int64_t want_slots = down.slots_after_shrink(keep);
            down.shrink(keep);
            up.shrink(0);
            up.grow(keep);
            CHECK(down.mapped_bytes() <= keep && down.mapped == up.mapped && down.slots() == want_slots);
        }
        // past the tail a shrink gives back less than twice what it is asked for and one granule
        for (int64_t need = gran; need <= 3 * gib; need += 5 * gran) {
            SegCache d(head + tail, head, gran, gran, gib, blob);
            d.shrink(head);
            d.shrink(head - need);
            const int64_t freed = head - d.mapped_bytes();
            CHECK(freed >= need && freed < 2 * need + gran);
        }
        // the ceiling's granules (kv_ceiling) are what kv_fit's shrink can take: every count up to them leaves the
        // floor and frees its bytes, one more does not leave it
        c.shrink(head);
        for (const int64_t floor : {int64_t{503}, int64_t{4000}, c.slots() - 1, c.slots()}) {
            const auto after = [&](int64_t keep) { return c.slots_after_shrink(keep); };
            const int64_t spare = kv_cache_spare_granules(c.mapped_bytes(), gran, floor, after);
            CHECK(spare > 0 || floor >= c.slots());
            for (const int64_t n : {int64_t{1}, int64_t{2}, spare / 2, spare}) {
                if (n <= 0 || n > spare) continue;
                SegCache d = c;
                d.shrink(c.mapped_bytes() - n * gran);
                CHECK(d.slots() >= floor && c.mapped_bytes() - d.mapped_bytes() >= n * gran);
            }
            CHECK(after(c.mapped_bytes() - (spare + 1) * gran) < floor || spare == c.mapped_bytes() / gran);
        }
    }
    // uniform segments (--vram-elastic): whole segments inside the figure, both ways
    {
        const int64_t mib = 1 << 20;
        SegCache c(96 * mib, 0, 8 * mib, 2 * mib, 1 << 30, mib);
        CHECK(c.size.size() == 12 && c.size.front() == 8 * mib && c.size.back() == 8 * mib);
        CHECK(c.slots_after_shrink(30 * mib) == 24);
        c.shrink(30 * mib);
        CHECK(c.mapped_bytes() == 24 * mib);
        c.grow(70 * mib);
        CHECK(c.mapped_bytes() == 64 * mib);
        // a segment size that does not divide the arena: the last segment is the rest, mapped only by a grow that covers it
        SegCache r(100 * mib, 0, 8 * mib, 2 * mib, 1 << 30, mib);
        CHECK(r.size.size() == 13 && r.size.back() == 4 * mib);
        r.shrink(0);
        r.grow(99 * mib);
        CHECK(r.mapped_bytes() == 96 * mib);
        r.grow(100 * mib);
        CHECK(r.mapped_bytes() == 100 * mib);
    }
    if (g_fail == 0) std::printf("image_loan_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
