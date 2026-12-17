// The disk tier of the conversation cache (conversation_store.hpp): a parked image written, matched by its live tokens
// and checkpoints, read back cut at the match (from the write queue and from the files, in a fresh store as after a
// restart; inside a K/V block, on a block's edge and in the tail), refused when a payload byte of a shared block changed
// or the identity differs, written again a turn on with only its new state, stored as of its last checkpoint when its
// live end is a reply past it, the directory kept to its budget, and only a chat's root and last three turn-end states
// written (a cut at a state not written goes back to the nearest one before it, refcounts of a shared root kept).
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/kv_tier_pool.hpp"
#include "basalt/core/plan/migration.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace basalt::core;

namespace {
int failures = 0;
#define CHECK(c)                                                                 \
    do {                                                                         \
        if (!(c)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);    \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

std::mt19937_64 rng(7);

void fill(CheckpointBytes& b, size_t n) {
    b.resize(n);
    for (auto& x : b) x = (uint8_t) rng();
}
void fill(ConversationBuffer& b, size_t n) {
    b.resize(n);
    b.visit(0, n, [](uint8_t* p, size_t c, size_t) { for (size_t i = 0; i < c; ++i) p[i] = (uint8_t) rng(); return true; });
}
ConversationCheckpoint state(const std::vector<int32_t>& ids, size_t len) {
    ConversationCheckpoint c;
    c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
    fill(c.state_a, (3u << 20) + 123);
    fill(c.state_b, 1024);
    fill(c.state_c, 12 * 3 * 512);
    fill(c.state_d, 12 * 512);
    fill(c.state_e, 12 * 4);
    return c;
}

constexpr int64_t kPage = 64, kHeads = 2, kDim = 128, kIdx = 128;

ConversationKv kv_layer(int64_t tokens, bool index) {
    ConversationKv k;
    k.format = 1;
    k.cells = (tokens + kPage - 1) / kPage * kPage;
    k.heads = kHeads;
    k.head_dim = kDim;
    k.page_size = kPage;
    k.idx_dim = kIdx;
    k.pooled_rows = index ? tokens / basalt::kernels::qsa_real_shapes().idx_block + 1 : 0;
    fill(k.k, (size_t) (k.cells * kHeads * kDim));
    fill(k.v, (size_t) (k.cells * kHeads * kDim));
    fill(k.k_scale, (size_t) (k.cells * kHeads * 4));
    fill(k.v_scale, (size_t) (k.cells * kHeads * 4));
    if (index) fill(k.pooled, (size_t) (k.pooled_rows * kIdx * 4));
    return k;
}

SavedConversation image(const std::vector<int32_t>& ids, const std::vector<size_t>& checks) {
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = (int64_t) i + 1;
    s.layer_lo = 0;
    s.layer_hi = 48;
    s.live = state(ids, ids.size());
    for (size_t c : checks) s.checkpoints.push_back(state(ids, c));
    s.kv.push_back(kv_layer((int64_t) ids.size(), true));
    s.kv.push_back(kv_layer((int64_t) ids.size(), true));
    s.kv.push_back(kv_layer((int64_t) ids.size(), false));   // the draft layer: no indexer
    return s;
}

bool prefix_of(const ConversationBuffer& part, const ConversationBuffer& whole) {
    if (part.size() > whole.size()) return false;
    std::vector<uint8_t> a(part.size()), b(part.size());
    return part.read(a.data(), 0, a.size()) && whole.read(b.data(), 0, b.size()) && a == b;
}

uint64_t dir_bytes(const std::string& dir, size_t* count = nullptr) {
    std::vector<basalt::platform::DirFile> files;
    uint64_t n = 0;
    if (basalt::platform::list_files(dir, files))
        for (const auto& f : files) n += f.bytes;
    if (count) *count = files.size();
    return n;
}

bool same_state(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
    return a.state_a == b.state_a && a.state_b == b.state_b && a.state_c == b.state_c && a.state_d == b.state_d && a.state_e == b.state_e;
}

// the checks every cut image passes: live = the state at `at`, K/V the prefix up to it
void check_cut(const SavedConversation& got, const SavedConversation& src, int64_t at, const ConversationCheckpoint& want) {
    CHECK((int64_t) got.live.ids.size() == at);
    CHECK(std::equal(got.live.ids.begin(), got.live.ids.end(), src.live.ids.begin()));
    CHECK(same_state(got.live, want));
    CHECK(got.geometry == src.geometry && got.layer_lo == src.layer_lo && got.layer_hi == src.layer_hi);
    CHECK(got.kv.size() == src.kv.size());
    for (size_t i = 0; i < got.kv.size() && i < src.kv.size(); ++i) {
        const ConversationKv& k = got.kv[i];
        CHECK(k.cells == (at + kPage - 1) / kPage * kPage);
        CHECK(k.k.size() == (size_t) (k.cells * kHeads * kDim) && prefix_of(k.k, src.kv[i].k));
        CHECK(k.v.size() == (size_t) (k.cells * kHeads * kDim) && prefix_of(k.v, src.kv[i].v));
        CHECK(prefix_of(k.k_scale, src.kv[i].k_scale) && prefix_of(k.v_scale, src.kv[i].v_scale));
        const int64_t rows = src.kv[i].pooled_rows > 0 ? at / basalt::kernels::qsa_real_shapes().idx_block + 1 : 0;
        CHECK(k.pooled_rows == rows && k.pooled.size() == (size_t) (rows * kIdx * 4) && prefix_of(k.pooled, src.kv[i].pooled));
    }
    // the chain: the root, then the state at the match once more when it is a checkpoint
    CHECK(!got.checkpoints.empty() && got.checkpoints.front().ids.size() == src.checkpoints.front().ids.size() &&
          same_state(got.checkpoints.front(), src.checkpoints.front()));
    if (at == (int64_t) src.live.ids.size()) {
        CHECK(got.checkpoints.size() == 1);
    } else {
        CHECK(got.checkpoints.size() == 2 && (int64_t) got.checkpoints[1].ids.size() == at &&
              same_state(got.checkpoints[1], want));
    }
}

using Src = ConversationCheckpoint::Source;

// a chat of `ids` with a checkpoint of the given source at each length
SavedConversation chat(const std::vector<int32_t>& ids, const std::vector<std::pair<size_t, Src>>& checks) {
    SavedConversation s = image(ids, {});
    for (const auto& c : checks) {
        s.checkpoints.push_back(state(ids, c.first));
        s.checkpoints.back().source = c.second;
    }
    return s;
}

void copy_state_bytes(ConversationCheckpoint& to, const ConversationCheckpoint& from) {
    to.state_a = from.state_a; to.state_b = from.state_b; to.state_c = from.state_c; to.state_d = from.state_d; to.state_e = from.state_e;
}

// state files in `dir` ("<identity>-s<key>.bcs")
size_t state_files(const std::string& dir) {
    std::vector<basalt::platform::DirFile> files;
    size_t n = 0;
    if (basalt::platform::list_files(dir, files))
        for (const auto& f : files) n += f.name.size() > 18 && f.name[17] == 's';
    return n;
}

void remove_dir(const std::string& dir) {
    std::vector<basalt::platform::DirFile> left;
    if (basalt::platform::list_files(dir, left))
        for (const auto& f : left) basalt::platform::remove_file(dir + "/" + f.name);
    basalt::platform::remove_file(dir);
}

bool open_store(ConversationStore& st, bool use_arena, const std::string& dir, uint64_t identity,
                uint64_t files_budget, uint64_t arena_bytes, uint64_t unit_bytes, std::string& err,
                uint32_t extent_cells = 1024, bool strict = false) {
    if (!use_arena) return st.open(dir, identity, files_budget, err);
    ConversationStore::ArenaConfig cfg;
    cfg.path = dir;
    cfg.arena_bytes = arena_bytes;
    cfg.unit_bytes = unit_bytes;
    cfg.extent_cells = extent_cells;
    cfg.max_bytes_per_day = 0;        // tests verify TBW counters directly without hitting cap
    cfg.io_rate_bytes_per_s = 0;      // full speed in unit tests
    cfg.strict = strict;
    return st.open_arena(cfg, identity, err);
}

// Corrupts a payload byte of the first matching arena unit in `bka_path`:
//   kind == 0: extent unit ("BKAEXT01")
//   kind == 2: small State record unit ("BKAREC01", kind==2, total_payload_bytes < max_payload)
bool corrupt_arena_unit(const std::string& bka_path, uint32_t target_kind, uint64_t max_payload = UINT64_MAX) {
    std::FILE* fp = basalt::platform::open_file_utf8(bka_path, "r+b");
    if (!fp) return false;
    uint64_t fsz = 0;
    if (!basalt::platform::file_size(bka_path, fsz)) { std::fclose(fp); return false; }
    std::vector<uint8_t> page(4096);
    uint64_t hit_off = UINT64_MAX;
    for (uint64_t off = 8192; off + 8192 <= fsz; off += 4096) {
        if (basalt::platform::fseek64(fp, (int64_t) off, SEEK_SET) != 0) break;
        if (std::fread(page.data(), 1, 64, fp) != 64) break;
        if (target_kind == 0 && std::memcmp(page.data(), "BKAEXT01", 8) == 0) {
            hit_off = off + 4096 + 128;
            break;
        }
        if (target_kind == 2 && std::memcmp(page.data(), "BKAREC01", 8) == 0) {
            uint32_t kind = 0;
            uint64_t tot = 0;
            std::memcpy(&kind, page.data() + 12, 4);
            std::memcpy(&tot, page.data() + 40, 8);
            if (kind == 2 && tot > 256 && tot < max_payload) {
                hit_off = off + 4096 + 128;
                break;
            }
        }
    }
    bool ok = false;
    if (hit_off != UINT64_MAX && hit_off < fsz) {
        if (basalt::platform::fseek64(fp, (int64_t) hit_off, SEEK_SET) == 0) {
            const int c = std::fgetc(fp);
            if (c != EOF && basalt::platform::fseek64(fp, (int64_t) hit_off, SEEK_SET) == 0) {
                ok = std::fputc(c ^ 0x5a, fp) != EOF;
            }
        }
    }
    std::fclose(fp);
    return ok;
}
}  // namespace

// A model with compressed caches: its layers hold rows of `page_size` cells, no scales or pooled rows, and only one
// part of running state.
void compressed_rows(const std::string& dir, bool use_arena) {
    constexpr uint64_t kLatentRow = 1024, kKeyRow = 256;
    std::vector<int32_t> ids(9000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 11 + 5);
    const auto running = [&](size_t len) {
        ConversationCheckpoint c;
        c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
        fill(c.state_a, 1u << 20);
        return c;
    };
    SavedConversation src;
    src.live = running(ids.size());
    src.checkpoints.push_back(running(4097));
    src.checkpoints.back().source = ConversationCheckpoint::kRoot;
    src.checkpoints.push_back(running(5000));
    for (int ratio : {1, 2, 2, 1}) {
        ConversationKv k;
        const int64_t rows = (int64_t) ids.size() / ratio + 1;
        k.page_size = ratio;
        k.cells = rows * ratio;
        fill(k.k, (size_t) rows * kLatentRow);
        fill(k.v, (size_t) rows * kKeyRow);
        src.kv.push_back(std::move(k));
    }
    const auto check_at = [&](const SavedConversation& got, int64_t at, const ConversationCheckpoint& c) {
        CHECK((int64_t) got.live.ids.size() == at);
        CHECK(got.live.state_a == c.state_a);
        CHECK(got.kv.size() == src.kv.size());
        for (size_t i = 0; i < got.kv.size() && i < src.kv.size(); ++i) {
            const int64_t r = src.kv[i].page_size, rows = (at + r - 1) / r;
            CHECK(got.kv[i].page_size == r);
            CHECK(got.kv[i].cells == rows * r);
            CHECK(got.kv[i].k.size() == (size_t) rows * kLatentRow);
            CHECK(got.kv[i].v.size() == (size_t) rows * kKeyRow);
            CHECK(prefix_of(got.kv[i].k, src.kv[i].k));
            CHECK(prefix_of(got.kv[i].v, src.kv[i].v));
        }
    };
    std::string err;
    {
        ConversationStore st;
        st.set_row_cells(1);
        CHECK(open_store(st, use_arena, dir, 77, 1ull << 30, 128ull << 20, 4ull << 20, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 30));
        st.flush();
        CHECK(st.stats().written == 1);
    }
    ConversationStore st;   // a restart: only the files / arena
    st.set_row_cells(1);
    CHECK(open_store(st, use_arena, dir, 77, 1ull << 30, 128ull << 20, 4ull << 20, err));
    std::vector<int32_t> p(ids.begin(), ids.begin() + 4200);
    p.push_back(-5);
    auto m = st.best(p.data(), p.size(), {}, true);
    CHECK(m.tokens == 4097);
    SavedConversation got;
    CHECK(st.load(m, got, err));   // odd: the last row of a ratio 2 layer is only half under the match
    check_at(got, 4097, src.checkpoints[0]);
    p.assign(ids.begin(), ids.begin() + 7000);
    p.push_back(-5);
    m = st.best(p.data(), p.size(), {}, true);
    CHECK(m.tokens == 5000);
    SavedConversation got2;
    CHECK(st.load(m, got2, err));
    check_at(got2, 5000, src.checkpoints[1]);
}

// Cell-major KV with fp16 pooled indexer rows (page_size = 1, row_cells = 4): both the queued-RAM load and a
// restart disk load cut cleanly at positions that are not multiples of row_cells.
void fp16_pooled_rows(const std::string& dir, bool use_arena) {
    constexpr int64_t kRowBytes = 656, kPool = 4, kPoolDim = 64, kPoolRowBytes = kPoolDim * 2;
    std::vector<int32_t> ids(9001);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 11 + 3);
    auto running = [&](size_t len) {
        ConversationCheckpoint c;
        c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
        fill(c.state_a, 1u << 20);
        return c;
    };
    SavedConversation src;
    src.live = running(ids.size());
    src.checkpoints.push_back(running(4097));
    src.checkpoints.back().source = ConversationCheckpoint::kRoot;
    src.checkpoints.push_back(running(5003));
    for (int l = 0; l < 2; ++l) {
        ConversationKv k;
        k.format = 1;
        k.page_size = 1;
        k.cells = (int64_t) ids.size();
        k.pooled_rows = (int64_t) ids.size() / kPool + 1;
        k.idx_dim = kPoolDim;
        fill(k.k, (size_t) k.cells * kRowBytes);
        fill(k.pooled, (size_t) k.pooled_rows * kPoolRowBytes);
        src.kv.push_back(std::move(k));
    }
    const auto check_at = [&](const SavedConversation& got, int64_t at, const ConversationCheckpoint& c) {
        CHECK((int64_t) got.live.ids.size() == at);
        CHECK(got.live.state_a == c.state_a);
        CHECK(got.kv.size() == src.kv.size());
        const int64_t want_rows = at / kPool + 1;
        for (size_t i = 0; i < got.kv.size() && i < src.kv.size(); ++i) {
            CHECK(got.kv[i].page_size == 1);
            CHECK(got.kv[i].cells == at);
            CHECK(got.kv[i].pooled_rows == want_rows);
            CHECK(got.kv[i].k.size() == (size_t) at * kRowBytes && prefix_of(got.kv[i].k, src.kv[i].k));
            CHECK(got.kv[i].pooled.size() == (size_t) want_rows * kPoolRowBytes &&
                  prefix_of(got.kv[i].pooled, src.kv[i].pooled));
        }
    };
    std::string err;
    {
        ConversationStore st;
        st.set_row_cells(kPool);
        CHECK(open_store(st, use_arena, dir, 88, 1ull << 30, 128ull << 20, 2ull << 20, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 30));
        // read from the write queue before flush (exercises kv_part_bytes on fp16 pooled rows)
        std::vector<int32_t> q(ids.begin(), ids.begin() + 4500);
        q.push_back(-5);
        auto mq = st.best(q.data(), q.size(), {}, true);
        CHECK(mq.tokens == 4097);
        SavedConversation gotq;
        CHECK(st.load(mq, gotq, err));
        check_at(gotq, 4097, src.checkpoints[0]);
        st.flush();
        CHECK(st.stats().written == 1);
    }
    ConversationStore st;   // fresh store from disk / arena
    st.set_row_cells(kPool);
    CHECK(open_store(st, use_arena, dir, 88, 1ull << 30, 128ull << 20, 2ull << 20, err));
    std::vector<int32_t> p(ids.begin(), ids.begin() + 6000);
    p.push_back(-5);
    auto m = st.best(p.data(), p.size(), {}, true);
    CHECK(m.tokens == 5003);
    SavedConversation got;
    CHECK(st.load(m, got, err));
    check_at(got, 5003, src.checkpoints[1]);
    CHECK(st.stats().files == 1);
}

void run_backend_suite(bool use_arena, const std::string& dir) {
    remove_dir(dir);
    std::vector<int32_t> ids(10000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + 3);
    basalt::core::plan::SessionDemand demand;
    demand.reset(48, 512, 10);
    basalt::core::plan::SessionDemand::Profile profile;
    std::vector<uint32_t> row(demand.size());
    for (size_t i = 0; i < row.size(); i += 512) std::fill_n(row.begin() + i, 10, 1);
    demand.observe(profile, row, 1, false);
    const SavedConversation src = [&] {   // its live end far past the last checkpoint
        SavedConversation c = image(ids, {2048, 4096, 5000});
        demand.save(profile, c.checkpoints.back().state_a.data());
        c.checkpoints[0].source = ConversationCheckpoint::kRoot;
        return c;
    }();
    const uint64_t id = 42;
    constexpr uint64_t kArenaBytes = 128ull << 20;
    constexpr uint64_t kUnitBytes = 2ull << 20;
    std::string bka_path;
    {
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(open_store(st, use_arena, dir, id, 1ull << 30, kArenaBytes, kUnitBytes, err));
        CHECK(st.is_arena() == use_arena);
        if (use_arena) bka_path = st.arena_path();
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 30));
        CHECK(st.holds(src.live.ids, src.live.imgs, src.cvec));
        // a prompt past the turn checkpoint but off the live tokens: the checkpoint
        std::vector<int32_t> p(ids.begin(), ids.begin() + 9500);
        p.push_back(-5);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == 5000);
        SavedConversation got;
        CHECK(st.load(m, got, err));   // possibly still queued: out of RAM
        check_cut(got, src, 5000, src.checkpoints[2]);
        st.flush();
        CHECK(st.stats().written == 1);
        SavedConversation got2;
        CHECK(st.load(m, got2, err));   // from the files / arena: whole blocks and part of the next
        check_cut(got2, src, 5000, src.checkpoints[2]);
        basalt::core::plan::SessionDemand::Profile restored;
        CHECK(demand.load(restored, got2.live.state_a.data(), got2.live.state_a.size()));
        CHECK(restored.mass == profile.mass && restored.p.front() > restored.p.back());
        // a cut on the first 4096-cell block's edge: its cells from earlier blocks, the pooled row past them from the next
        std::vector<int32_t> q(ids.begin(), ids.begin() + 4500);
        q.push_back(-5);
        auto m2 = st.best(q.data(), q.size(), {}, true);
        CHECK(m2.tokens == 4096);
        SavedConversation got3;
        CHECK(st.load(m2, got3, err));
        check_cut(got3, src, 4096, src.checkpoints[1]);
        // another control-vector state or another picture never matches
        CHECK(st.best(p.data(), p.size(), {}, false).tokens == 0);
        CHECK(st.best(p.data(), p.size(), {ConversationImageKey{4500, 9}}, true).tokens == 4096);
    }
    {
        // a fresh store on the same directory: the index comes from the file / arena (as after a restart)
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(open_store(st, use_arena, dir, id, 1ull << 30, kArenaBytes, kUnitBytes, err));
        CHECK(st.stats().files == 1);
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == 10000);
        SavedConversation got;
        CHECK(st.load(m, got, err));
        check_cut(got, src, 10000, src.live);
        // another identity sees nothing
        ConversationStore other;
        other.set_row_cells(4);
        CHECK(open_store(other, use_arena, dir, id + 1, 1ull << 30, 32ull << 20, kUnitBytes, err));
        CHECK(other.best(p.data(), p.size(), {}, true).tokens == 0);
    }
    {
        // the same conversation a turn on, with the bytes it had: only its new state and its tail are written; its live
        // end a reply past the turn's checkpoint, it is stored as of that checkpoint
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(open_store(st, use_arena, dir, id, 1ull << 30, kArenaBytes, kUnitBytes, err));
        std::vector<int32_t> ids2 = ids;
        for (int i = 0; i < 300; ++i) ids2.push_back(91 + i);
        SavedConversation next = src;
        next.live = state(ids2, ids2.size());
        next.checkpoints.push_back(state(ids2, ids.size()));
        next.checkpoints.back().state_a = src.live.state_a;   // the turn's checkpoint: the state the conversation had
        next.checkpoints.back().state_b = src.live.state_b;
        next.checkpoints.back().state_c = src.live.state_c;
        next.checkpoints.back().state_d = src.live.state_d;
        next.checkpoints.back().state_e = src.live.state_e;
        next.live.ids = ids2;
        SavedConversation longer = image(ids2, {});
        for (size_t i = 0; i < next.kv.size(); ++i) {   // the old cells' bytes, then new ones
            ConversationKv k = longer.kv[i];
            const ConversationKv& old = src.kv[i];
            ConversationBuffer* to[5] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
            const ConversationBuffer* from[5] = {&old.k, &old.v, &old.k_scale, &old.v_scale, &old.pooled};
            for (int b = 0; b < 5; ++b) {
                std::vector<uint8_t> tmp(from[b]->size());
                from[b]->read(tmp.data(), 0, tmp.size());
                to[b]->visit(0, tmp.size(), [&](uint8_t* q, size_t c, size_t at) { std::memcpy(q, tmp.data() + at, c); return true; });
            }
            next.kv[i] = std::move(k);
        }
        const uint64_t before = dir_bytes(dir);
        const uint64_t ext_written_before = use_arena ? st.arena_stats().written_extent : 0;
        const SavedConversation keep = next;
        CHECK(st.put(std::move(next), 1ull << 30));
        st.flush();
        const auto s = st.stats();
        CHECK(s.files == 1 && s.written == 1);
        // the turn's checkpoint and its tail; no live state, no block and no old checkpoint again
        CHECK(s.written_bytes < (uint64_t) (keep.live.state_a.size() + 3 * (2u << 20)));
        if (!use_arena) {
            CHECK(dir_bytes(dir) < before + s.written_bytes);   // the old conversation file is gone
        } else {
            const auto ast = st.arena_stats();
            CHECK(dir_bytes(dir) == before);                    // preallocated arena never grows
            CHECK(ast.written_extent == ext_written_before);    // 0 extent bytes rewritten
            CHECK(ast.clean_skips == 9 && ast.dedupe == 9 && ast.lineage_mismatch == 0);
        }
        std::vector<int32_t> p = ids2;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == (int64_t) ids.size());
        SavedConversation got;
        CHECK(st.load(m, got, err));
        for (size_t i = 0; i < got.kv.size(); ++i) CHECK(prefix_of(got.kv[i].k, keep.kv[i].k) && prefix_of(got.kv[i].pooled, keep.kv[i].pooled));
        CHECK(got.live.ids.size() == ids.size() && same_state(got.live, src.live));
        // the chain keeps the checkpoint the state came from
        CHECK(got.checkpoints.size() == 2 && got.checkpoints.back().ids.size() == ids.size() &&
              same_state(got.checkpoints.back(), src.live));
        // the old turn's prefix still reads back from the shared files / arena
        std::vector<int32_t> q(ids.begin(), ids.begin() + 9500);
        q.push_back(-5);
        auto m2 = st.best(q.data(), q.size(), {}, true);
        CHECK(m2.tokens == 5000);
        SavedConversation got2;
        CHECK(st.load(m2, got2, err));
        check_cut(got2, src, 5000, src.checkpoints[2]);
        basalt::core::plan::SessionDemand::Profile restored;
        CHECK(demand.load(restored, got2.live.state_a.data(), got2.live.state_a.size()));
        CHECK(restored.mass == profile.mass && restored.p.front() > restored.p.back());
    }
    {
        // a fresh store again: the conversation stored as of its checkpoint reads back from the checkpoint's state
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(open_store(st, use_arena, dir, id, 1ull << 30, kArenaBytes, kUnitBytes, err));
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == (int64_t) ids.size());
        SavedConversation got;
        CHECK(st.load(m, got, err));
        CHECK(got.live.ids.size() == ids.size() && same_state(got.live, src.live));
    }
    {
        // one changed payload byte of a shared block / extent: the read fails, the conversation and the block go
        std::string block_path;
        if (!use_arena) {
            std::vector<basalt::platform::DirFile> files;
            CHECK(basalt::platform::list_files(dir, files));
            std::string block;
            uint64_t block_bytes = 0;
            for (const auto& f : files)
                if (f.name.size() > 18 && f.name[17] == 'b') { block = f.name; block_bytes = f.bytes; }
            CHECK(!block.empty());
            block_path = dir + "/" + block;
            std::FILE* f = block.empty() ? nullptr : basalt::platform::open_file_utf8(block_path, "r+b");
            CHECK(f != nullptr);
            if (f) {
                basalt::platform::fseek64(f, (int64_t) block_bytes - 8192, SEEK_SET);
                const int c = std::fgetc(f);
                basalt::platform::fseek64(f, (int64_t) block_bytes - 8192, SEEK_SET);
                std::fputc(c ^ 0x5a, f);
                std::fclose(f);
            }
        } else {
            CHECK(corrupt_arena_unit(bka_path, 0));
        }
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(open_store(st, use_arena, dir, id, 1ull << 30, kArenaBytes, kUnitBytes, err));
        CHECK(st.stats().files == 1);
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens > 0);
        SavedConversation got;
        CHECK(!st.load(m, got, err));
        CHECK(st.stats().files == 0);
        if (!use_arena) {
            uint64_t sz = 0;
            CHECK(!basalt::platform::file_size(block_path, sz));
        } else {
            CHECK(st.arena_stats().corrupt_drops >= 1 && st.arena_stats().extent_count == 0);
        }
    }
    {
        // the budget: a second conversation pushes the least recently used one out
        const std::string dbud = dir + "-budget";
        remove_dir(dbud);
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        SavedConversation a = src;
        const uint64_t one = a.bytes();
        // Arena: ~25 units of 2 MiB (56 MiB total): fits `a` (18 units), evicts `a` when `b` (14 units) arrives.
        CHECK(open_store(st, use_arena, dbud, id, one + one / 2, 56ull << 20, kUnitBytes, err));
        CHECK(st.put(std::move(a), 1ull << 30));
        st.flush();
        std::vector<int32_t> ids2(ids.size());
        for (size_t i = 0; i < ids2.size(); ++i) ids2[i] = (int32_t) (i * 5 + 1);
        SavedConversation b = image(ids2, {4096});
        CHECK(st.put(std::move(b), 1ull << 30));
        st.flush();
        const auto s = st.stats();
        CHECK(s.files == 1 && s.evicted == 1);
        std::vector<int32_t> p = ids2;
        p.push_back(0);
        CHECK(st.best(p.data(), p.size(), {}, true).tokens == 10000);
        // the same conversation a turn later supersedes it
        std::vector<int32_t> ids3 = ids2;
        for (int i = 0; i < 300; ++i) ids3.push_back(77);
        SavedConversation c = image(ids3, {4096, 10000});
        CHECK(st.put(std::move(c), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1);
        p = ids3;
        p.push_back(0);
        CHECK(st.best(p.data(), p.size(), {}, true).tokens == 10000);   // as of its checkpoint, 300 tokens back
        remove_dir(dbud);
    }
    {
        // only the root and the last three turn ends are written; strides and older turn ends are not
        const std::string d2 = dir + "-keep";
        remove_dir(d2);
        std::vector<int32_t> a(12000);
        for (size_t i = 0; i < a.size(); ++i) a[i] = (int32_t) (i * 11 + 5);
        const Src T = ConversationCheckpoint::kTurnEnd, P = ConversationCheckpoint::kPeriodic, R = ConversationCheckpoint::kRoot;
        const SavedConversation sa = chat(a, {{1000, R}, {3000, P}, {4000, T}, {5000, P}, {6000, T}, {7000, T},
                                              {8000, T}, {9000, T}, {9500, P}});
        std::string err;
        {
            ConversationStore st;
            st.set_row_cells(4);
            CHECK(open_store(st, use_arena, d2, id, 1ull << 30, kArenaBytes, kUnitBytes, err));
            SavedConversation copy = sa;
            CHECK(st.put(std::move(copy), 1ull << 30));
            st.flush();
            CHECK(st.stats().written == 1);
            CHECK((use_arena ? st.arena_stats().state_count : state_files(d2)) == 4);   // root 1000, turn ends 7000, 8000, 9000
            // a cut at a state that was not written goes back to the nearest one before it
            std::vector<int32_t> p(a.begin(), a.begin() + 6500);
            p.push_back(-5);
            auto m = st.best(p.data(), p.size(), {}, true);
            CHECK(m.tokens == 1000);
            SavedConversation got;
            CHECK(st.load(m, got, err));
            CHECK(got.live.ids.size() == 1000 && same_state(got.live, sa.checkpoints[0]));
            CHECK(got.kv.size() == sa.kv.size());
            for (size_t i = 0; i < got.kv.size(); ++i)
                CHECK(prefix_of(got.kv[i].k, sa.kv[i].k) && prefix_of(got.kv[i].pooled, sa.kv[i].pooled));
            // past a stride: the turn end before it, with the root beside
            p.assign(a.begin(), a.begin() + 9700);
            p.push_back(-5);
            m = st.best(p.data(), p.size(), {}, true);
            CHECK(m.tokens == 9000);
            SavedConversation g2;
            CHECK(st.load(m, g2, err));
            CHECK(same_state(g2.live, sa.checkpoints[7]));
            CHECK(g2.checkpoints.size() == 2 && g2.checkpoints[0].ids.size() == 1000 &&
                  g2.checkpoints[0].source == R && same_state(g2.checkpoints[0], sa.checkpoints[0]) &&
                  g2.checkpoints[1].source == T);
            // the live end is a reply past the last turn end: stored as of it
            p = a;
            p.push_back(-5);
            CHECK(st.best(p.data(), p.size(), {}, true).tokens == 9000);
        }
        {
            ConversationStore st;
            st.set_row_cells(4);   // after a restart the kinds come from the file / arena
            CHECK(open_store(st, use_arena, d2, id, 1ull << 30, kArenaBytes, kUnitBytes, err));
            std::vector<int32_t> p(a.begin(), a.begin() + 8200);
            p.push_back(-5);
            auto m = st.best(p.data(), p.size(), {}, true);
            CHECK(m.tokens == 8000);
            SavedConversation got;
            CHECK(st.load(m, got, err));
            CHECK(same_state(got.live, sa.checkpoints[6]) && got.checkpoints.size() == 2 &&
                  got.checkpoints[0].source == R && got.checkpoints[1].source == T);
        }
        remove_dir(d2);
        // two chats that share a root: its state is shared, and stays while either chat is stored
        const std::string d3 = dir + "-share";
        remove_dir(d3);
        std::vector<int32_t> b = a;
        for (size_t i = 1500; i < b.size(); ++i) b[i] = (int32_t) (i * 13 + 2);
        SavedConversation sb = chat(b, {{1000, R}, {7000, T}, {8000, T}, {9000, T}});
        copy_state_bytes(sb.checkpoints[0], sa.checkpoints[0]);
        {
            SavedConversation first = sa;
            ConversationStore probe;
            probe.set_row_cells(4);
            CHECK(open_store(probe, use_arena, d3, id, 1ull << 30, 56ull << 20, kUnitBytes, err));
            CHECK(probe.put(std::move(first), 1ull << 30));
            probe.flush();
        }
        const uint64_t one = dir_bytes(d3);
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(open_store(st, use_arena, d3, id, one + one / 4, 56ull << 20, kUnitBytes, err));
        CHECK(st.stats().files == 1 && (use_arena ? st.arena_stats().state_count : state_files(d3)) == 4);
        CHECK(st.put(SavedConversation(sb), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1 && st.stats().evicted == 1);   // the first chat went out of the budget
        CHECK((use_arena ? st.arena_stats().state_count : state_files(d3)) == 4);   // its three turn ends are gone; the shared root stays with the second
        std::vector<int32_t> p(b.begin(), b.begin() + 7500);
        p.push_back(-5);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == 7000);
        SavedConversation got;
        CHECK(st.load(m, got, err));
        CHECK(same_state(got.live, sb.checkpoints[1]) && same_state(got.checkpoints[0], sa.checkpoints[0]));
        remove_dir(d3);
    }
    {
        const std::string dir2 = dir + "-rows";
        remove_dir(dir2);
        compressed_rows(dir2, use_arena);
        remove_dir(dir2);
    }
    {
        const std::string dir3 = dir + "-fp16pool";
        remove_dir(dir3);
        fp16_pooled_rows(dir3, use_arena);
        remove_dir(dir3);
    }
    {
        // Stale Match::index TOCTOU: erasing an earlier entry shifts indices in entries_.
        // 1) A match on a surviving entry must still resolve to that entry (not its shifted neighbor).
        // 2) A match on a dropped/superseded entry must miss cleanly without loading or deleting its shifted neighbor.
        const std::string dir4 = dir + "-toctou";
        remove_dir(dir4);
        std::string err;
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(open_store(st, use_arena, dir4, id, 1ull << 30, kArenaBytes, kUnitBytes, err));
        auto seq = [](int32_t base, size_t n) {
            std::vector<int32_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = base + (int32_t) i;
            return v;
        };
        const std::vector<int32_t> a = seq(10000, 500), b = seq(20000, 500), c = seq(30000, 500);
        const SavedConversation sa = chat(a, {{200, Src::kRoot}, {500, Src::kTurnEnd}}),
                                sb = chat(b, {{200, Src::kRoot}, {500, Src::kTurnEnd}}),
                                sc = chat(c, {{200, Src::kRoot}, {500, Src::kTurnEnd}});
        CHECK(st.put(SavedConversation(sa), 1ull << 30));
        CHECK(st.put(SavedConversation(sb), 1ull << 30));
        CHECK(st.put(SavedConversation(sc), 1ull << 30));
        st.flush();

        std::vector<int32_t> pa = a, pb = b;
        pa.push_back(-1);
        pb.push_back(-1);
        const auto ma = st.best(pa.data(), pa.size(), {}, true);
        const auto mb = st.best(pb.data(), pb.size(), {}, true);
        CHECK(ma.tokens == 500 && mb.tokens == 500);

        // Supersede A (drops entry 0, shifting B and C down by 1).
        std::vector<int32_t> a2 = a;
        for (int i = 0; i < 100; ++i) a2.push_back(90000 + i);
        SavedConversation sa2 = chat(a2, {{200, Src::kRoot}, {500, Src::kTurnEnd}, {600, Src::kTurnEnd}});
        CHECK(st.put(std::move(sa2), 1ull << 30));
        st.flush();

        // Surviving match B must load B (not C, which now sits at B's old index).
        SavedConversation got_b;
        CHECK(st.load_bytes(mb) > 0);
        CHECK(st.load(mb, got_b, err));
        CHECK(got_b.live.ids == b && same_state(got_b.live, sb.checkpoints[1]));

        // Stale match A (superseded) must return false without loading B or deleting B from disk.
        const size_t dropped_before = st.stats().dropped;
        SavedConversation got_a;
        CHECK(st.load_bytes(ma) == 0);
        CHECK(!st.load(ma, got_a, err));
        CHECK(st.stats().dropped == dropped_before);

        // Also test mismatched-length neighbor: load() must not hit "no state at the match" and delete the neighbor.
        const std::vector<int32_t> d = seq(40000, 520), e = seq(50000, 700);
        const SavedConversation sd = chat(d, {{200, Src::kRoot}, {520, Src::kTurnEnd}}),
                                se = chat(e, {{300, Src::kRoot}, {700, Src::kTurnEnd}});
        CHECK(st.put(SavedConversation(sd), 1ull << 30));
        CHECK(st.put(SavedConversation(se), 1ull << 30));
        st.flush();
        std::vector<int32_t> pd = d, pe = e;
        pd.push_back(-1);
        pe.push_back(-1);
        const auto md = st.best(pd.data(), pd.size(), {}, true);
        CHECK(md.tokens == 520);
        std::vector<int32_t> d2 = d;
        for (int i = 0; i < 80; ++i) d2.push_back(95000 + i);
        CHECK(st.put(chat(d2, {{200, Src::kRoot}, {520, Src::kTurnEnd}, {600, Src::kTurnEnd}}), 1ull << 30));
        st.flush();
        const size_t dropped_before2 = st.stats().dropped;
        SavedConversation got_d;
        CHECK(!st.load(md, got_d, err));
        CHECK(st.stats().dropped == dropped_before2);
        const auto me = st.best(pe.data(), pe.size(), {}, true);
        SavedConversation got_e;
        CHECK(me.tokens == 700 && st.load(me, got_e, err) && got_e.live.ids == e);
        remove_dir(dir4);
    }
    {
        // Hybrid pooled-only (ratio=128) + per-position (k/v, no pooled rows) layout:
        // verifies multi-block writes, cuts on exact 4096-cell block boundaries, queued & reopened loads.
        const std::string dir5 = dir + "-hybrid";
        remove_dir(dir5);
        constexpr int64_t kRatio = 128, kHcaRow = 528, kDsaRow = 592, kIdxRow = 72;
        std::vector<int32_t> hids(13000);   // > 8192 + kLiveSlack (4096) so the live tail is stored too
        for (size_t i = 0; i < hids.size(); ++i) hids[i] = (int32_t) (i * 31 + 7);
        SavedConversation hsrc;
        hsrc.live = state(hids, hids.size());
        for (size_t ck : {size_t(2048), size_t(4096), size_t(5000), size_t(8192)})
            hsrc.checkpoints.push_back(state(hids, ck));
        hsrc.checkpoints[0].source = ConversationCheckpoint::kRoot;
        // Layer 0: HCA compressed cache (pooled-only, k/v empty)
        {
            ConversationKv k;
            k.format = 1;
            k.page_size = 1;
            k.cells = (int64_t) hids.size();
            k.heads = 1;
            k.head_dim = 512;
            k.idx_dim = 512;
            k.pooled_rows = k.cells / kRatio + 1;
            fill(k.pooled, (size_t) (k.pooled_rows * kHcaRow));
            hsrc.kv.push_back(std::move(k));
        }
        // Layer 1: DSA latent + indexer cache (k/v per position, pooled_rows = 0)
        {
            ConversationKv k;
            k.format = 1;
            k.page_size = 1;
            k.cells = (int64_t) hids.size();
            k.heads = 1;
            k.head_dim = 576;
            k.idx_dim = 128;
            k.pooled_rows = 0;
            fill(k.k, (size_t) (k.cells * kDsaRow));
            fill(k.v, (size_t) (k.cells * kIdxRow));
            hsrc.kv.push_back(std::move(k));
        }
        auto check_hybrid = [&](const SavedConversation& got, int64_t at, const ConversationCheckpoint& want) {
            CHECK((int64_t) got.live.ids.size() == at && same_state(got.live, want));
            CHECK(got.kv.size() == 2);
            if (got.kv.size() != 2) return;
            const ConversationKv& hca = got.kv[0];
            const int64_t rows = at / kRatio + 1;
            CHECK(hca.format == 1 && hca.page_size == 1 && hca.cells == at && hca.pooled_rows == rows);
            CHECK(hca.k.size() == 0 && hca.v.size() == 0 && hca.pooled.size() == (size_t) (rows * kHcaRow));
            CHECK(prefix_of(hca.pooled, hsrc.kv[0].pooled));
            const ConversationKv& dsa = got.kv[1];
            CHECK(dsa.format == 1 && dsa.page_size == 1 && dsa.cells == at && dsa.pooled_rows == 0);
            CHECK(dsa.k.size() == (size_t) (at * kDsaRow) && dsa.v.size() == (size_t) (at * kIdxRow) && dsa.pooled.size() == 0);
            CHECK(prefix_of(dsa.k, hsrc.kv[1].k) && prefix_of(dsa.v, hsrc.kv[1].v));
        };
        {
            ConversationStore st;
            st.set_row_cells(kRatio);
            std::string err;
            CHECK(open_store(st, use_arena, dir5, 99, 1ull << 30, kArenaBytes, kUnitBytes, err));
            CHECK(st.put(SavedConversation(hsrc), 1ull << 30));
            // Queued RAM cut at 5000
            std::vector<int32_t> p5(hids.begin(), hids.begin() + 6000);
            p5.push_back(-9);
            auto m5 = st.best(p5.data(), p5.size(), {}, true);
            CHECK(m5.tokens == 5000);
            SavedConversation got;
            CHECK(st.load(m5, got, err));
            check_hybrid(got, 5000, hsrc.checkpoints[2]);
            st.flush();
            CHECK(st.stats().written == 1);
            // Disk cuts at 4096 (block edge), 5000 (mid-block), 8192 (second block edge)
            for (const auto& [cut_at, ck_idx] : std::vector<std::pair<int64_t, size_t>>{{4096, 1}, {5000, 2}, {8192, 3}}) {
                std::vector<int32_t> pc(hids.begin(), hids.begin() + (size_t) cut_at + 100);
                pc.push_back(-9);
                auto mc = st.best(pc.data(), pc.size(), {}, true);
                CHECK(mc.tokens == cut_at);
                SavedConversation gc;
                CHECK(st.load(mc, gc, err));
                check_hybrid(gc, cut_at, hsrc.checkpoints[ck_idx]);
            }
        }
        {
            // Reopen store and load full 13000-token live conversation from disk / arena
            ConversationStore st;
            st.set_row_cells(kRatio);
            std::string err;
            CHECK(open_store(st, use_arena, dir5, 99, 1ull << 30, kArenaBytes, kUnitBytes, err));
            std::vector<int32_t> pf = hids;
            pf.push_back(-9);
            auto mf = st.best(pf.data(), pf.size(), {}, true);
            CHECK(mf.tokens == 13000);
            SavedConversation gf;
            CHECK(st.load(mf, gf, err));
            check_hybrid(gf, 13000, hsrc.live);
        }
        remove_dir(dir5);
    }
    {
        // Queue cap & disk fits overflow guards, row_cells == 0 guard, and corrupt shared part cascading drop.
        const std::string dir6 = dir + "-hardening";
        remove_dir(dir6);
        std::string err;
        {
            ConversationStore st;
            st.set_row_cells(0);   // must clamp to >= 1 instead of dividing by zero
            CHECK(open_store(st, use_arena, dir6, id, 1ull << 30, 64ull << 20, kUnitBytes, err));
            CHECK(!st.fits(std::numeric_limits<uint64_t>::max()));

            auto seq = [](int32_t base, size_t n) {
                std::vector<int32_t> v(n);
                for (size_t i = 0; i < n; ++i) v[i] = base + (int32_t) i;
                return v;
            };
            const std::vector<int32_t> a = seq(60000, 600);
            SavedConversation sa = chat(a, {{200, Src::kRoot}, {600, Src::kTurnEnd}});
            // Keep only non-pooled K/V so row_cells == 0 (clamped to 1) round-trips cleanly without divide-by-zero.
            sa.kv = {kv_layer((int64_t) a.size(), false)};

            // Image larger than queue_cap must be rejected cleanly without uint64 underflow.
            CHECK(!st.put(SavedConversation(sa), 16));
            CHECK(st.queued_bytes() == 0);

            CHECK(st.put(SavedConversation(sa), 1ull << 30));
            st.flush();
            CHECK(st.stats().files == 1);
            {
                std::vector<std::pair<int64_t, bool>> visited;
                st.visit_prefixes(true, [&](const int32_t*, int64_t len, const std::vector<ConversationImageKey>&, bool is_root) {
                    visited.emplace_back(len, is_root);
                });
                CHECK(visited.size() == 3 && visited[0] == std::make_pair(int64_t(600), false) &&
                      visited[1] == std::make_pair(int64_t(200), true) && visited[2] == std::make_pair(int64_t(600), false));
            }

            // Load with row_cells == 0 works cleanly without divide-by-zero.
            std::vector<int32_t> pa = a;
            pa.push_back(-1);
            const auto ma = st.best(pa.data(), pa.size(), {}, true);
            CHECK(ma.tokens == 600 && st.load_bytes(ma) > 0);
            SavedConversation got_ok;
            CHECK(st.load(ma, got_ok, err) && got_ok.live.ids == a);
        }
        remove_dir(dir6);

        // Corrupt a shared root state referenced by two chats: loading the first must fail,
        // drop the corrupt state, drop BOTH on-disk entries referencing it, and free/GC their orphaned parts.
        const std::string dir7 = dir + "-corrupt-shared";
        remove_dir(dir7);
        auto seq = [](int32_t base, size_t n) {
            std::vector<int32_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = base + (int32_t) i;
            return v;
        };
        const std::vector<int32_t> a = seq(60000, 600);
        std::vector<int32_t> lb = a;
        for (size_t i = 300; i < lb.size(); ++i) lb[i] = 70000 + (int32_t) i;
        SavedConversation ra = chat(a, {{200, Src::kRoot}, {600, Src::kTurnEnd}});
        SavedConversation rb = chat(lb, {{200, Src::kRoot}, {600, Src::kTurnEnd}});
        ra.checkpoints[0].state_a.assign(65536, 0x33);   // distinct small size so the shared root is uniquely identifiable
        copy_state_bytes(rb.checkpoints[0], ra.checkpoints[0]);
        std::string bka7;
        {
            ConversationStore st2;
            st2.set_row_cells(4);
            CHECK(open_store(st2, use_arena, dir7, id, 1ull << 30, 64ull << 20, kUnitBytes, err));
            if (use_arena) bka7 = st2.arena_path();
            CHECK(st2.put(SavedConversation(ra), 1ull << 30));
            CHECK(st2.put(SavedConversation(rb), 1ull << 30));
            st2.flush();
            CHECK(st2.stats().files == 2 && (use_arena ? st2.arena_stats().state_count : state_files(dir7)) == 3);
        }

        if (!use_arena) {
            std::vector<basalt::platform::DirFile> files7;
            CHECK(basalt::platform::list_files(dir7, files7));
            std::string root_file;
            uint64_t root_bytes = std::numeric_limits<uint64_t>::max();
            for (const auto& f : files7) {
                if (f.name.size() > 18 && f.name[17] == 's' && f.bytes < root_bytes) {
                    root_file = dir7 + "/" + f.name;
                    root_bytes = f.bytes;
                }
            }
            CHECK(!root_file.empty() && root_bytes > 8192 && root_bytes < (1u << 20));
            std::FILE* fp = basalt::platform::open_file_utf8(root_file, "r+b");
            CHECK(fp != nullptr);
            if (fp) {
                CHECK(basalt::platform::fseek64(fp, (int64_t) root_bytes - 4096, SEEK_SET) == 0);
                const int c = std::fgetc(fp);
                CHECK(c != EOF);
                CHECK(basalt::platform::fseek64(fp, (int64_t) root_bytes - 4096, SEEK_SET) == 0);
                CHECK(std::fputc(c ^ 0x5a, fp) != EOF);
                std::fclose(fp);
            }
        } else {
            CHECK(corrupt_arena_unit(bka7, 2, 1u << 20));
        }

        {
            ConversationStore st2;
            st2.set_row_cells(4);
            CHECK(open_store(st2, use_arena, dir7, id, 1ull << 30, 64ull << 20, kUnitBytes, err));
            std::vector<int32_t> qa(a.begin(), a.begin() + 250);
            qa.push_back(-9);
            const auto mra = st2.best(qa.data(), qa.size(), {}, true);
            CHECK(mra.tokens == 200);
            SavedConversation dummy;
            CHECK(!st2.load(mra, dummy, err));
            CHECK(st2.stats().files == 0 && (use_arena ? st2.arena_stats().state_count : state_files(dir7)) == 0);
            std::vector<int32_t> qb(lb.begin(), lb.begin() + 250);
            qb.push_back(-9);
            CHECK(st2.best(qb.data(), qb.size(), {}, true).tokens == 0);
        }
        remove_dir(dir7);
    }
    remove_dir(dir);
}

// 10-Turn-Append TBW test (Arena backend):
// Grows a single conversation over 10 turns (+512 tokens per turn, lengths 1536..6144), parking after EVERY turn,
// then re-parks Turn 10 unchanged. Proves each sealed 1024-cell extent is written EXACTLY once (0 rewrites),
// turns without a new sealed extent add 0 bytes to written_extent, and reopen + load is bit-identical to Turn 10.
void test_arena_ten_turn_append_tbw(const std::string& base_dir) {
    const std::string dir = base_dir + "-tbw10";
    remove_dir(dir);
    constexpr uint64_t kId = 9001;
    constexpr uint64_t kArenaBytes = 128ull << 20;
    constexpr uint64_t kUnitBytes = 2ull << 20;
    constexpr uint32_t kE = 1024;
    constexpr size_t kMaxTokens = 6144;

    // Master token stream and master KV/states so every turn extends the exact same byte prefix.
    std::vector<int32_t> full_ids(kMaxTokens);
    for (size_t i = 0; i < kMaxTokens; ++i) full_ids[i] = (int32_t) (1000 + i * 17);
    const SavedConversation master = image(full_ids, {512});
    ConversationCheckpoint root_ck = master.checkpoints[0];
    root_ck.source = ConversationCheckpoint::kRoot;

    auto slice_turn = [&](size_t len, const std::vector<size_t>& turn_ends) {
        SavedConversation s;
        s.geometry = master.geometry;
        s.layer_lo = master.layer_lo;
        s.layer_hi = master.layer_hi;
        s.cvec = true;
        s.live = state(full_ids, len);
        s.checkpoints.push_back(root_ck);
        for (size_t te : turn_ends) {
            ConversationCheckpoint ck = state(full_ids, te);
            ck.source = ConversationCheckpoint::kTurnEnd;
            s.checkpoints.push_back(std::move(ck));
        }
        // Build K/V slices directly from `master` so prefix cells [0, prev_len) are bit-identical across turns.
        for (size_t i = 0; i < master.kv.size(); ++i) {
            const ConversationKv& mk = master.kv[i];
            ConversationKv k;
            k.format = mk.format;
            k.heads = mk.heads;
            k.head_dim = mk.head_dim;
            k.page_size = mk.page_size;
            k.idx_dim = mk.idx_dim;
            k.cells = ((int64_t) len + kPage - 1) / kPage * kPage;
            k.pooled_rows = mk.pooled_rows > 0 ? (int64_t) len / 4 + 1 : 0;
            const ConversationBuffer* from[5] = {&mk.k, &mk.v, &mk.k_scale, &mk.v_scale, &mk.pooled};
            ConversationBuffer* to[5] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
            for (int b = 0; b < 5; ++b) {
                const uint64_t n = b < 4 ? (from[b]->size() / (uint64_t) mk.cells) * (uint64_t) k.cells
                                         : (mk.pooled_rows > 0 ? (from[b]->size() / (uint64_t) mk.pooled_rows) * (uint64_t) k.pooled_rows : 0);
                to[b]->resize_for_overwrite(n);
                to[b]->visit(0, n, [&](uint8_t* p, size_t c, size_t at) { return from[b]->read(p, at, c); });
            }
            s.kv.push_back(std::move(k));
        }
        return s;
    };

    SavedConversation turn10_ref;
    uint64_t one_extent_disk_bytes = 0;
    {
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(open_store(st, true, dir, kId, 0, kArenaBytes, kUnitBytes, err, kE));

        uint64_t prev_ext_written = 0;
        uint64_t prev_clean_skips = 0;
        uint64_t prev_dedupe = 0;
        uint64_t sealed_so_far = 0;
        std::vector<size_t> turn_ends;

        for (int turn = 1; turn <= 10; ++turn) {
            const size_t len = 1024u + (size_t) turn * 512u;   // 1536, 2048, 2560, ..., 6144
            SavedConversation img = slice_turn(len, turn_ends);
            // Store live end at `len` (add turn_end at `len` so kLiveSlack doesn't trim back to earlier turn).
            ConversationCheckpoint cur_ck = img.live;
            cur_ck.source = ConversationCheckpoint::kTurnEnd;
            img.checkpoints.push_back(cur_ck);
            turn_ends.push_back(len);
            if (turn == 10) turn10_ref = img;

            CHECK(st.put(std::move(img), 1ull << 30));
            st.flush();

            const KvSsdArenaStats ast = st.arena_stats();
            const uint64_t now_sealed = len / kE;
            const uint64_t newly_sealed = now_sealed - sealed_so_far;
            const uint64_t expected_skips = sealed_so_far;
            const uint64_t delta_ext_bytes = ast.written_extent - prev_ext_written;

            if (turn == 1) {
                CHECK(newly_sealed == 1 && delta_ext_bytes > 0);
                one_extent_disk_bytes = delta_ext_bytes;
            } else {
                CHECK(delta_ext_bytes == newly_sealed * one_extent_disk_bytes);
            }
            CHECK(ast.clean_skips - prev_clean_skips == expected_skips);
            CHECK(ast.dedupe - prev_dedupe == expected_skips);
            CHECK(ast.lineage_mismatch == 0);
            CHECK(ast.extent_count == now_sealed);

            prev_ext_written = ast.written_extent;
            prev_clean_skips = ast.clean_skips;
            prev_dedupe = ast.dedupe;
            sealed_so_far = now_sealed;
        }

        // Explicit 11th re-park of Turn 10 unchanged: 0 bytes written_extent, +6 clean_skips & +6 dedupe.
        CHECK(st.put(SavedConversation(turn10_ref), 1ull << 30));
        st.flush();
        const KvSsdArenaStats ast = st.arena_stats();
        CHECK(ast.written_extent == 6 * one_extent_disk_bytes);
        CHECK(ast.clean_skips - prev_clean_skips == 6);
        CHECK(ast.dedupe - prev_dedupe == 6);
        CHECK(ast.lineage_mismatch == 0);
        CHECK(st.stats().files == 1);
    }
    {
        // Reopen existing arena (arena_bytes = 0 -> no create/zero-fill) and verify bit-identical load of Turn 10.
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(open_store(st, true, dir, kId, 0, 0, kUnitBytes, err, kE));
        CHECK(st.stats().files == 1);
        std::vector<int32_t> prompt = full_ids;
        prompt.push_back(-77);
        const auto m = st.best(prompt.data(), prompt.size(), {}, true);
        CHECK(m.tokens == (int64_t) kMaxTokens);
        SavedConversation got;
        CHECK(st.load(m, got, err));
        CHECK(got.live.ids == turn10_ref.live.ids);
        CHECK(same_state(got.live, turn10_ref.live));
        CHECK(got.geometry == turn10_ref.geometry && got.layer_lo == turn10_ref.layer_lo &&
              got.layer_hi == turn10_ref.layer_hi && got.cvec == turn10_ref.cvec);
        CHECK(got.kv.size() == turn10_ref.kv.size());
        for (size_t i = 0; i < got.kv.size() && i < turn10_ref.kv.size(); ++i) {
            CHECK(got.kv[i].k == turn10_ref.kv[i].k);
            CHECK(got.kv[i].v == turn10_ref.kv[i].v);
            CHECK(got.kv[i].k_scale == turn10_ref.kv[i].k_scale);
            CHECK(got.kv[i].v_scale == turn10_ref.kv[i].v_scale);
            CHECK(got.kv[i].pooled == turn10_ref.kv[i].pooled);
        }
    }
    remove_dir(dir);
}

// Arena-specific edge cases: lineage_mismatch (write-once preserves original extent), strict mode on growing chat,
// NotFound / SizeMismatch / Locked open failures, and oversized extent rejection.
void test_arena_edge_cases(const std::string& base_dir) {
    const std::string dir = base_dir + "-arena-edge";
    remove_dir(dir);
    constexpr uint64_t kId = 12345;
    constexpr uint64_t kUnitBytes = 2ull << 20;
    std::string err;

    // 1. NotFound when arena_bytes == 0 and file does not exist.
    {
        ConversationStore st;
        CHECK(!open_store(st, true, dir, kId, 0, 0, kUnitBytes, err));
        CHECK(!st.enabled() && !err.empty());
    }

    // 2. lineage_mismatch: same prefix [0..1024), modified KV bytes -> 0 extent writes, lineage_mismatch == 1,
    //    original extent bytes preserved on disk.
    std::vector<int32_t> ids(2200);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (500 + i * 3);
    SavedConversation c1 = image(ids, {512, 2200});
    c1.checkpoints[0].source = ConversationCheckpoint::kRoot;
    SavedConversation c2 = c1;
    // Diverge after token 1500 (so extent 0 [0..1024) has IDENTICAL prefix key, but mutate its KV bytes).
    for (size_t i = 1500; i < c2.live.ids.size(); ++i) c2.live.ids[i] = 900000 + (int32_t) i;
    c2.checkpoints[1].ids = c2.live.ids;
    c2.kv[0].k.visit(0, 64, [](uint8_t* p, size_t n, size_t) { for (size_t i = 0; i < n; ++i) p[i] ^= 0xFFu; return true; });

    std::string bka_file;
    {
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(open_store(st, true, dir, kId, 0, 64ull << 20, kUnitBytes, err));
        bka_file = st.arena_path();
        CHECK(st.put(SavedConversation(c1), 1ull << 30));
        st.flush();
        const uint64_t ext_after_c1 = st.arena_stats().written_extent;
        CHECK(ext_after_c1 > 0);

        CHECK(st.put(SavedConversation(c2), 1ull << 30));
        st.flush();
        const KvSsdArenaStats ast = st.arena_stats();
        // Extent 0 had same prefix key -> NOT rewritten (lineage_mismatch == 1); Extent 1 [1024..2048) has new prefix key -> written (1x).
        CHECK(ast.lineage_mismatch == 1 && ast.clean_skips == 1 && ast.dedupe == 0);
        CHECK(ast.written_extent - ext_after_c1 == ext_after_c1 / 2);

        // Original extent 0 bytes are preserved on disk.
        std::vector<int32_t> p1 = c1.live.ids;
        p1.push_back(-1);
        auto m1 = st.best(p1.data(), p1.size(), {}, true);
        SavedConversation got1;
        CHECK(m1.tokens == 2200 && st.load(m1, got1, err));
        CHECK(got1.kv[0].k == c1.kv[0].k);
    }

    // 3. SizeMismatch when opening existing file with a different arena_bytes.
    {
        ConversationStore st;
        CHECK(!open_store(st, true, bka_file, kId, 0, 32ull << 20, kUnitBytes, err));
        CHECK(!st.enabled() && !err.empty());
    }

    // 4. Strict mode: growing conversation re-parks cleanly without aborting (never re-submits CLEAN extents).
    {
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(open_store(st, true, bka_file, kId, 0, 64ull << 20, kUnitBytes, err, 1024, /*strict=*/true));
        std::vector<int32_t> ids_grow = ids;
        for (int i = 0; i < 1100; ++i) ids_grow.push_back(80000 + i);
        SavedConversation cg = image(ids_grow, {512, 2200, ids_grow.size()});
        cg.checkpoints[0].source = ConversationCheckpoint::kRoot;
        const uint64_t ext_before = st.arena_stats().written_extent;
        CHECK(st.put(std::move(cg), 1ull << 30));
        st.flush();
        // Only extent 2 [2048..3072) was new (extents 0 and 1 were skipped cleanly in strict mode).
        CHECK(st.arena_stats().written_extent > ext_before);
        CHECK(st.arena_stats().extent_count >= 3);
    }

    // 5. Oversized extent rejected cleanly by put() when unit_bytes < extent payload.
    {
        const std::string dtiny = base_dir + "-tinyunit";
        remove_dir(dtiny);
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(open_store(st, true, dtiny, kId, 0, 16ull << 20, 256ull << 10, err));
        CHECK(!st.put(SavedConversation(c1), 1ull << 30));   // ~1.8 MiB extent > 252 KiB unit cap
        CHECK(st.queued_bytes() == 0);
        remove_dir(dtiny);
    }

    // 6. BudgetExceeded on growing conversation preserves the on-disk predecessor in RAM index (no lost prefix, no
    //    orphaned arena record when rolling 24h budget later resets and Turn 3 supersedes Turn 1).
    {
        const std::string dbud = base_dir + "-budget-supersede";
        remove_dir(dbud);
        std::atomic<int64_t> fake_now{1700000000};
        ConversationStore st;
        st.set_row_cells(4);
        ConversationStore::ArenaConfig cfg;
        cfg.path = dbud;
        cfg.arena_bytes = 64ull << 20;
        cfg.unit_bytes = kUnitBytes;
        cfg.extent_cells = 1024;
        // 12 MiB daily budget: Turn 1 (~10.2 MiB: 2 extents + 2 states + conv) fits; Turn 2 (+5.4 MiB) exceeds 12 MiB;
        // after +25h rolling reset, Turn 3 (~5.8 MiB delta reusing Turn 1's 2 extents & states) fits in 12 MiB.
        cfg.max_bytes_per_day = 12ull << 20;
        cfg.io_rate_bytes_per_s = 0;
        cfg.clock_fn = [&]() { return fake_now.load(); };
        CHECK(st.open_arena(cfg, kId, err));

        // Turn 1 (2200 tokens): succeeds and lands in arena.
        CHECK(st.put(SavedConversation(c1), 1ull << 30));
        st.flush();
        const uint64_t ext_after_t1 = st.arena_stats().written_extent;
        CHECK(ext_after_t1 > 0);
        CHECK(st.arena_stats().conversation_count == 1);
        CHECK(st.arena_stats().cap_refusals == 0);

        // Turn 2 (3300 tokens, extending Turn 1): rejected by 24h TBW budget in writer().
        std::vector<int32_t> ids_t2 = ids;
        for (int i = 0; i < 1100; ++i) ids_t2.push_back(71000 + i);
        SavedConversation c_t2 = image(ids_t2, {512, 2200, ids_t2.size()});
        c_t2.checkpoints[0].source = ConversationCheckpoint::kRoot;
        CHECK(st.put(std::move(c_t2), 1ull << 30));
        st.flush();
        CHECK(st.arena_stats().cap_refusals == 1);
        CHECK(st.arena_stats().conversation_count == 1);

        // Without reopening, Turn 1 (2200 tokens) MUST still be indexed and loadable via best()/load()!
        std::vector<int32_t> prompt_t3 = ids_t2;
        for (int i = 0; i < 300; ++i) prompt_t3.push_back(82000 + i);
        const auto m_after_refusal = st.best(prompt_t3.data(), prompt_t3.size(), {}, true);
        CHECK(m_after_refusal.tokens == 2200);
        SavedConversation got_t1;
        CHECK(st.load(m_after_refusal, got_t1, err));
        CHECK(got_t1.live.ids == c1.live.ids && got_t1.kv[0].k == c1.kv[0].k);

        // Advance clock by +25h so rolling 24h budget resets, then park Turn 3: must skip Turn 1's 2 extents (0 rewrites)
        // AND drop Turn 1's old conversation record cleanly (conversation_count == 1, no orphaned predecessor).
        fake_now.fetch_add(25 * 3600);
        SavedConversation c_t3 = image(prompt_t3, {512, 2200, prompt_t3.size()});
        c_t3.checkpoints[0].source = ConversationCheckpoint::kRoot;
        const uint64_t clean_before = st.arena_stats().clean_skips;
        CHECK(st.put(std::move(c_t3), 1ull << 30));
        st.flush();
        const KvSsdArenaStats ast3 = st.arena_stats();
        CHECK(ast3.conversation_count == 1);
        CHECK(ast3.clean_skips - clean_before == 2);
        CHECK(ast3.written_extent - ext_after_t1 == ext_after_t1 / 2);
        std::vector<int32_t> query_t4 = prompt_t3;
        query_t4.push_back(-1);
        const auto m_t3 = st.best(query_t4.data(), query_t4.size(), {}, true);
        CHECK(m_t3.tokens == (int64_t) prompt_t3.size());

        remove_dir(dbud);
    }

    remove_dir(dir);
}

// Direct Zero-Copy Tier-2 <-> Tier-3 (put_arena_direct / load_arena_direct) + clean_on_nvme bitmap test (strict=true):
// 1) Direct-Park 3200 tokens (3 sealed 1024-cell extents + 128-cell tail) from 4096 B-aligned host buffers.
// 2) Reopen arena -> Direct-Zero-Copy-Resume via PREADV (zero_copy_extents == 3) -> bit-exact K/V + pooled + state.
// 3) Re-Park at 3400 tokens (0 new sealed extents, CLEAN [0..2]) under strict=true -> 0 extent bytes, +3 clean_skips,
//    read_pooled never called for CLEAN extents!
// 4) Append to 4400 tokens (1 new sealed extent [3], CLEAN [0..2]) -> exact 1 extent written, +3 clean_skips.
// 5) Rewind to 2500 tokens (inside extent 2 -> CLEAN truncated to [0..1]) + diverge -> 2 extents written, +2 clean_skips.
// 6) Mid-extent cut resume (P=1500) -> zero_copy_extents == 1 + partial fallback for extent 1 -> bit-exact.
// 7) Local prepare refusal preserves healthy NVMe record; corrupt extent byte drops record fail-closed.
void test_arena_direct_zerocopy(const std::string& base_dir) {
    const std::string dir = base_dir + "-direct-zc";
    remove_dir(dir);
    constexpr uint64_t kId = 424242;
    constexpr uint64_t kArenaBytes = 128ull << 20;
    constexpr uint64_t kUnitBytes = 2ull << 20;
    constexpr uint32_t kE = 1024;
    constexpr int64_t kIb = 16;
    constexpr int64_t kPg = 4;
    constexpr size_t kLayers = 2;
    constexpr int64_t kMaxCells = 6144;
    constexpr int64_t kH = 2, kD = 128, kIdDim = 128;
    constexpr uint64_t kRateKV = (uint64_t) kH * (uint64_t) kD;          // 256 B/cell (1024*256 = 256 KiB, 4K-aligned)
    constexpr uint64_t kRateSc = (uint64_t) kH * (uint64_t) (kD / 64) * 2; // 8 B/cell (1024*8 = 8 KiB, 4K-aligned)
    constexpr uint64_t kRateRow = (uint64_t) kIdDim * 4;                 // 512 B/row (64*512 = 32 KiB, 4K-aligned)

    struct AlignedHost {
        void* p = nullptr;
        size_t bytes = 0;
        explicit AlignedHost(size_t n) : p(basalt::platform::DirectFile::alloc_aligned(n)), bytes(n) {
            if (p) std::memset(p, 0, n);
        }
        ~AlignedHost() { basalt::platform::DirectFile::free_aligned(p); }
        AlignedHost(const AlignedHost&) = delete;
        AlignedHost& operator=(const AlignedHost&) = delete;
        uint8_t* data() const { return static_cast<uint8_t*>(p); }
    };
    struct LayerBufs {
        AlignedHost k{(size_t) kMaxCells * kRateKV};
        AlignedHost v{(size_t) kMaxCells * kRateKV};
        AlignedHost ks{(size_t) kMaxCells * kRateSc};
        AlignedHost vs{(size_t) kMaxCells * kRateSc};
        std::vector<uint8_t> pooled;
        LayerBufs() : pooled((size_t) (kMaxCells / kIb + 1) * kRateRow, 0) {}
        uint8_t* ptr(int kind) const {
            if (kind == 0) return k.data();
            if (kind == 1) return v.data();
            if (kind == 2) return ks.data();
            return vs.data();
        }
    };

    std::vector<std::unique_ptr<LayerBufs>> src_layers;
    for (size_t i = 0; i < kLayers; ++i) {
        auto lb = std::make_unique<LayerBufs>();
        for (int k = 0; k < 4; ++k) {
            const size_t n = (k < 2 ? kRateKV : kRateSc) * (size_t) kMaxCells;
            uint8_t* p = lb->ptr(k);
            for (size_t j = 0; j < n; ++j) p[j] = (uint8_t) ((j * 131 + i * 37 + (size_t) k * 19 + 7) & 0xFFu);
        }
        for (size_t j = 0; j < lb->pooled.size(); ++j)
            lb->pooled[j] = (uint8_t) ((j * 73 + i * 41 + 11) & 0xFFu);
        src_layers.push_back(std::move(lb));
    }

    std::vector<int32_t> master_ids((size_t) kMaxCells);
    for (size_t i = 0; i < master_ids.size(); ++i) master_ids[i] = (int32_t) (2000 + i * 29);

    auto make_ck = [&](const std::vector<int32_t>& ids, size_t len, Src src_kind, uint8_t tag) {
        ConversationCheckpoint c;
        c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
        c.source = src_kind;
        c.state_a.assign(65536, tag);
        for (size_t j = 0; j < 256; ++j) c.state_a[j] = (uint8_t) ((len + j * 13 + tag) & 0xFFu);
        return c;
    };
    auto build_direct_layers = [&](const std::vector<std::unique_ptr<LayerBufs>>& bufs, int64_t tokens) {
        std::vector<ConversationStore::DirectKvLayer> out(kLayers);
        const int64_t cells = ((tokens + kPg - 1) / kPg) * kPg;
        const int64_t rows = tokens / kIb + 1;
        for (size_t i = 0; i < kLayers; ++i) {
            auto& dl = out[i];
            dl.format = 1;
            dl.cells = cells;
            dl.heads = kH;
            dl.head_dim = kD;
            dl.page_size = kPg;
            dl.pooled_rows = rows;
            dl.idx_dim = kIdDim;
            dl.rate_cell[0] = kRateKV;
            dl.rate_cell[1] = kRateKV;
            dl.rate_cell[2] = kRateSc;
            dl.rate_cell[3] = kRateSc;
            dl.rate_row = kRateRow;
            dl.host_ptr[0] = bufs[i]->k.data();
            dl.host_ptr[1] = bufs[i]->v.data();
            dl.host_ptr[2] = bufs[i]->ks.data();
            dl.host_ptr[3] = bufs[i]->vs.data();
        }
        return out;
    };

    std::string bka_path;
    std::string err;
    std::vector<uint64_t> clean_ekeys;
    uint64_t one_extent_bytes = 0;
    const ConversationCheckpoint ck_root = make_ck(master_ids, 1500, Src::kRoot, 0x11);
    const ConversationCheckpoint ck_t1 = make_ck(master_ids, 3200, Src::kTurnEnd, 0x22);

    // Step 1: Direct-Park Turn 1 (3200 tokens -> 3 sealed extents + 128-cell tail) with strict=true.
    {
        ConversationStore st;
        st.set_row_cells(kIb);
        CHECK(open_store(st, true, dir, kId, 0, kArenaBytes, kUnitBytes, err, kE, /*strict=*/true));
        bka_path = st.arena_path();

        ConversationStore::DirectArenaPark req;
        req.cvec = true;
        req.live = ck_t1;
        req.checkpoints = {ck_root, ck_t1};
        req.layers = build_direct_layers(src_layers, 3200);
        req.read_pooled = [&](size_t li, int64_t r0, int64_t rc, uint8_t* dst, std::string&) {
            std::memcpy(dst, src_layers[li]->pooled.data() + (size_t) r0 * kRateRow, (size_t) rc * kRateRow);
            return true;
        };
        CHECK(st.put_arena_direct(std::move(req), &clean_ekeys, err));
        CHECK(clean_ekeys.size() == 3);
        const KvSsdArenaStats ast = st.arena_stats();
        CHECK(ast.extent_count == 3 && ast.written_extent > 0 && ast.clean_skips == 0);
        one_extent_bytes = ast.written_extent / 3;
        CHECK(one_extent_bytes * 3 == ast.written_extent);
    }

    // Step 2: Reopen arena -> Direct-Zero-Copy-Resume (PREADV) -> bit-exact verification.
    std::vector<std::unique_ptr<LayerBufs>> dst_layers;
    for (size_t i = 0; i < kLayers; ++i) dst_layers.push_back(std::make_unique<LayerBufs>());
    {
        ConversationStore st;
        st.set_row_cells(kIb);
        CHECK(open_store(st, true, bka_path, kId, 0, 0, kUnitBytes, err, kE, /*strict=*/true));
        CHECK(st.stats().files == 1);

        std::vector<int32_t> prompt(master_ids.begin(), master_ids.begin() + 3300);
        prompt.push_back(-7);
        const auto m = st.best(prompt.data(), prompt.size(), {}, true);
        CHECK(m.tokens == 3200);

        // Step 7a: Local prepare refusal must NOT drop the healthy NVMe record.
        {
            ConversationStore::DirectArenaResume fail_req;
            fail_req.prepare = [](int64_t, const ConversationCheckpoint&, const ConversationCheckpoint*,
                                  const std::vector<ConversationStore::DirectKvLayer>&,
                                  std::vector<ConversationStore::DirectKvLayer>&, std::string& pe) {
                pe = "simulated local KV refusal";
                return false;
            };
            fail_req.write_pooled = [](size_t, int64_t, int64_t, const uint8_t*, std::string&) { return true; };
            CHECK(!st.load_arena_direct(m, fail_req, err));
            CHECK(st.stats().files == 1 && st.stats().dropped == 0);
        }

        ConversationStore::DirectArenaResume res;
        res.prepare = [&](int64_t positions, const ConversationCheckpoint& live_ck, const ConversationCheckpoint* root_ck,
                          const std::vector<ConversationStore::DirectKvLayer>& meta,
                          std::vector<ConversationStore::DirectKvLayer>& targets, std::string&) {
            CHECK(positions == 3200);
            CHECK(same_state(live_ck, ck_t1));
            CHECK(root_ck != nullptr && root_ck->ids.size() == 1500 && same_state(*root_ck, ck_root));
            CHECK(meta.size() == kLayers);
            targets = build_direct_layers(dst_layers, positions);
            return true;
        };
        res.write_pooled = [&](size_t li, int64_t r0, int64_t rc, const uint8_t* src, std::string&) {
            std::memcpy(dst_layers[li]->pooled.data() + (size_t) r0 * kRateRow, src, (size_t) rc * kRateRow);
            return true;
        };
        CHECK(st.load_arena_direct(m, res, err));
        CHECK(res.zero_copy_extents == 3);
        CHECK(res.loaded_ekeys == clean_ekeys);
        CHECK(res.live.ids.size() == 3200 && same_state(res.live, ck_t1));
        for (size_t i = 0; i < kLayers; ++i) {
            for (int k = 0; k < 4; ++k) {
                const size_t n = (k < 2 ? kRateKV : kRateSc) * 3200u;
                CHECK(std::memcmp(dst_layers[i]->ptr(k), src_layers[i]->ptr(k), n) == 0);
            }
            const size_t pn = (3200u / (size_t) kIb + 1u) * (size_t) kRateRow;
            CHECK(std::memcmp(dst_layers[i]->pooled.data(), src_layers[i]->pooled.data(), pn) == 0);
        }

        // Copy tail cells [3200..4400) into dst_layers to simulate Turn 2 (+200) and Turn 3 (+1000) continuation.
        for (size_t i = 0; i < kLayers; ++i) {
            for (int k = 0; k < 4; ++k) {
                const uint64_t rate = k < 2 ? kRateKV : kRateSc;
                std::memcpy(dst_layers[i]->ptr(k) + 3200u * rate, src_layers[i]->ptr(k) + 3200u * rate,
                            (size_t) (kMaxCells - 3200) * (size_t) rate);
            }
            std::memcpy(dst_layers[i]->pooled.data() + (3200u / (size_t) kIb) * (size_t) kRateRow,
                        src_layers[i]->pooled.data() + (3200u / (size_t) kIb) * (size_t) kRateRow,
                        dst_layers[i]->pooled.size() - (3200u / (size_t) kIb) * (size_t) kRateRow);
        }

        // Step 3: Re-Park at 3400 tokens (still 3 sealed extents) with clean_ekeys under strict=true -> 0 extent writes!
        const uint64_t ext_before_t2 = st.arena_stats().written_extent;
        const uint64_t skips_before_t2 = st.arena_stats().clean_skips;
        int64_t min_pooled_row_read = std::numeric_limits<int64_t>::max();
        const ConversationCheckpoint ck_t2 = make_ck(master_ids, 3400, Src::kTurnEnd, 0x33);
        {
            ConversationStore::DirectArenaPark req2;
            req2.cvec = true;
            req2.live = ck_t2;
            req2.checkpoints = {ck_root, ck_t1, ck_t2};
            req2.layers = build_direct_layers(dst_layers, 3400);
            req2.clean_ekeys = &res.loaded_ekeys;
            req2.read_pooled = [&](size_t li, int64_t r0, int64_t rc, uint8_t* dst, std::string&) {
                min_pooled_row_read = std::min(min_pooled_row_read, r0);
                std::memcpy(dst, dst_layers[li]->pooled.data() + (size_t) r0 * kRateRow, (size_t) rc * kRateRow);
                return true;
            };
            std::vector<uint64_t> ek2;
            CHECK(st.put_arena_direct(std::move(req2), &ek2, err));
            CHECK(ek2 == clean_ekeys);
            const KvSsdArenaStats ast2 = st.arena_stats();
            CHECK(ast2.written_extent == ext_before_t2);
            CHECK(ast2.clean_skips - skips_before_t2 == 3);
            CHECK(min_pooled_row_read >= 3072 / kIb);   // CLEAN extents [0..2] had 0 pooled D2H reads!
        }

        // Step 4: Append to 4400 tokens (extent 3 newly sealed, [0..2] CLEAN) -> exactly 1 extent written!
        const uint64_t ext_before_t3 = st.arena_stats().written_extent;
        const uint64_t skips_before_t3 = st.arena_stats().clean_skips;
        int64_t min_pooled_row_t3 = std::numeric_limits<int64_t>::max();
        const ConversationCheckpoint ck_t3 = make_ck(master_ids, 4400, Src::kTurnEnd, 0x44);
        std::vector<uint64_t> ek3;
        {
            ConversationStore::DirectArenaPark req3;
            req3.cvec = true;
            req3.live = ck_t3;
            req3.checkpoints = {ck_root, ck_t1, ck_t2, ck_t3};
            req3.layers = build_direct_layers(dst_layers, 4400);
            req3.clean_ekeys = &clean_ekeys;
            req3.read_pooled = [&](size_t li, int64_t r0, int64_t rc, uint8_t* dst, std::string&) {
                min_pooled_row_t3 = std::min(min_pooled_row_t3, r0);
                std::memcpy(dst, dst_layers[li]->pooled.data() + (size_t) r0 * kRateRow, (size_t) rc * kRateRow);
                return true;
            };
            CHECK(st.put_arena_direct(std::move(req3), &ek3, err));
            CHECK(ek3.size() == 4);
            const KvSsdArenaStats ast3 = st.arena_stats();
            CHECK(ast3.written_extent - ext_before_t3 == one_extent_bytes);
            CHECK(ast3.clean_skips - skips_before_t3 == 3);
            CHECK(min_pooled_row_t3 >= 3072 / kIb);
        }

        // Step 5: Mid-extent cut resume at root checkpoint P=1500 (extent 0 zero-copy, extent 1 partial fallback).
        {
            std::vector<std::unique_ptr<LayerBufs>> cut_layers;
            for (size_t i = 0; i < kLayers; ++i) cut_layers.push_back(std::make_unique<LayerBufs>());
            std::vector<int32_t> pcut(master_ids.begin(), master_ids.begin() + 1800);
            pcut.push_back(-99);
            const auto mcut = st.best(pcut.data(), pcut.size(), {}, true);
            CHECK(mcut.tokens == 1500);
            ConversationStore::DirectArenaResume rcut;
            rcut.prepare = [&](int64_t positions, const ConversationCheckpoint&, const ConversationCheckpoint*,
                               const std::vector<ConversationStore::DirectKvLayer>&,
                               std::vector<ConversationStore::DirectKvLayer>& targets, std::string&) {
                CHECK(positions == 1500);
                targets = build_direct_layers(cut_layers, positions);
                return true;
            };
            rcut.write_pooled = [&](size_t li, int64_t r0, int64_t rc, const uint8_t* src, std::string&) {
                std::memcpy(cut_layers[li]->pooled.data() + (size_t) r0 * kRateRow, src, (size_t) rc * kRateRow);
                return true;
            };
            CHECK(st.load_arena_direct(mcut, rcut, err));
            CHECK(rcut.zero_copy_extents == 1);
            CHECK(rcut.loaded_ekeys.size() == 1 && rcut.loaded_ekeys[0] == clean_ekeys[0]);
            for (size_t i = 0; i < kLayers; ++i) {
                for (int k = 0; k < 4; ++k) {
                    const size_t n = (k < 2 ? kRateKV : kRateSc) * 1500u;
                    CHECK(std::memcmp(cut_layers[i]->ptr(k), src_layers[i]->ptr(k), n) == 0);
                }
                const size_t pn = (1500u / (size_t) kIb + 1u) * (size_t) kRateRow;
                CHECK(std::memcmp(cut_layers[i]->pooled.data(), src_layers[i]->pooled.data(), pn) == 0);
            }
        }

        // Step 6: Rewind to 2500 (invalidates extents >= 2) and diverge -> extents [0..1] CLEAN, [2..3] written!
        {
            std::vector<int32_t> div_ids(master_ids.begin(), master_ids.begin() + 4400);
            for (size_t i = 2500; i < div_ids.size(); ++i) div_ids[i] = 700000 + (int32_t) i;
            std::vector<uint64_t> clean_after_rewind(ek3.begin(), ek3.begin() + 2);
            const ConversationCheckpoint ck_div = make_ck(div_ids, 4400, Src::kTurnEnd, 0x55);
            const uint64_t ext_before_div = st.arena_stats().written_extent;
            const uint64_t skips_before_div = st.arena_stats().clean_skips;
            ConversationStore::DirectArenaPark req_div;
            req_div.cvec = true;
            req_div.live = ck_div;
            req_div.checkpoints = {ck_root, ck_div};
            req_div.layers = build_direct_layers(dst_layers, 4400);
            req_div.clean_ekeys = &clean_after_rewind;
            req_div.read_pooled = [&](size_t li, int64_t r0, int64_t rc, uint8_t* dst, std::string&) {
                std::memcpy(dst, dst_layers[li]->pooled.data() + (size_t) r0 * kRateRow, (size_t) rc * kRateRow);
                return true;
            };
            std::vector<uint64_t> ek_div;
            CHECK(st.put_arena_direct(std::move(req_div), &ek_div, err));
            CHECK(ek_div.size() == 4 && ek_div[0] == ek3[0] && ek_div[1] == ek3[1] && ek_div[2] != ek3[2]);
            const KvSsdArenaStats ast_div = st.arena_stats();
            CHECK(ast_div.written_extent - ext_before_div == 2 * one_extent_bytes);
            CHECK(ast_div.clean_skips - skips_before_div == 2);
        }

        // Step 6b: Async RAM-cache spill (`put(SavedConversation)`) followed IMMEDIATELY (no caller flush!) by
        // `load_arena_direct` must drain the in-flight writer job instead of falsely failing/dropping the entry.
        {
            std::vector<int32_t> spill_ids(2200);
            for (size_t i = 0; i < spill_ids.size(); ++i) spill_ids[i] = (int32_t) (880000 + i * 7);
            SavedConversation spilled;
            spilled.cvec = true;
            spilled.live = make_ck(spill_ids, 2200, Src::kTurnEnd, 0x66);
            spilled.checkpoints = {make_ck(spill_ids, 1024, Src::kRoot, 0x61), spilled.live};
            spilled.kv.resize(kLayers);
            for (size_t i = 0; i < kLayers; ++i) {
                ConversationKv& kv = spilled.kv[i];
                kv.format = 1;
                kv.cells = 2200;
                kv.heads = kH;
                kv.head_dim = kD;
                kv.page_size = kPg;
                kv.pooled_rows = 2200 / kIb + 1;
                kv.idx_dim = kIdDim;
                kv.k.resize_for_overwrite(2200u * kRateKV);
                kv.v.resize_for_overwrite(2200u * kRateKV);
                kv.k_scale.resize_for_overwrite(2200u * kRateSc);
                kv.v_scale.resize_for_overwrite(2200u * kRateSc);
                kv.pooled.resize_for_overwrite((size_t) kv.pooled_rows * kRateRow);
                kv.k.visit(0, kv.k.size(), [&](uint8_t* p, size_t n, size_t at) {
                    std::memcpy(p, src_layers[i]->k.data() + at, n);
                    return true;
                });
                kv.v.visit(0, kv.v.size(), [&](uint8_t* p, size_t n, size_t at) {
                    std::memcpy(p, src_layers[i]->v.data() + at, n);
                    return true;
                });
                kv.k_scale.visit(0, kv.k_scale.size(), [&](uint8_t* p, size_t n, size_t at) {
                    std::memcpy(p, src_layers[i]->ks.data() + at, n);
                    return true;
                });
                kv.v_scale.visit(0, kv.v_scale.size(), [&](uint8_t* p, size_t n, size_t at) {
                    std::memcpy(p, src_layers[i]->vs.data() + at, n);
                    return true;
                });
                kv.pooled.visit(0, kv.pooled.size(), [&](uint8_t* p, size_t n, size_t at) {
                    std::memcpy(p, src_layers[i]->pooled.data() + at, n);
                    return true;
                });
            }
            const size_t dropped_before = st.stats().dropped;
            CHECK(st.put(std::move(spilled), 1ull << 30));
            // Deliberately NO st.flush() here: query best() and load_arena_direct() immediately while queued/writing!
            std::vector<int32_t> qspill = spill_ids;
            qspill.push_back(-55);
            const auto mspill = st.best(qspill.data(), qspill.size(), {}, true);
            CHECK(mspill.tokens == 2200);
            std::vector<std::unique_ptr<LayerBufs>> spill_dst;
            for (size_t i = 0; i < kLayers; ++i) spill_dst.push_back(std::make_unique<LayerBufs>());
            ConversationStore::DirectArenaResume rspill;
            rspill.prepare = [&](int64_t positions, const ConversationCheckpoint&, const ConversationCheckpoint*,
                                 const std::vector<ConversationStore::DirectKvLayer>&,
                                 std::vector<ConversationStore::DirectKvLayer>& targets, std::string&) {
                CHECK(positions == 2200);
                targets = build_direct_layers(spill_dst, positions);
                return true;
            };
            rspill.write_pooled = [&](size_t li, int64_t r0, int64_t rc, const uint8_t* src, std::string&) {
                std::memcpy(spill_dst[li]->pooled.data() + (size_t) r0 * kRateRow, src, (size_t) rc * kRateRow);
                return true;
            };
            CHECK(st.load_arena_direct(mspill, rspill, err));
            CHECK(st.stats().dropped == dropped_before);
            CHECK(rspill.zero_copy_extents == 2 && rspill.loaded_ekeys.size() == 2);
            for (size_t i = 0; i < kLayers; ++i) {
                for (int k = 0; k < 4; ++k) {
                    const size_t n = (k < 2 ? kRateKV : kRateSc) * 2200u;
                    CHECK(std::memcmp(spill_dst[i]->ptr(k), src_layers[i]->ptr(k), n) == 0);
                }
                const size_t pn = (2200u / (size_t) kIb + 1u) * (size_t) kRateRow;
                CHECK(std::memcmp(spill_dst[i]->pooled.data(), src_layers[i]->pooled.data(), pn) == 0);
            }
        }
    }

    // Step 7b: Corrupt an extent byte on disk -> load_arena_direct fails closed and drops corrupt records.
    CHECK(corrupt_arena_unit(bka_path, 0));
    {
        ConversationStore st;
        st.set_row_cells(kIb);
        CHECK(open_store(st, true, bka_path, kId, 0, 0, kUnitBytes, err, kE, /*strict=*/true));
        std::vector<int32_t> prompt(master_ids.begin(), master_ids.begin() + 4400);
        prompt.push_back(-7);
        const auto m = st.best(prompt.data(), prompt.size(), {}, true);
        CHECK(m.tokens == 4400);
        ConversationStore::DirectArenaResume res;
        res.prepare = [&](int64_t positions, const ConversationCheckpoint&, const ConversationCheckpoint*,
                          const std::vector<ConversationStore::DirectKvLayer>&,
                          std::vector<ConversationStore::DirectKvLayer>& targets, std::string&) {
            targets = build_direct_layers(dst_layers, positions);
            return true;
        };
        res.write_pooled = [&](size_t li, int64_t r0, int64_t rc, const uint8_t* src, std::string&) {
            std::memcpy(dst_layers[li]->pooled.data() + (size_t) r0 * kRateRow, src, (size_t) rc * kRateRow);
            return true;
        };
        CHECK(!st.load_arena_direct(m, res, err));
        CHECK(st.arena_stats().corrupt_drops >= 1);
    }

    remove_dir(dir);
}

// Compressed layers and a pooled index through the slice callbacks, including a cut and a dirty tail.
void test_mapped_cells(const std::string& base) {
    constexpr int E = 256, group = 16, sessions = 24;
    const auto dir = base + "-mapped";
    remove_dir(dir);
    {
        ConversationStore store;
        store.set_row_cells(group);
        std::string err;
        CHECK(open_store(store, true, dir, 616, 0, 512ull << 20, 1ull << 20, err, E, true));
        for (int turn = 0; turn < 2; ++turn) {
            for (int i = 0; i < sessions; ++i) {
                const int n = 9 * E + i;
                ConversationCheckpoint src;
                src.ids.assign(n, i + 1);
                src.imgs = {{1, (uint64_t) (i + 1)}};
                src.state_a = {(uint8_t) i, 17};
                std::vector<uint8_t> k((n + E + 4) * 3), v((n + E + 4) * 2), sparse(n + E), pooled((n + E) * 2);
                for (auto* a : {&k, &v, &sparse, &pooled})
                    for (size_t j = 0; j < a->size(); ++j) (*a)[j] = (uint8_t) (j * 73 + i);
                KvTierView view;
                view.layers.resize(3);
                auto describe = [&](int pos) {
                    for (int j = 0; j < 2; ++j) {
                        auto& l = view.layers[j];
                        l.page_size = j ? 4 : 2;
                        l.cells = (pos + l.page_size - 1) / l.page_size * l.page_size;
                        l.rate_cell[j] = j ? 2 : 3;
                        l.plane[j] = j ? v.data() : k.data();
                    }
                    auto& l = view.layers.back();
                    l.cells = pos;
                    l.rate_cell[0] = 1;
                    l.plane[0] = sparse.data();
                    l.pooled_rows = pos / group + 1;
                    l.rate_row = 2 * group;
                    l.pooled_bytes = 2 * pos;
                    l.plane[4] = pooled.data();
                };
                describe(n);
                NvmeCleanTracker clean;
                if (!turn) {
                    CHECK(view.park(store, clean, src, {}, true, err));
                    CHECK(clean.keys(E) && clean.keys(E)->size() == 9);
                    continue;
                }
                std::vector<ConversationCheckpoint> checkpoints;
                ConversationCheckpoint dst;
                bool cvec = false;
                const auto load = [&](int pos) {
                    auto ids = src.ids;
                    ids.push_back(1);
                    const auto m = store.best(ids.data(), ids.size(), src.imgs, true);
                    CHECK(m.tokens == pos);
                    const auto ek = k, ev = v, es = sparse, ep = pooled;
                    for (auto* a : {&k, &v, &sparse, &pooled}) std::fill(a->begin(), a->end(), 0);
                    CHECK(!view.resume(store, clean, m, 1, dst, checkpoints, cvec, err));
                    CHECK(view.resume(store, clean, m, 2, dst, checkpoints, cvec, err));
                    CHECK(dst.state_a == src.state_a && dst.ids == src.ids && dst.imgs == src.imgs && cvec);
                    CHECK(std::equal(k.begin(), k.begin() + view.layers[0].cells * 3, ek.begin()));
                    CHECK(std::equal(v.begin(), v.begin() + view.layers[1].cells * 2, ev.begin()));
                    CHECK(std::equal(sparse.begin(), sparse.begin() + pos, es.begin()));
                    CHECK(std::equal(pooled.begin(), pooled.begin() + 2 * pos, ep.begin()));
                };
                load(n);
                const auto before = store.arena_stats();
                clean.invalidate_from(8 * E + 13);
                CHECK(clean.keys(E) && clean.keys(E)->size() == 8 && !clean.keys(E * 2));
                src.ids.resize(n + E, 81);
                src.ids[8 * E + 13] = 82;
                k[(8 * E + 14) * 3] ^= 57;
                src.state_a[1]++;
                describe(n + E);
                CHECK(view.park(store, clean, src, {}, true, err));
                CHECK(store.arena_stats().clean_skips == before.clean_skips + 8);
                load(n + E);
            }
        }
        CHECK(store.arena_stats().clean_skips == sessions * 8);
        std::printf("mapped cells: %d sessions, %llu clean skips\n", sessions,
                    (unsigned long long) store.arena_stats().clean_skips);
    }
    remove_dir(dir);
}

// Thirty-two sessions through one to three tiers that together hold fewer.
//   Tier 1, the card: four slots whose K/V extents take the expert cache's tail by the rule its segments are kept
//     and mapped by (core/expert_cache.hpp), through the head's fine segments, down to the cache's floor. At the
//     floor the slot idle longest leaves the card.
//   Tier 2, RAM: a ConversationCache of three conversations and a few MiB that evicts by value and spills.
//   Tier 3, SSD: a ConversationStore over a preallocated arena of a few conversations, write-once extents
//     (strict), which drops its least recently used records when it is full.
// Every session grows over four turns to the full context, an extent at a time, while the others rotate through the
// slots. The return groups exercise short, medium and long reuse distances.
// No growth step and no park is refused. A session comes back bit for bit from the RAM while that holds it and
// from the arena after the RAM gave it up; one the arena dropped is unknown to every tier, is read again from its
// first token and goes down through the tiers like any other.
void test_multisession_growth(const std::string& base_dir, int tiers) {
    const std::string dir = base_dir + "-3tier";
    remove_dir(dir);
    const auto started = std::chrono::steady_clock::now();
    constexpr int kSessions = 32, kVramSlots = 4, kTurns = 4;
    constexpr uint32_t kE = 256;                                       // cells of one K/V extent, on the card and the SSD
    constexpr size_t kLens[kTurns] = {320, 576, 832, 1024};            // each turn's end; the last is the context
    constexpr size_t kCtx = 1024, kRootLen = 64;
    constexpr uint64_t kId = 24680, kUnitBytes = 512ull << 10, kArenaBytes = 32ull << 20;

    // ---- the sessions: each one's K/V over the whole context and its running state at every turn's end, so a turn's
    // image is the same bytes however often it is built, and a prefix of the next turn's
    struct Session {
        std::vector<int32_t> ids;
        std::vector<ConversationKv> kv;
        ConversationCheckpoint root, turn[kTurns];
    };
    const auto running = [](const std::vector<int32_t>& ids, size_t len, Src source) {
        ConversationCheckpoint c;
        c.source = source;
        c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
        basalt::core::plan::SessionDemand demand;
        demand.reset(48, 512, 10);
        basalt::core::plan::SessionDemand::Profile profile;
        std::vector<uint32_t> row(demand.size());
        for (size_t i = 0; i < row.size(); i += 512)
            std::fill_n(row.begin() + i + (ids.front() + len) % (512 - 10), 10, 1);
        demand.observe(profile, row, 1, false);
        CHECK(demand.bytes() == 49168);
        c.state_a.resize(demand.bytes());
        demand.save(profile, c.state_a.data());
        fill(c.state_b, 1024);
        fill(c.state_c, 12 * 3 * 64);
        fill(c.state_d, 12 * 64);
        fill(c.state_e, 12 * 4);
        return c;
    };
    std::vector<Session> sess((size_t) kSessions);
    for (int s = 0; s < kSessions; ++s) {
        Session& x = sess[(size_t) s];
        x.ids.resize(kCtx);
        for (size_t i = 0; i < kCtx; ++i) x.ids[i] = (int32_t) (1000 + s * 100000 + (int) i * 7);
        x.kv.push_back(kv_layer((int64_t) kCtx, true));
        x.kv.push_back(kv_layer((int64_t) kCtx, true));
        x.kv.push_back(kv_layer((int64_t) kCtx, false));
        x.root = running(x.ids, kRootLen, ConversationCheckpoint::kRoot);
        for (int t = 0; t < kTurns; ++t) x.turn[t] = running(x.ids, kLens[t], ConversationCheckpoint::kTurnEnd);
    }
    const auto turn_of = [&](int64_t len) {
        for (int t = 0; t < kTurns; ++t)
            if ((int64_t) kLens[t] == len) return t;
        return -1;
    };
    // session `s` as it parks after turn `t`: the root, every turn's end so far, the K/V up to this one
    const auto image_of = [&](int s, int t) {
        const Session& x = sess[(size_t) s];
        const int64_t len = (int64_t) kLens[t];
        SavedConversation img;
        for (size_t i = 0; i < img.geometry.size(); ++i) img.geometry[i] = (int64_t) i + 1;
        img.layer_lo = 0;
        img.layer_hi = 48;
        img.cvec = true;
        img.live = x.turn[t];
        img.checkpoints.push_back(x.root);
        for (int u = 0; u <= t; ++u) img.checkpoints.push_back(x.turn[u]);
        for (const ConversationKv& mk : x.kv) {
            ConversationKv k;
            k.format = mk.format;
            k.heads = mk.heads;
            k.head_dim = mk.head_dim;
            k.page_size = mk.page_size;
            k.idx_dim = mk.idx_dim;
            k.cells = (len + kPage - 1) / kPage * kPage;
            k.pooled_rows = mk.pooled_rows > 0 ? len / 4 + 1 : 0;
            const ConversationBuffer* from[5] = {&mk.k, &mk.v, &mk.k_scale, &mk.v_scale, &mk.pooled};
            ConversationBuffer* to[5] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
            for (int b = 0; b < 5; ++b) {
                const uint64_t n = b < 4 ? (from[b]->size() / (uint64_t) mk.cells) * (uint64_t) k.cells
                                         : (mk.pooled_rows > 0 ? (from[b]->size() / (uint64_t) mk.pooled_rows) * (uint64_t) k.pooled_rows : 0);
                to[b]->resize_for_overwrite(n);
                to[b]->visit(0, n, [&](uint8_t* p, size_t c, size_t at) { return from[b]->read(p, at, c); });
            }
            img.kv.push_back(std::move(k));
        }
        return img;
    };
    // the prompt that continues session `s` past `len` tokens
    const auto prompt_of = [&](int s, size_t len) {
        std::vector<int32_t> p(sess[(size_t) s].ids.begin(), sess[(size_t) s].ids.begin() + (std::ptrdiff_t) len);
        p.push_back(-77);
        return p;
    };
    // what a tier gave back against the image that was parked: tokens, running state, every K/V byte
    const auto same_image = [&](const SavedConversation& got, const SavedConversation& ref) {
        if (got.live.ids != ref.live.ids || !same_state(got.live, ref.live) || got.geometry != ref.geometry ||
            got.layer_lo != ref.layer_lo || got.layer_hi != ref.layer_hi || got.cvec != ref.cvec ||
            got.kv.size() != ref.kv.size() || got.checkpoints.empty() ||
            got.checkpoints.front().ids != ref.checkpoints.front().ids ||
            !same_state(got.checkpoints.front(), ref.checkpoints.front()))
            return false;
        for (size_t i = 0; i < got.kv.size(); ++i) {
            const ConversationKv& a = got.kv[i];
            const ConversationKv& b = ref.kv[i];
            if (a.cells != b.cells || a.pooled_rows != b.pooled_rows || !(a.k == b.k) || !(a.v == b.v) ||
                !(a.k_scale == b.k_scale) || !(a.v_scale == b.v_scale) || !(a.pooled == b.pooled))
                return false;
        }
        return true;
    };

    // ---- tier 3 and tier 2
    ConversationStore st;
    st.set_row_cells(4);
    std::string err;
    if (tiers == 3) CHECK(open_store(st, true, dir, kId, 0, kArenaBytes, kUnitBytes, err, kE, /*strict=*/true));
    const size_t full_bytes = image_of(0, kTurns - 1).bytes();
    constexpr size_t kRamSlots = 3, kRamKeep = 1;
    const size_t budget = tiers > 1 ? full_bytes * 5 / 2 : 0;
    ConversationCache ram(budget, kRamSlots, /*value_eviction=*/true, /*shared_budget=*/true);
    ram.set_spill(tiers == 3);
    CHECK(ram.enabled() == (tiers > 1));
    int parks = 0, spills = 0, from_ram = 0, from_ssd = 0, restarts = 0, growth_steps = 0, refused = 0;
    uint64_t peak_ssd = 0;
    size_t peak_ram = 0;
    // what the RAM gave up goes to the SSD, and is there once written, whatever the arena had to drop for it
    const auto drain = [&] {
        for (SavedConversation& out : ram.take_spilled()) {
            std::vector<int32_t> p = out.live.ids;
            const int64_t len = (int64_t) p.size();
            p.push_back(-77);
            ++spills;
            if (!st.put(std::move(out), 1ull << 30)) ++refused;
            st.flush();
            if (st.best(p.data(), p.size(), {}, true).tokens != len) ++refused;
            peak_ssd = std::max<uint64_t>(peak_ssd, st.arena_stats().conversation_count);
        }
    };

    // ---- tier 1: the expert cache's segments (a head that ends in fine segments, a tail of one granule each) and
    // the bytes the slots' extents hold. An extent takes free room, else the cache's last segments by the shrink
    // rule; the cache keeps kFloorSlots slots.
    constexpr int64_t kGran = 64 << 10, kBlob = 96 << 10, kFloorSlots = 8;
    constexpr int64_t kCacheBytes = 80 * kGran, kTailBytes = 24 * kGran, kHeadCap = 16 * kGran;
    const std::vector<int64_t> seg_size = cache_segment_sizes((uint64_t) kCacheBytes, (uint64_t) (kCacheBytes - kTailBytes),
                                                              (uint64_t) kGran, (uint64_t) kGran, (uint64_t) kHeadCap);
    std::vector<int64_t> seg_off;
    for (int64_t at = 0; const int64_t n : seg_size) {
        seg_off.push_back(at);
        at += n;
    }
    const auto seg_end = [&](int64_t n) { return n > 0 ? seg_off[(size_t) n - 1] + seg_size[(size_t) n - 1] : int64_t{0}; };
    int64_t mapped = (int64_t) seg_size.size(), room = 0;
    CHECK(seg_end(mapped) == kCacheBytes && seg_size.back() == kGran);
    int64_t ext_bytes = 0;   // one extent of every layer's K/V
    for (const ConversationKv& k : sess[0].kv)
        ext_bytes += (int64_t) ((k.k.size() + k.v.size() + k.k_scale.size() + k.v_scale.size()) / (uint64_t) k.cells) * kE;
    CHECK(ext_bytes % kGran != 0 && 4 * ext_bytes * kVramSlots > kCacheBytes - kFloorSlots * kBlob);   // four full slots do not fit
    struct Slot {
        int session = -1;
        int64_t extents = 0;
        uint64_t used = 0;
    };
    Slot slots[kVramSlots];
    uint64_t clock = 0;
    std::vector<int> done((size_t) kSessions, -1);          // the last turn each session finished
    std::vector<int64_t> parked((size_t) kSessions, 0);     // the tokens it last parked with; 0 while on the card
    int cache_shrinks = 0, head_shrinks = 0, floor_parks = 0;
    const auto invariant = [&] {
        int64_t held = 0;
        for (const Slot& sl : slots) held += sl.extents * ext_bytes;
        CHECK(room >= 0 && seg_end(mapped) + held + room == kCacheBytes && seg_end(mapped) / kBlob >= kFloorSlots);
    };
    // the slot's session leaves the card: to RAM, and from there whatever the RAM gives up to the SSD
    const auto park = [&](int si) {
        const int s = slots[si].session;
        const size_t len = kLens[done[(size_t) s]];
        ++parks;
        ram.put_slot(image_of(s, done[(size_t) s]), kRamKeep);
        CHECK(ram.best(prompt_of(s, len), {}, true).tokens == (tiers > 1 ? (int64_t) len : 0));
        CHECK(ram.bytes() <= budget);
        peak_ram = std::max(peak_ram, ram.size());
        drain();
        CHECK(ram.size() <= kRamSlots);
        parked[(size_t) s] = (int64_t) len;
        room += slots[si].extents * ext_bytes;
        slots[si] = Slot{};
    };
    const auto idle_longest = [&](int but) {
        int pick = -1;
        for (int i = 0; i < kVramSlots; ++i)
            if (i != but && slots[i].session >= 0 && (pick < 0 || slots[i].used < slots[pick].used)) pick = i;
        return pick;
    };
    // one more extent for slot `si`; false only when the card cannot hold it with every other slot gone
    const auto take_extent = [&](int si) {
        for (;;) {
            if (ext_bytes <= room) {
                room -= ext_bytes;
                ++slots[si].extents;
                return true;
            }
            const int64_t keep = (seg_end(mapped) - (ext_bytes - room)) / kGran * kGran;
            const int64_t n = cache_segments_within(seg_off, seg_size, keep);
            if (seg_end(n) / kBlob >= kFloorSlots) {
                CHECK(n < mapped && seg_end(n) <= keep);   // the shrink frees at least what the extent is short of
                if (seg_end(n) < kCacheBytes - kTailBytes) ++head_shrinks;
                room += seg_end(mapped) - seg_end(n);
                mapped = n;
                ++cache_shrinks;
                continue;
            }
            const int victim = idle_longest(si);
            if (victim < 0) return false;
            ++floor_parks;
            park(victim);
        }
    };
    // session `s` runs turn `t`: back on the card from wherever it is, then extent by extent to the turn's end
    const auto activate = [&](int s, int t) {
        int si = -1;
        for (int i = 0; i < kVramSlots; ++i)
            if (slots[i].session == s) si = i;
        if (si < 0) {
            for (int i = 0; i < kVramSlots && si < 0; ++i)
                if (slots[i].session < 0) si = i;
            if (si < 0) {
                si = idle_longest(-1);
                park(si);
            }
            slots[si].session = s;
            int64_t have = 0;
            if (parked[(size_t) s] > 0) {
                const std::vector<int32_t> p = prompt_of(s, kLens[t]);
                const ConversationCache::Match mr = ram.best(p, {}, true);
                const ConversationStore::Match ms = st.best(p.data(), p.size(), {}, true);
                if (mr.tokens > 0 && mr.tokens >= ms.tokens) {
                    ram.note_hit(mr.index);
                    const SavedConversation got = ram.take(mr.index);
                    have = mr.tokens;
                    CHECK(turn_of(have) >= 0 && same_image(got, image_of(s, turn_of(have))));
                    ++from_ram;
                } else if (ms.tokens > 0) {
                    SavedConversation got;
                    have = ms.tokens;
                    CHECK(st.load(ms, got, err));
                    CHECK(turn_of(have) >= 0 && same_image(got, image_of(s, turn_of(have))));
                    ++from_ssd;
                }
                // When the last enabled tier evicts it the whole prefix is read again.
                if (have != parked[(size_t) s]) {
                    CHECK(have == 0 && (tiers < 3 || st.arena_stats().evicted_records > 0));
                    ++restarts;
                }
            }
            for (int64_t e = 0; e < (have + kE - 1) / kE; ++e) {
                ++growth_steps;
                if (!take_extent(si)) ++refused;
            }
        }
        slots[si].used = ++clock;
        parked[(size_t) s] = 0;
        while (slots[si].extents < (int64_t) ((kLens[t] + kE - 1) / kE)) {
            ++growth_steps;
            if (!take_extent(si)) {
                ++refused;
                break;
            }
        }
        done[(size_t) s] = t;
        // the cache maps its segments again where the slots left room, by the rule the shrink kept them by
        const int64_t n = cache_segments_within(seg_off, seg_size, seg_end(mapped) + room);
        if (n > mapped) {
            room -= seg_end(n) - seg_end(mapped);
            mapped = n;
        }
        invariant();
    };

    for (int s = 0; s < kSessions; ++s) activate(s, 0);
    // the later turns, each group taking turns among its own sessions: [first, last]
    constexpr int kGroups[3][2] = {{27, 31}, {7, 26}, {0, 6}};
    for (const auto& grp : kGroups)
        for (int t = 1; t < kTurns; ++t)
            for (int s = grp[0]; s <= grp[1]; ++s) activate(s, t);
    for (int s = 0; s < kSessions; ++s) CHECK(done[(size_t) s] == kTurns - 1);   // every session reached the context
    for (int i = 0; i < kVramSlots; ++i)
        if (slots[i].session >= 0) park(i);
    invariant();

    // ---- nothing was refused, and every tier overflowed into the next
    CHECK(refused == 0);
    CHECK(growth_steps >= kSessions * (int) (kCtx / kE) && parks >= kSessions * kTurns);
    CHECK(cache_shrinks > 0 && head_shrinks > 0 && floor_parks > 0);         // tier 1 went through the head to its floor
    CHECK(tiers > 1 ? (ram.evictions() > 0 && peak_ram == kRamSlots) : peak_ram == 0);
    KvSsdArenaStats ast = st.arena_stats();
    CHECK((ast.evicted_records > 0) == (tiers == 3) && ast.corrupt_drops == 0 && ast.lineage_mismatch == 0);
    CHECK((peak_ssd > 0) == (tiers == 3) && (spills > 0) == (tiers == 3));
    CHECK((uint64_t) kSessions > kVramSlots + kRamSlots + peak_ssd);
    CHECK((from_ram > 0) == (tiers > 1) && (from_ssd > 0) == (tiers == 3) && restarts > 0);

    // ---- where each session is now, and the three ways back
    int in_ram = -1, on_ssd = -1, gone = -1;
    uint64_t full_on_ssd = 0;
    for (int s = 0; s < kSessions; ++s) {
        const std::vector<int32_t> p = prompt_of(s, kCtx);
        const int64_t r = ram.best(p, {}, true).tokens, d = st.best(p.data(), p.size(), {}, true).tokens;
        // the RAM holds a session whole or not at all; the arena holds what the RAM gave it, or (under a newer copy
        // in RAM) the turn it was last read from
        CHECK((r == 0 || r == (int64_t) kCtx) && (d == 0 || turn_of(d) >= 0) && (r > 0 || d == 0 || d == (int64_t) kCtx));
        if (r > 0 && in_ram < 0) in_ram = s;
        if (r == 0 && d > 0 && on_ssd < 0) on_ssd = s;
        if (r == 0 && d == 0 && gone < 0) gone = s;
    }
    CHECK((in_ram >= 0) == (tiers > 1) && (on_ssd >= 0) == (tiers == 3) && gone >= 0);
    if (in_ram >= 0) {   // still in RAM: taken from there
        const ConversationCache::Match m = ram.best(prompt_of(in_ram, kCtx), {}, true);
        CHECK(m.live && m.tokens == (int64_t) kCtx);
        CHECK(same_image(ram.take(m.index), image_of(in_ram, kTurns - 1)));
    }
    if (on_ssd >= 0) {   // out of RAM, in the arena: read from the SSD
        const std::vector<int32_t> p = prompt_of(on_ssd, kCtx);
        const ConversationStore::Match m = st.best(p.data(), p.size(), {}, true);
        SavedConversation got;
        CHECK(m.tokens == (int64_t) kCtx && st.load(m, got, err));
        CHECK(same_image(got, image_of(on_ssd, kTurns - 1)));
    }
    if (gone >= 0) {     // dropped by the arena: no tier holds a token of it, and nothing is left locked or broken
        const std::vector<int32_t> p = prompt_of(gone, kCtx);
        CHECK(st.best(p.data(), p.size(), {}, true).tokens == 0 && ram.best(p, {}, true).tokens == 0);
        // it is read again from its first token, grows to the context, and goes down through the tiers as before
        const int before = restarts;
        activate(gone, kTurns - 1);
        CHECK(restarts == before + 1 && refused == 0);
        for (int i = 0; i < kVramSlots; ++i)
            if (slots[i].session == gone) {
                CHECK(slots[i].extents == (int64_t) (kCtx / kE));
                park(i);
            }
        CHECK(ram.best(p, {}, true).tokens == (tiers > 1 ? (int64_t) kCtx : 0));
        ram.clear();   // the RAM gives everything up
        drain();
        CHECK(ram.size() == 0 && refused == 0);
        full_on_ssd = st.arena_stats().conversation_count;   // every conversation the arena holds is a whole context now
        if (tiers == 3) {
            CHECK(full_on_ssd > 0 && full_on_ssd <= peak_ssd);
            const ConversationStore::Match m = st.best(p.data(), p.size(), {}, true);
            SavedConversation got;
            CHECK(m.tokens == (int64_t) kCtx && st.load(m, got, err));
            CHECK(same_image(got, image_of(gone, kTurns - 1)));
        } else CHECK(full_on_ssd == 0);
    }
    ast = st.arena_stats();
    CHECK(ast.corrupt_drops == 0 && ast.lineage_mismatch == 0);
    invariant();
    std::printf("%d tiers: %d sessions, %d growth steps and %d parks, none refused; %d back from RAM, %d from the SSD, %d read "
                "again; the arena held at most %llu conversations (%llu of the full context) and dropped %llu records "
                "(%.0f ms)\n", tiers, kSessions, growth_steps, parks, from_ram, from_ssd, restarts, (unsigned long long) peak_ssd,
                (unsigned long long) full_on_ssd, (unsigned long long) ast.evicted_records,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
    remove_dir(dir);
}

int main(int argc, char** argv) {
    const std::string dir = basalt::platform::temp_dir() + "/basalt-store-test-" +
                            std::to_string((long long) basalt::platform::process_id());
    if (argc == 2) {
        const int tiers = std::atoi(argv[1]);
        if (tiers < 1 || tiers > 3) return 2;
        test_multisession_growth(dir, tiers);
        return failures ? 1 : 0;
    }
    run_backend_suite(false, dir + "-files");
    run_backend_suite(true, dir + "-arena");
    test_arena_ten_turn_append_tbw(dir);
    test_arena_edge_cases(dir);
    test_arena_direct_zerocopy(dir);
    test_mapped_cells(dir);
    test_multisession_growth(dir, 3);
    if (failures) {
        std::fprintf(stderr, "conversation_store_test: %d failures\n", failures);
        return 1;
    }
    std::printf("conversation_store_test: ok\n");
    return 0;
}
