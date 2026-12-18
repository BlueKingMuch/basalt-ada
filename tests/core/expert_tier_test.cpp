// tests/core/expert_tier_test.cpp - the shared expert tier on a synthetic pack: its per-layer LRU slots follow a routing
// stream with an admission threshold exactly as a host model of the rule does, and every resident slot holds the pack's bytes.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace basalt;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 3, kExperts = 48, kSlots = 8, kDim = 256, kQ4K = 12;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

// a skewed draw: the low ids are hot
int draw(Lcg& r) {
    const uint32_t a = r.next() % kExperts, b = r.next() % kExperts;
    return (int) std::min(a, b);
}

// the rule on the host: per layer an LRU of kSlots experts seeded 0..kSlots-1 (0 the oldest), a miss counted per expert,
// the k-th use admitting it in place of the least recently used, the counts halving at every 128-token boundary
struct Model {
    int k;
    uint64_t token = 0, tick = 0;
    std::vector<std::vector<std::pair<int, uint64_t>>> res;   // [layer] (expert, stamp)
    std::vector<uint16_t> uses;
    int64_t hits = 0, misses = 0;
    explicit Model(int k_) : k(k_), res(kLayers), uses((size_t) kLayers * kExperts, 0) {
        for (auto& l : res)
            for (int e = 0; e < kSlots; ++e) l.push_back({e, (uint64_t) e});
        tick = (uint64_t) kLayers * kSlots;   // the seeding's own ticks: only their order matters
    }
    void begin() {
        if (token / 128 != (token + 1) / 128)
            for (uint16_t& u : uses) u >>= 1;
        ++token;
    }
    void look(int layer, int e) {
        const uint64_t now = ++tick;
        for (auto& [ex, st] : res[(size_t) layer])
            if (ex == e) {
                st = now;
                ++hits;
                return;
            }
        ++misses;
        uint16_t& u = uses[(size_t) layer * kExperts + e];
        if (++u < (uint16_t) k) return;
        u = 0;
        auto victim = res[(size_t) layer].begin();
        for (auto it = res[(size_t) layer].begin(); it != res[(size_t) layer].end(); ++it)
            if (it->second < victim->second) victim = it;
        *victim = {e, now};
    }
};

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_test: no GPU, skipped\n");
        return 77;
    }
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    const uint64_t blob = L.bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_test.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * blob);
    {
        Lcg r{7};
        for (uint8_t& b : data) b = (uint8_t) r.next();
        // Finite Q4_K scales for the two synthetic file experts whose CPU rows are checked below.
        for (int e : {2 * kSlots, 2 * kSlots + 1})
            std::fill_n(data.data() + 256 + e * (blob + 256), blob, (uint8_t) (0x24 + e % 2));
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    // Force a small copies-only base and no extension. Only a completed window may
    // initially spend the available memory, then a prompt may return borrowed rows.
    {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 1;
        spec.n_embd = spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = kExperts;
        spec.admit_uses = spec.claims_per_row = 1;
        spec.victim_half_life = kExperts;
        spec.prompt_seed = spec.decode_rows = true;
        core::ExpertTier tier(spec);
        core::ExpertTier::Reserve reserve;
        core::LoadPlan plan;
        std::string err;
        float* host = nullptr;
        CHECK(cudaHostAlloc((void**) &host, 128 * kDim * sizeof(float), cudaHostAllocMapped) == cudaSuccess);
        size_t free = 0, total = 0;
        CHECK(cudaMemGetInfo(&free, &total) == cudaSuccess);
        reserve.copies = free - kLayers * kSlots * ((blob + 255) / 256 * 256);
        reserve.beside_homes = free;
        core::Loader loader;
        if (!tier.open(reserve, host, plan, err) || !loader.run(plan, err) || !tier.attach(err)) {
            std::fprintf(stderr, "decode rows: %s\n", err.c_str());
            return 1;
        }
        const int64_t base = tier.slots();
        CHECK(base > 0 && base < (kExperts - 2) * kLayers);
        tier.finish_prompt();
        CHECK(tier.slots() == base);
        tier.begin_token(1);
        tier.grow_decode();
        CHECK(tier.slots() == kLayers * kExperts);
        const int32_t hot = kExperts - 2, fresh = kExperts - 1;
        CHECK(!tier.locate(0, hot).dev);
        core::ExpertTier::Lookup lk;
        CHECK(tier.lookup(0, &hot, 1, lk, err));
        tier.promote(0, lk);
        tier.settle();
        CHECK(tier.locate(0, hot).dev);
        const int uses = tier.recent_uses(0, hot);
        CHECK(tier.closed_wanted(0) == 0);
        CHECK(tier.closed_wanted(tier.free_floor(), blob) == blob);
        CHECK(uses > 0 && tier.release_decode());
        const auto closed = tier.closed_wanted(0);
        CHECK(closed > tier.free_floor() && tier.closed_wanted(closed) == 0);
        CHECK(tier.closed_wanted(closed, blob) == blob);
        CHECK(tier.slots() == base && !tier.locate(0, hot).dev);
        tier.note_prompt_routes(0, &fresh, 1, 1);
        CHECK(tier.prompt_routes(0) && tier.prompt_routes(0)[fresh] == 1);
        tier.finish_prompt();
        CHECK(!tier.prompt_routes(0));
        CHECK(tier.recent_uses(0, hot) == uses);
        CHECK(tier.slots() == kLayers * kExperts);
        std::vector<uint8_t> back(blob);
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const auto* dev = tier.locate(l, e).dev;
                CHECK(dev != nullptr);
                if (!dev) continue;
                CHECK(cudaMemcpy(back.data(), dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(!std::memcmp(back.data(), data.data() + (l * kExperts + e) * blob, blob));
            }
        // The lowest rows survive the longest. Prompt hits take the first, recall the next.
        while (tier.slots() > base + 2 * kLayers && tier.release_row()) {}
        CHECK(tier.locate(0, fresh).dev && tier.locate(0, hot).dev);
        CHECK(tier.release_row());
        CHECK(tier.locate(0, fresh).dev && !tier.locate(0, hot).dev);
        tier.finish_prompt();
        CHECK(tier.locate(0, hot).dev);
        tier.forget_use();
        CHECK(tier.recent_uses(0, hot) == 0);
        CHECK(tier.release_row());
        CHECK(tier.closed_wanted(0) > tier.free_floor());
        tier.grow_decode(/*room_returned=*/true);
        CHECK(tier.closed_wanted(0) == 0 && tier.slots() == kLayers * kExperts);
        cudaFreeHost(host);
    }

    for (int k : {1, 2, 3}) {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 1;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = kExperts;   // every expert in RAM: the slots are copies the stream moves
        spec.diag_tier_vram = kSlots;
        spec.admit_uses = k;
        core::ExpertTier tier(spec);
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "k=%d: %s\n", k, err.c_str());
        CHECK(ok);
        if (!ok) return 1;
        CHECK(tier.slots() == (int64_t) kLayers * kSlots);

        // single-expert lookups: the tier's hits equal the rule's, token by token
        Model model(k);
        Lcg r{1234};
        const int kTokens = 3000;
        for (int t = 0; t < kTokens; ++t) {
            tier.begin_token(1);
            model.begin();
            for (int l = 0; l < kLayers; ++l) {
                const int32_t id = draw(r);
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(l, &id, 1, lk, err));
                tier.promote(l, lk);
                tier.pump(-1, core::ExpertTier::kAllPieces);
                model.look(l, id);
            }
            tier.settle();   // the reference LRU assumes a completed window
            if (tier.hits() != model.hits) {
                std::fprintf(stderr, "k=%d: token %d: tier %lld hits, rule %lld\n", k, t, (long long) tier.hits(), (long long) model.hits);
                CHECK(false);
                break;
            }
        }
        tier.settle();
        CHECK(tier.lookups() == (int64_t) kTokens * kLayers);
        std::printf("expert_tier_test: k=%d hit rate %.3f (%lld of %d)\n", k, (double) tier.hits() / (double) tier.lookups(),
                    (long long) tier.hits(), kTokens * kLayers);

        // every expert the tier says a slot holds is the pack's bytes
        int checked = 0;
        std::vector<uint8_t> back(blob);
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const core::ExpertTier::Source src = tier.locate(l, e);
                if (!src.dev) continue;
                CHECK(cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0);
                ++checked;
            }
        CHECK(checked == kLayers * kSlots);

        // windows of several experts at once keep the slots full and the bytes right
        for (int t = 0; t < 500; ++t) {
            tier.begin_token(4);
            for (int l = 0; l < kLayers; ++l) {
                int32_t ids[12];
                int n = 0;
                while (n < 12) {
                    const int e = draw(r);
                    bool dup = false;
                    for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                    if (!dup) ids[n++] = e;
                }
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(l, ids, 12, lk, err));
                tier.fetch(l, lk);
                tier.await_fetch(nullptr);
                tier.promote(l, lk);
                tier.mark_gap(nullptr);
                tier.pump(l, 3);
            }
        }
        tier.settle();
        checked = 0;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const core::ExpertTier::Source src = tier.locate(l, e);
                if (!src.dev) continue;
                CHECK(cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0);
                ++checked;
            }
        CHECK(checked == kLayers * kSlots);
        cudaFreeHost(h_rows);
    }
    // a bounded lend (ExpertTierSpec::lend_segment) with copies weighted by layer: half the arena goes, every layer keeps a
    // prefix of its slots in proportion to its share and its most recently used experts, every slot it says it holds has
    // the pack's bytes, and reclaim maps the slots again
    {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 1;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = kExperts;
        spec.diag_tier_vram = 24;
        spec.admit_uses = 1;
        spec.layer_weights = {1.5f, 1.f, 0.5f};
        spec.lend_segment = 2ull << 20;
        core::ExpertTier tier(spec);
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "bounded lend: %s\n", err.c_str());
        CHECK(ok);
        CHECK(tier.partial_lend());
        auto held = [&](int l) {
            int n = 0;
            for (int e = 0; e < kExperts; ++e) n += tier.locate(l, e).dev != nullptr;
            return n;
        };
        auto bytes_right = [&] {
            std::vector<uint8_t> back(blob);
            bool good = true;
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const core::ExpertTier::Source src = tier.locate(l, e);
                    if (!src.dev) continue;
                    good = good && cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess &&
                           std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0;
                }
            return good;
        };
        Lcg r{4321};
        int32_t last[kLayers][4] = {};
        auto run = [&](int tokens) {
            for (int t = 0; t < tokens; ++t) {
                tier.begin_token(1);
                for (int l = 0; l < kLayers; ++l) {
                    const int32_t id = (int32_t) (r.next() % kExperts);   // uniform: the slots churn
                    last[l][t % 4] = id;
                    core::ExpertTier::Lookup lk;
                    CHECK(tier.lookup(l, &id, 1, lk, err));
                    tier.promote(l, lk);
                    tier.pump(-1, core::ExpertTier::kAllPieces);
                }
                tier.settle();   // the reference LRU assumes a completed window
            }
        };
        if (ok) {
            run(400);
            const int64_t full = tier.slots();
            int before[kLayers];
            for (int l = 0; l < kLayers; ++l) before[l] = held(l);
            size_t free_b = 0, total_b = 0;
            core::gpu_mem_info(&free_b, &total_b);
            const uint64_t arena = (uint64_t) full * blob;
            CHECK(tier.lend((uint64_t) free_b - tier.free_floor() + arena / 2));
            const int64_t kept = tier.slots();
            std::printf("expert_tier_test: bounded lend keeps %lld of %lld slots (by layer %d/%d, %d/%d, %d/%d)\n", (long long) kept,
                        (long long) full, held(0), before[0], held(1), before[1], held(2), before[2]);
            CHECK(kept < full && kept > 0);
            for (int l = 0; l < kLayers; ++l) {
                CHECK(held(l) > 0 && held(l) < before[l]);
                // a layer keeps about its share of what stays (the arena's tail holds every layer's last slots)
                const double share = (double) held(l) / before[l], all = (double) kept / full;
                CHECK(share > all - 0.2 && share < all + 0.2);
                // its last expert stays (the most recently used)
                CHECK(tier.locate(l, last[l][3]).dev != nullptr);
            }
            CHECK(bytes_right());
            run(200);   // the kept slots keep working
            CHECK(bytes_right());
            CHECK(tier.slots() == kept);
            // A retry can borrow another segment while preserving the newest experts in the smaller arena.
            CHECK(core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);
            CHECK(tier.lend((uint64_t) free_b - tier.free_floor() + spec.lend_segment));
            CHECK(tier.slots() > 0 && tier.slots() < kept);
            for (int l = 0; l < kLayers; ++l) CHECK(tier.locate(l, last[l][3]).dev != nullptr);
            CHECK(bytes_right());
            CHECK(tier.reclaim(err));
            CHECK(tier.slots() == full);
            run(400);
            CHECK(bytes_right());
            for (int l = 0; l < kLayers; ++l) CHECK(held(l) == before[l]);
            // a lend that the arena cannot cover gives nothing up
            core::gpu_mem_info(&free_b, &total_b);
            CHECK(!tier.lend((uint64_t) free_b - tier.free_floor() + 4 * arena));
            CHECK(tier.slots() == full);
            // a part lent, then all of it (a prompt that needs more): reclaim opens the whole arena, which lends in parts again
            core::gpu_mem_info(&free_b, &total_b);
            CHECK(tier.lend((uint64_t) free_b - tier.free_floor() + arena / 2));
            tier.lend_all();
            CHECK(tier.slots() == 0 && !tier.partial_lend());
            CHECK(tier.reclaim(err));
            CHECK(tier.slots() == full && tier.partial_lend());
            run(400);
            CHECK(bytes_right());
            core::gpu_mem_info(&free_b, &total_b);
            CHECK(tier.lend((uint64_t) free_b - tier.free_floor() + arena / 2));
            CHECK(tier.slots() > 0 && tier.slots() < full);
            CHECK(bytes_right());
            // a reclaim that restores: the slots come back holding the experts the lend took off, with the pack's bytes
            CHECK(tier.reclaim(err, /*restore=*/true));
            CHECK(tier.slots() == full);
            for (int l = 0; l < kLayers; ++l) CHECK(held(l) == before[l]);
            CHECK(bytes_right());
            // and after lend_all (a sleep, a picture's encoder): every expert the arena held is back in it
            run(100);
            std::vector<uint8_t> had((size_t) kLayers * kExperts);
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) had[(size_t) l * kExperts + e] = tier.locate(l, e).dev != nullptr;
            tier.lend_all();
            CHECK(tier.slots() == 0);
            CHECK(tier.reclaim(err, /*restore=*/true));
            CHECK(tier.slots() == full);
            bool same = true;
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) same = same && had[(size_t) l * kExperts + e] == (tier.locate(l, e).dev != nullptr);
            CHECK(same);
            CHECK(bytes_right());
            run(200);   // and the restored tier keeps working
            CHECK(bytes_right());
        }
        cudaFreeHost(h_rows);
    }
    // A non-page-aligned section with a different sub-page offset for each expert. The initial load, a file victim
    // and a GPU copy falling back to the pack must use the same layout.
    {
        constexpr uint64_t base = 256;
        const uint64_t bytes = blob + 256;
        const auto source = [&](int e) { return data.data() + base + e * bytes; };
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = 1;
        spec.n_expert = kExperts;
        spec.top_k = 2;
        spec.fetch_scratch = spec.top_k;
        spec.n_embd = spec.n_ff = kDim;
        spec.layers = {{kQ4K, kQ4K, 0, bytes, 0.f}};
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, base, kExperts * bytes);
        spec.diag_tier_ram = spec.diag_tier_vram = kSlots;
        spec.admit_uses = 1;
        core::ExpertTier tier(spec);
        core::LoadPlan plan;
        core::Loader loader;
        std::string err;
        if (!tier.open({}, nullptr, plan, err) || !loader.run(plan, err) || !tier.attach(err)) {
            std::fprintf(stderr, "file tier: %s\n", err.c_str());
            return 1;
        }
        CHECK(tier.main_homes() && tier.spill().experts == kExperts - 2 * kSlots);
        constexpr size_t page = platform::DirectFile::alignment();
        uint64_t stride = 0;
        for (int e = 0; e < kExperts; ++e)
            stride = std::max(stride, ((base + e * bytes) % page + bytes + page - 1) / page * page);
        CHECK(tier.ram_bytes() == stride * (kSlots + 1));
        const auto check_places = [&] {
            int places = 0;
            for (int e = 0; e < kExperts; ++e) {
                if (!tier.same_ram_span(0, e, e)) continue;
                const auto* p = tier.host_blob(0, e);
                CHECK((uintptr_t) p % page == (base + e * bytes) % page);
                CHECK(std::memcmp(p, source(e), bytes) == 0);
                ++places;
            }
            CHECK(places == kSlots);
        };
        check_places();
        for (int32_t e = 2 * kSlots; e < kExperts; ++e) {
            const bool window = e % 2 != 0;
            tier.begin_token(window ? 2 : 1);
            // Put the file miss last so a reverse-order fetch would take it first without the reading guard.
            // The previous wave may have promoted a CPU miss when the
            // measured split kept the pinned source off the bus.
            int32_t ram = 0;
            while (ram < kExperts && !tier.locate(0, ram).pinned) ++ram;
            if (ram == kExperts) return 1;
            const int32_t ids[] = {ram, e};
            const int start[] = {0, 1, 2}, tok[] = {0, 1}, row[] = {0, 1};
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(0, ids, 2, lk, err));
            CHECK(!lk.reading[0] && lk.reading[1] && lk.host[1]);
            if (e == 2 * kSlots + 1) {
                CHECK(tier.locate(0, e - 1).dev);
                CHECK(!tier.same_ram_span(0, e - 1, e - 1));
            }
            const int64_t before = tier.offloaded();
            // The pinned miss crosses the bus by the learned share until the pool has shown a wave, then where the
            // pool's price and the link's say it finishes first: either way the miss being read never does.
            const int crossed = window ? tier.fetch_rows(0, lk, start, 2, tok) : tier.fetch(0, lk);
            CHECK(crossed == 1 || (crossed == 0 && tier.cpu_price().measured()));
            CHECK(tier.offloaded() == before + crossed);
            CHECK(lk.fetched[0] == (crossed == 1) && (lk.dev[0] != nullptr) == (crossed == 1));
            CHECK(!lk.fetched[1] && !lk.dev[1] && !lk.peer[1]);
            if ((crossed && !lk.dev[0]) || !lk.host[1]) return 1;
            if (crossed) {
                tier.await_fetch(nullptr);
                std::vector<uint8_t> back(bytes);
                CHECK(cudaMemcpy(back.data(), lk.dev[0], bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                tier.release_fetch(nullptr);
                CHECK(std::memcmp(back.data(), source(ids[0]), bytes) == 0);
            }
            // Even a premature promotion must leave the file slot alone until the caller has joined the read.
            if (window) tier.promote_rows(0, lk, start, tok);
            else tier.promote(0, lk);
            CHECK(tier.await_reads(err));
            tier.settle();
            CHECK(!tier.locate(0, e).dev);
            CHECK((tier.locate(0, ids[0]).dev != nullptr) == !crossed);
            CHECK(std::memcmp(lk.host[1], source(e), bytes) == 0);
            if (crossed && e < 2 * kSlots + 2) {
                std::vector<float> x(2 * kDim, 0.25f), result(2 * kDim), reference(2 * kDim);
                const auto run = [&](float* rows, bool reading) {
                    if (window) tier.start_cpu_rows(0, x.data(), lk, start, tok, row, rows, reading);
                    else tier.start_cpu(0, x.data(), lk, rows, reading);
                    tier.finish_cpu();
                };
                run(result.data(), false);
                CHECK(std::all_of(result.begin(), result.end(), [](float v) { return v == 0; }));
                run(result.data(), true);
                auto* host = lk.host[1];
                lk.host[1] = source(e);
                run(reference.data(), true);
                lk.host[1] = host;
                CHECK(std::isfinite(result[kDim]) && result[kDim] != 0);
                CHECK(std::memcmp(result.data(), reference.data(), result.size() * sizeof(float)) == 0);
            }
            tier.promote(0, lk);
            tier.settle();
            CHECK(tier.locate(0, e).dev);
            CHECK(tier.same_ram_span(0, e, e));
            check_places();
        }
        // The prompt can reclaim a duplicate too, while GPU ownership stays valid.
        const int prompt_miss = 0;
        tier.stamp_prompt_chunk(0, &prompt_miss, 1);
        core::ExpertTier::PromptAdmit admitted;
        auto* dst = tier.admit_prompt_miss(0, prompt_miss, admitted);
        CHECK(dst && tier.locate(0, kExperts - 1).dev && !tier.same_ram_span(0, kExperts - 1, kExperts - 1));
        if (!dst) return 1;
        std::memcpy(dst, source(prompt_miss), bytes);
        tier.finish_prompt_admit(&admitted, 1, true);
        check_places();

        // The first promoted expert lost its RAM place to the next
        // read, then its GPU slot. Re-read it at its original page offset.
        const int32_t evicted = 2 * kSlots;
        CHECK(!tier.locate(0, evicted).dev && !tier.locate(0, evicted).pinned);
        core::ExpertTier::Lookup reload;
        CHECK(tier.lookup(0, &evicted, 1, reload, err) && reload.reading[0]);
        CHECK(tier.await_reads(err) && !std::memcmp(reload.host[0], source(evicted), bytes));
        check_places();

        // The experts a lookup is still reading join the CPU's share as their blobs land (finish_cpu_reads): beside a
        // running share, as a share of their own, for a window's rows and for a single token. Their rows are the ones
        // the same experts give from RAM in the two steps a second lookup takes.
        CHECK(!tier.cpu_price().measured());   // only one-job waves so far
        for (int round = 0; round < 6; ++round) {
            const bool window = round % 2 == 0, beside = round < 4;
            int32_t pinned = -1;
            std::vector<int32_t> file_only;
            for (int e = 0; e < kExperts; ++e) {
                const auto src = tier.locate(0, e);
                if (src.pinned && pinned < 0) pinned = e;
                if (!src.dev && !src.peer && !src.pinned && file_only.size() < 2) file_only.push_back(e);
            }
            CHECK(pinned >= 0 && file_only.size() == 2);
            if (pinned < 0 || file_only.size() != 2) return 1;
            // (a single token routes each expert once; a window gives the pinned expert and the last file expert two rows)
            std::vector<int32_t> ids;
            if (beside) ids.push_back(pinned);
            ids.insert(ids.end(), file_only.begin(), file_only.end());
            const int k = (int) ids.size();
            std::vector<int> start{0}, tok, row;
            for (int i = 0; i < k; ++i) {
                const int n = window && (i == 0 || i == k - 1) ? 2 : 1;
                for (int j = 0; j < n; ++j) {
                    tok.push_back(window ? (i + j) % 2 : 0);
                    row.push_back((int) row.size());
                }
                start.push_back((int) row.size());
            }
            const size_t n_rows = window ? row.size() : (size_t) k;
            std::vector<float> x(2 * kDim), result(n_rows * kDim, -7.f), reference(n_rows * kDim, 7.f);
            for (size_t i = 0; i < x.size(); ++i) x[i] = 0.01f * (float) ((int) ((i * 37 + round * 11) % 61) - 30);
            const auto share = [&](core::ExpertTier::Lookup& lk, float* rows, bool reads) {
                bool ready = false;
                if (window) tier.start_cpu_rows(0, x.data(), lk, start.data(), tok.data(), row.data(), rows);
                else tier.start_cpu(0, x.data(), lk, rows, false, &ready);
                if (!reads) {
                    tier.finish_cpu();
                    return true;
                }
                return tier.finish_cpu_reads(0, x.data(), lk, window ? start.data() : nullptr, window ? tok.data() : nullptr,
                                             window ? row.data() : nullptr, rows, err);
            };
            tier.begin_token(window ? 2 : 1);
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(0, ids.data(), k, lk, err));
            for (int i = 0; i < k; ++i) CHECK(lk.reading[i] == (i >= k - 2) && lk.host[i]);
            CHECK(share(lk, result.data(), true));
            for (int i = k - 2; i < k; ++i) CHECK(std::memcmp(lk.host[i], source(ids[(size_t) i]), bytes) == 0);
            tier.begin_token(window ? 2 : 1);
            core::ExpertTier::Lookup again;
            CHECK(tier.lookup(0, ids.data(), k, again, err));
            for (int i = 0; i < k; ++i) CHECK(!again.reading[i] && again.host[i]);
            CHECK(share(again, reference.data(), false));
            CHECK(tier.await_reads(err));
            // every row was written (the pack is random bytes: a row may hold anything but the fill), and as from RAM
            for (size_t r = 0; r < n_rows; ++r)
                CHECK(!std::all_of(result.begin() + r * kDim, result.begin() + (r + 1) * kDim, [](float v) { return v == -7.f; }));
            CHECK(std::memcmp(result.data(), reference.data(), result.size() * sizeof(float)) == 0);
            check_places();
        }

        // The warm-up between two lookups is off unless BASALT_TIER_WARM asks for it. Asked for, the pool's parked
        // workers rank the layer's router on the rows before and read the likeliest RAM experts (here the router points
        // at two of them); the lookup behind a job ends it and finds its places as they were, and the share gives the
        // rows it gives without one.
        {
            int32_t pinned[2] = {-1, -1};
            int found = 0;
            for (int e = 0; e < kExperts && found < 2; ++e)
                if (tier.locate(0, e).pinned) pinned[found++] = e;
            CHECK(found == 2);
            if (found != 2) return 1;
            std::vector<float> x(kDim), plain(2 * kDim, 7.f), warmed(2 * kDim, -7.f);
            for (size_t i = 0; i < x.size(); ++i) x[i] = 0.01f * (float) ((int) ((i * 37) % 61) - 30);
            std::vector<float> router((size_t) kExperts * kDim);
            for (int e = 0; e < kExperts; ++e)
                for (int i = 0; i < kDim; ++i)
                    router[(size_t) e * kDim + i] = (e == pinned[0] || e == pinned[1] ? 4.0f : -0.5f) * x[(size_t) i];
            core::ExpertTier::WarmSpec ws;
            ws.router = [&](int, void* rows, std::string&) {
                std::memcpy(rows, router.data(), router.size() * sizeof(float));
                return true;
            };
            platform::set_env("BASALT_TIER_WARM", "");
            CHECK(tier.open_warm(ws, err) && !tier.warms());
            platform::set_env("BASALT_TIER_WARM", "2");
            CHECK(tier.open_warm(ws, err) && tier.warms());
            platform::set_env("BASALT_TIER_WARM", "");
            if (!tier.warms()) return 1;
            const auto step = [&](float* rows, int wait_ms) {
                tier.begin_token(1);
                if (wait_ms >= 0) tier.warm_start(0, x.data(), 1);
                if (wait_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(wait_ms));   // the job ranks and reads
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(0, pinned, 2, lk, err));
                CHECK(lk.host[0] && lk.host[1] && !lk.reading[0] && !lk.reading[1]);
                if (!lk.host[0] || !lk.host[1]) return;
                tier.start_cpu(0, x.data(), lk, rows, false);
                tier.finish_cpu();
            };
            step(plain.data(), -1);
            const auto before = tier.warm_count();
            constexpr int kJobs = 20;
            for (int i = 0; i < kJobs; ++i) {
                std::fill(warmed.begin(), warmed.end(), -7.f);
                step(warmed.data(), 2);
                CHECK(std::memcmp(warmed.data(), plain.data(), warmed.size() * sizeof(float)) == 0);
            }
            const auto ranked = tier.warm_count();
            CHECK(ranked.gaps - before.gaps == kJobs && ranked.jobs - before.jobs == kJobs);
            // a job that ranked read the two experts the router points at, and the lookup left both to the CPU
            CHECK(ranked.ranked - before.ranked >= 1);
            CHECK(ranked.read - before.read == 2 * (ranked.ranked - before.ranked) && ranked.used - before.used == ranked.read - before.read);
            // a job the next lookup cuts short at once leaves the same rows too
            for (int i = 0; i < kJobs; ++i) {
                std::fill(warmed.begin(), warmed.end(), -7.f);
                step(warmed.data(), 0);
                CHECK(std::memcmp(warmed.data(), plain.data(), warmed.size() * sizeof(float)) == 0);
            }
            tier.warm_stop();
            const auto all = tier.warm_count();
            CHECK(all.jobs - before.jobs == 2 * kJobs && all.used <= all.read);
            std::printf("expert_tier_test: warm-up asked for: %lld jobs, %lld ranked before their lookup, %lld experts read, %lld of them used\n",
                        (long long) (all.jobs - before.jobs), (long long) (all.ranked - before.ranked),
                        (long long) (all.read - before.read), (long long) (all.used - before.used));
            check_places();
        }

        // A fetched miss contributes evidence. The lookup itself cannot
        // change its residency, even with overwhelming prompt demand.
        spec.admit_uses = 0;
        spec.reproducible = true;
        spec.gpus.cards.resize(1);
        spec.gpus.cards[0].device = 0;
        spec.gpus.cards[0].h2d = core::device_rates(0).mem_bytes / 4;
        core::ExpertTier counted(spec);
        core::LoadPlan second;
        if (!counted.open({}, nullptr, second, err) || !loader.run(second, err) || !counted.attach(err)) return 1;
        // The same reproducible placement and rates after a timed prompt and an observed fetch.
        const double cpu = counted.cpu_bytes_per_second(0, 1);
        const int jobs[] = {0, kExperts};
        counted.note_cpu_wave(1, bytes, jobs, 0, 0);
        CHECK(counted.cpu_price().measured() && !counted.planning_price().measured());
        core::FileReads::Stats io;
        io.direct_bytes = bytes;
        io.read_us = 1;
        CHECK(counted.file_bytes_per_second(&io) == counted.share_rates(0).link0);
        const int32_t ids[] = {kSlots + 1, kSlots + 2};
        std::vector<int32_t> prompt;
        for (int i = 0; i < 256; ++i) prompt.insert(prompt.end(), ids, ids + 2);
        counted.note_prompt_routes(0, prompt.data(), 256, 2);
        counted.finish_prompt();
        counted.begin_token(1);
        core::ExpertTier::Lookup lk;
        CHECK(counted.lookup(0, ids, 2, lk, err));
        CHECK(counted.fetch(0, lk) == 1);
        counted.await_fetch(nullptr);
        counted.finish_cpu();
        CHECK(counted.cpu_bytes_per_second(0, 1) == cpu);
        counted.release_fetch(nullptr);
        counted.promote(0, lk);
        counted.settle();
        for (int e : ids) CHECK(!counted.locate(0, e).dev);
        // Waiting for the host alone gives no credit. Five main hits
        // on this synthetic link leave room for one background copy.
        counted.begin_token(kExperts / (2 * spec.top_k));
        for (int e : ids) CHECK(!counted.locate(0, e).dev);
        const int32_t covered[] = {0, 1, 2, 3, 4, ids[0], ids[1]};
        CHECK(counted.lookup(0, covered, 7, lk, err));
        counted.begin_token(1);
        // Until the first piece is submitted all backed victims remain readable.
        for (int e = 0; e < kSlots; ++e) CHECK(counted.locate(0, e).dev);
        CHECK(counted.lookup(0, ids, 2, lk, err));
        CHECK(lk.host[0] && lk.host[1]);   // lookup cannot force an unpumped copy
        counted.settle();
        CHECK(counted.locate(0, ids[0]).dev || counted.locate(0, ids[1]).dev);
        for (int e = 0; e < kExperts; ++e) {
            const auto s = counted.locate(0, e);
            if (s.pinned) CHECK(std::memcmp(s.pinned, source(e), bytes) == 0);
            if (!s.dev) continue;
            std::vector<uint8_t> back(bytes);
            CHECK(cudaMemcpy(back.data(), s.dev, bytes, cudaMemcpyDefault) == cudaSuccess);
            CHECK(std::memcmp(back.data(), source(e), bytes) == 0);
        }
    }
    // Two layers share a stride. The third has a different page span and must never donate.
    // Keep a home exchange outstanding in the first layer while the second scans the file.
    {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "pool";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 4;
        spec.n_embd = spec.n_ff = kDim;
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = spec.diag_tier_vram = kSlots;
        spec.admit_uses = 1;
        const uint64_t page = platform::DirectFile::alignment();
        for (int l = 0; l < kLayers; ++l)
            spec.layers.push_back({kQ4K, kQ4K, l * kExperts * blob, l == 2 ? blob - 2 * page : blob, 0.f});
        core::ExpertTier tier(spec);
        core::LoadPlan plan;
        core::Loader loader;
        std::string err;
        if (!tier.open({}, nullptr, plan, err) || !loader.run(plan, err) || !tier.attach(err)) return 1;
        const auto original = [&](int l, int e) {
            return data.data() + spec.layers[l].offset + e * spec.layers[l].blob_bytes;
        };
        const auto count = [&](int l) {
            int n = 0;
            for (int e = 0; e < kExperts; ++e)
                if (const auto* p = tier.locate(l, e).pinned) {
                    ++n;
                    CHECK(std::memcmp(p, original(l, e), spec.layers[l].blob_bytes) == 0);
                }
            return n;
        };
        core::ExpertTier::Lookup lk;
        tier.begin_token();
        const int32_t hot[] = {8, 9, 10, 11};
        for (int i = 0; i < 3; ++i) CHECK(tier.lookup(0, hot, 4, lk, err));
        const int32_t in = 12;
        CHECK(tier.lookup(0, &in, 1, lk, err));
        tier.promote(0, lk);
        const auto* held = lk.host[0];
        const auto scan = [&](int32_t e) {
            const int32_t ids[] = {e, e, e + 1};
            CHECK(tier.lookup(1, ids, 3, lk, err));
            CHECK(lk.reading[0] && lk.reading[1] && lk.reading[2] && lk.host[0] == lk.host[1]);
            CHECK(lk.host[0] != held && lk.host[2] != held);
            CHECK(tier.await_reads(err));
            for (int i = 0; i < 3; ++i) CHECK(std::memcmp(lk.host[i], original(1, ids[i]), blob) == 0);
        };
        for (int32_t e = 16; e < 32; e += 2) {
            if (e == 24) tier.pump(-1, core::ExpertTier::kAllPieces);
            scan(e);
        }
        CHECK(tier.locate(0, in).pinned == held);
        CHECK(count(0) == 5 && count(1) == 11 && count(2) == kSlots);
        tier.settle();
        std::vector<uint8_t> back(blob);
        CHECK(cudaMemcpy(back.data(), tier.locate(0, in).dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(std::memcmp(back.data(), original(0, in), blob) == 0);
        held = nullptr;
        scan(32);
        CHECK(count(0) == spec.top_k && count(1) == 12 && count(2) == kSlots);
        for (int e : hot) CHECK(tier.locate(0, e).pinned);
        const auto before = tier.file_lookups();
        for (int t = 0; t < 20; ++t) {
            tier.begin_token();
            CHECK(tier.lookup(0, hot, 4, lk, err));
            CHECK(tier.await_reads(err));
        }
        CHECK(tier.file_lookups() == before);
    }
    // the CPU takes a miss first (cpu_first), a window of a listed width copies the experts most rows use first
    // (fetch_by_rows), and start_cpu with the caller's flag quantizes an activation once
    {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 6;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = kExperts;
        spec.diag_tier_vram = kSlots;   // the slots start with experts 0..kSlots-1
        spec.cpu_first = 1;
        spec.fetch_scratch = spec.top_k;
        spec.fetch_by_rows = 1u << 5;
        core::ExpertTier tier(spec);
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "fetch order: %s\n", err.c_str());
        CHECK(ok);
        if (ok) {
            // six misses: the CPU takes one, then half of the other five rounded up, and the bus the last two
            const int n_rows[6] = {1, 3, 1, 5, 2, 1};
            core::ExpertTier::Use use[6] = {};
            for (int i = 0; i < 6; ++i) use[i].nt = n_rows[i];
            const int32_t ids5[6] = {20, 21, 22, 23, 24, 25};
            tier.begin_token(5);
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(0, ids5, 6, lk, err));
            CHECK(tier.fetch(0, lk, use, 5) == 2);
            tier.await_fetch(nullptr);
            for (int i = 0; i < 6; ++i) CHECK(lk.fetched[i] == (i == 3 || i == 1));   // the experts of 5 and of 3 rows
            // a width that is not listed keeps the lookup's order: its last two
            const int32_t ids4[6] = {30, 31, 32, 33, 34, 35};
            tier.begin_token(4);
            core::ExpertTier::Lookup lk4;
            CHECK(tier.lookup(1, ids4, 6, lk4, err));
            CHECK(tier.fetch(1, lk4, use, 4) == 2);
            tier.await_fetch(nullptr);
            for (int i = 0; i < 6; ++i) CHECK(lk4.fetched[i] == (i >= 4));
            // and so does a call without the window's rows
            const int32_t ids1[6] = {36, 37, 38, 39, 40, 41};
            tier.begin_token(5);
            core::ExpertTier::Lookup lk1;
            CHECK(tier.lookup(2, ids1, 6, lk1, err));
            CHECK(tier.fetch(2, lk1) == 2);
            tier.await_fetch(nullptr);
            for (int i = 0; i < 6; ++i) CHECK(lk1.fetched[i] == (i >= 4));
            tier.settle();

            // the CPU's rows of two misses: quantized once for two calls of one layer and token, the same rows as without
            std::vector<float> x((size_t) kDim);
            Lcg rx{99};
            for (float& v : x) v = (float) (rx.next() % 2001) / 1000.f - 1.f;
            const int32_t ids2[2] = {44, 45};
            tier.begin_token(1);
            core::ExpertTier::Lookup lk2;
            CHECK(tier.lookup(0, ids2, 2, lk2, err));
            CHECK(!lk2.dev[0] && !lk2.dev[1]);
            const size_t n_bytes = 2 * (size_t) kDim * sizeof(float);
            std::vector<uint8_t> plain(n_bytes), flagged(n_bytes), reused(n_bytes);
            const auto rows_of = [&](std::vector<uint8_t>& to, bool* ready) {
                std::memset(h_rows, 0, n_bytes);
                tier.start_cpu(0, x.data(), lk2, h_rows, /*reading=*/false, ready);
                tier.finish_cpu();
                std::memcpy(to.data(), h_rows, n_bytes);
            };
            bool ready = false;
            rows_of(plain, nullptr);
            rows_of(flagged, &ready);
            CHECK(ready);
            rows_of(reused, &ready);
            CHECK(std::memcmp(plain.data(), flagged.data(), n_bytes) == 0);
            CHECK(std::memcmp(plain.data(), reused.data(), n_bytes) == 0);
            bool any = false;
            for (const uint8_t b : plain) any = any || b != 0;
            CHECK(any);   // the CPU wrote the rows
            // a flag that is set skips the quantization, so another input gives the first one's rows: the flag is the
            // caller's promise that the activation is the same
            std::vector<float> y(x);
            for (float& v : y) v = -v;
            std::vector<uint8_t> stale(n_bytes);
            std::memset(h_rows, 0, n_bytes);
            tier.start_cpu(0, y.data(), lk2, h_rows, /*reading=*/false, &ready);
            tier.finish_cpu();
            std::memcpy(stale.data(), h_rows, n_bytes);
            CHECK(std::memcmp(plain.data(), stale.data(), n_bytes) == 0);
            tier.settle();
            std::printf("expert_tier_test: bus copies by rows, the CPU's first miss and the activation reuse hold\n");
        }
        cudaFreeHost(h_rows);
    }
    // a second card holding homes of its own: a lookup of one of them is a second card hit, and its slots hold the pack's bytes
    if (n_dev >= 2) {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 6;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = kExperts;
        spec.diag_tier_vram = kSlots;
        spec.admit_uses = 2;
        spec.share_stride = blob;
        spec.share_max_tokens = 64;
        spec.gpus.mode = basalt::program::GpuMode::Peer;   // GPU 0 main, GPU 1 its peer
        spec.gpus.cards.resize(2);
        spec.gpus.cards[1].device = 1;
        // the card is left room for only some of the homes
        size_t free1 = 0, total1 = 0;
        cudaSetDevice(1);
        core::gpu_mem_info(&free1, &total1);
        cudaSetDevice(0);
        const uint64_t keep = (uint64_t) 20 << 20;   // what the card leaves for homes above its own buffers: a few of the 48
        spec.peer_reserve_mib = (int) ((free1 - keep) >> 20);
        core::ExpertTier tier(spec);
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "two cards: %s\n", err.c_str());
        CHECK(ok);
        if (ok) {
            Lcg r{99};
            for (int t = 0; t < 400; ++t) {
                tier.begin_token(1);
                for (int l = 0; l < kLayers; ++l) {
                    int32_t ids[6];
                    int n = 0;
                    while (n < 6) {
                        const int e = (int) (r.next() % kExperts);
                        bool dup = false;
                        for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                        if (!dup) ids[n++] = e;
                    }
                    core::ExpertTier::Lookup lk;
                    CHECK(tier.lookup(l, ids, 6, lk, err));
                    tier.fetch(l, lk);
                    tier.await_fetch(nullptr);
                    tier.promote(l, lk);
                    tier.mark_gap(nullptr);
                    tier.pump(l, 3);
                }
            }
            tier.settle();
            CHECK(tier.offloaded() > 0);
            int peer_seen = 0;
            std::vector<uint8_t> back(blob);
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const core::ExpertTier::Source src = tier.locate(l, e);
                    const uint8_t* where = src.dev ? src.dev : src.peer;
                    if (!where) continue;
                    CHECK(cudaMemcpy(back.data(), where, blob, cudaMemcpyDefault) == cudaSuccess);
                    CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0);
                    peer_seen += src.peer != nullptr;
                }
            CHECK(peer_seen > 0);
            std::printf("expert_tier_test: two cards, %lld second-card or bus-fetched lookups, %d experts held by the second card\n",
                        (long long) tier.offloaded(), peer_seen);
            const auto peers = tier.peer_state();
            CHECK(peers.size() == 1 && peers[0].active && !peers[0].filling);
            CHECK(peers[0].resident == (size_t) peer_seen);
            CHECK(tier.change_peer(1, false, -1).ok());
            CHECK(!tier.peer() && !tier.peer_share() && !tier.peer_state()[0].active);
            // An initially file-free tier also has a lossless pack fallback.
            for (int l = 0; l < kLayers; ++l)
                for (int32_t e = 0; e < kExperts; ++e) {
                    core::ExpertTier::Lookup lk;
                    CHECK(tier.lookup(l, &e, 1, lk, err) && tier.await_reads(err));
                    CHECK(!lk.peer[0]);
                    if (lk.host[0]) CHECK(std::memcmp(lk.host[0], data.data() + (l * kExperts + e) * blob, blob) == 0);
                }
        }
        spec.peer_drained = true;
        spec.diag_tier_ram = kSlots;
        spec.gpus.cards[1].h2d = blob / 0.04;   // synthetic slow link, one expert per slice
        core::ExpertTier live(spec);
        core::LoadPlan start;
        core::Loader loader;
        if (!live.open({}, h_rows, start, err) || !loader.run(start, err) || !live.attach(err)) {
            std::fprintf(stderr, "drained start: %s\n", err.c_str());
            return 1;
        }
        const auto state = [&] { return live.peer_state().at(0); };
        CHECK(!state().active && state().slots == 0 && !live.peer() && !live.peer_share());
        CHECK(!live.change_peer(0, true, 0).ok());
        CHECK(!live.change_peer(1, true, INT64_MAX).ok() && !live.peer());
        CHECK(!live.change_peer(1, true, (int64_t) (total1 >> 20)).ok() && !live.peer());
        const int32_t hot = kSlots + 1;
        core::ExpertTier::Lookup lk;
        for (int i = 0; i < 5; ++i) CHECK(live.lookup(0, &hot, 1, lk, err));
        for (int i = 0; i < 2; ++i) {
            const int64_t reserve = i ? spec.peer_reserve_mib - (int64_t) (kLayers * kExperts * blob >> 20) : -1;
            const auto result = live.change_peer(1, true, reserve);
            if (!result.ok()) { std::fprintf(stderr, "attach: %s\n", result.message.c_str()); return 1; }
            CHECK(state().active && state().filling && state().slots == state().pending && state().resident == 0);
            CHECK(live.peer_share() && live.peer_share() == live.share_for(0));
            CHECK(live.refill_peers());
            CHECK(!live.locate(0, hot).peer);   // never expose a submitted but unconfirmed copy
            if (i == 0) {
                CHECK(live.change_peer(1, false, -1).ok());
                CHECK(!live.refill_peers() && !state().active && !state().pending);
                CHECK(!live.peer_share() && !live.share_for(0));
                CHECK(live.locate(0, hot).pinned);
            }
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        size_t last = 0;
        while (live.refill_peers() && std::chrono::steady_clock::now() < deadline) {
            const auto s = state();
            CHECK(s.resident >= last && s.resident <= last + 1 && s.pending + s.resident == s.slots);
            if (s.resident > 0) CHECK(live.locate(0, hot).peer);
            last = s.resident;
            std::this_thread::yield();
        }
        CHECK(state().active && !state().filling && state().resident == state().slots);
        std::vector<uint8_t> back(blob);
        size_t checked = 0;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const auto src = live.locate(l, e);
                if (!src.peer) continue;
                CHECK(!src.dev);
                CHECK(cudaMemcpy(back.data(), src.peer, blob, cudaMemcpyDefault) == cudaSuccess);
                CHECK(std::memcmp(back.data(), data.data() + (l * kExperts + e) * blob, blob) == 0);
                ++checked;
            }
        CHECK(checked == state().slots && checked > kSlots * kLayers);   // also seeded from file
        CHECK(live.change_peer(1, false, -1).ok() && !live.refill_peers());
        CHECK(live.locate(0, hot).pinned && !live.peer_for(0) && !live.share_for(0));
        // A drained start with no link probe sends one real blob before pricing the next slice.
        spec.gpus.cards[1].h2d = 0;
        core::ExpertTier cold(spec);
        core::LoadPlan cold_start;
        CHECK(cold.open({}, h_rows, cold_start, err) && loader.run(cold_start, err) && cold.attach(err));
        CHECK(!cold.peer_share() && cold.change_peer(1, true, -1).ok());
        CHECK(cold.refill_peers());
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!cold.peer_state().at(0).resident && std::chrono::steady_clock::now() < until)
            if (!cold.refill_peers()) break;
        CHECK(cold.peer_state().at(0).resident == 1 && cold.peer_state().at(0).filling);
        CHECK(cold.change_peer(1, false, -1).ok() && !cold.refill_peers());
        cudaFreeHost(h_rows);
    }
    // Prompt chunk file-miss admission into the pinned RAM tier: zero-copy O_DIRECT sub-page alignment, deferred
    // publication until FileReads::wait() succeeds, protection of same-chunk routed RAM hits, and frequency protection
    // of multi-use decode RAM slots against one-off prompt noise.
    {
        constexpr uint64_t base = 256;
        const uint64_t bytes = blob + 256;
        const auto source = [&](int e) { return data.data() + base + e * bytes; };
        constexpr size_t page = platform::DirectFile::alignment();
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = 1;
        spec.n_expert = kExperts;
        spec.top_k = 2;
        spec.n_embd = spec.n_ff = kDim;
        spec.layers = {{kQ4K, kQ4K, 0, bytes, 0.f}};
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, base, kExperts * bytes);
        spec.diag_tier_ram = spec.diag_tier_vram = kSlots;
        core::ExpertTier tier(spec);
        core::LoadPlan plan;
        core::Loader loader;
        std::string err;
        CHECK(tier.open({}, nullptr, plan, err) && loader.run(plan, err) && tier.attach(err));
        core::FileReads prompt_reads;
        CHECK(prompt_reads.open(path, fd, err));
        // Protect all initial RAM experts except one cold 0-use slot (kSlots + kSlots - 1), and admit two file misses:
        // only the single unprotected 0-use RAM slot may yield in this chunk.
        std::vector<int> routed;
        for (int e = kSlots; e < 2 * kSlots - 1; ++e) routed.push_back(e);
        const int miss_a = 2 * kSlots, miss_b = 2 * kSlots + 1;
        routed.push_back(miss_a);
        routed.push_back(miss_b);
        tier.stamp_prompt_chunk(0, routed.data(), (int) routed.size());
        core::ExpertTier::PromptAdmit adm_a, adm_b;
        uint8_t* dst_a = tier.admit_prompt_miss(0, miss_a, adm_a);
        CHECK(dst_a != nullptr && adm_a.place >= 0);
        if (!dst_a) return 1;
        CHECK((uintptr_t) dst_a % page == (base + (uint64_t) miss_a * bytes) % page);
        CHECK(!tier.locate(0, miss_a).pinned);   // never expose an unconfirmed O_DIRECT buffer
        CHECK(tier.admit_prompt_miss(0, miss_b, adm_b) == nullptr && adm_b.place < 0);   // protected chunk hits keep their places
        for (int e = kSlots; e < 2 * kSlots - 1; ++e) CHECK(tier.locate(0, e).pinned != nullptr);
        prompt_reads.start({{base + (uint64_t) miss_a * bytes, bytes, dst_a, /*padded=*/true}});
        CHECK(prompt_reads.wait(err));
        tier.finish_prompt_admit(&adm_a, 1, /*ok=*/true);
        CHECK(tier.locate(0, miss_a).pinned == dst_a);
        CHECK(std::memcmp(dst_a, source(miss_a), bytes) == 0);
        // Warm every resident RAM expert to 3 uses: a 1-use prompt tail miss must not evict any 3-use RAM expert,
        // whereas a recurring multi-turn file miss (4 prompt chunks) earns the oldest 3-use slot.
        std::vector<int> all_ram;
        for (int e = 0; e < kExperts; ++e)
            if (tier.locate(0, e).pinned) all_ram.push_back(e);
        CHECK((int) all_ram.size() == kSlots);
        for (int pass = 0; pass < 3; ++pass) tier.stamp_prompt_chunk(0, all_ram.data(), (int) all_ram.size());
        tier.stamp_prompt_chunk(0, &miss_b, 1);
        CHECK(tier.admit_prompt_miss(0, miss_b, adm_b) == nullptr);
        for (int pass = 0; pass < 3; ++pass) tier.stamp_prompt_chunk(0, &miss_b, 1);
        uint8_t* dst_b = tier.admit_prompt_miss(0, miss_b, adm_b);
        CHECK(dst_b != nullptr && adm_b.place >= 0);
        if (!dst_b) return 1;
        prompt_reads.start({{base + (uint64_t) miss_b * bytes, bytes, dst_b, /*padded=*/true}});
        CHECK(prompt_reads.wait(err));
        tier.finish_prompt_admit(&adm_b, 1, /*ok=*/true);
        CHECK(tier.locate(0, miss_b).pinned == dst_b);
        CHECK(std::memcmp(dst_b, source(miss_b), bytes) == 0);
        // Multi-turn empirical route-share protection (`observed_`): a heavily-routed text working set in RAM survives
        // 120 decode sweeps (which decay `looks_` back to 0) against a transient visual/noise burst on file misses,
        // while an unrouted 0-observed RAM slot yields immediately and a genuinely hotter file miss displaces a colder
        // observed RAM slot even when that colder slot has recent `looks_`.
        {
            core::ExpertTier multi(spec);
            core::LoadPlan mp;
            CHECK(multi.open({}, nullptr, mp, err) && loader.run(mp, err) && multi.attach(err));
            std::vector<int> ram_slots;
            for (int e = 0; e < kExperts; ++e)
                if (multi.locate(0, e).pinned) ram_slots.push_back(e);
            CHECK((int) ram_slots.size() == kSlots);
            const int unused_ram = ram_slots.back();
            const int cold_ram = ram_slots[ram_slots.size() - 2];
            // 500 tokens x top-2 routes across the hot text RAM working set (all RAM slots except `unused_ram` and `cold_ram`).
            std::vector<int32_t> prompt_ids;
            std::vector<int> stamped;
            for (size_t i = 0; i + 2 < ram_slots.size(); ++i) stamped.push_back(ram_slots[i]);
            for (int t = 0; t < 500; ++t) {
                prompt_ids.push_back(stamped[(size_t) t % stamped.size()]);
                prompt_ids.push_back(stamped[(size_t) (t + 1) % stamped.size()]);
            }
            // Give `cold_ram` only 4 routes total across the prompt.
            for (int t = 0; t < 2; ++t) {
                prompt_ids.push_back(cold_ram);
                prompt_ids.push_back(cold_ram);
            }
            stamped.push_back(cold_ram);
            multi.note_prompt_routes(0, prompt_ids.data(), (int) prompt_ids.size() / 2, 2);
            multi.stamp_prompt_chunk(0, stamped.data(), (int) stamped.size());
            // Simulate 120 decode windows on VRAM slot 0 so `looks_` on every RAM slot decays back to 0, then give
            // `cold_ram` 1 stray decode lookup (`looks_ == 1`, `observed_ == 5`).
            for (int w = 0; w < 120; ++w) multi.begin_token(1);
            {
                multi.begin_token(1);
                const int32_t stray[2] = {cold_ram, 0};
                core::ExpertTier::Lookup lk;
                CHECK(multi.lookup(0, stray, 2, lk, err));
            }
            // Transient 2-token screenshot burst on two file misses (`vis_a`, `vis_b`, 2 routes each):
            // `vis_a` claims the single `0`-observed `unused_ram` slot, while `vis_b` (2 routes) is blocked from
            // evicting `cold_ram` (5 routes) and every hot text RAM slot (~100+ routes).
            const int vis_a = 2 * kSlots, vis_b = 2 * kSlots + 1, hot_code = 2 * kSlots + 2;
            const int32_t vis_ids[4] = {vis_a, vis_b, vis_a, vis_b};
            const int vis_used[2] = {vis_a, vis_b};
            multi.note_prompt_routes(0, vis_ids, 2, 2);
            multi.stamp_prompt_chunk(0, vis_used, 2);
            core::ExpertTier::PromptAdmit adm_va, adm_vb, adm_hc;
            uint8_t* dst_va = multi.admit_prompt_miss(0, vis_a, adm_va);
            CHECK(dst_va != nullptr && !multi.locate(0, unused_ram).pinned);
            if (!dst_va) return 1;
            prompt_reads.start({{base + (uint64_t) vis_a * bytes, bytes, dst_va, /*padded=*/true}});
            CHECK(prompt_reads.wait(err));
            multi.finish_prompt_admit(&adm_va, 1, /*ok=*/true);
            CHECK(multi.locate(0, vis_a).pinned == dst_va);
            CHECK(multi.admit_prompt_miss(0, vis_b, adm_vb) == nullptr);   // hot text working set + 5-route cold_ram stay intact
            for (size_t i = 0; i + 1 < ram_slots.size(); ++i) CHECK(multi.locate(0, ram_slots[i]).pinned != nullptr);
            // A genuinely hotter code file miss (20 routes > `vis_a`'s 2 routes and `cold_ram`'s 5 routes) evicts `vis_a`
            // first, and a second 20-route code miss evicts `cold_ram` despite `cold_ram`'s non-zero `looks_`.
            std::vector<int32_t> code_ids;
            const int hot_code2 = 2 * kSlots + 3;
            for (int t = 0; t < 20; ++t) {
                code_ids.push_back(hot_code);
                code_ids.push_back(hot_code2);
            }
            const int code_used[2] = {hot_code, hot_code2};
            multi.note_prompt_routes(0, code_ids.data(), 20, 2);
            multi.stamp_prompt_chunk(0, code_used, 2);
            uint8_t* dst_hc1 = multi.admit_prompt_miss(0, hot_code, adm_hc);
            CHECK(dst_hc1 != nullptr && !multi.locate(0, vis_a).pinned);
            if (!dst_hc1) return 1;
            prompt_reads.start({{base + (uint64_t) hot_code * bytes, bytes, dst_hc1, /*padded=*/true}});
            CHECK(prompt_reads.wait(err));
            multi.finish_prompt_admit(&adm_hc, 1, /*ok=*/true);
            core::ExpertTier::PromptAdmit adm_hc2;
            uint8_t* dst_hc2 = multi.admit_prompt_miss(0, hot_code2, adm_hc2);
            CHECK(dst_hc2 != nullptr && !multi.locate(0, cold_ram).pinned);
            if (!dst_hc2) return 1;
            prompt_reads.start({{base + (uint64_t) hot_code2 * bytes, bytes, dst_hc2, /*padded=*/true}});
            CHECK(prompt_reads.wait(err));
            multi.finish_prompt_admit(&adm_hc2, 1, /*ok=*/true);
            CHECK(multi.locate(0, hot_code).pinned == dst_hc1 && multi.locate(0, hot_code2).pinned == dst_hc2);
            for (size_t i = 0; i + 2 < ram_slots.size(); ++i) CHECK(multi.locate(0, ram_slots[i]).pinned != nullptr);
        }
        std::printf("expert_tier_test: prompt file-miss zero-copy RAM admission and multi-use victim protection hold\n");
    }
    if (n_dev >= 2) {
        // Copies in a segmented main arena, exclusive peer homes. Drive
        // actual slot exchanges with a sharp change in routed demand.
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "cross-layer";
        spec.fetch_scratch = 1;
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 2;
        spec.n_embd = spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = kExperts;
        spec.lend_segment = 2ull << 20;
        spec.decode_rows = true;
        spec.reproducible = true;
        spec.gpus.mode = basalt::program::GpuMode::Peer;
        spec.gpus.cards.resize(2);
        spec.gpus.cards[0].device = 0;
        const double memory = core::device_rates(0).mem_bytes;
        spec.gpus.cards[0].h2d = memory / 12;
        spec.gpus.cards[1].device = 1;
        spec.gpus.cards[1].h2d = memory / 48;
        size_t free = 0, total = 0;
        cudaSetDevice(1);
        CHECK(core::gpu_mem_info(&free, &total) == cudaSuccess);
        spec.peer_reserve_mib = (int) (free >> 20) - 8;
        cudaSetDevice(0);
        float* rows = nullptr;
        CHECK(cudaHostAlloc((void**) &rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::ExpertTier tier(spec);
        core::ExpertTier::Reserve r;
        core::LoadPlan plan;
        core::Loader loader;
        std::string err;
        CHECK(core::gpu_mem_info(&free, &total) == cudaSuccess);
        r.copies = r.homes = free - (16 * kLayers + 1) * ((blob + 255) / 256 * 256);
        r.beside_homes = free;
        if (!tier.open(r, rows, plan, err) || !loader.run(plan, err) || !tier.attach(err)) {
            std::fprintf(stderr, "cross-layer: %s\n", err.c_str());
            return 1;
        }
        const int64_t base = tier.slots();
        const auto verify = [&]() {
            tier.settle();
            std::vector<int> counts(2 * kLayers);
            std::vector<uint8_t> back(blob);
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const auto src = tier.locate(l, e);
                    const auto* ptr = src.dev ? src.dev : src.peer;
                    const auto* bytes = data.data() + (l * kExperts + e) * blob;
                    if (ptr) {
                        ++counts[l + (src.dev ? 0 : kLayers)];
                        CHECK(cudaMemcpy(back.data(), ptr, blob, cudaMemcpyDefault) == cudaSuccess);
                        CHECK(std::memcmp(back.data(), bytes, blob) == 0);
                    } else if (src.pinned) CHECK(std::memcmp(src.pinned, bytes, blob) == 0);
                }
            return counts;
        };
        const auto before = verify();
        for (int l = 0; l < kLayers; ++l) {
            int first = -1;
            for (int e = 0; e < kExperts; ++e) {
                const auto src = tier.locate(l, e);
                if (src.peer) CHECK(!tier.same_ram_span(l, e, e));
                if (!src.pinned) continue;
                if (first < 0) first = e;
                CHECK(tier.same_ram_span(l, first, e));
            }
            CHECK(first >= 0);
            std::vector<int32_t> prompt;
            for (int i = 0; i < 256; ++i) {
                prompt.push_back(l == 2 ? kExperts - 2 : 0);
                prompt.push_back(l == 1 ? 1 : kExperts - 1);
            }
            tier.note_prompt_routes(l, prompt.data(), 256, 2);
        }
        tier.finish_prompt();
        constexpr int rows_per_window = 8;
        tier.begin_token(rows_per_window);
        for (int l = 0; l < kLayers; ++l) {
            core::ExpertTier::Lookup lk;
            if (l == 1) {
                // One distinct pair per row gives real GPU cover.
                int32_t hits[2 * rows_per_window];
                for (int i = 0; i < 2 * rows_per_window; ++i) hits[i] = i;
                CHECK(tier.lookup(l, hits, 2 * rows_per_window, lk, err));
                continue;
            }
            const int32_t ids[] = {l == 2 ? kExperts - 2 : 0, kExperts - 1};
            CHECK(tier.lookup(l, ids, 2, lk, err));
            CHECK(lk.host[1]);
            if (l == 2) {
                // Charge a scratch fetch on the main link, leaving the
                // second admission to the independent peer link.
                CHECK(tier.fetch(l, lk) == 1);
                tier.await_fetch(nullptr);
                tier.release_fetch(nullptr);
            }
        }
        tier.settle();
        tier.begin_token(rows_per_window);
        const auto moved = verify();
        for (int d : {0, kLayers}) {
            CHECK(moved[d] + moved[d + 1] + moved[d + 2] == before[d] + before[d + 1] + before[d + 2]);
            CHECK(moved[d] > before[d] || moved[d + 2] > before[d + 2]);
        }
        std::printf("cross-layer: main %d/%d/%d -> %d/%d/%d, peer %d/%d/%d -> %d/%d/%d\n",
                    before[0], before[1], before[2], moved[0], moved[1], moved[2],
                    before[3], before[4], before[5], moved[3], moved[4], moved[5]);
        CHECK(core::gpu_mem_info(&free, &total) == cudaSuccess);
        CHECK(tier.lend(free - tier.free_floor() + base * blob / 2));
        CHECK(tier.slots() > 0 && tier.slots() < base);
        verify();
        CHECK(tier.reclaim(err, true) && tier.slots() == base);
        verify();
        tier.grow_decode();
        CHECK(tier.slots() > base);
        // The first bus copy after growth uses a vacancy directly.
        int32_t candidates[2];
        int n = 0;
        for (int e = 0; e < kExperts && n < 2; ++e)
            if (tier.locate(0, e).pinned) candidates[n++] = e;
        if (n != 2) return 1;
        core::ExpertTier::Lookup lk;
        CHECK(tier.lookup(0, candidates, 2, lk, err) && tier.fetch(0, lk) == 1);
        tier.await_fetch(nullptr);
        tier.release_fetch(nullptr);
        tier.settle();
        const int chosen = lk.dev[0] ? 0 : 1;
        CHECK(lk.dev[chosen] && tier.locate(0, candidates[chosen]).dev == lk.dev[chosen]);
        tier.finish_prompt();
        verify();
        CHECK(tier.release_row());
        verify();
        CHECK(tier.change_peer(1, false, -1).ok() && !tier.peer());
        verify();
        CHECK(tier.change_peer(1, true, -1).ok());
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (tier.refill_peers() && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
        const auto state = tier.peer_state().at(0);
        CHECK(state.active && state.resident && !state.filling);
        const auto final = verify();
        CHECK((size_t) (final[3] + final[4] + final[5]) == state.resident);
        CHECK(tier.change_peer(1, false, -1).ok());
        cudaFreeHost(rows);
    }
    platform::close_fd(fd);
    std::printf("expert_tier_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
