// src/models/deepseek41/prefill_plan_test.cpp - the prompt chunk choice and the cache give-back rule (host only).
#include "models/deepseek41/prefill_plan.hpp"

#include <cstdio>

using namespace basalt::models::deepseek41::prefillp;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

int main() {
    constexpr uint64_t GiB = 1ull << 30;
    // a read's rows left short: nothing from one window before its stop on reads one, at the last layer either
    {
        constexpr int kLayers = 40, kSkip = 20, kWin = 128;
        constexpr int64_t kStop = 100000;
        const int64_t cut = far_below(kStop, kLayers, kSkip, kWin);
        const int64_t whole = whole_from(kStop, kWin);
        CHECK(cut == kStop - 2668);
        // the last layer's input is wrong below this; a token at `whole` reads its window from whole - (kWin - 1)
        CHECK(whole - (kWin - 1) >= cut + (kLayers - 1 - kSkip) * (kWin - 1));
        CHECK(whole_from(50, kWin) == 0);
        // saves and resumes: at the stop and past it, not inside the part
        CHECK(may_save(kStop, whole) && may_save(kStop + 7, whole) && may_save(whole, whole));
        CHECK(!may_save(whole - 1, whole) && !may_save(cut, whole) && !may_save(cut - 1, whole));
        CHECK(may_resume(kStop, kStop, whole) && may_resume(whole, kStop, whole));
        CHECK(!may_resume(whole - 1, kStop, whole) && !may_resume(cut, kStop, whole) && !may_resume(1, kStop, whole));
        // forward through the part, and a new sequence, need nothing behind them
        CHECK(may_resume(cut, cut, whole) && may_resume(0, kStop, whole));
    }
    Dims d;
    d.n_embd = 5120; d.n_used = 6; d.n_expert = 256; d.n_ff_exp = 2304; d.engram_cols = 8 * 256;
    d.expert_blob_bytes = 6ull << 20;
    d.share_rows = kShareRows;
    Layer tier;
    tier.vram = 40;
    tier.peer = 16;
    tier.file = 100;
    tier.ram = 100;
    tier.blob = (double) d.expert_blob_bytes;
    tier.memory = 600e9;
    tier.disk = 3.5e9;
    tier.cpu = 18e9;
    tier.gpu = basalt::prefill::share_rates(13e9, 200e9, 1.5e9, 60e9, d.n_embd, d.n_ff_exp);
    tier.file_mass = 0.01;
    tier.ram_mass = 0.25;
    tier.peer_mass = 0.05;
    d.layers.push_back(tier);

    {
        Dims m = d;
        m.n_expert = 384;
        constexpr int W = 8;
        Layer local = tier;
        local.vram = 384;
        local.peer = local.ram = local.file = 0;
        local.peer_mass = local.ram_mass = local.file_mass = 0;
        local.blob = 12443904;
        m.layers.assign(40, local);
        const auto gpu = prompt_times(m, 2 * W + 1, W, 0, 0);
        CHECK(!gpu.prefer_step());
        for (auto& l : m.layers) l.gpu.link0 = l.disk = 0;
        CHECK(gpu.chunk == prompt_times(m, 2 * W + 1, W, 0, 0).chunk);

        // A warmed four-tier conversation, with the file accounting for less
        // than one percent of routes. Prices are seconds, including H2D restore.
        Layer hybrid = tier;
        hybrid.vram = 41;
        hybrid.peer = 14;
        hybrid.ram = 201;
        hybrid.file = 128;
        hybrid.blob = local.blob;
        hybrid.file_mass = 0.009;
        hybrid.peer_mass = 0.055;
        hybrid.ram_mass = 0.178 - hybrid.file_mass + 0.068;   // CPU and fetched misses
        // The observed wide-window split gives the bus 38% of RAM misses.
        hybrid.cpu = (hybrid.gpu.link0 + hybrid.gpu.link1) * (1 - 0.38) / 0.38;
        m.layers.assign(40, hybrid);
        const double restore = 4 * 40 * hybrid.blob / hybrid.gpu.link0;
        for (int n : {114, 185, 240, 350, 480, 780}) {
            const auto time = prompt_times(m, n, W, 0.12, restore);
            std::printf("prompt %d: steps %.3f s, chunk %.3f s\n", n, time.step, time.chunk);
            CHECK(std::abs(time.step - ((n + W - 1) / W) * 0.12) < 1e-10);
            if (n <= 240) CHECK(time.prefer_step());
            if (n >= 480) CHECK(!time.prefer_step());
            CHECK(std::abs(time.chunk - prompt_times(m, n, W, 0, 0).chunk - restore) < 1e-10);
        }
        // A live chunk boundary before the first decode. The file accounts for
        // 9 of 1000 routes although a third of the experts live there.
        Layer tail = hybrid;
        tail.vram -= 22;
        tail.ram += 22;
        PromptRoutes routes;
        CHECK(!routes.apply(tail, 22));
        routes.main = 259;
        routes.peer = 55;
        routes.file = 9;
        routes.pinned.assign(tail.ram, 0);
        std::fill_n(routes.pinned.end() - 22, 22, 20);
        for (int j = 0; j < 237; ++j) ++routes.pinned[j % (tail.ram - 22)];
        CHECK(routes.apply(tail, 22));
        CHECK(tail.file_mass == hybrid.file_mass && tail.reopening_mass == 0.44);
        Dims active = m;
        active.layers.assign(40, tail);
        for (int n : {97, 114}) {
            CHECK(!prompt_cost(active, n).stream());
            CHECK(prompt_times(active, n, W, 0, 0).prefer_step());
            CHECK(std::abs(step_window_seconds(active, W, n) - step_window_seconds(m, W, n)) < 1e-10);
        }
        const auto initial = prompt_times(m, 114, W, 0, restore);
        std::printf("initial steps %.3f s, chunk %.3f s\n", initial.step, initial.chunk);
        CHECK(initial.prefer_step());
        Dims slower = m;
        for (auto& l : slower.layers) l.cpu = tier.cpu;
        CHECK(!prompt_times(slower, 114, W, 0, restore).prefer_step());
        CHECK(!prompt_times(m, 185, 1, 0.12, restore).prefer_step());
        CHECK(prompt_times(m, 480, W, 0.05, restore).prefer_step());
        // Sub-window spans (e.g. 2-token post-image checkpoint suffixes) scale a measured
        // full-window time down to their partial window width instead of opening PrefillFfn.
        CHECK(prompt_times(m, 2, W, 0.242, restore).prefer_step());

        // Skewed per-expert cold-tail incidence + far_below split layer token spans:
        // medium turns (642, 921, or 2865 with 197 past layer 20) select routed instead
        // of reading all 137 file experts per layer via routed_ahead, while wide chunks stream.
        Layer skewed = hybrid;
        skewed.vram = 13;
        skewed.peer = 14;
        skewed.ram = 220;
        skewed.file = 137;
        skewed.vram_p.assign(13, 8.0 * 0.52 / 13.0);
        skewed.peer_mass = 0.09;
        skewed.ram_mass = 0.36;
        skewed.ram_p.assign(220, 8.0 * 0.36 / 220.0);
        skewed.file_mass = 0.03;
        skewed.file_p.assign(137, 0.0001);
        for (int e = 0; e < 35; ++e) skewed.file_p[(size_t) e] = 8.0 * 0.029 / 35.0;
        Dims sk = m;
        sk.n_used = 8;
        sk.layers.assign(40, skewed);
        CHECK(!prompt_cost(sk, 642).stream());
        CHECK(!prompt_cost(sk, 921).stream());
        std::vector<int> split_2865(40, 2865);
        for (int il = 20; il < 40; ++il) split_2865[(size_t) il] = 197;
        CHECK(!prompt_cost(sk, split_2865.data(), 0, 40).stream());
        CHECK(prompt_cost(sk, 16384).stream());
    }

    CHECK(per_token_bytes(d) > 0 && fixed_bytes(d, 1024) > 0);
    CHECK(workspace_bytes(d, 8192) - workspace_bytes(d, 4096) == per_token_bytes(d) * 4096);
    // a short chunk's launches hold its rows only; the long ones are capped
    CHECK(stage_rows(6, 256) == 256 * 6 && stage_rows(6, 1024) == kShortChunk * 6);
    CHECK(stage_rows(6, 2048) == 2048 * 6 && stage_rows(6, 16384) == kStageRows);
    CHECK(stage_rows(6, kWideChunk) == kWideChunk);
    CHECK(fixed_bytes(d, 1024) < fixed_bytes(d, 4096));

    constexpr int kLong = 1 << 20;   // tokens of a prompt longer than any chunk
    // plenty of memory: the full chunk
    Fit f = plan_chunk(d, 24 * GiB, kMargin, kLong);
    CHECK(f.chunk == kMaxChunk && f.error.empty());
    // less memory: a smaller power-of-two fraction whose workspaces, staged groups and margin fit
    const uint64_t w4096 = chunk_bytes(d, 4096, kLong) + kMargin;
    f = plan_chunk(d, w4096, kMargin, kLong);
    CHECK(f.chunk == 4096);
    f = plan_chunk(d, w4096 - 1, kMargin, kLong);
    CHECK(f.chunk == 2048);
    // never below the least chunk, with a message naming the memory
    f = plan_chunk(d, 1 * GiB, kMargin, kLong);
    CHECK(f.chunk == 0 && f.error.find("not enough free device memory") != std::string::npos);
    f = plan_chunk(d, 0, 0, kLong);
    CHECK(f.chunk == 0 && !f.error.empty());
    // an explicit range
    f = plan_chunk(d, 24 * GiB, kMargin, kLong, 1024, 512);
    CHECK(f.chunk == 1024);
    // a prompt a smaller chunk holds takes that one
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 33).chunk == kMinChunk);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 554).chunk == 1024);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2).chunk == kMaxChunk / 2);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2 + 1).chunk == kMaxChunk);
    // Reading the cold tail in full loses to overlapped selective reads, until
    // routes saturate the file tier. A slower SSD increases the cost of over-reading.
    CHECK(!prompt_cost(d, 554).stream());
    CHECK(chunk_bytes(d, 1024, 554) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 1024, 5000) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 16384, 20000) == workspace_bytes(d, 16384) + ahead_bytes(d));
    Dims sparse = d;
    sparse.layers.front().file_mass = 0.001;
    CHECK(prompt_cost(sparse, 8192).stream());
    sparse.layers.front().disk /= 4;
    CHECK(!prompt_cost(sparse, 8192).stream());
    CHECK(distinct(0, 0, 100) == 0 && distinct(1, 1, 1) == 1);
    Dims no_cpu = d;
    no_cpu.share_rows = 0;
    CHECK(prompt_cost(no_cpu, kShareRows + 1).routed == prompt_cost(d, kShareRows + 1).routed);
    CHECK(prompt_cost(no_cpu, 128).routed >= prompt_cost(d, 128).routed);
    CHECK(plan_chunk(d, workspace_bytes(d, 16384) + kMargin, kMargin, kLong).chunk < 16384);
    // the batched attention is a prompt workspace: it counts in every chunk, so the room a tier leaves beside a short
    // read (the short chunk's workspaces and kShortMargin) holds it, and a chunk is never planned without it
    {
        Dims a = d;
        a.attn_fixed_bytes = 600ull << 20;
        a.attn_token_bytes = 10272;
        CHECK(workspace_bytes(a, kShortChunk) ==
              workspace_bytes(d, kShortChunk) + a.attn_fixed_bytes + a.attn_token_bytes * kShortChunk);
        CHECK(workspace_bytes(a, 8192) - workspace_bytes(a, 4096) == per_token_bytes(a) * 4096);
        CHECK(plan_chunk(a, workspace_bytes(a, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk == kShortChunk);
        CHECK(plan_chunk(a, workspace_bytes(d, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk < kShortChunk);
    }

    // The wider main-card path holds every row even if all tokens choose one expert.
    CHECK(stage_rows(6, 51235) >= 51235);
    CHECK(single_chunk_cap(kWideChunk) == 0);
    CHECK(single_chunk_cap(51235) == 51456);
    CHECK(single_chunk_cap(kSingleChunkMax) >= kSingleChunkMax);
    CHECK(single_chunk_cap(kSingleChunkMax + 1) == 0);
    // Start-time/default planning remains 16K; only an explicit wide request can take 32K.
    const uint64_t wide_room = chunk_bytes(d, kWideChunk, kLong) + kMargin;
    CHECK(plan_chunk(d, wide_room, kMargin, kLong).chunk == kMaxChunk);
    CHECK(plan_chunk(d, wide_room, kMargin, kLong, kWideChunk).chunk == kWideChunk);
    CHECK(plan_chunk(d, wide_room - 1, kMargin, kLong, kWideChunk).chunk == kMaxChunk);
    CHECK(plan_chunk(d, wide_room, kShortMargin, kShortChunk, kWideChunk).chunk == kShortChunk);

    // a long read in the fewest passes the memory allows, evenly split
    {
        constexpr int kPrompt = 51235;
        // plenty of memory: one pass up to the wide chunk, two even ones past it
        Fit e = plan_even_chunk(d, 1024 * GiB, kMargin, 20000);
        CHECK(e.chunk == 20224 && e.error.empty());
        e = plan_even_chunk(d, 1024 * GiB, kMargin, kPrompt);
        CHECK(e.chunk == even_cap(kPrompt, 2) && e.chunk == 25856);
        // the memory of a 22,016-token chunk: three even passes, where the 16K planning took three full and a remainder
        const uint64_t room = chunk_bytes(d, 22016, kPrompt) + kMargin;
        e = plan_even_chunk(d, room, kMargin, kPrompt);
        CHECK(e.chunk == 17152 && chunk_bytes(d, e.chunk, kPrompt) + kMargin <= room);
        CHECK(plan_chunk(d, room, kMargin, kPrompt).chunk == kMaxChunk);
        // a second card's prompt share bounds it at kMaxChunk: four even passes
        e = plan_even_chunk(d, 1024 * GiB, kMargin, kPrompt, kMaxChunk);
        CHECK(e.chunk == even_cap(kPrompt, 4) && e.chunk == 13056);
        // nothing fits: the message names the memory
        e = plan_even_chunk(d, 1 * GiB, kMargin, kPrompt);
        CHECK(e.chunk == 0 && e.error.find("not enough free device memory") != std::string::npos);
        // a short prompt takes its own size, rounded to the step
        CHECK(plan_even_chunk(d, 24 * GiB, kMargin, 33).chunk == kMinChunk);
        CHECK(plan_even_chunk(d, 24 * GiB, kMargin, 554).chunk == 768);
        // one pass more when the planned workspaces did not fit after all, down to nothing
        CHECK(next_even_cap(kPrompt, 17152) == even_cap(kPrompt, 4));
        CHECK(next_even_cap(300, 512) == 256 && next_even_cap(200, 256) == 0);
        // every capacity is a multiple of the step and holds its share
        for (int t : {257, 4096, 16385, 32769, kPrompt, 100000})
            for (int p = 1; p <= 8; ++p) {
                const int c = even_cap(t, p);
                CHECK(c % kCapStep == 0 && (int64_t) c * p >= t);
            }
    }

    // give-back: a short context keeps what it has; a long one drops to the kept positions
    const std::vector<int> ratios = {2, 2, 2, 1};
    CHECK(keep_positions(1000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == 1000);
    CHECK(keep_positions(kKeepPositions, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(kKeepPositions + 4096, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions + 4096);   // too little to free
    CHECK(keep_positions(700000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(1048576, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);

    // Engram layer ordering: picture rows skip Engram completely (nothing staged or timed); text rows sort & filter by n_run
    {
        const std::vector<int> layers = {15, 1, -1, 25};
        CHECK(engram_layer_order(layers, 40, /*picture_rows=*/true).empty());
        CHECK(engram_layer_order(layers, 40, /*picture_rows=*/false) == (std::vector<size_t>{1, 0, 3}));
        CHECK(engram_layer_order(layers, 21, /*picture_rows=*/false) == (std::vector<size_t>{1, 0}));
        CHECK(engram_layer_order(layers, 10, /*picture_rows=*/false) == (std::vector<size_t>{1}));
        CHECK(engram_layer_order(layers, 1, /*picture_rows=*/false).empty());
        CHECK(engram_layer_order({}, 40, /*picture_rows=*/false).empty());
    }

    if (g_fail) return 1;
    std::printf("prefill_plan_test: ok\n");
    return 0;
}
