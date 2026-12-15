#include "basalt/core/vmm.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/decode/kv_host_arena.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "models/qwen4exp/serve/resource_planner.hpp"

#include <cmath>
#include <numeric>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::models::qwen4exp::serve;
using namespace basalt::core;

int main(int argc, char** argv) {
    // All times are milliseconds per window or per miss. Fixed bus load moves the intersection toward the CPU.
    for (double other_ms : {0.0, 10.0, 30.0}) {
        const double f = equilibrium_pcie_fraction(20, 2.0, 3.0, other_ms);
        if (std::abs((20.0 * f * 3.0 + other_ms) - 20.0 * (1.0 - f) * 2.0) > 1e-12) return 1;
    }
    if (equilibrium_pcie_fraction(0, 2, 3, 10) != 0 ||
        equilibrium_pcie_fraction(20, 2, 3, 45) != 0 ||
        !gdn_promotion_pays(4, 1, 24, 2, 9) || gdn_promotion_pays(4, 3, 12, 2, 9) ||
        gdn_cover_ms(90, 60, 25, 10) != 55 || gdn_cover_ms(40, 30, 60, 5) != 0 ||
        gdn_cover_ms(120, 10, 25, 20) != 10 ||
        gdn_exposed_ms(8, 24, 40) != 0 || gdn_exposed_ms(8, 24, 28) != 4 ||
        gdn_exposed_ms(8, 24, 20) != 8 || gdn_promotion_pays(0, 1, 24, 1, 0) ||
        !gdn_promotion_pays(0, 1, 4, 1, 9, 200) || gdn_promotion_pays(0, 1, 4, 1, 9, 12) ||
        !draft_pays(24, 8, 1, 2) || draft_pays(24, 8, 5, 2)) return 1;

    // A staged expert still costs the pool the share of its own time that its copy displaces. The bus then carries
    // more for both to finish together, and nothing once a copy saves the pool no time. The device's own work
    // ahead of the join counts as bus time.
    {
        const double f = equilibrium_pcie_fraction(20, 2.0, 3.0, 0.0, 0.5);
        const double pool = 20.0 * (1.0 - f) * 2.0 + 20.0 * f * 2.0 * 0.5;
        if (std::abs(f - 0.5) > 1e-12 || std::abs(20.0 * f * 3.0 - pool) > 1e-12 ||
            equilibrium_pcie_fraction(20, 2, 3, 0, 1.0) != 0 || equilibrium_pcie_fraction(20, 2, 3, 0, 4.0) != 0 ||
            std::abs(equilibrium_pcie_fraction(20, 2, 3, 10, 0) - 0.3) > 1e-12) return 1;
    }
    {   // A window of little work moves a rate little.
        WindowRate rate;
        rate.add(70.0, 550.0);
        rate.add(0.0, 5.0);
        rate.add(5.0, 0.0);
        if (std::abs(rate.per_unit() - 70.0 / 550.0) > 1e-12) return 1;
        rate.add(7.0, 9.0);
        if (std::abs(rate.per_unit() - 77.0 / 559.0) > 1e-12 || rate.per_unit() > 0.14) return 1;
    }
    {   // The pool's loss per staged expert over all windows, by their staged work, at the lower end of its spread.
        StagedLoss loss;
        if (loss.measured() || loss.share() != 0.0) return 1;
        for (int j = 0; j < 20; ++j) loss.observe(82.0 + j % 3, 800, 60, 276, 0.0842);
        const double steady = loss.share();
        if (!loss.measured() || steady < 0.6 || steady > loss.mean() || loss.mean() > 0.7) return 1;
        // One disturbed window widens the spread: the share falls and staging goes on.
        loss.observe(126.6, 833, 67.2, 307, 0.0842);
        if (loss.mean() < 0.7 || loss.share() > steady || loss.share() < 0.5) return 1;
        StagedLoss early;
        early.observe(82.0, 800, 60, 276, 0.0842);
        early.observe(126.6, 833, 67.2, 307, 0.0842);
        if (early.mean() != 1.0 || early.share() != 0.0) return 1;
        // Copies that outlast the pool overlap it with their first part only.
        StagedLoss whole, part;
        whole.observe(50, 400, 40, 200, 0.1);
        part.observe(50, 400, 100, 400, 0.1);
        if (std::abs(whole.mean() - 0.5) > 1e-12 || std::abs(part.mean() - 0.5) > 1e-12) return 1;
    }
    if (round_windows(16, 12) != 2 || round_windows(12, 12) != 1 || round_windows(13, 12) != 2 ||
        round_windows(25, 12) != 3 || round_windows(1, 12) != 1 || round_windows(5, 0) != 1) return 1;
    {   // Device-planned windows are sampled first, then one host-planned window, in blocks of equal length.
        const auto run = [](WindowEvidence& ev, double device_ms, double host_ms, int rounds, int& device) {
            for (int j = 0; j < rounds; ++j) {
                const bool split = ev.split();
                device += split;
                // every other round a twelfth slower: a spread of some percent
                ev.observe(split, 16.0, (split ? device_ms : host_ms) * (j % 2 ? 1.0 : 13.0 / 12.0));
            }
        };
        WindowEvidence ev;
        int device = 0;
        run(ev, 128.0, 119.0, 4, device);
        // Two rounds each do not bear out a difference of some percent: the blocks double.
        if (device != 2 || ev.winner != -1 || !ev.split() || ev.block != 4) return 1;
        ev.observe(true, 16.0, 128.0);
        run(ev, 128.0, 119.0, 7, device);
        if (device != 5 || ev.winner != -1) return 1;
        // Six rounds each do. The faster kind runs for as many rounds as the decision took.
        if (ev.split() || ev.winner != 0 || ev.probe_period != 12) return 1;
        ev.observe(false, 16.0, 119.0);
        run(ev, 128.0, 119.0, 11, device);
        if (device != 5) return 1;
        // Then the other kind runs a short block again, and the span doubles when the same kind wins again.
        run(ev, 128.0, 119.0, 2, device);
        if (device != 7 || !ev.probing) return 1;
        if (ev.split() || ev.winner != 0 || ev.probe_period != 24 || ev.probing) return 1;
        // The other way round.
        WindowEvidence fast;
        device = 0;
        run(fast, 119.0, 128.0, 13, device);
        if (fast.winner != 1 || device != 7) return 1;
        // Equal rates stay sampled in turn, in ever longer blocks.
        WindowEvidence even;
        device = 0;
        run(even, 120.0, 120.0, 60, device);
        if (even.winner != -1 || even.block != 16 || device != 30) return 1;
    }

    if (draft_ring_budget(8, 8, 8) || draft_ring_budget(4, 8, 0) ||
        draft_ring_budget(8, 12, 6) != 4 || draft_ring_budget(4, 8, 2) != 2 ||
        rings_to_keep(6, 40, -1) != 6 || rings_to_keep(6, 40, 0) != 6 ||
        rings_to_keep(6, 40, 40) != 5 || rings_to_keep(6, 40, 41) != 4 ||
        rings_to_keep(6, 40, 300) != 0) return 1;

    // CLOCK grows to live demand in free extents and retains them across idle and smaller groups.
    const auto clock_bytes = [](int cells) -> uint64_t { return (cells - 8 + 3) / 4 * 64; };
    if (clock_free_target(8, 24, 256, clock_bytes) != 24 || clock_free_target(8, 24, 129, clock_bytes) != 16 ||
        clock_free_target(8, 24, 63, clock_bytes) != 8 || clock_free_target(8, 0, 0, clock_bytes) != 8 ||
        clock_free_target(8, 4, 512, clock_bytes) != 8) return 1;

    {   // Drafting is sampled first, then plain rounds; the faster kind wins once it stands out of the noise, and
        // both kinds are sampled again after as many rounds as the decision took, that span doubling while it holds.
        DraftEvidence ev;
        for (int j = 0; j < 2; ++j) {
            if (ev.choose(0.0) != DraftChoice::Draft) return 1;
            ev.observe(true, 30.0 + j, 20.0);   // ~1.5 tokens/ms with drafts
        }
        for (int j = 0; j < 2; ++j) {
            if (ev.choose(0.0) != DraftChoice::SamplePlain) return 1;
            ev.observe(false, 8.0 + j, 12.0);   // ~0.7 tokens/ms without
        }
        if (ev.choose(0.0) != DraftChoice::Draft || ev.probe_period != 4) return 1;
        // an expert tail that eats the drafts' gain turns the choice
        if (ev.choose(40.0) != DraftChoice::Plain) return 1;
        int plain = 0;
        DraftChoice c = DraftChoice::Plain;
        while ((c = ev.choose(40.0)) == DraftChoice::Plain) ++plain;
        if (c != DraftChoice::Draft || plain + 1 != 4 || ev.draft.rounds != 0 || ev.plain.rounds != 0) return 1;
        for (int j = 0; j < 2; ++j) ev.observe(true, 30.0 + j, 20.0), ev.observe(false, 8.0 + j, 12.0);
        plain = 0;
        while ((c = ev.choose(40.0)) == DraftChoice::Plain) ++plain;
        if (plain + 1 != 8) return 1;
        // rates within their noise keep both kinds sampled, the less certain first
        DraftEvidence close;
        for (double k : {10.0, 14.0}) close.observe(true, k, 10.0);
        for (double k : {11.0, 12.0}) close.observe(false, k, 10.0);
        if (close.choose(0.0) != DraftChoice::Draft || close.winner != -1) return 1;
        // A clear winner can slow to the other mode's rate. Even if the difference stays
        // within the noise, the next probe must still sample both modes again.
        for (bool draft_won : {false, true}) {
            DraftEvidence tied;
            for (int j = 0; j < 2; ++j) {
                tied.observe(true, draft_won ? 15 : 10, 10);
                tied.observe(false, draft_won ? 10 : 15, 10);
            }
            auto choice = tied.choose(0.0);
            if (choice != (draft_won ? DraftChoice::Draft : DraftChoice::Plain)) return 1;
            const int limit = tied.probe_period + 2;  // new probe starts with two drafted rounds
            for (int j = 0; j < limit && choice != DraftChoice::SamplePlain; ++j) {
                tied.observe(choice == DraftChoice::Draft, 10, 10);
                choice = tied.choose(0.0);
            }
            if (choice != DraftChoice::SamplePlain) return 1;
        }
        // a drift in the winner's own rounds turns the choice without waiting for the next sample
        DraftEvidence drift;
        for (int j = 0; j < 2; ++j) drift.observe(true, 30.0 + j, 20.0), drift.observe(false, 8.0 + j, 12.0);
        if (drift.choose(0.0) != DraftChoice::Draft) return 1;
        for (int j = 0; j < 40; ++j) drift.observe(true, 4.0 + (j % 2), 20.0);
        if (drift.choose(0.0) != DraftChoice::Plain) return 1;
    }

    // A six-row prompt tail can seed the next wide read even if the group has since served
    // single host rows. A full measurement replaces it and no shorter read can distort it.
    VerifyReadTiming reads[2];
    reads[0].observe(6, 51.0);
    reads[1].observe(1, 31.0);
    if (!verify_read_pays(35, 8, reads[0].window(8), {350, 0}) || reads[1].window(1) != 31.0) return 1;
    reads[0].observe(8, 60.0);
    reads[0].observe(6, 90.0);
    reads[0].observe(8, 70.0);
    if (reads[0].window(8) != 65.0) return 1;

    // A partial window pays for dense weights once, then only its own
    // rows. A host ring still needs a separate transfer for every row.
    VerifyReadTiming device_read;
    device_read.fixed_ms = 5;
    if (device_read.read_ms(4, 9, 50) != 25 || device_read.read_ms(13, 9, 50) != 75 ||
        device_read.read_ms(18, 9, 50) != 100 || reads[1].read_ms(4, 1, 31) != 124 ||
        device_read.read_ms(0, 9, 50) != 0 || device_read.read_ms(4, 0, 50) != 0) return 1;
    device_read.observe(4, 29);
    device_read.observe(9, 50);
    if (device_read.read_ms(13, 9, 50) != 79 || device_read.window(4) != 29 ||
        device_read.window(3) != 20) return 1;
    VerifyReadTiming warm;
    warm.observe(4, 72.0);
    warm.full_decode_ms = 38.0;
    if (warm.full_window(8) != 38.0 || warm.read_ms(4, 8, warm.full_window(8)) != 72.0 ||
        !verify_read_pays(48, 8, warm.full_window(8), {350, 0}, warm)) return 1;
    warm.observe(8, 52.0);
    if (warm.full_window(8) != 52.0 || warm.read_ms(12, 8, warm.full_window(8)) != 124.0) return 1;
    PrefillCost cached{970, 0.24, 10.0 / 512, 220};
    cached.copy_ms = 64;
    for (int rows : {4, 38, 40, 128, 150, 180, 198})
        if (!verify_read_pays(rows, 9, 50, cached, device_read)) return 1;
    for (int rows : {1200, 2048, 18000})
        if (verify_read_pays(rows, 9, 50, cached, device_read)) return 1;
    if (!verify_read_pays(4, 1, 31, cached, reads[1]) || verify_read_pays(128, 1, 31, cached, reads[1]) ||
        !verify_read_pays(4, 9, 50, {0, 0, 0, 29}, device_read) ||
        verify_read_pays(4, 9, 50, {0, 0, 0, 28}, device_read)) return 1;
    cached.copy_ms = 0;
    if (cached.ms(0) != cached.floor_ms || cached.ms(1) < cached.floor_ms ||
        std::abs(cached.ms(4) - cached.floor_ms - cached.sweep_ms * cached.fraction(4) - 4 * cached.token_ms) > 1e-9)
        return 1;
    auto seed = cached;
    seed.floor_ms = 3;
    PrefillTiming mixed;
    mixed.observe(4, 389.6, seed);
    if (mixed.estimate(seed).floor_ms <= 150) return 1;
    for (int i = 0; i < 128; ++i)
        for (int rows : {4, 38, 198, 2048, 8192}) mixed.observe(rows, cached.ms(rows), seed);
    const auto learned = mixed.estimate(seed);
    if (std::abs(learned.floor_ms - cached.floor_ms) > 3 || std::abs(learned.sweep_ms - cached.sweep_ms) > 3 ||
        std::abs(learned.token_ms - cached.token_ms) > 0.001) return 1;

    const PrefillCost resident{6.0, 0.105}, offload{820.0, 0.36};
    if (!verify_read_pays(8, 8, 5.0, resident) || verify_read_pays(32, 8, 5.0, resident) ||
        !verify_read_pays(448, 8, 17.0, offload) || verify_read_pays(480, 8, 17.0, offload) ||
        !verify_read_pays(8, 8, 5.0, {5.0, 0.0}) || verify_read_pays(9, 8, 5.0, {5.0, 0.0}) ||
        verify_read_pays(8, 1, 5.0, {5.0, 0.0})) return 1;
    const auto chunk = [](PrefillCost cost, double decode_ms, int64_t cap) {
        return interleaved_prefill_rows(32768, cap, 0, [&](int64_t rows) {
            return interleaved_prefill_price(rows, 4, decode_ms, cost);
        });
    };
    if (chunk(resident, 25.0, 4096) != 256 || chunk(offload, 70.0, 4096) != 2304 ||
        chunk(offload, 70.0, 1024) != 1024) return 1;
    // A wide resident read must leave room for its planned turn. With
    // less decode work left or more waiters the service interval shrinks.
    const double interval = resident_service_ms(resident.sweep_ms, 1, 2000);
    const auto optimum = (int64_t) std::round((interval - resident.sweep_ms) / resident.token_ms);
    const auto loss = [&](int64_t n) { return interleaved_prefill_price(n, 1, 2000, resident); };
    if (loss(optimum) > loss(optimum + 1) || loss(optimum) > loss(optimum - 1) ||
        resident_service_ms(resident.sweep_ms, 2, 2000) >= interval ||
        resident_service_ms(resident.sweep_ms, 1, 1000) >= interval) return 1;
    // A single width determines time at that width, but cannot distinguish the intercept from token work.
    const PrefillCost vram_prior{28.0, 0.14};
    PrefillTiming vram;
    for (int j = 0; j < 8; ++j) vram.observe(256, 58.0, vram_prior);
    const auto vram_fit = vram.estimate(vram_prior);
    if (vram_fit.sweep_ms != 28.0 || vram_fit.ms(256) != 58.0) return 1;

    const PrefillCost hybrid{820, 0.36, 3.0 / 128};
    if (hybrid.fraction(0) != 0 || std::abs(hybrid.fraction(1) - hybrid.picked) > 1e-12 ||
        std::abs(hybrid.fraction(19) - (1 - std::pow(1 - hybrid.picked, 19))) > 1e-12 ||
        hybrid.ms(1024) >= 2 * hybrid.ms(512)) return 1;
    // A repetitive local read can route fewer experts than expected.
    // That does not make the fixed-order stream or KV work disappear.
    PrefillCost fixed{1170, 0.25, 1.0 / 48};
    fixed.full_rows = 5000;
    fixed.full_transfer_ms = 3100;
    PrefillTiming narrow;
    narrow.observe(2600, 1230, fixed);
    const auto low = narrow.estimate(fixed);
    if (low.ms(fixed.full_rows) < fixed.full_transfer_ms || low.ms(fixed.full_rows - 1) >= fixed.full_transfer_ms ||
        low.ms(10000) <= low.ms(2600) || low.token_ms <= 0.0) return 1;
    PrefillTiming timing;
    timing.observe(512, hybrid.ms(512), hybrid);
    if (timing.estimate(hybrid).sweep_ms < 819) return 1;
    for (int rows : {9, 40, 1000, 3000}) timing.observe(rows, hybrid.ms(rows), hybrid);
    const auto fit = timing.estimate(hybrid);
    if (std::abs(fit.sweep_ms - hybrid.sweep_ms) > 1e-6 || std::abs(fit.token_ms - hybrid.token_ms) > 1e-6) return 1;
    for (int edge : {577, 1501, 2000}) {
        if (prefill_regime(true, 9, edge) != PrefillRead::Cached ||
            prefill_regime(false, 9, edge) != PrefillRead::Peer ||
            prefill_regime(false, edge + 1, edge) != PrefillRead::Local) return 1;
        const auto best = interleaved_prefill_rows(4096, 4096, edge, [&](int64_t n) {
            return (n <= edge ? hybrid.ms(n) : 10 * hybrid.ms(n)) / n;
        });
        if (best != edge) return 1;
    }

    const auto fast_bus = decode_quantum(32, 16, 512, 64.0, 40.0, 100.0);
    const auto slow_bus = decode_quantum(64, 16, 768, 900.0, 40.0, 260.0);
    if (fast_bus.windows != 0 || slow_bus.windows <= 1 || slow_bus.quantum_tps <= slow_bus.ring_tps) return 1;

    std::vector<int> active(24), waiting, running;
    std::iota(active.begin(), active.end(), 0);
    quantum_refresh(active, waiting, running);
    int visits[24]{};
    for (int round = 0; round < 4; ++round) {
        quantum_rotate(7, waiting, running);
        for (int slot : running) ++visits[slot];
    }
    for (int count : visits) if (count < 1 || count > 2) return 1;
    active = {4};
    quantum_refresh(active, waiting, running);
    quantum_rotate(1, waiting, running);
    if (running != active || !waiting.empty()) return 1;

    // A cold sweep gets more expensive per token when a segment
    // loss halves the loan. The decode-only tail is deliberately free.
    {
        PrefillCost basis{100, 0.1, 1.0 / 16.0, 1};
        PrefillTiming fit;
        for (const int rows : {16, 256, 512, 1024}) fit.observe(rows, basis.ms(rows), basis);
        const auto cost = fit.estimate(basis);
        const auto price = [&](int32_t cells) {
            return loan_loss_ms(cost, 1024, cells <= 64 ? 1024 : 512, 32);
        };
        if (price(64) != 0 || price(65) < 3 || clock_paid_target(16, 96, 1, price) != 64 ||
            clock_paid_target(16, 96, 4, price) != 96 || loan_loss_ms(cost, 512, 1024, 32) != 0) return 1;
        // A mandatory minimum can displace all optional pages. On
        // a resident model use the largest prefix above the reserve.
        if (clock_free_target(16, 96, 80, [](int n) { return n - 16; }) != 96) return 1;
        // A full resident CLOCK is elastic. Only park idle sessions for
        // the residual deficit after all unneeded pages have been returned.
        if (parking_shortfall(96, 16, 80) || parking_shortfall(96, 16, 79) != 1 ||
            parking_shortfall(96, 16, 0) != 80 || parking_shortfall(96, 100, 80)) return 1;
        std::printf("loan cliff: %.3f ms/window, paid CLOCK 64/96, resident 96/96\n", price(65));
    }
    if (argc == 2 && std::string(argv[1]) == "--cpu") return 0;
    if (!vmm::supported() || !kv_host_arena_supported()) return 77;
    const auto baseline = kv_host_pinned_bytes();
    const uint64_t layer_bytes = 128 * 128 * 48 * sizeof(float);
    const int layers = 36;
    const size_t bytes = layers * layer_bytes;
    KvArena device;
    KvHostArena host;
    std::string err;
    if (!device.open({layer_bytes}, layers, 1, err) ||
        !host.open({layer_bytes}, layers, 1, 0, err, layers) || !host.map(layers, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    SessionState slot;
    slot.gdn_alloc = layers;
    slot.gdn_device_arena = &device;
    slot.gdn_host_arena = &host;
    slot.gdn_tier2 = true;
    slot.gdn_state = reinterpret_cast<float*>(host.array(0));
    if (!slot.gdn_host_backed()) return 1;
    std::vector<uint32_t> expected(bytes / sizeof(uint32_t)), actual(expected.size());
    std::mt19937 rng(375);
    for (auto& sample : expected) sample = rng();
    std::copy(expected.begin(), expected.end(), reinterpret_cast<uint32_t*>(host.array(0)));
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return 1;
    for (int concurrency : {1, 24, 1}) {
        const bool tier2 = concurrency == 24;
        double copy_ms = 0.0;
        if (!slot_gdn_migrate(slot, tier2, stream, copy_ms, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        if (tier2) std::copy_n(reinterpret_cast<const uint32_t*>(host.array(0)), actual.size(), actual.data());
        else if (cudaMemcpy(actual.data(), device.array(0), bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
        if (actual != expected || slot.gdn_tier2 != tier2 || slot.gdn_host_backed() != tier2 ||
            (tier2 ? device.mapped_bytes() != 0 : host.mapped_bytes() != 0)) return 1;
        std::printf("c=%d Tier-%d copy=%.3f ms diff=0\n", concurrency, tier2 ? 2 : 1, copy_ms);
    }
    // Parking drops the backing, while the preferred tier survives a fresh admission.
    if (!session_kv_unmap(slot, 0, err) || slot.gdn_tier2 || slot.gdn_host_backed() ||
        !session_kv_map(slot, 1, err) || !device.mapped_bytes() || host.mapped_bytes()) return 1;
    double copy = -1;
    if (!session_kv_unmap(slot, 0, err) || !slot_gdn_migrate(slot, true, stream, copy, err) ||
        copy != 0 || slot.gdn_host_backed() || !session_kv_map(slot, 1, err) || !slot.gdn_host_backed() ||
        !slot_gdn_migrate(slot, false, stream, copy, err, true) || copy != 0 || slot.gdn_host_backed() ||
        slot.gdn_state != reinterpret_cast<float*>(device.array(0))) return 1;
    if (cudaStreamDestroy(stream) != cudaSuccess || !device.unmap(0, err) ||
        kv_host_pinned_bytes() != baseline || device.mapped_bytes() != 0) return 1;
    return 0;
}
