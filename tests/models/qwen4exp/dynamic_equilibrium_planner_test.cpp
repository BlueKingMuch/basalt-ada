#include "basalt/core/peer_experts.hpp"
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

int main() {
    // All times are milliseconds per window or per miss. Fixed bus load moves the intersection toward the CPU.
    for (double other_ms : {0.0, 10.0, 30.0}) {
        const double f = equilibrium_pcie_fraction(20, 2.0, 3.0, other_ms);
        if (std::abs((20.0 * f * 3.0 + other_ms) - 20.0 * (1.0 - f) * 2.0) > 1e-12) return 1;
    }
    if (equilibrium_pcie_fraction(0, 2, 3, 10) != 0 ||
        equilibrium_pcie_fraction(20, 2, 3, 45) != 0 ||
        !gdn_promotion_pays(4, 1, 24, 9) || gdn_promotion_pays(4, 3, 1, 9) ||
        !draft_pays(24, 8, 1, 2) || draft_pays(24, 8, 5, 2)) return 1;

    {   // The peer tier's swap planner: the copies a round may queue, and which swaps pay.  A 2764816-byte NVFP4 expert;
        // the pool takes 0.075 ms an expert (Ryzen 7 5800X3D, dual-channel DDR4); a window of 100 ms; the peer's rows
        // take 5 ms of its link a window.
        PeerSwapInputs in;
        in.blob_bytes = 2764816.0;
        in.cycle_ms = 100.0;
        in.traffic_ms = 5.0;
        in.cpu_expert_ms = 0.075;
        in.horizon_windows = 200.0;
        in.windows_per_round = 1.0;
        in.decay = 0.85;
        in.stall = 0.0;
        // 1. the link: PCIe 2.0 x4, PCIe 3.0 x16, PCIe 4.0 x16 (GB/s = 1e6 bytes per ms)
        int last = -1;
        for (double gbps : {1.6, 13.1, 25.6}) {
            in.link_bytes_ms = gbps * 1e6;
            const int b = peer_swap_budget(in);
            // what the link moves in the cycle beside the rows, whole copies only
            if (b != (int) std::floor((in.cycle_ms - in.traffic_ms) / (in.blob_bytes / in.link_bytes_ms))) return 1;
            if (b <= last) return 1;
            last = b;
            // no round's copies wait for the next: they fit in the cycle beside the rows
            if (b * peer_swap_link_ms(in) + in.traffic_ms > in.cycle_ms) return 1;
        }
        in.link_bytes_ms = 1.6e6;
        if (peer_swap_budget(in) != 54) return 1;   // 95 ms / 1.728 ms
        // copies still queued from earlier rounds come off the round's budget; --peer-exclusive copies twice
        in.in_flight = 50.0;
        if (peer_swap_budget(in) != 4) return 1;
        in.in_flight = 60.0;
        if (peer_swap_budget(in) != 0) return 1;
        in.in_flight = 0.0;
        in.exclusive = true;
        if (peer_swap_budget(in) != 27) return 1;
        in.exclusive = false;
        // 4. a cycle shorter than one copy, or one the rows fill: nothing
        in.cycle_ms = 1.5;
        in.traffic_ms = 0.0;
        if (peer_swap_budget(in) != 0) return 1;
        in.cycle_ms = 100.0;
        in.traffic_ms = 100.0;
        if (peer_swap_budget(in) != 0) return 1;
        in.traffic_ms = 5.0;
        PeerSwapInputs dead = in;
        dead.link_bytes_ms = 0.0;
        if (peer_swap_budget(dead) != 0 || peer_swap_budget(PeerSwapInputs{}) != 0) return 1;

        // the gate: an expert routed in nearly every window against one never routed pays over 200 windows; the same
        // pair does not over the one window that saves less than the host memory its copy reads, nor when each copy
        // stalls the window 40 times its own time
        const double hot = 1.0 / (1.0 - in.decay), cold = 0.0;   // steady counts of one entry a window and of none
        if (!peer_swap_pays(hot * 4, cold, in)) return 1;
        PeerSwapInputs brief = in;
        brief.horizon_windows = 1.0;
        if (peer_swap_pays(hot * 4, cold, brief)) return 1;
        PeerSwapInputs jammed = in;
        jammed.stall = 40.0;
        if (peer_swap_pays(hot * 4, cold, jammed)) return 1;
        // a swap counts on no more windows than its counts' evidence spans (1 / (1 - 0.85) here), however long the
        // requests still run: with copies that stall the windows their whole time, a hot expert pays its 1.7 ms copy
        // on PCIe 2.0 x4 back within that span no more, its 0.11 ms copy on PCIe 4.0 x16 still does
        PeerSwapInputs stalled = in;
        stalled.stall = 1.0;
        stalled.horizon_windows = 1e6;
        if (std::abs(peer_swap_horizon(stalled) - 1.0 / 0.15) > 1e-9 || peer_swap_pays(hot * 4, cold, stalled)) return 1;
        stalled.link_bytes_ms = 25.6e6;
        if (!peer_swap_pays(hot * 4, cold, stalled)) return 1;
        // 4. backoff: a stall measured from the windows makes fewer swaps pay, never more
        {
            int prev = 1 << 30;
            for (double stall : {0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0}) {
                PeerSwapInputs s = in;
                s.stall = stall;
                int n = 0;
                for (int k = 1; k <= 64; ++k) n += peer_swap_pays(k * 0.5, 0.0, s) ? 1 : 0;
                if (n > prev) return 1;
                prev = n;
            }
            if (prev != 0) return 1;
        }
        // 2. counts within their Poisson noise never swap (a second copy of an expert CUDA0 holds counts -1)
        if (peer_swap_pays(30.0, 25.0, in) || peer_swap_pays(2.0, 0.0, in) || !peer_swap_pays(4.0 + 2 * std::sqrt(4.0 / 1.85) + 1, -1.0, in))
            return 1;

        // 2./3. one layer's 512 experts over rounds of one window, the peer holding 64 slots, R entries a window (10:
        // one stream, 160: sixteen): a stationary routing the peer already holds makes no swap; then the topic changes
        // (the ranks reverse) and the tier follows within each round's budget, its hit share never falling, until every
        // expert whose count stands out of the noise of a never-routed one (a steady count above 4 / (1 + decay), with
        // room to spare) and fits the peer is on it, and the rounds go quiet.  Windows of 3 ms whose rows take 0.5 ms
        // of the link: the budget binds (one copy a round on PCIe 2.0 x4), so a narrower link follows more slowly (its
        // share after the first rounds is lower).
        constexpr int E = 512, P = 64;
        for (const double R : {10.0, 160.0}) {
            int last_round[3] = {};
            double early[3] = {};
            for (int li = 0; li < 3; ++li) {
                const double gbps = li == 0 ? 1.6 : li == 1 ? 13.1 : 25.6;
                PeerSwapInputs s = in;
                s.link_bytes_ms = gbps * 1e6;
                s.cycle_ms = 3.0;
                s.traffic_ms = 0.5;
                const auto rates = [&](bool reversed) {
                    double h = 0.0;
                    for (int e = 0; e < E; ++e) h += 1.0 / (1.0 + e);
                    std::vector<double> r(E);
                    for (int e = 0; e < E; ++e) r[(size_t) e] = R / h / (1.0 + (reversed ? E - 1 - e : e));   // Zipf
                    return r;
                };
                std::vector<double> rate = rates(false), u(E, 0.0);
                std::vector<uint8_t> on(E, 0);
                for (int e = 0; e < P; ++e) on[(size_t) e] = 1;   // the profile's hot set
                const auto share = [&] {
                    double a = 0.0, all = 0.0;
                    for (int e = 0; e < E; ++e) all += rate[(size_t) e], a += on[(size_t) e] ? rate[(size_t) e] : 0.0;
                    return a / all;
                };
                const auto round = [&] {
                    for (int e = 0; e < E; ++e) u[(size_t) e] += rate[(size_t) e] * s.windows_per_round;   // the round's entries
                    std::vector<int> cand, vict;
                    for (int e = 0; e < E; ++e) (on[(size_t) e] ? vict : cand).push_back(e);
                    std::sort(cand.begin(), cand.end(), [&](int a, int b) { return u[(size_t) a] > u[(size_t) b]; });
                    std::sort(vict.begin(), vict.end(), [&](int a, int b) { return u[(size_t) a] < u[(size_t) b]; });
                    const int budget = peer_swap_budget(s);
                    int made = 0;
                    for (size_t i = 0; i < vict.size() && made < budget; ++i) {
                        if (!peer_swap_pays(u[(size_t) cand[i]], u[(size_t) vict[i]], s)) break;
                        on[(size_t) cand[i]] = 1;
                        on[(size_t) vict[i]] = 0;
                        ++made;
                    }
                    for (double& v : u) v *= s.decay;
                    return made;
                };
                for (int r = 0; r < 200; ++r)
                    if (round() != 0) return 1;   // stationary: no churn
                rate = rates(true);
                const double start = share();
                double prev = start;
                int swaps = 0, quiet = 0, first = -1;
                for (int r = 0; r < 400; ++r) {
                    const int made = round();
                    if (made > peer_swap_budget(s)) return 1;
                    if (made > 0 && first < 0) first = r;
                    if (made > 0) last_round[li] = r;
                    if (r == 2) early[li] = share();
                    swaps += made;
                    const double now = share();
                    if (now + 1e-12 < prev) return 1;   // the hit share never falls
                    prev = now;
                    quiet = made == 0 ? quiet + 1 : 0;
                }
                // every clearly significant expert of the new topic that fits is on the peer
                std::vector<int> order(E);
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](int a, int b) { return rate[(size_t) a] > rate[(size_t) b]; });
                const double clear = 2.0 * 4.0 / (1.0 + s.decay);
                int held = 0, due = 0;
                for (int i = 0; i < P; ++i) {
                    const int e = order[(size_t) i];
                    if (rate[(size_t) e] * s.windows_per_round / (1.0 - s.decay) <= clear) continue;
                    ++due;
                    held += on[(size_t) e];
                }
                if (first < 0 || quiet < 100 || held != due || due == 0 || prev <= start || swaps > 2 * P) return 1;
                std::printf("peer link %.1f GB/s, %.0f entries a window: budget %d a round, swaps in rounds %d..%d, %d swaps, "
                            "peer share %.3f -> %.3f after 3 rounds -> %.3f, %d of %d clearly hot experts held\n",
                            gbps, R, peer_swap_budget(s), first, last_round[li], swaps, start, early[li], prev, held, due);
            }
            if (R > 10.0 && !(early[0] < early[1] && early[1] <= early[2])) return 1;
        }
    }

    {   // The planner's own counts span the horizon a swap pays back over (never less than the shared counts), and on
        // them a persistent topic change is followed even when every copy stalls the windows its whole time: more
        // slowly on PCIe 2.0 x4 (whose copy costs ~20 windows of a hot expert's savings) than on PCIe 4.0 x16, and to no
        // more of the moderately routed experts, its hit share only rising, quiet at the end.  Rounds of 3 windows, 160 entries a window (sixteen streams), a horizon of 128 windows.
        if (peer_count_decay(3.0, 2.0, 0.85) != 0.85 || peer_count_decay(3.0, 10.0, 0.85) != 0.85 ||
            std::abs(peer_count_decay(3.0, 128.0, 0.85) - (1.0 - 3.0 / 128.0)) > 1e-12) return 1;
        PeerSwapInputs s;
        s.blob_bytes = 2764816.0;
        s.cycle_ms = 450.0;
        s.traffic_ms = 3.0;
        s.cpu_expert_ms = 0.1;
        s.horizon_windows = 128.0;
        s.windows_per_round = 3.0;
        s.decay = peer_count_decay(s.windows_per_round, s.horizon_windows, 0.85);
        s.stall = 1.0;
        if (std::abs(peer_swap_horizon(s) - 128.0) > 1e-9) return 1;
        constexpr int E = 512, P = 64;
        int first_round[2] = {-1, -1};
        double early[2] = {}, final_share[2] = {};
        for (int li = 0; li < 2; ++li) {
            s.link_bytes_ms = (li == 0 ? 1.6 : 25.6) * 1e6;
            double h = 0.0;
            for (int e = 0; e < E; ++e) h += 1.0 / (1.0 + e);
            std::vector<double> rate(E), u(E, 0.0);
            const auto set = [&](bool reversed) {
                for (int e = 0; e < E; ++e) rate[(size_t) e] = 160.0 / h / (1.0 + (reversed ? E - 1 - e : e));
            };
            set(false);
            std::vector<uint8_t> on(E, 0);
            for (int e = 0; e < P; ++e) on[(size_t) e] = 1;
            const auto share = [&] {
                double a = 0.0, all = 0.0;
                for (int e = 0; e < E; ++e) all += rate[(size_t) e], a += on[(size_t) e] ? rate[(size_t) e] : 0.0;
                return a / all;
            };
            const auto round = [&] {
                for (double& v : u) v *= s.decay;
                for (int e = 0; e < E; ++e) u[(size_t) e] += rate[(size_t) e] * s.windows_per_round;
                std::vector<int> cand, vict;
                for (int e = 0; e < E; ++e) (on[(size_t) e] ? vict : cand).push_back(e);
                std::sort(cand.begin(), cand.end(), [&](int a, int b) { return u[(size_t) a] > u[(size_t) b]; });
                std::sort(vict.begin(), vict.end(), [&](int a, int b) { return u[(size_t) a] < u[(size_t) b]; });
                const int budget = peer_swap_budget(s);
                int made = 0;
                for (size_t i = 0; i < vict.size() && made < budget; ++i) {
                    if (!peer_swap_pays(u[(size_t) cand[i]], u[(size_t) vict[i]], s)) break;
                    on[(size_t) cand[i]] = 1;
                    on[(size_t) vict[i]] = 0;
                    ++made;
                }
                return made;
            };
            for (int r = 0; r < 300; ++r)
                if (round() != 0) return 1;
            set(true);
            double prev = share();
            const double start = prev;
            int quiet = 0;
            for (int r = 0; r < 600; ++r) {
                const int made = round();
                if (made > 0 && first_round[li] < 0) first_round[li] = r;
                const double now = share();
                if (r == 4) early[li] = now;
                if (now + 1e-12 < prev) return 1;
                prev = now;
                quiet = made == 0 ? quiet + 1 : 0;
            }
            if (first_round[li] < 0 || quiet < 100 || prev < start + 0.3) return 1;
            final_share[li] = prev;
            std::printf("persistent topic change, stall 1, link %.1f GB/s: first swap in round %d, peer share %.3f -> %.3f "
                        "after 5 rounds -> %.3f\n", s.link_bytes_ms / 1e6, first_round[li], start, early[li], prev);
        }
        if (!(early[0] < early[1]) || final_share[0] > final_share[1]) return 1;
    }

    {   // A round's one copy (PCIe 2.0 x4, windows of 3 ms) goes to the layer whose swap gains the most time, not to the
        // one whose counts differ the most.  Two layers of two experts, the peer holding the second of each; counts
        // over a horizon of 128 windows (a count of 128 is one entry a window).  Layer 0: an expert routed 8 times a
        // window against a slot routed 1.5 times, which is in most windows already.  Layer 1: one routed twice a window
        // against a slot never routed.  Both pay; layer 1 saves ~19x the time for the same copy.
        PeerSwapInputs s;
        s.link_bytes_ms = 1.6e6;
        s.blob_bytes = 2764816.0;
        s.cycle_ms = 3.0;
        s.traffic_ms = 0.5;
        s.cpu_expert_ms = 0.075;
        s.horizon_windows = 128.0;
        s.windows_per_round = 1.0;
        s.decay = peer_count_decay(s.windows_per_round, s.horizon_windows, 0.85);
        s.stall = 1.0;
        if (peer_swap_budget(s) != 1) return 1;
        const float counts[4] = {1024.0f, 192.0f, 256.0f, 0.0f};
        const int32_t res0[4] = {-1, -1, -1, -1}, res1[4] = {-1, 0, -1, 1};
        if (!peer_swap_pays(counts[0], counts[1], s) || !peer_swap_pays(counts[2], counts[3], s)) return 1;
        if (!(counts[0] - counts[1] == 832.0f && counts[2] - counts[3] == 256.0f)) return 1;
        const double net0 = peer_swap_net_ms(counts[0], counts[1], s), net1 = peer_swap_net_ms(counts[2], counts[3], s);
        if (std::abs(net0 - 0.336) > 1e-3 || std::abs(net1 - 6.498) > 1e-3 || !(net1 > 19.0 * net0)) return 1;
        // peer_swap_pays is the sign of the gain, and counts within their noise have none
        if (peer_swap_net_ms(30.0, 25.0, s) != -INFINITY || peer_swap_pays(30.0, 25.0, s)) return 1;
        PeerSwapInputs jammed = s;
        jammed.stall = 8.0;
        if (!(peer_swap_net_ms(counts[2], counts[3], jammed) < 0.0) || peer_swap_pays(counts[2], counts[3], jammed)) return 1;
        const PeerExperts::NetGain gain = [&s](int32_t, float u_in, float u_out) { return peer_swap_net_ms(u_in, u_out, s); };
        std::vector<PeerExperts::Swap> pick = PeerExperts::plan_swaps(counts, res0, res1, nullptr, nullptr, 2, 2, 1, gain);
        if (pick.size() != 1 || pick[0].layer != 1 || pick[0].in != 0 || pick[0].out != 1 || pick[0].gain != net1) return 1;
        // with room for both, both are made, the larger gain first
        pick = PeerExperts::plan_swaps(counts, res0, res1, nullptr, nullptr, 2, 2, 2, gain);
        if (pick.size() != 2 || pick[0].layer != 1 || pick[1].layer != 0 || pick[1].gain != net0) return 1;
        // without a gain the fixed counts rank by their difference (--peer-adapt-swaps, --reproducible)
        pick = PeerExperts::plan_swaps(counts, res0, res1, nullptr, nullptr, 2, 2, 1);
        if (pick.size() != 1 || pick[0].layer != 0 || pick[0].gain != 832.0) return 1;
        // a layer's gain is taken on its own blob: layer 1's twice as large costs twice the link time, a layer whose
        // copy outweighs its saving is left out, and a held slot or an expert still landing is not planned
        const PeerExperts::NetGain sized = [&s](int32_t layer, float u_in, float u_out) {
            PeerSwapInputs l = s;
            l.blob_bytes *= layer == 1 ? 2.0 : 1.0;
            return peer_swap_net_ms(u_in, u_out, l);
        };
        pick = PeerExperts::plan_swaps(counts, res0, res1, nullptr, nullptr, 2, 2, 2, sized);
        if (pick.size() != 2 || pick[0].layer != 1 || std::abs(pick[0].gain - (net1 - peer_swap_link_ms(s))) > 1e-9) return 1;
        const PeerExperts::NetGain heavy = [&s](int32_t layer, float u_in, float u_out) {
            PeerSwapInputs l = s;
            l.blob_bytes *= layer == 1 ? 8.0 : 1.0;
            return peer_swap_net_ms(u_in, u_out, l);
        };
        pick = PeerExperts::plan_swaps(counts, res0, res1, nullptr, nullptr, 2, 2, 2, heavy);
        if (pick.size() != 1 || pick[0].layer != 0) return 1;
        const uint8_t hold[4] = {0, 0, 0, 1}, landing[4] = {0, 0, 1, 0};
        for (const bool held : {true, false}) {
            pick = PeerExperts::plan_swaps(counts, res0, res1, held ? hold : nullptr, held ? nullptr : landing, 2, 2, 2, gain);
            if (pick.size() != 1 || pick[0].layer != 0) return 1;
        }
        // equal gains (every candidate routed in every window, every slot idle) are made in a fixed order
        const float sat[4] = {8192.0f, 0.0f, 8192.0f, 0.0f};
        pick = PeerExperts::plan_swaps(sat, res0, res1, nullptr, nullptr, 2, 2, 1, gain);
        if (pick.size() != 1 || pick[0].layer != 0) return 1;
        std::printf("peer swap ranking, one copy a round: layer 0 differs by 832 and gains %.3f ms, layer 1 by 256 and "
                    "gains %.3f ms\n", net0, net1);
    }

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

    const PrefillCost resident{6.0, 0.105}, offload{820.0, 0.36};
    if (!verify_read_pays(8, 8, 5.0, resident) || verify_read_pays(32, 8, 5.0, resident) ||
        !verify_read_pays(448, 8, 17.0, offload) || verify_read_pays(480, 8, 17.0, offload) ||
        !verify_read_pays(8, 8, 5.0, {5.0, 0.0}) || verify_read_pays(9, 8, 5.0, {5.0, 0.0}) ||
        verify_read_pays(8, 1, 5.0, {5.0, 0.0})) return 1;
    const auto chunk = [](PrefillCost cost, double decode_ms, int64_t cap) {
        return interleaved_prefill_rows(32768, cap, [&](int64_t rows) {
            return interleaved_prefill_price(rows, 4, decode_ms, cost);
        });
    };
    if (chunk(resident, 25.0, 4096) != 256 || chunk(offload, 70.0, 4096) != 2304 ||
        chunk(offload, 70.0, 1024) != 1024) return 1;
    // A single width determines time at that width, but cannot distinguish the intercept from token work.
    const PrefillCost vram_prior{28.0, 0.14};
    PrefillTiming vram;
    for (int j = 0; j < 8; ++j) vram.observe(256, 58.0);
    const auto vram_fit = vram.estimate(vram_prior, vram_prior.fixed_ms);
    if (vram_fit.fixed_ms != 28.0 || vram_fit.ms(256) != 58.0 ||
        chunk(vram_fit, 1600.0, 4096) != 1280) return 1;
    vram.observe(1024, 137.0);
    if (vram.estimate(vram_prior, vram_prior.fixed_ms).fixed_ms < vram_prior.fixed_ms) return 1;

    PrefillTiming timing;
    for (int j = 0; j < 80; ++j) {
        const int rows = j % 2 == 0 ? 256 : 4096;
        timing.observe(rows, offload.ms(rows));
    }
    const auto fit = timing.estimate({1000.0, 0.1});
    if (std::abs(fit.fixed_ms - offload.fixed_ms) > 20 || std::abs(fit.token_ms - offload.token_ms) > 0.01) return 1;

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
    slot.gdn_device_arena = &device;
    slot.gdn_host_arena = &host;
    slot.gdn_tier2 = true;
    slot.gdn_state = reinterpret_cast<float*>(host.array(0));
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
        if (actual != expected || slot.gdn_tier2 != tier2 ||
            (tier2 ? device.mapped_bytes() != 0 : host.mapped_bytes() != 0)) return 1;
        std::printf("c=%d Tier-%d copy=%.3f ms diff=0\n", concurrency, tier2 ? 2 : 1, copy_ms);
    }
    if (cudaStreamDestroy(stream) != cudaSuccess || !device.unmap(0, err) ||
        kv_host_pinned_bytes() != baseline || device.mapped_bytes() != 0) return 1;
    return 0;
}
