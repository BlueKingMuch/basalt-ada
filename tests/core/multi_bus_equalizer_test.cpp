#include "basalt/core/plan/multi_bus.hpp"

#include <cstdio>
#include <stdexcept>

namespace {
using Solver = basalt::core::plan::MultiBusEqualizer;
using Owner = Solver::Owner;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

bool near(double a, double b) { return std::abs(a - b) <= 1e-10 * std::max(1.0, std::abs(b)); }

size_t count(const Solver::Plan& plan, Owner owner, size_t peer = 0) {
    return std::count(plan.assignment.begin(), plan.assignment.end(), Solver::Assignment{owner, peer});
}

void reduction() {
    Solver solver;
    Solver::Window w;
    w.blob_bytes = 375;
    w.gpu0_rows_ms = 1e6;
    w.vram0_bytes_ms = 1e9;
    for (double cpu : {0.25, 1.0, 3.0})
        for (double link : {125., 375., 1500.})
            for (double other : {0., 0.125, 3.5, 200.})
                for (double displaced : {0., 0.25, 0.9, 1.})
                    for (int n = 0; n <= 97; ++n) {
                        w.link0_bytes_ms = link;
                        w.cpu_blob_ms = cpu;
                        w.other_link0_ms = other;
                        w.displaced_share = displaced;
                        const auto& p = solver.solve(w, std::vector<int64_t>(n, 1));
                        const double f = basalt::core::plan::equilibrium_pcie_fraction(n, cpu, w.blob_bytes / link,
                                                                                      other, displaced);
                        const size_t copies = (size_t) std::llround(n * f);
                        check(p.feasible() && p.assignment.size() == (size_t) n &&
                              count(p, Owner::MainFetch) == copies, "two-way equilibrium");
                        check(near(p.link0_ms, other + copies * w.blob_bytes / link), "link preload");
                        const double overlap = p.link0_ms ? std::min(1.0, p.cpu_ms / p.link0_ms) : 0;
                        check(near(p.cpu_ms, (n - copies + copies * displaced * overlap) * cpu),
                              "overlap disagrees with StagedLoss");
                    }
}

void prefill() {
    // Zipf ranks after the resident head, rescaled to the observed row range.
    constexpr int tokens = 568, misses = 300, head = 384 - misses;
    std::vector<int64_t> rows;
    for (int i = 0; i < misses; ++i)
        rows.push_back(1 + std::llround(47. * head / (head + i) * (misses - 1 - i) / (misses - 1)));
    std::rotate(rows.begin(), rows.begin() + misses / 2, rows.end());
    const auto sum = std::accumulate(rows.begin(), rows.end(), int64_t{0});
    const int64_t resident = tokens * 8 - sum;
    check(resident >= head, "more hits than token routes");
    Solver solver;
    Solver::Window w;
    w.blob_bytes = 12.45e6;
    w.link0_bytes_ms = 13.1e6;
    w.vram0_bytes_ms = 637e6;
    w.gpu0_rows_ms = 320;
    w.resident_blobs = 41;
    w.resident_rows = resident / 2;
    const Solver::Peer peers[] = {{1.44e6, 105, resident - w.resident_rows}};
    w.peers = peers;
    w.in_row_bytes = 4096 * 36 / 32;
    w.out_row_bytes = 4096 * 4;
    w.cpu_blob_ms = w.blob_bytes / 22e6;
    w.cpu_extra_row_ms = 0.008;
    w.dram_bytes_ms = 40e6;
    w.displaced_share = 0.1;
    const auto p = solver.solve(w, rows);
    check(p.feasible() && p.assignment.size() == rows.size() && solver.solve(w, rows).assignment == p.assignment,
          "incomplete or nondeterministic prefill");
    int64_t largest = 0, smallest = tokens, cpu_rows = 0, far = peers[0].resident_rows, main = w.resident_rows;
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto owner = p.assignment[i].owner;
        if (owner == Owner::CpuPool) {
            largest = std::max(largest, rows[i]);
            cpu_rows += rows[i];
        } else {
            smallest = std::min(smallest, rows[i]);
            (owner == Owner::MainFetch ? main : far) += rows[i];
        }
    }
    const size_t a = count(p, Owner::MainFetch), b = count(p, Owner::PeerFetch), c = count(p, Owner::CpuPool);
    check(a && b && c && a + b + c == misses && largest > 8 && largest <= smallest, "row frontier");
    const double activation = far * (w.in_row_bytes + w.out_row_bytes);
    check(near(p.gpu0_ms, std::max(main / w.gpu0_rows_ms, (a + w.resident_blobs) * w.blob_bytes / w.vram0_bytes_ms))
          && near(p.peer_ms[0], std::max(far / peers[0].rows_ms, (activation + b * w.blob_bytes) / peers[0].link_bytes_ms))
          && near(p.dram_ms, (misses * w.blob_bytes + activation) / w.dram_bytes_ms), "missing resident or DMA work");
    check(p.makespan_ms - p.peer_ms[0] <= (w.blob_bytes + 48 * (w.in_row_bytes + w.out_row_bytes)) / peers[0].link_bytes_ms &&
          std::abs(p.cpu_ms - p.link0_ms) <= w.blob_bytes / w.link0_bytes_ms + w.cpu_blob_ms, "unbalanced links");
    // Even perfect continuous packing without activation traffic cannot beat
    // this lower bound if every expert with more than eight rows must cross.
    const auto forced = std::count_if(rows.begin(), rows.end(), [](auto r) { return r > 8; });
    const double floor = forced * w.blob_bytes / (w.link0_bytes_ms + peers[0].link_bytes_ms);
    check(p.makespan_ms < 0.9 * floor, "no substantial improvement over the capped lower bound");
    std::printf("prefill %d tokens: main/peer/cpu %zu/%zu/%zu, CPU %lld rows up to %lld, "
                "main/peer/cpu/DRAM %.3f/%.3f/%.3f/%.3f ms, finish %.3f vs capped >= %.3f ms\n",
                tokens, a, b, c, (long long) cpu_rows, (long long) largest, p.link0_ms, p.peer_ms[0],
                p.cpu_ms, p.dram_ms, p.makespan_ms, floor);
}

void controller() {
    Solver solver;
    Solver::Window w;
    const Solver::Peer peers[] = {{26e6, 1000}};
    w.peers = peers;
    w.blob_bytes = 12.45e6;
    w.link0_bytes_ms = 26e6;
    w.cpu_blob_ms = w.blob_bytes / 48e6;
    w.displaced_share = 0.15;
    const std::vector<int64_t> rows(300, 1);
    const double bytes = rows.size() * w.blob_bytes;
    w.dram_bytes_ms = 65e6;
    const auto slow = solver.solve(w, rows);
    check(near(slow.makespan_ms, bytes / w.dram_bytes_ms) && slow.makespan_ms > slow.cpu_ms &&
          slow.makespan_ms > slow.peer_ms[0] && slow.makespan_ms > slow.link0_ms, "controller overbooked");
    w.dram_bytes_ms = 140e6;
    const auto fast = solver.solve(w, rows);
    check(near(fast.dram_ms, bytes / w.dram_bytes_ms) && fast.makespan_ms < slow.makespan_ms &&
          near(fast.makespan_ms, std::max({fast.cpu_ms, fast.link0_ms, fast.peer_ms[0]})) &&
          fast.makespan_ms > fast.dram_ms, "controller did not release producers");
    std::printf("controller 65/140 GB/s: %.3f/%.3f ms, effective %.2f/%.2f GB/s\n",
                slow.makespan_ms, fast.makespan_ms, bytes / slow.makespan_ms / 1e6, bytes / fast.makespan_ms / 1e6);
}

void ahead() {
    Solver solver;
    Solver::Window w;
    Solver::Peer peers[] = {{1000, 20, 2}, {500, 10, 4, 0, 1}};
    w.peers = peers;
    w.blob_bytes = 1000;
    w.link0_bytes_ms = 1000;
    w.cpu_blob_ms = 1;
    w.in_row_bytes = 3;
    w.out_row_bytes = 7;
    w.dram_bytes_ms = 5000;
    w.nvme_bytes = 4000;
    w.nvme_bytes_ms = 1000;
    w.displaced_share = 0.2;
    const std::vector<int64_t> rows(30, 2);
    const auto late = solver.solve(w, rows);
    peers[0].lead_ms = 6;
    const auto early = solver.solve(w, rows);
    const auto a = count(early, Owner::PeerFetch), b = count(early, Owner::PeerFetch, 1);
    check(early.makespan_ms < late.makespan_ms && a > count(late, Owner::PeerFetch) && b == 1 &&
          count(early, Owner::CpuPool) && count(early, Owner::MainFetch), "lead or independent peer capacity");
    check(near(early.peer_ms[0], a - 6.0 + (2 * a + 2) * 0.01) && near(early.nvme_ms, 4) &&
          near(early.dram_ms, (34000 + (6 + (a + b) * 2) * 10) / 5000.), "ahead accounting");
    w.nvme_bytes_ms = 100;
    const auto disk = solver.solve(w, rows);
    check(near(disk.makespan_ms, 40) && disk.cpu_ms < 40, "direct reads lost from join");
    const auto cpu = count(disk, Owner::CpuPool);
    const auto copies = count(disk, Owner::MainFetch);
    const double stage = copies * std::min(1.0, disk.cpu_ms / disk.link0_ms) +
                         std::min(disk.cpu_ms, disk.peer_ms[0]) + std::min(disk.cpu_ms, disk.peer_ms[1]) / 2;
    check(near(disk.cpu_ms, cpu + 0.2 * (stage + 4 * disk.cpu_ms / 40)), "DMA overlap counted twice");
}

void capacity() {
    Solver solver;
    Solver::Window w;
    w.blob_bytes = w.link0_bytes_ms = 1000;
    w.cpu_blob_ms = 1;
    w.max_main_fetch = 1;
    w.max_cpu_rows = 13;
    w.cpu_extra_row_ms = 0.5;
    const std::vector<int64_t> rows{9, 100000, 4};
    const auto p = solver.solve(w, rows);
    check(p.feasible() && p.assignment[1].owner == Owner::MainFetch && near(p.cpu_ms, 7.5), "row vs blob capacity");
    --w.max_cpu_rows;
    check(!solver.solve(w, rows).feasible(), "insufficient capacity");
    w.max_main_fetch = 0;
    w.max_cpu_rows = -1;
    check(count(solver.solve(w, rows), Owner::CpuPool) == rows.size(), "CPU row cap");
    w.max_main_fetch = -1;
    w.resident_blobs = 3;
    w.resident_rows = 10;
    w.gpu0_rows_ms = 1;
    w.vram0_bytes_ms = 500;
    const auto gpu = solver.solve(w, std::vector<int64_t>(6, 1));
    check(near(gpu.gpu0_ms, 10) && !count(gpu, Owner::MainFetch), "GPU bottleneck ignored");
    w.cpu_blob_ms = 0;
    const auto waves = solver.solve(w, rows);
    check(near(waves.gpu0_ms, 100023) && near(waves.link0_ms, 3), "streaming fetch");
    w.vram0_bytes_ms = 100;
    check(near(solver.solve(w, {}).makespan_ms, 30), "resident-only memory time");
}
}  // namespace

int main() {
    try {
        reduction();
        prefill();
        controller();
        ahead();
        capacity();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
