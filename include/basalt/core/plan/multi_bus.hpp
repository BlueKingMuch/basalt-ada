#pragma once

#include "basalt/core/plan/rates.hpp"

#include <span>

namespace basalt::core::plan {

// One layer, measured from routing. A fetch moves one whole blob, irrespective
// of its row count. All rates are per ms. Negative capacities mean streaming.
class MultiBusEqualizer {
public:
    enum class Owner { MainFetch, CpuPool, PeerFetch };
    struct Assignment {
        Owner owner = Owner::CpuPool;
        size_t peer = 0;    // index in peers, only for PeerFetch
        bool operator==(const Assignment&) const = default;
    };
    struct Peer {
        double link_bytes_ms = 0, rows_ms = 0;
        int64_t resident_rows = 0;
        double lead_ms = 0;    // only weights can arrive before routing
        int64_t max_take = -1;
    };
    struct Window {
        double blob_bytes = 0;
        double link0_bytes_ms = 0, other_link0_ms = 0;
        double vram0_bytes_ms = 0, gpu0_rows_ms = 0;
        int64_t resident_blobs = 0, resident_rows = 0;
        int64_t max_main_fetch = -1;
        double in_row_bytes = 0, out_row_bytes = 0;
        std::span<const Peer> peers;
        double cpu_blob_ms = 0, cpu_extra_row_ms = 0;    // first row included in the blob price
        // Optional: the pool's time for each miss alone, in input order, where its kernels are not linear in the rows
        // (a job is the longer of its pass over the blob and its rows' products). cpu_blob_ms stays a pass's price: it
        // opens the pool and scales what a staged expert costs it.
        std::span<const double> cpu_ms;
        int64_t max_cpu_rows = -1;
        double displaced_share = 0, dram_bytes_ms = 0;
        double nvme_bytes = 0, nvme_bytes_ms = 0;
        // Search the counts of whole experts even for two producers, where the default rounds their continuous
        // equilibrium once: a layer of a few misses loses up to half an expert's time to that rounding.
        bool whole = false;
    };
    struct Plan {
        std::vector<Assignment> assignment;    // input order
        std::vector<double> peer_ms;
        double gpu0_ms = 0, link0_ms = 0, cpu_ms = 0, dram_ms = 0, nvme_ms = 0;
        double makespan_ms = INFINITY;    // no feasible assignment
        bool feasible() const { return std::isfinite(makespan_ms); }
    };

    // Reuse storage between layers. The returned plan lives until the next solve.
    // Zero link or pool rate disables that fetch path. Unmeasured compute and
    // DRAM rates add no bound. Each input is the positive row count of one miss.
    const Plan& solve(const Window& w, std::span<const int64_t> rows) {
        auto& out = plan_;
        out.assignment.clear();
        out.peer_ms.clear();
        out.gpu0_ms = out.link0_ms = out.cpu_ms = out.dram_ms = out.nvme_ms = 0;
        out.makespan_ms = INFINITY;
        tail_.clear();
        if ((!rows.empty() && w.blob_bytes <= 0) || (w.nvme_bytes > 0 && w.nvme_bytes_ms <= 0)) return out;
        const size_t n = rows.size();
        if (!w.cpu_ms.empty() && w.cpu_ms.size() != n) return out;
        int64_t total = 0;
        for (auto r : rows) {
            if (r <= 0 || r > INT64_MAX - total) return out;
            total += r;
        }
        const double blob = w.blob_bytes;
        const double activation = w.in_row_bytes + w.out_row_bytes;
        const double loss = std::clamp(w.displaced_share, 0.0, 1.0) * w.cpu_blob_ms;
        const double nvme = time(w.nvme_bytes, w.nvme_bytes_ms);
        const auto gpu = [&](size_t blobs, int64_t extra) {
            return std::max(time((w.resident_blobs + blobs) * blob, w.vram0_bytes_ms),
                            time(w.resident_rows + (double) extra, w.gpu0_rows_ms));
        };
        const auto link = [&](size_t blobs) {
            return w.other_link0_ms + time(blobs * blob, w.link0_bytes_ms);
        };
        const auto pending = [&](size_t i, const Load& load) {
            const Peer& p = w.peers[i];
            return std::max(0.0, load.blobs * blob - p.lead_ms * p.link_bytes_ms);
        };
        const auto traffic = [&](size_t i, const Load& load) {
            return pending(i, load) + (w.peers[i].resident_rows + (double) load.rows) * activation;
        };
        const auto peer = [&](size_t i, const Load& load) {
            const Peer& p = w.peers[i];
            return std::max(time(traffic(i, load), p.link_bytes_ms),
                            time(p.resident_rows + (double) load.rows, p.rows_ms));
        };

        // Preserve the continuous two-producer equilibrium, rounded once at
        // the dispatch boundary. A binding capacity or GPU still needs pricing.
        size_t best = 0;
        bool direct = false;
        if (!w.whole && w.cpu_ms.empty() && n && w.peers.empty() && total == (int64_t) n && w.cpu_blob_ms > 0 &&
            w.link0_bytes_ms > 0 && w.nvme_bytes == 0 && w.dram_bytes_ms <= 0) {
            const double fraction = equilibrium_pcie_fraction(n, w.cpu_blob_ms, blob / w.link0_bytes_ms,
                                                               w.other_link0_ms, w.displaced_share);
            best = (size_t) std::llround(n * fraction);
            const double cpu = best < n ? (n - best) * w.cpu_blob_ms + best * loss : 0;
            direct = fits(best, w.max_main_fetch) && fits(n - best, w.max_cpu_rows) &&
                     gpu(best, best) <= std::max(link(best), cpu);
        }
        out.assignment.resize(n);
        order_.resize(n);
        std::iota(order_.begin(), order_.end(), size_t{0});
        loads_.assign(w.peers.size(), {});
        double peer_finish = 0, activation_bytes = 0;
        for (size_t i = 0; i < loads_.size(); ++i) {
            activation_bytes += w.peers[i].resident_rows * activation;
            peer_finish = std::max(peer_finish, peer(i, loads_[i]));
        }
        if (direct) {
            std::fill_n(out.assignment.begin(), best, Assignment{Owner::MainFetch});
        } else {
            // Each prefix gives the largest row groups to the cards. Schedule
            // each on the first card that can finish it, and price the entire
            // remaining suffix on the pool. No per-candidate copies of the plan.
            std::sort(order_.begin(), order_.end(), [&](size_t a, size_t b) {
                return rows[a] != rows[b] ? rows[a] > rows[b] : a < b;
            });
            // the pool's time for each suffix of the order, where the caller priced the misses one by one
            if (!w.cpu_ms.empty()) {
                tail_.assign(n + 1, 0.0);
                for (size_t i = n; i-- > 0;) tail_[i] = tail_[i + 1] + w.cpu_ms[order_[i]];
            }
            double best_work = INFINITY, dma = activation_bytes + w.nvme_bytes;
            Load main;
            int64_t left = total;
            for (size_t k = 0;; ++k) {
                if ((!left || w.cpu_blob_ms > 0) && fits(left, w.max_cpu_rows)) {
                    // At the last producer's finish all DMA is complete. If the
                    // pool finishes earlier its partial overlap cannot raise
                    // that maximum. Resolve its own time once for the winner.
                    const double cpu = left ? pool(w, k, n - k, left) + loss * (dma / blob) : 0;
                    const double work = std::max({gpu(main.blobs, main.rows), link(main.blobs), peer_finish, cpu});
                    const double dram = time(n * blob + w.nvme_bytes + activation_bytes, w.dram_bytes_ms);
                    const double finish = std::max({work, dram, nvme});
                    if (finish < out.makespan_ms || (finish == out.makespan_ms && work < best_work)) {
                        best = k;
                        best_work = work;
                        out.makespan_ms = finish;
                    }
                }
                if (k == n) break;
                const size_t id = order_[k];
                const auto r = rows[id];
                const Load next = main.with(r);
                double first = w.link0_bytes_ms > 0 && fits(next.blobs, w.max_main_fetch)
                             ? std::max(gpu(next.blobs, next.rows), link(next.blobs)) : INFINITY;
                Assignment pick{Owner::MainFetch};
                for (size_t i = 0; i < loads_.size(); ++i) {
                    const auto& p = w.peers[i];
                    const Load take = loads_[i].with(r);
                    if (p.link_bytes_ms <= 0 || !fits(take.blobs, p.max_take)) continue;
                    const double finish = peer(i, take);
                    if (finish < first) {
                        first = finish;
                        pick = {Owner::PeerFetch, i};
                    }
                }
                if (!std::isfinite(first)) break;
                if (pick.owner == Owner::MainFetch) {
                    main = next;
                    dma += blob;
                } else {
                    auto& load = loads_[pick.peer];
                    const auto take = load.with(r);
                    dma += traffic(pick.peer, take) - traffic(pick.peer, load);
                    activation_bytes += r * activation;
                    load = take;
                    peer_finish = std::max(peer_finish, first);
                }
                left -= r;
                out.assignment[id] = pick;
            }
            if (!out.feasible()) {
                out.assignment.clear();
                return out;
            }
            for (size_t i = best; i < n; ++i) out.assignment[order_[i]] = {};
        }

        // Reconstruct just the chosen prefix. Count even pre-routed reads
        // against the whole layer's DRAM budget, but only overlapping bytes
        // against the pool's displaced share.
        Load main;
        loads_.assign(w.peers.size(), {});
        int64_t left = total;
        for (size_t i = 0; i < best; ++i) {
            const size_t id = order_[i];
            const auto pick = out.assignment[id];
            auto& load = pick.owner == Owner::MainFetch ? main : loads_[pick.peer];
            load = load.with(rows[id]);
            left -= rows[id];
        }
        out.gpu0_ms = gpu(main.blobs, main.rows);
        out.link0_ms = link(main.blobs);
        out.nvme_ms = nvme;
        streams_.clear();
        const auto stage = [&](double bytes, double ms) {
            if (left && loss > 0 && bytes > 0 && ms > 0) streams_.push_back({ms, loss * (bytes / blob)});
        };
        stage(main.blobs * blob, out.link0_ms);
        stage(w.nvme_bytes, nvme);
        double bytes = n * blob + w.nvme_bytes;
        out.peer_ms.resize(loads_.size());
        peer_finish = 0;
        for (size_t i = 0; i < loads_.size(); ++i) {
            const auto& p = w.peers[i];
            bytes += (p.resident_rows + (double) loads_[i].rows) * activation;
            const double dma = traffic(i, loads_[i]);
            stage(dma, time(dma, p.link_bytes_ms));
            out.peer_ms[i] = peer(i, loads_[i]);
            peer_finish = std::max(peer_finish, out.peer_ms[i]);
        }
        out.cpu_ms = overlapped(pool(w, best, n - best, left));
        out.dram_ms = time(bytes, w.dram_bytes_ms);
        out.makespan_ms = std::max({out.cpu_ms, out.gpu0_ms, out.link0_ms, peer_finish, out.dram_ms, nvme});
        return out;
    }

private:
    struct Load {
        size_t blobs = 0;
        int64_t rows = 0;
        Load with(int64_t r) const { return {blobs + 1, rows + r}; }
    };
    struct Stream { double ms, lost; };
    Plan plan_;
    std::vector<size_t> order_;
    std::vector<Load> loads_;
    std::vector<Stream> streams_;
    std::vector<double> tail_;    // [k] the pool's time for the misses from place k of the order on (Window::cpu_ms)

    static double time(double units, double rate) { return rate > 0 ? units / rate : 0; }
    static bool fits(size_t amount, int64_t cap) { return cap < 0 || amount <= (size_t) cap; }
    // The pool's time for the `blobs` misses from place `from` of the order on, `rows` rows in all.
    double pool(const Window& w, size_t from, size_t blobs, int64_t rows) const {
        if (!tail_.empty()) return tail_[from];
        return blobs * w.cpu_blob_ms + (rows - (int64_t) blobs) * w.cpu_extra_row_ms;
    }

    // StagedLoss observes lost * min(1, pool_ms / link_ms). Solve the
    // piecewise linear equation from the last DMA completion backwards.
    double overlapped(double base) {
        std::sort(streams_.begin(), streams_.end(), [](Stream a, Stream b) { return a.ms > b.ms; });
        for (auto s : streams_) base += s.lost;
        double available = 1;
        for (auto s : streams_) {
            if (base >= s.ms * available) break;
            base -= s.lost;
            available -= s.lost / s.ms;
        }
        return base / available;
    }
};

}  // namespace basalt::core::plan
