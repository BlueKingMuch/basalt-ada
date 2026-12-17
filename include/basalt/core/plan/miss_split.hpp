#pragma once

#include "basalt/core/plan/multi_bus.hpp"

namespace basalt::core::plan {

// What the CPU pool takes for a wave of expert jobs, measured from the waves themselves. A job streams its blob once
// (a pass, bound by the host's memory) and computes one product per row over it (bound by the cores): it takes the
// longer of the two, job_ms(blob, rows) = blob * max(pass, rows * row), both prices per byte so layers of different
// blob sizes share them. A few rows ride on the pass; past pass / row rows the products set the time.
//   * `pass`: the waves of one-row jobs that ran with nothing beside them, which only the pass can bound.
//   * `row`: the other waves that ran alone: what is left of their time once the jobs a pass covers are taken off at
//     the pass's price, over the rows of the others. A job near the turn costs about the same either way, so which
//     side it is counted on matters little.
//   * `staged`: the waves that ran beside transfers reading the same host memory, against what their jobs take alone
//     (StagedLoss: the share of a pass each staged expert costs the pool).
// A row can cost at most a pass (the job run once per row), so that is its price until a wave has shown less: every
// job of several rows then counts as bound by its rows, and its time prices them. A machine that has shown no wave of
// one-row jobs alone yet prices from all its waves at that bound (`bound`): right in sum for what it ran, and
// conservative for the experts with many rows.
struct PoolPrice {
    WindowRate pass;     // ms per byte of a pass
    WindowRate row;      // ms per byte and row of the products
    WindowRate bound;    // ms per byte and row, every row a pass: until a wave of one-row jobs has run alone
    StagedLoss staged;
    int pass_waves = 0;

    static int min_pass_jobs(int workers) { return std::max(2, (workers + 1) / 2); }

    bool measured() const { return pass.units > 0.0 || bound.units > 0.0; }
    double pass_byte_ms() const { return pass.units > 0.0 ? pass.per_unit() : bound.per_unit(); }
    double row_byte_ms() const {
        const double p = pass_byte_ms();
        return row.units > 0.0 && pass.units > 0.0 ? std::min(row.per_unit(), p) : p;
    }
    double pass_ms(double blob_bytes) const { return pass_byte_ms() * blob_bytes; }
    double bytes_per_ms() const {
        const double p = pass_byte_ms();
        return p > 0.0 ? 1.0 / p : 0.0;
    }
    // The rows a pass covers: a job of fewer is bound by the memory, one of more by its products.
    double rows_per_pass() const {
        const double r = row_byte_ms();
        return r > 0.0 ? pass_byte_ms() / r : 1.0;
    }
    double displaced() const { return staged.share(); }
    double job_ms(double blob_bytes, double rows) const {
        return blob_bytes * std::max(pass_byte_ms(), rows * row_byte_ms());
    }
    // An expert of `rows` rows where a job holds `job_rows`: its full jobs and the rest, each a pass of its own.
    double expert_ms(double blob_bytes, int64_t rows, int job_rows) const {
        if (rows <= 0) return 0.0;
        if (job_rows <= 0 || rows <= job_rows) return job_ms(blob_bytes, (double) rows);
        const int64_t full = rows / job_rows, rest = rows % job_rows;
        return (double) full * job_ms(blob_bytes, job_rows) + (rest ? job_ms(blob_bytes, (double) rest) : 0.0);
    }

    // One wave over blobs of `blob_bytes`: its wall time, its jobs by their rows (`jobs_by_rows[r]` jobs of r rows),
    // and the transfers that read host memory beside it (`staged_blobs` over `link_ms`; zero: it ran alone).
    void add(double ms, double blob_bytes, std::span<const int> jobs_by_rows, double link_ms = 0.0, double staged_blobs = 0.0,
             int workers = 1, bool background = false) {
        if (background || ms <= 0.0 || blob_bytes <= 0.0) return;
        const bool alone = staged_blobs <= 0.0;
        const double p = pass_byte_ms(), r = row_byte_ms();
        double jobs = 0, units = 0, covered = 0, row_units = 0;   // all jobs, all rows; jobs a pass covers, rows of the others
        for (size_t rows = 1; rows < jobs_by_rows.size(); ++rows) {
            const double n = jobs_by_rows[rows];
            if (n <= 0.0) continue;
            jobs += n;
            units += n * (double) rows;
            if ((double) rows * r > p) row_units += n * (double) rows;
            else covered += n;
        }
        // Wake latency can dominate a short wave. Keep it out of the
        // bootstrap estimate as well as the steady-state memory price.
        if (jobs < min_pass_jobs(workers)) {
            // Smaller waves can still price rows or staging once calibrated.
            // Neither the pass nor its provisional bound learns from them.
            if ((alone && units == jobs) || !pass.units || jobs < 2) return;
        }
        if (alone && units == jobs) {
            // Clean waves are sparse. Pool their bytes and time so one
            // preemption cannot outweigh the full history on this pool.
            pass.ms += ms;
            pass.units += jobs * blob_bytes;
            ++pass_waves;
            return;
        }
        if (pass.units <= 0.0) {
            bound.add(ms, units * blob_bytes);
            return;
        }
        if (!alone) {
            const double pass_one = p * blob_bytes;
            staged.observe(ms, covered + row_units * r / p, link_ms, staged_blobs, pass_one);
            return;
        }
        if (row_units > 0.0) row.add(ms - covered * p * blob_bytes, row_units * blob_bytes);
    }
};

// One decode layer's misses as the equalizer's window. Rates are per second as the tier holds them; a rate of zero
// leaves its bound out (unmeasured) or closes its path (a link). The cards read a blob from their own memory far faster
// than a link delivers it, and their rows per ms are not measured for the decode kernels: only the main card's memory
// rate bounds its share. A second card's activations cross its link per token whatever the split, so only its result
// rows count per entry.
struct DecodeMisses {
    double blob_bytes = 0;
    double link0 = 0, link1 = 0;       // host-to-device bytes/s; link1 zero without a second card
    double memory0 = 0;                // the main card's memory bytes/s
    int64_t hit_blobs = 0, hit_rows = 0;   // the main card's own experts of the layer
    int64_t peer_rows = 0;             // the second card's own
    int64_t main_room = -1, peer_room = 0;   // blobs each card can take over its link (negative: no bound)
    double row_bytes = 0;              // one result row
    double reading_bytes = 0, disk = 0;    // file reads in flight and their bytes/s
    int job_rows = 1;                  // rows one CPU job holds
};

// `rows`: each miss's rows; `pool_ms`: storage for the pool's price of each, which the window refers to.
inline MultiBusEqualizer::Window decode_window(const DecodeMisses& m, const PoolPrice& price, std::span<const int64_t> rows,
                                               std::vector<double>& pool_ms, MultiBusEqualizer::Peer& peer) {
    MultiBusEqualizer::Window w;
    w.whole = true;   // a layer holds a handful of misses: the best count of whole experts, not a rounded share
    w.blob_bytes = m.blob_bytes;
    w.link0_bytes_ms = m.main_room == 0 ? 0.0 : m.link0 / 1e3;
    w.vram0_bytes_ms = m.memory0 / 1e3;
    w.resident_blobs = m.hit_blobs;
    w.resident_rows = m.hit_rows;
    w.max_main_fetch = m.main_room;
    w.out_row_bytes = m.row_bytes;
    if (m.link1 > 0.0 && m.peer_room > 0) {
        peer = {};
        peer.link_bytes_ms = m.link1 / 1e3;
        peer.resident_rows = m.peer_rows;
        peer.max_take = m.peer_room;
        w.peers = std::span<const MultiBusEqualizer::Peer>(&peer, 1);
    }
    pool_ms.clear();
    if (price.measured()) {
        w.cpu_blob_ms = price.pass_ms(m.blob_bytes);
        for (const int64_t r : rows) pool_ms.push_back(price.expert_ms(m.blob_bytes, r, m.job_rows));
        w.cpu_ms = pool_ms;
    }
    w.displaced_share = price.displaced();
    if (m.reading_bytes > 0.0 && m.disk > 0.0) {
        w.nvme_bytes = m.reading_bytes;
        w.nvme_bytes_ms = m.disk / 1e3;
    }
    return w;
}

}  // namespace basalt::core::plan
