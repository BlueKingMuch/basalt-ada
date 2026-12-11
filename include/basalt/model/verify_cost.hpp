// include/basalt/model/verify_cost.hpp - what a verify window costs a model by physics, before any window is timed.
//
// A window of N slots and R rows reads the weights every row shares once, each slot's own state once, each row's own
// work, the distinct routed experts its rows pick, and each slot's cached keys and values (once for the slot's segment or
// once per row, as the model's attention reads them). Each term is bytes over the rate of the memory that serves them, or
// work over the card's matrix rate. The serve planner (program/serve/draft_cost.hpp) starts from these terms and fits the
// windows it measures against the same terms.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::model {

struct VerifyCostPrior {
    double dram_bytes_ms = 0;       ///< the card's memory bandwidth, bytes per ms
    double flops_ms = 0;            ///< the card's matrix rate for the window's executed type, FLOP per ms
    double fixed_bytes = 0;         ///< read once a window whatever its rows: dense weights, shared experts, head
    double slot_bytes = 0;          ///< read and written once a window per slot: recurrent state and its commit
    double row_bytes = 0;           ///< moved per row: activations, the row's logits
    double row_flops = 0;           ///< computed per row: 2 FLOP per active parameter
    int n_expert = 0, k_expert = 0; ///< routed experts a layer has and a row picks (0: a dense model)
    double expert_bytes = 0;        ///< one routed expert over every MoE layer, as stored
    double expert_card_share = 1;   ///< share of a window's distinct experts the card serves from its own memory
    double expert_off_ms = 0;       ///< ms one distinct expert (every layer) costs served off the card (RAM, bus, CPU)
    // the cached keys and values a slot's window reads, per cell of its context
    double kv_seg_bytes = 0;        ///< read once for the slot's segment, every cell (attention whose row tile shares the reads)
    double kv_seg_win_bytes = 0;    ///< read once for the segment, the last kv_seg_win_cells cells (sliding-window layers)
    int64_t kv_seg_win_cells = 0;
    double kv_row_bytes = 0;        ///< read per row, at most kv_row_cells cells (a sparse selection)
    int64_t kv_row_cells = 0;       ///< 0: every cell
    double kv_scan_bytes = 0;       ///< read per row, every cell (an indexer scoring the whole context)
    // the drafter
    bool draft_chain = false;       ///< drafts come one step at a time (a chain); else one pass makes a slot's whole block
    double draft_fixed_bytes = 0;   ///< read once a pass: the drafter's weights
    double draft_slot_bytes = 0;    ///< per drafting slot a pass: its draft context
    double draft_step_bytes = 0;    ///< a chain's step past the first, every slot at once: the step's weights

    bool valid() const { return dram_bytes_ms > 0.0; }
    double mem_ms(double bytes) const { return dram_bytes_ms > 0.0 ? bytes / dram_bytes_ms : 0.0; }
    double fixed_ms() const { return mem_ms(fixed_bytes); }
    double slot_ms() const { return mem_ms(slot_bytes); }
    /// A row's own bytes and its work run on different units, one after the other in the row's kernels.
    double row_ms() const { return mem_ms(row_bytes) + (flops_ms > 0.0 ? row_flops / flops_ms : 0.0); }
    /// One distinct expert, by the share the card serves and the share served off it.
    double expert_ms() const {
        const double card = std::clamp(expert_card_share, 0.0, 1.0);
        return card * mem_ms(expert_bytes) + (1.0 - card) * expert_off_ms;
    }
    /// The bytes a slot at `cells` of context reads once for its segment, and per row of it.
    double kv_segment(int64_t cells) const {
        const int64_t win = kv_seg_win_cells > 0 ? std::min(cells, kv_seg_win_cells) : cells;
        return kv_seg_bytes * (double) cells + kv_seg_win_bytes * (double) win;
    }
    double kv_row(int64_t cells) const {
        const int64_t sel = kv_row_cells > 0 ? std::min(cells, kv_row_cells) : cells;
        return kv_row_bytes * (double) sel + kv_scan_bytes * (double) cells;
    }
    double draft_fixed_ms() const { return mem_ms(draft_fixed_bytes); }
    double draft_slot_ms() const { return mem_ms(draft_slot_bytes); }
    double draft_step_ms() const { return mem_ms(draft_step_bytes); }
};

}  // namespace basalt::model
