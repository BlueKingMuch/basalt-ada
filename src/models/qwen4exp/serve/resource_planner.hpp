#pragma once

#include "basalt/core/plan/rates.hpp"

namespace basalt::models::qwen4exp::serve {

using core::plan::WindowRate;
using core::plan::StagedLoss;
using core::plan::equilibrium_pcie_fraction;
using core::plan::round_windows;
using core::plan::draft_ring_budget;
using core::plan::rings_to_keep;
using core::plan::clock_free_target;
using core::plan::draft_pays;
using core::plan::RoundRate;
using core::plan::DraftChoice;
using core::plan::DraftEvidence;
using core::plan::WindowEvidence;
using core::plan::VerifyReadTiming;
using core::plan::PrefillCost;
using core::plan::parking_shortfall;
using core::plan::loan_loss_ms;
using core::plan::clock_paid_target;
using core::plan::verify_read_pays;
using core::plan::PrefillRead;
using core::plan::prefill_regime;
using core::plan::PrefillTiming;
using core::plan::interleaved_prefill_price;
using core::plan::resident_service_ms;
using core::plan::interleaved_prefill_rows;
using core::plan::DecodeService;
using core::plan::DecodeQuantum;
using core::plan::decode_quantum;
using core::plan::quantum_has_slot;
using core::plan::quantum_refresh;
using core::plan::quantum_rotate;

inline double gdn_cover_ms(double cpu, double tail, double gpu, double staged) {
    return core::plan::state_cover_ms(cpu, tail, gpu, staged);
}

inline double gdn_exposed_ms(double transfer_ms, double other_ms, double cover_ms) {
    return core::plan::state_exposed_ms(transfer_ms, other_ms, cover_ms);
}

inline bool gdn_promotion_pays(double exposed_ms, double expert_ms, int64_t remaining, double kept,
                               double copy_ms, double read_saved_ms = 0.0) {
    return core::plan::state_promotion_pays(exposed_ms, expert_ms, remaining, kept, copy_ms, read_saved_ms);
}

}  // namespace basalt::models::qwen4exp::serve
