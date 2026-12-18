// src/models/qwen4exp/serve/qfn_slots.cpp - what a slot's session asks of the engine: its state, cells, running state, prompt
// reads and the facts the shared server reports.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/pinned.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/decode/kv_host_arena.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_read.hpp"
#include "qfn_session.hpp"
#include "slot_read.hpp"

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

namespace {

bool describe_direct_qsa_layer(const basalt::core::QsaState& st, const basalt::core::ModelGeometry& g, int64_t upto,
                               basalt::core::ConversationStore::DirectKvLayer& out, std::string& e) {
    if (st.kv_mode != 1 || st.kv_hybrid || !st.host.present()) {
        e = "direct arena KV requires streamed kv_mode == 1 with authoritative host pools";
        return false;
    }
    const auto s = basalt::kernels::qsa_real_shapes();
    if (upto < 0 || upto > st.max_cells || g.n_head_kv <= 0 || g.head_dim <= 0 || g.idx_key_dim <= 0) {
        e = "direct arena KV: invalid extent or geometry";
        return false;
    }
    const int64_t cells = ((upto + s.page_size - 1) / s.page_size) * s.page_size;
    const int64_t pooled = upto > 0 ? upto / s.idx_block + 1 : 0;
    const int rotated = st.kv_rot && !st.kv_q4 && !st.kv_hybrid && !st.kv_k8v5 ? 16 : 0;
    const int bf16_idx = st.idx_pooled_bf16 ? 32 : 0;
    const uint64_t pooled_elem_bytes = st.idx_pooled_bf16 ? sizeof(uint16_t) : sizeof(float);

    out = {};
    out.format = (st.kv_k8v5 ? 5 : st.kv_fp4 ? 4 : basalt::core::qsa_kv_format(st)) + rotated + bf16_idx;
    out.cells = cells;
    out.heads = g.n_head_kv;
    out.head_dim = g.head_dim;
    out.page_size = s.page_size;
    out.pooled_rows = pooled;
    out.idx_dim = g.idx_key_dim;
    out.rate_row = (uint64_t) g.idx_key_dim * pooled_elem_bytes;

    if (st.kv_k8v5) {
        out.rate_cell[0] = (uint64_t) g.n_head_kv * (uint64_t) basalt::kernels::kv_k8v5_key_bytes_per_head(g.head_dim);
        out.rate_cell[1] = (uint64_t) g.n_head_kv * (uint64_t) basalt::kernels::kv_k8v5_value_bytes_per_head(g.head_dim);
        out.host_ptr[0] = st.host.k_q80;
        out.host_ptr[1] = st.host.v_q51;
    } else if (st.kv_q4) {
        const uint64_t per = (uint64_t) basalt::kernels::kv_q4_bytes_per_head((int) g.head_dim);
        out.rate_cell[0] = (uint64_t) g.n_head_kv * per;
        out.rate_cell[1] = (uint64_t) g.n_head_kv * per;
        out.host_ptr[0] = st.host.k_q4;
        out.host_ptr[1] = st.host.v_q4;
    } else if (st.kv_int8) {
        out.rate_cell[0] = (uint64_t) g.n_head_kv * (uint64_t) g.head_dim;
        out.rate_cell[1] = (uint64_t) g.n_head_kv * (uint64_t) g.head_dim;
        out.rate_cell[2] = (uint64_t) g.n_head_kv * (uint64_t) (g.head_dim / 64) * 2u;
        out.rate_cell[3] = (uint64_t) g.n_head_kv * (uint64_t) (g.head_dim / 64) * 2u;
        out.host_ptr[0] = st.host.k_q;
        out.host_ptr[1] = st.host.v_q;
        out.host_ptr[2] = st.host.k_scale;
        out.host_ptr[3] = st.host.v_scale;
    } else {
        out.rate_cell[0] = (uint64_t) g.n_head_kv * (uint64_t) g.head_dim * 2u;
        out.rate_cell[1] = (uint64_t) g.n_head_kv * (uint64_t) g.head_dim * 2u;
        out.host_ptr[0] = st.host.k_pool;
        out.host_ptr[1] = st.host.v_pool;
    }
    for (int k = 0; k < 4; ++k) {
        if (out.rate_cell[k] > 0 && out.host_ptr[k] == nullptr) {
            e = "direct arena KV: missing authoritative host pool buffer";
            return false;
        }
    }
    return true;
}

bool direct_qsa_backed(const basalt::core::QsaState& st, int64_t cells, int64_t pooled_rows, std::string& e) {
    int64_t have = st.kv_arena ? st.kv_arena->cells() : st.max_cells;
    if (st.kv_group) have = std::min(have, st.kv_group->cells());
    if (st.host_arena) have = std::min(have, st.host_arena->cells());
    if (have < cells || pooled_rows > st.idx_pooled_rows) {
        e = "direct arena KV: " + std::to_string((long long) cells) + " cells needed, " +
            std::to_string((long long) have) + " backed";
        return false;
    }
    return true;
}

}  // namespace

// slot b's state on stage k of a layer split (0: the main card); a start without slots (a KV format whose windows cannot
// batch) has one conversation: each card's own session
basalt::core::SessionState& QfnEngine::stage_state(size_t k, int b) {
    if (bslot_ss.empty()) return k == 0 ? ss : stages[k - 1]->ss;
    return *bslot_ss[k][(size_t) b];
}

basalt::core::SessionState& QfnEngine::slot_state(int b) { return stage_state(0, b); }

// a view of the solo session carrying slot b's state: what the prompt path works on for a prompt read into that slot
void QfnEngine::make_view(basalt::core::SessionState& v, int b, size_t stage) {
    // A start without slots has one conversation, and its state on each card is that card's own session (what
    // `zero_slot` zeroes): a stage's `qsa_ord0` names ordinals of the STAGE's state array, so taking the main card's
    // here hands the stage value-initialised states (no cells, no pools) for every layer it owns.
    const basalt::core::SessionState& t = stage_state(stage, b);
    v = stage == 0 ? ss : stages[stage - 1]->ss;
    v.gdn_state = t.gdn_state;
    v.gdn_conv = t.gdn_conv;
    v.gdn_bf16 = t.gdn_bf16;
    v.gdn_tier2 = t.gdn_tier2;
    v.gdn_host_arena = t.gdn_host_arena;
    v.qsa_states = t.qsa_states;
    if (stage > 0) return;   // the PLE block runs on the stage that holds layer 1
    v.ple_hist = t.ple_hist;
    v.ple.hist = t.ple_hist;
    v.ple_prev[0] = t.ple_prev[0];
    v.ple_prev[1] = t.ple_prev[1];
    v.ple_token = t.ple_token;
    v.ple.token = &v.ple_token;
    v.ple.prev = v.ple_prev;
}

// a request that starts at position 0 finds the slot's state as a new sequence's: zeroed, on every stage
bool QfnEngine::zero_slot(int b, std::string& e) {
    drain_auto_draft();
    if (!commit_settle(e)) return false;
    nvme_clean_clear(b);
    if (batch_adapt) {
        flush_slot_routes(b);
        routes_[b] = {};
    }
    // the windows' deferred commit lands before the slot is zeroed: a bound slot's, or the main session's without slot sessions
    if ((solo_b_ == b || solo()) && !ver.wait_commit(e)) return false;
    if (!mrope_host.empty() && !vis_set(b, {}, {}, false, e)) return false;
    if (df_on) {
        dflash2.zero_session(b);
        if (b > 0 && dflash2.has_rings(b) && !dflash2.detach_rings(b, e)) return false;
    }
    for (size_t k = 0; k <= stages.size(); ++k) {
        basalt::core::SessionState& u = stage_state(k, b);
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        if (&u == &ss || bslot_ss.empty()) basalt::core::session_zero(u, g, nullptr, k == 0 ? main_cs : (void*) stages[k - 1]->stream);
        else basalt::core::slot_state_zero(u, g, k == 0 ? main_cs : (void*) stages[k - 1]->stream);
        if (cudaStreamSynchronize(k == 0 ? main_stream : stages[k - 1]->stream) != cudaSuccess) {
            e = std::string("zeroing slot ") + std::to_string(b) + "'s state: " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    // A subsequent solo_leave() writes solo_bound_'s PLE window back to slot_state(solo_b_); clear it here so a
    // previous conversation's last tokens do not leak into the new conversation's prefill.
    if (solo_bound_ != nullptr && solo_bound_ != &ss && solo_b_ == b) {
        solo_bound_->ple_prev[0] = -1;
        solo_bound_->ple_prev[1] = -1;
        solo_bound_->ple_token = -1;
    }
    return true;
}

// ---- the elastic KV

// The cells slot state `u` needs for `positions`: the positions and the next window.
static int64_t cells_needed(const basalt::core::SessionState& u, int64_t positions) {
    constexpr int MR = basalt::kernels::kVerifySegMaxT;   // a slot's window
    return std::min<int64_t>(positions + 2 * MR + 64, u.max_cells);
}

// The cells a slot backs for `positions`. A pool slot backs what it needs and as many again as it holds, at least a quarter
// of kKvGrowCells and at most kKvGrowCells more, so a conversation that grows maps its cells a few times (each map waits for
// the work in flight and moves experts) while a short one holds little of the expert cache; the solo session takes
// kKvGrowCells at a time.
int64_t QfnEngine::slot_cells(const basalt::core::SessionState& u, int64_t positions) const {
    if (o.batch <= 0) return std::min<int64_t>(positions + kKvGrowCells, u.max_cells);
    const int64_t held = basalt::core::session_kv_cells(u);
    const int64_t grown = std::min<int64_t>(std::max<int64_t>(2 * held, kKvGrowCells / 4), positions + kKvGrowCells);
    return std::min<int64_t>(std::max<int64_t>(cells_needed(u, positions), grown), u.max_cells);
}

Result QfnEngine::slot_kv_back(int b, int64_t positions) {
    if (kv_floor <= 0) return {};
    basalt::core::SessionState& u = slot_state(b);
    // The pool asks for the prompt plus a window, then updates this end before each round.
    // Backing can be several extents ahead. Those unused cells are not CLOCK demand.
    if (qsa_window_end_.size() <= (size_t) b) qsa_window_end_.resize((size_t) b + 1);
    qsa_window_end_[b] = positions;
    const int64_t need = cells_needed(u, positions);
    if (need <= basalt::core::session_kv_cells(u)) return {};
    const bool fresh = !u.kv_extra.empty() && basalt::core::session_kv_cells(u) == 0;   // a slot's state backed from nothing
    std::string ke;
    int64_t cells = slot_cells(u, positions);
    if (fresh && u.gdn_device_arena && !u.gdn_device_home && drive.d.live_pcie_fraction >= 0.0) {
        const auto& arena = *u.gdn_device_arena;
        const uint64_t state = arena.bytes_for(arena.max_cells());
        const uint64_t want = basalt::core::session_kv_grow_bytes(u, cells) + (u.gdn_tier2 ? state : 0);
        // Keep a previous promotion unless the new fit has a competing use for its bytes.
        const bool host = want > (uint64_t) room_above_reserve() &&
                          (u.gdn_tier2 || expert_tail_ms(want + pool_headroom(), true) > 0.0);
        double copy_ms = 0;
        if (!basalt::core::slot_gdn_migrate(u, host, adapt_stream, copy_ms, ke)) return {Status::Error, ke};
    }
    // The host part of streamed KV grows in pinned extents. Prefer the
    // requested window over speculative growth before asking for a park.
    if (const auto bytes = basalt::core::session_kv_host_grow_bytes(u, cells)) {
        bool known = false;
        const auto room = basalt::platform::ram_budget(&known);
        if (known && bytes > room) {
            cells = need;
            const auto required = basalt::core::session_kv_host_grow_bytes(u, need);
            if (required > room) return {Status::Refused, "host KV needs RAM above the reserve", required};
        }
    }
    if (kv_fit(u, cells, ke, true, need)) {
        if (fresh) basalt::core::slot_state_remap(u);
        return {};
    }
    return {kv_short ? Status::Refused : Status::Error, ke};
}

void QfnEngine::slot_kv_trim(int b, int64_t positions) {
    if (positions <= 0) {
        if (batch_adapt) flush_slot_routes(b);
        if ((size_t) b < qsa_window_end_.size()) qsa_window_end_[b] = 0;
        std::erase(quantum_fifo_, b);
        std::erase(quantum_group_, b);
    }
    if (positions <= 0) nvme_clean_clear(b);
    else nvme_clean_invalidate_from(b, positions);
    std::string e;
    if (positions <= 0 && !mrope_host.empty()) vis_set(b, {}, {}, false, e);
    if (positions <= 0 && df_on) {
        dflash2.zero_session(b);
        if (b > 0 && dflash2.has_rings(b)) {
            if (!dflash2.detach_rings(b, e)) basalt::log::warn("basalt serve", "dflash2 detach: %s", e.c_str());
        }
    }
    if (kv_floor > 0) {
        basalt::core::SessionState& u = slot_state(b);
        const int64_t keep = positions <= 0 ? 0 : o.batch > 0 ? cells_needed(u, positions) : positions + kKvGrowCells;
        if (!kv_release(u, keep, e, false, positions <= 0 && b > 0))
            basalt::log::warn("basalt serve", "elastic KV: %s", e.c_str());
        if (positions <= 0 && ver.gdn_ring_mapped_bytes() > 0 && !bslot_ss.empty()) {
            int active_t2 = 0;
            for (const auto& sp_u : bslot_ss[0]) {
                if (sp_u && sp_u->gdn_tier2 && basalt::core::session_kv_cells(*sp_u) > 0) ++active_t2;
            }
            if (active_t2 == 0) {
                if (!kv_drain(e) || !ver.trim_gdn_ring(0, e))
                    basalt::log::warn("basalt serve", "GDN ring trim: %s", e.c_str());
            }
        }
        regrow_due_ = true;
    }
    cobatch_telemetry_note();
    // In kv_mode == 1 the Tier-1 CLOCK pool is shared across slots: when a slot is emptied, evict only this owner's
    // pages (never touching other active slots or shared counters) so its VRAM pages are free immediately.
    if (positions <= 0) {
        if (!ver.wait_commit(e)) basalt::log::warn("basalt serve", "kv trim: %s", e.c_str());
        for (size_t k = 0; k <= stages.size(); ++k) {
            const basalt::core::SessionState& u = stage_state(k, b);
            if (u.qsa_states == nullptr || u.qsa_alloc <= 0) continue;
            const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
            cudaStream_t cs = k == 0 ? main_stream : stages[k - 1]->stream;
            bool any = false;
            for (int64_t j = 0; j < u.qsa_alloc; ++j) {
                const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
                if (st.kv_mode == 1 && st.map.ctl != nullptr) {
                    basalt::kernels::kv_stream_reset_owner(st.map, (void*) cs);
                    any = true;
                }
            }
            if (any) (void) cudaStreamSynchronize(cs);
        }
        // The driver can stop issuing rounds as soon as the last slot leaves.
        if (drive.d.live_pcie_fraction >= 0.0 && !bslot_ss.empty() &&
            std::none_of(bslot_ss[0].begin(), bslot_ss[0].end(),
                         [](const auto& slot) { return basalt::core::session_kv_cells(*slot) > 0; })) {
            qsa_working_pages_ = 0;
            if (kv_drain(e) && plan_clock(0, 0.0, true, e) && cache_regrow(e)) regrow_due_ = false;
            else basalt::log::warn("basalt resource", "idle cache refill: %s", e.c_str());
            planner_telemetry_note();
        }
    }
}

// the cache maps its tail again where the cells left room
void QfnEngine::room_take() {
    std::string e;
    if (regrow_due_ && !cache_regrow(e)) basalt::log::warn("basalt serve", "%s", e.c_str());
    regrow_due_ = false;
}

uint64_t QfnEngine::slot_grow_bytes(int b, int64_t positions) {
    if (kv_floor <= 0 || positions <= 0) return 0;
    auto& u = slot_state(b);
    if (o.batch > 0 && cells_needed(u, positions) <= basalt::core::session_kv_cells(u)) return 0;
    const auto cells = o.batch > 0 ? slot_cells(u, positions)
                                   : std::min<int64_t>(std::max<int64_t>(positions + kKvGrowCells, kv_floor), u.max_cells);
    return basalt::core::session_kv_grow_bytes(u, cells);
}

uint64_t QfnEngine::slot_room_wanted(int b, int64_t positions) {
    if (kv_floor <= 0) return 0;
    const int64_t add = (int64_t) slot_grow_bytes(b, positions);
    const int64_t missing_cache = (xcache.segmented() && xcache.mapped_bytes() < xcache.full_bytes())
                                      ? (xcache.full_bytes() - xcache.mapped_bytes())
                                      : 0;
    const int64_t want = add + missing_cache;
    if (want <= 0) return 0;
    // kv_fit can reclaim down to the mandatory minimum for active KV.
    const auto spare = every_expert_vram() ? prefill_clock_bytes(clock_min_cells()) : 0;
    return parking_shortfall(want, room_above_reserve(), spare);
}

int64_t QfnEngine::room_above_reserve() const {
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    return std::max<int64_t>(0, (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20) - pool_headroom());
}

int64_t QfnEngine::slot_kv_bytes(int b) {
    basalt::core::SessionState& u = slot_state(b);
    return (int64_t) (basalt::core::session_kv_mapped_bytes(u) + basalt::core::session_kv_bytes_for(u, 0));
}

std::string QfnEngine::kv_line(int b) {
    if (kv_floor <= 0) return "KV: whole";
    char line[200];
    std::snprintf(line, sizeof line, "elastic KV: slot %d backs %lld cells, the expert cache %lld of %lld slots", b,
                  (long long) basalt::core::session_kv_cells(slot_state(b)), (long long) xcache.slots(),
                  (long long) xcache.full_slots());
    return line;
}

// ---- the running state and the cells
//
// A layer split's later stages hold their layers' part of a slot's conversation on their own cards: their GDN rows,
// indexer tails and cells are saved and restored with the main card's, or a restore leaves them holding the conversation
// the slot served last.

// stage k's part of slot b's running state: its GDN rows, the PLE's history (on the main card, where the PLE block runs)
// and each of its layers' indexer tail
bool QfnEngine::stage_regions(size_t k, int b, std::vector<basalt::core::DeviceRegion>& out, std::string& e) {
    basalt::core::SessionState& u = stage_state(k, b);
    basalt::core::ConversationStateSizes z;
    if (!basalt::core::conversation_session_sizes(g, u, z, e)) return false;
    out.clear();
    if (u.gdn_conv != nullptr) {
        const size_t sb = (size_t) basalt::core::gdn_rec_bytes(g, u.gdn_bf16);
        const size_t cb = (size_t) basalt::core::gdn_conv_bytes(g);
        for (int64_t j = 0; j < u.gdn_alloc; ++j) {
            const int64_t gi = u.gdn_ord0 + j;
            out.push_back({u.gdn_layer_s(g, gi), sb});
            out.push_back({u.gdn_layer_conv(g, gi), cb});
        }
    } else {
        out.push_back({u.gdn_state, z.gdn});
    }
    if (k == 0 && u.ple_hist) out.push_back({u.ple_hist, z.ple});
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
        out.push_back({st.idx_tail, z.tail});
        out.push_back({st.idx_dead, z.dead});
        out.push_back({st.idx_block_pos, z.block_pos});
    }
    return true;
}

size_t QfnEngine::running_bytes(int b) {
    size_t n = kHeadBytes + demand_.bytes();
    std::vector<basalt::core::DeviceRegion> r;
    std::string err;
    for (size_t k = 0; k <= stages.size(); ++k) {
        if (!stage_regions(k, b, r, err)) return 0;
        n += basalt::core::RunningState::sum(r);
    }
    return n;
}

// every card idle: the windows' commit has landed on the main card, and a later stage's work on its own
bool QfnEngine::cards_idle(const char* what, std::string& e) {
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = std::string(what) + ": " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    return true;
}

// the head holds the PLE hash's last two tokens; the regions: the main card's part, then each later stage's on its card
bool QfnEngine::slot_running_state(int b, int64_t pos, bool save, basalt::core::RunningState& s, std::string& e) {
    finish_window(e);
    basalt::core::SessionState& u = slot_state(b);
    if (save && (!commit_settle(e) || !ver.wait_commit(e) || !cards_idle("running state", e))) return false;   // every stream is idle
    // the head: the PLE hash's last two tokens, then the pictures that start before `pos` (the slot's table rows follow
    // from them)
    // Append the versioned profile to the opaque head. The existing
    // checkpoint allocator, disk formats and stage splitting own its bytes.
    s.head.assign(kHeadBytes + demand_.bytes(), 0);
    if (save) {
        std::memcpy(s.head.data(), u.ple_prev, 2 * sizeof(int32_t));
        if (demand_.size()) {
            auto* dst = s.head.data() + kHeadBytes;
            flush_slot_routes(b);
            demand_.save(routes_[b].profile, dst);
            if (basalt::core::exp_flag("resource_trace", 0))
                basalt::log::info("basalt demand", "save slot=%d pos=%lld bytes=%zu hash=%llx mass=%.3f", b,
                                  (long long) pos, demand_.bytes(), (unsigned long long) basalt::core::fnv1a64(dst, demand_.bytes()),
                                  routes_[b].profile.mass);
        }
        if (!mrope_host.empty()) {
            const SlotVision& sv = vis_slot[(size_t) b];
            if (!vis_head_pack(s.head.data() + 2 * sizeof(int32_t), sv.fold, sv.imgs, pos, vis_open_cell(pos), e)) return false;
        }
    }
    if (!stage_regions(0, b, s.regions, e)) return false;
    s.stream = nullptr;
    s.peer_regions.clear();
    s.further.clear();
    for (size_t k = 1; k <= stages.size(); ++k) {
        basalt::core::RunningState::LaterCard later;
        if (!stage_regions(k, b, later.regions, e)) return false;
        later.stream = stages[k - 1]->stream;
        later.device = stages[k - 1]->dev;
        if (k == 1) {
            s.peer_regions = std::move(later.regions);
            s.peer_stream = later.stream;
            s.peer_device = later.device;
        } else {
            s.further.push_back(std::move(later));
        }
    }
    return true;
}

bool QfnEngine::slot_running_restored(int b, int64_t pos, const uint8_t* head, std::string& e) {
    finish_window(e);
    nvme_clean_invalidate_from(b, pos);
    basalt::core::SessionState& u = slot_state(b);
    if (demand_.size()) {
        flush_slot_routes(b);
        const auto* src = head + kHeadBytes;
        if (!demand_.load(routes_[b].profile, src, demand_.bytes())) {
            e = "invalid routing checkpoint";
            return false;
        }
        if (basalt::core::exp_flag("resource_trace", 0))
            basalt::log::info("basalt demand", "restore slot=%d pos=%lld bytes=%zu hash=%llx mass=%.3f", b,
                              (long long) pos, demand_.bytes(), (unsigned long long) basalt::core::fnv1a64(src, demand_.bytes()),
                              routes_[b].profile.mass);
    }
    std::memcpy(u.ple_prev, head, 2 * sizeof(int32_t));
    if (!mrope_host.empty()) {   // the slot's pictures as the checkpoint held them
        VisFold fold;
        std::vector<VisImg> imgs;
        vis_head_unpack(head + 2 * sizeof(int32_t), fold, imgs);
        // a picture's rows past `pos` are still to be read, or the indexer's open block starts in one: the rows of the
        // table; else the shift
        const bool rows = vis_reads_rows(imgs, vis_open_cell(pos));
        if (!vis_set(b, fold, std::move(imgs), rows, e)) return false;
    }
    // the indexer's spare pooled row is a copy of the partial block's dead keys, on every stage
    const size_t row = (size_t) pos / (size_t) basalt::kernels::qsa_real_shapes().idx_block;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::SessionState& t = stage_state(k, b);
        basalt::core::ConversationStateSizes z;
        if (!basalt::core::conversation_session_sizes(g, t, z, e)) return false;
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; z.dead > 0 && j < t.qsa_alloc; ++j) {
            const basalt::core::QsaState& st = t.qsa_states[t.qsa_ord0 + j];
            const size_t elem_bytes = st.idx_pooled_bf16 ? sizeof(uint16_t) : sizeof(float);
            uint8_t* dst_row = reinterpret_cast<uint8_t*>(st.idx_pooled) + row * (size_t) st.idx_pooled_stride * elem_bytes;
            basalt::kernels::qsa_copy_dead_to_pooled(dst_row, st.idx_dead, g.idx_key_dim, st.idx_pooled_bf16,
                                                     k == 0 ? nullptr : stages[k - 1]->stream);
            if (const cudaError_t se = cudaGetLastError(); se != cudaSuccess) {
                e = std::string("running state: ") + cudaGetErrorString(se);
                return false;
            }
        }
    }
    if (!cards_idle("running state", e)) return false;
    // The existing restore fence has completed any eviction. Issue the
    // pinned refill now, beside the suffix, and publish at a window boundary.
    if (wake_pending_ && xq_stage == 1) {
        if (!xq_advance()) { e = "prefix eviction failed"; return false; }
        ver.flush_post_launch();
    }
    return true;
}

// the cells: each stage's layers in turn, the main card's first, then the draft layer's
size_t QfnEngine::slot_cells_bytes(int b, int64_t positions) {
    size_t n = 0;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::SessionState& u = stage_state(k, b);
        for (int64_t j = 0; j < u.qsa_alloc; ++j)
            n += basalt::core::conversation_kv_bytes(u.qsa_states[u.qsa_ord0 + j], g, positions, true);
    }
    if (draft_cells()) n += basalt::core::conversation_kv_bytes(mtp.kv_state(), g, positions, false);
    return n;
}

bool QfnEngine::slot_save_cells(int b, std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e) {
    finish_window(e);
    if (!commit_settle(e) || !ver.wait_commit(e) || !cards_idle("saving cells", e)) return false;
    kv.clear();
    for (size_t k = 0; k <= stages.size(); ++k) {
        basalt::core::SessionState& u = stage_state(k, b);
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            kv.emplace_back();
            if (!basalt::core::conversation_kv_save(kv.back(), u.qsa_states[u.qsa_ord0 + j], g, positions, true, e)) return false;
        }
    }
    if (draft_cells()) {
        kv.emplace_back();
        if (batch_spec ? !mtp.save_store(b, positions, kv.back(), e)
                       : !mtp.snapshot_main(e) || !basalt::core::conversation_kv_save(kv.back(), mtp.kv_state(), g, positions, false, e))
            return false;
    }
    return true;
}

bool QfnEngine::slot_restore_cells(int b, const std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e) {
    finish_window(e);
    nvme_clean_clear(b);
    size_t layers = 0;
    for (size_t k = 0; k <= stages.size(); ++k) layers += (size_t) stage_state(k, b).qsa_alloc;
    if (kv.size() != layers + (draft_cells() ? 1 : 0)) { e = "cells of another layout"; return false; }
    if (const Result r = slot_kv_back(b, positions); !r.ok()) {   // the cells come in where the slot backs them
        e = r.message;
        return false;
    }
    if (!cards_idle("restoring cells", e)) return false;
    if (!resume_fence(e)) return false;
    size_t i = 0;
    for (size_t k = 0; k <= stages.size(); ++k) {
        basalt::core::SessionState& u = stage_state(k, b);
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; j < u.qsa_alloc; ++j, ++i)
            if (!basalt::core::conversation_kv_restore(kv[i], u.qsa_states[u.qsa_ord0 + j], g, positions, true, e)) return false;
    }
    if (draft_cells()) {   // the draft layer's cells come in through the main sequence, then into the slot's store
        if (!mtp.use_main(e) || !basalt::core::conversation_kv_restore(kv.back(), mtp.kv_state(), g, positions, false, e) ||
            cudaDeviceSynchronize() != cudaSuccess || (batch_spec && !mtp.copy_store(mtp.main_store(), b, positions, e)))
            return false;
    }
    if (df_on) dflash2.restore_session(b, positions);
    if (!cards_idle("restoring cells", e) || !resume_fence(e)) return false;
    resume_ = {};
    return true;
}

void QfnEngine::nvme_clean_clear(int b) {
    if (b >= 0 && (size_t) b < slot_nvme_clean_.size()) slot_nvme_clean_[(size_t) b].clear();
}

void QfnEngine::nvme_clean_invalidate_from(int b, int64_t pos) {
    if (b < 0 || (size_t) b >= slot_nvme_clean_.size() || slot_nvme_clean_[(size_t) b].empty()) return;
    if (pos <= 0 || slot_nvme_extent_cells_ <= 0) {
        slot_nvme_clean_[(size_t) b].clear();
        return;
    }
    const size_t keep = (size_t) (pos / slot_nvme_extent_cells_);
    if (slot_nvme_clean_[(size_t) b].size() > keep) slot_nvme_clean_[(size_t) b].resize(keep);
}

void QfnEngine::nvme_clean_mark(int b, int64_t extent_cells, const std::vector<uint64_t>& ekeys) {
    if (b < 0 || extent_cells <= 0) return;
    if (slot_nvme_extent_cells_ != extent_cells) {
        for (auto& v : slot_nvme_clean_) v.clear();
        slot_nvme_extent_cells_ = extent_cells;
    }
    if ((size_t) b >= slot_nvme_clean_.size()) slot_nvme_clean_.resize((size_t) b + 1);
    slot_nvme_clean_[(size_t) b] = ekeys;
}

bool QfnEngine::slot_direct_arena_kv_capable(int b) const {
    if (!stages.empty() || draft_cells()) return false;
    if (!bslot_ss.empty() && (b < 0 || (size_t) b >= bslot_ss[0].size())) return false;
    const basalt::core::SessionState& u = bslot_ss.empty() ? ss : *bslot_ss[0][(size_t) b];
    if (u.qsa_states == nullptr || u.qsa_alloc <= 0) return false;
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
        if (st.kv_mode != 1 || st.kv_hybrid || !st.host.present()) return false;
    }
    return true;
}

bool QfnEngine::slot_park_direct_arena(int b, basalt::core::ConversationStore& store,
                                       const basalt::core::ConversationCheckpoint& live,
                                       const std::vector<basalt::core::ConversationCheckpoint>& checkpoints,
                                       bool cvec, bool& parked, std::string& e) {
    parked = false;
    if (!store.is_arena() || !slot_direct_arena_kv_capable(b)) {
        e = "direct arena park unavailable for this session";
        return false;
    }
    finish_window(e);
    if (!commit_settle(e) || !ver.wait_commit(e) || !cards_idle("direct arena park", e)) return false;

    basalt::core::SessionState& u = slot_state(b);
    const int64_t positions = (int64_t) live.ids.size();
    basalt::core::ConversationStore::DirectArenaPark req;
    req.cvec = cvec;
    req.live = live;
    req.checkpoints = checkpoints;
    req.layers.resize((size_t) u.qsa_alloc);
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
        if (!describe_direct_qsa_layer(st, g, positions, req.layers[(size_t) j], e)) return false;
        if (!direct_qsa_backed(st, req.layers[(size_t) j].cells, req.layers[(size_t) j].pooled_rows, e)) return false;
    }
    if (slot_nvme_extent_cells_ == (int64_t) store.extent_cells() && b >= 0 &&
        (size_t) b < slot_nvme_clean_.size() && !slot_nvme_clean_[(size_t) b].empty()) {
        req.clean_ekeys = &slot_nvme_clean_[(size_t) b];
    }
    req.read_pooled = [this, &u](size_t li, int64_t row0, int64_t row_count, uint8_t* dst, std::string& ce) -> bool {
        if (row_count <= 0) return true;
        const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + (int64_t) li];
        if (st.idx_pooled == nullptr || row0 < 0 || row0 + row_count > st.idx_pooled_rows) {
            ce = "direct arena park: pooled indexer out of range";
            return false;
        }
        const basalt::core::OnDevice on0(0);
        const size_t elem_bytes = st.idx_pooled_bf16 ? sizeof(uint16_t) : sizeof(float);
        const size_t row_bytes = (size_t) g.idx_key_dim * elem_bytes;
        const size_t stride_bytes = (size_t) st.idx_pooled_stride * elem_bytes;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(st.idx_pooled) + (size_t) row0 * stride_bytes;
        const cudaError_t err_c =
            stride_bytes == row_bytes
                ? basalt::core::device_copy(dst, src, (size_t) row_count * row_bytes, cudaMemcpyDeviceToHost)
                : cudaMemcpy2D(dst, row_bytes, src, stride_bytes, row_bytes, (size_t) row_count,
                               cudaMemcpyDeviceToHost);
        if (err_c != cudaSuccess) {
            ce = std::string("direct arena park pooled D2H: ") + cudaGetErrorString(err_c);
            return false;
        }
        return true;
    };

    std::vector<uint64_t> sealed_ekeys;
    if (!store.put_arena_direct(std::move(req), &sealed_ekeys, e)) return false;
    nvme_clean_mark(b, (int64_t) store.extent_cells(), sealed_ekeys);
    parked = true;
    return true;
}

bool QfnEngine::slot_restore_direct_arena(int b, basalt::core::ConversationStore& store,
                                          const basalt::core::ConversationStore::Match& match,
                                          basalt::core::ConversationCheckpoint& live_out,
                                          std::vector<basalt::core::ConversationCheckpoint>& checkpoints_out,
                                          bool& cvec_out, std::string& e) {
    if (!store.is_arena() || !slot_direct_arena_kv_capable(b)) {
        e = "direct arena resume unavailable for this session";
        return false;
    }
    finish_window(e);
    if (!commit_settle(e) || !ver.wait_commit(e)) return false;

    basalt::core::SessionState& u = slot_state(b);
    basalt::core::ConversationStore::DirectArenaResume req;
    req.prepare = [this, b, &u](int64_t positions, const basalt::core::ConversationCheckpoint& live_ck,
                                const basalt::core::ConversationCheckpoint* root_ck,
                                const std::vector<basalt::core::ConversationStore::DirectKvLayer>& meta,
                                std::vector<basalt::core::ConversationStore::DirectKvLayer>& targets,
                                std::string& pe) -> bool {
        if (meta.size() != (size_t) u.qsa_alloc) {
            pe = "direct arena resume: layer count mismatch";
            return false;
        }
        basalt::core::RunningState rs;
        if (!slot_running_state(b, positions, false, rs, pe)) return false;
        if (live_ck.state_a.size() != rs.bytes()) {
            pe = "direct arena resume: running state has another size";
            return false;
        }
        if (root_ck != nullptr) {
            basalt::core::RunningState rs_root;
            if (!slot_running_state(b, (int64_t) root_ck->ids.size(), false, rs_root, pe)) return false;
            if (root_ck->state_a.size() != rs_root.bytes()) {
                pe = "direct arena resume: root checkpoint state has another size";
                return false;
            }
        }
        targets.resize((size_t) u.qsa_alloc);
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
            if (!describe_direct_qsa_layer(st, g, positions, targets[(size_t) j], pe)) return false;
            const auto& m = meta[(size_t) j];
            const auto& t = targets[(size_t) j];
            if (m.format != t.format || m.cells != t.cells || m.heads != t.heads || m.head_dim != t.head_dim ||
                m.page_size != t.page_size || m.pooled_rows != t.pooled_rows || m.idx_dim != t.idx_dim ||
                m.rate_row != t.rate_row || m.rate_cell[0] != t.rate_cell[0] || m.rate_cell[1] != t.rate_cell[1] ||
                m.rate_cell[2] != t.rate_cell[2] || m.rate_cell[3] != t.rate_cell[3]) {
                pe = "direct arena resume: incompatible K/V layer geometry";
                return false;
            }
        }
        if (const Result r = slot_kv_back(b, positions); !r.ok()) {
            pe = r.message;
            return false;
        }
        if (!cards_idle("direct arena resume", pe)) return false;
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
            if (!direct_qsa_backed(st, targets[(size_t) j].cells, targets[(size_t) j].pooled_rows, pe)) return false;
        }
        return true;
    };
    req.write_pooled = [this, &u](size_t li, int64_t row0, int64_t row_count, const uint8_t* src,
                                  std::string& ce) -> bool {
        if (row_count <= 0) return true;
        const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + (int64_t) li];
        if (st.idx_pooled == nullptr || row0 < 0 || row0 + row_count > st.idx_pooled_rows) {
            ce = "direct arena resume: pooled indexer out of range";
            return false;
        }
        const basalt::core::OnDevice on0(0);
        const size_t elem_bytes = st.idx_pooled_bf16 ? sizeof(uint16_t) : sizeof(float);
        const size_t row_bytes = (size_t) g.idx_key_dim * elem_bytes;
        const size_t stride_bytes = (size_t) st.idx_pooled_stride * elem_bytes;
        uint8_t* dst = reinterpret_cast<uint8_t*>(st.idx_pooled) + (size_t) row0 * stride_bytes;
        const cudaError_t err_c =
            stride_bytes == row_bytes
                ? basalt::core::device_copy(dst, src, (size_t) row_count * row_bytes, cudaMemcpyHostToDevice)
                : cudaMemcpy2D(dst, stride_bytes, src, row_bytes, row_bytes, (size_t) row_count,
                               cudaMemcpyHostToDevice);
        if (err_c != cudaSuccess) {
            ce = std::string("direct arena resume pooled H2D: ") + cudaGetErrorString(err_c);
            return false;
        }
        return true;
    };

    nvme_clean_clear(b);
    if (!store.load_arena_direct(match, req, e)) {
        nvme_clean_clear(b);
        return false;
    }

    // Reset only this owner's pages in the shared Tier-1 VRAM CLOCK pool so subsequent resolves fetch from st.host.
    {
        const basalt::core::OnDevice on0(0);
        bool any = false;
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
            if (st.kv_mode == 1 && st.map.ctl != nullptr) {
                basalt::kernels::kv_stream_reset_owner(st.map, (void*) main_stream);
                any = true;
            }
        }
        if (any && cudaStreamSynchronize(main_stream) != cudaSuccess) {
            e = std::string("direct arena resume residency reset: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (df_on) dflash2.restore_session(b, (int64_t) req.live.ids.size());
    nvme_clean_mark(b, (int64_t) store.extent_cells(), req.loaded_ekeys);
    live_out = std::move(req.live);
    checkpoints_out = std::move(req.checkpoints);
    cvec_out = req.cvec;
    return cards_idle("direct arena resume", e);
}

void QfnEngine::slot_set_history(int b, const int32_t* tokens, int64_t n) {
    { std::string e; finish_window(e); }
    basalt::core::SessionState& u = slot_state(b);
    u.ple_prev[0] = n >= 2 ? tokens[n - 2] : -1;
    u.ple_prev[1] = n >= 1 ? tokens[n - 1] : -1;
    if (df_on && tokens != nullptr && n > 0) dflash2.note_prompt(tokens, n);
}

// ---- the prompt

// Positions [r.pos, r.pos + r.n_tokens) of the slot's prompt.  `r.tokens - r.pos` is the prompt from its first token (the
// engine reads parts of one vector); r.embeddings are the pictures in the part, whose rows the prompt path takes in place
// of their pads' embeddings.  0: read; kReadRefused: no room for the part's pictures, in `e`, and the slot holds what it
// held; else an error in `e` (or a stop the caller found).
int64_t QfnEngine::slot_read(int b, const basalt::model::PrefillRequest& r, std::string& e, QfnSession* self) {
    bool completed = false;
    // the slot's pictures before the part's own, to return to when the part is not read
    struct Pictures {
        bool taken = false, rows = false;
        VisFold fold;
        std::vector<VisImg> imgs;
    } before;
    basalt::core::plan::LoanGuard cleanup([&] {
        sp.should_stop = nullptr;
        sp.embd_rows = nullptr;
        read_no_split_ = false;
        if (completed) return true;
        const bool returned = return_prefill(e);
        const bool released = release_kept_own();
        if (std::exchange(before.taken, false)) {
            std::string restore_error;
            if (!vis_set(b, before.fold, before.imgs, before.rows, restore_error))
                e += "; restoring image state failed: " + restore_error;
        }
        return released && returned;
    });
    finish_window(e);
    if (batch_adapt) flush_slot_routes(b);
    nvme_clean_invalidate_from(b, r.pos);
    last_window_end_ = Clock::time_point{};
    round_rb0_ = Clock::time_point{};
    if (!commit_settle(e) || !ver.wait_commit(e)) return 1;
    if (const cudaError_t pending = cudaGetLastError(); pending != cudaSuccess)
        basalt::log::warn("basalt serve", "a CUDA error was pending before slot %d's read: %s", b, cudaGetErrorString(pending));
    basalt::core::SessionState& slot = slot_state(b);
    basalt::core::SessionState& view = rviews[(size_t) b];
    (void) cudaGetLastError();   // a non-sticky error an earlier call left (the encoder's) is its own, not this read's
    const int32_t* ids32 = r.tokens - r.pos;
    const int64_t last = r.pos + r.total_tokens;   // the prompt's last token: its first window feeds it
    // A picture cut is not another window. Advancing an exclusive
    // peer's eviction on one slice and publishing it on the next would
    // change the placement halfway through the same checkpoint part.
    if (!o.reproducible || !batch_adapt || !routes_[b].prompt.rows)
        apply_pending(o.reproducible || !wake_pending_);
    if (!wake_pending_ && !xq_drain()) { e = "an adaptive refill failed"; return 1; }
    if (r.n_embeddings > 0 && mrope_host.empty()) { e = "qwen4exp: started without --vision"; return kReadFailed; }
    if (!mrope_host.empty()) {
        // a read from an earlier position drops the pictures at or past it, then the part's own join the slot's: one
        // set of table rows for all of them
        const SlotVision& sv = vis_slot[(size_t) b];
        VisFold fold = sv.fold;
        std::vector<VisImg> imgs = sv.imgs;
        const size_t had = imgs.size();
        if (fold.pictures > 0 && r.pos < fold.end) {
            if (r.pos != 0) {
                e = "qwen4exp: a read from " + std::to_string(r.pos) + " starts below pictures the slot holds only the sum of";
                return kReadFailed;
            }
            fold = {};
        }
        imgs.erase(std::remove_if(imgs.begin(), imgs.end(), [&](const VisImg& im) { return im.start >= r.pos; }), imgs.end());
        const bool dropped = imgs.size() != had || fold.pictures != sv.fold.pictures;
        const bool rows = sv.range != 0;
        if (r.n_embeddings > 0) before = {true, rows, fold, imgs};
        int64_t from = r.pos;
        for (int i = 0; i < r.n_embeddings; ++i) {
            const basalt::model::EmbeddingSpan& s = r.embeddings[i];
            if (s.rows == nullptr || s.n_rows <= 0 || s.pos < from || s.pos + s.n_rows > r.pos + r.n_tokens) {
                before.taken = false;
                e = "qwen4exp: a picture's rows lie outside the part or out of order";
                return kReadFailed;
            }
            imgs.push_back({(int32_t) s.pos, s.n_rows, s.grid.nx, s.grid.ny});
            from = s.pos + s.n_rows;
        }
        if ((r.n_embeddings > 0 || dropped) && !vis_set(b, fold, std::move(imgs), r.n_embeddings > 0 || rows, e)) {
            const bool refused = std::exchange(before.taken, false);   // the slot's pictures are as they were
            return refused ? kReadRefused : kReadFailed;
        }
        if (r.n_embeddings > 0) {   // the rows by position, for the prompt path
            row_ptr.assign((size_t) (r.pos + r.n_tokens), nullptr);
            for (int i = 0; i < r.n_embeddings; ++i) {
                const basalt::model::EmbeddingSpan& s = r.embeddings[i];
                for (int j = 0; j < s.n_rows; ++j) row_ptr[(size_t) (s.pos + j)] = s.rows + (size_t) j * (size_t) g.n_embd;
            }
            sp.embd_rows = row_ptr.data();
        }
    }
    const bool own_table = vis_rope_offset(b) != 0;
    if (mtp_on) mtp.set_rope_offset(mtp.main_store(), vis_rope_offset(b));   // the read's draft rows: the main sequence
    read_no_split_ = own_table || sp.embd_rows != nullptr;
    make_view(view, b);
    sp.set_session(view);   // (it waits for the last read's warm-up of the PLE rows: the tokens below may go)
    // a layer split's later stages read into the slot's own state on their cards too, not their solo session
    for (size_t k = 0; k < stages.size(); ++k) {
        make_view(sviews[k][(size_t) b], b, k + 1);
        stages[k]->sp.set_session(sviews[k][(size_t) b]);
    }
    read_ids_.resize((size_t) last + 1);
    for (size_t i = 0; i < read_ids_.size(); ++i) read_ids_[i] = ids32[i];
    // a picture's cells count as picture pads whatever their token, for the PLE hash and the drafters
    for (int i = 0; i < r.n_embeddings; ++i)
        for (int j = 0; j < r.embeddings[i].n_rows; ++j) read_ids_[(size_t) (r.embeddings[i].pos + j)] = o.image_pad_id;
    const int64_t* ids = read_ids_.data();
    if (mtp_on) {
        mtp.set_ple_session(&view);
        if (batch_spec && !mtp.use_store(b, e)) return 1;
        if (!reading_.count(b)) {   // the request's first part: the drafter's row subset learns the prompt
            mtp.set_prompt_len(last + 1);
            mtp.begin_request(ids, last + 1);
        }
    }
    if (df_on && !reading_.count(b)) dflash2.note_prompt(ids32, last + 1);   // its words the draft list lacks
    // A group of admissions has no row plan yet. Defer its rings until the width is known.
    if (((!r.others && !keep_own_) || ver.zero_doorbell() || solo() || turns) &&
        !df_rings_optional(b, r.pos, e, nullptr, true)) return 1;
    df_read_sess = b;
    reading_.insert(b);
    sp.should_stop = [&] { return r.stop && r.stop(); };
    sp.set_ple_warm(ids, r.pos, r.pos + r.n_tokens, last);
    struct Others {
        bool& f;
        ~Others() { f = false; }
    } others{read_others_};
    read_others_ = r.others;
    // a short part (the new message of a chat that continues from a checkpoint, the assistant header) goes through the verify
    // windows, S tokens at a time: the batched path has a high fixed cost per run however few tokens it has, and lends slots it must
    // refill after. A part with picture rows needs the batched path, and so does one read while other slots decode in batch windows.
    int64_t short_cap = o.short_read;
    if (short_cap > 0 && r.n_tokens > short_cap && r.n_tokens <= 512 && pf_parts.size() == 1 && pf_parts[0].first >= 0 &&
        pf_parts[0].own == nullptr && !ss.ple.ready() && !src.complement_ready()) {
        size_t free_b = 0, total_b = 0;
        const int64_t want_w = (r.n_tokens + 255) & ~int64_t{255};
        const auto need = basalt::prefill::Prefill::plan(g, *pf_parts[0].ses, want_w, r.pos + r.n_tokens,
                                                           r.pos == 0 ? 1 : 0, read_depth()).bytes;
        const uint64_t reserve = (uint64_t) std::max<int64_t>(0, o.vram_reserve_mib) << 20;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess &&
            (uint64_t) free_b < reserve + pool_headroom() + need)
            short_cap = 512;
        else
            (void) cudaGetLastError();
    }
    const int64_t eff_short = slot.gdn_tier2 ? std::min<int64_t>(short_cap, 4) : short_cap;
    const bool use_window = o.short_read < 0
                                ? auto_short_read(r.pos, std::max<int64_t>(r.n_tokens, r.text_remaining), slot.gdn_tier2, r.cached_prefix)
                                : r.n_tokens <= eff_short;
    const bool window = self != nullptr && use_window && read_windows_ok(r.pos, r.pos + r.n_tokens);
    const auto read_window = [&] {
        if (demand_.size()) demand_.finish_prompt(routes_[b].profile, routes_[b].prompt);
        // A verify read sees all experts and releases any idle private buffers.
        if (held_read_ && self && self->prompt_read_.get() == held_read_ && r.final_text &&
            r.n_tokens == r.text_remaining && !return_prefill(e, true)) return false;
        QfnRead back(*this, nullptr, nullptr, 0);
        basalt::log::info("basalt resource", "verify read pos=%lld rows=%d", (long long) r.pos, r.n_tokens);
        return back.finish(e) && read_windows(*self, ids, r.pos, r.pos + r.n_tokens, r, e);
    };
    const auto read_prompt = [&] {
        // A batched read may lend the exact destination of a wakeup.
        if (wake_pending_ && !xq_drain()) { e = "prefix refill failed"; return false; }
        const auto start = Clock::now();
        const auto chunks = sp.stats().chunks;
        std::unique_ptr<QfnRead> local;
        auto& owner = self ? self->prompt_read_ : local;
        if (held_read_ && held_read_ != owner.get() && !return_prefill(e)) return false;
        if (!owner || held_read_ != owner.get()) owner = std::make_unique<QfnRead>(*this, &view, ids, last);
        auto& rd = *owner;
        rd.view = &view;
        rd.ids = ids;
        rd.last = last;
        rd.delta_ = r.cached_prefix;
        rd.final_text_ = r.final_text;
        rd.span_end_ = r.pos + r.text_remaining;
        rd.rounds_ = r.decode_rounds;
        if (demand_.size()) {
            // A standalone image call has no rows_after. Its preceding
            // text already named the stopping point for this part.
            auto& stop = routes_[b].prompt.stop;
            const auto end = r.pos + r.n_tokens;
            stop = r.rows_after >= 0 ? end + r.rows_after : std::max(stop, end);
        }
        bool ok = rd.read(r.pos, r.pos + r.n_tokens, [&](int64_t done) { if (r.progress) r.progress((int) (done - r.pos)); }, e, r.interrupt);
        if (!held_read_) owner.reset();
        const auto count = sp.stats().chunks - chunks;
        if (ok && count > 0 && !multi_gpu) {
            const double wall = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            basalt::log::info("basalt resource", "batched read pos=%lld rows=%d chunks=%lld ms=%.3f",
                              (long long) r.pos, r.interrupt && r.interrupt->tokens ? r.interrupt->tokens : r.n_tokens, (long long) count, wall);
        }
        // the read advanced the PLE hash's token window on the view: it is the slot's
        slot.ple_prev[0] = view.ple_prev[0];
        slot.ple_prev[1] = view.ple_prev[1];
        slot.ple_token = view.ple_token;
        return ok;
    };
    const bool ok = slot_read_with_mrope(window, own_table, [&](bool select) {
        if (select) vis_select(b); else vis_unselect();
    }, read_window, read_prompt);
    completed = ok;
    return ok ? 0 : kReadFailed;
}

bool QfnEngine::read_windows_ok(int64_t a, int64_t b) const {
    if (sp.embd_rows != nullptr)
        for (int64_t i = a; i < b; ++i)
            if (sp.embd_rows[i] != nullptr) return false;
    return true;
}

// tokens [a, b) of the slot through its session's windows (solo when it runs alone, else one-segment batch windows: no loan
// of the cache and no stall of a window's worth of other slots): every token is committed and the picks are discarded, then the
// draft layer takes the windows' residuals
bool QfnEngine::read_windows(QfnSession& self, const int64_t* ids, int64_t a, int64_t b, const basalt::model::PrefillRequest& r, std::string& e) {
    verify_read_ = true;
    basalt::core::plan::LoanGuard done([this] { verify_read_ = false; return true; });
    basalt::model::ModelSession* ms = &self;
    std::vector<int32_t> win((size_t) S), nxt((size_t) S);
    const int step_cap = slot_state(self.slot()).gdn_tier2 ? 1 : S;
    for (int64_t q = a; q < b;) {
        if (r.stop && r.stop()) { e = "cancelled"; return false; }
        const auto start = Clock::now();
        const int T = (int) std::min<int64_t>(step_cap, b - q);
        for (int t = 0; t < T; ++t) {
            win[(size_t) t] = (int32_t) ids[q + t];
            nxt[(size_t) t] = (int32_t) ids[q + t + 1];
        }
        int32_t pick = 0;
        basalt::model::DecodeRequest d;
        d.tokens = win.data();
        d.n_tokens = T;
        d.pos = q;
        d.next_token = &pick;
        int keep = T;
        basalt::model::Result res = self.decode_window(d);
        if (res.ok()) res = self.decode_kept(&ms, &keep, 1);
        if (!res.ok()) { e = res.message; return false; }
        if (!commit_settle(e)) return false;
        if (mtp_on) {
            // the draft layer's PLE rows follow the slot's own state when the window ran in a batch
            if (!self.solo_now()) mtp.set_ple_session(bslot_ss[0][(size_t) self.slot()].get());
            const bool ok = mtp.prefill(ver.final_R_all(), nxt.data(), T, q, e);
            if (!self.solo_now()) mtp.set_ple_session(&rviews[(size_t) self.slot()]);
            if (!ok) return false;
        }
        observe_verify_read(step_cap == 1 && slot_state(self.slot()).gdn_tier2, T,
                            std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        q += T;
        if (r.progress) r.progress((int) (q - a));
    }
    return ver.wait_commit(e);
}

bool QfnEngine::read_finish(int b, std::string& e) {
    reading_.erase(b);
    sp.set_ple_warm(nullptr, 0, 0, 0);
    QfnRead rd(*this, nullptr, nullptr, 0);
    bool ok = rd.finish(e);
    if (ok) {
        uint64_t held = 0;
        for (const auto& p : pf_parts) held += p.own_bytes;
        size_t outstanding = 0;
        for (const auto& p : pf_parts) outstanding += p.lent.size();
        for (const auto& st : pstages) outstanding += st->lent.size();
        basalt::log::info("basalt resource", "prompt end slot=%d outstanding_slots=%zu idle_private_bytes=%llu",
                          b, outstanding, (unsigned long long) held);
        if (outstanding || (!keep_own_ && held)) {
            e = "prefill: prompt ended with buffers still lent";
            ok = false;
        }
    }
    sp.set_session(ss);
    for (auto& st : stages) st->sp.set_session(st->ss);
    if (mtp_on) mtp.set_ple_session(&ss);
    return ok;
}

}  // namespace basalt::models::qwen4exp::serve
