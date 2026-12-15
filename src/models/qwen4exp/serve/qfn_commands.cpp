// src/models/qwen4exp/serve/qfn_commands.cpp - the protocol commands that reach Flash-Next's tiers.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_session.hpp"
#include "basalt/model/batch_check.hpp"
#include "basalt/vision/ffmpeg_api.hpp"
#include "../../../program/tokenizer/unicode_flags.hpp"
#include "../../../program/cli/tokens.hpp"

namespace basalt::models::qwen4exp::serve {

std::vector<QfnSession::PeerState> QfnSession::peer_state() const {
    std::vector<PeerState> out;
    for (size_t i = 0; i < e_.o.peer_devices.size(); ++i) {
        const int dev = e_.o.peer_devices[i];
        const auto& p = e_.tier(i);
        const auto stats = p.slot_stats();
        const auto it = e_.peer_reserves_.find(dev);
        const auto reserve = it == e_.peer_reserves_.end() ? std::max(128, e_.o.peer_reserve_mib) : it->second;
        out.push_back({dev, reserve, stats.allocated, stats.mapped, stats.allocated - stats.mapped,
                       (uint64_t) p.cache().mapped_bytes(), p.valid(), p.seeding() || (!i && e_.ver.head_pending())});
    }
    return out;
}

std::vector<int32_t> QfnEngine::peer_ranking() {
    std::vector<uint8_t> available(host_res.size());
    for (size_t i = 0; i < host_res.size(); ++i)
        available[i] = host_res[i] < 0 && (!src.complement_ready() || src.has_resident(i / g.n_expert, i % g.n_expert));
    for (size_t d = 0; d < o.peer_devices.size(); ++d) {
        const auto& p = tier(d);
        if (!p.valid()) continue;
        for (size_t i = 0; i < available.size(); ++i)
            if (p.residency()[i] >= 0) available[i] = 0;
        for (auto i : p.incoming()) available[i] = 0;
        for (auto [i, slot] : p.unissued()) available[i] = 0;
    }
    if (!demand_.size()) {
        Demand prior;
        prior.reset(g.n_layers, g.n_expert, g.n_expert_used);
        return prior.peer_order({}, {}, available, vram_evicted);
    }
    std::vector<Demand::Active> hot;
    for (int b : planned_slots_) {
        if ((size_t) b >= routes_.size()) continue;
        flush_slot_routes(b);
        hot.push_back({&routes_[b].profile, expected_rows(routes_[b].last_rem_tokens)});
    }
    protect_parked();
    return demand_.peer_order(hot, migration_.parked, available, vram_evicted);
}

bool QfnEngine::refill_peer(size_t index, bool wait, std::string& e) {
    auto& p = tier(index);
    if (!p.valid() || p.asleep()) return true;
    const auto& links = o.peer_link_gbps;
    const double rate = index < links.size() ? links[index] * 1e6 : 0;
    // Spend one typical window of link traffic. Long co-batches amortize it
    // over their slots. The latency target bounds a drain's outstanding DMA.
    const double ms = window_.wall_ms > 0 ? std::min(40.0, window_.wall_ms) : 40.0;
    const uint64_t bytes = std::max<uint64_t>(1, (uint64_t) (rate * ms));
    do {
        bool uploading;
        if (!ver.refill_router(p, bytes, wait, uploading, e)) return false;
        if (uploading) continue;
        if (!index && ver.head_pending()) {
            if (!ver.refill_head(bytes, wait, e)) return false;
        } else if (p.seeding()) {
            if (!p.seed_step(bytes, e)) return false;
            if (wait) p.apply_pending(true);
        } else break;
    } while (wait);
    return true;
}

bool QfnEngine::switch_peer(size_t index, bool attach, int64_t reserve, std::string& e) {
    const int dev = o.peer_devices[index];
    auto& p = tier(index);
    if (attach == p.valid()) return true;
    const auto start = Clock::now();
    ba_join();
    if (!commit_settle(e) || !ver.wait_commit(e) || !return_prefill(e)) return false;
    if (!xq_drain()) { e = "peer: pending primary exchange failed"; return false; }
    for (size_t i = 0; i < o.peer_devices.size(); ++i)
        if (tier(i).valid()) tier(i).apply_pending(true);
    peer_landing = false;
    std::fill(xlanding.begin(), xlanding.end(), 0);
    const auto release = [&]() {
        if (!ver.detach_peer(dev, e)) return false;
        detach_prompt_stages();
        if (!index) {
            sp.set_ring_peer(nullptr);
            sp.set_peer(nullptr, e);
            split_peer_rows = 0;
            drive.d.peer = nullptr;
            peer_due.clear();
            peer_due_lent_n = peer_due_off = 0;
        }
        p.close();
        const basalt::core::OnDevice on(dev);
        cudaMemPool_t pool;
        if (cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess) cudaMemPoolTrimTo(pool, 0);
        (void) cudaGetLastError();
        return true;
    };
    if (!attach) {
        if (!p.evacuate(e) || !release()) return false;
    } else {
        const int64_t keep = std::max<int64_t>(128, reserve < 0 ? o.peer_reserve_mib : reserve);
        if ((uint64_t) keep > (UINT64_MAX >> 20)) { e = "peer reserve exceeds address space"; return false; }
        const auto order = peer_ranking();
        if (!p.prepare(dev, *srcp, g.n_layers, g.n_expert, g.n_embd, g.n_ff, e)) return false;
        if (!index && peer_excl) p.set_exclusive(&src);
        // Allocate real scratch, prompt transport, head and verifier tables first.
        // Size the VMM arena from the remaining live budget including driver rounding.
        if (!ver.attach_peer(&p, e) || (!index && !sp.set_peer(&p, e)) ||
            !p.seed(order, (uint64_t) keep << 20, e)) {
            release();
            return false;
        }
        // Under reproducible placement an interrupted copy may already
        // have returned host slots. Recover their contents before closing.
        if (o.reproducible && !refill_peer(index, true, e)) {
            if (p.evacuate(e)) release();
            return false;
        }
        if (!index) {
            if (p.exclusive()) sp.set_ring_peer(&p);
            split_peer_rows = sp.peer_routed_rows_max();
            drive.d.peer = &p;
        }
        peer_reserves_[dev] = keep;
    }
    rebuild_lanes();
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    basalt::log::info("basalt peer", "CUDA%d %s slots=%lld pending=%zu ms=%.2f first_peer_entries=%lld", dev,
                      attach ? "attached" : "drained", (long long) p.cache().slots(), p.seeding(), ms,
                      (long long) drive.d.peer_entries);
    return true;
}

basalt::model::Result QfnSession::change_peer(int dev, bool attach, int64_t reserve) {
    for (size_t i = 0; i < e_.o.peer_devices.size(); ++i) {
        if (e_.o.peer_devices[i] != dev) continue;
        std::string error;
        if (!e_.switch_peer(i, attach, reserve, error)) return {basalt::model::Status::Refused, error};
        return {};
    }
    return {basalt::model::Status::Refused, "unknown peer"};
}

bool QfnSession::refill_peers() {
    bool more = false;
    for (size_t i = 0; i < e_.o.peer_devices.size(); ++i) {
        auto& p = e_.tier(i);
        if (!p.valid() || p.asleep() || (!p.seeding() && (i || !e_.ver.head_pending()))) continue;
        std::string error;
        if (!e_.refill_peer(i, false, error)) {
            basalt::log::warn("basalt peer", "CUDA%d refill failed: %s", p.device(), error.c_str());
            if (!e_.switch_peer(i, false, -1, error)) basalt::log::error("basalt peer", "%s", error.c_str());
            continue;
        }
        more |= p.seeding() || (!i && e_.ver.head_pending());
    }
    if (!more && e_.stages_detached_) e_.init_prompt_stages();
    return more;
}

int64_t QfnEngine::gpu_slots() const {
    int64_t n = xcache.slots();
    for (const auto& st : stages) n += st->cache.slots();
    if (peer.valid()) n += peer.cache().slots();
    for (const auto& xpe : xpeers)
        if (xpe->valid()) n += xpe->cache().slots();
    return n;
}

// the experts each card holds: the main card's cache, each layer split stage's, each tier card's
std::vector<basalt::model::ModelSession::CardExperts> QfnEngine::cards_experts() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    std::vector<basalt::model::ModelSession::CardExperts> out{{dev, (int64_t) xcache.slots(), (uint64_t) xcache.mapped_bytes()}};
    for (const auto& st : stages) out.push_back({st->dev, (int64_t) st->cache.slots(), (uint64_t) st->cache.mapped_bytes()});
    if (peer.valid()) out.push_back({peer.device(), (int64_t) peer.cache().slots(), (uint64_t) peer.cache().mapped_bytes()});
    for (const auto& xpe : xpeers)
        if (xpe->valid()) out.push_back({xpe->device(), (int64_t) xpe->cache().slots(), (uint64_t) xpe->cache().mapped_bytes()});
    return out;
}

basalt::program::serve::LookupCounts QfnEngine::lookup_counts() {
    const basalt::core::ExpertDispatch& d = drive.d;   // DONE's counts (done_counts)
    return {d.cache_hits, d.cache_hits + d.cache_admitted + d.cache_refused, d.offload_entries, src.file_reads()};
}

// a sampled expert's home as the start's tier report (report_expert_tiers) counts it: a card's cache, the peer tier, RAM, the file
bool QfnEngine::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    basalt::core::ExpertMapTally& m = drive.d.map;
    if (!m.is_open()) m.open((int) g.n_layers, (int) g.n_expert);
    total = m.total();
    const bool ram_ok = srcp == &src && src.complement_ready(), arena = srcp != &src;
    homes.clear();
    for (const int32_t p : m.pairs()) {
        const int64_t l = p / g.n_expert, e = p % g.n_expert;
        bool on_gpu = (size_t) p < host_res.size() && host_res[(size_t) p] >= 0;
        for (const auto& st : stages) on_gpu = on_gpu || st->cache.slot_of(l, e) >= 0;
        bool on_peer = peer.valid() && peer.has(l, e);
        for (const auto& xpe : xpeers) on_peer = on_peer || (xpe->valid() && xpe->has(l, e));
        homes.push_back((uint8_t) (on_gpu ? basalt::core::ExpertHome::Vram : on_peer ? basalt::core::ExpertHome::Peer
                                   : arena || (ram_ok && src.has_resident(l, e)) ? basalt::core::ExpertHome::Ram
                                                                                 : basalt::core::ExpertHome::File));
    }
    m.take(routed);
    return true;
}


basalt::model::Result QfnEngine::probe_env(basalt::program::ProbeEnv& penv) {
    ba_join();
    penv.pool = &pool;
    penv.ram_blob = [this](int64_t l, int64_t e) { return srcp->resident_blob(l, e); };
    if (const basalt::kernels::cpu::ExpertLayout& lay = basalt::kernels::cpu::expert_layout(); lay.native) penv.fmt = lay.fmt;
    penv.peer_device = peer.valid() ? peer.device() : -1;
    penv.peer_path = basalt::models::qwen4exp::make_probe_peer_path();
    penv.n_layers = g.n_layers;
    penv.n_expert = g.n_expert;
    return {};
}

bool QfnEngine::sleep_cache(bool down, int64_t& slots_now, std::string& verr) {
    // Every peer card's tier goes too.  SLEEP then drops the RAM copy's registration with the driver (a process
    // checkpoint would map the copy into every context again on restore); WAKE registers it again while
    // all caches refill from the ranges already back.  A tier or a registration that cannot come back
    // fails WAKE: the server then starts the engine again.
    // A tier with no published slot cannot be represented by sleep's
    // saved residency. Settle this idle ownership transfer before unpinning.
    if (down) {
        for (size_t i = 0; i < o.peer_devices.size(); ++i)
            if (tier(i).seeding() && !refill_peer(i, true, verr)) return false;
    }
    std::string reply, uerr;
    const auto tp = Clock::now();
    const bool repin = !down && src.complement_unpinned();
    std::function<bool(const void*, uint64_t)> ready;
    if (repin) {
        src.repin_start(4);
        ready = [this](const void* p, uint64_t n) { return src.repin_wait(p, n); };
    }
    std::vector<basalt::core::PeerExperts*> all_peers;
    if (peer.valid()) all_peers.push_back(&peer);
    for (auto& xpe : xpeers)
        if (xpe && xpe->valid()) all_peers.push_back(xpe.get());
    std::vector<uint8_t> peer_ok(all_peers.size(), 1);
    std::vector<std::string> perrs(all_peers.size());
    for (size_t i = 0; i < all_peers.size(); ++i)
        peer_ok[i] = (uint8_t) (down ? all_peers[i]->sleep(perrs[i]) : all_peers[i]->wake(perrs[i], ready));
    vram_command(down ? "VRAM " + std::to_string(1ll << 30) : std::string("VRAM"), verr, true, &reply);
    if (repin) {
        if (!src.repin_finish(uerr) && verr.empty()) verr = "WAKE: " + uerr;
        basalt::log::info("basalt serve", "WAKE: the RAM copy registered again beside the caches' refill "
                          "in %.0f ms", std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
    }
    if (down && verr.empty() && src.complement_ready()) {
        const auto tu = Clock::now();
        if (src.unpin_complement(uerr))
            basalt::log::info("basalt serve", "SLEEP: the RAM copy's registration dropped in %.0f ms",
                              std::chrono::duration<double, std::milli>(Clock::now() - tu).count());
        else
            basalt::log::info("basalt serve", "SLEEP: the RAM copy stays registered (%s)", uerr.c_str());
    }
    bool any_peer_fail = false;
    for (size_t i = 0; i < all_peers.size(); ++i) {
        if (!down && peer_ok[i] && !all_peers[i]->wake_wait(perrs[i])) peer_ok[i] = 0;
        if (!peer_ok[i]) {
            any_peer_fail = true;
            if (!down) {
                if (verr.empty()) verr = "WAKE: the peer card's tier could not come back (" + perrs[i] + ")";
            } else {
                basalt::log::warn("basalt serve", "SLEEP: the peer tier on CUDA%d stays as it is (%s)",
                                  all_peers[i]->device(), perrs[i].c_str());
            }
        }
    }
    if (!all_peers.empty() && !any_peer_fail) {
        basalt::log::info("basalt serve", "%s: the peer tier%s %s; %.0f ms with the main cache",
                          (down ? "SLEEP" : "WAKE"), all_peers.size() > 1 ? "s" : "",
                          down ? "gave VRAM back" : "is back",
                          std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
    }
    slots_now = gpu_slots();
    return verr.empty();
}

bool QfnEngine::vram_reserve(int64_t mib, int64_t& slots_now, std::string& e) {
    const bool ok = vram_command(mib < 0 ? std::string("VRAM") : "VRAM " + std::to_string(mib), e, false, nullptr);
    slots_now = gpu_slots();
    return ok;
}

QfnEngine::~QfnEngine() {
    ba_join();
    {
        const basalt::core::OnDevice on0(0);
        if (adapt_stream != nullptr) (void) cudaStreamSynchronize(adapt_stream);
        (void) cudaDeviceSynchronize();
        if (refill_start != nullptr) { cudaEventDestroy(refill_start); refill_start = nullptr; }
        if (adapt_ev != nullptr) { cudaEventDestroy(adapt_ev); adapt_ev = nullptr; }
        if (adapt_stream != nullptr) { cudaStreamDestroy(adapt_stream); adapt_stream = nullptr; }
        if (pair_snap != nullptr) { cudaFree(pair_snap); pair_snap = nullptr; }
        if (vis_own_buf_ != nullptr) { cudaFree(vis_own_buf_); vis_own_buf_ = nullptr; }
    }
    for (auto& st : stages) {
        const basalt::core::OnDevice on(st->dev);
        (void) cudaDeviceSynchronize();
    }
    (void) release_kept_own();
    for (float* hh : hand_hosts)
        if (hh != nullptr) cudaFreeHost(hh);
    hand_hosts.clear();
    if (hb_host != nullptr) { cudaFreeHost(hb_host); hb_host = nullptr; }
    if (d_hist != nullptr) {
        const basalt::core::OnDevice on_h(hist_dev >= 0 ? hist_dev : 0);
        cudaFree(d_hist);
        d_hist = nullptr;
    }
    for (auto& [d, p] : fixed_res_d) {
        if (p == nullptr) continue;
        const basalt::core::OnDevice on(d);
        cudaFree(p);
    }
    fixed_res_d.clear();
}

void QfnEngine::at_exit() {
    ba_join();
    apply_pending(true);
    (void) xq_drain();
    for (int st = 0; st < std::max(n_stages, 1); ++st)
        for (const std::string& r : stage_ver(st).route_report()) basalt::log::info("basalt serve", "%s", r.c_str());
    save_profile("exit");   // QUIT, or the server closed stdin
}

void QfnEngine::planner_telemetry_note() {
    if (drive.d.live_pcie_fraction < 0.0 || bslot_ss.empty()) return;
    int tier1 = 0;
    for (const auto& slot : bslot_ss[0])
        if (!slot->gdn_tier2 && basalt::core::session_kv_cells(*slot) > 0) ++tier1;
    const auto* arena = ss.qsa_states[ss.qsa_primary()].clock_arena;
    const int pages = arena != nullptr ? (int) arena->cells() : 0;
    const int pcie = drive.d.pcie_num;
    if (tier1 == planner_tier1_sent && pages == planner_qsa_sent && pcie == planner_pcie_sent &&
        quantum_size_ == planner_quantum_sent) return;
    planner_tier1_sent = tier1;
    planner_qsa_sent = pages;
    planner_pcie_sent = pcie;
    planner_quantum_sent = quantum_size_;
    std::printf("INFO planner_gdn_tier1=%d planner_qsa_pages=%d planner_pcie_fraction=%.6f planner_quantum=%d "
                "planner_mode=%s\n", tier1, pages, drive.d.live_pcie_fraction, quantum_size_,
                quantum_width_ > 0 ? "quantum" : "ring");
    std::fflush(stdout);
}

void QfnEngine::cobatch_telemetry_note() {
    planner_telemetry_note();
    const int t2 = ver.gdn_tier2_slots();
    const double ring_mib = (double) ver.gdn_ring_mapped_bytes() / 1048576.0;
    const int ring10 = (int) std::llround(ring_mib * 10.0);
    const int df2 = df_on ? dflash2.active_rings() : 0;
    const int qsa = ver.qsa_subslices();
    if (t2 == cobatch_t2_sent && ring10 == cobatch_ring10_sent && df2 == cobatch_df2_sent && qsa == cobatch_qsa_sent)
        return;
    cobatch_t2_sent = t2;
    cobatch_ring10_sent = ring10;
    cobatch_df2_sent = df2;
    cobatch_qsa_sent = qsa;
    std::printf("INFO gdn_tier2_slots=%d gdn_ring_mib=%.1f df2_rings_active=%d qsa_subslices=%d\n",
                t2, ring_mib, df2, qsa);
    std::fflush(stdout);
}

// what the server's Monitor tab shows (the server skips unknown lines until READY): the engine's own INFO words
std::string QfnEngine::info_words() {
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    // "Experts in VRAM" is every stage's cache, not one card's.  The caches hold disjoint pairs, so they add.
    const int64_t slots_primary = (int64_t) xcache.slots();
    const int64_t mib_primary = (int64_t) (xcache.bytes() >> 20);
    const int64_t slots_all = gpu_slots();
    int64_t mib_all = mib_primary;
    for (const auto& st : stages) mib_all += (int64_t) (st->cache.bytes() >> 20);
    const int t2_slots = ver.gdn_tier2_slots();
    const double ring_mib = (double) ver.gdn_ring_mapped_bytes() / 1048576.0;
    const int df2_rings = df_on ? dflash2.active_rings() : 0;
    const int qsa_slices = ver.qsa_subslices();
    cobatch_t2_sent = t2_slots;
    cobatch_ring10_sent = (int) std::llround(ring_mib * 10.0);
    cobatch_df2_sent = df2_rings;
    cobatch_qsa_sent = qsa_slices;
    char line[1400];
    std::snprintf(line, sizeof line,
                  "kv=%s kv_resident=%lld expert_slots=%lld expert_cache_mib=%lld "
                  "expert_slots_primary=%lld expert_cache_primary_mib=%lld spec=%d "
                  "mtp_max=%d lookup=%d vram_free_mib=%lld cvec=%s arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                  "conversation_cache_mib=%lld conversation_cache_slots=%d "
                  "conversation_cache_min_free_mib=%lld conversation_cache_min_tokens=%d tail_role_token=%lld vram_elastic=%d "
                  "ram_experts_mib=%lld kv_host_mib=%lld "
                  "gdn_tier2_slots=%d gdn_ring_mib=%.1f df2_rings_active=%d qsa_subslices=%d ",
                  o.kv.c_str(),
                  (long long) (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1
                                   ? (ss.qsa_states[ss.qsa_primary()].clock_arena
                                          ? ss.qsa_states[ss.qsa_primary()].clock_arena->cells()
                                          : ss.qsa_states[ss.qsa_primary()].n_slots) * basalt::kernels::qsa_real_shapes().page_size : 0),
                  (long long) slots_all, (long long) mib_all,
                  (long long) slots_primary, (long long) mib_primary,
                  o.spec, o.mtp_max_t,
                  o.suffix_draft, (long long) (free_b >> 20), cvec_summary.c_str(),
                  (long long) ((o.mmap_experts ? src.resident_bytes() : basalt::kernels::cpu::expert_layout().total) >> 20),
                  pool.workers(), o.pcie_frac,
                  (long long) o.conversation_cache_mib, o.conversation_slots_auto ? 0 : o.conversation_cache_slots,
                  (long long) o.conversation_cache_min_free_mib, o.conversation_cache_min_tokens, (long long) o.tail_role_token,
                  o.vram_elastic && xcache.segmented() ? 1 : 0,
                  // the experts held in RAM: the pinned copy, or the arena of all of them; none when the file's pages are read
                  (long long) ((srcp == &src ? (src.complement_ready() ? src.resident_bytes() : 0)
                                             : basalt::kernels::cpu::expert_layout().total) >> 20),
                  (long long) (basalt::core::qsa_kv_host_bytes() >> 20),
                  t2_slots, ring_mib, df2_rings, qsa_slices);
    return line;
}

// The engine's start: what loaded stays where it is; the verifier, the prompt path, the tiers and the slots' sessions are made
// here, and the shared server takes over (it says READY once the sessions are prepared).
int QfnEngine::init() {
    if (const int code = init_prompt()) return code;
    if (const int code = init_verify()) return code;
    if (const int code = init_tiers()) return code;
    if (const int code = init_memory()) return code;
    if (const int code = capture_windows()) return code;
    return init_slots();   // (it reads what the tiers and the windows set: the adaptive tier, the window width)
}

int run(Context& context) {
    QfnEngine engine(context);
    if (const int code = engine.init()) return code;
    return engine.serve();
}

}  // namespace basalt::models::qwen4exp::serve
