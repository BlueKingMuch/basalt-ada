// src/models/qwen4exp/serve/kv.cpp - kv operations.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_engine.hpp"

namespace basalt::models::qwen4exp::serve {

// the expert cache never shrinks below the slots the prompt path's smallest loan needs (a 256-token chunk, and
// the 128 slots a loan leaves), so the next prompt can always be read
int64_t QfnEngine::cache_floor_slots() {
    if (pf_parts.empty() || pf_parts[0].first < 0) return 0;
    const int64_t k = part_slots(pf_parts[0], 256);
    int64_t f = k + 128;
    if (o.prefill_auto) f = std::max<int64_t>(f, (k * 100 + auto_lend_pct - 1) / auto_lend_pct);
    return std::min<int64_t>(f, xcache.full_slots());
}

// The elastic KV's ceiling: the cells all sessions can back together before the expert cache would go below its
// floor - what they back now, plus what the free VRAM above the reserve and the window graphs' headroom, the
// cache's tail down to the floor and the CLOCK pool above its minimum pay for (kv_fit's test, in what it takes
// before it refuses a request).  -1 without an elastic KV.
int64_t QfnEngine::kv_ceiling() {
    if (kv_floor <= 0) return -1;
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    int64_t spare = std::max<int64_t>(0, (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20) - pool_headroom());
    if (const int64_t least = clock_min_cells(); least > 0) spare += (int64_t) prefill_clock_bytes(least);
    if (xcache.segmented()) {
        const int64_t gran = (int64_t) std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
        spare += gran * basalt::program::kv_cache_spare_granules(
                            xcache.mapped_bytes(), gran, cache_floor_slots(),
                            [&](int64_t keep) { return xcache.slots_after_shrink(keep); });
    }
    std::vector<basalt::core::SessionState*> sess = {&ss};
    for (size_t b = 0; !bslot_ss.empty() && b < bslot_ss[0].size(); ++b)
        if (bslot_ss[0][b].get() != &ss) sess.push_back(bslot_ss[0][b].get());
    std::vector<int64_t> backed, max_cells;
    for (const basalt::core::SessionState* s : sess) {
        backed.push_back(basalt::core::session_kv_cells(*s));
        max_cells.push_back(s->max_cells);
    }
    return basalt::program::kv_ceiling_cells(backed, max_cells, spare, [&](size_t i, int64_t cells) {
        return (int64_t) basalt::core::session_kv_grow_bytes(*sess[i], cells);
    });
}

// the server's copy of the ceiling, sent again whenever it moves
void QfnEngine::kv_ceiling_note() {
    cobatch_telemetry_note();
    const int64_t n = kv_ceiling();
    if (n < 0 || n == kv_ceiling_sent) return;
    kv_ceiling_sent = n;
    std::printf("INFO elastic_kv_ceiling=%lld\n", (long long) n);
    std::fflush(stdout);
}

// The experts the decoding slots routed lately leave CUDA0's slots from `first` on, which a prompt's loan or the
// KV is about to take: each trades places with a less-routed expert of its layer below `first` that has a RAM
// copy (a slot keeps its layer's size; the experts from `first` on come back from RAM).  One blob copy per
// trade; the table is uploaded by the caller.  `why` names the taker for the log.  `lent_out`: entries whose
// slots a loan still out holds (the prompt path's buffers, no expert), so their experts are copied from RAM.
bool QfnEngine::move_routed_below(int64_t first, const char* why, std::string& e,
                                const std::vector<serve_loans::LentEntry>* lent_out) {

    if (drive.d.usage.empty() || srcp != &src || !src.complement_ready() || multi_gpu || first <= 0 ||
        first >= xcache.slots())
        return true;
    const auto t0 = Clock::now();
    const auto& lay = basalt::kernels::cpu::expert_layout();
    int64_t moved = 0, routed = 0, from_ram = 0;
    std::vector<uint8_t> out_of;
    if (lent_out != nullptr && !lent_out->empty()) {
        out_of.assign(host_res.size(), 0);
        for (const auto& [i, slot] : *lent_out) out_of[(size_t) i] = 1;
    }
    std::vector<uint8_t> in_ram((size_t) g.n_expert);
    std::vector<serve_loans::RoutedTrade> trades;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const float* u = drive.d.usage.data() + (size_t) (l * g.n_expert);
        int32_t* r = host_res.data() + (size_t) (l * g.n_expert);
        for (int64_t ex = 0; ex < g.n_expert; ++ex) in_ram[(size_t) ex] = src.has_resident(l, ex) ? 1 : 0;
        trades.clear();
        routed += serve_loans::plan_routed_trades(u, r, in_ram.data(),
                                                  out_of.empty() ? nullptr : out_of.data() + (size_t) (l * g.n_expert),
                                                  (int32_t) g.n_expert, first, trades);
        for (const serve_loans::RoutedTrade& t : trades) {
            const void* from = xcache.device_slot(t.from);
            cudaMemcpyKind kind = cudaMemcpyDeviceToDevice;
            if (t.from_ram) {
                if ((from = srcp->blob(l, t.hot)) == nullptr) {
                    e = "moving an expert out of the cache's tail: its RAM copy is gone";
                    return false;
                }
                kind = cudaMemcpyHostToDevice;
                ++from_ram;
            }
            if (cudaMemcpyAsync(xcache.device_slot(t.to), from, (size_t) lay.blob_bytes(l), kind, adapt_stream) !=
                cudaSuccess) {
                e = std::string("moving an expert out of the cache's tail: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            r[t.hot] = t.to;
            r[t.cold] = t.from;
            ++moved;
        }
    }
    if (moved > 0 && cudaStreamSynchronize(adapt_stream) != cudaSuccess) {
        e = std::string("moving experts out of the cache's tail: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const std::string ram_note = from_ram > 0 ? std::to_string(from_ram) + " from RAM, " : std::string();
    basalt::log::info("basalt batch", "%s: %lld of the %lld routed experts in the cache's last %lld slots moved "
                         "below them (%s%.1f ms)", why, (long long) moved, (long long) routed,
                 (long long) (xcache.slots() - first), ram_note.c_str(),
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

bool QfnEngine::kv_drain(std::string& e) {
    if (!ver.wait_commit(e)) return false;
    apply_pending(true);
    if (!xq_drain()) { e = "elastic KV: an adaptive swap failed"; return false; }
    if (!return_prefill(e)) return false;
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) { e = "elastic KV: a prompt's loan is still out"; return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("elastic KV: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

// maps the cache's tail again as far as the free VRAM above the reserve allows, and refills the slots it gets
// back: each with the expert it held, or (when that one is resident again, or has no RAM copy any more) the
// layer's most-routed expert that no GPU holds and RAM does
bool QfnEngine::cache_regrow(std::string& e) {
    if (!xcache.segmented() || xcache.mapped_bytes() >= xcache.full_bytes()) return true;
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const int64_t room = (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20) - pool_headroom();   // (the graphs' room stays free)
    if (room <= 0) return true;
    if (!return_prefill(e)) return false;
    std::string gerr;
    (void) xcache.grow(xcache.mapped_bytes() + room, gerr);   // what it could not map stays with the driver
    const int64_t live = xcache.slots();
    std::vector<uint8_t> reserved;
    for (size_t d = 0; d < o.peer_devices.size(); ++d) {
        const auto& p = tier(d);
        if (!p.seeding()) continue;
        reserved.resize(host_res.size());
        for (auto i : p.incoming()) reserved[i] = 1;
        for (auto [i, slot] : p.unissued()) reserved[i] = 1;
    }
    auto usable = [&](int64_t j) {
        if (!reserved.empty() && reserved[j]) return false;
        const int64_t l = j / g.n_expert, ex = j % g.n_expert;
        return host_res[(size_t) j] < 0 && (!src.complement_ready() || src.has_resident(l, ex)) &&
               !(peer.valid() && peer.has(l, ex));
    };
    std::vector<std::pair<int32_t, int32_t>> keep_out;
    std::string ferr;
    for (const auto& [i, slot] : vram_evicted) {
        if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
        const int64_t layer = i / g.n_expert;
        int64_t pick = usable(i) ? i : -1;
        if (pick < 0) {
            float best = -1.0f;
            for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                const int64_t j = layer * g.n_expert + ex;
                if (!usable(j)) continue;
                const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[(size_t) j];
                if (u > best) { best = u; pick = j; }
            }
        }
        if (pick < 0) continue;
        const uint8_t* b = srcp->blob(layer, pick % g.n_expert);
        if (b == nullptr || !xcache.fill_slot_queued(slot, b, ferr,
                (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(layer))) {
            e = "elastic KV: refilling the cache failed: " + ferr;
            return false;
        }
        host_res[(size_t) pick] = slot;
    }
    vram_evicted.swap(keep_out);
    if (!xcache.sync_queued(ferr)) { e = "elastic KV: " + ferr; return false; }
    res_upload();
    relend();
    return true;
}

// A KV eviction can displace a peer expert only for greater live demand.
bool QfnEngine::peer_take(const std::vector<int32_t>& off, std::string& e) {
    if (off.empty() || !peer.valid() || peer.seeding() || peer.exclusive() || peer.asleep() || !xpeers.empty()) return true;
    const auto t0 = Clock::now();
    protect_parked();
    auto used = [&](int32_t i) {
        const auto& hit = migration_.forecast.hit;
        if (!hit.empty()) return hit[i];
        return 0.0f;
    };
    auto better = [&](int32_t a, int32_t b) { return used(a) > used(b); };
    peer.apply_pending(true);
    const std::vector<int32_t>& pres = peer.residency();
    // one pool when every layer's blobs are one size (a slot takes any layer's expert), else one per layer
    const int64_t pools = xq_across ? 1 : g.n_layers;
    auto pool_of = [&](size_t i) { return xq_across ? (size_t) 0 : i / (size_t) g.n_expert; };
    std::vector<std::vector<int32_t>> in((size_t) pools), on((size_t) pools);
    for (const int32_t i : off)
        if (pres[(size_t) i] < 0) in[pool_of((size_t) i)].push_back(i);
    for (size_t i = 0; i < pres.size(); ++i)
        if (pres[i] >= 0 && !in[pool_of(i)].empty()) on[pool_of(i)].push_back((int32_t) i);
    std::vector<std::array<int32_t, 3>> due;   // (peer slot, its expert, the expert it takes)
    for (int64_t p = 0; p < pools; ++p) {
        std::vector<int32_t>& a = in[(size_t) p];
        std::vector<int32_t>& b = on[(size_t) p];
        const size_t n = std::min(a.size(), b.size());
        if (n == 0) continue;
        std::sort(a.begin(), a.end(), [&](int32_t x, int32_t y) { return better(x, y) || (!better(y, x) && x < y); });
        std::partial_sort(b.begin(), b.begin() + (ptrdiff_t) n, b.end(),
                          [&](int32_t x, int32_t y) {
                              if (used(x) != used(y)) return better(y, x);
                              const auto& park = migration_.parked;
                              if (!park.empty() && park[x] != park[y]) return park[x] < park[y];
                              return x > y;
                          });
        for (size_t k = 0; k < n && better(a[k], b[k]); ++k) due.push_back({pres[(size_t) b[k]], b[k], a[k]});
    }
    if (due.empty()) return true;
    if (peer_defer) {   // the prompt read that follows lends the peer's coldest slots and refills them: no copy here
        peer_due.insert(peer_due.end(), due.begin(), due.end());
        peer_due_off += (int64_t) off.size();
        return true;
    }
    std::vector<std::pair<int32_t, int32_t>> want;
    for (const auto& d : due) want.emplace_back(d[0], d[2]);
    int64_t moved = 0;
    if (!peer.place(want, moved, e)) { e = "elastic KV: " + e; return false; }
    basalt::log::info("basalt serve", "elastic KV: the peer took %lld of the %zu experts the KV moved off CUDA0 (%.1f ms)",
                      (long long) moved, off.size(), std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

// The prompt split lent the peer's slots `lent` (expert, slot): a due handoff into one of them gives the slot its new
// expert, so the loan's refill copies that one instead of the old
void QfnEngine::peer_due_lent(std::vector<std::pair<int32_t, int32_t>>& lent) {
    if (peer_due.empty()) return;
    std::vector<int32_t> at((size_t) peer.cache().slots(), -1);   // slot -> its entry in `lent`
    for (size_t j = 0; j < lent.size(); ++j)
        if (lent[j].second >= 0 && lent[j].second < (int32_t) at.size()) at[(size_t) lent[j].second] = (int32_t) j;
    size_t kept = 0;
    for (const auto& d : peer_due) {
        const int32_t j = d[0] >= 0 && d[0] < (int32_t) at.size() ? at[(size_t) d[0]] : -1;
        if (j >= 0 && lent[(size_t) j].first == d[1] && host_res[(size_t) d[2]] < 0) {
            lent[(size_t) j].first = d[2];
            ++peer_due_lent_n;
        } else {
            peer_due[kept++] = d;
        }
    }
    peer_due.resize(kept);
}

// before the first window: the due handoffs no loan took are copied now
bool QfnEngine::peer_due_apply(std::string& e) {
    peer_defer = false;
    if (peer_due.empty() && peer_due_lent_n == 0) return true;
    const auto t0 = Clock::now();
    std::vector<std::pair<int32_t, int32_t>> want;
    const std::vector<int32_t>& pres = peer.residency();
    for (const auto& d : peer_due)
        if (pres[(size_t) d[1]] == d[0] && pres[(size_t) d[2]] < 0 && host_res[(size_t) d[2]] < 0) want.emplace_back(d[0], d[2]);
    peer_due.clear();
    int64_t moved = 0;
    if (!want.empty() && !peer.place(want, moved, e)) { e = "elastic KV: " + e; return false; }
    basalt::log::info("basalt serve", "elastic KV: the peer took %lld of the %lld experts the KV moved off CUDA0 (%lld "
                      "with the prompt's loan, the rest in %.1f ms)", (long long) (moved + peer_due_lent_n), (long long) peer_due_off,
                      (long long) peer_due_lent_n,
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    peer_due_lent_n = 0;
    peer_due_off = 0;
    return true;
}

// `shrink` false: only VRAM that is free now (a prompt read is running beside the windows, its loan in the
// cache's last slots) - false with `e` empty when that is not enough
// `min_cells`: when `cells` would take the cache below its floor, as many as leave it, down to these
bool QfnEngine::kv_fit(basalt::core::SessionState& s, int64_t cells, std::string& e, bool shrink, int64_t min_cells) {
    kv_short = false;
    if (kv_floor <= 0) return true;
    cells = std::min<int64_t>(o.batch > 0 ? cells : std::max<int64_t>(cells, kv_floor), s.max_cells);   // (a pool slot: what it asks)
    int64_t add = (int64_t) basalt::core::session_kv_grow_bytes(s, cells);
    const uint64_t host_add = basalt::core::session_kv_host_grow_bytes(s, cells);
    if (add <= 0 && host_add == 0) return true;
    if (host_add && !return_prefill(e)) return false;
    const auto t0 = Clock::now();
    const int64_t had = basalt::core::session_kv_cells(s);
    const int64_t before = xcache.slots();
    const uint64_t kv_before = basalt::core::session_kv_mapped_bytes(s);
    const uint64_t host_before = basalt::core::session_kv_host_mapped_bytes(s);
    if (add <= 0 && host_add > 0) {
        if (!basalt::core::session_kv_map(s, cells, e)) {
            kv_short = true;
            e = "elastic KV: " + e;
            return false;
        }
        const uint64_t host_delta = basalt::core::session_kv_host_mapped_bytes(s) - host_before;
        ++kv_moves;
        basalt::log::info("basalt serve",
                          "elastic KV: %lld cells backed (+0 MiB VRAM, +%.0f MiB host RAM, total host %.0f MiB), "
                          "in %.1f ms",
                          (long long) basalt::core::session_kv_cells(s), (double) host_delta / 1048576.0,
                          (double) basalt::core::qsa_kv_host_bytes() / 1048576.0,
                          std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        kv_ceiling_note();
        return true;
    }
    // a pool of slots needs window graphs (up to a few row counts at once) beyond the reserve: a slot is admitted only with
    // room left for them, so the requests past what memory admits wait instead of starving the windows
    const int64_t headroom = pool_headroom();
    const int64_t reserve_b = ((int64_t) o.vram_reserve_mib << 20) + headroom;
    auto read_room = [&] {
        size_t free_b = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free_b, &total_b);
        // (signed: below the reserve and the headroom the shrink frees the shortfall as well as the grow)
        return (int64_t) free_b - reserve_b;
    };
    int64_t room = read_room();
    if (add > room) {
        bool freed_own = false;
        for (PfPart& p : pf_parts) {
            if (p.own != nullptr && p.lent.empty()) {
                if (!p.release_own()) { e = "elastic KV: private buffer release failed"; return false; }
                freed_own = true;
            }
        }
        if (freed_own) room = read_room();
    }
    if (shrink && reclaim_rings(add - room)) room = read_room();
    // the CLOCK pool's slots beyond the pages the round in flight reads serve no window: they go before any expert
    if (shrink && add > room) {
        const auto floor = prefill_clock_floor();
        const auto spare = floor > 0 ? prefill_clock_bytes(floor) : 0;
        if (spare > 0) {
            if (!reclaim_prefill_clock(std::min<uint64_t>(spare, add - room), e)) return false;
            room = read_room();
        }
    }
    if (!shrink && add > room) { e.clear(); return false; }
    // Spare growth beyond the requested window can wait. A real request
    // gets the CLOCK copies first if losing experts would narrow its loan.
    if (add > room && xcache.segmented()) {
        const auto would_narrow = [&] {
            const int64_t keep = std::max<int64_t>(0, (int64_t) xcache.mapped_bytes() - (add - room));
            return loan_price_ms(xcache.slots(), xcache.slots_after_shrink(keep)) > 0;
        };
        if ((every_expert_vram() || would_narrow()) && min_cells > 0 && min_cells < cells) {
            cells = min_cells;
            add = (int64_t) basalt::core::session_kv_grow_bytes(s, cells);
        }
        if (add > room && (every_expert_vram() || would_narrow())) {
            if (clock_gives(add - room, e)) room = read_room();
            else if (!e.empty()) return false;
        }
    }
    // Slots running together keep every expert resident: the zero-doorbell windows hold a batch's whole draft rows, and one
    // expert out of VRAM puts them back on the host-planned windows (kVerifyHostMaxT rows, no drafts at width). A grow past
    // the free room waits instead (the pool preempts the newest slots, as for any refused fit); a lone slot's cells still
    // take the cache's tail, so the longest context holds.
    if (add > room && o.batch > 1 && ver.zero_doorbell() && xcache.segmented() && xcache.slots() >= (int64_t) host_res.size()) {
        // a pool slot's grow asks for as many cells again as it holds: where the room is short, the most cells on the 256-cell
        // grid that fit it, down to the `min_cells` the slot needs now
        if (min_cells > 0 && min_cells < cells && (int64_t) basalt::core::session_kv_grow_bytes(s, min_cells) <= room) {
            int64_t best = min_cells;
            for (int64_t lo = min_cells / 256 + 1, hi = (cells - 1) / 256; lo <= hi;) {
                const int64_t mid = lo + (hi - lo) / 2;
                if ((int64_t) basalt::core::session_kv_grow_bytes(s, mid * 256) <= room) { best = mid * 256; lo = mid + 1; }
                else hi = mid - 1;
            }
            cells = best;
            add = (int64_t) basalt::core::session_kv_grow_bytes(s, cells);
        }
        if (const int others = add > room ? resident_peers(s) : 0; others > 0) {
            kv_short = true;
            e = "elastic KV: +" + std::to_string(add >> 20) + " MiB of KV would take experts out of VRAM beside " +
                std::to_string(others) + " other slots (" + std::to_string(room >> 20) + " MiB free above the reserve)";
            return false;
        }
    }

    bool drained = false;
    bool driver_oom = false;
    // A request cannot run without its cells and state; the CLOCK pool's pages above its minimum are copies of pages
    // the host holds. So where the expert cache cannot give the room (it is at the floor the next prompt chunk needs,
    // or has no segment to give), the pool gives it before the fit is refused. 1: the room was read again, 0: the pool
    // had none to give, -1: an error in `e`.
    auto from_clock = [&](int64_t short_bytes) {
        if (!shrink) return 0;
        if (!clock_gives(short_bytes, e)) return e.empty() ? 0 : -1;
        driver_oom = false;
        room = read_room();
        return 1;
    };
    for (;;) {
        add = (int64_t) basalt::core::session_kv_grow_bytes(s, cells);
        if (add <= 0) {
            if (basalt::core::session_kv_host_grow_bytes(s, cells) > 0) {
                if (!basalt::core::session_kv_map(s, cells, e)) {
                    kv_short = true;
                    e = "elastic KV: " + e;
                    return false;
                }
            }
            break;
        }
        auto fail_room = [&] {
            const int64_t left_now = std::max<int64_t>(0, room);
            kv_short = true;
            e = "elastic KV: +" + std::to_string(add >> 20) + " MiB of KV and state would pass the VRAM the pool may use (" +
                std::to_string(left_now >> 20) + " MiB left above the reserve and the window graphs' room)";
            return false;
        };
        if (add <= std::max<int64_t>(0, room) && !driver_oom) {
            if (basalt::core::session_kv_map(s, cells, e)) {
                kv_mapped_at = std::chrono::steady_clock::now();
                break;
            }
            if (!shrink || !xcache.segmented() || e.rfind(basalt::core::kKvNoVram, 0) != 0) {
                kv_short = e.rfind(basalt::core::kKvNoVram, 0) == 0;   // no VRAM beyond the prediction: the request waits for room, as a refused fit
                e = "elastic KV: " + e;
                return false;
            }
            add = (int64_t) basalt::core::session_kv_grow_bytes(s, cells);
            if (add <= 0) break;
            // telemetry on a paged driver can overestimate usable VRAM: force a shrink from xcache
            driver_oom = true;
            room = std::min<int64_t>(room, 0);
        }
        if (!shrink || !xcache.segmented()) {
            if (const int gave = from_clock(add - room); gave != 0) {
                if (gave < 0) return false;
                continue;
            }
            return fail_room();
        }
        // new cells map beside the work in flight; only a cache that gives its tail waits for it (the exchanges write the tail)
        if (!drained) {
            if (!kv_drain(e)) return false;
            drained = true;
        }
        const int64_t gran = (int64_t) std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
        auto keep_for = [&](int64_t a) {
            return std::max<int64_t>(0, (xcache.mapped_bytes() - (a - room)) / gran * gran);
        };
        const int64_t floor = cache_floor_slots();
        auto leaves_floor = [&](int64_t c) {
            const int64_t a = (int64_t) basalt::core::session_kv_grow_bytes(s, c);
            return a <= room && !driver_oom ? true : xcache.slots_after_shrink(keep_for(a)) >= floor;
        };
        if (!leaves_floor(cells)) {
            // the most cells on the 256-cell grid that leave it, down to `min_cells`
            int64_t best = -1;
            if (min_cells > 0 && min_cells < cells && leaves_floor(min_cells)) {
                best = min_cells;
                for (int64_t lo = min_cells / 256 + 1, hi = cells / 256; lo <= hi;) {
                    const int64_t mid = lo + (hi - lo) / 2;
                    if (mid * 256 > min_cells && leaves_floor(mid * 256)) { best = mid * 256; lo = mid + 1; }
                    else hi = mid - 1;
                }
            }
            const int64_t want = min_cells > 0 && min_cells < cells ? min_cells : cells;
            if (best < 0) {
                if (const int gave = from_clock((int64_t) basalt::core::session_kv_grow_bytes(s, want) - room); gave != 0) {
                    if (gave < 0) return false;
                    continue;
                }
                kv_short = true;
                e = "elastic KV: " + std::to_string(want) + " cells of KV (+" +
                    std::to_string((int64_t) basalt::core::session_kv_grow_bytes(s, want) >> 20) +
                    " MiB) would take the expert cache below the " + std::to_string(floor) +
                    " slots the next prompt chunk needs (" + std::to_string(xcache.slots()) + " now, " +
                    std::to_string(room >> 20) + " MiB free above the reserve)";
                return false;
            }
            cells = best;
            add = (int64_t) basalt::core::session_kv_grow_bytes(s, cells);
            if (add <= std::max<int64_t>(0, room) && !driver_oom) continue;   // these fit the room as it is: mapped above
        }
        // whole tail segments: every one not wholly inside `keep` goes, so the shrink frees at least add - room
        int64_t keep = keep_for(add);
        // When mapping hit driver OOM despite telemetry, reclaim an extra slack if the floor allows it.
        const int64_t slack = std::max<int64_t>(gran, 16LL << 20);
        if (driver_oom && keep >= slack) {
            const int64_t keep_slack = std::max<int64_t>(0, (keep - slack) / gran * gran);
            if (xcache.slots_after_shrink(keep_slack) >= floor) keep = keep_slack;
        }
        const int64_t cache_before = xcache.mapped_bytes();
        if (keep >= cache_before) {
            if (const int gave = from_clock(add - room); gave != 0) {
                if (gave < 0) return false;
                continue;
            }
            return fail_room();
        }
        if (kv_keep_routed && !move_routed_below(xcache.slots_after_shrink(keep), "elastic KV", e)) return false;
        if (!xcache.shrink(keep, e)) return false;
        if (xcache.mapped_bytes() >= cache_before) return fail_room();
        const int64_t live = xcache.slots();
        std::vector<int32_t> off;
        for (size_t i = 0; i < host_res.size(); ++i)
            if (host_res[i] >= live) {
                vram_evicted.emplace_back((int32_t) i, host_res[i]);
                host_res[i] = basalt::core::kNotResident;
                off.push_back((int32_t) i);
            }
        res_upload();
        relend();
        // a long prompt's cells take a block of CUDA0's cache: its experts go to the peer; a short request's few
        // are left to the adaptive rounds
        if (cells - had >= kPeerTakeCells && !peer_take(off, e)) return false;
        driver_oom = false;
        room = read_room();
        // On paged drivers, allow a brief settle read if telemetry still appears short right after unmapping.
        if (add > std::max<int64_t>(0, room) && basalt::platform::gpu_memory_pages()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            room = read_room();
        }
    }
    const int64_t mapped_delta = (int64_t) (basalt::core::session_kv_mapped_bytes(s) - kv_before);
    const uint64_t host_after = basalt::core::session_kv_host_mapped_bytes(s);
    const int64_t host_delta = (int64_t) (host_after > host_before ? (host_after - host_before) : 0);
    ++kv_moves;
    if (host_delta > 0 || basalt::core::qsa_kv_host_bytes() > 0) {
        basalt::log::info("basalt serve",
                          "elastic KV: %lld cells backed (+%.0f MiB VRAM, +%.0f MiB host RAM, total host %.0f MiB), "
                          "the expert cache %lld -> %lld slots, in %.1f ms",
                          (long long) basalt::core::session_kv_cells(s), (double) mapped_delta / 1048576.0,
                          (double) host_delta / 1048576.0, (double) basalt::core::qsa_kv_host_bytes() / 1048576.0,
                          (long long) before, (long long) xcache.slots(),
                          std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    } else {
        basalt::log::info("basalt serve", "elastic KV: %lld cells backed (+%.0f MiB), the expert cache %lld -> %lld "
                             "slots, in %.1f ms", (long long) basalt::core::session_kv_cells(s),
                     (double) mapped_delta / 1048576.0, (long long) before, (long long) xcache.slots(),
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    kv_ceiling_note();
    return true;
}

int QfnEngine::resident_peers(const basalt::core::SessionState& self) {
    if (o.batch <= 1 || !ver.zero_doorbell() || !xcache.segmented() || xcache.slots() < (int64_t) host_res.size()) return 0;
    int others = 0;
    for (int b = 0; b < o.batch; ++b) {
        const basalt::core::SessionState& u = slot_state(b);
        if (&u != &self && basalt::core::session_kv_cells(u) > 0) ++others;
    }
    return others;
}

// A batch window's graphs take `bytes` of device memory: with less than that above the reserve the cache's tail segments go,
// as for a KV grow, so the graphs are counted in the same budget
bool QfnEngine::graph_room(uint64_t bytes, std::string& e, const char* what, const basalt::core::SessionState* self,
                           bool optional) {
    kv_short = false;
    if (kv_floor <= 0) return true;
    size_t free_b = 0, total_b = 0;
    // a failed query is an error, not a measurement of no room
    if (const cudaError_t me = basalt::core::gpu_mem_info(&free_b, &total_b); me != cudaSuccess) {
        (void) cudaGetLastError();
        e = std::string(what) + ": the free VRAM query failed (" + cudaGetErrorString(me) + ")";
        return false;
    }
    const int64_t reserve = (int64_t) o.vram_reserve_mib << 20;
    const int64_t add = (int64_t) bytes;
    // A cold graph is only an estimate. Retire pooled buffers for a slot's actual backing deficit.
    if (self && reclaim_rings(add + reserve - (int64_t) free_b) &&
        basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        e = "free VRAM query after ring reclamation failed";
        return false;
    }
    // Slot state lasts across graph captures. Keep the same headroom as kv_fit so that the next
    // slot does not have to tear down a ring or evict a graph to map its first KV extent.
    const int64_t headroom = self && !ver.zero_doorbell() ? pool_headroom() : 0;
    int64_t room = std::max<int64_t>(0, (int64_t) free_b - reserve) - headroom;
    if (add <= room || !xcache.segmented()) return true;
    // a slot's own allocation waits beside slots that keep every expert resident, as its KV grow does (kv_fit)
    if (const int others = self != nullptr ? resident_peers(*self) : 0; others > 0) {
        kv_short = true;
        e = std::string(what) + ": +" + std::to_string(add >> 20) + " MiB would take experts out of VRAM beside " +
            std::to_string(others) + " other slots (" + std::to_string(room >> 20) + " MiB free above the reserve)";
        return false;
    }
    if (!kv_drain(e)) return false;
    const auto t0 = Clock::now();
    const int64_t before = xcache.slots();
    const int64_t gran = (int64_t) std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
    int64_t keep = std::max<int64_t>(0, (xcache.mapped_bytes() - (add - room)) / gran * gran);
    if (xcache.slots_after_shrink(keep) < cache_floor_slots()) {
        // what a window cannot run without takes the CLOCK pool's pages above its minimum first (kv_fit's rule)
        if (!optional && clock_gives(add - room, e)) {
            if (const cudaError_t me = basalt::core::gpu_mem_info(&free_b, &total_b); me != cudaSuccess) {
                (void) cudaGetLastError();
                e = std::string(what) + ": the free VRAM query failed (" + cudaGetErrorString(me) + ")";
                return false;
            }
            room = std::max<int64_t>(0, (int64_t) free_b - reserve) - headroom;
            if (add <= room) return true;
            keep = std::max<int64_t>(0, (xcache.mapped_bytes() - (add - room)) / gran * gran);
        } else if (!optional && !e.empty()) {
            return false;
        }
    }
    if (xcache.slots_after_shrink(keep) < cache_floor_slots()) {
        e = std::string(what) + " would take the expert cache below the slots the next prompt chunk needs";
        kv_short = true;
        return false;
    }
    if (kv_keep_routed && !move_routed_below(xcache.slots_after_shrink(keep), what, e)) return false;
    if (!xcache.shrink(keep, e)) return false;
    const int64_t live = xcache.slots();
    std::vector<int32_t> off;
    for (size_t i = 0; i < host_res.size(); ++i)
        if (host_res[i] >= live) {
            vram_evicted.emplace_back((int32_t) i, host_res[i]);
            host_res[i] = basalt::core::kNotResident;
            off.push_back((int32_t) i);
        }
    res_upload();
    relend();
    basalt::log::info("basalt serve", "%s: +%.0f MiB, the expert cache %lld -> %lld slots, in %.1f ms", what,
                      (double) add / 1048576.0, (long long) before, (long long) xcache.slots(),
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

bool QfnEngine::reclaim_rings(int64_t deficit) {
    if (!df_on || deficit <= 0 || !dflash2.has_free_rings()) return false;
    const int keep = rings_to_keep(dflash2.free_rings(), dflash2.ring_set_bytes(), deficit);
    const auto freed = dflash2.trim_free_rings(keep);
    if (freed) basalt::log::info("basalt dflash2", "reclaimed %zu pooled rings for %lld bytes", freed, (long long) deficit);
    return freed > 0;
}

bool QfnEngine::df_rings_optional(int b, int64_t pos, std::string& e, bool* fresh_out, bool admission) {
    if (fresh_out != nullptr) *fresh_out = false;
    kv_short = false;
    if (!df_on || dflash2.has_rings(b)) return true;
    if (!admission && !solo() && !turns && !quantum_has_slot(draft_slots_, b)) return true;
    const int active = dflash2.active_rings();
    const int running = admission ? active + 1 : std::max(1, slots_running_);
    if (!live_draft_ || slot_state(b).gdn_tier2 || active >= df_budget(running, running) ||
        !dflash2.can_acquire_ring(b)) return true;
    std::string re;
    if (dflash2.has_free_rings()) {
        bool resumed = false;
        if (!dflash2.rings_for(b, re, admission ? nullptr : &resumed)) { e = re; return false; }
        if (resumed) return true;
    } else {
        const uint64_t gran = std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
        const uint64_t charge = (dflash2.ring_set_bytes() + gran - 1) / gran * gran;
        const int64_t room = room_above_reserve();
        if (charge > (uint64_t) room && xcache.segmented()) {
            const auto keep = std::max<int64_t>(0, (int64_t) xcache.mapped_bytes() - ((int64_t) charge - room));
            const double loss = loan_price_ms(xcache.slots(), xcache.slots_after_shrink(keep));
            if (loss > 0) {
                if ((size_t) running >= draft_evidence_.size()) return true;
                const auto& ev = draft_evidence_[running];
                if (!ev.draft.sampled() || !ev.plain.sampled() ||
                    !draft_pays(ev.draft.mean * ev.draft.round_ms, ev.draft.round_ms,
                                expert_tail_ms(charge + pool_headroom(), true), ev.plain.mean)) return true;
            }
        }
        if (!graph_room(charge, re, "a slot's drafter rings", &slot_state(b), true)) {
            if (kv_short) { kv_short = false; return true; }   // no VRAM headroom without evicting experts: run W=1 ringless
            e = re;
            return false;
        }
        if (!dflash2.rings_for(b, re)) { e = re; return false; }
    }
    if (pos > 0) dflash2.restore_session(b, pos);
    if (fresh_out != nullptr) *fresh_out = true;
    return true;
}

bool QfnEngine::kv_release(basalt::core::SessionState& s, int64_t cells, std::string& e, bool regrow, bool to_zero) {
    if (kv_floor <= 0) return true;
    // a slot past the first gives everything back, its state too, when its conversation leaves; a pool slot keeps what it
    // holds, the solo session at least its base
    cells = to_zero ? 0 : std::min<int64_t>(o.batch > 0 ? cells : std::max<int64_t>(cells, kv_floor), s.max_cells);
    const bool vram_shrink = basalt::core::session_kv_mapped_bytes(s) > basalt::core::session_kv_bytes_for(s, cells);
    const bool host_shrink = basalt::core::session_kv_host_shrink_bytes(s, cells) > 0;
    if (!vram_shrink && !host_shrink) return true;
    const auto t0 = Clock::now();
    if (!kv_drain(e)) return false;
    const int64_t before = xcache.slots(), had = basalt::core::session_kv_cells(s);
    const uint64_t host_before = basalt::core::session_kv_host_mapped_bytes(s);
    if (!basalt::core::session_kv_unmap(s, cells, e)) { e = "elastic KV: " + e; return false; }
    if (regrow && vram_shrink && !cache_regrow(e)) return false;
    ++kv_moves;
    if (host_shrink || host_before > 0) {
        const uint64_t host_after = basalt::core::session_kv_host_mapped_bytes(s);
        basalt::log::info("basalt serve",
                          "elastic KV: %lld -> %lld cells backed (host %.0f -> %.0f MiB, total host %.0f MiB), "
                          "the expert cache %lld -> %lld slots, in %.1f ms",
                          (long long) had, (long long) basalt::core::session_kv_cells(s),
                          (double) host_before / 1048576.0, (double) host_after / 1048576.0,
                          (double) basalt::core::qsa_kv_host_bytes() / 1048576.0,
                          (long long) before, (long long) xcache.slots(),
                          std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    } else {
        basalt::log::info("basalt serve", "elastic KV: %lld -> %lld cells backed, the expert cache %lld -> %lld "
                             "slots, in %.1f ms", (long long) had, (long long) basalt::core::session_kv_cells(s),
                     (long long) before, (long long) xcache.slots(),
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    kv_ceiling_note();
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
