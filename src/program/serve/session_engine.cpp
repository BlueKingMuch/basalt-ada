// src/program/serve/session_engine.cpp - the shared server over a model's ModelSession: one token per window.
#include "basalt/core/gpu_mem_info.hpp"
#include "session_engine.hpp"

#include "batch_plan.hpp"
#include "prompt_parts.hpp"
#include "prompt_window.hpp"
#include "decode_loop.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/trace.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/program/community_row.hpp"
#include "basalt/program/model_registry.hpp"
#include "basalt/program/conv_cache.hpp"
#include "basalt/program/probe_rates.hpp"
#include "basalt/protocol.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "basalt/vision/ffmpeg_api.hpp"
#include "basalt/vision/video.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <iterator>
#include <limits>
#include <sstream>
#include <thread>

namespace basalt::program::serve {

namespace {

constexpr int32_t kEmbeddingsMagic = 0x31455653;

class SessionRuntime;

/// A picture's (or a video group's) embedding rows, placed at prompt position `at`, and its grid.
struct Block {
    int64_t at = 0;
    std::vector<float> rows;
    int n_rows = 0;
    basalt::model::ImageGrid grid;
};

class SessionRuntime final : public Runtime {
public:
    SessionRuntime(CommonOptions& options, basalt::core::ModelFile& file, std::string& error, basalt::model::Started& started)
        : Runtime(options, file, error, started.model->desc().n_vocab, vocab_), model_(*started.model),
          sessions_(std::move(started.sessions)), card_h2d_gbps_(std::move(started.card_h2d_gbps)) {}

    int init_before_input() override {
        if (sessions_.size() != (size_t) std::max(o.batch, 1)) {   // the start makes one per slot
            basalt::log::error("basalt serve", "the model has %zu sessions for %d slots", sessions_.size(), std::max(o.batch, 1));
            return 1;
        }
        // one policy for the solo windows and one for the batch windows, whose rounds cost differently; --reproducible
        // prices the windows by the prior shape alone, so the picks follow the drafts' outcomes
        const double off_card = session().off_card_expert_share();
        policy.emplace(session().max_window(), 0.03, session().timed_windows() && !o.reproducible, off_card);
        bpolicy.emplace(session().max_window(), 0.03, session().timed_windows() && !o.reproducible, off_card);
        if (lookup_on()) sfx.emplace(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
        if (o.batch > 0) {
            bs.resize((size_t) o.batch);
            slot_sampling.resize((size_t) o.batch);
        }
        if (o.conversation_cache_auto) {
            const auto free = basalt::core::conversation_available_memory().value_or(0) >> 20;
            const auto floor = (uint64_t) std::max(o.ram_reserve_mib, o.conversation_cache_min_free_mib);
            o.conversation_cache_mib = free > floor ? (int64_t) (free - floor) : 0;
        }
        const size_t budget = (size_t) o.conversation_cache_mib << 20;
        // Every nonempty park contains at least one token. The byte budget alone limits their count.
        const size_t slots = o.conversation_slots_auto ? budget / sizeof(int32_t) : (size_t) o.conversation_cache_slots;
        conversations.emplace(budget, slots, o.conversation_cache_eviction == CommonOptions::ConversationEviction::Value,
                              o.kv_cache_tiers != 0);
        if (o.kv_cache_tiers)
            basalt::log::info("basalt serve", "KV tiers %d: RAM %lld MiB, slots %s", o.kv_cache_tiers,
                              (long long) o.conversation_cache_mib,
                              o.conversation_slots_auto ? "auto" : std::to_string(slots).c_str());
        session().bind_conversations(&*conversations);
        if (o.conversation_cache_mib > 0 && o.conversation_cache_eviction == CommonOptions::ConversationEviction::Value)
            basalt::log::info("basalt serve", "conversation cache: value eviction, the least expected prefill saved per MiB kept leaves first");
        if (!o.kv_ssd_path.empty()) {
            if (o.conversation_cache_disk_mib > 0) {
                basalt::log::info("basalt serve",
                                  "kv_ssd: --kv-ssd-path overrides --conversation-cache-disk-mib %lld",
                                  (long long) o.conversation_cache_disk_mib);
            }
            const auto t0 = Clock::now();
            std::string text = "basalt conversation state " + model_.desc().arch + " vision_in_engine " +
                               (o.vision_in_engine ? "1" : "0");
            if (!o.kv.empty()) text += " kv " + o.kv;
            if (const std::string rope = basalt::model::rope_flag_words(o.rope); !rope.empty()) text += " " + rope;
            text += " kv_ssd_extent_cells " + std::to_string(o.kv_ssd_extent_cells);
            const uint64_t identity = basalt::core::conversation_store_hash_file(
                o.model, basalt::core::conversation_store_hash(text.data(), text.size(), 1));
            std::string de;
            disk.set_row_cells(session().disk_row_cells());
            if (o.prompt_cache <= 0) {
                basalt::log::warn("basalt serve", "kv_ssd: Tier 3 off (--prompt-cache 0)");
            } else {
                const uint64_t raw_cells = session().cells_bytes(o.kv_ssd_extent_cells);
                constexpr uint64_t kMiB = 1ull << 20;
                const uint64_t unit_bytes =
                    std::max<uint64_t>(kMiB, ((raw_cells + (256ull << 10) + kMiB - 1) / kMiB) * kMiB);
                basalt::core::ConversationStore::ArenaConfig acfg;
                acfg.path = o.kv_ssd_path;
                acfg.auto_size = o.kv_ssd_auto;
                acfg.arena_bytes = o.kv_ssd_gb > 0 ? ((uint64_t) o.kv_ssd_gb << 30) : 0;
                acfg.unit_bytes = unit_bytes;
                acfg.extent_cells = (uint32_t) o.kv_ssd_extent_cells;
                acfg.max_bytes_per_day =
                    o.kv_ssd_max_gb_day > 0 ? (uint64_t) o.kv_ssd_max_gb_day * 1000000000ull : 0;
                acfg.strict = basalt::core::exp_flag("kv_ssd_strict", 0.0) != 0.0;
                if (!disk.open_arena(acfg, identity, de)) {
                    basalt::log::warn("basalt serve", "kv_ssd: Tier 3 off (%s)", de.c_str());
                } else {
                    conversations->set_spill(true);
                    disk.set_on_write_complete([this] { report_kv_ssd(false); });
                    const auto st = disk.stats();
                    const auto ast = disk.arena_stats();
                    basalt::log::info(
                        "basalt serve",
                        "kv_ssd: %s, %zu conversations of this model, arena %.2f GiB (%u units x %llu MiB), "
                        "extent %u cells, budget %lld GB/day, write=%s%s, indexed in %.0f ms",
                        disk.arena_path().c_str(), st.files, (double) ast.arena_bytes / 1073741824.0, ast.n_units,
                        (unsigned long long) (ast.unit_bytes >> 20), ast.extent_cells, (long long) o.kv_ssd_max_gb_day,
                        o.kv_ssd_write == CommonOptions::KvSsdWritePolicy::Sealed ? "sealed" : "park",
                        acfg.strict ? " [strict]" : "",
                        std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                }
            }
        } else if (o.conversation_cache_disk_mib > 0) {
            const auto t0 = Clock::now();
            std::string text = "basalt conversation state " + model_.desc().arch + " vision_in_engine " + (o.vision_in_engine ? "1" : "0");
            if (const std::string rope = basalt::model::rope_flag_words(o.rope); !rope.empty()) text += " " + rope;
            const uint64_t identity = basalt::core::conversation_store_hash_file(
                o.model, basalt::core::conversation_store_hash(text.data(), text.size(), 1));
            std::string de;
            disk.set_row_cells(session().disk_row_cells());
            if (o.prompt_cache <= 0) {
                basalt::log::warn("basalt serve", "conversation cache on disk off: --prompt-cache 0");
            } else if (!disk.open(o.conversation_cache_dir, identity, (uint64_t) o.conversation_cache_disk_mib << 20, de)) {
                basalt::log::warn("basalt serve", "conversation cache on disk off: %s", de.c_str());
            } else {
                conversations->set_spill(true);
                const auto st = disk.stats();
                basalt::log::info("basalt serve", "conversation cache on disk: %s, %zu conversations of this model "
                                  "(%.2f GiB), budget %lld MiB, indexed in %.0f ms", o.conversation_cache_dir.c_str(),
                                  st.files, (double) st.bytes / 1073741824.0, (long long) o.conversation_cache_disk_mib,
                                  std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
        }
        if (o.grammar) {   // the token texts the grammar walks, read from the pack's tokenizer files
            std::vector<uint8_t> vj, tj;
            std::string gerr;
            basalt::program::grammar::PackVocab pv;
            std::vector<int32_t> ends(o.eos_ids.begin(), o.eos_ids.end());
            if (!basalt::core::read_range(model_file.range("tokenizer/vocab.json"), vj, gerr) ||
                !basalt::core::read_range(model_file.range("tokenizer/token_type.json"), tj, gerr) ||
                !basalt::program::grammar::vocab_from_pack(std::string_view((const char*) vj.data(), vj.size()),
                                                           std::string_view((const char*) tj.data(), tj.size()),
                                                           (size_t) n_vocab, ends, pv, gerr)) {
                basalt::log::error("basalt serve", "--grammar on: %s", gerr.c_str());
                return 2;
            }
            vocab_ = std::move(pv);
        }
        return 0;
    }
    // the pack's quantization label (the model registry's, from its tensor formats) and the PCI bus ids of the cards this engine computes on, primary first: what a
    // benchmark row records
    std::string identity_words() const {
        std::string ids;
        for (const basalt::model::GpuCards::Card& c : o.gpus.cards) {
            const int d = c.device;
            std::string bus;
            if (basalt::core::device_pci_bus_id(d, bus)) ids += (ids.empty() ? "" : ",") + bus;
        }
        const std::string quant = basalt::program::identify_pack(model_file).quant;
        return "quant=" + quant + " gpus=" + ids + " ";
    }
    int init_after_input() override {
        if (!reserve_checkpoints()) return 1;
        for (auto& s : sessions_) {
            if (const basalt::model::Result r = s->prepare(); !r.ok()) {
                basalt::log::error("basalt serve", "%s", r.message.c_str());
                return 1;
            }
            s->set_host_yield_flag(host_yield_dev(), host_yield_host());
        }
        start_guard();
        // whether the in-engine encoder reads video: FFmpeg found, for a model that reads the shared patches
        if (o.vision_in_engine && sessions_[0]->reads_patches()) std::printf("%s\n", basalt::vision::video_line().c_str());
        std::printf("INFO %s%s\n", (identity_words() + sessions_[0]->info_words()).c_str(),
                    sessions_[0]->prefill_yieldable() ? " prefill_yield_media=1" : "");
        kv_ceiling_note();
        report_kv_ssd(false);
        std::printf("READY %lld stop\n", (long long) o.max_context);
        std::fflush(stdout);
        return 0;
    }
    void print_info() override {
        // continuous: the slots are state slots over a KV pool; every request runs in a slot, a lone one too (its window is
        // the solo window), so no request moves between the solo session and a slot
        const bool continuous = o.batch > 0 && !sessions_[0]->kv_pool_line().empty();
        const std::string slots = o.batch > 0 ? " batch_slots=" + std::to_string(o.batch) + " slot_cache=" +
                                                    std::to_string(o.prompt_cache > 0 ? 1 : 0) + " slot0_solo=1 solo_any_slot=1" +
                                                    (continuous ? " continuous=1" : "") + (slot_logit_bias() ? " slot_bias=1" : "")
                                              : std::string();
        std::printf("INFO logit_bias=%lld context=%lld spec=%d mtp_max=0 lookup=%d%s engine=" BASALT_VERSION "\n",
                    (long long) n_vocab, (long long) o.max_context, o.spec,
                    lookup_on() ? std::max(1, o.suffix_draft) : 0, slots.c_str());
    }
    bool prompt_window_ready() {
        if (halted() || !batch_on()) return false;
        std::lock_guard<std::mutex> lk(in_mu);
        return prompt_window_queue(in_lines, bs);
    }
    /// The windows beside a prompt read go on whatever waits behind the read (the next request's command is taken once
    /// the read is done either way); the stops at the front of the queue apply first.
    bool beside_window_ready() {
        if (halted() || !batch_on()) return false;
        std::lock_guard<std::mutex> lk(in_mu);
        prompt_window_queue(in_lines, bs);
        return true;
    }
    bool next_batch_window() override;
    bool swap_out(int b);
    basalt::model::Result swap_in(int b);
    basalt::model::Result preempt_for(int b, int64_t positions, bool running = false);
    void sched_note();
    int sched_running_ = -1, sched_swapped_ = -1;
    int64_t preempted_total_ = 0;
    bool slot_ready(int b) override { return (size_t) b >= pool_ready_.size() || pool_ready_[(size_t) b]; }
    basalt::model::ModelSession& slot_session(int b) override { return *sessions_[(size_t) b]; }
    void probe_command(const std::string& line, std::string& e) override {
        basalt::program::ProbeEnv env;
        if (const basalt::model::Result r = session().probe_env(env); !r.ok()) { e = "PROBE: " + r.message; return; }
        if (line.rfind("PROBE set ", 0) == 0) {   // PROBE set workers=K: a live value for the next requests
            std::istringstream kvs(line.substr(10));
            for (std::string kv; kvs >> kv;) {
                const int v = kv.rfind("workers=", 0) == 0 ? std::atoi(kv.c_str() + 8) : -1;
                if (v >= 1) env.pool->set_active_workers(v);
                else if (const basalt::model::Result r = session().probe_command("PROBE set " + kv); !r.ok()) e = r.message;
            }
            if (e.empty()) std::printf("PROBE end workers=%d\n", env.pool->active_workers());
        } else if (line == "PROBE rates") {
            basalt::program::probe_rates(env, stdout, e);
        } else if (const basalt::model::Result r = session().probe_command(line); !r.ok()) {
            e = r.message;
        } else if (line == "PROBE adapt" || line.rfind("PROBE adapt ", 0) == 0) {
            // the experts sit as at READY again: a request after this reads its whole prompt, as after a load (the
            // slots are idle: the command is refused while any decodes)
            ckd_finish();
            live.clear();
            live_imgs.clear();
            live_ok = false;
            checks.clear();
            for (BSlot& sl : bs)
                if (!sl.active) sl.cached = false;
            (void) conversations->take_reuse(&session());
            while (conversations->size() > 0) (void) conversations->take(0);
        }
    }
    // VRAM <mib>: the session leaves that much free from now on; VRAM alone: the start's reserve.  One reply line.
    bool vram_command(const std::string& cmd, std::string& e, bool, std::string* reply) override {
        char* end = nullptr;
        const long long reserve = cmd.size() > 4 ? std::strtoll(cmd.c_str() + 4, &end, 10) : -1;
        if (cmd.size() > 4 && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
        if (reserve >= 0) {
            const int floor = vram_floor_mib();
            if (reserve < floor) {
                e = "VRAM reserve is below " + std::to_string(floor) + " MiB";
                return false;
            }
            if ((uint64_t) reserve > (UINT64_MAX >> 20)) {
                e = "VRAM reserve is too large";
                return false;
            }
        }
        int64_t slots = 0;
        if (const basalt::model::Result r = session().set_vram_reserve(reserve, slots); !r.ok()) {
            e = r.message;
            return false;
        }
        return memory_reply(reserve, slots, reply);
    }
    void sleep_command(bool down, std::string& e) override {
        std::string reply;
        int64_t slots = -1;
        if (const basalt::model::Result r = session().set_low_memory(down, slots); !r.ok()) {
            e = r.message;
            return;
        }
        memory_reply(-1, slots, &reply);
        std::fputs(reply.c_str(), stdout);
    }
    void between_requests(const std::string&) override {}
    Flow run_request() override;
    void enc_command(const std::string& cmd) override;
    // The conversations the engine holds go to the disk tier when no stored copy reaches them: the RAM tier's at exit,
    // the solo session's and every idle slot's.
    int64_t disk_min_tokens() const override { return sessions_[0]->disk_min_tokens(); }
    size_t spill_to_disk(bool at_exit, size_t limit) override {
        ckd_finish();   // a turn checkpoint's state may still be on its way to the host
        size_t written = 0;
        if (at_exit)
            while (conversations->size() > 0) {
                basalt::core::SavedConversation s = conversations->take(conversations->size() - 1);
                if (!disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.cvec) && disk.put(std::move(s), kDiskQueueCap)) ++written;
            }
        const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, disk_floor);
        const auto spill = [&](const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, bool cvec) {
            if (at_exit) disk.flush();   // one image in RAM at a time
            const int64_t positions = (int64_t) ids.size();
            const uint64_t snapshot = session().running_bytes() + session().cells_bytes(positions);
            if (!disk.fits(snapshot)) return;   // no copy the writer drops
            if (disk.is_arena() && session().direct_arena_kv_capable()) {
                std::string se;
                if (!direct_park_active(ids, imgs, cks, cvec, se, !at_exit)) {
                    basalt::log::warn("basalt serve", "conversation cache: direct spill to disk failed (%s)", se.c_str());
                    return;
                }
                ++written;
                return;
            }
            if (!admit_parking(snapshot, floor, "disk write", ids.size(), snapshot)) return;
            basalt::core::SavedConversation image;
            std::string se;
            if (!capture(image, ids, imgs, cks, cvec, se)) {
                basalt::log::warn("basalt serve", "conversation cache: not written to disk (%s)", se.c_str());
                return;
            }
            if (disk.put(std::move(image), kDiskQueueCap)) ++written;
        };
        const int active = active_;
        const bool slot0_cached = o.batch > 0 && !bs.empty() && bs[0].cached;
        if (live_ok && !live.empty() && !slot0_cached) {
            set_active(0);
            const bool exact = at_exit && disk.is_arena() && session().direct_arena_kv_capable();
            if (!disk_has(live, live_imgs, checks, cvec_cached, exact)) spill(live, live_imgs, checks, cvec_cached);
        }
        for (int b = 0; b < (int) bs.size() && written < limit; ++b) {
            BSlot& sl = bs[(size_t) b];
            if (!sl.cached || sl.active || sl.partial) continue;
            set_active(b);
            const bool exact = at_exit && disk.is_arena() && session().direct_arena_kv_capable();
            if (disk_has(sl.ids, sl.imgs, sl.checks, sl.cvec, exact)) continue;
            spill(sl.ids, sl.imgs, sl.checks, sl.cvec);
        }
        set_active(active);
        if (at_exit) disk.flush();
        return written;
    }

    // Idle sessions holding elastic KV past their start base, oldest-idle first (batch slot >= 0, or -1 for solo).
    std::vector<std::pair<double, int>> idle_slots(int exclude_session, bool any) const {
        std::vector<std::pair<double, int>> idle;
        const double now = busy_now();
        auto holds = [&](int idx, double since) {
            return idx != exclude_session && (any || now - since >= kParkAfterBusy) &&
                   sessions_[(size_t) idx]->kv_above_base();
        };
        const bool solo = solo_out != nullptr ? solo_out->live_ok && !solo_out->live.empty()
                                              : !solo_busy && live_ok && !live.empty();
        for (int b = 0; b < (int) bs.size(); ++b) {
            const BSlot& sl = bs[(size_t) b];
            if (b == 0 && slot0_solo() && !sl.cached && (solo || solo_busy)) continue;
            if (!sl.active && !sl.partial && b != park_keep && holds(b, sl.idle_busy))
                idle.emplace_back(sl.idle_busy, b);
        }
        if (solo && !(slot0_solo() && !bs.empty() && (bs[0].cached || bs[0].active || park_keep == 0)) &&
            holds(0, solo_idle_busy))
            idle.emplace_back(solo_idle_busy, -1);
        std::sort(idle.begin(), idle.end());
        return idle;
    }

    // Move an idle elastic-KV session's conversation out of VRAM (to RAM, or disk if already stored) and trim its KV to base.
    bool park_idle_slot(int b) {
        ckd_finish();
        const int idx = b >= 0 ? b : 0;
        const int prev_active = active_;
        struct RestoreActive {
            SessionRuntime* rt;
            int prev;
            ~RestoreActive() { rt->set_active(prev); }
        } guard{this, prev_active};
        set_active(idx);

        std::vector<int32_t>& ids = b >= 0 ? bs[(size_t) b].ids : solo_out != nullptr ? solo_out->live : live;
        std::vector<ImgKey>& imgs = b >= 0 ? bs[(size_t) b].imgs : solo_out != nullptr ? solo_out->live_imgs : live_imgs;
        std::vector<ConvCheckpoint>& cks = b >= 0 ? bs[(size_t) b].checks : solo_out != nullptr ? solo_out->checks : checks;
        const bool cvec = b >= 0 ? bs[(size_t) b].cvec : solo_out != nullptr ? solo_out->cvec : cvec_cached;
        const std::string who = b >= 0 ? "slot " + std::to_string(b) : std::string("the solo session");
        const auto t0 = Clock::now();

        const bool has_conv = b >= 0 ? (bs[(size_t) b].cached && !ids.empty()) : !ids.empty();
        const int64_t positions = has_conv ? (int64_t) ids.size() : 0;
        const size_t cell_est = has_conv ? (session().running_bytes() + session().cells_bytes(positions) +
                                ids.size() * sizeof(int32_t) + imgs.size() * sizeof(ImgKey)) : 0;
        const uint64_t floor = std::max({(uint64_t) o.conversation_cache_min_free_mib << 20,
                                         disk.enabled() ? disk_floor : 0, basalt::platform::ram_reserve()});
        const bool keep = has_conv && (o.conversation_cache_min_tokens <= 0 || positions >= o.conversation_cache_min_tokens);
        const bool direct_arena = disk.is_arena() && session().direct_arena_kv_capable();
        size_t parked_bytes = cell_est;
        for (const auto& ck : cks) parked_bytes += ck.bytes();
        const bool to_ram = keep && conversations->enabled() && conversations->admits_slot(parked_bytes) &&
                            capture_admit_shedding(cell_est, floor);
        bool on_disk = keep && !to_ram && disk.enabled() && positions >= effective_disk_min_tokens() &&
                       disk_has(ids, imgs, cks, cvec, /*exact=*/direct_arena);
        bool parked_direct = false;
        if (keep && !to_ram && !on_disk && direct_arena && positions >= effective_disk_min_tokens() &&
            disk.fits(cell_est)) {
            std::vector<ConvCheckpoint> park_cks = cks;
            if (b == 0 && slot0_solo() && solo_cvec() == cvec) {
                merge_prefix_checkpoints(
                    solo_checks(), park_cks, ids, imgs,
                    [this](const std::vector<ImgKey>& m, int64_t l) { return imgs_below(m, l); },
                    [](const int32_t* a, size_t n_ids, const int32_t* d) {
                        return basalt::core::conversation_ids_equal(a, n_ids, d);
                    });
            }
            std::string de;
            if (direct_park_active(ids, imgs, park_cks, cvec, de, true)) {
                on_disk = true;
                parked_direct = true;
            } else {
                basalt::log::warn("basalt serve", "%s's idle conversation direct park to disk skipped (%s)",
                                  who.c_str(), de.c_str());
            }
        }
        if (!to_ram && !on_disk && keep) {
            double& noted = b >= 0 ? bs[(size_t) b].park_noted : solo_park_noted;
            const double since = b >= 0 ? bs[(size_t) b].idle_busy : solo_idle_busy;
            if (noted != since)
                basalt::log::info("basalt serve", "%s's idle conversation stays in VRAM: %zu MiB do not fit in RAM above "
                                  "the %llu MiB floor", who.c_str(), cell_est >> 20, (unsigned long long) (floor >> 20));
            noted = since;
            return false;
        }

        size_t bytes = 0;
        if (to_ram) {
            try {
                basalt::core::SavedConversation image;
                const std::vector<ConvCheckpoint> none;
                std::string se;
                if (!capture(image, ids, imgs, none, cvec, se)) {
                    basalt::log::warn("basalt serve", "%s's idle conversation stays in VRAM (%s)", who.c_str(), se.c_str());
                    return false;
                }
                if (!basalt::core::conversation_memory_admit(basalt::core::conversation_available_memory(), 0, floor)) {
                    basalt::log::info("basalt serve", "%s's idle conversation stays in VRAM: RAM below the %llu MiB floor "
                                      "after its capture", who.c_str(), (unsigned long long) (floor >> 20));
                    return false;
                }
                image.checkpoints = std::move(cks);
                if (b == 0 && slot0_solo() && solo_cvec() == cvec) {
                    merge_prefix_checkpoints(
                        solo_checks(), image.checkpoints, ids, imgs,
                        [this](const std::vector<ImgKey>& m, int64_t l) { return imgs_below(m, l); },
                        [](const int32_t* a, size_t n_ids, const int32_t* d) {
                            return basalt::core::conversation_ids_equal(a, n_ids, d);
                        });
                }
                bytes = image.bytes();
                conversations->put_slot(std::move(image), std::max<size_t>(bs.size(), 1));
                for (auto& sc : conversations->take_spilled())
                    if (!disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec)) disk.put(std::move(sc), kDiskQueueCap);
            } catch (const std::bad_alloc&) {
                basalt::log::warn("basalt serve", "%s's idle conversation stays in VRAM: allocation failed", who.c_str());
                return false;
            }
        }

        if (b >= 0) bs[(size_t) b].cached = false;
        else if (solo_out != nullptr) solo_out->live_ok = false;
        else live_ok = false;
        ids.clear();
        imgs.clear();
        cks.clear();
        if (b == 0 && slot0_solo()) clear_solo_book();

        const int64_t freed = session().trim_kv(0);
        char where[64];
        if (!has_conv) std::snprintf(where, sizeof where, "uncached");
        else if (to_ram) std::snprintf(where, sizeof where, "to RAM (%.0f MiB)", (double) bytes / 1048576.0);
        else if (parked_direct) std::snprintf(where, sizeof where, "direct-parked to disk (kv_ssd)");
        else if (on_disk) std::snprintf(where, sizeof where, "kept on disk only");
        else std::snprintf(where, sizeof where, "dropped, below the %d token minimum", o.conversation_cache_min_tokens);
        basalt::log::info("basalt serve", "%s's idle conversation, %lld tokens, %s in %.0f ms: %lld KV cells back",
                          who.c_str(), (long long) positions, where,
                          std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), (long long) freed);
        return freed > 0;
    }

    void park_idle_for(int exclude_session, int64_t kv_need) {
        if (kv_need <= 0) return;
        while (true) {
            const int64_t ceil = sessions_[(size_t) exclude_session]->kv_ceiling();
            if (ceil < 0 || kv_need <= ceil) break;
            const auto cand = idle_slots(exclude_session, /*any=*/true);
            bool parked = false;
            for (const auto& it : cand) {
                if (park_idle_slot(it.second)) {
                    kv_ceiling_note();
                    parked = true;
                    break;
                }
            }
            if (!parked) break;
        }
    }

    bool park_idle_engine(std::string&) override {
        const auto slots_now = [&]() -> int64_t {
            const auto cards = sessions_[0]->experts_by_card();
            return cards.empty() ? -1 : cards[0].slots;
        };
        const auto cand = idle_slots(-1, /*any=*/false);
        if (!cand.empty()) {
            const int64_t before = slots_now();
            for (const auto& it : cand) {
                if (park_idle_slot(it.second)) {
                    const int64_t after = slots_now();
                    if (before >= 0 && after >= 0)
                        basalt::log::info("basalt serve", "idle: the expert cache %lld -> %lld slots",
                                          (long long) before, (long long) after);
                    kv_ceiling_note();
                    return true;
                }
            }
        }
        // Pool-backed elastic KV: if the expert cache is below full capacity while multiple
        // conversations sit idle, proactively park finished secondary slots (keeping the newest main slot hot)
        // after their reuse grace period. Return those pages to the shared expert cache.
        if (!sessions_.empty() && sessions_[0]->kv_room_wanted(0) > 0) {
            const auto idle = pool_idle(-1, true);
            if (idle.size() > 1) {
                const auto now = Clock::now();
                for (size_t i = 0; i + 1 < idle.size(); ++i) {
                    const int id = idle[i].second;
                    if (park_refused(id)) continue;
                    const auto idle_at = id >= 0 ? bs[(size_t) id].idle_at : solo_idle_at;
                    if (idle_at.time_since_epoch().count() > 0 &&
                        std::chrono::duration<double>(now - idle_at).count() < 0.9)
                        continue;
                    const int64_t before = slots_now();
                    if (!pool_park(id, true)) continue;
                    sessions_[0]->kv_room_take();
                    const int64_t after = slots_now();
                    if (before >= 0 && after >= 0 && after != before)
                        basalt::log::info("basalt serve", "idle: the expert cache %lld -> %lld slots",
                                          (long long) before, (long long) after);
                    kv_ceiling_note();
                    return true;
                }
            }
        }
        return false;
    }
    // a model with an elastic KV: its ceiling as an INFO line whenever it moves (the server reports it in /v1/status)
    int64_t kv_ceiling_sent_ = -1;
    void kv_ceiling_note() override {
        const int64_t n = sessions_[0]->kv_ceiling();
        if (n < 0 || n == kv_ceiling_sent_) return;
        kv_ceiling_sent_ = n;
        std::printf("INFO elastic_kv_ceiling=%lld\n", (long long) n);
        std::fflush(stdout);
    }
    bool slot_logit_bias() override { return sessions_[0]->slot_logit_bias(); }
    LookupCounts lookup_counts() override {
        const basalt::model::ModelSession::ExpertCounts c = sessions_[0]->expert_counts();
        return {c.hits, c.lookups, c.offloaded, c.files};
    }
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        return sessions_[0]->expert_map(total, homes, routed);
    }
    std::vector<CardFacts> card_facts() override {
        auto h2d_of = [&](int d) {
            for (const auto& [dev, bw] : card_h2d_gbps_)
                if (dev == d) return bw;
            return 0.0;
        };
        std::vector<CardFacts> out;
        for (const basalt::model::ModelSession::CardExperts& c : sessions_[0]->experts_by_card())
            out.push_back({c.device, c.slots, h2d_of(c.device), c.bytes, out.empty() ? -1 : 0});
        // every session's KV is on the main card; a second card holds experts only
        int64_t kv = 0;
        for (const auto& s : sessions_) kv = kv < 0 || s->kv_bytes() < 0 ? -1 : kv + s->kv_bytes();
        if (!out.empty()) out[0].kv_bytes = kv;
        return out;
    }
    bool can_stage_state(size_t bytes) {
        return basalt::core::CheckpointBytes::allocator_type::can_reuse(bytes) ||
               capture_admit(bytes, basalt::platform::ram_reserve());
    }
    /// Stream cells directly from the active session. An optional yield leaves a busy writer alone.
    bool direct_park_active(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                            const std::vector<ConvCheckpoint>& cks, bool cvec, std::string& e, bool yield = false) {
        const int64_t positions = (int64_t) ids.size();
        if (positions <= 0) return false;
        if (o.kv_cache_tiers && disk.queued_bytes()) {
            if (yield) { e = "writer busy"; return false; }
            disk.flush();
        }
        ConvCheckpoint live_ck;
        live_ck.ids = ids;
        live_ck.imgs = imgs;
        state_refused = false;
        size_t deepest_kept = 0;
        for (const ConvCheckpoint& c : cks) {
            if (c.source == ConvCheckpoint::kRoot || c.source == ConvCheckpoint::kTurnEnd)
                deepest_kept = std::max(deepest_kept, c.ids.size());
        }
        const bool skip_live_state =
            deepest_kept >= 2 && deepest_kept <= ids.size() && (ids.size() - deepest_kept) <= 4096u;
        if (!skip_live_state) {
            if (o.kv_cache_tiers && !can_stage_state(session().running_bytes())) {
                e = "no staging RAM above the reserve";
                return false;
            }
            const basalt::model::Result sr = save_running_now(live_ck.state_a, positions);
            if (!sr.ok()) {
                state_refused = true;
                e = sr.message;
                return false;
            }
        }
        bool parked = false;
        const basalt::model::Result pr = session().park_direct_arena(disk, live_ck, cks, cvec, parked);
        if (!pr.ok()) {
            if (pr.status == basalt::model::Status::NotImplemented) state_refused = true;
            e = pr.message;
            return false;
        }
        if (parked) report_kv_ssd(false);
        return parked;
    }
    /// The session's conversation as an image: its running state and its positional state by layer.
    bool capture(basalt::core::SavedConversation& image, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                 const std::vector<ConvCheckpoint>& cks, bool cvec, std::string& e) {
        const int64_t positions = (int64_t) ids.size();
        image.live.ids = ids;
        image.live.imgs = imgs;
        state_refused = false;
        basalt::model::Result r = save_running_now(image.live.state_a, positions);
        if (!r.ok()) state_refused = true;   // a model that keeps no running state, or none at this position
        if (r.ok()) r = session().save_cells(image.kv, positions);
        if (!r.ok() && r.status == basalt::model::Status::NotImplemented) state_refused = true;
        if (!r.ok()) { e = r.message; return false; }
        image.checkpoints = cks;
        image.cvec = cvec;
        return true;
    }
    // The outgoing conversation leaves the session for the RAM tier, or the disk tier when there is no RAM tier or
    // no room in it.
    bool park_current(size_t held, int64_t kept) override try {
        ckd_finish();   // a turn checkpoint's state may still be on its way to the host
        if ((!conversations->enabled() && !disk.enabled()) || !live_ok || live.empty()) return true;
        if (o.conversation_cache_min_tokens > 0 && (int64_t) live.size() < o.conversation_cache_min_tokens) return true;
        int64_t deepest = 0;
        for (const ConvCheckpoint& c : checks) deepest = std::max<int64_t>(deepest, (int64_t) c.ids.size());
        const bool direct_arena = disk.is_arena() && session().direct_arena_kv_capable();
        const bool disk_wants = disk.enabled() && !(kept > 0 && kept >= deepest) &&
                                !disk_has(live, live_imgs, checks, cvec_cached, /*exact=*/direct_arena);
        bool to_disk = !conversations->enabled();
        if (to_disk && !disk_wants) return true;
        if (!to_disk)
            if (const size_t dropped = conversations->drop_superseded(live, live_imgs, checks, cvec_cached))
                basalt::log::info("basalt serve", "conversation cache: dropped %zu superseded cop%s of this "
                                  "conversation; parked=%zu", dropped, dropped == 1 ? "y" : "ies", conversations->size());
        const int64_t positions = (int64_t) live.size();
        size_t estimate = session().running_bytes() + session().cells_bytes(positions) +
                          live.size() * sizeof(int32_t) + live_imgs.size() * sizeof(ImgKey);
        for (const ConvCheckpoint& c : checks) estimate += c.bytes();
        const uint64_t floor = std::max({(uint64_t) o.conversation_cache_min_free_mib << 20,
                                         disk.enabled() ? disk_floor : 0, basalt::platform::ram_reserve()});
        bool ram_room = !to_disk && conversations->make_room(estimate, held);
        if (o.kv_cache_tiers && ram_room) {
            for (auto& sc : conversations->take_spilled())
                if (capture_admit(estimate, floor) && !disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec))
                    disk.put(std::move(sc), kDiskQueueCap);
            ram_room = capture_admit_shedding(estimate, floor);
        }
        if (!to_disk && !ram_room && disk_wants) to_disk = true;
        if (to_disk && !disk.fits(estimate)) return true;   // a full disk: no copy off the card that the writer drops
        if (to_disk && direct_arena) {
            const auto t0 = Clock::now();
            std::string de;
            if (!direct_park_active(live, live_imgs, checks, cvec_cached, de)) {
                if (state_refused) note_state_refused("parking a conversation", de);
                else basalt::log::warn("basalt serve", "conversation cache: direct park to disk skipped (%s)", de.c_str());
                return true;
            }
            basalt::log::info("basalt serve", "conversation cache: direct-parked %zu tokens to disk (kv_ssd) in %.1f ms",
                              live.size(), std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            report_conversations();
            return true;
        }
        if (to_disk ? disk.queued_bytes() + estimate > kDiskQueueCap : !ram_room) return true;
        if (!admit_parking(estimate, floor, "parking", live.size(), estimate)) return true;
        basalt::core::SavedConversation image;
        if (!capture(image, live, live_imgs, checks, cvec_cached, err)) {
            if (state_refused) note_state_refused("parking a conversation", err);
            else basalt::log::warn("basalt serve", "conversation park skipped (%s)", err.c_str());
            err.clear();
            return true;
        }
        (void) (to_disk ? disk.put(std::move(image), kDiskQueueCap) : conversations->put(std::move(image), held));
        report_conversations();
        for (auto& s : conversations->take_spilled())
            if (!disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.cvec)) disk.put(std::move(s), kDiskQueueCap);
        return true;
    } catch (const std::bad_alloc&) {
        basalt::log::warn("basalt serve", "conversation park skipped: allocation failed");
        return true;
    }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string& e) override { e = "this model's slots copy no cells"; return false; }
    // slot 0 is the solo session, the only way a request reaches this with its state elsewhere
    bool copy_to_slot(int b, const std::vector<int32_t>&, std::string& e) override {
        if (b == 0) return true;
        e = "this model's slots copy no cells";
        return false;
    }
    bool slots_share_cells() const override { return false; }
    int64_t slot_context(int) const override { return o.max_context; }
    bool slot0_solo() const override { return o.batch > 0; }

    /// The running state at `to`, kept in the chain; the oldest goes first past --prompt-cache.
    bool checkpoint_at(int64_t to, ConvCheckpoint::Source source, const std::vector<int64_t>& prompt) {
        // a session with no running state (running_bytes() == 0, adapter.hpp) has nothing to checkpoint;
        // skip it the way reserve_checkpoints() already does, instead of failing the request with the
        // adapter's "this model keeps no checkpoint"
        if (o.prompt_cache <= 0 || to < 1 || session().running_bytes() == 0) return true;
        ckd_finish();   // the save before this one lands first; one that failed has left the chain
        if (touch_check(to, source)) return true;
        const std::vector<int32_t> ids(prompt.begin(), prompt.begin() + to);
        ConvCheckpoint c;
        if (!capture_check(session(), to, source, ids.data(), imgs_below(req_imgs, to), c)) {
            if (!state_refused) return false;
            note_state_refused("a prompt-cache checkpoint", err);
            err.clear();
            return true;
        }
        keep_check(std::move(c));
        return true;
    }

    /// The running state as it is now, into `to`: when this returns it has landed.
    basalt::model::Result save_running_now(basalt::core::CheckpointBytes& to, int64_t pos) {
        return save_running_now(session(), to, pos);
    }
    basalt::model::Result save_running_now(basalt::model::ModelSession& s, basalt::core::CheckpointBytes& to, int64_t pos) {
        basalt::core::RunningState rs;
        if (const auto r = s.running_state(pos, true, rs); !r.ok()) return r;
        to.resize(rs.bytes());
        std::copy(rs.head.begin(), rs.head.end(), to.begin());
        std::string e;
        if (rs.bytes() > rs.head.size() && !basalt::core::running_copy_out(rs, to.data(), e)) return {basalt::model::Status::Error, e};
        return {};
    }
    /// The bytes a running state saved at `pos` holds (0: the model keeps none there): a ring's cells up to the position,
    /// so less than running_bytes(), the most any position holds, until the rings wrap.
    size_t running_bytes_at(int64_t pos) {
        basalt::core::RunningState rs;
        return session().running_state(pos, false, rs).ok() ? rs.bytes() : 0;
    }
    /// A checkpoint's or a parked conversation's running state back into the session.
    basalt::model::Result restore_running_from(const basalt::core::CheckpointBytes& from, int64_t pos) {
        basalt::core::RunningState rs;
        if (const basalt::model::Result r = session().running_state(pos, false, rs); !r.ok()) return r;
        if (from.size() != rs.bytes()) return {basalt::model::Status::Error, "a checkpoint's running state has the wrong size"};
        std::string e;
        const uint8_t* at = from.data() + rs.head.size();
        if (!rs.regions.empty() && !ckd.restore({{at, rs.regions}}, (cudaStream_t) rs.stream, e)) return {basalt::model::Status::Error, e};
        if (!rs.peer_regions.empty()) {
            const basalt::core::OnDevice on(rs.peer_device);
            if (!ckd_peer.restore({{at + rs.regions_bytes(), rs.peer_regions}}, (cudaStream_t) rs.peer_stream, e))
                return {basalt::model::Status::Error, e};
        }
        size_t skip = rs.head.size() + rs.regions_bytes() + basalt::core::RunningState::sum(rs.peer_regions);
        int fi = 0;
        for (const basalt::core::RunningState::LaterCard& later : rs.further) {
            if (later.regions.empty()) continue;
            if (fi >= kFurtherCkpt) return {basalt::model::Status::Error, "a layer split runs on at most 8 cards"};
            const basalt::core::OnDevice on(later.device);
            const std::vector<basalt::core::RestoreSegment> later_seg{{from.data() + skip, later.regions}};
            if (!ckd_further[fi].restore(later_seg, (cudaStream_t) later.stream, e))
                return {basalt::model::Status::Error, e};
            skip += basalt::core::RunningState::sum(later.regions);
            ++fi;
        }
        return session().running_restored(pos, from.data());
    }

    /// The pool every chain's checkpoints share (page-locked host blocks, their pages written: what --checkpoint-pool-mib
    /// fits and the RAM left for the load) and the device buffer a save is snapshotted into, held before the models' RAM
    /// and VRAM tiers are sized so they plan beside them.  False when the device or the asked pool fails the load.
    bool reserve_checkpoints() {
        if (o.prompt_cache <= 0) return true;
        const size_t bytes = session().running_bytes();
        check_bytes = bytes;
        if (bytes == 0) return true;
        const size_t asked = basalt::program::conv_cache::pool_checkpoints((uint64_t) o.checkpoint_pool_mib << 20, bytes,
                                                                           o.prompt_cache, o.batch);
        check_pool = asked;
        if (asked == 0) {
            basalt::log::error("basalt serve", "--checkpoint-pool-mib %lld fits fewer than two checkpoints of this model "
                               "(%zu MiB each): raise it, or turn checkpoints off with --prompt-cache 0",
                               (long long) o.checkpoint_pool_mib, (bytes + (1u << 20) - 1) >> 20);
            return false;
        }
        // The blocks a model's load reserved before its RAM tiers read the free memory (the solo chain's, so a RAM copy
        // plans beside them) are the pool's first; the rest take what the load left: the host RAM that exists, less what
        // a request and a deferred save still need after it.
        const size_t held = basalt::core::CheckpointBytes::allocator_type::reserved_bytes() / bytes;
        bool known = false;
        const uint64_t budget = basalt::platform::ram_budget(&known);
        const uint64_t reserve_ram = basalt::platform::ram_reserve();
        const uint64_t free_ram = known ? budget + reserve_ram : 0;
        size_t pool = asked;
        if (known) {
            const uint64_t floor = o.kv_cache_tiers ? std::max(reserve_ram, (uint64_t) o.conversation_cache_min_free_mib << 20)
                                                    : reserve_ram;
            pool = basalt::program::conv_cache::host_checkpoints(asked, held, bytes, free_ram, floor,
                                                                   basalt::core::CheckpointDeferral::kBounceBytes);
        }
        size_t pinned = 0;
        if (pool < 2) {
            basalt::log::warn("basalt serve", "checkpoint pool off: %llu MiB of host RAM free, %.1f MiB per "
                               "checkpoint, %llu MiB kept by --ram-reserve-mib, --checkpoint-pool-mib %lld fits "
                               "fewer than two with the load's headroom",
                               (unsigned long long) (free_ram >> 20), (double) bytes / 1048576.0,
                               (unsigned long long) (reserve_ram >> 20), (long long) o.checkpoint_pool_mib);
            check_pool = 0;
            check_bytes = 0;
        } else if (pool + 1 > held &&
                   !basalt::core::CheckpointBytes::allocator_type::reserve(bytes, pool + 1 - held, &basalt::core::kCheckpointPin)) {
            basalt::log::warn("basalt serve", "checkpoint blocks not reserved: out of host memory");
        } else {
            check_pool = pool;
            pinned = bytes * (pool + 1);
            basalt::log::info("basalt serve", "checkpoint pool: %zu checkpoints of %.1f MiB and one for a save, %.0f MiB page-locked",
                              check_pool, (double) bytes / 1048576.0, (double) pinned / 1048576.0);
        }
        if (std::string e; !ckd.reserve(bytes, e)) basalt::log::warn("basalt serve", "deferred checkpoint copy off: %s", e.c_str());
        basalt::core::RunningState rs;   // a split model's second card keeps a spare of its own part
        if (session().running_state(0, false, rs).ok() && !rs.peer_regions.empty()) {
            const basalt::core::OnDevice on(rs.peer_device);
            ckd_peer_dev = rs.peer_device;
            if (std::string e; !ckd_peer.reserve(basalt::core::RunningState::sum(rs.peer_regions), e))
                basalt::log::warn("basalt serve", "deferred checkpoint copy off on the second card: %s", e.c_str());
        }
        int fi = 0;
        for (const basalt::core::RunningState::LaterCard& later : rs.further) {
            if (later.regions.empty()) continue;
            if (fi >= kFurtherCkpt) break;
            const basalt::core::OnDevice on(later.device);
            ckd_further_dev[fi] = later.device;
            if (std::string e; !ckd_further[fi].reserve(basalt::core::RunningState::sum(later.regions), e))
                basalt::log::warn("basalt serve", "deferred checkpoint copy off on CUDA%d: %s", later.device, e.c_str());
            ++fi;
        }
        ckd_further_n = fi;
        // A reserve failure above is handled by its own path; this stops the load only for a fault still pending on the device.
        if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
            basalt::log::error("basalt serve", "startup: the GPU reported %s after the checkpoint pool "
                               "(%llu MiB page-locked, %llu MiB of host RAM free)",
                               cudaGetErrorString(e), (unsigned long long) (pinned >> 20),
                               (unsigned long long) (free_ram >> 20));
            return false;
        }
        return true;
    }

    // ---- the KV pool (model/adapter.hpp kv_back): a session backs its cells from one pool as its conversation grows, so
    // every slot reaches the whole context while the pool has room. When it is short, idle conversations leave VRAM, the
    // longest idle first: a cached batch slot's, or the solo session's (-1) while no request works in slot 0.
    std::vector<std::pair<double, int>> pool_idle(int keep, bool solo) const {
        std::vector<std::pair<double, int>> idle;
        for (int b = 0; b < (int) bs.size(); ++b) {
            const BSlot& sl = bs[(size_t) b];
            if (b != keep && sl.cached && !sl.active && !sl.partial) idle.emplace_back(sl.idle_busy, b);
        }
        if (solo && keep != 0 && !solo_busy && solo_out == nullptr && live_ok && !live.empty() &&
            (bs.empty() || (!bs[0].cached && !bs[0].active)))
            idle.emplace_back(solo_idle_busy, -1);
        std::sort(idle.begin(), idle.end());
        return idle;
    }
    /// True when idle conversation `b` (a batch slot, -1: the solo session's) stayed in VRAM in its current idle spell because
    /// neither RAM nor the disk tier keeps it (pool_park's yield, park_idle_slot): the pool's yields do not offer it again
    /// there - their wish comes back at every window, and a capture refused once is not tried, nor RAM shed for it, at each.
    bool park_refused(int b) const {
        return b >= 0 ? bs[(size_t) b].park_noted == bs[(size_t) b].idle_busy : solo_park_noted == solo_idle_busy;
    }
    /// Idle conversation `b` (a batch slot, -1: the solo session's) out of VRAM and its cells back to the pool: into the RAM
    /// tier when RAM admits its capture (ConversationCache::put_slot), else kept only where the disk tier
    /// holds it, else dropped (a running request needs the room more than an idle one). A yield (`yield`: room a request
    /// can run without - the experts', a read's buffers of its own) drops nothing: a conversation neither tier keeps stays
    /// in VRAM, as park_idle_slot keeps it, noted for its idle spell (park_refused). True when the conversation left VRAM.
    bool pool_park(int b, bool yield) {
        const int active = active_;
        try {
            return park_or_drop(b, yield);
        } catch (const std::bad_alloc&) {
            set_active(active);
            if (yield) return false;
            if (b >= 0) {
                bs[b].cached = false;
                drop_slot(b);
            } else {
                sessions_[0]->kv_trim(0);
                clear_solo_book();
            }
            return true;
        }
    }
    bool park_or_drop(int b, bool yield) {
        ckd_finish();   // a turn checkpoint's state may still be on its way to the host
        const auto t0 = Clock::now();
        std::vector<int32_t>& ids = b >= 0 ? bs[(size_t) b].ids : live;
        std::vector<ImgKey>& imgs = b >= 0 ? bs[(size_t) b].imgs : live_imgs;
        std::vector<ConvCheckpoint>& cks = b >= 0 ? bs[(size_t) b].checks : checks;
        const bool cvec = b >= 0 ? bs[(size_t) b].cvec : cvec_cached;
        const std::string who = b >= 0 ? "slot " + std::to_string(b) : std::string("the solo session");
        const int active = active_;
        set_active(b >= 0 ? b : 0);
        const int64_t tokens = (int64_t) ids.size();
        const size_t est = session().running_bytes() + session().cells_bytes(tokens) + ids.size() * sizeof(int32_t) +
                           imgs.size() * sizeof(ImgKey);
        const uint64_t floor = std::max({(uint64_t) o.conversation_cache_min_free_mib << 20, disk.enabled() ? disk_floor : 0,
                                         basalt::platform::ram_reserve()});
        const bool keep = o.conversation_cache_min_tokens <= 0 || tokens >= o.conversation_cache_min_tokens;
        const bool direct_arena = disk.is_arena() && session().direct_arena_kv_capable();
        const bool prefer_direct_disk = direct_arena && !conversations->enabled() && tokens >= effective_disk_min_tokens();
        size_t parked_bytes = est;
        for (const auto& ck : cks) parked_bytes += ck.bytes();
        bool to_ram = keep && !prefer_direct_disk && conversations->admits_slot(parked_bytes) && capture_admit_shedding(est, floor);
        size_t bytes = 0;
        if (to_ram) {
            basalt::core::SavedConversation image;
            std::string e;
            if (capture(image, ids, imgs, {}, cvec, e)) {
                image.checkpoints = std::move(cks);
                if (b == 0 && slot0_solo() && solo_cvec() == cvec) {
                    merge_prefix_checkpoints(
                        solo_checks(), image.checkpoints, ids, imgs,
                        [this](const std::vector<ImgKey>& m, int64_t l) { return imgs_below(m, l); },
                        [](const int32_t* a, size_t n_ids, const int32_t* d) {
                            return basalt::core::conversation_ids_equal(a, n_ids, d);
                        });
                }
                bytes = image.bytes();
                conversations->put_slot(std::move(image), bs.size());
                for (auto& sc : conversations->take_spilled())
                    if (!disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec)) disk.put(std::move(sc), kDiskQueueCap);
            } else {
                basalt::log::warn("basalt serve", "KV pool: %s's idle conversation could not be captured (%s)", who.c_str(), e.c_str());
                to_ram = false;
            }
        }
        bool on_disk = !to_ram && keep && disk.enabled() && disk_has(ids, imgs, cks, cvec, /*exact=*/direct_arena);
        bool parked_direct = false;
        if (!to_ram && !on_disk && keep && direct_arena && tokens >= effective_disk_min_tokens() && disk.fits(est)) {
            std::vector<ConvCheckpoint> park_cks = cks;
            if (b == 0 && slot0_solo() && solo_cvec() == cvec) {
                merge_prefix_checkpoints(
                    solo_checks(), park_cks, ids, imgs,
                    [this](const std::vector<ImgKey>& m, int64_t l) { return imgs_below(m, l); },
                    [](const int32_t* a, size_t n_ids, const int32_t* d) {
                        return basalt::core::conversation_ids_equal(a, n_ids, d);
                    });
            }
            std::string de;
            if (direct_park_active(ids, imgs, park_cks, cvec, de, yield)) {
                on_disk = true;
                parked_direct = true;
            } else {
                basalt::log::warn("basalt serve", "KV pool: %s's idle conversation direct park to disk skipped (%s)",
                                  who.c_str(), de.c_str());
            }
        }
        if (yield && keep && !to_ram && !on_disk) {
            set_active(active);
            double& noted = b >= 0 ? bs[(size_t) b].park_noted : solo_park_noted;
            const double since = b >= 0 ? bs[(size_t) b].idle_busy : solo_idle_busy;
            if (noted != since)
                basalt::log::info("basalt serve", "KV pool: %s's idle conversation of %lld tokens stays in VRAM: neither RAM (%zu MiB "
                                  "above the %llu MiB floor) nor the disk tier keeps it; %s", who.c_str(), (long long) tokens,
                                  est >> 20, (unsigned long long) (floor >> 20), sessions_[0]->kv_pool_line().c_str());
            noted = since;
            return false;
        }
        session().kv_trim(0);
        set_active(active);
        if (b >= 0) bs[(size_t) b].cached = false;
        else live_ok = false;
        ids.clear();
        imgs.clear();
        cks.clear();
        if (b == 0 && slot0_solo()) clear_solo_book();
        char where[64];
        if (to_ram) std::snprintf(where, sizeof where, "to RAM (%.0f MiB)", (double) bytes / 1048576.0);
        else if (parked_direct) std::snprintf(where, sizeof where, "direct-parked to disk (kv_ssd)");
        else std::snprintf(where, sizeof where, "%s", on_disk ? "kept on disk only" : keep ? "dropped (RAM below its floor)" : "dropped (below the token minimum)");
        basalt::log::info("basalt serve", "KV pool: %s's idle conversation of %lld tokens left VRAM %s in %.0f ms; %s", who.c_str(),
                          (long long) tokens, where, std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                          sessions_[0]->kv_pool_line().c_str());
        if (to_ram) report_conversations();
        return true;
    }
    /// Slot `b`'s session backs `positions` positions; while the experts want room back (pool_yield) or the pool is short,
    /// idle conversations (other than b's, the solo one only with `solo`) leave VRAM. Refused when none is left to go.
    basalt::model::Result pool_back(int b, int64_t positions, bool solo) {
        basalt::model::ModelSession& s = *sessions_[(size_t) b];
        const bool yielded = pool_yield(b, positions, solo);
        auto back = [&] {
            auto result = s.kv_back(positions);
            if (result.host_bytes) {
                capture_admit_shedding(result.host_bytes, basalt::platform::ram_reserve());
                result = s.kv_back(positions);
                // A RAM swap can itself block the host extent it needs
                // on restore. Release snapshots before putting slots to sleep.
                for (auto& sl : bs) {
                    if (!result.host_bytes) break;
                    if (!sl.swapped || sl.swap.empty() || !sl.replayable()) continue;
                    sl.free_swap();
                    basalt::platform::release_free_heap();
                    result = s.kv_back(positions);
                }
            }
            return result;
        };
        basalt::model::Result r = back();
        if (r.ok() && yielded) s.kv_room_take();
        if (r.status != basalt::model::Status::Refused) return r;
        bool noted = false;
        for (const auto& idle : pool_idle(b, solo)) {
            if (!noted)
                basalt::log::info("basalt serve", "KV pool short: slot %d needs %lld positions; idle conversations leave VRAM (%s)", b,
                                  (long long) positions, s.kv_pool_line().c_str());
            noted = true;
            const bool parked = pool_park(idle.second, false);
            r = back();
            if (r.ok() && parked) s.kv_room_take();
            if (r.status != basalt::model::Status::Refused) return r;
        }
        // BYIELD retained a prefix as an optimization. Its owner still
        // holds the full prompt and can restart from zero.
        for (int i = 0; i < (int) bs.size(); ++i) {
            auto& sl = bs[i];
            if (i == b || sl.active || !sl.partial || (i == 0 && !solo)) continue;
            sl.cached = sl.partial = false;
            sl.partial_prompt.clear();
            sl.partial_imgs.clear();
            drop_slot(i);
            r = back();
            if (r.status != basalt::model::Status::Refused) return r;
        }
        return r;
    }
    /// Before slot `b` backs `positions` positions: while the model's experts want room back (kv_room_wanted), idle
    /// conversations other than b's leave VRAM, the longest idle first, so that cached KV never holds the card that the
    /// experts give up to running conversations - each to RAM or the disk tier: one neither keeps stays (pool_park's
    /// yield), since its next turn would read it all again, and is not offered again in that idle spell (park_refused).
    /// True when one left: the experts then take the room the back leaves.
    bool pool_yield(int b, int64_t positions, bool solo) {
        const auto idle = pool_idle(b, solo);
        if (idle.empty()) return false;
        basalt::model::ModelSession& s = *sessions_[(size_t) b];
        const auto now = Clock::now();
        int parked = 0;
        for (const auto& it : idle) {
            const uint64_t want_all = s.kv_room_wanted(positions);
            if (want_all == 0) break;
            if (park_refused(it.second)) continue;
            const uint64_t want_cache = sessions_[0]->kv_room_wanted(0);
            const bool only_cache_regrow = (want_all <= want_cache);
            if (only_cache_regrow) {
                const auto idle_at = it.second >= 0 ? bs[(size_t) it.second].idle_at : solo_idle_at;
                if (idle_at.time_since_epoch().count() > 0 &&
                    std::chrono::duration<double>(now - idle_at).count() < 0.9)
                    continue;
            }
            if (pool_park(it.second, true)) ++parked;
        }
        if (parked > 0)
            basalt::log::info("basalt serve", "KV pool: %d idle conversations left VRAM for the experts (%s)", parked,
                              s.kv_pool_line().c_str());
        return parked > 0;
    }
    /// Before slot `b` reads `tokens` prompt tokens: while the read lacks room for buffers of its own (prompt_room_wanted),
    /// idle conversations other than b's leave VRAM, the longest idle first - a read without that room borrows the
    /// experts' and gives them back after it, which costs more than parking cached KV. As in pool_yield, one neither RAM
    /// nor the disk tier keeps stays (pool_park's yield): its next turn would read it all again.
    void pool_yield_read(int b, int64_t tokens, bool window_eligible = true) {
        basalt::model::ModelSession& s = *sessions_[(size_t) b];
        constexpr uint64_t kMaxCost = (std::numeric_limits<uint64_t>::max)();
        uint64_t loan_cost = kMaxCost;
        if (s.prompt_room_wanted(tokens, window_eligible, &loan_cost) == 0) return;
        const auto now = Clock::now();
        int parked = 0;
        uint64_t parked_cost = 0;
        for (const auto& it : pool_idle(b, b != 0)) {
            if (park_refused(it.second)) continue;
            if (loan_cost < kMaxCost) {
                const int idx = it.second >= 0 ? it.second : 0;
                const int64_t idle_toks = (int64_t) (it.second >= 0 ? bs[(size_t) it.second].ids.size() : live.size());
                const uint64_t kv_bytes = sessions_[(size_t) idx]->running_bytes() +
                                          sessions_[(size_t) idx]->cells_bytes(idle_toks);
                const auto idle_at = it.second >= 0 ? bs[(size_t) it.second].idle_at : solo_idle_at;
                const bool hot = idle_at.time_since_epoch().count() > 0 &&
                                 std::chrono::duration<double>(now - idle_at).count() < 15.0;
                const uint64_t this_cost = hot && kv_bytes <= kMaxCost / 2 ? kv_bytes * 2 : kv_bytes;
                if (this_cost > loan_cost - std::min(parked_cost, loan_cost)) continue;
                if (!pool_park(it.second, true)) continue;
                parked_cost += this_cost;
            } else {
                if (!pool_park(it.second, true)) continue;
            }
            ++parked;
            loan_cost = kMaxCost;
            if (s.prompt_room_wanted(tokens, window_eligible, &loan_cost) == 0) break;
        }
        if (parked > 0)
            basalt::log::info("basalt serve", "KV pool: %d idle conversations left VRAM for a read of %lld tokens (%s)", parked,
                              (long long) tokens, s.kv_pool_line().c_str());
    }
    /// The active slots that sat out the last round for want of room (none: a new batch request is admitted).
    int pool_waiting() const {
        int n = 0;
        for (size_t b = 0; b < pool_ready_.size() && b < bs.size(); ++b) n += bs[b].active && !pool_ready_[b];
        return n;
    }

    /// Whether any batch slot runs a request (one that may yet give its room back).
    bool batch_running() const {
        for (const BSlot& sl : bs)
            if (sl.active) return true;
        return false;
    }

    basalt::model::ModelSession& session() { return *sessions_[(size_t) active_]; }
    int active_slot() const { return active_; }
    void prepare_resume(int b, const uint8_t* data, size_t bytes, int64_t remaining, bool cells) {
        std::vector<int> active;
        for (int i = 0; i < (int) bs.size(); ++i)
            if (i != b && bs[i].active && !bs[i].swapped) active.push_back(i);
        slot_session(b).prepare_resume(data, bytes, remaining, active, cells);
    }
    void set_active(int slot) { active_ = slot; }
    void set_slot_sampling(int slot, const basalt::kernels::SamplerParams& sp) { slot_sampling[(size_t) slot] = sp; }
    const basalt::model::ModelDesc& desc() const { return model_.desc(); }
    /// The solo windows' policy (basalt/spec/draft_policy.hpp; the batch windows' is bpolicy): learns this machine's round
    /// times and the drafter's acceptance across requests.
    std::optional<basalt::spec::DraftPolicy> policy;
    /// Prompt lookup (--suffix-draft) for a model whose sessions take copied drafts: the solo request's history.
    bool lookup_on() const { return o.suffix_draft > 0 && sessions_[0]->copy_drafts(); }
    std::optional<basalt::spec::SuffixDrafter> sfx;
    /// --draft-log FILE, opened once.
    FILE* draft_log() override {
        static FILE* const f = basalt::core::diagnostics().draft_log.empty()
                                   ? nullptr
                                   : basalt::platform::open_file_utf8(basalt::core::diagnostics().draft_log, "a");
        return f;
    }

private:
    bool memory_reply(long long reserve, int64_t slots, std::string* reply) {
        size_t free_b = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free_b, &total_b);
        char line[160];
        char held[48] = "";   // a session with no cache names no slots
        if (slots >= 0) std::snprintf(held, sizeof held, " expert_slots=%lld", (long long) slots);
        std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld%s vram_free_mib=%lld\n", reserve, held,
                      (long long) (free_b >> 20));
        if (reply != nullptr) *reply = line;
        else std::fputs(line, stdout);
        return true;
    }

    std::optional<basalt::program::grammar::PackVocab> vocab_;
    std::vector<uint8_t> pool_ready_;   // per slot: whether it runs in this round (0: it waits for the KV pool)
    basalt::model::LoadedModel& model_;
    std::vector<std::unique_ptr<basalt::model::ModelSession>> sessions_;
    std::vector<std::pair<int, double>> card_h2d_gbps_;
    int active_ = 0;
};

class SessionRequest final : public Request {
public:
    explicit SessionRequest(SessionRuntime& runtime) : Request(runtime), rt_(runtime) {}

    static constexpr bool kSpeculates = true;
    /// No adaptive step: the model's tiers move by themselves.
    struct TierStep {
        explicit TierStep(SessionRequest&) {}
        void before_window(int, int, bool) {}
        void after_commit() {}
        void finish() {}
        bool ok() const { return true; }
    };
    Flow decode_begin() { return Flow::proceed; }
    void seed_tiers() {}
    void decode_state_begin() {
        draws_ = (uint64_t) reply_drawn();
        n_draft_ = 0;
        hybrid_drafts_ = false;
        drafts_.assign((size_t) max_window(), 0);
        conf_.assign((size_t) max_window(), 0.0f);
        sbuf_.assign((size_t) max_window(), 0);
        if (rt_.sfx && (!in_slot || solo_req))
            rt_.sfx->sync(ids32.data(), ids32.size());
    }
    void decode_stats_begin() {
        // the request begins: the baseline its expert counts are read against
        counts0_ = rt_.session().expert_counts();
        draft_log_ = basalt::core::diagnostics().draft_log.empty() ? nullptr : rt_.draft_log();
        if (draft_log_ != nullptr) {
            std::fprintf(draft_log_, "R temp=%g S=%d\n", (double) req_temperature, max_window());
            std::fflush(draft_log_);
        }
    }
    int max_window() const { return rt_.session().max_window(); }
    int max_verify_window() const { return std::max({1, rt_.session().max_window(), rt_.session().max_verify_window()}); }
    int draft_window() {
        if (n_draft_ > 0 && conf_[0] > 1.5f)
            return (int) std::max<int64_t>(1, std::min<int64_t>(n_draft_ + 1, most_rows()));
        const int T = rt_.policy->window(conf_.data(), n_draft_);
        return (int) std::max<int64_t>(1, std::min<int64_t>(T, most_rows()));
    }
    // the context's end, or a position the session changes state at (window_limit)
    int64_t most_rows() const {
        const int limit = rt_.session().window_limit(p);
        const int64_t room = runtime_.o.max_context - p;
        return limit > 0 ? std::min<int64_t>(room, limit) : room;
    }
    // a lookup proposal takes the window when its first token is the drafter's (or the drafter has none) and the policy
    // expects more tokens per ms from it
    void lookup_window(int& T, bool& from_sfx, int& sfx_match) {
        if (!rt_.sfx || first_window || ppl != nullptr) return;
        const int most = (int) std::min<int64_t>(max_window(), most_rows());
        if (most < 2) return;
        const int k = rt_.sfx->propose(most - 1, sbuf_.data());
        sfx_match = rt_.sfx->last_match();
        const bool is_tree = n_draft_ > 0 && conf_[0] > 1.5f;
        const bool allow_override = sfx_match >= basalt::spec::SuffixDrafter::LONG_ORDER && (is_tree || n_draft_ == 0 || conf_[0] < 0.85f);
        if (k <= 0 || (n_draft_ > 0 && sbuf_[0] != drafts_[0] && !allow_override)) return;
        const basalt::spec::DraftPolicy::Pick pk = is_tree ? rt_.policy->choose(T, k, sfx_match)
                                                        : rt_.policy->choose_window(conf_.data(), n_draft_, k, sfx_match);
        if (pk.lookup) {
            T = std::min(pk.t, most);
            from_sfx = true;
        }
    }
    void fill_drafts(int T, bool from_sfx) {
        for (int i = 1; i < T; ++i) window[(size_t) i] = from_sfx ? sbuf_[(size_t) i - 1] : drafts_[(size_t) i - 1];
        own_drafts_ = !from_sfx;
        grammar_mutated_ = false;
    }
    bool window_held() const { return false; }
    bool is_tree_draft() const { return n_draft_ > 0 && conf_[0] > 1.5f; }
    int grammar_extend_limit(int n_in, bool from_sfx, int sfx_match) const {
        int lim = 0;
        double joint = 1.0;
        for (; lim < n_in; ++lim) {
            joint *= from_sfx ? rt_.policy->lookup_rate(sfx_match) : rt_.policy->chance_rate(conf_[(size_t) lim]);
            if (joint < 0.60) break;
        }
        return lim;
    }
    // Sessions returning copy_drafts() == false are pruning-only under grammars by design (no forced appends).
    bool can_grammar_draft() const { return rt_.session().copy_drafts(); }
    void note_grammar_draft(bool pruned, bool added) {
        if (added) own_drafts_ = false;
        if (pruned || added) grammar_mutated_ = true;
    }
    bool can_continue_after_redraw(bool greedy) const { return tree_acc_ < 0 && (!own_drafts_ || greedy); }
    // A reply already in flight has priority over other slots at admission.
    int before_window(int T, int64_t at) {
        const int b = rt_.active_slot();
        const int64_t want = std::min<int64_t>(at + T, runtime_.o.max_context);
        auto r = rt_.pool_back(b, want, b != 0);
        if (r.status == basalt::model::Status::Refused && rt_.batch_running())
            r = rt_.preempt_for(b, want, true);
        if (r.ok()) return 0;
        if (r.status != basalt::model::Status::Refused) {
            runtime_.err = r.message;
            return 2;
        }
        kv_stop = "the KV pool has no room for this conversation to reach " + std::to_string(want) + " positions (" + r.message + ")";
        return 1;
    }
    int32_t* history_stage() {
        history_.resize((size_t) std::max<int64_t>({(int64_t) max_verify_window(), (int64_t) rt_.session().prompt_fold_window(), n - fold_p0}) * hist_n);
        return history_.data();
    }
    void upload_history(int) {}
    void mark_before_run() {}
    bool gpu_penalty_ring_capable() const { return rt_.session().gpu_penalty_ring_capable(); }
    bool sync_penalty_ring(const int32_t* toks, int64_t n_toks) {
        const basalt::model::Result r = rt_.session().sync_penalty_ring(toks, n_toks);
        if (!r.ok()) {
            basalt::log::warn("basalt serve", "GPU penalty ring seed failed (%s); falling back to host rows",
                              r.message.c_str());
            return false;
        }
        return true;
    }
    void set_window_fast_meta(bool fast, bool use_gpu_ring, bool auto_draft, int auto_draft_n) {
        fast_path_ = fast;
        use_gpu_penalty_ring_ = use_gpu_ring;
        auto_draft_ = auto_draft;
        auto_draft_n_ = auto_draft_ ? auto_draft_n : 0;
    }
    bool overlap_window_capable() const { return rt_.session().overlap_window_capable(); }
    void rollback_speculative(int64_t target_pos, int64_t target_ids_len, bool& pen_synced) {
        const basalt::model::Result r = rt_.session().rollback_speculative_window(target_pos, target_ids_len);
        if (!r.ok()) {
            basalt::log::warn("basalt serve", "speculative rollback failed: %s", r.message.c_str());
        }
        if (hist_n > 0 && pen_synced) {
            bool exact_ok = false;
            const basalt::model::Result pr = rt_.session().rollback_penalty_ring(target_ids_len, exact_ok);
            if (!pr.ok() || !exact_ok) pen_synced = false;
        }
    }
    bool run_window(int T, int e0, int&) {
        basalt::model::DecodeRequest d;
        d.tokens = window.data();
        d.n_tokens = T;
        d.pos = p;
        const bool tail_only = e0 == T - 1 && T > 1 && req_logprobs < 0 && (gguard == nullptr || !gguard->on()) && ppl == nullptr;
        d.drawn_drafts = own_drafts_ && e0 == 0 && ppl == nullptr && T > 1;
        if (tail_only) d.next_token = &outv[(size_t) e0];
        else (T > 1 ? d.row_tokens : d.next_token) = outv.data();
        d.sampling = &req_sp;
        d.history = hist_n > 0 && !use_gpu_penalty_ring_ ? history_.data() + (tail_only ? (size_t) e0 * hist_n : 0) : nullptr;
        d.history_len = hist_n;
        d.use_gpu_penalty_ring = use_gpu_penalty_ring_;
        d.fast_path = fast_path_;
        d.auto_draft = auto_draft_;
        d.auto_draft_n = auto_draft_n_;
        d.eos_ids = runtime_.o.eos_ids.data();
        d.n_eos = (int) std::min<size_t>(runtime_.o.eos_ids.size(), basalt::kernels::kPipeMaxEos);
        d.rem_tokens = std::max<int64_t>(1, max_new - produced_n);
        req_sp.counter = draws_;
        tree_acc_ = -1;
        if (T > 1 && !tail_only && own_drafts_ && !grammar_mutated_ && ppl == nullptr) d.tree_accepted = &tree_acc_;
        const basalt::model::Result r = rt_.session().decode_window(d);
        if (r.ok() && tree_acc_ >= 0)
            for (int i = 1; i <= tree_acc_; ++i) window[(size_t) i] = outv[(size_t) i - 1];
        refused_ = r.status == basalt::model::Status::Refused;
        if (refused_) basalt::log::warn("basalt serve", "%s", r.message.c_str());
        if (!r.ok()) error_ = r.message;
        return r.ok();
    }
    bool take_held(int) { return false; }
    bool window_failed() const { return false; }
    bool window_refused() const { return refused_; }
    const char* window_error() const { return error_.c_str(); }
    void relax_note_forced(int) {}
    int accept_drafts(int T) {
        if (tree_acc_ >= 0) return tree_acc_;
        int a = 0;
        while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
        return a;
    }
    int tree_acc_ = -1;
    bool grammar_mutated_ = false;
    bool resample_row(int row, int64_t, const std::vector<float>& bias, int32_t& tok, std::string& e) {
        const basalt::model::Result r = rt_.session().resample_row(row, bias.data(), tok);
        if (!r.ok()) e = r.message;
        return r.ok();
    }
    bool copy_logits(int row, float* out) { return rt_.session().copy_logits(row, out).ok(); }
    bool row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
        return rt_.session().row_logprobs(row0, n, picks, top, out).ok();
    }
    bool after_accept(int, int&, int, bool, bool, bool, bool, bool& hold) {
        hold = false;
        return true;
    }
    void note_draft_probs(bool from_sfx, int n_neural) {
        if (from_sfx || n_neural <= 0) window_conf_.clear();
        else window_conf_.assign(conf_.begin(), conf_.begin() + std::min(n_neural, n_draft_));
    }
    void stamp_before_commit() {}
    // each row's pick is the draw of its own index, whatever the width of the window
    bool commit(int keep, std::string& e, int phase) {
        if (phase != 2) return true;
        draws_ += (uint64_t) keep;
        basalt::model::ModelSession* s = &rt_.session();
        const basalt::model::Result r = s->decode_kept(&s, &keep, 1);
        if (!r.ok()) e = r.message;
        return r.ok();
    }
    void on_token(int32_t tok) {
        if (rt_.sfx) rt_.sfx->append(tok);
    }
    void count_round() {}
    // The next window's drafts start before this window's tokens go out, which run in their shadow.
    template <class After>
    bool draft_next(int T, int a, int e0, int, bool, bool, bool will_draft, After& after_launch) {
        n_draft_ = 0;
        hybrid_drafts_ = false;
        if (!will_draft || max_window() < 2 || ppl != nullptr) return true;
        // Skip launching the GPU drafter when prompt lookup already has a long high-confidence exact match at the new tail.
        if (!auto_draft_ && rt_.sfx && ppl == nullptr && a >= e0) {
            int pre_match = 0;
            const int pre_k = rt_.sfx->propose_after(outv.data() + e0, (size_t) (a - e0 + 1), max_window() - 1, sbuf_.data(), &pre_match);
            if (pre_match >= 2 * basalt::spec::SuffixDrafter::LONG_ORDER && pre_k >= basalt::spec::SuffixDrafter::LONG_ORDER &&
                rt_.policy->lookup_rate(pre_match) >= 0.90) {
                after_launch();
                return true;
            }
        }
        const int n = drafts_ahead(T, max_window());
        bool hooked = false;
        const std::function<void()> hook = [&] { hooked = true; after_launch(); };
        rt_.session().set_draft_launch_hook(&hook);
        const basalt::model::Result dr = rt_.session().draft_begin(outv[(size_t) a], p + a + 1, n);
        rt_.session().set_draft_launch_hook(nullptr);
        if (!dr.ok()) {
            if (dr.status == basalt::model::Status::NotImplemented) return true;
            runtime_.err = dr.message;
            return false;
        }
        if (!hooked) after_launch();
        // room for every draft the session makes (a block drafter may make more than asked, the policy picks); a draft
        // no window can hold need not be made, but a lookup proposal is matched against the first
        const auto need = [this](const float* c, int j, int m) { return (j == 0 && rt_.sfx) || rt_.policy->may_verify(c, j, m); };
        if (basalt::model::Result r = rt_.session().draft_end(drafts_.data(), conf_.data(), max_window() - 1, n_draft_, need); !r.ok()) {
            runtime_.err = r.message;
            return false;
        }
        // Hybrid drafter -> suffix continuation: when confident drafts re-enter verbatim prompt text after an edit,
        // extend the window up to max_window() - 1 using the suffix index.
        if (rt_.sfx && ppl == nullptr && n_draft_ >= 4 && n_draft_ < max_window() - 1) {
            double joint = 1.0;
            for (int i = 0; i < n_draft_; ++i) joint *= (double) conf_[(size_t) i];
            if (joint >= 0.60) {
                int tail_match = 0;
                const int ext = rt_.sfx->propose_after(drafts_.data(), (size_t) n_draft_, max_window() - 1 - n_draft_,
                                                       drafts_.data() + n_draft_, &tail_match);
                if (ext > 0 && tail_match >= 6) {
                    const float q = (float) rt_.policy->lookup_rate(tail_match);
                    for (int j = 0; j < ext; ++j) conf_[(size_t) (n_draft_ + j)] = q;
                    n_draft_ += ext;
                    hybrid_drafts_ = true;
                }
            }
        }
        return true;
    }
    bool draft_fatal() const { return false; }
    void window_timing(int T, int a, bool from_sfx, Clock::time_point round0, Clock::time_point tw0, Clock::time_point tw1, Clock::time_point) {
        if (draft_log_ == nullptr) return;
        const auto msd = [](Clock::time_point x, Clock::time_point y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
        std::fprintf(draft_log_, "W %d %d %d %.3f %.3f %.3f", T, a, from_sfx ? 1 : 0, msd(round0, tw0), msd(tw0, tw1), msd(tw1, Clock::now()));
        for (float c : window_conf_) std::fprintf(draft_log_, " %.4f", (double) c);
        std::fputc('\n', draft_log_);
    }
    bool window_parts(basalt::core::WindowParts& p) const { return rt_.session().window_parts(p); }
    bool window_cold() const { return rt_.session().window_cold(); }
    void observe_policy(bool from_sfx, bool from_grammar, int n_neural, int T, int a, int sfx_match, Clock::time_point round0) {
        if (ppl != nullptr) return;   // a quality gate's windows are forced, not drafted
        const basalt::model::ModelSession& s = rt_.session();
        const double ms = s.window_cold() ? 0.0 : std::chrono::duration<double, std::milli>(Clock::now() - round0).count() - s.window_capture_ms();
        if (!from_grammar) {
            if (from_sfx) rt_.policy->observe(true, T, a, sfx_match, ms);
            else rt_.policy->observe_window(window_conf_.data(), T, a, ms);
        } else {
            rt_.policy->observe_cost(T, ms);
            if (!from_sfx && n_neural > 0 && (int) window_conf_.size() >= n_neural)
                rt_.policy->observe_chances(window_conf_.data(), n_neural + 1, std::min(a, n_neural));
        }
    }
    void mark_after_window() {}
    void mark_loop_end() {}
    void shed_low() { rt_.shed_if_low(); }
    void stamp_loop_end() {}
    void decode_end() {}

private:
    Flow prepare_image() override;
    Flow admit_room() override;
    bool can_grow_prompt(int64_t grown) override {
        const int cap = ppl != nullptr ? max_verify_window() : max_window();
        const int64_t want = std::min<int64_t>(grown + cap, runtime_.o.max_context);
        const int b = rt_.active_slot();
        return rt_.pool_back(b, want, b != 0).ok();
    }
    void on_prompt_spliced(const std::vector<ImgKey>& prefix_imgs, int64_t delta) override {
        for (size_t i = 0; i < blocks_.size(); ++i)
            blocks_[i].at = i < prefix_imgs.size() ? prefix_imgs[i].start : blocks_[i].at + delta;
    }
    Flow decode() override { return decode_loop(*this); }
    Flow make_room() override {
        const int64_t kv_need = std::max<int64_t>(
            {n, incoming ? (int64_t) incoming->live.ids.size() : 0, direct_disk ? on_disk.tokens : 0});
        runtime_.park_keep = slot_source;
        rt_.park_idle_for(rt_.active_slot(), kv_need);
        return Flow::proceed;
    }
    bool release_room() override {
        if (geni && runtime_.admit_slot >= 0) return true;
        if (rt_.session().trim_kv(n + 4096) > 0) rt_.kv_ceiling_note();
        // a pooled session's cells past this request's prompt and first window go back to the pool, and the experts
        // take the room they leave
        rt_.session().kv_trim(std::min<int64_t>(n + max_window(), runtime_.o.max_context));
        rt_.session().kv_room_take();
        return true;
    }
    bool prepared_ = false;
    void prepare(const ConvCheckpoint& c, bool cells) {
        const auto remaining = runtime_.admit_slot >= 0 ? runtime_.admit_max_new : max_new;
        rt_.prepare_resume(rt_.active_slot(), c.state_a.data(), c.state_a.size(), remaining, cells);
        prepared_ = true;
    }
    bool checkpoint_mount(const ConvCheckpoint& c) override {
        if (!prepared_) prepare(c, false);
        const basalt::model::Result r = rt_.restore_running_from(c.state_a, (int64_t) c.ids.size());
        if (!r.ok()) runtime_.err = r.message;
        return r.ok();
    }
    Flow set_sampling() override {
        hist_n = req_sp.penalty_last_n;
        const basalt::model::Result r = rt_.session().set_logit_bias(req_bias_present ? req_bias.data() : nullptr);
        if (!r.ok()) {
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::next;
        }
        return Flow::proceed;
    }
    Flow read_to(int64_t to) override;
    Flow read_windows(int64_t to, int fw);
    basalt::model::Result read_beside(basalt::model::PrefillRequest& pr, bool& failed);
    bool yield_admission();
    Flow slot_bind() override { rt_.set_active(slot_b); return Flow::proceed; }
    // a slot's prompt lookup history: the conversation, then the token its first window feeds
    void slot_init(BSlot& sl) override {
        if (!rt_.lookup_on()) return;
        if (!sl.sfx)
            sl.sfx = std::make_unique<basalt::spec::SuffixDrafter>(std::max(1, runtime_.o.suffix_draft), 64,
                                                                   (size_t) runtime_.o.max_context + 4096);
        sl.sfx->sync(runtime_.live.data(), runtime_.live.size());
        sl.sfx->append(x);
    }
    Flow restore_image() override {
        const int64_t positions = (int64_t) incoming->live.ids.size();
        // a conversation stored by a build whose running state had another layout is read again, not mounted
        bool sized = incoming->live.state_a.size() == rt_.running_bytes_at(positions);
        for (const ConvCheckpoint& c : incoming->checkpoints)
            sized = sized && c.state_a.size() == rt_.running_bytes_at((int64_t) c.ids.size());
        // A fork can borrow the cells of a much deeper live branch. Only
        // the checkpoint at the matched prefix predicts the new branch.
        if (sized && in_live) prepare(incoming->live, true);
        else if (sized) {
            for (const auto& c : incoming->checkpoints) {
                if ((int64_t) c.ids.size() != in_tokens) continue;
                prepare(c, true);
                break;
            }
        }
        basalt::model::Result r = sized ? rt_.session().restore_cells(incoming->kv, positions)
                                        : basalt::model::Result{basalt::model::Status::Error, "its running state has another size"};
        if (r.ok()) r = rt_.restore_running_from(incoming->live.state_a, positions);
        if (r.ok()) r = rt_.session().set_history(incoming->live.ids.data(), positions);
        if (!r.ok()) {
            basalt::log::warn("basalt serve", "conversation cache: restoring a parked conversation failed (%s); reading the prompt from the start", r.message.c_str());
            incoming.reset();
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.checks.clear();
            resume = 0;
            from_live = false;
        }
        return Flow::proceed;
    }
    bool can_direct_arena_restore() const override { return rt_.session().direct_arena_kv_capable(); }
    bool restore_direct_disk(const basalt::core::ConversationStore::Match& m) override {
        ConvCheckpoint live_ck;
        std::vector<ConvCheckpoint> cks;
        bool cvec_out = true;
        basalt::model::Result r = rt_.session().restore_direct_arena(runtime_.disk, m, live_ck, cks, cvec_out);
        const int64_t positions = (int64_t) live_ck.ids.size();
        if (r.ok()) prepare(live_ck, false);
        if (r.ok()) r = rt_.restore_running_from(live_ck.state_a, positions);
        if (r.ok()) r = rt_.session().set_history(live_ck.ids.data(), positions);
        if (!r.ok()) {
            basalt::log::warn("basalt serve",
                              "conversation cache: direct-restoring %lld tokens from disk (kv_ssd) failed (%s); "
                              "reading the prompt from the start",
                              (long long) m.tokens, r.message.c_str());
            return false;
        }
        runtime_.conversations->limit_reuse(0);
        runtime_.live = std::move(live_ck.ids);
        runtime_.live_imgs = std::move(live_ck.imgs);
        runtime_.checks = std::move(cks);
        runtime_.cvec_cached = cvec_out;
        resume = positions;
        from_live = true;
        return true;
    }
    void adopt_checkpoints() override { runtime_.checks = std::move(incoming->checkpoints); }
    bool slot_leave() override { rt_.set_active(0); return true; }
    void slot_set_sampling(int slot) override { rt_.set_slot_sampling(slot, req_sp); }
    Flow prompt_end() override {
        rt_.session().admissions_follow(runtime_.admit_hold);
        rt_.session().end_prompt();
        rt_.session().admissions_follow(false);
        return Flow::proceed;
    }
    bool turn_checkpoint_at_last_token() const override { return true; }
    DoneCounts done_counts() override {
        const basalt::model::ModelSession::ExpertCounts c = rt_.session().expert_counts();
        DoneCounts dc;
        dc.hits = c.hits - counts0_.hits;
        dc.lookups = c.lookups - counts0_.lookups;
        dc.offloaded = c.offloaded - counts0_.offloaded;
        dc.file_blobs = c.files - counts0_.files;
        return dc;
    }
    void report_request(const DoneCounts& dc) override { report_expert_counts(dc); }

    void progress_line(const char* tag, int64_t at_pos) {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
        basalt::protocol::emit("%s %lld %lld %.0f %.1f\n", tag, (long long) at_pos, (long long) n, ms,
                               ms > 0.0 ? 1000.0 * (double) (at_pos - resume) / ms : 0.0);
    }

    SessionRuntime& rt_;
    std::vector<Block> blocks_;
    std::vector<int32_t> history_;
    uint64_t draws_ = 0;
    bool own_drafts_ = false;
    bool hybrid_drafts_ = false;   // the window's drafts are the drafter's (fill_drafts), not a lookup proposal
    bool fast_path_ = false;
    bool use_gpu_penalty_ring_ = false;
    bool auto_draft_ = false;
    int auto_draft_n_ = 0;
    std::vector<int32_t> drafts_, sbuf_;
    std::vector<float> conf_, window_conf_;
    int n_draft_ = 0;
    FILE* draft_log_ = nullptr;
    basalt::model::ModelSession::ExpertCounts counts0_;
    std::string error_;
    bool refused_ = false;   // the last window was refused (Status::Refused): the request ends, the engine serves on
    size_t next_block_ = 0;
    double live_ms_ = -1e9;
};

Flow SessionRuntime::run_request() {
    SessionRequest request(*this);
    return request.execute();
}

// A live snapshot has no turn checkpoints: the arena must retain the exact position, including
// the generated tail. The slot still owns its pending token, sampler, image keys and checkpoints.
bool SessionRuntime::swap_out(int b) {
    BSlot& sl = bs[(size_t) b];
    if (pipeline_slot_inflight(b) || sl.swapped) return false;
    auto& s = *sessions_[(size_t) b];
    const uint64_t need = s.running_bytes() + s.cells_bytes(sl.p);
    const auto floor = basalt::platform::ram_reserve();
    const bool direct = disk.is_arena() && s.direct_arena_kv_capable() && (int64_t) sl.ids.size() == sl.p;
    const auto to_ram = [&] {
        if (!capture_admit_shedding(need, floor)) return;
        try {
            if (!save_running_now(s, sl.swap_state, sl.p).ok() || !s.save_cells(sl.swap, sl.p).ok() ||
                !capture_admit(0, floor)) sl.free_swap();
        } catch (const std::bad_alloc&) {
            sl.free_swap();
        }
    };
    if (sl.p > 0) {
        const bool ram_first = !direct || conversations->admits_slot(need);
        if (ram_first) to_ram();
        if (!sl.has_snapshot() && direct && disk.fits(need)) {
            disk.flush();
            if (can_stage_state(s.running_bytes())) {
                try {
                    ConvCheckpoint live_ck;
                    live_ck.ids = sl.ids;
                    live_ck.imgs = sl.imgs;
                    bool parked = false;
                    auto r = save_running_now(s, live_ck.state_a, sl.p);
                    if (r.ok()) r = s.park_direct_arena(disk, live_ck, {}, sl.cvec, parked);
                    if (r.ok() && parked) sl.disk_hold = disk.hold_live(live_ck, sl.cvec, sl.disk_swap);
                    if (!sl.disk_hold)
                        basalt::log::warn("basalt serve", "KV pool: slot %d could not retain its snapshot (%s)", b, r.message.c_str());
                } catch (const std::bad_alloc&) {
                    sl.free_swap();
                }
            }
        }
        // A full arena must not strand an image slot when a transient RAM swap still fits.
        if (!sl.has_snapshot() && !ram_first && !sl.replayable()) to_ram();
    }
    if (!sl.has_snapshot() && !sl.replayable()) return false;
    s.kv_trim(0);
    sl.swapped = true;
    ++preempted_total_;
    const char* where = sl.disk_hold ? "its cells on SSD" : sl.has_snapshot() ? "its cells in RAM" : "replay on return";
    basalt::log::info("basalt serve", "KV pool: slot %d preempted at %lld positions, %s (%s)", b, (long long) sl.p,
                      where, s.kv_pool_line().c_str());
    return true;
}
// A request longer than every running slot's conversation that the pool cannot back takes its room from the newest running
// slots (preempted: they resume, oldest first, once the pool backs them); a shorter one waits for a slot's end.
basalt::model::Result SessionRuntime::preempt_for(int b, int64_t positions, bool running) {
    std::vector<int> order;
    int64_t longest = 0;
    for (int i = 0; i < (int) bs.size(); ++i)
        if (i != b && bs[(size_t) i].active && !bs[(size_t) i].swapped) {
            order.push_back(i);
            longest = std::max(longest, bs[(size_t) i].p);
        }
    if (!running && positions <= longest)
        return {basalt::model::Status::Refused, "a running request already owns a window this large"};
    basalt::model::Result r{basalt::model::Status::Refused, "no running slot can be suspended safely"};
    if (order.empty()) return r;
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return bs[(size_t) x].t0 > bs[(size_t) y].t0; });
    for (const int y : order) {
        if (!swap_out(y)) continue;
        r = pool_back(b, positions, b != 0);
        if (r.status != basalt::model::Status::Refused) break;
    }
    return r;
}

// A preempted slot resumes only after its whole next window is backed.
// A text replay consumes the committed prefix, never the pending token,
// sampling stream, grammar or output budget.
basalt::model::Result SessionRuntime::swap_in(int b) {
    BSlot& sl = bs[(size_t) b];
    auto& s = *sessions_[(size_t) b];
    const int64_t want = std::min<int64_t>(sl.p + s.max_window(), o.max_context);
    auto r = pool_back(b, want, true);
    if (!r.ok()) return r;
    if (sl.has_snapshot()) {
        s.restoring_live_slot(true);
        ConvCheckpoint loaded;
        const auto& state = sl.disk_hold ? loaded.state_a : sl.swap_state;
        if (sl.disk_hold) {
            std::vector<ConvCheckpoint> unused;
            bool cvec = false;
            r = s.restore_direct_arena(disk, sl.disk_swap, loaded, unused, cvec);
            if (r.ok() && (loaded.ids != sl.ids || loaded.imgs != sl.imgs || cvec != sl.cvec))
                r = {basalt::model::Status::Error, "suspended conversation identity changed"};
        }
        if (r.ok()) prepare_resume(b, state.data(), state.size(), sl.max_new - sl.produced, true);
        if (r.ok() && !sl.disk_hold) r = s.restore_cells(sl.swap, sl.p);
        s.restoring_live_slot(false);
        basalt::core::RunningState rs;
        if (r.ok()) r = s.running_state(sl.p, false, rs);
        if (r.ok() && rs.bytes() != state.size()) r = {basalt::model::Status::Error, "the running state's size"};
        if (std::string e; r.ok() && rs.bytes() > rs.head.size() && !basalt::core::running_copy_in(rs, state.data(), e))
            r = {basalt::model::Status::Error, e};
        if (r.ok()) r = s.running_restored(sl.p, state.data());
    } else if (sl.p > 0) {
        basalt::model::PrefillRequest pr;
        pr.tokens = sl.ids.data();
        pr.n_tokens = pr.total_tokens = (int) sl.p;
        pr.text_remaining = sl.p;
        pr.rows_after = 0;
        pr.final_text = true;
        r = s.prefill_chunk(pr);
        s.end_prompt();
        sl.n_dr = 0;
    }
    if (r.ok()) r = s.set_history(sl.ids.data(), sl.p);
    sl.pen_ring_synced = false;
    if (!r.ok()) {
        s.kv_trim(0);
        return r;
    }
    sl.free_swap();
    sl.swapped = false;
    basalt::log::info("basalt serve", "KV pool: slot %d resumes at %lld positions (%s)", b, (long long) sl.p, s.kv_pool_line().c_str());
    return {};
}
void SessionRuntime::sched_note() {
    int running = 0, swapped = 0;
    std::string which;
    for (size_t b = 0; b < bs.size(); ++b) {
        const BSlot& sl = bs[b];
        running += sl.active && !sl.swapped;
        if (sl.active && sl.swapped) {
            ++swapped;
            which += (which.empty() ? "" : ",") + std::to_string(b);
        }
    }
    if (running == sched_running_ && swapped == sched_swapped_) return;
    sched_running_ = running;
    sched_swapped_ = swapped;
    std::printf("INFO running=%d preempted=%d preemptions=%lld preempted_slots=%s\n", running, swapped, (long long) preempted_total_,
                which.empty() ? "-" : which.c_str());
    std::fflush(stdout);
}

// Every active slot's next window backed from the KV pool, the longest running first. Preempted slots resume first, oldest
// first, as the pool has room. A slot the pool cannot back preempts the newest running slot (its cells to RAM) and asks
// again. Younger slots wait for the owner of the last available window.
bool SessionRuntime::next_batch_window() {
    std::vector<int> order;
    for (int b = 0; b < (int) bs.size(); ++b)
        if (bs[(size_t) b].active) order.push_back(b);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return bs[(size_t) a].t0 < bs[(size_t) b].t0; });
    for (const int b : order) {   // preempted slots resume oldest first; a younger one waits behind an older one
        BSlot& sl = bs[(size_t) b];
        if (!sl.swapped) continue;
        if (sl.stop) {   // a stopped request ends without coming back (end_slot drops its swapped state and cache)
            end_slot(b, "cancel");
            continue;
        }
        // A replay needs the shared prefill workspace. Do not nest it
        // inside a read or repeatedly replay beside a progressing owner.
        if (!sl.has_snapshot() && (admit_slot >= 0 || std::any_of(bs.begin(), bs.end(),
                [](const auto& other) { return other.active && !other.swapped; }))) break;
        const auto r = swap_in(b);
        if (r.status == basalt::model::Status::Refused) break;
        if (!r.ok()) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
    }
    std::vector<uint8_t> was = std::move(pool_ready_);
    pool_ready_.assign(bs.size(), 1);
    int ready = 0;
    for (const int b : order) {
        if (pipeline_slot_inflight(b)) {   // already backed before stage 0 and currently running on card 1
            ++ready;
            continue;
        }
        const BSlot& sl = bs[(size_t) b];
        if (!sl.active) continue;
        if (sl.swapped) {
            pool_ready_[(size_t) b] = 0;
            continue;
        }
        const int64_t want = std::min<int64_t>(sl.p + sessions_[(size_t) b]->max_window(), o.max_context);
        basalt::model::Result r = pool_back(b, want, true);
        // swap preemption: the newest running slot (younger than this one) gives its pages back, until this one fits
        for (auto it = order.rbegin(); r.status == basalt::model::Status::Refused && it != order.rend() && *it != b; ++it) {
            const BSlot& y = bs[(size_t) *it];
            if (!y.active || y.swapped || !swap_out(*it)) continue;
            r = pool_back(b, want, true);
        }
        const bool waited = (size_t) b < was.size() && !was[(size_t) b];
        if (r.ok()) {
            if (waited) basalt::log::info("basalt serve", "KV pool: slot %d goes on at %lld positions", b, (long long) sl.p);
            ++ready;
            continue;
        }
        if (r.status != basalt::model::Status::Refused) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        if (sl.stop) {   // a stopped request that cannot run its window ends here
            end_slot(b, "cancel");
            continue;
        }
        pool_ready_[(size_t) b] = 0;
        if (!waited) basalt::log::info("basalt serve", "KV pool: slot %d waits at %lld positions for room (%s)", b, (long long) sl.p,
                                       r.message.c_str());
    }
    if (ready == 0 && batch_running()) {
        // A prompt currently being read owns the remaining space. Its
        // admission will complete and release it or join the rotation.
        if (admit_slot >= 0) return true;
        // Never poll a pool whose only owners are waiting. Leave one
        // working set and relinquish all other active and cached pages.
        // An immovable media slot can progress once the surrounding text slots give way.
        const auto media = std::find_if(order.begin(), order.end(), [&](int b) {
            return bs[b].active && !bs[b].swapped && !bs[b].replayable();
        });
        const int owner = media != order.end() ? *media :
            *std::find_if(order.begin(), order.end(), [&](int b) { return bs[b].active; });
        for (int b : order)
            if (b != owner && bs[b].active && !bs[b].swapped) swap_out(b);
        const auto& sl = bs[owner];
        const auto want = std::min<int64_t>(sl.p + sessions_[owner]->max_window(), o.max_context);
        const auto r = sl.swapped ? swap_in(owner) : pool_back(owner, want, true);
        if (!r.ok()) {
            std::printf("ERR cannot back a single working set: %s\n", r.message.c_str());
            return false;
        }
        pool_ready_[owner] = 1;
    }
    const bool ok = batch_round();
    sched_note();
    return ok;
}

// A request's prompt and first window backed from the KV pool before anything moves for it. A batch admission the pool
// cannot back, or one while running slots wait for room, answers BWAIT: the server keeps the request queued until a slot
// ends.
Flow SessionRequest::admit_room() {
    const int b = runtime_.solo_slot >= 0 ? runtime_.solo_slot : runtime_.admit_slot >= 0 ? runtime_.admit_slot : 0;
    const int cap = ppl != nullptr ? max_verify_window() : max_window();
    const bool batch = runtime_.admit_slot >= 0;
    // A snapshot can preserve image embeddings just like text. Only a model without
    // checkpoint state needs to reserve its entire non-replayable reply up front.
    const auto& session = rt_.slot_session(b);
    const bool fixed = batch && geni && !session.running_bytes() && !session.direct_arena_kv_capable();
    const int64_t extra = fixed ? std::max<int64_t>(0, runtime_.admit_max_new - 1) : 0;
    const int64_t want = std::min<int64_t>(n + cap + extra, runtime_.o.max_context);
    basalt::model::Result r;
    if (batch && rt_.pool_waiting() > 0) r = {basalt::model::Status::Refused, "running slots wait for room"};
    else r = rt_.pool_back(b, want, b != 0);
    if (batch && r.status == basalt::model::Status::Refused && rt_.pool_waiting() == 0) r = rt_.preempt_for(b, want);
    if (r.ok()) return Flow::proceed;
    if (r.status != basalt::model::Status::Refused) {
        std::printf("ERR %s\n", r.message.c_str());
        return Flow::error;
    }
    // nothing runs that could give room back and the idle conversations are out: the pool can never hold this prompt
    if (batch && rt_.batch_running()) {
        basalt::log::info("basalt serve", "KV pool: a request of %lld tokens waits for slot %d (%s)", (long long) n, b, r.message.c_str());
        std::printf("BWAIT %d\n", b);
        runtime_.admit_slot = -1;
    } else {
        std::printf("ERR the KV pool has no room for this prompt (%s)\n", r.message.c_str());
    }
    return Flow::next;
}

// Each run of pad tokens takes the next picture's rows from the request's embeddings file.
Flow SessionRequest::prepare_image() {
    if (const Flow flow = begin_quality_gate(runtime_.o.ppl_base, runtime_.o.ppl_out, max_verify_window()); flow != Flow::proceed) return flow;
    if (!geni) return Flow::proceed;
    std::string bad;
    if (n <= 0) bad = "empty prompt";
    std::FILE* ef = bad.empty() ? basalt::platform::open_file_utf8(emb_path, "rb") : nullptr;
    if (bad.empty() && ef == nullptr) bad = "cannot open " + emb_path;
    const int64_t vpad = runtime_.o.video_pad_id;
    const int64_t expected_embd = rt_.desc().n_embd;
    const auto is_pad = [&](int64_t id) { return id == runtime_.o.image_pad_id || (vpad >= 0 && id == vpad); };
    for (int64_t i = 0; bad.empty() && i < n;) {
        if (!is_pad(ids[(size_t) i])) { ++i; continue; }
        int32_t hdr[5];
        if (std::fread(hdr, sizeof(int32_t), 5, ef) != 5 || hdr[0] != kEmbeddingsMagic || hdr[1] < 1 || hdr[4] < 1 ||
            (expected_embd > 0 && (int64_t) hdr[4] != expected_embd)) {
            bad = "bad embeddings file";
            break;
        }
        // a run is one record's rows: a picture, or one two-frame group of a video (groups sit between their times)
        int64_t run = 0;
        while (i + run < n && run < hdr[1] && ids[(size_t) (i + run)] == ids[(size_t) i]) ++run;
        if (hdr[1] != run || (i + run < n && ids[(size_t) (i + run)] == ids[(size_t) i])) { bad = "the prompt and its images do not match"; break; }
        if ((uint64_t) hdr[1] > (std::numeric_limits<size_t>::max)() / sizeof(float) / (uint64_t) hdr[4]) {
            bad = "bad embeddings file";
            break;
        }
        Block b;
        b.at = i;
        b.n_rows = hdr[1];
        if (hdr[2] > 0 && hdr[3] > 0 && (int64_t) hdr[2] * hdr[3] == hdr[1]) b.grid = {hdr[2], hdr[3]};
        b.rows.resize((size_t) hdr[1] * (size_t) hdr[4]);
        if (std::fread(b.rows.data(), sizeof(float), b.rows.size(), ef) != b.rows.size()) { bad = "short embeddings file"; break; }
        const int64_t grid[3] = {hdr[1], hdr[2], hdr[3]};
        uint64_t h = fnv1a(grid, sizeof grid);
        h = fnv1a(b.rows.data(), b.rows.size() * sizeof(float), h);
        runtime_.req_imgs.push_back({i, h});
        blocks_.push_back(std::move(b));
        i += run;
    }
    if (ef != nullptr) std::fclose(ef);
    if (bad.empty() && is_pad(ids[(size_t) (n - 1)])) bad = "the prompt must end with text";
    if (!bad.empty()) {
        std::printf("ERR %s\n", bad.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    return Flow::proceed;
}

// Positions at..to: text through the model's prompt path, or a short part before the last token as decode windows,
// pictures as rows (inside the text's parts where the model reads both together, else each as a part of its own),
// then the checkpoint of a turn or root part.
Flow SessionRequest::read_to(int64_t to) {
    // A shorter admitted request can still owe its first windows. Give it a bounded turn before the parked read.
    if (at == read_from && resumed_partial && rt_.session().prefill_yieldable()) {
        if (!prompt_first_windows(rt_.bs, [&] { return runtime_.halted(); },
                                  [&] { return rt_.prompt_window_ready(); },
                                  [&] { return rt_.next_batch_window(); })) return Flow::error;
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
    }
    if (at == read_from)
        for (next_block_ = 0; next_block_ < blocks_.size() && blocks_[next_block_].at < at;) ++next_block_;
    const int fw = rt_.session().prompt_fold_window();
    if (fw > 1 && to == n - 1 && to > at && to - at <= kWindowReadMax && next_block_ >= blocks_.size() && ppl == nullptr) {
        // the slot reads it in the batch windows, its turn checkpoint after them; slot 0 too, being the solo session
        if (batch_first || (runtime_.slot0_solo() && runtime_.admit_slot == 0)) {
            batch_first = true;
            defer_read = at;
            fold_p0 = at;
            at = to;
            return Flow::proceed;
        }
        if (const Flow flow = read_windows(to, fw); flow != Flow::proceed) return flow;
    }
    // A fresh picture may have used the first turn to encode. Its short prompt can ask again after that.
    int yield_slot = runtime_.solo_slot;
    if (yield_slot < 0 && geni && resumed_partial) yield_slot = runtime_.admit_slot;
    const bool can_yield = yield_slot >= 0 && runtime_.o.prompt_cache > 0 && ppl == nullptr &&
                           !rt_.bs[(size_t) yield_slot].active && rt_.session().prefill_yieldable();
    const auto yield_requested = [&] {
        std::lock_guard<std::mutex> lock(runtime_.in_mu);
        return prompt_yield_queue(runtime_.in_lines, yield_slot);
    };
    const auto park_prompt = [&](int64_t chunk_rows) {
        BSlot& sl = rt_.bs[(size_t) yield_slot];
        sl.ids.assign(ids32.begin(), ids32.begin() + at);
        sl.cached = true;
        sl.partial = true;
        sl.partial_from0 = read_from == 0 || resumed_from0;
        sl.partial_chunk = chunk_rows;
        sl.partial_prompt = ids32;
        sl.partial_imgs = runtime_.req_imgs;
        sl.cvec = runtime_.cvec_cached;
        sl.imgs = runtime_.imgs_below(runtime_.req_imgs, at);
        sl.checks = runtime_.checks;
        runtime_.live = sl.ids;
        runtime_.live_imgs = sl.imgs;
        runtime_.live_ok = true;
        runtime_.pp_reached = at;
        yielded_at = at;
        yielded_slot = yield_slot;
        cancelled = true;
        basalt::log::info("basalt batch", "the prompt read gives way at %lld of %lld tokens; slot %d holds it",
                          (long long) at, (long long) n, yielded_slot);
        return Flow::quit;
    };
    // the read's buffers in memory of its own: idle conversations leave VRAM for them first
    const bool has_images = next_block_ < blocks_.size() && blocks_[next_block_].at < to;
    if (at < to) rt_.pool_yield_read(rt_.active_slot(), to - at, !has_images);
    // A synchronized read may still own scratch during a decode turn.
    // In particular a failed window can bypass the normal prompt_end().
    struct PendingRead {
        basalt::model::ModelSession* owner = nullptr;
        ~PendingRead() { if (owner) owner->end_prompt(); }
    } pending;
    auto peer_boundary = [&] {
        if (pending.owner) {
            if (!runtime_.peer_pending) return true;
            pending.owner->end_prompt();
            pending.owner = nullptr;
        }
        return runtime_.peer_boundary();
    };
    bool after_image = false;
    const bool mixed = rt_.session().prefill_mixed_embeddings();
    std::vector<basalt::model::EmbeddingSpan> spans;
    while (at < to) {
        if (!peer_boundary()) return Flow::error;
        const bool image = !mixed && next_block_ < blocks_.size() && blocks_[next_block_].at == at;
        after_image = image;
        basalt::model::Result r;
        if (image) {
            const Block& b = blocks_[next_block_++];
            r = rt_.session().prefill_embeddings(b.rows.data(), b.n_rows, at, b.grid);
            at += b.n_rows;
        } else {
            const int64_t text_end = !mixed && next_block_ < blocks_.size() ? std::min(to, blocks_[next_block_].at) : to;
            // a batch admission of a model that reads beside the windows reads one chunk of the canonical grid at a time (it
            // ends at the next multiple of the chunk), also with no slot decoding: a shorter request that arrives meanwhile
            // may still have it give way (BYIELD)
            const auto idle = [&] { return !rt_.bs[(size_t) rt_.active_slot()].active; };
            const bool gridded = (rt_.batch_on() || runtime_.admit_slot > 0) && idle();
            std::vector<int64_t> remaining;
            if (gridded) {
                for (int b = 0; b < (int) rt_.bs.size(); ++b) {
                    const auto& sl = rt_.bs[b];
                    if (sl.active && !sl.stop && !sl.swapped && rt_.slot_ready(b) && sl.max_new > sl.produced)
                        remaining.push_back(sl.max_new - sl.produced);
                }
            }
            const bool running = !remaining.empty();
            const bool delta = at == read_from && read_from > 0 && !resumed_partial;
            const auto plan = running ? rt_.session().prefill_schedule(at, text_end - at, delta, remaining)
                                      : basalt::model::PrefillSchedule{};
            const PromptGridSlice gs = plan_prompt_grid(
                at, text_end, gridded, running, plan.rows, rt_.session().prefill_alone_rows(),
                rt_.session().prefill_beside_rows(), rt_.session().prefill_window_absolute());
            const int grid = gs.grid;
            // a part with pictures holds each of them whole: a slice that would end inside one ends after it
            const int64_t end = mixed ? whole_blocks_end(gs.end, blocks_, next_block_) : gs.end;
            basalt::model::PrefillRequest pr;
            spans.clear();
            for (size_t i = next_block_; mixed && i < blocks_.size() && blocks_[i].at < end; ++i)
                spans.push_back({blocks_[i].at, blocks_[i].n_rows, blocks_[i].rows.data(), blocks_[i].grid});
            pr.embeddings = spans.empty() ? nullptr : spans.data();
            pr.n_embeddings = (int) spans.size();
            pr.tokens = ids32.data() + at;
            pr.n_tokens = (int) (end - at);
            pr.pos = at;
            pr.total_tokens = (int) (n - 1 - at);
            pr.rows_after = to - end;
            pr.text_remaining = text_end - at;
            pr.final_text = text_end == n - 1 || text_end == turn_at;
            pr.cached_prefix = delta && end == text_end;
            if (gs.between && end < text_end) pr.decode_rounds = plan.rounds;
            pr.more = end < n - 1;
            if (gs.next_n > 0 && end < text_end) {
                pr.next_tokens = ids32.data() + end;
                pr.next_n = (int) (std::min<int64_t>(text_end, end + grid) - end);
            }
            const int64_t base = at;
            pr.progress = [this, base](int k) {
                runtime_.pp_reached = std::max(runtime_.pp_reached, base + k);
                progress_line("PP", base + k);
                basalt::core::progress_beat();
            };
            pr.live = [this, base](int k) {
                basalt::core::progress_beat();
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
                if (ms - live_ms_ < 500.0 && ms >= live_ms_) return;
                live_ms_ = ms;
                progress_line("PL", base + k);
            };
            pr.stop = [this] { return runtime_.halted(); };
            basalt::model::PrefillYield control;
            if (!gs.beside && spans.empty()) {
                control.requested = [&](int, int) { return runtime_.peer_pending.load(); };
                pr.interrupt = &control;
            }
            basalt::model::PrefillYield give_way;
            pr.chunk_rows = (int) resumed_chunk;
            if (can_yield) {
                give_way.requested = [&](int read, int chunk_rows) {
                    // (a part gives way between its pictures, never inside one)
                    return end - base - read > std::max<int64_t>(chunk_rows, kWindowReadMax) &&
                           whole_blocks_end(base + read, blocks_, next_block_) == base + read && yield_requested();
                };
                pr.yield = &give_way;
            }
            // beside running slots the chunk reads while their windows go on (read_beside); alone, or a chunk shorter than
            // the model reads beside, it reads at once and the windows run after it
            const bool beside = gs.beside;
            pr.between = gs.between;
            pr.others = rt_.batch_running();
            if (pr.decode_rounds > 0) pending.owner = &rt_.session();
            bool failed = false;
            {
                const basalt::core::trace::Scope cs(basalt::core::trace::Site::prefill_chunk);
                r = beside ? read_beside(pr, failed) : rt_.session().prefill_chunk(pr);
            }
            if (failed) return Flow::error;
            if (r.ok() && control.tokens && !runtime_.halted()) {
                // A model may run several physical chunks in one request. It has
                // committed exactly this prefix and closed the memory loan.
                at = base + control.tokens;
                pending.owner = &rt_.session();
                if (!peer_boundary()) return Flow::error;
                continue;
            }
            if (r.ok() && !pr.decode_rounds) pending.owner = nullptr;
            if (r.ok() && give_way.tokens > 0 && !runtime_.halted()) {
                at = base + give_way.tokens;
                return park_prompt(give_way.chunk_rows);
            }
            if (beside && r.ok()) progress_line("PP", end);
            if (!runtime_.halted()) {
                at = end;
                while (next_block_ < blocks_.size() && blocks_[next_block_].at < at) ++next_block_;   // the part's pictures are read
                resumed_chunk = 0;
                // a shorter request waits (BYIELD): the read gives way at this chunk's end, its part kept in its slot
                if (r.ok() && grid > 0 && at < text_end && yield_admission()) {
                    pending.owner = nullptr;  // already ended by park_prompt
                    return Flow::quit;
                }
                if (r.ok() && at < text_end && !beside) {
                    if (!prompt_decode_windows(pr.decode_rounds, [&] { return rt_.prompt_window_ready(); },
                                               [&] { return peer_boundary() && rt_.next_batch_window(); })) return Flow::error;
                    if (!rt_.drain_split_pipeline()) return Flow::error;
                    if (runtime_.halted()) { cancelled = true; return Flow::quit; }
                    continue;   // the synchronized chunk already reported its progress
                }
            }
        }
        if (r.status == basalt::model::Status::Refused) {   // no room for this prompt: the engine serves on
            pending.owner = nullptr;
            rt_.session().end_prompt();
            // beside running slots the room comes back when one ends: the admission waits for it (BWAIT, as admit_room's)
            if (runtime_.admit_slot >= 0 && rt_.batch_running()) {
                basalt::log::info("basalt serve", "a request of %lld tokens waits for room at %lld (%s)", (long long) n,
                                  (long long) at, r.message.c_str());
                std::printf("BWAIT %d\n", runtime_.admit_slot);
                runtime_.admit_slot = -1;
                return Flow::next;
            }
            basalt::log::warn("basalt serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::next;
        }
        if (!r.ok()) {
            basalt::log::error("basalt serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::error;
        }
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
        // The full projected block has landed. Keep the image and its state together.
        if (image && at < to && can_yield && n - 1 - at > kWindowReadMax && yield_requested()) return park_prompt(0);
    }
    if (part_checkpoint(to) &&
        !rt_.checkpoint_at(to, to == root_at ? ConvCheckpoint::kRoot : ConvCheckpoint::kTurnEnd, ids)) {
        std::printf("ERR saving a conversation checkpoint failed: %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    if (after_image && can_yield && n - 1 - at > kWindowReadMax && !runtime_.halted() && yield_requested()) return park_prompt(0);
    return Flow::proceed;
}

// One chunk of a batch admission's prompt read beside the running slots: the chunk runs on a worker thread (its kernels on
// the model's prompt stream, at the lowest priority) while this thread runs the slots' windows (at the greatest), so the
// slots go on decoding and the chunk takes what the card has left. The chunk and the windows share no scratch and no
// session, so every row's bits are those of the same work run alone. `failed`: a window failed (its ERR is out).
basalt::model::Result SessionRequest::read_beside(basalt::model::PrefillRequest& pr, bool& failed) {
    basalt::model::ModelSession& ses = rt_.session();
    basalt::model::PrefillRequest req = pr;
    std::atomic<int64_t> reached{-1};
    const int64_t base = pr.pos;
    req.progress = [&reached, base](int k) { reached.store(base + k); };
    req.live = nullptr;
    req.stop = nullptr;
    req.beside = true;
    std::atomic<bool> done{false};
    basalt::model::Result res;
    std::thread worker([&] {   // (a session makes its own card current for a prompt read, on any thread)
        res = ses.prefill_chunk(req);
        done.store(true, std::memory_order_release);
    });
    basalt::model::batch_capture_held().store(true);
    struct Release {
        ~Release() { basalt::model::batch_capture_held().store(false); }
    } release;
    // each step: the running slots' round first, then the chunk takes the step's budget (model::step_tokens)
    auto& credit = basalt::model::beside_credit();
    credit.store(basalt::model::step_tokens(rt_.last_round_rows));
    basalt::model::beside_waiting().store(false);
    while (!done.load(std::memory_order_acquire)) {
        if (!failed && rt_.batch_running() && rt_.beside_window_ready()) {
            // the next round once the chunk has spent most of this step's share (or waits for credit): its last slices
            // overlap the round
            if (!basalt::model::beside_waiting().load(std::memory_order_acquire) &&
                credit.load(std::memory_order_acquire) > basalt::model::step_tokens(rt_.last_round_rows) / 4) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                continue;
            }
            if (!rt_.next_batch_window()) failed = true;
            credit.fetch_add(basalt::model::step_tokens(rt_.last_round_rows));
            basalt::core::progress_beat();
        } else {
            credit.store(INT64_MAX / 2);   // nothing decodes: the chunk runs on unpaced
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    worker.join();
    credit.store(0);
    if (const int64_t k = reached.load(); k >= 0) runtime_.pp_reached = std::max(runtime_.pp_reached, k);
    return res;
}

// A batch admission's read gives way to a shorter waiting request when the server asks (BYIELD <slot>): the slot keeps the
// prompt read so far (cells and running state at `at`, a chunk boundary of the canonical grid), marked partial, and the
// same request goes on from there when it is admitted again (request_restore.cpp), reading the same chunks it would have.
bool SessionRequest::yield_admission() {
    const int b = runtime_.admit_slot;
    if (b <= 0 || ppl != nullptr) return false;   // slot 0 is the solo session's
    {
        std::lock_guard<std::mutex> lk(runtime_.in_mu);
        const std::string want = "BYIELD " + std::to_string(b);
        auto it = std::find(runtime_.in_lines.begin(), runtime_.in_lines.end(), want);
        if (it == runtime_.in_lines.end()) return false;
        runtime_.in_lines.erase(it);
    }
    BSlot& sb = runtime_.bs[(size_t) b];
    auto sfx = std::move(sb.sfx);
    sb = BSlot{};
    sb.sfx = std::move(sfx);
    sb.ids.assign(ids32.begin(), ids32.begin() + at);
    sb.imgs = runtime_.imgs_below(runtime_.req_imgs, at);
    sb.cvec = runtime_.cvec_cached;
    sb.cached = true;
    sb.partial = true;
    sb.partial_from0 = read_from == 0 || resumed_from0;
    sb.checks = runtime_.checks;
    sb.idle_busy = runtime_.busy_now();
    sb.idle_at = Clock::now();
    yielded_at = at;
    yielded_slot = b;
    cancelled = true;
    rt_.session().end_prompt();
    basalt::log::info("basalt serve", "slot %d's read gives way at %lld of %lld tokens", b, (long long) at, (long long) n);
    return true;
}

// Positions at..to as decode windows of up to `fw` rows, every row a prompt token: the rows a batch slot reads for the
// same prompt (BSlot::pend), so the cells are the same either way.
Flow SessionRequest::read_windows(int64_t to, int fw) {
    int32_t pick = 0;
    basalt::model::ModelSession* s = &rt_.session();
    while (at < to) {
        int keep = (int) std::min<int64_t>(fw, to - at);
        basalt::model::DecodeRequest d;
        d.tokens = ids32.data() + at;
        d.n_tokens = keep;
        d.pos = at;
        d.next_token = &pick;
        basalt::model::Result r = s->decode_window(d);
        if (r.ok()) r = s->decode_kept(&s, &keep, 1);
        if (!r.ok()) {
            basalt::log::error("basalt serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::error;
        }
        at += keep;
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
    }
    return Flow::proceed;
}

// ENC <image> <out> [<image> <out> ...]: one `ENC OK <n> <nx> <ny> <ms>` per image, or one `ENC ERR <message>`.
// ENCV <video> <out> [k=v ...] (a model that reads the shared preprocessor's patches): one `ENC OK <groups> <nx> <ny>
// <ms> <time,time,...>`, the file holding one record per two-frame group.
void SessionRuntime::enc_command(const std::string& cmd) {
    const bool video = cmd.rfind("ENCV ", 0) == 0;
    std::vector<std::string> replies;
    std::string fail;
    const auto ms_since = [](Clock::time_point t) { return (int) std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    const auto write_record = [&](std::FILE* fo, const std::vector<float>& rows, int n, basalt::model::ImageGrid grid) {
        const int32_t width = n > 0 ? (int32_t) (rows.size() / (size_t) n) : 0;
        const int32_t hdr[5] = {kEmbeddingsMagic, n, grid.nx, grid.ny, width};
        return std::fwrite(hdr, sizeof hdr, 1, fo) == 1 && std::fwrite(rows.data(), sizeof(float), rows.size(), fo) == rows.size();
    };
    if (video) {
        std::string vpath, opath;
        basalt::vision::VideoOptions vo;
        const basalt::vision::Geometry geo;
        vo.group_tokens = geo.max_tokens;
        basalt::vision::Video v;
        const auto te = Clock::now();
        if (!session().reads_patches()) fail = "this model reads no video";
        else if (!basalt::vision::parse_encv(cmd, vpath, opath, vo, fail)) {
        } else if (!basalt::vision::read_video(vpath, vo, v, fail)) {
        } else {
            std::vector<float> patches, rows;
            basalt::vision::patchify_video(v.frames, (int) v.indices.size(), v.canvas, geo, patches);
            const int groups = v.groups(), nx = v.canvas.w / 32, ny = v.canvas.h / 32;
            if (groups <= 0) {
                fail = "video has no frames";
            } else {
                const size_t per = patches.size() / (size_t) groups;
                std::FILE* fo = basalt::platform::open_file_utf8(opath, "wb");
                const int we = errno;                       // the code from the failed open, taken at the failing call
                if (!fo) fail = "cannot write " + opath + " (errno " + std::to_string(we) + ")";
                for (int gi = 0; fail.empty() && gi < groups; ++gi) {
                    const std::vector<float> part(patches.begin() + (ptrdiff_t) (gi * per), patches.begin() + (ptrdiff_t) ((gi + 1) * per));
                    const basalt::model::Result er = session().encode_patches(part, v.canvas.w, v.canvas.h, rows);
                    if (!er.ok()) fail = er.message;
                    else if (!write_record(fo, rows, nx * ny, {nx, ny})) fail = "short write to " + opath;
                }
                if (fo) std::fclose(fo);
                if (fail.empty())
                    replies.push_back("ENC OK " + std::to_string(groups) + " " + std::to_string(nx) + " " + std::to_string(ny) + " " +
                                      std::to_string(ms_since(te)) + " " +
                                      basalt::vision::times_text(basalt::vision::group_times(v.indices, v.fps)));
            }
        }
    } else {
        std::istringstream in(cmd);
        std::string word;
        in >> word;
        std::vector<std::string> words;
        while (in >> word) words.push_back(word);
        if (words.empty() || words.size() % 2 != 0) fail = "expected: ENC <image> <out> ...";
        for (size_t i = 0; i + 1 < words.size() && fail.empty(); i += 2) {
            std::vector<uint8_t> bytes;
            if (std::FILE* fi = basalt::platform::open_file_utf8(words[i], "rb")) {
                uint8_t buf[16384];
                for (size_t got = 0; (got = std::fread(buf, 1, sizeof buf, fi)) > 0;)
                    bytes.insert(bytes.end(), buf, buf + got);
                std::fclose(fi);
            }
            std::vector<float> rows;
            int rows_n = 0;
            basalt::model::ImageGrid grid;
            const auto te = Clock::now();
            const basalt::model::Result er = bytes.empty() ? basalt::model::Result{basalt::model::Status::Error, "cannot read the image " + words[i]}
                                                           : session().encode_image(bytes.data(), bytes.size(), rows, rows_n, grid);
            if (!er.ok()) { fail = er.message; break; }
            std::FILE* fo = basalt::platform::open_file_utf8(words[i + 1], "wb");
            const int we = errno;                           // the code from the failed open, before write_record/fclose touch it
            const bool ok = fo && write_record(fo, rows, rows_n, grid);
            if (fo) std::fclose(fo);
            if (!ok) { fail = "cannot write " + words[i + 1] + (fo ? "" : " (errno " + std::to_string(we) + ")"); break; }
            replies.push_back("ENC OK " + std::to_string(rows_n) + " " + std::to_string(grid.nx) + " " + std::to_string(grid.ny) + " " +
                              std::to_string(ms_since(te)));
        }
    }
    session().images_done();
    if (!fail.empty()) std::printf("ENC ERR %s\n", fail.c_str());
    else for (const std::string& r : replies) std::printf("%s\n", r.c_str());
    std::fflush(stdout);
}

}  // namespace

int run_session(CommonOptions& o, basalt::core::ModelFile& file, const basalt::model::ModelAdapter& adapter,
                basalt::model::Started& started) {
    std::string err;
    SessionRuntime runtime(o, file, err, started);
    const basalt::core::GpuLeftRunningExit left_running;
    runtime.pre_ = adapter.pretokenizer();
    runtime.pres_ = adapter.pretokenizers();
    return runtime.execute();
}

}  // namespace basalt::program::serve
