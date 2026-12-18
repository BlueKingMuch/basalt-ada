// src/core/expert_tier.cpp - the routed-expert tiers.
#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "basalt/protocol.hpp"
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/exact_slots.hpp"

#include "basalt/core/load_progress.hpp"
#include "basalt/core/route_report.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include <cstdio>
#include <optional>

#include "basalt/core/expert_source.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

constexpr uint64_t kPage = platform::DirectFile::alignment();
}  // namespace

ExpertTier::ExpertTier(ExpertTierSpec spec) : s_(std::move(spec)) {
    home_guard_ = std::max(0, s_.home_guard);
    if (const char* v = std::getenv("BASALT_TIER_HOME_GUARD"); v && *v)
        home_guard_ = std::max(0, std::atoi(v));
    if (const char* v = std::getenv("BASALT_TIER_EQUALIZER"); v && std::strcmp(v, "0") == 0) equalize_ = false;
}

ExpertTier::~ExpertTier() {
    warm_stop();
    std::string read_err;
    await_reads(read_err);   // the reads write into the RAM tier freed below
    if (file_.data() != nullptr) platform::ram_guard_reclaim_view(nullptr, 0);   // before the view is unmapped
    report("final");
    if (copy_stream_) issue(-1, kAllPieces);
    if (!peers_.empty()) {
        std::string e;
        for (size_t c = 0; c < peers_.size(); ++c) {
            if (peers_[c]) peers_[c]->read_wait(e);
            close_seed(c);
        }
    }
    if (copy_stream_) cudaStreamSynchronize(copy_stream_);
    if (out_stream_) cudaStreamSynchronize(out_stream_);
    if (fetch_stream_) cudaStreamSynchronize(fetch_stream_);
    for (cudaEvent_t e : events_) cudaEventDestroy(e);
    for (cudaEvent_t e : out_events_) cudaEventDestroy(e);
    if (fetch_ev_) cudaEventDestroy(fetch_ev_);
    if (fetch_done_ev_) cudaEventDestroy(fetch_done_ev_);
    if (gap_ev_) cudaEventDestroy(gap_ev_);
    if (head_ev_) cudaEventDestroy(head_ev_);
    if (copy_stream_) cudaStreamDestroy(copy_stream_);
    if (out_stream_) cudaStreamDestroy(out_stream_);
    if (fetch_stream_) cudaStreamDestroy(fetch_stream_);
    if (fetch_scratch_) cudaFree(fetch_scratch_);
    for (size_t l = 0; l < ram_.size(); ++l) {
        if (ram_[l] == nullptr) continue;
        if (l < ram_pins_.size()) core::unpin_ram(ram_[l], ram_pins_[l]);
    }
    ram_allocations_.clear();
    platform::free_aligned(act_);
    if (held_ev_) {
        cudaEventSynchronize(held_ev_);
        cudaEventDestroy(held_ev_);
    }
    cudaFree(held_dev_);
    cudaFreeHost(held_pin_);
    cudaFree(route_counts_);
    cudaFree(zero_row_);
    if (h_res_ptr_) cudaFreeHost(h_res_ptr_);
}

void ExpertTier::set_res(size_t idx, int32_t slot) {
    res_[idx] = slot;
    if (h_res_ptr_) h_res_ptr_[idx] = slot >= 0 ? (uint64_t) slot_ptr(slot) : 0ull;
}

void ExpertTier::sync_res_ptrs() {
    if (!h_res_ptr_) return;
    for (size_t i = 0; i < res_.size(); ++i) {
        const int32_t s = res_[i];
        h_res_ptr_[i] = s >= 0 ? (uint64_t) slot_ptr(s) : 0ull;
    }
}

bool ExpertTier::open(const Reserve& reserve, float* h_rows, core::LoadPlan& reads, std::string& err) {
    n_layers_ = s_.n_layers;
    n_expert_ = s_.n_expert;
    uint64_t one_each = 0, one_each_ram = 0, max_blob = 0;   // bytes of one slot in every layer, of one RAM place in every layer
    for (const ExpertTierSpec::Layer& e : s_.layers) {
        const uint64_t aligned = (e.blob_bytes + 255) / 256 * 256;
        one_each += aligned;
        ram_stride_.push_back(e.blob_bytes);
        one_each_ram += e.blob_bytes;
        max_blob = std::max(max_blob, aligned);
    }
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    one_each_ = one_each;
    auto slots_in = [&](uint64_t room, uint64_t left_free) {
        return (int) std::min<uint64_t>(room > left_free ? (room - left_free) / one_each : 0, (uint64_t) n_expert_);
    };
    if (!load_rank(err)) return false;
    const uint64_t asked_free = (uint64_t) s_.vram_reserve_mib << 20;
    int copies = slots_in(free_b, reserve.copies + asked_free);
    int main_homes = slots_in(free_b, reserve.homes + asked_free);
    start_floor_ = free_floor_ = asked_free;
    if (s_.expert_cache > 0) {
        cap_per_layer_ = s_.expert_cache / n_layers_;
        exact_per_layer_ = std::min<int64_t>(cap_per_layer_, n_expert_);   // honoured or refused (plan_ext), never trimmed
    }
    if (s_.diag_tier_vram >= 0) cap_per_layer_ = cap_per_layer_ >= 0 ? std::min<int64_t>(cap_per_layer_, s_.diag_tier_vram) : s_.diag_tier_vram;
    if (cap_per_layer_ >= 0) {
        copies = (int) std::min<int64_t>(copies, cap_per_layer_);
        main_homes = (int) std::min<int64_t>(main_homes, cap_per_layer_);
    }

    // The second cards (model::PeerHooks): each owns a block of layers and holds that block's second-card homes, so every
    // layer has one. They open here, before the prompt buffers and the RAM reading below, so the RAM tier sees their host
    // buffers; a card that would hold nothing is refused there, not left idle.
    layer_card_.assign((size_t) n_layers_, 0);
    peer_rows_ = h_rows;
    main_homes_ = main_homes;
    const size_t npeer = s_.gpus.mode == program::GpuMode::Peer && !s_.gpus.cards.empty() ? s_.gpus.cards.size() - 1 : 0;
    peers_.resize(npeer);
    shares_.resize(npeer);
    live_peers_.resize(npeer);
    for (auto& p : live_peers_) p.reserve_mib = s_.peer_reserve_mib;
    peer_owner_.resize(n_layers_);
    seeding_.resize((size_t) n_layers_ * n_expert_);
    if (npeer && s_.peer_drained) {
        blocks_ = policy::split_layers(n_layers_, (int) npeer);
        for (int l = 0; l < n_layers_; ++l) layer_card_[l] = policy::owner_of(blocks_, l);
        // Keep the CPU side ready. A drained peer must not own a device allocation.
        for (size_t c = 0; c < npeer; ++c) {
            std::string why;
            if (!open_share(c, why)) {
                shares_[c].reset();
                basalt::log::warn(s_.area.c_str(), "%s; retrying on attach", why.c_str());
            }
        }
    } else if (!peer_open(s_.gpus, err)) return false;
    if (rates_.empty()) fill_share_rates();
    const int peer_slots = peer_placement().homes;

    // The prompt and image buffers first, so the free memory the tier reads already lacks them. The ring of file reads
    // comes only when experts may stay in the file.
    platform::HostMemory hm;
    auto available = [&] {
        const uint64_t a = platform::host_available_memory(hm) ? hm.pinnable : 0;
        return a > s_.host_cache_keep ? a - s_.host_cache_keep : 0;
    };
    const uint64_t ram_reserve = platform::ram_reserve();
    uint64_t tier_reserve = ram_reserve;   // and the file cache's floor once experts stay in the file
    // the image encoder's cuBLAS handle takes host memory when created, so it is taken before the reading
    if (s_.host.open && !s_.host.open(err)) return false;
    host_bytes_ = s_.host.bytes ? s_.host.bytes() : 0;
    uint64_t avail = available();
    // places per layer above the reserve, less the spare each layer keeps, in `bytes` of RAM
    auto places_in = [&](uint64_t bytes) {
        const uint64_t places = core::ram_tier_room(bytes, tier_reserve, true) / one_each_ram;
        return places > 0 ? places - 1 : 0;
    };
    const bool ram_given = s_.resident_budget > 0 || s_.diag_tier_ram >= 0;
    auto ram_in = [&] {
        int slots = (int) std::min<uint64_t>(places_in(avail), (uint64_t) n_expert_);
        if (s_.resident_budget > 0)
            slots = std::min(slots, (int) std::min<uint64_t>(s_.resident_budget / one_each_ram, (uint64_t) n_expert_));
        if (s_.diag_tier_ram >= 0) slots = std::min(s_.diag_tier_ram, n_expert_);
        return slots;
    };
    int ram_slots = ram_in();
    // what the machine can give the tier whatever else runs: its RAM (or the container's) less the engine's own buffers.
    // The home-versus-copies choice reads this alone, so the cache state at start never moves it.
    const uint64_t machine = std::min(platform::total_physical_memory(), hm.cgroup_limit);
    const uint64_t total = machine - std::min(machine, hm.available - hm.pinnable);   // less what a pin cannot take
    // In --gpu-mode split each card's tier holds only n_layers_ of s_.profile_layers MoE layers, so one_each_ram is
    // that slice's size; share the machine's whole expert RAM room proportionally across the slices so split tiers do
    // not each claim the whole host RAM and falsely switch from VRAM homes to copies-only.
    const uint64_t model_host = std::max(host_bytes_, s_.host_cache_keep);
    const uint64_t whole_room = core::ram_tier_room(total > model_host ? total - model_host : 0, tier_reserve, true);
    const uint64_t cap_places = core::policy::split_ram_share(whole_room, n_layers_, s_.profile_layers) / one_each_ram;
    // (a model that keeps its homes reads it as no room: plan_homes then homes all the card holds)
    const int ram_cap = ram_given ? -1 : s_.keep_homes ? 0 : (int) std::min<uint64_t>(cap_places > 0 ? cap_places - 1 : 0, 1u << 20);
    homes_ = core::policy::plan_homes(n_expert_, main_homes, peer_slots, ram_slots, ram_cap);
    // A peer home can become file-only at any window boundary. Prepare its
    // file layout now so drain never needs to move or repin the host pool.
    if (homes_.file > 0 || homes_.peer > 0) {
        if (s_.host.set_ring && !s_.host.set_ring(homes_.file + homes_.peer, err)) return false;
        avail = available();
        // A victim slot must fit every expert of its layer, including the two partial file pages.
        one_each_ram = 0;
        for (int l = 0; l < n_layers_; ++l) {
            const uint64_t bytes = s_.layers[(size_t) l].blob_bytes;
            if (!bytes) continue;
            uint64_t head = 0;
            for (int e = 0; e < n_expert_; ++e) head = std::max(head, file_offset(l, e) % kPage);
            ram_stride_[(size_t) l] = (head + bytes + kPage - 1) / kPage * kPage;
            one_each_ram += ram_stride_[(size_t) l];
        }
        if (ram_in() > 0 && !reads_.open(s_.path, s_.fd, err)) return false;
        if (homes_.file > 0 && !ram_given && !reads_.unbuffered()) {
            core::FileCache cache;
            for (const auto& e : s_.layers) cache.layer_bytes = std::max<uint64_t>(cache.layer_bytes, (uint64_t) n_expert_ * e.blob_bytes);
            tier_reserve += core::pinned_cache_keep(
                core::file_cache_keep(avail, ram_reserve, true,
                                      (uint64_t) (homes_.ram + homes_.file + 1) * one_each_ram, cache),
                hm.available - hm.pinnable);
        }
        ram_slots = ram_in();
        homes_ = core::policy::plan_homes(n_expert_, main_homes, peer_slots, ram_slots, ram_cap);
    }
    const uint64_t ram_floor =
        tier_reserve + (homes_.ram > 0 ? core::pin_tracking_bytes((uint64_t) (homes_.ram + 1) * one_each_ram) : 0);
    // the base arena (homes, or copies a long prompt borrows) leaves its reserve free; plan_ext() sizes what fills it
    // beside a short prompt
    reserve_ = reserve.beside_homes;
    modules_ = reserve.modules;
    per_layer_ = homes_.main > 0 ? homes_.main : copies;
    if (homes_.main == 0 && per_layer_ < s_.top_k) {
        // A card cap below one token's pick count is not tight memory, it is a configuration that cannot run: with
        // nothing resident on the card, every picked expert lands in a card copy, so `top_k` copies per layer are the
        // floor whatever the machine has.
        if (cap_per_layer_ >= 0 && cap_per_layer_ < s_.top_k)
            err = s_.name + ": asks for " + std::to_string(cap_per_layer_) + " expert(s) per layer on the card, but a"
                  " token routes to " + std::to_string(s_.top_k) + " and each needs a card copy of its own, so the"
                  " floor is " + std::to_string(s_.top_k) + " (--expert-cache or --diag-tier-vram)";
        else
            err = s_.name + ": not enough device memory for the expert tier";
        return false;
    }
    // Spend only the remainder after complete rows of homes or copies and their workspace, on this device.
    const uint64_t keep = asked_free + (homes_.main > 0 ? reserve.homes : reserve.copies) + per_layer_ * one_each;
    const int scratch = s_.diag_tier_frozen ? 0 : (int) core::policy::slots_beside(
        free_b, keep, max_blob, std::min(s_.fetch_scratch, homes_.ram));
    if (scratch > 0) {
        if (cudaEventCreateWithFlags(&fetch_done_ev_, cudaEventDisableTiming) == cudaSuccess &&
            cudaMalloc(&fetch_scratch_, (size_t) scratch * (size_t) max_blob) == cudaSuccess) {
            fetch_scratch_stride_ = max_blob;
            fetch_scratch_cap_ = scratch;
            basalt::log::info(s_.area.c_str(), "bus fetch scratch: %d slots, %.1f MiB", scratch, scratch * max_blob / 1048576.0);
        } else {
            (void) cudaGetLastError();
            if (fetch_done_ev_) { cudaEventDestroy(fetch_done_ev_); fetch_done_ev_ = nullptr; }
            fetch_scratch_ = nullptr;
            fetch_scratch_cap_ = 0;
        }
    }
    if (!open_base(per_layer_, err)) return false;
    res_.assign((size_t) n_layers_ * n_expert_, -1);
    if (!res_.empty()) {
        if (cudaHostAlloc((void**) &h_res_ptr_, res_.size() * sizeof(uint64_t),
                          cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_res_ptr_, h_res_ptr_, 0) != cudaSuccess) {
            err = s_.name + ": cannot map the resident expert pointers";
            return false;
        }
        std::fill_n(h_res_ptr_, res_.size(), 0ull);
    }
    stamp_.assign((size_t) n_layers_ * n_expert_, 0);
    if (s_.victim_half_life > 0 || reads_.is_open() || !peers_.empty()) looks_.assign((size_t) n_layers_ * n_expert_, 0);
    observed_.assign((size_t) n_layers_ * n_expert_, 0);
    observed_total_.assign((size_t) n_layers_, 0);
    owner_.assign((size_t) base_slots(), -1);
    busy_.assign((size_t) base_slots(), 0);
    int lo_prio = 0, hi_prio = 0;
    cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
    if (cudaEventCreateWithFlags(&fetch_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreate(&gap_ev_) != cudaSuccess || cudaEventCreate(&head_ev_) != cudaSuccess ||
        cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&out_stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithPriority(&fetch_stream_, cudaStreamNonBlocking, hi_prio) != cudaSuccess) {
        err = s_.name + ": cannot create the promotion stream";
        return false;
    }
    // the CPU side: the file view, the per-layer formats, the pool
    if (homes_.file > 0 || homes_.peer > 0) {
        std::optional<platform::MappedFile> mf = platform::MappedFile::open_ro(s_.path, &err);
        if (!mf) return false;
        file_ = std::move(*mf);
        platform::ram_guard_reclaim_view(file_.data(), file_.size());
    }
    for (int l = 0; l < n_layers_; ++l) {
        const ExpertTierSpec::Layer& el = s_.layers[(size_t) l];
        // A layer with no expert blob (a model's dense lead layers, which the model itself never looks up) has no
        // expert to compute, so no format to build either: its types come from the pack as 0, and asking for a dot
        // product for those would stop a start that has nothing wrong with it.
        if (!el.blob_bytes) {
            fmt_.push_back({});
            continue;
        }
        kernels::cpu::NativeFmt f;
        if (!kernels::cpu::native_fmt(el.gu_type, el.d_type, s_.n_embd, s_.n_ff, f, err, el.clamp))
            return false;
        f.gate_softcap = el.gate_softcap;
        f.up_softcap = el.up_softcap;
        f.gelu = el.gelu;
        fmt_.push_back(f);
    }
    act_stride_ = kernels::cpu::native_act_stride();   // the layout is loaded before the tier (an EXL3 layer's floats are wider)
    for (const kernels::cpu::NativeFmt& f : fmt_)
        if (f.act_bytes > act_stride_) {
            err = s_.name + ": a layer's activation is larger than the CPU rows' buffer";
            return false;
        }
    act_ = (uint8_t*) platform::alloc_aligned(act_stride_ * kMaxRows, 64);
    const kernels::cpu::PoolAffinity affinity = s_.pool_affinity_given ? s_.pool_affinity : kernels::cpu::PoolAffinity::All;
    if (s_.shared_pool)
        pool_ = s_.shared_pool;   // the second card's tier joins the first's pool: the workers run once for both cards
    else
        pool_ = std::make_shared<kernels::cpu::ExpertPool>(
            kernels::cpu::start_pool_workers(s_.pool_workers, s_.pool_affinity_given, affinity), affinity);

    if (!load_ram(reads, err)) return false;
    if (s_.admit_uses > 0) uses_.assign((size_t) n_layers_ * n_expert_, 0);
    // what the start picked by itself, on the server's auto line; secondary split tiers joining a shared pool omit a
    // second stdout relay line (their own RAM/VRAM details still go to the engine log below)
    if (!s_.shared_pool) {
        std::printf("auto flags: resident %.1f GB, pool-workers %d\n",
                    (double) one_each_ram * cover_ / 1e9, pool_->workers());   // the server keeps the words after the name
        std::fflush(stdout);
    }
    basalt::log::info("basalt generate", "RAM floor %.1f GiB of %.1f GiB free", (double) ram_floor / 1073741824.0,
                      (double) avail / 1073741824.0);
    for (size_t c = 0; c < peers_.size(); ++c) {   // one card: the single second card's line; several: each with its block of layers
        if (!peers_[c]) continue;
        const int nl = blocks_.hi[c] - blocks_.lo[c];
        if (peers_.size() == 1)
            basalt::log::info(s_.area.c_str(), "peer GPU %d: %lld experts", peers_[c]->device(), (long long) nl * homes_.peer);
        else
            basalt::log::info(s_.area.c_str(), "peer GPU %d: %lld experts (layers %d-%d)", peers_[c]->device(),
                              (long long) nl * homes_.peer, blocks_.lo[c], blocks_.hi[c] - 1);
    }
    basalt::log::info(s_.area.c_str(), "expert homes of %d per layer: main card %d, second card %d, RAM %d, file %d; main card copies %lld",
                 n_expert_, homes_.main, homes_.peer, homes_.ram, homes_.file, (long long) (per_layer_ + ext_per_layer_ - homes_.main));
    program::warn_spill(spill(), peers_.empty() ? ", or --gpu 0,1 --gpu-mode peer" : "");
    basalt::log::info(s_.area.c_str(), "VRAM expert tier %.2f GiB, %lld of %d experts per layer (%.0f%%); CPU pool %d workers",
                 cache_.gib(), (long long) per_layer_, n_expert_, 100.0 * (double) per_layer_ / n_expert_, pool_->workers());
    bool uniform = true;
    for (int l = 0; l < n_layers_; ++l) uniform = uniform && base_n(l) == per_layer_;
    if (!uniform) {
        std::string by;
        for (int l = 0; l < n_layers_; ++l) by += (l ? " " : "") + std::to_string(base_n(l));
        basalt::log::info(s_.area.c_str(), "VRAM expert tier copies by layer (the model's weights): %s", by.c_str());
    }
    // the RAM the tier took emptied the file cache; with no expert read from the file, it takes the token embedding back
    if (homes_.file == 0 && s_.host.ram_only) s_.host.ram_only();
    return true;
}

// Second card `card` (1 = the first): its plain slots, then its prompt share's buffers, before the slots are sized.
bool ExpertTier::peer_card(size_t card, int device, std::string& err) {
    std::string pe;
    auto p = std::make_unique<core::PeerExperts>();
    bool ok = p->open_plain(device, n_layers_, n_expert_, s_.n_embd, s_.n_ff, peer_rows_, pe);
    if (ok) {
        peers_[card - 1] = std::move(p);
        ok = open_share(card - 1, pe);
    }
    if (!ok) err = s_.name + ": a second card cannot open: " + pe;
    return ok;
}

// Every card is open with its share's buffers, so its room is what its slots will get.
uint64_t ExpertTier::peer_room(size_t card) const { return peers_[card - 1]->room(); }

// The blocks of layers, one slot of each layer as one_each counts them (bigger late layers go to more cards).
model::PeerSpec ExpertTier::peer_spec() const {
    model::PeerSpec s;
    s.deal = model::PeerDeal::Blocks;
    for (int l = 0; l < n_layers_; ++l) s.unit.push_back((s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256);
    s.block_most = n_expert_;
    s.reserve = (uint64_t) s_.peer_reserve_mib << 20;
    s.main_holds_all = main_homes_ >= n_expert_;
    return s;
}

// Each card's block, then each block's prompt-share prices.
bool ExpertTier::peer_place(const model::PeerPlacement& p, std::string&) {
    blocks_ = {};
    for (size_t c = 1; c < p.first.size(); ++c) {
        blocks_.lo.push_back(p.first[c]);
        blocks_.hi.push_back(p.end[c]);
        for (int l = p.first[c]; l < p.end[c]; ++l) layer_card_[(size_t) l] = (int) c - 1;
    }
    fill_share_rates();
    return true;
}

std::string ExpertTier::peer_main() const {
    char b[160];
    std::snprintf(b, sizeof b, "dense, KV, %lld of %d experts per layer (%.1f GiB)", (long long) per_layer_, n_expert_, cache_.gib());
    return b;
}

int ExpertTier::peer_take(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
                          int tokens, double pre_route_cycles) const {
    if (rates_.empty()) return 0;
    const prefill::ShareRates& r = rates_[(size_t) layer];
    const double lead = r.sm_hz0 > 0 ? (double) tokens * pre_route_cycles / r.sm_hz0 : 0;
    return prefill::peer_take(r, ram_rows, main_rows, main_bytes, peer_rows, (double) s_.layers[(size_t) layer].blob_bytes,
                              (double) (prefill::mmq::q8_bytes(2, s_.n_embd) - prefill::mmq::q8_bytes(1, s_.n_embd)),
                              4.0 * (double) s_.n_embd, lead);
}

// Second card `card`'s prompt share takes its buffers before the card's slots are sized, and the prices of its layers.
bool ExpertTier::open_share(size_t card, std::string& err) {
    // A model that states no prompt chunk has no prompt share: the peer holds and computes experts, and the model's own
    // prompt path reads them the way it reads the rest, so no staging goes on that card.
    if (!s_.share_max_tokens) return true;
    prefill::PeerShare::Dims d;
    d.n_embd = s_.n_embd;
    d.n_ff = s_.n_ff;
    d.group_bytes = (size_t) s_.share_stride * (size_t) d.launch_experts;
    d.act_bytes = prefill::mmq::q8_bytes(s_.share_max_tokens, s_.n_embd);
    d.max_tokens = s_.share_max_tokens;
    d.max_rows = (int64_t) s_.share_max_tokens * s_.top_k;
    d.n_expert = n_expert_;
    int main_dev = 0;
    cudaGetDevice(&main_dev);
    // the share runs on the card that holds the block's homes: start_peer hands it device pointers into that card's slots
    auto& share = shares_[card];
    if (!share) share = std::make_unique<prefill::PeerShare>();
    if (peers_[card]) return share->open(main_dev, peers_[card]->device(), d, err);
    if (share->reserve_host(d)) return true;
    err = "cannot pin the peer prompt buffers";
    return false;
}

// Each layer's prompt-share prices, from the main card and the card that holds the layer (blocks_ is set).
void ExpertTier::fill_share_rates() {
    int main_dev = 0;
    cudaGetDevice(&main_dev);
    main_device_ = main_dev;
    const auto rates = [&](int dev) {
        auto r = core::device_rates(dev);
        for (const auto& c : s_.gpus.cards)
            if (c.device == dev && c.h2d > 0) r.link_bytes = c.h2d;
        return r;
    };
    const auto r0 = rates(main_dev);
    memory0_ = r0.mem_bytes;
    memory_ms_.assign(1 + peers_.size(), 0);
    memory_ms_[0] = memory0_ / 1e3;
    prices_.lanes.resize(memory_ms_.size());
    ledger_.routed.resize(n_layers_);
    rates_.assign((size_t) n_layers_, prefill::share_rates(r0.link_bytes, r0.sm_hz, 0, 0, s_.n_embd, s_.n_ff));
    for (size_t card = 0; card < blocks_.lo.size() && card < peers_.size(); ++card) {
        if (!peers_[card]) continue;
        auto r1 = rates(peers_[card]->device());
        memory_ms_[card + 1] = r1.mem_bytes / 1e3;
        if (live_peers_[card].refill_h2d > 0) r1.link_bytes = live_peers_[card].refill_h2d;
        basalt::log::info(s_.area.c_str(), "tier links: main %.2f GB/s, peer %d %.2f GB/s",
                          r0.link_bytes / 1e9, peers_[card]->device(), r1.link_bytes / 1e9);
        for (int l = blocks_.lo[card]; l < blocks_.hi[card]; ++l) {
            rates_[(size_t) l] = prefill::share_rates(r0.link_bytes, r0.sm_hz, r1.link_bytes, r1.sm_hz, s_.n_embd, s_.n_ff);
        }
    }
}

program::ExpertSpill ExpertTier::spill() const {
    program::ExpertSpill result{0, (int64_t) n_layers_ * n_expert_, 0};
    for (int l = 0; l < n_layers_; ++l)
        for (int e = 0; e < n_expert_; ++e)
            if (!pinned(l, e) && !held(l, e)) {
                ++result.experts;
                result.bytes += s_.layers[l].blob_bytes;
            }
    return result;
}

namespace {

// The second card's real path over the homes of the layer it holds most of, one token at a time: each share is armed
// as a layer arms it with its head, the card waits at its word, and the round trip runs from the plan to the rows.
class PeerPath final : public program::ProbePeerPath {
public:
    PeerPath(core::PeerExperts& peer, int top_k) : peer_(peer), k_(top_k) {}
    bool setup(const program::ProbeEnv& env, const kernels::cpu::NativeFmt& f, std::string& why) override {
        L_ = kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
        for (int64_t e = 0; e < env.n_expert && (int) ids_.size() < 8; ++e)
            if (peer_.slot_ptr(0, e) != nullptr) ids_.push_back((int32_t) e);
        if (ids_.empty()) { why = "no_experts_on_peer"; return false; }
        if (!x_.alloc((size_t) f.n_embd * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped)) { why = "alloc_failed"; return false; }
        std::mt19937 rng(5);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (int64_t i = 0; i < f.n_embd; ++i) ((float*) x_.p)[i] = nd(rng);
        return true;
    }
    int max_entries() const override { return (int) ids_.size(); }
    int rings() const override { return 24; }
    int blocks() const override { return 0; }
    void fill(int n) override { n_ = n; }
    bool window(const kernels::cpu::NativeFmt&, const std::function<void(int)>& before, std::vector<double>& rt,
                std::string& err) override {
        int32_t ids[ExpertTier::kMaxK] = {}, kind[ExpertTier::kMaxK] = {};
        const int k = std::max(k_, n_);
        for (int i = 0; i < n_; ++i) { ids[i] = ids_[(size_t) i]; kind[i] = 2; }
        rt.clear();
        bool ok = true;
        for (int r = 0; r < rings() && ok; ++r) {
            before(r);
            ok = peer_.arm(L_, (const float*) x_.p, 1, k, core::policy::peer_groups(1), err);
            const auto ta = program::ProbeClock::now();
            while (ok && program::us_since(ta) < kHeadUs) {
            }
            const auto t0 = program::ProbeClock::now();
            ok = ok && peer_.raise(0, ids, kind, err) && peer_.finish(nullptr, err);
            rt.push_back(program::us_since(t0));
        }
        return ok;
    }

private:
    static constexpr double kHeadUs = 100;   // about a head's time: the arm's launches are on the card by then
    core::PeerExperts& peer_;
    program::HostBuf x_;
    int k_, n_ = 1;
    kernels::NativeExpertLayout L_;
    std::vector<int32_t> ids_;
};

}  // namespace

void ExpertTier::probe_env(program::ProbeEnv& env) {
    env.pool = pool_.get();
    env.ram_blob = [this](int64_t l, int64_t e) { return locate((int) l, (int) e).pinned; };
    env.fmt = fmt_;
    env.n_layers = n_layers_;
    env.n_expert = n_expert_;
    env.top_k = s_.top_k;
    if (peer_for(0)) {
        env.peer_device = peer_for(0)->device();
        env.peer_path = std::make_shared<PeerPath>(*peer_for(0), s_.top_k);
    }
}

bool ExpertTier::load_ram(core::LoadPlan& plan, std::string& err) {
    cover_ = homes_.ram;
    ram_.assign((size_t) n_layers_, nullptr);
    ram_idx_.assign((size_t) n_layers_ * n_expert_, -1);
    spare_.assign((size_t) n_layers_, -1);
    ram_floor_ = std::min(cover_, std::max(s_.top_k, s_.fetch_scratch));
    ram_busy_.assign((size_t) n_layers_ * (cover_ + 1), 0);
    std::vector<int32_t> device_home;   // [layer * n_expert + e] the slot of a home on either card, or -1
    if (homes_.main > 0 || homes_.peer > 0) device_home.assign((size_t) n_layers_ * n_expert_, -1);
    for (size_t c = 0; c < peers_.size(); ++c) {
        if (!peers_[c]) continue;
        if (!open_peer_slots(c, homes_.peer, (uint64_t) s_.peer_reserve_mib << 20, err)) return false;
        live_peers_[c].resident = (size_t) peers_[c]->cache().slots();
    }
    std::vector<plan::SeedLayer> layout;
    const bool local = rank_.empty() || s_.admit_uses || s_.diag_tier_frozen || !s_.layer_weights.empty();
    for (int l = 0; l < n_layers_; ++l)
        layout.push_back({local ? (uint64_t) l : s_.layers[l].blob_bytes, ram_stride_[l],
                          layer_card_[l], (int) base_n(l), homes_.peer, cover_});
    const auto seed = plan::seed_experts(layout, n_expert_, ram_floor_, !homes_.main, global_order_);
    if (seed.empty()) {
        err = s_.name + ": expert profile cannot fill the tier layout";
        return false;
    }
    for (int l = 0; l < n_layers_; ++l) {
        int slot = (int) base_lo_[l];
        for (int idx : seed[l].main) {
            set_res(idx, slot);
            owner_[slot] = idx;
            device_home[idx] = slot++;
        }
        int n = 0;
        for (int idx : seed[l].peer) {
            const int local_slot = peer_local(l, n);
            peer_for(l)->admit(idx / n_expert_, idx % n_expert_, local_slot);
            peer_owner_[l][n++] = idx;
            device_home[idx] = local_slot;
        }
        const int first = l * (cover_ + 1);
        int place = first;
        for (int idx : seed[l].ram) ram_idx_[idx] = place++;
        if (cover_ > 0) spare_[(size_t) l] = first + cover_;
        if (ram_stride_[l]) ram_classes_[ram_stride_[l]].push_back(l);
    }
    if (cover_ <= 0 && device_home.empty()) return true;
    ram_t0_ = std::chrono::steady_clock::now();
    ram_queued_ = true;
    // the layout: one span per layer, each with its swap spare
    ram_allocations_.resize((size_t) n_layers_);
    // The loader fills the host spans in layer order. Only the suffix that can reach CMA needs
    // base pages. Account for the preceding spans before their first fault changes the free count.
    platform::HostMemory memory;
    (void) platform::host_available_memory(memory);
    uint64_t prefix = 0;
    for (int l = 0; l < n_layers_; ++l) {
        if (cover_ <= 0) continue;
        const uint64_t span = ram_stride_[(size_t) l] * (uint64_t) (cover_ + 1);
        prefix += core::ram_padded(span);
        const bool huge = !core::pin_reaches_cma(prefix, memory);
        if (!ram_allocations_[(size_t) l].allocate(span, true, huge)) {
            err = s_.name + ": cannot allocate the RAM expert tier";
            return false;
        }
        ram_[(size_t) l] = ram_allocations_[(size_t) l].data();
    }
    // every expert's blob: into its RAM place, and onto the card that is its home, in the start's pass (the file's
    // share is not read)
    const int experts_file = plan.file_fd(s_.fd);
    int main_device = 0;
    if (cudaGetDevice(&main_device) != cudaSuccess) main_device = 0;
    for (int l = 0; l < n_layers_; ++l) {
        const ExpertTierSpec::Layer& el = s_.layers[(size_t) l];
        for (int e = 0; e < n_expert_; ++e) {
            const size_t idx = (size_t) l * n_expert_ + (size_t) e;
            core::LoadItem it;
            it.file = experts_file;
            it.off = file_offset(l, e);
            it.bytes = el.blob_bytes;
            if (ram_idx_[idx] >= 0) {
                it.host = ram_place(l, ram_idx_[idx], e);
                plan.add(it);
                it.host = nullptr;
            }
            if (!device_home.empty() && device_home[idx] >= 0) {
                const int32_t home = device_home[idx];
                if (res_[idx] >= 0) {
                    it.dev = const_cast<uint8_t*>(slot_ptr(home));
                    it.device = main_device;
                } else {
                    it.dev = peer_for(l)->slot_ptr(home);
                    it.device = peer_for(l)->device();
                }
                plan.add(it);
            }
        }
    }
    return true;
}

bool ExpertTier::attach(std::string& err) {
    if (!land_ram(err)) return false;
    if (homes_.main == 0) {
        restore(true);
        // Upload order is hottest first. Keep that order for a loan
        // before any real lookup has supplied recency information.
        if (!rank_.empty() && !s_.admit_uses)
            for (size_t i = 0; i < res_.size(); ++i)
                if (res_[i] >= 0) stamp_[i] = tick_ - stamp_[i];
    }
    calibrate_pass();
    report("initial");
    promoted_ = 0;
    return plan_ext(err) && open_route(err);   // after the RAM tier is pinned: its registration takes VRAM too
}

bool ExpertTier::held(int layer, int e) const {
    return res_[(size_t) layer * n_expert_ + e] >= 0 || (peer_for(layer) && peer_for(layer)->slot_ptr(layer, e) != nullptr);
}

// The lossy routing flags' table, counters and zero row, once the slots are placed; off when every expert is held.
bool ExpertTier::open_route(std::string& err) {
    if (s_.route_tail_skip <= 0 && s_.route_prior <= 0.0f) return true;
    bool all = true;
    for (int l = 0; all && l < n_layers_; ++l)
        for (int e = 0; all && e < n_expert_; ++e) all = held(l, e);
    if (all) {
        if (s_.route_tail_skip > 0) basalt::log::info(s_.area.c_str(), "route-tail-skip is off: every expert is held by a GPU");
        if (s_.route_prior > 0.0f) basalt::log::info(s_.area.c_str(), "route-prior is off: every expert is held by a GPU");
        return true;
    }
    const size_t n = (size_t) n_layers_ * n_expert_;
    if (cudaMalloc((void**) &held_dev_, n * 4) != cudaSuccess || cudaHostAlloc((void**) &held_pin_, n * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaMalloc((void**) &route_counts_, 8 * 8) != cudaSuccess || cudaMemset(route_counts_, 0, 8 * 8) != cudaSuccess ||
        cudaMalloc((void**) &zero_row_, (size_t) s_.n_embd * 4) != cudaSuccess || cudaMemset(zero_row_, 0, (size_t) s_.n_embd * 4) != cudaSuccess ||
        cudaMemset(held_dev_, 0xff, n * 4) != cudaSuccess || cudaEventCreateWithFlags(&held_ev_, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = s_.name + ": cannot allocate the lossy routing flags' tables";
        return false;
    }
    held_pub_.assign(n, -1);
    route_tail_skip_ = s_.route_tail_skip;
    route_prior_ = s_.route_prior;
    return true;
}

void ExpertTier::publish_held(cudaStream_t stream) {
    if (held_dev_ == nullptr) return;
    cudaEventSynchronize(held_ev_);   // the last publish's copies have read the staging
    const size_t ne = (size_t) n_expert_;
    for (int l = 0; l < n_layers_;) {
        // a run of layers that changed goes out in one copy
        const auto changed = [&](int layer) {
            bool c = false;
            int32_t* pin = held_pin_ + (size_t) layer * ne;
            int32_t* pub = held_pub_.data() + (size_t) layer * ne;
            for (int e = 0; e < n_expert_; ++e) {
                const int32_t v = held(layer, e) ? 0 : -1;
                c |= v != pub[e];
                pin[e] = pub[e] = v;
            }
            return c;
        };
        if (!changed(l)) {
            ++l;
            continue;
        }
        int hi = l + 1;
        while (hi < n_layers_ && changed(hi)) ++hi;
        cudaMemcpyAsync(held_dev_ + (size_t) l * ne, held_pin_ + (size_t) l * ne, (size_t) (hi - l) * ne * 4, cudaMemcpyHostToDevice, stream);
        l = hi + 1;   // layer hi was checked (and is unchanged, or past the end)
    }
    cudaEventRecord(held_ev_, stream);
}

kernels::ResidentTabs ExpertTier::held_tabs(int layer) const {
    kernels::ResidentTabs t;
    if (held_dev_ != nullptr) t.add(held_dev_ + (size_t) layer * n_expert_);
    return t;
}

// The RAM tier's experts have landed (the pass's pinned staging is freed by then): its spans are pinned.
bool ExpertTier::land_ram(std::string& err) {
    if (!ram_queued_) return true;
    uint64_t per_layer = 0;
    for (const ExpertTierSpec::Layer& e : s_.layers) per_layer += e.blob_bytes;
    if (cover_ > 0) {
        uint64_t host_pinned = 0;
        for (const auto& a : ram_allocations_)
            if (a.allocation_pinned()) host_pinned += a.capacity();
        ram_pins_ = core::pin_ram_spans(ram_allocations_, /*mapped=*/false);
        if (host_pinned)
            basalt::log::info(s_.area.c_str(), "RAM expert tier: %.2f GiB CUDA-pinned through host VMM", host_pinned / 1073741824.0);
        int unpinned = 0;
        for (const core::RamPin& p : ram_pins_) unpinned += p.registered_bytes == 0;
        if (unpinned > 0)
            basalt::log::warn(s_.area.c_str(), "RAM expert tier: %d of %d layers not pinned, locked: %s", unpinned, n_layers_,
                              ram_pins_[(size_t) n_layers_ - 1].lock_note.c_str());
        // Pinned past what the driver backs, the runtime stops answering on every card, and returning the pages does not
        // bring it back: the start ends here rather than at the first request.
        std::vector<int> cards{-1};   // the main card is the current one
        for (const auto& p : peers_) if (p) cards.push_back(p->device());
        std::string dead;
        if (!core::devices_allocate(cards, dead)) {
            err = s_.name + ": the device cannot allocate after pinning the RAM tier (" + dead +
                  "); pin less with a smaller --resident-budget-gib";
            return false;
        }
    }
    // what the load left in the page cache goes
    platform::advise_dontneed(s_.fd, s_.range.offset, s_.range.size());
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ram_t0_).count();
    if (s > 0) load_bytes_s_ = (double) per_layer * (cover_ + homes_.main + homes_.peer) / s;
    basalt::log::info(s_.area.c_str(), "RAM expert tier %.1f GiB (%d of %d experts per layer) loaded in %.1f s",
                 (double) per_layer * cover_ / 1073741824.0, cover_, n_expert_, s);
    return true;
}

int ExpertTier::ranked(int layer, int r) const {
    return rank_.empty() ? r : rank_[(size_t) layer * n_expert_ + r];
}

// The routing order from the profile file: per layer, the order its pairs come in.  A tier that owns a SLICE of the
// model's layers (ExpertTierSpec::profile_*, a gpu-mode split card) reads the full profile and keeps the ranking of
// its own layers - the same slice core::build_expert_rank applies in the CPU unit tests.
bool ExpertTier::load_rank(std::string& err) {
    const std::string& path = s_.expert_profile;
    std::vector<size_t> sizes;
    for (const auto& layer : s_.layers) sizes.push_back(layer.blob_bytes);
    migration_.reset(sizes, n_expert_);
    if (path.empty()) {
        for (int r = 0; r < n_expert_; ++r)
            for (int l = 0; l < n_layers_; ++l) global_order_.emplace_back(l, r);
        demand_.reset(n_layers_, n_expert_, s_.top_k, global_order_);
        return true;
    }
    const int total_layers = s_.profile_layers > 0 ? s_.profile_layers : n_layers_;
    uint64_t bytes = 0;
    if (!platform::file_size(path, bytes)) {
        err = "cannot read the expert profile " + path;
        return false;
    }
    std::vector<std::pair<int32_t, int32_t>> pairs;
    int64_t slots = 0;
    if (!core::read_expert_profile(core::FileRange{path, 0, bytes}, total_layers, n_expert_, pairs, slots, err)) return false;
    if (!core::build_expert_rank(pairs, total_layers, s_.profile_layer_lo, n_layers_, n_expert_, rank_, err)) return false;
    for (auto [l, e] : pairs) {
        l -= s_.profile_layer_lo;
        if (l >= 0 && l < n_layers_) global_order_.emplace_back(l, e);
    }
    demand_.reset(n_layers_, n_expert_, s_.top_k, global_order_);
    return true;
}

// The base arena's layout: per_layer slots in every layer, or, for copies with layer weights, the same total spread by them.
void ExpertTier::set_base(int64_t per_layer) {
    const bool weighted = homes_.main == 0 && !s_.layer_weights.empty() && (int) s_.layer_weights.size() == n_layers_;
    const std::vector<int64_t> n = weighted ? core::policy::layer_slots(per_layer, s_.layer_weights, std::min<int64_t>(per_layer, s_.top_k), n_expert_)
                                            : std::vector<int64_t>((size_t) n_layers_, per_layer);
    base_lo_.assign((size_t) n_layers_ + 1, 0);
    for (int l = 0; l < n_layers_; ++l) base_lo_[(size_t) l + 1] = base_lo_[(size_t) l] + n[(size_t) l];
}

void ExpertTier::note_observed(int layer, int e) {
    if (observed_.empty() || layer < 0 || layer >= n_layers_ || e < 0 || e >= n_expert_) return;
    uint32_t* row = observed_.data() + (size_t) layer * n_expert_;
    if (observed_total_[(size_t) layer] >= (1ull << 30)) {
        uint64_t sum = 0;
        for (int j = 0; j < n_expert_; ++j) sum += (row[j] >>= 1);
        observed_total_[(size_t) layer] = sum;
    }
    ++row[e];
    ++observed_total_[(size_t) layer];
}

void ExpertTier::note_prompt_routes(int layer, const int32_t* ids, int tokens, int used) {
    if (next_.empty()) next_.push_back({std::make_shared<Slot>(), 1, 0});
    demand_.route(next_.front().slot->prompt, layer, ids, tokens, used);
    for (int i = 0; i < tokens * used; ++i)
        if (ids[i] >= 0 && ids[i] < n_expert_) note_observed(layer, ids[i]);
    if (!s_.prompt_seed || (ext_n_ < 1 && !s_.decode_rows)) return;
    if (prompt_hits_.empty()) prompt_hits_.resize((size_t) n_layers_ * n_expert_);
    uint16_t* hits = prompt_hits_.data() + (size_t) layer * n_expert_;
    std::fill_n(hits, n_expert_, (uint16_t) 0);
    for (int i = std::max(0, tokens - 128) * used; i < tokens * used; ++i)
        if (ids[i] >= 0 && ids[i] < n_expert_) ++hits[ids[i]];
}

uint64_t ExpertTier::file_offset(int layer, int e) const {
    const auto& el = s_.layers[(size_t) layer];
    return s_.range.offset + el.offset + (uint64_t) e * el.blob_bytes;
}

uint8_t* ExpertTier::ram_place(int layer, int place, int e) const {
    // The sub-page offset belongs to the incoming expert, even on a swap back from a GPU.
    const uint64_t head = file_.data() ? file_offset(layer, e) % kPage : 0;
    const int span = cover_ + 1;
    return ram_[place / span] + (size_t) (place % span) * ram_stride_[layer] + head;
}

const uint8_t* ExpertTier::blob_of(int layer, int e) const {
    const int32_t r = ram_idx_[(size_t) layer * n_expert_ + e];
    return r >= 0 ? ram_place(layer, r, e) : file_.data() + file_offset(layer, e);
}

const uint8_t* ExpertTier::slot_ptr(int32_t slot) const {
    const int64_t nb = base_slots();
    if (slot < nb) return cache_.device_slot(phys_.empty() ? slot : phys_[(size_t) slot]);
    if (slot < rows_begin()) return ext_.device_slot((int32_t) (slot - nb));
    // the decode row holding it: the last whose first slot is not past it
    const size_t r = (size_t) (std::upper_bound(row_first_.begin(), row_first_.end(), (int64_t) slot) - row_first_.begin()) - 1;
    return rows_[r]->cache.device_slot((int32_t) (slot - row_first_[r]));
}

int ExpertTier::slot_layer(int32_t slot) const {
    if (slot < base_slots())
        return (int) (std::upper_bound(base_lo_.begin(), base_lo_.end(), slot) - base_lo_.begin()) - 1;
    if (slot < rows_begin()) return (int) ((slot - base_slots()) / ext_per_layer_);
    return slot - (int) *std::prev(std::upper_bound(row_first_.begin(), row_first_.end(), slot));
}

bool ExpertTier::mapped(int32_t slot, int layer) const {
    return slot >= base_slots() || slot < base_lo_[layer] + live_n(layer);
}

int ExpertTier::spare_index(int layer) const {
    for (size_t j = 0; j < spare_.size(); ++j) {
        const int place = spare_[j];
        if (place >= 0 && !ram_busy_[place] && ram_stride_[place / (cover_ + 1)] == ram_stride_[layer]) return (int) j;
    }
    return -1;
}

void ExpertTier::return_spare(int place) {
    *std::find(spare_.begin(), spare_.end(), -1) = place;
}

void ExpertTier::apply(const Pending& p) {
    const size_t in = (size_t) p.layer * n_expert_ + p.expert;
    ram_busy_[ram_idx_[in]] &= ~Moving;
    set_res(in, p.slot);
    busy_[(size_t) p.slot] = 0;
    free_events_.push_back(p.event);
    const int victim = p.old >= 0 ? p.old : p.out;
    if (victim >= 0 && !s_.admit_uses && peer_for(victim / n_expert_)) migration_.evicted(victim);
    if (p.out >= 0) {   // the home that left has its RAM place, and the one that came gives its own up
        ram_busy_[p.place] &= ~Moving;
        ram_idx_[p.out] = p.place;
        return_spare(ram_idx_[in]);
        ram_idx_[in] = -1;
    }
}

void ExpertTier::apply(const PeerMove& m) {
    auto* p = peer_for(m.layer);
    auto& lane = prices_.lanes[layer_card_[m.layer] + 1];
    lane.refill.finish(plan::LayerLedger::duration(m.bytes * (m.copy ? 1 : 2), lane.bytes_ms));
    p->admit(m.out / n_expert_, m.out % n_expert_, -1);
    p->admit(m.layer, m.in % n_expert_, m.slot);
    ram_busy_[ram_idx_[m.in]] &= ~Moving;
    if (m.copy) return;
    ram_busy_[m.place] &= ~Moving;
    ram_idx_[m.out] = m.place;
    return_spare(ram_idx_[m.in]);
    ram_idx_[m.in] = -1;
}

// Only an unsecured home can force the serving thread to wait. Until
// a copy lands, its source remains pinned and the GPU slot stays hidden.
void ExpertTier::land(int layer) {
    warm_stop();
    if (!reads_.is_open() && std::any_of(queue_.begin(), queue_.end(), [&](const Queued& q) {
            return q.p.out >= 0 && (q.p.layer == layer || q.p.out / n_expert_ == layer);
        })) issue(layer, 0);
    size_t keep = 0;
    for (size_t i = 0; i < pending_.size(); ++i) {
        const Pending p = pending_[i];
        const bool relevant = layer < 0 ? p.out < 0 : p.layer == layer || (p.out >= 0 && p.out / n_expert_ == layer);
        if (!relevant) {
            pending_[keep++] = p;
            continue;
        }
        const bool exchange = p.out >= 0 && ram_idx_[p.out] < 0;
        const auto ce = exchange ? cudaEventSynchronize(events_[p.event]) : cudaEventQuery(events_[p.event]);
        if (ce != cudaSuccess) {
            if (ce != cudaErrorNotReady)
                basalt::log::error(s_.area.c_str(), "tier land layer %d: %s", layer, cudaGetErrorString(ce));
            pending_[keep++] = p;
            continue;
        }
        apply(p);
    }
    pending_.resize(keep);
    if (layer < 0 || peer_moves_.empty()) return;
    keep = 0;
    for (auto m : peer_moves_) {
        if (m.layer == layer || m.out / n_expert_ == layer) {
            auto* p = peer_for(layer);
            if (!m.retired && m.out_mark >= 0 && p->read_ready(m.out_mark)) {
                // Both weights are now available in RAM. Until the incoming
                // copy lands, no lookup may use the slot being overwritten.
                p->admit(m.out / n_expert_, m.out % n_expert_, -1);
                ram_idx_[m.out] = m.place;
                m.retired = true;
            }
            if (m.in_mark >= 0 && p->read_ready(m.in_mark)) {
                apply(m);
                continue;
            }
        }
        peer_moves_[keep++] = m;
    }
    peer_moves_.resize(keep);
}

void ExpertTier::land_all(bool settle) {
    issue(-1, kAllPieces);
    // Bulk restore has one submission stream, even with thousands of
    // slots. A full drain also retires independent scratch fetches.
    const auto sync = [&](cudaStream_t stream, const char* name) {
        if (!stream) return;
        if (const auto ce = cudaStreamSynchronize(stream); ce != cudaSuccess)
            basalt::log::error(s_.area.c_str(), "tier %s sync: %s", name, cudaGetErrorString(ce));
    };
    bool out = false, fetch = settle;
    for (const Pending& p : pending_) {
        out |= p.out >= 0;
        fetch |= p.fetch;
    }
    if (out) sync(out_stream_, "out");
    if (settle || !pending_.empty()) sync(copy_stream_, "copy");
    if (fetch) sync(fetch_stream_, "fetch");
    for (const Pending& p : pending_) apply(p);
    pending_.clear();
    claims_ = 0;
    if (peer_moves_.empty()) return;
    issue_peer(-1, kAllPieces, true);
    std::string err;
    for (const auto& p : peers_) if (p) p->read_wait(err);
    for (const PeerMove& m : peer_moves_) apply(m);
    peer_moves_.clear();
}

void ExpertTier::settle() {
    warm_stop();
    std::string err;
    if (!await_reads(err)) basalt::log::error(s_.area.c_str(), "%s", err.c_str());
    land_all(true);
}

void ExpertTier::select_sessions(std::vector<Segment> next, bool prompt) {
    // A repeated decode dispatch can change widths or remaining lengths
    // without changing conversations. Keep its counts until the next plan.
    if (prompt || prompting_ != prompt || next.size() != next_.size() ||
        !std::equal(next.begin(), next.end(), next_.begin(),
                    [](const Segment& a, const Segment& b) { return a.slot == b.slot; })) {
        observe_demand();
        cadence_.dirty = true;
    }
    next_ = std::move(next);
    prompting_ = prompt;
    if (!prompt)
        for (auto& s : next_) demand_.finish_prompt(s.slot->profile, s.slot->prompt);
}

void ExpertTier::save_profile(Slot& slot, uint8_t* dst) {
    observe_demand();
    demand_.finish_prompt(slot.profile, slot.prompt);
    demand_.save(slot.profile, dst);
}

bool ExpertTier::restore_profile(Slot& slot, const uint8_t* src, size_t bytes) {
    if (bytes != profile_bytes() || !src) return false;
    observe_demand();
    if (!demand_.load(slot.profile, src, bytes)) return false;
    slot.prompt = {};
    cadence_.dirty = true;
    ++restored_;
    return true;
}

void ExpertTier::bind_conversations(ConversationCache* cache, size_t offset) {
    conversations_ = cache;
    profile_offset_ = offset;
    parked_.clear();
}

void ExpertTier::prepare_resume(const uint8_t* data, size_t bytes, int64_t remaining, size_t active) {
    observe_demand();
    if (!data || bytes != profile_bytes() || !demand_.load(wake_, data, bytes) || !wake_.mass) return;
    ++resumes_;
    cadence_.dirty = true;
    if (remaining <= 0 || !prices_.cover_ms) return;
    std::vector<plan::SessionDemand::Active> hot{{&wake_, 1}};
    for (const auto& s : active_) {
        if (hot.size() > active) break;
        hot.push_back({&s.slot->profile, 1});
    }
    demand_.predict(hot, migration_.forecast);
    protect_parked((int) hot.size());
    if (!s_.diag_tier_frozen && !s_.admit_uses && !all_on_main()) {
        const OnDevice on(main_device_);
        plan_window(remaining);
    }
}

void ExpertTier::protect_parked(int rows) {
    auto& score = migration_.parked;
    const double link = prices_.lanes.empty() ? 0 : prices_.lanes.front().bytes_ms;
    const double refill = plan::LayerLedger::duration(cache_.mapped_bytes() + ext_.mapped_bytes() + row_bytes_, link);
    if (!conversations_ || !conversations_->size() || !refill) {
        parked_.clear();
        score.clear();
        return;
    }
    const auto now = s_.reproducible ? 0 : conversation_monotonic_ns();
    const double row_ms = plan::LayerLedger::duration(one_each_ * s_.top_k, memory_ms_.front());
    double total = 0, peak = 0;
    score.assign(demand_.size(), 0);
    auto it = parked_.begin();
    for (const auto& entry : conversations_->entries()) {
        while (it != parked_.end() && it->first < entry.park_id) it = parked_.erase(it);
        if (it == parked_.end() || it->first != entry.park_id) {
            it = parked_.try_emplace(it, entry.park_id);
            const auto& buf = entry.live.state_a;
            if (buf.size() >= profile_offset_ + profile_bytes())
                demand_.load(it->second, buf.data() + profile_offset_, profile_bytes());
        }
        const auto& p = (it++)->second;
        if (!p.mass) continue;
        const double idle = s_.reproducible ? (conversations_->epoch() - entry.parked_epoch) * row_ms
                                           : (now - entry.parked_at) / 1e6;
        const double weight = refill / (idle + refill);
        total += weight;
        peak = std::max(peak, weight);
        for (size_t i = 0; i < score.size(); ++i) score[i] += (float) weight * p.p[i];
    }
    parked_.erase(it, parked_.end());
    migration_.finish_parked(total, peak, rows, {});
}

void ExpertTier::end_routes() {
    if (!routed_) return;
    routed_ = false;
    int64_t rows = 0;
    for (const auto& s : active_) rows += s.rows;
    for (auto& s : active_) s.slot->accumulate(s.rows, rows, s.remaining);
    if (!prompting_) cadence_.rows += rows;
}

void ExpertTier::observe_demand() {
    end_routes();
    for (auto& s : active_) s.slot->flush(demand_, prompting_);
}

void ExpertTier::predict_demand() {
    observe_demand();
    hot_.clear();
    int rows = 0;
    for (const auto& s : active_) {
        hot_.push_back({&s.slot->profile, s.rows});
        rows += s.rows;
    }
    demand_.predict(hot_, migration_.forecast, hot_.size());
    protect_parked(rows);
}

void ExpertTier::log_routes(int layer, const int32_t* ids, int rows) {
    if (routed_) demand_.log_routes(active_, layer, ids, rows);
}

// The lookup initially credits one hit per distinct id to row zero.
// Replace it by the actual CSR entries, including hits shared by slots.
void ExpertTier::count_routes(int layer, const Lookup& lk, const Use* use, const int* start, const int* tok) {
    if (!routed_ || (!use && !start) || active_.empty() || !demand_.size()) return;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dropped[i]) continue;
        const size_t idx = (size_t) layer * n_expert_ + lk.experts[i];
        --active_.front().slot->counts[idx];
        const int n = use ? use[i].nt : start[i + 1] - start[i];
        for (int j = 0; j < n; ++j) {
            int row = use ? use[i].tok[j] : tok ? tok[start[i] + j] : 0;
            for (auto& s : active_) {
                if (row < s.rows) { ++s.slot->counts[idx]; break; }
                row -= s.rows;
            }
        }
    }
}

void ExpertTier::observe_layers() {
    if (ledger_.routed.empty() || !ledger_.seen.rows || !n_expert_) return;
    auto& w = prices_;
    auto& main = w.lanes.front();
    main.bytes_ms = rates_.front().link0 / 1e3;
    main.exclusive = homes_.main > 0 && !reads_.is_open();
    for (size_t i = 0; i < w.lanes.size(); ++i) {
        auto& lane = w.lanes[i];
        lane.root = i;
        lane.service_ms_per_byte = plan::LayerLedger::duration(1, memory_ms_[i]);
        if (i) {
            const auto c = i - 1;
            lane.first_layer = blocks_.lo[c];
            lane.end_layer = blocks_.hi[c];
            lane.host_only = true;
            lane.exclusive = false;
            for (size_t l = lane.first_layer; l < lane.end_layer && !lane.exclusive; ++l)
                for (int id : peer_owner_[l]) if (id >= 0 && ram_idx_[id] < 0) { lane.exclusive = true; break; }
            lane.bytes_ms = peers_[c] && live_peers_[c].resident == (size_t) peers_[c]->cache().slots()
                              ? rates_[lane.first_layer].link1 / 1e3 : 0;
        }
    }
    const auto price = planning_price();
    w.host_ms_per_byte = price.measured() ? price.pass_byte_ms() : plan::LayerLedger::duration(1, main.bytes_ms);
    const double disk = file_bytes_per_second() / 1e3;
    w.disk_ms_per_byte = plan::LayerLedger::duration(1, disk);
    const double keep = std::exp(-(double) s_.top_k / n_expert_);
    ledger_.observe(w, keep, head_ms_);
    previous_head_ms_ = head_ms_;
    total_head_ms_ += head_ms_;
    total_cover_ms_ += w.cover_ms - plan::LayerLedger::duration(main.occupied_bytes, main.bytes_ms);
    ++covered_windows_;
    ledger_.seen.rows = 0;
}

void ExpertTier::index_vacancies(bool local) {
    vacancies_.clear();
    for (int s = (int) owner_.size(); s-- > 0;) {
        if (owner_[s] >= 0) continue;
        const int l = slot_layer(s);
        const uint64_t bytes = s_.layers[l].blob_bytes;
        if (mapped(s, l) && bytes) vacancies_[local ? (uint64_t) l : bytes].push_back(s);
    }
}

// Decode rows can open empty. They cost one upload and displace no
// resident. Budget those uploads on the same link as the subsequent swaps.
void ExpertTier::fill_empty(plan::Migration::Window& w, std::vector<int>& location) {
    auto& main = w.lanes.front();
    double room = main.bytes_ms * w.cover_ms - main.occupied_bytes;
    index_vacancies();
    auto& free = vacancies_;
    if (free.empty() || room < free.begin()->first) return;
    std::vector<int> order;
    for (int i = 0; i < (int) location.size(); ++i)
        if (location[i] == plan::Migration::host && free.count(s_.layers[i / n_expert_].blob_bytes)) order.push_back(i);
    const auto colder = [&](int a, int b) {
        const double x = demand_score(a), y = demand_score(b);
        return x != y ? x < y : a % n_expert_ > b % n_expert_;
    };
    std::make_heap(order.begin(), order.end(), colder);
    while (!order.empty() && !free.empty() && room >= free.begin()->first) {
        std::pop_heap(order.begin(), order.end(), colder);
        const int i = order.back(), l = i / n_expert_, e = i % n_expert_;
        order.pop_back();
        const uint64_t bytes = s_.layers[l].blob_bytes;
        auto it = free.find(bytes);
        if (it == free.end() || room < bytes) continue;
        if (claim(l, e, blob_of(l, e), copy_stream_, false, false, true, it->second.back()) < 0) continue;
        location[i] = plan::Migration::busy;
        it->second.pop_back();
        if (it->second.empty()) free.erase(it);
        room -= bytes;
        main.occupied_bytes += bytes;
    }
}

void ExpertTier::plan_window(int64_t remaining) {
    using plan::Migration;
    if (!cover_ || !(prices_.cover_ms > 0) || migration_.forecast.hit.empty()) return;
    if (std::any_of(active_.begin(), active_.end(), [](const Segment& s) { return s.rows <= 0; })) return;
    retire_fetches();
    const size_t queued = queue_.size() + peer_moves_.size();
    auto w = prices_;   // launch budgets are local to this decision
    std::vector<int> location(res_.size(), Migration::busy);
    // Only real misses read the pack. Its immutable weights still
    // price a future miss if the last resident copy is displaced.
    w.disk_bytes_ms = 0;
    if (reads_.is_open()) w.disk_fallback.resize(res_.size());
    for (int l = 0; l < n_layers_; ++l) {
        const auto* p = peer_for(l);
        for (int i = l * n_expert_; i < (l + 1) * n_expert_; ++i) {
            const int place = ram_idx_[i];
            if (seeding_[i] || (place >= 0 && ram_busy_[place])) continue;
            if (res_[i] >= 0) {
                location[i] = 0;
                if (place < 0 && reads_.is_open()) w.disk_fallback[i] = 1;
            } else if (p && p->residency()[i] >= 0) location[i] = layer_card_[l] + 1;
            else if (place < 0) location[i] = Migration::disk;
            else location[i] = Migration::host;
        }
    }
    auto& main = w.lanes.front();
    const auto charge = [&](const Pending& p) {
        main.occupied_bytes += s_.layers[p.layer].blob_bytes;
        if (p.out >= 0) location[p.out] = Migration::busy;
        if (p.old >= 0) location[p.old] = Migration::busy;
    };
    for (const auto& q : queue_) charge(q.p);
    for (const auto& p : pending_) charge(p);
    for (size_t c = 0; c < peers_.size(); ++c)
        if (!peers_[c]) w.lanes[c + 1].bytes_ms = 0;
    for (const auto& m : peer_moves_) {
        location[m.out] = location[m.in] = Migration::busy;
        w.lanes[layer_card_[m.layer] + 1].occupied_bytes += m.bytes * (m.copy ? 1 : 2);
    }
    const double interval = demand_.recurrence();
    w.useful_windows = interval;
    if (remaining > 0) {
        w.useful_windows = std::min<double>(remaining, interval);
        migration_.price_wake(w, location, memory_ms_[0], main.exclusive);
    } else if (!active_.empty()) {
        double horizon = 0;
        for (const auto& s : active_)
            horizon += s.remaining > 0 ? std::min(interval, std::ceil((double) s.remaining / s.rows)) : interval;
        w.useful_windows = horizon / active_.size();
    }
    fill_empty(w, location);
    const auto price = planning_price();
    for (size_t i = 0; i < w.lanes.size(); ++i) {
        auto& lane = w.lanes[i];
        if (lane.bytes_ms <= 0) continue;
        // Pieces in the measured head gap follow the CPU join. Only
        // the remainder shares host bandwidth with the foreground.
        const double shared = i || lane.exclusive ? 1 : std::max(0., 1 - previous_head_ms_ / w.cover_ms);
        // The fetch stream, too, runs outside that gap. Charge direct
        // contention only on the part not submitted under the head.
        lane.interference_ms_per_byte = shared * (lane.interference_ms_per_byte +
            price.displaced() * w.host_ms_per_byte * (lane.exclusive ? 2 : 1));
        if (!i) continue;
        // A peer owns an independent copy stream. Allow a complete
        // exchange to span windows, charging outstanding work until
        // publication, and never reserve beyond the forecast horizon.
        double largest = 0;
        for (size_t l = lane.first_layer; l < lane.end_layer; ++l)
            largest = std::max(largest, (double) s_.layers[l].blob_bytes);
        const double transfer = largest * (lane.exclusive ? 2 : 1) / lane.bytes_ms;
        lane.cycle_ms = std::min(w.useful_windows * w.cover_ms, std::max(w.cover_ms, transfer));
    }
    const auto moves = migration_.select(w, location, res_);
    bool complete = true;
    for (const auto& m : moves) {
        const int l = (int) m.in / n_expert_, e = (int) m.in % n_expert_;
        if (m.to == 0) {
            if (claim(l, e, blob_of(l, e), copy_stream_, true, false, true, res_[m.out]) < 0) complete = false;
        } else {
            auto* p = peers_[m.to - 1].get();
            if (!p || !queue_peer((int) m.in, (int) m.out, p->residency()[m.out])) complete = false;
        }
    }
    if (!remaining) {
        cadence_.planned(queue_.size() + peer_moves_.size() > queued);
        ++plan_rounds_;
        if (complete && !moves.empty()) ledger_.settle(prices_, migration_);
    }
}

void ExpertTier::begin_token(int n_tokens) {
    end_routes();
    observe_layers();
    head_ms_ = 0;
    gap_started_ = head_recorded_ = false;
    ledger_.seen.rows = std::max(1, n_tokens);
    if (next_.empty()) next_.push_back({std::make_shared<Slot>(), 1, 0});
    active_ = next_;
    ledger_.seen.slots = (int) active_.size();
    if (active_.size() == 1) active_[0].rows = (int) ledger_.seen.rows;
    for (auto& s : active_) s.slot->counts.resize(demand_.size());
    if (!uses_.empty() && core::policy::use_half_life(token_, (uint64_t) n_tokens))
        for (uint16_t& u : uses_) u >>= 1;
    if (!looks_.empty()) {
        const bool decay = s_.victim_half_life > 0
            ? core::policy::crosses(token_, (uint64_t) n_tokens, s_.victim_half_life)
            : core::policy::crosses(windows_, 1, core::policy::ram_sweep(cover_, s_.top_k));
        if (decay) for (uint16_t& u : looks_) u >>= 1;
    }
    if (!first_reported_ && !prompting_ && lookups() + offloaded() > 0) {
        first_reported_ = true;
        const int64_t total = lookups() + offloaded();
        basalt::log::info(s_.area.c_str(), "TIER first window: %lld of %lld on main (%.2f%%), %lld on peer, %.2f%% on GPUs",
                          (long long) hits_, (long long) total, 100.0 * hits_ / total,
                          (long long) peer_hits_, 100.0 * (hits_ + peer_hits_) / total);
    }
    ++windows_;
    ram_floor_ = (int) std::min<int64_t>(cover_, std::max<int64_t>(ram_floor_, (int64_t) n_tokens * s_.top_k));
    token_ += (uint64_t) n_tokens;
    claims_ = 0;
    claim_cap_ = (int64_t) s_.claims_per_row * std::max(n_tokens, 1);
    if (!pending_.empty()) land(-1);
    if (!prompting_ && !s_.diag_tier_frozen && !s_.admit_uses && !all_on_main() &&
        cadence_.due(n_expert_, s_.top_k, !queue_.empty() || !pending_.empty(), !vacancies_.empty())) {
        predict_demand();
        plan_window();
    }
    window_tick_ = tick_;
    window_fetched_ = false;
    window_tokens_.store(std::max(n_tokens, 1), std::memory_order_relaxed);
}

void ExpertTier::forget_use() {
    observe_demand();
    cadence_.dirty = true;
    // Keep evidence from previous requests for the file cache, with the same decay as a sweep.
    for (auto& u : looks_) u = reads_.is_open() ? u >> 1 : 0;
    for (int l = 0; l < n_layers_ && !observed_.empty(); ++l) {
        uint32_t* row = observed_.data() + (size_t) l * n_expert_;
        uint64_t sum = 0;
        for (int e = 0; e < n_expert_; ++e) {
            row[e] = reads_.is_open() ? (row[e] >> 1) : 0;
            sum += row[e];
        }
        observed_total_[(size_t) l] = sum;
    }
}

bool ExpertTier::lookup(int layer, const int32_t* ids, int k, Lookup& lk, std::string& err) {
    land(layer);
    return lookup_landed(layer, ids, k, lk, err);
}

bool ExpertTier::lookup_landed(int layer, const int32_t* ids, int k, Lookup& lk, std::string& err) {
    // The preceding weighted sum is downstream of its join. Time only
    // the following attention/head, ending before any new host fetch.
    if (gap_started_) {
        head_recorded_ = cudaEventRecord(head_ev_, gap_stream_) == cudaSuccess;
        gap_started_ = false;
    }
    warm_stop();   // the lookup reads files into RAM places and its fetch claims slots
    const uint64_t now = ++tick_;
    lk.k = k;
    wave_staged_ = 0;   // the lookup's fetch notes what it stages beside the CPU's share
    wave_link_ms_ = 0;
    if (reads_.is_open() && !read_misses(layer, ids, k, lk.reading, err)) return false;
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        lk.experts[i] = e;
        lk.again[i] = false;
        lk.fetched[i] = false;
        lk.dropped[i] = e == -1 && route_tail_skip_ > 0;
        if (lk.dropped[i]) {
            lk.dev[i] = lk.peer[i] = lk.host[i] = nullptr;
            continue;
        }
        if (e < 0 || e >= n_expert_) {
            err = s_.name + ": router returned a bad expert id";
            return false;
        }
        const size_t idx = (size_t) layer * n_expert_ + e;
        stamp_[idx] = now;
        map_.note(layer, e);
        if (!active_.empty() && demand_.size()) {
            ++active_.front().slot->counts[idx];
            routed_ = true;
        }
        if (!looks_.empty()) core::policy::count_look(looks_[idx]);
        note_observed(layer, e);
        const int32_t s = res_[idx];
        lk.peer[i] = nullptr;
        if (s >= 0) {
            lk.dev[i] = slot_ptr(s);
            lk.host[i] = nullptr;
            ++hits_;
        } else if (peer_for(layer) && (lk.peer[i] = peer_for(layer)->slot_ptr(layer, e))) {
            lk.dev[i] = nullptr;
            lk.host[i] = nullptr;
            ++peer_hits_;
        } else {
            lk.dev[i] = nullptr;
            lk.host[i] = blob_of(layer, e);
            lk.again[i] = s_.admit_uses > 0 && core::policy::count_use(uses_[idx], s_.admit_uses);
            ++(pinned(layer, e) && !lk.reading[i] ? ram_hits_ : file_hits_);
            ++cpu_;
        }
    }
    if (ledger_.seen.rows) {
        auto& r = ledger_.routed[layer];
        const uint64_t bytes = s_.layers[layer].blob_bytes;
        if (peer_for(layer)) r.lane = layer_card_[layer] + 1;
        for (int i = 0; i < k; ++i) {
            if (lk.dropped[i]) continue;
            (lk.dev[i] ? r.main : lk.peer[i] ? r.peer : r.host) += bytes;
        }
    }
    if (warm_layer_ >= 0) note_warm(layer, lk);
    return true;
}

const uint8_t* ExpertTier::WarmPlaces::host_blob(int layer, int e) const {
    // A pinned place no file read is filling: never the mapped pack, whose pages a read would pull into the file cache.
    const int32_t place = tier->ram_idx_[(size_t) layer * tier->n_expert_ + e];
    return place >= 0 && !(tier->ram_busy_[(size_t) place] & Reading) ? tier->ram_place(layer, place, e) : nullptr;
}

bool ExpertTier::open_warm(const WarmSpec& spec, std::string& err) {
    if (warm_ || !spec.router || s_.shared_pool || !pool_ || pool_->workers() < 2 || cover_ <= 0) return true;
    // Off unless asked for (see the header): "gap" reads what a gap holds, a number that many experts in every job.
    const char* v = std::getenv("BASALT_TIER_WARM");
    if (!v || !*v) return true;
    // a job scores a window's rows and reads the likeliest first, at most the experts the widest window can route
    const int most = std::min(n_expert_, s_.top_k * kMaxRows);
    if (std::strcmp(v, "gap") != 0) {
        warm_forced_ = std::clamp(std::atoi(v), 0, most);
        if (warm_forced_ == 0) return true;
    }
    auto w = std::make_unique<CpuWarm>();
    if (!w->open(n_layers_, n_expert_, s_.n_embd, s_.top_k, kMaxRows, most, pool_->workers())) return true;
    std::vector<uint8_t> rows((size_t) n_expert_ * (size_t) s_.n_embd * (spec.f32 ? 4 : 2));
    if (spec.bias) w->bias.assign((size_t) n_layers_ * n_expert_, 0.0f);
    for (int l = 0; l < n_layers_; ++l) {
        if (!s_.layers[(size_t) l].blob_bytes) continue;
        if (!spec.router(l, rows.data(), err)) return false;
        w->set_router(l, rows.data(), spec.f32);
        w->set_layer(l, s_.layers[(size_t) l].blob_bytes, fmt_[(size_t) l].down_off);
        if (const float* b = spec.bias ? spec.bias(l) : nullptr) std::copy_n(b, n_expert_, w->bias.begin() + (size_t) l * n_expert_);
    }
    w->gate = spec.gate;
    warm_places_.tier = this;
    w->src = &warm_places_;
    warm_ = std::move(w);
    const std::string each = warm_forced_ > 0 ? std::to_string(warm_forced_) + " in every gap" : "as many as a gap holds";
    basalt::log::info(s_.area.c_str(), "the CPU pool warms the likeliest next-layer experts between layers, %s (%.1f MiB of router codes)",
                      each.c_str(), (double) (warm_->rq.size() + warm_->rs.size() * sizeof(float)) / 1048576.0);
    return true;
}

void ExpertTier::warm_start(int layer, const float* x, int rows) {
    if (!warm_ || cpu_batch_active_ || rows <= 0 || layer < 0 || layer >= n_layers_ || !s_.layers[(size_t) layer].blob_bytes) return;
    warm_stop();
    warm_layer_ = layer;
    warm_rows_ = std::min(rows, kMaxRows);
    warm_ran_ = false;
    warm_t0_ = std::chrono::steady_clock::now();
    // The experts the gap holds behind the ranking. A window width that has shown no ranking yet runs one job with one
    // expert to show it; the gap is timed at the lookup whether a job runs or not.
    int blobs = warm_forced_ > 0 ? warm_forced_ : 1;
    if (warm_forced_ == 0 && warm_rank_ms_[warm_rows_] > 0.0f) {
        const plan::PoolPrice price = cpu_price();
        const double pass = price.measured() ? price.pass_ms((double) s_.layers[(size_t) layer].blob_bytes) : 0.0;
        const double left = (double) warm_gap_ms_[warm_rows_] - (double) warm_rank_ms_[warm_rows_];
        blobs = pass > 0.0 && left > 0.0 ? (int) std::min<double>((double) warm_->blobs.size(), std::floor(left / pass)) : 0;
    }
    if (blobs <= 0) return;
    warm_->max_blobs = blobs;
    warm_->arm_rows(layer, x, rows);
    pool_->idle_start(&CpuWarm::job, warm_.get());
    warm_live_ = warm_ran_ = true;
}

void ExpertTier::warm_stop() {
    if (!warm_live_) return;
    warm_live_ = false;
    pool_->idle_stop();
}

// A layer's lookup behind its warm-up (stopped): how far the job got and which of the experts it read the lookup
// left to the CPU, for the report.
void ExpertTier::note_warm(int layer, const Lookup& lk) {
    const bool mine = warm_layer_ == layer;
    warm_layer_ = -1;
    if (!mine) return;
    const auto ew = [](float& mean, double ms) { mean = mean > 0.0f ? 0.5f * (mean + (float) ms) : (float) ms; };
    ew(warm_gap_ms_[warm_rows_], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - warm_t0_).count());
    ++warm_gaps_;
    if (!warm_ran_) return;
    ++warm_jobs_;
    int misses = 0;
    for (int i = 0; i < lk.k; ++i) misses += lk.host[i] != nullptr && !lk.reading[i] && !lk.dropped[i];
    warm_cpu_ += misses;
    if (warm_->ready.load(std::memory_order_acquire) == 0) return;   // stopped before it ranked
    ++warm_ranked_;
    ew(warm_rank_ms_[warm_rows_], (double) (warm_->ranked_ns.load(std::memory_order_relaxed) - warm_->armed_ns) / 1e6);
    warm_read_ += warm_->n_blobs;
    for (int b = 0; b < warm_->n_blobs; ++b)
        for (int i = 0; i < lk.k; ++i)
            if (lk.experts[i] == warm_->picked[(size_t) b] && lk.host[i] != nullptr && !lk.reading[i] && !lk.dropped[i]) {
                ++warm_used_;
                break;
            }
    for (int i = 0; i < lk.k; ++i) {
        if (lk.host[i] == nullptr || lk.reading[i] || lk.dropped[i]) continue;
        for (int b = 0; b < warm_->n_blobs; ++b)
            if (lk.experts[i] == warm_->picked[(size_t) b]) {
                ++warm_covered_;
                break;
            }
    }
}

std::vector<ExpertTier::CardSlots> ExpertTier::slots_by_card() const {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    std::vector<CardSlots> out{{dev, slots(), (uint64_t) (cache_.mapped_bytes() + ext_.mapped_bytes()) + row_bytes_}};
    for (const auto& p : peers_)
        if (p) out.push_back({p->device(), p->cache().slots(), (uint64_t) p->cache().mapped_bytes()});
    return out;
}

uint64_t ExpertTier::ram_bytes() const {
    uint64_t n = 0;
    for (const auto& a : ram_allocations_) n += a.bytes();
    return n;
}

int64_t ExpertTier::gpu_slots() const {
    int64_t n = slots();
    for (const auto& p : peers_)
        if (p) n += p->cache().slots();
    return n;
}

void ExpertTier::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    if (!map_.is_open()) map_.open(n_layers_, n_expert_);
    total = map_.total();
    homes.clear();
    for (const int32_t p : map_.pairs()) {
        const Source s = locate(p / n_expert_, p % n_expert_);
        homes.push_back((uint8_t) (s.dev ? ExpertHome::Vram : s.peer ? ExpertHome::Peer : s.pinned ? ExpertHome::Ram : ExpertHome::File));
    }
    map_.take(routed);
}

ExpertTier::Source ExpertTier::locate(int layer, int e) const {
    Source r;
    const int32_t s = res_[(size_t) layer * n_expert_ + e];
    if (s >= 0) {
        r.dev = slot_ptr(s);
        return r;
    }
    if (peer_for(layer)) r.peer = peer_for(layer)->slot_ptr(layer, e);
    if (!r.peer && pinned(layer, e)) r.pinned = blob_of(layer, e);
    return r;
}

const uint8_t* ExpertTier::host_blob(int layer, int e) const {
    if (pinned(layer, e) || file_.data()) return blob_of(layer, e);
    return nullptr;
}

bool ExpertTier::all_on_main() const {
    if (n_layers_ <= 0 || n_expert_ <= 0 || !pending_.empty() || !queue_.empty()) return false;
    const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
    if (slots() < (int64_t) total || res_.size() < total) return false;
    for (size_t i = 0; i < total; ++i)
        if (res_[i] < 0) return false;
    return true;
}

void ExpertTier::start_cpu(int layer, const float* x, const Lookup& lk, float* rows, bool reading, bool* activation_ready) {
    const kernels::cpu::NativeFmt& f = fmt_[(size_t) layer];
    int n = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
        cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
        cpu_jobs_[n].blob = lk.host[i];
        cpu_jobs_[n].nt = 1;
        cpu_jobs_[n].nact[0] = act_;
        cpu_jobs_[n].out[0] = rows + (size_t) i * (size_t) s_.n_embd;
        ++n;
    }
    cpu_jobs_n_ = n;
    if (!n) {
        cpu_batch_active_ = false;
        return;
    }
    if (activation_ready != nullptr && *activation_ready) {
        ++reused_activations_;   // the earlier call of this layer and token left it in act_
    } else {
        kernels::cpu::native_quant_act(f, x, act_);
        if (activation_ready != nullptr) *activation_ready = true;
    }
    std::fill_n(act_done_, kMaxRows, false);
    act_done_[0] = true;
    act_tick_ = tick_;
    count_wave(layer);
    cpu_batch_active_ = pool_->start_split_multi_native(f, cpu_jobs_, n);
    if (cpu_batch_active_) cpu_t0_ = std::chrono::steady_clock::now();
}

void ExpertTier::start_cpu_window(int layer, const float* x, const Lookup& lk, const Use* use, float* rows, bool reading) {
    int start[kMaxK + 1], tok[kMaxK * kMaxWindow], row[kMaxK * kMaxWindow];
    int e = 0;
    for (int i = 0; i < lk.k; ++i) {
        start[i] = e;
        for (int j = 0; j < use[i].nt; ++j, ++e) {
            tok[e] = use[i].tok[j];
            row[e] = use[i].row[j];
        }
    }
    start[lk.k] = e;
    start_cpu_rows(layer, x, lk, start, tok, row, rows, reading);
}

void ExpertTier::start_cpu_rows(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                                float* rows, bool reading) {
    const kernels::cpu::NativeFmt& f = fmt_[(size_t) layer];
    const size_t n_embd = (size_t) s_.n_embd;
    bool* const quantized = act_done_;   // what this share leaves in act_, for the experts that join it as they land
    std::fill_n(quantized, kMaxRows, false);
    act_tick_ = tick_;
    int n = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
        for (int j = start[i]; j < start[i + 1]; ++j) {
            if ((j - start[i]) % kernels::cpu::MAXT == 0) {   // a job takes MAXT rows: the expert's next rows start another
                if (n == kMaxJobs) break;
                cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                cpu_jobs_[n].blob = lk.host[i];
                ++n;
            }
            kernels::cpu::ExpertJobMulti& jb = cpu_jobs_[n - 1];
            const int t = tok[j];
            if (!quantized[t]) {
                kernels::cpu::native_quant_act(f, x + (size_t) t * n_embd, act_ + (size_t) t * act_stride_);
                quantized[t] = true;
            }
            jb.nact[jb.nt] = act_ + (size_t) t * act_stride_;
            jb.out[jb.nt] = rows + (size_t) row[j] * n_embd;
            ++jb.nt;
        }
    }
    cpu_jobs_n_ = n;
    count_wave(layer);
    cpu_batch_active_ = n > 0 && pool_->start_split_multi_native(f, cpu_jobs_, n);
    if (cpu_batch_active_) cpu_t0_ = std::chrono::steady_clock::now();
}

bool ExpertTier::add_feed_jobs(int i) {
    const ReadFeed& fd = feed_;
    const kernels::cpu::NativeFmt& f = fmt_[(size_t) fd.layer];
    const size_t n_embd = (size_t) s_.n_embd;
    const int j0 = fd.start ? fd.start[i] : 0, j1 = fd.start ? fd.start[i + 1] : 1;
    const int jobs = (j1 - j0 + kernels::cpu::MAXT - 1) / kernels::cpu::MAXT;
    if (cpu_jobs_n_ + jobs > kMaxJobs) return false;
    for (int j = j0; j < j1; ++j) {
        if ((j - j0) % kernels::cpu::MAXT == 0) {
            cpu_jobs_[cpu_jobs_n_] = kernels::cpu::ExpertJobMulti{};
            cpu_jobs_[cpu_jobs_n_].blob = fd.lk->host[i];
            ++cpu_jobs_n_;
        }
        kernels::cpu::ExpertJobMulti& jb = cpu_jobs_[cpu_jobs_n_ - 1];
        const int t = fd.start ? fd.tok[j] : 0;
        // A row the running jobs read is in act_ already; one they do not read is written before its jobs are published.
        if (!act_done_[t]) {
            kernels::cpu::native_quant_act(f, fd.x + (size_t) t * n_embd, act_ + (size_t) t * act_stride_);
            act_done_[t] = true;
        }
        jb.nact[jb.nt] = act_ + (size_t) t * act_stride_;
        jb.out[jb.nt] = fd.rows + (size_t) (fd.start ? fd.row[j] : i) * n_embd;
        ++jb.nt;
    }
    return true;
}

int ExpertTier::take_landed() {
    ReadFeed& fd = feed_;
    int keep = 0, taken = 0;
    for (int p = 0; p < fd.n_pending; ++p) {
        const int i = fd.pending[p];
        if (reads_.landed((size_t) read_blob_[i]) && add_feed_jobs(i)) ++taken;
        else fd.pending[keep++] = i;
    }
    fd.n_pending = keep;
    return taken;
}

bool ExpertTier::feed_running() {
    ReadFeed& fd = feed_;
    if (!fd.appendable || fd.n_pending == 0) return false;
    const int first = cpu_jobs_n_, left = fd.n_pending;
    int held[kMaxK];
    std::copy_n(fd.pending, left, held);
    if (take_landed() == 0) return true;
    if (pool_->append_split_multi_native(first, cpu_jobs_n_ - first)) return fd.n_pending > 0;
    // The batch takes no more (its buffers are used up): they wait for a batch of their own.
    cpu_jobs_n_ = first;
    std::copy_n(held, left, fd.pending);
    fd.n_pending = left;
    fd.appendable = false;
    return false;
}

bool ExpertTier::finish_cpu_reads(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                                  float* rows, std::string& err) {
    ReadFeed& fd = feed_;
    fd = ReadFeed{};
    fd.layer = layer;
    fd.x = x;
    fd.lk = &lk;
    fd.start = start;
    fd.tok = tok;
    fd.row = row;
    fd.rows = rows;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || !lk.reading[i]) continue;
        if (read_blob_[i] < 0) continue;   // (every reading entry has its blob; one without would never land)
        fd.pending[fd.n_pending++] = i;
    }
    if (act_tick_ != tick_) {   // no share of this lookup is in act_
        std::fill_n(act_done_, kMaxRows, false);
        act_tick_ = tick_;
    }
    fetch_active_.store(false, std::memory_order_relaxed);   // a layer that waits for the file says nothing about the bus's share
    if (cpu_batch_active_) {   // the others are running: the driver's turn, taking in what lands meanwhile
        cpu_batch_active_ = false;
        fd.appendable = fd.n_pending > 0;
        pool_->finish_split_multi_native(fd.appendable ? &ExpertTier::feed_more : nullptr, this);
    }
    const kernels::cpu::NativeFmt& f = fmt_[(size_t) layer];
    while (fd.n_pending > 0) {
        // Nothing runs: the first of them to land starts a batch, which takes in the next ones as they land. (The
        // reader marks every blob landed when its batch ends, whatever became of it, so the wait ends.)
        cpu_jobs_n_ = 0;
        for (uint32_t spins = 0; take_landed() == 0; ++spins) {
            basalt::platform::cpu_relax();
            if ((spins & 255u) == 255u) std::this_thread::yield();
        }
        if (pool_->start_split_multi_native(f, cpu_jobs_, cpu_jobs_n_)) {
            fd.appendable = fd.n_pending > 0;
            pool_->finish_split_multi_native(fd.appendable ? &ExpertTier::feed_more : nullptr, this);
        }
    }
    return await_reads(err);
}

// A busy decode can spend every wide wave beside a transfer. Measure
// cold weights while the loader is done and the tier is still idle,
// using the same single-row jobs as the serving pool. No pack reads.
void ExpertTier::calibrate_pass() {
    if (!equalize_ || !pool_ || !fetch_scratch_cap_ || !cover_ || s_.cpu_first || s_.admit_uses ||
        s_.diag_tier_frozen || s_.reproducible || background_busy()) return;
    const int workers = pool_->active_workers();
    const int width = std::min(s_.top_k, workers);
    const int need = plan::PoolPrice::min_pass_jobs(workers);
    if (width < need) return;
    std::vector<kernels::cpu::ExpertJobMulti> jobs(width);
    std::vector<float> x(s_.n_embd, 0.25f), out((size_t) width * s_.n_embd);
    bool warmed = false;
    for (int l = 0; l < n_layers_; ++l) {
        const auto& f = fmt_[l];
        if (!f.bytes) continue;
        int n = 0;
        for (int e = 0; e < n_expert_ && n < width; ++e) {
            const auto* src = locate(l, e).pinned;
            if (!src) continue;
            auto& job = jobs[n];
            job.blob = src;
            job.nt = 1;
            job.nact[0] = act_;
            job.out[0] = out.data() + (size_t) n * s_.n_embd;
            ++n;
        }
        if (n < need) continue;
        kernels::cpu::native_quant_act(f, x.data(), act_);
        const auto t0 = std::chrono::steady_clock::now();
        pool_->run_split_multi_native(f, jobs.data(), n);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const int by_rows[] = {0, n};
        if (warmed) cpu_price_.add(ms, (double) f.bytes, by_rows, 0, 0, workers);
        warmed = true;
    }
    if (cpu_price_.pass_waves)
        basalt::log::info(s_.area.c_str(), "tier calibration: %d clean pass waves, %.2f GB/s",
                          cpu_price_.pass_waves, cpu_price_.bytes_per_ms() / 1e6);
}

bool ExpertTier::background_busy() const {
    // Foreground uploads into cache slots are already billed as staged
    // bytes, just like scratch. Only competing transfers spoil a sample.
    return !queue_.empty() || !peer_moves_.empty() || reads_.busy() ||
           std::any_of(pending_.begin(), pending_.end(), [](const Pending& p) { return !p.fetch; });
}

// The share about to be published: its jobs by their rows and its layer's blob, for the pool's price.
void ExpertTier::count_wave(int layer) {
    std::fill(std::begin(wave_jobs_), std::end(wave_jobs_), 0);
    for (int j = 0; j < cpu_jobs_n_; ++j) ++wave_jobs_[cpu_jobs_[j].nt];
    // The joiner cannot inspect the serving thread's queues. Snapshot
    // them here and count submissions made while the workers run.
    wave_epoch_ = dma_epoch_.load(std::memory_order_relaxed);
    wave_background_ = background_busy();
    wave_layer_ = layer;
    wave_blob_bytes_ = (double) s_.layers[(size_t) layer].blob_bytes;
}

// The share just joined, from its publication to its last part: one wave for the pool's price. A file read that was
// writing host memory beside it would be charged to the pool, so such a share is not counted.
void ExpertTier::note_wave() {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpu_t0_).count();
    if (!s_.reproducible && wave_layer_ >= 0 && ledger_.seen.rows)
        ledger_.routed[wave_layer_].pool_ms += ms;
    std::lock_guard<std::mutex> g(price_mu_);
    cpu_price_.add(ms, wave_blob_bytes_, wave_jobs_, wave_link_ms_, wave_staged_, pool_->active_workers(),
                   wave_background_ || wave_epoch_ != dma_epoch_.load(std::memory_order_relaxed));
}

void ExpertTier::finish_cpu() {
    if (cpu_batch_active_) {
        cpu_batch_active_ = false;
        pool_->finish_split_multi_native();
        note_wave();
    }
    if (!fetch_active_.exchange(false, std::memory_order_acquire) || s_.reproducible) return;
    const cudaError_t q = fetch_main_ ? cudaEventQuery(fetch_ev_) : cudaSuccess;   // never a sync: the bus may still be copying
    const bool peer_busy = fetch_peer_ && fetch_peer_->fetch_busy();
    if (q == cudaSuccess || q == cudaErrorNotReady) {
        // the CPU share just joined: either PCIe link still busy says the bus share was too big, both idle says it was small
        const bool bus_busy = (q == cudaErrorNotReady) || peer_busy;
        const int reg = core::policy::bus_regime(window_tokens_.load(std::memory_order_relaxed));
        const float cur = bus_share_[reg].load(std::memory_order_relaxed);
        bus_share_[reg].store(core::policy::update_bus_share(cur, bus_busy), std::memory_order_relaxed);
    }
}

int32_t ExpertTier::oldest_slot(int layer, bool homes_too, uint64_t& best) const {
    int32_t slot = -1;
    best = ~0ull;
    uint16_t best_looks = 0;
    auto scan = [&](int64_t lo, int64_t n, bool is_home) {
        for (int64_t s = lo; s < lo + n; ++s) {
            if (busy_[(size_t) s]) continue;
            const int32_t o = owner_[(size_t) s];
            const uint64_t st = o < 0 ? 0 : stamp_[o];
            if (!looks_.empty()) {   // by use: an empty slot first, and an expert this very lookup uses stays
                if (o >= 0 && st == tick_) continue;
                const uint16_t lk =
                    o < 0 ? 0
                          : (uint16_t) std::min<int64_t>(UINT16_MAX, (int64_t) looks_[o] +
                                                           (is_home ? home_guard_ : 0));
                if (slot < 0 || (o < 0 && owner_[slot] >= 0) ||
                    (owner_[slot] >= 0 && core::policy::yields_before(lk, st, best_looks, best))) {
                    best = st;
                    best_looks = lk;
                    slot = (int32_t) s;
                }
                continue;
            }
            if (st < best) {
                best = st;
                slot = (int32_t) s;
            }
        }
    };
    if (homes_.main == 0 || (homes_too && spare_index(layer) >= 0))
        scan(base_lo_[(size_t) layer], live_n(layer), homes_.main > 0);
    if (ext_per_layer_) scan(base_slots() + (int64_t) layer * ext_per_layer_, ext_per_layer_, false);
    for (size_t r = 0; r < rows_.size(); ++r)
        if (layer < rows_[r]->layers) scan(row_first_[r] + layer, 1, false);
    if (slot < 0 && !looks_.empty()) best = tick_;
    return slot;
}

bool ExpertTier::queue_peer(int in, int out, int slot) {
    const int layer = in / n_expert_, old = out / n_expert_;
    auto* peer = peer_for(layer);
    if (!peer || peer_for(old) != peer || slot < 0 || peer->residency()[out] != slot) return false;
    const int c = layer_card_[layer];
    const int width = (int) peer_owner_[blocks_.lo[c]].size();
    const int physical = blocks_.lo[c] + slot / width;
    const uint64_t bytes = s_.layers[layer].blob_bytes;
    const int from = ram_idx_[in];
    if (from < 0 || ram_busy_[from] || seeding_[in] || bytes != s_.layers[physical].blob_bytes) return false;
    const bool copy = ram_idx_[out] >= 0;
    const int spare = copy ? -1 : spare_index(old);
    if (!copy && spare < 0) return false;
    const int place = copy ? -1 : std::exchange(spare_[spare], -1);
    uint8_t* to = copy ? nullptr : ram_place(old, place, out % n_expert_);
    if (!copy) ram_busy_[place] |= Moving;
    ram_busy_[from] |= Moving;
    peer_moves_.push_back({layer, in, out, slot, place, to, blob_of(layer, in % n_expert_), bytes});
    if (copy) {
        auto& m = peer_moves_.back();
        m.out_off = bytes;
        m.copy = m.retired = true;
        peer->admit(old, out % n_expert_, -1);
    }
    peer_owner_[physical][slot % width] = in;
    dma_epoch_.fetch_add(1, std::memory_order_relaxed);
    ++peer_promoted_;
    ++promoted_;
    return true;
}

int32_t ExpertTier::claim(int layer, int e, const uint8_t* src, cudaStream_t stream, bool homes_too, bool whole, bool later, int32_t target) {
    const int from = ram_idx_[(size_t) layer * n_expert_ + e];
    if (from < 0 || seeding_[(size_t) layer * n_expert_ + e] || (ram_busy_[from] & (Moving | Reading))) return -1;
    if (claim_cap_ > 0 && claims_ >= claim_cap_) {
        ++dropped_;
        return -1;
    }
    uint64_t best = ~0ull;
    const int32_t slot = target >= 0 ? target : oldest_slot(layer, homes_too, best);
    if (slot < 0 || busy_[slot] || best == tick_) return -1;
    const int physical = slot_layer(slot);
    if (!mapped(slot, physical) || s_.layers[physical].blob_bytes != s_.layers[layer].blob_bytes) return -1;
    const int32_t o = owner_[slot];
    // An evicted copy can fall through to its immutable pack. Only
    // an actual exchange of exclusive homes needs the return transfer.
    const bool home = o >= 0 && ram_idx_[o] < 0 && !reads_.is_open();
    const int spare = home ? spare_index(o / n_expert_) : -1;
    if (home && (!homes_too || spare < 0)) return -1;   // every slot is in use by this very lookup
    if (free_events_.empty()) {
        cudaEvent_t in = nullptr, out = nullptr;
        if (cudaEventCreateWithFlags(&in, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&out, cudaEventDisableTiming) != cudaSuccess) {
            if (in) cudaEventDestroy(in);
            (void) cudaGetLastError();
            ++dropped_;
            return -1;
        }
        free_events_.push_back((int) events_.size());
        events_.push_back(in);
        out_events_.push_back(out);
    }
    // Reserving a copy slot does not invalidate its current bytes.
    // Exclusive homes still need the old ID hidden before the return.
    if (o >= 0 && (!later || home)) set_res(o, -1);
    owner_[(size_t) slot] = layer * n_expert_ + e;
    busy_[(size_t) slot] = 1;
    stamp_[(size_t) layer * n_expert_ + e] = tick_;
    const uint64_t bytes = s_.layers[(size_t) layer].blob_bytes;
    uint8_t* dst = const_cast<uint8_t*>(slot_ptr(slot));
    int32_t place = -1;
    const uint64_t piece = whole ? bytes : core::policy::kPieceBytes;
    const auto pieces = [&](uint8_t* to, const uint8_t* from, cudaMemcpyKind kind) {
        for (uint64_t off = 0; off < bytes; off += piece)
            cudaMemcpyAsync(to + off, from + off, std::min(piece, bytes - off), kind, stream);
    };
    if (home) {   // the home's bytes first: the stream keeps the order
        place = std::exchange(spare_[spare], -1);
    }
    ram_busy_[from] |= Moving;
    if (home) ram_busy_[place] |= Moving;
    const int ev = free_events_.back();
    free_events_.pop_back();
    ++promoted_;
    ++claims_;
    uint8_t* home_to = home ? ram_place(o / n_expert_, place, o % n_expert_) : nullptr;
    dma_epoch_.fetch_add(1, std::memory_order_relaxed);
    if (later) {
        Queued q{{layer, e, slot, ev, home ? o : -1, place, home ? -1 : o}, dst, src, home_to, bytes};
        queue_.push_back(q);
        return slot;
    }
    if (home) pieces(home_to, dst, cudaMemcpyDeviceToHost);
    pieces(dst, src, cudaMemcpyHostToDevice);
    cudaEventRecord(events_[(size_t) ev], stream);
    pending_.push_back({layer, e, slot, ev, home ? o : -1, place, home ? -1 : o, stream == fetch_stream_});
    return slot;
}

void ExpertTier::mark_gap(cudaStream_t main) {
    bool left = !queue_.empty();
    for (const PeerMove& m : peer_moves_) left = left || m.in_off < m.bytes;
    if (head_recorded_) {
        float elapsed = 0;
        if (cudaEventQuery(head_ev_) == cudaSuccess &&
            cudaEventElapsedTime(&elapsed, gap_ev_, head_ev_) == cudaSuccess) head_ms_ += elapsed;
        head_recorded_ = false;
    }
    const bool measure = !s_.reproducible && !s_.admit_uses && !s_.diag_tier_frozen && !prompting_ && cover_;
    const bool recorded = (left || measure) && cudaEventRecord(gap_ev_, main) == cudaSuccess;
    gap_marked_ = left && recorded;
    gap_started_ = measure && recorded;
    gap_stream_ = main;
}

void ExpertTier::issue_peer(int layer, int pieces, bool settle) {
    const uint64_t P = policy::kPieceBytes;
    for (auto& m : peer_moves_) {
        const auto& r = rates_[m.layer];
        const bool flush = settle || pieces == kAllPieces || m.layer == layer;
        if (!flush && pieces <= 0) continue;
        // A normal gap on the main link allows proportionally fewer peer bytes.
        const uint64_t budget = flush ? m.bytes : (uint64_t) std::ceil(pieces * P * (r.link1 / r.link0));
        auto* p = peer_for(m.layer);
        if (m.out_off < m.bytes) {
            const uint64_t n = std::min(budget, m.bytes - m.out_off);
            p->slot_out(m.slot, m.to, m.out_off, n);
            m.out_off += n;
            if (m.out_off == m.bytes) m.out_mark = p->mark_in();
            if (!flush) break;
        }
        if ((m.retired || settle) && m.in_off < m.bytes) {
            const uint64_t n = std::min(budget, m.bytes - m.in_off);
            p->slot_in(m.slot, m.from, m.in_off, n);
            m.in_off += n;
            if (m.in_off == m.bytes) m.in_mark = p->mark_in();
            if (!flush) break;
        }
    }
}

void ExpertTier::issue(int layer, int pieces, bool flush_layer) {
    const bool exchange = !reads_.is_open() && homes_.main > 0;
    if (gap_marked_) {
        if (!queue_.empty()) cudaStreamWaitEvent(copy_stream_, gap_ev_, 0);
        if (exchange) cudaStreamWaitEvent(out_stream_, gap_ev_, 0);
        for (size_t c = 0; c < peers_.size(); ++c)   // every card with work queued waits for the gap (an event of any card is legal)
            for (const PeerMove& m : peer_moves_)
                if (layer_card_[(size_t) m.layer] == (int) c) {
                    peers_[c]->copies_after(gap_ev_);
                    break;
                }
    }
    gap_marked_ = false;
    // the second card's own bus: what one head leaves it (the rest at the window's end)
    if (!peer_moves_.empty()) issue_peer(layer, pieces);
    if (queue_.empty() || (!exchange && !flush_layer && pieces <= 0)) return;
    using Clock = std::chrono::steady_clock;
    const auto start = s_.reproducible ? Clock::time_point{} : Clock::now();
    const size_t before = pending_.size();
    const uint64_t P = core::policy::kPieceBytes;
    if (layer < 0 && pieces > 1 && pieces != kAllPieces && previous_head_ms_ > 0 && !exchange) {
        // Keep a gap's worth of pieces ahead of a latency-critical fetch.
        const double room = previous_head_ms_ * prices_.lanes.front().bytes_ms / (n_layers_ * P);
        pieces = (int) std::clamp(room, 1., (double) pieces);
    }
    // A copy engine takes copies in the order they were queued, whatever their stream: a copy queued later (a layer's
    // bus fetch, a window's rows, the drafter's result) would wait for every piece queued before it. A small operation
    // between two pieces lets it go first, after one piece at most. The home's bytes go out on a stream of their own, so
    // the pieces in do not wait for them, nor they for the copies in.
    const auto out = [&](Queued& q) {   // the home q replaces, out to RAM, and the event behind it
        if (!q.home_to || q.home_off >= q.bytes) return;
        cudaMemcpyAsync(q.home_to + q.home_off, q.dst + q.home_off, q.bytes - q.home_off, cudaMemcpyDeviceToHost, out_stream_);
        cudaMemsetAsync(q.dst + q.home_off, 0, 4, out_stream_);   // out already; the pieces in overwrite it
        q.home_off = q.bytes;
        cudaEventRecord(out_events_[(size_t) q.p.event], out_stream_);
    };
    // One copy per run of a promotion's pieces, so the bytes reach the slot in the same order and the same total, in one
    // transfer: a whole 12.58 MB expert goes over the bus faster than thirteen 1 MB pieces, and each piece was a call
    // and a 4-byte memset of its own. `budget` is the pieces this call may issue (the window's gap or all of them).
    const auto drain = [&](Queued& q, int budget) {
        if (q.off >= q.bytes || budget <= 0) return 0;
        if (q.home_to && q.off == 0) {
            out(q);
            cudaStreamWaitEvent(copy_stream_, out_events_[(size_t) q.p.event], 0);
        }
        const uint64_t left = q.bytes - q.off;
        const int n = (int) std::min<uint64_t>((left + P - 1) / P, (uint64_t) budget);
        const uint64_t len = std::min<uint64_t>((uint64_t) n * P, left);
        if (q.off == 0) {
            if (q.p.old >= 0 && res_[q.p.old] == q.p.slot) set_res(q.p.old, -1);
            cudaMemsetAsync(q.dst, 0, 4, copy_stream_);   // the copy overwrites it
        }
        cudaMemcpyAsync(q.dst + q.off, q.src + q.off, len, cudaMemcpyHostToDevice, copy_stream_);
        q.off += len;
        if (q.off >= q.bytes) {
            cudaEventRecord(events_[(size_t) q.p.event], copy_stream_);
            pending_.push_back(q.p);
        }
        return n;
    };
    // Ordinary copies advance only on the gap budget. An exclusive
    // exchange needs a fence before either endpoint is looked up.
    for (Queued& q : queue_)
        if ((flush_layer && q.fence_layer(n_expert_) == layer) ||
            (q.p.out >= 0 && (q.p.layer == layer || q.p.out / n_expert_ == layer)))
            drain(q, std::numeric_limits<int>::max());
    for (size_t i = 0; i < queue_.size() && pieces > 0; ++i) {
        if (queue_[i].off < queue_[i].bytes)   // the next home goes out while this promotion comes in
            for (size_t j = i + 1; j < queue_.size(); ++j)
                if (queue_[j].home_to && queue_[j].off == 0) {
                    out(queue_[j]);
                    break;
                }
        pieces -= drain(queue_[i], pieces);
    }
    queue_.erase(std::remove_if(queue_.begin(), queue_.end(), [](const Queued& q) { return q.off >= q.bytes; }), queue_.end());
    if (exchange) (void) cudaStreamQuery(out_stream_);
    (void) cudaStreamQuery(copy_stream_);
    if (!s_.reproducible) {
        submit_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        refill_moves_ += pending_.size() - before;
        if (queue_.empty() && refill_moves_) {
            auto& launch = prices_.lanes.front().launch_ms;
            const double cost = submit_ms_ / refill_moves_;
            launch = launch > 0 ? (launch + cost) / 2 : cost;
            submit_ms_ = 0;
            refill_moves_ = 0;
        }
    }
}

void ExpertTier::issue_after(int layer, cudaEvent_t ev) {
    bool main = false, far = false;
    for (const Queued& q : queue_) main = main || q.fence_layer(n_expert_) == layer || (q.p.out >= 0 && q.p.out / n_expert_ == layer);
    for (const PeerMove& m : peer_moves_) far = far || (m.layer == layer && m.in_off < m.bytes);
    if (!main && !far) return;
    cudaStreamWaitEvent(copy_stream_, ev, 0);
    cudaStreamWaitEvent(out_stream_, ev, 0);
    if (far) peer_for(layer)->copies_after(ev);
    gap_marked_ = false;
    if (far) issue_peer(layer, 0);
    if (!main) return;
    issue(layer, 0, true);
}

void ExpertTier::pump(int layer, int pieces) {
    issue(layer, pieces);
    if (layer >= 0) land(layer);
}

int ExpertTier::fetch(int layer, Lookup& lk, const Use* use, int width) {
    return fetch_impl(layer, lk, use, nullptr, width, nullptr);
}

int ExpertTier::fetch_rows(int layer, Lookup& lk, const int* start, int width, const int* tok) {
    return fetch_impl(layer, lk, nullptr, start, width, tok);
}

int ExpertTier::fetch_impl(int layer, Lookup& lk, const Use* use, const int* start, int width, const int* tok) {
    count_routes(layer, lk, use, start, tok);
    fetch_active_.store(false, std::memory_order_relaxed);   // an early return leaves no stale fetch for finish_cpu to observe
    fetch_scratch_used_ = false;
    retire_fetches();
    if (s_.diag_tier_frozen) return 0;
    const bool use_scratch = fetch_scratch_ != nullptr && fetch_scratch_cap_ > 0;
    int np = 0, nf = 0;
    // A fetch already paid for on the main link can also fill a
    // vacancy or replace a colder copy backed by pinned memory.
    const auto eligible = [&](int i) {
        // read_misses assigns the RAM index before the file read lands. Neither link may read that slot.
        return !lk.dropped[i] && !lk.reading[i] && pinned(layer, lk.experts[i]) &&
               (use_scratch || lk.again[i]);
    };
    for (int i = 0; i < lk.k; ++i)
        if (!lk.dev[i] && !lk.peer[i] && !lk.dropped[i]) ++(eligible(i) ? np : nf);
    // Learn the PCIe-bus vs. CPU split dynamically in both single-link (one/split) and dual-link (peer) modes so the
    // machine's real PCIe bandwidth(s) and CPU memory throughput stay balanced across narrow and wide windows.
    // A forced probe on every small group can keep a slow link on the critical path even at the lowest share.
    // With a file tier, use the read latency to cover probes, or sample when the window has no transfer yet.
    const bool probe = !reads_.is_open() || reads_.busy() || !window_fetched_;
    // An explicit cpu_first floor overrides the adaptive split.
    int left = s_.cpu_first > 0
                   ? core::policy::bus_count(np, nf, s_.cpu_first)
                   : core::policy::adaptive_bus_count(
                         np, nf,
                         bus_share_[core::policy::bus_regime(window_tokens_.load(std::memory_order_relaxed))].load(
                             std::memory_order_relaxed), probe);
    // A second card fetches a link-weighted share of the bus's misses over its own link into a scratch slot and computes
    // them there (half on symmetric links; proportionally less/more on asymmetric PCIe topologies). Their main card slots
    // are claimed all the same (when they earn one), filled behind the window's work as a promotion is.
    core::PeerExperts* pc = peer_for(layer);   // this layer's second card: it computes the experts it fetches
    const double link0 = (size_t) layer < rates_.size() ? rates_[(size_t) layer].link0 : 1.0;
    const double link1 = (size_t) layer < rates_.size() ? rates_[(size_t) layer].link1 : 1.0;
    int far = pc ? std::min(core::policy::adaptive_peer_bus_count(left, link0, link1), pc->scratch_free()) : 0;
    const uint64_t bytes = s_.layers[(size_t) layer].blob_bytes;
    // Pick eligible RAM misses to fetch over PCIe. BASALT_FETCH_BY_ROWS controls how per-expert token counts prioritize
    // fetches: "off" disables sorting; "all" always sorts by token count when partial or peer-assisted (#802); "spec" or
    // unset keeps our width-gated fetch_by_rows logic when width >= 0 and falls back to #802 sorting otherwise.
    // Tie-break repeat misses ahead of one-off misses.
    static const int mode = [] {
        const char* e = std::getenv("BASALT_FETCH_BY_ROWS");
        if (!e) return -1;
        if (std::strcmp(e, "all") == 0) return 1;
        if (std::strcmp(e, "spec") == 0) return 2;
        if (std::strcmp(e, "off") == 0) return 0;
        return -1;
    }();
    int order[kMaxK];
    int n_ord = 0;
    for (int i = lk.k - 1; i >= 0; --i) {
        if (lk.dev[i] || lk.peer[i] || !eligible(i)) continue;   // pinned sources only
        order[n_ord++] = i;
    }
    const bool has_rows = use != nullptr || start != nullptr;
    const bool retain = use_scratch && !s_.admit_uses && !s_.reproducible && !prompting_ &&
                        !homes_.file && !homes_.main && !migration_.forecast.hit.empty();
    const auto by_rows_first = [&](int a, int b) {
        const int na = use ? use[a].nt : start ? start[a + 1] - start[a] : 1;
        const int nb = use ? use[b].nt : start ? start[b + 1] - start[b] : 1;
        if (na != nb) return na > nb;
        if (lk.again[a] != lk.again[b]) return lk.again[a] && !lk.again[b];
        if (retain && !s_.fetch_by_rows && !looks_.empty()) {
            const int first = layer * n_expert_;
            const auto x = looks_[first + lk.experts[a]], y = looks_[first + lk.experts[b]];
            if (x != y) return x > y;
        }
        if (use) {
            const int ta = use[a].nt > 0 ? use[a].tok[0] : kMaxRows;
            const int tb = use[b].nt > 0 ? use[b].tok[0] : kMaxRows;
            return ta < tb;
        }
        if (start && tok) {
            const int ta = na > 0 ? tok[start[a]] : kMaxRows;
            const int tb = nb > 0 ? tok[start[b]] : kMaxRows;
            return ta < tb;
        }
        return false;
    };
    if (mode == 1) {
        if (n_ord > 1 && (has_rows || use_scratch)) std::stable_sort(order, order + n_ord, by_rows_first);
    } else if (mode != 0) {
        if (s_.fetch_by_rows != 0 && width >= 0) {
            const int bit = std::min(width, kMaxWindow);
            if (has_rows && width <= kMaxRows && (s_.fetch_by_rows >> bit & 1u) && !pc && left > 0 && left < n_ord) {
                std::stable_sort(order, order + n_ord, by_rows_first);
                ++fetches_by_rows_[width];
            }
        } else if (n_ord > 1 && (has_rows || use_scratch)) {
            std::stable_sort(order, order + n_ord, by_rows_first);
        }
    }
    const auto earns_slot = [&](int i) -> bool {
        if (!s_.admit_uses || !lk.again[i]) return false;
        if (s_.admit_margin > 0 && !looks_.empty()) {
            uint64_t best = 0;
            const int32_t vs = oldest_slot(layer, /*homes_too=*/false, best);
            if (vs < 0 || best == tick_) return false;
            const int32_t vo = owner_[(size_t) vs];
            const int lv = vo >= 0 ? looks_[vo] : 0;
            if ((int) looks_[(size_t) layer * n_expert_ + lk.experts[i]] < lv + s_.admit_margin) return false;
        }
        return true;
    };
    // Where the bus stages into scratch every pinned miss can cross a link, so the layer's misses are shared out by
    // what each producer takes for them: the main card's link and the second card's by the blobs they carry and the
    // rows that come back, the pool by its measured passes and rows, the file reads still out as a stream beside them.
    // The experts with the most rows go to the cards (one copy, many rows), the split is the one whose last producer
    // finishes first. Until the pool has shown a wave, and with an explicit CPU floor, the learned share of the count
    // above decides.
    bool equalized = equalize_ && use_scratch && s_.cpu_first == 0 && n_ord > 0 && link0 > 0;
    uint8_t to[kMaxK];   // [index in order] 0 the pool, 1 the main card's link, 2 the second card's
    if (equalized) {
        const plan::PoolPrice price = planning_price();
        const auto rows_of = [&](int i) { return use ? use[i].nt : start ? start[i + 1] - start[i] : 1; };
        // Probing the bus on every full wave would leave only single
        // jobs to price memory. Let the pool run a clean pass first.
        if (!price.pass.units && !s_.reproducible && !s_.admit_uses && pool_ && !nf &&
            n_ord >= plan::PoolPrice::min_pass_jobs(pool_->active_workers()) && !background_busy() &&
            std::all_of(order, order + n_ord, [&](int i) { return rows_of(i) == 1; })) return 0;
        equalized = price.measured();
        if (equalized) {
            plan::DecodeMisses m;
            for (int i = 0; i < lk.k; ++i) {
                if (lk.dropped[i]) continue;
                if (lk.dev[i]) {
                    ++m.hit_blobs;
                    m.hit_rows += rows_of(i);
                } else if (lk.peer[i]) {
                    m.peer_rows += rows_of(i);
                } else if (lk.reading[i]) {
                    m.reading_bytes += (double) bytes;
                }
            }
            m.blob_bytes = (double) bytes;
            m.link0 = link0;
            m.link1 = pc ? link1 : 0.0;
            m.memory0 = memory0_;
            m.main_room = fetch_scratch_cap_;
            m.peer_room = pc ? pc->scratch_free() : 0;
            m.row_bytes = 4.0 * (double) s_.n_embd;
            m.disk = reads_.is_open() ? file_bytes_per_second() : 0.0;
            m.job_rows = kernels::cpu::MAXT;
            split_rows_.resize((size_t) n_ord);
            for (int idx = 0; idx < n_ord; ++idx) split_rows_[(size_t) idx] = std::max(1, rows_of(order[idx]));
            plan::MultiBusEqualizer::Peer peer_in;
            const auto& split = split_.solve(plan::decode_window(m, price, split_rows_, split_pool_ms_, peer_in), split_rows_);
            equalized = split.feasible();
            for (int idx = 0; equalized && idx < n_ord; ++idx) {
                const auto owner = split.assignment[(size_t) idx].owner;
                to[idx] = owner == plan::MultiBusEqualizer::Owner::MainFetch ? 1
                          : owner == plan::MultiBusEqualizer::Owner::PeerFetch ? 2 : 0;
                ++(to[idx] == 1 ? split_main_ : to[idx] == 2 ? split_peer_ : split_cpu_);
            }
            split_layers_ += equalized;
        }
    }
    int started = 0;
    int far_started = 0;
    int scratch_used = 0;
    bool waited_scratch = false;
    for (int idx = 0; idx < n_ord && (equalized || left > 0); ++idx) {
        const int i = order[idx];
        if (equalized && to[idx] == 0) continue;
        --left;
        const bool to_peer = equalized ? to[idx] == 2 : far > 0;
        const bool admit = earns_slot(i);
        if (!admit && !use_scratch) continue;
        if (to_peer) {
            if (admit) {
                const int32_t slot = claim(layer, lk.experts[i], lk.host[i], copy_stream_, false, false, /*later=*/true);
                if (slot < 0 && !use_scratch) continue;
            }
            lk.peer[i] = pc->fetch(lk.experts[i], lk.host[i], bytes);
            if (!lk.peer[i]) continue;
            const int place = ram_idx_[(size_t) layer * n_expert_ + lk.experts[i]];
            ram_busy_[place] |= PeerFetch;
            fetching_.push_back({place, pc});
            --far;
            ++far_started;
        } else {
            int32_t slot = -1;
            if (admit) slot = claim(layer, lk.experts[i], lk.host[i], fetch_stream_, false, /*whole=*/true);
            else if (!s_.admit_uses && !vacancies_.empty()) {
                auto it = vacancies_.find(bytes);
                if (it != vacancies_.end()) {
                    auto& free = it->second;
                    while (!free.empty()) {
                        const int s = free.back();
                        if (s < (int) owner_.size() && owner_[s] < 0 && mapped(s, slot_layer(s))) {
                            slot = claim(layer, lk.experts[i], lk.host[i], fetch_stream_, false, true, false, s);
                            if (slot < 0) break;
                        }
                        free.pop_back();
                        if (slot >= 0) break;
                    }
                    if (free.empty()) vacancies_.erase(it);
                }
            }
            // Keep a useful foreground upload instead of staging and
            // buying the same bytes again at the next placement. Never
            // replace a copy used by this window or a reserved slot.
            if (slot < 0 && retain) {
                const int in = layer * n_expert_ + lk.experts[i];
                uint64_t stamp;
                const int target = oldest_slot(layer, false, stamp);
                const int old = target < 0 ? -1 : owner_[target];
                if (old >= 0 && stamp <= window_tick_ && ram_idx_[old] >= 0 &&
                    ((!looks_.empty() && looks_[in] > looks_[old]) || demand_score(in) > demand_score(old)))
                    slot = claim(layer, lk.experts[i], lk.host[i], fetch_stream_, false, true, false, target);
            }
            if (slot >= 0) {
                ++retained_fetches_;
                lk.dev[i] = slot_ptr(slot);
                lk.host[i] = nullptr;
                ++started;
            } else if (use_scratch && scratch_used < fetch_scratch_cap_) {
                if (!waited_scratch && fetch_scratch_released_) {
                    cudaStreamWaitEvent(fetch_stream_, fetch_done_ev_, 0);
                    fetch_scratch_released_ = false;
                    waited_scratch = true;
                }
                uint8_t* dst = fetch_scratch_ + (size_t) scratch_used * fetch_scratch_stride_;
                cudaMemcpyAsync(dst, lk.host[i], bytes, cudaMemcpyHostToDevice, fetch_stream_);
                const int place = ram_idx_[(size_t) layer * n_expert_ + lk.experts[i]];
                ram_busy_[place] |= MainFetch;
                fetching_.push_back({place, nullptr});
                ++scratch_used;
                lk.dev[i] = dst;
                lk.host[i] = nullptr;
                ++started;
            } else {
                continue;
            }
        }
        lk.fetched[i] = true;
        --cpu_;
        ++fetched_;
    }
    if (ledger_.seen.rows) {
        auto& r = ledger_.routed[layer];
        r.host -= (started + far_started) * bytes;
        r.staged += started * bytes;
        r.peer_fetch += far_started * bytes;
    }
    fetch_scratch_used_ = scratch_used > 0;
    if (started) {
        cudaEventRecord(fetch_ev_, fetch_stream_);
        (void) cudaStreamQuery(fetch_stream_);   // submit the copies now: the driver can hold queued work until a query
        cudaStreamWaitEvent(copy_stream_, fetch_ev_, 0);   // keep background promotions behind this layer's critical-path fetch
    }
    // What the pool's share runs beside: the main link's copies, else the second card's.
    wave_staged_ = started > 0 ? started : far_started;
    const double wave_link = started > 0 ? link0 : link1;
    wave_link_ms_ = wave_staged_ > 0 && wave_link > 0 ? (double) wave_staged_ * (double) bytes * 1e3 / wave_link : 0.0;
    if (started > 0 || far_started > 0) {
        window_fetched_ = true;
        fetch_main_ = started > 0;
        fetch_peer_ = far_started > 0 ? pc : nullptr;
        fetch_active_.store(true, std::memory_order_release);   // finish_cpu weighs the fetch event(s) against the CPU share
    }
    return started;
}

void ExpertTier::await_fetch(cudaStream_t main) { cudaStreamWaitEvent(main, fetch_ev_, 0); }

void ExpertTier::promote_entry(int layer, const Lookup& lk, int i) {
    if (!s_.admit_uses || !lk.again[i] || lk.dropped[i] || lk.fetched[i] || lk.dev[i] || lk.peer[i]) return;
    if (lk.reading[i] && reads_.busy()) return;   // only await_reads releases the file's destination
    const int e = lk.experts[i];
    const size_t idx = (size_t) layer * n_expert_ + e;
    if (res_[idx] >= 0 || seeding_[idx] || !pinned(layer, e) || (ram_busy_[ram_idx_[idx]] & (Moving | Reading))) return;
    if (peer_for(layer) && peer_for(layer)->slot_ptr(layer, e)) return;
    const uint8_t* src = blob_of(layer, e);
    if (!looks_.empty() && (s_.admit_margin > 0 || home_guard_ > 0)) {   // only an expert looked up enough more than its victim
        uint64_t best = 0;
        const int32_t vs = oldest_slot(layer, /*homes_too=*/true, best);
        if (vs >= 0) {
            const int32_t vo = owner_[(size_t) vs];
            const int lv = vo >= 0 ? looks_[vo] : 0;
            const bool is_home = vo >= 0 && homes_.main > 0 && vs < base_slots();
            const int need = s_.admit_margin + (is_home ? home_guard_ : 0);
            if (need > 0 && (int) looks_[idx] < lv + need) return;
        }
    }
    claim(layer, e, src, copy_stream_, /*homes_too=*/true, /*whole=*/false, /*later=*/true);
}

void ExpertTier::release_fetch(cudaStream_t main) {
    if (!fetch_scratch_used_ || !fetch_done_ev_) return;
    fetch_scratch_used_ = false;
    fetch_scratch_released_ = cudaEventRecord(fetch_done_ev_, main) == cudaSuccess;
}
void ExpertTier::promote(int layer, const Lookup& lk) {
    if (s_.diag_tier_frozen) return;
    for (int i = 0; i < lk.k; ++i) promote_entry(layer, lk, i);
}

void ExpertTier::promote_window(int layer, const Lookup& lk, const Use* use) {
    if (s_.diag_tier_frozen) return;
    for (int i = 0; i < lk.k; ++i) {
        if (use != nullptr) {
            const int min_tok = use[i].nt > 0 ? use[i].tok[0] : kMaxWindow;
            if (!(min_tok <= 1 || use[i].nt >= 2)) continue;
        }
        promote_entry(layer, lk, i);
    }
}

void ExpertTier::promote_rows(int layer, const Lookup& lk, const int* start, const int* tok) {
    if (s_.diag_tier_frozen) return;
    for (int i = 0; i < lk.k; ++i) {
        if (start != nullptr && tok != nullptr) {
            const int nt = start[i + 1] - start[i];
            const int min_tok = nt > 0 ? tok[start[i]] : kMaxRows;
            if (!(min_tok <= 1 || nt >= 2)) continue;
        }
        promote_entry(layer, lk, i);
    }
}

double ExpertTier::demand_score(int idx) const {
    const auto& hit = migration_.forecast.hit;
    return (hit.empty() ? 0 : hit[idx]) + (migration_.parked.empty() ? 0 : migration_.parked[idx]);
}

std::vector<double> ExpertTier::demand_scores() const {
    std::vector<double> scores(res_.size());
    for (int i = 0; i < (int) scores.size(); ++i) scores[i] = demand_score(i);
    return scores;
}

void ExpertTier::recall(int idx) {
    if (idx < 0) return;
    if (recall_.empty()) recall_.resize(n_layers_);
    auto& r = recall_[idx / n_expert_];
    const int e = idx % n_expert_;
    if (std::find(r.begin(), r.end(), e) == r.end()) r.push_back(e);
    set_res(idx, -1);
}

void ExpertTier::restore(bool ranked_too, bool after_prompt) {
    const bool local = s_.admit_uses || s_.diag_tier_frozen || !s_.layer_weights.empty();
    index_vacancies(local);
    if (vacancies_.empty()) return;
    const auto started = std::chrono::steady_clock::now();
    cudaDeviceSynchronize();   // the reopened arenas were zeroed off the copy stream
    const int64_t cap = claim_cap_, promoted = promoted_;
    const int claims = claims_;
    claim_cap_ = 0;
    const auto group = [&](int l) { return local ? (uint64_t) l : s_.layers[l].blob_bytes; };
    const auto score = local ? std::vector<double>{} : demand_scores();
    // If every weight already has a fast home, only delay the first
    // token for copies that repay the upload by the next review. Fetches
    // can go straight into the rest while the next plans fill the gaps.
    const auto price = cpu_price();
    const double link = rates_.empty() ? 0 : rates_.front().link0 / 1e3;
    const bool elastic = after_prompt && !local && !s_.reproducible && !homes_.file && !homes_.main &&
                         price.pass.units && link > 0 && demand_.recurrence() > 0 && !migration_.forecast.hit.empty();
    const double threshold = elastic ? price.bytes_per_ms() / (link * std::max(1., demand_.recurrence() / 2)) : 0;
    auto& free = vacancies_;
    std::vector<uint8_t> recalled(res_.size());
    for (size_t l = 0; l < recall_.size(); ++l)
        for (int e : recall_[l]) recalled[l * n_expert_ + e] = 1;
    std::vector<int> order;
    // Preserve the full profile as the tie-break, also on the first load.
    for (auto [l, e] : global_order_) {
        const int idx = l * n_expert_ + e;
        if (elastic && migration_.forecast.hit[idx] < threshold) continue;
        if ((ranked_too || recalled[idx]) && pinned(l, e) && !held(l, e) && !seeding_[idx]) order.push_back(idx);
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        if (!local && score[a] != score[b]) return score[a] > score[b];
        if (ranked_too && !prompt_hits_.empty() && prompt_hits_[a] != prompt_hits_[b]) return prompt_hits_[a] > prompt_hits_[b];
        if (recalled[a] != recalled[b]) return recalled[a] > recalled[b];
        return recalled[a] && stamp_[a] > stamp_[b];
    });
    for (int idx : order) {
        const int l = idx / n_expert_, e = idx % n_expert_;
        auto& slots = free[group(l)];
        if (slots.empty()) continue;
        ++tick_;
        if (claim(l, e, blob_of(l, e), copy_stream_, false, /*whole=*/true, /*later=*/false, slots.back()) >= 0) slots.pop_back();
    }
    land_all();
    std::erase_if(free, [](const auto& entry) { return entry.second.empty(); });
    for (size_t l = 0; l < recall_.size(); ++l)
        std::erase_if(recall_[l], [&](int e) { return res_[l * n_expert_ + e] >= 0; });
    sync_res_ptrs();
    if (after_prompt) {
        size_t left = 0;
        for (const auto& entry : free) left += entry.second.size();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        basalt::log::info(s_.area.c_str(), "prompt restore: %lld copies in %.2f ms, %zu open slots",
                          (long long) (promoted_ - promoted), ms, left);
    }
    promoted_ = promoted;
    claims_ = claims;
    claim_cap_ = cap;
}

void ExpertTier::publish_slots() const {
    if (s_.decode_rows) basalt::protocol::emit("INFO expert_slots=%lld\n", (long long) gpu_slots());
}

bool ExpertTier::release_decode() {
    decode_plan_pending_ = true;
    if (rows_.empty()) return false;
    settle();
    while (!rows_.empty()) close_top_row();
    publish_slots();
    return true;
}

bool ExpertTier::release_row() {
    decode_plan_pending_ = true;
    if (rows_.empty()) return false;
    settle();
    close_top_row();
    publish_slots();
    return true;
}

bool ExpertTier::release_next() {
    if (release_row()) return true;
    if (ext_per_layer_ == 0) return false;
    shrink();
    return true;
}

void ExpertTier::close_top_row() {
    rows_borrowed_ = true;
    Row& row = *rows_.back();
    const int64_t first = row_first_.back();
    keep_hottest({}, first);
    owner_.resize((size_t) first);
    busy_.resize((size_t) first);
    row_slots_ -= row.layers;
    row_bytes_ -= row.bytes;
    row.cache.close();
    rows_.pop_back();
    row_first_.pop_back();
}

void ExpertTier::shrink() {
    const bool released = release_decode();   // the rows are numbered after the planned copies: they go first
    if (ext_per_layer_ == 0) return;
    if (!released) settle();
    const int64_t nb = base_slots();
    keep_hottest({}, nb);
    owner_.resize((size_t) nb);
    busy_.resize((size_t) nb);
    ext_.close();
    ext_per_layer_ = 0;
    publish_slots();
}

bool ExpertTier::set_low_memory(bool low, std::string& err) {
    low_memory_ = low;
    if (low) {
        lend_all();
        return true;
    }
    if (!reclaim(err)) return false;
    grow();
    decode_plan_pending_ = true;
    return true;
}

void ExpertTier::lend_all() {
    shrink();
    if (lent_per_layer_ > 0 || !cache_.valid() || homes_.main > 0) return;
    settle();
    for (int idx : owner_) recall(idx);
    std::fill(res_.begin(), res_.end(), -1);
    if (h_res_ptr_) std::fill_n(h_res_ptr_, res_.size(), 0ull);
    owner_.clear();
    busy_.clear();
    lent_per_layer_ = per_layer_;
    planned_per_layer_ = std::max(planned_per_layer_, per_layer_);
    per_layer_ = 0;
    set_base(0);
    phys_.clear();
    live_.clear();
    cache_.close();
    publish_slots();
}

bool ExpertTier::reopen_base(int64_t n, std::string& err) {
    std::string e;
    if (!open_base(n, e)) {
        set_base(0);
        phys_.clear();
        live_.clear();
        err = s_.name + ": the VRAM expert tier cannot take back its " + std::to_string(n) + " slots per layer: " + e;
        return false;
    }
    per_layer_ = n;
    lent_per_layer_ = 0;
    owner_.assign((size_t) base_slots(), -1);
    busy_.assign((size_t) base_slots(), 0);
    publish_slots();
    return true;
}

bool ExpertTier::open_base(int64_t per_layer, std::string& err) {
    set_base(per_layer);
    const int64_t nb = base_slots();
    std::vector<int32_t> order((size_t) nb);   // [place in the arena] its slot
    std::vector<int> layer_of((size_t) nb);
    std::vector<int64_t> k_of((size_t) nb);
    for (int l = 0; l < n_layers_; ++l)
        for (int64_t k = 0; k < base_n(l); ++k) {
            layer_of[(size_t) (base_lo_[(size_t) l] + k)] = l;
            k_of[(size_t) (base_lo_[(size_t) l] + k)] = k;
        }
    for (int64_t i = 0; i < nb; ++i) order[(size_t) i] = (int32_t) i;
    phys_.clear();
    live_.clear();
    const bool seg = s_.lend_segment > 0 && homes_.main == 0 && nb > 0 && core::vmm::supported();
    if (seg) {
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const int la = layer_of[(size_t) a], lb = layer_of[(size_t) b];
            const int64_t x = (2 * k_of[(size_t) a] + 1) * base_n(lb), y = (2 * k_of[(size_t) b] + 1) * base_n(la);
            return x != y ? x < y : la < lb;
        });
        phys_.resize((size_t) nb);
        for (int64_t i = 0; i < nb; ++i) phys_[(size_t) order[(size_t) i]] = (int32_t) i;
    }
    std::vector<int64_t> slot_bytes;
    for (int32_t s : order) slot_bytes.push_back((int64_t) s_.layers[(size_t) layer_of[(size_t) s]].blob_bytes);
    cache_.set_segment_bytes(seg ? (int64_t) s_.lend_segment : 0);
    if (!cache_.open_sized(slot_bytes, n_layers_, n_expert_, err)) {
        phys_.clear();
        return false;
    }
    if (seg) count_live();
    return true;
}

// Each layer's base slots inside the mapped part of the arena: a prefix, since a layer's slots lie deeper the later they are.
void ExpertTier::count_live() {
    live_.assign((size_t) n_layers_, 0);
    const int64_t mapped = cache_.slots();
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < base_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < mapped) ++k;
        live_[(size_t) l] = k;
    }
}

int64_t ExpertTier::live_base() const {
    if (live_.empty()) return base_slots();
    int64_t n = 0;
    for (int64_t v : live_) n += v;
    return n;
}

void ExpertTier::keep_hottest(const std::vector<int64_t>& keep, int64_t first_closed) {
    // A copy may displace only a copy. Exclusive homes have no RAM fallback.
    struct Group { std::vector<int> kept, closing; };
    std::map<uint64_t, Group> groups;
    for (int s = 0; s < (int) owner_.size(); ++s) {
        const int physical = slot_layer(s);
        if (!mapped(s, physical) || (homes_.main && s < base_slots())) continue;
        const bool closed = s >= first_closed ||
            (!keep.empty() && s < base_slots() && s >= base_lo_[physical] + keep[physical]);
        auto& g = groups[s_.admit_uses ? physical : s_.layers[physical].blob_bytes];
        if (closed) {
            if (owner_[s] >= 0) g.closing.push_back(s);
        } else g.kept.push_back(s);
    }
    const auto score = s_.admit_uses ? std::vector<double>{} : demand_scores();
    const auto hotter = [&](int s, int t) {
        const int a = owner_[s], b = owner_[t];
        if (a < 0 || b < 0) return a > b;
        if (!s_.admit_uses && score[a] != score[b]) return score[a] > score[b];
        return stamp_[a] > stamp_[b];
    };
    bool copied = false;
    for (auto& [size, g] : groups) {
        if (g.closing.empty()) continue;
        std::stable_sort(g.kept.begin(), g.kept.end(), hotter);
        std::stable_sort(g.closing.begin(), g.closing.end(), hotter);
        for (int src : g.closing) {
            const int idx = owner_[src];
            if ((!s_.admit_uses || !keep.empty()) && !g.kept.empty() && hotter(src, g.kept.back())) {
                const int dst = g.kept.back();
                g.kept.pop_back();
                recall(owner_[dst]);
                cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(dst)), slot_ptr(src), s_.layers[idx / n_expert_].blob_bytes,
                                cudaMemcpyDeviceToDevice, copy_stream_);
                copied = true;
                owner_[dst] = idx;
                set_res(idx, dst);
            } else recall(idx);
            owner_[src] = -1;
        }
    }
    if (copied)
        if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess)
            basalt::log::error(s_.area.c_str(), "tier keep sync: %s", cudaGetErrorString(ce));
}

bool ExpertTier::lend(uint64_t bytes) {
    if (!partial_lend() || lent_per_layer_ > 0 || !cache_.valid()) return false;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    if (free_b >= bytes + free_floor_) return true;
    // the decode rows go before any planned slot, the last first
    while (free_b < bytes + free_floor_ && release_row())
        if (!core::device_memory(-1, free_b, total_b, why)) return false;
    if (free_b >= bytes + free_floor_) return true;
    const uint64_t miss = bytes + free_floor_ - free_b;
    const uint64_t beside = ext_per_layer_ ? (uint64_t) ext_.bytes() : 0;
    const int64_t mapped = cache_.mapped_bytes();
    int64_t keep_b = mapped;
    if (miss > beside) {   // whole segments of the arena's tail
        const int64_t more = (int64_t) (miss - beside), seg = cache_.segment_bytes();
        if (more >= mapped || seg <= 0) return false;
        keep_b = (mapped - more) / seg * seg;
    }
    std::vector<int64_t> keep((size_t) n_layers_);
    const int64_t kept_slots = cache_.slots_within(keep_b);
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < live_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < kept_slots) ++k;
        keep[(size_t) l] = k;
    }
    settle();
    const int64_t had = slots();
    keep_hottest(keep, base_slots());
    shrink();
    if (keep_b < mapped) {
        std::string e;
        const bool ok = cache_.shrink(keep_b, e);
        count_live();
        if (!ok) {
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier could not lend its slots: %s", e.c_str());
            return false;
        }
    }
    basalt::log::info(s_.area.c_str(), "VRAM expert tier lends %.2f GiB: %lld of its %lld slots stay (their most recent experts)",
                      (double) (beside + (uint64_t) (mapped - cache_.mapped_bytes())) / 1073741824.0, (long long) slots(), (long long) had);
    return true;
}

// The slots a prompt borrowed come back at the size planned at the start, or as many as the card holds above the tier's
// room and the reserve when what the prompt left (caches that grew) takes some of theirs; a later reclaim opens the
// planned size again once it fits.
bool ExpertTier::reclaim(std::string& err, bool restore_lent) {
    cadence_.dirty = true;
    // A copies-only tier (homes_.main == 0) has no fixed homes that prompts must fit beside: prompts borrow/lend from
    // this arena directly, so reclaiming down to modules_ + free_floor_ keeps ~0.5-1 GiB/card of expert slots alive
    // without starving CUDA graph capture or kernel module loading when vram-reserve-mib is 0.
    const uint64_t reclaim_room = homes_.main > 0 ? reserve_ : (modules_ > 0 ? std::min(reserve_, modules_) : reserve_);
    if (partial_lend() && lent_per_layer_ == 0 && cache_.mapped_bytes() < cache_.full_bytes()) {   // a bounded lend: map the tail again
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
        const int64_t mapped = cache_.mapped_bytes(), lent = cache_.full_bytes() - mapped;
        const bool all = free_b >= free_floor_ + (uint64_t) lent;
        const int64_t room = all ? lent : free_b > reclaim_room + free_floor_ ? (int64_t) (free_b - reclaim_room - free_floor_) : 0;
        std::string e;
        const bool ok = cache_.grow(all ? INT64_MAX : mapped + room, e);
        count_live();
        if (!ok || !all)
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %.2f of its %.2f GiB lent (%lld MiB free)%s%s",
                              (double) (cache_.mapped_bytes() - mapped) / 1073741824.0, (double) lent / 1073741824.0, (long long) (free_b >> 20),
                              ok ? "" : ": ", e.c_str());
        if (restore_lent) restore(!s_.admit_uses && !s_.diag_tier_frozen);
        return true;
    }
    if (lent_per_layer_ == 0 && per_layer_ > 0 && per_layer_ < planned_per_layer_) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (core::device_memory(-1, free_b, total_b, why)) {
            const uint64_t avail = free_b + (uint64_t) cache_.mapped_bytes();
            const int64_t could = core::policy::reclaim_slots(avail, reclaim_room, free_floor_, one_each_, planned_per_layer_);
            if (could > per_layer_) lend_all();
        }
    }
    if (lent_per_layer_ == 0) return true;
    const int64_t want = std::max(lent_per_layer_, planned_per_layer_);
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    const int64_t n = core::policy::reclaim_slots(free_b, reclaim_room, free_floor_, one_each_, want);
    if (n < 1) {
        err = s_.name + ": the VRAM expert tier cannot take back any of its " + std::to_string(want) + " slots per layer (" +
              std::to_string(free_b >> 20) + " MiB free)";
        return false;
    }
    if (!reopen_base(n, err)) return false;
    if (restore_lent) restore(!s_.admit_uses && !s_.diag_tier_frozen);
    if (n < want)
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %lld of its %lld slots per layer (%lld MiB free)", (long long) n,
                          (long long) want, (long long) (free_b >> 20));
    return true;
}

// The start's one plan of the slots beside the base arena: read once, after everything else the start allocates, then
// held for good (a prompt's shrink and grow open the same size again). An exact --expert-cache the card cannot hold
// stops the start.
bool ExpertTier::plan_ext(std::string& err) {
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    ext_n_ = per_layer_ >= n_expert_ || !cache_.valid()
        ? 0 : core::policy::grow_slots(free_b, reserve_ + modules_, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
    if (!core::policy::holds_exact(exact_per_layer_, per_layer_, ext_n_)) {
        err = core::exact_slots_refusal(s_.expert_cache, per_layer_ + ext_n_, " per layer", free_b,
                                        s_.vram_reserve_mib);
        return false;
    }
    grow();
    return true;
}

// An explicit new --vram-reserve-mib: the one place the size is planned again after the start.
bool ExpertTier::replan(int64_t mib, std::string& err) {
    set_free_floor(mib);
    lend_all();
    peak_row_bytes_ = 0;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    if (lent_per_layer_ > 0) {
        const int64_t n = core::policy::reclaim_slots(free_b, reserve_, free_floor_, one_each_, lent_per_layer_);
        if (n >= 1 && !reopen_base(n, err)) return false;   // nothing fits above the new reserve: the slots stay lent
        if (n >= 1) planned_per_layer_ = n;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
    }
    ext_n_ = per_layer_ >= n_expert_ || !cache_.valid()
        ? 0 : core::policy::grow_slots(free_b, reserve_ + (token_ > 0 ? 0 : modules_), free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
    grow();
    return true;
}

bool ExpertTier::open_extension() {
    if (ext_per_layer_ > 0 || ext_n_ < 1 || per_layer_ >= n_expert_ || !cache_.valid()) return false;
    if (!rows_.empty()) release_decode();   // the rows are numbered after the planned copies
    const int64_t n = ext_n_;
    std::vector<int64_t> slot_bytes;
    for (int l = 0; l < n_layers_; ++l)
        for (int64_t s = 0; s < n; ++s) slot_bytes.push_back((int64_t) s_.layers[(size_t) l].blob_bytes);
    std::string err;
    if (!ext_.open_sized(slot_bytes, n_layers_, n_expert_, err)) {
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier cannot take back its %lld slots per layer beside the prompt workspaces: %s",
                          (long long) n, err.c_str());
        return false;
    }
    ext_per_layer_ = n;
    owner_.resize((size_t) slot_total(), -1);
    busy_.resize((size_t) slot_total(), 0);
    basalt::log::info(s_.area.c_str(), "VRAM expert tier %lld of %d experts per layer (%lld beside the prompt workspaces)",
                 (long long) (per_layer_ + n), n_expert_, (long long) per_layer_);
    return true;
}

void ExpertTier::grow() {
    if (!open_extension()) return;
    cadence_.dirty = true;
    restore(true);
    publish_slots();
}

void ExpertTier::finish_prompt(bool completed) {
    observe_demand();
    cadence_.dirty = true;
    if (!next_.empty()) {
        auto& slot = *next_.front().slot;
        if (completed) demand_.finish_prompt(slot.profile, slot.prompt);
        else slot.prompt = {};
        if (completed && slot.profile.mass) demand_.predict({{&slot.profile, 1}}, migration_.forecast);
    }
    if (!completed) prompt_hits_.clear();
    const bool extended = open_extension();
    const bool borrowed = decode_rows_calibrated_ && rows_borrowed_;
    if (borrowed) grow_decode();
    // Restore once, after all arenas have their final slot numbers. No prompt evidence
    // survives to bias an unrelated grow or a later conversation.
    if (cache_.valid() && (extended || borrowed || !recall_.empty())) restore(true, completed);
    if (extended) publish_slots();
    prompt_hits_.clear();
    recall_.clear();
}

void ExpertTier::grow_decode(bool room_returned) {
    // A previous attempt can have consumed the last partial row. Retry on returned pages only,
    // leaving subsequent windows free of allocation attempts until the next actual release.
    if (!s_.decode_rows || (!decode_plan_pending_ && !(room_returned && row_bytes_ < peak_row_bytes_))) return;
    decode_plan_pending_ = false;
    decode_rows_calibrated_ = true;
    rows_borrowed_ = false;
    if (low_memory_ || cap_per_layer_ >= 0 || s_.diag_tier_frozen || !cache_.valid() || cover_ == 0) return;
    if (!live_.empty() && cache_.mapped_bytes() < cache_.full_bytes()) return;   // part of the base arena is lent

    // A completed window has already loaded its kernels and mapped its cache pages. The rows fill the card down to the
    // floor; what loads later (a wider window's graph) comes out of the reserve, and a prompt's workspaces, an image's
    // encoder or the caches take rows back, the last first, as many as they need (release_row, release_next).
    int64_t widest = 0;
    for (int l = 0; l < n_layers_; ++l) widest = std::max(widest, base_n(l));
    const int64_t most = n_expert_ - peer_width() - widest - ext_per_layer_;
    const size_t opened = rows_.size();
    const int64_t had = slots();
    while ((int64_t) rows_.size() < most && open_row(n_layers_, free_floor_)) {}
    if ((int64_t) rows_.size() < most) open_row(-1, free_floor_);
    if (rows_.size() == opened) return;
    cadence_.dirty = true;
    index_vacancies();
    uint64_t free_b = 0, total_b = 0;
    std::string err;
    core::device_memory(-1, free_b, total_b, err);
    // The first window leaves empty rows for normal promotions. A returning prompt restores them together.
    const int top = rows_.back()->layers;
    basalt::log::info(s_.area.c_str(), "decode expert rows +%lld (+%lld copies, %lld MiB), %lld slots per layer%s, %lld MiB free",
                      (long long) (rows_.size() - opened), (long long) (slots() - had),
                      (long long) ((uint64_t) (slots() - had) * one_each_ / (uint64_t) n_layers_ >> 20),
                      (long long) (slots() / n_layers_),
                      top < n_layers_ ? (", +1 in the first " + std::to_string(top) + " layers").c_str() : "",
                      (long long) (free_b >> 20));
    publish_slots();
}

bool ExpertTier::open_row(int layers, uint64_t keep) {
    constexpr uint64_t kSlack = 32ull << 20;   // the allocation's rounding beside the planned bytes
    uint64_t free_b = 0, total_b = 0;
    std::string err;
    if (!core::device_memory(-1, free_b, total_b, err)) return false;
    const uint64_t room = free_b > keep + kSlack ? free_b - keep - kSlack : 0;
    const int want = layers < 0 ? n_layers_ : layers;
    std::vector<int64_t> sizes;
    uint64_t bytes = 0;
    for (int l = 0; l < want; ++l) {
        const uint64_t b = s_.layers[(size_t) l].blob_bytes;
        if (bytes + (b + 255) / 256 * 256 > room) break;
        bytes += (b + 255) / 256 * 256;
        sizes.push_back((int64_t) b);
    }
    if (sizes.empty() || (layers > 0 && (int) sizes.size() < layers)) return false;
    auto row = std::make_unique<Row>();
    if (!row->cache.open_sized(sizes, n_layers_, n_expert_, err) || cudaDeviceSynchronize() != cudaSuccess ||
        !core::device_memory(-1, free_b, total_b, err) || free_b < free_floor_) {
        row->cache.close();
        (void) cudaGetLastError();
        return false;
    }
    row->layers = (int) sizes.size();
    row->bytes = bytes;
    row_first_.push_back((int64_t) slot_total());
    row_slots_ += row->layers;
    row_bytes_ += bytes;
    peak_row_bytes_ = std::max(peak_row_bytes_, row_bytes_);
    rows_.push_back(std::move(row));
    owner_.resize((size_t) slot_total(), -1);
    busy_.resize((size_t) slot_total(), 0);
    return true;
}

// A scratch fetch may outlive finish_cpu. Its stream's latest event covers all earlier sources.
void ExpertTier::retire_fetches() {
    if (fetching_.empty()) return;
    const bool main_done = cudaEventQuery(fetch_ev_) == cudaSuccess;
    size_t keep = 0;
    for (const auto f : fetching_) {
        if (f.peer ? f.peer->fetch_busy() : !main_done) fetching_[keep++] = f;
        else ram_busy_[f.place] &= ~(f.peer ? PeerFetch : MainFetch);
    }
    fetching_.resize(keep);
}

bool ExpertTier::prompt_yields_before(int a, int b) const {
    // Reusing a duplicate adds a distinct cached expert at no read cost.
    if ((res_[a] >= 0) != (res_[b] >= 0)) return res_[a] >= 0;
    // Current prompt evidence precedes the forecast, which may still
    // be the cold prior or the previous conversation's profile.
    if (!observed_.empty()) {
        const int la = a / n_expert_, lb = b / n_expert_;
        const uint64_t ta = observed_total_[(size_t) la], tb = observed_total_[(size_t) lb];
        if (ta > 0 || tb > 0) {
            const uint64_t oa = ta > 0 ? observed_[(size_t) a] : 0;
            const uint64_t ob = tb > 0 ? observed_[(size_t) b] : 0;
            const uint64_t lhs = tb > 0 ? oa * tb : oa;
            const uint64_t rhs = ta > 0 ? ob * ta : ob;
            if (lhs != rhs) return lhs < rhs;
        }
    }
    const double pa = demand_score(a), pb = demand_score(b);
    if (pa != pb) return pa < pb;
    return !looks_.empty() ? policy::yields_before(looks_[(size_t) a], stamp_[(size_t) a], looks_[(size_t) b], stamp_[(size_t) b])
                           : stamp_[(size_t) a] < stamp_[(size_t) b];
}

bool ExpertTier::ram_yields_before(int a, int b) const {
    if ((res_[a] >= 0) != (res_[b] >= 0)) return res_[a] >= 0;
    if (!looks_.empty() && looks_[(size_t) a] != looks_[(size_t) b])
        return looks_[(size_t) a] < looks_[(size_t) b];
    return prompt_yields_before(a, b);
}

int ExpertTier::ram_victim(int layer, bool prompt) const {
    const auto yields = [&](int a, int b) {
        return prompt ? prompt_yields_before(a, b) : ram_yields_before(a, b);
    };
    int victim = -1;
    for (int l : ram_classes_.at(ram_stride_[layer])) {
        const int base = l * n_expert_;
        const auto* peer = peer_for(l);
        int best = -1, available = 0;
        for (int e = 0; e < n_expert_; ++e) {
            const int place = ram_idx_[base + e];
            if (place < 0 || ram_busy_[place] || seeding_[base + e] || (peer && peer->residency()[base + e] >= 0)) continue;
            if (res_[base + e] < 0) {
                ++available;
                if (stamp_[base + e] == tick_) continue;
            }
            if (best < 0 || yields(base + e, base + best)) best = e;
        }
        if (best < 0 || (res_[base + best] < 0 && l != layer && available <= ram_floor_)) continue;
        const int v = base + best;
        if (victim < 0 || yields(v, victim)) victim = v;
    }
    return victim;
}

bool ExpertTier::read_misses(int layer, const int32_t* ids, int k, bool* reading, std::string& err) {
    if (!await_reads(err)) return false;
    const ExpertTierSpec::Layer& el = s_.layers[(size_t) layer];
    const size_t base = (size_t) layer * n_expert_;
    blobs_.clear();
    // Protect the entire lookup, including hits later in the list and duplicate ids.
    for (int i = 0; i < k; ++i)
        if (ids[i] >= 0 && ids[i] < n_expert_) stamp_[base + ids[i]] = tick_;
    for (int i = 0; i < k; ++i) {
        reading[i] = false;
        read_blob_[i] = -1;
        const int e = ids[i];
        if (e < 0 || e >= n_expert_ || res_[base + e] >= 0 || pinned(layer, e) || (peer_for(layer) && peer_for(layer)->slot_ptr(layer, e))) {
            for (int j = 0; j < i; ++j)
                if (reading[j] && ids[j] == e) {
                    reading[i] = true;
                    read_blob_[i] = read_blob_[j];
                }
            continue;
        }
        if (blobs_.empty()) retire_fetches();
        const int v = ram_victim(layer);
        if (v < 0) continue;   // the CPU can still read the mapped pack
        const int place = ram_idx_[v];
        ram_idx_[base + e] = place;
        ram_idx_[v] = -1;
        ram_busy_[place] |= Reading;
        reading_places_.push_back(place);
        read_blob_[i] = (int32_t) blobs_.size();
        blobs_.push_back({file_offset(layer, e), el.blob_bytes, ram_place(layer, ram_idx_[base + e], e), /*padded=*/true});
        reading[i] = true;
    }
    if (blobs_.empty()) return true;
    read_ += (int64_t) blobs_.size();
    read_layer_ = layer;
    if (ledger_.seen.rows) ledger_.routed[layer].disk += blobs_.size() * el.blob_bytes;
    dma_epoch_.fetch_add(1, std::memory_order_relaxed);
    reads_.start(blobs_);
    return true;
}

bool ExpertTier::await_reads(std::string& err) {
    const double before = reads_.stats().read_us;
    const bool ok = reads_.wait(err);
    if (!s_.reproducible && read_layer_ >= 0 && ledger_.seen.rows)
        ledger_.routed[read_layer_].read_ms += (reads_.stats().read_us - before) / 1e3;
    read_layer_ = -1;
    for (int place : reading_places_) ram_busy_[place] &= ~Reading;
    reading_places_.clear();
    return ok;
}

void ExpertTier::stamp_prompt_chunk(int layer, const int* experts, int n) {
    if (layer < 0 || layer >= n_layers_ || n <= 0) return;
    const uint64_t now = ++tick_;
    const size_t base = (size_t) layer * n_expert_;
    for (int i = 0; i < n; ++i) {
        const int e = experts[i];
        if (e < 0 || e >= n_expert_) continue;
        stamp_[base + e] = now;
        if (!looks_.empty()) core::policy::count_look(looks_[base + e]);
    }
}

uint8_t* ExpertTier::admit_prompt_miss(int layer, int e, PromptAdmit& out) {
    out = {};
    if (!reads_.is_open() || ram_classes_.empty() || layer < 0 || layer >= n_layers_ || e < 0 || e >= n_expert_)
        return nullptr;
    const size_t idx = (size_t) layer * n_expert_ + e;
    if (res_[idx] >= 0 || pinned(layer, e) || seeding_[idx] || (peer_for(layer) && peer_for(layer)->slot_ptr(layer, e)))
        return nullptr;
    retire_fetches();
    const int v = ram_victim(layer, true);
    if (v < 0 || !prompt_yields_before(v, (int) idx)) return nullptr;
    const int place = ram_idx_[v];
    ram_idx_[v] = -1;
    ram_busy_[place] |= Reading;
    out = {layer, e, place};
    return ram_place(layer, place, e);
}

void ExpertTier::finish_prompt_admit(PromptAdmit* admitted, size_t n, bool ok) {
    for (size_t i = 0; i < n; ++i) {
        PromptAdmit& a = admitted[i];
        if (a.place < 0) continue;
        ram_busy_[a.place] &= ~Reading;
        if (ok && a.layer >= 0 && a.layer < n_layers_ && a.expert >= 0 && a.expert < n_expert_) {
            ram_idx_[(size_t) a.layer * n_expert_ + a.expert] = a.place;
            ++read_;
        }
        a.place = -1;
    }
}

uint64_t ExpertTier::closed_wanted(uint64_t free_bytes, uint64_t growth) const {
    uint64_t closed = growth;
    if (!low_memory_) closed += peak_row_bytes_ - row_bytes_;
    if (lent_per_layer_ > 0) closed += (uint64_t) std::max(lent_per_layer_, planned_per_layer_) * one_each_;
    else if (partial_lend() && cache_.mapped_bytes() < cache_.full_bytes()) closed += (uint64_t) (cache_.full_bytes() - cache_.mapped_bytes());
    else if (per_layer_ < planned_per_layer_) closed += (uint64_t) (planned_per_layer_ - per_layer_) * one_each_;
    if (ext_per_layer_ == 0 && ext_n_ > 0) closed += (uint64_t) ext_n_ * one_each_;
    if (closed == 0) return 0;
    return closed + free_floor_ > free_bytes ? closed + free_floor_ - free_bytes : 0;
}

void ExpertTier::set_free_floor(int64_t mib) { free_floor_ = mib < 0 ? start_floor_ : (uint64_t) mib << 20; }

void ExpertTier::report(const char* tag) const {
    if (lookups() && demand_.size())
        basalt::log::info(s_.area.c_str(), "%s demand: profile_bytes=%zu resumes=%lld restored=%lld",
                          tag, profile_bytes(), (long long) resumes_, (long long) restored_);
    const int64_t n = hits_ + cpu_ + fetched_ + peer_hits_;
    if (!n && std::strcmp(tag, "initial") != 0) return;
    std::vector<int> main(n_layers_), peer(n_layers_);
    for (int id : owner_) if (id >= 0) ++main[id / n_expert_];
    for (const auto& layer : peer_owner_) for (int id : layer) if (id >= 0) ++peer[id / n_expert_];
    const auto slots = [](const std::vector<int>& counts) {
        std::string list;
        for (int n : counts) list += (list.empty() ? "" : ",") + std::to_string(n);
        return list;
    };
    basalt::log::info(s_.area.c_str(), "TIER %s: main_slots=%s peer_slots=%s peer_swaps=%lld",
                      tag, slots(main).c_str(), slots(peer).c_str(), (long long) peer_promoted_);
    if (!n) return;
    basalt::log::info(s_.area.c_str(), "TIER %s: %lld lookups: %.1f%% VRAM, %.1f%% second card, %.1f%% bus copy, %.1f%% CPU (file %.1f%%); promoted %lld, dropped %lld, bus %.0f%%/%.0f%%", tag,
                 (long long) n, 100.0 * (double) hits_ / (double) n, 100.0 * (double) peer_hits_ / (double) n, 100.0 * (double) fetched_ / (double) n,
                 100.0 * (double) cpu_ / (double) n, 100.0 * (double) file_hits_ / (double) n, (long long) promoted_, (long long) dropped_,
                 100.0 * (double) bus_share_[0].load(std::memory_order_relaxed),
                 100.0 * (double) bus_share_[1].load(std::memory_order_relaxed));
    if (!ram_classes_.empty() && reads_.is_open()) {
        int lo = n_expert_, hi = 0;
        for (int l = 0; l < n_layers_; ++l) {
            const auto first = ram_idx_.begin() + l * n_expert_;
            const int count = (int) std::count_if(first, first + n_expert_, [](int v) { return v >= 0; });
            lo = std::min(lo, count);
            hi = std::max(hi, count);
        }
        basalt::log::info(s_.area.c_str(), "TIER %s: %zu RAM classes, %d-%d places per layer, %lld peer swaps",
                          tag, ram_classes_.size(), lo, hi, (long long) peer_promoted_);
    }
    std::string by_rows;
    for (int w = 0; w <= kMaxRows; ++w)
        if (fetches_by_rows_[w]) by_rows += (by_rows.empty() ? "T" : " T") + std::to_string(w) + "=" + std::to_string(fetches_by_rows_[w]);
    if (!by_rows.empty())
        basalt::log::info(s_.area.c_str(), "TIER %s: bus copies by row count: %s layer selections", tag, by_rows.c_str());
    if (reused_activations_)
        basalt::log::info(s_.area.c_str(), "TIER %s: %lld T1 CPU activation reuses", tag, (long long) reused_activations_);
    if (plan_rounds_)
        basalt::log::info(s_.area.c_str(), "TIER %s: %llu placement rounds, %.4f ms submission per primary refill, %llu retained fetches",
                          tag, (unsigned long long) plan_rounds_, prices_.lanes.front().launch_ms,
                          (unsigned long long) retained_fetches_);
    if (covered_windows_)
        basalt::log::info(s_.area.c_str(), "TIER %s: %llu windows, %.3f ms head, %.3f ms free link per window, %d clean pass waves",
                          tag, (unsigned long long) covered_windows_, total_head_ms_ / covered_windows_,
                          total_cover_ms_ / covered_windows_, cpu_price().pass_waves);
    if (const plan::PoolPrice price = cpu_price(); price.measured())
        basalt::log::info(s_.area.c_str(), "TIER %s: CPU pool %.2f GB/s of expert passes, a pass covers %.1f rows, %.0f%% of one lost "
                          "per staged expert (%d waves); %lld layers split by price: %lld experts to the main link, %lld to the "
                          "second card's, %lld to the CPU", tag, price.bytes_per_ms() / 1e6, price.rows_per_pass(), 100.0 * price.displaced(),
                          price.staged.windows, (long long) split_layers_, (long long) split_main_, (long long) split_peer_,
                          (long long) split_cpu_);
    if (warm_gaps_) {
        std::string gaps;
        for (int r = 1; r <= kMaxRows; ++r)
            if (warm_gap_ms_[r] > 0.0f) {
                char b[64];
                std::snprintf(b, sizeof b, "%s%d: %.2f/%.2f", gaps.empty() ? "" : ", ", r, (double) warm_gap_ms_[r], (double) warm_rank_ms_[r]);
                gaps += b;
            }
        basalt::log::info(s_.area.c_str(), "TIER %s: warm-up: %lld gaps, %lld jobs, %lld ranked before their lookup, %lld experts "
                          "read ahead, %lld of them routed to the CPU (%.0f%%); %lld of the %lld CPU experts of those layers "
                          "(%.0f%%); gap/ranking ms by rows %s", tag, (long long) warm_gaps_, (long long) warm_jobs_,
                          (long long) warm_ranked_, (long long) warm_read_, (long long) warm_used_,
                          warm_read_ ? 100.0 * (double) warm_used_ / (double) warm_read_ : 0.0, (long long) warm_covered_,
                          (long long) warm_cpu_, warm_cpu_ ? 100.0 * (double) warm_covered_ / (double) warm_cpu_ : 0.0, gaps.c_str());
    }
    if (reads_.is_open()) {
        basalt::log::info(s_.area.c_str(), "TIER %s: %lld experts read into the RAM tier (%s)", tag, (long long) read_,
                          reads_.unbuffered() ? "unbuffered" : "through the file cache");
        const auto& io = reads_.stats();
        basalt::log::info(s_.area.c_str(), "TIER %s: file reads %llu direct bytes, %llu cached bytes, %llu staged bytes, "
                          "%.2f ms reading, %.2f ms waiting, %.3f GB/s", tag, (unsigned long long) io.direct_bytes,
                          (unsigned long long) io.cached_bytes, (unsigned long long) io.staged_bytes, io.read_us / 1e3,
                          io.wait_us / 1e3, io.read_us > 0 ? (io.direct_bytes + io.cached_bytes) / (io.read_us * 1e3) : 0.0);
    }
    unsigned long long c[8] = {};
    if (route_counts_ != nullptr && basalt::core::device_copy(c, route_counts_, sizeof c, cudaMemcpyDeviceToHost) == cudaSuccess)
        for (const std::string& line : route_report(c, route_tail_skip_, route_prior_))
            basalt::log::info(s_.area.c_str(), "TIER %s: %s", tag, line.c_str());
    else
        cudaGetLastError();
}

}  // namespace basalt::core
