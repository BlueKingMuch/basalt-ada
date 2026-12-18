// include/basalt/core/expert_tier.hpp - where the routed experts of a pack live while a token runs.
//
// An expert's home is a slot of the main card, a slot of a second card, the pinned RAM tier or the pack file mapped
// read-only (core::policy::Homes); the routing order deals them out at the start. With experts left in the file, the RAM tier
// is also a cache of it: a lookup reads the file experts it routes to into the coldest free places of the same stride
// across layers (FileReads), and the CPU computes them from there. The main card's other slots (shared
// core::ExpertCache storage) hold copies of pinned experts; its homes and copies share a per-layer LRU, and a home that
// loses its slot, on either card, goes to RAM, into the place of the expert taking the slot. The GPUs compute the experts they
// hold; the CPU pool computes the rest from RAM or the mapped file while the GPUs work, and the pinned experts it
// computed are copied into the main card's LRU on a side stream so the next token finds them there.
#pragma once
#include <algorithm>
#include <vector>

#include "basalt/core/cpu_warm.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/program/expert_spill.hpp"
#include "basalt/program/probe_rates.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/route_lossy.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/core/file_reads.hpp"
#include "basalt/core/moe/parked_demand.hpp"
#include "basalt/core/plan/miss_split.hpp"
#include "basalt/core/plan/layer_ledger.hpp"
#include "basalt/core/tier_policy.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

/// What a model tells the tier about its routed experts and the flags that size it.
struct ExpertTierSpec {
    /// One layer's experts: a blob is [gate | up | down] and the layers' blobs are laid out one expert after another from
    /// `offset` in the experts section.
    struct Layer {
        int gu_type = 0, d_type = 0;
        uint64_t offset = 0, blob_bytes = 0;
        float clamp = 0;          ///< the SwiGLU clamp of the layer's experts (0: none)
        float gate_softcap = 0;   ///< > 0: SiTU-GLU softcap on gate (cg * tanh(g/cg) * sigmoid(g))
        float up_softcap = 0;     ///< > 0: SiTU-GLU softcap on up (cu * tanh(u/cu))
        bool gelu = false;        ///< the GELU gate (tanh form) in place of the SwiGLU
    };
    std::string area;   ///< log area, "basalt <model>"
    std::string name;   ///< the model's name in refusals
    int n_layers = 0, n_expert = 0, top_k = 0;
    int n_embd = 0;     ///< width of an expert's input (the layer's input, or the latent a model projects it to)
    int n_ff = 0;       ///< width of an expert's hidden layer
    std::vector<Layer> layers;
    std::string path;           ///< the pack
    int fd = -1;                ///< a descriptor of it
    FileRange range;            ///< the experts section
    /// The cards the load received: in gpu-mode peer the cards after the main one are the second cards, each holding a
    /// block of layers, dealt by model::PeerHooks.
    model::GpuCards gpus;
    int diag_tier_ram = -1, diag_tier_vram = -1;   ///< fixed experts per layer (-1: sized from free memory)
    bool reproducible = false;
    bool diag_tier_frozen = false;
    int vram_reserve_mib = 0, peer_reserve_mib = 600;
    bool peer_drained = false;
    int expert_cache = 0;
    uint64_t resident_budget = 0;
    int pool_workers = 0;
    kernels::cpu::PoolAffinity pool_affinity = kernels::cpu::PoolAffinity::All;
    bool pool_affinity_given = false;
    // When set, the tier joins this CPU expert pool instead of starting its own: with a layer split the two cards'
    // tiers share ONE pool (the machine's worker budget once), so both cards' CPU shares take turns on the same
    // workers rather than each holding half of them idle. Default null: every other model starts its own pool, unchanged.
    std::shared_ptr<kernels::cpu::ExpertPool> shared_pool;
    std::string expert_profile;   ///< the routing order of the experts (empty: the file's own)
    /// When this tier covers only a slice of the model's layers (a `--gpu-mode split` card): the model's total MoE
    /// layer count and this tier's first layer in it. Used both to slice a full-model expert profile in `load_rank`
    /// (`core::build_expert_rank`) and to share the machine's RAM room proportionally across split tiers when
    /// computing `plan_homes`'s `ram_cap` (`core::policy::split_ram_share`). 0/0: the tier owns every MoE layer.
    int profile_layers = 0;
    int profile_layer_lo = 0;
    /// Explicit use threshold. Zero uses the measured cost of replacing a slot on a file or peer tier.
    int admit_uses = 0;
    /// Optional per-row claim budget. Zero lets placement and the available slots decide.
    int claims_per_row = 0;
    /// With victim_half_life: an admitted expert is promoted only when its lookup count is at least this much above its
    /// victim's (a promotion moves two experts' bytes through RAM, the victim out and the expert in, so swapping two
    /// experts about as hot costs more reads than it saves); 0: every admitted expert, the way the first model ran them.
    int admit_margin = 0;
    /// Tokens after which the lookup counts that pick the main card's victims halve; 0: one RAM sweep for file tiers,
    /// otherwise recency alone. With N, the slot whose expert was looked up least lately gives way (every lookup
    /// counts, hits too, and the counts halve every N tokens), the one used longest ago among equals: an expert that recurs
    /// over hundreds of tokens keeps its slot through a run of experts that come once.
    int victim_half_life = 0;
    /// Extra lookup-count guard protecting main-card home slots (`homes_.main > 0`) against eviction into RAM, reflecting
    /// the 2x PCIe cost (D2H eviction + H2D fill) compared to a copy slot (H2D only); 0: treat homes and copies equally.
    int home_guard = 0;
    /// The main card's copies per layer in these proportions (one weight per layer; core::policy::layer_slots spreads the
    /// same total), for a model whose layers miss at different rates. Empty: every layer the same, the way the first model
    /// ran them. Main card homes are always the same in every layer.
    std::vector<float> layer_weights;
    /// The main card keeps its homes whatever room RAM has: for a model whose prompts stage the RAM experts on the card
    /// and never borrow its slots. False: where RAM is roomy the card holds copies only, which a long prompt borrows.
    bool keep_homes = false;
    /// Bytes of each segment the base arena of copies is mapped in, so a prompt or the caches can borrow part of it
    /// (ExpertTier::lend) and the rest keep their experts; 0: one allocation, which only lend_all gives up.
    uint64_t lend_segment = 0;
    /// Decode copies in the VRAM a first decode window leaves: ExpertTier::grow_decode opens rows of one empty slot per
    /// layer down to the free floor once a window has loaded its kernels and mapped its cache pages, and a prompt, an image
    /// or the caches take them back, the last first (release_row, release_next). Off: the size planned at the start stays.
    bool decode_rows = false;
    /// Misses the CPU takes before an even split of the rest. Zero selects the adaptive split.
    int cpu_first = 0;
    /// Window widths (bit w: a window of w rows) whose bus copies go to the experts with the most rows first, one copy
    /// then serving several rows; 0: the lookup's order.
    uint32_t fetch_by_rows = 0;
    /// The copies beside the base arena are seeded after a prompt from its last chunk's routes (note_prompt_routes), the
    /// profile's order among equals. Off: what the prompt took off the card comes back first, then the profile's order.
    bool prompt_seed = false;
    /// Requested device scratch slots for non-evicting fetch() transfers of cold RAM misses (0: off,
    /// fetch() claims permanent LRU slots as before). When > 0, all pinned RAM misses are eligible for PCIe fetch:
    /// misses that satisfy admit_uses/admit_margin claim a permanent slot, while cold misses stage into scratch
    /// without evicting hot resident experts. Callers must call release_fetch(main) after consuming fetched experts.
    int fetch_scratch = 0;
    /// The prompt path's host buffers, which are allocated before the RAM tier is sized beside them. Each is optional.
    struct Host {
        std::function<bool(std::string&)> open;                 ///< before the RAM tier is sized
        std::function<uint64_t()> bytes;                        ///< what `open` took
        std::function<bool(int, std::string&)> set_ring;        ///< space for a layer's file and drainable peer experts
        std::function<void()> ram_only;                         ///< no expert is left in the file
    } host;
    /// Host bytes the model will claim in RAM after tier sizing (such as a `--ple-io ram` n-gram table locked/touched
    /// in attach) that `host_available_memory` still counts as available; subtracted when sizing the RAM expert tier.
    uint64_t host_cache_keep = 0;
    uint64_t share_stride = 0;   ///< bytes between experts in a second card's prompt staging (the largest layer's)
    int share_max_tokens = 0;    ///< most tokens of a prompt chunk
    /// --route-tail-skip R and --route-prior LAMBDA (basalt/model/route_flags.hpp; 0 = off): the tier keeps the device
    /// table of the experts the GPUs hold that the model's decode windows route with (ExpertTier::publish_held).
    int route_tail_skip = 0;
    float route_prior = 0.0f;
};

// The word a model's weighted sum waits for on its own stream: armed with the value the sum was queued behind, the
// host writes it once the CPU pool's and any second card's rows landed - or on any way out of the block, so a stream
// never waits for good. The fence matters: what the host wrote before the word must be visible to the work queued
// behind it.
struct JoinWord {
    uint32_t* word = nullptr;
    uint32_t value = 0;
    bool armed = false;
    ~JoinWord() { raise(); }
    void raise() {
        if (!armed) return;
        std::atomic_thread_fence(std::memory_order_release);   // the rows before the word
        *(volatile uint32_t*) word = value;
        armed = false;
    }
};

/// The tier is the peer of every model that runs it (model/peer_hooks.hpp): each second card holds the second-card homes of
/// a block of layers and the prompt share of those layers.
class ExpertTier final : public model::PeerHooks {
public:
    static constexpr int kMaxK = 512;     ///< distinct experts one lookup holds (a window's rows times their routed experts, at most a layer's experts)
    static constexpr int kMaxWindow = 8;  ///< rows a Use names (start_cpu_rows / fetch_rows take wider windows)
    static constexpr int kMaxRows = 64;   ///< rows of the widest window the CPU's share quantizes

    /// The tier lookup of one layer's routed experts.
    struct Lookup {
        int k = 0;
        const uint8_t* dev[kMaxK] = {};    ///< device blob of an expert the VRAM tier holds, else null
        const uint8_t* peer[kMaxK] = {};   ///< device blob of an expert the second card holds or fetched, else null
        const uint8_t* host[kMaxK] = {};   ///< host blob of the others (and of those the second card fetched)
        int experts[kMaxK] = {};
        bool again[kMaxK] = {};            ///< a miss that repeats one from the last kPromoteWindow tokens
        bool fetched[kMaxK] = {};          ///< `dev` or `peer` is being copied in by `fetch`
        bool reading[kMaxK] = {};          ///<  is a RAM place a file read is filling (await_reads)
        bool dropped[kMaxK] = {};          ///< id -1: --route-tail-skip dropped the entry; nothing computes it
    };

    /// The window rows that use one looked-up expert: row i of token tok[i] is `row[i]` of the output rows.
    struct Use {
        int nt = 0;
        int tok[kMaxWindow] = {};
        int row[kMaxWindow] = {};
    };

    /// Which of a wide window's missed experts go over the bus (a row-aware split, model-independent). Missed expert i has
    /// `rows[i]` window rows; `copyable[i]` says its blob can be copied (pinned). The pool takes about as long for a missed
    /// expert whatever its rows (it streams the weights: `cpu_us`), the bus takes the blob's bytes over the link (`bus_us`),
    /// so both finish together when the bus has the share cpu_us / (cpu_us + bus_us) of the misses, counted in groups (all of
    /// them with `all_bus`). The experts with the MOST rows go first: their weights cross once and the card computes all their rows.
    /// An expert of more rows than `group_rows` is several groups of one blob; `groups_cap` bounds the groups the bus
    /// takes (the staging blobs). Sets `to_bus[i]`; returns the groups used.
    static int bus_by_rows(const int* rows, const uint8_t* copyable, int n, double cpu_us, double bus_us, bool all_bus,
                           int group_rows, int groups_cap, uint8_t* to_bus, double fraction = -1.0);

    explicit ExpertTier(ExpertTierSpec spec);
    ~ExpertTier();
    ExpertTier(const ExpertTier&) = delete;
    ExpertTier& operator=(const ExpertTier&) = delete;

    /// Main card bytes each arrangement leaves free.
    struct Reserve {
        uint64_t copies = 0;       ///< beside slots that are all copies, which a long prompt borrows
        uint64_t homes = 0;        ///< beside homes, which stay through a prompt at the full context
        uint64_t beside_homes = 0; ///< beside homes and the copies next to them, where a short prompt's workspaces fit
        uint64_t modules = 0;      ///< ... until a first token has loaded the kernel modules
    };
    /// Sizes the tiers and queues their experts' reads in `reads` (the start's one pass places them). `h_rows`: the mapped
    /// rows a second card shares with the CPU pool.
    bool open(const Reserve& reserve, float* h_rows, core::LoadPlan& reads, std::string& err);
    /// Once the experts have landed: the RAM tier pinned, the main card's copies seeded, and the slots beside the base arena
    /// planned once (an exact --expert-cache that does not fit stops the start here) and opened.
    bool attach(std::string& err);

    /// The tier's size is planned once, at the start (`attach`); nothing reads the free VRAM afterwards. A prompt
    /// borrows slots inside that total and gives the same number back.
    ///
    /// Gives the VRAM slots that the prompt path's workspaces occupy back to the driver (call before they are
    /// allocated); `grow` opens the planned slots beside the base arena again once they are free, with the experts a
    /// shrink or lend took off the card (most recently used first) and then the profile's ranked ones.
    void shrink();
    void grow();
    /// Bytes of the copies open beside the base arena (decode rows and planned copies): what a prompt can take back
    /// without the base arena.
    uint64_t copy_bytes() const { return row_bytes_ + (uint64_t) ext_per_layer_ * one_each_; }
    /// Copy bytes that release_next would return to meet a workspace shortfall, top row first.
    uint64_t borrow_bytes(uint64_t shortfall) const {
        uint64_t bytes = 0;
        for (auto it = rows_.rbegin(); bytes < shortfall && it != rows_.rend(); ++it) bytes += (*it)->bytes;
        return bytes < shortfall ? copy_bytes() : bytes;
    }
    /// The main card holds homes (which stay through prompts), not only copies.
    bool main_homes() const { return homes_.main > 0; }
    /// With ExpertTierSpec::decode_rows and an auto-sized tier: opens empty copy slots in the memory left after a decode
    /// window, in rows of one slot per layer down to the free floor, the last of the memory as one slot of each of the
    /// first layers it holds. The regular bus copies and promotions fill them. Call after a decode window; it plans once
    /// until a row goes back.
    void grow_decode(bool room_returned = false);
    /// Return borrowed prompt memory before decode, retaining the first window's capture headroom.
    void finish_prompt(bool completed = true);
    /// Returns every decode row; the slots planned at the start stay. False when none was open.
    bool release_decode();
    /// Returns the last decode row (something else needs the memory): false when none is open.
    bool release_row();
    /// Returns the next copies memory is needed from: the last decode row, and when none is open the planned copies.
    /// False when neither is.
    bool release_next();
    /// The server's low-memory state: the copies go back whole (lend_all) and no decode row opens until it ends, when the
    /// slots come back (reclaim, grow).
    bool set_low_memory(bool low, std::string& err);
    /// With ExpertTierSpec::prompt_seed: a prompt chunk routed `tokens` rows of `used` experts each through `layer`
    /// (`ids`, row after row); its last 128 rows are what the next seeding of the copies goes by.
    void note_prompt_routes(int layer, const int32_t* ids, int tokens, int used);
    /// A prompt chunk's distinct routed experts in `layer`: stamps every routed expert at a fresh tick (protecting
    /// resident RAM places while the chunk's shares read them) and records one lookup each on the tier's use scale.
    void stamp_prompt_chunk(int layer, const int* experts, int n);
    /// One file-backed expert admitted into the pinned RAM tier during a prompt chunk (`finish_prompt_admit` publishes it).
    struct PromptAdmit {
        int layer = -1;
        int expert = -1;
        int place = -1;
    };
    /// Claims a colder same-stride RAM victim for a prompt chunk's file miss `(layer, e)` when the file cache is open
    /// and `(layer, e)` beats `ram_victim(layer, true)` on empirical route share (breaking ties by lookup count and
    /// recency). Marks the claimed place `Reading` and returns its sub-page-aligned zero-copy `O_DIRECT` destination
    /// (`padded = true`), or null when no victim yields.
    uint8_t* admit_prompt_miss(int layer, int e, PromptAdmit& out);
    /// Releases `Reading` on `admitted[0..n)` after their `FileReads::wait()` returns; publishes their RAM places when `ok`.
    void finish_prompt_admit(PromptAdmit* admitted, size_t n, bool ok);
    /// A long prompt streams every expert to the main card and needs the card for its chunks: the slots that are
    /// copies go back whole, and reclaim() opens the same number again (an error if the card cannot hold them any
    /// more): empty, or with `restore` holding the experts the lend took off the card, the most recently used first,
    /// copied before it returns. Homes stay.
    void lend_all();
    bool reclaim(std::string& err, bool restore = false);
    /// Whether lend() can give up part of the base arena (ExpertTierSpec::lend_segment, copies, a segmented arena).
    bool partial_lend() const { return !live_.empty(); }
    /// Leaves `bytes` device bytes free above the floor by giving up the fewest slots: the ones beside the base arena,
    /// then each layer's last base slots in proportion to its share (the arena's tail holds every layer's last ones).
    /// First the most recently used experts of each layer move into the slots it keeps. False, with nothing given up,
    /// when all of them would not free that much (or without partial_lend). reclaim() maps them again (refilled with restore).
    bool lend(uint64_t bytes);
    /// An explicit new --vram-reserve-mib (`mib` < 0: the start's): the one time the size is planned again after the
    /// start. The slots that fit above the new reserve are opened; the response reports them.
    bool replan(int64_t mib, std::string& err);
    /// Main card bytes the tier, the caches and the prompt path leave free: --vram-reserve-mib, or `mib` once set
    /// (`mib` < 0: back to the start's). The arena is not resized here.
    void set_free_floor(int64_t mib);
    /// Shortfall above the reserve to map the next window and recover the slots previously backed on this card.
    uint64_t closed_wanted(uint64_t free_bytes, uint64_t growth = 0) const;
    uint64_t free_floor() const { return free_floor_; }
    /// --diag-tier-frozen: the start's placement holds, so a cache that grows never takes the tier's slots.
    bool frozen() const { return s_.diag_tier_frozen; }

    /// Routing evidence belongs to a conversation, independent of the physical GPU slot.
    using Slot = plan::SessionDemand::Slot;
    using Segment = plan::SessionDemand::Segment;
    void select_sessions(std::vector<Segment> next, bool prompt = false);
    size_t profile_bytes() const { return demand_.bytes(); }
    void save_profile(Slot& slot, uint8_t* dst);
    bool restore_profile(Slot& slot, const uint8_t* src, size_t bytes);
    void bind_conversations(ConversationCache* cache, size_t offset);
    void prepare_resume(const uint8_t* data, size_t bytes, int64_t remaining, size_t active);
    void log_routes(int layer, const int32_t* ids, int rows);
    void begin_token(int n_tokens = 1);
    /// A prompt starts. Decay the file cache's history, clear it for a fully resident tier.
    void forget_use();
    /// What a model gives the warm-up between two layers' CPU shares (core::CpuWarm): each layer's router rows
    /// [n_expert][n_embd] (the tier's n_embd) copied into host memory, F32 or BF16, how its scores rank, and where
    /// its routing adds one the per-expert bias (null: none).
    struct WarmSpec {
        std::function<bool(int layer, void* rows, std::string& err)> router;
        bool f32 = true;
        CpuWarm::Gate gate = CpuWarm::Gate::Softmax;
        std::function<const float*(int layer)> bias;
    };
    /// Builds the warm-up's predictor, once the experts are placed. Off unless BASALT_TIER_WARM asks for it ("gap": a
    /// job reads the experts its gap holds; a number: that many in every job): on the decodes measured so far the
    /// gap before a lookup is about as long as one pass over an expert, and the jobs cost more than they saved. A
    /// tier without a pool of its own (the split's two cards share one, driven from two threads), without RAM
    /// experts or with a width that is not whole 32-value blocks has none either; false only when a router could not
    /// be read.
    bool open_warm(const WarmSpec& spec, std::string& err);
    bool warms() const { return warm_ != nullptr; }
    /// What the warm-up has done: the gaps it timed, the jobs it ran in them, the jobs that ranked before their lookup,
    /// the experts those read and how many of them the lookup then left to the CPU.
    struct WarmCount {
        int64_t gaps = 0, jobs = 0, ranked = 0, read = 0, used = 0;
    };
    WarmCount warm_count() const { return {warm_gaps_, warm_jobs_, warm_ranked_, warm_read_, warm_used_}; }
    /// The gap before `layer`'s lookup, while its head runs on the card: the pool's parked workers score its router on
    /// `rows` rows of n_embd floats at `x` (the layer before's FFN input; they stay as they are until the workers have
    /// copied them, the first thing they do) and read the likeliest experts only RAM holds into the caches. `layer`'s
    /// queued copies have landed (pre_layer) and no share is running. The layer's lookup, or anything else that moves
    /// its experts, ends it. A job reads as many experts as the gap holds (or the number asked for): the gaps of
    /// windows of this many rows have been so long, the ranking took so long of them, and a pass over an expert takes
    /// what the pool's waves have shown. Where not even one fits behind the ranking the workers stay parked; the gaps
    /// are timed all the same.
    void warm_start(int layer, const float* x, int rows);
    void warm_stop();

    /// Looks up `ids[0..k)` of `layer` and stamps them as used. Finished copies land first. The file experts
    /// among them start reading into the RAM tier (`reading`). An id of -1 (route_tail_skip dropped it) is `dropped`: no
    /// source, no stamp, and fetch, promote and the CPU's share pass it by.
    bool lookup(int layer, const int32_t* ids, int k, Lookup& lk, std::string& err);
    /// The reads the last lookup started have landed.
    bool await_reads(std::string& err);
    /// The CPU's share: the experts of `lk` without a device blob, over the activation `x` (n_embd floats, host).
    /// Row i of `rows` (n_embd floats each) gets expert i's output. Started here, it runs on the pool's workers while
    /// the caller launches the GPUs' shares; finish_cpu joins it. `lk` and `rows` stay as they are until then.
    /// `reading` picks the experts being read instead of the others: they start once finish_cpu and await_reads returned.
    /// `activation_ready` (optional): the caller's flag that `x` is already quantized for the CPU, shared only between the
    /// calls of this same layer and token; the first call that runs sets it and the next reuses the activation.
    void start_cpu(int layer, const float* x, const Lookup& lk, float* rows, bool reading = false,
                   bool* activation_ready = nullptr);
    /// The same over a window: `x` holds a row per token and each expert i runs over the rows `use[i]` names, into those
    /// rows of `rows`.
    void start_cpu_window(int layer, const float* x, const Lookup& lk, const Use* use, float* rows, bool reading = false);
    /// The same over a window of up to kMaxRows rows: expert i runs over the entries [start[i], start[i + 1]), entry j being
    /// token tok[j]'s row and output row row[j]. An expert of more rows than a CPU job takes is several jobs of one blob.
    void start_cpu_rows(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row, float* rows,
                        bool reading = false);
    void finish_cpu();
    /// finish_cpu, await_reads and the experts of `lk` a file read is filling in one: each of those is computed as soon
    /// as its own blob has landed, inside the batch the pool is still running for the others (no barrier, no wait for
    /// the whole read batch), and the ones that land after it in batches of what has landed by then. `x`, `start`,
    /// `tok`, `row` and `rows` as start_cpu_rows takes them; a null `start` is a single token's lookup, as start_cpu
    /// (expert i's one row is row i). Returns once every such row is written; false when a read failed.
    bool finish_cpu_reads(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                          float* rows, std::string& err);
    /// The promotions' copies, and the second card's exchanges, wait for the bus to idle: mark_gap notes the point of
    /// `main` (a layer's sum) they start behind, and pump issues up to `pieces` promotion pieces there, scaled by the
    /// link rates for a second card, after the next launches went out (the next
    /// layer's head; at the window's end, its output), so they do not take the host memory's bandwidth from the CPU's
    /// share and the bus copies of a layer's misses. A copy queued after them on another stream (a layer's bus fetch)
    /// waits for one piece at most. Before a lookup, publish completed copies and fence exclusive exchanges.
    void mark_gap(cudaStream_t main);
    void pump(int layer, int pieces);
    /// Prepares `layer` before its router/head runs so resident slot pointers in `dev_res_ptrs(layer)` are settled.
    void pre_layer(int layer, int pieces) { pump(layer, pieces); }
    /// Device-accessible array [n_expert] of resident device blob pointers (0 when not in main VRAM) for `layer`.
    const uint64_t* dev_res_ptrs(int layer) const {
        return d_res_ptr_ ? d_res_ptr_ + (size_t) layer * n_expert_ : nullptr;
    }
    /// Lookup for a layer whose pending copies were already landed by pre_layer().
    bool lookup_landed(int layer, const int32_t* ids, int k, Lookup& lk, std::string& err);
    /// `layer`'s queued copies (promotions, second card moves) go out whole once `ev` (an event of any card) is reached:
    /// a model whose windows read the places from tables of their own, which keep the experts where they were until
    /// the copies land, issues them behind the layer's experts in the next window and lands them (settle) after it.
    void issue_after(int layer, cudaEvent_t ev);
    static constexpr int kAllPieces = 1 << 20;
    /// Starts the bus share of ready pinned misses in `lk` (never a slot a file read is filling). Those
    /// experts get a device blob in `lk`, marked `fetched`, so the GPU computes them while the CPU does the rest. With a
    /// second card, core::policy::peer_bus_count of them cross its own link into its scratch slots instead (`peer`, marked
    /// `fetched`); their VRAM tier copies follow off the token path. How many the main card's link started; `await_fetch`
    /// makes `main` wait for them. `use` and `width` (a window's rows per expert and its row count): with
    /// ExpertTierSpec::fetch_by_rows naming that width and no second card, the experts with the most rows go first.
    int fetch(int layer, Lookup& lk, const Use* use = nullptr, int width = -1);
    /// fetch over a window of up to kMaxRows rows: expert i has the rows [start[i], start[i + 1]) of the window's entries.
    int fetch_rows(int layer, Lookup& lk, const int* start, int width = -1, const int* tok = nullptr);
    void await_fetch(cudaStream_t main);
    /// Marks the point on `main` after which the last fetch()'s non-evicting scratch slots may be overwritten by a
    /// subsequent layer's fetch(). No-op when fetch_scratch is 0 or the last fetch used no scratch slot.
    void release_fetch(cudaStream_t main);
    /// Queues the pinned misses the CPU computed that missed before within kPromoteWindow tokens for a copy into the
    /// VRAM tier (side stream, off the token path, in pieces).
    void promote(int layer, const Lookup& lk);
    /// Queues the pinned misses of a window that satisfy the early-row / multi-row filter (min_tok <= 1 || nt >= 2).
    void promote_window(int layer, const Lookup& lk, const Use* use);
    void promote_rows(int layer, const Lookup& lk, const int* start, const int* tok);

    /// The copies under way land: every expert is in its place. A prompt reads the places, so it comes first.
    void settle();
    /// Where a resident copy of (layer, e) lives: a main card slot, a second card slot or the pinned RAM tier; all null
    /// when only the file has it. Read-only: no stamp, no promotion.
    struct Source {
        const uint8_t* dev = nullptr;
        const uint8_t* peer = nullptr;
        const uint8_t* pinned = nullptr;
    };
    Source locate(int layer, int e) const;
    /// Strided copies must stay in one RAM allocation. A peer swap can
    /// return an expert to another layer's spare of the same stride.
    bool same_ram_span(int layer, int a, int b) const {
        const auto* places = ram_idx_.data() + (size_t) layer * n_expert_;
        return places[a] >= 0 && places[b] >= 0 && places[a] / (cover_ + 1) == places[b] / (cover_ + 1);
    }
    /// Prices and observed demand used to plan a prompt after settling the tier.
    const prefill::ShareRates& share_rates(int layer) const { return rates_[layer]; }
    // Keep timing samples for the report. Reproducible plans use the same link prior as decode.
    plan::PoolPrice planning_price() const { return s_.reproducible ? plan::PoolPrice{} : cpu_price(); }
    double file_bytes_per_second(const FileReads::Stats* prompt = nullptr) const {
        if (s_.reproducible) return rates_.empty() ? 0.0 : rates_.front().link0;
        const auto& io = prompt && prompt->read_us > 0 ? *prompt : reads_.stats();
        return io.read_us > 0 ? (io.direct_bytes + io.cached_bytes) * 1e6 / io.read_us : load_bytes_s_;
    }
    /// The expert bytes the CPU pool reads a second: from its measured waves (cpu_price), and until one has run from the
    /// share the bus and the pool settled at.
    double cpu_bytes_per_second(int layer, int rows) const {
        if (const plan::PoolPrice price = planning_price(); price.measured()) return price.bytes_per_ms() * 1e3;
        const double bus = bus_share_[policy::bus_regime(rows)].load(std::memory_order_relaxed);
        return (rates_[layer].link0 + rates_[layer].link1) * (1 - bus) / bus;
    }
    /// What the pool's waves have shown a pass over a blob and a row's products to cost (plan::PoolPrice).
    plan::PoolPrice cpu_price() const {
        std::lock_guard<std::mutex> g(price_mu_);
        return cpu_price_;
    }
    /// A wave of the tier's pool that a model's prompt path ran itself (plan::PoolPrice::add's arguments).
    void note_cpu_wave(double ms, double blob_bytes, std::span<const int> jobs_by_rows, double link_ms, double staged_blobs) {
        std::lock_guard<std::mutex> g(price_mu_);
        cpu_price_.add(ms, blob_bytes, jobs_by_rows, link_ms, staged_blobs, pool_ ? pool_->active_workers() : 1);
    }
    /// Routes still live between prompt chunks, before finish_prompt seeds the copies.
    const uint16_t* prompt_routes(int layer) const {
        return prompt_hits_.empty() ? nullptr : prompt_hits_.data() + (size_t) layer * n_expert_;
    }
    const uint32_t* observed_routes(int layer) const {
        return observed_.empty() ? nullptr : observed_.data() + (size_t) layer * n_expert_;
    }
    uint64_t observed_total(int layer) const {
        return layer >= 0 && (size_t) layer < observed_total_.size() ? observed_total_[(size_t) layer] : 0;
    }
    int reopening_copies() const { return ext_per_layer_ ? 0 : (int) ext_n_; }
    int recent_uses(int layer, int e) const {
        return looks_.empty() ? 0 : looks_[(size_t) layer * n_expert_ + e];
    }
    /// The expert at place `r` of the layer's routing order (the profile's, the most routed first; the file's own without one).
    int ranked(int layer, int r) const;
    /// The host bytes of (layer, e): its pinned RAM place, else the mapped file when the file holds experts; null when
    /// neither has it (it is on a card).
    const uint8_t* host_blob(int layer, int e) const;
    /// The first second card (null without any): for "is there a second card" questions; per-layer work takes peer_for.
    core::PeerExperts* peer() const {
        for (const auto& p : peers_) if (p) return p.get();
        return nullptr;
    }
    std::vector<model::ModelSession::PeerState> peer_state() const;
    model::Result change_peer(int device, bool attach, int64_t reserve_mib);
    bool refill_peers();
    /// The second card that holds `layer`'s second-card homes (each card owns a block of layers), or null.
    core::PeerExperts* peer_for(int layer) const {
        return peers_.empty() ? nullptr : peers_[(size_t) layer_card_[(size_t) layer]].get();
    }
    /// Every second card, in block order (for work each card does once, such as loading kernel modules).
    std::vector<core::PeerExperts*> peers() const {
        std::vector<core::PeerExperts*> active;
        for (const auto& p : peers_) if (p) active.push_back(p.get());
        return active;
    }
    /// The first second card's share of a prompt chunk's experts; null without a second card.
    prefill::PeerShare* peer_share() const {
        for (const auto& s : shares_) if (s && s->is_open()) return s.get();
        return nullptr;
    }
    /// The share of `layer`'s prompt experts, opened on peer_for(layer)'s card; null without a second card.
    prefill::PeerShare* share_for(int layer) const {
        auto* share = shares_.empty() ? nullptr : shares_[(size_t) layer_card_[(size_t) layer]].get();
        return share && share->is_open() ? share : nullptr;
    }
    /// Of a prompt layer's experts in pinned RAM (`ram_rows`, in the order the second card takes them), how many the second
    /// card computes beside its own experts' `peer_rows`, against the main card's `main_rows` and bus bytes `main_bytes`, at
    /// the layer's prices (prefill::peer_take). In a ringed chunk of `tokens` rows the main card's link reads ahead while
    /// the layer's attention runs, `pre_route_cycles` main card SM-cycles a row.
    int peer_take(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
                  int tokens, double pre_route_cycles) const;
    kernels::cpu::ExpertPool* pool() const { return pool_.get(); }
    /// The pool itself, shared: a second tier opens with ExpertTierSpec::shared_pool set to this and joins it (the
    /// split's two cards run one CPU worker budget).
    const std::shared_ptr<kernels::cpu::ExpertPool>& pool_shared() const { return pool_; }
    const kernels::cpu::NativeFmt& fmt(int layer) const { return fmt_[(size_t) layer]; }

    /// The VRAM slots open now, every layer's.
    int64_t slots() const { return live_base() + (int64_t) n_layers_ * ext_per_layer_ + row_slots_; }
    /// The experts the GPUs hold now: the main card's (the caller's device) and each second card's slots and the VRAM their
    /// slots take; and the slots' sum, what the engine reports as its expert slots.
    struct CardSlots { int device = 0; int64_t slots = 0; uint64_t bytes = 0; };
    std::vector<CardSlots> slots_by_card() const;
    int64_t gpu_slots() const;
    /// The bytes of the pinned RAM tier's places, every layer's.
    uint64_t ram_bytes() const;

    /// The lossy routing flags (ExpertTierSpec::route_*) this tier applies: 0 when off, or when every expert is held by a
    /// GPU (attach switches them off then, as nothing would be skipped and a bonus for every expert changes a biased choice).
    int route_tail_skip() const { return route_tail_skip_; }
    float route_prior() const { return route_prior_; }
    bool route_lossy() const { return route_tail_skip_ > 0 || route_prior_ > 0.0f; }
    /// A decode window starts: the device table of the experts the GPUs hold now (a main card or second card slot) goes
    /// out on `stream` for the window's routers, the layers that changed since the last window. Copies that land during
    /// the window count from the next one. Only with route_lossy().
    void publish_held(cudaStream_t stream);
    /// `layer`'s held table as the routing kernels read it (empty without route_lossy()).
    kernels::ResidentTabs held_tabs(int layer) const;
    /// The tail skip's counters (basalt/kernels/route_lossy.hpp), device; null without route_lossy().
    unsigned long long* route_counts() const { return route_counts_; }
    /// n_embd zeros on the main card: the output row of a dropped entry.
    const float* zero_row() const { return zero_row_; }

    void report(const char* tag) const;
    /// The routed experts so far: hits of the main card's slots, those plus the CPU's, a bus copy's or the second card's.
    int64_t hits() const { return hits_; }
    int64_t peer_hits() const { return peer_hits_; }
    int64_t lookups() const { return hits_ + cpu_; }
    int64_t offloaded() const { return fetched_ + peer_hits_; }
    /// Of the CPU's, those read from the file.
    int64_t file_lookups() const { return file_hits_; }
    /// True when every expert of every layer in this tier currently resides on the main card.
    bool all_on_main() const;
    /// The experts only the file holds.
    program::ExpertSpill spill() const;
    /// The server's expert map: the sample's pairs of all, each one's home and its lookups since the last call (the first
    /// call starts counting them).
    void expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed);
    /// What `PROBE rates` measures: this tier's pool, RAM blobs, formats and second card.
    void probe_env(program::ProbeEnv& env);

private:
    bool plan_ext(std::string& err);
    bool reopen_base(int64_t n, std::string& err);
    /// A slot's copy on its way. `out` >= 0: the home it replaces is on its way to RAM place `place`.
    struct Pending {
        int layer, expert, slot, event;
        int out = -1, place = -1;
        int old = -1;   ///< a backed copy, readable until the first write
        bool fetch = false;
    };
    /// A promotion whose copies wait for an idle bus: the home's bytes out to `home_to` (on the out stream), then `src`
    /// into `dst` once they are out.
    struct Queued {
        Pending p;
        uint8_t* dst;
        const uint8_t* src;
        uint8_t* home_to;
        uint64_t bytes, off = 0, home_off = 0;
        // A replayed window fences in layer order. Wait for the old reader too.
        int fence_layer(int experts) const {
            return p.old < 0 ? p.layer : std::max(p.layer, p.old / experts);
        }
    };
    /// `in` on its way into the second card's `slot`, its pieces waiting for an idle bus; `out`, which held it, on its
    /// way to RAM place `place`: the slot's bytes out to `to` first, then `from` in.
    struct PeerMove {
        int layer, in, out, slot, place;
        uint8_t* to;
        const uint8_t* from;
        uint64_t bytes, out_off = 0, in_off = 0;
        int64_t out_mark = -1, in_mark = -1;
        bool retired = false;   ///< the old owner is now readable in RAM
        bool copy = false;      ///< both experts retain their RAM places
    };
    /// Issue up to `pieces` on both links. Only an explicit layer fence or an unsecured home forces a flush.
    void issue(int layer, int pieces, bool flush_layer = false);
    void issue_peer(int layer, int pieces, bool settle = false);
    /// The copies queued for `layer` (or every layer) land: the experts take their places.
    void land(int layer);
    void land_all(bool settle = false);
    void apply(const Pending& p);
    void apply(const PeerMove& m);
    bool load_ram(core::LoadPlan& reads, std::string& err);
    bool land_ram(std::string& err);
    bool open_share(size_t card, std::string& err);
    bool open_peer_slots(size_t card, int per_layer, uint64_t keep, std::string& err);
    struct Seed {
        int layer, expert, slot, place;
    };
    struct LivePeer {
        int64_t reserve_mib = 0;
        double refill_h2d = 0;   ///< bytes/s measured on the first real copy if the startup probe was skipped
        size_t resident = 0;
        int64_t mark = -1;
        std::vector<Seed> pending;   ///< submitted DMA, invisible to lookups until the fence
        std::unique_ptr<FileReads> reader;
        uint8_t* stage = nullptr;    ///< only when no eligible expert is pinned
        Seed cold{};
    };
    std::vector<LivePeer> live_peers_;
    std::vector<uint8_t> seeding_;   ///< [layer * n_expert + e] reserved for a peer
    bool refill_peer(size_t card, std::string& err);
    bool drain_peer(size_t card, std::string& err);
    void release_seed(const Seed& seed);
    void close_seed(size_t card);
    int peer_local(int layer, int index) const;
    int peer_width() const;
    void fill_share_rates();
    // model::PeerHooks: each second card's plain slots and prompt share, the blocks dealt by the rooms they leave
    bool peer_card(size_t card, int device, std::string& err) override;
    uint64_t peer_room(size_t card) const override;
    model::PeerSpec peer_spec() const override;
    bool peer_place(const model::PeerPlacement& p, std::string& err) override;
    std::string peer_main() const override;
    float* peer_rows_ = nullptr;            ///< mapped rows shared with the CPU pool over the tier lifetime
    int main_homes_ = 0;                    ///< the homes the main card can hold, while open() runs
    bool load_rank(std::string& err);
    bool open_extension();
    /// [layer] the experts a shrink, lend or lend_all took off the card that no restore has put back, the most recently used
    /// first. A displaced id belongs to its logical layer regardless of the physical slot.
    std::vector<std::vector<int32_t>> recall_;
    void recall(int idx);
    /// Fills empty copies from fresh routes and recall, then with `ranked_too` the profile's order, and waits for
    /// the copies (a placement the next lookup sees whatever the timing).
    void restore(bool ranked_too, bool after_prompt = false);
    bool pinned(int layer, int e) const { return ram_idx_[(size_t) layer * n_expert_ + e] >= 0; }
    /// Reserves same-stride RAM places outside the lookup and starts the file reads.
    int ram_victim(int layer, bool prompt = false) const;
    void retire_fetches();
    bool prompt_yields_before(int a, int b) const;
    bool ram_yields_before(int a, int b) const;
    bool read_misses(int layer, const int32_t* ids, int k, bool* reading, std::string& err);
    uint64_t file_offset(int layer, int e) const;
    uint8_t* ram_place(int layer, int place, int e) const;
    const uint8_t* blob_of(int layer, int e) const;
    const uint8_t* slot_ptr(int32_t slot) const;
    /// The first slot number of the decode rows: they are numbered after the base arena and the planned copies.
    int64_t rows_begin() const { return base_slots() + (int64_t) n_layers_ * ext_per_layer_; }
    uint64_t slot_total() const { return (uint64_t) (rows_begin() + row_slots_); }   ///< slot numbers in use
    /// Opens a row of empty copies from the free VRAM above `keep`: a slot of every layer, or with `layers` < 0 one of
    /// each of the first layers the memory holds. False when it does not fit.
    bool open_row(int layers, uint64_t keep);
    /// Closes the last row (settled before): its experts are no longer in VRAM.
    void close_top_row();
    /// Tells the server the slots the GPUs hold now.
    void publish_slots() const;
    /// Copies (layer, e) from `src` into the least recently used free slot of the layer; the slot, or -1. With `homes_too`
    /// that slot may be a home's, when the layer has a free RAM place for it. `whole`: one copy, for a layer that waits
    /// on it; else pieces, which let a waited copy pass. With `later` the pieces wait in the queue for pump.
    int32_t claim(int layer, int e, const uint8_t* src, cudaStream_t stream, bool homes_too = false, bool whole = false,
                  bool later = false, int32_t target = -1);
    /// The free slot of the layer's main card share that gives way first (the least recently used; with victim_half_life the
    /// least looked up, skipping experts this very lookup uses), or -1; `best` gets its last use (the current tick when
    /// every slot is in use by this lookup).
    int32_t oldest_slot(int layer, bool homes_too, uint64_t& best) const;
    void plan_window(int64_t remaining = 0);
    void index_vacancies(bool local = false);
    void fill_empty(plan::Migration::Window& w, std::vector<int>& location);
    bool queue_peer(int in, int out, int slot);
    int spare_index(int layer) const;
    void return_spare(int place);
    int slot_layer(int32_t slot) const;
    bool mapped(int32_t slot, int layer) const;
    double demand_score(int idx) const;
    std::vector<double> demand_scores() const;
    void promote_entry(int layer, const Lookup& lk, int i);

    const ExpertTierSpec s_;
    int home_guard_ = 0;
    core::ExpertCache cache_;
    int n_layers_ = 0, n_expert_ = 0;
    int64_t per_layer_ = 0;                 ///< VRAM slots per layer in the base arena (their mean, with layer_weights)
    std::vector<int64_t> base_lo_;          ///< [layer] its first base arena slot; [n_layers] the arena's size
    /// The base arena's layout for `per_layer` slots a layer on average: the layers' shares (set_base), each layer's, all.
    void set_base(int64_t per_layer);
    int64_t base_n(int layer) const { return base_lo_[(size_t) layer + 1] - base_lo_[(size_t) layer]; }
    int64_t base_slots() const { return base_lo_.empty() ? 0 : base_lo_.back(); }
    /// Opens the base arena for `per_layer` slots a layer on average (set_base), segmented with ExpertTierSpec::lend_segment.
    bool open_base(int64_t per_layer, std::string& err);
    /// With a segmented arena: [base slot] its place in the arena, each layer's k-th slot at depth (k + 1/2) / base_n, so
    /// cutting the arena's tail leaves every layer a prefix of its slots in proportion to its share. Empty: the slot's own.
    std::vector<int32_t> phys_;
    /// With a segmented arena: [layer] its base slots mapped now (a prefix); empty without one (all of base_n).
    std::vector<int64_t> live_;
    int64_t live_n(int layer) const { return live_.empty() ? base_n(layer) : live_[(size_t) layer]; }
    int64_t live_base() const;
    void count_live();
    /// Moves the most recently used experts of each layer into its first keep[layer] base slots and clears the rest.
    void keep_hottest(const std::vector<int64_t>& keep, int64_t first_closed);
    core::ExpertCache ext_;                 ///< slots beside the base arena, open only while no prompt workspace is
    int64_t ext_per_layer_ = 0;             ///< slots each layer owns in `ext_`
    /// Decode copies in the spare VRAM (ExpertTierSpec::decode_rows): one slot of each of layers [0, layers), a full row
    /// every layer's.
    struct Row {
        core::ExpertCache cache;
        int layers = 0;
        uint64_t bytes = 0;
    };
    std::vector<std::unique_ptr<Row>> rows_; ///< opened after a decode window, closed last first
    std::vector<int64_t> row_first_;        ///< [row] its first slot; slot row_first_[r] + l is layer l's
    int64_t row_slots_ = 0;                 ///< the rows' slots
    uint64_t peak_row_bytes_ = 0;           ///< decode copies that have actually fit since the last replan
    uint64_t row_bytes_ = 0;                ///< the rows' bytes
    bool decode_rows_calibrated_ = false, rows_borrowed_ = false;
    bool decode_plan_pending_ = true;       ///< grow_decode has rows to plan (the start, or a row went back)
    bool low_memory_ = false;               ///< set_low_memory: no decode row opens
    std::vector<uint16_t> prompt_hits_;     ///< [layer * n_expert + e] routes of the last prompt chunk's last rows (prompt_seed)
    std::vector<uint32_t> observed_;        ///< [layer * n_expert + e] decaying empirical route counts across prompt and decode
    std::vector<uint64_t> observed_total_;  ///< [layer] sum of observed_ in layer
    void note_observed(int layer, int e);
    bool ram_queued_ = false;               ///< the RAM tier's reads are in the start's pass
    std::chrono::steady_clock::time_point ram_t0_{};
    int64_t ext_n_ = 0;                     ///< the slots per layer `grow` opens in `ext_`: planned at the start (and by replan)
    int64_t exact_per_layer_ = 0;           ///< an exact --expert-cache, per layer; 0 when auto
    int64_t lent_per_layer_ = 0;            ///< base slots given up by lend_all(), 0 when none
    int64_t planned_per_layer_ = 0;         ///< the base slots a reclaim opens again when they fit (the largest lent)
    std::vector<int32_t> res_;              ///< [layer * n_expert + e] VRAM slot or -1
    std::vector<uint64_t> stamp_;           ///< [layer * n_expert + e] last use
    std::vector<uint16_t> looks_;           ///< [layer * n_expert + e] decaying lookup counts
    std::vector<int32_t> owner_;            ///< [slot] global expert id held or incoming, or -1
    std::vector<uint8_t> busy_;             ///< [slot] a promotion is copying into it
    std::vector<Pending> pending_;          ///< issued copies not landed yet
    std::vector<Queued> queue_;             ///< promotions not yet fully issued, oldest first
    std::vector<PeerMove> peer_moves_;      ///< second card exchanges not landed yet, oldest first
    std::vector<std::vector<int32_t>> peer_owner_;   ///< [physical layer][offset] global expert id
    std::vector<cudaEvent_t> events_;       ///< [event] behind a copy's last piece in
    std::vector<cudaEvent_t> out_events_;   ///< [event] behind the last piece out of the home a promotion replaces
    std::vector<int> free_events_;
    int claims_ = 0;                        ///< copies claimed since the last begin_token (at most claim_cap_)
    int64_t claim_cap_ = 0;
    double load_bytes_s_ = 0;
    int64_t peer_promoted_ = 0;
    std::atomic<int> window_tokens_{1};     ///< the rows of the window being fetched (begin_token), at least one
    /// [bus_regime] the bus's share of the misses (core::policy::kBusShare*): where the PCIe bus(es) and the CPU experts
    /// split a window, learned without a sync from finish_cpu's non-blocking query of fetch_ev_ (and peer fetch_ev_)
    std::atomic<float> bus_share_[core::policy::kBusRegimes] = {{core::policy::kBusShareInit}, {core::policy::kBusShareInit}};
    bool window_fetched_ = false;         ///< a fetch in this window already samples the bus
    std::atomic<bool> fetch_active_{false}; ///< the last fetch started bus copies; finish_cpu observes their events once
    bool fetch_main_ = false;               ///< the last active fetch recorded fetch_ev_ on the main card
    core::PeerExperts* fetch_peer_ = nullptr; ///< the last active fetch started copies on this peer card (or null)
    cudaStream_t copy_stream_ = nullptr;    ///< promotions, off the token path
    cudaStream_t out_stream_ = nullptr;     ///< the homes they replace, out to RAM beside them
    cudaStream_t fetch_stream_ = nullptr;   ///< copies a layer waits for (high priority)
    cudaEvent_t fetch_ev_ = nullptr;
    cudaEvent_t fetch_done_ev_ = nullptr;   ///< recorded on main after fetched scratch blobs are consumed
    uint8_t* fetch_scratch_ = nullptr;      ///< non-evicting scratch blobs for cold RAM misses (ExpertTierSpec::fetch_scratch)
    uint64_t fetch_scratch_stride_ = 0;
    int fetch_scratch_cap_ = 0;
    bool fetch_scratch_used_ = false;
    bool fetch_scratch_released_ = false;
    cudaEvent_t gap_ev_ = nullptr;          ///< the main stream's point the pumped pieces start behind
    cudaEvent_t head_ev_ = nullptr;
    cudaStream_t gap_stream_ = nullptr;
    bool gap_started_ = false, head_recorded_ = false, first_reported_ = false;
    double head_ms_ = 0, previous_head_ms_ = 0, total_head_ms_ = 0, total_cover_ms_ = 0;
    uint64_t covered_windows_ = 0;
    bool gap_marked_ = false;               ///< gap_ev_ was recorded for the next pump
    uint64_t tick_ = 0, window_tick_ = 0;
    uint64_t one_each_ = 0, reserve_ = 0, modules_ = 0;
    uint64_t start_floor_ = 0, free_floor_ = 0;
    int64_t cap_per_layer_ = -1;            ///< --expert-cache or the diagnostic's slots per layer, -1 when neither

    std::vector<core::RamAllocation> ram_allocations_;
    std::vector<core::RamPin> ram_pins_;    ///< [layer] what each span's pin got
    std::vector<uint64_t> ram_stride_;     ///< [layer] bytes reserved for one interchangeable place
    std::vector<uint8_t*> ram_;             ///< [layer] cover_ + 1 pinned expert slots (the last starts as the spare)
    core::policy::Homes homes_;
    std::vector<std::pair<int32_t, int32_t>> global_order_;
    std::map<uint64_t, std::vector<int>> vacancies_;
    std::vector<int32_t> rank_;             ///< [layer * n_expert + rank] expert; empty: the file's order
    int cover_ = 0;                         ///< experts per layer in the RAM tier
    // Physical places keep their original allocation even when another layer owns them.
    std::vector<int32_t> ram_idx_;          ///< [layer * n_expert + e] global place or -1
    std::map<uint64_t, std::vector<int>> ram_classes_;   ///< stride -> layers
    enum : uint8_t { Moving = 1, Reading = 2, MainFetch = 4, PeerFetch = 8, Seeding = 16 };
    std::vector<uint8_t> ram_busy_;         ///< [place] transfers holding the place
    std::vector<int32_t> reading_places_;
    struct FetchSource { int32_t place; core::PeerExperts* peer; };
    std::vector<FetchSource> fetching_;
    int ram_floor_ = 0;
    uint64_t windows_ = 0;
    std::vector<int32_t> spare_;            ///< free places by physical stride, -1 while borrowed
    uint64_t token_ = 0;
    platform::MappedFile file_;             ///< the experts section
    core::FileReads reads_;                       ///< open when the file holds experts and the RAM tier caches them
    std::vector<core::FileReads::Blob> blobs_;    ///< the reads of the last lookup
    std::vector<uint16_t> uses_;            ///< [layer * n_expert + e] uses with an explicit admission threshold
    int64_t read_ = 0;                      ///< experts read into the RAM tier
    uint64_t host_bytes_ = 0;               ///< what the model's host buffers took
    std::vector<std::unique_ptr<core::PeerExperts>> peers_;   ///< [card] the second cards, each holding blocks_'s layers
    std::vector<std::unique_ptr<prefill::PeerShare>> shares_; ///< [card] the prompt share on the same card
    core::policy::PeerBlocks blocks_;             ///< card c holds the second-card homes of layers [lo[c], hi[c])
    std::vector<int> layer_card_;           ///< [layer] its card in peers_ / shares_
    std::vector<prefill::ShareRates> rates_;    ///< [layer]
    std::vector<kernels::cpu::NativeFmt> fmt_;   ///< [layer]
    std::shared_ptr<kernels::cpu::ExpertPool> pool_;   // the tier's own, or ExpertTierSpec::shared_pool with a layer split
    uint8_t* act_ = nullptr;                ///< the quantized activation the CPU jobs share, kMaxRows rows of act_stride_
    size_t act_stride_ = 0;                 ///< bytes per token's activation (native_act_stride)
    static constexpr int kMaxJobs = kMaxK + kMaxRows * 8 / kernels::cpu::MAXT;   ///< a window's experts, split in jobs of MAXT rows
    kernels::cpu::ExpertJobMulti cpu_jobs_[kMaxJobs];   ///< the CPU share started and not yet joined
    int cpu_jobs_n_ = 0;                    ///< its jobs
    bool cpu_batch_active_ = false;         ///< true iff this tier's start_cpu* holds pool_'s batch gate
    bool act_done_[kMaxRows] = {};          ///< the rows of act_ the last start_cpu* quantized, of lookup act_tick_
    uint64_t act_tick_ = 0;
    int32_t read_blob_[kMaxK] = {};         ///< [lookup index] its blob in the lookup's file reads (reading), else -1
    /// The pool's price, from the shares finish_cpu joined (the joiner's thread writes it, the lookups' reads it).
    mutable std::mutex price_mu_;
    plan::PoolPrice cpu_price_;
    std::chrono::steady_clock::time_point cpu_t0_{};   ///< when the running share was published
    int wave_jobs_[kernels::cpu::MAXT + 1] = {};   ///< its jobs by their rows
    double wave_blob_bytes_ = 0;            ///< its layer's blob
    std::atomic<uint64_t> dma_epoch_{0};
    uint64_t wave_epoch_ = 0;
    bool wave_background_ = false;
    int wave_staged_ = 0;                   ///< the bus copies the lookup's fetch started beside it ...
    double wave_link_ms_ = 0;               ///< ... and the time their link needs for them
    /// A layer's pinned misses over the links and the pool (plan::MultiBusEqualizer), where the bus stages into scratch
    /// and no explicit CPU floor is set; BASALT_TIER_EQUALIZER=0 keeps the learned share of the count.
    plan::MultiBusEqualizer split_;
    std::vector<int64_t> split_rows_;
    std::vector<double> split_pool_ms_;
    bool equalize_ = true;
    double memory0_ = 0;                    ///< the main card's memory bytes per second
    int64_t split_layers_ = 0, split_main_ = 0, split_peer_ = 0, split_cpu_ = 0;
    void observe_layers();
    void end_routes();
    void observe_demand();
    void predict_demand();
    void protect_parked(int rows);
    void count_routes(int layer, const Lookup& lk, const Use* use, const int* start, const int* tok);
    plan::SessionDemand demand_;
    std::vector<Segment> next_, active_;
    std::vector<plan::SessionDemand::Active> hot_;
    bool prompting_ = false, routed_ = false;
    ConversationCache* conversations_ = nullptr;
    size_t profile_offset_ = 0;
    moe::ParkedDemand parked_;
    plan::SessionDemand::Profile wake_;
    int main_device_ = -1;
    int64_t resumes_ = 0, restored_ = 0;
    plan::LayerLedger ledger_;
    plan::Migration::Window prices_;
    plan::Migration migration_;
    plan::Migration::Cadence cadence_;
    uint64_t plan_rounds_ = 0, refill_moves_ = 0, retained_fetches_ = 0;
    double submit_ms_ = 0;
    std::vector<double> memory_ms_;
    int wave_layer_ = -1, read_layer_ = -1;
    void note_wave();
    void calibrate_pass();
    bool background_busy() const;
    void count_wave(int layer);
    /// The warm-up: its predictor, the places it asks (a card's experts; the pinned ones no transfer holds), the layer
    /// a job is armed for, and what became of the jobs.
    struct WarmPlaces final : CpuWarm::Source {
        const ExpertTier* tier = nullptr;
        bool on_gpu(int layer, int e) const override { return tier->held(layer, e); }
        const uint8_t* host_blob(int layer, int e) const override;
    };
    std::unique_ptr<CpuWarm> warm_;
    WarmPlaces warm_places_;
    bool warm_live_ = false, warm_ran_ = false;
    int warm_layer_ = -1, warm_rows_ = 0;
    int warm_forced_ = 0;                   ///< BASALT_TIER_WARM=<n>: every job reads n experts, whatever the gap
    std::chrono::steady_clock::time_point warm_t0_{};
    /// [rows] the gap from a layer's settled places to its lookup and the part of it a job's ranking took, ms, the
    /// latest as much as all before
    float warm_gap_ms_[kMaxRows + 1] = {}, warm_rank_ms_[kMaxRows + 1] = {};
    int64_t warm_gaps_ = 0, warm_jobs_ = 0, warm_ranked_ = 0, warm_read_ = 0, warm_used_ = 0, warm_cpu_ = 0, warm_covered_ = 0;
    void note_warm(int layer, const Lookup& lk);
    /// The experts of a lookup still being read (finish_cpu_reads): the lookup indices left, taken as their blobs land.
    struct ReadFeed {
        int layer = 0;
        const float* x = nullptr;
        const Lookup* lk = nullptr;
        const int *start = nullptr, *tok = nullptr, *row = nullptr;
        float* rows = nullptr;
        int pending[kMaxK] = {};
        int n_pending = 0;
        bool appendable = false;            ///< the running batch takes more experts
    } feed_;
    /// Expert `i` of feed_'s lookup as jobs behind cpu_jobs_n_, its rows' activations quantized where they are not
    /// yet. False, with nothing added, when the job slots are used up.
    bool add_feed_jobs(int i);
    /// The pending experts whose blobs have landed, as jobs from cpu_jobs_n_ on: how many experts it took.
    int take_landed();
    /// The pool's question between the driver's parts: appends what landed, true while more may come.
    bool feed_running();
    static bool feed_more(void* self) { return ((ExpertTier*) self)->feed_running(); }

    int route_tail_skip_ = 0;
    float route_prior_ = 0.0f;
    bool open_route(std::string& err);
    int fetch_impl(int layer, Lookup& lk, const Use* use, const int* start, int width, const int* tok);
    bool held(int layer, int e) const;
    int32_t* held_dev_ = nullptr;            ///< [layer * n_expert + e] 0 when a GPU holds it, else -1 (device)
    int32_t* held_pin_ = nullptr;            ///< its staging (pinned host)
    std::vector<int32_t> held_pub_;          ///< what was published last
    cudaEvent_t held_ev_ = nullptr;          ///< behind the last publish's copies
    unsigned long long* route_counts_ = nullptr;
    float* zero_row_ = nullptr;
    uint64_t* h_res_ptr_ = nullptr;          ///< [n_layers * n_expert] mapped resident device pointers (0 if not resident)
    uint64_t* d_res_ptr_ = nullptr;          ///< device alias of h_res_ptr_
    void set_res(size_t idx, int32_t slot);
    void sync_res_ptrs();

    core::ExpertMapTally map_;              ///< the expert map's sample, counted from the first expert_map()
    int64_t fetches_by_rows_[kMaxRows + 1] = {};     ///< [width] layer fetches ordered by row count
    int64_t reused_activations_ = 0;        ///< start_cpu calls that found the activation quantized
    int64_t hits_ = 0, cpu_ = 0, ram_hits_ = 0, promoted_ = 0, fetched_ = 0, dropped_ = 0, peer_hits_ = 0, file_hits_ = 0;
};

// (inline: the models that do not link the tier's other code call it too)
inline int ExpertTier::bus_by_rows(const int* rows, const uint8_t* copyable, int n, double cpu_us, double bus_us, bool all_bus,
                            int group_rows, int groups_cap, uint8_t* to_bus, double fraction) {
    std::vector<int> cand;
    for (int i = 0; i < n; ++i) {
        to_bus[i] = 0;
        if (copyable[i]) cand.push_back(i);
    }
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return rows[a] > rows[b]; });
    const double share = fraction >= 0.0 ? fraction : all_bus ? 1.0 : cpu_us / (cpu_us + bus_us);
    const int want = (int) ((double) n * share + 0.5);
    int used = 0;
    for (const int i : cand) {
        if (used >= want) break;
        const int parts = (rows[i] + group_rows - 1) / group_rows;
        if (used + parts > groups_cap) continue;
        to_bus[i] = 1;
        used += parts;
    }
    return used;
}

/// Bridge the shared model tier to the scheduler's window-boundary hooks.
template<class Base>
class ExpertTierSession : public Base {
    virtual ExpertTier* live_tier(int card = 0) const = 0;
    std::vector<std::shared_ptr<ExpertTier::Slot>> slots_;
    size_t head_offset_ = 0;

protected:
    explicit ExpertTierSession(int cards = 1) : slots_(cards) {
        for (auto& s : slots_) s = std::make_shared<ExpertTier::Slot>();
    }
    void tier_prompt(int64_t pos) {
        for (size_t c = 0; c < slots_.size(); ++c)
            if (auto* t = live_tier((int) c)) {
                t->select_sessions({{slots_[c], 1, 0}}, true);
                if (!pos) *slots_[c] = {};
            }
    }
    void tier_decode(const model::DecodeRequest& r) {
        for (size_t c = 0; c < slots_.size(); ++c)
            if (auto* t = live_tier((int) c)) t->select_sessions({{slots_[c], r.n_tokens, r.rem_tokens}});
    }
    template<class View>
    void tier_batch(const View& v, int card = -1) {
        for (size_t c = 0; c < slots_.size(); ++c) {
            if (card >= 0 && (int) c != card) continue;
            auto* t = live_tier((int) c);
            if (!t) continue;
            std::vector<ExpertTier::Segment> rows;
            for (int i = 0; i < v.n; ++i) {
                auto* s = static_cast<ExpertTierSession*>(v.ss[i]);
                rows.push_back({s->slots_[c], v.reqs[i].n_tokens, v.reqs[i].rem_tokens});
            }
            t->select_sessions(std::move(rows));
        }
    }
    size_t profile_bytes() const {
        size_t bytes = 0;
        for (size_t c = 0; c < slots_.size(); ++c)
            if (auto* t = live_tier((int) c)) bytes += t->profile_bytes();
        return bytes;
    }
    void profile_state(bool save, std::vector<uint8_t>& head) {
        head_offset_ = head.size();
        for (size_t c = 0; c < slots_.size(); ++c)
            if (auto* t = live_tier((int) c); t && t->profile_bytes()) {
                const size_t off = head.size();
                head.resize(off + t->profile_bytes());
                if (save) t->save_profile(*slots_[c], head.data() + off);
            }
    }
    model::Result profile_restored(const uint8_t* head) {
        size_t off = head_offset_;
        for (size_t c = 0; c < slots_.size(); ++c)
            if (auto* t = live_tier((int) c); t && t->profile_bytes()) {
                if (!head || !t->restore_profile(*slots_[c], head + off, t->profile_bytes()))
                    return {model::Status::Error, "invalid expert demand checkpoint"};
                off += t->profile_bytes();
            }
        return {};
    }

public:
    void bind_conversations(ConversationCache* cache) override {
        size_t off = head_offset_;
        for (size_t c = 0; c < slots_.size(); ++c)
            if (auto* t = live_tier((int) c)) {
                t->bind_conversations(cache, off);
                off += t->profile_bytes();
            }
    }
    void prepare_resume(const uint8_t* data, size_t bytes, int64_t remaining,
                        const std::vector<int>& active, bool) override {
        size_t off = head_offset_;
        if (!data || bytes < off || bytes - off < profile_bytes()) return;
        for (size_t c = 0; c < slots_.size(); ++c)
            if (auto* t = live_tier((int) c)) {
                t->prepare_resume(data + off, t->profile_bytes(), remaining, active.size());
                off += t->profile_bytes();
            }
    }

    std::vector<model::ModelSession::PeerState> peer_state() const override {
        if (auto* tier = live_tier()) return tier->peer_state();
        return {};
    }
    model::Result change_peer(int device, bool attach, int64_t reserve_mib) override {
        if (auto* tier = live_tier()) return tier->change_peer(device, attach, reserve_mib);
        return {model::Status::Refused, "no expert tier"};
    }
    bool refill_peers() override {
        auto* tier = live_tier();
        return tier && tier->refill_peers();
    }
};

}  // namespace basalt::core
