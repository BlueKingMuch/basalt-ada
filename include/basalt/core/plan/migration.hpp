#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace basalt::core::plan {

// The lists contain logical expert IDs in physical slot order. Equal
// blobs can share a card arena, equal strides a RAM arena. A peer can
// only serve its own layer block.
struct SeedLayer {
    uint64_t bytes, stride;
    int block, main, peer, ram;
};
struct SeedSlots {
    std::vector<int> main, peer, ram;
};
std::vector<SeedSlots> seed_experts(const std::vector<SeedLayer>& layers, int experts, int floor, bool copies,
                                    const std::vector<std::pair<int32_t, int32_t>>& order);

// Inclusion probabilities per routing row. Each layer sums to the router's
// top-k. A profile belongs to one prefix, independent of its physical slot.
class SessionDemand {
public:
    struct Profile {
        std::vector<float> p;
        double mass = 0;
        float prior = 0;    // retained population and prompt mass shared across slots
    };
    // A checkpoint part may span several text and picture reads.
    struct Prompt {
        std::vector<uint32_t> counts, suffix;
        // A streamed prompt has no known last chunk. Track its exponential
        // suffix independently for each layer, including skipped layers.
        std::vector<double> weighted;
        std::vector<int64_t> layer_rows;
        int64_t stop = 0, rows = 0, recent = 0;
        void add(const std::vector<uint32_t>& all, const std::vector<uint32_t>& last,
                 int64_t n, int64_t tail);
    };
    void route(Prompt& part, int layer, const int32_t* ids, int rows, int used) const;
    void finish_prompt(Profile& slot, Prompt& part);
    // A dispatch credits distinct IDs to the first slot. A row log
    // replaces just those credits, preserving earlier dispatches. A slot
    // can also keep the routes of the prompt rows it read, for a loan's
    // refill choice: a flush with keep adds its prompt rows there.
    struct Slot {
        Profile profile;
        Prompt prompt;
        std::vector<uint32_t> counts;
        int64_t unflushed_rows = 0, cohort_rows = 0, last_remaining = 0;
        std::vector<uint32_t> read_counts;
        int64_t read_rows = 0;
        void accumulate(int rows, int64_t cohort, int64_t remaining);
        void flush(SessionDemand& demand, bool prompting, bool keep = false);
        void keep_read(const std::vector<uint32_t>& routes, int64_t rows);
    };
    struct Segment {
        std::shared_ptr<Slot> slot;
        int rows;
        int64_t remaining;
    };
    void log_routes(const std::vector<Segment>& active, int layer, const int32_t* ids, int rows);
    struct Active { const Profile* profile; int rows; };
    struct Forecast {
        std::vector<float> hit, variance;
        // Sampling dispersion conditional on the prefix, and the part
        // of total posterior variance common to active slots.
        std::vector<float> sampling, common;
    };

    void reset(size_t layers, size_t experts, size_t k,
               const std::vector<std::pair<int32_t, int32_t>>& order = {});
    size_t size() const { return population_.size(); }
    double recurrence() const { return recurrence_; }
    // A long prompt supplies the exponentially weighted suffix separately.
    // cohort is the number of decode rows in the round per row of this
    // slot. The population learns from answers, as inherited evidence runs out.
    void observe(Profile& slot, const std::vector<uint32_t>& counts, int64_t rows, bool prompt,
                 int64_t rem_tokens = 0, const std::vector<float>& suffix = {}, double cohort = 1);
    // A round can dispatch separate windows. Price the average dispatch,
    // with the given number of slots per window (zero for a single one).
    void predict(const std::vector<Active>& hot, Forecast& out, size_t width = 0) const;
    // A cold lane competes for eligible host weights with a live cohort and returning prefixes.
    std::vector<int32_t> peer_order(const std::vector<Active>& hot, const std::vector<float>& parked,
                                    const std::vector<uint8_t>& eligible,
                                    const std::vector<std::pair<int32_t, int32_t>>& evicted) const;
    size_t bytes() const;
    void save(const Profile& slot, uint8_t* dst) const;
    bool load(Profile& slot, const uint8_t* src, size_t bytes) const;

private:
    void predict_window(const Active* hot, size_t count, bool correlated, Forecast& out) const;
    size_t experts_ = 0, k_ = 0;
    double recurrence_ = 0, votes_ = 0;
    std::vector<double> population_;
    std::vector<uint8_t> logged_;
};

// Index 0 is the primary card. Each peer has a separate service price,
// transfer budget and refill cost. Negative indices never name a device.
struct Migration {
    static constexpr int host = -1, busy = -2;
    static constexpr int disk = -3;
    // A transfer can hold up the next layer and finish well before
    // the next planning boundary. Pair the excess wait with that copy.
    struct Refill {
        double pending_ms = 0, blocked_ms = 0, copy_ms = 0, fraction = 0;
        void age(double keep);
        void finish(double elapsed_ms);
        double cost(double transfer_ms) const;
    };
    struct Lane {
        size_t root = 0;
        double bytes_ms = 0, occupied_bytes = 0, tail_per_hit_ms = 0;
        double launch_ms = 0, interference_ms_per_byte = 0;
        // Only an explicit user limit can further reduce the physical budget.
        int limit = -1;
        bool exclusive = false;
        // A separate peer link can refill throughout the primary's
        // eviction, refill and publication, up to the next decision.
        double cycle_ms = 0;
        // With layers: the time one routed byte adds to this card's part
        // of a layer, the primary's own cover or a peer's service.
        double service_ms_per_byte = 0;
        Refill refill{};
        // On a peer, effective bytes of primary/peer exchanges per ms,
        // including the return of the victim. Zero uses the host links.
        double p2p_bytes_ms = 0;
        // A block-local card may only accept weights of its own layers.
        // Some backends refill each device independently from host RAM.
        size_t first_layer = 0, end_layer = SIZE_MAX;
        bool host_only = false;
    };
    // One producer at one layer, averaged over recent windows. The layer
    // ends max(0, service - cover) late. exposed_ms is the mean of what
    // only this producer could remove, slack_ms the mean growth it could
    // absorb, share the part of its work done in windows that waited for
    // it, waited the part of the windows that did. Zero means unknown.
    struct Hinge {
        double cover_ms = 0, service_ms = 0, exposed_ms = 0, slack_ms = 0, share = 0, waited = 0;
    };
    struct Window {
        double cover_ms = 0, useful_windows = 0, host_per_hit_ms = 0;
        std::vector<Lane> lanes;
        // Optional, layers[layer * lanes.size() + producer]. Producer 0
        // is the host, producer i the peer of lane i. With it a hit costs
        // its tier's service per byte and each layer pays only up to its
        // own hinge. Without it the per-hit prices above apply everywhere.
        std::vector<Hinge> layers;
        double host_ms_per_byte = 0;

        // A disk hit still needs the host execution path after its read.
        // Price only the extra read, by byte, per hit, or at the link rate.
        // disk_layers has one optional read hinge per layer, independent
        // of the host/peer stride. A zero read rate disables admissions.
        double disk_bytes_ms = 0, disk_occupied_bytes = 0;
        double disk_ms_per_byte = 0, disk_per_hit_ms = 0;
        double disk_launch_ms = 0, disk_interference_ms_per_byte = 0;
        int disk_limit = -1;
        std::vector<Hinge> disk_layers;
        std::vector<uint8_t> disk_fallback;   // primary residents with no RAM copy
    };
    // A busy primary already owes the previous plan its link budget.
    // Once settled, continue a burst or sample again at half recurrence.
    struct Cadence {
        int64_t rows = 0;
        bool dirty = true, moved = false;
        bool due(int experts, int top_k, bool busy, bool vacancies) const;
        void planned(bool changed) {
            rows = 0;
            dirty = false;
            moved = changed;
        }
    };
    struct Move {
        size_t in, out;
        int from, to;
        double net_ms;
    };

    void reset(const std::vector<size_t>& layer_bytes, size_t experts);
    // Each layer's share rests on far fewer routes than the model's. Keep
    // only the part of the spread between layers that the given number of
    // independent windows cannot explain, and pull the rest to their mean.
    static void regularize(std::vector<Hinge>& layers, size_t producers, double windows);
    SessionDemand::Forecast forecast;
    std::vector<float> parked;
    // Convert the sum of age-weighted row profiles in parked to window risk.
    void finish_parked(double total, double peak, int rows, const std::vector<float>& recent);
    void price_wake(Window& w, const std::vector<int>& location, double memory_bytes_ms, bool exchange) const;
    void evicted(size_t i) { evicted_[i] = true; }
    uint64_t confirmed_victims() const { return confirmed_victims_; }
    std::vector<Move> select(const Window& window, const std::vector<int>& location,
                             const std::vector<int32_t>& primary_slots = {});
    // The layer hinges that remain once the selected moves have landed.
    const std::vector<Hinge>& settled() const { return settled_; }
    const std::vector<Hinge>& settled_disk() const { return settled_disk_; }

private:
    size_t experts_ = 0;
    std::vector<uint8_t> evicted_;
    std::vector<size_t> classes_, sizes_;
    std::vector<std::vector<size_t>> by_location_;
    std::vector<Hinge> settled_, settled_disk_;
    uint64_t confirmed_victims_ = 0;
};

}  // namespace basalt::core::plan
