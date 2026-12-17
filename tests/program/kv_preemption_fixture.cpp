// Drive the real serve scheduler with a pool that can always hold one
// complete request. The model's state depends on every preceding token.
#include "basalt/core/model_file.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/model/kv_tier_session.hpp"
#include "program/serve/session_engine.hpp"

#include <chrono>
#include <thread>

namespace {
using namespace basalt;

struct Model final : model::LoadedModel {
    model::ModelDesc d;
    const model::ModelDesc& desc() const override { return d; }
    using Sessions = std::vector<std::unique_ptr<model::ModelSession>>;
    model::Result plan(const model::LoadRequest&, core::LoadPlan&, Sessions&) override { return {}; }
    model::Result attach(const model::LoadRequest&, Sessions&) override { return {}; }
};

struct Session final : model::KvTierSession<model::ModelSession> {
    int64_t& free;
    int64_t backed = 0, pos = 0;
    int sum = 0;
    bool snapshot;
    size_t width;
    std::vector<uint8_t> data;
    Session(int64_t& room, bool save, size_t bytes) : free(room), snapshot(save), width(bytes) {}
    size_t cells_bytes(int64_t n) const override { return n * width; }
    void append(int token) {
        sum = (sum + token) % 127;
        std::fill_n(data.data() + pos * width, width, (uint8_t) sum);
        ++pos;
    }
    bool mapped_cells(int64_t n, core::KvTierView& view, std::string&) override {
        auto& layer = view.layers.emplace_back();
        layer.cells = n;
        layer.rate_cell[0] = width;
        layer.plane[0] = data.data();
        return n > 0 && n <= backed;
    }
    void cells_restored(int64_t n) override { pos = n; }
    ~Session() override { kv_trim(0); }
    // The host accumulator exists only while this slot owns cells. No device checkpoint pool.
    size_t running_bytes() const override { return snapshot && backed ? 1 : 0; }
    model::Result running_state(int64_t, bool, core::RunningState& state) override {
        if (!snapshot) return {model::Status::NotImplemented, "token replay only"};
        state.head = {(uint8_t) sum};
        return {};
    }
    model::Result running_restored(int64_t, const uint8_t* head) override {
        if (!pos || data[pos * width - 1] != *head) return {model::Status::Error, "state and cells differ"};
        sum = *head;
        return {};
    }
    model::Result save_cells(std::vector<core::ConversationKv>& cells, int64_t n) override {
        if (n != pos) return {model::Status::Error, "wrong swap position"};
        cells.resize(1);
        auto& l = cells.front();
        l.cells = n;
        l.page_size = 1;
        l.k.resize(cells_bytes(n));
        l.k.visit(0, l.k.size(), [&](uint8_t* p, size_t bytes, size_t at) {
            std::copy_n(data.data() + at, bytes, p);
            return true;
        });
        return {};
    }
    model::Result restore_cells(const std::vector<core::ConversationKv>& cells, int64_t n) override {
        if (cells.front().cells != n || n > backed) return {model::Status::Error, "wrong restore position"};
        cells.front().k.visit(0, cells_bytes(n), [&](const uint8_t* p, size_t bytes, size_t at) {
            std::copy_n(p, bytes, data.data() + at);
            return true;
        });
        pos = n;
        return {};
    }
    model::Result set_logit_bias(const float*) override { return {}; }
    int batch_rows() const override { return 2; }
    std::string kv_pool_line() const override { return "free=" + std::to_string(free); }
    model::Result kv_back(int64_t n) override {
        if (n <= backed) return {};
        if (n - backed > free) return {model::Status::Refused, "window needs more cells"};
        free -= n - backed;
        backed = n;
        data.resize(cells_bytes(n));
        return {};
    }
    void kv_trim(int64_t n) override {
        if (n < backed) {
            free += backed - n;
            backed = n;
        }
        if (n == 0) { sum = 0; pos = 0; data.clear(); }
    }
    model::Result prefill_chunk(const model::PrefillRequest& r) override {
        if (!r.pos) { sum = 0; pos = 0; }
        if (pos != r.pos || pos + r.n_tokens > backed) return {model::Status::Error, "invalid prefill range"};
        for (int i = 0; i < r.n_tokens; ++i) append(r.tokens[i]);
        return {};
    }
    model::Result prefill_embeddings(const float* rows, int n, int64_t at, model::ImageGrid) override {
        if (pos != at || pos + n > backed) return {model::Status::Error, "invalid image range"};
        for (int i = 0; i < n; ++i) append((int) rows[i]);
        return {};
    }
    model::Result decode_window(const model::DecodeRequest& r) override {
        if (pos != r.pos || pos + r.n_tokens > backed) return {model::Status::Error, "invalid decode range"};
        for (int i = 0; i < r.n_tokens; ++i) {
            append(r.tokens[i]);
            if (r.row_tokens) r.row_tokens[i] = sum + 1;
        }
        if (r.next_token) *r.next_token = sum + 1;
        // Allow both commands in the same pipe write to reach the reader.
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return {};
    }
};
}

int main(int argc, char** argv) {
    models::register_builtin_models();
    const auto* adapter = model::find_adapter(model::adapter_names().front());
    program::CommonOptions o;
    o.serve = true;
    o.max_running = o.batch = 2;
    o.max_context = 64;
    o.prompt_cache = 0;
    o.kv_cache_tiers = 1;
    o.conversation_cache_mib = 0;
    const bool media = argc > 1;
    if (media) {
        o.kv_cache_tiers = std::atoi(argv[1]);
        o.vision = true;
        o.image_pad_id = 200;
        o.max_context = 1024;
        o.prompt_cache = o.kv_cache_tiers > 1 ? 2 : 0;
        o.conversation_cache_mib = o.kv_cache_tiers > 1 ? 1 : 0;
        o.conversation_cache_min_tokens = 0;
        o.conversation_cache_slots = 1;
        if (o.kv_cache_tiers == 3) {
            if (argc != 3) return 2;
            o.kv_ssd_path = argv[2];
            o.kv_ssd_gb = 1;
            o.kv_ssd_extent_cells = 256;
        }
    }
    int64_t room = o.max_context;
    core::ModelFile file;
    model::Started engine;
    auto model = std::make_unique<Model>();
    model->d.arch = adapter->arch();
    model->d.n_vocab = 256;
    engine.model = std::move(model);
    for (int i = 0; i < o.batch; ++i) engine.sessions.push_back(std::make_unique<Session>(room, media || i != 0, media ? 2048 : 1));
    const int rc = program::serve::run_session(o, file, *adapter, engine);
    engine.sessions.clear();   // the last idle request can still own cached cells
    return rc || room != o.max_context;
}
