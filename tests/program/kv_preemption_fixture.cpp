// Drive the real serve scheduler with a pool that can always hold one
// complete request. The model's state depends on every preceding token.
#include "basalt/core/model_file.hpp"
#include "basalt/models/builtin.hpp"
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

struct Session final : model::ModelSession {
    int64_t& free;
    int64_t backed = 0, pos = 0;
    int sum = 0;
    bool snapshot;
    Session(int64_t& room, bool save) : free(room), snapshot(save) {}
    size_t running_bytes() const override { return snapshot ? 1 : 0; }
    model::Result running_state(int64_t, bool, core::RunningState& state) override {
        if (!snapshot) return {model::Status::NotImplemented, "token replay only"};
        state.head = {(uint8_t) sum};
        return {};
    }
    model::Result running_restored(int64_t, const uint8_t* head) override {
        sum = *head;
        return {};
    }
    model::Result save_cells(std::vector<core::ConversationKv>& cells, int64_t n) override {
        if (n != pos) return {model::Status::Error, "wrong swap position"};
        cells.resize(1);
        cells.front().cells = n;
        return {};
    }
    model::Result restore_cells(const std::vector<core::ConversationKv>& cells, int64_t n) override {
        if (cells.front().cells != n || n > backed) return {model::Status::Error, "wrong restore position"};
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
        return {};
    }
    void kv_trim(int64_t n) override {
        if (n < backed) {
            free += backed - n;
            backed = n;
        }
        if (n == 0) { sum = 0; pos = 0; }
    }
    model::Result prefill_chunk(const model::PrefillRequest& r) override {
        if (!r.pos) { sum = 0; pos = 0; }
        if (pos != r.pos || pos + r.n_tokens > backed) return {model::Status::Error, "invalid prefill range"};
        for (int i = 0; i < r.n_tokens; ++i) sum = (sum + r.tokens[i]) % 127;
        pos += r.n_tokens;
        return {};
    }
    model::Result decode_window(const model::DecodeRequest& r) override {
        if (pos != r.pos || pos + r.n_tokens > backed) return {model::Status::Error, "invalid decode range"};
        for (int i = 0; i < r.n_tokens; ++i) {
            sum = (sum + r.tokens[i]) % 127;
            if (r.row_tokens) r.row_tokens[i] = sum + 1;
        }
        if (r.next_token) *r.next_token = sum + 1;
        pos += r.n_tokens;
        // Allow both commands in the same pipe write to reach the reader.
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return {};
    }
};
}

int main() {
    models::register_builtin_models();
    const auto* adapter = model::find_adapter(model::adapter_names().front());
    program::CommonOptions o;
    o.serve = true;
    o.max_running = o.batch = 2;
    o.max_context = 64;
    o.prompt_cache = 0;
    o.kv_cache_tiers = 1;
    o.conversation_cache_mib = 0;
    int64_t room = o.max_context;
    core::ModelFile file;
    model::Started engine;
    auto model = std::make_unique<Model>();
    model->d.arch = adapter->arch();
    model->d.n_vocab = 256;
    engine.model = std::move(model);
    for (int i = 0; i < o.batch; ++i) engine.sessions.push_back(std::make_unique<Session>(room, i != 0));
    const int rc = program::serve::run_session(o, file, *adapter, engine);
    return rc || room != o.max_context;
}
