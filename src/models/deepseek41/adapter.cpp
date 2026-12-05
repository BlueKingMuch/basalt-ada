// DeepSeek-V4.1-Flash adapter: registers the architecture, validates and describes the file from its
// `deepseek41.*` metadata, and loads the pack into a DsModel.
#include "models/deepseek41/adapter.hpp"

#include "basalt/log.hpp"
#include "basalt/program/options.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/meta.hpp"
#include "models/deepseek41/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {

constexpr float kRoutePriorBare = 0.1f;   // --route-prior alone: on the biased score, which runs about 0.5 to 3

struct Options final : program::CommonOptions {
    bool draft = true;   // --no-dspark sets false to disable loading the DSpark drafter while keeping --spec / --suffix-draft
};

// Wraps DsModel when --no-dspark is active so LoadRequest::draft is forced false even though CommonOptions has no draft field.
class NoDsparkModel final : public model::LoadedModel {
public:
    explicit NoDsparkModel(std::unique_ptr<DsModel> inner) : inner_(std::move(inner)) {}
    const model::ModelDesc& desc() const override { return inner_->desc(); }
    int64_t context() const override { return inner_->context(); }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override {
        model::LoadRequest r = req;
        r.draft = false;
        return inner_->plan(r, reads, sessions);
    }
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override {
        model::LoadRequest r = req;
        r.draft = false;
        return inner_->attach(r, sessions);
    }
    model::PeerHooks* peer() const override { return inner_->peer(); }
    std::string gpu_report(int card) const override { return inner_->gpu_report(card); }

private:
    std::unique_ptr<DsModel> inner_;
};

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "deepseek41"; }

    std::string validate(const GgufFile& g) const override { return validate_meta(g); }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    // the routing order of the experts and the drafter's ranking of each stage's experts
    std::vector<std::string> shipped_profiles(const std::string& key) const override {
        if (key != "deepseek41-40x384") return {};
        if (no_dspark_) return {key + ".prof"};
        return {key + ".prof", key + "-dspark.prof"};
    }

    std::unique_ptr<model::LoadedModel> make_model() const override {
        if (no_dspark_) return std::make_unique<NoDsparkModel>(std::make_unique<DsModel>());
        return std::make_unique<DsModel>();
    }

    std::unique_ptr<program::CommonOptions> make_options() const override { return std::make_unique<Options>(); }

    std::vector<model::SideTableSpec> side_tables(const model::ModelDesc&) const override {
        // the Engram table; its row geometry comes from the pack's meta.engram
        return {{model::SideTableSpec::Kind::Engram, "per_layer_token_embd.weight", 256, 0}};
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "deepseek"}; }

    // <｜DSML｜ calls>, <｜DSML｜ invoke name="N">, <｜DSML｜ parameter name="P" string="true|false">
    program::grammar::ToolForm tool_form() const override {
        const std::string dsml = "\xef\xbd\x9c" "DSML\xef\xbd\x9c";
        program::grammar::ToolForm f;
        f.call_open = "<" + dsml + " calls>\n";
        f.call_close = "\n</" + dsml + " calls>";
        f.fn_open = "<" + dsml + " invoke name=\"";
        f.fn_mid = "\">\n";
        f.fn_close = "</" + dsml + " invoke>";
        f.param_open = "<" + dsml + " parameter name=\"";
        f.param_mid_text = "\" string=\"true\">";
        f.param_mid_value = "\" string=\"false\">";
        f.param_close = "</" + dsml + " parameter>\n";
        f.text_end = "</" + dsml + " parameter>";
        f.calls_share_block = true;
        f.trigger = "<" + dsml + " calls>";
        return f;
    }

    PreTokenizer pretokenizer() const override { return {"joyai-llm", pretok_joyai}; }

    /// Peer: the second cards hold experts, each a contiguous block of layers. Split: the layers divide between two cards.
    int max_slots() const override { return kMaxRows; }   // one row each of a batch window
    // the compressed caches always back from each card's pool (--kv-pool off is refused at the flags)
    int pool_slots(const program::CommonOptions&) const override { return kMaxRows; }
    // a prompt reads on the serving thread with the windows between its chunks (Session::prefill_beside_rows)
    bool reads_beside(const program::CommonOptions&) const override { return false; }
    program::GpuModes gpu_modes() const override { return {kMaxSecondCards + 1, 2, 0, true}; }   // peer/split; peer_ada: prefill_ffn.cu builds for sm_89

    const char* model_name(const core::Json&) const override { return "DeepSeek-V4.1-Flash"; }
    const char* community_kv() const override { return "fp8"; }

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        if (model::parse_route_flag(a, args, o.route, code)) {}
        else if (a == "--no-prompt-skip") o.no_prompt_skip = true;
        else if (a == "--spec") { o.spec = std::atoi(args.next("--spec")); o.spec_given = true; }
        else if (a == "--dspark-file") o.dspark_file = args.next("--dspark-file");
        else if (a == "--vision-projector") o.vision_projector = args.next("--vision-projector");
        else if (a == "--spec-oracle") o.spec_oracle = args.next("--spec-oracle");
        else if (a == "--kv") o.kv = args.next("--kv");
        else if (a == "--ple-io") o.ple_io = args.next("--ple-io");
        else if (a == "--draft-experts") o.draft_experts = std::atoi(args.next("--draft-experts"));
        else if (a == "--no-dspark") {
            if (auto* d = dynamic_cast<Options*>(&o)) d->draft = false;
            no_dspark_ = true;
        }
        else if (a == "--suffix-draft") o.suffix_draft = std::max(0, std::atoi(args.next("--suffix-draft")));
        else if (a == "--diag-drafter-gpu") o.drafter_device = std::atoi(args.next("--diag-drafter-gpu"));
        else if (a == "--diag-teacher") o.diag_teacher = true;
        else if (a == "--diag-memory-validate") core::diagnostics().exp["ds_memory_validate"] = 1;
        else if (a == "--draft-log") basalt::core::diagnostics().draft_log = args.next("--draft-log");
        else return false;
        return true;
    }

    // A context the pack refuses is refused with the flags, before anything loads; the memory check needs the card.
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        bool draft_on = !no_dspark_;
        if (const auto* d = dynamic_cast<const Options*>(&o)) draft_on = d->draft;
        no_dspark_ = !draft_on;
        if (!draft_on) o.dspark_file.clear();
        CacheFormat fmt = CacheFormat::Fp8;
        if (o.kv.empty()) o.kv = "fp8";
        if (!ctxp::cache_format(o.kv, fmt)) {
            basalt::log::error("basalt deepseek41", "--kv %s: DeepSeek's caches are fp8 (the default: FP8 window rows, FP4 "
                               "compressed rows and index keys) or fp16", o.kv.c_str());
            return 2;
        }
        if (o.ple_io != "direct" && o.ple_io != "ram") {
            basalt::log::error("basalt deepseek41", "--ple-io %s: direct (the default) or ram", o.ple_io.c_str());
            return 2;
        }
        if (!o.kv_pool) {
            basalt::log::error("basalt deepseek41", "--kv-pool off: DeepSeek's caches always back from each card's KV pool");
            return 2;
        }
        if (o.draft_experts < 0 || o.draft_experts > 128 || o.draft_experts % 32 != 0) {
            basalt::log::error("basalt deepseek41", "--draft-experts %d: 32, 64, 96 or 128, or 0 for all", o.draft_experts);
            return 2;
        }
        for (const auto* auxiliary : {&o.dspark_file, &o.vision_projector}) {
            if (auxiliary->empty()) continue;
            uint64_t bytes = 0;
            if (!platform::file_size(*auxiliary, bytes) || bytes < 24) {
                basalt::log::error("basalt deepseek41", "cannot read auxiliary GGUF %s", auxiliary->c_str());
                return 2;
            }
        }
        core::ModelFile file;
        std::string err;
        const bool opened = !o.model.empty() && file.open(o.model, err);
        const bool has_dspark = !o.dspark_file.empty() || (opened && file.find("dspark/gguf") != nullptr);
        const bool drafter = draft_on && has_dspark;
        // the pack's drafter offers a whole block (the window policy takes the rows that pay) unless --spec caps it;
        // a token file or --suffix-draft (with --no-dspark) can still draft in its place
        if (!o.spec_given) {
            o.spec = o.suffix_draft > 0 ? kMaxT : (drafter ? kDsparkBlock + 1 : 0);
            if (opened && !has_dspark)
                basalt::log::info("basalt deepseek41", "no dspark/gguf section: %s", o.spec >= 2 ? "prompt lookup" : "plain decode");
        }
        const bool can_spec = drafter || !o.spec_oracle.empty() || o.suffix_draft > 0;
        if (o.spec >= 2 && !can_spec) {
            basalt::log::warn("basalt deepseek41", "--spec %d off: %s", o.spec,
                              draft_on ? "the pack has no dspark/gguf section" : "--no-dspark with --suffix-draft 0 leaves no drafter");
            o.spec = 0;
        }
        const bool meta = opened && file.load_meta(err);
        const core::Json* kv = meta ? file.meta().get("gguf_kv") : nullptr;
        const core::Json* geo = meta ? file.meta().get("geometry") : nullptr;
        const core::Json* used = geo ? geo->get("expert_used_count") : nullptr;
        if (const std::optional<int> c = model::finish_route_flags(o, used ? (int) used->num() : 0, kRoutePriorBare, "basalt deepseek41"))
            return c;
        if (!meta) return std::nullopt;
        const core::Json* native = kv ? kv->get("deepseek41.context_length") : nullptr;
        const ctxp::Plan p = ctxp::plan_context(o.max_context, native ? (int64_t) native->u64() : 0, UINT64_MAX, {}, fmt);
        if (p.error.empty()) return std::nullopt;
        basalt::log::error("basalt deepseek41", "%s", p.error.c_str());
        return 2;
    }

    // The disk tier's records count positional cells; this model's caches keep compressed rows.
    model::TokenNames token_names() const override {
        return {{"<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"}, "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>",
                "<\xef\xbd\x9c" "deepseek_image\xef\xbd\x9c>", "", "", "<\xef\xbd\x9cUser\xef\xbd\x9c>"};
    }

private:
    mutable bool no_dspark_ = false;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::deepseek41
