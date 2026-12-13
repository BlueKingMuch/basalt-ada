// src/models/qwen4exp/decode/dflash2.cpp - see the header.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_checks.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/kernels/dflash2_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>
#include <sstream>
#include <vector>

namespace basalt::core {
namespace wg = basalt::kernels::wgemm;

namespace {

constexpr char kBsltDf2Magic[8] = {'B', 'S', 'L', 'T', 'D', 'F', '2', '\x01'};

// An integer setting in int's range (a value outside it is refused, not truncated).
int num(const Json& m, const char* k, bool& ok) {
    const Json* v = m.get(k);
    const bool whole = v != nullptr && v->type == Json::Type::Int && v->u <= (uint64_t) INT_MAX;
    if (!whole) { ok = false; return 0; }
    return v->neg ? -(int) v->u : (int) v->u;
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool validate_config_shapes(const ModelGeometry& g, uint64_t payload_bytes, Dflash2Config& c, std::string& err) {
    if (c.block < 2 || c.block > 16 || c.layers < 1 || c.head_dim != 128 || c.n_kv < 1 || c.n_head % c.n_kv != 0 ||
        c.conv_group < 1 || g.n_embd % c.conv_group != 0 || c.top_k < 1 || c.top_k > kernels::kLogprobMaxTop ||
        c.rank < 1 || c.window < 1 || c.targets.empty()) {
        err = "dflash2: a drafter shape the engine does not run";
        return false;
    }
    if (!dflash2_shapes_bounded(g.n_embd, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(),
                                c.rank, c.window)) {
        err = "dflash2: a drafter shape past the engine's limits";
        return false;
    }
    if (!dflash2_shapes_fit(g.n_embd, c.layers, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(),
                            payload_bytes)) {
        err = "dflash2: the drafter's shapes do not fit its section";
        return false;
    }
    return true;
}

bool has_bsltdf2_magic(const FileRange& section) {
    if (section.path.empty() || section.bytes < 16) return false;
    uint8_t hdr[8] = {};
    std::string dummy;
    return read_range_at(section, 0, hdr, sizeof hdr, dummy) && std::memcmp(hdr, kBsltDf2Magic, sizeof hdr) == 0;
}

bool parse_bsltdf2(const FileRange& section, const ModelGeometry& g, Dflash2Config& c, uint64_t& data_offset,
                   uint64_t& payload_bytes, Json& root, std::string& err) {
    if (section.path.empty() || section.bytes < 16) {
        err = "dflash2: missing or truncated .dflash2 file";
        return false;
    }
    uint8_t hdr[16] = {};
    if (!read_range_at(section, 0, hdr, sizeof hdr, err)) return false;
    if (std::memcmp(hdr, kBsltDf2Magic, 8) != 0) {
        err = "dflash2: invalid file magic in " + section.path;
        return false;
    }
    uint64_t json_len = 0;
    std::memcpy(&json_len, hdr + 8, sizeof json_len);
    data_offset = (16ull + json_len + 255ull) & ~255ull;
    if (json_len == 0 || json_len > (16ull << 20) || data_offset > section.bytes) {
        err = "dflash2: corrupt JSON header length in " + section.path;
        return false;
    }
    payload_bytes = section.bytes - data_offset;
    std::string jtxt((size_t) json_len, '\0');
    if (!read_range_at(section, 16, jtxt.data(), (size_t) json_len, err)) return false;
    if (!parse_json(jtxt.data(), jtxt.size(), root, err)) {
        err = "dflash2: JSON parse error in " + section.path + ": " + err;
        return false;
    }
    bool ok = true;
    c.layers = num(root, "block_count", ok);
    c.block = num(root, "block_size", ok);
    c.mask_id = num(root, "mask_token_id", ok);
    c.window = num(root, "sliding_window", ok);
    c.n_head = num(root, "head_count", ok);
    c.n_kv = num(root, "head_count_kv", ok);
    c.head_dim = num(root, "head_dim", ok);
    c.ff = num(root, "ffn_length", ok);
    c.conv_group = num(root, "conv_group", ok);
    c.rank = num(root, "selector_rank", ok);
    c.top_k = num(root, "selector_top_k", ok);
    const int conv_k = num(root, "conv_kernel", ok);
    const int hidden = num(root, "hidden_size", ok);
    const Json* th = root.get("rope_freq_base");
    const Json* eps = root.get("rms_eps");
    const Json* t = root.get("targets");
    if (!ok || conv_k != 2 || th == nullptr || !th->is_number() || eps == nullptr || !eps->is_number() || t == nullptr ||
        !t->is_array()) {
        err = "dflash2: " + section.path + " header lacks a required setting";
        return false;
    }
    if (g.n_embd > 0 && (int64_t) hidden != g.n_embd) {
        err = "dflash2: hidden_size " + std::to_string(hidden) + " does not match target n_embd " + std::to_string(g.n_embd);
        return false;
    }
    c.theta = (float) th->num();
    c.eps = (float) eps->num();
    if (const Json* jc = root.get("is_causal"); jc != nullptr && jc->type == Json::Type::Bool) c.causal = jc->b;
    else if (const Json* jc2 = root.get("causal"); jc2 != nullptr && jc2->type == Json::Type::Bool) c.causal = jc2->b;
    else c.causal = false;
    // BSLTDF2 sidecars for Qwen3.8-Flash-Next (arch="qwen3_5_moe") were trained on the unweighted mean across the
    // mHC residual streams R[0..hc-1] rather than the weighted mHC read mix.
    const Json* jarch = root.get("arch");
    c.tap_mean = (jarch != nullptr && jarch->type == Json::Type::String && jarch->s == "qwen3_5_moe");
    if (const char* env_tm = std::getenv("BASALT_DFLASH2_TAP_MEAN")) {
        if (std::strcmp(env_tm, "1") == 0) c.tap_mean = true;
        else if (std::strcmp(env_tm, "0") == 0) c.tap_mean = false;
    }
    c.targets.clear();
    if (t->count != t->items.size()) { err = "dflash2: more target layers than the engine reads"; return false; }
    for (const Json& x : t->items) {
        if (!dflash2_target_ok(x, g.n_layers)) { err = "dflash2: a target layer outside the model"; return false; }
        c.targets.push_back((int) x.u);
    }
    return validate_config_shapes(g, payload_bytes, c, err);
}

bool read_text_draft_vocab(const std::string& path, int64_t n_vocab, int top_k, std::vector<int32_t>& base) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::vector<int32_t> ids;
    ids.reserve(65536);
    std::string line;
    while (std::getline(in, line)) {
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::istringstream iss(line);
        int64_t v = 0;
        while (iss >> v) {
            if (v < 0 || v >= n_vocab) return false;
            ids.push_back((int32_t) v);
        }
    }
    std::string why;
    const int64_t n_base = dflash2_list_base(ids.data(), (int64_t) ids.size(), n_vocab, top_k, why);
    if (n_base <= 0) return false;
    ids.resize((size_t) n_base);
    base = std::move(ids);
    return true;
}

}  // namespace

bool Dflash2Config::from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dflash2Config& c,
                              std::string& err) {
    const Json* d = meta.get("dflash2");
    if (d == nullptr || !d->is_object()) { err = "dflash2: the pack has no meta.dflash2"; return false; }
    bool ok = true;
    c.layers = num(*d, "layers", ok);
    c.block = num(*d, "block", ok);
    c.mask_id = num(*d, "mask_token_id", ok);
    c.window = num(*d, "window", ok);
    c.n_head = num(*d, "heads", ok);
    c.n_kv = num(*d, "kv_heads", ok);
    c.head_dim = num(*d, "head_dim", ok);
    c.ff = num(*d, "ff", ok);
    c.conv_group = num(*d, "conv_group", ok);
    c.rank = num(*d, "rank", ok);
    c.top_k = num(*d, "top_k", ok);
    const Json* th = d->get("rope_theta");
    const Json* eps = d->get("eps");
    const Json* causal = d->get("causal");
    const Json* t = d->get("target_layers");
    if (!ok || th == nullptr || eps == nullptr || causal == nullptr || t == nullptr || !t->is_array()) {
        err = "dflash2: meta.dflash2 lacks a setting";
        return false;
    }
    c.theta = (float) th->num();
    c.eps = (float) eps->num();
    c.causal = causal->b;
    c.targets.clear();
    if (t->count != t->items.size()) { err = "dflash2: more target layers than the engine reads"; return false; }
    for (const Json& x : t->items) {
        if (!dflash2_target_ok(x, g.n_layers)) { err = "dflash2: a target layer outside the model"; return false; }
        c.targets.push_back((int) x.u);
    }
    return validate_config_shapes(g, section_bytes, c, err);
}

bool Dflash2Config::from_source(const FileRange& section, const Json& meta, const ModelGeometry& g, Dflash2Config& out,
                                uint64_t& weight_bytes, std::string& err) {
    if (has_bsltdf2_magic(section)) {
        uint64_t data_off = 0, payload_b = 0;
        Json root;
        if (!parse_bsltdf2(section, g, out, data_off, payload_b, root, err)) return false;
        weight_bytes = payload_b;
        return true;
    }
    weight_bytes = section.bytes;
    return from_meta(meta, g, section.bytes, out, err);
}

Dflash2Drafter::~Dflash2Drafter() {
    destroy_graphs();
    for (void* p : ring_buf_)
        if (p) cudaFree(p);
    for (const auto& ring : free_ring_bufs_) cudaFree(ring.data);
    for (void* p : allocs_) cudaFree(p);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_conf_) cudaFreeHost(h_conf_);
    if (h_stage_) cudaFreeHost(h_stage_);
    if (h_cslots_) cudaFreeHost(h_cslots_);
    if (stage_done_) cudaEventDestroy(stage_done_);
    for (Lane& ln : lane_)
        if (ln.h_pos) cudaFreeHost(ln.h_pos);
    if (own_) cudaStreamDestroy(own_);
    if (early_) {
        if (early_done_ && early_pending_) cudaEventSynchronize(early_done_);
        cudaStreamDestroy(early_);
    }
    if (early_done_) cudaEventDestroy(early_done_);
    if (m_pub_h_) {
        basalt::kernels::free_mapped_host(m_pub_h_);
        m_pub_h_ = nullptr;
        m_pub_d_ = nullptr;
    }
}

void Dflash2Drafter::destroy_graphs() {
    for (CapturedGraph& g : graphs_) {
        if (g.exec != nullptr) cudaGraphExecDestroy(g.exec);
        g.exec = nullptr;
    }
    graphs_.clear();
    for (CondGraph& g : cond_graphs_) {
        if (g.exec != nullptr) cudaGraphExecDestroy(g.exec);
        g.exec = nullptr;
    }
    cond_graphs_.clear();
}

void Dflash2Drafter::invalidate_graphs(int sess) {
    for (size_t i = 0; i < graphs_.size();) {
        bool hit = false;
        for (int k = 0; k < graphs_[i].count; ++k) {
            if (graphs_[i].sess[k] == sess) { hit = true; break; }
        }
        if (hit) {
            if (graphs_[i].exec != nullptr) cudaGraphExecDestroy(graphs_[i].exec);
            graphs_[i] = graphs_.back();
            graphs_.pop_back();
        } else {
            ++i;
        }
    }
    for (size_t i = 0; i < cond_graphs_.size();) {
        if (cond_graphs_[i].sess == sess) {
            if (cond_graphs_[i].exec != nullptr) cudaGraphExecDestroy(cond_graphs_[i].exec);
            cond_graphs_[i] = cond_graphs_.back();
            cond_graphs_.pop_back();
        } else {
            ++i;
        }
    }
}

template <class RecordFn>
bool Dflash2Drafter::run_captured_graph(int count, int flags, const int* sess, const int64_t* min_p, cudaStream_t s,
                                         const RecordFn& record, std::string& err) {
    if (count < 1 || count > kGraphSlots) return record(err);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) return record(err);
    for (CapturedGraph& g : graphs_) {
        if (g.count != count || g.flags != flags) continue;
        bool eq = true;
        for (int i = 0; i < count; ++i) {
            if (g.sess[i] != sess[i] || g.min_pos[i] != min_p[i]) { eq = false; break; }
        }
        if (!eq) continue;
        g.stamp = ++graph_lru_;
        if (cudaGraphLaunch(g.exec, s) != cudaSuccess) {
            err = "dflash2: captured draft graph launch failed";
            return false;
        }
        return true;
    }
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        (void) cudaGetLastError();
        return record(err);
    }
    const bool rec_ok = record(err);
    const cudaError_t end_st = cudaStreamEndCapture(s, &graph);
    if (!rec_ok || end_st != cudaSuccess || graph == nullptr) {
        if (graph != nullptr) cudaGraphDestroy(graph);
        (void) cudaGetLastError();
        if (!rec_ok) return false;
        return record(err);
    }
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
        cudaGraphDestroy(graph);
        (void) cudaGetLastError();
        return record(err);
    }
    cudaGraphDestroy(graph);
    CapturedGraph cg;
    cg.count = count;
    cg.flags = flags;
    cg.exec = exec;
    cg.stamp = ++graph_lru_;
    for (int i = 0; i < count; ++i) {
        cg.sess[i] = sess[i];
        cg.min_pos[i] = min_p[i];
    }
    if (graphs_.size() >= (size_t) kGraphCacheCap) {
        size_t vic = 0;
        for (size_t i = 1; i < graphs_.size(); ++i)
            if (graphs_[i].stamp < graphs_[vic].stamp) vic = i;
        if (graphs_[vic].exec != nullptr) cudaGraphExecDestroy(graphs_[vic].exec);
        graphs_[vic] = cg;
    } else {
        graphs_.push_back(cg);
    }
    if (cudaGraphLaunch(exec, s) != cudaSuccess) {
        err = "dflash2: captured draft graph launch failed";
        return false;
    }
    return true;
}

void* Dflash2Drafter::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        (void) cudaGetLastError();
        return nullptr;
    }
    allocs_.push_back(p);
    return p;
}

uint64_t Dflash2Drafter::plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                                    uint64_t head_bytes) {
    const uint64_t cap = (uint64_t) c.window + 64;
    const uint64_t rings = (uint64_t) c.layers * 2 * cap * c.n_kv * c.head_dim * 2;   // session 0's; the others' come on use
    const uint64_t taps = (uint64_t) kTapRows * c.targets.size() * g.n_embd * (4 + 2);
    // the draft scratch for a block per batch slot
    const int64_t rows = (int64_t) c.block * std::min(std::max(sessions, 1), kBatchSlots);
    const int64_t N = g.n_embd, AQ = (int64_t) c.n_head * c.head_dim, groups = N / c.conv_group;
    const uint64_t per_row = (uint64_t) (2 * N + 4 * groups + 2 * AQ + 2 * (int64_t) c.ff + c.rank + kernels::kLogprobStride) * 4 + 2 * N;
    // the solo draft's mask-token rows and candidate_path's pair scores
    const uint64_t solo = (uint64_t) (c.block - 1) * N * 4 + kernels::candidate_path_pair_floats(c.block - 1, c.top_k) * 4;
    const uint64_t att = kernels::gqa_decode_scratch_floats(cap + c.block, (int) rows, c.n_head, c.head_dim) * 4;
    // the head's top-k scratch (rows of an int8 head, or unpacked compact Q6_K rows when enabled via dflash2_q6k_i8)
    const bool q6k_compact_head = exp_flag("dflash2_q6k_i8", 0) != 0 && g.n_embd == 2048;
    const uint64_t compact_rows = q6k_compact_head ? (uint64_t) ((40282 + Dflash2CtxRows::kRows + 127) / 128 * 128) : 0;
    const uint64_t compact_bytes = q6k_compact_head ? compact_rows * ((uint64_t) g.n_embd + 4) : 0;
    const int64_t topk_rows = q6k_compact_head ? (int64_t) compact_rows
                                               : (int64_t) (head_bytes / (uint64_t) std::max<int64_t>(g.n_embd, 1));
    const uint64_t topk = kernels::head_topk::scratch_bytes(topk_rows, (int) rows);
    return section_bytes + rings + taps + topk + compact_bytes + solo + (uint64_t) rows * per_row + att + (64ull << 20);
}

int Dflash2Drafter::tap_slot(int64_t l) const {
    for (size_t k = 0; k < c_.targets.size(); ++k)
        if (c_.targets[k] == l) return (int) k;
    return -1;
}

bool Dflash2Drafter::load_bsltdf2(const FileRange& section, const ModelGeometry& g, uint64_t& data_offset,
                                  uint64_t& payload_bytes, Json& root, std::string& err) {
    return parse_bsltdf2(section, g, c_, data_offset, payload_bytes, root, err);
}

bool Dflash2Drafter::load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions,
                          std::string& err, int max_pass_slots) {
    destroy_graphs();
    const bool bsltdf2 = has_bsltdf2_magic(section);
    uint64_t data_off = 0;
    uint64_t payload_bytes = section.bytes;
    Json bslt_root;
    if (bsltdf2) {
        if (!load_bsltdf2(section, g, data_off, payload_bytes, bslt_root, err)) return false;
    } else {
        if (!Dflash2Config::from_meta(meta, g, section.bytes, c_, err)) return false;
    }
    vocab_ = vocab;
    const Json* tens = bsltdf2 ? bslt_root.get("tensors") : meta.get("dflash2")->get("tensors");
    if (tens == nullptr || !tens->is_object()) { err = "dflash2: missing tensor table"; return false; }
    n_embd_ = g.n_embd;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int NT = (int) c_.targets.size();
    // the payload's bytes, as they are, to the device
    std::vector<uint8_t> host((size_t) payload_bytes);
    if (!read_range_at(section, data_off, host.data(), payload_bytes, err)) return false;
    bool ok = true;
    w_ = (uint8_t*) dev(payload_bytes, ok);
    if (!ok || cudaMemcpy(w_, host.data(), payload_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dflash2: the weights do not fit on the device";
        return false;
    }
    // a tensor's place in the payload; `type` its stored type (BF16 when the record names none)
    auto find_as = [&](const std::string& name, int64_t elems, uint64_t& off, std::string& type) {
        const Json* t = tens->get(name);
        const Json* ty = t ? (t->get("type") ? t->get("type") : t->get("dtype")) : nullptr;
        type = ty != nullptr && ty->is_string() ? ty->s : "BF16";
        const uint64_t want = type == "BF16"           ? (uint64_t) elems * 2
                              : type == "F32"          ? (uint64_t) elems * 4
                              : type == "Q8_0"         ? (uint64_t) elems / 32 * 34
                              : type == "NVFP4_PLANES" ? (uint64_t) elems / 64 * 36
                                                       : 0;
        if (want == 0 || !dflash2_span(t, want, payload_bytes, off)) {
            err = "dflash2: tensor " + name + " is missing or has the wrong size or type";
            return false;
        }
        return true;
    };
    auto find_bf16 = [&](const std::string& name, int64_t elems, uint64_t& off) {
        std::string type;
        if (!find_as(name, elems, off, type)) return false;
        if (type != "BF16") { err = "dflash2: tensor " + name + " is not BF16"; return false; }
        return true;
    };
    auto bf = [&](const std::string& name, int64_t elems) -> const uint16_t* {
        uint64_t off = 0;
        return find_bf16(name, elems, off) ? (const uint16_t*) (w_ + off) : nullptr;
    };
    auto f32 = [&](const std::string& name, int64_t elems) -> float* {
        uint64_t off = 0;
        std::string type;
        if (!find_as(name, elems, off, type)) return nullptr;
        if (type == "F32") {
            if (((uintptr_t) (w_ + off) & 3u) == 0) return (float*) (w_ + off);
            float* d = (float*) dev((size_t) elems * 4, ok);
            if (!ok || cudaMemcpy(d, host.data() + off, (size_t) elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2: out of device memory";
                return nullptr;
            }
            return d;
        }
        if (type != "BF16") {
            err = "dflash2: tensor " + name + " must be BF16 or F32";
            return nullptr;
        }
        std::vector<float> v((size_t) elems);
        const uint16_t* src = (const uint16_t*) (host.data() + off);
        for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = bf16_to_f32(src[i]);
        float* d = (float*) dev((size_t) elems * 4, ok);
        if (!ok || cudaMemcpy(d, v.data(), (size_t) elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: out of device memory";
            return nullptr;
        }
        return d;
    };
    // a projection as stored: BF16 rows, NVFP4 planes (its FP32 scale in the record), or Q8_0 blocks laid out as Q8 planes
    // in place
    void* q8_tmp = nullptr;
    size_t q8_cap = 0;
    auto mat = [&](const std::string& name, int64_t rows, int64_t K) -> Mat {
        Mat m;
        uint64_t off = 0;
        std::string type;
        if (!err.empty() || !find_as(name, rows * K, off, type)) return m;
        m.w = w_ + off;
        if (type == "BF16") return m;
        if (type == "NVFP4_PLANES") {
            const Json* sc = tens->get(name)->get("scale");
            if (sc == nullptr || !sc->is_number() || !kernels::nvfp4p::fits(rows, K)) {
                err = "dflash2: NVFP4 tensor " + name + " lacks its scale or has a shape the engine does not run";
                return m;
            }
            const float v = (float) sc->num();
            float* d = (float*) dev(sizeof(float), ok);
            if (!ok || cudaMemcpy(d, &v, sizeof v, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2: out of device memory";
                return m;
            }
            m.scale = d;
            m.fmt = wg::Format::Nvfp4;
            return m;
        }
        if (type != "Q8_0") {
            err = "dflash2: projection " + name + " has unsupported type " + type;
            return m;
        }
        const size_t n = (size_t) (rows * K) / 32 * 34;
        if (n > q8_cap) {
            if (q8_tmp) cudaFree(q8_tmp);
            q8_tmp = nullptr;
            q8_cap = n;
            if (cudaMalloc(&q8_tmp, n) != cudaSuccess) { err = "dflash2: out of device memory"; return m; }
        }
        if (cudaMemcpy(q8_tmp, w_ + off, n, cudaMemcpyDeviceToDevice) != cudaSuccess) { err = "dflash2: load failed"; return m; }
        wg::q8_planes(q8_tmp, rows, K, w_ + off, nullptr);
        m.fmt = wg::Format::Q8;
        return m;
    };
    const int groups = (int) (N / c_.conv_group);
    if (bsltdf2) {
        fc_ = mat("dflash2.fc.weight", N, N * NT);
        hidden_norm_ = f32("dflash2.hidden_norm.weight", N);
        norm_ = f32("dflash2.norm.weight", N);
        sel_h_ = mat("dflash2.selector.hidden.weight", c_.rank, N);
        {
            const Json* t = tens->get("dflash2.selector.pred");
            const Json* b = t ? t->get("bytes") : nullptr;
            sel_rows_ = b ? (int64_t) (b->u64() / 2 / (uint64_t) c_.rank) : 0;
            pred_ = bf("dflash2.selector.pred", sel_rows_ * c_.rank);
            succ_ = bf("dflash2.selector.succ", sel_rows_ * c_.rank);
        }
        L_.resize((size_t) c_.layers);
        for (int l = 0; l < c_.layers && err.empty(); ++l) {
            const std::string p = "dflash2.blk." + std::to_string(l) + ".";
            Layer& D = L_[(size_t) l];
            D.q = mat(p + "attn_q.weight", AQ, N);
            D.k = mat(p + "attn_k.weight", KV, N);
            D.v = mat(p + "attn_v.weight", KV, N);
            D.o = mat(p + "attn_output.weight", N, AQ);
            D.gate = mat(p + "ffn_gate.weight", c_.ff, N);
            D.up = mat(p + "ffn_up.weight", c_.ff, N);
            D.down = mat(p + "ffn_down.weight", N, c_.ff);
            D.conv_a = mat(p + "attn_conv.weight", 4LL * groups, N);
            D.conv_f = mat(p + "ffn_conv.weight", 4LL * groups, N);
            if (err.empty() && (D.k.fmt != D.q.fmt || D.v.fmt != D.q.fmt || D.up.fmt != D.gate.fmt))
                err = "dflash2: layer " + std::to_string(l) + "'s projections of one product are stored in different types";
            D.attn_norm = f32(p + "attn_norm.weight", N);
            D.post_norm = f32(p + "post_attention_norm.weight", N);
            D.q_norm = f32(p + "attn_q_norm.weight", c_.head_dim);
            D.k_norm = f32(p + "attn_k_norm.weight", c_.head_dim);
            D.base_a = f32(p + "attn_conv.base", 4 * N);
            D.base_f = f32(p + "ffn_conv.base", 4 * N);
        }
    } else {
        fc_ = mat("fc.weight", N, N * NT);
        hidden_norm_ = f32("hidden_norm.weight", N);
        norm_ = f32("norm.weight", N);
        sel_h_ = mat("candidate_selector.hidden_projection.weight", c_.rank, N);
        {   // the codebooks: [vocab][rank] each, the vocabulary checked at bind
            const Json* t = tens->get("candidate_selector.predecessor_codebook");
            const Json* b = t ? t->get("bytes") : nullptr;
            sel_rows_ = b ? (int64_t) (b->u64() / 2 / (uint64_t) c_.rank) : 0;
            pred_ = bf("candidate_selector.predecessor_codebook", sel_rows_ * c_.rank);
            succ_ = bf("candidate_selector.successor_codebook", sel_rows_ * c_.rank);
        }
        L_.resize((size_t) c_.layers);
        for (int l = 0; l < c_.layers && err.empty(); ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            Layer& D = L_[(size_t) l];
            D.q = mat(p + "self_attn.q_proj.weight", AQ, N);
            D.k = mat(p + "self_attn.k_proj.weight", KV, N);
            D.v = mat(p + "self_attn.v_proj.weight", KV, N);
            D.o = mat(p + "self_attn.o_proj.weight", N, AQ);
            D.gate = mat(p + "mlp.gate_proj.weight", c_.ff, N);
            D.up = mat(p + "mlp.up_proj.weight", c_.ff, N);
            D.down = mat(p + "mlp.down_proj.weight", N, c_.ff);
            D.conv_a = mat(p + "attention_conv.kernel_projection.weight", 4LL * groups, N);
            D.conv_f = mat(p + "mlp_conv.kernel_projection.weight", 4LL * groups, N);
            // a call's matrices share one format (q, k and v; gate and up; the commit's k and v)
            if (err.empty() && (D.k.fmt != D.q.fmt || D.v.fmt != D.q.fmt || D.up.fmt != D.gate.fmt))
                err = "dflash2: layer " + std::to_string(l) + "'s projections of one product are stored in different types";
            D.attn_norm = f32(p + "input_layernorm.weight", N);
            D.post_norm = f32(p + "post_attention_layernorm.weight", N);
            D.q_norm = f32(p + "self_attn.q_norm.weight", c_.head_dim);
            D.k_norm = f32(p + "self_attn.k_norm.weight", c_.head_dim);
            D.base_a = f32(p + "attention_conv.base_kernel", 4 * N);
            D.base_f = f32(p + "mlp_conv.base_kernel", 4 * N);
        }
    }
    if (q8_tmp) cudaFree(q8_tmp);
    if (!err.empty()) return false;
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: load failed on the device"; return false; }
    host.clear();
    host.shrink_to_fit();
    // the rings: a window and a block past it, so a block's own cells never cover a position the window still reads
    cap_ = c_.window + 64;
    const int n_sess = std::max(sessions, 1);
    rings_.assign((size_t) n_sess, std::vector<Ring>((size_t) c_.layers));
    ring_buf_.assign((size_t) n_sess, nullptr);
    free_ring_bufs_.clear();
    min_pos_.assign((size_t) n_sess, 0);
    if (!rings_for(0, err)) return false;
    const int B = c_.block, R = kTapRows;
    for (Lane& ln : lane_) {
        ln.taps = (float*) dev((size_t) R * NT * N * 4, ok);
        ln.act = dev((size_t) R * NT * N * 2, ok);
        ln.ctx = (float*) dev((size_t) R * N * 4, ok);
        ln.kb = (float*) dev((size_t) R * KV * 4, ok);
        ln.vb = (float*) dev((size_t) R * KV * 4, ok);
        ln.pos3 = (int32_t*) dev((size_t) R * 3 * 4, ok);
        if (ok && cudaHostAlloc((void**) &ln.h_pos, (size_t) kStages * R * 3 * 4, cudaHostAllocDefault) != cudaSuccess) ok = false;
    }
    act_ = lane_[0].act;
    kb_ = lane_[0].kb;
    vb_ = lane_[0].vb;
    // the draft scratch: bounded by one pass's slots (kPassRows / B, or max_pass_slots), while host staging holds all batch slots
    const int max_slots_h = std::min(n_sess, kBatchSlots);
    const int pass_cap_def = std::max(1, kPassRows / B);
    const int pass_cap = std::min(max_slots_h, max_pass_slots > 0 ? std::min(max_pass_slots, pass_cap_def) : pass_cap_def);
    const int RB = B * pass_cap;
    const int RB_host = B * max_slots_h;
    rows_max_ = RB;
    xn_ = (float*) dev((size_t) RB * N * 4, ok);
    if (ok && cudaStreamCreateWithFlags(&own_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    if (ok && cudaStreamCreateWithFlags(&early_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    if (ok && cudaEventCreateWithFlags(&early_done_, cudaEventDisableTiming) != cudaSuccess) ok = false;
    x_ = (float*) dev((size_t) RB * N * 4, ok);
    dyn_ = (float*) dev((size_t) RB * 4 * groups * 4, ok);
    q_ = (float*) dev((size_t) RB * AQ * 4, ok);
    qo_ = (float*) dev((size_t) RB * AQ * 4, ok);
    tmp_ = (float*) dev((size_t) RB * N * 4, ok);
    g_ = (float*) dev((size_t) RB * c_.ff * 4, ok);
    u_ = (float*) dev((size_t) RB * c_.ff * 4, ok);
    att_cells_ = cap_ + 64;
    att_scr_ = (float*) dev(kernels::gqa_decode_scratch_floats(att_cells_ + B, RB, c_.n_head, c_.head_dim) * 4, ok);
    selh_ = (float*) dev((size_t) RB * c_.rank * 4, ok);
    mask_x_ = (float*) dev((size_t) (B - 1) * N * 4, ok);
    mask_x_set_ = false;
    pairs_ = (float*) dev(kernels::candidate_path_pair_floats(B - 1, c_.top_k) * 4, ok);
    hq_ = dev((size_t) RB * N * 2 + 4096, ok);
    lp_ = (float*) dev((size_t) RB * kernels::kLogprobStride * 4, ok);
    tok_ = (int32_t*) dev((size_t) (4 * RB + 64) * 4, ok);   // draft_batch: the tokens, then 3 positions a row
    picks_ = (int32_t*) dev((size_t) (RB + 64) * 4, ok);
    ids_ = (int32_t*) dev((size_t) (RB + 64) * 4, ok);
    conf_ = (float*) dev((size_t) (RB + 64) * 4, ok);
    d_cond_ran_ = static_cast<uint32_t*>(dev(sizeof(uint32_t), ok));
    if (ok && d_cond_ran_ != nullptr)
        ok = cudaMemset(d_cond_ran_, 0, sizeof(uint32_t)) == cudaSuccess &&
             cudaStreamSynchronize(nullptr) == cudaSuccess;
    if (!ok || cudaHostAlloc((void**) &h_meta_, (size_t) (4 * RB_host + 64) * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_ids_, (size_t) (RB_host + 64) * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_conf_, (size_t) (RB_host + 64) * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "dflash2: out of device memory for its rings and scratch";
        return false;
    }
    d_cslots_ = (models::qwen4exp::Df2CommitSlot*) dev(
        (size_t) c_.layers * kBatchSlots * sizeof(models::qwen4exp::Df2CommitSlot), ok);
    if (h_cslots_) {
        cudaFreeHost(h_cslots_);
        h_cslots_ = nullptr;
    }
    cslots_stage_ = 0;
    if (!ok || cudaHostAlloc((void**) &h_cslots_,
                             (size_t) kStages * c_.layers * kBatchSlots * sizeof(models::qwen4exp::Df2CommitSlot),
                             cudaHostAllocDefault) != cudaSuccess) {
        err = "dflash2: out of device memory for commit slots";
        return false;
    }
    if (m_pub_h_ == nullptr) {
        void* ph = nullptr;
        void* pd = nullptr;
        if (!basalt::kernels::alloc_mapped_host(sizeof(kernels::MappedDraftPub), &ph, &pd, err)) return false;
        m_pub_h_ = static_cast<kernels::MappedDraftPub*>(ph);
        m_pub_d_ = static_cast<kernels::MappedDraftPub*>(pd);
    }
    cudaMemset(picks_, 0, (size_t) (RB + 64) * 4);
    // the window gemm's workspace: every call shape, for the most rows a call takes
    size_t need_p = 0, need_t = 0;
    auto need = [&](int64_t K, std::initializer_list<int64_t> rows, int T) {
        for (wg::Format f : {wg::Format::Bf16, wg::Format::Q8, wg::Format::Nvfp4}) {
            wg::Call cl;
            cl.fmt = f;
            cl.K = K;
            cl.n = 0;
            for (int64_t r : rows) cl.m[cl.n++].rows = r;
            size_t p = 0, t = 0;
            wg::workspace_need(cl, p, t);
            const size_t gr = (size_t) (T + wg::kRows - 1) / wg::kRows;
            need_p = std::max(need_p, p * gr);
            need_t = std::max(need_t, t * gr);
        }
    };
    need(N * NT, {N}, R);
    need(N, {KV, KV, KV}, R);
    need(N, {4LL * groups}, RB);
    need(N, {AQ, KV, KV}, RB);
    need(AQ, {N}, RB);
    need(N, {c_.ff, c_.ff}, RB);
    need(c_.ff, {N}, RB);
    need(N, {c_.rank}, RB);
    for (Lane& ln : lane_) {
        ln.ws.partial = (float*) dev(need_p * 4, ok);
        ln.ws.tickets = (int32_t*) dev(need_t * 4, ok);
        ln.ws.partial_floats = need_p;
        ln.ws.tickets_n = need_t;
        if (ok) cudaMemset(ln.ws.tickets, 0, need_t * 4);
    }
    if (!ok) { err = "dflash2: out of device memory for its workspace"; return false; }
    // the block's input rows: the anchor (set per draft), then the mask token
    std::vector<int32_t> tk((size_t) RB, c_.mask_id);
    cudaMemcpy(tok_, tk.data(), (size_t) RB * 4, cudaMemcpyHostToDevice);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: load failed on the device"; return false; }
    if (bsltdf2)
        basalt::log::info("basalt dflash2", "loaded %s (%d layers, block %d, window %d, %.0f MiB)",
                          section.path.c_str(), c_.layers, c_.block, c_.window, (double) payload_bytes / 1048576.0);
    return true;
}

// the native head's logits for `rows` quantized rows: Q6_K's two-stage vhead when available, a Q8_0 head held as bit
// planes through its own kernel, else the exact native MMVQ
void Dflash2Drafter::head_logits(const void* x_q8_1, int rows, cudaStream_t s) {
    if (!exact_head_ && head_->type() == 14 && head_->vproxy() != nullptr && vhead_scr_ != nullptr &&
        kernels::q6k_vhead_supported((int) n_embd_, (int) n_vocab_, rows))
        kernels::q6k_vhead(head_->vproxy(), head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows,
                           vhead_scr_, s);
    else if (head_->type() == 14 && kernels::q6k_head_supported((int) n_embd_, rows))
        kernels::q6k_head_mmvq(head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
    else if (head_->planes())
        kernels::q80p_mmvq(head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
    else
        kernels::native_mmvq(head_->type(), head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
}

bool Dflash2Drafter::bind(const NativeHead* head, int64_t n_vocab, std::string& err) {
    if (head == nullptr || !head->loaded() || (head->i8() == nullptr && !kernels::native_mmvq_supported(head->type()))) {
        err = "dflash2: the target's head is not in a form the drafter reads";
        return false;
    }
    if (native_embed() == nullptr) { err = "dflash2: the target's embedding is not the native table"; return false; }
    if (sel_rows_ != n_vocab) { err = "dflash2: the selector's vocabulary is not the target's"; return false; }
    head_ = head;
    mask_x_set_ = false;   // the mask rows again from the embedding bound now
    n_vocab_ = n_vocab;
    destroy_graphs();
    if (h_stage_) { cudaFreeHost(h_stage_); h_stage_ = nullptr; }
    if (stage_done_) { cudaEventDestroy(stage_done_); stage_done_ = nullptr; }
    stage_pending_ = false;
    map_ = nullptr;
    n_base_ = n_rows_ = 0;
    topk_scr_ = nullptr;
    i8_codes_ = nullptr;
    i8_scales_ = nullptr;
    own_i8_codes_ = nullptr;
    own_i8_scales_ = nullptr;
    compact_i8_ = false;
    vhead_scr_ = nullptr;
    head_max_cols_ = 0;
    logits_ = nullptr;
    lp_scr_ = nullptr;
    const char* env_exact = std::getenv("BASALT_DFLASH2_EXACT_HEAD");
    exact_head_ = exp_flag("dflash2_exact_head", 0) != 0 || (env_exact != nullptr && std::strcmp(env_exact, "1") == 0);
    bool ok = true;
    const int B = c_.block;
    const bool have_i8 = head->i8() != nullptr;
    const bool can_unpack_q6k = exp_flag("dflash2_q6k_i8", 0) != 0 && !exact_head_ && !have_i8 &&
                                head->type() == 14 && head->weights() != nullptr;
    if ((have_i8 || can_unpack_q6k) && n_embd_ == kernels::head_topk::kHidden && c_.top_k <= kernels::head_topk::kTop) {
        // the int8 rows' 16 best per column, no logits: over the draft vocabulary's rows and the context rows when the pack
        // lists one (or data/draft-vocab/qwen4-mtp.txt for 248320-vocab packs), else over every row of head->i8(); for a
        // Q6_K head without head_i8, unpack those listed/context rows once into compact device int8 storage
        std::vector<int32_t> base;
        bool have_list = false;
        if (dflash2_head_mode(vocab_.empty() ? 0 : vocab_.size()) == Dflash2Head::Listed) {
            if (!dflash2_read_list(vocab_, n_vocab, c_.top_k, base, err)) return false;
            have_list = true;
        } else if (n_vocab == 248320) {
            const std::string fallback = basalt::platform::install_root() + "/data/draft-vocab/qwen4-mtp.txt";
            have_list = read_text_draft_vocab(fallback, n_vocab, c_.top_k, base) ||
                        read_text_draft_vocab("data/draft-vocab/qwen4-mtp.txt", n_vocab, c_.top_k, base);
        }
        if (have_i8 || have_list) {
            int64_t scored = n_vocab;
            if (have_list) {
                n_base_ = (int64_t) base.size();
                n_rows_ = (n_base_ + Dflash2CtxRows::kRows + 127) / 128 * 128;
                map_ = (int32_t*) dev((size_t) n_rows_ * 4, ok);
                if (ok && cudaHostAlloc((void**) &h_stage_, (size_t) Dflash2CtxRows::kRows * 4, cudaHostAllocDefault) != cudaSuccess) {
                    h_stage_ = nullptr;
                    ok = false;
                }
                if (ok && cudaEventCreateWithFlags(&stage_done_, cudaEventDisableTiming) != cudaSuccess) {
                    stage_done_ = nullptr;
                    ok = false;
                }
                if (!ok) { (void) cudaGetLastError(); err = "dflash2: out of device memory for the draft vocabulary"; return false; }
                ctx_.reset(n_vocab, base.data(), n_base_);
                if (cudaMemcpy(map_, base.data(), (size_t) n_base_ * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemset(map_ + n_base_, 0xff, (size_t) (n_rows_ - n_base_) * 4) != cudaSuccess) {   // -1: unused
                    err = "dflash2: the draft vocabulary's map did not reach the device";
                    return false;
                }
                scored = n_rows_;
            }
            if (have_i8) {
                if (have_list)
                    basalt::log::info("basalt dflash2", "draft head over %lld listed tokens and %lld context rows",
                                      (long long) n_base_, (long long) Dflash2CtxRows::kRows);
                topk_scr_ = dev(kernels::head_topk::scratch_bytes(scored, rows_max_), ok);
                if (!ok) { err = "dflash2: out of device memory for the head's top-k scratch"; return false; }
                i8_codes_ = static_cast<const int8_t*>(head->i8());
                i8_scales_ = reinterpret_cast<const float*>(i8_codes_ + (((size_t) n_vocab * (size_t) n_embd_ + 15) & ~(size_t) 15));
                return true;
            }
            const size_t codes_bytes = (size_t) n_rows_ * (size_t) n_embd_;
            const size_t scales_bytes = (size_t) n_rows_ * sizeof(float);
            own_i8_codes_ = static_cast<int8_t*>(dev(codes_bytes, ok));
            own_i8_scales_ = static_cast<float*>(dev(scales_bytes, ok));
            topk_scr_ = dev(kernels::head_topk::scratch_bytes(n_rows_, rows_max_), ok);
            if (!ok) { err = "dflash2: out of device memory for the compact int8 draft head"; return false; }
            kernels::q6k_unpack_i8_rows(head->weights(), map_, (int) n_rows_, (int) n_vocab_, (int) n_embd_, own_i8_codes_,
                                        own_i8_scales_, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                (void) cudaGetLastError();
                err = "dflash2: failed to unpack Q6_K draft head";
                return false;
            }
            i8_codes_ = own_i8_codes_;
            i8_scales_ = own_i8_scales_;
            compact_i8_ = true;
            basalt::log::info("basalt dflash2", "unpacked Q6_K draft head over %lld listed tokens and %lld context rows (%.1f MiB)",
                              (long long) n_base_, (long long) Dflash2CtxRows::kRows,
                              (double) (codes_bytes + scales_bytes) / (1024.0 * 1024.0));
            return true;
        }
    }
    if (head->weights() == nullptr) { err = "dflash2: the int8 head's top-k takes a 2048-wide model and top_k 16 or less"; return false; }
    if (!exact_head_ && head->type() == 14 && head->vproxy() != nullptr &&
        kernels::q6k_vhead_supported((int) n_embd_, (int) n_vocab, 1)) {
        const size_t vs = kernels::q6k_vhead_scratch_bytes();
        vhead_scr_ = dev(vs, ok);
        if (ok && vhead_scr_ != nullptr) cudaMemset(vhead_scr_, 0, vs);
    }
    const bool use_raw_topk = kernels::row_topk_raw_supported((int) n_vocab, c_.top_k);
    const int cand_max = std::max(1, B - 1) * pass_slots();
    const int cap = vhead_scr_ != nullptr ? 32
                  : (head->type() == 14 && kernels::q6k_head_supported((int) n_embd_, 1)) ? 12
                  : head->planes() ? 32
                  : std::max(B, 8);
    head_max_cols_ = use_raw_topk ? std::max(B, std::min(cand_max, cap)) : B;
    logits_ = (float*) dev((size_t) head_max_cols_ * (size_t) n_vocab * sizeof(float), ok);
    const size_t lp_b = use_raw_topk ? kernels::row_topk_raw_scratch_bytes(head_max_cols_, (int) n_vocab)
                                     : kernels::row_logprobs_scratch_floats(B, (int) n_vocab) * sizeof(float);
    lp_scr_ = (float*) dev(lp_b, ok);
    if (!ok) { err = "dflash2: out of device memory for the head's rows"; return false; }
    if (vhead_scr_ != nullptr)
        basalt::log::info("basalt dflash2", "draft head on Q6_K vhead over %lld tokens (up to %d columns/pass)",
                          (long long) n_vocab, head_max_cols_);
    return true;
}

uint64_t Dflash2Drafter::bind_bytes(const NativeHead* head, int64_t n_vocab) const {
    if (!on() || head == nullptr || !head->loaded() || n_vocab <= 0) return 0;
    const char* env_exact = std::getenv("BASALT_DFLASH2_EXACT_HEAD");
    const bool exact = exp_flag("dflash2_exact_head", 0) != 0 || (env_exact != nullptr && std::strcmp(env_exact, "1") == 0);
    const bool have_i8 = head->i8() != nullptr;
    const bool can_unpack_q6k = exp_flag("dflash2_q6k_i8", 0) != 0 && !exact && !have_i8 &&
                                head->type() == 14 && head->weights() != nullptr;
    if ((have_i8 || can_unpack_q6k) && n_embd_ == kernels::head_topk::kHidden && c_.top_k <= kernels::head_topk::kTop) {
        const bool have_list = dflash2_head_mode(vocab_.empty() ? 0 : vocab_.size()) == Dflash2Head::Listed || n_vocab == 248320;
        const int64_t rows = have_list ? (int64_t) ((40282 + Dflash2CtxRows::kRows + 127) / 128 * 128) : n_vocab;
        uint64_t b = kernels::head_topk::scratch_bytes(rows, rows_max_);
        if (have_list) b += (uint64_t) rows * 4;
        if (!have_i8) b += (uint64_t) rows * ((uint64_t) n_embd_ + sizeof(float));
        return b;
    }
    const int B = c_.block;
    const bool use_vhead = !exact && head->type() == 14 && head->vproxy() != nullptr &&
                           kernels::q6k_vhead_supported((int) n_embd_, (int) n_vocab, 1);
    const int cand_max = std::max(1, B - 1) * pass_slots();
    const int cap = use_vhead ? 32
                  : (head->type() == 14 && kernels::q6k_head_supported((int) n_embd_, 1)) ? 12
                  : head->planes() ? 32
                  : std::max(B, 8);
    const int head_cols = kernels::row_topk_raw_supported((int) n_vocab, c_.top_k) ? std::max(B, std::min(cand_max, cap)) : B;
    const uint64_t lp_b = kernels::row_topk_raw_supported((int) n_vocab, c_.top_k)
                              ? kernels::row_topk_raw_scratch_bytes(head_cols, (int) n_vocab)
                              : kernels::row_logprobs_scratch_floats(B, (int) n_vocab) * sizeof(float);
    return (uint64_t) head_cols * (uint64_t) n_vocab * sizeof(float) + lp_b +
           (use_vhead ? kernels::q6k_vhead_scratch_bytes() : 0);
}

void Dflash2Drafter::note_prompt(const int32_t* ids, int64_t n) {
    if (map_ == nullptr || ids == nullptr) return;
    const std::lock_guard<std::mutex> lock(ctx_mu_);
    ctx_.note_prompt(ids, n);
}

void Dflash2Drafter::zero_session(int sess) {
    restore_session(sess, 0);
}

void Dflash2Drafter::restore_session(int sess, int64_t pos) {
    std::string ignored;
    (void) join_early(nullptr, ignored);
    if (sess >= 0 && (size_t) sess < min_pos_.size()) {
        for (auto& ring : free_ring_bufs_)
            if (ring.sample == sess) ring.sample = -1;
        min_pos_[(size_t) sess] = std::max<int64_t>(0, pos);
        invalidate_graphs(sess);
    }
}

bool Dflash2Drafter::copy_session(int from, int to, std::string& err) {
    if (!join_early(own_, err)) return false;
    if (from == to) return true;
    if (from < 0 || (size_t) from >= rings_.size() || to < 0 || (size_t) to >= rings_.size()) {
        err = "dflash2: copy_session id out of range";
        return false;
    }
    if (!has_rings(from)) { err = "dflash2: copy_session source has no rings"; return false; }
    if (!has_rings(to) && !rings_for(to, err)) return false;
    const size_t bytes = (size_t) cap_ * (size_t) c_.n_kv * (size_t) c_.head_dim * 2;
    for (int l = 0; l < c_.layers; ++l) {
        const Ring& src = rings_[(size_t) from][(size_t) l];
        const Ring& dst = rings_[(size_t) to][(size_t) l];
        if (cudaMemcpyAsync(dst.k, src.k, bytes, cudaMemcpyDeviceToDevice, own_) != cudaSuccess ||
            cudaMemcpyAsync(dst.v, src.v, bytes, cudaMemcpyDeviceToDevice, own_) != cudaSuccess) {
            err = "dflash2: copy_session failed on the device";
            return false;
        }
    }
    if (cudaStreamSynchronize(own_) != cudaSuccess) {
        err = "dflash2: copy_session sync failed";
        return false;
    }
    min_pos_[(size_t) to] = min_pos_[(size_t) from];
    invalidate_graphs(to);
    return true;
}

// the anchors' rows, then the rows noted since the last upload into the map, ahead of the draft on `s`
bool Dflash2Drafter::ctx_send(const int32_t* anchors, int n, cudaStream_t s, std::string& err) {
    if (stage_pending_) {   // the last upload's copies read the staging until the stream passes its event
        if (cudaEventSynchronize(stage_done_) != cudaSuccess) { err = "dflash2: the context rows' upload failed"; return false; }
        stage_pending_ = false;
        const std::lock_guard<std::mutex> lock(ctx_mu_);
        ctx_.released();
    }
    Dflash2CtxRows::Upload u;
    {
        const std::lock_guard<std::mutex> lock(ctx_mu_);
        for (int i = 0; i < n; ++i) ctx_.note(anchors[i]);
        u = ctx_.stage(h_stage_);
        if (u.spans == 0 && ctx_.busy()) { err = "dflash2: the context rows' staging is lost"; return false; }
    }
    if (u.spans == 0) return true;
    bool ok = true;
    for (int k = 0; k < u.spans; ++k) {
        ok = ok && cudaMemcpyAsync(map_ + n_base_ + u.first[k], h_stage_ + u.first[k], (size_t) u.n[k] * 4, cudaMemcpyHostToDevice,
                                   s) == cudaSuccess;
        if (ok && compact_i8_) {
            kernels::q6k_unpack_i8_rows(head_->weights(), map_ + n_base_ + u.first[k], u.n[k], (int) n_vocab_, (int) n_embd_,
                                        own_i8_codes_ + (size_t) (n_base_ + u.first[k]) * (size_t) n_embd_,
                                        own_i8_scales_ + n_base_ + u.first[k], s);
            ok = cudaGetLastError() == cudaSuccess;
        }
    }
    if (!ok || cudaEventRecord(stage_done_, s) != cudaSuccess) {
        // a queued copy may still read the staging: it is free again only once the stream has drained
        (void) cudaGetLastError();
        if (cudaStreamSynchronize(s) == cudaSuccess) {
            const std::lock_guard<std::mutex> lock(ctx_mu_);
            ctx_.released();
        }
        err = "dflash2: the context rows' upload failed";
        return false;
    }
    stage_pending_ = true;
    const std::lock_guard<std::mutex> lock(ctx_mu_);
    ctx_.sent(u);
    return true;
}

void Dflash2Drafter::gemm(const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act,
                          int T, const kernels::wgemm::Workspace& ws, cudaStream_t s, kernels::q8mma::Table table) const {
    if (w[0]->fmt == wg::Format::Q8 && kernels::q8mma::takes(table, K, T)) {
        for (int i0 = 0; i0 < n; i0 += kernels::q8mma::kMaxSegs) {   // each matrix's rows are its own in any group
            const int m = std::min(kernels::q8mma::kMaxSegs, n - i0);
            kernels::q8mma::Seg sg[kernels::q8mma::kMaxSegs];
            for (int i = 0; i < m; ++i)
                sg[i] = {w[i0 + i]->w, w[i0 + i]->w + rows[i0 + i] * K, (int) rows[i0 + i], y[i0 + i], rows[i0 + i]};
            kernels::q8mma::run(table, sg, m, K, static_cast<const uint16_t*>(act), T, s);
        }
        return;
    }
    for (int i0 = 0; i0 < n; i0 += wg::kMaxMatrices) {   // each matrix's rows are its own in any group
        wg::Call cl;
        cl.fmt = w[0]->fmt;
        cl.K = K;
        cl.n = std::min(wg::kMaxMatrices, n - i0);
        for (int i = 0; i < cl.n; ++i) cl.m[i] = {w[i0 + i]->w, rows[i0 + i], w[i0 + i]->scale, y[i0 + i], rows[i0 + i]};
        wg::gemm(cl, act, T, ws, s);
    }
}

// layers l0 .. l1 - 1's K and V rows of the committed context (ln.act, T rows) in one launch: layer l's at kb / vb +
// (l - l0) * T * KV.  kv_layers(T): the layers whose rows fit the buffers together.
int Dflash2Drafter::kv_layers(int T) const { return std::max(1, std::min(c_.layers, kTapRows / std::max(T, 1))); }
void Dflash2Drafter::kv_project(Lane& ln, int T, int l0, int l1, cudaStream_t s) const {
    const int64_t KV = (int64_t) c_.n_kv * c_.head_dim;
    constexpr size_t kMaxKvMats = 2 * (size_t) models::qwen4exp::kDf2MaxLayers;
    const size_t m = 2 * (size_t) (l1 - l0);
    const Mat* w_stack[kMaxKvMats];
    int64_t r_stack[kMaxKvMats];
    float* y_stack[kMaxKvMats];
    std::vector<const Mat*> w_heap;
    std::vector<int64_t> r_heap;
    std::vector<float*> y_heap;
    const Mat** w = m <= kMaxKvMats ? w_stack : (w_heap.resize(m), w_heap.data());
    int64_t* r = m <= kMaxKvMats ? r_stack : (r_heap.resize(m), r_heap.data());
    float** y = m <= kMaxKvMats ? y_stack : (y_heap.resize(m), y_heap.data());
    for (int l = l0; l < l1; ++l) {
        const size_t i = 2 * (size_t) (l - l0);
        w[i] = &L_[(size_t) l].k;
        w[i + 1] = &L_[(size_t) l].v;
        r[i] = KV;
        r[i + 1] = KV;
        y[i] = ln.kb + (size_t) (l - l0) * T * KV;
        y[i + 1] = ln.vb + (size_t) (l - l0) * T * KV;
    }
    gemm(w, r, y, (int) m, n_embd_, ln.act, T, ln.ws, s);
}

uint64_t Dflash2Drafter::ring_set_bytes() const {
    return (uint64_t) c_.layers * 2 * (uint64_t) cap_ * (uint64_t) c_.n_kv * (uint64_t) c_.head_dim * 2;
}

int Dflash2Drafter::active_rings() const {
    int n = 0;
    for (void* p : ring_buf_)
        if (p != nullptr) ++n;
    return n;
}

bool Dflash2Drafter::can_acquire_ring(int sess) const {
    if (sess < 0 || (size_t) sess >= ring_buf_.size()) return false;
    if (ring_buf_[(size_t) sess] != nullptr) return true;
    if (!free_ring_bufs_.empty()) return true;
    return max_rings_ <= 0 || allocated_rings() < max_rings_;
}

void Dflash2Drafter::forget_samples() {
    for (auto& ring : free_ring_bufs_) ring.sample = -1;
}

bool Dflash2Drafter::rings_for(int sess, std::string& err, bool* resumed) {
    if (resumed) *resumed = false;
    if (sess < 0 || (size_t) sess >= rings_.size()) {
        err = "dflash2: rings for a session the drafter does not hold";
        return false;
    }
    if (has_rings(sess)) return true;
    // one allocation a set: a ring's bytes alone would each round up to the driver's page
    const uint64_t one = (uint64_t) cap_ * (uint64_t) c_.n_kv * (uint64_t) c_.head_dim * 2, bytes = ring_set_bytes();
    void* p = nullptr;
    bool reused = false;
    int64_t first = 0;
    if (!free_ring_bufs_.empty()) {
        for (auto& ring : free_ring_bufs_) {
            if (ring.sample != sess) continue;
            std::swap(ring, free_ring_bufs_.back());
            if (resumed) {
                *resumed = true;
                first = free_ring_bufs_.back().first;
            }
            break;
        }
        p = free_ring_bufs_.back().data;
        free_ring_bufs_.pop_back();
        reused = true;
    } else {
        if (max_rings_ > 0 && allocated_rings() >= max_rings_) {
            err = "dflash2: ring pool limit reached";
            return false;
        }
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            err = std::string("dflash2: a session's rings: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (!(resumed && *resumed) &&
        (cudaMemset(p, 0, bytes) != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess)) {
        err = std::string("dflash2: zeroing a session's rings: ") + cudaGetErrorString(cudaGetLastError());
        if (reused) free_ring_bufs_.push_back({p});
        else cudaFree(p);
        return false;
    }
    ring_buf_[(size_t) sess] = p;
    uint8_t* base = (uint8_t*) p;
    std::vector<Ring>& rs = rings_[(size_t) sess];
    for (size_t l = 0; l < rs.size(); ++l) {
        rs[l].k = (uint16_t*) (base + (2 * l) * one);
        rs[l].v = (uint16_t*) (base + (2 * l + 1) * one);
    }
    min_pos_[(size_t) sess] = first;
    invalidate_graphs(sess);
    if (sess > 0 && !reused)
        basalt::log::info("basalt dflash2", "session %d's ring set: %.1f MiB on the device (pool %d/%d)", sess,
                          (double) bytes / 1048576.0, allocated_rings(), max_rings_ > 0 ? max_rings_ : (int) rings_.size());
    return true;
}

bool Dflash2Drafter::detach_rings(int sess, std::string& err, bool sample) {
    if (sess < 0 || (size_t) sess >= ring_buf_.size() || ring_buf_[(size_t) sess] == nullptr) return true;
    if (!join_early(nullptr, err)) return false;
    invalidate_graphs(sess);
    void* p = ring_buf_[(size_t) sess];
    ring_buf_[(size_t) sess] = nullptr;
    for (Ring& rg : rings_[(size_t) sess]) rg = Ring{};
    free_ring_bufs_.push_back({p, sample ? sess : -1, min_pos_[(size_t) sess]});
    min_pos_[(size_t) sess] = 0;
    return true;
}

size_t Dflash2Drafter::trim_free_rings(int keep) {
    std::string ignored;
    (void) join_early(nullptr, ignored);
    const size_t want = (size_t) std::max(0, keep);
    if (free_ring_bufs_.size() <= want) return 0;
    (void) cudaDeviceSynchronize();
    size_t freed = 0;
    while (free_ring_bufs_.size() > want) {
        void* p = free_ring_bufs_.back().data;
        free_ring_bufs_.pop_back();
        if (p != nullptr) cudaFree(p);
        ++freed;
    }
    return freed;
}

bool Dflash2Drafter::join_early(cudaStream_t s, std::string& err) {
    if (!early_pending_) return true;
    early_pending_ = false;
    if (s == nullptr) {
        if (cudaEventSynchronize(early_done_) != cudaSuccess) {
            err = std::string("dflash2: early commit sync failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    }
    if (cudaStreamWaitEvent(s, early_done_, 0) != cudaSuccess) {
        err = std::string("dflash2: early commit join failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

void Dflash2Drafter::note_anchor(int32_t anchor) {
    if (map_ == nullptr) return;
    const std::lock_guard<std::mutex> lock(ctx_mu_);
    ctx_.note(anchor);
}

bool Dflash2Drafter::flush_ctx_pending(cudaStream_t s, std::string& err) {
    return map_ == nullptr || ctx_send(nullptr, 0, s, err);
}

void Dflash2Drafter::wait_mapped_pub(cudaStream_t s) {
    if (!pub_active_ || m_pub_h_ == nullptr) return;
    static const bool san_on = std::getenv("NV_SANITIZER_INJECTION_TRANSPORT_TYPE") != nullptr;
    const uint32_t want = pub_epoch_;
    if (san_on) {
        (void) cudaStreamSynchronize(s);
    } else {
        uint32_t spins = 0;
        const auto t0 = std::chrono::steady_clock::now();
        volatile uint32_t* const ep = &m_pub_h_->done_epoch;
        while (__atomic_load_n(ep, __ATOMIC_ACQUIRE) != want) {
            basalt::platform::cpu_relax();
            if ((++spins & 1023u) == 0) {
                const cudaError_t q = cudaStreamQuery(s);
                if (q != cudaErrorNotReady && q != cudaSuccess) break;
                if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(20)) break;
            }
        }
        if (__atomic_load_n(ep, __ATOMIC_ACQUIRE) != want) (void) cudaStreamSynchronize(s);
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    pub_active_ = false;
    batch_synced_ = true;
}

bool Dflash2Drafter::commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err) {
    if (n <= 0) return true;
    if (lane < 0 || lane > 1 || sess < 0 || (size_t) sess >= rings_.size() || row0 < 0 || row0 + n > kTapRows) {
        err = "dflash2: a commit outside the drafter's rows";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a commit for a session without its rings"; return false; }
    if (pos == 0) min_pos_[(size_t) sess] = 0;
    else if (pos < min_pos_[(size_t) sess]) min_pos_[(size_t) sess] = std::max<int64_t>(0, pos);
    Lane& ln = lane_[lane];
    if (lane == 1) s = own_;
    if (s != early_ && !join_early(s, err)) return false;
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    // the staging is a ring: lane 0's stream is synced each round (take), lane 1's commits return once run, and the rows
    // committed between two syncs are far fewer than the ring holds
    if (ln.at + n > (int64_t) kStages * kTapRows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += n;
    for (int t = 0; t < n; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(ln.pos3, hp, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s);
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    wg::pack(ln.taps + (size_t) row0 * K, K, K, n, ln.act, s);
    {
        const Mat* w[1] = {&fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, ln.act, n, ln.ws, s, kernels::q8mma::Table::Fc);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, n, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    const int per = kv_layers(n);
    for (int l0 = 0; l0 < c_.layers; l0 += per) {
        const int l1 = std::min(c_.layers, l0 + per);
        kv_project(ln, n, l0, l1, s);
        for (int l = l0; l < l1; ++l) {
            const Layer& D = L_[(size_t) l];
            const Ring& rg = rings_[(size_t) sess][(size_t) l];
            kernels::attn_qk_prepare(nullptr, ln.kb + (size_t) (l - l0) * n * KV, ln.vb + (size_t) (l - l0) * n * KV, nullptr,
                                     D.k_norm, c_.eps, rope, ln.pos3, n, 0, c_.n_kv, nullptr, rg.k, rg.v, pos, s, c_.head_dim,
                                     false, cap_);
        }
    }
    pdl.reset();
    if (lane == 1 && cudaStreamSynchronize(s) != cudaSuccess) { err = "dflash2: a prompt commit failed"; return false; }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::commit_after(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err) {
    (void) s;
    if (cudaStreamWaitEvent(early_, after, 0) != cudaSuccess) { err = "dflash2: an early commit could not wait"; return false; }
    if (!commit(0, sess, 0, n, pos, early_, err)) return false;
    if (cudaEventRecord(early_done_, early_) != cudaSuccess) {
        err = "dflash2: an early commit could not be recorded";
        return false;
    }
    (void) cudaStreamQuery(early_);
    early_pending_ = true;
    return true;
}

bool Dflash2Drafter::commit_window_after(cudaEvent_t after, const int* sess, const int* row0, const int* n,
                                         const int64_t* pos, int count, std::string& err) {
    if (cudaStreamWaitEvent(early_, after, 0) != cudaSuccess) {
        err = "dflash2: an early batch commit could not wait";
        return false;
    }
    if (!commit_window(sess, row0, n, pos, count, early_, err)) return false;
    if (cudaEventRecord(early_done_, early_) != cudaSuccess) {
        err = "dflash2: an early batch commit could not be recorded";
        return false;
    }
    (void) cudaStreamQuery(early_);
    early_pending_ = true;
    return true;
}

bool Dflash2Drafter::commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count,
                                   cudaStream_t s, std::string& err) {
    if (s != early_ && !join_early(s, err)) return false;
    int T = 0;
    for (int i = 0; i < count; ++i) {
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || row0[i] < 0 || n[i] < 0 || row0[i] + n[i] > kTapRows) {
            err = "dflash2: a commit outside the drafter's rows";
            return false;
        }
        if (!has_rings(sess[i])) { err = "dflash2: a commit for a session without its rings"; return false; }
        if (n[i] > 0) {
            if (pos[i] == 0) min_pos_[(size_t) sess[i]] = 0;
            else if (pos[i] < min_pos_[(size_t) sess[i]]) min_pos_[(size_t) sess[i]] = std::max<int64_t>(0, pos[i]);
        }
        T = std::max(T, row0[i] + n[i]);
    }
    if (T == 0) return true;
    Lane& ln = lane_[0];
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    int n_act = 0, max_n = 0;
    for (int i = 0; i < count; ++i)
        if (n[i] > 0) {
            ++n_act;
            max_n = std::max(max_n, n[i]);
        }
    const bool use_slots = n_act > 0 && n_act <= kBatchSlots && d_cslots_ != nullptr && h_cslots_ != nullptr;
    if (!use_slots) {
        if (ln.at + T > (int64_t) kStages * kTapRows) ln.at = 0;
        int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
        ln.at += T;
        for (int t = 0; t < T; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = 0;   // rows no slot keeps: projected, not stored
        for (int i = 0; i < count; ++i)
            for (int t = 0; t < n[i]; ++t) {
                int32_t* h = hp + (size_t) (row0[i] + t) * 3;
                h[0] = h[1] = h[2] = (int32_t) (pos[i] + t);
            }
        cudaMemcpyAsync(ln.pos3, hp, (size_t) T * 3 * 4, cudaMemcpyHostToDevice, s);
    } else {
        models::qwen4exp::Df2CommitSlot* hc = h_cslots_ + (size_t) cslots_stage_ * c_.layers * kBatchSlots;
        cslots_stage_ = (cslots_stage_ + 1) % kStages;
        for (int l = 0; l < c_.layers; ++l) {
            int s_idx = 0;
            for (int i = 0; i < count; ++i) {
                if (n[i] <= 0) continue;
                const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
                hc[(size_t) l * n_act + s_idx++] = {rg.k, rg.v, pos[i], row0[i], n[i]};
            }
        }
        cudaMemcpyAsync(d_cslots_, hc, (size_t) c_.layers * n_act * sizeof(models::qwen4exp::Df2CommitSlot),
                        cudaMemcpyHostToDevice, s);
    }
    const kernels::PdlScope pdl(true, true);
    wg::pack(ln.taps, K, K, T, ln.act, s);
    {
        const Mat* w[1] = {&fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, ln.act, T, ln.ws, s, kernels::q8mma::Table::Fc);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, T, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    const int per = kv_layers(T);
    for (int l0 = 0; l0 < c_.layers; l0 += per) {
        const int l1 = std::min(c_.layers, l0 + per);
        kv_project(ln, T, l0, l1, s);
        if (use_slots && l1 - l0 <= models::qwen4exp::kDf2MaxLayers) {
            models::qwen4exp::Df2CommitNorms norms{};
            for (int l = l0; l < l1; ++l) norms.k_norm[l - l0] = L_[(size_t) l].k_norm;
            models::qwen4exp::dflash2_kv_commit_slots_layers(
                ln.kb, ln.vb, norms, l1 - l0, T, c_.eps, c_.theta, d_cslots_ + (size_t) l0 * n_act, n_act, max_n, cap_,
                s, c_.n_kv);
        } else {
            for (int l = l0; l < l1; ++l) {
                const Layer& D = L_[(size_t) l];
                const float* kb = ln.kb + (size_t) (l - l0) * T * KV;
                const float* vb = ln.vb + (size_t) (l - l0) * T * KV;
                if (use_slots) {
                    models::qwen4exp::dflash2_kv_commit_slots(kb, vb, D.k_norm, c_.eps, c_.theta,
                                                             d_cslots_ + (size_t) l * n_act, n_act, max_n, cap_, s, c_.n_kv);
                } else {
                    for (int i = 0; i < count; ++i) {
                        if (n[i] <= 0) continue;
                        const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
                        kernels::attn_qk_prepare(nullptr, kb + (size_t) row0[i] * KV, vb + (size_t) row0[i] * KV, nullptr,
                                                 D.k_norm, c_.eps, rope, ln.pos3 + (size_t) row0[i] * 3, n[i], 0, c_.n_kv,
                                                 nullptr, rg.k, rg.v, pos[i], s, c_.head_dim, false, cap_);
                    }
                }
            }
        }
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::record_layers(int count, const int* sess, const int64_t* min_p, const int32_t* pos3, cudaStream_t s) {
    const int B = c_.block, RB = B * count;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    const bool fused_conv =
        (c_.conv_group == models::qwen4exp::kDf2ConvGroup) && (N == models::qwen4exp::kDf2Width || N == models::qwen4exp::kDf2WidthA3b);
    kernels::WindowSegs segs;
    segs.n = count;
    for (int i = 0; i <= count; ++i) segs.row0[i] = i * B;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    kernels::GqaWindowSeg gs[kernels::kWindowSegsMax];
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        if (l == 0 || !fused_conv) wg::norm_pack(x_, D.attn_norm, c_.eps, N, RB, act_, xn_, s);
        {
            const Mat* w[1] = {&D.conv_a};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
        }
        kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_a, act_, RB, N, c_.conv_group, s, &segs);
        {
            const Mat* w[3] = {&D.q, &D.k, &D.v};
            const int64_t r[3] = {AQ, KV, KV};
            float* y[3] = {q_, kb_, vb_};
            gemm(w, r, y, 3, N, act_, RB, lane_[0].ws, s);
        }
        kernels::PrepSegs ps;
        ps.n = count;
        for (int i = 0; i <= count; ++i) ps.row0[i] = i * B;
        for (int i = 0; i < count; ++i) {
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            ps.kc[i] = rg.k;
            ps.vc[i] = rg.v;
            ps.cell0[i] = pos3 + (size_t) i * B * 3;
            ps.cell_host[i] = min_p[i];
            kernels::GqaWindowSeg& g = gs[i];
            g = kernels::GqaWindowSeg{};
            g.k_cache = rg.k;
            g.v_cache = rg.v;
            g.pos0 = min_p[i];
            g.T = B;
            g.hi = min_p[i] + B;
            g.window = c_.window;
            g.cap = cap_;
            g.causal = c_.causal;
            g.min_pos = min_p[i];
            g.pos_dev = pos3 + (size_t) i * B * 3;
        }
        kernels::attn_qk_prepare_segs(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, c_.n_head, c_.n_kv, qo_, ps,
                                      s, c_.head_dim, false, cap_);
        // keep the wide split layout for solo too (68 CTAs = 1 wave on 84-SM AD103, matching 456b0c59 reduction order)
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, gs, count, att_scr_, att_cells_, nullptr, s,
                                      true, static_cast<uint16_t*>(act_));
        {
            const Mat* w[1] = {&D.o};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, AQ, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::Projection);
        }
        if (fused_conv) {
            models::qwen4exp::dflash2_conv2_add_norm_pack(tmp_, dyn_, 4LL * groups, D.base_a, B, count, x_, D.post_norm,
                                                           c_.eps, act_, xn_, s, (int) N);
        } else {
            kernels::dyn_conv2_add(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_a + 2 * N, x_, RB, N, c_.conv_group, s, &segs);
            wg::norm_pack(x_, D.post_norm, c_.eps, N, RB, act_, xn_, s);
        }
        {
            const Mat* w[1] = {&D.conv_f};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
        }
        kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_f, act_, RB, N, c_.conv_group, s, &segs);
        {
            const Mat* w[2] = {&D.gate, &D.up};
            const int64_t r[2] = {c_.ff, c_.ff};
            float* y[2] = {g_, u_};
            gemm(w, r, y, 2, N, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::SwiGLU);
        }
        kernels::swiglu_bf16(g_, u_, act_, RB, c_.ff, c_.ff, s);
        {
            const Mat* w[1] = {&D.down};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, c_.ff, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::Projection);
        }
        if (fused_conv && l + 1 < c_.layers) {
            models::qwen4exp::dflash2_conv2_add_norm_pack(tmp_, dyn_, 4LL * groups, D.base_f, B, count, x_,
                                                           L_[(size_t) (l + 1)].attn_norm, c_.eps, act_, xn_, s, (int) N);
        } else {
            kernels::dyn_conv2_add(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_f + 2 * N, x_, RB, N, c_.conv_group, s, &segs);
        }
    }
    return true;
}

bool Dflash2Drafter::record_draft_body(int sess, cudaStream_t s, std::string& err) {
    const int B = c_.block, D1 = B - 1;
    const int64_t N = n_embd_;
    const int64_t min_p = min_pos_[(size_t) sess];
    cudaMemcpyAsync(x_ + N, mask_x_, (size_t) D1 * N * 4, cudaMemcpyDeviceToDevice, s);
    native_embed()->gather_dev(tok_, 1, x_, s);
    if (!record_layers(1, &sess, &min_p, tok_ + 1, s)) {
        err = "dflash2: draft layer launch failed";
        return false;
    }
    // rows 1 .. B - 1: the head's candidates, the selector's projection, one path through them
    wg::norm_pack(x_ + N, norm_, c_.eps, N, D1, act_, xn_, s);
    if (topk_scr_ != nullptr) {
        if (D1 <= 24)
            kernels::head_topk::head_topk_compact(static_cast<const uint16_t*>(act_), D1, D1, D1, i8_codes_, i8_scales_,
                                                  map_, map_ != nullptr ? n_rows_ : n_vocab_, lp_, kernels::kLogprobStride,
                                                  topk_scr_, s, compact_i8_);
        else
            kernels::head_topk::run(static_cast<const uint16_t*>(act_), D1, D1, D1, i8_codes_, i8_scales_, map_,
                                    map_ != nullptr ? n_rows_ : n_vocab_, lp_, kernels::kLogprobStride, topk_scr_, s,
                                    compact_i8_);
    } else {
        kernels::native_quantize_q8_1(xn_, hq_, (int) N, D1, s);
        head_logits(hq_, D1, s);
        if (kernels::row_topk_raw_supported((int) n_vocab_, c_.top_k))
            kernels::row_topk_raw(logits_, D1, (int) n_vocab_, c_.top_k, lp_, kernels::kLogprobStride, 0, D1, D1, lp_scr_, s);
        else
            kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_, lp_scr_, s);
    }
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, D1, lane_[0].ws, s);
    }
    kernels::CandidateDraw draw;
    kernels::candidate_path(lp_, kernels::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1, ids_, conf_, draw,
                            s, nullptr, nullptr, pairs_);
    return true;
}

bool Dflash2Drafter::record_pass_body(const int* sess, int count, cudaStream_t s, std::string& err) {
    const int B = c_.block, D1 = B - 1, RB = B * count;
    const int64_t N = n_embd_;
    std::vector<int64_t> min_p((size_t) count);
    for (int i = 0; i < count; ++i) min_p[(size_t) i] = min_pos_[(size_t) sess[i]];
    native_embed()->gather_dev(tok_, RB, x_, s);
    if (!record_layers(count, sess, min_p.data(), tok_ + RB, s)) {
        err = "dflash2: batch draft layer launch failed";
        return false;
    }
    // every row through the head's norm (rows 1 .. B - 1 of each block are the candidates), the selector's projection
    wg::norm_pack(x_, norm_, c_.eps, N, RB, act_, xn_, s);
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
    }
    if (topk_scr_ != nullptr) {   // rows 1 .. B - 1 of each block
        if (count * D1 <= 24)
            kernels::head_topk::head_topk_compact(static_cast<const uint16_t*>(act_), count * D1, B, D1, i8_codes_,
                                                  i8_scales_, map_, map_ != nullptr ? n_rows_ : n_vocab_, lp_,
                                                  kernels::kLogprobStride, topk_scr_, s, compact_i8_);
        else
            kernels::head_topk::run(static_cast<const uint16_t*>(act_), count * D1, B, D1, i8_codes_, i8_scales_, map_,
                                    map_ != nullptr ? n_rows_ : n_vocab_, lp_, kernels::kLogprobStride, topk_scr_, s,
                                    compact_i8_);
    } else {   // the head's logits in wide column passes when row_topk_raw is supported, else a block at a time
        if (kernels::row_topk_raw_supported((int) n_vocab_, c_.top_k)) {
            const int total_cand = count * D1;
            kernels::native_quantize_q8_1_slots(xn_, hq_, (int) N, B, D1, total_cand, s);
            const size_t q81_row_bytes = kernels::native_q8_1_bytes((int) N, 1);
            for (int c0 = 0; c0 < total_cand; c0 += head_max_cols_) {
                const int m = std::min(head_max_cols_, total_cand - c0);
                head_logits(static_cast<const char*>(hq_) + (size_t) c0 * q81_row_bytes, m, s);
                kernels::row_topk_raw(logits_, m, (int) n_vocab_, c_.top_k, lp_, kernels::kLogprobStride, c0, B, D1, lp_scr_, s);
            }
        } else {
            for (int i = 0; i < count; ++i) {
                const size_t r1 = (size_t) i * B + 1;
                kernels::native_quantize_q8_1(xn_ + r1 * N, hq_, (int) N, D1, s);
                head_logits(hq_, D1, s);
                kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_ + r1 * kernels::kLogprobStride, lp_scr_,
                                      s);
            }
        }
    }
    kernels::candidate_path_slots(lp_ + (size_t) kernels::kLogprobStride, kernels::kLogprobStride, c_.top_k,
                                  selh_ + (size_t) c_.rank, pred_, succ_, c_.rank, tok_, D1, ids_, conf_, count,
                                  (int64_t) B * kernels::kLogprobStride, (int64_t) B * c_.rank, B, D1, s);
    return true;
}

bool Dflash2Drafter::draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err) {
    if (sess < 0 || (size_t) sess >= rings_.size() || head_ == nullptr) {
        err = "dflash2: a draft for a session the drafter does not hold";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a draft for a session without its rings"; return false; }
    if (!join_early(s, err)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    const int B = c_.block, D1 = B - 1;
    h_meta_[0] = anchor;
    for (int t = 0; t < B; ++t) h_meta_[1 + 3 * t] = h_meta_[2 + 3 * t] = h_meta_[3 + 3 * t] = (int32_t) (pos + t);
    if (!mask_x_set_) {   // the mask rows once: a draft gathers only its anchor
        const std::vector<int32_t> mk((size_t) D1, c_.mask_id);
        cudaMemcpyAsync(tok_ + 1, mk.data(), (size_t) D1 * 4, cudaMemcpyHostToDevice, s);
        native_embed()->gather_dev(tok_ + 1, D1, mask_x_, s);
        mask_x_set_ = true;
    }
    // the anchor, then 3 positions a row, in one copy (the mask rows' ids at tok_ + 1 are used once, above)
    cudaMemcpyAsync(tok_, h_meta_, (size_t) (1 + 3 * B) * 4, cudaMemcpyHostToDevice, s);
    // a window keeps drafts (scored tokens), then the anchor: the one kept token the rows may lack
    if (map_ != nullptr && !ctx_send(&anchor, 1, s, err)) return false;
    const int64_t min_p = min_pos_[(size_t) sess];
    const int flags = (exact_head_ ? 1 : 0) | (map_ != nullptr ? 2 : 0) | 4 | (compact_i8_ ? 8 : 0);
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    if (!run_captured_graph(1, flags, &sess, &min_p, s,
                            [&](std::string& e) { return record_draft_body(sess, s, e); }, err))
        return false;
    pdl.reset();
    if (m_pub_d_ != nullptr && D1 <= kernels::kPipeMaxT) {
        if (++pub_epoch_ == 0) ++pub_epoch_;
        kernels::GpuDraftPubArgs pa{};
        pa.n_segs = 1;
        pa.epoch = pub_epoch_;
        pa.n_draft[0] = D1;
        pa.static_anchor[0] = anchor;
        pa.static_pos[0] = pos;
        pa.d_tokens[0] = ids_;
        pa.d_conf[0] = conf_;
        kernels::gpu_publish_draft_tokens(pa, m_pub_d_, s);
        pub_active_ = true;
        pub_result_ = true;
    } else {
        cudaMemcpyAsync(h_ids_, ids_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(h_conf_, conf_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s);
        pub_active_ = false;
        pub_result_ = false;
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: draft failed on the device"; return false; }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

bool Dflash2Drafter::draft_cond_from_accept(int sess, const kernels::GpuAcceptOut& acc, const uint32_t* host_yield_d,
                                            cudaStream_t s, std::string& err) {
    (void) host_yield_d;
    cond_active_ = false;
    if (sess < 0 || (size_t) sess >= rings_.size() || head_ == nullptr || !has_rings(sess)) {
        err = "dflash2: conditional draft for an unready session";
        return false;
    }
    const int B = c_.block, D1 = B - 1;
    if (m_pub_d_ == nullptr || D1 > kernels::kPipeMaxT ||
        acc.d_next_anchor == nullptr || acc.d_next_pos == nullptr) {
        err = "dflash2: conditional draft buffers unavailable";
        return false;
    }
    if (!join_early(s, err)) return false;
    if (map_ != nullptr && !flush_ctx_pending(s, err)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    if (!mask_x_set_) {
        const std::vector<int32_t> mk((size_t) D1, c_.mask_id);
        cudaMemcpyAsync(tok_ + 1, mk.data(), (size_t) D1 * 4, cudaMemcpyHostToDevice, s);
        native_embed()->gather_dev(tok_ + 1, D1, mask_x_, s);
        mask_x_set_ = true;
    }
    const int flags = (exact_head_ ? 1 : 0) | (map_ != nullptr ? 2 : 0) | 4 | (compact_i8_ ? 8 : 0);
    const int64_t min_p = min_pos_[(size_t) sess];
    cudaGraphExec_t exec = nullptr;
    for (const CondGraph& g : cond_graphs_) {
        if (g.sess == sess && g.flags == flags && g.min_pos == min_p &&
            g.d_next_anchor == acc.d_next_anchor && g.d_next_pos == acc.d_next_pos) {
            exec = g.exec;
            break;
        }
    }
    if (exec == nullptr) {
        cudaStream_t cap_st = nullptr;
        cudaGraph_t graph = nullptr;
        bool ok = cudaStreamCreateWithFlags(&cap_st, cudaStreamNonBlocking) == cudaSuccess &&
                  cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
        if (ok) {
            bool rec = false;
            {
                std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
                kernels::gpu_prepare_dflash2_meta(acc.d_next_anchor, acc.d_next_pos, B, tok_, true, cap_st);
                rec = record_draft_body(sess, cap_st, err);
            }
            ok = cudaStreamEndCapture(cap_st, &graph) == cudaSuccess && rec && graph != nullptr;
        }
        if (ok) ok = cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess;
        if (graph) cudaGraphDestroy(graph);
        if (ok && exec != nullptr) {
            ok = cudaGraphUpload(exec, cap_st) == cudaSuccess && cudaStreamSynchronize(cap_st) == cudaSuccess;
        }
        if (cap_st) cudaStreamDestroy(cap_st);
        if (!ok || exec == nullptr) {
            if (exec) cudaGraphExecDestroy(exec);
            (void) cudaGetLastError();
            if (err.empty()) err = "dflash2: overlap draft graph capture failed";
            return false;
        }
        CondGraph cg;
        cg.sess = sess;
        cg.flags = flags;
        cg.min_pos = min_p;
        cg.d_next_anchor = acc.d_next_anchor;
        cg.d_next_pos = acc.d_next_pos;
        cg.d_any_stop = nullptr;
        cg.host_yield_d = nullptr;
        cg.exec = exec;
        cond_graphs_.push_back(cg);
    }
    if (cudaGraphLaunch(exec, s) != cudaSuccess) {
        err = std::string("dflash2: overlap draft graph launch failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (++pub_epoch_ == 0) ++pub_epoch_;
    kernels::GpuDraftPubArgs pa{};
    pa.n_segs = 1;
    pa.epoch = pub_epoch_;
    pa.n_draft[0] = D1;
    pa.d_anchor = acc.d_next_anchor;
    pa.d_pos = acc.d_next_pos;
    pa.d_tokens[0] = ids_;
    pa.d_conf[0] = conf_;
    pa.d_ran = nullptr;
    kernels::gpu_publish_draft_tokens(pa, m_pub_d_, s);
    (void) cudaStreamQuery(s);
    pub_active_ = true;
    pub_result_ = true;
    cond_active_ = true;
    if (cudaGetLastError() != cudaSuccess) {
        err = "dflash2: conditional draft enqueue failed on device";
        return false;
    }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

int Dflash2Drafter::take_cond(cudaStream_t s, int32_t* ids, float* conf, int max_n, bool& ran_out) {
    ran_out = false;
    cond_active_ = false;
    if (!pub_result_ || m_pub_h_ == nullptr) return 0;
    if (pub_active_) wait_mapped_pub(s);
    pub_anchor_ = m_pub_h_->anchor[0];
    pub_pos_ = m_pub_h_->pos[0];
    const int avail = m_pub_h_->n_draft[0];
    if (avail <= 0) return 0;
    ran_out = true;
    const int n = std::min(avail, max_n);
    std::copy(m_pub_h_->tokens, m_pub_h_->tokens + n, ids);
    std::copy(m_pub_h_->conf, m_pub_h_->conf + n, conf);
    return n;
}

void Dflash2Drafter::drain_cond(cudaStream_t s) {
    if (!cond_active_) return;
    cond_active_ = false;
    if (pub_active_) wait_mapped_pub(s);
}

bool Dflash2Drafter::draft_batch(const int* sess, const int32_t* anchor, const int64_t* pos, int count, cudaStream_t s,
                                 std::string& err) {
    if (count < 1 || count > kBatchSlots || head_ == nullptr) {
        err = "dflash2: a batch draft past the drafter's slots";
        return false;
    }
    for (int i = 0; i < count; ++i)
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || !has_rings(sess[i])) {
            err = "dflash2: a draft for a session without its rings";
            return false;
        }
    if (!join_early(s, err)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    if (map_ != nullptr && !ctx_send(anchor, count, s, err)) return false;   // every pass's anchors in one upload
    const int pass = pass_slots();
    const int D1 = drafts();
    const bool single_mapped = (m_pub_d_ != nullptr && count <= pass && count <= kernels::kPipeMaxSegs && D1 <= kernels::kPipeMaxT);
    pub_active_ = false;
    pub_result_ = false;
    for (int i0 = 0; i0 < count; i0 += pass)
        if (!draft_pass(sess + i0, anchor + i0, pos + i0, std::min(pass, count - i0), i0, s, err, single_mapped))
            return false;
    if (single_mapped) {
        if (++pub_epoch_ == 0) ++pub_epoch_;
        kernels::GpuDraftPubArgs pa{};
        pa.n_segs = count;
        pa.epoch = pub_epoch_;
        for (int sg = 0; sg < count; ++sg) {
            pa.n_draft[sg] = D1;
            pa.static_anchor[sg] = anchor[sg];
            pa.static_pos[sg] = pos[sg];
            pa.d_tokens[sg] = ids_ + (size_t) sg * D1;
            pa.d_conf[sg] = conf_ + (size_t) sg * D1;
        }
        kernels::gpu_publish_draft_tokens(pa, m_pub_d_, s);
        pub_active_ = true;
        pub_result_ = true;
    }
    batch_synced_ = false;
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rounds += count;
    return true;
}

// One pass of draft_batch: the blocks of slots out0 .. out0 + count - 1 of the call.  Each pass stages its tokens and
// positions in its own part of the pinned metadata and lands its drafts in its own part of the pinned drafts, so no pass
// waits for the one before it on the host.
bool Dflash2Drafter::draft_pass(const int* sess, const int32_t* anchor, const int64_t* pos, int count, int out0, cudaStream_t s,
                                std::string& err, bool skip_d2h) {
    const int B = c_.block, D1 = B - 1, RB = B * count;
    if (count < 1 || RB > rows_max_ || count > kernels::kWindowSegsMax || out0 + count > kBatchSlots) {
        err = "dflash2: a batch draft past the drafter's rows";
        return false;
    }
    // the blocks' tokens (the anchor, then the mask token) and positions, one upload
    int32_t* ht = h_meta_ + (size_t) 4 * B * out0;
    int32_t* hp = ht + RB;
    for (int i = 0; i < count; ++i)
        for (int t = 0; t < B; ++t) {
            ht[i * B + t] = t == 0 ? anchor[i] : c_.mask_id;
            int32_t* p3 = hp + (size_t) (i * B + t) * 3;
            p3[0] = p3[1] = p3[2] = (int32_t) (pos[i] + t);
        }
    cudaMemcpyAsync(tok_, ht, (size_t) RB * 4 * 4, cudaMemcpyHostToDevice, s);   // tokens, then positions (3 a row)
    const int flags = (exact_head_ ? 1 : 0) | (map_ != nullptr ? 2 : 0) | (compact_i8_ ? 8 : 0);
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    if (count <= kGraphSlots) {
        int64_t min_p[kGraphSlots];
        for (int i = 0; i < count; ++i) min_p[i] = min_pos_[(size_t) sess[i]];
        if (!run_captured_graph(count, flags, sess, min_p, s,
                                [&](std::string& e) { return record_pass_body(sess, count, s, e); }, err))
            return false;
    } else {
        if (!record_pass_body(sess, count, s, err)) return false;
    }
    pdl.reset();
    if (!skip_d2h) {
        cudaMemcpyAsync(h_ids_ + (size_t) out0 * D1, ids_, (size_t) count * D1 * 4, cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(h_conf_ + (size_t) out0 * D1, conf_, (size_t) count * D1 * 4, cudaMemcpyDeviceToHost, s);
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: batch draft failed on the device"; return false; }
    return true;
}

int Dflash2Drafter::take_batch(int i, cudaStream_t s, int32_t* ids, float* conf, int max_n) {
    if (pub_active_) wait_mapped_pub(s);
    if (!batch_synced_) {
        cudaStreamSynchronize(s);
        batch_synced_ = true;
    }
    const int D1 = drafts(), n = std::min(D1, max_n);
    if (pub_result_ && m_pub_h_ != nullptr && i < kernels::kPipeMaxSegs) {
        const size_t off = (size_t) i * kernels::kPipeMaxT;
        std::copy(m_pub_h_->tokens + off, m_pub_h_->tokens + off + n, ids);
        std::copy(m_pub_h_->conf + off, m_pub_h_->conf + off + n, conf);
        return n;
    }
    std::copy(h_ids_ + (size_t) i * D1, h_ids_ + (size_t) i * D1 + n, ids);
    std::copy(h_conf_ + (size_t) i * D1, h_conf_ + (size_t) i * D1 + n, conf);
    return n;
}

int Dflash2Drafter::take(cudaStream_t s, int32_t* ids, float* conf, int max_n) {
    if (pub_active_) wait_mapped_pub(s);
    else cudaStreamSynchronize(s);
    const int n = std::min(drafts(), max_n);
    if (pub_result_ && m_pub_h_ != nullptr) {
        std::copy(m_pub_h_->tokens, m_pub_h_->tokens + n, ids);
        std::copy(m_pub_h_->conf, m_pub_h_->conf + n, conf);
        return n;
    }
    std::copy(h_ids_, h_ids_ + n, ids);
    std::copy(h_conf_, h_conf_ + n, conf);
    return n;
}

}  // namespace basalt::core
