// src/models/qwen4exp/decode/dflash2.cpp - Qwen3.8-Flash-Next DFlash 2 block-diffusion speculative drafter.

#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/draft_cum.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace basalt::models::qwen4exp {
namespace {

namespace bk = basalt::kernels;
namespace bc = basalt::core;
namespace wg = basalt::kernels::wgemm;

constexpr char kMagic[8] = {'B', 'S', 'L', 'T', 'D', 'F', '2', '\x01'};
constexpr int kSoloCommitMax = 16;
constexpr int kChunkSlots = 8;
static_assert(kSoloCommitMax <= wg::kRows && kChunkSlots * kDf2Block <= wg::kRows, "dflash2 rows fit wgemm window");

uint64_t align_up(uint64_t n, uint64_t a = 256) { return (n + a - 1) & ~(a - 1); }

uint64_t q8_bytes(int64_t rows, int64_t cols) { return (uint64_t) rows * (uint64_t) (cols / 32) * 34ull; }

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;

    void* take_bytes(uint64_t bytes) {
        used = align_up(used, 256);
        void* p = base ? static_cast<void*>(base + used) : nullptr;
        used += bytes;
        return p;
    }

    template <class T>
    T* take(uint64_t n_elems) {
        return static_cast<T*>(take_bytes(n_elems * (uint64_t) sizeof(T)));
    }
};

bool read_bytes_at(const bc::FileRange& range, uint64_t rel_off, void* dst, size_t bytes, std::string& err) {
    if (rel_off + bytes > range.bytes) {
        err = "dflash2: unexpected EOF in " + range.path;
        return false;
    }
    std::FILE* f = std::fopen(range.path.c_str(), "rb");
    if (!f) {
        err = "dflash2: cannot open " + range.path;
        return false;
    }
    bool ok = false;
#if defined(_WIN32)
    ok = _fseeki64(f, (long long) (range.offset + rel_off), SEEK_SET) == 0;
#else
    ok = ::fseeko(f, (off_t) (range.offset + rel_off), SEEK_SET) == 0;
#endif
    if (ok) ok = std::fread(dst, 1, bytes, f) == bytes;
    std::fclose(f);
    if (!ok) err = "dflash2: failed reading " + range.path;
    return ok;
}

bool parse_dflash2_header(const bc::FileRange& range, Dflash2Meta& meta, std::string& err) {
    if (range.path.empty() || range.bytes < 16) {
        err = "dflash2: missing or truncated source";
        return false;
    }
    uint8_t head[16] = {};
    if (!read_bytes_at(range, 0, head, sizeof(head), err)) return false;
    if (std::memcmp(head, kMagic, sizeof(kMagic)) != 0) {
        err = "dflash2: invalid file magic in " + range.path;
        return false;
    }
    uint64_t json_len = 0;
    std::memcpy(&json_len, head + 8, sizeof(json_len));
    if (json_len == 0 || 16 + json_len > range.bytes || json_len > (16ull << 20)) {
        err = "dflash2: corrupt JSON header length in " + range.path;
        return false;
    }
    std::string jtxt((size_t) json_len, '\0');
    if (!read_bytes_at(range, 16, jtxt.data(), (size_t) json_len, err)) return false;

    bc::Json root;
    if (!bc::parse_json(jtxt.data(), jtxt.size(), root, err)) {
        err = "dflash2: JSON parse error: " + err;
        return false;
    }
    const auto req_int = [&](const char* k, int64_t& out) -> bool {
        const bc::Json* v = root.get(k);
        if (!v || v->type != bc::Json::Type::Int) {
            err = std::string("dflash2: missing integer header field ") + k;
            return false;
        }
        out = v->i64();
        return true;
    };
    int64_t v = 0;
    if (!req_int("block_count", v)) return false;
    meta.n_layers = (int) v;
    if (!req_int("block_size", v)) return false;
    meta.block_size = (int) v;
    if (!req_int("mask_token_id", v)) return false;
    meta.mask_token_id = (int32_t) v;
    if (!req_int("conv_kernel", v)) return false;
    meta.conv_kernel = (int) v;
    if (!req_int("conv_group", v)) return false;
    meta.conv_group = (int) v;
    if (!req_int("selector_rank", v)) return false;
    meta.selector_rank = (int) v;
    if (!req_int("selector_top_k", v)) return false;
    meta.selector_top_k = (int) v;
    if (!req_int("sliding_window", meta.sliding_window)) return false;
    if (!req_int("head_count", v)) return false;
    meta.n_head = (int) v;
    if (!req_int("head_count_kv", v)) return false;
    meta.n_head_kv = (int) v;
    if (!req_int("head_dim", v)) return false;
    meta.head_dim = (int) v;
    if (!req_int("hidden_size", v)) return false;
    meta.hidden_size = (int) v;
    if (!req_int("ffn_length", v)) return false;
    meta.ffn_length = (int) v;
    if (!req_int("vocab_size", meta.vocab_size)) return false;

    if (const bc::Json* j = root.get("logit_softcap"); j && j->is_number()) meta.logit_softcap = (float) j->num();
    if (const bc::Json* j = root.get("rope_freq_base"); j && j->is_number()) meta.rope_freq_base = (float) j->num();
    if (const bc::Json* j = root.get("rms_eps"); j && j->is_number()) meta.rms_eps = (float) j->num();

    const bc::Json* tg = root.get("targets");
    if (!tg || !tg->is_array()) {
        err = "dflash2: missing targets array";
        return false;
    }
    meta.targets.clear();
    for (const bc::Json& it : tg->items) {
        if (it.type != bc::Json::Type::Int) {
            err = "dflash2: invalid target layer id";
            return false;
        }
        meta.targets.push_back((int) it.i64());
    }

    const bc::Json* tm = root.get("tensors");
    if (!tm || !tm->is_object()) {
        err = "dflash2: missing tensors object";
        return false;
    }
    meta.data_offset = align_up(16 + json_len, 256);
    meta.tensors.clear();
    for (const auto& [name, val] : tm->members) {
        Dflash2Meta::TensorInfo ti;
        const bc::Json* dt = val.get("dtype");
        const bc::Json* sh = val.get("shape");
        const bc::Json* of = val.get("offset");
        const bc::Json* nb = val.get("bytes");
        if (!dt || !dt->is_string() || !sh || !sh->is_array() || !of || of->type != bc::Json::Type::Int || !nb ||
            nb->type != bc::Json::Type::Int || of->i64() < 0 || nb->i64() <= 0) {
            err = "dflash2: corrupt tensor metadata for " + name;
            return false;
        }
        ti.dtype = dt->s;
        ti.offset = (uint64_t) of->i64();
        ti.bytes = (uint64_t) nb->i64();
        for (const bc::Json& d : sh->items) {
            if (d.type != bc::Json::Type::Int || d.i64() <= 0) {
                err = "dflash2: invalid tensor shape for " + name;
                return false;
            }
            ti.shape.push_back(d.i64());
        }
        if (meta.data_offset + ti.offset + ti.bytes > range.bytes) {
            err = "dflash2: tensor out of bounds: " + name;
            return false;
        }
        meta.tensors.emplace_back(name, std::move(ti));
    }

    const bool shape_fn = (meta.hidden_size == kDf2Width && meta.n_head == kDf2Heads &&
                           meta.n_head_kv == kDf2KvHeads && meta.ffn_length == kDf2FFN);
    const bool shape_a3b = (meta.hidden_size == kDf2WidthA3b && meta.n_head == kDf2HeadsA3b &&
                            meta.n_head_kv == kDf2KvHeadsA3b && meta.ffn_length == kDf2FFNA3b);
    if ((!shape_fn && !shape_a3b) || meta.block_size != kDf2Block || meta.head_dim != kDf2HeadDim ||
        meta.conv_group != kDf2ConvGroup || meta.conv_kernel != 2 || meta.selector_rank != kDf2Rank ||
        meta.selector_top_k != kDf2TopK || (int) meta.targets.size() != kDf2Targets || meta.n_layers < 1 ||
        meta.n_layers > kDf2MaxLayers) {
        err = "dflash2: unsupported Qwen DFlash 2 checkpoint geometry";
        return false;
    }
    return true;
}

bool use_q8_backbone() {
    if (bc::exp_flag("dflash2_q8", 0) != 0) return true;
    const char* v = std::getenv("BASALT_DFLASH2_Q8");
    return v && std::strcmp(v, "1") == 0;
}

bool use_exact_head() {
    if (bc::exp_flag("dflash2_exact_head", 0) != 0) return true;
    const char* v = std::getenv("BASALT_DFLASH2_EXACT_HEAD");
    return v && std::strcmp(v, "1") == 0;
}

void measure_wgemm_ws(const Dflash2Meta& meta, bool q8_bb, size_t& max_partial, size_t& max_tickets) {
    max_partial = 0;
    max_tickets = 0;
    auto need = [&](wg::Format fmt, int64_t K, std::initializer_list<int64_t> rows, wg::Epilogue epi) {
        wg::Call c;
        c.fmt = fmt;
        c.K = K;
        c.epi = epi;
        c.n = (int) rows.size();
        int i = 0;
        for (int64_t r : rows) c.m[i++].rows = r;
        size_t pf = 0, tk = 0;
        wg::workspace_need(c, pf, tk);
        max_partial = std::max(max_partial, pf);
        max_tickets = std::max(max_tickets, tk);
    };
    const int64_t W = meta.hidden_size;
    const int64_t Q = meta.q_dim();
    const int64_t KV = meta.kv_dim();
    const int64_t FFN = meta.ffn_length;
    const int64_t DYN = meta.dyn_dim();
    const wg::Format bb = q8_bb ? wg::Format::Q8 : wg::Format::Nvfp4;
    need(wg::Format::Q8, kDf2Targets * W, {W}, wg::Epilogue::Store);
    need(bb, W, {KV, KV}, wg::Epilogue::Store);
    need(wg::Format::Q8, W, {DYN}, wg::Epilogue::Store);
    need(bb, W, {Q, KV, KV}, wg::Epilogue::Store);
    need(bb, Q, {W}, wg::Epilogue::Store);
    need(bb, W, {FFN, FFN}, wg::Epilogue::SwiGLU);
    need(bb, FFN, {W}, wg::Epilogue::Store);
    need(wg::Format::Bf16, W, {kDf2Rank}, wg::Epilogue::Store);
}

void score_head_cols(const bc::NativeHead* head, int width, const void* hq_q8_1, const float* hd_f32, float* logits,
                     int64_t n_vocab, int total_cols, void* vhead_scr, void* stream) {
    const bool exact = use_exact_head();
    const int type = head->type();
    const size_t q81_row_bytes = (size_t) (width / 32) * 36;
    const bool use_vhead = !exact && type == 14 && head->vproxy() != nullptr && vhead_scr != nullptr &&
                           bk::q6k_vhead_supported(width, (int) n_vocab, std::min(16, total_cols));
    const int step = use_vhead ? 16 : 8;
    for (int c0 = 0; c0 < total_cols; c0 += step) {
        const int nc = std::min(step, total_cols - c0);
        const void* hq_c = static_cast<const uint8_t*>(hq_q8_1) + (size_t) c0 * q81_row_bytes;
        float* lc = logits + (size_t) c0 * (size_t) n_vocab;
        if (type == 13) {
            const float* hdf = hd_f32 + (size_t) c0 * width;
            bk::native_q5_k_f32(head->weights(), hdf, nullptr, lc, width, (int) n_vocab, nc, stream);
        } else if (!exact && type == 14 && head->vproxy() != nullptr && vhead_scr != nullptr &&
                   bk::q6k_vhead_supported(width, (int) n_vocab, nc)) {
            bk::q6k_vhead(head->vproxy(), head->weights(), hq_c, lc, width, (int) n_vocab, nc, vhead_scr, stream);
        } else if (type == 14 && bk::q6k_head_supported(width, nc)) {
            bk::q6k_head_mmvq(head->weights(), hq_c, lc, width, (int) n_vocab, nc, stream);
        } else if (head->planes() && bk::q80p_supported(width, nc)) {
            bk::q80p_mmvq(head->weights(), hq_c, lc, width, (int) n_vocab, nc, stream);
        } else {
            bk::native_mmvq(type, head->weights(), hq_c, lc, width, (int) n_vocab, nc, stream);
        }
    }
}

void prefetch_ple_tok(bc::SessionState* ss, int32_t tok, const int32_t* drafts, int n_drafts, const float* confs) {
    if (!ss || !ss->ple.ready() || ss->ple.table == nullptr || tok < 0) return;
    int32_t prev[2] = {ss->ple_prev[0], ss->ple_prev[1]};
    uint32_t rows16[bk::PLE_N_HEADS];
    if (drafts == nullptr) {
        bk::ngram_rows(&tok, prev, 1, ss->ple.consts, rows16);
        ss->ple.table->prefetch_rows(rows16);
        return;
    }
    prev[0] = prev[1];
    prev[1] = tok;
    if (n_drafts > 0 && confs && confs[0] >= 0.5f && drafts[0] >= 0) {
        bk::ngram_rows(&drafts[0], prev, 1, ss->ple.consts, rows16);
        ss->ple.table->prefetch_rows(rows16);
    }
}

void carve_weights_and_kv(const Dflash2Meta& meta, int n_stores, int64_t ring_cap, bool q8_bb, Bump& bw, Bump& bt,
                          uint64_t& fc_off_out,
                          std::vector<std::pair<std::string, const Dflash2Meta::TensorInfo*>>& tmp_loads,
                          std::vector<std::pair<std::string, void*>>& direct_loads) {
    auto find_t = [&](const std::string& name) -> const Dflash2Meta::TensorInfo* {
        for (const auto& [k, v] : meta.tensors)
            if (k == name) return &v;
        return nullptr;
    };

    const int64_t W = meta.hidden_size;
    const int64_t Q = meta.q_dim();
    const int64_t KV = meta.kv_dim();
    const int64_t FFN = meta.ffn_length;
    const int64_t DYN = meta.dyn_dim();

    const Dflash2Meta::TensorInfo* fc_ti = find_t("dflash2.fc.weight");
    void* fc_planes = bw.take_bytes(q8_bytes(W, kDf2Targets * W));
    fc_off_out = fc_ti ? fc_ti->offset : 0;
    void* fc_raw = bt.take_bytes(fc_ti ? fc_ti->bytes : 0);
    if (fc_ti) tmp_loads.emplace_back("dflash2.fc.weight", fc_ti);

    (void) fc_planes;
    (void) fc_raw;
    const auto add_dir = [&](const std::string& name, uint64_t bytes) -> void* {
        const auto* ti = find_t(name);
        void* p = bw.take_bytes(ti ? ti->bytes : bytes);
        if (ti) direct_loads.emplace_back(name, p);
        return p;
    };
    add_dir("dflash2.hidden_norm.weight", (uint64_t) W * 4);
    add_dir("dflash2.norm.weight", (uint64_t) W * 4);
    add_dir("dflash2.selector.hidden.weight", (uint64_t) kDf2Rank * W * 2);
    add_dir("dflash2.selector.pred", (uint64_t) meta.vocab_size * kDf2Rank * 2);
    add_dir("dflash2.selector.succ", (uint64_t) meta.vocab_size * kDf2Rank * 2);
    bw.take<float>((uint64_t) W);   // mask_emb_

    for (int l = 0; l < meta.n_layers; ++l) {
        const std::string p = "dflash2.blk." + std::to_string(l) + ".";
        add_dir(p + "attn_norm.weight", (uint64_t) W * 4);
        add_dir(p + "post_attention_norm.weight", (uint64_t) W * 4);
        add_dir(p + "attn_q_norm.weight", (uint64_t) kDf2HeadDim * 4);
        add_dir(p + "attn_k_norm.weight", (uint64_t) kDf2HeadDim * 4);
        add_dir(p + "attn_conv.base", (uint64_t) 4 * W * 4);
        add_dir(p + "ffn_conv.base", (uint64_t) 4 * W * 4);

        const auto* ca_ti = find_t(p + "attn_conv.weight");
        bw.take_bytes(q8_bytes(DYN, W));
        if (ca_ti) { bt.take_bytes(ca_ti->bytes); tmp_loads.emplace_back(p + "attn_conv.weight", ca_ti); }
        const auto* cf_ti = find_t(p + "ffn_conv.weight");
        bw.take_bytes(q8_bytes(DYN, W));
        if (cf_ti) { bt.take_bytes(cf_ti->bytes); tmp_loads.emplace_back(p + "ffn_conv.weight", cf_ti); }

        bw.take<float>(8);   // fp4_scale[7] aligned
        struct BbSpec { const char* s; int64_t r, c; };
        const BbSpec specs[7] = {
            {"attn_q.weight", Q, W},       {"attn_k.weight", KV, W},
            {"attn_v.weight", KV, W},      {"attn_output.weight", W, Q},
            {"ffn_gate.weight", FFN, W},   {"ffn_up.weight", FFN, W},
            {"ffn_down.weight", W, FFN},
        };
        for (const BbSpec& bs : specs) {
            const auto* ti = find_t(p + bs.s);
            const uint64_t dst_b = q8_bb ? q8_bytes(bs.r, bs.c) : (uint64_t) bk::nvfp4p::bytes(bs.r, bs.c);
            bw.take_bytes(dst_b);
            if (ti) {
                bt.take_bytes(ti->bytes);
                tmp_loads.emplace_back(p + bs.s, ti);
            }
        }
    }

    const int total_stores = n_stores + 1;
    const uint64_t layer_kv_elems = (uint64_t) ring_cap * KV;
    for (int s = 0; s < total_stores; ++s) {
        for (int l = 0; l < meta.n_layers; ++l) {
            bw.take<uint16_t>(layer_kv_elems);
            bw.take<uint16_t>(layer_kv_elems);
        }
    }
}

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("qwen4exp dflash2: ") + what + ": " + cudaGetErrorString(e));
}

bool make_df2_stream(cudaStream_t& cs) {
    if (cs) return true;
    int least = 0, greatest = 0;
    if (cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess &&
        cudaStreamCreateWithPriority(&cs, cudaStreamNonBlocking, greatest) == cudaSuccess) {
        return true;
    }
    (void) cudaGetLastError();
    return cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) == cudaSuccess;
}

}  // namespace

QwenDflash2::~QwenDflash2() {
    for (cudaGraphExec_t g : g_solo_)
        if (g) cudaGraphExecDestroy(g);
    if (ev_done_) cudaEventDestroy(ev_done_);
    if (cs_) cudaStreamDestroy(cs_);
    if (meta_h_) cudaFreeHost(meta_h_);
    if (pos_h_) cudaFreeHost(pos_h_);
    if (ids_h_) cudaFreeHost(ids_h_);
    if (conf_h_) cudaFreeHost(conf_h_);
    if (exec_arena_) cudaFree(exec_arena_);
    if (tmp_arena_) cudaFree(tmp_arena_);
    if (weight_arena_) cudaFree(weight_arena_);
}

bool QwenDflash2::plan_bytes(const bc::FileRange& range, int n_stores, uint64_t& out, std::string& err) {
    Dflash2Meta meta;
    if (!parse_dflash2_header(range, meta, err)) return false;
    const int64_t cap = meta.sliding_window + 64;
    const bool q8_bb = use_q8_backbone();
    Bump bw, bt;
    uint64_t unused = 0;
    std::vector<std::pair<std::string, const Dflash2Meta::TensorInfo*>> tmp_loads;
    std::vector<std::pair<std::string, void*>> direct_loads;
    carve_weights_and_kv(meta, n_stores, cap, q8_bb, bw, bt, unused, tmp_loads, direct_loads);
    // Persistent weights + KV + prefill tap buffer. Temporary Q8 staging is freed in finish().
    out = bw.used + align_up((uint64_t) cap * kDf2Targets * meta.hidden_size * 2ull, 256);
    return true;
}

bool QwenDflash2::load(const bc::FileRange& range, const bc::ModelGeometry& g, int max_t, bc::LoadPlan& reads,
                       std::string& err, int64_t window) {
    (void) reads;
    if (!parse_dflash2_header(range, meta_, err)) return false;
    if (g.n_embd > 0 && (int64_t) meta_.hidden_size != g.n_embd) {
        err = "dflash2: hidden_size " + std::to_string(meta_.hidden_size) + " does not match target model n_embd " +
              std::to_string(g.n_embd);
        return false;
    }
    if (cudaGetDevice(&device_) != cudaSuccess) device_ = 0;
    const bc::OnDevice on(device_);
    max_t_ = std::clamp(max_t, 2, kDf2Block);
    max_drafts_ = std::min(max_t_ - 1, meta_.block_size - 1);
    if (window > 0 && window < meta_.sliding_window) meta_.sliding_window = window;
    ring_cap_ = meta_.sliding_window + 64;
    n_vocab_ = meta_.vocab_size;
    q8_backbone_ = use_q8_backbone();
    graphs_ = true;

    auto find_t = [&](const std::string& name) -> const Dflash2Meta::TensorInfo* {
        for (const auto& [k, v] : meta_.tensors)
            if (k == name) return &v;
        return nullptr;
    };

    // Pass 1: measure persistent weight + KV arena and temporary reusable staging sizes.
    Bump bw, bt;
    uint64_t unused = 0;
    std::vector<std::pair<std::string, const Dflash2Meta::TensorInfo*>> tmp_dummy;
    std::vector<std::pair<std::string, void*>> dir_dummy;
    carve_weights_and_kv(meta_, n_stores_, ring_cap_, q8_backbone_, bw, bt, unused, tmp_dummy, dir_dummy);

    uint64_t max_q8_b = 0;
    for (const auto& kv : tmp_dummy) max_q8_b = std::max(max_q8_b, kv.second->bytes);
    uint64_t max_host_b = max_q8_b;
    for (const auto& kv : meta_.tensors) max_host_b = std::max(max_host_b, kv.second.bytes);

    if (cudaMalloc(&weight_arena_, bw.used) != cudaSuccess) {
        err = "dflash2: failed to allocate weight/KV arena (" + std::to_string(bw.used >> 20) + " MiB)";
        return false;
    }
    void* stage_d = nullptr;
    if (max_q8_b > 0 && cudaMalloc(&stage_d, max_q8_b) != cudaSuccess) {
        cudaFree(weight_arena_);
        weight_arena_ = nullptr;
        err = "dflash2: failed to allocate temporary Q8 stage (" + std::to_string(max_q8_b >> 20) + " MiB)";
        return false;
    }
    struct StageGuard {
        void*& ptr;
        ~StageGuard() {
            if (ptr) {
                cudaFree(ptr);
                ptr = nullptr;
            }
        }
    } stage_guard{stage_d};

    if (!make_df2_stream(cs_)) {
        cudaFree(weight_arena_);
        weight_arena_ = nullptr;
        err = "dflash2: cannot create stream";
        return false;
    }
    if (!ev_done_ && cudaEventCreateWithFlags(&ev_done_, cudaEventDisableTiming) != cudaSuccess) {
        cudaFree(weight_arena_);
        weight_arena_ = nullptr;
        err = "dflash2: cannot create done event";
        return false;
    }

    std::FILE* f = std::fopen(range.path.c_str(), "rb");
    if (!f) {
        cudaFree(weight_arena_);
        weight_arena_ = nullptr;
        err = "dflash2: cannot open " + range.path;
        return false;
    }
    struct FileGuard {
        std::FILE*& fp;
        ~FileGuard() {
            if (fp) {
                std::fclose(fp);
                fp = nullptr;
            }
        }
    } file_guard{f};

    std::vector<uint8_t> host_buf((size_t) std::max<uint64_t>(1, max_host_b));
    auto read_tensor = [&](const std::string& name, uint64_t expect_bytes) -> bool {
        const auto* ti = find_t(name);
        if (!ti || ti->bytes != expect_bytes) {
            err = "dflash2: missing or mismatched tensor " + name;
            return false;
        }
        const uint64_t rel_off = meta_.data_offset + ti->offset;
        if (rel_off + ti->bytes > range.bytes) {
            err = "dflash2: unexpected EOF in " + range.path;
            return false;
        }
#if defined(_WIN32)
        const bool seek_ok = _fseeki64(f, (long long) (range.offset + rel_off), SEEK_SET) == 0;
#else
        const bool seek_ok = ::fseeko(f, (off_t) (range.offset + rel_off), SEEK_SET) == 0;
#endif
        if (!seek_ok || std::fread(host_buf.data(), 1, (size_t) expect_bytes, f) != (size_t) expect_bytes) {
            err = "dflash2: failed reading tensor " + name + " from " + range.path;
            return false;
        }
        return true;
    };

    auto load_direct = [&](const std::string& name, void* dst, uint64_t expect_bytes) -> bool {
        if (!read_tensor(name, expect_bytes)) return false;
        if (cudaMemcpyAsync(dst, host_buf.data(), (size_t) expect_bytes, cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
            cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("dflash2: H2D copy failed for ") + name + ": " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    };

    auto load_q8 = [&](const std::string& name, void* dst_planes, int64_t rows, int64_t cols, float* fp4_scale,
                       bool as_nvfp4) -> bool {
        const uint64_t src_b = q8_bytes(rows, cols);
        if (!read_tensor(name, src_b)) return false;
        if (cudaMemcpyAsync(stage_d, host_buf.data(), (size_t) src_b, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = std::string("dflash2: Q8 stage H2D failed for ") + name + ": " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        try {
            if (as_nvfp4) {
                bk::nvfp4p::from_q8(stage_d, rows, cols, dst_planes, fp4_scale, cs_);
            } else {
                wg::q8_planes(stage_d, rows, cols, dst_planes, cs_);
            }
            check_cuda("load weight conversion");
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("dflash2: Q8 convert sync failed for ") + name + ": " +
                  cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    };

    // Pass 2: carve persistent weight/KV arena and synchronously stream & convert each tensor,
    // so temporary Q8 staging is freed before returning and does not subtract from expert cache VRAM.
    vram_ = bw.used;
    bw = Bump{static_cast<uint8_t*>(weight_arena_), 0};
    pending_q8_.clear();
    fc_q8_raw_ = nullptr;
    tmp_arena_ = nullptr;

    const auto fail_cleanup = [&]() {
        if (weight_arena_) {
            cudaFree(weight_arena_);
            weight_arena_ = nullptr;
        }
        vram_ = 0;
        return false;
    };

    const int64_t W = meta_.hidden_size;
    const int64_t Q = meta_.q_dim();
    const int64_t KV = meta_.kv_dim();
    const int64_t FFN = meta_.ffn_length;
    const int64_t DYN = meta_.dyn_dim();

    fc_planes_ = bw.take_bytes(q8_bytes(W, kDf2Targets * W));
    if (!load_q8("dflash2.fc.weight", fc_planes_, W, (int64_t) kDf2Targets * W, nullptr, false))
        return fail_cleanup();

    hidden_norm_ = bw.take<float>((uint64_t) W);
    final_norm_ = bw.take<float>((uint64_t) W);
    sel_hidden_ = bw.take_bytes((uint64_t) kDf2Rank * W * 2ull);
    sel_pred_ = bw.take_bytes((uint64_t) n_vocab_ * kDf2Rank * 2ull);
    sel_succ_ = bw.take_bytes((uint64_t) n_vocab_ * kDf2Rank * 2ull);
    mask_emb_ = bw.take<float>((uint64_t) W);
    if (!load_direct("dflash2.hidden_norm.weight", hidden_norm_, (uint64_t) W * 4) ||
        !load_direct("dflash2.norm.weight", final_norm_, (uint64_t) W * 4) ||
        !load_direct("dflash2.selector.hidden.weight", sel_hidden_, (uint64_t) kDf2Rank * W * 2) ||
        !load_direct("dflash2.selector.pred", sel_pred_, (uint64_t) n_vocab_ * kDf2Rank * 2) ||
        !load_direct("dflash2.selector.succ", sel_succ_, (uint64_t) n_vocab_ * kDf2Rank * 2)) {
        return fail_cleanup();
    }

    layers_.resize((size_t) meta_.n_layers);
    for (int l = 0; l < meta_.n_layers; ++l) {
        LayerWeights& L = layers_[(size_t) l];
        const std::string p = "dflash2.blk." + std::to_string(l) + ".";
        L.attn_norm = bw.take<float>((uint64_t) W);
        L.post_norm = bw.take<float>((uint64_t) W);
        L.q_norm = bw.take<float>(kDf2HeadDim);
        L.k_norm = bw.take<float>(kDf2HeadDim);
        L.base_a = bw.take<float>((uint64_t) 4 * W);
        L.base_f = bw.take<float>((uint64_t) 4 * W);
        if (!load_direct(p + "attn_norm.weight", L.attn_norm, (uint64_t) W * 4) ||
            !load_direct(p + "post_attention_norm.weight", L.post_norm, (uint64_t) W * 4) ||
            !load_direct(p + "attn_q_norm.weight", L.q_norm, (uint64_t) kDf2HeadDim * 4) ||
            !load_direct(p + "attn_k_norm.weight", L.k_norm, (uint64_t) kDf2HeadDim * 4) ||
            !load_direct(p + "attn_conv.base", L.base_a, (uint64_t) 4 * W * 4) ||
            !load_direct(p + "ffn_conv.base", L.base_f, (uint64_t) 4 * W * 4)) {
            return fail_cleanup();
        }

        const uint64_t conv_b = q8_bytes(DYN, W);
        L.conv_a = bw.take_bytes(conv_b);
        if (!load_q8(p + "attn_conv.weight", L.conv_a, DYN, W, nullptr, false)) return fail_cleanup();

        L.conv_f = bw.take_bytes(conv_b);
        if (!load_q8(p + "ffn_conv.weight", L.conv_f, DYN, W, nullptr, false)) return fail_cleanup();

        L.fp4_scale = bw.take<float>(8);
        struct BbEntry { const char* s; void** dst; int64_t r, c; int sc_idx; };
        const BbEntry entries[7] = {
            {"attn_q.weight", &L.wq, Q, W, 0},         {"attn_k.weight", &L.wk, KV, W, 1},
            {"attn_v.weight", &L.wv, KV, W, 2},        {"attn_output.weight", &L.wo, W, Q, 3},
            {"ffn_gate.weight", &L.gate, FFN, W, 4},   {"ffn_up.weight", &L.up, FFN, W, 5},
            {"ffn_down.weight", &L.down, W, FFN, 6},
        };
        for (const BbEntry& e : entries) {
            const uint64_t src_b = q8_bytes(e.r, e.c);
            const uint64_t dst_b = q8_backbone_ ? src_b : (uint64_t) bk::nvfp4p::bytes(e.r, e.c);
            *e.dst = bw.take_bytes(dst_b);
            if (!load_q8(p + e.s, *e.dst, e.r, e.c, q8_backbone_ ? nullptr : (L.fp4_scale + e.sc_idx), !q8_backbone_))
                return fail_cleanup();
        }
    }

    const int total_stores = n_stores_ + 1;
    const uint64_t layer_kv_elems = (uint64_t) ring_cap_ * KV;
    stores_.resize((size_t) total_stores);
    for (int s = 0; s < total_stores; ++s) {
        stores_[(size_t) s].layers.resize((size_t) meta_.n_layers);
        for (int l = 0; l < meta_.n_layers; ++l) {
            stores_[(size_t) s].layers[(size_t) l].k = bw.take<uint16_t>(layer_kv_elems);
            stores_[(size_t) s].layers[(size_t) l].v = bw.take<uint16_t>(layer_kv_elems);
        }
        stores_[(size_t) s].lo = 0;
        stores_[(size_t) s].hi = 0;
    }
    return true;
}

bool QwenDflash2::finish(std::string& err) {
    if (!tmp_arena_) return true;
    const bc::OnDevice on(device_);
    if (!make_df2_stream(cs_)) {
        err = "dflash2: cannot create stream";
        return false;
    }
    if (!ev_done_ && cudaEventCreateWithFlags(&ev_done_, cudaEventDisableTiming) != cudaSuccess) {
        err = "dflash2: cannot create done event";
        return false;
    }
    try {
        wg::q8_planes(fc_q8_raw_, meta_.hidden_size, (int64_t) kDf2Targets * meta_.hidden_size, fc_planes_, cs_);
        for (const PendingQ8& p : pending_q8_) {
            if (p.as_nvfp4) {
                bk::nvfp4p::from_q8(p.src_q8, p.rows, p.cols, p.dst_planes, p.fp4_scale, cs_);
            } else {
                wg::q8_planes(p.src_q8, p.rows, p.cols, p.dst_planes, cs_);
            }
        }
        check_cuda("finish weight conversions");
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2: finish sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    pending_q8_.clear();
    fc_q8_raw_ = nullptr;
    cudaFree(tmp_arena_);
    tmp_arena_ = nullptr;
    return true;
}

uint64_t QwenDflash2::bind_bytes(int head_type, int64_t n_vocab) const {
    if (n_vocab <= 0) n_vocab = n_vocab_;
    const int64_t W = meta_.hidden_size;
    const int64_t Q = meta_.q_dim();
    const int64_t KV = meta_.kv_dim();
    const int64_t FFN = meta_.ffn_length;
    const int64_t DYN = meta_.dyn_dim();
    const int max_slots = std::max(1, std::min(kChunkSlots, n_stores_ > 0 ? n_stores_ : 1));
    const int max_rows = std::max(kSoloCommitMax, max_slots * kDf2Block);
    const int draft_cols = std::max(kDf2Drafts, max_slots * kDf2Drafts);
    size_t pf_ws = 0, tk_ws = 0;
    measure_wgemm_ws(meta_, q8_backbone_, pf_ws, tk_ws);
    const int64_t att_cells = ring_cap_ + kDf2Block + 64;
    const size_t att_floats = bk::gqa_decode_scratch_floats(att_cells, max_rows, meta_.n_head, kDf2HeadDim);

    Bump b;
    b.take<uint16_t>((uint64_t) ring_cap_ * kDf2Targets * W);   // pf_tap_bf16_
    b.take<uint16_t>((uint64_t) kSoloCommitMax * kDf2Targets * W);
    b.take<float>((uint64_t) max_rows * W);    // c_raw
    b.take<float>((uint64_t) max_slots * W);   // anchor_emb
    b.take<float>((uint64_t) max_rows * W);    // x
    b.take<float>((uint64_t) max_rows * W);    // xn
    b.take<float>((uint64_t) max_rows * W);    // z
    b.take<float>((uint64_t) max_rows * DYN);  // dyn
    b.take_bytes(wg::act_bytes(W));
    b.take_bytes(wg::act_bytes(Q));
    b.take_bytes(wg::act_bytes(FFN));
    b.take<float>((uint64_t) max_rows * Q);
    b.take<float>((uint64_t) max_rows * Q);
    b.take<float>((uint64_t) max_rows * KV);
    b.take<float>((uint64_t) max_rows * KV);
    b.take<float>((uint64_t) max_rows * Q);
    b.take<float>(att_floats);
    b.take_bytes(bk::native_q8_1_bytes((int) W, draft_cols));
    b.take<float>((uint64_t) draft_cols * (uint64_t) n_vocab);
    b.take_bytes(dflash2_top16_scratch_bytes(draft_cols, (int) n_vocab));
    if (head_type == 14) b.take_bytes(bk::q6k_vhead_scratch_bytes());
    b.take<int32_t>((uint64_t) draft_cols * 2 * kDf2TopK);
    b.take<float>((uint64_t) draft_cols * 2);
    b.take<float>((uint64_t) draft_cols * kDf2Rank);
    b.take<int32_t>((uint64_t) std::max(max_slots, kSoloCommitMax) * 2);
    const int pos_cap = (int) std::max<int64_t>(ring_cap_ + 64, (int64_t) kChunkSlots * kSoloCommitMax + kChunkSlots + 64);
    b.take<int32_t>((uint64_t) pos_cap);
    b.take<int32_t>((uint64_t) std::max(max_slots, 1) * kDf2Block);
    b.take<float>((uint64_t) std::max(max_slots, 1) * kDf2Block);
    b.take<float>(pf_ws);
    b.take<int32_t>(tk_ws);
    return b.used;
}

bool QwenDflash2::bind(const bc::WeightTable& wt, const bc::NativeHead* head, std::string& err) {
    if (tmp_arena_ && !finish(err)) return false;
    wt_ = &wt;
    head_ = head;
    if (!head_ || !head_->loaded()) {
        err = "dflash2: native output head is required";
        return false;
    }
    const bc::NativeEmbed* emb = bc::native_embed();
    if (!emb) {
        err = "dflash2: native embedding is required";
        return false;
    }
    const bc::OnDevice on(device_);
    wg::plan_device(device_);

    if (!make_df2_stream(cs_)) {
        err = "dflash2: cannot create stream";
        return false;
    }
    if (!ev_done_ && cudaEventCreateWithFlags(&ev_done_, cudaEventDisableTiming) != cudaSuccess) {
        err = "dflash2: cannot create done event";
        return false;
    }

    if (!exec_arena_) {
        const int64_t W = meta_.hidden_size;
        const int64_t Q = meta_.q_dim();
        const int64_t KV = meta_.kv_dim();
        const int64_t FFN = meta_.ffn_length;
        const int64_t DYN = meta_.dyn_dim();
        max_slots_ = std::max(1, std::min(kChunkSlots, n_stores_ > 0 ? n_stores_ : 1));
        max_rows_ = std::max(kSoloCommitMax, max_slots_ * kDf2Block);
        const int draft_cols = std::max(kDf2Drafts, max_slots_ * kDf2Drafts);
        measure_wgemm_ws(meta_, q8_backbone_, ws_partial_floats_, ws_tickets_n_);
        att_cells_ = ring_cap_ + kDf2Block + 64;
        const size_t att_floats = bk::gqa_decode_scratch_floats(att_cells_, max_rows_, meta_.n_head, kDf2HeadDim);
        top_scr_bytes_ = dflash2_top16_scratch_bytes(draft_cols, (int) n_vocab_);
        head_type_scr_ = head_->type();
        vhead_scr_bytes_ = (head_type_scr_ == 14 && head_->vproxy() != nullptr &&
                            bk::q6k_vhead_supported((int) W, (int) n_vocab_, std::min(16, draft_cols)))
                               ? bk::q6k_vhead_scratch_bytes()
                               : 0;

        auto carve_exec = [&](Bump& b) {
            pf_tap_bf16_ = b.take<uint16_t>((uint64_t) ring_cap_ * kDf2Targets * W);
            tap_bf16_ = b.take_bytes((uint64_t) kSoloCommitMax * kDf2Targets * W * 2ull);
            c_raw_ = b.take<float>((uint64_t) max_rows_ * W);
            anchor_emb_ = b.take<float>((uint64_t) max_slots_ * W);
            x_ = b.take<float>((uint64_t) max_rows_ * W);
            xn_ = b.take<float>((uint64_t) max_rows_ * W);
            z_ = b.take<float>((uint64_t) max_rows_ * W);
            dyn_ = b.take<float>((uint64_t) max_rows_ * DYN);
            act_a_ = b.take_bytes(wg::act_bytes(W));
            act_q_ = b.take_bytes(wg::act_bytes(Q));
            act_h_ = b.take_bytes(wg::act_bytes(FFN));
            q_ = b.take<float>((uint64_t) max_rows_ * Q);
            qr_ = b.take<float>((uint64_t) max_rows_ * Q);
            kb_ = b.take<float>((uint64_t) max_rows_ * KV);
            vb_ = b.take<float>((uint64_t) max_rows_ * KV);
            attn_ = b.take<float>((uint64_t) max_rows_ * Q);
            att_scr_ = b.take<float>(att_floats);
            hq_ = b.take_bytes(bk::native_q8_1_bytes((int) W, draft_cols));
            logits_ = b.take<float>((uint64_t) draft_cols * (uint64_t) n_vocab_);
            top_scr_ = b.take_bytes(top_scr_bytes_);
            vhead_scr_ = vhead_scr_bytes_ > 0 ? b.take_bytes(vhead_scr_bytes_) : nullptr;
            cand_ = b.take<int32_t>((uint64_t) draft_cols * 2 * kDf2TopK);
            tail_lse_ = b.take<float>((uint64_t) draft_cols * 2);
            g_ = b.take<float>((uint64_t) draft_cols * kDf2Rank);
            meta_d_ = b.take<int32_t>((uint64_t) std::max(max_slots_, kSoloCommitMax) * 2);
            pos_cap_ = (int) std::max<int64_t>(ring_cap_ + 64, (int64_t) kChunkSlots * kSoloCommitMax + kChunkSlots + 64);
            pos_d_ = b.take<int32_t>((uint64_t) pos_cap_);
            ids_d_ = b.take<int32_t>((uint64_t) std::max(max_slots_, 1) * kDf2Block);
            conf_d_ = b.take<float>((uint64_t) std::max(max_slots_, 1) * kDf2Block);
            ws_partial_ = b.take<float>(ws_partial_floats_);
            ws_tickets_ = b.take<int32_t>(ws_tickets_n_);
        };
        Bump count;
        carve_exec(count);
        if (cudaMalloc(&exec_arena_, count.used) != cudaSuccess) {
            err = "dflash2: failed to allocate execution scratch (" + std::to_string(count.used >> 20) + " MiB)";
            return false;
        }
        vram_ += count.used;
        Bump place{static_cast<uint8_t*>(exec_arena_), 0};
        carve_exec(place);
        cudaMemsetAsync(ws_tickets_, 0, ws_tickets_n_ * sizeof(int32_t), cs_);
        if (vhead_scr_ && vhead_scr_bytes_ > 0) cudaMemsetAsync(vhead_scr_, 0, vhead_scr_bytes_, cs_);

        const int meta_n = std::max(max_slots_, kSoloCommitMax) * 2;
        const int pos_n = pos_cap_;
        const int out_n = std::max(max_slots_, 1) * kDf2Block;
        auto alloc_mapped = [](size_t bytes, auto** h, auto** m) -> bool {
            if (cudaHostAlloc((void**) h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return false;
            std::memset(*h, 0, bytes);
            return cudaHostGetDevicePointer((void**) m, *h, 0) == cudaSuccess;
        };
        if (!alloc_mapped((size_t) meta_n * 4, &meta_h_, &meta_m_) ||
            !alloc_mapped((size_t) pos_n * 4, &pos_h_, &pos_m_) ||
            !alloc_mapped((size_t) out_n * 4, &ids_h_, &ids_m_) ||
            !alloc_mapped((size_t) out_n * 4, &conf_h_, &conf_m_)) {
            err = "dflash2: pinned mapped host scratch allocation failed";
            return false;
        }

        // Gather mask token embedding once using target's NativeEmbed (no embed_norm in Qwen3.8-FN).
        emb->gather_one(meta_.mask_token_id, mask_emb_, cs_);
        g_solo_.assign(kDf2Block + 1, nullptr);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("dflash2: bind sync failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        basalt::log::info("basalt dflash2",
                          "drafter ready, %.1f MiB of VRAM (%d layers, window %lld, %zu stores, %s backbone, %s head)",
                          (double) vram_ / 1048576.0, meta_.n_layers, (long long) meta_.sliding_window,
                          stores_.size(), q8_backbone_ ? "Q8" : "NVFP4",
                          use_exact_head() ? "exact" : (head_->vproxy() ? "vhead" : "exact"));
    }
    return true;
}

bool QwenDflash2::prewarm(std::string& err) {
    if (!graphs_ || !exec_arena_ || stores_.empty()) return true;
    const bc::OnDevice on(device_);
    const int sid = main_store();
    const int n_full = std::min(std::max(1, max_drafts_), kDf2Drafts);
    const int n_short = std::min(4, n_full);
    const std::array<int, 2> counts{n_short, n_full};
    for (int idx = 0; idx < 2; ++idx) {
        const int n = counts[(size_t) idx];
        if (n < 1 || (idx == 1 && n == counts[0])) continue;
        if (g_solo_.size() <= (size_t) n || g_solo_[(size_t) n]) continue;
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void) cudaGetLastError();
            graphs_ = false;
            return true;
        }
        solo_forward(n, sid, cs_);
        const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
        const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&g_solo_[(size_t) n], graph, 0) : ce;
        if (graph) cudaGraphDestroy(graph);
        if (ci != cudaSuccess) {
            (void) cudaGetLastError();
            g_solo_[(size_t) n] = nullptr;
            graphs_ = false;
            basalt::log::warn("basalt qwen4exp", "dflash2: prewarm solo graph(%d) failed (%s)", n,
                              cudaGetErrorString(ci));
            return true;
        }
        if (cudaGraphUpload(g_solo_[(size_t) n], cs_) != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2: prewarm sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

void QwenDflash2::begin_request(const int64_t* prompt, int64_t n) {
    (void) prompt;
    if (stores_.empty()) return;
    Store& ms = stores_[(size_t) main_store()];
    if (n <= 0) {
        ms.lo = ms.hi = 0;
    } else if (ms.hi > n) {
        ms.hi = n;
        if (ms.lo > ms.hi) ms.lo = ms.hi;
    }
}

void QwenDflash2::kv_restore(int64_t upto) {
    if (stores_.empty()) return;
    Store& ms = stores_[(size_t) main_store()];
    if (upto < ms.lo || upto > ms.hi) {
        ms.lo = ms.hi = upto;
    } else {
        ms.hi = upto;
    }
}

void QwenDflash2::wrote(int64_t lo, int64_t hi) {
    if (hi <= lo || stores_.empty()) return;
    note_store(main_store(), lo, (int) (hi - lo));
}

int64_t QwenDflash2::main_lo() const {
    return stores_.empty() ? 0 : stores_[(size_t) main_store()].lo;
}

int64_t QwenDflash2::main_hi() const {
    return stores_.empty() ? 0 : stores_[(size_t) main_store()].hi;
}

void QwenDflash2::park_store(int store_id, const int32_t* ids, int64_t n) {
    if (store_id < 0 || store_id >= (int) stores_.size() || !ids || n <= 0) return;
    const Store& st = stores_[(size_t) store_id];
    const int64_t hi = std::min(st.hi, n);
    const int64_t safe_cap = std::max<int64_t>(1, ring_cap_ - kDf2Block);
    const int64_t lo = std::max(st.lo, std::max<int64_t>(0, hi - safe_cap));
    if (hi <= lo) return;

    const bc::OnDevice on(device_);
    const int64_t count = hi - lo;
    const size_t row_elems = (size_t) meta_.kv_dim();
    const size_t row_bytes = row_elems * sizeof(uint16_t);
    const size_t layer_bytes = (size_t) count * row_bytes;

    ParkedKv entry;
    entry.ids.assign(ids, ids + (size_t) n);
    entry.lo = lo;
    entry.hi = hi;
    entry.k.resize((size_t) meta_.n_layers * layer_bytes);
    entry.v.resize((size_t) meta_.n_layers * layer_bytes);

    const int64_t s0 = lo % ring_cap_;
    const int64_t n1 = std::min(count, ring_cap_ - s0);
    const int64_t n2 = count - n1;
    for (int l = 0; l < meta_.n_layers; ++l) {
        uint8_t* k_dst = entry.k.data() + (size_t) l * layer_bytes;
        uint8_t* v_dst = entry.v.data() + (size_t) l * layer_bytes;
        const uint16_t* k_src = st.layers[(size_t) l].k;
        const uint16_t* v_src = st.layers[(size_t) l].v;
        if (cudaMemcpyAsync(k_dst, k_src + s0 * row_elems, (size_t) n1 * row_bytes, cudaMemcpyDeviceToHost, cs_) !=
                cudaSuccess ||
            cudaMemcpyAsync(v_dst, v_src + s0 * row_elems, (size_t) n1 * row_bytes, cudaMemcpyDeviceToHost, cs_) !=
                cudaSuccess) {
            return;
        }
        if (n2 > 0) {
            if (cudaMemcpyAsync(k_dst + (size_t) n1 * row_bytes, k_src, (size_t) n2 * row_bytes,
                                cudaMemcpyDeviceToHost, cs_) != cudaSuccess ||
                cudaMemcpyAsync(v_dst + (size_t) n1 * row_bytes, v_src, (size_t) n2 * row_bytes,
                                cudaMemcpyDeviceToHost, cs_) != cudaSuccess) {
                return;
            }
        }
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) return;

    for (auto it = parked_.begin(); it != parked_.end(); ++it) {
        if (it->ids == entry.ids) {
            parked_bytes_ -= it->k.size() + it->v.size();
            parked_.erase(it);
            break;
        }
    }
    parked_bytes_ += entry.k.size() + entry.v.size();
    parked_.push_back(std::move(entry));
    while (parked_.size() > 16 || (parked_.size() > 1 && parked_bytes_ > (256ull << 20))) {
        parked_bytes_ -= parked_.front().k.size() + parked_.front().v.size();
        parked_.pop_front();
    }
}

void QwenDflash2::restore_parked(const int32_t* ids, int64_t upto) {
    if (stores_.empty()) return;
    Store& ms = stores_[(size_t) main_store()];
    if (!ids || upto <= 0) {
        ms.lo = ms.hi = std::max<int64_t>(0, upto);
        return;
    }
    auto match = parked_.end();
    for (auto it = parked_.end(); it != parked_.begin();) {
        --it;
        if (it->ids.size() == (size_t) upto && std::memcmp(it->ids.data(), ids, (size_t) upto * sizeof(int32_t)) == 0) {
            match = it;
            break;
        }
    }
    if (match == parked_.end()) {
        for (auto it = parked_.end(); it != parked_.begin();) {
            --it;
            if (it->ids.size() >= (size_t) upto && it->lo <= upto && upto <= it->hi &&
                std::memcmp(it->ids.data(), ids, (size_t) upto * sizeof(int32_t)) == 0) {
                match = it;
                break;
            }
        }
    }
    if (match == parked_.end()) {
        ms.lo = ms.hi = upto;
        return;
    }

    const int64_t hi = std::min(match->hi, upto);
    const int64_t lo = match->lo;
    const int64_t count = hi - lo;
    if (count <= 0) {
        ms.lo = ms.hi = upto;
        return;
    }

    const bc::OnDevice on(device_);
    const size_t row_elems = (size_t) meta_.kv_dim();
    const size_t row_bytes = row_elems * sizeof(uint16_t);
    const size_t layer_bytes = (size_t) (match->hi - match->lo) * row_bytes;
    const int64_t s0 = lo % ring_cap_;
    const int64_t n1 = std::min(count, ring_cap_ - s0);
    const int64_t n2 = count - n1;
    for (int l = 0; l < meta_.n_layers; ++l) {
        const uint8_t* k_src = match->k.data() + (size_t) l * layer_bytes;
        const uint8_t* v_src = match->v.data() + (size_t) l * layer_bytes;
        uint16_t* k_dst = ms.layers[(size_t) l].k;
        uint16_t* v_dst = ms.layers[(size_t) l].v;
        if (cudaMemcpyAsync(k_dst + s0 * row_elems, k_src, (size_t) n1 * row_bytes, cudaMemcpyHostToDevice, cs_) !=
                cudaSuccess ||
            cudaMemcpyAsync(v_dst + s0 * row_elems, v_src, (size_t) n1 * row_bytes, cudaMemcpyHostToDevice, cs_) !=
                cudaSuccess) {
            ms.lo = ms.hi = upto;
            return;
        }
        if (n2 > 0) {
            if (cudaMemcpyAsync(k_dst, k_src + (size_t) n1 * row_bytes, (size_t) n2 * row_bytes,
                                cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(v_dst, v_src + (size_t) n1 * row_bytes, (size_t) n2 * row_bytes,
                                cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
                ms.lo = ms.hi = upto;
                return;
            }
        }
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        ms.lo = ms.hi = upto;
        return;
    }
    ms.lo = lo;
    ms.hi = hi;
    if (match + 1 != parked_.end()) {
        ParkedKv promoted = std::move(*match);
        parked_.erase(match);
        parked_.push_back(std::move(promoted));
    }
}

int64_t QwenDflash2::first_needed() const {
    return (meta_.sliding_window > 0 && prompt_len_ > 0) ? std::max<int64_t>(0, prompt_len_ - meta_.sliding_window - 64) : 0;
}

cudaEvent_t QwenDflash2::done_event() {
    if (cs_ && ev_done_) cudaEventRecord(ev_done_, cs_);
    return ev_done_;
}

bool QwenDflash2::idle(std::string& err) {
    const bc::OnDevice on(device_);
    if (cs_ && cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2: stream sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

void QwenDflash2::note_store(int id, int64_t pos0, int rows) {
    if (id < 0 || id >= (int) stores_.size() || rows <= 0) return;
    Store& st = stores_[(size_t) id];
    const int64_t safe_cap = std::max<int64_t>(1, ring_cap_ - kDf2Block);
    const int64_t end = pos0 + rows;
    const int64_t start = rows > safe_cap ? end - safe_cap : pos0;
    if (pos0 == 0 || start > st.hi || end < st.lo) st.lo = start;
    else st.lo = std::max(std::min(st.lo, start), end - safe_cap);
    st.hi = end;
}

void QwenDflash2::window_range(int id, int64_t pos, int64_t& win, bool& block_win) const {
    const int64_t lo = (id >= 0 && id < (int) stores_.size()) ? stores_[(size_t) id].lo : pos;
    if (pos - lo >= meta_.sliding_window - 1) {
        win = meta_.sliding_window;
        block_win = false;
    } else {
        win = std::max<int64_t>(1, pos - lo + 1);
        block_win = true;
    }
}

void QwenDflash2::solo_commit_rows(int id, int row0, int rows, int64_t pos0, void* stream, int pos_off) {
    if (rows <= 0) return;
    const int W = meta_.hidden_size;
    const int64_t KV = meta_.kv_dim();
    bk::PdlScope pdl(true);
    const cudaStream_t st = (cudaStream_t) stream;
    const wg::Workspace ws{static_cast<float*>(ws_partial_), ws_tickets_, ws_partial_floats_, ws_tickets_n_};
    const Store& store = stores_[(size_t) id];
    const auto mat = [](const void* p, int64_t r, const float* sc, float* y, int64_t ld) {
        return wg::Matrix{static_cast<const uint8_t*>(p), r, sc, y, ld};
    };

    for (int span0 = 0; span0 < rows;) {
        if (pos_off >= pos_cap_) {
            cudaStreamSynchronize(st);
            pos_off = 0;
        }
        const int span = std::min(rows - span0, pos_cap_ - pos_off);
        for (int i = 0; i < span; ++i) pos_h_[pos_off + i] = (int32_t) (pos0 + span0 + i);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        dflash2_copy_words(pos_d_ + pos_off, pos_m_ + pos_off, span, st);

        for (int s_off = 0; s_off < span; s_off += kSoloCommitMax) {
            const int r0 = span0 + s_off;
            const int n = std::min(kSoloCommitMax, span - s_off);
            dflash2_pack_tap_bf16(ver_tap_ + (size_t) (row0 + r0) * W, ver_tap_stride_ * W, n, tap_bf16_, st, W);

            wg::Call fc;
            fc.fmt = wg::Format::Q8;
            fc.K = (int64_t) kDf2Targets * W;
            fc.m[0] = mat(fc_planes_, W, nullptr, c_raw_, W);
            wg::gemm(fc, tap_bf16_, n, ws, st);
            wg::norm_pack(c_raw_, hidden_norm_, meta_.rms_eps, W, n, act_a_, nullptr, st);

            for (int l = 0; l < meta_.n_layers; ++l) {
                const LayerWeights& L = layers_[(size_t) l];
                wg::Call kv;
                kv.fmt = q8_backbone_ ? wg::Format::Q8 : wg::Format::Nvfp4;
                kv.K = W;
                kv.n = 2;
                kv.m[0] = mat(L.wk, KV, q8_backbone_ ? nullptr : L.fp4_scale + 1, kb_, KV);
                kv.m[1] = mat(L.wv, KV, q8_backbone_ ? nullptr : L.fp4_scale + 2, vb_, KV);
                wg::gemm(kv, act_a_, n, ws, st);

                Df2CommitSegs segs;
                segs.k[0] = store.layers[(size_t) l].k;
                segs.v[0] = store.layers[(size_t) l].v;
                dflash2_kv_commit_batch(kb_, vb_, L.k_norm, meta_.rms_eps, meta_.rope_freq_base, pos_d_ + pos_off + s_off,
                                        segs, ring_cap_, n, st, meta_.n_head_kv);
            }
        }
        span0 += span;
        pos_off = 0;
    }
    note_store(id, pos0, rows);
}

bool QwenDflash2::commit_prefill_bf16(int row_off, int rows, int64_t cell0, std::string& err) {
    if (rows <= 0) return true;
    const bc::OnDevice on(device_);
    const int W = meta_.hidden_size;
    const int64_t KV = meta_.kv_dim();
    const int keep = (int) std::min<int64_t>(rows, ring_cap_);
    const int skip = rows - keep;
    const int64_t pos0 = cell0 + skip;
    try {
        bk::PdlScope pdl(true);
        const wg::Workspace ws{static_cast<float*>(ws_partial_), ws_tickets_, ws_partial_floats_, ws_tickets_n_};
        const Store& store = stores_[(size_t) main_store()];
        const auto mat = [](const void* p, int64_t r, const float* sc, float* y, int64_t ld) {
            return wg::Matrix{static_cast<const uint8_t*>(p), r, sc, y, ld};
        };
        for (int i = 0; i < keep; ++i) pos_h_[i] = (int32_t) (pos0 + i);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        dflash2_copy_words(pos_d_, pos_m_, keep, cs_);
        for (int r0 = 0; r0 < keep; r0 += kSoloCommitMax) {
            const int n = std::min(kSoloCommitMax, keep - r0);
            const void* src_bf16 = pf_tap_bf16_ + (size_t) (row_off + skip + r0) * kDf2Targets * W;

            wg::Call fc;
            fc.fmt = wg::Format::Q8;
            fc.K = (int64_t) kDf2Targets * W;
            fc.m[0] = mat(fc_planes_, W, nullptr, c_raw_, W);
            wg::gemm(fc, src_bf16, n, ws, cs_);
            wg::norm_pack(c_raw_, hidden_norm_, meta_.rms_eps, W, n, act_a_, nullptr, cs_);

            for (int l = 0; l < meta_.n_layers; ++l) {
                const LayerWeights& L = layers_[(size_t) l];
                wg::Call kv;
                kv.fmt = q8_backbone_ ? wg::Format::Q8 : wg::Format::Nvfp4;
                kv.K = W;
                kv.n = 2;
                kv.m[0] = mat(L.wk, KV, q8_backbone_ ? nullptr : L.fp4_scale + 1, kb_, KV);
                kv.m[1] = mat(L.wv, KV, q8_backbone_ ? nullptr : L.fp4_scale + 2, vb_, KV);
                wg::gemm(kv, act_a_, n, ws, cs_);

                Df2CommitSegs segs;
                segs.k[0] = store.layers[(size_t) l].k;
                segs.v[0] = store.layers[(size_t) l].v;
                dflash2_kv_commit_batch(kb_, vb_, L.k_norm, meta_.rms_eps, meta_.rope_freq_base, pos_d_ + r0, segs,
                                        ring_cap_, n, cs_, meta_.n_head_kv);
            }
        }
        check_cuda("commit_prefill_bf16");
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2: prefill commit sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    note_store(main_store(), pos0, keep);
    return true;
}

bool QwenDflash2::prefill_ver_rows(int rows, int64_t cell0, std::string& err) {
    if (rows <= 0) return true;
    const bc::OnDevice on(device_);
    try {
        solo_commit_rows(main_store(), 0, rows, cell0, cs_);
        check_cuda("prefill_ver_rows");
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2: prefill_ver_rows sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

void QwenDflash2::solo_stage(int k, int n, int store_id, int64_t pos, void* stream) {
    (void) pos;
    const int W = meta_.hidden_size;
    const int64_t Q = meta_.q_dim();
    const int64_t KV = meta_.kv_dim();
    const int64_t FFN = meta_.ffn_length;
    const int64_t DYN = meta_.dyn_dim();
    bk::PdlScope pdl(true);
    const wg::Workspace ws{static_cast<float*>(ws_partial_), ws_tickets_, ws_partial_floats_, ws_tickets_n_};
    const wg::Format bb = q8_backbone_ ? wg::Format::Q8 : wg::Format::Nvfp4;
    const auto mat = [](const void* p, int64_t r, const float* sc, float* y, int64_t ld) {
        return wg::Matrix{static_cast<const uint8_t*>(p), r, sc, y, ld};
    };

    if (k == 0) {
        dflash2_block_inputs_batch(anchor_emb_, mask_emb_, kDf2Block, 1, x_, stream, W);
        wg::norm_pack(x_, layers_[0].attn_norm, meta_.rms_eps, W, kDf2Block, act_a_, xn_, stream);
    } else {
        const LayerWeights& L = layers_[(size_t) k - 1];
        const float* sc = q8_backbone_ ? nullptr : L.fp4_scale;
        wg::pack(attn_, Q, Q, kDf2Block, act_q_, stream);
        wg::Call o;
        o.fmt = bb;
        o.K = Q;
        o.m[0] = mat(L.wo, W, sc ? sc + 3 : nullptr, z_, W);
        wg::gemm(o, act_q_, kDf2Block, ws, stream);
        dflash2_conv2_add_norm_pack(z_, dyn_, DYN, L.base_a, kDf2Block, 1, x_, L.post_norm, meta_.rms_eps, act_a_,
                                    xn_, stream, W);

        wg::Call cf;
        cf.fmt = wg::Format::Q8;
        cf.K = W;
        cf.m[0] = mat(L.conv_f, DYN, nullptr, dyn_, DYN);
        wg::gemm(cf, act_a_, kDf2Block, ws, stream);
        dflash2_conv2_pack(xn_, dyn_, DYN, L.base_f, kDf2Block, 1, act_a_, nullptr, stream, W);

        wg::Call gu;
        gu.fmt = bb;
        gu.K = W;
        gu.n = 2;
        gu.epi = wg::Epilogue::SwiGLU;
        gu.m[0] = mat(L.gate, FFN, sc ? sc + 4 : nullptr, nullptr, FFN);
        gu.m[1] = mat(L.up, FFN, sc ? sc + 5 : nullptr, nullptr, FFN);
        gu.act_out = act_h_;
        wg::gemm(gu, act_a_, kDf2Block, ws, stream);

        wg::Call dn;
        dn.fmt = bb;
        dn.K = FFN;
        dn.m[0] = mat(L.down, W, sc ? sc + 6 : nullptr, z_, W);
        wg::gemm(dn, act_h_, kDf2Block, ws, stream);
        if (k < meta_.n_layers) {
            dflash2_conv2_add_norm_pack(z_, dyn_, DYN, L.base_f, kDf2Block, 1, x_,
                                        layers_[(size_t) k].attn_norm, meta_.rms_eps, act_a_, xn_, stream, W);
        } else {
            dflash2_conv2_add(z_, dyn_, DYN, L.base_f, kDf2Block, 1, x_, stream, W);
        }
    }

    if (k < meta_.n_layers) {
        const LayerWeights& L = layers_[(size_t) k];
        const float* sc = q8_backbone_ ? nullptr : L.fp4_scale;
        const Store& st = stores_[(size_t) store_id];
        wg::Call ca;
        ca.fmt = wg::Format::Q8;
        ca.K = W;
        ca.m[0] = mat(L.conv_a, DYN, nullptr, dyn_, DYN);
        wg::gemm(ca, act_a_, kDf2Block, ws, stream);
        dflash2_conv2_pack(xn_, dyn_, DYN, L.base_a, kDf2Block, 1, act_a_, nullptr, stream, W);

        wg::Call qkv;
        qkv.fmt = bb;
        qkv.K = W;
        qkv.n = 3;
        qkv.m[0] = mat(L.wq, Q, sc ? sc + 0 : nullptr, q_, Q);
        qkv.m[1] = mat(L.wk, KV, sc ? sc + 1 : nullptr, kb_, KV);
        qkv.m[2] = mat(L.wv, KV, sc ? sc + 2 : nullptr, vb_, KV);
        wg::gemm(qkv, act_a_, kDf2Block, ws, stream);

        Df2BatchKv kv;
        kv.k[0] = st.layers[(size_t) k].k;
        kv.v[0] = st.layers[(size_t) k].v;
        dflash2_block_qk_prep_batch(q_, kb_, vb_, L.q_norm, L.k_norm, meta_.rms_eps, meta_.rope_freq_base, meta_d_,
                                    kDf2Block, 1, qr_, kv, ring_cap_, stream, meta_.n_head, meta_.n_head_kv);
        return;
    }

    const bool need_f32 = head_->type() == 13;
    dflash2_norm_draft_pack(x_, final_norm_, meta_.rms_eps, kDf2Block, 1, n, act_a_, hq_,
                            need_f32 ? c_raw_ : nullptr, stream, W);
    score_head_cols(head_, W, hq_, c_raw_, logits_, n_vocab_, n, vhead_scr_, stream);

    wg::Call sc_call;
    sc_call.fmt = wg::Format::Bf16;
    sc_call.K = W;
    sc_call.m[0] = mat(sel_hidden_, kDf2Rank, nullptr, g_, kDf2Rank);
    wg::gemm(sc_call, act_a_, n, ws, stream);

    dflash2_top16(logits_, (int) n_vocab_, meta_.logit_softcap, nullptr, false, nullptr, n, top_scr_, top_scr_bytes_,
                  cand_, tail_lse_, stream, W);
    dflash2_select(meta_d_, 2, cand_, tail_lse_, g_, sel_pred_, sel_succ_, 1, n, meta_.logit_softcap, ids_m_,
                   kDf2Block, conf_m_, kDf2Block, stream);
}

void QwenDflash2::solo_forward(int n, int store_id, void* stream) {
    bc::native_embed()->gather_dev(meta_d_, 1, anchor_emb_, stream);
    solo_stage(0, n, store_id, 0, stream);
    for (int k = 1; k <= meta_.n_layers; ++k) {
        const Store::LayerKv& c = stores_[(size_t) store_id].layers[(size_t) k - 1];
        bk::gqa_window_attn_dev(qr_, c.k, c.v, meta_.n_head, meta_.n_head_kv, kDf2HeadDim, meta_d_, meta_d_ + 2,
                                kDf2Block, meta_.sliding_window, ring_cap_, att_scr_, att_cells_, attn_, stream);
        solo_stage(k, n, store_id, 0, stream);
    }
}

bool QwenDflash2::solo_graph(int n, int store_id, void* stream) {
    if (store_id != main_store() || n < 1 || n > kDf2Drafts) return false;
    cudaGraphExec_t& g = g_solo_[(size_t) n];
    const cudaStream_t st = (cudaStream_t) stream;
    if (!g) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        solo_forward(n, store_id, stream);
        const cudaError_t ce = cudaStreamEndCapture(st, &graph);
        const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&g, graph, 0) : ce;
        if (graph) cudaGraphDestroy(graph);
        if (ci != cudaSuccess) {
            (void) cudaGetLastError();
            g = nullptr;
            basalt::log::warn("basalt qwen4exp", "dflash2: solo graph failed (%s); running ungraphed",
                              cudaGetErrorString(ci));
            return false;
        }
    }
    return cudaGraphLaunch(g, st) == cudaSuccess;
}

bool QwenDflash2::draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err, float* probs,
                        int* n_drafts) {
    if (n_drafts) *n_drafts = 0;
    const int n_cap = std::min(std::max(0, max_drafts_), kDf2Drafts);
    int n = n_cap;
    if (n >= 7 && cum_th_ > 0.0f) {
        const char* fc = std::getenv("BASALT_DFLASH2_FIXED_COLS");
        if (!fc || std::strcmp(fc, "1") != 0) {
            const float base_th = bc::draft_cum_base();
            if (cum_th_ >= base_th * 0.88f) n = std::min(n, 4);
        }
    }
    if (a < 0 || a >= T) {
        err = "dflash2: anchor index out of range";
        return false;
    }
    const bc::OnDevice on(device_);
    const int sid = main_store();
    const int32_t anchor = tokens[a];
    const int64_t pos = p + a + 1;
    try {
        solo_commit_rows(sid, 0, a + 1, p, cs_);
        if (n < 1 || pos < 1) {
            (void) cudaStreamQuery(cs_);
            run_launch_hook();
            prefetch_ple_tok(ple_ss_, anchor, nullptr, 0, nullptr);
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                err = std::string("dflash2: stream failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            for (int i = 0; i < n_cap; ++i) {
                drafts[i] = 0;
                if (probs) probs[i] = 0.0f;
            }
            return true;
        }
        meta_h_[0] = anchor;
        meta_h_[1] = (int32_t) pos;
        meta_h_[2] = (int32_t) stores_[(size_t) sid].lo;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        dflash2_copy_words(meta_d_, meta_m_, 3, cs_);

        if (!graphs_ || !solo_graph(n, sid, cs_)) {
            if (sid == main_store()) graphs_ = false;
            solo_forward(n, sid, cs_);
        }
        check_cuda("draft");
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    (void) cudaStreamQuery(cs_);
    run_launch_hook();
    prefetch_ple_tok(ple_ss_, anchor, nullptr, 0, nullptr);
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2: draft sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    prefetch_ple_tok(ple_ss_, anchor, ids_h_, n, conf_h_);
    for (int i = 0; i < n; ++i) {
        drafts[i] = ids_h_[i];
        if (probs) probs[i] = conf_h_[i];
    }
    for (int i = n; i < n_cap; ++i) {
        drafts[i] = 0;
        if (probs) probs[i] = 0.0f;
    }
    if (n_drafts) *n_drafts = n;
    return true;
}

bool QwenDflash2::draft_first(int T, int32_t token, int64_t cell, int32_t* drafts, std::string& err, float* probs,
                              int* n_drafts) {
    return draft(1, &token, cell, 0, drafts, err, probs, n_drafts);
}

bool QwenDflash2::copy_store(int from, int to, int64_t cells, std::string& err) {
    (void) cells;
    if (from == to) return true;
    if (from < 0 || from >= (int) stores_.size() || to < 0 || to >= (int) stores_.size()) {
        err = "dflash2: copy_store id out of range";
        return false;
    }
    const bc::OnDevice on(device_);
    const size_t bytes = (size_t) ring_cap_ * meta_.kv_dim() * 2;
    const Store& src = stores_[(size_t) from];
    Store& dst = stores_[(size_t) to];
    for (int l = 0; l < meta_.n_layers; ++l) {
        if (cudaMemcpyAsync(dst.layers[(size_t) l].k, src.layers[(size_t) l].k, bytes, cudaMemcpyDeviceToDevice, cs_) !=
                cudaSuccess ||
            cudaMemcpyAsync(dst.layers[(size_t) l].v, src.layers[(size_t) l].v, bytes, cudaMemcpyDeviceToDevice, cs_) !=
                cudaSuccess) {
            err = std::string("dflash2: copy_store failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2: copy_store sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cells >= 0) {
        const int64_t safe_cap = std::max<int64_t>(1, ring_cap_ - kDf2Block);
        dst.hi = std::min(src.hi, cells);
        dst.lo = std::max(src.lo, std::max<int64_t>(0, dst.hi - safe_cap));
        if (dst.lo > dst.hi) dst.lo = dst.hi;
    } else {
        dst.lo = src.lo;
        dst.hi = src.hi;
    }
    return true;
}

bool QwenDflash2::catch_up(int id, int row0, int rows, int64_t cell0, std::string& err) {
    if (rows <= 0) return true;
    const bc::OnDevice on(device_);
    try {
        solo_commit_rows(id, row0, rows, cell0, cs_);
        check_cuda("catch_up");
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2: catch_up sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool QwenDflash2::draft_seqs(bc::MtpSeqReq* reqs, int count, std::string& err) {
    if (count <= 0) return true;
    const bc::OnDevice on(device_);
    try {
        bk::PdlScope pdl(true);
        const wg::Workspace ws{static_cast<float*>(ws_partial_), ws_tickets_, ws_partial_floats_, ws_tickets_n_};
        const wg::Format bb = q8_backbone_ ? wg::Format::Q8 : wg::Format::Nvfp4;
        const auto mat = [](const void* p, int64_t r, const float* sc, float* y, int64_t ld) {
            return wg::Matrix{static_cast<const uint8_t*>(p), r, sc, y, ld};
        };

        // Phase 1: commit all sequences' kept window rows to their DFlash 2 KV rings.
        int p_off = 0;
        for (int s0 = 0; s0 < count; s0 += kChunkSlots) {
            const int cn = std::min(kChunkSlots, count - s0);
            int total_rows = 0;
            for (int c = 0; c < cn; ++c) {
                const bc::MtpSeqReq& rq = reqs[s0 + c];
                const int keep = rq.want_drafts > 0 ? std::min(rq.T, rq.a + 1) : rq.T;
                if (keep > 0) total_rows += keep;
            }
            if (total_rows > 0) {
                if (p_off + total_rows > pos_cap_) {
                    cudaStreamSynchronize(cs_);
                    p_off = 0;
                }
                // Commit per segment safely with non-overlapping pos_h_/pos_d_ offsets.
                for (int c = 0; c < cn; ++c) {
                    const bc::MtpSeqReq& rq = reqs[s0 + c];
                    const int keep = rq.want_drafts > 0 ? std::min(rq.T, rq.a + 1) : rq.T;
                    if (keep > 0) {
                        solo_commit_rows(rq.id, rq.row0, keep, rq.p, cs_, p_off);
                        p_off += keep;
                        if (p_off >= pos_cap_) p_off = 0;
                    }
                }
            }
        }

        // Collect sequences needing drafts.
        std::vector<int> active;
        active.reserve((size_t) count);
        for (int i = 0; i < count; ++i) {
            if (reqs[i].n_drafts) *reqs[i].n_drafts = 0;
            const int nw = std::min(reqs[i].want_drafts, std::min(max_drafts_, kDf2Drafts));
            if (nw > 0 && reqs[i].a >= 0 && reqs[i].a < reqs[i].T && reqs[i].p + reqs[i].a + 1 >= 1)
                active.push_back(i);
        }
        const int B = (int) active.size();
        if (B == 0) {
            (void) cudaStreamQuery(cs_);
            run_launch_hook();
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                err = std::string("dflash2: draft_seqs sync failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            return true;
        }

        const int W = meta_.hidden_size;
        const int64_t Q = meta_.q_dim();
        const int64_t KV = meta_.kv_dim();
        const int64_t FFN = meta_.ffn_length;
        const int64_t DYN = meta_.dyn_dim();

        for (int s0 = 0; s0 < B; s0 += max_slots_) {
            const int cn = std::min(max_slots_, B - s0);
            const int R = cn * kDf2Block;
            if (p_off + cn > pos_cap_) {
                cudaStreamSynchronize(cs_);
                p_off = 0;
            }
            int n_max = 1;
            for (int c = 0; c < cn; ++c) {
                const bc::MtpSeqReq& rq = reqs[active[(size_t) (s0 + c)]];
                const int nw = std::min(rq.want_drafts, std::min(max_drafts_, kDf2Drafts));
                n_max = std::max(n_max, nw);
                meta_h_[2 * c] = rq.tokens[rq.a];
                meta_h_[2 * c + 1] = (int32_t) (rq.p + rq.a + 1);
                pos_h_[p_off + c] = rq.tokens[rq.a];
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            dflash2_copy_words(meta_d_, meta_m_, 2 * cn, cs_);
            dflash2_copy_words(pos_d_ + p_off, pos_m_ + p_off, cn, cs_);
            bc::native_embed()->gather_dev(pos_d_ + p_off, cn, anchor_emb_, cs_);
            p_off = 0;

            dflash2_block_inputs_batch(anchor_emb_, mask_emb_, kDf2Block, cn, x_, cs_, W);
            wg::norm_pack(x_, layers_[0].attn_norm, meta_.rms_eps, W, R, act_a_, xn_, cs_);

            for (int l = 0; l < meta_.n_layers; ++l) {
                const LayerWeights& L = layers_[(size_t) l];
                const float* sc = q8_backbone_ ? nullptr : L.fp4_scale;
                wg::Call ca;
                ca.fmt = wg::Format::Q8;
                ca.K = W;
                ca.m[0] = mat(L.conv_a, DYN, nullptr, dyn_, DYN);
                wg::gemm(ca, act_a_, R, ws, cs_);
                dflash2_conv2_pack(xn_, dyn_, DYN, L.base_a, kDf2Block, cn, act_a_, nullptr, cs_, W);

                wg::Call qkv;
                qkv.fmt = bb;
                qkv.K = W;
                qkv.n = 3;
                qkv.m[0] = mat(L.wq, Q, sc ? sc + 0 : nullptr, q_, Q);
                qkv.m[1] = mat(L.wk, KV, sc ? sc + 1 : nullptr, kb_, KV);
                qkv.m[2] = mat(L.wv, KV, sc ? sc + 2 : nullptr, vb_, KV);
                wg::gemm(qkv, act_a_, R, ws, cs_);

                Df2BatchKv kv;
                bk::GqaWindowSeg gsegs[bk::kWindowSegsMax] = {};
                int64_t max_cells = 0;
                for (int c = 0; c < cn; ++c) {
                    const bc::MtpSeqReq& rq = reqs[active[(size_t) (s0 + c)]];
                    const Store::LayerKv& lk = stores_[(size_t) rq.id].layers[(size_t) l];
                    kv.k[c] = lk.k;
                    kv.v[c] = lk.v;
                    const int64_t p0 = rq.p + rq.a + 1;
                    int64_t win = meta_.sliding_window;
                    bool block_win = false;
                    window_range(rq.id, p0, win, block_win);
                    const int64_t cells = p0 + kDf2Block - std::max<int64_t>(0, p0 - win + 1) + 64;
                    max_cells = std::max(max_cells, std::min(att_cells_, cells));
                    gsegs[c] = {lk.k, lk.v, p0, kDf2Block, p0 + kDf2Block, win, ring_cap_, block_win};
                }
                dflash2_block_qk_prep_batch(q_, kb_, vb_, L.q_norm, L.k_norm, meta_.rms_eps, meta_.rope_freq_base,
                                            meta_d_, kDf2Block, cn, qr_, kv, ring_cap_, cs_, meta_.n_head,
                                            meta_.n_head_kv);
                bk::gqa_window_attn_segs(qr_, meta_.n_head, meta_.n_head_kv, kDf2HeadDim, gsegs, cn, att_scr_, max_cells,
                                         attn_, cs_);

                wg::pack(attn_, Q, Q, R, act_q_, cs_);
                wg::Call o;
                o.fmt = bb;
                o.K = Q;
                o.m[0] = mat(L.wo, W, sc ? sc + 3 : nullptr, z_, W);
                wg::gemm(o, act_q_, R, ws, cs_);
                dflash2_conv2_add_norm_pack(z_, dyn_, DYN, L.base_a, kDf2Block, cn, x_, L.post_norm, meta_.rms_eps,
                                            act_a_, xn_, cs_, W);

                wg::Call cf;
                cf.fmt = wg::Format::Q8;
                cf.K = W;
                cf.m[0] = mat(L.conv_f, DYN, nullptr, dyn_, DYN);
                wg::gemm(cf, act_a_, R, ws, cs_);
                dflash2_conv2_pack(xn_, dyn_, DYN, L.base_f, kDf2Block, cn, act_a_, nullptr, cs_, W);

                wg::Call gu;
                gu.fmt = bb;
                gu.K = W;
                gu.n = 2;
                gu.epi = wg::Epilogue::SwiGLU;
                gu.m[0] = mat(L.gate, FFN, sc ? sc + 4 : nullptr, nullptr, FFN);
                gu.m[1] = mat(L.up, FFN, sc ? sc + 5 : nullptr, nullptr, FFN);
                gu.act_out = act_h_;
                wg::gemm(gu, act_a_, R, ws, cs_);

                wg::Call dn;
                dn.fmt = bb;
                dn.K = FFN;
                dn.m[0] = mat(L.down, W, sc ? sc + 6 : nullptr, z_, W);
                wg::gemm(dn, act_h_, R, ws, cs_);
                if (l + 1 < meta_.n_layers) {
                    dflash2_conv2_add_norm_pack(z_, dyn_, DYN, L.base_f, kDf2Block, cn, x_,
                                                layers_[(size_t) l + 1].attn_norm, meta_.rms_eps, act_a_, xn_, cs_, W);
                } else {
                    dflash2_conv2_add(z_, dyn_, DYN, L.base_f, kDf2Block, cn, x_, cs_, W);
                }
            }

            const int D_rows = cn * n_max;
            const bool need_f32 = head_->type() == 13;
            dflash2_norm_draft_pack(x_, final_norm_, meta_.rms_eps, kDf2Block, cn, n_max, act_a_, hq_,
                                    need_f32 ? c_raw_ : nullptr, cs_, W);
            score_head_cols(head_, W, hq_, c_raw_, logits_, n_vocab_, D_rows, vhead_scr_, cs_);

            wg::Call sc_call;
            sc_call.fmt = wg::Format::Bf16;
            sc_call.K = W;
            sc_call.m[0] = mat(sel_hidden_, kDf2Rank, nullptr, g_, kDf2Rank);
            wg::gemm(sc_call, act_a_, D_rows, ws, cs_);

            dflash2_top16(logits_, (int) n_vocab_, meta_.logit_softcap, nullptr, false, nullptr, D_rows, top_scr_,
                          top_scr_bytes_, cand_, tail_lse_, cs_, W);
            dflash2_select(meta_d_, 2, cand_, tail_lse_, g_, sel_pred_, sel_succ_, cn, n_max, meta_.logit_softcap,
                           ids_m_, n_max, conf_m_, n_max, cs_);
            (void) cudaStreamQuery(cs_);
            if (s0 == 0) run_launch_hook();
            for (int c = 0; c < cn; ++c) {
                const bc::MtpSeqReq& rq = reqs[active[(size_t) (s0 + c)]];
                prefetch_ple_tok(rq.ple_ss, rq.tokens[rq.a], nullptr, 0, nullptr);
            }
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                err = std::string("dflash2: draft_seqs sync failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            for (int c = 0; c < cn; ++c) {
                bc::MtpSeqReq& rq = reqs[active[(size_t) (s0 + c)]];
                const int nw = std::min(rq.want_drafts, std::min(max_drafts_, kDf2Drafts));
                for (int d = 0; d < nw; ++d) {
                    rq.drafts[d] = ids_h_[c * n_max + d];
                    if (rq.probs) rq.probs[d] = conf_h_[c * n_max + d];
                }
                if (rq.n_drafts) *rq.n_drafts = nw;
                prefetch_ple_tok(rq.ple_ss, rq.tokens[rq.a], &ids_h_[c * n_max], nw, &conf_h_[c * n_max]);
            }
        }
        check_cuda("draft_seqs");
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

}  // namespace basalt::models::qwen4exp
