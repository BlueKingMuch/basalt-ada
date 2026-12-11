// src/models/inkling2/dflash2.cpp - Inkling 2's embedded DFlash 2 block-diffusion drafter (see dflash2.hpp).
#include "models/inkling2/dflash2.hpp"
#include "models/inkling2/draft_vocab.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/models/inkling2/dflash2_kernels.hpp"
#include "basalt/models/inkling2/dspark_kernels.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace basalt::models::inkling2 {
namespace {

namespace bk = basalt::kernels;
namespace bp = basalt::prefill;

constexpr int kTypeF32 = 0;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeBF16 = 30;
constexpr int kE = kWidth;
constexpr int kSlice = 8;
constexpr int kSoloCommitMax = 16;
constexpr int kRingExtra = 64;
constexpr int kFp4Mats = 7;   // q, k, v, o, gate, up, down

uint64_t q8_bytes(uint64_t rows, uint64_t n_in) { return rows * (n_in / 32) * 34; }

int64_t ring_cells(const Dflash2Geometry& d) { return (int64_t) d.window + kRingExtra; }

bool is_blackwell() {
    int dev_id = 0, cc_major = 0;
    return cudaGetDevice(&dev_id) == cudaSuccess &&
           cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev_id) == cudaSuccess &&
           cc_major == 12;
}

// The head's logits from NVFP4 planes of the vocabulary (or shortlist) rounded up to 128 rows (the pad rows zero, never
// stored), about half the bytes of the target's Q8 head; dflash2_top16 rescores the 64 best on the Q8 head.
// BASALT_DFLASH2_HEAD_Q8=1: the Q8 head for every logit instead (the comparison, and the way back).
bool head_fp4_on() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_DFLASH2_HEAD_Q8");
        return !(e != nullptr && e[0] == '1');
    }();
    return on;
}

bk::wgemm::Call head_call(const Dflash2Weights& w, float* logits) {
    namespace wg = bk::wgemm;
    wg::Call c;
    c.K = kE;
    wg::Matrix& m = c.m[0];
    m.y = logits;
    if (w.head_fp4) {
        c.fmt = wg::Format::Nvfp4;
        m.rows = w.head_rows;
        m.ld_y = w.head_rows;
        m.w = (const uint8_t*) w.head_fp4;
        m.scales = m.w + bk::nvfp4p::scale_offset(w.head_rows, kE);   // after all head_rows' codes
        m.scale = w.head_fp4_scale;
    } else {
        c.fmt = wg::Format::Q8;
        m.rows = w.n_vocab;
        m.ld_y = w.n_vocab;
        m.w = (const uint8_t*) w.head;
    }
    return c;
}

void ws_need(const Dflash2Geometry& d, int64_t head_rows, bool head_fp4, size_t& partial, size_t& tickets) {
    namespace wg = bk::wgemm;
    partial = tickets = 0;
    const auto need = [&](wg::Format fmt, int64_t K, std::initializer_list<int64_t> rows, wg::Epilogue epi) {
        wg::Call c;
        c.fmt = fmt;
        c.K = K;
        c.epi = epi;
        c.n = 0;
        for (int64_t r : rows) c.m[c.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(c, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    };
    need(wg::Format::Q8, kDf2Targets * kE, {kE}, wg::Epilogue::Store);
    need(wg::Format::Nvfp4, kE, {kDf2KV, kDf2KV}, wg::Epilogue::Store);
    need(wg::Format::Q8, kE, {kDf2Dyn}, wg::Epilogue::Store);
    need(wg::Format::Nvfp4, kE, {kDf2Q, kDf2KV, kDf2KV}, wg::Epilogue::Store);
    need(wg::Format::Nvfp4, kDf2Q, {kE}, wg::Epilogue::Store);
    need(wg::Format::Nvfp4, kE, {d.n_ff, d.n_ff}, wg::Epilogue::SwiGLU);
    need(wg::Format::Nvfp4, d.n_ff, {kE}, wg::Epilogue::Store);
    need(head_fp4 ? wg::Format::Nvfp4 : wg::Format::Q8, kE, {head_rows}, wg::Epilogue::Store);
    need(wg::Format::Bf16, kE, {kDf2Rank}, wg::Epilogue::Store);
}

void window_range(const Dflash2Geometry& d, int64_t pos, int64_t lo, int64_t& win, bool& block_win) {
    if (lo <= 0 || pos - lo >= (int64_t) d.window - 1) {
        win = d.window;
        block_win = false;
    } else {
        win = std::max<int64_t>(1, pos - lo + 1);
        block_win = true;
    }
}

}  // namespace

// ---- weights ----------------------------------------------------------------------------------------------------------

Dflash2Weights::~Dflash2Weights() {
    for (void* p : allocs_) cudaFree(p);
    for (void* p : host_allocs_) cudaFreeHost(p);
}

void* Dflash2Weights::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    allocs_.push_back(p);
    bytes_ += bytes;
    return p;
}

namespace {

// The drafter's token shortlist: --draft-vocab FILE, else the engine's data/draft-vocab/inkling2-dflash2.txt when it ships
// one (a shipped list for another vocabulary is skipped); "none" or no file scores the whole vocabulary.
model::Result load_draft_vocab(int n_vocab, std::vector<int32_t>& ids) {
    ids.clear();
    std::string path = dflash2_vocab_file();
    const bool given = !path.empty();
    if (path == "none") return {};
    if (!given) path = basalt::platform::install_root() + "/data/draft-vocab/inkling2-dflash2.txt";
    std::string note;
    const std::string err = inkling2::read_draft_vocab(path, given, n_vocab, kDf2TopChunk, kDf2Rescore, ids, note);
    if (!err.empty()) return {model::Status::Error, "inkling2: dflash2 drafter: --draft-vocab " + path + ": " + err};
    if (!note.empty())
        basalt::log::info("basalt inkling2", "drafter head: whole vocabulary (%s is %s)", path.c_str(), note.c_str());
    else if (!ids.empty())
        basalt::log::info("basalt inkling2", "drafter head: %d of %d tokens (%s)", (int) ids.size(), n_vocab, path.c_str());
    return {};
}

}  // namespace

std::string& dflash2_vocab_file() {
    static std::string path;
    return path;
}

model::Result dflash2_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<Dflash2Weights>& out) {
    out.reset();
    const Dflash2Geometry& d = pack.dflash2;
    if (!d.present) return {};
    const Geometry& g = pack.geo;
    auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "inkling2: dflash2 drafter: " + e}; };

    if (d.n_layers < 1 || d.n_layers > kDf2MaxLayers || d.block != kDf2Block || d.n_head != kDf2Heads ||
        d.n_head_kv != kDf2KvHeads || d.head_dim != kDf2HeadDim || d.conv_kernel != 2 || d.conv_group != kDf2ConvGroup ||
        d.selector_rank != kDf2Rank || d.selector_top_k != kDf2TopK || d.n_ff <= 0 || d.n_ff % 256 || d.window <= 0 ||
        d.mask_id < 0 || d.mask_id >= g.n_vocab || (int) d.targets.size() != kDf2Targets || g.n_embd != kE) {
        return fail("a DFlash 2 layout this engine does not run (width 2304, 1..8 layers of 32 query and 8 KV heads of 128, "
                    "block 8, 2-tap group-16 convs, rank-256 top-16 selector, 4 target features)");
    }
    for (int k = 0; k + 1 < kDf2Targets; ++k)
        if (d.targets[(size_t) k] < 0 || d.targets[(size_t) k] >= (int) g.visits.size() ||
            (k > 0 && d.targets[(size_t) k] <= d.targets[(size_t) k - 1]))
            return fail("its target visits are not in order within the target's visits");
    if (d.targets.back() != (int) g.visits.size())
        return fail("its last target is not the target's final normed state");

    auto w = std::make_unique<Dflash2Weights>();
    w->geo = d;
    w->n_vocab = g.n_vocab;
    w->target_eps = g.rms_eps;
    bool ok = true;
    std::string err;

    auto load = [&](const std::string& name, int type, uint64_t want_bytes) -> void* {
        if (!ok) return nullptr;
        const TensorRef* t = pack.find(name);
        if (!t || t->type != type || t->bytes != want_bytes) {
            err = name + (t ? " has another type or size" : " is missing");
            ok = false;
            return nullptr;
        }
        void* p = w->dev(want_bytes, ok);
        if (!ok) {
            err = "out of device memory for " + name;
            return nullptr;
        }
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        it.dev = p;
        it.device = device;
        it.conv = core::Conv::Copy;
        reads.add(it);
        return p;
    };
    auto f32 = [&](const std::string& name, uint64_t n) { return (float*) load(name, kTypeF32, n * 4); };
    auto bf16 = [&](const std::string& name, uint64_t n) { return (uint16_t*) load(name, kTypeBF16, n * 2); };
    auto q8 = [&](const std::string& name, uint64_t rows, uint64_t n_in) {
        return load(name, kTypeQ8_0, q8_bytes(rows, n_in));
    };

    w->fc_q8 = q8("dflash2.fc.weight", kE, (uint64_t) kDf2Targets * kE);
    w->fc_p = w->dev(q8_bytes(kE, (uint64_t) kDf2Targets * kE), ok);
    w->hidden_norm = f32("dflash2.hidden_norm.weight", kE);
    w->norm = f32("dflash2.norm.weight", kE);
    w->sel_h = bf16("dflash2.selector.hidden.weight", (uint64_t) kDf2Rank * kE);
    w->mask = (float*) w->dev((size_t) kE * 4, ok);

    w->layer.assign((size_t) d.n_layers, Dflash2Layer{});
    for (int l = 0; l < d.n_layers; ++l) {
        Dflash2Layer& L = w->layer[(size_t) l];
        const std::string b = "dflash2.blk." + std::to_string(l) + ".";
        L.wq = q8(b + "attn_q.weight", kDf2Q, kE);
        L.wk_q8 = q8(b + "attn_k.weight", kDf2KV, kE);
        L.wv_q8 = q8(b + "attn_v.weight", kDf2KV, kE);
        L.wk = w->dev(bk::nvfp4p::bytes(kDf2KV, kE), ok);
        L.wv = w->dev(bk::nvfp4p::bytes(kDf2KV, kE), ok);
        L.wo = q8(b + "attn_output.weight", kE, kDf2Q);
        L.gate = q8(b + "ffn_gate.weight", (uint64_t) d.n_ff, kE);
        L.up = q8(b + "ffn_up.weight", (uint64_t) d.n_ff, kE);
        L.down = q8(b + "ffn_down.weight", kE, (uint64_t) d.n_ff);
        L.conv_a = q8(b + "attn_conv.weight", kDf2Dyn, kE);
        L.conv_f = q8(b + "ffn_conv.weight", kDf2Dyn, kE);
        L.base_a = f32(b + "attn_conv.base", 4 * kE);
        L.base_f = f32(b + "ffn_conv.base", 4 * kE);
        L.attn_norm = f32(b + "attn_norm.weight", kE);
        L.post_norm = f32(b + "post_attention_norm.weight", kE);
        L.q_norm = f32(b + "attn_q_norm.weight", kDf2HeadDim);
        L.k_norm = f32(b + "attn_k_norm.weight", kDf2HeadDim);
        L.fp4_scale = (float*) w->dev(kFp4Mats * 4, ok);
    }

    if (head_fp4_on()) {
        if (model::Result r = load_draft_vocab(g.n_vocab, w->head_ids); !r.ok()) return r;
        w->head_cols = w->head_ids.empty() ? g.n_vocab : (int) w->head_ids.size();
        w->head_rows = bk::nvfp4p::padded_rows(w->head_cols);
        w->head_fp4 = w->dev(bk::nvfp4p::bytes(w->head_rows, kE), ok);
        w->head_fp4_scale = (float*) w->dev(4, ok);
        if (!w->head_ids.empty()) w->head_map = (int32_t*) w->dev(w->head_ids.size() * 4, ok);
    } else {
        w->head_cols = g.n_vocab;
        w->head_rows = g.n_vocab;
    }
    if (w->head_ids.empty()) {
        w->pred = bf16("dflash2.selector.pred", (uint64_t) g.n_vocab * kDf2Rank);
        w->succ = bf16("dflash2.selector.succ", (uint64_t) g.n_vocab * kDf2Rank);
    } else {   // the card holds the shortlist's selector rows (gathered at finish); the whole tables load to mapped host memory
        auto host_table = [&](const std::string& name, uint16_t*& host, const uint16_t*& dev_view) {
            const uint64_t want = (uint64_t) g.n_vocab * kDf2Rank * 2;
            const TensorRef* t = pack.find(name);
            if (!ok) return;
            if (!t || t->type != kTypeBF16 || t->bytes != want) {
                err = name + (t ? " has another type or size" : " is missing");
                ok = false;
                return;
            }
            void* h = nullptr;
            if (cudaHostAlloc(&h, want, cudaHostAllocMapped) != cudaSuccess) {
                err = "out of pinned host memory for " + name;
                ok = false;
                return;
            }
            w->host_allocs_.push_back(h);
            void* view = nullptr;
            if (cudaHostGetDevicePointer(&view, h, 0) != cudaSuccess || !view) {
                err = "cannot map " + name + " for the card";
                ok = false;
                return;
            }
            host = static_cast<uint16_t*>(h);
            dev_view = static_cast<const uint16_t*>(view);
            core::LoadItem it;
            it.file = file;
            it.off = t->offset;
            it.bytes = t->bytes;
            it.host = static_cast<uint8_t*>(h);
            it.conv = core::Conv::Copy;
            reads.add(it);
        };
        host_table("dflash2.selector.pred", w->pred_host_, w->pred_all);
        host_table("dflash2.selector.succ", w->succ_host_, w->succ_all);
        w->pred = (uint16_t*) w->dev(w->head_ids.size() * kDf2Rank * 2, ok);
        w->succ = (uint16_t*) w->dev(w->head_ids.size() * kDf2Rank * 2, ok);
        w->col_of = (int32_t*) w->dev((size_t) g.n_vocab * 4, ok);
    }
    if (!ok) return fail(err.empty() ? "out of device memory" : err);

    basalt::log::info("basalt inkling2",
                      "drafter: DFlash 2, %d non-causal sliding-window layers (window %d) reading target visits %d, %d, %d, "
                      "%.2f GiB on the GPU (NVFP4 block/head/KV planes, Q8 convs & fc, rank-%d selector)",
                      d.n_layers, d.window, d.targets[0], d.targets[1], d.targets[2],
                      (double) w->bytes() / (double) (1ull << 30), d.selector_rank);
    out = std::move(w);
    return {};
}

model::Result Dflash2Weights::finish(const void* head_q8, const uint16_t* emb, const float* en, float teps, void* stream) {
    head = head_q8;
    embedding = emb;
    embed_norm = en;
    target_eps = teps;
    if (finished_) return {};
    const cudaStream_t s = (cudaStream_t) stream;
    try {
        dflash2_make_mask(emb, geo.mask_id, en, target_eps, mask, s);
        const uint64_t ff = (uint64_t) geo.n_ff;
        const size_t tmp_bytes = std::max<size_t>({q8_bytes(kE, (uint64_t) kDf2Targets * kE),
                                                   q8_bytes(ff, kE),
                                                   q8_bytes(kDf2Q, kE)});
        auto check = [](cudaError_t e, const char* what) {
            if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
        };
        struct Scratch {   // the conversions' scratch, freed once the stream has finished with it, however finish() ends
            void* p = nullptr;
            cudaStream_t st = nullptr;
            ~Scratch() {
                if (!p) return;
                (void) cudaStreamSynchronize(st);
                cudaFree(p);
            }
        } scratch{nullptr, s};
        check(cudaMalloc(&scratch.p, tmp_bytes), "out of device memory converting DFlash 2 planes");
        void* const tmp = scratch.p;

        // fc_p gets Q8 planes [2304][9216] for Tensor Core wgemm; fc_q8 becomes 4 [2304][2304] Q8_0 slices for prompt MMQ.
        bk::wgemm::q8_planes(fc_q8, kE, (int64_t) kDf2Targets * kE, fc_p, s);
        check(cudaMemcpyAsync(tmp, fc_q8, q8_bytes(kE, (uint64_t) kDf2Targets * kE), cudaMemcpyDeviceToDevice, s),
              "converting DFlash 2 planes");
        dflash2_split_fc_q8(tmp, fc_q8, s);

        if (head_fp4) {
            if (head_ids.empty()) {
                bk::nvfp4p::from_q8(head_q8, n_vocab, kE, head_fp4, head_fp4_scale, s, head_rows);
            } else {
                // with a shortlist, gather its rows from a copy of the whole head in pinned host memory
                struct Pinned {   // a pinned host buffer freed once the stream has finished with it, however finish() ends
                    void* p = nullptr;
                    cudaStream_t st = nullptr;
                    ~Pinned() {
                        if (!p) return;
                        (void) cudaStreamSynchronize(st);
                        cudaFreeHost(p);
                    }
                };
                const size_t rb = q8_bytes(1, kE);
                Pinned padded{nullptr, s};
                check(cudaHostAlloc(&padded.p, rb * (size_t) head_rows, cudaHostAllocMapped), "pinning the DFlash 2 head copy");
                std::memset(static_cast<uint8_t*>(padded.p) + rb * (size_t) head_cols, 0, rb * (size_t) (head_rows - head_cols));
                Pinned whole{nullptr, s};
                check(cudaMallocHost(&whole.p, rb * (size_t) n_vocab), "pinning the DFlash 2 head for the shortlist");
                check(cudaMemcpyAsync(whole.p, head_q8, rb * (size_t) n_vocab, cudaMemcpyDeviceToHost, s),
                      "copying the DFlash 2 head");
                check(cudaStreamSynchronize(s), "copying the DFlash 2 head");
                for (size_t c = 0; c < head_ids.size(); ++c)
                    std::memcpy(static_cast<uint8_t*>(padded.p) + c * rb,
                                static_cast<const uint8_t*>(whole.p) + (size_t) head_ids[c] * rb, rb);
                check(cudaMemcpy(head_map, head_ids.data(), head_ids.size() * 4, cudaMemcpyHostToDevice),
                      "copying the DFlash 2 head map");
                // the selector's shortlisted rows from the whole tables in host memory, and each token's row (-1: host)
                const size_t sb = (size_t) kDf2Rank * 2;
                std::vector<uint16_t> rows(head_ids.size() * kDf2Rank);
                std::vector<int32_t> col((size_t) n_vocab, -1);
                for (size_t c = 0; c < head_ids.size(); ++c) col[(size_t) head_ids[c]] = (int32_t) c;
                for (const auto& [dst, src] : {std::pair<uint16_t*, const uint16_t*>{pred, pred_host_}, {succ, succ_host_}}) {
                    for (size_t c = 0; c < head_ids.size(); ++c)
                        std::memcpy(&rows[c * kDf2Rank], src + (size_t) head_ids[c] * kDf2Rank, sb);
                    check(cudaMemcpy(dst, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice),
                          "copying the DFlash 2 selector shortlist");
                }
                check(cudaMemcpy(col_of, col.data(), col.size() * 4, cudaMemcpyHostToDevice), "copying the DFlash 2 selector map");
                void* dpad = nullptr;
                check(cudaHostGetDevicePointer(&dpad, padded.p, 0), "mapping the DFlash 2 head copy");
                bk::nvfp4p::from_q8(dpad, head_rows, kE, head_fp4, head_fp4_scale, s);
                check(cudaStreamSynchronize(s), "converting the DFlash 2 head");
            }
        }

        // the block products' NVFP4 planes in allocations of their own size, one at a time; each one's loaded Q8_0 is freed
        // once its conversion has finished
        uint64_t freed = 0;
        for (Dflash2Layer& L : layer) {
            bk::nvfp4p::from_q8(L.wk_q8, kDf2KV, kE, L.wk, L.fp4_scale + 1, s);
            bk::nvfp4p::from_q8(L.wv_q8, kDf2KV, kE, L.wv, L.fp4_scale + 2, s);

            check(cudaMemcpyAsync(tmp, L.conv_a, q8_bytes(kDf2Dyn, kE), cudaMemcpyDeviceToDevice, s), "converting DFlash 2 planes");
            bk::wgemm::q8_planes(tmp, kDf2Dyn, kE, L.conv_a, s);
            check(cudaMemcpyAsync(tmp, L.conv_f, q8_bytes(kDf2Dyn, kE), cudaMemcpyDeviceToDevice, s), "converting DFlash 2 planes");
            bk::wgemm::q8_planes(tmp, kDf2Dyn, kE, L.conv_f, s);

            const struct {
                void** w;
                uint64_t rows, K;
                int sc_idx;
            } fp4[5] = {{&L.wq, kDf2Q, kE, 0}, {&L.wo, kE, kDf2Q, 3}, {&L.gate, ff, kE, 4}, {&L.up, ff, kE, 5}, {&L.down, kE, ff, 6}};
            for (const auto& m : fp4) {
                const size_t q8_b = q8_bytes(m.rows, m.K), fp4_b = bk::nvfp4p::bytes((int64_t) m.rows, (int64_t) m.K);
                bool ok = true;
                void* planes = dev(fp4_b, ok);
                if (!ok) throw std::runtime_error("out of device memory converting DFlash 2 planes");
                check(cudaMemcpyAsync(tmp, *m.w, q8_b, cudaMemcpyDeviceToDevice, s), "converting DFlash 2 planes");
                bk::nvfp4p::from_q8(tmp, (int64_t) m.rows, (int64_t) m.K, planes, L.fp4_scale + m.sc_idx, s);
                check(cudaStreamSynchronize(s), "converting DFlash 2 planes failed");
                allocs_.erase(std::find(allocs_.begin(), allocs_.end(), *m.w));
                cudaFree(*m.w);
                bytes_ -= q8_b;
                *m.w = planes;
                freed += q8_b - fp4_b;
            }
        }
        check(cudaStreamSynchronize(s), "converting DFlash 2 planes failed");
        basalt::log::info("basalt inkling2", "drafter: DFlash 2 block products in NVFP4 planes, %.1f MiB freed",
                          (double) freed / (double) (1ull << 20));
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + e.what()};
    }
    finished_ = true;
    return {};
}

uint64_t dflash2_session_bytes(const Pack& pack) { return pack.dflash2.present ? 4096 : 0; }

uint64_t dflash2_pool_bytes(const Pack& pack, int64_t positions, uint64_t gran) {
    const Dflash2Geometry& d = pack.dflash2;
    if (!d.present) return 0;
    const uint64_t b = (uint64_t) std::min<int64_t>(ring_cells(d), positions + kDf2Block) * kDf2KV * 2;
    return (uint64_t) d.n_layers * 2ull * ((b + gran - 1) / gran * gran);
}

const Dflash2Weights::SharedScratch* Dflash2Weights::ensure_shared_scratch(std::string& err) const {
    auto* self = const_cast<Dflash2Weights*>(this);
    SharedScratch& s = self->shared_scr_;
    if (s.x != nullptr) return &s;
    const int64_t cells = ring_cells(geo);
    const size_t E = kE, ff = (size_t) geo.n_ff, R = kDf2Block, D = kDf2Drafts;
    const size_t CR_solo = std::max<size_t>(R, kSoloCommitMax);
    bool ok = true;
    auto alloc_z = [&](size_t bytes) -> void* {
        void* p = self->dev(bytes, ok);
        if (p) cudaMemset(p, 0, std::max<size_t>(bytes, 16));
        return p;
    };
    auto f = [&](size_t n) { return (float*) alloc_z(n * 4); };

    s.att_cells = cells;
    s.tap_bf16 = alloc_z(bk::wgemm::act_bytes((int64_t) kDf2Targets * kE));
    s.c_raw = f(CR_solo * E);
    s.kb = f(CR_solo * kDf2KV);
    s.vb = f(CR_solo * kDf2KV);
    s.ring_bounds = (int32_t*) alloc_z(2 * 4);
    if (ok) {
        const int32_t rb[2] = {0, (int32_t) cells};
        if (basalt::core::device_copy(s.ring_bounds, rb, sizeof(rb), cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
    }

    s.x = f(R * E);
    s.xn = f(R * E);
    s.z = f(R * E);
    s.dyn = f(R * kDf2Dyn);
    s.q = f(R * kDf2Q);
    s.qr = f(R * kDf2Q);
    s.attn = f(R * kDf2Q);
    s.act_a = alloc_z(bk::wgemm::act_bytes(kE));
    s.act_q = alloc_z(bk::wgemm::act_bytes(kDf2Q));
    s.act_h = alloc_z(bk::wgemm::act_bytes((int64_t) ff));
    {
        size_t pf = 0, tk = 0;
        ws_need(geo, head_rows, head_fp4 != nullptr, pf, tk);
        s.ws.partial = f(std::max<size_t>(pf, 1));
        s.ws.tickets = (int32_t*) alloc_z(std::max<size_t>(tk, 1) * 4);
        s.ws.partial_floats = pf;
        s.ws.tickets_n = tk;
    }
    s.att_scr = f(bk::gqa_decode_scratch_floats(cells, kDf2Block, kDf2Heads, kDf2HeadDim));
    s.logits = f(D * (size_t) std::max<int64_t>(head_cols, head_rows));
    s.g = f(D * kDf2Rank);
    s.tail_lse = f(D * 2);
    s.hq = alloc_z(bk::native_q8_1_bytes(kE, (int) D));
    s.top_scr = alloc_z(dflash2_top16_scratch_bytes((int) D, head_cols));
    s.cand = (int32_t*) alloc_z(D * 2 * kDf2TopK * 4);
    s.blackwell = is_blackwell();
    if (s.blackwell) {
        s.hd = f(D * E);   // the head's screen: the draft rows as NVFP4 against the NVFP4 head
        s.head_gs = f(D);
        s.head_act = alloc_z(bp::fp4_dense::act_bytes((int) D, kE));
    }

    if (!ok) {
        err = "out of device memory for the shared DFlash 2 scratch";
        return nullptr;
    }
    return &s;
}

// ---- the session's hook -----------------------------------------------------------------------------------------------

Dflash2Hook::~Dflash2Hook() {
    for (CondGraph& cg : cond_graphs_) {
        if (cg.exec) cudaGraphExecDestroy(cg.exec);
    }
    cond_graphs_.clear();
    bk::free_mapped_host(m_pub_h_);
    m_pub_h_ = m_pub_d_ = nullptr;
    for (cudaGraphExec_t g : g_stage_)
        if (g) cudaGraphExecDestroy(g);
    for (cudaGraphExec_t g : g_head_)
        if (g) cudaGraphExecDestroy(g);
    for (void* p : allocs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* Dflash2Hook::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    cudaMemset(p, 0, std::max<size_t>(bytes, 16));
    allocs_.push_back(p);
    return p;
}

bool Dflash2Hook::init(const Dflash2Weights* w, const Geometry& g, int64_t context, int tap_rows, float* tap, std::string& err) {
    if (!w) return true;
    const Dflash2Geometry& d = w->geo;
    if (!w->ensure_shared_scratch(err)) return false;
    bool ok = true;
    tap_rows_ = std::max(tap_rows, kSlice);
    context_ = context;
    tap_ = tap;
    slot_.assign(g.visits.size(), -1);
    for (int k = 0; k + 1 < kDf2Targets; ++k) slot_[(size_t) d.targets[(size_t) k]] = k;

    // the rings: each reserves its whole range and backs it from the KV pool as the conversation grows (the session's
    // first grow takes a granule of each from the pool, and a trim keeps it)
    const int64_t cap = ring_cells(d);
    ring_ = cap;
    const size_t ring_b = (size_t) cap * kDf2KV * 2;
    cache_.assign((size_t) d.n_layers, Cache{});
    for (int l = 0; ok && l < d.n_layers; ++l) {
        Cache& c = cache_[(size_t) l];
        c.cap = cap;
        for (int j = 0; j < 2; ++j) {
            auto a = std::make_unique<core::ElasticArray>();
            if (!a->open(ring_b, err, 1)) ok = false;
            (j ? c.v : c.k) = reinterpret_cast<uint16_t*>(a->data());
            rings_.push_back(std::move(a));
        }
    }

    meta_d_ = (int32_t*) dev(2 * 4, ok);
    ids_d_ = (int32_t*) dev(kDf2Block * 4, ok);
    conf_d_ = (float*) dev(kDf2Block * 4, ok);
    if (ok && cudaMallocHost((void**) &meta_h_, 2 * 4) != cudaSuccess) ok = false;
    if (meta_h_) pinned_.push_back(meta_h_);
    if (ok && cudaMallocHost((void**) &ids_h_, kDf2Block * 4) != cudaSuccess) ok = false;
    if (ids_h_) pinned_.push_back(ids_h_);
    if (ok && cudaMallocHost((void**) &conf_h_, kDf2Block * 4) != cudaSuccess) ok = false;
    if (conf_h_) pinned_.push_back(conf_h_);
    if (ok) {
        std::string perr;
        if (!bk::alloc_mapped_host(sizeof(bk::MappedDraftPub), (void**) &m_pub_h_, (void**) &m_pub_d_, perr)) ok = false;
    }

    if (!ok) {
        err = "out of device memory for the DFlash 2 session";
        return false;
    }
    w_ = w;
    return true;
}

int Dflash2Hook::slot_of_visit(int visit) const {
    return w_ && visit >= 0 && visit < (int) slot_.size() ? slot_[(size_t) visit] : -1;
}

void Dflash2Hook::commit(const int32_t* pos_d, int rows, void* stream, int row0) {
    if (!w_ || rows <= 0) return;
    namespace wg = bk::wgemm;
    bk::PdlScope pdl(true);
    const Dflash2Geometry& d = w_->geo;
    const auto& s = w_->shared_scr_;
    const auto mat = [](const void* p, int64_t r, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, r, scale, y, ld_y};
    };

    for (int r0 = 0; r0 < rows; r0 += kSoloCommitMax) {
        const int n = std::min(kSoloCommitMax, rows - r0);
        dflash2_pack_tap_bf16(tap_ + (size_t) (row0 + r0) * kE, (int64_t) tap_rows_ * kE, n, s.tap_bf16, stream);
        wg::Call fc;
        fc.fmt = wg::Format::Q8;
        fc.K = kDf2Targets * kE;
        fc.m[0] = mat(w_->fc_p, kE, nullptr, s.c_raw, kE);
        wg::gemm(fc, s.tap_bf16, n, s.ws, stream);
        wg::norm_pack(s.c_raw, w_->hidden_norm, d.rms_eps, kE, n, s.act_a, nullptr, stream);

        for (int l = 0; l < d.n_layers; ++l) {
            const Dflash2Layer& L = w_->layer[(size_t) l];
            const Cache& c = cache_[(size_t) l];
            wg::Call kv;
            kv.fmt = wg::Format::Nvfp4;
            kv.K = kE;
            kv.n = 2;
            kv.m[0] = mat(L.wk, kDf2KV, L.fp4_scale + 1, s.kb, kDf2KV);
            kv.m[1] = mat(L.wv, kDf2KV, L.fp4_scale + 2, s.vb, kDf2KV);
            wg::gemm(kv, s.act_a, n, s.ws, stream);

            DsCommitSegs segs;
            segs.k[0] = c.k;
            segs.v[0] = c.v;
            dspark_kv_commit_batch(s.kb, s.vb, L.k_norm, d.rms_eps, d.rope_base, pos_d + r0, n, segs, c.cap, stream);
        }
    }
}

void Dflash2Hook::commit_prompt(const int32_t* pos_d, int rows, basalt::prefill::mmq::Context& mmq,
                                const DsparkHook::PromptScratch& ps, void* stream) {
    if (!w_ || rows <= 0) return;
    if (rows <= kSoloCommitMax) {
        commit(pos_d, rows, stream);
        return;
    }
    namespace pm = basalt::prefill::mmq;
    const Dflash2Geometry& d = w_->geo;
    const auto& scr = w_->shared_scr_;
    const int64_t cap = cache_[0].cap;
    const int keep = (int) std::min<int64_t>(rows, cap);
    const int r0 = rows - keep;
    const int32_t* bounds = keep == rows ? ps.bounds : scr.ring_bounds;

    float* acc = ps.mix;
    float* tmp = ps.mix + (size_t) keep * kE;
    const size_t fc_slice_b = q8_bytes(kE, kE);
    for (int k = 0; k < kDf2Targets; ++k) {
        pm::quantize(tap(k) + (size_t) r0 * kE, nullptr, ps.xq, 8, kE, kE, keep, stream);
        pm::Product p;
        p.type = 8;
        p.w_rows = kE;
        p.w_cols = kE;
        p.expert_bytes = pm::matrix_bytes(8, kE, kE);
        p.n = 1;
        p.xq = ps.xq;
        p.bounds = bounds;
        p.ids = ps.ident;
        p.total_rows = keep;
        p.max_rows = keep;
        p.ld_dst = kE;
        p.w = static_cast<const uint8_t*>(w_->fc_q8) + (size_t) k * fc_slice_b;
        p.dst = k == 0 ? acc : tmp;
        mmq.run(p, stream);
        if (k > 0) bk::add_scaled(acc, tmp, nullptr, (int64_t) keep * kE, stream);
    }
    bk::rms_norm_rows(acc, w_->hidden_norm, keep, kE, d.rms_eps, tmp, stream);
    pm::quantize(tmp, nullptr, ps.xq, 8, kE, kE, keep, stream);

    for (int l = 0; l < d.n_layers; ++l) {
        const Dflash2Layer& L = w_->layer[(size_t) l];
        const Cache& c = cache_[(size_t) l];
        pm::Product p;
        p.type = 8;
        p.w_rows = kDf2KV;
        p.w_cols = kE;
        p.expert_bytes = pm::matrix_bytes(8, kDf2KV, kE);
        p.n = 1;
        p.xq = ps.xq;
        p.bounds = bounds;
        p.ids = ps.ident;
        p.total_rows = keep;
        p.max_rows = keep;
        p.ld_dst = kDf2KV;
        p.w = static_cast<const uint8_t*>(L.wk_q8);
        p.dst = ps.kb;
        mmq.run(p, stream);
        p.w = static_cast<const uint8_t*>(L.wv_q8);
        p.dst = ps.vb;
        mmq.run(p, stream);
        DsCommitSegs segs;
        segs.k[0] = c.k;
        segs.v[0] = c.v;
        dspark_kv_commit_batch(ps.kb, ps.vb, L.k_norm, d.rms_eps, d.rope_base, pos_d + r0, keep, segs, c.cap, stream);
    }
}

void Dflash2Hook::note(int64_t pos0, int rows) {
    if (!w_ || rows <= 0) return;
    const int64_t cap = cache_[0].cap;
    const int64_t end = pos0 + rows;
    const int64_t start = rows > cap ? end - cap : pos0;
    if (pos0 == 0 || start > hi_ || end < lo_) lo_ = start;
    else lo_ = std::max(std::min(lo_, start), end - cap);
    hi_ = end;
}

void Dflash2Hook::stage(int k, int n, void* stream) {
    bk::PdlScope pdl(true);
    const Dflash2Weights& w = *w_;
    const Dflash2Geometry& d = w.geo;
    const auto& s = w.shared_scr_;
    namespace wg = bk::wgemm;
    const auto mat = [](const void* p, int64_t rows, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, rows, scale, y, ld_y};
    };

    if (k == 0) {
        dflash2_block_inputs_batch(w.embedding, meta_d_, w.embed_norm, w.target_eps, w.mask, kDf2Block, 1, s.x, stream);
        wg::norm_pack(s.x, w.layer[0].attn_norm, d.rms_eps, kE, kDf2Block, s.act_a, s.xn, stream);
    }
    if (k > 0) {
        const Dflash2Layer& L = w.layer[(size_t) k - 1];
        const float* sc = L.fp4_scale;
        wg::pack(s.attn, kDf2Q, kDf2Q, kDf2Block, s.act_q, stream);
        wg::Call o;
        o.fmt = wg::Format::Nvfp4;
        o.K = kDf2Q;
        o.m[0] = mat(L.wo, kE, sc + 3, s.z, kE);
        wg::gemm(o, s.act_q, kDf2Block, s.ws, stream);
        dflash2_conv2_add_norm_pack(s.z, s.dyn, kDf2Dyn, L.base_a, kDf2Block, 1, s.x, L.post_norm, d.rms_eps, s.act_a,
                                    s.xn, stream);

        wg::Call cf;
        cf.fmt = wg::Format::Q8;
        cf.K = kE;
        cf.m[0] = mat(L.conv_f, kDf2Dyn, nullptr, s.dyn, kDf2Dyn);
        wg::gemm(cf, s.act_a, kDf2Block, s.ws, stream);
        dflash2_conv2_pack(s.xn, s.dyn, kDf2Dyn, L.base_f, kDf2Block, 1, s.act_a, nullptr, stream);

        wg::Call gu;
        gu.fmt = wg::Format::Nvfp4;
        gu.K = kE;
        gu.n = 2;
        gu.epi = wg::Epilogue::SwiGLU;
        gu.m[0] = mat(L.gate, d.n_ff, sc + 4, nullptr, d.n_ff);
        gu.m[1] = mat(L.up, d.n_ff, sc + 5, nullptr, d.n_ff);
        gu.act_out = s.act_h;
        wg::gemm(gu, s.act_a, kDf2Block, s.ws, stream);

        wg::Call dn;
        dn.fmt = wg::Format::Nvfp4;
        dn.K = d.n_ff;
        dn.m[0] = mat(L.down, kE, sc + 6, s.z, kE);
        wg::gemm(dn, s.act_h, kDf2Block, s.ws, stream);
        if (k < d.n_layers) {
            dflash2_conv2_add_norm_pack(s.z, s.dyn, kDf2Dyn, L.base_f, kDf2Block, 1, s.x,
                                        w.layer[(size_t) k].attn_norm, d.rms_eps, s.act_a, s.xn, stream);
        } else {
            dflash2_conv2_add(s.z, s.dyn, kDf2Dyn, L.base_f, kDf2Block, 1, s.x, stream);
        }
    }
    if (k < d.n_layers) {
        const Dflash2Layer& L = w.layer[(size_t) k];
        const Cache& c = cache_[(size_t) k];
        const float* sc = L.fp4_scale;
        wg::Call ca;
        ca.fmt = wg::Format::Q8;
        ca.K = kE;
        ca.m[0] = mat(L.conv_a, kDf2Dyn, nullptr, s.dyn, kDf2Dyn);
        wg::gemm(ca, s.act_a, kDf2Block, s.ws, stream);
        dflash2_conv2_pack(s.xn, s.dyn, kDf2Dyn, L.base_a, kDf2Block, 1, s.act_a, nullptr, stream);

        wg::Call qkv;
        qkv.fmt = wg::Format::Nvfp4;
        qkv.K = kE;
        qkv.n = 3;
        qkv.m[0] = mat(L.wq, kDf2Q, sc + 0, s.q, kDf2Q);
        qkv.m[1] = mat(L.wk, kDf2KV, sc + 1, s.kb, kDf2KV);
        qkv.m[2] = mat(L.wv, kDf2KV, sc + 2, s.vb, kDf2KV);
        wg::gemm(qkv, s.act_a, kDf2Block, s.ws, stream);

        DsBatchKv kv;
        kv.k[0] = c.k;
        kv.v[0] = c.v;
        dflash2_block_qk_prep_batch(s.q, s.kb, s.vb, L.q_norm, L.k_norm, d.rms_eps, d.rope_base, meta_d_, kDf2Block, 1,
                                    s.qr, kv, c.cap, stream);
        return;
    }

    if (s.blackwell && w.head_fp4) {
        // the head's rows (the draft vocabulary's, else every token's) screened on the FP4 tensor cores, as the batched
        // drafter screens them; dflash2_top16 rescores the best on the Q8 head
        dflash2_norm_draft_pack(s.x, w.norm, d.rms_eps, kDf2Block, 1, n, s.act_a, s.hq, s.hd, stream);
        bp::fp4_dense::quantize(s.hd, n, kE, kE, s.head_act, s.head_gs, stream);
        bp::fp4_dense::product(w.head_fp4, w.head_fp4_scale, w.head_rows, kE, s.head_act, s.head_gs, n, s.logits, w.head_rows,
                               false, stream);
    } else {
        dflash2_norm_draft_pack(s.x, w.norm, d.rms_eps, kDf2Block, 1, n, s.act_a, s.hq, nullptr, stream);
        wg::gemm(head_call(w, s.logits), s.act_a, n, s.ws, stream);
    }

    wg::Call sc_call;
    sc_call.fmt = wg::Format::Bf16;
    sc_call.K = kE;
    sc_call.m[0] = mat(w.sel_h, kDf2Rank, nullptr, s.g, kDf2Rank);
    wg::gemm(sc_call, s.act_a, n, s.ws, stream);

    dflash2_top16(s.logits, w.head, w.head_planes, s.hq, n, w.n_vocab, w.head_rows, d.logit_softcap, s.top_scr, s.cand,
                  s.tail_lse, stream, w.head_map, w.head_cols);
    dflash2_select(meta_d_, 2, s.cand, s.tail_lse, s.g, w.pred, w.succ, 1, n, d.logit_softcap, ids_d_, kDf2Block,
                   conf_d_, kDf2Block, stream, w.col_of, w.pred_all, w.succ_all);
    if (m_pub_d_ == nullptr || n > bk::kPipeMaxT) {
        cudaMemcpyAsync(ids_h_, ids_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
        cudaMemcpyAsync(conf_h_, conf_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
    }
}

bool Dflash2Hook::stage_graph(int k, int n, void* stream) {
    cudaGraphExec_t& g = k < w_->geo.n_layers ? g_stage_[k] : g_head_[n];
    const cudaStream_t st = (cudaStream_t) stream;
    if (!g) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        stage(k, n, stream);
        const cudaError_t ce = cudaStreamEndCapture(st, &graph);
        const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&g, graph, 0) : ce;
        if (graph) cudaGraphDestroy(graph);
        if (ci != cudaSuccess) {
            (void) cudaGetLastError();
            g = nullptr;
            basalt::log::warn("basalt inkling2", "dflash2: block graph failed (%s); running without graphs",
                              cudaGetErrorString(ci));
            return false;
        }
    }
    return cudaGraphLaunch(g, st) == cudaSuccess;
}

model::Result Dflash2Hook::draft_begin(int32_t anchor, int64_t pos, int n, void* stream) {
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    pending_ = 0;
    pub_used_ = false;
    draft_stream_ = nullptr;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    n = std::min(n, kDf2Drafts);
    if (n < 1 || pos < 1 || pos - 1 >= hi_ || pos - 1 < lo_ || pos + kDf2Block > backed_cells()) return {};

    const Dflash2Geometry& d = w_->geo;
    const auto& s = w_->shared_scr_;
    meta_h_[0] = anchor;
    meta_h_[1] = (int32_t) pos;
    cudaMemcpyAsync(meta_d_, meta_h_, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, (cudaStream_t) stream);
    if (!stream) graphs_ = false;
    try {
        for (int k = 0; k <= d.n_layers; ++k) {
            if (k > 0) {
                const Cache& c = cache_[(size_t) k - 1];
                int64_t win = d.window;
                bool block_win = false;
                window_range(d, pos, lo_, win, block_win);
                // the ring's cells set the splits, so a block rounds alike at any depth and in any batch
                const bk::GqaWindowSeg seg = {c.k, c.v, pos, kDf2Block, pos + kDf2Block, win, c.cap, block_win};
                bk::gqa_window_attn_segs(s.qr, kDf2Heads, kDf2KvHeads, kDf2HeadDim, &seg, 1, s.att_scr, s.att_cells,
                                         s.attn, stream, true);
            }
            if (!graphs_ || !stage_graph(k, n, stream)) {
                graphs_ = false;
                stage(k, n, stream);
            }
        }
        if (m_pub_d_ != nullptr && n <= bk::kPipeMaxT) {
            bk::GpuDraftPubArgs pa{};
            pa.n_segs = 1;
            if (++pub_epoch_ == 0) ++pub_epoch_;
            pa.epoch = pub_epoch_;
            pa.d_tokens[0] = ids_d_;
            pa.d_conf[0] = conf_d_;
            pa.n_draft[0] = n;
            pa.static_anchor[0] = anchor;
            pa.static_pos[0] = pos;
            bk::gpu_publish_draft_tokens(pa, m_pub_d_, stream);
            if (stream != nullptr) (void) cudaStreamQuery((cudaStream_t) stream);
            pub_used_ = true;
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + e.what()};
    }
    pending_ = n;
    draft_stream_ = stream;
    return {};
}

model::Result Dflash2Hook::draft_end(int32_t* ids, float* conf, int max_n, int& n, void* stream) {
    n = 0;
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    if (pending_ == 0) return {};
    if (batch_owner_ != nullptr) {
        Dflash2Batch* owner = batch_owner_;
        const int slot = batch_slot_, pend = pending_;
        batch_owner_ = nullptr;
        batch_slot_ = -1;
        pending_ = 0;
        draft_stream_ = nullptr;
        return owner->take(slot, pend, ids, conf, max_n, n);
    }
    const int pend = pending_;
    pending_ = 0;
    void* sync_st = draft_stream_ ? draft_stream_ : stream;
    draft_stream_ = nullptr;
    const bool use_pub = pub_used_;
    pub_used_ = false;
    if (use_pub && m_pub_h_ != nullptr) {
        static const bool san = std::getenv("NV_SANITIZER_INJECTION_TRANSPORT_TYPE") != nullptr;
        if (san && sync_st != nullptr) {
            if (cudaStreamSynchronize((cudaStream_t) sync_st) != cudaSuccess)
                return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError())};
        } else {
            const uint32_t want = pub_epoch_;
            volatile uint32_t* const ep = &m_pub_h_->done_epoch;
            uint32_t spins = 0;
            const auto wt0 = std::chrono::steady_clock::now();
            while (__atomic_load_n(ep, __ATOMIC_ACQUIRE) != want) {
                basalt::platform::cpu_relax();
                if ((++spins & 1023u) == 0) {
                    if (sync_st != nullptr) {
                        const cudaError_t q = cudaStreamQuery((cudaStream_t) sync_st);
                        if (q != cudaErrorNotReady && q != cudaSuccess) break;
                    }
                    if (std::chrono::steady_clock::now() - wt0 > std::chrono::seconds(20)) break;
                }
            }
            if (__atomic_load_n(ep, __ATOMIC_ACQUIRE) != want && sync_st != nullptr) {
                if (cudaStreamSynchronize((cudaStream_t) sync_st) != cudaSuccess)
                    return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError())};
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const int lim = std::min(pend, max_n);
        for (int i = 0; i < lim && m_pub_h_->tokens[i] >= 0 && m_pub_h_->tokens[i] < w_->n_vocab; ++i) {
            ids[i] = m_pub_h_->tokens[i];
            conf[i] = m_pub_h_->conf[i];
            ++n;
        }
        return {};
    }
    if (cudaStreamSynchronize((cudaStream_t) sync_st) != cudaSuccess)
        return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError())};
    const int lim = std::min(pend, max_n);
    // the drafts end at the first id that is no token
    for (int i = 0; i < lim && ids_h_[i] >= 0 && ids_h_[i] < w_->n_vocab; ++i) {
        ids[i] = ids_h_[i];
        conf[i] = conf_h_[i];
        ++n;
    }
    return {};
}

bool Dflash2Hook::draft_cond_from_accept(int n, int64_t cur_pos, int64_t max_next_pos,
                                         const bk::GpuAcceptOut& acc, const uint32_t* host_yield_d,
                                         void* stream, std::string& err) {
    (void) host_yield_d;
    cond_active_ = false;
    cond_max_draft_ = 0;
    pending_ = 0;
    pub_used_ = false;
    draft_stream_ = nullptr;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    n = std::min(n, kDf2Drafts);
    if (!w_ || m_pub_d_ == nullptr || stream == nullptr || n < 1 || n > bk::kPipeMaxT ||
        cur_pos < 0 || max_next_pos - 1 >= hi_ || max_next_pos + kDf2Block > backed_cells() ||
        acc.d_next_anchor == nullptr || acc.d_next_pos == nullptr) {
        return false;
    }
    const Dflash2Geometry& d = w_->geo;
    if (lo_ > 0 && cur_pos + 1 - lo_ < (int64_t) d.window - 1) return false;
    if (lo_ > 0 && max_next_pos - 1 < lo_) return false;
    const auto& s = w_->shared_scr_;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    cudaGraphExec_t exec = nullptr;
    for (const CondGraph& g : cond_graphs_) {
        if (g.n == n && g.d_next_anchor == acc.d_next_anchor && g.d_next_pos == acc.d_next_pos) {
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
            try {
                bk::gpu_prepare_dflash2_meta(acc.d_next_anchor, acc.d_next_pos, kDf2Block, meta_d_, false, cap_st);
                for (int k = 0; k <= d.n_layers; ++k) {
                    if (k > 0) {
                        const Cache& c = cache_[(size_t) k - 1];
                        bk::GqaWindowSeg seg{};
                        seg.k_cache = c.k;
                        seg.v_cache = c.v;
                        seg.pos0 = 0;
                        seg.T = kDf2Block;
                        seg.hi = kDf2Block;
                        seg.window = d.window;
                        seg.cap = c.cap;
                        seg.causal = false;
                        seg.block = false;
                        seg.min_pos = 0;
                        seg.pos_dev = meta_d_ + 1;
                        bk::gqa_window_attn_segs(s.qr, kDf2Heads, kDf2KvHeads, kDf2HeadDim, &seg, 1, s.att_scr,
                                                 s.att_cells, s.attn, cap_st, true);
                    }
                    stage(k, n, cap_st);
                }
            } catch (const std::exception& ex) {
                err = std::string("inkling2: dflash2 overlap capture: ") + ex.what();
                ok = false;
            }
            if (cudaStreamEndCapture(cap_st, &graph) != cudaSuccess || graph == nullptr) ok = false;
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
            return false;
        }
        cond_graphs_.push_back({n, acc.d_next_anchor, acc.d_next_pos, exec});
    }
    if (cudaGraphLaunch(exec, st) != cudaSuccess) {
        err = std::string("inkling2: dflash2 overlap launch: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    bk::GpuDraftPubArgs pa{};
    pa.n_segs = 1;
    if (++pub_epoch_ == 0) ++pub_epoch_;
    pa.epoch = pub_epoch_;
    pa.d_tokens[0] = ids_d_;
    pa.d_conf[0] = conf_d_;
    pa.n_draft[0] = n;
    pa.d_anchor = acc.d_next_anchor;
    pa.d_pos = acc.d_next_pos;
    pa.d_ran = nullptr;
    bk::gpu_publish_draft_tokens(pa, m_pub_d_, st);
    (void) cudaStreamQuery(st);
    pub_used_ = true;
    cond_active_ = true;
    cond_max_draft_ = n;
    draft_stream_ = stream;
    return true;
}

int Dflash2Hook::take_cond(void* stream, int32_t* ids, float* conf, int max_n, bool& ran_out) {
    ran_out = false;
    cond_active_ = false;
    pending_ = 0;
    const int cap_n = std::min(cond_max_draft_, max_n);
    cond_max_draft_ = 0;
    void* sync_st = draft_stream_ ? draft_stream_ : stream;
    draft_stream_ = nullptr;
    const bool use_pub = pub_used_;
    pub_used_ = false;
    if (!w_ || !use_pub || m_pub_h_ == nullptr) return 0;
    static const bool san = std::getenv("NV_SANITIZER_INJECTION_TRANSPORT_TYPE") != nullptr;
    if (san && sync_st != nullptr) {
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(sync_st));
    } else {
        const uint32_t want = pub_epoch_;
        volatile uint32_t* const ep = &m_pub_h_->done_epoch;
        uint32_t spins = 0;
        const auto wt0 = std::chrono::steady_clock::now();
        while (__atomic_load_n(ep, __ATOMIC_ACQUIRE) != want) {
            basalt::platform::cpu_relax();
            if ((++spins & 1023u) == 0) {
                if (sync_st != nullptr) {
                    const cudaError_t q = cudaStreamQuery(static_cast<cudaStream_t>(sync_st));
                    if (q != cudaErrorNotReady && q != cudaSuccess) break;
                }
                if (std::chrono::steady_clock::now() - wt0 > std::chrono::seconds(20)) break;
            }
        }
        if (__atomic_load_n(ep, __ATOMIC_ACQUIRE) != want && sync_st != nullptr) {
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(sync_st));
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    pub_anchor_ = m_pub_h_->anchor[0];
    pub_pos_ = m_pub_h_->pos[0];
    const int avail = std::min({(int) m_pub_h_->n_draft[0], cap_n, max_n});
    if (avail <= 0) return 0;
    ran_out = true;
    int got = 0;
    for (int i = 0; i < avail && m_pub_h_->tokens[i] >= 0 && m_pub_h_->tokens[i] < w_->n_vocab; ++i) {
        ids[i] = m_pub_h_->tokens[i];
        conf[i] = m_pub_h_->conf[i];
        ++got;
    }
    return got;
}

void Dflash2Hook::drain_cond(void* stream) {
    if (!cond_active_ && !pub_used_) return;
    cond_active_ = false;
    cond_max_draft_ = 0;
    void* sync_st = draft_stream_ ? draft_stream_ : stream;
    draft_stream_ = nullptr;
    const bool use_pub = pub_used_;
    pub_used_ = false;
    if (use_pub && sync_st != nullptr) (void) cudaStreamSynchronize(static_cast<cudaStream_t>(sync_st));
}

void Dflash2Hook::count_cells() {
    cells_ = ring_;
    for (const auto& a : rings_) cells_ = std::min<int64_t>(cells_, (int64_t) (a->backed() / (kDf2KV * 2)));
}

uint64_t Dflash2Hook::grow_bytes(int64_t positions) const {
    uint64_t n = 0;
    for (const auto& a : rings_) n += a->growth((uint64_t) ring_cells_for(positions) * kDf2KV * 2);
    return n;
}

bool Dflash2Hook::ensure(int64_t positions, std::string& err) {
    if (ring_cells_for(positions) <= cells_) return true;
    const uint64_t bytes = (uint64_t) ring_cells_for(positions) * kDf2KV * 2;
    for (const auto& a : rings_)
        if (!a->ensure(bytes, 0, err)) {
            err = "the drafter's rings cannot grow to " + std::to_string(positions) + " positions: " + err;
            count_cells();
            return false;
        }
    count_cells();
    return true;
}

void Dflash2Hook::trim(int64_t positions) {
    const uint64_t keep = (uint64_t) ring_cells_for(std::max<int64_t>(positions, 1)) * kDf2KV * 2;
    for (const auto& a : rings_) a->trim(keep);
    count_cells();
}

uint64_t Dflash2Hook::backing_bytes() const {
    uint64_t n = 0;
    for (const auto& a : rings_) n += a->backed();
    return n;
}

bool Dflash2Hook::out_of_memory() const {
    for (const auto& a : rings_)
        if (a->out_of_memory()) return true;
    return false;
}

bool Dflash2Hook::usable() const {
    for (const auto& a : rings_)
        if (!a->usable()) return false;
    return true;
}

size_t Dflash2Hook::running_bytes() const {
    if (!w_) return 0;
    size_t n = kRunHeadBytes;
    for (const Cache& c : cache_) n += 2 * (size_t) c.cap * kDf2KV * 2;
    return n;
}

// All 5 DFlash 2 layers are sliding-window rings (cell p at p % cap) with intra-block 2-tap convolutions, so
// RunningState carries both the GPU KV rings and the valid context span below `pos` (as dense::Session does).
void Dflash2Hook::running_state(int64_t pos, bool save, core::RunningState& st) const {
    if (!w_) return;
    if (save) {
        const int64_t W = std::min<int64_t>(w_->geo.window, cache_[0].cap);
        const int64_t valid = (pos >= lo_ && pos <= hi_)
                                  ? std::clamp<int64_t>(pos - lo_, 0, std::min<int64_t>(W, pos))
                                  : 0;
        const int64_t h[2] = {pos, valid};
        st.head.insert(st.head.end(), reinterpret_cast<const uint8_t*>(h),
                       reinterpret_cast<const uint8_t*>(h) + sizeof(h));
    } else {
        st.head.insert(st.head.end(), kRunHeadBytes, 0);
    }
    // the cells positions up to pos + a block sit in (the ring's first ones until it wraps): backed while the session
    // holds pos
    const size_t cells = (size_t) ring_cells_for(pos);
    for (const Cache& c : cache_) {
        st.regions.push_back({c.k, cells * kDf2KV * 2});
        st.regions.push_back({c.v, cells * kDf2KV * 2});
    }
}

bool Dflash2Hook::running_restored(int64_t pos, const uint8_t* head) {
    if (!w_) return true;
    pending_ = 0;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    if (!head) {
        lo_ = hi_ = pos;
        return false;
    }
    int64_t h[2] = {};
    std::memcpy(h, head, sizeof(h));
    const int64_t W = std::min<int64_t>(w_->geo.window, cache_[0].cap);
    if (h[0] != pos || h[1] < 0 || h[1] > W || h[1] > pos) {
        lo_ = hi_ = pos;
        return false;
    }
    lo_ = pos - h[1];
    hi_ = pos;
    return true;
}

// DFlash 2 has no full-attention layers: its 5 sliding-window rings travel in RunningState (`state_a`).
bool Dflash2Hook::save_cells(int64_t positions, void* stream) const {
    if (!w_) return true;
    if (positions < 0 || positions > backed_cells()) return false;
    return !stream || cudaStreamSynchronize((cudaStream_t) stream) == cudaSuccess;
}

bool Dflash2Hook::restore_cells(size_t kv_size, size_t at, int64_t positions, void* stream) {
    if (!w_) return true;
    if (positions < 0 || positions > backed_cells() || at != kv_size) return false;
    if (stream && cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) return false;
    pending_ = 0;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    lo_ = hi_ = positions;   // empty until running_restored mounts the matching ring window
    return true;
}

// ---- multi-session batched DFlash 2 commit & draft -------------------------------------------------------------------

Dflash2Batch::~Dflash2Batch() {
    for (BatchGraphEntry& e : bgraphs_) {
        for (cudaGraphExec_t g : e.pre)
            if (g) cudaGraphExecDestroy(g);
        for (cudaGraphExec_t g : e.post)
            if (g) cudaGraphExecDestroy(g);
        if (e.head) cudaGraphExecDestroy(e.head);
    }
    bk::free_mapped_host(m_pub_h_);
    m_pub_h_ = m_pub_d_ = nullptr;
    for (void* p : allocs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* Dflash2Batch::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    cudaMemset(p, 0, std::max<size_t>(bytes, 16));
    allocs_.push_back(p);
    return p;
}

bool Dflash2Batch::init(const Dflash2Weights* w, int max_sessions, int max_rows, int tap_rows, float* tap, std::string& err) {
    if (!w || max_sessions <= 1) return true;
    namespace wg = bk::wgemm;
    const Dflash2Geometry& d = w->geo;
    const size_t E = kE, ff = (size_t) d.n_ff;
    const int S_all = std::min(max_sessions, (int) bk::kWindowSegsMax);
    const int CR = S_all * kDf2Block;      // block rows of a pass
    const int CD = S_all * kHeadDrafts;    // draft rows of a head pass
    const int CG = (std::max(CR, max_rows) + wg::kRows - 1) / wg::kRows;   // row groups of the widest product
    bool ok = true;
    auto f = [&](size_t n) { return (float*) dev(n * 4, ok); };

    max_sessions_ = S_all;
    max_rows_ = max_rows;
    tap_rows_ = std::max(tap_rows, kSlice);
    tap_ = tap;
    int dev_id = 0, cc_major = 0;
    blackwell_ = cudaGetDevice(&dev_id) == cudaSuccess &&
                 cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev_id) == cudaSuccess &&
                 cc_major == 12;

    const int CM = std::max(max_rows, wg::kRows);   // commit rows
    c_tap_bf16_ = dev((size_t) CM * kDf2Targets * E * sizeof(uint16_t), ok);
    c_raw_ = f((size_t) CM * E);
    c_act_ = dev((size_t) CM * E * sizeof(uint16_t), ok);
    c_kb_ = f((size_t) max_rows * kDf2KV);
    c_vb_ = f((size_t) max_rows * kDf2KV);

    x_ = f((size_t) CR * E);
    xn_ = f((size_t) CR * E);
    z_ = f((size_t) CR * E);
    dyn_ = f((size_t) CR * kDf2Dyn);
    q_ = f((size_t) CR * kDf2Q);
    kb_ = f((size_t) CR * kDf2KV);
    vb_ = f((size_t) CR * kDf2KV);
    qr_ = f((size_t) CR * kDf2Q);
    attn_ = f((size_t) CR * kDf2Q);
    act_a_ = dev((size_t) CR * E * sizeof(uint16_t), ok);
    act_h_ = dev((size_t) CR * ff * sizeof(uint16_t), ok);
    if (blackwell_) {
        a4_ = dev(bp::fp4_dense::act_bytes(CR, (int64_t) std::max<size_t>({E, (size_t) kDf2Q, ff})), ok);
        gs4_ = f((size_t) CR);
        amax4_ = f((size_t) CR);
    } else {
        act_q_ = dev((size_t) CR * kDf2Q * sizeof(uint16_t), ok);
    }
    {
        size_t pf = 0, tk = 0;
        ws_need(d, w->head_rows, w->head_fp4 != nullptr, pf, tk);
        pf *= (size_t) CG;
        tk *= (size_t) CG;
        ws_.partial = f(std::max<size_t>(pf, 1));
        ws_.tickets = (int32_t*) dev(std::max<size_t>(tk, 1) * 4, ok);
        ws_.partial_floats = pf;
        ws_.tickets_n = tk;
    }
    att_cells_ = ring_cells(d);
    att_scr_ = f(bk::gqa_decode_scratch_floats(att_cells_, CR, kDf2Heads, kDf2HeadDim));

    logits_ = f((size_t) CD * (size_t) w->head_rows);
    if (blackwell_) {
        hd_ = f((size_t) CD * E);
        head_gs_ = f((size_t) CD);
        head_act_ = dev(bp::fp4_dense::act_bytes(CD, kE), ok);
    }
    g_ = f((size_t) CD * kDf2Rank);
    tail_lse_ = f((size_t) CD * 2);
    hq_ = dev(bk::native_q8_1_bytes(kE, CD), ok);
    top_scr_ = dev(dflash2_top16_scratch_bytes(CD, w->head_cols), ok);
    cand_ = (int32_t*) dev((size_t) CD * 2 * kDf2TopK * 4, ok);

    meta_d_ = (int32_t*) dev((size_t) S_all * 2 * 4, ok);
    ids_d_ = (int32_t*) dev((size_t) S_all * kDf2Block * 4, ok);
    conf_d_ = f((size_t) S_all * kDf2Block);
    if (ok && cudaMallocHost((void**) &meta_h_, (size_t) S_all * 2 * 4) != cudaSuccess) ok = false;
    if (meta_h_) pinned_.push_back(meta_h_);
    if (ok && cudaMallocHost((void**) &ids_h_, (size_t) S_all * kDf2Block * 4) != cudaSuccess) ok = false;
    if (ids_h_) pinned_.push_back(ids_h_);
    if (ok && cudaMallocHost((void**) &conf_h_, (size_t) S_all * kDf2Block * 4) != cudaSuccess) ok = false;
    if (conf_h_) pinned_.push_back(conf_h_);
    if (ok) {
        std::string perr;
        if (!bk::alloc_mapped_host(sizeof(bk::MappedDraftPub), (void**) &m_pub_h_, (void**) &m_pub_d_, perr)) ok = false;
    }

    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the batched DFlash 2 drafter";
        return false;
    }
    w_ = w;
    return true;
}

void Dflash2Batch::commit(Dflash2Hook* const* hooks, int n_seg, const bk::WindowSegs* at_d, const int32_t* pos_d,
                          int rows, void* stream) {
    if (!w_ || rows <= 0 || n_seg <= 0) return;
    namespace wg = bk::wgemm;
    bk::PdlScope pdl(true);
    const Dflash2Geometry& d = w_->geo;
    const auto mat = [](const void* p, int64_t r, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, r, scale, y, ld_y};
    };

    dflash2_pack_tap_bf16(tap_, (int64_t) tap_rows_ * kE, rows, c_tap_bf16_, stream);
    wg::Call fc;
    fc.fmt = wg::Format::Q8;
    fc.K = kDf2Targets * kE;
    fc.m[0] = mat(w_->fc_p, kE, nullptr, c_raw_, kE);
    wg::gemm(fc, c_tap_bf16_, rows, ws_, stream);
    wg::norm_pack(c_raw_, w_->hidden_norm, d.rms_eps, kE, rows, c_act_, nullptr, stream);

    DsCommitSegs segs;
    segs.at_d = at_d;
    const int64_t cap = hooks[0]->cache_[0].cap;
    for (int l = 0; l < d.n_layers; ++l) {
        const Dflash2Layer& L = w_->layer[(size_t) l];
        for (int i = 0; i < n_seg; ++i) {
            segs.k[i] = hooks[i]->cache_[(size_t) l].k;
            segs.v[i] = hooks[i]->cache_[(size_t) l].v;
        }
        wg::Call kv;
        kv.fmt = wg::Format::Nvfp4;
        kv.K = kE;
        kv.n = 2;
        kv.m[0] = mat(L.wk, kDf2KV, L.fp4_scale + 1, c_kb_, kDf2KV);
        kv.m[1] = mat(L.wv, kDf2KV, L.fp4_scale + 2, c_vb_, kDf2KV);
        wg::gemm(kv, c_act_, rows, ws_, stream);
        dspark_kv_commit_batch(c_kb_, c_vb_, L.k_norm, d.rms_eps, d.rope_base, pos_d, rows, segs, cap, stream);
    }
}

model::Result Dflash2Batch::draft(Dflash2Hook* const* hooks, const int32_t* anchors, const int64_t* pos, const int* n,
                                  int count, void* stream) {
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    if (count <= 0) return {};
    if (count > max_sessions_) {
        for (int i = 0; i < count; ++i)
            if (model::Result r = hooks[i]->draft_begin(anchors[i], pos[i], n[i], stream); !r.ok()) return r;
        return {};
    }

    Dflash2Hook* act[bk::kWindowSegsMax] = {};
    int act_n[bk::kWindowSegsMax] = {};
    int64_t act_pos[bk::kWindowSegsMax] = {};
    int B = 0;
    for (int i = 0; i < count; ++i) {
        Dflash2Hook& hk = *hooks[i];
        hk.pending_ = 0;
        hk.batch_owner_ = nullptr;
        hk.batch_slot_ = -1;
        const int ni = std::min(n[i], kDf2Drafts);
        const int64_t pi = pos[i];
        if (ni < 1 || pi < 1 || pi - 1 >= hk.hi_ || pi - 1 < hk.lo_ || pi + kDf2Block > hk.backed_cells()) continue;
        meta_h_[2 * B] = anchors[i];
        meta_h_[2 * B + 1] = (int32_t) pi;
        act[B] = &hk;
        act_n[B] = ni;
        act_pos[B] = pi;
        ++B;
    }
    if (B == 0) return {};
    if (B == 1) return act[0]->draft_begin(meta_h_[0], act_pos[0], act_n[0], stream);

    const Dflash2Weights& w = *w_;
    const Dflash2Geometry& d = w.geo;
    const cudaStream_t st = (cudaStream_t) stream;
    if (st == nullptr) bgraphs_on_ = false;
    pub_used_ = false;
    cudaMemcpyAsync(meta_d_, meta_h_, (size_t) B * 2 * sizeof(int32_t), cudaMemcpyHostToDevice, st);

    namespace wg = bk::wgemm;
    const auto mat = [](const void* p, int64_t rows, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, rows, scale, y, ld_y};
    };

    try {
        int n_max = 1;
        for (int b = 0; b < B; ++b) n_max = std::max(n_max, act_n[b]);
        const int blk = n_max + 1;
        const int R = B * blk;

        auto run_pre = [&](int l) {
            bk::PdlScope pdl(true);
            const Dflash2Layer& L = w.layer[(size_t) l];
            const float* sc = L.fp4_scale;
            if (l == 0) {
                dflash2_block_inputs_batch(w.embedding, meta_d_, w.embed_norm, w.target_eps, w.mask, blk, B, x_, st);
                wg::norm_pack(x_, w.layer[0].attn_norm, d.rms_eps, kE, R, act_a_, xn_, st);
            }
            wg::Call ca;
            ca.fmt = wg::Format::Q8;
            ca.K = kE;
            ca.m[0] = mat(L.conv_a, kDf2Dyn, nullptr, dyn_, kDf2Dyn);
            wg::gemm(ca, act_a_, R, ws_, st);
            dflash2_conv2_pack(xn_, dyn_, kDf2Dyn, L.base_a, blk, B, act_a_, z_, st);

            if (blackwell_) {
                bp::fp4_dense::quantize(z_, R, kE, kE, a4_, gs4_, st);
                bp::fp4_dense::product(L.wq, sc + 0, kDf2Q, kE, a4_, gs4_, R, q_, kDf2Q, false, st);
                bp::fp4_dense::product(L.wk, sc + 1, kDf2KV, kE, a4_, gs4_, R, kb_, kDf2KV, false, st);
                bp::fp4_dense::product(L.wv, sc + 2, kDf2KV, kE, a4_, gs4_, R, vb_, kDf2KV, false, st);
            } else {
                wg::Call qkv;
                qkv.fmt = wg::Format::Nvfp4;
                qkv.K = kE;
                qkv.n = 3;
                qkv.m[0] = mat(L.wq, kDf2Q, sc + 0, q_, kDf2Q);
                qkv.m[1] = mat(L.wk, kDf2KV, sc + 1, kb_, kDf2KV);
                qkv.m[2] = mat(L.wv, kDf2KV, sc + 2, vb_, kDf2KV);
                wg::gemm(qkv, act_a_, R, ws_, st);
            }

            DsBatchKv kv;
            const int64_t cap = act[0]->cache_[(size_t) l].cap;
            for (int c = 0; c < B; ++c) {
                kv.k[c] = act[c]->cache_[(size_t) l].k;
                kv.v[c] = act[c]->cache_[(size_t) l].v;
            }
            dflash2_block_qk_prep_batch(q_, kb_, vb_, L.q_norm, L.k_norm, d.rms_eps, d.rope_base, meta_d_, blk, B, qr_, kv,
                                        cap, st);
        };

        auto run_post = [&](int l) {
            bk::PdlScope pdl(true);
            const Dflash2Layer& L = w.layer[(size_t) l];
            const float* sc = L.fp4_scale;
            if (blackwell_) {
                bp::fp4_dense::quantize(attn_, R, kDf2Q, kDf2Q, a4_, gs4_, st);
                bp::fp4_dense::product(L.wo, sc + 3, kE, kDf2Q, a4_, gs4_, R, z_, kE, false, st);
            } else {
                wg::pack(attn_, kDf2Q, kDf2Q, R, act_q_, st);
                wg::Call o;
                o.fmt = wg::Format::Nvfp4;
                o.K = kDf2Q;
                o.m[0] = mat(L.wo, kE, sc + 3, z_, kE);
                wg::gemm(o, act_q_, R, ws_, st);
            }
            dflash2_conv2_add_norm_pack(z_, dyn_, kDf2Dyn, L.base_a, blk, B, x_, L.post_norm, d.rms_eps, act_a_, xn_, st);

            wg::Call cf;
            cf.fmt = wg::Format::Q8;
            cf.K = kE;
            cf.m[0] = mat(L.conv_f, kDf2Dyn, nullptr, dyn_, kDf2Dyn);
            wg::gemm(cf, act_a_, R, ws_, st);
            dflash2_conv2_pack(xn_, dyn_, kDf2Dyn, L.base_f, blk, B, act_a_, z_, st);

            if (blackwell_) {
                bp::fp4_dense::quantize(z_, R, kE, kE, a4_, gs4_, st);
                bp::fp4_dense::swiglu(L.gate, L.up, sc + 4, sc + 5, d.n_ff, kE, a4_, gs4_, R, (uint16_t*) act_h_, d.n_ff, st, amax4_);
                bp::fp4_dense::quantize_amax((const uint16_t*) act_h_, amax4_, R, d.n_ff, d.n_ff, a4_, gs4_, st);
                bp::fp4_dense::product(L.down, sc + 6, kE, d.n_ff, a4_, gs4_, R, z_, kE, false, st);
            } else {
                wg::Call gu;
                gu.fmt = wg::Format::Nvfp4;
                gu.K = kE;
                gu.n = 2;
                gu.epi = wg::Epilogue::SwiGLU;
                gu.m[0] = mat(L.gate, d.n_ff, sc + 4, nullptr, d.n_ff);
                gu.m[1] = mat(L.up, d.n_ff, sc + 5, nullptr, d.n_ff);
                gu.act_out = act_h_;
                wg::gemm(gu, act_a_, R, ws_, st);

                wg::Call dn;
                dn.fmt = wg::Format::Nvfp4;
                dn.K = d.n_ff;
                dn.m[0] = mat(L.down, kE, sc + 6, z_, kE);
                wg::gemm(dn, act_h_, R, ws_, st);
            }
            if (l + 1 < d.n_layers) {
                dflash2_conv2_add_norm_pack(z_, dyn_, kDf2Dyn, L.base_f, blk, B, x_, w.layer[(size_t) l + 1].attn_norm,
                                            d.rms_eps, act_a_, xn_, st);
            } else {
                dflash2_conv2_add(z_, dyn_, kDf2Dyn, L.base_f, blk, B, x_, st);
            }
        };

        auto run_head = [&]() {
            bk::PdlScope pdl(true);
            const int head_slots = max_sessions_ * kHeadDrafts / n_max;
            for (int s0 = 0; s0 < B; s0 += head_slots) {
                const int cn = std::min(head_slots, B - s0);
                const int D_rows = cn * n_max;
                if (blackwell_ && w.head_fp4) {
                    dflash2_norm_draft_pack(x_ + (size_t) s0 * blk * kE, w.norm, d.rms_eps, blk, cn, n_max, act_a_, hq_, hd_, st);
                    bp::fp4_dense::quantize(hd_, D_rows, kE, kE, head_act_, head_gs_, st);
                    bp::fp4_dense::product(w.head_fp4, w.head_fp4_scale, w.head_rows, kE, head_act_, head_gs_, D_rows, logits_,
                                           w.head_rows, false, st);
                } else {
                    dflash2_norm_draft_pack(x_ + (size_t) s0 * blk * kE, w.norm, d.rms_eps, blk, cn, n_max, act_a_, hq_, nullptr, st);
                    wg::gemm(head_call(w, logits_), act_a_, D_rows, ws_, st);
                }

                wg::Call sc_call;
                sc_call.fmt = wg::Format::Bf16;
                sc_call.K = kE;
                sc_call.m[0] = mat(w.sel_h, kDf2Rank, nullptr, g_, kDf2Rank);
                wg::gemm(sc_call, act_a_, D_rows, ws_, st);

                dflash2_top16(logits_, w.head, w.head_planes, hq_, D_rows, w.n_vocab, w.head_rows, d.logit_softcap, top_scr_, cand_,
                              tail_lse_, st, w.head_map, w.head_cols);
                dflash2_select(meta_d_ + 2 * s0, 2, cand_, tail_lse_, g_, w.pred, w.succ, cn, n_max, d.logit_softcap,
                               ids_d_ + (size_t) s0 * kDf2Block, kDf2Block, conf_d_ + (size_t) s0 * kDf2Block, kDf2Block, st,
                               w.col_of, w.pred_all, w.succ_all);
            }
        };

        BatchGraphEntry* ge = nullptr;
        const bool cap_allowed = bgraphs_on_ && st != nullptr && !model::batch_capture_held().load(std::memory_order_relaxed);
        if (cap_allowed) {
            std::vector<uint64_t> key;
            key.reserve((size_t) B + 2);
            key.push_back((uint64_t) B);
            key.push_back((uint64_t) n_max);
            for (int c = 0; c < B; ++c) key.push_back((uint64_t) (uintptr_t) act[c]);
            for (BatchGraphEntry& e : bgraphs_) {
                if (e.key == key) { ge = &e; break; }
            }
            if (ge == nullptr) {
                // a new set of sessions' graphs take free VRAM while the card keeps what the model holds back (and one more
                // set's graphs); below that the least recently used set gives its graphs up and this set takes its place
                bool short_room = false;
                if (graph_keep_ && !bgraphs_.empty()) {
                    size_t free_b = 0, total_b = 0;
                    short_room = cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < graph_keep_() + bgraph_bytes_;
                    (void) cudaGetLastError();
                }
                if (short_room) {
                    (void) cudaStreamSynchronize(st);
                    auto victim = std::min_element(bgraphs_.begin(), bgraphs_.end(),
                                                   [](const BatchGraphEntry& a, const BatchGraphEntry& b) { return a.last_use < b.last_use; });
                    for (cudaGraphExec_t g : victim->pre)
                        if (g) cudaGraphExecDestroy(g);
                    for (cudaGraphExec_t g : victim->post)
                        if (g) cudaGraphExecDestroy(g);
                    if (victim->head) cudaGraphExecDestroy(victim->head);
                    *victim = BatchGraphEntry{};
                    victim->key = std::move(key);
                    ge = &*victim;
                } else {
                    bgraphs_.emplace_back();
                    bgraphs_.back().key = std::move(key);
                    ge = &bgraphs_.back();
                }
            }
            ge->last_use = ++bgraph_tick_;
        }

        auto exec_or_capture = [&](cudaGraphExec_t& gx, auto&& fn) {
            if (!cap_allowed || ge == nullptr || !bgraphs_on_) { fn(); return; }
            if (gx == nullptr) {
                size_t free0 = 0, free1 = 0, total_b = 0;
                if (cudaMemGetInfo(&free0, &total_b) != cudaSuccess) (void) cudaGetLastError();
                cudaGraph_t graph = nullptr;
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                    (void) cudaGetLastError();
                    bgraphs_on_ = false;
                    fn();
                    return;
                }
                fn();
                const cudaError_t ce = cudaStreamEndCapture(st, &graph);
                const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&gx, graph, 0) : ce;
                if (graph) cudaGraphDestroy(graph);
                if (ci != cudaSuccess) {
                    (void) cudaGetLastError();
                    gx = nullptr;
                    bgraphs_on_ = false;
                    basalt::log::warn("basalt inkling2", "dflash2: batch draft graph failed (%s); running without graphs",
                                      cudaGetErrorString(ci));
                    return;
                }
                if (cudaMemGetInfo(&free1, &total_b) != cudaSuccess) (void) cudaGetLastError();
                if (ge != nullptr && free0 > free1) {
                    ge->bytes += free0 - free1;
                    bgraph_bytes_ = std::max(bgraph_bytes_, ge->bytes);
                }
            }
            if (cudaGraphLaunch(gx, st) != cudaSuccess) {
                (void) cudaGetLastError();
                bgraphs_on_ = false;
                fn();
            }
        };

        for (int l = 0; l < d.n_layers; ++l) {
            cudaGraphExec_t dummy_pre = nullptr, dummy_post = nullptr;
            exec_or_capture(ge ? ge->pre[l] : dummy_pre, [&] { run_pre(l); });
            {   // every slot's block in one launch, split by the ring's cells as a solo block is
                bk::GqaWindowSeg gsegs[bk::kWindowSegsMax] = {};
                for (int c = 0; c < B; ++c) {
                    const Dflash2Hook::Cache& cc = act[c]->cache_[(size_t) l];
                    const int64_t p0 = act_pos[c];
                    int64_t win = d.window;
                    bool block_win = false;
                    window_range(d, p0, act[c]->lo_, win, block_win);
                    gsegs[c] = {cc.k, cc.v, p0, blk, p0 + blk, win, cc.cap, block_win};
                }
                bk::gqa_window_attn_segs(qr_, kDf2Heads, kDf2KvHeads, kDf2HeadDim, gsegs, B, att_scr_, att_cells_, attn_, st, true);
            }
            exec_or_capture(ge ? ge->post[l] : dummy_post, [&] { run_post(l); });
        }

        cudaGraphExec_t dummy_head = nullptr;
        exec_or_capture(ge ? ge->head : dummy_head, [&] { run_head(); });

        if (m_pub_d_ != nullptr && B <= bk::kPipeMaxSegs && n_max <= bk::kPipeMaxT) {
            bk::GpuDraftPubArgs pa{};
            pa.n_segs = B;
            if (++pub_epoch_ == 0) ++pub_epoch_;
            pa.epoch = pub_epoch_;
            for (int b = 0; b < B; ++b) {
                pa.d_tokens[b] = ids_d_ + (size_t) b * kDf2Block;
                pa.d_conf[b] = conf_d_ + (size_t) b * kDf2Block;
                pa.n_draft[b] = act_n[b];
                pa.static_anchor[b] = meta_h_[2 * b];
                pa.static_pos[b] = act_pos[b];
            }
            bk::gpu_publish_draft_tokens(pa, m_pub_d_, st);
            (void) cudaStreamQuery(st);
            pub_used_ = true;
        } else {
            cudaMemcpyAsync(ids_h_, ids_d_, (size_t) B * kDf2Block * 4, cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(conf_h_, conf_d_, (size_t) B * kDf2Block * 4, cudaMemcpyDeviceToHost, st);
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + e.what()};
    }

    sync_stream_ = stream;
    synced_ = false;
    for (int b = 0; b < B; ++b) {
        act[b]->pending_ = act_n[b];
        act[b]->batch_owner_ = this;
        act[b]->batch_slot_ = b;
    }
    return {};
}

model::Result Dflash2Batch::take(int slot, int pending, int32_t* ids, float* conf, int max_n, int& n) {
    n = 0;
    if (!synced_) {
        if (pub_used_ && m_pub_h_ != nullptr) {
            const uint32_t want = pub_epoch_;
            volatile uint32_t* const ep = &m_pub_h_->done_epoch;
            uint32_t spins = 0;
            const auto wt0 = std::chrono::steady_clock::now();
            while (__atomic_load_n(ep, __ATOMIC_ACQUIRE) != want) {
                basalt::platform::cpu_relax();
                if ((++spins & 1023u) == 0) {
                    if (sync_stream_ != nullptr) {
                        const cudaError_t q = cudaStreamQuery((cudaStream_t) sync_stream_);
                        if (q != cudaErrorNotReady && q != cudaSuccess) break;
                    }
                    if (std::chrono::steady_clock::now() - wt0 > std::chrono::seconds(20)) break;
                }
            }
            const bool san = std::getenv("NV_SANITIZER_INJECTION_TRANSPORT_TYPE") != nullptr;
            if ((__atomic_load_n(ep, __ATOMIC_ACQUIRE) != want || san) && sync_stream_ != nullptr) {
                if (cudaStreamSynchronize((cudaStream_t) sync_stream_) != cudaSuccess)
                    return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError())};
            }
            std::atomic_thread_fence(std::memory_order_acquire);
        } else {
            if (cudaStreamSynchronize((cudaStream_t) sync_stream_) != cudaSuccess)
                return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError())};
        }
        synced_ = true;
    }
    const int lim = std::min(pending, max_n);
    const int32_t* si = pub_used_ && m_pub_h_ != nullptr ? (m_pub_h_->tokens + (size_t) slot * bk::kPipeMaxT)
                                                          : (ids_h_ + (size_t) slot * kDf2Block);
    const float* sc = pub_used_ && m_pub_h_ != nullptr ? (m_pub_h_->conf + (size_t) slot * bk::kPipeMaxT)
                                                        : (conf_h_ + (size_t) slot * kDf2Block);
    // the drafts end at the first id that is no token
    for (int i = 0; i < lim && si[i] >= 0 && si[i] < w_->n_vocab; ++i) {
        ids[i] = si[i];
        conf[i] = sc[i];
        ++n;
    }
    return {};
}

}  // namespace basalt::models::inkling2
