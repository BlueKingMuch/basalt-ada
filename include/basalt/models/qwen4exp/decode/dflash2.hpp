#pragma once
// include/basalt/models/qwen4exp/decode/dflash2.hpp - Qwen3.8-Flash-Next DFlash 2 block-diffusion speculative drafter.

#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/kernels/dflash2_kernels.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct CUevent_st;
using cudaEvent_t = CUevent_st*;
struct CUgraphExec_st;
using cudaGraphExec_t = CUgraphExec_st*;
struct CUstream_st;
using cudaStream_t = CUstream_st*;

namespace basalt::core {
class LoadPlan;
struct ModelGeometry;
class NativeHead;
class WeightTable;
struct MtpSeqReq;
struct SessionState;
}  // namespace basalt::core

namespace basalt::models::qwen4exp {

struct Dflash2Meta {
    int n_layers = 5;
    int block_size = kDf2Block;
    int32_t mask_token_id = 248077;
    std::vector<int> targets;
    int conv_kernel = 2;
    int conv_group = kDf2ConvGroup;
    int selector_rank = kDf2Rank;
    int selector_top_k = kDf2TopK;
    float logit_softcap = 0.0f;
    int64_t sliding_window = 2048;
    int n_head = kDf2Heads;
    int n_head_kv = kDf2KvHeads;
    int head_dim = kDf2HeadDim;
    int hidden_size = kDf2Width;
    int ffn_length = kDf2FFN;
    int64_t vocab_size = 248320;
    float rope_freq_base = 10000.0f;
    float rms_eps = 1e-6f;
    uint64_t data_offset = 0;

    int q_dim() const { return n_head * head_dim; }
    int kv_dim() const { return n_head_kv * head_dim; }
    int conv_groups() const { return hidden_size / conv_group; }
    int dyn_dim() const { return 4 * conv_groups(); }

    struct TensorInfo {
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t offset = 0;
        uint64_t bytes = 0;
    };
    std::vector<std::pair<std::string, TensorInfo>> tensors;
};

class QwenDflash2 {
public:
    QwenDflash2() = default;
    ~QwenDflash2();
    QwenDflash2(const QwenDflash2&) = delete;
    QwenDflash2& operator=(const QwenDflash2&) = delete;

    static bool plan_bytes(const basalt::core::FileRange& range, int n_stores, uint64_t& out, std::string& err);

    void set_stores(int n) { n_stores_ = std::max(0, n); }
    int main_store() const { return n_stores_; }
    void set_prompt_len(int64_t n) { prompt_len_ = n; }
    void set_max_drafts(int k) { max_drafts_ = k; }
    void set_cum_th(float th) { cum_th_ = th; }
    void set_ple_session(basalt::core::SessionState* s) { ple_ss_ = s; }
    void set_launch_hook(std::function<void()> fn) { launch_hook_ = std::move(fn); }
    void set_ver_tap(const float* tap, int64_t stride_rows) { ver_tap_ = tap; ver_tap_stride_ = stride_rows; }

    bool load(const basalt::core::FileRange& range, const basalt::core::ModelGeometry& g, int max_t,
              basalt::core::LoadPlan& reads, std::string& err, int64_t window = 2048);
    bool finish(std::string& err);
    uint64_t bind_bytes(int head_type, int64_t n_vocab) const;
    bool bind(const basalt::core::WeightTable& wt, const basalt::core::NativeHead* head, std::string& err);
    bool prewarm(std::string& err);

    void begin_request(const int64_t* prompt, int64_t n);
    void kv_restore(int64_t upto);
    void wrote(int64_t lo, int64_t hi);
    int64_t main_lo() const;
    int64_t main_hi() const;
    void park_store(int store_id, const int32_t* ids, int64_t n);
    void restore_parked(const int32_t* ids, int64_t upto);
    int64_t first_needed() const;
    int device() const { return device_; }
    uint64_t vram_bytes() const { return vram_; }
    cudaEvent_t done_event();
    bool idle(std::string& err);

    // Prefill helper: packs & commits BF16 tap rows accumulated for trailing prompt tokens.
    uint16_t* prefill_tap_bf16() const { return pf_tap_bf16_; }
    int64_t prefill_tap_cap() const { return ring_cap_; }
    int64_t sliding_window() const { return meta_.sliding_window; }
    int hidden_size() const { return meta_.hidden_size; }
    const std::vector<int>& targets() const { return meta_.targets; }
    bool commit_prefill_bf16(int row_off, int rows, int64_t cell0, std::string& err);
    bool prefill_ver_rows(int rows, int64_t cell0, std::string& err);

    // Solo drafting: commits a+1 kept verify rows from `ver_tap_` at [p .. p+a], then drafts up to n_want tokens.
    bool draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err, float* probs,
               int* n_drafts);
    bool draft_first(int T, int32_t token, int64_t cell, int32_t* drafts, std::string& err, float* probs, int* n_drafts);

    // Batched stores & lockstep block drafting:
    bool copy_store(int from, int to, int64_t cells, std::string& err);
    bool draft_seqs(basalt::core::MtpSeqReq* reqs, int count, std::string& err);
    bool catch_up(int id, int row0, int rows, int64_t cell0, std::string& err);

private:
    struct LayerWeights {
        void* conv_a = nullptr;    // Q8 planes [dyn_dim, hidden_size]
        void* conv_f = nullptr;    // Q8 planes [dyn_dim, hidden_size]
        float* base_a = nullptr;   // F32 [2, 2, hidden_size]
        float* base_f = nullptr;   // F32 [2, 2, hidden_size]
        float* attn_norm = nullptr;
        float* post_norm = nullptr;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
        void* wq = nullptr;        // NVFP4 (or Q8)
        void* wk = nullptr;
        void* wv = nullptr;
        void* wo = nullptr;
        void* gate = nullptr;
        void* up = nullptr;
        void* down = nullptr;
        float* fp4_scale = nullptr;  // [7] (q, k, v, o, gate, up, down)
    };

    struct Store {
        struct LayerKv {
            uint16_t* k = nullptr;
            uint16_t* v = nullptr;
        };
        std::vector<LayerKv> layers;
        int64_t lo = 0;
        int64_t hi = 0;
    };

    struct StagePlan;

    void note_store(int id, int64_t pos0, int rows);
    void window_range(int id, int64_t pos, int64_t& win, bool& block_win) const;
    bool ensure_vhead_scratch(int head_type, std::string& err);
    void run_head_and_select(int count, int n_drafts, int max_n, void* stream);
    void solo_commit_rows(int id, int row0, int rows, int64_t pos0, void* stream, int pos_off = 0);
    void solo_stage(int k, int n, int store_id, int64_t pos, void* stream);
    void solo_forward(int n, int store_id, void* stream);
    bool solo_graph(int n, int store_id, void* stream);

    Dflash2Meta meta_;
    int device_ = 0;
    int max_t_ = 8;
    int max_drafts_ = kDf2Drafts;
    float cum_th_ = -1.0f;
    basalt::core::SessionState* ple_ss_ = nullptr;
    int n_stores_ = 0;
    int64_t prompt_len_ = 0;
    int64_t ring_cap_ = 0;
    int64_t n_vocab_ = 0;
    uint64_t vram_ = 0;
    bool q8_backbone_ = false;
    bool graphs_ = true;

    const basalt::core::WeightTable* wt_ = nullptr;
    const basalt::core::NativeHead* head_ = nullptr;
    const float* ver_tap_ = nullptr;
    int64_t ver_tap_stride_ = 0;
    std::function<void()> launch_hook_;
    void run_launch_hook() {
        if (launch_hook_) {
            auto f = std::move(launch_hook_);
            launch_hook_ = nullptr;
            f();
        }
    }

    cudaStream_t cs_ = nullptr;
    cudaEvent_t ev_done_ = nullptr;

    // Weights arena & temporary Q8 staging (freed after finish()).
    void* weight_arena_ = nullptr;
    void* tmp_arena_ = nullptr;
    struct PendingQ8 {
        void* src_q8 = nullptr;
        void* dst_planes = nullptr;
        int64_t rows = 0;
        int64_t cols = 0;
        float* fp4_scale = nullptr;
        bool as_nvfp4 = false;
    };
    std::vector<PendingQ8> pending_q8_;
    void* fc_q8_raw_ = nullptr;
    void* fc_planes_ = nullptr;
    float* hidden_norm_ = nullptr;
    float* final_norm_ = nullptr;
    void* sel_hidden_ = nullptr;   // BF16 [256, hidden_size]
    void* sel_pred_ = nullptr;     // BF16 [n_vocab, 256]
    void* sel_succ_ = nullptr;     // BF16 [n_vocab, 256]
    float* mask_emb_ = nullptr;    // FP32 [hidden_size] gathered in bind()
    std::vector<LayerWeights> layers_;

    std::vector<Store> stores_;

    // Execution scratch (allocated in bind()).
    void* exec_arena_ = nullptr;
    uint16_t* pf_tap_bf16_ = nullptr;  // [ring_cap_, 5 * hidden_size] BF16 for prefill tap
    void* tap_bf16_ = nullptr;
    float* c_raw_ = nullptr;
    float* anchor_emb_ = nullptr;
    float* x_ = nullptr;
    float* xn_ = nullptr;
    float* z_ = nullptr;
    float* dyn_ = nullptr;
    void* act_a_ = nullptr;
    void* act_q_ = nullptr;
    void* act_h_ = nullptr;
    float* q_ = nullptr;
    float* qr_ = nullptr;
    float* kb_ = nullptr;
    float* vb_ = nullptr;
    float* attn_ = nullptr;
    float* att_scr_ = nullptr;
    int64_t att_cells_ = 0;
    void* hq_ = nullptr;
    float* logits_ = nullptr;
    void* top_scr_ = nullptr;
    size_t top_scr_bytes_ = 0;
    void* vhead_scr_ = nullptr;
    size_t vhead_scr_bytes_ = 0;
    int head_type_scr_ = -1;
    int32_t* cand_ = nullptr;
    float* tail_lse_ = nullptr;
    float* g_ = nullptr;
    int32_t* meta_d_ = nullptr;
    int32_t* meta_h_ = nullptr;
    int32_t* pos_d_ = nullptr;
    int32_t* pos_h_ = nullptr;
    int32_t* ids_d_ = nullptr;
    int32_t* ids_h_ = nullptr;
    float* conf_d_ = nullptr;
    float* conf_h_ = nullptr;
    int32_t* meta_m_ = nullptr;
    int32_t* pos_m_ = nullptr;
    int32_t* ids_m_ = nullptr;
    float* conf_m_ = nullptr;
    void* ws_partial_ = nullptr;
    int32_t* ws_tickets_ = nullptr;
    size_t ws_partial_floats_ = 0;
    size_t ws_tickets_n_ = 0;
    int max_slots_ = 1;
    int max_rows_ = 16;
    int pos_cap_ = 0;

    struct ParkedKv {
        std::vector<int32_t> ids;
        int64_t lo = 0;
        int64_t hi = 0;
        std::vector<uint8_t> k;
        std::vector<uint8_t> v;
    };
    std::deque<ParkedKv> parked_;
    size_t parked_bytes_ = 0;

    std::vector<cudaGraphExec_t> g_solo_;
};

}  // namespace basalt::models::qwen4exp
