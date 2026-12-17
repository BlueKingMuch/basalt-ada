// include/basalt/core/cpu_warm.hpp - the CPU tier's cache warm-up between two layers' expert batches.
//
// While the card runs the head of layer l + 1 the CPU pool's workers are parked. They score layer l + 1's router on
// layer l's FFN input (q8_1 rows; the router in 4 bits with one scale per 32 values, a prediction only: half the
// bytes of an 8-bit copy, so the scoring leaves more of the gap to the read), take every row's top k, rank the
// predicted experts that only host memory holds by their summed weight, and read the likeliest into their caches.
// The pool's next batch stops the work; the experts are computed as before, from memory that is already in the cache
// where the prediction held. Nothing is written but the caches.
//
// Model-independent: any width that is a multiple of 32, any number of experts, router rows in BF16 or F32, and the
// experts' places asked through Source. A model sets the predictor up once (open, set_router, set_layer) and per gap
// arms a job and hands CpuWarm::job to ExpertPool::idle_start.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core {

struct CpuWarm {
    /// Where a layer's experts are. Asked by the pool's worker that ranks a job's predictions, between the job's start
    /// and its stop: the owner changes what the answers read only outside that span.
    struct Source {
        virtual ~Source() = default;
        /// A card holds (layer, e): it is not the pool's to compute.
        virtual bool on_gpu(int layer, int e) const = 0;
        /// The host bytes the pool computes (layer, e) from, or null when host memory does not hold it.
        virtual const uint8_t* host_blob(int layer, int e) const = 0;
    };
    /// How a row's router scores rank its experts and weigh the chosen.
    enum class Gate {
        Softmax,        ///< the top k logits; their softmax as weights
        SqrtSoftplus,   ///< s = sqrt(softplus(logit)); the top k of s + the layer's bias; s over their sum as weights
    };

    std::vector<uint8_t> rq;  ///< [n_layers][n_expert][n_embd / 2]: per 32 values, value i in the low nibble of byte i
                              ///< and value i + 16 in its high nibble, each the code plus 8
    std::vector<float> rs;    ///< [n_layers][n_expert][n_embd / 32]
    std::vector<float> bias;  ///< [n_layers][n_expert] added to a score before its rank (SqrtSoftplus); empty: none
    int n_layers = 0, n_expert = 0, n_embd = 0, k = 0;
    int max_rows = 0;         ///< rows a job scores
    int max_blobs = 0;        ///< experts a job reads
    Gate gate = Gate::Softmax;
    std::vector<size_t> bytes, down_off;   ///< per layer: a blob's bytes, where its down rows start
    const Source* src = nullptr;
    // the job in flight
    int layer = 0, n_tok = 0;
    const uint8_t* xq = nullptr;           ///< q8_1 rows, back to back
    const float* xf = nullptr;             ///< the rows as floats (arm_rows): the job's workers quantize them first
    std::vector<uint8_t> xq_own;           ///< [max_rows] ... into these blocks
    alignas(64) std::atomic<int> rows_left{0};
    std::vector<float> dx;                 ///< [workers][max_rows][n_embd / 32] each worker's copy of the rows' block scales
    int dx_workers = 0;
    std::vector<float> logits;             ///< [max_rows][n_expert]
    std::vector<float> score;              ///< [n_expert] (the ranking worker's)
    std::vector<int> top_;                 ///< its scratch: a row's chosen experts, then the picks
    std::vector<float> val_;               ///< ... and their scores
    alignas(64) std::atomic<int> arrive{0};
    alignas(64) std::atomic<int> ready{0};
    int64_t armed_ns = 0;                  ///< when the job was armed (steady clock) ...
    std::atomic<int64_t> ranked_ns{0};     ///< ... and when its ranking was done: what of a gap is left for the reads
    int n_blobs = 0;
    std::vector<const uint8_t*> blobs;     ///< [max_blobs] ranked experts only host memory holds, to read
    std::vector<int32_t> picked;           ///< [max_blobs] their ids, for the owner's count of how many were then routed
    std::atomic<uint64_t> sink{0};

    /// Sizes the predictor and a job's buffers for a pool of `workers` workers. False when the width is not whole
    /// blocks of 32 or a count is not positive.
    bool open(int n_layers, int n_expert, int n_embd, int k, int max_rows, int max_blobs, int workers);
    /// `layer`'s router rows [n_expert][n_embd] in host memory, BF16 (`f32` false) or F32, as 4-bit codes.
    void set_router(int layer, const void* rows, bool f32);
    /// `layer`'s blobs: their bytes and where the down rows start (the order a batch reads them).
    void set_layer(int layer, size_t blob_bytes, size_t blob_down_off);
    /// The next job: `rows` q8_1 rows at `xq` (the layer before `layer`'s FFN input) scored on `layer`'s router. The
    /// last job has been stopped. Then ExpertPool::idle_start(&CpuWarm::job, this).
    void arm(int layer, const uint8_t* xq, int rows);
    /// The same from `rows` rows of n_embd floats at `x`, which stay as they are until the job's workers have turned
    /// them into blocks, a row each (the first thing they do): for an owner whose rows a later launch overwrites.
    void arm_rows(int layer, const float* x, int rows);
    /// The pool's idle function (ExpertPool::IdleFn).
    static void job(void* ctx, int worker, int workers, const std::atomic<bool>& stop);

    /// One layer's router rows as 4-bit codes: `q4` [n_expert][n_embd / 2], `s4` [n_expert][n_embd / 32].
    static void quantize_router(const void* rows, bool f32, int n_expert, int n_embd, uint8_t* q4, float* s4);
    /// `rows` rows of `n_embd` floats as q8_1 blocks (36 bytes per 32 values: fp16 scale, fp16 sum, 32 codes).
    static void quantize_rows(const float* x, int rows, int n_embd, uint8_t* xq);
    /// The portable loop quantize_rows must match bit for bit (tests).
    static void quantize_rows_reference(const float* x, int rows, int n_embd, uint8_t* xq);
    static size_t row_bytes(int n_embd) { return (size_t) (n_embd / 32) * 36; }
    /// Router rows [e0, e1) of the armed layer on the job's rows, into `logits`; `scales`: [rows][n_embd / 32] scratch.
    void score_rows(int e0, int e1, float* scales, const std::atomic<bool>& stop);
    /// The portable loop score_rows must match bit for bit (tests).
    void score_rows_reference(int e0, int e1, float* out) const;
    /// Ranks the scored rows' predictions into `blobs` / `picked`.
    void select();
};

}  // namespace basalt::core
