// src/models/deepseek41/prompt_host.hpp - the host memory prompts and images take at their peak, allocated once at start.
#pragma once

#include "basalt/core/file_reads.hpp"
#include "basalt/vision/preprocess.hpp"
#include "models/deepseek41/pack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

class DsModel;

/// Bytes between experts in a staging buffer: the layer's blob rounded up to whole blocks of its two formats.
uint64_t staged_stride(const ExpertLayer& e);

/// What the prompt path and the image path take in host RAM at their peak. It is allocated before the RAM tier reads the
/// free memory, so the tier sizes beside it, and nothing large is allocated per request after it. Prompts are read one at
/// a time, so the prompt buffers are one set; each slot has its own image buffers.
class PromptHost {
public:
    PromptHost() = default;
    ~PromptHost();
    PromptHost(const PromptHost&) = delete;
    PromptHost& operator=(const PromptHost&) = delete;

    /// One set of prompt buffers and one image buffer per session.
    /// `vision`: each slot gets the buffers of the largest image.
    bool open(const DsModel& m, int slots, bool vision, std::string& err);
    /// The ring at `pieces` experts (its contents are not kept).
    bool set_ring(int pieces, std::string& err);
    /// Page-locked bytes, which the driver keeps tracking memory for.
    uint64_t pinned_bytes() const { return pinned_; }
    uint64_t bytes() const { return bytes_; }

    size_t device_stride = 0;           ///< largest staged_stride, no host padding
    size_t slot = 0;                    ///< whole pages including both partial file pages
    int ring_pieces = 0;
    core::FileReads reads;
    core::FileReads::Blob blob(int64_t seq, uint64_t off, uint64_t bytes) const;
    float* hx = nullptr;                ///< [share_rows][n_embd] a chunk's activations for the CPU's share, pinned
    float* hrows = nullptr;             ///< [out_rows][n_embd] rows the CPU returns, pinned and mapped
    uint8_t* act = nullptr;             ///< [share_rows][kNativeActBytes] the CPU's quantized activations
    int share_rows = 0;                 ///< most tokens of a chunk the CPU pool shares
    int out_rows = 0;                   ///< every routed row of such a chunk: the pool's share is never cut by its buffer
    std::vector<float> embed;           ///< [kEmbedRows][4 streams][n_embd]
    float* engram_rows = nullptr;       ///< [kEngramRows * n_cols][row_values] dequantized, pinned: two staging pieces
    std::vector<uint8_t> engram_raw[2]; ///< a chunk's Engram reads and the next one's: [layer][kMaxChunk * n_cols][row_bytes]
    size_t engram_layer = 0;            ///< bytes of one layer in engram_raw

    struct Image {
        vision::Image picture;          ///< the decoded image
        std::vector<float> patches;     ///< its patch rows
    };
    /// The next slot's image buffers (each session takes one), nullptr when there are none left.
    Image* take_image();

private:
    uint8_t* ring_ = nullptr;           ///< allocation before aligning the first page
    std::vector<Image> images_;
    int images_taken_ = 0;
    uint64_t pinned_ = 0, bytes_ = 0;
};

}  // namespace basalt::models::deepseek41
