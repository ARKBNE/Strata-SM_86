// include/strata/museglimmer/geometry.hpp - the Muse Glimmer 1.5 model geometry decoded from a GGUF.
//
// The family is a dense GQA decoder stack: 52 blocks of (gated attention + SwiGLU FFN), four RMS norms per block
// (attn_norm, post_attention_norm, ffn_norm, post_ffw_norm), interleaved RoPE on every layer, and a 2048-token
// sliding window on the layers whose `sliding_window_pattern` entry is true (39 of 52; the other 13 are full
// causal). The two head constants combine in the reference's order: the logits are scaled FIRST and then
// soft-capped, `cap * tanh(scale * z / cap)` (see muse_engine.cpp's logit_head, and the reference's
// `_soft_cap` in pytorch/executorch's examples/models/muse-glimmer/model/model.py).
//
// Pattern for the reader: strata::hy4_flash::Geometry and engine/src/hy4flash_gguf/geometry.cpp - read the
// metadata, return an empty string on success or the first invalid field, and keep the per-tensor ggml type of
// every weight, never the file-level general.file_type (this file declares Q6_K=14 while every tensor is Q4_K).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata {
class GgufFile;
}

namespace strata::muse_glimmer {

constexpr const char* kArch = "muse-glimmer";

/// The query scale of the reference: 43.7840518911 / sqrt(head_dim), applied after the scaleless QK-norms.
/// The GGUF stores the folded constants instead (attn_q_norm.weight = 3.87 for every element,
/// attn_k_norm.weight = 1.0), so the engine multiplies the normed query by kMuseQScaleFolded / q_norm_gain.
constexpr float kMuseQScale = 43.7840518911f;

/// The reference's post-norm epsilon. The GGUF carries one epsilon
/// (attention.layer_norm_rms_epsilon = 1e-5) for the pre-norms; the reference's post-norms use 1e-8
/// (MuseGlimmerConfig.post_norm_eps) and the GGUF export folds nothing into it.
constexpr float kPostNormEps = 1e-8f;

/// The four-norm residual shape of one block, exactly as the file describes it. Every weight name is the file's
/// own (the tensor table's `blk.N.` names); nothing here is inferred.
struct Geometry {
    int32_t block_count = 0;              ///< muse-glimmer.block_count (52)
    int32_t hidden_dim = 0;               ///< embedding_length (6656)
    int32_t ffn_dim = 0;                  ///< feed_forward_length (19968)
    int32_t vocab_size = 0;               ///< vocab_size (202048, unpadded)
    int32_t n_heads = 0;                  ///< attention.head_count (32)
    int32_t n_kv_heads = 0;               ///< attention.head_count_kv (2)
    int32_t head_dim = 0;                 ///< attention.key_length == value_length (128)
    int32_t rope_dim = 0;                 ///< rope.dimension_count (128)
    int32_t context_length = 0;           ///< context_length (1048576; the engine's own limit may be lower)
    int32_t sliding_window = 0;           ///< attention.sliding_window (2048)
    float norm_eps = 0;                   ///< attention.layer_norm_rms_epsilon (1e-5)
    float rope_theta = 0;                 ///< rope.freq_base (5e5)
    float rope_theta_swa = 0;             ///< rope.freq_base_swa (5e5, the same in this release)
    float logit_scale = 0;                ///< logit_scale (0.1961161345243454)
    float softcap = 0;                    ///< final_logit_softcapping (20.0)
    uint32_t declared_file_type = 0;      ///< general.file_type (14 = Q6_K; WRONG in this file, see below)

    /// One entry per block: the per-layer view the loader reads. `is_swa` is the sliding-window schedule,
    /// true on the 39 layers with a 2048 window and false on the 13 full-causal ones.
    std::vector<uint8_t> is_swa;          ///< block_count entries

    /// The per-tensor ggml type of every weight, keyed by tensor name. Q4_K (12) for the 418 quantised
    /// weights, F32 (0) for the 313 norms / embeddings / head. The loader reads a tensor's own type from
    /// here, never `declared_file_type`.
    std::vector<std::pair<std::string, uint32_t>> tensor_types;

    /// True when the file's declared general.file_type agrees with the majority of its tensor types.
    /// The Muse Glimmer GGUF declares Q6_K (14) while every tensor is Q4_K (12): the exporter writes a
    /// file-level type that does not describe its tensors, so the geometry keeps the flag and the loader
    /// ignores it; read_geometry() refuses a file whose tensors disagree with the MAJORITY rule below.
    bool file_type_matches_tensors = false;

    int32_t q_width() const { return n_heads * head_dim; }        ///< 4096
    int32_t kv_width() const { return n_kv_heads * head_dim; }    ///< 256
    bool layer_sliding(int32_t layer) const {
        return layer >= 0 && layer < (int32_t) is_swa.size() && is_swa[(size_t) layer] != 0;
    }
};

/// Fills `g` from `f` (a GgufFile). Returns "" on success or the first invalid field, in the Hy4 style:
/// the first message that names what is wrong. Checks: the architecture string, every metadata key, the
/// pattern array's length, the 32/2 head ratio, the per-block tensor names and shapes (fourteen per block
/// plus the three top-level ones), and that no fused `attn_qkv`, router or expert tensor is present.
std::string read_geometry(const GgufFile& f, Geometry& g);

/// A one-line-per-fact summary for `--help`-style output and for the refusal message.
std::string describe(const Geometry& g);

}  // namespace strata::muse_glimmer
