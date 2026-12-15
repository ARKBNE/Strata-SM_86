// include/strata/photon/photon_hiergen.hpp - the HierGen arithmetic of a PHOTON container (docs/photon-investigation.md §2.2-§2.3).
//
// The shared part of PHOTON (owner, 2026-12-15, §3.5.5): nothing here knows a model.  The geometry comes from a
// SidecarTensors that `read_sidecar` filled - width, rank, chunk, prefix, tail and the two calibration constants -
// and the token ids come from the caller.  Every number of the code is one of those, so the same source runs the
// Inkling sidecar (width 2304, rank 64, chunk 512, prefix 16) and a Qwen4 one (2048 / 16 / 64 / 4) without a
// literal, and `photon_hiergen_ref.py` is the reference both are checked against (Step B0, tolerance rel_l2 1e-5,
// max_abs 1e-4).
//
//   python engine/tests/photon/photon_hiergen_ref.py gen --out DIR ...   writes the reference data
//   photon_hiergen_test [--dir DIR]                                      reads it back and compares
//
// The precision is the reference's own: every intermediate is computed in double and rounded to float when it is
// stored, which is what makes a float32 C++ path agree with a float64 Python one inside the tolerance.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "strata/photon/photon_sidecar.hpp"

namespace strata::photon {

/// What one chunk of the prompt produces.  Every value has the shape the reference names it with, so a step that
/// disagrees can be told apart from one that is only reported differently.
struct ChunkSummary {
    int first_token = -1;   ///< the id of the chunk's first token, -1 when the chunk is past the body
    uint64_t n_tokens = 0;  ///< how many real tokens the chunk holds (a short last chunk holds fewer)
    uint64_t group_size = 0;
    double pooled_rms = 0.0;
    double lat_rms = 0.0;
    std::vector<float> pooled;  ///< (groups * width,) the group means, as they went into the projections
    std::vector<float> down;    ///< (rank,)
    std::vector<float> up;      ///< (width,)
    std::vector<float> scores;  ///< (chunk,) one score per token, padding included
    std::vector<float> weights; ///< (chunk,) the softmax pooling, the padded rows at 0
    std::vector<int> topk;      ///< the token indices of the chunk, most weighted first
    double weights_sum = 0.0;
};

/// One prompt through the hierarchy.
struct HiergenOut {
    uint64_t chunk_count = 0;
    uint64_t groups = 0;         ///< the pools a chunk was cut into (`hiergen`'s `groups`, read back from the sidecar)
    std::vector<ChunkSummary> chunks;
    std::vector<uint64_t> tail_tokens;         ///< the last `tail` tokens of the prompt, kept token by token
    std::vector<float> embeddings;             ///< (n_tokens * width,) every row, padded rows of a chunk included
    uint64_t embeddings_rows = 0;
    // The values the reference's `summary` takes its rms figures over, kept exactly as it keeps them: the latents
    // of every chunk in float32 (`lat.astype(FT)`) and in double, the chunk latents `down` in float32, the pooled
    // rows of every chunk, the last chunk's `up`, and the context after the gate and the rmsnorm but before the
    // `[:prefix]` cut (the reference's `ctx_rms` is over the whole of it).
    std::vector<float> lat32;    ///< (chunk_count * width,)
    std::vector<double> lat64;   ///< the same, in double
    std::vector<float> down32;   ///< (chunk_count * rank,)
    std::vector<float> pooled32; ///< (chunk_count * groups * width,)
    std::vector<float> up32;     ///< (width,), the last chunk's
    std::vector<float> ctx_norm; ///< (width,) the normalised context, before the `[:prefix]` cut
    std::vector<float> ctx;      ///< (prefix,) the prefix the decode continues from; empty with no chunk
    double pooled_rms = 0.0;
    double down_rms = 0.0;
    double up_rms = 0.0;
    double lat_rms = 0.0;
    double ctx_rms = 0.0;
};

/// The number of pools a chunk is cut into, read from the sidecar's own tensor shapes - `chunk_down` is
/// (width * groups, rank) in every published sidecar and the arithmetic lays the group planes side by side, so this
/// is the number `hiergen()` takes as its `groups`.  0 when the shapes do not say, so a caller asks instead of
/// writing a literal.
uint64_t sidecar_groups(const SidecarTensors& sc);

/// The engine's hidden size against the sidecar's `width`.  "" when the two are the same number, else the refusal
/// with both of them.  An engine asks this before it hands the hierarchy embedding rows: the rows are
/// `rows_per_token` wide and every tensor of the sidecar is `width` wide, and nothing else in a run compares them.
/// A 0 on either side is not a mismatch to report - `hiergen()` refuses a sidecar with no geometry in its own words.
std::string check_width(uint64_t engine_width, uint64_t sidecar_width);

/// The pooling and the context encoder of §2.2, step for step.  `sc` has to have passed `check_sidecar` and been
/// read by `read_sidecar` (its `chunk`, `prefix`, `rank`, `width`, `tail` and the two calibration constants are the
/// geometry this runs with).  `groups` is the number of pools a chunk is cut into - the reference's own argument,
/// not a sidecar value; `rows` is the prompt's embeddings, `rows_per_token` wide, in the order of `tokens`.
///
/// `embeddings` is returned as the rows this function actually used, so a caller that has no table of its own - the
/// reference builds `default_rng(seed + 999).uniform(-1, 1, (1 << 16, width))` per id - needs no agreement on a file.
/// A short prompt (fewer tokens than the tail) gives no chunks and an empty `ctx`; `err` says why.  `topk` is how
/// many of a chunk's tokens the summary lists by weight (the reference's `topk`).
std::string hiergen(const SidecarTensors& sc, uint64_t groups, const uint64_t* tokens, size_t n_tokens,
                    const float* rows, size_t rows_per_token, uint64_t topk, HiergenOut& out);

/// The root mean square of `n` values - the figure the reference's `summary` reports over every one of its
/// intermediates.  Public so a test can recompute it over a vector it holds.
double rms_of_public(const float* p, size_t n);
double rms_of_public(const std::vector<float>& v);

/// `rel_l2 = |a - b| / |b|` and `max_abs = max |a - b|` over two equally long float vectors.  `ok` is false when a
/// length differs, which the caller reports rather than compares.
struct Comparison {
    bool ok = false;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    size_t n = 0;
};
Comparison compare_f32(const std::vector<float>& got, const std::vector<float>& want, double rel_l2_limit,
                       double max_abs_limit);

}  // namespace strata::photon