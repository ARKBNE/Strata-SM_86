// include/strata/photon/photon_sidecar.hpp - the HierGen sidecar's tensors and their checks (docs/photon-investigation.md §2.2-§2.3).
//
// The sidecar is a small GGUF (`general.architecture = photon_hiergen`, F32 tensors) inside the container.  Every
// shape below is published by the format; `check_sidecar()` verifies it against the file instead of trusting it,
// and `read_sidecar()` copies the tensors out.  The calibration constants (`pooling_slope`, `prefix_gain`) live in
// the `photon.calibration` metadata key, not in a tensor, so they are read here too.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"
#include "strata/photon/photon_file.hpp"

namespace strata::photon {

/// The sidecar tensors, all F32, row-major in GGUF order (dim 0 varies fastest).
struct SidecarTensors {
    std::vector<float> chunk_weights;   // (chunk,)          non-negative, sums to 1
    std::vector<float> chunk_down;      // (width * 4, rank)
    std::vector<float> chunk_up;        // (rank, width)
    std::vector<float> converter_down;  // (width, rank)
    std::vector<float> converter_up;    // (rank, width * prefix)
    std::vector<float> converter_gate;  // (width, prefix)
    std::vector<float> converter_bias;  // (width, prefix)
    std::vector<float> embedding_rms;   // (1,)
    std::vector<float> salience;        // (width,), empty when the sidecar has none
    std::vector<float> mtp_down;        // (2 * width, mtp_rank), empty when the sidecar has none
    std::vector<float> mtp_up;          // (mtp_rank, mtp_steps * width), empty when the sidecar has none
    uint64_t width = 0;
    uint64_t rank = 0;
    uint64_t chunk = 0;
    uint64_t prefix = 0;
    uint64_t tail = 0;
    uint64_t training_steps = 0;
    uint64_t mtp_steps = 0;
    uint64_t mtp_rank = 0;
    // The two constants of `photon.calibration` (docs/photon-investigation.md §2.3).  `calibration` is the raw JSON
    // value as the file carries it, so a sidecar that does not carry the key can be told apart from one that does;
    // the two numbers below are what the hierarchy reads.  A sidecar without the key falls back to slope 1.0 and
    // gain 1.0, which is the plain path (a slope of 1 would leave the log-scores unscaled - see photon_hiergen.cpp).
    std::string calibration;      // the `photon.calibration` metadata value, as text
    double pooling_slope = 1.0;   // photon.calibration
    double prefix_gain = 1.0;     // photon.calibration
    bool weights_are_zero = false;   // every projection tensor is 0.0 and the gate is 1.0 (the published file is)
    bool has_salience() const { return !salience.empty(); }
    bool has_mtp() const { return !mtp_down.empty() && !mtp_up.empty(); }
};

/// "" on success, else the first reason the sidecar cannot be used.
std::string check_sidecar(const GgufFile& g, const SidecarTensors& want, std::string& err);

/// The one line every program prints about a PHOTON run at start-up (docs/photon-investigation.md §3.5.4, the owner's
/// item 2 of 2026-12-14).  `want` is a sidecar that has passed `check_sidecar`; `chunk` and `prefix` are the numbers
/// the hierarchy would run with.  **Until the hierarchy runs** (Phases B and later) the line says so plainly, so a
/// run never reports PHOTON as if it were doing something it is not; from the commit where it runs, only the second
/// branch of the call sites changes and this text stays.
std::string photon_start_line(const SidecarTensors& want, uint64_t chunk, uint64_t prefix);

/// `true` once the hierarchy runs (Phases B and later).  Nothing reads it yet: the run still decodes as a plain
/// GGUF, which is what the start-up line above says.
inline bool photon_hierarchy_applied() { return false; }

/// Copies the tensors of `g` into `out` (the shapes are expected to have passed `check_sidecar`).
void read_sidecar(const GgufFile& g, SidecarTensors& out);

/// The calibration constants of `g` into `out`, without the tensors: `photon.calibration` is a JSON string in the
/// file and both numbers may be missing, so this is the one place that knows how to read them.  Returns `true`
/// when the key is there; `out.pooling_slope` / `out.prefix_gain` keep their fallback (1.0) otherwise.
bool read_calibration(const GgufFile& g, SidecarTensors& out);

/// The `photon.*` metadata of `g`, as text, for the report of a run.
std::string sidecar_report(const GgufFile& g);

}  // namespace strata::photon