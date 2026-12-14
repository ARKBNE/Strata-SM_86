// include/strata/photon/photon_sidecar.hpp - the HierGen sidecar's tensors and their checks (docs/photon-investigation.md §2.2-§2.3).
//
// The sidecar is a small GGUF (`general.architecture = photon_hiergen`, F32 tensors) inside the container.  Every
// shape below is published by the format; `check_sidecar()` verifies it against the file instead of trusting it,
// and `read_sidecar()` copies the tensors out.  The calibration constants (`pooling_slope`, `prefix_gain`) live in
// the `photon.calibration` metadata key, not in a tensor, so they are read here too.
#pragma once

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
    double pooling_slope = 0.0;   // photon.calibration
    double prefix_gain = 0.0;     // photon.calibration
    bool weights_are_zero = false;   // every projection tensor is 0.0 and the gate is 1.0 (the published file is)
    bool has_salience() const { return !salience.empty(); }
    bool has_mtp() const { return !mtp_down.empty() && !mtp_up.empty(); }
};

/// "" on success, else the first reason the sidecar cannot be used.
std::string check_sidecar(const GgufFile& g, const SidecarTensors& want, std::string& err);

/// Copies the tensors of `g` into `out` (the shapes are expected to have passed `check_sidecar`).
void read_sidecar(const GgufFile& g, SidecarTensors& out);

/// The `photon.*` metadata of `g`, as text, for the report of a run.
std::string sidecar_report(const GgufFile& g);

}  // namespace strata::photon