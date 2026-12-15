// engine/src/inkling2/ink_photon_adapter.h - the ONE path from Inkling-2-Mini's embedding rows into the shared
// hierarchy (`engine/src/photon/`), host only, no GPU, no model.
//
// docs/photon-investigation.md §3.5.5 names four questions an engine's adapter has to answer; question 2 - *where in
// the base model's forward path the hierarchy is called* - is the one this file answers.  §3.5.3 read that from the
// code: a token row becomes `d_cur` (`[M, kInkHidden]`) at the head of every forward - `k_ink_embed_norm`
// (cuda/ink_kernels.cuh 17) on the card, the identical lookup + RMSNorm + image-row bypass in `CpuBackend::
// forward_batch` (ink_cpu_backend.cpp 418-431) on the CPU - and the last hidden state of every row is `d_h_norm`,
// which the head reads.  Nothing inside `strata_photon` knows those names, so the engine has to hand them over.
//
// The rules this file keeps, and why:
//
//   * **One row in, one context out, and nothing else.**  `ink_photon_hierarchy()` takes the sidecar, the token ids
//     and the rows `k_ink_embed_norm` would have written, and returns what `hiergen()` returns.  The engine's own
//     numbers stay in the engine: nothing here sizes memory, touches a slot or runs a visit.
//   * **The switch lives in the shared header.**  `photon_hierarchy_applied()` (photon_sidecar.hpp 64) is the single
//     switch of the whole PHOTON work and it is still `false`, so `ink_photon_hierarchy()` answers `off` for every
//     input until the commit where the hierarchy actually changes decoding.  That is what keeps `--photon off` - and
//     today every other PHOTON run - byte-identical, and it needs no change to `ink_backend.h`: the adapter is a
//     free function, so the backend's ABI (its pure virtual `forward_batch`, ink_backend.h 180) does not move.
//   * **`check_width` first, `hiergen` second.**  The rows handed in are `rows_per_token` wide and every tensor of
//     the sidecar is `width` wide, and nothing else in a run compares the two (docs §3.5.3, "Where the hierarchy
//     actually sits").  So the width is checked here, before a single float is read, and `check_width()` says which
//     of the two numbers is the odd one.
//   * **The pools come from the sidecar's shape** (`sidecar_groups`), never from a literal.
//
// Step 2 of the plan (owner, 2026-12-15) is this file plus its call site in `ink_cpu_backend.cpp`; Step 4 adds the
// CUDA call site, where the same function is called with `d_cur`.  Both are the adapter of §3.5.5 questions 2 and 3.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "strata/photon/photon_hiergen.hpp"
#include "strata/photon/photon_sidecar.hpp"

namespace ink2 {

/// How many of a chunk's tokens the summary lists by weight.  `hiergen()`'s own argument (docs §2.2, the reference's
/// `topk`); the reference runs its three condition-C cases at 8 and `photon_hiergen_test` passes 8 as well.  It is a
/// figure of the hierarchy's reporting, not of the model, so it lives with the adapter and not at a call site.
constexpr uint64_t kInkPhotonTopk = 8;

/// One call into the shared hierarchy, and why it did or did not run.
///
/// `applied` is false in four different cases, and `why` tells them apart in words: the switch is off (the usual
/// answer today), the sidecar has no geometry of its own, the rows are not as wide as the sidecar, or the shared
/// arithmetic refused something of its own.  A caller that wants to know whether the hierarchy ran reads `applied`;
/// a log line reads `why`.
struct InkPhotonHierarchy {
    bool applied = false;              ///< `out` holds a context the decode would continue from
    std::string why;                   ///< one plain sentence, the same shape the engine prints elsewhere
    strata::photon::HiergenOut out;    ///< what the shared arithmetic produced; empty and default when `applied` is false
};

/// Whether the hierarchy runs at all.  The one switch, read once: `photon_hierarchy_applied()` and nothing else.
inline bool ink_photon_hierarchy_switch() { return strata::photon::photon_hierarchy_applied(); }

/// `sc`'s rows against `engine_width`, and the sidecar's own geometry: "" when the hierarchy may run over `n_tokens`
/// rows, else the first reason it may not.  Both refusals name the figures involved.
///
/// `engine_width` is the engine's hidden size (`InkCfg::hidden` on the CPU, `kInkHidden` on the card); a 0 means the
/// engine has not read its own width yet, which is not a mismatch (see `check_width`).
inline std::string ink_photon_hierarchy_ready(const strata::photon::SidecarTensors& sc, uint64_t engine_width,
                                             size_t n_tokens) {
    if (!ink_photon_hierarchy_switch())
        return "the hierarchy is not switched on yet (photon_hierarchy_applied() is false), so the run keeps the plain path";
    if (sc.width == 0 || sc.rank == 0 || sc.chunk == 0)
        return "the sidecar carries no geometry of its own (width " + std::to_string(sc.width) + ", rank " +
               std::to_string(sc.rank) + ", chunk " + std::to_string(sc.chunk) + ")";
    if (const std::string w = strata::photon::check_width(engine_width, sc.width); !w.empty()) return w;
    if (n_tokens == 0) return "the prompt has no token, so there is nothing for the hierarchy to pool";
    return "";
}

/// How many chunks `n_tokens` tokens of prompt pool into: the body past the sidecar's `tail`, in whole chunks of the
/// sidecar's `chunk`, so a prompt of the tail's length pools nothing and one token past it pools one.  This is the
/// count `hiergen()` reaches on its own (`n_chunks = ceil(body / chunk)`); the engine asks it before the run so the
/// number it prices and reports is the number that will run, from the sidecar's own figures and no literal.
inline uint64_t ink_photon_chunks(size_t n_tokens, const strata::photon::SidecarTensors& sc) {
    if (sc.chunk == 0 || n_tokens <= sc.tail) return 0;
    const size_t body = n_tokens - sc.tail;
    return (body + sc.chunk - 1) / sc.chunk;
}

/// `rows` (the `d_cur` this engine wrote for the step, `rows_per_token` wide, `n_tokens` rows) into the shared
/// hierarchy, for `tokens[0..n_tokens)`.
///
/// This is the one path.  It does not touch the model, the slots or any of the engine's memory: it reads the sidecar
/// and the rows, calls `hiergen()` with the sidecar's own pool count, and reports.  A `false` `applied` leaves `out`
/// as `hiergen()`'s default and costs no allocation.
inline InkPhotonHierarchy ink_photon_hierarchy(const strata::photon::SidecarTensors& sc, uint64_t engine_width,
                                              const uint64_t* tokens, size_t n_tokens, const float* rows,
                                              size_t rows_per_token, uint64_t topk) {
    InkPhotonHierarchy r;
    const std::string why = ink_photon_hierarchy_ready(sc, engine_width, n_tokens);
    if (!why.empty()) {
        r.why = why;
        return r;
    }
    const std::string herr = strata::photon::hiergen(sc, strata::photon::sidecar_groups(sc), tokens, n_tokens, rows,
                                                    rows_per_token, topk, r.out);
    if (!herr.empty()) {
        r.why = herr;
        return r;
    }
    r.applied = true;
    r.why = "the hierarchy pooled " + std::to_string(r.out.chunk_count) + " chunk(s) of " +
            std::to_string(sc.chunk) + " tokens into a context of " + std::to_string(sc.prefix) + " rows";
    return r;
}

}  // namespace ink2
