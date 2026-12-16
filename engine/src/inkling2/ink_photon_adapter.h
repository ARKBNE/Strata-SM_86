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
//   * **A chunk is pooled once, and the state of a run lives in `InkPhotonRun`** (作業 2, 2026-12-16).  The reference
//     carries a `coarse` session per conversation and rolls it over at every chunk boundary (`hiergen_model.h` 630,
//     718-726, 778-786), so the per-chunk state is not a value a forward re-derives: `InkPhotonRun` holds the sidecar,
//     the positions the hierarchy has read and the latents they pooled into, `pool()` is the one place that turns rows
//     into latents and `rebuild()` the one place that turns latents into the `prefix` rows the base model reads.  `--
//     photon off` and a run with no sidecar never construct one, so neither call is reached.
//
// Step 2 of the plan (owner, 2026-12-15) is this file plus its call site in `ink_cpu_backend.cpp`; Step 4 adds the
// CUDA call site, where the same function is called with `d_cur`.  Both are the adapter of §3.5.5 questions 2 and 3.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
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

/// The part of the readiness rule that does NOT ask the switch: the sidecar's own geometry, the engine's width against
/// it, and a prompt with a token in it.  "" when the arithmetic may run over `n_tokens` rows, else the first reason it
/// may not, naming the figures.
///
/// `engine_width` is the engine's hidden size (`InkCfg::hidden` on the CPU, `kInkHidden` on the card); a 0 means the
/// engine has not read its own width yet, which is not a mismatch (see `check_width`).
///
/// Split out from `ink_photon_hierarchy_ready()` because `InkPhotonRun` needs it without the switch.  The switch is
/// the CALL SITE's decision - 作業 3 wires it into `forward_batch` - and not a property of the arithmetic, so a run
/// built while the switch is off still has to be able to pool and rebuild: otherwise the per-chunk latents of 作業 2
/// would go unexercised for the whole life of the switch, and the test of this file could only ever check sentences.
inline std::string ink_photon_geometry_ready(const strata::photon::SidecarTensors& sc, uint64_t engine_width,
                                             size_t n_tokens) {
    if (sc.width == 0 || sc.rank == 0 || sc.chunk == 0)
        return "the sidecar carries no geometry of its own (width " + std::to_string(sc.width) + ", rank " +
               std::to_string(sc.rank) + ", chunk " + std::to_string(sc.chunk) + ")";
    if (const std::string w = strata::photon::check_width(engine_width, sc.width); !w.empty()) return w;
    if (n_tokens == 0) return "the prompt has no token, so there is nothing for the hierarchy to pool";
    return "";
}

/// `sc`'s rows against `engine_width`, and the sidecar's own geometry: "" when the hierarchy may run over `n_tokens`
/// rows, else the first reason it may not.  Both refusals name the figures involved.
inline std::string ink_photon_hierarchy_ready(const strata::photon::SidecarTensors& sc, uint64_t engine_width,
                                             size_t n_tokens) {
    if (!ink_photon_hierarchy_switch())
        return "the hierarchy is not switched on yet (photon_hierarchy_applied() is false), so the run keeps the plain path";
    return ink_photon_geometry_ready(sc, engine_width, n_tokens);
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

/// The slices `hiergen()` itself pools over `n_tokens` positions, as a list: `ink_photon_chunks(n, sc)` of them, each
/// `sc.chunk` long and laid out from position `0`, the last one cut to what the prompt has.  This IS the loop of
/// `photon_hiergen.cpp` 152-158 - `lo = c * chunk`, `real = min(chunk, n - lo)` - written out, so an engine reads the
/// rows of a chunk the way the whole-prompt run reads them instead of re-deriving the rule.  The rows past the end of
/// a short prompt are `hiergen()`'s to pad (171) and nothing here pads.
///
/// **`sc.tail` is a COUNT of rows, not an offset, and that is the whole subtlety.**  `hiergen()` slices its chunks from
/// row 0 (`lo = c * chunk`, 155) and takes its `tail` from the END of the call (`tail = min(sc.tail, n)`, 128; the
/// rows themselves, `tokens + (n - tail)`, 132), so the tail's own rows are read as part of the chunks and are not
/// skipped.  A per-chunk call over ONE slice of `sc.chunk` rows therefore has `min(sc.tail, sc.chunk)` of its own tail
/// and pools `sc.chunk - min(sc.tail, sc.chunk)` rows of body - `photon_hiergen.cpp` 128-129.
///
/// The two readings agree - a per-chunk run reaching the whole-prompt `ctx` - when `sc.tail <= sc.chunk`: then
/// `min(sc.tail, sc.chunk)` is `sc.tail`, the per-chunk body starts at the row the whole-prompt body starts at, and
/// every slice is the whole-prompt call's own slice.  Both geometries the test runs are in that case - the reference's
/// `tail` 128 / `chunk` 512 and the small one's 128 / 64 - so the comparison is real and not a special case.  With
/// `tail > chunk` the two diverge and `pool()`'s guard is what a caller hears about it.
inline std::vector<std::pair<size_t, size_t>> ink_photon_chunk_slices(size_t n_tokens,
                                                                     const strata::photon::SidecarTensors& sc) {
    std::vector<std::pair<size_t, size_t>> out;
    const uint64_t n = ink_photon_chunks(n_tokens, sc);
    if (n == 0 || sc.chunk == 0) return out;
    const size_t chunk = static_cast<size_t>(sc.chunk);
    for (uint64_t c = 0; c < n; ++c) {
        // The rows of chunk `c` are `c * chunk` in, exactly as `hiergen()` reads them (155).  They are cut to the
        // prompt: a chunk that reaches past the end holds what the prompt has and `hiergen()` zero pads the rest
        // (`real`, 158; `padded`, 171), so a slice of a short prompt is shorter than `chunk` and never longer.
        const size_t lo = static_cast<size_t>(c) * chunk;
        const size_t have = (n_tokens > lo) ? n_tokens - lo : 0;
        out.emplace_back(lo, std::min<size_t>(chunk, have));
    }
    return out;
}

/// What one conversation of a run holds between two chunks (作業 2, 2026-12-16): the positions the hierarchy has read,
/// the tokens they carried, and the latents they pooled into.
///
/// The reference does not re-derive this per forward.  It carries **one `coarse` session per conversation**
/// (`build/photon-ref/hiergen_model.h` 630, sized `complete + (tail + budget + transition_tail) / chunk`), pools every
/// chunk's latents into it (`coarse.prefill_latents()` at 723 while the prompt runs, `coarse.step(summarize(…))` at 780
/// and 826 on every rollover) and reads `coarse.hidden()` on **every** `apply_parent()` (673, called at 728, 783, 830
/// and 939) to produce the `prefix` rows the base model continues from.  The tokens of the chunk that ended leave the
/// base session at the same moment (`SlotKvPages::discard_after()`, `docs/photon-context-hook.md` §6.1), so what
/// survives a rollover is exactly this.
///
/// Four rules, each of them a line of the reference or a figure of this tree:
///
///   * **The latents are appended, never replaced.**  `pool()` adds `width` values per chunk and `rebuild()` reads the
///     whole run's latents, so a second chunk's context is built over the first chunk's as well.  The one row per chunk
///     is the reference's own count: its encoder session is sized `max(1, complete + (tail + budget +
///     transition_tail) / chunk)` (630) and `coarse.prefill_latents()` flushes a batch of them at a time (723).
///   * **`rebuild()` is `condition(coarse.hidden())` (673) over the same tensors and in the same order**: the parent
///     row rmsnormed by `1.0 / max(rms, 1e-6)` first (`normalize(row, 1.0f)`, 169, 245-251), `converter_down` to the
///     rank, `converter_up` back up to `width * prefix`, the gate scaled by `prefix_gain`, the bias added, the sum over
///     the `prefix` columns divided by `embedding_rms`, rmsnormed again and cut to `prefix` (`photon_hiergen.cpp`
///     273-294 is the same chain).  The parent is the SUM over every chunk's latent, rmsnormed, because that is the
///     row the whole-prompt `hiergen()` arrives at: `matmul(out.lat32.data(), nch, converter_down, …)` (261) batches
///     every chunk's latents and `wide` (266-269) adds their `width * prefix` rows into one.  The test compares the
///     rebuild against a whole-prompt `hiergen()` over the SAME rows, which is the only check that decides this.
///   * **One chunk is `sc_.chunk` positions and the last one is the remainder**, `ink_photon_chunk_slices()` above, so
///     the slices a run hands to `pool()` are the slices the count `ink_photon_chunks()` reports come from.
///   * **Nothing here owns the sidecar.**  The run copies it in at construction, so a container closed or re-read under
///     a run cannot change the arithmetic of a chunk already pooled.  `--photon off` and a run with no sidecar never
///     construct one, so `--photon off` reaches no member of it.
class InkPhotonRun {
public:
    /// The state a slot's run starts in and `clear()` returns to: no sidecar, no width, nothing pooled.  It is a
    /// member of `CpuSlot` (`ink_cpu_backend.cpp`), which is default-constructed, copied into a vector by
    /// `slots_.resize()` and reset by `free_slot()`, so the type has to be constructible and assignable empty - and
    /// `why()` over it names the missing geometry, which is the same sentence `ink_photon_geometry_ready()` gives for
    /// a sidecar of no geometry.
    InkPhotonRun() = default;

    /// A run over a copy of `sidecar`, for a model whose embedding rows are `engine_width` wide.  The geometry is
    /// answered before a token is read: `why()` gives the same sentence `ink_photon_geometry_ready()` gives for the
    /// same three figures, so a run can be told at start-up whether the arithmetic will run over it - the switch is
    /// the call site's to ask, and is asked by `ink_photon_hierarchy_ready()` at the one place that reads the rows.
    InkPhotonRun(strata::photon::SidecarTensors sidecar, uint64_t engine_width)
        : sc_(std::move(sidecar)), width_(engine_width) {}

    /// "" when the arithmetic runs over this run's sidecar and width, else the first reason it does not.  `n_tokens` is
    /// the count the readiness rule is asked about; a caller that has not read anything yet passes 1, because a prompt
    /// with no token is refused for that and not for the geometry.
    std::string why(size_t n_tokens) const { return ink_photon_geometry_ready(sc_, width_, n_tokens); }

    bool ready(size_t n_tokens) const { return why(n_tokens).empty(); }

    /// `n_tokens` rows - `tokens[i]` with the `i`-th row of `rows`, `rows_per_token` wide - into the run's latents,
    /// and `true` when at least one chunk came out of them.
    ///
    /// `hiergen()` decides how many chunks that is, from the body: `ceil((n - min(tail, n)) / chunk)`
    /// (`photon_hiergen.cpp` 128-129, 152).  So `pool()` **appends what the call produced and keeps what it did not**,
    /// and the two cases a decode step runs into are both covered by that one sentence:
    ///
    ///   * a call of `tail` or fewer positions gives **no chunk** - the body is empty - and `pool()` answers `false`
    ///     having appended nothing, no id, no count and no sentence.  A step between two rollovers is this case, and
    ///     the context of the chunk that is running stays exactly as `rebuild()` last made it.
    ///   * a call that reaches past the tail pools the chunks the body holds and reads the rows past it as its own
    ///     chunks' rows (`photon_hiergen.cpp` 146-158: the count comes from the body, the rows from the whole call),
    ///     which is the same rule `ink_photon_chunk_slices()` lists.
    ///
    /// A short last chunk is real data and is pooled as it stands, which is what the reference does with the tokens
    /// that are left (`summarize(weights, current.data(), consumed)`, 780, 826: `consumed` is the chunk's length less
    /// `transition_tail` on the first rollover and the chunk itself after that).  The zero padding a chunk that
    /// reaches past the prompt needs is `hiergen()`'s own (`photon_hiergen.cpp` 171) and not this type's.
    bool pool(const uint64_t* tokens, size_t n_tokens, const float* rows, size_t rows_per_token) {
        if (tokens == nullptr || rows == nullptr || n_tokens == 0) return false;
        if (!ready(n_tokens)) return false;
        if (rows_per_token != sc_.width) return false;
        const uint64_t groups = strata::photon::sidecar_groups(sc_);
        if (groups == 0) return false;
        // A call with no body has nothing to append - `hiergen()`'s own `n_chunks = ceil((n - tail) / chunk)` is 0
        // (128-129, 152) - and `pool()` says so before calling, because `hiergen()` allocates `out.embeddings` of
        // `n * width` and reads `tokens[lo]` (132-135, 160) on the way to that answer, and a decode step between two
        // rollovers hands over exactly such a call.  The test's first run reached it with 64 positions against a
        // `tail` of 128 and got a `false` only after the call had already run.
        //
        // `n_tokens == tail` is the whole guard: a call of `sc.chunk` new rows has `n - min(tail, n)` rows of body,
        // which is a chunk, and that is the per-chunk case this type exists for.
        if (n_tokens == static_cast<size_t>(std::min<uint64_t>(sc_.tail, n_tokens))) return false;
        strata::photon::HiergenOut one;
        const std::string herr = strata::photon::hiergen(sc_, groups, tokens, n_tokens, rows, rows_per_token,
                                                         kInkPhotonTopk, one);
        if (!herr.empty()) return false;
        const size_t width = static_cast<size_t>(sc_.width);
        if (one.chunk_count == 0) return false;  // a call inside the tail: nothing to append, nothing moved
        const size_t have = one.lat32.size() / width;
        const size_t take = std::min<size_t>(one.chunk_count, have);
        for (size_t c = 0; c < take; ++c)
            latents_.insert(latents_.end(), one.lat32.begin() + c * width, one.lat32.begin() + (c + 1) * width);
        ids_.insert(ids_.end(), tokens, tokens + n_tokens);
        positions_read_ += n_tokens;
        chunks_pooled_ += take;
        last_why_ = "the hierarchy pooled " + std::to_string(take) + " chunk(s) of " +
                    std::to_string(n_tokens) + " position(s) into " + std::to_string(width) + " values";
        return true;
    }

    /// The context the base model continues from: the sidecar's `prefix` values, rebuilt from the latents this run has
    /// pooled.  Empty while nothing has been pooled - the first chunk's case, and the reference's own: *"The first
    /// chunk has no preceding context. It starts directly from the original token embeddings."* (730-732).
    ///
    /// `apply_parent(true)` runs once per rollover and each of those calls re-reads the encoder's row (673, 783, 830),
    /// so this is 作業 2's per-chunk context rebuild.  It is idempotent - the same latents give the same values - so a
    /// caller may call it as often as the decode calls it, and a second call with nothing pooled in between returns the
    /// same `prefix` values rather than a shorter or empty row.
    const std::vector<float>& rebuild() {
        ctx_.clear();
        const size_t width = static_cast<size_t>(sc_.width);
        const size_t rank = static_cast<size_t>(sc_.rank);
        const size_t prefix = static_cast<size_t>(sc_.prefix);
        if (latents_.empty() || width == 0 || rank == 0 || prefix == 0) return ctx_;
        if (!ready(1)) return ctx_;
        const size_t nch = latents_.size() / width;
        if (nch == 0) return ctx_;

        // The parent is the encoder's own output row: `width` values, rmsnormed by `1.0 / max(rms, 1e-6)` before the
        // converter touches them (`condition()` 169 -> `normalize(row, 1.0f)` 245-251).
        //
        // Which row: `coarse.hidden()` is the session's hidden state after every chunk has been fed in, and the
        // whole-prompt `hiergen()` of this tree reaches the same state one level down - `matmul(out.lat32.data(),
        // nch, …)` (261) runs the latents of EVERY chunk through `converter_down` as a batch, and `wide` (266-269)
        // adds one (width * prefix,) row per chunk into one row.  `rebuild()` is that chain over the one parent, so
        // the parent is the SUM over every chunk's latent, rmsnormed: the chunk axis of `hiergen()` moved into the
        // row it produces.  Reading the last chunk alone - the reading this file carried until 2026-12-16 - gives a
        // different number, and the test's own whole-prompt comparison is what says so.
        std::vector<float> parent(width, 0.0f);
        for (size_t c = 0; c < nch; ++c)
            for (size_t i = 0; i < width; ++i)
                parent[i] = static_cast<float>(static_cast<double>(parent[i]) +
                                               static_cast<double>(latents_[c * width + i]));
        double acc = 0.0;
        for (size_t i = 0; i < width; ++i) {
            const double v = static_cast<double>(parent[i]);
            acc += v * v;
        }
        const double pfactor = 1.0 / std::max(std::sqrt(acc / static_cast<double>(width)), 1e-6);
        for (size_t i = 0; i < width; ++i)
            parent[i] = static_cast<float>(static_cast<double>(parent[i]) * pfactor);

        // `converter_down` (width, rank) and `converter_up` (rank, width * prefix), one row each, accumulated in
        // double - `matmul()` of `photon_hiergen.cpp` 69-78 over the one parent, which is the same arithmetic the
        // reference's `multiply()` (155, 161, 170, 176) runs.
        std::vector<float> wide, expanded;
        matmul_rows(parent.data(), 1, width, sc_.converter_down.data(), rank, wide);
        matmul_rows(wide.data(), 1, rank, sc_.converter_up.data(), width * prefix, expanded);

        // `wide[w * prefix + p] * gate * prefix_gain + bias` summed over the `p` columns, divided by `embedding_rms`
        // (`photon_hiergen.cpp` 273-287; `condition()` 181 for the gate-and-bias form).  The gate is indexed by
        // `(w, p)` through the same flat index both files use, `w * prefix + p`.  The sum over `c` of `hiergen()`'s
        // 266-269 is already in `wide`, because the parent carried every chunk.
        const double rms = static_cast<double>(sc_.embedding_rms.empty() ? 1.0f : sc_.embedding_rms[0]);
        std::vector<double> ctx(width, 0.0);
        for (size_t w = 0; w < width; ++w) {
            double s = 0.0;
            for (size_t p = 0; p < prefix; ++p) {
                const size_t flat = w * prefix + p;
                const double gain = static_cast<double>(sc_.converter_gate[flat]) * sc_.prefix_gain;
                s += static_cast<double>(expanded[flat]) * gain + static_cast<double>(sc_.converter_bias[flat]);
            }
            ctx[w] = s / rms;
        }
        // rmsnorm over all `width` values (eps 1e-6, `photon_hiergen.cpp` 62-66) and THEN the cut to `prefix`, in that
        // order: the normalisation is over the whole row in both files and `ctx_rms` is taken over the cut, so cutting
        // first would move every value.
        double sum = 0.0;
        for (size_t w = 0; w < width; ++w) sum += ctx[w] * ctx[w];
        const double denom = std::sqrt(sum / static_cast<double>(width) + 1e-6);
        std::vector<float> normed(width, 0.0f);
        for (size_t w = 0; w < width; ++w) normed[w] = static_cast<float>(ctx[w] / denom);
        const size_t take = std::min(prefix, normed.size());
        ctx_.assign(normed.begin(), normed.begin() + take);
        ++rebuilds_;
        last_why_ = "the context was rebuilt from " + std::to_string(nch) + " chunk(s) of latents into " +
                    std::to_string(take) + " row(s)";
        return ctx_;
    }

    /// The rows the base model continues a step from, at the position the owner decided (作業 3, **(b)** - the
    /// token-embedding position, `docs/photon-context-hook.md` §1.3 and §6): one row per position of this step, taken
    /// from the slot's context where the slot has one and from the row the engine looked up where it has not.
    ///
    /// **The rows are written out as the hierarchy produced them and are not re-normalised.**  §5.2 measured it on
    /// `ref-q4`'s stored `expected.json`: `ctx` and `embedding_rms * ctx` are the same numbers to the last bit (rel_l2
    /// exactly 0, which is only possible at `embedding_rms = 1` - and it is, `[1]` in that case's `shapes`), while a
    /// second `rmsnorm` moves the rows by **8.670e-02 rel_l2**, three orders past condition C's tolerance.  The figure
    /// is general only where `embedding_rms` says so, so the rule carries its own number and is not stated as a law:
    /// a case whose `embedding_rms` is not 1 needs the same three figures again before the same claim is made for it.
    ///
    /// The first chunk has no context and takes the engine's own row: *"The first chunk has no preceding context. It
    /// starts directly from the original token embeddings."* (`build/photon-ref/hiergen_model.h` 730-732), and
    /// `apply_parent()` is skipped for it.  A slot with nothing pooled therefore gets `engine_rows` back, which is the
    /// byte-identical path - the same rows the embed step wrote, in the same order.
    ///
    /// `slots[i]` is the slot position `i` of the step belongs to and `-1` a position no slot owns, which keeps the
    /// engine's own row rather than being guessed at.  `contexts[s]` is that slot's context row - `rebuild()`'s own
    /// output, which is `sc.prefix` values long and is copied and not pointed at, because `rebuild()` returns a
    /// reference into a member the next call overwrites.  `out` is `engine_rows`' own length, so a caller that passes
    /// `engine_rows` back in gets the untouched path.
    ///
    /// The copy takes the context's own length and not `rows_per_token`: a context shorter than a row writes its own
    /// values at the start of the position and leaves the rest of that row as the lookup wrote it, which is what the
    /// reference does (`apply_parent()` writes the `prefix` rows of a chunk, `hiergen_model.h` 728-736) and what a
    /// `prefix` below the model's `width` has to do.  Measured in `ink_photon_adapter_test` item 10: the first value a
    /// position holds is the context's and the first value past it is the engine's own.
    ///
    /// The loop is over the POSITIONS of the step, one per entry of `slots`, and every position of a slot reads that
    /// slot's context - which is the call site's own shape (`ink_cpu_backend.cpp` 526-536 builds one context per
    /// position and one slot id per position, and a batched step gives every token of a request the same context).
    /// `slots` is walked as positions, not as slots: an earlier draft took `contexts.size()` as the loop bound, which
    /// is one per SLOT, and a two-slot step of four positions then wrote slot 0's context into three of them and left
    /// the fourth on the engine's own - the figure the test measured (`out[1] 1.010000` against `ctx 1.003057`).
    static void inject_rows(const std::vector<int>& slots, const std::vector<float>& engine_rows,
                            size_t rows_per_token, const std::vector<std::vector<float>>& contexts,
                            std::vector<float>& out) {
        out.assign(engine_rows.begin(), engine_rows.end());   // the plain path, row for row, and every row of it
        if (rows_per_token == 0) return;
        for (size_t i = 0; i < slots.size(); ++i) {
            const size_t at = i * rows_per_token;
            if (at + rows_per_token > out.size()) break;
            const int s = slots[i];
            if (s < 0 || static_cast<size_t>(s) >= contexts.size()) continue;   // no slot, or a slot with no context
            const size_t have = contexts[static_cast<size_t>(s)].size();
            if (have == 0 || have > rows_per_token) continue;      // nothing pooled, or a row of another width
            const size_t take = std::min(have, out.size() - at);
            std::memcpy(out.data() + at, contexts[static_cast<size_t>(s)].data(), take * sizeof(float));
        }
    }

    /// The bookkeeping a report and the budget test read: how many positions were read into latents, how many chunks
    /// that was, how many times the context was rebuilt, and the three buffers.
    uint64_t positions_read() const noexcept { return positions_read_; }
    uint64_t chunks_pooled() const noexcept { return chunks_pooled_; }
    uint64_t rebuilds() const noexcept { return rebuilds_; }

    /// The sidecar's own `chunk` and `tail`, the two figures a caller needs to know WHEN a rollover is.  They are
    /// exposed and not re-derived at a call site because both are the sidecar's and both are read by `pool()`'s own
    /// guard and by `hiergen()`'s own `n_chunks`, so a caller that computed them from something else would be counting
    /// a different chunk than the one that pools.
    uint64_t chunk() const noexcept { return sc_.chunk; }
    uint64_t tail() const noexcept { return sc_.tail; }

    /// A chunk rollover: whether this run has just read a whole chunk it did not read before, `true` for the ONE call
    /// that finds out - and then `true` again after the next whole chunk, because `chunks_seen_` is a count and not a
    /// latch.  A run that reads one position per step reaches this on every `chunk`-th step; a run that pools three
    /// chunks in one call passes it once with `chunks_pooled_` up by three, which is what `rebuild()`'s own contract
    /// gives (`rebuild()` re-reads every chunk the run holds) and what the reference does on the same call.
    ///
    /// The edge is `chunks_pooled_` and not `positions_read_`, and the difference is one whole chunk.  `pool()` appends
    /// the chunks the body holds, `ceil((n - min(tail, n)) / chunk)` of them (`photon_hiergen.cpp` 128-129, 152), so
    /// `positions_read_ / chunk` reaches a new value on the step that only pools the `tail` positions the last chunk
    /// left over: a run of `chunk + tail` positions per chunk passes that figure with nothing pooled, and the K/V of a
    /// chunk still being written would be dropped one step early.  `chunks_pooled_` counts what `pool()` appended, which
    /// is the reference's own condition - `current.size() == threshold` with `threshold = chunk`
    /// (`hiergen_model.h` 777-778) - and the `rolling_tail` half of the reference's threshold is how many tokens it
    /// keeps in flight and not a figure of the hierarchy, so it is `pool()`'s guard and not this counter.
    ///
    /// `--photon off` never reaches any of it: a slot's run is never built without a sidecar, so `pool()` is never
    /// called, `chunks_pooled_` stays 0, and a caller asking after the first step gets `false`.
    bool chunk_crossed() {
        if (chunks_pooled_ == chunks_seen_) return false;
        chunks_seen_ = chunks_pooled_;
        return true;
    }
    const std::vector<float>& ctx() const { return ctx_; }
    const std::vector<float>& latents() const { return latents_; }
    const std::vector<uint64_t>& ids() const { return ids_; }
    const strata::photon::SidecarTensors& sidecar() const { return sc_; }
    const std::string& last_why() const { return last_why_; }

    /// The run's own bookkeeping gone, the sidecar and the width kept: what a new conversation in the same slot starts
    /// from, and what `CpuBackend::reset_slot()` reaches (作業 3's drop of the previous chunk's KV - `SlotKvPages::
    /// discard_after()` - is the K/V half of the same event and is called beside it).
    void clear() {
        latents_.clear();
        ids_.clear();
        ctx_.clear();
        positions_read_ = 0;
        chunks_pooled_ = 0;
        rebuilds_ = 0;
        chunks_seen_ = 0;
        last_why_.clear();
    }

private:
    /// `y[m * n + j] = sum_k x[m * k + k'] * w[k' * n + j]` for `m` rows, `w` (k, n) row-major as every sidecar tensor
    /// is: the arithmetic of `photon_hiergen.cpp` 69-78 with the row loop of `rebuild()` inside it, in double and
    /// rounded out, so a rebuild and a whole-prompt `hiergen()` agree on the order and not merely on the result.
    static void matmul_rows(const float* x, size_t m, size_t k, const float* w, size_t n, std::vector<float>& y) {
        y.assign(m * n, 0.0f);
        for (size_t r = 0; r < m; ++r)
            for (size_t j = 0; j < n; ++j) {
                double s = 0.0;
                for (size_t q = 0; q < k; ++q)
                    s += static_cast<double>(x[r * k + q]) * static_cast<double>(w[q * n + j]);
                y[r * n + j] = static_cast<float>(s);
            }
    }

    strata::photon::SidecarTensors sc_;  ///< this run's own copy, read once at construction
    uint64_t width_ = 0;                 ///< the engine's hidden size, checked against `sc_.width` by `why()`
    std::vector<float> latents_;         ///< (chunks * width,) F32, appended by `pool()`
    std::vector<uint64_t> ids_;          ///< the positions the hierarchy has read, in order
    std::vector<float> ctx_;             ///< (prefix,) the values of the last `rebuild()`
    uint64_t positions_read_ = 0;
    uint64_t chunks_pooled_ = 0;
    uint64_t rebuilds_ = 0;
    uint64_t chunks_seen_ = 0;   ///< how many pooled chunks `chunk_crossed()` has already answered for
    std::string last_why_;
};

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
