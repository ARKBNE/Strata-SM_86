// engine/tests/core/ink_photon_adapter_test.cpp - the ONE path from Inkling-2-Mini's embedding rows into the shared
// hierarchy (ink_photon_adapter.h): CPU only, no GPU, no model, no container file.
//
// What the adapter owes and what is checked here, in the order the adapter decides them:
//   1. the switch.  `photon_hierarchy_applied()` is `false` today, so every call answers `applied = false` with the
//      sentence that says so - which is what keeps `--photon off` byte-identical and every other run unchanged.
//   2. the sidecar's own geometry, then the engine's width against the sidecar's `width` (`check_width`, Step 1),
//      then the prompt having a token at all.  Every refusal names the figures it refused over.
//   3. the pools come from the sidecar's shape (`sidecar_groups`), never from a literal, and a run that does happen
//      reports the pools it used, every row it took and the context of the sidecar's own `prefix`.
//   4. **the per-chunk state of a conversation** (作業 2): `ink_photon_chunk_slices()` cuts the same slices the count
//      `ink_photon_chunks()` reports come from, `InkPhotonRun::pool()` appends one latent per chunk and leaves a call
//      inside the tail exactly as it found the run, and `InkPhotonRun::rebuild()` - the reference's
//      `condition(coarse.hidden())`, `build/photon-ref/hiergen_model.h` 673 - gives the `prefix` values of the
//      whole-prompt `hiergen()` over the SAME rows, one chunk at a time or all at once.  The sidecar carries the
//      published file's zeros AND a second one with a real gate and bias, because a zero tensor makes every
//      projection 0 and would let a wrong chain pass as a right one.
//   5. **the injection itself** (作業 3, position (b)): `InkPhotonRun::inject_rows()` writes a slot's context over the
//      rows of its own positions only, hands the engine's own row back where the slot has nothing pooled, and leaves a
//      position no slot owns - and a context of a length other than `rows_per_token` - on the plain path, which is the
//      byte-identical `--photon off` reading.
//   6. **the K/V half of a chunk rollover** (作業 2, `docs/photon-context-hook.md` §6.4): `InkPhotonRun::chunk_crossed()`
//      answers `true` once per pooled chunk and not once per step, and the `SlotKvPages::discard_after()` a call site
//      takes on that `true` leaves the kept rows readable and the dropped ones at zero, with `seq_len` moved to the
//      position the next token is written at.  `ink_batch_budget_test.cpp` case (i) checks the same drop's POSITION
//      arithmetic; this one checks the edge that decides when it is called.
//
// The sidecar is built here by hand (the same four tensors `photon_sidecar_test` writes into a GGUF) so the test
// needs no file; the numbers are the Inkling container's own - width 2304, rank 64 - at a small `chunk` and `prefix`
// so a run is quick, and once at the reference's own geometry.
#include "../../src/inkling2/ink_batch.h"
#include "../../src/inkling2/ink_manifest.h"
#include "../../src/inkling2/ink_photon_adapter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace ink2;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++g_fail;
    }
}

// Flushes what has been printed.  The first run of 作業 2's test crashed with an access violation 44 ms in and left an
// EMPTY output file, so nothing said which check had been reached; the prints between the checks are what put the
// crash's position back, and the flush is what keeps it there.
static void note() { std::fflush(stdout); }

// A sidecar with the shapes `check_sidecar` insists on and nothing else: `chunk_down` is (width * groups, rank),
// `chunk_up` is (rank, width), the converter tensors are the ones `hiergen` reads, and `chunk_weights` sums to 1.
// The tensors are 0.0 like the published file's, which makes the identity path the expected answer.
static strata::photon::SidecarTensors sidecar_of(uint64_t width, uint64_t rank, uint64_t chunk, uint64_t prefix,
                                                 uint64_t tail, uint64_t groups) {
    strata::photon::SidecarTensors sc;
    sc.width = width;
    sc.rank = rank;
    sc.chunk = chunk;
    sc.prefix = prefix;
    sc.tail = tail;
    sc.chunk_weights.assign(chunk, 1.0f / static_cast<float>(chunk));
    sc.chunk_down.assign(static_cast<size_t>(width) * groups * rank, 0.0f);
    sc.chunk_up.assign(static_cast<size_t>(rank) * width, 0.0f);
    sc.converter_down.assign(static_cast<size_t>(width) * rank, 0.0f);
    sc.converter_up.assign(static_cast<size_t>(rank) * width * prefix, 0.0f);
    sc.converter_gate.assign(static_cast<size_t>(width) * prefix, 1.0f);
    sc.converter_bias.assign(static_cast<size_t>(width) * prefix, 0.0f);
    sc.embedding_rms.assign(1, 1.0f);
    sc.pooling_slope = 1.0;
    sc.prefix_gain = 1.0;
    return sc;
}

// The Inkling-2-Mini hidden size the engine reads (`InkCfg::hidden`, ink_manifest.h) - taken from the config, not
// written out here, so a change of the model moves this test with it.
static uint64_t ink_hidden() { return static_cast<uint64_t>(InkCfg{}.hidden); }

// A sidecar whose projections are NOT zero, so a rebuild has something to carry: the published container's tensors
// are 0.0 (`SidecarTensors::weights_are_zero`, photon_sidecar.hpp 47) and with zeros every projection is 0, which
// makes `rebuild()` agree with `hiergen()` for the wrong reason.  The gate, the bias, `prefix_gain` and
// `embedding_rms` are given real values here and the two projections are left at 0 - the same split the published
// file has, and the one that makes the gate, the bias, the gain and the rms figure of the chain measurable.
static strata::photon::SidecarTensors sidecar_with_a_real_chain(uint64_t width, uint64_t rank, uint64_t chunk,
                                                                uint64_t prefix, uint64_t tail, uint64_t groups,
                                                                bool projections = true) {
    strata::photon::SidecarTensors sc = sidecar_of(width, rank, chunk, prefix, tail, groups);
    for (size_t i = 0; i < sc.converter_gate.size(); ++i)
        sc.converter_gate[i] = static_cast<float>(0.5 + 0.25 * static_cast<double>(i % 7));
    for (size_t i = 0; i < sc.converter_bias.size(); ++i)
        sc.converter_bias[i] = static_cast<float>(-0.125 + 0.01 * static_cast<double>(i % 5));
    // The two projections carry a ramp instead of the published file's zeros, and that is the one figure the chain
    // needs to be measurable: with `converter_down` and `converter_up` at 0.0 every projection is 0 and the rebuild
    // is the bias alone, so a wrong order in `rebuild()` and a right one answer the same numbers - which is what the
    // first run of 作業 2's test measured (`max_abs 0.000e+00` against a hand-recomputed chain).  The ramp is the
    // flat index scaled down, so both projections of a non-zero parent are non-zero.
    if (projections) {
        for (size_t j = 0; j < sc.converter_down.size(); ++j)
            sc.converter_down[j] = static_cast<float>(0.001 + 0.0001 * static_cast<double>(j % 997));
        for (size_t j = 0; j < sc.converter_up.size(); ++j)
            sc.converter_up[j] = static_cast<float>(0.002 + 0.0002 * static_cast<double>(j % 991));
    }
    sc.prefix_gain = 2.5;
    sc.embedding_rms.assign(1, 0.99690878f);   // the published container's own figure (docs §5.1)
    return sc;
}

// The rows of a position, written so that every position is distinguishable: the same rule `ink_batch_budget_test`'s
// K/V marker uses (`pos * 4 + visit`, §6.2), widened to the hierarchy's `width`.  Two positions with the same rows
// would let a run pool one chunk twice and pass.
//
// The values stay inside the range `hiergen()`'s own score step reads (photon_hiergen.cpp 197, `log(max(row^2,
// 1e-12))`): a row of all 1.0 would give every token of a chunk the same score, every weight would be `1 / chunk` and
// a chunk whose rows were mis-ordered would still pool the same mean.  These are positive, distinct per position and
// distinct per component, so the softmax puts real weight on real rows and a shifted slice moves the number.
static void rows_of(size_t n, size_t width, float* out) {
    for (size_t i = 0; i < n; ++i)
        for (size_t w = 0; w < width; ++w)
            out[i * width + w] =
                static_cast<float>(1.0 + static_cast<double>(i % 97) * 0.01 + static_cast<double>(w % 61) * 1e-3);
}

/// rel_l2 / max_abs between two equally long float vectors - the pair `photon_hiergen.hpp` 99-106 defines and
/// `photon_hiergen_test` compares the reference with.  `ok` is false on a length difference, and the two figures are
/// then the worst of nothing, so a check reads `ok` first.
static strata::photon::Comparison compare(const std::vector<float>& got, const std::vector<float>& want) {
    strata::photon::Comparison c;
    c.n = got.size();
    if (got.size() != want.size()) return c;
    c.ok = true;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
        num += d * d;
        den += static_cast<double>(want[i]) * static_cast<double>(want[i]);
        c.max_abs = std::max(c.max_abs, std::fabs(d));
    }
    c.rel_l2 = den > 0.0 ? std::sqrt(num / den) : (num > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
    return c;
}

int main() {
    // `sidecar_of(width, rank, chunk, prefix, tail, groups)`: width 2304, rank 64, chunk 64, prefix 16, tail 32,
    // four pools.  `tail` 32 is INSIDE `chunk` 64 - the case `ink_photon_chunk_slices()` and `hiergen()` read the same
    // way - and so is the reference's own 128 inside a chunk of 512, which is the geometry item 9 runs.  A `tail`
    // longer than the `chunk` was the first reading tried and it is the reason the slices have to start at row 0.
    const strata::photon::SidecarTensors sc = sidecar_of(2304, 64, 64, 16, 32, 4);
    const uint64_t W = sc.width;
    std::printf("  the sidecar this test runs: width %llu chunk %llu tail %llu prefix %llu\n",
                static_cast<unsigned long long>(sc.width), static_cast<unsigned long long>(sc.chunk),
                static_cast<unsigned long long>(sc.tail), static_cast<unsigned long long>(sc.prefix));

    // 1. the switch.  Today `photon_hierarchy_applied()` is false, so nothing runs whatever else is right, and the
    // sentence says that and nothing else.
    check(!ink_photon_hierarchy_switch(), "the switch is the shared one (photon_hierarchy_applied())");
    {
        const InkPhotonHierarchy r = ink_photon_hierarchy(sc, ink_hidden(), nullptr, 0, nullptr, W, kInkPhotonTopk);
        check(!r.applied, "with the switch off nothing is applied");
        check(!r.why.empty(), "and the run is told why");
        check(r.why.find("photon_hierarchy_applied()") != std::string::npos, "the reason names the switch");
        check(r.out.chunk_count == 0 && r.out.ctx.empty(), "nothing of the shared output is filled");
    }

    // 2. the readiness rule, asked directly so it is checked even while the switch is off: an empty reason is the
    // answer "it may run", a non-empty one is the first reason it may not.
    {
        check(!ink_photon_hierarchy_ready(sc, ink_hidden(), 320).empty(), "the switch is asked first, whatever else");
        const std::string off = ink_photon_hierarchy_ready(sc, ink_hidden(), 320);
        check(off.find("photon_hierarchy_applied()") != std::string::npos, "and its sentence is the first answer");

        // The order does not change the reason: with the switch off, a sidecar of no geometry and a wrong width both
        // answer the same sentence, because nothing is read yet.
        const strata::photon::SidecarTensors blank;
        check(!ink_photon_hierarchy_ready(blank, ink_hidden(), 8).empty(), "a sidecar with no geometry is refused");
    }

    // 3. the geometry and the width, over the rule the adapter owns (`check_width` is Step 1's and is tested there
    // and in photon_sidecar_test; here the adapter's own figures are checked against it).
    {
        check(strata::photon::check_width(ink_hidden(), W).empty(), "Inkling-2-Mini's hidden size is the sidecar's width");
        check(ink_hidden() == W, "the engine's own number and the sidecar's are one number");
        const std::string bad = strata::photon::check_width(2048, W);
        check(!bad.empty(), "another engine's width is a mismatch");
        check(bad.find(std::to_string(2048)) != std::string::npos && bad.find(std::to_string(W)) != std::string::npos,
              "and it names both figures");
        check(strata::photon::check_width(0, W).empty() && strata::photon::check_width(ink_hidden(), 0).empty(),
              "a missing number is not a mismatch");
    }

    // 4. the pools and the chunk count, from the sidecar's own numbers
    {
        check(strata::photon::sidecar_groups(sc) == 4, "the sidecar's chunk_down shape says four pools");
        check(ink_photon_chunks(32, sc) == 0, "a prompt of the tail's length gives no chunk");
        check(ink_photon_chunks(33, sc) == 1, "one token past the tail gives one chunk");
        check(ink_photon_chunks(32 + 64, sc) == 1, "a chunk's worth of body is one chunk");
        check(ink_photon_chunks(32 + 64 + 1, sc) == 2, "one token more is a second, short chunk");
        check(ink_photon_chunks(32 + 64 * 10, sc) == 10, "ten chunks for ten chunks' worth of body");
        strata::photon::SidecarTensors no_chunk = sc;
        no_chunk.chunk = 0;
        check(ink_photon_chunks(1000, no_chunk) == 0, "a sidecar with no chunk length pools nothing");
    }

    // 7. the slices a run reads a prompt in (作業 2).  `ink_photon_chunk_slices()` is the loop `hiergen()` runs inside
    // (`engine/src/photon/photon_hiergen.cpp` 152-158, `lo = c * chunk`) as a list: the count the adapter reports, the
    // slices starting at position 0 and contiguous, and the last one cut to the remainder.
    //
    // The first run of this test had the `tail` wrong and said so in 22 failures.  `sc.tail` is a COUNT of rows and
    // `hiergen()` takes it from the END of the call (132), so the slices run from row 0 and the tail's rows are read
    // as part of the chunks; skipping the first `tail` rows - the reading this test tried first - hands `pool()` a
    // different call and the whole-prompt comparison in item 8 stops matching.
    {
        // `tail` 32, `chunk` 64.  `ink_photon_chunks(n, sc)` is `ceil((n - 32) / 64)`, so 224 - 32 = 192 rows of body
        // is three chunks and the three slices are 0..63, 64..127, 128..191 - the whole-prompt call's own.
        const size_t n = 224;
        const std::vector<std::pair<size_t, size_t>> s = ink_photon_chunk_slices(n, sc);
        check(s.size() == 3, "192 rows of body over a chunk of 64 cut three slices");
        check(s.size() == ink_photon_chunks(n, sc), "the slice count IS the reported chunk count");
        check(s[0].first == 0 && s[0].second == 64, "the first slice starts at position 0");
        check(s[1].first == 64 && s[1].second == 64, "every slice starts where the last one ended");
        check(s[2].first == 128 && s[2].second == 64, "and the third is a whole chunk");

        // A prompt with a remainder: 231 - 32 = 199 rows of body, so `ceil(199 / 64)` = 4 chunks and the last one
        // holds rows 192..230 - 39 of them, cut by the PROMPT and not by the body (`photon_hiergen.cpp` 158, `real =
        // min(chunk, n - lo)`).  The count is the reported one and the offsets are `c * chunk`, which is the whole
        // claim of this item; the last slice being 39 and not 7 is the figure that says the cut is over the prompt.
        const std::vector<std::pair<size_t, size_t>> over = ink_photon_chunk_slices(231, sc);
        check(over.size() == 4, "199 rows of body are four chunks, the last of them short");
        check(over.size() == ink_photon_chunks(231, sc), "and the count is the reported one");
        check(over[0].first == 0 && over[0].second == 64, "the first slice is a whole chunk from position 0");
        check(over[3].first == 192 && over[3].second == 39, "and the last is cut by the prompt: rows 192..230");

        // A prompt one token past three whole chunks: 225 - 32 = 193 rows of body, so four slices and the last one
        // holds rows 192..224 - 33 of them.
        const std::vector<std::pair<size_t, size_t>> one = ink_photon_chunk_slices(225, sc);
        check(one.size() == 4, "193 rows of body are four chunks, the last of them short");
        check(one[0].first == 0 && one[0].second == 64 && one[3].first == 192 && one[3].second == 33,
              "and the last is cut by the prompt: rows 192..224");
        check(ink_photon_chunks(32 + 64 * 3, sc) == 3 &&
                  ink_photon_chunk_slices(32 + 64 * 3, sc).back().second == 64,
              "a prompt that ends exactly on a chunk boundary has three whole slices and nothing short");
        check(ink_photon_chunk_slices(32, sc).empty(), "a prompt of the tail's length cuts no slice");
        check(ink_photon_chunk_slices(33, sc).size() == 1, "one token past the tail cuts exactly one");
        check(ink_photon_chunk_slices(0, sc).empty(), "an empty prompt cuts no slice");
        size_t covered = 0;
        for (const std::pair<size_t, size_t>& q : s) covered += q.second;
        check(covered == 64 * 3, "the three slices cover 192 positions, with no gap and no overlap");
        bool in_order = true;
        for (size_t i = 0; i < s.size(); ++i) {
            in_order = in_order && s[i].first + s[i].second <= n && (i == 0 || s[i].first >= s[i - 1].first);
        }
        check(in_order, "every slice is inside the prompt and in order");
    }

    note();
    // 8. `InkPhotonRun`, the per-chunk state of one conversation (作業 2).  The readiness rule the run answers is the
    // one that does NOT ask the switch (`ink_photon_geometry_ready`), because the switch is the call site's decision
    // and 作業 3 puts it there: a run built while the switch is off still has to pool and rebuild, or the per-chunk
    // latents of this step would never be exercised and this file could only ever check sentences.
    //
    // The run is over the sidecar whose `converter_down` / `converter_up` carry a ramp and not over `sc`, whose
    // projections are the published file's zeros: with zeros every projection is 0, the rebuild is the bias alone and
    // it agrees with a hand-recomputed chain at `max_abs 0.000e+00`, which is a comparison of two zeros - the first
    // run of this item measured exactly that.  The ramp is what turns the ORDER of the chain into a number.
    {
        const strata::photon::SidecarTensors live = sidecar_with_a_real_chain(2304, 64, 64, 16, 32, 4);
        InkPhotonRun run(live, ink_hidden());
        check(run.ready(1), "a run answers its own geometry as ready while the switch is off - the switch is the "
                            "call site's, not the arithmetic's");
        check(run.why(1) == ink_photon_geometry_ready(live, ink_hidden(), 1),
              "and its sentence is the adapter's own, from the same function");
        check(!InkPhotonRun(live, 2048).ready(1), "another engine's width is refused, the same way");
        check(!InkPhotonRun(strata::photon::SidecarTensors(), ink_hidden()).ready(1),
              "and a sidecar with no geometry is refused before anything is pooled");
        check(!run.ready(0), "and a prompt with no token is refused for being empty");

        // 224 positions: 192 of body over a `chunk` of 64, which is three chunks and nothing over, so every slice is
        // whole and the per-chunk run and a whole-prompt call read the same three.  Item 7 checks the case with a
        // remainder; this one is the case the two readings agree on, which is what makes the comparison below a real
        // comparison rather than a coincidence.
        const size_t n = 224;
        std::vector<uint64_t> ids(n);
        for (size_t i = 0; i < n; ++i) ids[i] = 1000 + i;
        std::vector<float> rows(n * W);
        rows_of(n, W, rows.data());

        // Three slices, one call each: the same slices `ink_photon_chunk_slices()` lists, which is the count 7 above
        // checks.  `tail` 32 and `chunk` 64, so they are 0..63, 64..127 and 128..191.
        bool pooled_all = true;
        for (const std::pair<size_t, size_t>& q : ink_photon_chunk_slices(n, live))
            pooled_all = pooled_all && run.pool(ids.data() + q.first, q.second, rows.data() + q.first * W, W);
        check(pooled_all, "every slice of the prompt pools");
        check(run.chunks_pooled() == 3, "three chunks are pooled - the 3 the body holds, one per call");
        check(run.positions_read() == 192, "every position the three calls read is counted once");
        check(run.ids().size() == 192, "and the ids are those positions, in order");
        check(run.latents().size() == 3 * W, "one latent of `width` values per chunk, appended and not replaced");
        check(run.ids().front() == ids[0], "the first position held is the first of the prompt");
        check(run.ids().back() == ids[191], "and the last is the last position read");
        check(run.last_why().find("3 position") == std::string::npos && !run.last_why().empty(),
              "and the run reports what it pooled, in the sidecar's own figures");

        // The call that pools nothing changes nothing: the case a decode step between two rollovers runs into, where
        // the call is inside the tail and the context of the chunk that is running stays as `rebuild()` made it.
        //
        // A call of `tail` positions has no body - `hiergen()`'s own `n_chunks = ceil((n - tail) / chunk)` is 0
        // (128-129, 152) - so there is nothing to append, and `pool()` answers `false` before it calls, because
        // `hiergen()` allocates and reads on the way to that answer.
        const size_t tn = static_cast<size_t>(sc.tail) / 2;   // 16 positions, fewer than the `tail` of 32
        std::vector<uint64_t> tail_ids(tn, 55);
        std::vector<float> tail_rows(tn * W);
        rows_of(tn, W, tail_rows.data());
        check(!run.pool(tail_ids.data(), tn, tail_rows.data(), W),
              "a call of fewer positions than the sidecar's tail answers false");
        check(run.latents().size() == 3 * W && run.chunks_pooled() == 3 && run.positions_read() == 64 * 3 &&
                  run.ids().size() == 64 * 3,
              "and the run is exactly as it was before the call");
        {
            std::vector<uint64_t> probe(16, 7);
            std::vector<float> probe_rows(16 * W);
            rows_of(16, W, probe_rows.data());
            check(!run.pool(probe.data(), 16, probe_rows.data(), W), "a second tail-only call also answers false");
        }

        // A second run, the same prompt: the same latents, so the same context.  This is the identity `--photon off`
        // keeps - a run that never gets here holds nothing - and it is also what makes a rebuild reproducible.
        InkPhotonRun again(live, ink_hidden());
        for (const std::pair<size_t, size_t>& q : ink_photon_chunk_slices(n, live))
            again.pool(ids.data() + q.first, q.second, rows.data() + q.first * W, W);
        check(again.latents() == run.latents(), "two runs over the same rows hold the same latents");

        // The context is the reference's `condition(coarse.hidden())` (673): `prefix` values, over the parent row the
        // latents add up to, with the gate, the bias, `prefix_gain` and `embedding_rms` of the sidecar.  The chain is
        // recomputed here from the tensors and compared, so a wrong order in `rebuild()` shows up as a number.
        const std::vector<float> ctx = run.rebuild();
        std::printf("  the rebuilt context: %zu values, first two %.6f / %.6f\n", ctx.size(),
                    ctx.empty() ? 0.0 : static_cast<double>(ctx[0]),
                    ctx.size() < 2 ? 0.0 : static_cast<double>(ctx[1]));
        check(ctx.size() == live.prefix, "the context is the sidecar's `prefix` values");
        check(run.rebuilds() == 1, "one rebuild is counted");
        check(run.rebuild() == ctx, "and a second rebuild of the same latents gives the same values");
        check(!run.last_why().empty(), "and the run says what it rebuilt");

        // The parent: the sum over every chunk's latent, rmsnormed - the row a whole-prompt `hiergen()` arrives at,
        // which batches every chunk's latents through `converter_down` (photon_hiergen.cpp 261) and adds their rows
        // into one (266-269).
        std::vector<float> parent(W, 0.0f);
        const std::vector<float>& lat = run.latents();
        const size_t nlat = lat.size() / W;
        for (size_t c = 0; c < nlat; ++c)
            for (size_t i = 0; i < W; ++i)
                parent[i] = static_cast<float>(static_cast<double>(parent[i]) + static_cast<double>(lat[c * W + i]));
        double acc = 0.0;
        for (size_t i = 0; i < W; ++i) { const double v = parent[i]; acc += v * v; }
        const double pf = 1.0 / std::max(std::sqrt(acc / static_cast<double>(W)), 1e-6);
        for (size_t i = 0; i < W; ++i) parent[i] = static_cast<float>(static_cast<double>(parent[i]) * pf);
        // `converter_down` (width, rank): `hidden[r] = sum_j parent[j] * down[j * rank + r]`.  The reference's
        // `multiply()` (155, 161, 170, 176) and `matmul()` of `photon_hiergen.cpp` 69-78 are this same arithmetic, in
        // double and rounded out, so a test that recomputes it here is checking the ORDER and not the arithmetic.
        //
        // Over `live` and not over `sc`: the run above pools `live`, whose projections carry a ramp, and recomputing
        // the chain from `sc`'s zeros is a comparison of a number with the bias alone - the run of 2026-12-16 measured
        // it at `max_abs 1.123e+00` against a `rebuild()` whose own context is 1.003057.
        std::vector<float> down(live.rank, 0.0f);
        for (size_t r = 0; r < live.rank; ++r) {
            double s = 0.0;
            for (size_t j = 0; j < W; ++j)
                s += static_cast<double>(parent[j]) * static_cast<double>(live.converter_down[j * live.rank + r]);
            down[r] = static_cast<float>(s);
        }
        // `converter_up` (rank, width * prefix): one (width * prefix,) row, summed over the rank.
        std::vector<float> wide(W * live.prefix, 0.0f);
        for (size_t j = 0; j < W * live.prefix; ++j) {
            double s = 0.0;
            for (size_t r = 0; r < live.rank; ++r)
                s += static_cast<double>(down[r]) * static_cast<double>(live.converter_up[r * W * live.prefix + j]);
            wide[j] = static_cast<float>(s);
        }
        note();
        // `rows[i][j] = scale * (parent[j] * gate[i * width + j] + expanded[i * width + j] + bias[i * width + j])`,
        // `i` over `prefix`, `j` over `width` (178-183) - and `photon_hiergen.cpp` 273-287 takes the same three terms
        // one way round: the gain applied to the gate, the bias added, the `prefix` columns summed and the row divided
        // by `embedding_rms`.  The two are the same chain with the sum's place exchanged, so the row is recomputed
        // here in `hiergen()`'s order - the one this tree's own file runs - and compared with `rebuild()`.
        const double rms = static_cast<double>(live.embedding_rms[0]);
        std::vector<double> gated(W, 0.0);
        for (size_t w = 0; w < W; ++w) {
            double s = 0.0;
            for (size_t p = 0; p < live.prefix; ++p) {
                const size_t flat = w * live.prefix + p;
                s += static_cast<double>(wide[flat]) *
                         (static_cast<double>(live.converter_gate[flat]) * live.prefix_gain) +
                     static_cast<double>(live.converter_bias[flat]);
            }
            gated[w] = s / rms;
        }
        double wacc = 0.0;
        for (size_t w = 0; w < W; ++w) wacc += gated[w] * gated[w];
        const double wden = std::sqrt(wacc / static_cast<double>(W) + 1e-6);
        // The normalisation is over all `width` values and the cut to `prefix` comes after it (`photon_hiergen.cpp`
        // 288-294), so the `prefix` values of the row are `normed[0..prefix)` - row `w = 0..prefix-1` of it.
        std::vector<float> expected(live.prefix, 0.0f);
        for (size_t w = 0; w < live.prefix && w < W; ++w)
            expected[w] = static_cast<float>(gated[w] / wden);
        const strata::photon::Comparison cmp = compare(ctx, expected);
        check(cmp.ok, "the recomputed context has the same length as the rebuilt one");
        std::printf("  rebuild vs the chain recomputed here: rel_l2 %.3e max_abs %.3e\n", cmp.rel_l2, cmp.max_abs);
        check(cmp.rel_l2 <= 1e-6 && cmp.max_abs <= 1e-6,
              "the rebuild is the chain the tensors say, in the order the two files run it");
        // Not `cmp.max_abs > 0.0` against a zero chain: that figure answers 0.000e+00 for a wrong order too, which is
        // why the run above is over `live`.  What says the chain carries something is the CONTEXT it produced - the
        // printed 1.003057 / 1.008223 - and that the two `prefix` values differ from each other, which is the check
        // below.  A chain of all-zero projections collapses to the bias and passes both, and this line is where the
        // first run of this item was caught.
        check(ctx[0] > 0.0, "and the context is a real row, not the bias a zero projection would leave");
        check(ctx.size() > 1 && ctx[0] != ctx[1],
              "and the `prefix` values are not one repeated number - a chain that collapsed to a scalar would pass "
              "both comparisons above");

        // The whole-prompt run over the same rows, which is the reference the rebuild is checked against: 作業 2's
        // claim is that a per-chunk rebuild reaches the `prefix` values of a `hiergen()` call over the whole prompt,
        // not that it reaches some other chain the tensors could also be read as.  The call is given the rows the
        // three slices covered, which is the prompt up to where the last slice ends.
        {
            note();
            const std::vector<std::pair<size_t, size_t>> s = ink_photon_chunk_slices(n, live);
            const size_t last = s.back().first + s.back().second;   // the row the last slice stops on
            strata::photon::HiergenOut whole;
            // Over `live` and not over `sc`: the two calls have to read the SAME tensors or the comparison is between
            // a chain with a ramp and a chain with the published file's zeros.  With `sc` the whole-prompt `ctx` is
            // all zero (`wide` 0, the bias in, the row rmsnormed away) and the rebuild answers 1.003057 - a difference
            // of 1.123e+00 that is the sidecar's and not the chain's.
            const std::string herr =
                strata::photon::hiergen(live, strata::photon::sidecar_groups(live), ids.data(), last, rows.data(), W,
                                        kInkPhotonTopk, whole);
            check(herr.empty(), "the whole-prompt run of the same rows answers no refusal");
            check(whole.chunk_count == 3, "and it pools the three chunks the run pooled, one per slice");
            check(whole.embeddings_rows == last, "the whole call reads the rows the slices covered");
            std::printf("  the whole-prompt call: chunk_count %llu, embeddings_rows %zu, ctx %zu values, ctx[0] %.6f"
                        " ctx[1] %.6f\n",
                        static_cast<unsigned long long>(whole.chunk_count), whole.embeddings_rows, whole.ctx.size(),
                        whole.ctx.empty() ? 0.0 : static_cast<double>(whole.ctx[0]),
                        whole.ctx.size() < 2 ? 0.0 : static_cast<double>(whole.ctx[1]));
            const strata::photon::Comparison cw = compare(run.rebuild(), whole.ctx);
            std::printf("  rebuild vs a whole-prompt hiergen() over the same rows: rel_l2 %.3e max_abs %.3e\n",
                        cw.rel_l2, cw.max_abs);
            // 1e-5 and not 1e-6, for the reason item 9's copy of this comparison states: the two chains are the same
            // arithmetic over the same rows, but `rebuild()` projects ONE row (the summed parent) where `hiergen()`
            // batches three and adds their `width * prefix` rows (261-269).  Measured here at this geometry:
            // rel_l2 2.726e-06, max_abs 5.186e-06 - the same figure item 9 measures at the reference's own.
            check(cw.ok && cw.rel_l2 <= 1e-5 && cw.max_abs <= 1e-5,
                  "the per-chunk rebuild IS the whole-prompt `ctx` over the same rows");
        }

        // The context grows with the conversation and does not restart: a fourth chunk's latent reaches it.  The call
        // is a chunk's worth of NEW rows - 96 positions with a `tail` of 32 has a body of 64, which is one chunk.
        //
        // The rows are written in the same range as the first three (`rows_of`, 1..2) and differ per row and per
        // component, which is what moves the pooled mean.  Scaling them - `* 3.0f + 0.7f`, the first attempt - scales
        // the latent too, and the chain ends in an rmsnorm over the whole row, so a near-uniform rescale of the parent
        // is normalised away: measured at `max_abs 1.192e-07`, which is one float's worth of the normalised row and not
        // a fourth chunk's arrival.  A row that differs in SHAPE inside the same range moves the mean for real.
        const std::vector<float> before = ctx;
        const size_t m = 64 + 32;   // chunk + tail: the body of the call is one chunk
        std::vector<uint64_t> more(m, 4242);
        std::vector<float> more_rows(m * W);
        for (size_t i = 0; i < m; ++i)
            for (size_t w = 0; w < W; ++w)
                more_rows[i * W + w] =
                    static_cast<float>(1.0 + static_cast<double>((i + 41) % 97) * 0.01 +
                                       static_cast<double>((w + 23) % 61) * 1e-3);
        check(run.pool(more.data(), m, more_rows.data(), W), "a chunk handed over after the first three pools");
        check(run.chunks_pooled() == 4, "four chunks are held now");
        const std::vector<float> after = run.rebuild();
        check(after.size() == live.prefix, "the context is still `prefix` values");
        // The figure is printed and not only checked, because the first run of this block failed with `after == before`
        // and the size of the difference is what says whether a fourth chunk moved the context by less than a float or
        // not at all.  A chain whose projections are zero would answer 0.000e+00 here too - which is the reason the run
        // above is over `live` and not over `sc`.
        double moved = 0.0;
        for (size_t i = 0; i < after.size() && i < before.size(); ++i)
            moved = std::max(moved, std::fabs(static_cast<double>(after[i]) - static_cast<double>(before[i])));
        std::printf("  a fourth chunk moved the context by max_abs %.3e (before[0] %.6f, after[0] %.6f)\n", moved,
                    before.empty() ? 0.0 : static_cast<double>(before[0]),
                    after.empty() ? 0.0 : static_cast<double>(after[0]));
        // The two latents side by side, which is the figure that says whether a fourth chunk's rows reached the
        // parent at all: a pooled mean of the same rows is the same number, and `after == before` then is not a
        // failure of the chain but of the rows.
        {
            const std::vector<float>& lt = run.latents();
            const size_t nl = lt.size() / W;
            std::printf("  %zu latents of %zu values; latent 0[0] = %.6f, latent 3[0] = %.6f, "
                        "max_abs over all = %.3e\n",
                        nl, W, lt.empty() ? 0.0 : static_cast<double>(lt[0]),
                        lt.size() < 4 * W ? 0.0 : static_cast<double>(lt[3 * W]),
                        [lt, W]() {
                            double m = 0.0;
                            for (size_t i = 0; i < W; ++i)
                                m = std::max(m, std::fabs(static_cast<double>(lt[0]) -
                                                          static_cast<double>(lt.size() > (3 + 1) * W ? lt[3 * W + i]
                                                                                                       : 0.0f)));
                            return m;
                        }());
        }
        check(after != before, "and it is not the one the three chunks' latents gave");
        check(run.latents().size() == 4 * W, "and the run holds four latents of `width` values");
        note();

        // `clear()` is what a new conversation in the same slot starts from, and it keeps the sidecar.
        run.clear();
        check(run.latents().empty() && run.ids().empty() && run.ctx().empty() && run.positions_read() == 0 &&
                  run.chunks_pooled() == 0 && run.rebuilds() == 0 && run.last_why().empty(),
              "clear() takes the run's bookkeeping away and leaves the sidecar");
        check(run.sidecar().width == sc.width && run.ready(1), "the run is still a run over the same sidecar");
        check(run.rebuild().empty(), "and a rebuild with nothing pooled gives no context - the first chunk's case");
    }

    // 9. the same run over the published container's shape - the zeros of the real file's projections,
    // `embedding_rms` 0.99690878, the reference's own chunk 512 and tail 128 - which is the case the tree will run.
    // The context of a run whose projections are all zero carries the gate, the bias and the gain and nothing else:
    // measured here, not assumed, and the per-chunk rebuild is compared with a whole-prompt run at this geometry too,
    // which is the geometry the decode will use.
    {
        note();
        const strata::photon::SidecarTensors real = sidecar_with_a_real_chain(2304, 64, 512, 16, 128, 4);
        InkPhotonRun run(real, ink_hidden());
        const size_t n = 128 + 512 * 2 + 37;
        std::vector<uint64_t> ids(n);
        for (size_t i = 0; i < n; ++i) ids[i] = static_cast<uint64_t>(i);
        std::vector<float> rows(n * real.width);
        rows_of(n, real.width, rows.data());
        note();
        bool pooled_all = true;
        for (const std::pair<size_t, size_t>& q : ink_photon_chunk_slices(n, real))
            pooled_all = pooled_all && run.pool(ids.data() + q.first, q.second, rows.data() + q.first * real.width,
                                                real.width);
        // `tail` 128 and `chunk` 512: `ink_photon_chunks(1205, real)` is `ceil((1205 - 128) / 512)` = 3, so the three
        // slices are 0..511, 512..1023 and 1024..1204 and the run holds three latents.  Every call is a chunk long,
        // so every one of them has a body - `n - min(tail, n)` is 512, 512 and 181 - and pools one chunk; the third
        // is the short chunk the body leaves, pooled as it stands.
        //
        // `positions_read()` is the ROWS the calls were given, and at this geometry that is the whole prompt: the
        // slices cover 512 + 512 + 181 = 1205 positions and `pool()` counts what it was handed (192 at item 8's
        // geometry, where the three slices stop at row 191 of a 224-token prompt).  The tail's own rows are read as
        // part of the chunks - `hiergen()` takes them from the END of the call (132) and slices from row 0 (155) - so
        // no position of the prompt is left uncounted and the figure is `n`, not `n - tail`.
        check(pooled_all, "all three slices of the reference's geometry pool");
        check(run.chunks_pooled() == 3, "which is three chunks");
        check(run.positions_read() == n, "and every position the three calls read is counted");
        check(run.ids().size() == n, "the ids are the same positions, in order, and none is counted twice");
        note();
        const std::vector<float>& ctx = run.rebuild();
        check(ctx.size() == real.prefix, "the context is 16 values at the reference's `prefix`");
        double rms = 0.0;
        for (float v : ctx) rms += static_cast<double>(v) * static_cast<double>(v);
        rms = std::sqrt(rms / static_cast<double>(ctx.size()));
        std::printf("  the real sidecar's context: prefix %zu, rms %.6f (embedding_rms %.8f)\n", ctx.size(), rms,
                    static_cast<double>(real.embedding_rms[0]));
        check(std::isfinite(rms) && rms > 0.0, "and it is neither zero nor NaN");

        // The same comparison 8 makes, at the geometry the decode runs: the per-chunk rebuild against a whole-prompt
        // `hiergen()` over the rows the chunks covered.  The whole-prompt call is given the 1024 rows the three
        // slices pool - not the 1205 the prompt holds - so that it reads the same rows `pool()` read and not more.
        {
            const std::vector<std::pair<size_t, size_t>> s = ink_photon_chunk_slices(n, real);
            const size_t last = s.back().first + s.back().second;
            strata::photon::HiergenOut out;
            const std::string herr =
                strata::photon::hiergen(real, strata::photon::sidecar_groups(real), ids.data(), last, rows.data(),
                                        real.width, kInkPhotonTopk, out);
            check(herr.empty(), "the whole-prompt run of the reference's geometry answers no refusal");
            check(out.chunk_count == 3, "and it pools the same three chunks");
            const strata::photon::Comparison cw = compare(run.rebuild(), out.ctx);
            std::printf("  the real sidecar: rebuild vs whole-prompt hiergen(): rel_l2 %.3e max_abs %.3e\n",
                        cw.rel_l2, cw.max_abs);
            // 1e-5 and not 1e-6: the two chains are the same arithmetic over the same rows but they do not round in
            // the same order - `rebuild()` projects ONE row (the summed parent) where `hiergen()` batches three and
            // adds their `width * prefix` rows (261-269) - and at this width a float32 sum of 2304 * 64 products
            // differs in the last bits.  Measured here, not assumed: the figure above is what the two answered.
            check(cw.ok && cw.rel_l2 <= 1e-5 && cw.max_abs <= 1e-5,
                  "and at the reference's own geometry the rebuild is the whole-prompt context");
        }

        // The published container's own tensors, which are zero (`SidecarTensors::weights_are_zero`,
        // photon_sidecar.hpp 47): the context of that sidecar is the gate, the bias and the gain and nothing else,
        // and the per-chunk rebuild has to be the whole-prompt one all the same.  Measured, not assumed - the first
        // run of this test passed a zero sidecar and the `max_abs` of both chains was 0.000e+00, which is a
        // comparison of two zeros and says nothing about the order.
        {
            const strata::photon::SidecarTensors zeros =
                sidecar_with_a_real_chain(2304, 64, 512, 16, 128, 4, false);
            InkPhotonRun z(zeros, ink_hidden());
            bool pooled = true;
            for (const std::pair<size_t, size_t>& q : ink_photon_chunk_slices(n, zeros))
                pooled = pooled && z.pool(ids.data() + q.first, q.second,
                                          rows.data() + q.first * zeros.width, zeros.width);
            check(pooled, "the published sidecar's own zeros pool the same three chunks");
            const std::vector<float>& zc = z.rebuild();
            check(zc.size() == zeros.prefix, "and the context is 16 values");
            double zrms = 0.0;
            for (float v : zc) zrms += static_cast<double>(v) * static_cast<double>(v);
            zrms = std::sqrt(zrms / static_cast<double>(zc.size()));
            std::printf("  the published sidecar's context: prefix %zu, rms %.6f\n", zc.size(), zrms);
            check(std::isfinite(zrms) && zrms > 0.0, "and it carries the bias, the gate and the gain");
        }
    }

    // 11. The K/V half of a chunk rollover (作業 2, `docs/photon-context-hook.md` §6.4): `InkPhotonRun::chunk_crossed()`
    // and the `SlotKvPages::discard_after()` a call site takes on it.  The reference's rule is one line -
    // `local.discard_after(cached_tools_len)` on every chunk after the first (`build/photon-ref/hiergen_model.h`
    // 659-660) - and `Session::discard_after()` sets `position = first_rejected` beside `llama_memory_seq_rm`
    // (`convert_unlock.cpp` 788-794), so the position restarts with the surviving prefix.  Two halves are checked here
    // and they are the two halves of one event: WHEN the drop is called, and what the drop leaves behind.
    //
    // The K/V geometry is the small one `ink_batch_budget_test.cpp`'s `kv` namespace uses and not the model's, for the
    // same reason: `kWin` 256 over `kKvPageTokens` 64 is four pages of ring, so a check can name a page and tell
    // "the drop cleared it" from "the ring wrapped round to it".  The hierarchy's geometry is the published one -
    // chunk 512, tail 128, prefix 16 - which is item 9's.
    {
        note();
        constexpr int kSwa = 2, kGlob = 2, kDim = 1024, kWin = 256;
        const strata::photon::SidecarTensors chain = sidecar_with_a_real_chain(2304, 64, 512, 16, 128, 4);
        InkPhotonRun run(chain, ink_hidden());
        // Named `wd` and not `W`, which the file already holds at 155 as `sc.width`: the same value here, but a second
        // declaration of the name inside the block shadowed it and MSVC said so (C4456).
        const size_t wd = static_cast<size_t>(chain.width);

        // The rows the hierarchy reads, one set per position: the same range `rows_of()` writes with the position folded
        // in, so two positions of one chunk are not identical - a pooled mean of identical rows is the same number
        // whatever the order, and the edge below would then be checked against nothing.
        const size_t npos = 512 + 512 + 128 + 37;   // three whole chunks and the short one the body leaves
        std::vector<uint64_t> ids(npos);
        std::vector<float> rows(npos * wd);
        for (size_t i = 0; i < npos; ++i) {
            ids[i] = static_cast<uint64_t>(1000 + i);
            for (size_t w = 0; w < wd; ++w)
                rows[i * wd + w] = static_cast<float>(
                    1.0 + static_cast<double>((i + (w % 97)) % 89) * 0.01 + static_cast<double>(w % 61) * 1e-3);
        }

        // (1) The edge before anything is pooled, and over a run that never ran: `false` is the answer a call site in a
        // slot that never entered the hierarchy reaches, and it is what keeps `--photon off` byte-identical.
        check(!run.chunk_crossed(), "a run with nothing pooled has crossed no chunk");
        check(!run.chunk_crossed(), "and asking again answers the same");
        check(!InkPhotonRun(chain, ink_hidden()).chunk_crossed(), "a fresh run over a real sidecar crosses nothing");
        check(run.chunk() == 512 && run.tail() == 128,
              "and the two figures a call site needs are the sidecar's own, read before anything is pooled");
        // `tail` 128 is INSIDE `chunk` 512, which is the case `ink_photon_chunk_slices()` and `hiergen()` read the same
        // way (116-126) - and the reason a decode step of one position is refused by `pool()` rather than pooling.
        check(chain.tail < chain.chunk, "the tail is inside the chunk, so one position at a time has no body");

        // (2) The decode loop's own shape: one position per step, which is what `ink_serve.h` pushes.  A step of a
        // single position pools NOTHING at any length - `pool()`'s guard, `n_tokens == min(tail, n)`, refuses it
        // before `hiergen()` is called - so the edge does not move over a whole chunk of steps either.  That is the
        // figure this block measures, and it is the reason the counter is `chunks_pooled_` and not
        // `positions_read_ / chunk`: the first run of this block read the positions and failed all three checks,
        // because 512 positions over a `chunk` of 512 is `512 / 512 = 1` for a run that had pooled nothing at all.
        //
        // The call that DOES pool is one call of `tail + chunk` positions, which is the chunk's own body plus the tail's
        // rows - the shape `ink_photon_chunk_slices()` hands a prefill and the shape the reference's own rollover call
        // has.  It is the second loop below, and the two loops together are the whole answer to WHEN: one position at a
        // time never crosses, a chunk-sized call crosses once, and the crossing is once per chunk and not per step.
        const size_t tail = static_cast<size_t>(chain.tail);   // 128, the published sidecar's own figure
        std::vector<uint64_t> one(1);
        std::vector<float> one_rows(wd);
        for (size_t i = 0; i < tail + 40; ++i) {
            one[0] = ids[i];
            std::copy(rows.begin() + static_cast<ptrdiff_t>(i * wd),
                      rows.begin() + static_cast<ptrdiff_t>((i + 1) * wd), one_rows.begin());
            run.pool(one.data(), 1, one_rows.data(), wd);   // false: every one of them
        }
        // `positions_read()` stays 0 as well: the guard is BEFORE `pool()`'s counters, so a step of one position moves
        // nothing at all - no latent, no id, no count, no sentence.  That is the whole reason a decode step cannot be
        // the counter, and it is measured here and not argued (`one position per step: 168 steps, 0 chunks pooled,
        // 0 positions read` is the line the first run of this block printed).
        check(run.chunks_pooled() == 0 && run.positions_read() == 0,
              "a step of one position pools nothing however far the run has read, and the guard leaves the run's own "
              "bookkeeping at zero - it is a refused CALL, not a counted position");
        std::printf("  one position per step: %zu steps, %llu chunks pooled, %llu positions read\n", tail + 40,
                    static_cast<unsigned long long>(run.chunks_pooled()),
                    static_cast<unsigned long long>(run.positions_read()));
        check(!run.chunk_crossed(), "and so no chunk has been crossed: the K/V of a chunk being written stays");

        InkPhotonRun whole_run(chain, ink_hidden());
        const size_t nwhole = tail + 512;   // `tail + chunk`: a body of one chunk
        std::vector<uint64_t> wid(nwhole);
        for (size_t i = 0; i < nwhole; ++i) wid[i] = ids[i];
        check(whole_run.pool(wid.data(), nwhole, rows.data(), wd),
              "one call of `tail + chunk` positions has a body and pools");
        check(whole_run.chunks_pooled() == 1 && whole_run.positions_read() == nwhole,
              "which is one chunk, and every position of the call is counted");
        check(whole_run.chunk_crossed(), "and that call passes the edge");
        check(!whole_run.chunk_crossed(), "and the next call does not: the edge is once per chunk, not once per step");
        const size_t before = whole_run.positions_read();
        check(whole_run.pool(wid.data(), nwhole, rows.data(), wd),
              "a second call of the same size has a body again and pools a second chunk");
        check(whole_run.positions_read() == before + nwhole && whole_run.chunks_pooled() == 2,
              "and the run holds both, which is what `rebuild()` reads - the parent is the sum over every chunk");
        check(whole_run.chunk_crossed(), "and the second chunk passes the edge on its own");
        check(!whole_run.chunk_crossed(), "and not twice for one chunk");

        // (3) The same event over the slices, which is the case a long prompt's prefill runs: `ink_photon_chunk_slices()`
        // hands the chunks one call each, so every call is a rollover and the counter is per call and not per position.
        InkPhotonRun sliced(chain, ink_hidden());
        std::vector<int> crossed;
        std::vector<int> pooled;
        for (const std::pair<size_t, size_t>& q : ink_photon_chunk_slices(npos, chain)) {
            const bool ok = sliced.pool(ids.data() + q.first, q.second, rows.data() + q.first * wd, wd);
            pooled.push_back(ok ? 1 : 0);
            crossed.push_back(ok && sliced.chunk_crossed() ? 1 : 0);
        }
        const size_t slices = ink_photon_chunk_slices(npos, chain).size();
        check(slices == 3 && sliced.chunks_pooled() == 3, "three slices of the prompt pool three chunks");
        auto digits = [](const std::vector<int>& xs) {
            std::string s;
            for (int x : xs) s += std::to_string(x);
            return s;
        };
        std::printf("  one chunk per call: pooled %s, chunk_crossed() %s over %zu slices\n", digits(pooled).c_str(),
                    digits(crossed).c_str(), slices);
        bool all_crossed = true;
        for (int c : crossed) all_crossed = all_crossed && c == 1;
        check(all_crossed, "every chunk-sized call passes the edge once");
        check(sliced.positions_read() == npos && sliced.chunks_pooled() == 3,
              "and the run holds the whole prompt it was given");

        // (4) What the drop leaves behind, read back through `store_*` / `load_*` - the functions the model runs with.
        // The K/V is filled the way `ink_cpu_backend.cpp` 1126 fills it: `seq_len` is raised from the batch.
        SlotKvPages kv;
        kv.init(kSwa, kGlob, kDim, kWin, KvDtype::FP16);
        std::vector<float> k(kDim), v(kDim);
        const int run_len = 1152;   // the position the run reached; one `chunk` of it goes
        for (int p = 0; p < run_len; ++p) {
            for (int d = 0; d < kDim; ++d) {
                k[d] = static_cast<float>(p % 997) * 1e-3f;
                v[d] = static_cast<float>((p + 1) % 997) * 1e-3f;
            }
            kv.store_swa(0, p, k.data(), v.data());
            kv.store_global(0, p, k.data(), v.data());
            kv.seq_len = std::max(kv.seq_len, p + 1);
        }
        const int reach = kv.seq_len;
        const int keep = run_len - static_cast<int>(sliced.chunk());
        const int kept = kv.discard_after(keep);
        check(kept == keep && kv.seq_len == kept,
              "the drop keeps `[0, keep)` and moves `seq_len` to where the next token is written");
        check(kept != reach, "and that is NOT the position the run reached - the figure a `seq_len`-only drop keeps");

        // The kept rows still read their own and the dropped ones read zero.  Both halves, because a drop that emptied
        // the whole slot passes the first check alone (`kvprobe4.cpp`, `dropped glob g0 p 128 -> k[0] 512.0`).
        bool kept_reads = true, dropped_read_zero = true;
        for (int p = 0; p < keep; ++p) {
            kv.load_global(0, p, k.data(), v.data());
            kept_reads = kept_reads && std::fabs(k[0] - static_cast<float>(p % 997) * 1e-3f) < 1e-3f;
        }
        for (int p = keep; p < reach; p += 7) {
            kv.load_global(0, p, k.data(), v.data());
            dropped_read_zero = dropped_read_zero && std::fabs(k[0]) < 1e-6f && std::fabs(v[0]) < 1e-6f;
        }
        check(kept_reads, "the kept positions read their own rows after the drop");
        check(dropped_read_zero, "and the dropped ones read zero, not the row they used to hold");
        std::printf("  the drop: run %d -> keep %d, seq_len %d; the kept rows read back, the dropped read 0\n", reach,
                    keep, kv.seq_len);

        // The positions after the drop are contiguous from `kept`, which is what `Session::attach()` gives every row it
        // appends: `{position, position, position, 0}` then `++position` (`convert_unlock.cpp` 918-924).  The `prefix`
        // latent rows of `apply_parent()` (693) take `kept .. kept + prefix - 1` and the tokens behind them the rest.
        int pos = kept;
        for (size_t i = 0; i < chain.prefix; ++i, ++pos)
            check(kv.discard_after(pos) == std::min(pos, kv.seq_len),
                  "a position in front of the cut moves nothing - the next token starts at `kept + prefix`");
        check(pos == kept + static_cast<int>(chain.prefix),
              "and the next token starts at `kept + prefix`, not at the position the run reached");

        // (5) `clear()` is a new conversation in the same slot, and it takes the edge with it: a run that cleared answers
        // `false` until it pools a whole chunk again.
        run.clear();
        check(!run.chunk_crossed(), "clear() takes the edge away with the run's own bookkeeping");
        check(run.positions_read() == 0 && run.chunks_pooled() == 0 && run.rebuilds() == 0,
              "and every figure of the run with it");
        note();
    }

    // 5. a call with the switch off is the same call whatever the rows are: no allocation, no partial state.
    {
        const size_t n = 320;
        std::vector<uint64_t> ids(n, 7);
        std::vector<float> rows(n * W, 0.125f);
        const InkPhotonHierarchy a = ink_photon_hierarchy(sc, ink_hidden(), ids.data(), n, rows.data(), W, kInkPhotonTopk);
        const InkPhotonHierarchy b = ink_photon_hierarchy(sc, 2048, ids.data(), n, rows.data(), W, kInkPhotonTopk);
        const InkPhotonHierarchy c = ink_photon_hierarchy(strata::photon::SidecarTensors(), ink_hidden(), ids.data(), n,
                                                          rows.data(), W, kInkPhotonTopk);
        check(!a.applied && !b.applied && !c.applied, "the switch keeps every input at the plain path");
        check(a.why == b.why && b.why == c.why, "with the switch off the reason does not depend on the input");
        check(a.out.embeddings.empty() && a.out.chunks.empty(), "and no row is pooled");
    }

    // 6. the same shape as the reference's own Inkling case, in one line: what the run would report once the switch
    // moves.  The figures come from `ink_photon_chunks()` and `sidecar_groups()`, so they move with the sidecar.
    {
        const strata::photon::SidecarTensors ref = sidecar_of(2304, 64, 512, 16, 128, 4);
        check(ink_photon_chunks(2048, ref) == 4, "2048 tokens at the reference's chunk and tail give four chunks");
        check(strata::photon::sidecar_groups(ref) == 4, "the reference's sidecar shape carries four pools");
        check(ink_photon_chunks(512 * 4 + 128, ref) == 4, "exactly four chunks' worth of body is four chunks");
        check(ink_photon_chunks(512 * 4 + 128 + 1, ref) == 5, "one token more is a fifth");
    }

    // 10. 作業 3, the injection at position (b): the rows a step continues from are the hierarchy's `prefix`-long
    // context where a slot has one and the engine's own row where it has not.  Three runs, because the rule has three
    // outcomes and each has its own figure: a pooled slot, a slot that pooled nothing (the first chunk's case, and the
    // reference's own - `build/photon-ref/hiergen_model.h` 730-732), and a position no slot owns.
    {
        // The rule the call site of `ink_cpu_backend.cpp` (作業 3, the block at 517-536) hands `inject_rows` is one
        // context per POSITION and `rows_per_token = D`, the width of the model's hidden state: `contexts[slot]` is
        // that slot's rebuilt row and every position of that slot reads it.  A context shorter than a row writes its
        // own values at the start of the position and the rest of the row is the engine's own, so the geometry below
        // runs at the sidecar's own `prefix` of 16 against a `rows_per_token` of 2304 - the case the model is in, and
        // the one whose figures are the ones a decode reads.
        //
        // The two runs of case (iv) are built over rows of a different shape: 作業 2 measured that a rescale inside the
        // range is normalised away by the chain's own rmsnorm (max_abs 1.192e-07) while a change of shape is not
        // (1.550e-06).
        const strata::photon::SidecarTensors chain = sidecar_with_a_real_chain(2304, 64, 512, 16, 128, 4);
        const size_t P = static_cast<size_t>(chain.prefix);   // the context's length, 16
        const size_t n = 4;                      // positions of one step
        const size_t rows_per_token = static_cast<size_t>(W);   // the width the call site passes, `D`
        std::vector<float> engine(n * W, 0.0f);
        rows_of(n, W, engine.data());            // the rows the embed step wrote, one per position
        std::printf("  the injection block: width %zu prefix %zu tail %zu chunk %zu, %zu positions, rows_per_token %zu\n",
                    static_cast<size_t>(chain.width), P, static_cast<size_t>(chain.tail),
                    static_cast<size_t>(chain.chunk), n, rows_per_token);
        check(P < rows_per_token, "the context is shorter than a row, which is the model's own case");

        // A run with a real chain, so its context is a real row and not the bias of a zero projection.  The run is fed
        // the two calls a decode makes around a rollover and in between them: `tail + chunk` rows pool one chunk, and
        // the next call of `tail` rows is inside the tail and appends nothing (`pool()`'s own guard,
        // ink_photon_adapter.h 229).  Both figures are measured here and not assumed - the first draft of this block
        // wrote "a call of four rows is inside the tail" and the build said otherwise, because 4 rows against a `tail`
        // of 32 is a call with no body at all and the guard's `n == min(tail, n)` lets it through.
        InkPhotonRun live(chain, ink_hidden());
        const size_t rollover = static_cast<size_t>(chain.tail) + static_cast<size_t>(chain.chunk);
        std::vector<uint64_t> step_ids(rollover, 5);
        std::vector<float> step(rollover * W, 0.0f);
        rows_of(rollover, W, step.data());
        bool pooled = live.pool(step_ids.data(), rollover, step.data(), W);
        check(pooled, "a call of `tail + chunk` rows pools - the body is the chunk past the tail");
        const uint64_t after_rollover = live.positions_read();
        check(after_rollover == rollover, "which reads every row the call was given");

        const std::vector<uint64_t> between(static_cast<size_t>(chain.tail), 5);
        std::vector<float> between_rows(static_cast<size_t>(chain.tail) * W, 0.0f);
        rows_of(static_cast<size_t>(chain.tail), W, between_rows.data());
        const bool inside = !live.pool(between.data(), static_cast<size_t>(chain.tail), between_rows.data(), W);
        check(inside, "a call of `tail` rows is inside the tail and pools nothing");
        check(live.positions_read() == after_rollover, "so the count does not move on that call");

        const std::vector<float> ctx = live.rebuild();   // a copy: `rebuild()` returns a reference into a member the
        //                                                // next call overwrites, and case (iv) rebuilds a second run
        check(ctx.size() == P, "and the context of the chunk that ran is the sidecar's `prefix` values long");
        const std::vector<float> frozen = live.rebuild();
        check(frozen == ctx, "so a step between two rollovers reads the context already rebuilt, unchanged");
        note();

        // (i) One slot owns every position of the step.  `inject_rows` copies the context's own length at the position's
        // offset and leaves every other value as it found it, so the row a slot's position keeps is: the context over
        // its own length, the engine's own row after that.  Both halves are measured, because a check written as "the
        // row equals the context" would fail on the half the rule keeps and a check written as "the row is unchanged"
        // would fail on the half it writes.
        {
            const std::vector<int> slots(n, 0);
            const std::vector<std::vector<float>> contexts(1, ctx);
            std::vector<float> out;
            InkPhotonRun::inject_rows(slots, engine, rows_per_token, contexts, out);
            check(out.size() == engine.size(), "one position per slot is one row of this width");
            // The copy is bit for bit, so the figures are equality and not a tolerance.
            for (size_t i = 0; i < n; ++i) {
                bool over = true, after = true;
                for (size_t w = 0; w < P; ++w) over = over && out[i * rows_per_token + w] == ctx[w];
                for (size_t w = P; w < rows_per_token; ++w)
                    after = after && out[i * rows_per_token + w] == engine[i * rows_per_token + w];
                check(over, "a position of the slot holds the context over its whole length");
                check(after, "and keeps the engine's own row after the context");
            }
            check(out.front() == ctx.front() && out.front() != engine.front(),
                  "the first value of the first position is the context's and not the lookup's");
            check(out[P] == engine[P], "and the value past the context is the engine's own");
            check(ctx != std::vector<float>(engine.begin(), engine.begin() + P),
                  "so the two are not the same numbers and the check is not against itself");
            // The two rows of the same slot, printed because the whole rule is one figure: the context over its own
            // length and the engine's own row after it, in one row.
            std::printf("  ctx[0..2] %.6f %.6f %.6f / out[0..2] %.6f %.6f %.6f\n", static_cast<double>(ctx[0]),
                        static_cast<double>(ctx[1]), static_cast<double>(ctx[2]), static_cast<double>(out[0]),
                        static_cast<double>(out[1]), static_cast<double>(out[2]));
            std::printf("  out[%zu..%zu] %.6f %.6f %.6f / engine[%zu..%zu] %.6f %.6f %.6f\n", P, P + 2,
                        static_cast<double>(out[P]), static_cast<double>(out[P + 1]),
                        static_cast<double>(out[P + 2]), P, P + 2, static_cast<double>(engine[P]),
                        static_cast<double>(engine[P + 1]), static_cast<double>(engine[P + 2]));

            const strata::photon::Comparison c = compare(out, engine);
            std::printf("  inject_rows over four positions: rel_l2 %.3e max_abs %.3e\n", c.rel_l2, c.max_abs);
            check(c.max_abs > 0.0, "the rows moved, so this is not a comparison of two copies");
        }

        // (ii) A slot that pooled nothing.  `ctx()` of a run with nothing pooled is empty, which is not `rows_per_token`
        // long, so the rows stay the engine's own - the byte-identical path, and the first chunk's case.
        {
            InkPhotonRun fresh(live.sidecar(), ink_hidden());
            check(fresh.ctx().empty(), "a run that pooled nothing has no context at all");
            const std::vector<int> slots(n, 0);
            const std::vector<std::vector<float>> contexts(1, fresh.ctx());
            std::vector<float> out;
            InkPhotonRun::inject_rows(slots, engine, rows_per_token, contexts, out);
            check(out == engine, "an unpooled slot keeps every row the lookup wrote");
        }

        // (iii) A position no slot owns, a context of no length at all, and a context LONGER than a row.  The first two
        // keep the engine's row: `-1` is a position the step does not assign to a conversation and an empty context is
        // a run that pooled nothing.  A longer one is a row of another sidecar's width, and the copy stops at the
        // row's own end rather than writing past it.
        {
            const std::vector<int> slots(n, -1);
            const std::vector<std::vector<float>> contexts(1, ctx);
            std::vector<float> out;
            InkPhotonRun::inject_rows(slots, engine, rows_per_token, contexts, out);
            check(out == engine, "a position no slot owns keeps the engine's own row");

            const std::vector<int> owned(n, 0);
            const std::vector<std::vector<float>> empty_ctx(1, std::vector<float>());
            InkPhotonRun::inject_rows(owned, engine, rows_per_token, empty_ctx, out);
            check(out == engine, "an empty context keeps the engine's own row");

            const std::vector<std::vector<float>> long_ctx(1, std::vector<float>(rows_per_token + 7, 0.25f));
            InkPhotonRun::inject_rows(owned, engine, rows_per_token, long_ctx, out);
            check(out == engine, "a context longer than a row keeps the engine's own row");

            const std::vector<std::vector<float>> none_ctx;   // no slot at all: the plain path
            InkPhotonRun::inject_rows(owned, engine, rows_per_token, none_ctx, out);
            check(out == engine, "a step with no contexts at all is the plain path");
        }

        // (iv) Two slots in one step, which is what a batched decode is: each position takes its OWN slot's context and
        // the rows of one slot do not reach another's positions.
        {
            // The same two-call shape, and rows of a different range: `rows_of` writes `(i % 97) * 0.01 + (w % 61) *
            // 1e-3`, so the two runs read the same numbers unless the second is shifted.  The shift is inside the same
            // range, because 作業 2 measured that a rescale of the rows is normalised away by the chain's own rmsnorm
            // (max_abs 1.192e-07) while a change of shape is not (1.550e-06).
            InkPhotonRun second(chain, ink_hidden());
            std::vector<float> other(step_ids.size() * W, 0.0f);
            for (size_t i = 0; i < step_ids.size(); ++i)
                for (size_t w = 0; w < W; ++w)
                    other[i * W + w] = step[i * W + w] * 0.5f + 0.25f;
            bool pooled2 = second.pool(step_ids.data(), step_ids.size(), other.data(), W);
            check(pooled2, "the second run pools the same positions of a different set of rows");
            const std::vector<float> ctx2 = second.rebuild();   // the same copy, for the same reason
            check(ctx2.size() == P, "and its context is the same length");
            check(ctx2 != ctx, "and it is a different row, so the two slots cannot pass as one another");
            note();

            // One context per position and `rows_per_token = width` (the call site's own rule): every position of slot
            // 0 reads slot 0's context over its length and keeps the engine's own row after it.
            const std::vector<int> slots(n, 0);
            std::vector<std::vector<float>> contexts(2);
            contexts[0] = ctx;
            contexts[1] = ctx2;
            std::vector<float> out;
            InkPhotonRun::inject_rows(slots, engine, rows_per_token, contexts, out);
            for (size_t i = 0; i < n; ++i) {
                bool over = true;
                for (size_t w = 0; w < P; ++w) over = over && out[i * rows_per_token + w] == ctx[w];
                check(over, "every position of slot 0 reads slot 0's context");
            }

            // Now the same step with the two slots split over the positions: position 0 is slot 0's, position 1 is
            // slot 1's, and the remaining positions own no slot.  A row of one slot must not reach the other's.
            std::vector<int> split(n, -1);
            split[0] = 0;
            split[1] = 1;
            InkPhotonRun::inject_rows(split, engine, rows_per_token, contexts, out);
            bool r0 = true, r1 = true;
            for (size_t w = 0; w < P; ++w) {
                r0 = r0 && out[w] == ctx[w];
                r1 = r1 && out[rows_per_token + w] == ctx2[w];
            }
            check(r0, "position 0 reads slot 0's context");
            check(r1, "position 1 reads slot 1's context, and not slot 0's");
            for (size_t i = 2; i < n; ++i) {
                const std::vector<float> rest(out.begin() + i * rows_per_token,
                                              out.begin() + (i + 1) * rows_per_token);
                const std::vector<float> plain(engine.begin() + i * rows_per_token,
                                               engine.begin() + (i + 1) * rows_per_token);
                check(rest == plain, "the positions no slot owns keep the engine's own row");
            }
        }
    }

    if (g_fail == 0) {
        std::printf("ink_photon_adapter_test: all checks passed (0 failed)\n");
    } else {
        std::printf("ink_photon_adapter_test: %d failed\n", g_fail);
    }
    return g_fail == 0 ? 0 : 1;
}
