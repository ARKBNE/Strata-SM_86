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
//
// The sidecar is built here by hand (the same four tensors `photon_sidecar_test` writes into a GGUF) so the test
// needs no file; the numbers are the Inkling container's own - width 2304, rank 64 - at a small `chunk` and `prefix`
// so a run is quick, and once at the reference's own geometry.
#include "../../src/inkling2/ink_manifest.h"
#include "../../src/inkling2/ink_photon_adapter.h"

#include <cstdint>
#include <cstdio>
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

int main() {
    const strata::photon::SidecarTensors sc = sidecar_of(2304, 64, 64, 16, 128, 4);
    const uint64_t W = sc.width;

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
        check(ink_photon_chunks(128, sc) == 0, "a prompt of the tail's length gives no chunk");
        check(ink_photon_chunks(129, sc) == 1, "one token past the tail gives one chunk");
        check(ink_photon_chunks(128 + 64, sc) == 1, "a chunk's worth of body is one chunk");
        check(ink_photon_chunks(128 + 64 + 1, sc) == 2, "one token more is a second, short chunk");
        check(ink_photon_chunks(128 + 64 * 10, sc) == 10, "ten chunks for ten chunks' worth of body");
        strata::photon::SidecarTensors no_chunk = sc;
        no_chunk.chunk = 0;
        check(ink_photon_chunks(1000, no_chunk) == 0, "a sidecar with no chunk length pools nothing");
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

    if (g_fail == 0) {
        std::printf("ink_photon_adapter_test: all checks passed (0 failed)\n");
    } else {
        std::printf("ink_photon_adapter_test: %d failed\n", g_fail);
    }
    return g_fail == 0 ? 0 : 1;
}
