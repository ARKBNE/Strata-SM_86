// engine/src/inkling2/ink_photon_refusals.h - what a `strata-inkling` PHOTON run says when a setting it cannot yet
// run with is given, and the one comparison of the engine's own width against the sidecar's.  Host only, no GPU, no
// model, no container.
//
// docs/photon-investigation.md §3.5.5 lists four questions an engine's adapter answers; question 4 is *what has to be
// refused - `--drafter`, `--expert-cache`, `--parallel`, `--kv-streaming`, MTP, with the numbers*, and condition D of
// docs/photon-acceptance.md says the same in the owner's words: a combination that does not fit, and those five names,
// end in an **explicit error with the numbers**, never a quietly wrong output.
//
// Two things make this file the engine's rather than the shared code's:
//
//   * **The five names are not all flags of this program.**  `--drafter`, `--expert-cache` and `--kv-streaming` belong
//     to the `strata` program (`engine/src/program/generate.cpp`: `--expert-cache N` at 1517, the KV streaming at
//     `engine/src/core/layer.cpp` 584); `strata-inkling`'s parser (`ink_main.cpp` 1085-1294) has no such flag and
//     refuses an unknown option at 1290-1293.  What the same settings are called HERE, read from that parser, is what
//     each refusal names - the name a person can type into this program, plus the number that makes it count.  The
//     program's own name for a setting that has no flag at all is said plainly instead of guessed at.
//   * **The numbers are this engine's.**  `kInkHidden` is a constant of the CUDA backend (`cuda/ink_cuda.cuh` 180) and
//     the CPU's is `InkCfg::hidden` (`ink_manifest.h` 102); the sidecar's `width` is read from its tensors.  Nothing
//     else in a run puts the two side by side (§3.5.3, "Where the hierarchy actually sits"), so this file does, before
//     a prompt is read and through `check_width()` - Step 1's function, so the sentence is the same one every engine
//     prints.
//
// The rules:
//
//   * **A refusal, not a downgrade.**  Every line names the setting, its number and the switch that lowers it.
//     Nothing here adjusts a value on its own.
//   * **Numbered, in the order of the list.**  Condition D asks for explicit numbered errors, so each line starts with
//     its own number and the numbers never move (a script that greps for "PHOTON 2:" keeps working).
//   * **Only when a hierarchy is given to run.**  `--photon off` and the absent flag take the untouched path and print
//     nothing at all, exactly as before (`ink_main.cpp` reads `photon_state` and nothing of this runs there).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "strata/photon/photon_hiergen.hpp"
#include "strata/photon/photon_sidecar.hpp"

namespace ink2 {

/// One setting a PHOTON run has to refuse, as this program spells it.
///
/// `name` is the flag (or the setting) a person typed, `value` its number as it was given, `why` the reason in one
/// sentence and `lower` the switch that gets out of it - every one of the four is part of condition D's "with the
/// numbers".  `given` is false when the setting is a default rather than a choice (`--draft auto`), and such a line is
/// not printed: a refusal that fires on the untouched path is the same quiet change condition D warns about.
struct InkPhotonRefusal {
    std::string name;
    std::string value;
    std::string why;
    std::string lower;
    bool given = true;
};

/// The settings a `strata-inkling` PHOTON run takes from the command line and has to price here.
///
/// Only the fields of `BackendOpts` and `ServeConfig` that a run may combine with `--photon` are listed, plus the
/// three of the owner's five names this program has under another flag (`--vram-experts-gb`, `--ssd-experts`,
/// `--kv-offload`).  Every figure a line quotes is one of these, so a rename in the parser shows up here.
struct InkPhotonRunSettings {
    bool force_cpu = false;          ///< `--cpu`: the run has no card at all
    int parallel = 1;                ///< `--parallel` / `--batch` / `--slots` (ink_main.cpp 1157), 1..kMaxParallelSlots
    int max_ctx = 0;                 ///< `--max-context` / `--ctx`, tokens per slot
    int gpus = 1;                    ///< `--gpus` / `--devices` (1216)
    bool layer_split = false;        ///< `--layer-split` (1243): a pipeline of layer ranges over 2..4 cards
    bool drafter = false;            ///< `--draft` other than `off`, or `--dspark PATH` (1190, 1202): the DFlash 2 drafter
    bool expert_cache = false;       ///< `--vram-experts-gb` / `--ram-experts-gb` / `--ssd-experts` (1204-1209)
    bool kv_streaming = false;       ///< `--kv-offload on`, or `--kv-prealloc` (1186, 1188)
    bool mtp = false;                ///< a sidecar that carries the `mtp_down` / `mtp_up` pair
};

/// The lines the report prints beside the refusals: one per setting of the list, whatever it was set to, so a log says
/// what the run asked for and not only what it was refused for.  The order is fixed - a reader can compare two runs
/// line by line - and the two lines about condition D's five names say plainly which of them this program has as a flag
/// and which belong to the `strata` program.
inline std::vector<std::string> ink_photon_run_report(const InkPhotonRunSettings& s, uint64_t engine_width,
                                                      const strata::photon::SidecarTensors& sc) {
    std::vector<std::string> r;
    r.push_back(std::string("--cpu") + (s.force_cpu ? " (yes)" : " (no)"));
    r.push_back("--parallel " + std::to_string(s.parallel) + " (" +
                (s.parallel > 1 ? "more than one slot" : "one slot") + ")");
    r.push_back("--max-context " + std::to_string(s.max_ctx));
    r.push_back("--gpus " + std::to_string(s.gpus) + (s.layer_split ? ", --layer-split" : ""));
    r.push_back(std::string("--draft / --dspark: ") + (s.drafter ? "on" : "off (the default)"));
    r.push_back(std::string("--vram-experts-gb / --ram-experts-gb / --ssd-experts: ") +
                (s.expert_cache ? "set" : "left to the card (the default)"));
    r.push_back(std::string("--kv-offload / --kv-prealloc: ") + (s.kv_streaming ? "on" : "off (the default)"));
    r.push_back(std::string("MTP: ") + (s.mtp ? "the sidecar carries `mtp_down` / `mtp_up`" : "the sidecar has none"));
    // Condition D's five names, and what became of each in this program.  Three are flags here under another name
    // (above); three belong to the `strata` program, so they are said with the flag of the program that has them, and
    // no line pretends `strata-inkling` refuses something it never saw.
    r.push_back("the `strata` program's --drafter, --expert-cache and --kv-streaming are, here, --draft / --dspark, "
                "--vram-experts-gb / --ram-experts-gb / --ssd-experts and --kv-offload / --kv-prealloc; an unknown "
                "option is refused at the parser (ink_main.cpp)");
    r.push_back("the engine's hidden size " + std::to_string(engine_width) + " against the sidecar's `width` " +
                std::to_string(sc.width));
    return r;
}

/// The one comparison of the engine's hidden size against the sidecar's `width`, as this engine states it.
///
/// "" when the two are the same number (or either is not read yet, which `check_width()` leaves to the sidecar's own
/// geometry); otherwise `check_width()`'s sentence with the two names this program uses for the numbers prefixed, so a
/// line in a log says which figure came from the model file and which from the sidecar.  `engine_width` is
/// `kInkHidden` on the card and `InkCfg::hidden` on the CPU: both are 2304 today and neither is written out here.
inline std::string ink_photon_width_note(uint64_t engine_width, const strata::photon::SidecarTensors& sc) {
    const std::string w = strata::photon::check_width(engine_width, sc.width);
    if (w.empty()) return "";
    return "this engine's hidden size (kInkHidden / InkCfg::hidden, " + std::to_string(engine_width) +
           ") against the sidecar's `width` (" + std::to_string(sc.width) + "): " + w;
}

/// Every setting of `s` that a PHOTON run has to refuse, in the order of condition D's list: the drafter, the expert
/// cache, `--parallel`, the K/V, MTP.  Empty for the untouched settings (`--photon off` never gets here at all).
///
/// The numbers are this engine's and they are quoted, not implied: the per-chunk latents are not implemented yet, so
/// a second slot has no second context to continue from and the run says so instead of decoding two conversations
/// through one hierarchy.
inline std::vector<InkPhotonRefusal> ink_photon_refusals(const InkPhotonRunSettings& s) {
    std::vector<InkPhotonRefusal> r;

    // 1. The drafter (docs §3.5.3's third row: every GPU backend drafts, and the verify steps commit K/V and ShortConv
    // state).  The per-chunk latents have no rollback beside those commits, so the hierarchy and the drafter are not
    // both right at the same time; the question is open under "Questions for owner", and an open question is a refusal
    // today, not a guess.
    if (s.drafter)
        r.push_back({"--draft / --dspark", "on",
                     "a speculative step commits K/V and ShortConv state after the verify, and the per-chunk latents "
                     "have no rollback beside those commits, so the hierarchy's context and the drafter's would "
                     "describe two different pasts",
                     "--draft off (the plain path)", true});

    // 2. The expert cache under its own names here.  The latents and the per-chunk K/V are memory of the same card as
    // the expert slots (§3.5.3's KV row), and nothing prices them together yet, so a run that already moved the
    // experts off the card leaves no figure to quote for the hierarchy.
    if (s.expert_cache)
        r.push_back({"--vram-experts-gb / --ram-experts-gb / --ssd-experts", "set",
                     "the per-chunk latents and the per-chunk K/V are card memory of the same pool the expert slots "
                     "come from, and no figure prices the two together yet",
                     "leave the experts to `--gpus` / the card (or `--cpu` for a run with none)", true});

    // 3. `--parallel`.  One prompt becomes one context of `prefix` rows (the sidecar's own `prefix`); a second slot
    // would need a second one, and the context is per slot only from the top-down decode on.
    if (s.parallel > 1)
        r.push_back({"--parallel", std::to_string(s.parallel),
                     "one prompt pools into one context of the sidecar's `prefix` rows and there is one such context "
                     "per step, so a run holds " + std::to_string(s.parallel) + " slots over one",
                     "--parallel 1", true});

    // 4. The K/V the card does not hold.  Both switches move the K/V while a request runs; the per-chunk latents are
    // the state that has to move with it and cannot yet.
    if (s.kv_streaming)
        r.push_back({"--kv-offload / --kv-prealloc", "on",
                     "the K/V moves between the card and host RAM during a step, and the per-chunk latents are the "
                     "state that has to move with it",
                     "--kv-offload off (the K/V stays on the card)", true});

    // 5. MTP.  The sidecar carries the pair as an optional tensor (`SidecarTensors::has_mtp`), so this is read from the
    // file and not from a flag: a container that ships one asks for the question the same way the drafter does.
    if (s.mtp)
        r.push_back({"MTP (the sidecar's `mtp_down` / `mtp_up`)", "present",
                     "the multi-token-prediction head reads a second stream of rows and the hierarchy has no second "
                     "context of its own to give it",
                     "a container without the `photon.mtp.*` tensors", true});

    return r;
}

/// The lines a PHOTON run prints before it loads a model: one numbered refusal per setting of `refusals`, the last one
/// being the width comparison when the engine's hidden size is not the sidecar's `width`.
///
/// Each line starts with `strata-inkling: PHOTON <n>: ` so a script can grep the numbers, and the order is the order
/// of the list above - it never changes, so "PHOTON 3:" keeps meaning `--parallel`.
inline std::vector<std::string> ink_photon_refusal_lines(const std::vector<InkPhotonRefusal>& refusals) {
    std::vector<std::string> lines;
    int n = 0;
    for (const InkPhotonRefusal& f : refusals) {
        if (!f.given) continue;
        ++n;
        lines.push_back("strata-inkling: PHOTON " + std::to_string(n) + ": " + f.name + " " + f.value + " - " + f.why +
                        "; use " + f.lower);
    }
    return lines;
}

}  // namespace ink2