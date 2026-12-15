// engine/tests/core/ink_photon_refusals_test.cpp - the refusal rule of a `strata-inkling` PHOTON run
// (ink_photon_refusals.h): CPU only, no GPU, no model, no container file.
//
// Condition D of docs/photon-acceptance.md asks for the five names - MTP, `--drafter`, `--expert-cache`,
// `--parallel`, `--kv-streaming` - to end in an **explicit error with the numbers**, and docs §3.5.5 question 4 puts
// the same list on the engine's adapter.  Three of the five are flags of the `strata` program, not of this one, so
// what is checked here is (a) that every setting this program does have is refused under a name a person can type into
// it, with its number and the switch that lowers it, (b) that the numbers never move - a script that greps "PHOTON 3:"
// keeps meaning `--parallel` - and (c) that the engine's hidden size is compared against the sidecar's `width`
// through `check_width()`, the comparison nothing else in a run made (§3.5.3).
//
// The sidecar is built by hand as `ink_photon_adapter_test` builds it, so the test needs no file, and the model's own
// hidden size comes from `InkCfg{}.hidden` so a change of the model moves this test with it.
#include "../../src/inkling2/ink_manifest.h"
#include "../../src/inkling2/ink_photon_refusals.h"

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

/// The settings the untouched path runs with: `--photon off` never reaches this file at all, so an empty set is what
/// every default has to give.
static InkPhotonRunSettings plain_run() {
    InkPhotonRunSettings s;
    s.force_cpu = false;
    s.parallel = 1;
    s.max_ctx = 131072;
    s.gpus = 1;
    s.layer_split = false;
    s.drafter = false;
    s.expert_cache = false;
    s.kv_streaming = false;
    s.mtp = false;
    return s;
}

static strata::photon::SidecarTensors sidecar_of(uint64_t width) {
    strata::photon::SidecarTensors sc;
    sc.width = width;
    sc.rank = 64;
    sc.chunk = 64;
    sc.prefix = 16;
    sc.tail = 128;
    return sc;
}

static uint64_t ink_hidden() { return static_cast<uint64_t>(InkCfg{}.hidden); }

static bool has_line(const std::vector<std::string>& lines, const std::string& needle) {
    for (const std::string& l : lines)
        if (l.find(needle) != std::string::npos) return true;
    return false;
}

int main() {
    const uint64_t W = ink_hidden();   // 2304 today, read from the config

    // 1. The untouched path refuses nothing.  `--photon off` and the absent flag print nothing at all today, and this
    // is the rule behind that: one slot, no drafter, no expert tier moved off the card, no K/V streaming, no MTP.
    {
        const std::vector<InkPhotonRefusal> r = ink_photon_refusals(plain_run());
        check(r.empty(), "the untouched settings give no refusal");
        check(ink_photon_refusal_lines(r).empty(), "and so no line is printed");
        check(ink_photon_width_note(W, sidecar_of(W)).empty(), "the engine's width is the sidecar's: no note");
    }

    // 2. Every one of the five names gives a line, and each line names the setting, its number and the switch.
    {
        InkPhotonRunSettings s = plain_run();
        s.parallel = 4;
        const std::vector<InkPhotonRefusal> r = ink_photon_refusals(s);
        check(r.size() == 1, "--parallel alone is the only refusal");
        if (!r.empty()) {
            check(r[0].name == "--parallel", "it is named as this program spells it");
            check(r[0].value == "4", "with the number that was given");
            check(r[0].why.find("4 slots") != std::string::npos, "the reason carries the number too");
            check(r[0].lower == "--parallel 1", "and the switch that gets out of it");
            check(r[0].given, "a setting the person typed is a refusal, not a default");
        }
    }
    {
        InkPhotonRunSettings s = plain_run();
        s.drafter = true;
        s.expert_cache = true;
        s.kv_streaming = true;
        s.mtp = true;
        const std::vector<std::string> lines = ink_photon_refusal_lines(ink_photon_refusals(s));
        check(lines.size() == 4, "the drafter, the expert tier, the K/V and the MTP tensor are four refusals");
        // The numbers do not move: `--parallel` keeps its own place whatever else is set, so a script that greps for
        // one of them keeps finding it.  The order here is the list's - the drafter, the expert tier, `--parallel`,
        // the K/V, MTP - and only `--parallel`'s own place is checked for ever, in group 2.
        InkPhotonRunSettings both = s;
        both.parallel = 8;
        const std::vector<std::string> both_lines = ink_photon_refusal_lines(ink_photon_refusals(both));
        check(both_lines.size() == 5, "with --parallel 8 there are five");
        check(has_line(both_lines, "PHOTON 3: --parallel 8"), "and it is still number 3");
        check(has_line(lines, "PHOTON 1: --draft / --dspark on"), "the drafter is the first in the list's order");
        check(has_line(lines, "PHOTON 2: --vram-experts-gb / --ram-experts-gb / --ssd-experts set"),
              "the expert tier keeps this program's own flag names");
        check(has_line(lines, "PHOTON 3: --kv-offload / --kv-prealloc on"), "and the K/V after them");
        check(has_line(lines, "PHOTON 4: MTP"), "MTP last, read from the sidecar and not from a flag");
        for (const std::string& l : lines) check(l.find("strata-inkling: PHOTON ") == 0, "every line is numbered and prefixed");
    }

    // 3. A setting that is a default rather than a choice prints nothing: a refusal that fires on the untouched path
    // is the quiet change condition D warns about.
    {
        InkPhotonRunSettings s = plain_run();
        s.max_ctx = 8192;
        s.gpus = 2;
        s.layer_split = true;
        s.force_cpu = true;
        const std::vector<std::string> lines = ink_photon_refusal_lines(ink_photon_refusals(s));
        check(lines.empty(), "a context, a second card and `--cpu` are reported, not refused");
        const std::vector<std::string> report = ink_photon_run_report(s, W, sidecar_of(W));
        check(report.size() == 10, "the report still says what the run asked for, line for line");
        check(has_line(report, "--parallel 1 (one slot)"), "including the slot count");
        check(has_line(report, "--max-context 8192"), "and the context");
        check(has_line(report, "--gpus 2, --layer-split"), "and the split");
        check(has_line(report, "--cpu (yes)"), "and the CPU");
        check(has_line(report, "--draft / --dspark: off (the default)"), "and what was left alone");
        check(has_line(report, "2304 against the sidecar's `width` 2304"), "and both widths");
        check(has_line(report, "the `strata` program's --drafter, --expert-cache and --kv-streaming are"),
              "and the three names this program has no flag for");
    }

    // 4. The width comparison, through `check_width()`: the two numbers, and which of them came from where.
    {
        const std::string w = ink_photon_width_note(2048, sidecar_of(2304));
        check(!w.empty(), "a sidecar of another width says so");
        check(w.find("2304") != std::string::npos && w.find("2048") != std::string::npos, "with both numbers");
        check(w.find("kInkHidden") != std::string::npos, "and with the engine's own name for its figure");
        check(w.find("InkCfg::hidden") != std::string::npos, "the config's name beside it");
        check(w.find("the sidecar's `width`") != std::string::npos, "and which number is the sidecar's");
        // A 0 on either side is not a mismatch (`check_width` leaves it to the sidecar's own geometry).
        check(ink_photon_width_note(0, sidecar_of(2304)).empty(), "an engine that has no width yet is not a mismatch");
        check(ink_photon_width_note(W, sidecar_of(0)).empty(), "a sidecar with no width is left to `hiergen()`");
        check(ink_photon_width_note(W, sidecar_of(W)).empty(), "the same width is not a mismatch");
    }

    if (g_fail) {
        std::printf("ink_photon_refusals_test: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("ink_photon_refusals_test: all checks passed (0 failed)\n");
    return 0;
}