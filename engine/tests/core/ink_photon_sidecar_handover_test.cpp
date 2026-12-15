// engine/tests/core/ink_photon_sidecar_handover_test.cpp - the sidecar of a run reaches the backend that runs it
// (`ink_backend.h` 328-399, `ink_photon_set_sidecar()`): CPU only, no GPU, no model, no container file.
//
// This is §3.6 item 1 of docs/photon-investigation.md, and it exists because the reading found the gap: `ink_main.cpp`
// opens the container, checks its sidecar and prints the report, and until this commit nothing carried those tensors
// to a backend, so `photon_sidecar_given_` stayed false in both the CPU and the CUDA backend and the adapter was
// reached only from `ink_photon_adapter_test`.  What is checked here is the hand-over and nothing of the hierarchy:
//
//   1. the dispatcher answers `false` and touches nothing for a null backend and for a backend of another engine,
//      whose `backend_name()` is neither `"cpu"` nor `"cuda*"`;
//   2. a real `CpuBackend` - `make_cpu_backend()`, the same call `make_default_backend()` makes on a CPU-only build -
//      takes the sidecar, and the backend then holds it: `ink_cpu_backend_photon_report()` answers `true` for it and
//      reports zero steps and an empty `why` before a single forward, which is the state a fresh hand-over leaves;
//   3. the report of a backend that took nothing is `false` and leaves its three arguments alone;
//   4. `ink_photon_handover_note()` is empty for a backend that has a PHOTON path and names the backend for one that
//      has not, so a log never claims a hand-over that did not happen.
//
// The CUDA pair is compiled in a configure with `INKLING_ENABLE_CUDA` and is exercised by the same dispatcher from
// `ink_main.cpp` at run time; this test needs no card, so it runs wherever the CPU build does.
#include "../../src/inkling2/ink_backend.h"
#include "../../src/inkling2/ink_manifest.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

using namespace ink2;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++g_fail;
    }
}

/// A backend of an engine that has no PHOTON path: the interface's own questions answered and nothing else.  It is
/// the shape of a future HIP / Metal / SYCL backend as far as this file is concerned, and it is what the dispatcher
/// has to leave alone.
struct NoPhotonBackend final : InkBackend {
    const char* backend_name() const noexcept override { return "sycl"; }
    std::string device_info() const override { return "no PHOTON path in this test"; }
    BackendStats stats() const override { return BackendStats(); }
    bool init(const InkModelFile&, const BackendOpts&, std::string& err) override { err = "not asked"; return false; }
    bool alloc_slot(int, int, KvDtype, std::string& err) override { err = "not asked"; return false; }
    void free_slot(int) override {}
    void reset_slot(int) override {}
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override {}
    bool forward_batch(const StepBatch&, float*, TapCapture*, std::string& err) override {
        err = "not asked";
        return false;
    }
    bool selfcheck(std::string& err) override { err = "not asked"; return false; }
};

static strata::photon::SidecarTensors sidecar_of(uint64_t width) {
    strata::photon::SidecarTensors sc;
    sc.width = width;
    sc.rank = 64;
    sc.chunk = 512;
    sc.prefix = 16;
    sc.tail = 128;
    return sc;
}

int main() {
    const strata::photon::SidecarTensors sc = sidecar_of(static_cast<uint64_t>(InkCfg{}.hidden));

    // 1. Nothing to hand it to is not an error.  A null backend and a backend of another engine both answer `false`,
    // and the note says which one it was.
    {
        check(!ink_photon_set_sidecar(nullptr, sc), "a null backend takes no sidecar");
        check(ink_photon_handover_note(nullptr) == "the backend is null, so the sidecar had nobody to go to",
              "and the note says the backend was null");
        NoPhotonBackend other;
        check(!ink_photon_set_sidecar(&other, sc), "a backend of another engine takes no sidecar");
        check(ink_photon_backend_name(&other).empty(), "and the dispatcher does not know its name");
        const std::string note = ink_photon_handover_note(&other);
        check(!note.empty() && note.find("sycl") != std::string::npos, "the note names the backend that was asked");
    }

    // 2. The real CPU backend takes it, and holds it.  `make_cpu_backend()` is what `make_default_backend()` returns
    // on a CPU-only build, so this is the object `ink_main.cpp` hands the sidecar to.
    {
        std::unique_ptr<InkBackend> cpu = make_cpu_backend();
        check(cpu->backend_name() == std::string("cpu"), "the backend under test is the CPU one");
        check(ink_photon_set_sidecar(cpu.get(), sc), "the CPU backend takes the sidecar");
        check(ink_photon_handover_note(cpu.get()).empty(), "and a backend with a PHOTON path needs no note");

        uint64_t steps = 12345;
        bool applied = true;
        std::string why = "left over";
        check(ink_photon_report(cpu.get(), steps, applied, why), "the report is readable through the interface");
        check(steps == 0 && !applied && why.empty(),
              "a fresh hand-over has run nothing: 0 steps, not applied, no sentence");

        uint64_t untouched_steps = 77;
        bool untouched_applied = true;
        std::string untouched_why = "untouched";
        check(ink_photon_report(nullptr, untouched_steps, untouched_applied, untouched_why) == false,
              "a null backend has no report");
        check(untouched_steps == 77 && untouched_applied && untouched_why == "untouched",
              "and the arguments it was given are left as they came in");
    }

    if (g_fail == 0) {
        std::printf("ink_photon_sidecar_handover_test: all checks passed (0 failed)\n");
    } else {
        std::printf("ink_photon_sidecar_handover_test: %d failed\n", g_fail);
    }
    return g_fail == 0 ? 0 : 1;
}
