// engine/tests/core/ink_photon_primitives_test.cpp - the two backend primitives of the PHOTON redesign
// (`.ai_note/plan-photon-redesign.md` 3.2, ink_backend.h "PHOTON redesign"), without a model.
//
// What a test with no model can say, and says:
//   1. both dispatchers answer `false` for a null backend and for a backend of another engine, and leave `out` empty;
//   2. a real `make_cpu_backend()` that has not been initialised answers `false` for both - no slot, no table - instead
//      of reading past an empty vector;
//   3. a bad call (null tokens, n <= 0) is refused.
// The answer of a loaded model - a row fed through `img_embeds` gives the same logits as the token it is the embedding
// of, and `photon_last_hidden()` is the row the head reads - needs the 16 GiB `base.gguf`; it is step 3 of the plan
// (the serve-loop integration on the CPU backend), not this test.
#include "../../src/inkling2/ink_backend.h"
#include "../../src/inkling2/ink_manifest.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace ink2;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

struct OtherBackend final : InkBackend {
    const char* backend_name() const noexcept override { return "sycl"; }
    std::string device_info() const override { return "another engine"; }
    BackendStats stats() const override { return BackendStats(); }
    bool init(const InkModelFile&, const BackendOpts&, std::string& err) override { err = "no"; return false; }
    bool alloc_slot(int, int, KvDtype, std::string& err) override { err = "no"; return false; }
    void free_slot(int) override {}
    void reset_slot(int) override {}
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override {}
    bool forward_batch(const StepBatch&, float*, TapCapture*, std::string& err) override { err = "no"; return false; }
    bool selfcheck(std::string& err) override { err = "no"; return false; }
};

int main() {
    std::vector<float> out{1.0f, 2.0f};
    int32_t tok = 0;
    float row[4] = {};

    check(!ink_photon_last_hidden(nullptr, 0, out) && out.empty(), "last_hidden: a null backend is refused, out empty");
    check(!ink_photon_embed_rows(nullptr, &tok, 1, row), "embed_rows: a null backend is refused");

    OtherBackend other;
    out = {1.0f};
    check(!ink_photon_last_hidden(&other, 0, out) && out.empty(), "last_hidden: another engine's backend is refused");
    check(!ink_photon_embed_rows(&other, &tok, 1, row), "embed_rows: another engine's backend is refused");

    std::unique_ptr<InkBackend> cpu = make_cpu_backend();
    check(std::string(cpu->backend_name()) == "cpu", "make_cpu_backend() is the cpu backend");
    out = {1.0f};
    check(!ink_photon_last_hidden(cpu.get(), 0, out) && out.empty(), "last_hidden: an uninitialised backend has no slot");
    check(!ink_photon_last_hidden(cpu.get(), -1, out), "last_hidden: a negative slot is refused");
    check(!ink_photon_embed_rows(cpu.get(), &tok, 1, row), "embed_rows: an uninitialised backend has no table");
    check(!ink_photon_embed_rows(cpu.get(), nullptr, 1, row), "embed_rows: null tokens are refused");
    check(!ink_photon_embed_rows(cpu.get(), &tok, 0, row), "embed_rows: n = 0 is refused");

    std::printf("%d failed\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
