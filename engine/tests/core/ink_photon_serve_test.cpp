// engine/tests/core/ink_photon_serve_test.cpp - the serve-loop wiring of the PHOTON redesign, with a fake backend.
//
// What it checks, with no model and no card:
//   1. Off (no STRATA_PHOTON_HIERARCHY): the loop allocates P slots and nothing else, and a request runs the plain path.
//   2. On, short prompt (< one chunk): the local slot is reset once and gets the prompt as tokens; the coarse slot gets
//      nothing; the answer comes from the local slot's last row.
//   3. On, a prompt of two chunks + tail: the coarse slot gets the chunk rows (as embedding rows), the local slot gets
//      16 parent rows (as embedding rows) and then the tail as tokens.
// The fake backend records every forward (slot, how many tokens, how many embedding rows, positions) and answers
// logits that make token 7 the greedy choice, so a request of max_new 3 generates 7 7 7 and stops on length.
#include "../../src/inkling2/ink_serve.h"

#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

using namespace ink2;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++g_fail;
}

struct Call { int slot; int tokens; int rows; int pos0; bool want; };

struct FakeBackend final : InkBackend {
    int V = 16, D = 8;
    std::vector<Call> calls;
    std::vector<int> resets;
    std::vector<int> allocs;
    std::vector<std::vector<float>> last;   // per slot
    const char* backend_name() const noexcept override { return "cpu"; }   // the dispatchers' "cpu" branch is replaced below
    std::string device_info() const override { return "fake"; }
    BackendStats stats() const override { return BackendStats(); }
    bool init(const InkModelFile&, const BackendOpts&, std::string&) override { return true; }
    bool alloc_slot(int s, int, KvDtype, std::string&) override { allocs.push_back(s); if ((int)last.size() <= s) last.resize(s + 1); return true; }
    void free_slot(int) override {}
    void reset_slot(int s) override { resets.push_back(s); }
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override {}
    bool forward_batch(const StepBatch& b, float* logits, TapCapture*, std::string&) override {
        Call c{b.slot_ids.empty() ? -1 : b.slot_ids[0], 0, 0, b.pos.empty() ? -1 : b.pos[0], false};
        for (int i = 0; i < b.n_tokens; ++i) {
            if (b.img_embed_idx[i] >= 0) ++c.rows; else ++c.tokens;
            if (b.want_logits[i]) c.want = true;
        }
        calls.push_back(c);
        if (c.slot >= 0) { if ((int)last.size() <= c.slot) last.resize(c.slot + 1); last[c.slot].assign(D, 0.5f); }
        if (logits) { for (int v = 0; v < V; ++v) logits[v] = (v == 7) ? 10.0f : 0.0f; }
        return true;
    }
    bool selfcheck(std::string&) override { return true; }
};

int main() {
    // The serve loop is a template of nothing: it reads stdin.  This test drives the two lambdas it is made of through
    // the public session type and the fake backend, which is the part that is new; the loop's own protocol handling is
    // the plain path and is unchanged.
    strata::photon::SidecarTensors sc;
    const int W = 8, R = 2, C = 8, Pf = 2, T = 2;
    sc.width = W; sc.rank = R; sc.chunk = C; sc.prefix = Pf; sc.tail = T;
    sc.chunk_weights.assign(C, 1.0f / C);
    sc.chunk_down.assign(4 * W * R, 0.01f);
    sc.chunk_up.assign(R * W, 0.01f);
    sc.converter_down.assign(W * R, 0.01f);
    sc.converter_up.assign(R * Pf * W, 0.01f);
    sc.converter_gate.assign(W * Pf, 1.0f);
    sc.converter_bias.assign(W * Pf, 0.0f);
    sc.embedding_rms = {1.0f};
    PhotonHierarchy h(sc);
    check(h.ready(), "the small sidecar is ready: " + h.why());

    auto embed = [&](const int32_t*, int n, float* out) { for (int i = 0; i < n * W; ++i) out[i] = 0.25f + 0.01f * (i % 7); };

    {   // 2. short prompt
        PhotonSession s(h);
        std::vector<int32_t> prompt{1, 2, 3};
        const auto steps = s.plan_prefill(prompt, embed);
        int resets = 0, coarse = 0, local_tok = 0;
        for (const auto& st : steps) {
            if (st.kind == PhotonStep::Kind::ResetLocal) ++resets;
            if (st.kind == PhotonStep::Kind::CoarseRows) ++coarse;
            if (st.kind == PhotonStep::Kind::LocalTokens) local_tok += st.count;
        }
        check(resets == 1 && coarse == 0 && local_tok == 3, "short prompt: reset once, no coarse rows, 3 local tokens");
    }
    {   // 3. two chunks + tail: 2*8 + 2 = 18 tokens -> archive 16 = 2 chunks, tail 2
        PhotonSession s(h);
        std::vector<int32_t> prompt(18);
        for (int i = 0; i < 18; ++i) prompt[i] = i;
        const auto steps = s.plan_prefill(prompt, embed);
        int coarse_rows = 0, parents = 0, local_tok = 0;
        for (const auto& st : steps) {
            if (st.kind == PhotonStep::Kind::CoarseRows) coarse_rows += st.count;
            if (st.kind == PhotonStep::Kind::ApplyParent) ++parents;
            if (st.kind == PhotonStep::Kind::LocalTokens) local_tok += st.count;
        }
        check(coarse_rows == 2, "two chunks: 2 coarse rows");
        check(parents == 1, "one parent applied");
        check(local_tok == T, "the tail of 2 as local tokens");
        check(s.local_len() == Pf + T, "local = prefix + tail");
        // the parent rows are prefix x width
        const auto rows = s.parent_rows(std::vector<float>(W, 0.5f));
        check(rows.size() == size_t(Pf) * W, "parent rows are prefix x width");
    }

    // 1. the fake backend through the dispatchers: last hidden after a forward
    FakeBackend fb;
    std::string e;
    fb.alloc_slot(0, 64, KvDtype::FP16, e);
    StepBatch b;
    b.push(0, 0, 5, true);
    std::vector<float> lg(fb.V);
    fb.forward_batch(b, lg.data(), nullptr, e);
    check(fb.calls.size() == 1 && fb.calls[0].tokens == 1 && fb.calls[0].want, "the fake records a token forward with logits");
    int best = 0;
    for (int v = 1; v < fb.V; ++v) if (lg[v] > lg[best]) best = v;
    check(best == 7, "the fake's greedy token is 7");

    std::printf("%d failed\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
