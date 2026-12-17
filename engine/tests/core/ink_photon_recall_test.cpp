// engine/tests/core/ink_photon_recall_test.cpp - PromptRecall of the PHOTON redesign (ink_photon_recall.h), no model.
//
// A small vocabulary (byte-level strings, three control markers) stands in for the model's.  It checks:
//   1. the byte-level strings decode to their bytes ("Ġ" -> " ", "Ċ" -> "\n") and the markers are found;
//   2. last_instruction_start() is the start of the newest user line;
//   3. a long prompt whose question names a record copies that record back after the parent rows (retrieve_records),
//      and the session's prefill is ResetLocal, CoarseRows, ApplyParent, LocalTokens(recall), LocalTokens(tail);
//   4. without a vocabulary the session is the plain tail + 16 rows (no recall step).
#include "ink_photon_session.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace ink2;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++g_fail;
}

int main() {
    // ids: 0 <|message_user|>, 1 <|end_message|>, 2 <|message_model|>, then words
    std::vector<std::string> toks = {"<|message_user|>", "<|end_message|>", "<|message_model|>",
                                     "Ċ",          // 3 "\n"
                                     "Ġfiller",    // 4
                                     "Ġsecret",    // 5
                                     "Ġcode",      // 6
                                     "ĠKIWI",      // 7
                                     "-",          // 8
                                     "4729",       // 9
                                     "ĠWhat",      // 10
                                     "Ġis",        // 11
                                     "Ġthe",       // 12
                                     "?",          // 13
                                     "Ġ:",         // 14
                                     "Ġwords"};    // 15
    std::vector<int32_t> types(toks.size(), 1);
    types[0] = types[1] = types[2] = 3;
    PhotonVocab v(toks, types);
    check(v.piece(3) == "\n", "Ċ decodes to a newline");
    check(v.piece(5) == " secret", "Ġsecret decodes to \" secret\"");
    check(v.piece(0).empty() && v.is_control(0), "a control token has no text");
    check(v.marker("<|message_user|>") == 0 && v.marker("<|end_message|>") == 1, "markers are found");
    check(v.marker("<|nope|>") == -1, "an unknown marker is -1");

    // A prompt: user message with a record line far back, many filler lines, then the question.
    std::vector<int32_t> prompt = {0};
    // record: " secret code : KIWI - 4729 \n"
    const int rec_start = static_cast<int>(prompt.size());
    for (int t : {5, 6, 14, 7, 8, 9, 3}) prompt.push_back(t);
    const int rec_end = static_cast<int>(prompt.size());
    for (int line = 0; line < 120; ++line) for (int t : {4, 15, 4, 3}) prompt.push_back(t);
    const int q_start = static_cast<int>(prompt.size());
    for (int t : {10, 11, 12, 5, 6, 13}) prompt.push_back(t);
    prompt.push_back(1);
    prompt.push_back(2);

    {   // 2.
        PhotonPromptRecall r(&v, prompt, 32);
        check(r.last_instruction_start(128) == q_start, "last_instruction_start is the newest user line (" +
                                                             std::to_string(r.last_instruction_start(128)) + " vs " +
                                                             std::to_string(q_start) + ")");
        // 3a. the record line comes back
        const auto got = r.retrieve_records(static_cast<int>(prompt.size()) - 16);
        // One matching record only: the reference falls back to `retrieve_diverse()`, a 32-token window around the
        // match with the control token dropped (31 tokens here).  What matters is that the record's tokens are in it.
        bool covers = false;
        for (const auto& rg : r.restored()) if (rg.first <= rec_start && rec_end <= rg.second) covers = true;
        const std::vector<int32_t> want(prompt.begin() + rec_start, prompt.begin() + rec_end);
        const bool has_record = std::search(got.begin(), got.end(), want.begin(), want.end()) != got.end();
        check(covers && has_record, "retrieve_records copies the record line [" + std::to_string(rec_start) + "," +
                                        std::to_string(rec_end) + ") back (" + std::to_string(got.size()) + " tokens)");
    }

    // 3b. / 4. through the session, with a sidecar of chunk 64, prefix 2, tail 16
    strata::photon::SidecarTensors sc;
    const int W = 8, R = 2, C = 64, Pf = 2, T = 16;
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

    {
        PhotonSession s(h, &v, 32);
        const auto steps = s.plan_prefill(prompt, embed);
        std::string kinds;
        for (const auto& st : steps) kinds += std::to_string(static_cast<int>(st.kind));
        check(s.recall_on(), "recall is on with a vocabulary and retrieval_tokens 32");
        // Kind numbers: ResetLocal 0, LocalTokens 1, LocalRows 2, CoarseRows 3, ApplyParent 4
        check(kinds == "03411", "prefill: ResetLocal, CoarseRows, ApplyParent, LocalTokens(recall), LocalTokens(tail) - got " + kinds);
        check(steps.size() == 5 && steps[3].count == s.recalled_now() && s.recalled_now() > 0,
              "the recall step carries " + std::to_string(s.recalled_now()) + " tokens");
        check(steps.size() == 5 && steps[4].count == T, "the tail is the last 16 tokens");
        check(s.local_len() == Pf + s.recalled_now() + T, "local_len counts rows + recall + tail");
    }
    {
        PhotonSession s(h);
        const auto steps = s.plan_prefill(prompt, embed);
        std::string kinds;
        for (const auto& st : steps) kinds += std::to_string(static_cast<int>(st.kind));
        check(!s.recall_on() && kinds == "0341", "without a vocabulary: ResetLocal, CoarseRows, ApplyParent, tail - got " + kinds);
    }

    std::printf("%s\n", g_fail ? "SOME CHECKS FAILED" : "all checks passed");
    return g_fail ? 1 : 0;
}
