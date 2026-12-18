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


    // ---- tool declaration and active turn (ink_photon_recall.h: photon_tool_prefix, photon_turn_state) ----
    // ids: 0 <|message_user|>, 1 <|end_message|>, 2 <|message_model|>, 16 <|message_system|>, 17 <|content_xml|>,
    //      18 <|message_tool|>, 19 "tool_declare" (one piece), 20 " schema", 21 " call"
    std::vector<std::string> toks2 = toks;
    std::vector<int32_t> types2 = types;
    toks2.push_back("<|message_system|>"); types2.push_back(3);   // 16
    toks2.push_back("<|content_xml|>");    types2.push_back(3);   // 17
    toks2.push_back("<|message_tool|>");   types2.push_back(3);   // 18
    toks2.push_back("tool_declare");       types2.push_back(1);   // 19
    toks2.push_back("Ġschema");            types2.push_back(1);   // 20
    toks2.push_back("Ġcall");              types2.push_back(1);   // 21
    PhotonVocab v2(toks2, types2);

    // a prompt: the declaration first, then a long chat, then the newest request, a call and its result
    std::vector<int32_t> p2 = {16, 19, 17, 20, 20, 20, 1};          // the declaration, 7 tokens, ends at its <|end_message|>
    const int decl_len = static_cast<int>(p2.size());
    for (int line = 0; line < 200; ++line) for (int t : {4, 15, 4, 3}) p2.push_back(t);
    const int req_first = static_cast<int>(p2.size());
    for (int t : {0, 10, 11, 12, 5, 6, 13, 1}) p2.push_back(t);     // the newest request, 8 tokens
    const int call_first = static_cast<int>(p2.size());
    for (int t : {2, 21, 1}) p2.push_back(t);                      // the model's call, 3 tokens
    for (int t : {18, 4, 15, 1}) p2.push_back(t);                  // the tool result, 4 tokens
    const int total2 = static_cast<int>(p2.size());

    {   // 1. the declaration comes back whole
        const auto tools = photon_tool_prefix(&v2, p2, total2 - 16, 768);
        check(static_cast<int>(tools.size()) == decl_len && tools.front() == 16 && tools.back() == 1,
              "photon_tool_prefix returns the declaration whole (" + std::to_string(tools.size()) + " tokens)");
        // 2. a declaration that does not end inside the budget is not cut in half
        check(photon_tool_prefix(&v2, p2, total2 - 16, 5).empty(), "a declaration longer than the budget gives nothing");
        // a prompt without a declaration
        check(photon_tool_prefix(&v2, prompt, static_cast<int>(prompt.size()) - 16, 768).empty(), "no declaration, no prefix");
        // without a vocabulary
        check(photon_tool_prefix(nullptr, p2, total2 - 16, 768).empty(), "no vocabulary, no prefix");
    }
    {   // 3. the active turn: the newest request and the newest call+result, as original tokens
        const int tail = 16;
        const auto turn = photon_turn_state(&v2, p2, tail, 512 /* chunk */, 384);
        // the newest call+result is 7 tokens: short, so it becomes the local tail
        check(turn.tail == total2 - call_first, "the newest call and result are the local tail (" + std::to_string(turn.tail) + ")");
        check(turn.prefix.size() == static_cast<size_t>(8 /* request */), "only the request is left to keep as a prefix (call+result is in the tail), got " + std::to_string(turn.prefix.size()));
        check(!turn.prefix.empty() && turn.prefix.front() == 0 && turn.prefix.back() == 1, "the prefix is the request, framed");
        // a prompt shorter than a chunk is left alone
        const auto none = photon_turn_state(&v2, prompt, tail, 100000, 384);
        check(none.tail == tail && none.prefix.empty(), "a prompt not longer than a chunk keeps its tail");
        // a budget of 0 turns it off
        const auto off = photon_turn_state(&v2, p2, tail, 512, 0);
        check(off.tail == tail && off.prefix.empty(), "a turn budget of 0 changes nothing");
    }
    {   // 4. through the session: tools, parent rows, turn prefix, and the recall and the rolling tail are off
        PhotonSession s(h, &v2, 32, 768, 384);
        const auto steps = s.plan_prefill(p2, embed);
        std::string kinds;
        for (const auto& st : steps) kinds += std::to_string(static_cast<int>(st.kind));
        // Kind numbers: ResetLocal 0, LocalTokens 1, LocalRows 2, CoarseRows 3, ApplyParent 4
        // reference order (hiergen 295-306): reset, [coarse rows], tools, parent rows, turn prefix, [recall], tail
        check(kinds == "031411" || kinds == "0314" + std::string("11"), "prefill with tools: reset, coarse, tools, parent, turn prefix, tail - got " + kinds);
        check(s.tool_tokens() == decl_len, "the session keeps the " + std::to_string(decl_len) + "-token declaration");
        check(s.turn_prefix_tokens() == 8, "the session keeps the 8-token request as the turn prefix");
        check(s.recalled_now() == 0, "with a declaration the recall is off");
        check(s.local_len() == decl_len + Pf + 8 + (total2 - call_first), "local_len counts tools + rows + turn prefix + tail");
    }
    {   // the same prompt without a vocabulary is the plain tail + rows again
        PhotonSession s(h);
        const auto steps = s.plan_prefill(p2, embed);
        std::string kinds;
        for (const auto& st : steps) kinds += std::to_string(static_cast<int>(st.kind));
        check(s.tool_tokens() == 0 && s.turn_prefix_tokens() == 0, "no vocabulary: no declaration, no turn prefix (" + kinds + ")");
    }


    {   // 5. a declaration longer than the container's 768: kept whole through the session (what Roo's tool list needs)
        std::vector<int32_t> big = {16, 19, 17};                       // <|message_system|> tool_declare <|content_xml|>
        for (int i = 0; i < 3000; ++i) big.push_back(20);               // 3000 tokens of schema
        big.push_back(1);                                               // <|end_message|>
        const int big_decl = static_cast<int>(big.size());
        for (int line = 0; line < 300; ++line) for (int t : {4, 15, 4, 3}) big.push_back(t);
        for (int t : {0, 10, 11, 12, 5, 6, 13, 1}) big.push_back(t);   // the newest request
        PhotonSession s(h, &v2, 32, 768, 384);
        const auto steps = s.plan_prefill(big, embed);
        check(s.tool_tokens() == big_decl, "a 3,005-token declaration is kept whole although the container says 768 (" +
                                               std::to_string(s.tool_tokens()) + ")");
        // the container's budget 0 still turns the tool prefix off
        PhotonSession off(h, &v2, 32, 0, 384);
        off.plan_prefill(big, embed);
        check(off.tool_tokens() == 0, "a tool budget of 0 keeps nothing");
        // a declaration beyond the cap is dropped, never cut
        std::vector<int32_t> huge = {16, 19, 17};
        for (int i = 0; i < PhotonSession::kToolDeclMax + 10; ++i) huge.push_back(20);
        huge.push_back(1);
        for (int line = 0; line < 300; ++line) for (int t : {4, 15, 4, 3}) huge.push_back(t);
        PhotonSession over(h, &v2, 32, 768, 384);
        over.plan_prefill(huge, embed);
        check(over.tool_tokens() == 0, "a declaration longer than kToolDeclMax is dropped, not cut in half");
        (void)steps;
    }


    {   // 6. an agent's user message: the request, then thousands of tokens of environment details in the same message
        std::vector<int32_t> p3 = {16, 19, 17, 20, 1};                    // a small declaration
        for (int line = 0; line < 200; ++line) for (int t : {4, 15, 4, 3}) p3.push_back(t);   // earlier history
        const int user_first = static_cast<int>(p3.size());
        p3.push_back(0);                                                 // <|message_user|>
        for (int t : {10, 11, 12, 5, 6, 13}) p3.push_back(t);             // the request: 6 tokens
        for (int i = 0; i < 2500; ++i) p3.push_back(4);                  // environment details: 2,500 tokens
        p3.push_back(1);                                                 // <|end_message|>
        const int user_len = static_cast<int>(p3.size()) - user_first;
        const auto turn = photon_turn_state(&v2, p3, 16, 512, 384);
        check(static_cast<int>(turn.prefix.size()) == user_len,
              "the newest user message is kept whole as the turn prefix (" + std::to_string(turn.prefix.size()) + " of " +
                  std::to_string(user_len) + ")");
        check(!turn.prefix.empty() && turn.prefix.front() == 0 && turn.prefix[1] == 10, "the prefix starts with the request");
        // one beyond kUserTurnMax is not kept, never cut
        std::vector<int32_t> p4 = p3;
        p4.insert(p4.end() - 1, kUserTurnMax, 4);
        const auto big = photon_turn_state(&v2, p4, 16, 512, 384);
        check(big.prefix.empty(), "a user message longer than kUserTurnMax is not kept (not cut in half)");
        // through the session: tools + rows + the user message, no recall
        PhotonSession ss(h, &v2, 32, 768, 384);
        ss.plan_prefill(p3, embed);
        check(ss.turn_prefix_tokens() == user_len, "the session keeps the whole user message (" + std::to_string(ss.turn_prefix_tokens()) + ")");
    }


    {   // 7. a tool round of an agent: a long user message, then a call and a long tool result (the tenth round of a task)
        std::vector<int32_t> p5 = {16, 19, 17, 20, 1};
        for (int line = 0; line < 300; ++line) for (int t : {4, 15, 4, 3}) p5.push_back(t);   // earlier history
        const int u_first = static_cast<int>(p5.size());
        p5.push_back(0);
        for (int t : {10, 11, 12, 5, 6, 13}) p5.push_back(t);              // the request: 6 tokens
        for (int i = 0; i < 2500; ++i) p5.push_back(4);                    // environment details
        p5.push_back(1);
        const int u_len = static_cast<int>(p5.size()) - u_first;
        for (int t : {2, 21, 1}) p5.push_back(t);                          // an older call
        p5.push_back(18); for (int i = 0; i < 40; ++i) p5.push_back(15); p5.push_back(1);   // its result
        for (int line = 0; line < 100; ++line) for (int t : {4, 15, 4, 3}) p5.push_back(t); // more history in between
        const int c_first = static_cast<int>(p5.size());
        for (int t : {2, 21, 1}) p5.push_back(t);                          // the newest call
        p5.push_back(18); for (int i = 0; i < 1500; ++i) p5.push_back(15); p5.push_back(1); // its result: 1,502 tokens
        const int pair_len = static_cast<int>(p5.size()) - c_first;
        const int work_len = static_cast<int>(p5.size()) - (u_first + u_len);   // everything after the request
        const auto turn = photon_turn_state(&v2, p5, 16, 512, 384);
        // the work since the request (older call, its result, the history between, the newest call+result) is shorter
        // than kRecentMax, so all of it is the local tail - which includes the newest call and its 1,500-token result
        check(turn.tail == work_len && turn.tail >= pair_len,
              "the work since the request, newest call and its 1,500-token result included, is the local tail (" +
                  std::to_string(turn.tail) + " of " + std::to_string(work_len) + ")");
        check(static_cast<int>(turn.prefix.size()) == u_len,
              "and the user's message is kept whole in front of it (" + std::to_string(turn.prefix.size()) + " of " + std::to_string(u_len) + ")");
        check(!turn.prefix.empty() && turn.prefix.front() == 0 && turn.prefix[1] == 10, "the prefix starts with the request");
    }


    {   // 8. Roo from the second round on: the request is in the FIRST user message, and every tool result is followed by a
        //    short user message of its own (the environment details).  The newest user message is not the request.
        std::vector<int32_t> p6 = {16, 19, 17, 20, 1};
        const int first_user = static_cast<int>(p6.size());
        p6.push_back(0);
        for (int t : {10, 11, 12, 5, 6, 13}) p6.push_back(t);             // the request
        for (int i = 0; i < 2500; ++i) p6.push_back(4);                   // the first message's environment details
        p6.push_back(1);
        const int first_len = static_cast<int>(p6.size()) - first_user;
        for (int round = 0; round < 12; ++round) {                         // twelve rounds of: call, result, short user message
            for (int t : {2, 21, 1}) p6.push_back(t);
            p6.push_back(18); for (int i = 0; i < 300; ++i) p6.push_back(15); p6.push_back(1);
            p6.push_back(0); for (int i = 0; i < 100; ++i) p6.push_back(4); p6.push_back(1);   // 102 tokens: not a request
        }
        const auto turn = photon_turn_state(&v2, p6, 16, 512, 384);
        check(static_cast<int>(turn.prefix.size()) >= first_len && turn.prefix.size() <= static_cast<size_t>(first_len + 512),
              "round 12: the first user message (the request) is kept in front (" + std::to_string(turn.prefix.size()) + ", message " +
                  std::to_string(first_len) + ")");
        check(!turn.prefix.empty() && turn.prefix.front() == 0 && turn.prefix[1] == 10, "and it starts with the request, not with the environment details");
        PhotonSession ss(h, &v2, 32, 768, 384);
        ss.plan_prefill(p6, embed);
        check(ss.turn_prefix_tokens() >= first_len, "through the session, too (" + std::to_string(ss.turn_prefix_tokens()) + ")");
    }


    {   // 9. many tool rounds: the recent rounds stay original tokens, up to kRecentMax, behind the request
        std::vector<int32_t> p7 = {16, 19, 17, 20, 1};
        p7.push_back(0);
        for (int t : {10, 11, 12, 5, 6, 13}) p7.push_back(t);
        for (int i = 0; i < 2500; ++i) p7.push_back(4);
        p7.push_back(1);
        const int after_request = static_cast<int>(p7.size());
        for (int round = 0; round < 60; ++round) {                         // 60 rounds of about 400 tokens: 24,000 tokens
            for (int t : {2, 21, 1}) p7.push_back(t);
            p7.push_back(18); for (int i = 0; i < 300; ++i) p7.push_back(15); p7.push_back(1);
            p7.push_back(0); for (int i = 0; i < 90; ++i) p7.push_back(4); p7.push_back(1);
        }
        const int since = static_cast<int>(p7.size()) - after_request;
        const auto turn = photon_turn_state(&v2, p7, 16, 512, 384);
        check(turn.tail == kRecentMax, "60 rounds: the newest " + std::to_string(kRecentMax) + " tokens of the work are the local tail (" +
                                           std::to_string(turn.tail) + ", work " + std::to_string(since) + ")");
        check(!turn.prefix.empty() && turn.prefix[1] == 10, "and the request is still kept in front");
        // a short task: all of the work since the request is kept
        std::vector<int32_t> p8(p7.begin(), p7.begin() + after_request + 3 * 397);
        const auto shortt = photon_turn_state(&v2, p8, 16, 512, 384);
        check(shortt.tail == static_cast<int>(p8.size()) - after_request, "3 rounds: all of the work is the local tail (" +
                                                                             std::to_string(shortt.tail) + ")");
    }

    std::printf("%s\n", g_fail ? "SOME CHECKS FAILED" : "all checks passed");
    return g_fail ? 1 : 0;
}
