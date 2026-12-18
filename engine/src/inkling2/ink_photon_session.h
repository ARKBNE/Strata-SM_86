// engine/src/inkling2/ink_photon_session.h - PHOTON as the reference runs it: two sessions over one model.
//
// Written 2026-12-17 from the runtime of kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver (`runtime/src/hiergen_model.h`,
// `runtime/src/convert_unlock.cpp`; copies in `_tmp_audit/upstream/`).  The design is `.ai_note/plan-photon-redesign.md`.
//
// The reference keeps TWO llama.cpp sessions over the same weights:
//   * the coarse session reads ONE embedding row per archived chunk (`summarize()`), and its last hidden state is the
//     summary of everything archived so far (`coarse.hidden()`);
//   * the local session is reset at every chunk rollover and rebuilt (`apply_parent()`): `condition(coarse.hidden())`
//     gives `prefix` rows of `width` (16 x 2304), fed as 16 embedding positions, then the tokens of the chunk in flight.
// Tokens are sampled from the local session.
//
// This file is the host half of that and nothing else: the two formulas and the bookkeeping of WHEN a rollover is.
// It does not touch a backend.  The caller (the serve loop) owns two slots, feeds the rows this file returns and hands
// back the hidden state the coarse slot produced.  `ink_photon_adapter.h`'s `rebuild()` / `inject_rows()` are an
// earlier reading of the format and are NOT used here: they summed the 16 columns into one row and overwrote the
// first 16 dimensions of every token, where the reference adds 16 positions.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "ink_photon_recall.h"
#include "strata/photon/photon_sidecar.hpp"

namespace ink2 {

/// The reference's `LearnedHierarchy::groups` (`hiergen_model.h` 155): a chunk is pooled into 4 group means.
constexpr int kPhotonGroups = 4;

/// One token's normalised embedding row: `row * (1 / sqrt(mean(row^2) + eps)) * norm` - the reference's
/// `Weights::normalized_embedding()` (`convert_unlock.cpp` 118-152), in place.  `norm` is `token_embd_norm.weight`
/// (width,) and `eps` the model's `attention.layer_norm_rms_epsilon`.  The sum of squares is a double and the scale a
/// float, as in the reference.
inline void photon_normalize_embedding(float* row, const float* norm, int width, float eps) {
    double squared = 0.0;
    for (int c = 0; c < width; ++c) squared += static_cast<double>(row[c]) * static_cast<double>(row[c]);
    const float inverse_rms = 1.0f / std::sqrt(static_cast<float>(squared / width) + eps);
    for (int c = 0; c < width; ++c) row[c] = row[c] * inverse_rms * norm[c];
}

/// The arithmetic of the reference's `LearnedHierarchy`, over this tree's `SidecarTensors`.  Every tensor is the
/// sidecar's raw F32 buffer in GGUF order, which is the order the reference's `read()` copies (`hiergen_model.h`
/// 48-60), so an index here is the reference's index.
class PhotonHierarchy {
public:
    PhotonHierarchy() = default;
    explicit PhotonHierarchy(const strata::photon::SidecarTensors& sc) : sc_(&sc) {}

    /// "" when the sidecar has what the two formulas read, else the first thing missing.
    std::string why() const {
        if (sc_ == nullptr) return "no sidecar";
        const strata::photon::SidecarTensors& s = *sc_;
        const size_t w = s.width, r = s.rank, c = s.chunk, p = s.prefix;
        if (w == 0 || r == 0 || c == 0 || p == 0) return "the sidecar carries no geometry";
        if (c % kPhotonGroups != 0) return "the chunk is not a multiple of the 4 groups";
        if (s.chunk_weights.size() != c) return "chunk_weights is not (chunk,)";
        if (s.chunk_down.size() != kPhotonGroups * w * r) return "chunk_down is not (4 * width, rank)";
        if (s.chunk_up.size() != r * w) return "chunk_up is not (rank, width)";
        if (s.converter_down.size() != w * r) return "converter_down is not (width, rank)";
        if (s.converter_up.size() != r * p * w) return "converter_up is not (rank, prefix * width)";
        if (s.converter_gate.size() != w * p) return "converter_gate is not (width, prefix)";
        if (s.converter_bias.size() != w * p) return "converter_bias is not (width, prefix)";
        if (s.embedding_rms.empty() || !(s.embedding_rms[0] > 0.0f)) return "embedding_rms is not a positive (1,)";
        if (!s.salience.empty() && s.salience.size() != w) return "salience is not (width,)";
        return "";
    }
    bool ready() const { return why().empty(); }

    int width() const { return static_cast<int>(sc_->width); }
    int chunk() const { return static_cast<int>(sc_->chunk); }
    int prefix() const { return static_cast<int>(sc_->prefix); }
    int tail() const { return static_cast<int>(sc_->tail); }
    float scale() const { return sc_->embedding_rms[0]; }

    /// One archived chunk of `count` tokens into one row of `width`: the reference's `summarize()` (79-116).
    /// `rows` are the tokens' NORMALISED embeddings (`photon_normalize_embedding`), `count` of them, `width` each.
    /// A short chunk (`count < chunk`) is aligned to the END of the chunk (`pad = chunk - count`), as the reference does.
    std::vector<float> summarize(const float* rows, int count) const {
        const int w = width(), c = chunk();
        std::vector<float> out;
        if (count <= 0 || count > c) return out;
        const int pad = c - count;
        const int group_size = c / kPhotonGroups;
        const bool has_salience = !sc_->salience.empty();
        const float denom = scale() * std::sqrt(static_cast<float>(w));
        std::vector<float> pooled(static_cast<size_t>(kPhotonGroups) * w, 0.0f);
        std::vector<float> logits(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            const float* row = rows + static_cast<size_t>(i) * w;
            float* group = pooled.data() + static_cast<size_t>((pad + i) / group_size) * w;
            for (int j = 0; j < w; ++j) group[j] += row[j] / group_size;
            float score = 0.0f;
            if (has_salience) {
                float dot = 0.0f;   // std::inner_product with a float init, as the reference
                for (int j = 0; j < w; ++j) dot += sc_->salience[j] * row[j];
                score = dot / denom;
            }
            logits[static_cast<size_t>(i)] =
                std::log(std::max(sc_->chunk_weights[static_cast<size_t>(pad + i)], 1.0e-20f)) + score;
        }
        const float maximum = *std::max_element(logits.begin(), logits.end());
        std::vector<float> mean(static_cast<size_t>(w), 0.0f);
        float sum = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float weight = std::exp(logits[static_cast<size_t>(i)] - maximum);
            sum += weight;
            const float* row = rows + static_cast<size_t>(i) * w;
            for (int j = 0; j < w; ++j) mean[static_cast<size_t>(j)] += row[j] * weight;
        }
        const std::vector<float> delta = multiply(sc_->chunk_up, multiply(sc_->chunk_down, pooled));
        for (int i = 0; i < w; ++i) mean[static_cast<size_t>(i)] = mean[static_cast<size_t>(i)] / sum + delta[static_cast<size_t>(i)];
        return normalize(std::move(mean), scale());
    }

    /// The coarse session's last hidden state into `prefix` rows of `width`, the rows the local session reads as its
    /// first `prefix` positions after a rollover: the reference's `condition()` (118-129), returned as one flat
    /// (prefix * width,) buffer, row `i` at `i * width`.
    std::vector<float> condition(const std::vector<float>& coarse_hidden) const {
        const int w = width(), p = prefix();
        std::vector<float> out;
        if (static_cast<int>(coarse_hidden.size()) != w) return out;
        const std::vector<float> parent = normalize(coarse_hidden, 1.0f);
        const std::vector<float> expanded = multiply(sc_->converter_up, multiply(sc_->converter_down, parent));
        out.assign(static_cast<size_t>(p) * w, 0.0f);
        const float s = scale();
        for (int i = 0; i < p; ++i)
            for (int j = 0; j < w; ++j) {
                const size_t k = static_cast<size_t>(i) * w + j;
                out[k] = s * (parent[static_cast<size_t>(j)] * sc_->converter_gate[k] + expanded[k] + sc_->converter_bias[k]);
            }
        return out;
    }

    /// The reference's `multiply()` (139-145): `output[i] = <input, matrix[i * n .. i * n + n)>`, `n = input.size()`,
    /// with a float accumulator (`std::inner_product(..., 0.0f)`).  Public for the test.
    static std::vector<float> multiply(const std::vector<float>& matrix, const std::vector<float>& input) {
        std::vector<float> output;
        if (input.empty()) return output;
        output.assign(matrix.size() / input.size(), 0.0f);
        const size_t n = input.size();
        for (size_t i = 0; i < output.size(); ++i) {
            float acc = 0.0f;
            const float* m = matrix.data() + i * n;
            for (size_t k = 0; k < n; ++k) acc += input[k] * m[k];
            output[i] = acc;
        }
        return output;
    }

    /// The reference's `normalize()` (147-153): scale the row to RMS `scale` (`rms` in double, `factor` in float).
    static std::vector<float> normalize(std::vector<float> row, float scale) {
        double squares = 0.0;
        for (float v : row) squares += static_cast<double>(v) * v;
        const float r = row.empty() ? 0.0f : static_cast<float>(std::sqrt(squares / row.size()));
        const float factor = scale / std::max(r, 1.0e-6f);
        for (float& v : row) v *= factor;
        return row;
    }

private:
    const strata::photon::SidecarTensors* sc_ = nullptr;
};

/// What the serve loop does next for one PHOTON conversation.  The caller runs these against its two slots in order.
struct PhotonStep {
    enum class Kind {
        ResetLocal,        ///< reset the local slot (L) to empty
        LocalTokens,       ///< feed `tokens` to L at the positions that follow
        LocalRows,         ///< feed `rows` (count x width embedding rows) to L, through the image-row door
        CoarseRows,        ///< feed `rows` to the coarse slot (C); read C's last hidden state afterwards
        ApplyParent,       ///< read C's last hidden state, `condition()` it and feed the result to L (LocalRows)
    };
    Kind kind;
    std::vector<int32_t> tokens;
    std::vector<float> rows;
    int count = 0;
};

/// The bookkeeping of one PHOTON conversation: which tokens are archived, which are in flight, when a rollover is.
/// Mirrors `hiergen()` (256-379) with `PromptRecall` (Q2 of `.ai_note/plan-photon-redesign.md`): after the 16 parent
/// rows the local slot gets the archived prompt lines that best match the newest user paragraph
/// (`retrieve_records`), and at a rollover during the answer also the newest instruction line(s) the chunk took away
/// (`last_instruction_start`).  The tool prefix and the active-turn prefix (`photon_tool_prefix`,
/// `photon_turn_state`) are not here yet: they only act on a prompt with a tool declaration, and `note()` says so.
class PhotonSession {
public:
    /// The most tokens of a tool declaration the local slot keeps (see `plan_prefill`).
    static constexpr int kToolDeclMax = 16384;

    PhotonSession() = default;
    /// `retrieval_tokens`, `tool_context_tokens` and `active_turn_tokens` are the container's own (`inkling-profile.json`:
    /// 32 / 768 / 384).  Without a vocabulary none of the three acts and the session is the tail + 16 parent rows.
    explicit PhotonSession(const PhotonHierarchy& h, const PhotonVocab* vocab = nullptr, int retrieval_tokens = 0,
                           int tool_context_tokens = 0, int active_turn_tokens = 0)
        : h_(&h), vocab_(vocab), retrieval_(retrieval_tokens), tool_budget_(tool_context_tokens),
          turn_budget_(active_turn_tokens) {}

    /// The prompt's split, the reference's own (265-277): the last `tail` tokens stay tokens; the rest is archived
    /// in `complete` chunks, the first one short by `partial` when the archive is not a whole number of chunks.
    /// Returns the steps of the prefill.  `embed(tokens, n, out)` fills `n` normalised embedding rows.
    template <class EmbedFn>
    std::vector<PhotonStep> plan_prefill(const std::vector<int32_t>& prompt, EmbedFn&& embed) {
        std::vector<PhotonStep> steps;
        clear();
        const int length = static_cast<int>(prompt.size());
        const int c = h_->chunk();
        const int ordinary_tail = h_->tail() > 0 ? (length < c ? length : h_->tail()) : length % c;
        // hiergen() 267-271: the tool declaration (a fixed prefix) and the active turn (the newest request and the
        // newest call/result pair) are kept as original tokens; the latter may lengthen the local tail.
        // The container's `tool_context_tokens` (768) is the reference's budget for a small declaration.  An agent such as
        // Roo declares dozens of tools, thousands of tokens: a declaration cut at 768 is dropped whole, and the model
        // then invents tool names from its training.  So the declaration is kept entire (the local slot is as long as
        // the context, `alloc_slot(.., max_ctx)`) up to `kToolDeclMax`; a budget of 0 still turns it off.
        tools_ = photon_tool_prefix(vocab_, prompt, length - ordinary_tail,
                                    tool_budget_ > 0 ? std::max(tool_budget_, kToolDeclMax) : 0);
        turn_ = photon_turn_state(vocab_, prompt, ordinary_tail, c, tools_.empty() ? 0 : turn_budget_);
        const int tail = turn_.tail;
        const int archive = length - tail;
        const int partial = archive % c;
        complete_ = (archive + c - 1) / c;
        // the reference: `complete == 0 && tail + budget >= chunk ? prompt_tail : 0` (276).  A serve request's answer
        // budget is thousands of tokens, past any chunk, so the condition is `complete == 0` here.
        transition_tail_ = (complete_ == 0) ? h_->tail() : 0;
        // 277 and 286: with a tool declaration the rolling tail and the recall are off - the declaration and the active
        // turn do their work.
        rolling_tail_ = tools_.empty() ? h_->tail() : 0;
        length_ = length;
        archived_ = archive;
        recall_ = PhotonPromptRecall(vocab_, prompt, tools_.empty() ? retrieval_ : 0);
        instruction_start_ = rolling_tail_ ? recall_.last_instruction_start(rolling_tail_) : length;
        steps.push_back({PhotonStep::Kind::ResetLocal, {}, {}, 0});
        if (complete_ > 0) {
            std::vector<float> summaries;
            std::vector<float> rows;
            for (int offset = 0, i = 0; offset < archive; ++i) {
                const int count = (i == 0 && partial) ? partial : c;
                rows.assign(static_cast<size_t>(count) * h_->width(), 0.0f);
                embed(prompt.data() + offset, count, rows.data());
                const std::vector<float> s = h_->summarize(rows.data(), count);
                summaries.insert(summaries.end(), s.begin(), s.end());
                offset += count;
            }
            steps.push_back({PhotonStep::Kind::CoarseRows, {}, summaries, complete_});
            coarse_len_ += complete_;
            push_parent(steps, false);
            ++rollovers_;
        }
        current_.assign(prompt.begin() + archive, prompt.end());
        if (!current_.empty()) steps.push_back({PhotonStep::Kind::LocalTokens, current_, {}, static_cast<int>(current_.size())});
        return steps;
    }

    /// One sampled token: either `LocalTokens` of that one token, or a rollover - the first `consumed` tokens of the
    /// chunk in flight become one row of C, L is reset and rebuilt (`ApplyParent`), and the rest of the chunk is fed to
    /// L again.  The reference's decode loop (338-368).
    template <class EmbedFn>
    std::vector<PhotonStep> on_token(int32_t token, EmbedFn&& embed) {
        std::vector<PhotonStep> steps;
        current_.push_back(token);
        const bool first_transition = coarse_len_ == 0;
        const int c = h_->chunk();
        const int threshold = c + (first_transition ? 0 : rolling_tail_);
        if (static_cast<int>(current_.size()) == threshold) {
            const int consumed = first_transition ? c - transition_tail_ : c;
            std::vector<float> rows(static_cast<size_t>(consumed) * h_->width(), 0.0f);
            embed(current_.data(), consumed, rows.data());
            const std::vector<float> s = h_->summarize(rows.data(), consumed);
            steps.push_back({PhotonStep::Kind::CoarseRows, {}, s, 1});
            ++coarse_len_;
            current_.erase(current_.begin(), current_.begin() + consumed);
            archived_ = std::min(length_, archived_ + consumed);
            steps.push_back({PhotonStep::Kind::ResetLocal, {}, {}, 0});
            push_parent(steps, true);
            ++rollovers_;
            if (!current_.empty()) steps.push_back({PhotonStep::Kind::LocalTokens, current_, {}, static_cast<int>(current_.size())});
        } else {
            steps.push_back({PhotonStep::Kind::LocalTokens, {token}, {}, 1});
        }
        return steps;
    }

    /// The rows `ApplyParent` feeds L: `condition()` of the coarse slot's last hidden state.
    std::vector<float> parent_rows(const std::vector<float>& coarse_hidden) const { return h_->condition(coarse_hidden); }

    void clear() {
        current_.clear();
        coarse_len_ = 0;
        complete_ = 0;
        transition_tail_ = 0;
        rollovers_ = 0;
        recalled_now_ = 0;
        recalled_max_ = 0;
        tools_.clear();
        turn_ = PhotonTurnState();
    }

    int coarse_len() const { return coarse_len_; }
    int rollovers() const { return rollovers_; }
    int in_flight() const { return static_cast<int>(current_.size()); }
    /// The local slot's length right now: `prefix` rows once a parent was applied, plus the tokens in flight.
    int local_len() const {
        return static_cast<int>(tools_.size()) + (coarse_len_ > 0 ? h_->prefix() : 0) +
               static_cast<int>(turn_.prefix.size()) + recalled_now_ + in_flight();
    }
    /// Tokens of the tool declaration and of the active-turn prefix this conversation keeps (0 and 0 without tools).
    int tool_tokens() const { return static_cast<int>(tools_.size()); }
    int turn_prefix_tokens() const { return static_cast<int>(turn_.prefix.size()); }
    bool recall_on() const { return recall_.on(); }
    /// Tokens copied back by the last rebuild of L, and the most of any rebuild (the reference's `copied`).
    int recalled_now() const { return recalled_now_; }
    int recalled_max() const { return recalled_max_; }
    const std::vector<std::pair<int, int>>& recalled_ranges() const { return recall_.restored(); }
    static const char* note() { return "PHOTON session: tool declaration + 16 parent rows + active turn + recall + tail"; }

private:
    /// The reference's `apply_parent()` (hiergen_model.h 290-308), after the local slot was reset: the tool declaration,
    /// the 16 parent rows, the active-turn prefix, then what recall copies back.
    void push_parent(std::vector<PhotonStep>& steps, bool rollover) {
        if (!tools_.empty()) {
            const int n = static_cast<int>(tools_.size());
            steps.push_back({PhotonStep::Kind::LocalTokens, tools_, {}, n});
        }
        steps.push_back({PhotonStep::Kind::ApplyParent, {}, {}, 0});
        if (!turn_.prefix.empty()) {
            const int n = static_cast<int>(turn_.prefix.size());
            steps.push_back({PhotonStep::Kind::LocalTokens, turn_.prefix, {}, n});
        }
        push_recall(steps, rollover);
    }

    /// The part of `apply_parent()` after the turn prefix (hiergen_model.h 299-307).
    void push_recall(std::vector<PhotonStep>& steps, bool rollover) {
        recalled_now_ = 0;
        const int search_end = rollover ? std::min(archived_, instruction_start_) : archived_;
        std::vector<int32_t> copy = recall_.retrieve_records(search_end);
        if (rollover && archived_ > instruction_start_) {
            const std::vector<int32_t>& p = recall_.tokens();
            copy.insert(copy.end(), p.begin() + instruction_start_, p.begin() + archived_);
        }
        recalled_max_ = std::max(recalled_max_, static_cast<int>(copy.size()));
        recalled_now_ = static_cast<int>(copy.size());
        if (!copy.empty()) {
            const int n = static_cast<int>(copy.size());
            steps.push_back({PhotonStep::Kind::LocalTokens, std::move(copy), {}, n});
        }
    }

    const PhotonHierarchy* h_ = nullptr;
    const PhotonVocab* vocab_ = nullptr;
    int retrieval_ = 0;
    int tool_budget_ = 0;
    int turn_budget_ = 0;
    std::vector<int32_t> tools_;
    PhotonTurnState turn_;
    PhotonPromptRecall recall_;
    int length_ = 0;
    int archived_ = 0;
    int instruction_start_ = 0;
    int recalled_now_ = 0;
    int recalled_max_ = 0;
    std::vector<int32_t> current_;
    int coarse_len_ = 0;
    int complete_ = 0;
    int transition_tail_ = 0;
    int rolling_tail_ = 0;
    int rollovers_ = 0;
};

}  // namespace ink2
