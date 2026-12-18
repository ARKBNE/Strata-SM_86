// engine/src/inkling2/ink_photon_recall.h - PHOTON's exact recall: original prompt tokens copied back into the local
// session after the 16 parent rows.
//
// Written 2026-12-17 from the runtime of kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver (`runtime/src/convert_unlock.cpp`
// 587-1095 `PromptRecall`, `runtime/src/hiergen_model.h` 286-307 its use in `hiergen()`; copies in `_tmp_audit/upstream/`).
// Step Q2 of `.ai_note/plan-photon-redesign.md`.
//
// The reference reads the prompt through llama.cpp's vocabulary (`llama_token_to_piece`, `llama_vocab_is_control`,
// `llama_tokenize` of one special marker).  This engine receives token ids only, so `PhotonVocab` holds the same three
// facts, read once from the model's GGUF (`tokenizer.ggml.tokens` + `tokenizer.ggml.token_type`):
//   * piece(id): the token's bytes - the byte-level BPE string mapped back to bytes, empty for a control token
//     (llama.cpp's `special = false`);
//   * is_control(id): token type 3;
//   * marker(text): the id of the special token spelled `text`, or -1.
// Without a vocabulary (a .strata file, a folder, a read that failed) `PromptRecall` is off and the session is exactly
// the tail + 16 rows it was before.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <regex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ink2 {

/// The three facts of the vocabulary PromptRecall reads.  See the header comment.
class PhotonVocab {
public:
    PhotonVocab() = default;

    /// From the GGUF token strings and types (`token_types` may be shorter: missing = 1, normal).
    PhotonVocab(const std::vector<std::string>& tokens, const std::vector<int32_t>& token_types) {
        build_byte_map();
        pieces_.resize(tokens.size());
        control_.assign(tokens.size(), 0);
        for (size_t i = 0; i < tokens.size(); ++i) {
            const int t = i < token_types.size() ? token_types[i] : 1;
            if (t == 3) {
                control_[i] = 1;
                specials_.emplace(tokens[i], static_cast<int32_t>(i));
            } else if (t == 4) {
                pieces_[i] = tokens[i];   // user-defined: its text as written
                specials_.emplace(tokens[i], static_cast<int32_t>(i));
            } else if (t == 1) {
                pieces_[i] = decode_byte_level(tokens[i]);
            }
        }
    }

    bool empty() const { return pieces_.empty(); }
    size_t size() const { return pieces_.size(); }
    const std::string& piece(int32_t id) const {
        static const std::string none;
        return (id >= 0 && static_cast<size_t>(id) < pieces_.size()) ? pieces_[static_cast<size_t>(id)] : none;
    }
    bool is_control(int32_t id) const {
        return id >= 0 && static_cast<size_t>(id) < control_.size() && control_[static_cast<size_t>(id)] != 0;
    }
    int32_t marker(std::string_view text) const {
        const auto it = specials_.find(std::string(text));
        return it == specials_.end() ? -1 : it->second;
    }

    /// Reads `tokenizer.ggml.tokens` and `tokenizer.ggml.token_type` from a GGUF file in full (the shared GGUF reader
    /// keeps only the first 64 items of an array).  The same walk as `extract_gguf_tokenizer_json()`
    /// (ink_gguf_loader.h 193).  "" on success.
    static std::string read_gguf(const std::string& path, PhotonVocab& out) {
        std::FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) return "cannot open " + path;
        std::vector<std::string> tokens;
        std::vector<int32_t> types;
        const std::string why = read_gguf_arrays(fp, tokens, types);
        std::fclose(fp);
        if (!why.empty()) return why;
        if (tokens.empty()) return "the file has no tokenizer.ggml.tokens";
        out = PhotonVocab(tokens, types);
        return "";
    }

    /// GPT-2's byte-level alphabet backwards: the token string's code points to bytes.  A code point outside the
    /// alphabet is kept as its UTF-8.  Public for the test.
    std::string decode_byte_level(const std::string& s) const {
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size();) {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            uint32_t cp = c;
            size_t n = 1;
            if (c >= 0xF0) { cp = c & 0x07; n = 4; }
            else if (c >= 0xE0) { cp = c & 0x0F; n = 3; }
            else if (c >= 0xC0) { cp = c & 0x1F; n = 2; }
            if (i + n > s.size()) { n = 1; cp = c; }
            for (size_t k = 1; k < n; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
            const auto it = byte_of_.find(cp);
            if (it != byte_of_.end()) out.push_back(static_cast<char>(it->second));
            else out.append(s, i, n);
            i += n;
        }
        return out;
    }

private:
    void build_byte_map() {
        if (!byte_of_.empty()) return;
        std::vector<int> bs;
        for (int b = 33; b <= 126; ++b) bs.push_back(b);
        for (int b = 161; b <= 172; ++b) bs.push_back(b);
        for (int b = 174; b <= 255; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b)
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) { bs.push_back(b); cs.push_back(256 + n); ++n; }
        for (size_t i = 0; i < bs.size(); ++i) byte_of_[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
    }

    static std::string read_gguf_arrays(std::FILE* fp, std::vector<std::string>& tokens, std::vector<int32_t>& types) {
        auto rd_u32 = [&](uint32_t& v) { return std::fread(&v, 4, 1, fp) == 1; };
        auto rd_u64 = [&](uint64_t& v) { return std::fread(&v, 8, 1, fp) == 1; };
        auto rd_str = [&](std::string& s) -> bool {
            uint64_t len = 0;
            if (!rd_u64(len) || len > (128ull << 20)) return false;
            s.resize(static_cast<size_t>(len));
            return len == 0 || std::fread(&s[0], 1, static_cast<size_t>(len), fp) == static_cast<size_t>(len);
        };
        auto skip_scalar = [&](uint32_t t) -> bool {
            size_t nb = 0;
            switch (t) {
                case 0: case 1: case 7: nb = 1; break;
                case 2: case 3: nb = 2; break;
                case 4: case 5: case 6: nb = 4; break;
                case 10: case 11: case 12: nb = 8; break;
                case 8: { std::string tmp; return rd_str(tmp); }
                default: return false;
            }
            uint8_t buf[8];
            return std::fread(buf, 1, nb, fp) == nb;
        };
        auto skip_val = [&](auto&& self, uint32_t t) -> bool {
            if (t != 9) return skip_scalar(t);
            uint32_t et = 0; uint64_t cnt = 0;
            if (!rd_u32(et) || !rd_u64(cnt)) return false;
            for (uint64_t i = 0; i < cnt; ++i) if (!self(self, et)) return false;
            return true;
        };
        uint32_t magic = 0, ver = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!rd_u32(magic) || magic != 0x46554747u || !rd_u32(ver) || !rd_u64(n_tensors) || !rd_u64(n_kv))
            return "not a GGUF file";
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t t = 0;
            if (!rd_str(key) || !rd_u32(t)) return "truncated GGUF metadata";
            if (key == "tokenizer.ggml.tokens" && t == 9) {
                uint32_t et = 0; uint64_t cnt = 0;
                if (!rd_u32(et) || !rd_u64(cnt) || et != 8) return "tokenizer.ggml.tokens is not a list of strings";
                tokens.resize(static_cast<size_t>(cnt));
                for (uint64_t j = 0; j < cnt; ++j) if (!rd_str(tokens[j])) return "truncated tokenizer.ggml.tokens";
            } else if (key == "tokenizer.ggml.token_type" && t == 9) {
                uint32_t et = 0; uint64_t cnt = 0;
                if (!rd_u32(et) || !rd_u64(cnt)) return "truncated tokenizer.ggml.token_type";
                types.assign(static_cast<size_t>(cnt), 1);
                for (uint64_t j = 0; j < cnt; ++j) {
                    int32_t v = 1;
                    if (et == 4 || et == 5) { if (std::fread(&v, 4, 1, fp) != 1) return "truncated tokenizer.ggml.token_type"; }
                    else if (!skip_scalar(et)) return "truncated tokenizer.ggml.token_type";
                    types[j] = v;
                }
            } else if (!skip_val(skip_val, t)) {
                return "truncated GGUF metadata";
            }
            if (!tokens.empty() && !types.empty()) break;   // both read: the rest of the header is not needed
        }
        return "";
    }

    std::vector<std::string> pieces_;
    std::vector<uint8_t> control_;
    std::unordered_map<std::string, int32_t> specials_;
    std::unordered_map<uint32_t, uint8_t> byte_of_;
};

inline int photon_ctz(uint32_t x) {   // `__builtin_ctz` of the reference, portable (MSVC has no builtin)
    int n = 0;
    while (!(x & 1u)) { x >>= 1; ++n; }
    return n;
}

/// The reference's `PromptRecall` (convert_unlock.cpp 587-1095), over `PhotonVocab`.  It owns a copy of the prompt.
/// `limit` is the sidecar's `retrieval_tokens` (32 for Inkling2-mini-unlock); 0 turns it off.  The JSON range
/// reporting of the reference (`range()`, `restored()`) is kept as `restored_ranges` pairs.
class PhotonPromptRecall {
public:
    PhotonPromptRecall() = default;
    PhotonPromptRecall(const PhotonVocab* vocab, std::vector<int32_t> prompt_in, int limit_in)
        : vocab(vocab), prompt(std::move(prompt_in)), limit(vocab && !vocab->empty() ? limit_in : 0) {
        if (limit == 0) return;
        constexpr int query_window = 32;
        const int query_lower = std::max(0, int(prompt.size()) - query_window);
        int query_start = query_lower;
        int query_end = static_cast<int>(prompt.size());
        for (int i = query_end - 1; i >= query_lower; --i) {
            const auto& text = piece(prompt[i]);
            if (text.find('?') == std::string::npos && text.find("\xEF\xBC\x9F") == std::string::npos) continue;
            query_end = i + 1;
            for (int j = i - 1; j >= query_lower; --j) {
                const auto& prior = piece(prompt[j]);
                if (vocab->is_control(prompt[j]) || prior.find_first_of(".!?\n") != std::string::npos ||
                    prior.find("\xE3\x80\x82") != std::string::npos || prior.find("\xEF\xBC\x81") != std::string::npos ||
                    prior.find("\xEF\xBC\x9F") != std::string::npos) {
                    query_start = j + 1;
                    break;
                }
            }
            break;
        }
        archive_end = query_start;
        std::unordered_map<std::string, int> query;
        for (int i = query_start; i < query_end; ++i) {
            const auto word = term(prompt[i]);
            if (!word.empty()) query.emplace(word, static_cast<int>(query.size()));
        }
        std::vector<int> counts(query.size());
        matches.reserve(static_cast<size_t>(archive_end));
        std::unordered_map<int32_t, int> cache;
        for (int i = 0; i < archive_end; ++i) {
            const auto token = prompt[i];
            auto ins = cache.emplace(token, -1);
            if (ins.second) {
                const auto found = query.find(term(token));
                if (found != query.end()) ins.first->second = found->second;
            }
            const int id = ins.first->second;
            matches.push_back(static_cast<int8_t>(id));
            if (id >= 0) ++counts[static_cast<size_t>(id)];
        }
        for (int count : counts) weights.push_back(std::log1p(double(archive_end) / (1.0 + count)));
        seen.resize(weights.size());
    }

    bool on() const { return limit > 0; }

    std::vector<int32_t> retrieve(int old_end) {
        const int end = std::clamp(old_end, 0, archive_end);
        if (limit == 0 || end == 0) return {};
        if (end < limit) {
            best_score = 0;
            consider(0, end);
        } else {
            if (next == 0) best_score = 0;
            for (; next + limit <= end; next += 4) consider(next, next + limit);
        }
        if (best_score <= 0) return {};
        std::vector<int32_t> result;
        for (int i = best_start; i < best_end; ++i)
            if (!vocab->is_control(prompt[i])) result.push_back(prompt[i]);
        return result;
    }

    std::vector<int32_t> retrieve_diverse(int old_end) {
        auto original = retrieve(old_end);
        restored_ranges.clear();
        if (best_score > 0) restored_ranges.push_back({best_start, best_end});
        const int end = std::clamp(old_end, 0, archive_end);
        const int width = limit / 2;
        if (!width || end <= limit || original.empty()) return original;
        struct Window { int begin = 0; uint32_t terms = 0; double score = 0; };
        const auto score = [&](uint32_t terms) {
            double result = 0;
            while (terms) {
                result += weights[static_cast<size_t>(photon_ctz(terms))];
                terms &= terms - 1;
            }
            return result;
        };
        const auto visit = [&](const auto& consider_window) {
            std::array<int, 32> cnt{};
            uint32_t terms = 0;
            const auto bit = [](int id) { return uint32_t{1} << id; };
            for (int i = 0; i < end; ++i) {
                const int enter = matches[static_cast<size_t>(i)];
                if (enter >= 0 && enter < 32 && cnt[enter]++ == 0) terms |= bit(enter);
                if (i >= width) {
                    const int leave = matches[static_cast<size_t>(i - width)];
                    if (leave >= 0 && leave < 32 && --cnt[leave] == 0) terms &= ~bit(leave);
                }
                const int begin = i + 1 - width;
                if (begin >= 0 && (begin % 4 == 0 || i + 1 == end) && terms) consider_window(begin, terms);
            }
        };
        Window first, second;
        visit([&](int begin, uint32_t terms) {
            const double value = score(terms);
            if (value >= first.score) first = {begin, terms, value};
        });
        visit([&](int begin, uint32_t terms) {
            if (begin + width > first.begin && first.begin + width > begin) return;
            const double gain = score(terms & ~first.terms);
            if (gain > 0 && gain >= second.score) second = {begin, terms, gain};
        });
        if (second.score <= 0 || score(first.terms | second.terms) <= best_score + 1e-9) return original;
        if (first.begin > second.begin) std::swap(first, second);
        std::vector<int32_t> result;
        restored_ranges.clear();
        for (const int begin : {first.begin, second.begin}) {
            restored_ranges.push_back({begin, begin + width});
            for (int i = begin; i < begin + width; ++i)
                if (!vocab->is_control(prompt[i])) result.push_back(prompt[i]);
        }
        return result;
    }

    /// The start of the last line of the newest user message, within `maximum` tokens of the prompt's end
    /// (convert_unlock.cpp 758-780).  `prompt.size()` without a vocabulary or a user message.
    int last_instruction_start(int maximum) const {
        const int end = static_cast<int>(prompt.size());
        if (vocab == nullptr || vocab->empty()) return end;
        const int lower = std::max(0, end - maximum);
        const int32_t user = vocab->marker("<|message_user|>");
        const int32_t stop = vocab->marker("<|end_message|>");
        const auto last_user = std::find(prompt.rbegin(), prompt.rend(), user);
        if (user < 0 || last_user == prompt.rend()) return end;
        const int user_start = static_cast<int>(last_user.base() - prompt.begin()) - 1;
        const auto user_end = std::find(prompt.begin() + user_start, prompt.end(), stop);
        const int content_end = static_cast<int>(user_end - prompt.begin());
        int newest_text = content_end;
        while (newest_text > user_start + 1 &&
               piece(prompt[newest_text - 1]).find_first_not_of(" \t\r\n") == std::string::npos)
            --newest_text;
        for (int i = newest_text - 1; i >= std::max(lower, user_start + 1); --i) {
            const auto& text = piece(prompt[i]);
            if (text.find('\n') != std::string::npos) return text.back() == '\n' ? i + 1 : i;
        }
        return std::max(lower, user_start);
    }

    /// convert_unlock.cpp 785-872: whole lines of the newest user message scored against its last paragraph, up to
    /// three of them plus the start of a line cut by the window.
    std::vector<int32_t> retrieve_records(int old_end) {
        if (!limit || old_end <= 0) return {};
        const int32_t user = vocab->marker("<|message_user|>");
        const int32_t end_message = vocab->marker("<|end_message|>");
        const auto user_begin = std::find(prompt.rbegin(), prompt.rend(), user);
        if (user < 0 || user_begin == prompt.rend()) return retrieve_diverse(old_end);
        const int begin = static_cast<int>(user_begin.base() - prompt.begin());
        const int end = static_cast<int>(std::find(prompt.begin() + begin, prompt.end(), end_message) - prompt.begin());
        const int cutoff = std::min(old_end, end);
        if (cutoff <= begin) return retrieve_diverse(old_end);
        if (record_prompt_end != end) build_records(begin, end);
        if (records.empty()) return retrieve_diverse(old_end);

        std::vector<size_t> selected;
        uint32_t covered = 0;
        int remaining = 4 * limit;
        int bridge = cutoff;
        for (const auto& record : records) {
            if (!record.excluded && record.start < cutoff && cutoff <= record.end &&
                record.end - record.start <= 2 * limit && cutoff - record.start <= limit) {
                bridge = record.start;
                remaining -= cutoff - bridge;
                break;
            }
        }
        const bool focused_reference = std::count_if(records.begin(), records.end(), [&](const Record& record) {
            return record.has_reference && record.end <= bridge && !record.excluded && record.terms;
        }) >= 2;
        for (int slot = 0; slot < 3; ++slot) {
            double best = 0;
            size_t found = records.size();
            for (size_t i = 0; i < records.size(); ++i) {
                const auto& record = records[i];
                if (record.end > bridge || record.end - record.start > remaining || record.excluded ||
                    (focused_reference && !record.has_reference) ||
                    std::find(selected.begin(), selected.end(), i) != selected.end()) continue;
                const uint32_t new_terms = record.terms & ~covered;
                if (!new_terms) continue;
                const double value = (record.phrase_score + record_score(record.terms) + record_score(new_terms)) *
                                     (record.has_reference ? 2 : 1);
                if (value > best) { best = value; found = i; }
            }
            if (found == records.size()) break;
            const auto& record = records[found];
            covered |= record.terms;
            remaining -= record.end - record.start;
            selected.push_back(found);
        }
        if (selected.size() < 2 &&
            std::none_of(records.begin(), records.end(), [](const Record& record) { return record.excluded; })) {
            auto legacy = retrieve_diverse(old_end);
            if (selected.empty() || restored_ranges.size() != 1 || legacy.size() != size_t(limit)) return legacy;
            const auto& record = records[selected.front()];
            if (record.start >= best_start || best_start - record.start > limit / 4 || best_start >= record.end ||
                record.end > record.start + limit || record.start + limit > cutoff) return legacy;
            const int stop = record.start + limit;
            if (std::any_of(prompt.begin() + record.start, prompt.begin() + stop,
                            [&](int32_t token) { return vocab->is_control(token); })) return legacy;
            restored_ranges = {{record.start, stop}};
            return {prompt.begin() + record.start, prompt.begin() + stop};
        }
        restored_ranges.clear();
        std::vector<int32_t> result;
        const auto append = [&](int first, int last) {
            restored_ranges.push_back({first, last});
            result.insert(result.end(), prompt.begin() + first, prompt.begin() + last);
        };
        std::sort(selected.begin(), selected.end());
        for (size_t i : selected) append(records[i].start, records[i].end);
        if (bridge < cutoff) append(bridge, cutoff);
        return result;
    }

    const std::vector<std::pair<int, int>>& restored() const { return restored_ranges; }
    const std::vector<int32_t>& tokens() const { return prompt; }

private:
    struct Record {
        int start, end;
        uint32_t terms;
        double phrase_score;
        bool excluded;
        bool has_reference;
    };

    double record_score(uint32_t terms) const {
        double s = 0;
        while (terms) {
            s += record_weights[static_cast<size_t>(photon_ctz(terms))];
            terms &= terms - 1;
        }
        return s;
    }

    static std::vector<std::string> excluded_labels(const std::string& query) {
        std::vector<std::string> labels;
        static const std::regex english(
            R"((?:^|[.!?]\s+)(?:please\s+)?(?:ignore|omit|exclude|do not use)\s+(?:the\s+)?([^.!?,;]+))",
            std::regex::icase);
        for (std::sregex_iterator it(query.begin(), query.end(), english), e; it != e; ++it) {
            const auto label = (*it)[1].str();
            if (label.size() <= 48) labels.push_back(label);
        }
        // は除外 を除外 を採用しない は採用しない を使わない は使わない は採用せず
        static const char* const verbs[] = {
            "\xE3\x81\xAF\xE9\x99\xA4\xE5\xA4\x96", "\xE3\x82\x92\xE9\x99\xA4\xE5\xA4\x96",
            "\xE3\x82\x92\xE6\x8E\xA1\xE7\x94\xA8\xE3\x81\x97\xE3\x81\xAA\xE3\x81\x84",
            "\xE3\x81\xAF\xE6\x8E\xA1\xE7\x94\xA8\xE3\x81\x97\xE3\x81\xAA\xE3\x81\x84",
            "\xE3\x82\x92\xE4\xBD\xBF\xE3\x82\x8F\xE3\x81\xAA\xE3\x81\x84",
            "\xE3\x81\xAF\xE4\xBD\xBF\xE3\x82\x8F\xE3\x81\xAA\xE3\x81\x84",
            "\xE3\x81\xAF\xE6\x8E\xA1\xE7\x94\xA8\xE3\x81\x9B\xE3\x81\x9A"};
        // 。 、 \n
        static const char* const separators[] = {"\xE3\x80\x82", "\xE3\x80\x81", "\n"};
        // の記録 の文書 の項目
        static const char* const generics[] = {"\xE3\x81\xAE\xE8\xA8\x98\xE9\x8C\xB2", "\xE3\x81\xAE\xE6\x96\x87\xE6\x9B\xB8",
                                               "\xE3\x81\xAE\xE9\xA0\x85\xE7\x9B\xAE"};
        for (const char* verb : verbs) {
            const auto at = query.find(verb);
            if (at == std::string::npos) continue;
            size_t first = 0;
            for (const char* sep : separators) {
                const std::string s(sep);
                const auto boundary = query.rfind(s, at);
                if (boundary != std::string::npos) first = std::max(first, boundary + s.size());
            }
            auto label = query.substr(first, at - first);
            for (const char* g : generics) {
                const std::string generic(g);
                if (label.size() > generic.size() &&
                    label.compare(label.size() - generic.size(), generic.size(), generic) == 0) {
                    label.resize(label.size() - generic.size());
                    break;
                }
            }
            if (!label.empty() && label.size() <= 36) labels.push_back(std::move(label));
        }
        return labels;
    }

    static std::string_view record_heading(std::string_view line) {
        const auto start = line.find_first_not_of(" \t\r");
        if (start == std::string_view::npos) return {};
        line.remove_prefix(start);
        // 【 】 and [ ]
        const std::pair<std::string_view, std::string_view> shapes[] = {
            {std::string_view("\xE3\x80\x90"), std::string_view("\xE3\x80\x91")},
            {std::string_view("["), std::string_view("]")}};
        for (const auto& shape : shapes) {
            if (line.compare(0, shape.first.size(), shape.first) != 0) continue;
            const auto e = line.find(shape.second, shape.first.size());
            if (e != std::string_view::npos) return line.substr(shape.first.size(), e - shape.first.size());
        }
        const auto e = line.find_first_of(":|\r\n");
        // the reference: `end > 48 ? {} : substr(0, end)` - npos (no separator) is > 48 too, so a bare line has no heading
        return e > 48 ? std::string_view{} : line.substr(0, e);
    }

    static uint64_t join(int32_t a, int32_t b) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
    }

    void build_records(int begin, int end) {
        record_prompt_end = end;
        records.clear();
        std::vector<std::pair<int, int>> lines;
        int start = begin;
        for (int i = begin; i < end; ++i) {
            const int32_t token = prompt[i];
            if (piece(token).find('\n') != std::string::npos || vocab->is_control(token)) {
                if (i + 1 > start) lines.push_back({start, i + 1});
                start = i + 1;
            }
        }
        if (start < end) lines.push_back({start, end});
        while (!lines.empty() && std::all_of(prompt.begin() + lines.back().first, prompt.begin() + lines.back().second,
                                             [&](int32_t id) {
                                                 return piece(id).find_first_not_of(" \t\n\r") == std::string::npos;
                                             }))
            lines.pop_back();
        if (lines.size() < 3) return;
        const int query_start = std::max(lines.back().first, end - 128);
        std::string query_text;
        for (int i = std::max(lines.back().first, end - 256); i < end; ++i) query_text += piece(prompt[i]);
        const auto labels = excluded_labels(query_text);
        static const std::regex reference_pattern(R"([[:alpha:]][[:alnum:]]{0,15}[-_][0-9][[:alnum:]-]{1,20})");
        std::vector<std::string> references;
        for (std::sregex_iterator it(query_text.begin(), query_text.end(), reference_pattern), last; it != last; ++it)
            references.push_back(it->str());
        std::unordered_map<std::string, int> query;
        std::unordered_map<uint64_t, int> phrases;
        for (int i = query_start; i < end; ++i) {
            const int32_t token = prompt[i];
            auto word = term(token);
            if (!word.empty() && query.size() < 32) query.emplace(std::move(word), static_cast<int>(query.size()));
            if (i > query_start) phrases.emplace(join(prompt[i - 1], token), 0);
        }
        if (query.empty()) return;
        std::unordered_map<int32_t, int> index;
        std::array<int, 32> counts{};
        for (int i = begin; i < query_start; ++i) {
            auto ins = index.emplace(prompt[i], -1);
            if (ins.second) {
                const auto word = query.find(term(prompt[i]));
                if (word != query.end()) ins.first->second = word->second;
            }
            if (ins.first->second >= 0) ++counts[static_cast<size_t>(ins.first->second)];
            if (i > begin) {
                const auto hit = phrases.find(join(prompt[i - 1], prompt[i]));
                if (hit != phrases.end()) ++hit->second;
            }
        }
        for (size_t i = 0; i < query.size(); ++i)
            record_weights[i] = std::log1p(double(query_start - begin) / (1.0 + counts[i]));
        for (const auto& line : lines) {
            const int a = line.first, b = line.second;
            if (b > query_start || b - a < 3 || b - a > 2 * limit ||
                std::any_of(prompt.begin() + a, prompt.begin() + b, [&](int32_t token) { return vocab->is_control(token); }))
                continue;
            uint32_t terms = 0;
            double sc = 0;
            for (int i = a; i < b; ++i) {
                const auto it = index.find(prompt[i]);
                const int k = it == index.end() ? -1 : it->second;
                if (k >= 0) terms |= uint32_t{1} << k;
                if (i > a) {
                    const auto p = phrases.find(join(prompt[i - 1], prompt[i]));
                    if (p != phrases.end()) sc += std::log1p(double(query_start - begin) / (1.0 + p->second));
                }
            }
            std::string raw;
            for (int i = a; i < b; ++i) raw += piece(prompt[i]);
            const auto heading = record_heading(raw);
            const bool excluded = std::any_of(labels.begin(), labels.end(), [&](const std::string& label) {
                return heading.find(label) != std::string_view::npos;
            });
            const bool has_reference = std::any_of(references.begin(), references.end(), [&](const std::string& ref) {
                return raw.find(ref) != std::string::npos;
            });
            records.push_back({a, b, terms, sc, excluded, has_reference});
        }
    }

    static bool word_char(unsigned char c) {
        return c >= 128 || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    }

    const std::string& piece(int32_t token) const { return vocab->piece(token); }

    std::string term(int32_t token) const {
        if (vocab->is_control(token)) return {};
        std::string result;
        bool non_ascii = false;
        for (const unsigned char c : piece(token)) {
            if (!word_char(c)) continue;
            non_ascii |= c >= 128;
            result += (c >= 'A' && c <= 'Z') ? char(c + ('a' - 'A')) : char(c);
        }
        return result.size() >= 3 || non_ascii ? result : std::string{};
    }

    void consider(int begin, int end) {
        std::fill(seen.begin(), seen.end(), false);
        double sc = 0;
        for (int i = begin; i < end; ++i) {
            const int id = matches[static_cast<size_t>(i)];
            if (id >= 0 && !seen[static_cast<size_t>(id)]) {
                sc += weights[static_cast<size_t>(id)];
                seen[static_cast<size_t>(id)] = true;
            }
        }
        if (sc > 0 && sc >= best_score) {
            best_score = sc;
            best_start = begin;
            best_end = end;
        }
    }

    const PhotonVocab* vocab = nullptr;
    std::vector<int32_t> prompt;
    int limit = 0;
    int archive_end = 0;
    std::vector<int8_t> matches;
    std::vector<double> weights;
    std::vector<bool> seen;
    int next = 0;
    int best_start = 0;
    int best_end = 0;
    double best_score = 0;
    std::vector<std::pair<int, int>> restored_ranges;
    int record_prompt_end = -1;
    std::array<double, 32> record_weights{};
    std::vector<Record> records;
};


/// The reference's `photon_tool_prefix` (hiergen_model.h 166-190): the tool declaration of a prompt, original tokens, as
/// a small fixed prefix of the local session.  The template writes it as `<|message_system|>tool_declare<|content_xml|>`
/// JSON `<|end_message|>` near the start of the prompt.  This engine has no tokenizer, so the three parts are recognised
/// by their pieces: `<|message_system|>`, then tokens whose text joins to "tool_declare", then `<|content_xml|>`, all
/// within the first `kDeclHead` tokens.  The declaration is returned only whole: if no `<|end_message|>` ends it within
/// `limit` tokens (and before `archived`), nothing is returned, never half a schema.  Empty on a prompt without tools.
inline std::vector<int32_t> photon_tool_prefix(const PhotonVocab* vocab, const std::vector<int32_t>& prompt, int archived,
                                               int limit) {
    if (vocab == nullptr || vocab->empty() || archived <= 0 || limit <= 0) return {};
    constexpr int kDeclHead = 12;
    const int32_t sys = vocab->marker("<|message_system|>");
    const int32_t xml = vocab->marker("<|content_xml|>");
    const int32_t stop = vocab->marker("<|end_message|>");
    if (sys < 0 || xml < 0 || stop < 0) return {};
    const int head_end = std::min<int>(archived, kDeclHead);
    int first = -1;
    for (int i = 0; i < head_end; ++i) if (prompt[static_cast<size_t>(i)] == sys) { first = i; break; }
    if (first < 0) return {};
    // the name between the two markers
    std::string name;
    int content = -1;
    for (int i = first + 1; i < head_end; ++i) {
        if (prompt[static_cast<size_t>(i)] == xml) { content = i; break; }
        name += vocab->piece(prompt[static_cast<size_t>(i)]);
    }
    if (content < 0 || name != "tool_declare") return {};
    const int count = content + 1 - first;
    const int maximum = std::min(archived, first + std::min(limit, archived - first));
    if (maximum - first <= count) return {};
    for (int i = content + 1; i < maximum; ++i)
        if (prompt[static_cast<size_t>(i)] == stop)
            return std::vector<int32_t>(prompt.begin() + first, prompt.begin() + i + 1);
    return {};
}

/// The reference's `PhotonTurnState` and `photon_turn_state` (hiergen_model.h 192-254): the active request and the newest
/// complete call/result pair, kept as original framed tokens in a hard budget so compression does not cut them.
/// `tail` is the local tail the caller chose; `result.tail` may be longer (the whole newest request, or the newest
/// call+result, when it is at most `chunk / 2`), and `prefix` holds what no longer fits the tail.  The volatile tool
/// result itself is never invented: it is only copied when it is inside `limit`.
/// The most tokens of the newest user message that `photon_turn_state` keeps whole when no tool result follows it.
constexpr int kUserTurnMax = 4096;
/// The most tokens of the newest call+result that `photon_turn_state` makes the local tail.
constexpr int kToolResultMax = 6144;
/// A user message shorter than this is not "the request" for `photon_turn_state` (see there).
constexpr int kRequestMin = 512;
/// The most tokens of the work since the request (calls, results, the client's short messages) kept as the local tail.
constexpr int kRecentMax = 8192;

struct PhotonTurnState {
    int tail = 0;
    std::vector<int32_t> prefix;
};

inline PhotonTurnState photon_turn_state(const PhotonVocab* vocab, const std::vector<int32_t>& prompt, int tail, int chunk,
                                         int limit) {
    PhotonTurnState result;
    result.tail = tail;
    const int length = static_cast<int>(prompt.size());
    if (vocab == nullptr || vocab->empty() || limit <= 0 || length <= chunk) return result;
    const int32_t user = vocab->marker("<|message_user|>");
    const int32_t model = vocab->marker("<|message_model|>");
    const int32_t tool = vocab->marker("<|message_tool|>");
    const int32_t end = vocab->marker("<|end_message|>");
    if (user < 0 || model < 0 || tool < 0 || end < 0) return result;
    // The user message that holds the request.  The reference takes the newest one.  An agent client (Roo) sends the
    // request in the first user message and, from the second round on, a short user message of its own after every tool
    // result (the environment details: open files, the clock, a hint about the todo list), so the newest user message
    // is not the request.  A user message is the request when it is not one of those short ones: the newest user
    // message of at least `kRequestMin` tokens, or the newest one when none is that long (a short chat).
    int request_first = -1;
    int newest_user = -1;
    for (int i = length - 1; i >= 0; --i) {
        if (prompt[static_cast<size_t>(i)] != user) continue;
        if (newest_user < 0) newest_user = i;
        int stop = length;
        for (int j = i + 1; j < length; ++j) {
            const int32_t id = prompt[static_cast<size_t>(j)];
            if (id == end) { stop = j + 1; break; }
        }
        if (stop - i >= kRequestMin) { request_first = i; break; }
    }
    if (request_first < 0) request_first = newest_user;
    if (request_first < 0) return result;
    // newest tool result after it
    int tool_first = -1;
    for (int i = length - 1; i > request_first; --i) if (prompt[static_cast<size_t>(i)] == tool) { tool_first = i; break; }
    if (tool_first < 0) {
        // keep the whole latest request when it fits a short local tail
        const int from_request = length - request_first;
        if (from_request <= chunk / 2) {
            result.tail = std::max(tail, from_request);
            return result;
        }
        // The reference stops here.  An agent client does not fit that: Roo writes the user's words and then a long
        // block of environment details (the open files, the workspace listing) into the SAME user message, so the
        // request is thousands of tokens from the end and the rolling tail only shows the end of the block.  The
        // newest user message is kept whole as the active-turn prefix, up to `kUserTurnMax`, original framed tokens.
        int request_end = -1;
        for (int i = request_first; i < length; ++i) if (prompt[static_cast<size_t>(i)] == end) { request_end = i; break; }
        if (request_end >= 0 && request_end + 1 - request_first <= kUserTurnMax && request_first < length - result.tail)
            result.prefix.insert(result.prefix.end(), prompt.begin() + request_first, prompt.begin() + request_end + 1);
        return result;
    }
    // the model's call that this result answers: the newest model message before the result, but after the request
    int call_first = tool_first;
    for (int i = tool_first - 1; i > request_first; --i) if (prompt[static_cast<size_t>(i)] == model) { call_first = i; break; }
    int tool_end = -1;
    for (int i = tool_first; i < length; ++i) if (prompt[static_cast<size_t>(i)] == end) { tool_end = i; break; }
    if (tool_end < 0) return result;
    const int from_call = length - call_first;
    // The reference widens the local tail to the newest call+result only when that is at most `chunk / 2`.  A tool
    // result of an agent is often longer (a file, a command's output); it still has to be seen whole, so it is also
    // widened up to `kToolResultMax` (the tail is original tokens, as before).
    if (from_call <= std::max(chunk / 2, kToolResultMax)) result.tail = from_call;
    int request_end = -1;
    for (int i = request_first; i < tool_first; ++i) if (prompt[static_cast<size_t>(i)] == end) { request_end = i; break; }
    // The newest call+result alone is not enough for a task of many tool rounds: the model no longer sees what it already
    // ran and read, and runs the same listing again and again.  The work since the request is kept as original tokens
    // too, its newest `kRecentMax` tokens (all of it when it is shorter), so the local tail is the recent rounds.
    if (request_end >= 0) {
        const int since_request = length - (request_end + 1);
        result.tail = std::max(result.tail, std::min(since_request, kRecentMax));
    }
    const int archive_end = length - result.tail;
    // The reference keeps the request only when it is at most `limit / 2` (192 tokens).  A user message of an agent
    // client is the request plus a block of environment details, thousands of tokens, and the model must still see the
    // request in the tenth tool round: it is kept whole up to `kUserTurnMax`, as when no tool result follows it.
    const int request_cap = std::max(limit / 2, kUserTurnMax);
    if (request_end >= 0 && request_end < archive_end && request_end + 1 - request_first <= request_cap)
        result.prefix.insert(result.prefix.end(), prompt.begin() + request_first, prompt.begin() + request_end + 1);
    // the newest call and result: the reference's own budget (`limit`) on top of the request
    const int pair_room = limit - (static_cast<int>(result.prefix.size()) > limit / 2 ? limit / 2 : static_cast<int>(result.prefix.size()));
    if (call_first < archive_end && tool_end < archive_end && tool_end + 1 - call_first <= pair_room)
        result.prefix.insert(result.prefix.end(), prompt.begin() + call_first, prompt.begin() + tool_end + 1);
    return result;
}

}  // namespace ink2
