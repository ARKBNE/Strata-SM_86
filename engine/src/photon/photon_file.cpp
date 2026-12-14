// src/photon/photon_file.cpp - see include/strata/photon/photon_file.hpp
#include "strata/photon/photon_file.hpp"

#include <cstdlib>
#include <set>

namespace strata::photon {
namespace {

void skip_ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
}

/// One JSON value's text, with `pos` on its first byte; the returned string is that text.
std::string raw_value(const std::string& s, size_t& pos, size_t& start) {
    skip_ws(s, pos);
    start = pos;
    if (pos >= s.size()) return std::string();
    const char c = s[pos];
    if (c == '"') {                                    // a string: up to the closing quote
        ++pos;
        while (pos < s.size()) {
            const char x = s[pos];
            if (x == '\\') { if (pos + 1 < s.size()) ++pos; }
            else if (x == '"') { ++pos; return s.substr(start, pos - start); }
            ++pos;
        }
        return std::string();                          // unterminated
    }
    if (c == '{' || c == '[') {                        // an object or array: match the brackets
        const char close = c == '{' ? '}' : ']';
        size_t depth = 0;
        bool in_str = false;
        for (; pos < s.size(); ++pos) {
            const char x = s[pos];
            if (in_str) {
                if (x == '\\') { if (pos + 1 < s.size()) ++pos; }
                else if (x == '"') in_str = false;
                continue;
            }
            if (x == '"') { in_str = true; continue; }
            if (x == '{' || x == '[') { ++depth; continue; }
            if (x == '}' || x == ']') {
                if (depth == 0) {                      // the value's own closing bracket
                    if (x != close) return std::string();
                    ++pos;
                    return s.substr(start, pos - start);
                }
                --depth;                               // a nested object/array closed
            }
        }
        return std::string();                          // unterminated
    }
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']') ++pos;
    return s.substr(start, pos - start);
}


/// The text of the value at `pos`, which the caller has verified is `[`.  `pos` ends after the `]`.
std::string array_at(const std::string& s, size_t& pos) {
    if (pos >= s.size() || s[pos] != '[') return std::string();
    size_t start = pos;
    size_t depth = 0;
    bool in_str = false;
    for (; pos < s.size(); ++pos) {
        const char x = s[pos];
        if (in_str) {
            if (x == '\\') { if (pos + 1 < s.size()) ++pos; }
            else if (x == '"') in_str = false;
            continue;
        }
        if (x == '"') { in_str = true; continue; }
        if (x == '[' || x == '{') { ++depth; continue; }
        if (x == ']' || x == '}') {
            --depth;
            if (depth == 0) { ++pos; return s.substr(start, pos - start); }
        }
    }
    return std::string();
}

/// The value of `"key"` inside the object `pos` points at.  An unknown key's value is skipped over it.
std::string value_of(const std::string& s, size_t& pos, const char* key) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '{') return std::string();
    ++pos;
    for (;;) {
        skip_ws(s, pos);
        if (pos >= s.size()) return std::string();
        if (s[pos] == '}') { ++pos; return std::string(); }
        if (s[pos] == ',') { ++pos; continue; }
        if (s[pos] != '"') return std::string();
        const size_t ks = pos;
        ++pos;
        while (pos < s.size() && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < s.size()) ++pos;
            ++pos;
        }
        if (pos >= s.size()) return std::string();
        const std::string k = s.substr(ks + 1, pos - ks - 1);
        ++pos;                                        // the closing quote
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != ':') return std::string();
        ++pos;
        size_t vs = 0;
        const std::string raw = raw_value(s, pos, vs);
        if (k == key) return raw;
        // another key: the value is already consumed, so continue with the next one
    }
}

/// The value of `"key"` inside the object that starts at `at` (the caller does not move past it).  Used by
/// `parse()`, which reads the same header several times and must not lose its place between the calls.
std::string key_at(const std::string& s, size_t at, const char* key) {
    size_t p = at;
    return value_of(s, p, key);
}

/// `"key": "text"` -> text without the quotes and with the escapes the header uses (`\"`, `\\`, `\uXXXX`).
std::string unquote(const std::string& v) {
    if (v.size() < 2 || v.front() != '"' || v.back() != '"') return v;
    std::string out;
    out.reserve(v.size());
    for (size_t i = 1; i + 1 < v.size();) {
        const char c = v[i];
        if (c != '\\') { out.push_back(c); ++i; continue; }
        ++i;
        if (i + 1 >= v.size()) break;
        const char e = v[i++];
        switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
            if (i + 4 >= v.size()) { out.push_back('?'); i += 4; break; }
            const unsigned cp = static_cast<unsigned>(std::strtoul(v.substr(i, 4).c_str(), nullptr, 16));
            i += 4;
            if (cp < 0x80) out.push_back(static_cast<char>(cp));
            else if (cp < 0x800) { out.push_back(static_cast<char>(0xC0 | (cp >> 6))); out.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
            else { out.push_back(static_cast<char>(0xE0 | (cp >> 12))); out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F))); out.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
            break;
        }
        default: out.push_back(e); break;
        }
    }
    return out;
}

}  // namespace

std::string json_value(const std::string& s, size_t& pos, const char* key) { return value_of(s, pos, key); }

bool json_number_at(const std::string& s, size_t at, const char* key, uint64_t& out) {
    const std::string raw = key_at(s, at, key);
    if (raw.empty() || raw.front() == '"') return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(raw.c_str(), &end, 10);
    if (end == raw.c_str()) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool json_number(const std::string& s, size_t& pos, const char* key, uint64_t& out) {
    const std::string raw = value_of(s, pos, key);
    if (raw.empty() || raw.front() == '"') return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(raw.c_str(), &end, 10);
    if (end == raw.c_str()) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

// ---- the container ----

bool PhotonFile::parse(std::string& err) {
    const std::string format = unquote(key_at(header_json_, 0, "format"));
    if (format != "photon-container") {
        err = "the container header is not format \"photon-container\" (it is " + format + ")";
        return false;
    }
    uint64_t version = 0;
    if (!json_number_at(header_json_, 0, "version", version) || version != 1) {
        err = "the container header version is " + std::to_string(version) + ", this reader handles v1";
        return false;
    }
    version_ = version;

    // entries: an array of {name, offset, size, sha256}.  The array is anchored at the "entries" key.  A scan
    // from the start of the header for the first `[` lands on an earlier one - the `"format"` value of the
    // header is a string, but any value before `entries` that holds an array would be read as the members.
    {
        size_t q = header_json_.find("\"entries\"", 0);
        q = q == std::string::npos ? 0 : header_json_.find('[', q);
        if (q == std::string::npos) q = 0;
        const std::string entries = array_at(header_json_, q);
        size_t e = 1;                                  // past the opening bracket
        for (;;) {
            skip_ws(entries, e);
            if (e >= entries.size()) break;
            if (entries[e] == ']') break;
            if (entries[e] == ',') { ++e; continue; }
            if (entries[e] != '{') break;
            ++e;
            Member m;
            std::string raw_name, raw_off, raw_size, raw_sha;
            bool closed = false;
            for (;;) {
                skip_ws(entries, e);
                if (e >= entries.size()) break;
                if (entries[e] == '}') { ++e; closed = true; break; }
                if (entries[e] == ',') { ++e; continue; }
                if (entries[e] != '"') break;
                const size_t st = e;
                ++e;
                while (e < entries.size() && entries[e] != '"') {
                    if (entries[e] == '\\' && e + 1 < entries.size()) ++e;
                    ++e;
                }
                const std::string k = entries.substr(st + 1, e - st - 1);
                ++e;
                skip_ws(entries, e);
                if (e >= entries.size() || entries[e] != ':') break;
                ++e;
                size_t vs = 0;
                const std::string raw = raw_value(entries, e, vs);
                if (k == "name") raw_name = unquote(raw);
                else if (k == "offset") raw_off = raw;
                else if (k == "size") raw_size = raw;
                else if (k == "sha256") raw_sha = raw;
            }
            if (raw_name.empty() && !closed) break;
            m.name = raw_name;
            m.offset = raw_off.empty() ? 0 : std::strtoull(raw_off.c_str(), nullptr, 10);
            m.size = raw_size.empty() ? 0 : std::strtoull(raw_size.c_str(), nullptr, 10);
            m.sha256 = raw_sha.empty() ? std::string() : unquote(raw_sha);
            members_.push_back(std::move(m));
            skip_ws(entries, e);
            if (e < entries.size() && entries[e] == ']') break;
        }
    }
    if (members_.empty()) {
        err = "the container header names no member";
        return false;
    }
    std::set<std::string> seen;
    for (const Member& m : members_)
        if (!seen.insert(m.name).second) {
            err = "the container has two members named " + m.name;
            return false;
        }

    // runtime: {source, hierarchy, compatibility, calibration, ...}.  The key is looked up from where the value
    // starts (the first `}` of a nested object would end `raw_value` early otherwise).
    size_t rp = header_json_.find("\"runtime\"", 0);
    if (rp != std::string::npos) {
        rp = header_json_.find('{', rp);
        size_t rs = 0;
        const std::string runtime = raw_value(header_json_, rp, rs);
        if (!runtime.empty()) {
            size_t hp = runtime.find("\"hierarchy\"", 0);
            if (hp != std::string::npos) {
                hp = runtime.find('{', hp);
                size_t hs = 0;
                const std::string h = raw_value(runtime, hp, hs);
                if (!h.empty()) {
                    uint64_t v = 0;
                    if (json_number_at(h, 0, "chunk_size", v)) hierarchy_.chunk_size = v;
                    if (json_number_at(h, 0, "prefix_tokens", v)) hierarchy_.prefix_tokens = v;
                    if (json_number_at(h, 0, "training_steps", v)) hierarchy_.training_steps = v;
                    if (json_number_at(h, 0, "prompt_tail_tokens", v)) hierarchy_.prompt_tail_tokens = v;
                    if (json_number_at(h, 0, "retrieval_tokens", v)) hierarchy_.retrieval_tokens = v;
                    if (json_number_at(h, 0, "tool_context_tokens", v)) hierarchy_.tool_context_tokens = v;
                    if (json_number_at(h, 0, "active_turn_tokens", v)) hierarchy_.active_turn_tokens = v;
                    size_t vs = 0;
                    const std::string w = value_of(h, vs, "weights");
                    if (!w.empty()) hierarchy_.weights = unquote(w);
                    vs = 0;
                    const std::string s1 = value_of(h, vs, "source_sha256");
                    if (!s1.empty()) hierarchy_.source_sha256 = unquote(s1);
                    vs = 0;
                    const std::string s2 = value_of(h, vs, "weights_sha256");
                    if (!s2.empty()) hierarchy_.weights_sha256 = unquote(s2);
                }
            }
        }
    }

    payload_start_ = photon_align(8 + 8 + header_json_.size());
    uint64_t end = payload_start_;
    for (const Member& m : members_) end = std::max(end, payload_start_ + m.offset + m.size);
    payload_end_ = end;
    return true;
}

}  // namespace strata::photon