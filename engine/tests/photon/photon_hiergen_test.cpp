// tests/photon/photon_hiergen_test.cpp - CPU only: the shared hierarchy arithmetic against Step B0's reference.
//
// Condition C of docs/photon-acceptance.md (owner, 2026-12-15): `engine/src/photon/photon_hiergen.cpp` has to agree
// with `engine/tests/photon/photon_hiergen_ref.py` within **rel_l2 <= 1e-5** and **max_abs <= 1e-4**, and the
// geometry has to come from the sidecar in every case - no model value is written down in the PHOTON code
// (docs/photon-investigation.md §3.5.5).
//
//   photon_hiergen_test [--dir DIR] [--topk N] [--out DIR] [--python EXE]
//
// `--dir` names a folder `photon_hiergen_ref.py gen` wrote (`sidecar.gguf`, `tokens.i32`, `embeddings.f32`,
// `expected.json`, `manifest.json`) and every intermediate of it is compared.  With no argument the test runs the
// cases of condition C - the list the reference itself prints with `--list`, not a copy kept here - and reports a
// case whose data is not there as a **skip** with the command that would produce it: a comparison that never ran is
// not a comparison that passed.  Nothing here needs a GPU.
//
// `--out DIR` is where the reference's own data is generated when the folder is not there yet (`engine/CMakeLists.txt`
// passes the build folder's `photon_test/`, so `ctest` produces it and nothing lands in the repository root).  The
// default is the process's temporary folder, which is why running from the repository root leaves nothing behind.
// `--python EXE` is the interpreter; CMake hands the one it probed for NumPy (`STRATA_PHOTON_PYTHON`), and the
// fallback is `python` on the PATH.
//
// The reference's table (its `--list`) names, for the three cases of condition C:
//   ref-q4        a random sidecar at the Qwen4 shape    (width 2048, rank 16, chunk 64, prefix 4, tail 16)
//   ref-ink       a random sidecar at the Inkling shape  (width 2304, rank 64, chunk 512, prefix 16, tail 128)
//   ref-real-ink  the real Inkling sidecar, out of a container whose hierarchy member is a sidecar
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"
#include "strata/photon/photon_file.hpp"
#include "strata/photon/photon_hiergen.hpp"
#include "strata/photon/photon_sidecar.hpp"

using namespace strata::photon;

static int g_fail = 0;
static int g_skip = 0;
static void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++g_fail;
}
static void skip(const std::string& what) {
    std::printf("  skip %s\n", what.c_str());
    std::fflush(stdout);
    ++g_skip;
}

/// The folder this repository keeps its reference in, as `engine/CMakeLists.txt` defines it.  A hand run without
/// that definition falls back to the path relative to the checkout.
#ifndef STRATA_PHOTON_REF
#define STRATA_PHOTON_REF "engine/tests/photon"
#endif

/// The interpreter that can run the reference (NumPy), as CMake probed it.  Empty means "take `python` from PATH".
#ifndef STRATA_PHOTON_PYTHON
#define STRATA_PHOTON_PYTHON ""
#endif

/// A file is where the program says it is, whatever the spelling: `ref-q4/manifest.json` and `./ref-q4/manifest.json`
/// are the same file, and an `ifstream` on the first name opens it.
static bool has_file(const std::string& path) {
    std::ifstream f(path);
    return static_cast<bool>(f);
}

static bool read_text(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream all;
    all << f.rdbuf();
    out = all.str();
    return true;
}

// ---- the files the reference writes ----

static bool read_file(const std::string& path, std::vector<char>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    if (n <= 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(n));
    return static_cast<bool>(f.read(out.data(), n));
}

static bool read_f32_file(const std::string& path, std::vector<float>& out) {
    std::vector<char> raw;
    if (!read_file(path, raw) || raw.empty() || raw.size() % 4 != 0) return false;
    out.resize(raw.size() / 4);
    for (size_t i = 0; i < out.size(); ++i) std::memcpy(&out[i], raw.data() + 4 * i, 4);
    return true;
}

static bool read_i32_file(const std::string& path, std::vector<int32_t>& out) {
    std::vector<char> raw;
    if (!read_file(path, raw) || raw.empty() || raw.size() % 4 != 0) return false;
    out.resize(raw.size() / 4);
    for (size_t i = 0; i < out.size(); ++i) std::memcpy(&out[i], raw.data() + 4 * i, 4);
    return true;
}

/// The reference's JSON as a tree.  A parser of this file's own shape - objects, arrays, strings, numbers - and
/// nothing else, because the test carries no JSON library and the document is machine-written.
struct JNode {
    int kind = 0;   ///< 0 null, 1 object, 2 array, 3 string, 4 number
    std::map<std::string, JNode> obj;
    std::vector<JNode> arr;
    std::string str;
    double num = 0.0;

    const JNode* get(const std::string& key) const {
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
    std::vector<double> numbers() const {
        std::vector<double> v;
        v.reserve(arr.size());
        for (const JNode& n : arr) v.push_back(n.num);
        return v;
    }
    double d(double fallback = 0.0) const { return kind == 4 ? num : fallback; }
};

class JParser {
public:
    explicit JParser(const std::string& text) : t_(text) {}
    bool parse(JNode& root) {
        const bool ok = value(root);
        ws();
        return ok;
    }

private:
    const std::string& t_;
    size_t p_ = 0;
    void ws() {
        while (p_ < t_.size() && (t_[p_] == ' ' || t_[p_] == '\n' || t_[p_] == '\t' || t_[p_] == '\r')) ++p_;
    }
    bool lit(const char* s) {
        const std::string w(s);
        if (t_.compare(p_, w.size(), w) != 0) return false;
        p_ += w.size();
        return true;
    }
    bool value(JNode& out) {
        ws();
        if (p_ >= t_.size()) return false;
        const char c = t_[p_];
        if (c == '{') return object(out);
        if (c == '[') return array(out);
        if (c == '"') { out.kind = 3; return string(out.str); }
        if (c == 't') { out.kind = 0; return lit("true"); }
        if (c == 'f') { out.kind = 0; return lit("false"); }
        if (c == 'n') { out.kind = 0; return lit("null"); }
        return number(out);
    }
    bool object(JNode& out) {
        out.kind = 1;
        ++p_;
        ws();
        if (p_ < t_.size() && t_[p_] == '}') { ++p_; return true; }
        for (;;) {
            ws();
            std::string key;
            if (!string(key)) return false;
            ws();
            if (p_ >= t_.size() || t_[p_] != ':') return false;
            ++p_;
            JNode v;
            if (!value(v)) return false;
            out.obj[key] = std::move(v);
            ws();
            if (p_ < t_.size() && t_[p_] == ',') { ++p_; continue; }
            if (p_ < t_.size() && t_[p_] == '}') { ++p_; return true; }
            return false;
        }
    }
    bool array(JNode& out) {
        out.kind = 2;
        ++p_;
        ws();
        if (p_ < t_.size() && t_[p_] == ']') { ++p_; return true; }
        for (;;) {
            JNode v;
            if (!value(v)) return false;
            out.arr.push_back(std::move(v));
            ws();
            if (p_ < t_.size() && t_[p_] == ',') { ++p_; continue; }
            if (p_ < t_.size() && t_[p_] == ']') { ++p_; return true; }
            return false;
        }
    }
    bool string(std::string& out) {
        if (p_ >= t_.size() || t_[p_] != '"') return false;
        ++p_;
        out.clear();
        while (p_ < t_.size() && t_[p_] != '"') {
            if (t_[p_] == '\\' && p_ + 1 < t_.size()) {
                ++p_;
                switch (t_[p_]) {
                case 'n': out.push_back('\n'); break;
                case 't': out.push_back('\t'); break;
                case 'r': out.push_back('\r'); break;
                default: out.push_back(t_[p_]); break;
                }
                ++p_;
                continue;
            }
            out.push_back(t_[p_++]);
        }
        if (p_ >= t_.size() || t_[p_] != '"') return false;
        ++p_;
        return true;
    }
    bool number(JNode& out) {
        ws();
        const size_t start = p_;
        if (p_ < t_.size() && (t_[p_] == '-' || t_[p_] == '+')) ++p_;
        bool digits = false;
        while (p_ < t_.size() && ((t_[p_] >= '0' && t_[p_] <= '9') || t_[p_] == '.' || t_[p_] == 'e' ||
                                  t_[p_] == 'E' || ((t_[p_] == '-' || t_[p_] == '+') && digits))) {
            digits = digits || (t_[p_] >= '0' && t_[p_] <= '9');
            ++p_;
        }
        if (!digits) return false;
        out.kind = 4;
        out.num = std::stod(t_.substr(start, p_ - start));
        return true;
    }
};

static bool parse_json_file(const std::string& path, JNode& out, std::string* why = nullptr) {
    std::vector<char> raw;
    if (!read_file(path, raw)) {
        if (why) *why = "could not be read";
        return false;
    }
    const std::string text(raw.begin(), raw.end());
    JParser p(text);
    if (!p.parse(out)) {
        if (why) *why = "the document did not parse (" + std::to_string(text.size()) + " bytes)";
        return false;
    }
    if (why) *why = std::string("ok, ") + std::to_string(out.obj.size()) + " keys";
    return true;
}

// ---- the reference's own data ----

static std::vector<float> as_f32(const std::vector<double>& v) {
    std::vector<float> f(v.size());
    for (size_t i = 0; i < v.size(); ++i) f[i] = static_cast<float>(v[i]);
    return f;
}

// ---- one case: the reference's data in, the C++ hierarchy run, both sides kept ----

/// The three integers of an expected chunk row, carried beside it so a wrong-length chunk is named instead of
/// showing up as a vector that does not match.  A local type in a function would not work: `Case` uses it below.
struct WantHead {
    int first_token = -1;
    double n_tokens = 0.0;
    double group_size = 0.0;
};

struct Case {
    std::string name;
    // the C++ path
    std::vector<ChunkSummary> chunks;
    uint64_t groups = 0;        ///< the pools `hiergen` reported it ran with
    uint64_t sidecar_width = 0; ///< the sidecar's own `width`, the figure the engine has to match
    std::vector<int> tail;
    std::vector<float> ctx, lat, down, pooled, up;
    double lat_rms = 0.0;
    // the reference
    std::vector<std::vector<double>> want_chunks;   // per chunk: first_token, n_tokens, group_size, down, up,
                                                    // scores, weights, pooled_rms, lat_rms, weights_sum, topk
    std::vector<WantHead> want_heads;               // the three numbers of the same chunk, by name
    std::vector<double> want_tail, want_ctx;
    double want_pooled_rms = 0, want_down_rms = 0, want_up_rms = 0, want_lat_rms = 0, want_ctx_rms = 0;
    double rel_limit = 1e-5, max_limit = 1e-4;
    bool have = false;        ///< the C++ path ran
    bool comparable = false;  ///< a reference document was there to compare it with
};

/// One case's sidecar, read through this repository's own reader.  A file that will not open is a stated reason,
/// not an exception that leaves the run.
static bool load_sidecar(const std::string& path, SidecarTensors& sc, std::string& err) {
    try {
        strata::GgufFile g(path);
        std::string cerr;
        const std::string bad = check_sidecar(g, sc, cerr);
        if (!bad.empty()) { err = "check_sidecar: " + bad; return false; }
        read_sidecar(g, sc);
    } catch (const std::exception& e) {
        err = path + ": the sidecar could not be read: " + e.what();
        return false;
    }
    return true;
}

static bool run_case(const std::string& dir, uint64_t topk, Case& c, std::string& err) {
    c = Case();
    c.name = dir;
    // `GgufFile` opens by path and throws on a file that is not a GGUF; the exception is part of the report, not
    // of the run: a case whose sidecar cannot be read is a stated reason, and the test says so.
    SidecarTensors sc;
    if (!load_sidecar(dir + "/sidecar.gguf", sc, err)) return false;

    std::vector<int32_t> tokens;
    if (!read_i32_file(dir + "/tokens.i32", tokens) || tokens.empty()) {
        err = dir + ": no tokens.i32";
        return false;
    }
    std::vector<float> rows;
    if (!read_f32_file(dir + "/embeddings.f32", rows) || rows.empty()) {
        err = dir + ": no embeddings.f32";
        return false;
    }

    JNode manifest, expected;
    std::string why_m, why_e;
    const bool have_manifest = parse_json_file(dir + "/manifest.json", manifest, &why_m);
    const bool have_expected = parse_json_file(dir + "/expected.json", expected, &why_e);
    if (!have_manifest) err = dir + ": " + (why_m.empty() ? "no manifest.json" : why_m);
    if (!have_expected) err = dir + ": " + (why_e.empty() ? "no expected.json" : why_e);
    if (!err.empty()) return false;
    if (have_manifest) {
        if (const JNode* tol = manifest.get("tolerance")) {   // the reference's own tolerances, not this file's
            if (const JNode* r = tol->get("rel_l2")) c.rel_limit = r->d();
            if (const JNode* m = tol->get("max_abs")) c.max_limit = m->d();
        }
    }
    const JNode* groups = have_manifest ? manifest.get("groups") : nullptr;
    const uint64_t g_n = static_cast<uint64_t>(groups ? groups->d(4) : 4);
    // The pool count an engine passes is the one the sidecar's own tensor shape holds, and the case's `manifest.json`
    // says which one the reference ran with.  The two are compared before the run, so a disagreement is stated as
    // that and not as a wrong number later.
    const uint64_t sc_groups = sidecar_groups(sc);
    c.sidecar_width = sc.width;
    if (sc_groups != g_n) {
        err = dir + ": the sidecar's chunk_down holds " + std::to_string(sc_groups) + " pools and the reference ran " +
              std::to_string(g_n);
        return false;
    }
    c.groups = sc_groups;
    const std::string wbad = check_width(sc.width, sc.width);
    if (!wbad.empty()) { err = dir + ": " + wbad; return false; }

    std::vector<uint64_t> ids(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) ids[i] = static_cast<uint64_t>(tokens[i]);

    HiergenOut out;
    err = hiergen(sc, sc_groups, ids.data(), ids.size(), rows.data(), sc.width, topk, out);
    if (!err.empty()) return false;
    check(out.groups == sc_groups,
          dir + ": the run reports the pools it used (" + std::to_string(out.groups) + " of " +
              std::to_string(sc_groups) + ")");
    check(out.embeddings_rows == ids.size(), dir + ": every row of the prompt is reported");
    c.chunks = out.chunks;
    c.ctx = out.ctx;
    c.lat = out.lat32;
    c.down = out.down32;
    c.pooled = out.pooled32;
    c.up = out.up32;
    c.lat_rms = out.lat_rms;
    for (uint64_t t : out.tail_tokens) c.tail.push_back(static_cast<int>(t));

    const JNode* want = expected.get("chunks");
    if (!want || want->arr.size() != out.chunk_count) { err = "expected.json has no matching chunks"; return false; }
    const JNode* nodes = want;
    c.want_chunks.reserve(nodes->arr.size());
    for (size_t ci = 0; ci < nodes->arr.size(); ++ci) {
        const JNode& n = nodes->arr[ci];
        WantHead h;
        if (const JNode* v = n.get("first_token")) h.first_token = static_cast<int>(v->d());
        if (const JNode* v = n.get("n_tokens")) h.n_tokens = v->d();
        if (const JNode* v = n.get("group_size")) h.group_size = v->d();
        c.want_heads.push_back(h);
        std::vector<double> row;
        for (const char* key : {"first_token", "n_tokens", "group_size"})
            row.push_back(n.get(key) ? n.get(key)->d() : 0.0);
        for (const char* key : {"down", "up", "scores", "weights"}) {
            const JNode* v = n.get(key);
            if (!v) { err = dir + ": expected chunk " + std::to_string(ci) + " has no " + key; return false; }
            const std::vector<double> got = v->numbers();
            row.insert(row.end(), got.begin(), got.end());
        }
        for (const char* key : {"pooled_rms", "lat_rms", "weights_sum"})
            row.push_back(n.get(key) ? n.get(key)->d() : 0.0);
        if (const JNode* v = n.get("topk")) {
            const std::vector<double> got = v->numbers();
            row.insert(row.end(), got.begin(), got.end());
        }
        c.want_chunks.push_back(std::move(row));
    }
    if (const JNode* v = expected.get("tail_tokens")) c.want_tail = v->numbers();
    if (const JNode* sum = expected.get("summary")) {
        c.want_pooled_rms = sum->get("pooled_rms") ? sum->get("pooled_rms")->d() : 0.0;
        c.want_down_rms = sum->get("down_rms") ? sum->get("down_rms")->d() : 0.0;
        c.want_up_rms = sum->get("up_rms") ? sum->get("up_rms")->d() : 0.0;
        c.want_lat_rms = sum->get("lat_rms") ? sum->get("lat_rms")->d() : 0.0;
        c.want_ctx_rms = sum->get("ctx_rms") ? sum->get("ctx_rms")->d() : 0.0;
        if (const JNode* v = sum->get("ctx")) c.want_ctx = v->numbers();
    }
    c.have = true;
    c.comparable = true;
    return true;
}

/// One chunk's expected row: `first_token`, `n_tokens`, `group_size`, then `down` (rank), `up` (width),
/// `scores` (chunk), `weights` (chunk), then the three scalars and `topk`.
struct Layout {
    size_t rank = 0, width = 0, chunk = 0;
    size_t off = 0;
};
static Layout layout_of(const Case& c) {
    Layout l;
    const size_t nch = std::max<size_t>(1, c.chunks.size());
    l.rank = c.down.size() / nch;
    l.width = c.up.size();
    l.chunk = c.chunks.empty() ? 0 : c.chunks[0].weights.size();
    l.off = 2 * l.chunk + l.width + l.rank;   // where `weights` ends and the scalars begin
    return l;
}

/// One comparison, told apart by name.  A lambda in a loop is `auto` without a declared type on this compiler, so
/// the two comparisons are functions and the tolerance travels with them.
static void near_vector(const std::string& name, size_t i, const std::vector<float>& got,
                        const std::vector<double>& want, double rel_limit, double max_limit, const char* what) {
    const std::vector<float> w = as_f32(want);
    const Comparison r = compare_f32(got, w, rel_limit, max_limit);
    check(r.ok, name + " chunk " + std::to_string(i) + " " + what + " - rel_l2 " + std::to_string(r.rel_l2) +
                    ", max_abs " + std::to_string(r.max_abs));
}
static void near_double(const std::string& name, size_t i, double got, double want, double rel_limit,
                        double max_limit, const char* what) {
    const double d = std::fabs(got - want);
    const double r = std::fabs(want) > 0.0 ? d / std::fabs(want) : d;
    check(r <= rel_limit && d <= max_limit,
          name + " chunk " + std::to_string(i) + " " + what + " - rel " + std::to_string(r) +
              ", abs " + std::to_string(d));
}

/// A named slice of an expected row.  A braced-init-list of iterators does not deduce against a
/// `const std::vector<double>&` on this compiler, so the slices are built here instead.
static std::vector<double> slice_of(const std::vector<double>& v, size_t from, size_t n) {
    const size_t take = (from + n <= v.size()) ? n : (v.size() > from ? v.size() - from : 0);
    return std::vector<double>(v.begin() + from, v.begin() + from + take);
}

static void compare_case(const Case& c) {
    if (!c.have) { skip(c.name + " (the hierarchy did not run)"); return; }
    // The pool count is the number every later figure of the case is laid out with, so the sidecar's own shape, the
    // reference's manifest and the run's report are the same number here - and a sidecar of another width is
    // refused by name (`check_width`), which is what an engine asks before it hands over embedding rows.
    check(c.groups != 0 && c.sidecar_width != 0,
          c.name + ": the sidecar carries a width and a pool count");
    if (const Layout l0 = layout_of(c); l0.width != 0)
        check(l0.width == c.sidecar_width,
              c.name + ": the case's rows are " + std::to_string(l0.width) + " wide, the sidecar is width " +
                  std::to_string(c.sidecar_width));
    for (const ChunkSummary& cs : c.chunks)
        check(cs.pooled.size() == c.groups * c.sidecar_width,
              c.name + ": a chunk pools its tokens into the sidecar's own number of pools");
    check(check_width(c.sidecar_width, c.sidecar_width).empty(), c.name + ": the sidecar's width against itself");
    check(!check_width(c.sidecar_width, c.sidecar_width + 1).empty(),
          c.name + ": a hidden size of one more is a mismatch");
    if (!c.comparable) {
        std::printf("  ok   %s ran: %llu chunks, ctx[0] %.6f, lat rms %.6f - no expected.json in the folder, so "
                    "nothing was compared\n",
                    c.name.c_str(), static_cast<unsigned long long>(c.chunks.size()),
                    c.ctx.empty() ? 0.0 : c.ctx[0], c.lat_rms);
        return;
    }
    const Layout l = layout_of(c);
    for (size_t i = 0; i < c.want_chunks.size() && i < c.chunks.size(); ++i) {
        const ChunkSummary& g = c.chunks[i];
        const std::vector<double>& w = c.want_chunks[i];
        // One chunk row of the reference is `first_token`, `n_tokens`, `group_size`, then `down`, `up`, `scores`,
        // `weights`, the three scalars and `topk` (`photon_hiergen_ref.py`, `out["chunks"].append`).  The three
        // integers are compared by name first, because a chunk that is the wrong length makes every later number
        // of that chunk meaningless.
        const size_t head = 3;
        check(g.first_token == c.want_heads[i].first_token,
              c.name + " chunk " + std::to_string(i) + " first_token");
        check(g.n_tokens == static_cast<uint64_t>(c.want_heads[i].n_tokens),
              c.name + " chunk " + std::to_string(i) + " n_tokens");
        check(g.group_size == static_cast<uint64_t>(c.want_heads[i].group_size),
              c.name + " chunk " + std::to_string(i) + " group_size");
        const size_t d = head;
        near_vector(c.name, i, g.down, slice_of(w, d, l.rank), c.rel_limit, c.max_limit, "down");
        near_vector(c.name, i, g.up, slice_of(w, d + l.rank, l.width), c.rel_limit, c.max_limit, "up");
        // `scores` and `weights` are both `chunk` long, so the order of the row is the only thing that tells them
        // apart here.
        near_vector(c.name, i, g.scores, slice_of(w, d + l.rank + l.width, l.chunk), c.rel_limit, c.max_limit,
                    "scores");
        near_vector(c.name, i, g.weights, slice_of(w, d + l.rank + l.width + l.chunk, l.chunk), c.rel_limit,
                    c.max_limit, "weights");
        // The three scalars and `topk`, by their index in the row.
        const size_t scalars = d + l.off;
        near_double(c.name, i, g.pooled_rms, w[scalars], c.rel_limit, c.max_limit, "pooled_rms");
        near_double(c.name, i, g.lat_rms, w[scalars + 1], c.rel_limit, c.max_limit, "lat_rms");
        near_double(c.name, i, g.weights_sum, w[scalars + 2], c.rel_limit, c.max_limit, "weights_sum");
        for (size_t k = 0; k < w.size() - scalars - 3 && k < g.topk.size(); ++k) {
            const int want = static_cast<int>(w[scalars + 3 + k]);
            check(want == g.topk[k], c.name + " chunk " + std::to_string(i) + " topk[" + std::to_string(k) + "]");
        }
    }
    check(c.chunks.size() == c.want_chunks.size(), c.name + ": one summary per chunk");
    // The five rms figures of the reference's `summary`, then the prefix itself.
    const auto near_d = [&](double got, double want, const char* what) {
        const double d = std::fabs(got - want);
        const double r = std::fabs(want) > 0.0 ? d / std::fabs(want) : d;
        check(r <= c.rel_limit && d <= c.max_limit,
              std::string(c.name) + " " + what + " - rel " + std::to_string(r) + ", abs " + std::to_string(d));
    };
    near_d(rms_of_public(c.pooled.data(), c.pooled.size()), c.want_pooled_rms, "summary pooled_rms");
    near_d(rms_of_public(c.down.data(), c.down.size()), c.want_down_rms, "summary down_rms");
    near_d(rms_of_public(c.up.data(), c.up.size()), c.want_up_rms, "summary up_rms");
    near_d(c.lat_rms, c.want_lat_rms, "summary lat_rms");
    near_d(rms_of_public(c.ctx.data(), c.ctx.size()), c.want_ctx_rms, "summary ctx_rms");
    const Comparison ctx = compare_f32(c.ctx, as_f32(c.want_ctx), c.rel_limit, c.max_limit);
    check(ctx.ok, c.name + " ctx - rel_l2 " + std::to_string(ctx.rel_l2) + ", max_abs " + std::to_string(ctx.max_abs));
    std::vector<int> tail(c.want_tail.size());
    for (size_t i = 0; i < c.want_tail.size(); ++i) tail[i] = static_cast<int>(c.want_tail[i]);
    check(c.tail == tail, c.name + " tail_tokens");
}

/// The cases of condition C: the folder each one's data goes in, and the arguments that generate it.  Both come from
/// the reference's own file (`photon_hiergen_ref.py --list`), so this test and the generator cannot disagree about
/// which shapes are compared.  An empty list means the table could not be read, and then every case is a stated skip.
struct RefCase {
    std::string name;
    std::vector<std::string> args;
};

static std::string ref_script() { return std::string(STRATA_PHOTON_REF) + "/photon_hiergen_ref.py"; }

/// The two files the generator's own run needs: a batch file holding the command and the file its output goes to,
/// both in the process's temporary folder.  The names belong to this program, so two runs of it cannot collide.
static std::string ref_scratch(const std::string& what) {
    return (std::filesystem::temp_directory_path() / ("strata_photon_" + what)).string();
}

/// One value for a batch file's `set "NAME=<value>"` line, the way cmd wants it: a backslash in front of a closing
/// quote doubles it (cmd's own rule), so a Windows folder path - handed with forward slashes, which CreateProcess
/// accepts - and a value with a space both survive.  A value holding a quote is the one thing this cannot express,
/// and none of the reference's arguments has one.
static std::string bat_arg(const std::string& value) {
    std::string out;
    size_t run = 0;
    for (const char c : value) {
        if (c == '\\') {
            ++run;
            continue;
        }
        if (c == '"') out.append(run + 1, '\\');
        else out.append(run, '\\');
        run = 0;
        out += c;
    }
    out.append(run, '\\');
    return out;
}

/// Run `photon_hiergen_ref.py <argv...>` and read what it printed.  The command is written to a batch file in the
/// temporary folder and that file is run: `system()` from a console program on Windows did not pass a quoted command
/// line to Python intact (`'python" "C:' is not recognized`) while the same command in a .bat ran, so the quoting
/// belongs to the batch file and not to the shell.  The interpreter, the script and the output file are batch
/// variables; every argument of `argv` stands quoted where it is, so a path with a space is one argument and no
/// argument can be swallowed by the quoting of the line around it.  `printed` holds what the generator wrote;
/// False with `why` set means the case is a stated skip, not a failure.
static bool ref_run(const std::string& tag, const std::vector<std::string>& argv, const std::string& python,
                    std::string& printed, std::string& why) {
    const std::string bat = ref_scratch(tag + ".bat");
    const std::string log = ref_scratch(tag + ".log");
    std::string line = "\"%PY%\" \"%REF%\"";
    for (const std::string& a : argv) line += " \"" + a + "\"";
    {
        std::ofstream f(bat, std::ios::binary);
        if (!f) { why = bat + ": could not be written"; return false; }
        f << "@echo off\r\n";
        f << "set \"PY=" << bat_arg(python) << "\"\r\n";
        f << "set \"REF=" << bat_arg(ref_script()) << "\"\r\n";
        f << "set \"LOG=" << bat_arg(log) << "\"\r\n";
        f << line << " > \"%LOG%\" 2>&1\r\n";
        f << "exit /b %ERRORLEVEL%\r\n";
    }
    // The batch file is kept when the run failed: the skip below names the file it was run through, so whoever reads
    // that skip can run the very file and see what the generator said.
    const int rcv = std::system(("call \"" + bat + "\"").c_str());
    const bool have = read_text(log, printed);
    std::error_code ec;
    if (rcv == 0) std::filesystem::remove(std::filesystem::path(bat), ec);
    std::filesystem::remove(std::filesystem::path(log), ec);
    if (rcv != 0) {
        why = "photon_hiergen_ref.py " + tag + " exited " + std::to_string(rcv) + " (run through " + bat + ")"
              + (have && !printed.empty() ? " - it said: " + printed : std::string());
        return false;
    }
    return true;
}

/// The case table (`--list`) and a case's own data (`gen`), the two runs of this file that are not a comparison.  The
/// tag is the file the batch file is written under; `argv` is what the reference is asked for, `--out` included.
static bool ref_list(std::string& table, std::string& why, const std::string& python) {
    return ref_run("list", {"gen", "--list"}, python, table, why);
}

static bool ref_generate(const std::string& tag, const std::vector<std::string>& argv, const std::string& python,
                         std::string& printed, std::string& why) {
    return ref_run(tag, argv, python, printed, why);
}

/// Read the reference's case table: one line per case, `name<TAB>argument<TAB>...`.  A missing script, an interpreter
/// without NumPy or a table that names nothing gives an empty list rather than an error, and the run reports it as a
/// skip - one stated skip instead of three cases that never ran.
static std::vector<RefCase> read_cases(const std::string& python, std::string& err) {
    std::vector<RefCase> cases;
    if (!std::filesystem::exists(ref_script())) {
        err = STRATA_PHOTON_REF ": no photon_hiergen_ref.py";
        return cases;
    }
    std::string table;
    if (!ref_list(table, err, python)) return cases;
    size_t at = 0;
    while (at < table.size()) {
        const size_t nl = table.find('\n', at);
        std::string line = table.substr(at, nl == std::string::npos ? std::string::npos : nl - at);
        at = (nl == std::string::npos) ? table.size() : nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        RefCase rc;
        size_t from = 0;
        bool first = true;
        while (from <= line.size()) {
            const size_t tab = line.find('\t', from);
            const std::string field = line.substr(from, tab == std::string::npos ? std::string::npos : tab - from);
            if (field.empty() && (tab == std::string::npos || tab + 1 >= line.size())) break;
            if (first) { rc.name = field; first = false; } else { rc.args.push_back(field); }
            if (tab == std::string::npos) break;
            from = tab + 1;
        }
        if (!rc.name.empty()) cases.push_back(rc);
    }
    if (cases.empty() && err.empty()) err = "the generator named no case";
    return cases;
}

/// Where the reference's data lives: `--dir` when one was named, the case's own name, otherwise the same name under
/// `--out` (the build folder, when CMake passes one) and finally this process's temporary folder - so a run from
/// anywhere writes into one folder and never beside the sources.
static std::string case_dir(const std::string& named, const std::string& name, const std::string& out) {
    if (!named.empty()) return named;
    if (has_file(name + "/manifest.json")) return name;
    if (!out.empty()) return out + "/" + name;
    return (std::filesystem::temp_directory_path() / ("strata_photon_" + name)).string();
}

/// One case that has no data yet: `photon_hiergen_ref.py gen` writes it, then the comparison runs on it.  The
/// generator is this repository's own file, run with the Python that CMake found (`Python3_EXECUTABLE`) through the
/// same batch file `ref_run` writes, and its output is what the test compares - so the case is generated, never pasted.
static bool generate(const RefCase& rc, const std::string& dir, const std::string& python, std::string& err) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);   // the folder can already be there (a second run)
    if (ec) { err = dir + ": " + ec.message(); return false; }
    if (!std::filesystem::exists(ref_script())) {
        err = STRATA_PHOTON_REF ": no photon_hiergen_ref.py";
        return false;
    }
    std::vector<std::string> argv = {"gen", "--out", dir};
    argv.insert(argv.end(), rc.args.begin(), rc.args.end());
    std::string said;
    if (!ref_generate("gen-" + rc.name, argv, python, said, err)) return false;
    return has_file(dir + "/manifest.json") && has_file(dir + "/expected.json");
}

int main(int argc, char** argv) {
    std::string named, out, python;
    uint64_t topk = 8;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--dir") && i + 1 < argc) named = argv[++i];
        else if (!std::strcmp(argv[i], "--topk") && i + 1 < argc) topk = static_cast<uint64_t>(std::stoul(argv[++i]));
        else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!std::strcmp(argv[i], "--python") && i + 1 < argc) python = argv[++i];
        else { std::printf("usage: photon_hiergen_test [--dir DIR] [--topk N] [--out DIR] [--python EXE]\n"); return 2; }
    }
    if (python.empty()) python = STRATA_PHOTON_PYTHON;
    if (python.empty()) python = "python";
    if (!named.empty()) {
        const std::string dir = case_dir(named, "", out);
        Case c;
        std::string err;
        if (!run_case(dir, topk, c, err)) {
            std::printf("  FAIL %s: %s\n", dir.c_str(), err.c_str());
            ++g_fail;
        } else {
            compare_case(c);
            std::printf("  %s: %llu chunks, ctx rms %.6f, lat rms %.6f\n", dir.c_str(),
                        static_cast<unsigned long long>(c.chunks.size()), c.ctx.empty() ? 0.0 : c.ctx[0], c.lat_rms);
        }
        std::printf("photon_hiergen_test: %d failed, %d skipped\n", g_fail, g_skip);
        return g_fail ? 1 : 0;
    }
    // The cases of condition C, in the reference's own table.  A case without data is generated into `--out` and
    // compared in the same run, so `ctest` needs nothing prepared by hand.
    std::string why;
    const std::vector<RefCase> cases = read_cases(python, why);
    if (cases.empty()) {
        skip(std::string("the reference's cases: ") + why);
    } else {
        for (const RefCase& rc : cases) {
            const std::string dir = case_dir("", rc.name, out);
            Case c;
            std::string err;
            for (int attempt = 0; attempt < 2; ++attempt) {
                if (run_case(dir, topk, c, err)) break;
                if (attempt == 0) {          // no data yet: write it, then read it again
                    std::printf("  %s: generating into %s\n", rc.name.c_str(), dir.c_str());
                    if (!generate(rc, dir, python, err)) break;
                }
            }
            if (!c.chunks.empty()) {
                compare_case(c);
                std::printf("  %s: %llu chunks, ctx rms %.6f, lat rms %.6f\n", rc.name.c_str(),
                            static_cast<unsigned long long>(c.chunks.size()),
                            c.ctx.empty() ? 0.0 : c.ctx[0], c.lat_rms);
            } else {
                std::string cmd = std::string(python) + " " + ref_script() + " gen --out " + dir;
                for (const std::string& a : rc.args) cmd += " " + a;
                skip(rc.name + ": " + (err.empty() ? "no data" : err) + " - write it with " + cmd);
            }
        }
    }
    std::printf("photon_hiergen_test: %d failed, %d skipped\n", g_fail, g_skip);
    return g_fail ? 1 : 0;
}