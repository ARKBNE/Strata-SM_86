// tests/photon/photon_sidecar_test.cpp - CPU only: the PHOTON v1 container reader and the HierGen sidecar checks.
//
// It lives beside the sources it tests (src/photon/, the `strata_photon` target) and not beside one program:
// engine/CMakeLists.txt registers it for every configure with tests on, so the check runs whether the reader was
// reached from the `strata` program or from the `strata-q4-lite` host.
//
//   photon_sidecar_test [<a .photon>]
//
// Without an argument the test builds a container in memory from a synthetic sidecar (a fixed seed, non-zero
// weights - the published one is all zeros and would hide a transposed shape) and reads it back.  With a path it
// also reads that file and reports what is in it.  Nothing here needs a GPU.
//
// The container and the sidecars are written into the process's temporary folder, as the other engine tests do
// (`tests/core/gguf_split_test.cpp` and the rest): a run from the repository root leaves nothing in it, and two
// runs at the same time do not share one file name.  `--dir DIR` writes them in `DIR` instead - that is the build
// folder's `photon_test/`, which is what `engine/CMakeLists.txt` passes.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"
#include "strata/photon/photon_file.hpp"
#include "strata/photon/photon_hiergen.hpp"
#include "strata/photon/photon_sidecar.hpp"

using namespace strata::photon;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++g_fail;
}

namespace fs = std::filesystem;

/// Where the test's own files go: `--dir DIR` when it was given (a build folder), the process's temporary folder
/// otherwise, in one folder of its own so a run cannot collide with another program's scratch.
static fs::path scratch_dir() {
    return fs::temp_directory_path() / "strata_photon_sidecar_test";
}

static void use_dir(const fs::path& dir) {
    fs::create_directories(dir);
}

/// Writes `bytes` to `dir / name` and returns the path as a string, the way the readers take one.
static std::string write_bytes(const fs::path& dir, const char* name, const std::vector<uint8_t>& bytes) {
    const fs::path p = dir / name;
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return p.string();
}

// ---- writing a container the way the format does ----

// The writer keeps its own cursor over one buffer: `std::vector::insert` grows the vector and a growing
// vector moves its buffer, so a pointer taken before an insert is stale after it - the first version of this
// file wrote the tensor payloads through such a pointer and they came out shifted by whole tensors.  `Writer`
// writes through a fixed pointer instead; `pad_to` only moves the cursor, so the alignment padding stays the
// zeroed bytes the buffer was made with.
class Writer {
public:
    explicit Writer(size_t capacity) : b_(capacity) {}
    size_t pos() const { return pos_; }
    uint8_t* data() { return b_.data(); }
    void u64(uint64_t v) { std::memcpy(b_.data() + pos_, &v, 8); pos_ += 8; }
    void u32(uint32_t v) { std::memcpy(b_.data() + pos_, &v, 4); pos_ += 4; }
    void f32(float v) { std::memcpy(b_.data() + pos_, &v, 4); pos_ += 4; }
    void bytes(const void* src, size_t n) { std::memcpy(b_.data() + pos_, src, n); pos_ += n; }
    void str(const std::string& s) { u64(s.size()); bytes(s.data(), s.size()); }
    void pad_to(size_t at) { pos_ = at; }
    std::vector<uint8_t> done() const { return std::vector<uint8_t>(b_.begin(), b_.begin() + pos_); }

private:
    std::vector<uint8_t> b_;
    size_t pos_ = 0;
};

// A tiny GGUF holding the tensors of `tensors` and the KVs of `strings`.
//
// The layout is the reader's (include/strata/artifact/gguf_reader.hpp, `GgufFile::parse`), which is also
// gguf-py's: magic, version u32, n_tensors u64, n_kv u64, the KV entries (name, type u32, value), the tensor
// entries (name, n_dims u32, dims u64[], type u32, offset u64), then the payload on the next 32-byte boundary.
//
// Every value is written as the reader reads it: text as STRING (8), a digit-only value as U32 (4) whose value
// is a 4-byte number - `MetaType::U32` is `read<uint32_t>()` in `read_value`, not `read<uint64_t>()`, so an
// 8-byte value here would shift the rest of the header.  The published sidecar writes the settings as strings
// and this repository's sidecar reader wants numbers; that difference is a finding of its own
// (docs/photon-investigation.md), so both spellings are kept honest here.
//
// The tensor values are a fixed-seed stream: the sidecar is the same every run and, unlike the published one,
// NOT all zeros.  `chunk_weights` - the first tensor, the one `read_sidecar` sums - is normalised to sum to one.
static std::vector<uint8_t> gguf_of(const std::vector<std::pair<std::string, std::vector<uint64_t>>>& tensors,
                                    const std::vector<std::pair<std::string, std::string>>& strings,
                                    const std::vector<std::pair<std::string, std::vector<float>>>& values = {}) {
    // The size of the header is counted while the header is written, so the payload can be placed at the
    // aligned boundary that follows it: `pad_to` moves the cursor, it does not reserve anything.
    const uint64_t align = 32;
    Writer w((4 + 4 + 8 + 8 + 1) << 20);
    w.bytes("GGUF", 4);
    w.u32(3);                                           // version (u32, like gguf-py and this reader)
    w.u64(tensors.size());                              // n_tensors
    w.u64(strings.size());                              // n_kv
    for (const auto& kv : strings) {
        w.str(kv.first);
        bool digits = !kv.second.empty();
        for (char c : kv.second) digits = digits && c >= '0' && c <= '9';
        if (digits) {
            w.u32(4);                                   // MetaType::U32, a 4-byte value
            w.u32(static_cast<uint32_t>(std::stoul(kv.second)));
        } else {
            w.u32(8);                                   // MetaType::STRING
            w.str(kv.second);
        }
    }
    std::vector<std::pair<size_t, uint64_t>> offsets;   // (the offset field's position, element count)
    for (const auto& t : tensors) {
        w.str(t.first);
        w.u32(static_cast<uint32_t>(t.second.size()));
        for (uint64_t d : t.second) w.u64(d);
        w.u32(0);                                       // the tensor type as it is stored: F32 = type 0
        offsets.push_back({w.pos(), 0});                // where the offset field will be patched
        w.u64(0);                                       // placeholder, written below
        uint64_t n = 1;
        for (uint64_t d : t.second) n *= d;
        offsets.back().second = n;
    }
    // The header ends wherever the entries ended; the payload starts on the next alignment boundary.  The
    // reader takes `data_start` from its own cursor, so this has to be the same number.
    const uint64_t start = (w.pos() + align - 1) / align * align;
    w.pad_to(static_cast<size_t>(start));
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> d(-0.5f, 0.5f);
    uint64_t off = 0;
    for (size_t i = 0; i < offsets.size(); ++i) {
        const auto& o = offsets[i];
        std::memcpy(w.data() + o.first, &off, 8);       // the offset field of this tensor's entry
        std::vector<float> v(static_cast<size_t>(o.second));
        for (uint64_t k = 0; k < o.second; ++k) v[k] = d(rng);
        if (i < values.size() && values[i].second.size() == v.size()) {
            v = values[i].second;                       // a caller that names its own values, tensor by tensor
        } else if (i == 0) {   // `chunk_weights` - the tensor `read_sidecar` sums - is normalised to sum one
            double sum = 0;
            for (float x : v) sum += x;
            for (float& x : v) x = static_cast<float>(x / sum);
        }
        for (uint64_t k = 0; k < o.second; ++k) w.f32(v[k]);
        off += o.second * 4;
    }
    return w.done();
}

// ---- the test ----

int main(int argc, char** argv) {
    const uint64_t width = 32, rank = 16, chunk = 64, prefix = 4;

    // Arguments: `--dir DIR` (where this test's files go) and, as the rest of the test takes them, one `.photon`
    // that is read and reported as well.
    fs::path dir = scratch_dir();
    std::string real;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--dir") && i + 1 < argc) dir = argv[++i];
        else if (argv[i][0] == '-') { std::printf("usage: photon_sidecar_test [--dir DIR] [<a .photon>]\n"); return 2; }
        else real = argv[i];
    }
    use_dir(dir);

    // The sidecar of the real model: the same shapes and settings (chunk 64, prefix 4, rank 16, tail 16,
    // steps 8) and the same tensor set.  The values are random, not zero.
    std::vector<std::pair<std::string, std::vector<uint64_t>>> tensors = {
        {"photon.chunk_weights", {chunk}},      {"photon.chunk_down", {width * 4, rank}},
        {"photon.chunk_up", {rank, width}},     {"photon.converter_down", {width, rank}},
        {"photon.converter_up", {rank, width * prefix}}, {"photon.converter_gate", {width, prefix}},
        {"photon.converter_bias", {width, prefix}},     {"photon.embedding_rms", {1}}};
    // The metadata the sidecar carries: the architecture and the settings.  The settings are the numbers
    // `meta_u64` reads; the published file writes them as strings (docs/photon-investigation.md).
    std::vector<uint8_t> sidecar = gguf_of(tensors, {{"general.architecture", "photon_hiergen"},
                                                     {"photon.chunk_size", "64"}, {"photon.prefix_tokens", "4"},
                                                     {"photon.rank", "16"}, {"photon.prompt_tail_tokens", "16"},
                                                     {"photon.training_steps", "8"}});
    // The container: the magic, the header length, the JSON header, then the payload on the next 4 KiB boundary.
    // The member offsets are relative to the start of the payload (the format's own convention): base.gguf at 0,
    // the sidecar right behind it.
    std::vector<uint8_t> bundle;
    bundle.insert(bundle.end(), kMagic, kMagic + 8);
    const std::string json = std::string(R"({"format":"photon-container","version":1,"entries":[{"name":"base.gguf",)") +
                             R"("offset":0,"size":16,"sha256":"aa"},{"name":"hierarchy.gguf",)" +
                             R"("offset":16,"size":)" + std::to_string(sidecar.size()) + R"(,"sha256":"bb"}],)" +
                             R"("runtime":{"hierarchy":{"weights":"hierarchy.gguf","source_sha256":"aa",)" +
                             R"("chunk_size":64,"prefix_tokens":4,"training_steps":8,"prompt_tail_tokens":16}}})";
    {   // the header length, little-endian
        uint8_t b[8];
        const uint64_t n = json.size();
        std::memcpy(b, &n, 8);
        bundle.insert(bundle.end(), b, b + 8);
    }
    bundle.insert(bundle.end(), json.begin(), json.end());
    bundle.resize(photon_align(static_cast<uint64_t>(bundle.size())), 0);
    bundle.insert(bundle.end(), 16, 0);                        // base.gguf at payload offset 0
    bundle.insert(bundle.end(), sidecar.begin(), sidecar.end());  // hierarchy.gguf at payload offset 16

    const std::string tmp = write_bytes(dir, "photon_test_bundle.photon", bundle);

    PhotonFile pf;
    std::string err;
    const bool ok = pf.open(tmp, err);
    check(ok, "open: " + err);
    check(pf.version() == 1, "version 1");
    check(pf.members().size() == 2, "two members");
    check(pf.hierarchy().chunk_size == 64 && pf.hierarchy().prefix_tokens == 4 &&
              pf.hierarchy().prompt_tail_tokens == 16,
          "the runtime hierarchy is read");
    check(pf.hierarchy().weights == "hierarchy.gguf", "the hierarchy names its member");
    const Member* sc = pf.sidecar();
    check(sc && sc->name == "hierarchy.gguf", "the sidecar member is found");
    std::vector<uint8_t> bytes;
    check(sc && pf.read_member(*sc, bytes, err) && bytes.size() == sidecar.size(), "the sidecar's bytes are read");
    check(bytes == sidecar, "the sidecar's bytes are identical");

    // 2. the sidecar's own checks, through the GGUF reader
    {
        const std::string tmp2 = write_bytes(dir, "photon_test_sidecar.gguf", bytes);
        // The reader of this repository opens the file; the sidecar checks are the ones the engine runs.
        try {
            strata::GgufFile g(tmp2);
            SidecarTensors want;
            std::string cerr;
            check(check_sidecar(g, want, cerr).empty(), "check_sidecar: " + cerr);
            SidecarTensors got;
            read_sidecar(g, got);
            check(got.width == width, "the width is read from the tensor");
            check(got.chunk == 64 && got.prefix == 4 && got.rank == 16 && got.tail == 16 &&
                      got.training_steps == 8,
                  "the settings are read");
            check(!got.weights_are_zero, "the synthetic weights are not zero");
            double sum = 0;
            for (float x : got.chunk_weights) sum += x;
            check(std::fabs(sum - 1.0) < 1e-4, "chunk_weights sum to 1");
            check(got.chunk_down.size() == width * 4 * rank && got.converter_up.size() == rank * width * prefix,
                  "the tensor sizes match their shapes");

            // The one start-up line of a PHOTON run (docs/photon-investigation.md §3.5.4, the owner's item 2).  It is
            // the line every program prints, so the sentence is checked here rather than in a program's test: while
            // the hierarchy does not run it says so plainly, and it never claims a number the sidecar does not have.
            const std::string line = photon_start_line(got, 64, 4);
            std::printf("  start line: %s\n", line.c_str());
            check(line.find("PHOTON: sidecar loaded; hierarchy NOT applied yet") == 0,
                  "the start-up line says the hierarchy is not applied yet");
            check(line.find("plain GGUF") != std::string::npos, "the start-up line says what runs instead");
            check(line.find("width " + std::to_string(width)) != std::string::npos &&
                      line.find("rank " + std::to_string(rank)) != std::string::npos &&
                      line.find("chunk " + std::to_string(got.chunk)) != std::string::npos &&
                      line.find("prefix " + std::string("4")) != std::string::npos,
                  "the start-up line carries the sidecar's own figures");
            check(line.find("trained weights") != std::string::npos, "the start-up line names the weights it read");
            check(photon_hierarchy_applied() == false, "the hierarchy is off until Phases B and later");
            {   // a container whose hierarchy block is empty falls back to the sidecar's own chunk / prefix
                SidecarTensors bare = got;
                bare.width = 8; bare.rank = 4; bare.chunk = 64; bare.prefix = 4;
                const std::string l2 = photon_start_line(bare, 0, 0);
                check(l2.find("chunk 64") != std::string::npos && l2.find("prefix 4") != std::string::npos,
                      "the line falls back to the sidecar's chunk and prefix");
            }

            // 2b. the two numbers an engine asks the sidecar for before it hands over embedding rows
            // (`engine/src/photon/`'s shared API, docs/photon-investigation.md §3.5.5: the geometry question of the
            // adapter).  Both are read off the tensors, so an engine writes no literal - not a `4` for the pools and
            // not the width - and a wrong one says so with both figures.
            check(sidecar_groups(got) == 4, "the pool count is read off chunk_down's own shape");
            {   // a sidecar without the geometry says 0 rather than inventing a number
                SidecarTensors blank;
                check(sidecar_groups(blank) == 0, "a sidecar with no geometry answers 0");
                SidecarTensors no_rows = got;
                no_rows.chunk_down.clear();
                check(sidecar_groups(no_rows) == 0, "no chunk_down is not a pool count either");
                SidecarTensors ragged = got;
                ragged.chunk_down.assign(width * 4 * rank + 1, 0.0f);   // not a whole number of pool planes
                check(sidecar_groups(ragged) == 0, "a partial pool plane is not a whole pool");
            }
            check(check_width(got.width, got.width).empty(), "the engine's width against the sidecar's own");
            check(check_width(0, got.width).empty() && check_width(got.width, 0).empty(),
                  "a missing figure on either side is not a mismatch");
            const std::string mismatch = check_width(2304, got.width);
            std::printf("  width mismatch: %s\n", mismatch.c_str());
            check(!mismatch.empty(), "another hidden size is a mismatch");
            check(mismatch.find(std::to_string(got.width)) != std::string::npos &&
                      mismatch.find("2304") != std::string::npos,
                  "the mismatch names both numbers");
            check(mismatch.find("width") != std::string::npos, "the mismatch says which figure is the sidecar's");
            // The hierarchy of one prompt through the shared entry point, over the sidecar this test wrote.  It runs
            // only on the shapes and the settings: `hiergen` reads its geometry off the sidecar, so the same call
            // works for any model whose sidecar has the same tensors.
            {
                const size_t n_tokens = 128;
                std::vector<uint64_t> ids(n_tokens);
                for (size_t i = 0; i < n_tokens; ++i) ids[i] = i;
                std::vector<float> rows(n_tokens * width, 0.25f);
                HiergenOut out;
                const std::string herr = hiergen(got, sidecar_groups(got), ids.data(), n_tokens, rows.data(), width,
                                                 8, out);
                std::printf("  hiergen: %s\n", herr.empty() ? "ran" : herr.c_str());
                check(herr.empty(), "the shared entry point runs: " + herr);
                check(out.groups == sidecar_groups(got), "the run reports the pools it used");
                check(out.embeddings_rows == n_tokens, "every row of the prompt is reported");
                check(out.embeddings.size() == n_tokens * width, "the embeddings come back as rows of the sidecar's width");
                check(!out.chunks.empty() && out.chunks.size() == out.chunk_count, "the prompt became chunks");
                check(out.chunk_count == 2, "the body of 112 tokens with chunk 64 gives two chunks");
                for (const ChunkSummary& cs : out.chunks)
                    check(cs.pooled.size() == 4 * width && cs.down.size() == rank && cs.up.size() == width,
                          "every chunk's intermediates carry the sidecar's own sizes");
                check(out.ctx.size() == prefix, "the prefix comes back at the sidecar's prefix length");
                // A wrong pool count is refused by the same shape the sidecar is written from.
                const std::string bad = hiergen(got, 8, ids.data(), n_tokens, rows.data(), width, 8, out);
                check(!bad.empty() && bad.find("chunk_down") != std::string::npos,
                      "a pool count the sidecar's shape does not hold is refused: " + bad);
                const std::string wide = hiergen(got, sidecar_groups(got), ids.data(), n_tokens, rows.data(),
                                                 2304, 8, out);
                check(!wide.empty() && wide.find(std::to_string(width)) != std::string::npos,
                      "embedding rows of another width are refused: " + wide);
            }
        } catch (const std::exception& e) {
            std::printf("  exception: %s\n", e.what()); std::fflush(stdout);
            ++g_fail;
        }
    }

    // 3. the published sidecar's own architecture name, accepted and rejected by `check_sidecar`
    {
        std::vector<uint8_t> inkling = gguf_of(tensors, {{"general.architecture", "inkling2_photon"},
                                                         {"photon.chunk_size", "64"}, {"photon.prefix_tokens", "4"},
                                                         {"photon.rank", "16"}, {"photon.prompt_tail_tokens", "16"},
                                                         {"photon.training_steps", "8"}});
        const std::string tmp3 = write_bytes(dir, "photon_test_sidecar_inkling.gguf", inkling);
        try {
            strata::GgufFile g(tmp3);
            SidecarTensors want;
            std::string cerr;
            check(check_sidecar(g, want, cerr).empty(), "check_sidecar accepts inkling2_photon: " + cerr);
            check(cerr.empty() || cerr.find("inkling2_photon") != std::string::npos,
                  "the message names the architecture");
            SidecarTensors got;
            read_sidecar(g, got);
            check(got.width == width && got.chunk == 64, "the inkling2_photon sidecar is read");
        } catch (const std::exception& e) {
            std::printf("  exception: %s\n", e.what()); std::fflush(stdout);
            ++g_fail;
        }
    }
    {   // an architecture of another family is still refused
        std::vector<uint8_t> other = gguf_of(tensors, {{"general.architecture", "qwen4_mtp"},
                                                       {"photon.chunk_size", "64"}, {"photon.prefix_tokens", "4"},
                                                       {"photon.rank", "16"}, {"photon.prompt_tail_tokens", "16"},
                                                       {"photon.training_steps", "8"}});
        const std::string tmp4 = write_bytes(dir, "photon_test_sidecar_other.gguf", other);
        try {
            strata::GgufFile g(tmp4);
            SidecarTensors want;
            std::string cerr;
            check(!check_sidecar(g, want, cerr).empty(), "check_sidecar refuses another architecture");
            check(cerr.find("qwen4_mtp") != std::string::npos, "the refusal names what the file says");
        } catch (const std::exception& e) {
            std::printf("  exception: %s\n", e.what()); std::fflush(stdout);
            ++g_fail;
        }
    }

    // 4. a real file, when one is given
    if (!real.empty()) {
        PhotonFile opened;
        std::string rerr;
        check(opened.open(real, rerr), std::string("open ") + real + ": " + rerr);
        for (const Member& m : opened.members())
            std::printf("  member %s offset %llu size %llu sha256 %s\n", m.name.c_str(),
                        (unsigned long long)m.offset, (unsigned long long)m.size, m.sha256.substr(0, 16).c_str());
        std::printf("  hierarchy: chunk %llu prefix %llu tail %llu steps %llu calibration %s\n",
                    (unsigned long long)opened.hierarchy().chunk_size, (unsigned long long)opened.hierarchy().prefix_tokens,
                    (unsigned long long)opened.hierarchy().prompt_tail_tokens,
                    (unsigned long long)opened.hierarchy().training_steps,
                    opened.hierarchy().calibration.empty() ? "(none)" : "yes");
        if (const Member* m = opened.sidecar()) {   // the published sidecar, checked the way the engine checks it
            std::vector<uint8_t> member;
            if (opened.read_member(*m, member, rerr)) {
                const std::string tmp5 = write_bytes(dir, "photon_test_sidecar_real.gguf", member);
                try {
                    strata::GgufFile g(tmp5);
                    SidecarTensors want;
                    std::string cerr;
                    check(check_sidecar(g, want, cerr).empty(), std::string("check_sidecar on ") + m->name + ": " + cerr);
                    SidecarTensors got;
                    read_sidecar(g, got);
                    std::printf("  %s: width %llu rank %llu chunk %llu prefix %llu\n", m->name.c_str(),
                                (unsigned long long)got.width, (unsigned long long)got.rank,
                                (unsigned long long)got.chunk, (unsigned long long)got.prefix);
                } catch (const std::exception& e) {
                    std::printf("  exception: %s\n", e.what()); std::fflush(stdout);
                    ++g_fail;
                }
            }
        }
    }

    std::printf("%s (%d failed)\n", g_fail ? "FAILURES" : "all checks passed", g_fail);
    return g_fail ? 1 : 0;
}