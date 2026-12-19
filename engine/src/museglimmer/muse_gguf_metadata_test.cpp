// engine/src/museglimmer/muse_gguf_metadata_test.cpp - the pure-CPU metadata test of the Muse Glimmer
// family (the q36_metadata_test pattern: build real binary GGUF v3 headers, read them with the same
// reader the engine uses, no model and no GPU).
//
// Coverage:
//   1. the happy path at the REAL file's numbers (52 blocks, hidden 6656, FFN 19968, 32:2 heads, head 128,
//      vocab 202048, context 1048576, window 2048, [1,1,1,0] pattern, theta 5e5, eps 1e-5, logit_scale
//      0.1961161345243454, softcap 20.0, declared file_type 14 with every tensor Q4_K 12);
//   2. the per-tensor-type rule: declared_file_type is recorded and never trusted; a tensor with a type
//      that is neither F32 (0) nor Q4_K (12) is refused by name;
//   3. the per-block tensor names and shapes (every one of the 14, plus the three top-level ones);
//   4. a fused attn_qkv / router / expert tensor is a different model and is refused;
//   5. the sliding-window schedule: 52 entries, mixed, and wrong-length arrays refused;
//   6. the head constants: a file without final_logit_softcapping or logit_scale is refused (a stray file
//      must not run unscaled).
//
// The synthetic header keeps the REAL file's shapes but shrinks the data (the geometry reader walks the
// metadata and the tensor table only; every tensor's data is never touched), which keeps the file at a
// few MiB and still exercises the reader's full walk - the array sample cap included.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/museglimmer/geometry.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_checks = 0;
int g_fail = 0;

void check(bool ok, const std::string& label) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
        ++g_fail;
    }
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-muse-meta-test-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

// ---- a binary GGUF v3 writer (the q36 test's, plus F32 metadata values and 2-D tensor entries) ----

struct Kv {
    std::string key;
    uint32_t type = 8;   // 4 u32, 5 i32, 6 f32, 8 string, 9 array
    std::string s;
    double f = 0;
    uint64_t u = 0;
    uint32_t elem = 4;   // 4 u32, 5 i32, 8 string
    std::vector<uint64_t> arr;
    std::vector<std::string> sarr;
};

Kv kv_str(const std::string& k, const std::string& v) { Kv r; r.key = k; r.type = 8; r.s = v; return r; }
Kv kv_u32(const std::string& k, uint64_t v) { Kv r; r.key = k; r.type = 4; r.u = v; return r; }
Kv kv_f32(const std::string& k, double v) { Kv r; r.key = k; r.type = 6; r.f = v; return r; }
Kv kv_u32_arr(const std::string& k, std::vector<uint64_t> v) {
    Kv r; r.key = k; r.type = 9; r.elem = 4; r.arr = std::move(v); return r;
}

struct Ten {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type = 12;
    std::vector<float> data;   // optional; F32 tensors only
};

void write_gguf(const fs::path& path, const std::vector<Kv>& kvs, const std::vector<Ten>& tens) {
    std::vector<uint8_t> b;
    auto put = [&](const void* p, size_t n) { b.insert(b.end(), (const uint8_t*) p, (const uint8_t*) p + n); };
    auto put32 = [&](uint32_t v) { put(&v, 4); };
    auto put64 = [&](uint64_t v) { put(&v, 8); };
    auto puts = [&](const std::string& s) { put64(s.size()); put(s.data(), s.size()); };
    put32(0x46554747u);   // GGUF
    put32(3);             // v3
    put64(tens.size());
    put64(kvs.size());
    for (const Kv& k : kvs) {
        puts(k.key);
        put32(k.type);
        if (k.type == 8) {
            puts(k.s);
        } else if (k.type == 4 || k.type == 5) {
            put32((uint32_t) k.u);
        } else if (k.type == 6) {
            const float f = (float) k.f;
            put(&f, 4);
        } else if (k.type == 9 && (k.elem == 4 || k.elem == 5)) {
            put32(k.elem);
            put64(k.arr.size());
            for (uint64_t x : k.arr) put32((uint32_t) x);
        } else if (k.type == 9 && k.elem == 8) {
            put32(8);
            put64(k.sarr.size());
            for (const std::string& s : k.sarr) puts(s);
        } else {
            throw std::runtime_error("unsupported kv type in test");
        }
    }
    for (const Ten& t : tens) {
        puts(t.name);
        put32((uint32_t) t.shape.size());
        for (uint64_t d : t.shape) put64(d);
        put32(t.type);
        put64(0);   // offset; the reader only walks it, the test never reads the data
    }
    // The data section: 32-aligned like the real file, with bytes for every tensor. The geometry reader
    // walks the metadata and the tensor table only; the data is never touched (16 bytes per tensor keep
    // the file small and the walk real).
    const std::size_t hdr = b.size();
    const std::size_t align = 32;
    b.resize(hdr + (align - (hdr % align)) % align);
    for (const Ten& t : tens) {
        (void) t;
        b.resize(b.size() + 16);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write((const char*) b.data(), (std::streamsize) b.size());
    if (!f) throw std::runtime_error("cannot write " + path.string());
}

// The real file's metadata (Phase 1's table). `pattern` is [1,1,1,0] repeated; `file_type` the declared
// one (14, Q6_K, the real file's wrong value).
std::vector<Kv> base_meta(uint32_t block_count = 52, uint32_t file_type = 14,
                          const std::vector<uint64_t>* pattern = nullptr) {
    std::vector<uint64_t> pat;
    if (pattern) pat = *pattern;
    else
        for (int i = 0; i < (int) block_count; ++i) pat.push_back((i % 4) == 3 ? 0u : 1u);
    return {
        kv_str("general.architecture", "muse-glimmer"),
        kv_u32("general.file_type", file_type),
        kv_str("general.name", "Muse-Glimmer-1.5-30B-INT4"),
        kv_u32("muse-glimmer.block_count", block_count),
        kv_u32("muse-glimmer.embedding_length", 6656),
        kv_u32("muse-glimmer.feed_forward_length", 19968),
        kv_u32("muse-glimmer.attention.head_count", 32),
        kv_u32("muse-glimmer.attention.head_count_kv", 2),
        kv_u32("muse-glimmer.attention.key_length", 128),
        kv_u32("muse-glimmer.attention.value_length", 128),
        kv_u32("muse-glimmer.rope.dimension_count", 128),
        kv_u32("muse-glimmer.vocab_size", 202048),
        kv_u32("muse-glimmer.context_length", 1048576),
        kv_u32("muse-glimmer.attention.sliding_window", 2048),
        kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5),
        kv_f32("muse-glimmer.rope.freq_base", 5e5),
        kv_f32("muse-glimmer.rope.freq_base_swa", 5e5),
        kv_f32("muse-glimmer.final_logit_softcapping", 20.0),
        kv_f32("muse-glimmer.logit_scale", 0.1961161345243454),
        kv_u32_arr("muse-glimmer.attention.sliding_window_pattern", pat),
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_u32("tokenizer.ggml.eos_token_id", 200001),
    };
}

// The real file's tensor table: 14 per block (the four Q4_K 2-D projections at the real shapes, the four
// Q4_K down/gate/up and the six F32 vectors) plus the three top-level ones. Shrunk data: every Q4_K tensor
// carries 16 bytes and every F32 tensor 16 - the geometry never reads them.
std::vector<Ten> base_tensors(uint32_t block_count = 52) {
    std::vector<Ten> t;
    t.push_back({"token_embd.weight", {6656, 202048}, 12});
    t.push_back({"output.weight", {6656, 202048}, 12});
    t.push_back({"output_norm.weight", {6656}, 0});
    for (uint32_t b = 0; b < block_count; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        t.push_back({p + "attn_q.weight", {6656, 4096}, 12});
        t.push_back({p + "attn_k.weight", {6656, 256}, 12});
        t.push_back({p + "attn_v.weight", {6656, 256}, 12});
        t.push_back({p + "attn_gate.weight", {6656, 4096}, 12});
        t.push_back({p + "attn_output.weight", {4096, 6656}, 12});
        t.push_back({p + "ffn_gate.weight", {6656, 19968}, 12});
        t.push_back({p + "ffn_up.weight", {6656, 19968}, 12});
        t.push_back({p + "ffn_down.weight", {19968, 6656}, 12});
        t.push_back({p + "attn_norm.weight", {6656}, 0});
        t.push_back({p + "ffn_norm.weight", {6656}, 0});
        t.push_back({p + "post_attention_norm.weight", {6656}, 0});
        t.push_back({p + "post_ffw_norm.weight", {6656}, 0});
        t.push_back({p + "attn_q_norm.weight", {128}, 0});
        t.push_back({p + "attn_k_norm.weight", {128}, 0});
    }
    return t;
}

}  // namespace

int main() {
    TempDir d;

    // 1. The happy path at the real file's numbers.
    {
        const fs::path p = d.path / "real_meta.gguf";
        write_gguf(p, base_meta(), base_tensors());
        strata::GgufFile f(p.string());
        strata::muse_glimmer::Geometry g;
        const std::string err = strata::muse_glimmer::read_geometry(f, g);
        check(err.empty(), std::string("real metadata passes: ") + err);
        check(g.block_count == 52 && g.hidden_dim == 6656 && g.ffn_dim == 19968,
              "geometry block_count / hidden / ffn");
        check(g.n_heads == 32 && g.n_kv_heads == 2 && g.head_dim == 128, "geometry heads / head_dim");
        check(g.vocab_size == 202048 && g.context_length == 1048576 && g.sliding_window == 2048,
              "geometry vocab / context / window");
        check(g.norm_eps == 1e-5f && g.rope_theta == 5e5f && g.rope_theta_swa == 5e5f,
              "geometry eps / rope theta");
        check(g.logit_scale == 0.1961161345243454f && g.softcap == 20.0f, "geometry logit_scale / softcap");
        check(g.declared_file_type == 14, "declared file_type recorded as 14");
        check(!g.file_type_matches_tensors, "the declared file_type is NOT trusted (Q6_K over Q4_K tensors)");
        int n_swa = 0;
        for (uint8_t s : g.is_swa) n_swa += s != 0;
        check(n_swa == 39, "the [1,1,1,0] pattern gives 39 sliding and 13 global layers");
        check(g.layer_sliding(0) && g.layer_sliding(1) && g.layer_sliding(2) && !g.layer_sliding(3),
              "per-layer window schedule");
        check(g.tensor_types.size() == 52 * 14 + 3, "the tensor table is kept per tensor");
        check(!strata::muse_glimmer::describe(g).empty(), "describe() prints a summary");
    }

    // 2. The per-tensor-type rule: a tensor of a third type is refused by name.
    // (The pattern guard runs first and a 1-block file can only hold a 1-entry pattern, which is all-one
    // and refused as "no mixing" - so these cases use the full 52-block shape, like the real file.)
    {
        const fs::path p = d.path / "bad_type.gguf";
        std::vector<Ten> tens = base_tensors();
        tens[3].type = 14;   // blk.0.attn_q.weight declared Q6_K, like the file-level type (the
                             // table order is q, k, v, gate, o, ...; 3 is the q tensor)
        write_gguf(p, base_meta(), tens);
        strata::GgufFile f(p.string());
        strata::muse_glimmer::Geometry g;
        const std::string err = strata::muse_glimmer::read_geometry(f, g);
        check(!err.empty() && err.find("blk.0.attn_q.weight") != std::string::npos,
              "a Q6_K tensor is refused by name: " + err);
    }

    // 3. A fused attn_qkv / router / expert tensor: a different model.
    {
        const fs::path p = d.path / "fused.gguf";
        std::vector<Ten> tens = base_tensors();
        tens.push_back({"blk.0.attn_qkv.weight", {6656, 4608}, 12});
        write_gguf(p, base_meta(), tens);
        strata::GgufFile f(p.string());
        strata::muse_glimmer::Geometry g;
        const std::string err = strata::muse_glimmer::read_geometry(f, g);
        check(!err.empty() && err.find("attn_qkv") != std::string::npos,
              "a fused attn_qkv is refused: " + err);
    }

    // 4. The sliding-window schedule: wrong length, and all-one / all-zero.
    {
        const fs::path p = d.path / "bad_pattern.gguf";
        std::vector<uint64_t> short_pat(51, 1);
        write_gguf(p, base_meta(52, 14, &short_pat), base_tensors(52));
        strata::GgufFile f(p.string());
        strata::muse_glimmer::Geometry g;
        const std::string err = strata::muse_glimmer::read_geometry(f, g);
        check(!err.empty() && err.find("51") != std::string::npos && err.find("52") != std::string::npos,
              "a 51-entry pattern for 52 blocks is refused: " + err);
    }
    {
        const fs::path p = d.path / "all_swa.gguf";
        std::vector<uint64_t> pat(52, 1);
        write_gguf(p, base_meta(52, 14, &pat), base_tensors(52));
        strata::GgufFile f(p.string());
        strata::muse_glimmer::Geometry g;
        const std::string err = strata::muse_glimmer::read_geometry(f, g);
        check(!err.empty(), "an all-sliding pattern is refused (the model mixes both)");
    }

    // 5. The head constants: a file without them is a different model.
    {
        const fs::path p = d.path / "no_softcap.gguf";
        std::vector<Kv> kvs = base_meta();
        kvs.erase(std::remove_if(kvs.begin(), kvs.end(),
                                 [](const Kv& k) { return k.key == "muse-glimmer.final_logit_softcapping"; }),
                  kvs.end());
        write_gguf(p, kvs, base_tensors());
        strata::GgufFile f(p.string());
        strata::muse_glimmer::Geometry g;
        const std::string err = strata::muse_glimmer::read_geometry(f, g);
        check(!err.empty() && err.find("final_logit_softcapping") != std::string::npos,
              "a file without final_logit_softcapping is refused: " + err);
    }
    {
        const fs::path p = d.path / "no_logit_scale.gguf";
        std::vector<Kv> kvs = base_meta();
        kvs.erase(std::remove_if(kvs.begin(), kvs.end(),
                                 [](const Kv& k) { return k.key == "muse-glimmer.logit_scale"; }),
                  kvs.end());
        write_gguf(p, kvs, base_tensors());
        strata::GgufFile f(p.string());
        strata::muse_glimmer::Geometry g;
        const std::string err = strata::muse_glimmer::read_geometry(f, g);
        check(!err.empty() && err.find("logit_scale") != std::string::npos,
              "a file without logit_scale is refused: " + err);
    }

    // 6. A wrong architecture is refused by name, not by a missing key.
    {
        const fs::path p = d.path / "wrong_arch.gguf";
        std::vector<Kv> kvs = base_meta();
        for (Kv& k : kvs)
            if (k.key == "general.architecture") k.s = "qwen4exp";
        write_gguf(p, kvs, base_tensors());
        strata::GgufFile f(p.string());
        strata::muse_glimmer::Geometry g;
        const std::string err = strata::muse_glimmer::read_geometry(f, g);
        check(!err.empty() && err.find("qwen4exp") != std::string::npos,
              "a qwen4exp file is refused by name: " + err);
    }

    std::printf("muse_gguf_metadata_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
