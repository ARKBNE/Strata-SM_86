// src/museglimmer/muse_engine.cu - the strata-muse-glimmer engine: load, prefill, decode, serve.
//
// Structure mirrors the Hy4-Flash GGUF engine (serve.cpp's READY/GEN/STOP/QUIT protocol, geometry.cpp's
// read-then-refuse reader) and the Qwen3.6 engine (the k_rms_ld row kernels, the q36_main.cpp entry
// point). The attention is muse_attention.cuh (a port of Inkling2's k_ink_flash_gqa family).
//
// The four-norm residual of the reference (_tmp_audit/et_model.py's MuseGlimmerDecoderLayer, lines
// 586-601), written out exactly as it is there:
//   attn_out = self_attn(x)                       // attn_norm -> QKV(+gate) -> QK-norm+scale -> RoPE
//                                                  // -> SDPA (1/sqrt(128)) -> sigmoid(og) * y -> o_proj
//   x = x + post_attn_norm(attn_out)              // the norm is of the SUB-LAYER OUTPUT, eps 1e-8 (Q1)
//   ffn_out = mlp(x)                              // ffn_norm -> gate/up -> SwiGLU -> down
//   x = x + post_ffn_norm(ffn_out)                // again a post-norm of the output, eps 1e-8 (Q1)
// Q1, resolved against the reference text: post_ffw_norm is applied to the FFN OUTPUT after its
// residual add - it is a post-norm, not a pre-norm of the next block. Same for post_attention_norm.
//
// The QK-norm gain (resolved by the reference loader): the file stores attn_q_norm.weight = 3.87
// everywhere and attn_k_norm.weight = 1.0 (all-ones), and et_loader.py:48-73 DROPS both and runs
// RMSNormNoWeight - the exported 3.87 IS the folded reference q_scale (kMuseQScale = 43.784 =
// 3.87 * sqrt(128) / 11). The engine multiplies the query by the file's own stored gain and by
// kMuseQScale / sqrt(head_dim); the attention then applies the reference's SDPA scale 1/sqrt(head_dim).
#include "strata/museglimmer/engine.hpp"

#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/museglimmer/geometry.hpp"

#include "muse_attention.cuh"
#include "muse_kernels.cuh"

#include "strata/hy4flash_gguf/sampler.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::muse_glimmer {
namespace {

#define MUSE_CK(call)                                                                   \
    do {                                                                               \
        const cudaError_t e_ = (call);                                                 \
        if (e_ != cudaSuccess) {                                                       \
            std::fprintf(stderr, "muse_glimmer: %s at %s:%d: %s\n", #call, __FILE__,   \
                         __LINE__, cudaGetErrorString(e_));                            \
            std::exit(2);                                                              \
        }                                                                              \
    } while (0)

constexpr int kThreads = 256;

// ---------------------------------------------------------------------------
// A Q4_K / F32 tensor decoded on the host (the weights are [out, in] row-major). Phase 1's rule: the
// tensor's OWN type decides, never the file's declared one.
struct Tensor {
    int32_t out = 0, in = 0;
    uint32_t type = 0;   // 0 = F32, 12 = Q4_K
    std::vector<float> rows;
};

std::string load_tensor(const GgufFile& f, const std::string& name, Tensor& t) {
    const TensorInfo* info = f.find(name);
    if (!info) return "missing " + name;
    if (info->shape.size() != 2) return name + " is not 2-D";
    const int32_t out = (int32_t) info->shape[0];
    const int32_t in = (int32_t) info->shape[1];
    t.out = out;
    t.in = in;
    t.type = info->type;
    const std::size_t n = (std::size_t) out * (std::size_t) in;
    t.rows.resize(n);
    if (t.type == 0) {
        const float* src = (const float*) f.tensor_data(*info);
        std::memcpy(t.rows.data(), src, n * sizeof(float));
        return {};
    }
    if (t.type != 12)
        return name + " has type " + std::to_string(t.type) + ", expected F32 (0) or Q4_K (12)";
    const int32_t blocks_per_row = in / 256;
    if (blocks_per_row * 256 != in) return name + " has in=" + std::to_string(in) + ", not a multiple of 256";
    const std::size_t row_bytes = (std::size_t) blocks_per_row * 144;
    const std::uint8_t* base = f.tensor_data(*info);
    for (int32_t o = 0; o < out; ++o) {
        const std::uint8_t* q = base + (std::size_t) o * row_bytes;
        for (int32_t b = 0; b < blocks_per_row; ++b)
            dequantize_q4_K(q + 144 * (std::size_t) b, t.rows.data() + (std::size_t) o * in + 256 * b);
    }
    return {};
}

// The GPU mirror of one loaded tensor (row-major float32). The device pointer is owned: no copies.
// TODO (later phase): this is the whole-file-in-VRAM strategy the text-only phase chose - every tensor
// (Q4_K dequantised to fp32 on the host, then uploaded) stays resident. The vision encoder (mmproj) and
// the DFlash-2 drafter sidecar files plug in beside it here: the mmproj would add its own GpuTensor set
// and a `--vision FILE` load path, the drafter a second Engine-like holder. Nothing reads them yet.
struct GpuTensor {
    Tensor host;
    float* dev = nullptr;
    GpuTensor() = default;
    GpuTensor(const GpuTensor&) = delete;
    GpuTensor& operator=(const GpuTensor&) = delete;
    GpuTensor(GpuTensor&& o) noexcept : host(std::move(o.host)), dev(std::exchange(o.dev, nullptr)) {}
    GpuTensor& operator=(GpuTensor&& o) noexcept {
        if (this != &o) {
            free_dev();
            host = std::move(o.host);
            dev = std::exchange(o.dev, nullptr);
        }
        return *this;
    }
    ~GpuTensor() { free_dev(); }
    void free_dev() {
        if (dev) {
            cudaFree(dev);
            dev = nullptr;
        }
    }
    void upload() {
        if (host.rows.empty() || host.out == 0) return;
        const std::size_t n = (std::size_t) host.out * (std::size_t) host.in;
        MUSE_CK(cudaMalloc(&dev, n * sizeof(float)));
        MUSE_CK(cudaMemcpy(dev, host.rows.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    }
};

struct Weights {
    GpuTensor emb, out_w, out_norm;
    // per layer, the file's own order: q, k, v, gate, o_proj, ffn gate, ffn up, ffn down, attn_norm,
    // ffn_norm, post_attention_norm, post_ffw_norm, attn_q_norm, attn_k_norm
    std::vector<std::vector<GpuTensor>> layers;
    const GpuTensor& at(int32_t l, int32_t idx) const { return layers[(size_t) l][(size_t) idx]; }
};

// ---------------------------------------------------------------------------
// The KV cache. Phase 1's decision: FP16, no offload. SWA layers: a ring of `sliding_window` cells.
// Global layers: `max_context` cells. One allocation per layer, K and V side by side.
struct KvCache {
    std::vector<__half*> k, v;
    std::vector<int> caps;

    void alloc(int32_t n_layers, int32_t max_context, int32_t window) {
        k.resize((size_t) n_layers);
        v.resize((size_t) n_layers);
        caps.resize((size_t) n_layers);
        for (int32_t l = 0; l < n_layers; ++l) {
            const int c = window > 0 ? window : max_context;
            caps[(size_t) l] = c;
            const std::size_t n = (std::size_t) c * kMuseKvHeads * kMuseHeadDim;
            MUSE_CK(cudaMalloc(&k[(size_t) l], n * sizeof(__half)));
            MUSE_CK(cudaMalloc(&v[(size_t) l], n * sizeof(__half)));
        }
    }
    void free() {
        for (__half* p : k) if (p) cudaFree(p);
        for (__half* p : v) if (p) cudaFree(p);
        k.clear(); v.clear(); caps.clear();
    }
};

struct Engine {
    std::unique_ptr<GgufFile> file;   // GgufFile is copy- and move-DELETED (its mapping is the owner); it is built once in load(), so the engine holds it by pointer
    Geometry g;
    Weights w;
    KvCache cache;

    float* x = nullptr;      // [max_batch, hidden]      the residual stream
    float* xn = nullptr;     // [max_batch, hidden]      the pre-/post-norm scratch
    float* q = nullptr;      // [max_batch, n_heads, head_dim]
    float* gate = nullptr;   // [max_batch, n_heads, head_dim] (the attention output gate)
    float* kv = nullptr;     // [max_batch, 2 * n_kv_heads, head_dim] (K then V)
    float* att = nullptr;    // [max_batch, n_heads, head_dim] (the attention output, pre-gate)
    float* o = nullptr;      // [max_batch, hidden]      the o_proj / down output
    float* ff = nullptr;     // [max_batch, ffn]         the SwiGLU scratch (gate and up halves)
    float* z = nullptr;      // [max_batch, vocab]       the pre-softcap logits
    float* logit = nullptr;  // [max_batch, vocab]       the soft-capped logits
    int32_t* pos = nullptr;
    float* part_m = nullptr; float* part_l = nullptr; float* part_o = nullptr;
    int max_batch = 1;
    int max_context = 1;
    int n_splits = kMuseAttnSplits;

    bool load(const std::string& path, int context_req, std::string& err);
    void free_scratch();
    void run_chunk(int start, int count, std::vector<float>& out_logits, std::vector<int32_t>& all);
    void run_layer(int32_t l, int count);
};

bool Engine::load(const std::string& path, int context_req, std::string& err) {
    file = std::make_unique<GgufFile>(path);
    const std::string guard = read_geometry(*file, g);
    if (!guard.empty()) { err = guard; return false; }

    max_context = context_req > 0 ? std::min(context_req, g.context_length) : g.context_length;
    if (max_context <= 0) { err = "muse-glimmer: context_length is not positive"; return false; }
    max_batch = std::min(max_context, 4096);   // the prefill chunk (a longer prompt runs in chunks)

    const char* per_layer[14] = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight",
        "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "attn_norm.weight", "ffn_norm.weight",
        "post_attention_norm.weight", "post_ffw_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight"};
    for (int32_t l = 0; l < g.block_count; ++l) {
        std::vector<GpuTensor> row;
        for (const char* nm : per_layer) {
            GpuTensor t;
            const std::string e = load_tensor(*file, "blk." + std::to_string(l) + "." + nm, t.host);
            if (!e.empty()) { err = e; return false; }
            t.upload();
            row.push_back(std::move(t));
        }
        w.layers.push_back(std::move(row));
    }
    {
        GpuTensor t;
        const std::string e = load_tensor(*file, "token_embd.weight", t.host);
        if (!e.empty()) { err = e; return false; }
        t.upload();
        w.emb = std::move(t);
    }
    {
        GpuTensor t;
        const std::string e = load_tensor(*file, "output.weight", t.host);
        if (!e.empty()) { err = e; return false; }
        t.upload();
        w.out_w = std::move(t);
    }
    {
        GpuTensor t;
        const std::string e = load_tensor(*file, "output_norm.weight", t.host);
        if (!e.empty()) { err = e; return false; }
        t.upload();
        w.out_norm = std::move(t);
    }

    cache.alloc(g.block_count, max_context, g.sliding_window);

    const int H = g.hidden_dim, F = g.ffn_dim, Q = g.q_width(), KV = g.kv_width(), V = g.vocab_size;
    MUSE_CK(cudaMalloc(&x, (std::size_t) max_batch * H * sizeof(float)));
    MUSE_CK(cudaMalloc(&xn, (std::size_t) max_batch * H * sizeof(float)));
    MUSE_CK(cudaMalloc(&q, (std::size_t) max_batch * Q * sizeof(float)));
    MUSE_CK(cudaMalloc(&gate, (std::size_t) max_batch * Q * sizeof(float)));
    MUSE_CK(cudaMalloc(&kv, (std::size_t) max_batch * 2 * KV * sizeof(float)));
    MUSE_CK(cudaMalloc(&att, (std::size_t) max_batch * Q * sizeof(float)));
    MUSE_CK(cudaMalloc(&o, (std::size_t) max_batch * H * sizeof(float)));
    MUSE_CK(cudaMalloc(&ff, (std::size_t) max_batch * F * sizeof(float)));
    MUSE_CK(cudaMalloc(&z, (std::size_t) max_batch * V * sizeof(float)));
    MUSE_CK(cudaMalloc(&logit, (std::size_t) max_batch * V * sizeof(float)));
    MUSE_CK(cudaMalloc(&pos, (std::size_t) max_batch * sizeof(int32_t)));
    MUSE_CK(cudaMalloc(&part_m, (std::size_t) max_batch * kMuseHeads * n_splits * sizeof(float)));
    MUSE_CK(cudaMalloc(&part_l, (std::size_t) max_batch * kMuseHeads * n_splits * sizeof(float)));
    MUSE_CK(cudaMalloc(&part_o,
                         (std::size_t) max_batch * kMuseHeads * n_splits * kMuseHeadDim * sizeof(float)));
    return true;
}

void Engine::free_scratch() {
    for (float* p : {x, xn, q, gate, kv, att, o, ff, z, logit, part_m, part_l, part_o})
        if (p) cudaFree(p);
    if (pos) cudaFree(pos);
    x = xn = q = gate = kv = att = o = ff = z = logit = nullptr;
    pos = nullptr;
    part_m = part_l = part_o = nullptr;
}

// ---------------------------------------------------------------------------
// One layer's forward over `count` rows. The four-norm order is the reference's (see the header).
void Engine::run_layer(int32_t l, int count) {
    const int H = g.hidden_dim, F = g.ffn_dim, Q = g.q_width(), KV = g.kv_width();
    const int hd = g.head_dim;
    const float* qn = w.at(l, 12).dev;   // attn_q_norm.weight (the file's 3.87 gain)
    const float* kn = w.at(l, 13).dev;   // attn_k_norm.weight (all ones)
    const int window = g.layer_sliding(l) ? g.sliding_window : 0;

    // ---- attention: pre-norm -> Q/K/V/gate projections.
    k_muse_rms_ld<<<count, kThreads>>>(x, H, w.at(l, 8).dev, xn, H, H, g.norm_eps);
    k_muse_mv<<<Q, 256>>>(w.at(l, 0).dev, xn, q, Q, H);
    k_muse_mv<<<KV, 256>>>(w.at(l, 1).dev, xn, kv, KV, H);
    k_muse_mv<<<KV, 256>>>(w.at(l, 2).dev, xn, kv + (std::size_t) count * KV, KV, H);
    k_muse_mv<<<Q, 256>>>(w.at(l, 3).dev, xn, gate, Q, H);
    MUSE_CK(cudaGetLastError());

    // ---- scaleless QK-norm + the file's gains + the query scale, then interleaved RoPE; K and V at pos.
    const float q_scale = kMuseQScale / sqrtf((float) hd);
    k_muse_qk_norm_rope<<<dim3(kMuseHeads, count), 128>>>(q, qn, q_scale, pos, g.rope_theta, count,
                                                          kMuseHeads, hd, g.norm_eps);
    k_muse_qk_norm_rope<<<dim3(kMuseKvHeads, count), 128>>>(kv, kn, 1.0f, pos, g.rope_theta, count,
                                                            kMuseKvHeads, hd, g.norm_eps);
    MUSE_CK(cudaGetLastError());
    {
        MuseKvView view;
        view.k = cache.k[(size_t) l];
        view.v = cache.v[(size_t) l];
        view.cap = cache.caps[(size_t) l];
        view.is_swa = g.layer_sliding(l);
        k_muse_kv_write<<<count, 128>>>(kv, kv + (std::size_t) count * KV, pos, view, count);
        MUSE_CK(cudaGetLastError());
    }

    // ---- GQA attention (split-K + merge; the merge applies sigmoid(gate) * y).
    {
        MuseKvView view;
        view.k = cache.k[(size_t) l];
        view.v = cache.v[(size_t) l];
        view.cap = cache.caps[(size_t) l];
        view.is_swa = g.layer_sliding(l);
        k_muse_flash_gqa_splitk<<<dim3(kMuseKvHeads, n_splits, count), 128>>>(
            q, gate, view, pos, part_m, part_l, part_o, count, n_splits, window);
        k_muse_flash_gqa_merge<<<dim3(kMuseHeads, count), 128>>>(part_m, part_l, part_o, gate, att, count,
                                                                 n_splits);
        MUSE_CK(cudaGetLastError());
    }

    // ---- o_proj, then x = x + post_attn_norm(attn_out)  (the norm of the sub-layer output, eps 1e-8).
    k_muse_mv<<<H, 256>>>(w.at(l, 4).dev, att, o, H, Q);
    MUSE_CK(cudaGetLastError());
    k_muse_rms_ld<<<count, kThreads>>>(o, H, w.at(l, 10).dev, xn, H, H, kPostNormEps);
    k_muse_add<<<(H + kThreads - 1) / kThreads, kThreads>>>(x, xn, x, H);   // x += post_attn_norm(o)
    MUSE_CK(cudaGetLastError());

    // ---- FFN: ffn_norm -> gate/up -> SwiGLU -> down -> x = x + post_ffn_norm(down_out).
    k_muse_rms_ld<<<count, kThreads>>>(x, H, w.at(l, 9).dev, xn, H, H, g.norm_eps);
    k_muse_mv<<<F, 256>>>(w.at(l, 5).dev, xn, ff, F, H);                       // gate
    k_muse_mv<<<F, 256>>>(w.at(l, 6).dev, xn, ff + (std::size_t) count * F, F, H);   // up
    MUSE_CK(cudaGetLastError());
    k_muse_swiglu<<<((long long) F * count + kThreads - 1) / kThreads, kThreads>>>(
        ff, ff + (std::size_t) count * F, ff + (std::size_t) count * F, (long long) F * count);
    // (the result lands in the up half; `ff`'s gate half is free again)
    k_muse_mv<<<H, 256>>>(w.at(l, 7).dev, ff + (std::size_t) count * F, o, H, F);
    MUSE_CK(cudaGetLastError());
    k_muse_rms_ld<<<count, kThreads>>>(o, H, w.at(l, 11).dev, xn, H, H, kPostNormEps);
    k_muse_add<<<(H + kThreads - 1) / kThreads, kThreads>>>(x, xn, x, H);       // x += post_ffw_norm(down)
    MUSE_CK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// One pass over `count` tokens at positions [start, start + count): the chunked prefill / single-token
// decode. `all` holds every token so far (the new ones appended by the caller); out_logits receives the
// LAST row's soft-capped logits ([vocab] floats) for the sampler.
void Engine::run_chunk(int start, int count, std::vector<float>& out_logits, std::vector<int32_t>& all) {
    const int H = g.hidden_dim, V = g.vocab_size;
    const int chunk = std::min(count, max_batch);
    int last_rows = 0;
    std::vector<int32_t> hp((std::size_t) chunk);
    std::vector<float> emb((std::size_t) chunk * (std::size_t) H);

    for (int off = 0; off < count; off += chunk) {
        const int n = std::min(chunk, count - off);
        for (int i = 0; i < n; ++i) hp[(size_t) i] = start + off + i;
        MUSE_CK(cudaMemcpy(pos, hp.data(), (std::size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice));
        for (int i = 0; i < n; ++i) {
            const int32_t id = all[(std::size_t) start + off + i];
            std::memcpy(emb.data() + (std::size_t) i * H, w.emb.host.rows.data() + (std::size_t) id * H,
                        (std::size_t) H * sizeof(float));
        }
        MUSE_CK(cudaMemcpy(x, emb.data(), (std::size_t) n * H * sizeof(float), cudaMemcpyHostToDevice));
        k_muse_rms_ld<<<n, kThreads>>>(x, H, nullptr, xn, H, H, g.norm_eps);   // tok_norm: scaleless
        MUSE_CK(cudaGetLastError());
        MUSE_CK(cudaMemcpy(x, xn, (std::size_t) n * H * sizeof(float), cudaMemcpyDeviceToDevice));
        for (int32_t l = 0; l < g.block_count; ++l) run_layer(l, n);
        last_rows = n;
    }

    // head: output_norm -> unembed -> softcap, on the last row of the last chunk.
    const float* last = x + (std::size_t) (last_rows - 1) * H;
    k_muse_rms_ld<<<1, kThreads>>>(last, H, w.out_norm.dev, xn, H, H, g.norm_eps);
    k_muse_mv<<<V, 256>>>(w.out_w.dev, xn, z, V, H);
    MUSE_CK(cudaGetLastError());
    k_muse_softcap_head<<<((long long) V + kThreads - 1) / kThreads, kThreads>>>(
        z, logit, (long long) V, g.logit_scale, g.softcap);
    MUSE_CK(cudaGetLastError());
    out_logits.resize((std::size_t) V);
    MUSE_CK(cudaMemcpy(out_logits.data(), logit, (std::size_t) V * sizeof(float), cudaMemcpyDeviceToHost));
}

}  // namespace

int run(int argc, char** argv) {
    std::string path;
    bool serve = false;
    int context_req = 0, max_new = 1;
    std::vector<int32_t> prompt;
    strata::hy4_flash::SamplerConfig sc;
    bool greedy = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--serve") serve = true;
        else if (a == "--context" && i + 1 < argc) context_req = std::atoi(argv[++i]);
        else if (a == "--max-new" && i + 1 < argc) max_new = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) sc.temperature = (float) std::atof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) sc.top_k = std::atoi(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) sc.top_p = (float) std::atof(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) sc.seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--greedy") greedy = true;
        else if (a == "--tokens" && i + 1 < argc) {
            const std::string s = argv[++i];
            for (std::size_t c = 0; c < s.size();) {
                const std::size_t e = s.find(',', c);
                const std::string t = s.substr(c, e == std::string::npos ? std::string::npos : e - c);
                if (!t.empty()) prompt.push_back((int32_t) std::strtol(t.c_str(), nullptr, 10));
                if (e == std::string::npos) break;
                c = e + 1;
            }
        }
        else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "strata-muse-glimmer: unknown flag %s\n", a.c_str());
            return 2;
        }
        else if (path.empty()) path = a;
        else {
            std::fprintf(stderr, "strata-muse-glimmer: unexpected argument %s\n", a.c_str());
            return 2;
        }
    }
    if (path.empty()) {
        std::fprintf(stderr,
                     "usage: strata-muse-glimmer <file.gguf> [--serve] [--context N] [--max-new N]\n"
                     "       [--tokens id,id,...] [--temp F] [--top-k N] [--top-p F] [--seed N] [--greedy]\n");
        return 2;
    }
    if (sc.top_p <= 0.0f) sc.top_p = 1.0f;
    if (greedy) { sc.temperature = 0.0f; sc.top_k = 0; sc.top_p = 1.0f; }

    Engine e;
    std::string err;
    if (!e.load(path, context_req, err)) {
        std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str());
        return 2;
    }
    std::fprintf(stderr, "strata-muse-glimmer: %s\n", describe(e.g).c_str());

    // ---- the serve protocol: READY, then GEN / STOP / QUIT; one token per output line.
    if (serve) {
        std::printf("READY %d stop\n", e.max_context);
        std::fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT") break;
            if (line == "STOP") continue;
            if (line.rfind("GEN ", 0) != 0) {
                std::printf("ERR this engine serves GEN, STOP and QUIT only (got: %.64s)\n", line.c_str());
                std::fflush(stdout);
                continue;
            }
            int32_t n_new = 1;
            std::vector<int32_t> ids;
            {
                std::vector<std::string> f;
                for (std::size_t p = 0; p < line.size();) {
                    while (p < line.size() && line[p] == ' ') ++p;
                    const std::size_t s = p;
                    while (p < line.size() && line[p] != ' ') ++p;
                    if (p > s) f.emplace_back(line.substr(s, p - s));
                }
                if (f.size() < 3) {
                    std::printf("ERR GEN needs a token count and ids\n");
                    std::fflush(stdout);
                    continue;
                }
                n_new = std::atoi(f[1].c_str());
                if (n_new < 1) {
                    std::printf("ERR GEN max_new must be at least 1\n");
                    std::fflush(stdout);
                    continue;
                }
                for (std::size_t k = 2; k + 1 < f.size(); ++k) {
                    const std::size_t eq = f[k].find('=');
                    if (eq == std::string::npos) continue;
                    const std::string k2 = f[k].substr(0, eq), v = f[k].substr(eq + 1);
                    if (k2 == "temperature") sc.temperature = (float) std::atof(v.c_str());
                    else if (k2 == "top_p") sc.top_p = (float) std::atof(v.c_str());
                    else if (k2 == "top_k") sc.top_k = std::atoi(v.c_str());
                    else if (k2 == "seed") sc.seed = std::strtoull(v.c_str(), nullptr, 10);
                }
                const std::string& last = f.back();
                for (std::size_t p = 0; p < last.size();) {
                    const std::size_t c = last.find(',', p);
                    const std::string t = last.substr(p, c == std::string::npos ? std::string::npos : c - p);
                    if (!t.empty()) ids.push_back((int32_t) std::strtol(t.c_str(), nullptr, 10));
                    if (c == std::string::npos) break;
                    p = c + 1;
                }
                if (ids.empty()) {
                    std::printf("ERR GEN had no ids\n");
                    std::fflush(stdout);
                    continue;
                }
            }
            if (sc.top_p <= 0.0f) sc.top_p = 1.0f;
            if (greedy) { sc.temperature = 0.0f; sc.top_k = 0; sc.top_p = 1.0f; }
            if ((int) ids.size() + n_new > e.max_context) {
                std::printf("ERR the prompt and its %d new tokens need %d of %d context positions\n", n_new,
                            (int) ids.size() + n_new, e.max_context);
                std::fflush(stdout);
                continue;
            }
            bool bad_id = false;
            for (int32_t id : ids)
                if (id < 0 || id >= e.g.vocab_size) bad_id = true;
            if (bad_id) {
                std::printf("ERR token outside vocabulary\n");
                std::fflush(stdout);
                continue;
            }

            {
                {
                    strata::hy4_flash::Sampler sampler(sc);   // the Hy4-Flash GGUF engine's sampler, reused as-is
                    std::vector<int32_t> all = ids;
                    std::vector<float> logits;
                    e.run_chunk(0, (int) all.size(), logits, all);
                    int32_t tok = (int32_t) sampler.pick(logits.data(), e.g.vocab_size, all);
                    while (tok >= 0 && (int) all.size() < (int) ids.size() + n_new) {
                        all.push_back(tok);
                        std::printf("%d\n", tok);
                        std::fflush(stdout);
                        e.run_chunk((int) all.size() - 1, 1, logits, all);
                        tok = (int32_t) sampler.pick(logits.data(), e.g.vocab_size, all);
                    }
                    if (tok < 0) std::printf("ERR non-finite logits\n");
                    std::fflush(stdout);
                }
            }
        }
        e.free_scratch();
        e.cache.free();
        return 0;
    }

    // ---- the direct CLI: a prompt, then generated tokens to stdout.
    if (prompt.empty()) {
        std::fprintf(stderr, "strata-muse-glimmer: no tokens (--tokens)\n");
        return 2;
    }
    {
        strata::hy4_flash::Sampler sampler(sc);   // the same sampler the serve protocol uses
        std::vector<int32_t> all = prompt;
        std::vector<float> logits;
        for (int gen = 0; gen < max_new; ++gen) {
            e.run_chunk(0, (int) all.size(), logits, all);
            const int32_t tok = (int32_t) sampler.pick(logits.data(), e.g.vocab_size, all);
            if (tok < 0) {
                std::fprintf(stderr, "strata-muse-glimmer: non-finite logits\n");
                return 2;
            }
            all.push_back(tok);
            std::printf("%d\n", tok);
        }
    }
    e.free_scratch();
    e.cache.free();
    return 0;
}

}  // namespace strata::muse_glimmer
