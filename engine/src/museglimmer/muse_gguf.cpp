// src/museglimmer/muse_gguf.cpp - the geometry of a Muse Glimmer 1.5 GGUF, from its metadata and tensor
// table. Pattern: engine/src/hy4flash_gguf/geometry.cpp - read the keys, return "" or the first invalid
// field, name what is wrong.
//
// The rule this file exists for: EVERY weight is keyed off its own declared ggml type (TensorInfo::type),
// never off the file-level general.file_type. The Muse Glimmer GGUF declares Q6_K (14) while every one of
// its 418 quantised tensors is Q4_K (12) - the exporter's file-level type does not describe its tensors
// (Phase 1, verified against the real file: _tmp_audit/muse_full_walk.txt). The declared value is kept in
// Geometry::declared_file_type and reported by describe(), but no code path reads it; a tensor whose own
// type is neither F32 nor Q4_K is refused.
#include "strata/museglimmer/geometry.hpp"

#include "strata/artifact/gguf_reader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::muse_glimmer {
namespace {

constexpr const char* kP = "muse-glimmer.";

std::string key(const char* suffix) { return std::string(kP) + suffix; }

/// A scalar the guard has proved present and numeric.
uint64_t u(const GgufFile& f, const char* suffix) { return f.get(key(suffix))->u; }
double fl(const GgufFile& f, const char* suffix) { return f.get(key(suffix))->num(); }

/// The fourteen per-block tensor names, in the file's own order, with the shape each one must have.
/// (out, in) for the Linear weights, (n,) for the norms. Verified byte-exact from the real file.
struct Spec {
    const char* name;
    int32_t rows;    ///< 0 = shape not checked (set per file)
    int32_t cols;
    uint32_t type;   ///< ggml type: 0 = F32, 12 = Q4_K
};

std::vector<Spec> block_specs(const Geometry& g) {
    const int64_t h = g.hidden_dim, q = g.q_width(), kv = g.kv_width(), f = g.ffn_dim, hd = g.head_dim;
    return {
        {"attn_q.weight", (int32_t) h, (int32_t) q, 12},
        {"attn_k.weight", (int32_t) h, (int32_t) kv, 12},
        {"attn_v.weight", (int32_t) h, (int32_t) kv, 12},
        {"attn_gate.weight", (int32_t) h, (int32_t) q, 12},
        {"attn_output.weight", (int32_t) q, (int32_t) h, 12},
        {"ffn_gate.weight", (int32_t) h, (int32_t) f, 12},
        {"ffn_up.weight", (int32_t) h, (int32_t) f, 12},
        {"ffn_down.weight", (int32_t) f, (int32_t) h, 12},
        {"attn_norm.weight", (int32_t) h, 0, 0},
        {"ffn_norm.weight", (int32_t) h, 0, 0},
        {"post_attention_norm.weight", (int32_t) h, 0, 0},
        {"post_ffw_norm.weight", (int32_t) h, 0, 0},
        {"attn_q_norm.weight", (int32_t) hd, 0, 0},
        {"attn_k_norm.weight", (int32_t) hd, 0, 0},
    };
}

}  // namespace

std::string read_geometry(const GgufFile& f, Geometry& g) {
    g = Geometry{};

    // ---- the architecture. Refused by name first, like every other guard: its keys carry another prefix.
    const MetaValue* arch = f.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this engine requires '" + kArch + "'";

    // ---- the metadata keys (Phase 1's table, every one required: a file without them is a different model).
    static const char* const nums[] = {
        "block_count", "embedding_length", "feed_forward_length", "attention.head_count",
        "attention.head_count_kv", "attention.key_length", "attention.value_length",
        "rope.dimension_count", "vocab_size", "context_length", "attention.sliding_window",
    };
    for (const char* k : nums)
        if (f.get(key(k)) == nullptr || !f.get(key(k))->is_num()) return "missing " + key(k);
    static const char* const floats[] = {
        "attention.layer_norm_rms_epsilon", "rope.freq_base", "rope.freq_base_swa",
        "final_logit_softcapping", "logit_scale",
    };
    for (const char* k : floats)
        if (f.get(key(k)) == nullptr || !f.get(key(k))->is_num()) return "missing " + key(k);

    g.block_count = (int32_t) u(f, "block_count");
    g.hidden_dim = (int32_t) u(f, "embedding_length");
    g.ffn_dim = (int32_t) u(f, "feed_forward_length");
    g.n_heads = (int32_t) u(f, "attention.head_count");
    g.n_kv_heads = (int32_t) u(f, "attention.head_count_kv");
    g.head_dim = (int32_t) u(f, "attention.key_length");
    g.rope_dim = (int32_t) u(f, "rope.dimension_count");
    g.vocab_size = (int32_t) u(f, "vocab_size");
    g.context_length = (int32_t) u(f, "context_length");
    g.sliding_window = (int32_t) u(f, "attention.sliding_window");
    g.norm_eps = (float) fl(f, "attention.layer_norm_rms_epsilon");
    g.rope_theta = (float) fl(f, "rope.freq_base");
    g.rope_theta_swa = (float) fl(f, "rope.freq_base_swa");
    g.softcap = (float) fl(f, "final_logit_softcapping");
    g.logit_scale = (float) fl(f, "logit_scale");
    const MetaValue* ft = f.get("general.file_type");
    g.declared_file_type = ft && ft->is_num() ? (uint32_t) ft->u : 0;

    if (g.block_count <= 0) return "muse-glimmer.block_count must be positive";
    if (g.head_dim != g.rope_dim)
        return "muse-glimmer.attention.key_length = " + std::to_string(g.head_dim) +
               " is not rope.dimension_count = " + std::to_string(g.rope_dim) +
               "; this model rotates every head dimension";
    if (u(f, "attention.value_length") != u(f, "attention.key_length"))
        return "muse-glimmer.attention.value_length is not attention.key_length";
    if (g.n_heads % g.n_kv_heads != 0)
        return "muse-glimmer.attention.head_count = " + std::to_string(g.n_heads) +
               " is not a multiple of head_count_kv = " + std::to_string(g.n_kv_heads);
    if (g.vocab_size <= 0) return "muse-glimmer.vocab_size must be positive";

    // ---- the sliding-window schedule: one entry per block, the [1,1,1,0] repeat of this release.
    const MetaValue* pat = f.get(key("attention.sliding_window_pattern"));
    if (pat == nullptr) return "missing " + key("attention.sliding_window_pattern");
    if (pat->type != MetaType::ARRAY) return "muse-glimmer.attention.sliding_window_pattern is not an array";
    if (pat->count != (uint64_t) g.block_count)
        return "muse-glimmer.attention.sliding_window_pattern has " + std::to_string(pat->count) +
               " entries, not one per block (" + std::to_string(g.block_count) + ")";
    if (pat->count > pat->items.size())
        return "muse-glimmer.attention.sliding_window_pattern has " + std::to_string(pat->count) +
               " entries but this reader keeps " + std::to_string(pat->items.size()) +
               "; raise the array sample cap in gguf_reader.hpp first";
    g.is_swa.resize((size_t) g.block_count);
    int32_t n_swa = 0;
    for (int32_t b = 0; b < g.block_count; ++b) {
        g.is_swa[(size_t) b] = pat->items[(size_t) b].u != 0 ? 1 : 0;
        n_swa += g.is_swa[(size_t) b] != 0;
    }
    if (n_swa == 0 || n_swa == g.block_count)
        return "muse-glimmer.attention.sliding_window_pattern makes every block " +
               std::string(n_swa == 0 ? "global" : "sliding") + "; this model mixes the two";

    // ---- the tensor table. Fourteen per block plus the three top-level tensors, by the file's own names.
    // A fused attn_qkv, a router or an expert tensor is a different model and is refused.
    const std::vector<Spec> specs = block_specs(g);
    uint32_t n_q4 = 0, n_f32 = 0, n_other = 0;
    for (const TensorInfo& t : f.tensors()) {
        if (t.type == 12) ++n_q4;
        else if (t.type == 0) ++n_f32;
        else ++n_other;
    }
    g.file_type_matches_tensors =
        n_q4 > 0 && g.declared_file_type == (n_q4 >= n_f32 ? 12u : 0u);  // reported, never trusted (above)
    if (n_other > 0) {
        // Name the first one rather than a count: the message says what to look for.
        for (const TensorInfo& t : f.tensors())
            if (t.type != 12 && t.type != 0)
                return "tensor " + t.name + " has type " + std::to_string(t.type) +
                       ", this engine dequantises F32 (0) and Q4_K (12) only";
    }
    g.tensor_types.reserve(f.tensors().size());
    for (const TensorInfo& t : f.tensors()) g.tensor_types.emplace_back(t.name, t.type);

    const auto shape_ok = [](const TensorInfo& t, int32_t rows, int32_t cols) {
        if (t.shape.size() != 2) return false;
        return t.shape[0] == (uint64_t) rows && t.shape[1] == (uint64_t) cols;
    };

    // Top level: the gather and the unembed are separate tensors in this release; both must exist and agree.
    {
        const TensorInfo* emb = f.find("token_embd.weight");
        const TensorInfo* out = f.find("output.weight");
        const TensorInfo* onorm = f.find("output_norm.weight");
        if (!emb) return "missing token_embd.weight";
        if (!out) return "missing output.weight";
        if (!onorm) return "missing output_norm.weight";
        if (!shape_ok(*emb, g.hidden_dim, g.vocab_size) ||
            !shape_ok(*out, g.hidden_dim, g.vocab_size))
            return "token_embd.weight / output.weight are not " + std::to_string(g.hidden_dim) + " x " +
                   std::to_string(g.vocab_size);
        if (onorm->shape.size() != 1 || onorm->shape[0] != (uint64_t) g.hidden_dim)
            return "output_norm.weight is not " + std::to_string(g.hidden_dim) + " values";
        if (emb->type != 12 || out->type != 12)
            return "token_embd.weight / output.weight are not Q4_K (12)";
        if (onorm->type != 0) return "output_norm.weight is not F32 (0)";
    }

    for (int32_t b = 0; b < g.block_count; ++b) {
        for (const Spec& s : specs) {
            const std::string name = "blk." + std::to_string(b) + "." + s.name;
            const TensorInfo* t = f.find(name);
            if (!t) return "missing " + name;
            if (t->type != s.type)
                return name + " has type " + std::to_string(t->type) + ", expected " +
                       std::to_string(s.type);
            if (s.cols == 0) {
                if (t->shape.size() != 1 || t->shape[0] != (uint64_t) s.rows)
                    return name + " is not " + std::to_string(s.rows) + " values";
            } else if (!shape_ok(*t, s.rows, s.cols)) {
                return name + " is not " + std::to_string(s.rows) + " x " + std::to_string(s.cols);
            }
        }
    }
    // Nothing else may be in the file: a fused QKV, a router, an expert, an MTP block.
    const std::size_t want = (std::size_t) g.block_count * specs.size() + 3;
    if (f.tensors().size() != want)
        return "the tensor table has " + std::to_string(f.tensors().size()) + " tensors, this model has " +
               std::to_string(want) + " (a fused attn_qkv, a router or an expert tensor is a different "
               "model)";

    return {};
}

std::string describe(const Geometry& g) {
    int32_t n_swa = 0;
    for (uint8_t s : g.is_swa) n_swa += s != 0;
    return std::string("muse-glimmer: ") + std::to_string(g.block_count) + " blocks, hidden " +
           std::to_string(g.hidden_dim) + ", FFN " + std::to_string(g.ffn_dim) + ", " +
           std::to_string(g.n_heads) + ":" + std::to_string(g.n_kv_heads) + " heads x " +
           std::to_string(g.head_dim) + ", vocab " + std::to_string(g.vocab_size) + ", context " +
           std::to_string(g.context_length) + ", window " + std::to_string(g.sliding_window) + " on " +
           std::to_string(n_swa) + " of " + std::to_string(g.block_count) + " blocks, rope theta " +
           std::to_string(g.rope_theta) + "/" + std::to_string(g.rope_theta_swa) + ", logit scale " +
           std::to_string(g.logit_scale) + ", softcap " + std::to_string(g.softcap) +
           ", eps " + std::to_string(g.norm_eps) +
           (g.file_type_matches_tensors ? "" :
                " (declared file_type " + std::to_string(g.declared_file_type) +
                " disagrees with the tensor types; the per-tensor types are used)");
}

}  // namespace strata::muse_glimmer
