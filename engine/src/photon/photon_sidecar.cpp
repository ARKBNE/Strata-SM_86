// src/photon/photon_sidecar.cpp - see include/strata/photon/photon_sidecar.hpp
#include "strata/photon/photon_sidecar.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace strata::photon {
namespace {

// A metadata key as a number, a string, or nothing.
bool meta_u64(const GgufFile& g, const char* key, uint64_t& out) {
    const MetaValue* v = g.get(key);
    if (!v || !v->is_num() || v->type == MetaType::F32 || v->type == MetaType::F64) return false;
    out = v->u;
    return true;
}
bool meta_f64(const GgufFile& g, const char* key, double& out) {
    const MetaValue* v = g.get(key);
    if (!v || !v->is_num()) return false;
    out = v->num();
    return true;
}
std::string meta_str(const GgufFile& g, const char* key) {
    const MetaValue* v = g.get(key);
    return (v && v->type == MetaType::STRING) ? v->s : std::string();
}

// One F32 tensor's payload as floats.  The payload of a tensor sits at `data_start + offset`; the reader
// exposes that through `tensor_data()`.  A GGUF tensor is contiguous, so a flat copy is the whole read.
bool read_f32(const GgufFile& g, const std::string& name, std::vector<float>& out) {
    const TensorInfo* t = g.find(name);
    if (!t) return false;
    if (t->type != 0) return false;   // 0 = F32, the only type the sidecar uses
    const uint64_t n = t->elements();
    out.resize(static_cast<size_t>(n));
    const uint8_t* p = g.tensor_data(*t);
    for (uint64_t i = 0; i < n; ++i) {
        float f = 0;
        std::memcpy(&f, p + 4 * i, 4);
        out[static_cast<size_t>(i)] = f;
    }
    return true;
}

bool all_zero(const std::vector<float>& v) {
    for (float x : v)
        if (x != 0.0f) return false;
    return true;
}
bool all_one(const std::vector<float>& v) {
    for (float x : v)
        if (x != 1.0f) return false;
    return true;
}

bool shape_is(const TensorInfo* t, std::initializer_list<uint64_t> dims) {
    if (!t) return false;
    if (t->shape.size() != dims.size()) return false;
    size_t i = 0;
    for (uint64_t d : dims)
        if (t->shape[i++] != d) return false;
    return true;
}

// One number out of a JSON object of the sidecar's `photon.calibration` (docs/photon-investigation.md §2.3):
// the key, a colon, and the number that follows.  Scanning is enough - the value is written by the sidecar's own
// writer, has no nesting, and the two keys this code reads are unique in it - and it keeps the reader free of a
// JSON dependency.  `true` when the key was found and parsed.
bool json_number(const std::string& json, const char* key, double& out) {
    const std::string needle = std::string("\"") + key + "\"";
    const size_t at = json.find(needle);
    if (at == std::string::npos) return false;
    size_t i = at + needle.size();
    while (i < json.size() && (json[i] == ' ' || json[i] == '\t' || json[i] == ':')) ++i;
    const size_t start = i;
    if (i < json.size() && (json[i] == '-' || json[i] == '+')) ++i;
    bool digits = false;
    while (i < json.size() && ((json[i] >= '0' && json[i] <= '9') || json[i] == '.' || json[i] == 'e' ||
                               json[i] == 'E' || ((json[i] == '-' || json[i] == '+') && digits))) {
        digits = digits || (json[i] >= '0' && json[i] <= '9');
        ++i;
    }
    if (!digits) return false;
    try {
        out = std::stod(json.substr(start, i - start));
    } catch (const std::exception&) {
        return false;
    }
    return true;
}

}  // namespace

/// The two architectures the published sidecars name themselves.  `photon_hiergen` is the format's own name;
/// `inkling2_photon` is what Kiyo1130/Inkling2-mini-unlock-PHOTON's `hierarchy.gguf` carries.  Nothing else is
/// relaxed by the second one: the settings and every tensor shape are checked the same way (owner, 2026-12-14).
const char* const SIDECAR_ARCHS[] = {"photon_hiergen", "inkling2_photon"};

bool sidecar_arch_ok(const GgufFile& g) {
    const std::string arch = meta_str(g, "general.architecture");
    for (const char* a : SIDECAR_ARCHS)
        if (arch == a) return true;
    return false;
}

std::string check_sidecar(const GgufFile& g, const SidecarTensors& want, std::string& err) {
    (void)want;   // the shapes of the real sidecar are the ones checked below; `want` is the caller's expectation
    if (!sidecar_arch_ok(g)) {
        err = "the sidecar is not general.architecture photon_hiergen or inkling2_photon (it is " +
              meta_str(g, "general.architecture") + ")";
        return err;
    }
    uint64_t chunk = 0, prefix = 0, rank = 0, tail = 0, steps = 0;
    if (!meta_u64(g, "photon.chunk_size", chunk) || chunk < 4 || chunk > 2048 || chunk % 4 != 0) {
        err = "photon.chunk_size must be 4..2048 and a multiple of 4";
        return err;
    }
    if (!meta_u64(g, "photon.prefix_tokens", prefix) || prefix < 2 || prefix > 32) { err = "photon.prefix_tokens must be 2..32"; return err; }
    if (!meta_u64(g, "photon.rank", rank) || rank < 1 || rank > 256) { err = "photon.rank must be 1..256"; return err; }
    if (!meta_u64(g, "photon.prompt_tail_tokens", tail) || tail >= chunk) { err = "photon.prompt_tail_tokens must be below chunk_size"; return err; }
    if (!meta_u64(g, "photon.training_steps", steps) || steps == 0) { err = "photon.training_steps must be above 0"; return err; }
    // the widths come from the tensors themselves, so a sidecar of another model is refused by name and shape
    const TensorInfo* cd = g.find("photon.chunk_down");
    const TensorInfo* cu = g.find("photon.chunk_up");
    const TensorInfo* kd = g.find("photon.converter_down");
    if (!cd || !cu || !kd) { err = "the sidecar is missing a projection tensor (chunk_down / chunk_up / converter_down)"; return err; }
    if (cd->shape.size() < 2 || cu->shape.size() < 2 || kd->shape.size() < 2) { err = "the projection tensors are not 2-D"; return err; }
    const uint64_t width = cu->shape[1];
    const uint64_t r = cu->shape[0];
    if (r != rank) { err = "photon.chunk_up has rank " + std::to_string(cu->shape[0]) + " but photon.rank is " + std::to_string(rank); return err; }
    if (cd->shape[0] != width * 4 || cd->shape[1] != rank) { err = "photon.chunk_down is not (width * 4, rank)"; return err; }
    if (kd->shape[0] != width || kd->shape[1] != rank) { err = "photon.converter_down is not (width, rank)"; return err; }
    const TensorInfo* kup = g.find("photon.converter_up");
    if (!shape_is(kup, {rank, width * prefix})) { err = "photon.converter_up is not (rank, width * prefix)"; return err; }
    const TensorInfo* gate = g.find("photon.converter_gate");
    const TensorInfo* bias = g.find("photon.converter_bias");
    if (!shape_is(gate, {width, prefix})) { err = "photon.converter_gate is not (width, prefix)"; return err; }
    if (!shape_is(bias, {width, prefix})) { err = "photon.converter_bias is not (width, prefix)"; return err; }
    const TensorInfo* rms = g.find("photon.embedding_rms");
    if (!shape_is(rms, {1})) { err = "photon.embedding_rms is not (1,)"; return err; }
    const TensorInfo* cw = g.find("photon.chunk_weights");
    if (!shape_is(cw, {chunk})) { err = "photon.chunk_weights is not (chunk_size,)"; return err; }
    if (const TensorInfo* sal = g.find("photon.salience"))
        if (!shape_is(sal, {width})) { err = "photon.salience is not (width,)"; return err; }
    if (const TensorInfo* md = g.find("photon.mtp_down")) {
        const TensorInfo* mu = g.find("photon.mtp_up");
        if (!shape_is(md, {width * 2, rank})) { err = "photon.mtp_down is not (2 * width, rank)"; return err; }
        if (!mu || mu->shape.size() != 2 || mu->shape[0] != rank) { err = "photon.mtp_up does not match photon.mtp_down"; return err; }
    }
    // every tensor of the sidecar is F32 (the format's rule, and the one the validator applies)
    for (const TensorInfo& t : g.tensors())
        if (t.type != 0) { err = "the sidecar tensor " + t.name + " is " + std::string(t.type_name()) + ", not F32"; return err; }
    return err;   // "" = good
}

bool read_calibration(const GgufFile& g, SidecarTensors& out) {
    out.calibration = meta_str(g, "photon.calibration");
    if (out.calibration.empty()) return false;   // no key: the fallbacks stay
    json_number(out.calibration, "pooling_slope", out.pooling_slope);
    json_number(out.calibration, "prefix_gain", out.prefix_gain);
    return true;
}

void read_sidecar(const GgufFile& g, SidecarTensors& out) {
    read_f32(g, "photon.chunk_weights", out.chunk_weights);
    read_f32(g, "photon.chunk_down", out.chunk_down);
    read_f32(g, "photon.chunk_up", out.chunk_up);
    read_f32(g, "photon.converter_down", out.converter_down);
    read_f32(g, "photon.converter_up", out.converter_up);
    read_f32(g, "photon.converter_gate", out.converter_gate);
    read_f32(g, "photon.converter_bias", out.converter_bias);
    read_f32(g, "photon.embedding_rms", out.embedding_rms);
    read_f32(g, "photon.salience", out.salience);
    read_f32(g, "photon.mtp_down", out.mtp_down);
    read_f32(g, "photon.mtp_up", out.mtp_up);
    uint64_t v = 0;
    if (meta_u64(g, "photon.chunk_size", v)) out.chunk = v;
    if (meta_u64(g, "photon.prefix_tokens", v)) out.prefix = v;
    if (meta_u64(g, "photon.rank", v)) out.rank = v;
    if (meta_u64(g, "photon.prompt_tail_tokens", v)) out.tail = v;
    if (meta_u64(g, "photon.training_steps", v)) out.training_steps = v;
    if (meta_u64(g, "photon.mtp_steps", v)) out.mtp_steps = v;
    if (meta_u64(g, "photon.mtp_rank", v)) out.mtp_rank = v;
    read_calibration(g, out);   // the JSON key first, then the flat keys of the C++-written sidecars
    double d = 0;
    if (meta_f64(g, "photon.pooling_slope", d)) out.pooling_slope = d;
    if (meta_f64(g, "photon.prefix_gain", d)) out.prefix_gain = d;
    if (const TensorInfo* cu = g.find("photon.chunk_up")) out.width = cu->shape.size() > 1 ? cu->shape[1] : 0;
    out.weights_are_zero = all_zero(out.chunk_down) && all_zero(out.chunk_up) && all_zero(out.converter_down) &&
                            all_zero(out.converter_up) && all_zero(out.converter_bias) && all_one(out.converter_gate);
}

// The one start-up line of a PHOTON run.  Two shapes, and the only difference between them is whether the hierarchy
// runs: until it does (Phases B and later) the line says the sidecar is loaded and NOT applied, so a run never
// reports PHOTON as if it were doing something it is not; from the commit where it runs, `photon_hierarchy_applied()`
// turns true and the second shape takes over.  `want` is a sidecar that passed `check_sidecar`; `chunk` / `prefix` are
// the numbers the hierarchy would run with (the container's hierarchy block, which the sidecar agrees with).
std::string photon_start_line(const SidecarTensors& want, uint64_t chunk, uint64_t prefix) {
    // The figures are the container's hierarchy block, falling back to the sidecar's own, and the sidecar's width
    // and rank - the geometry the hierarchy reads.  No number is printed that neither file carries.
    const uint64_t ch = chunk ? chunk : want.chunk;
    const uint64_t pr = prefix ? prefix : want.prefix;
    const char* const which =
        want.weights_are_zero ? "the published zero weights (identity path)" : "trained weights";
    if (photon_hierarchy_applied())
        return "PHOTON: on / chunk " + std::to_string(ch) + " / sidecar width " + std::to_string(want.width) +
               " rank " + std::to_string(want.rank) + " (" + which + ")";
    return "PHOTON: sidecar loaded; hierarchy NOT applied yet (decoding runs as a plain GGUF) - chunk " +
           std::to_string(ch) + " prefix " + std::to_string(pr) + ", sidecar width " +
           std::to_string(want.width) + " rank " + std::to_string(want.rank) + " (" + which + ")";
}

std::string sidecar_report(const GgufFile& g) {
    std::string s;
    const char* const keys[] = {"general.architecture", "photon.chunk_size", "photon.prefix_tokens", "photon.rank",
                                "photon.prompt_tail_tokens", "photon.training_steps", "photon.source_sha256"};
    for (const char* k : keys) {
        const MetaValue* v = g.get(k);
        if (!v) continue;
        s += std::string(k) + " = ";
        if (v->type == MetaType::STRING) s += v->s;
        else s += std::to_string(v->u);
        s += "\n";
    }
    return s;
}

}  // namespace strata::photon