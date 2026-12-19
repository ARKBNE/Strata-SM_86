// engine/src/ling32/ling32_engram.h - a frozen suffix-to-logit correction memory ("Engramer", Summer110622/Engramer
// ver.0.02), loaded from a `.safetensors` file the Python side produced and applied just before sampling.
//
// This is the Ling-3.2-Air (ling32) counterpart of engine/src/inkling2/ink_engram.h and engine/src/qwen35/q36_engram.h - the SAME algorithm,
// copied rather than shared, so this file can be read and maintained without touching the two already-shipped
// integrations (ink_engram.h / ink_serve.h, merged 2026-12-19; q36_engram.h / q36_engine.cu, merged 2026-12-19). If
// the copies ever drift, that is visible as a diff between the files; there is deliberately no third "common" header
// making the sharing implicit, because that would have meant moving both shipped headers out of their model folders
// and re-touching their already-verified CMake registrations and #include paths for no behavioural gain.
//
// What this is NOT: no training, no backpropagation, no gradient of any kind happens here or anywhere in this
// engine. The Python side (outside this repository, tools/engram/ in this repo for auto-generated facts) fits an
// L1-regularized multinomial logistic model per token suffix on a CPU and writes the result as four flat tensors
// into one `.safetensors` file. This header does three things with that file and nothing else:
//   1. read the four tensors (`contexts` I32, `offsets` I64, `tokens` I32, `weights` F32) with the existing
//      strata::image safetensors reader (safetensors_lite.hpp) - that reader is dtype-agnostic already: it reads a
//      named tensor's raw bytes between two file offsets and this header treats them as int32/int64 instead of
//      float, exactly as ink_engram.h and q36_engram.h do;
//   2. rebuild the suffix -> row index the Python side built (`EngramAdapter._index`, a dict keyed by a right-padded,
//      variable-length tuple of token ids), as a `std::unordered_map` keyed by the exact (non-padded) suffix;
//   3. at inference, given a request's token history, find the longest suffix match (longest order first, falling
//      off to shorter ones, exactly as `EngramAdapter._match` does in Python) and add `strength * weight` onto the
//      matching candidate tokens' logits, leaving every other logit untouched.
//
// A request whose history matches nothing gets `apply()` as a no-op: the vector lookup misses, the function returns
// immediately, and the logits buffer is bit-for-bit what it would have been without this file ever existing. That is
// the engine-wide rule this repository follows for every optional feature, and it holds here for the same reason:
// `--engram` is an opt-in flag, read once at start, and every run without it (the absent flag, or a request that
// simply never matches a stored suffix) is byte-identical to a build that never linked this header.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "../image/vae/safetensors_lite.hpp"

namespace strata { namespace ling32 {

// A suffix key: the exact token ids, most-recent token LAST (the same order `EngramAdapter._match` slices
// `ids[-order:]` in). Hashed and compared as a plain vector, because the file supplies no bound on `max_order`
// small enough to justify a fixed-size key (the format allows any positive int32).
struct EngramKey {
    std::vector<int32_t> ids;
    bool operator==(const EngramKey& o) const noexcept { return ids == o.ids; }
};
struct EngramKeyHash {
    size_t operator()(const EngramKey& k) const noexcept {
        // FNV-1a over the raw int32 bytes: good enough for a lookup table of a few hundred thousand short keys,
        // and it needs no extra header. Order matters (it does to the model too), so no commutative mixing.
        size_t h = 1469598103934665603ull;
        for (int32_t v : k.ids) {
            uint32_t u = static_cast<uint32_t>(v);
            for (int b = 0; b < 4; ++b) {
                h ^= (u >> (b * 8)) & 0xFFu;
                h *= 1099511628211ull;
            }
        }
        return h;
    }
};

// One row of the memory: the half-open slice [off, off+n) into `tokens_`/`weights_` for the suffix that maps here.
struct EngramRow {
    uint32_t off = 0, n = 0;
};

// Loaded once at start (`--engram <path>`), read-only for the life of the process, shared by every request: the
// memory has no per-conversation state, because a suffix match depends only on the last few token ids, which the
// serve loop's `tok` already carries for the resident request regardless of this feature.
class EngramMemory {
public:
    // Opens `path`, returns "" on success or the reason it refused. `expect_vocab_size` is the engine's own
    // `f.cfg().V` (the model's total vocabulary size): a memory fit against a different tokenizer is refused here
    // rather than silently adding corrections to the wrong token ids (the Python side's own `_check_tokenizer` does
    // the same check before a `.generate()` call; this is that same guard on the engine side, since nothing here
    // re-derives a vocab hash).
    static std::string load(const std::string& path, int64_t expect_vocab_size, EngramMemory& out) {
        strata::image::StFile file;
        std::string err = strata::image::st_read_header(path, file);
        if (!err.empty()) return "engram: " + err;

        const strata::image::StTensor* t_ctx = find(file, "contexts");
        const strata::image::StTensor* t_off = find(file, "offsets");
        const strata::image::StTensor* t_tok = find(file, "tokens");
        const strata::image::StTensor* t_wgt = find(file, "weights");
        if (!t_ctx || !t_off || !t_tok || !t_wgt)
            return "engram: missing one of contexts/offsets/tokens/weights in " + path;
        if (t_ctx->dtype != "I32" || t_tok->dtype != "I32")
            return "engram: contexts/tokens must be I32, got " + t_ctx->dtype + "/" + t_tok->dtype;
        if (t_off->dtype != "I64") return "engram: offsets must be I64, got " + t_off->dtype;
        if (t_wgt->dtype != "F32") return "engram: weights must be F32, got " + t_wgt->dtype;
        if (t_ctx->shape.size() != 2) return "engram: contexts must be 2-D [rows, max_order]";
        const int64_t rows = t_ctx->shape[0];
        const int64_t max_order = t_ctx->shape[1];
        if (rows < 0 || max_order <= 0) return "engram: implausible contexts shape";
        if (t_off->shape.size() != 1 || t_off->shape[0] != rows + 1)
            return "engram: offsets must be 1-D of length rows+1";

        std::vector<unsigned char> raw_ctx, raw_off, raw_tok, raw_wgt;
        if (!ok(strata::image::st_read_tensor(path, file, *t_ctx, raw_ctx), err)) return "engram: " + err;
        if (!ok(strata::image::st_read_tensor(path, file, *t_off, raw_off), err)) return "engram: " + err;
        if (!ok(strata::image::st_read_tensor(path, file, *t_tok, raw_tok), err)) return "engram: " + err;
        if (!ok(strata::image::st_read_tensor(path, file, *t_wgt, raw_wgt), err)) return "engram: " + err;

        const size_t n_tok = raw_tok.size() / sizeof(int32_t);
        if (raw_wgt.size() / sizeof(float) != n_tok)
            return "engram: tokens/weights length mismatch";
        if (raw_ctx.size() != static_cast<size_t>(rows) * static_cast<size_t>(max_order) * sizeof(int32_t))
            return "engram: contexts byte size does not match its own shape";

        std::vector<int32_t> contexts(rows * max_order);
        std::memcpy(contexts.data(), raw_ctx.data(), raw_ctx.size());
        std::vector<int64_t> offsets(static_cast<size_t>(rows) + 1);
        std::memcpy(offsets.data(), raw_off.data(), raw_off.size());
        if (offsets[0] != 0) return "engram: offsets[0] must be 0";
        for (int64_t r = 0; r < rows; ++r)
            if (offsets[r + 1] < offsets[r] || offsets[r + 1] > static_cast<int64_t>(n_tok))
                return "engram: offsets not sorted or out of range at row " + std::to_string(r);

        out.max_order_ = static_cast<int>(max_order);
        out.tokens_.resize(n_tok);
        std::memcpy(out.tokens_.data(), raw_tok.data(), raw_tok.size());
        out.weights_.resize(n_tok);
        std::memcpy(out.weights_.data(), raw_wgt.data(), raw_wgt.size());
        out.vocab_size_ = expect_vocab_size;

        // A padded row reads as [-1, -1, ..., tok_a, tok_b]; the real key is everything after the last -1 (the
        // Python side writes it the same way in `EngramAdapter.save_pretrained`, right-padded with -1).
        out.index_.clear();
        out.index_.reserve(static_cast<size_t>(rows));
        out.min_order_ = max_order;
        for (int64_t r = 0; r < rows; ++r) {
            const int32_t* row = contexts.data() + r * max_order;
            int64_t pad = 0;
            while (pad < max_order && row[pad] == -1) ++pad;
            const int64_t order = max_order - pad;
            if (order <= 0) return "engram: empty context at row " + std::to_string(r);
            for (int64_t k = pad; k < max_order; ++k) {
                if (row[k] < 0 || (expect_vocab_size > 0 && row[k] >= expect_vocab_size))
                    return "engram: out-of-range token id in contexts at row " + std::to_string(r);
            }
            EngramKey key;
            key.ids.assign(row + pad, row + max_order);
            if (out.index_.count(key)) return "engram: duplicate context at row " + std::to_string(r);
            EngramRow er;
            er.off = static_cast<uint32_t>(offsets[r]);
            er.n = static_cast<uint32_t>(offsets[r + 1] - offsets[r]);
            out.index_.emplace(std::move(key), er);
            out.min_order_ = std::min<int64_t>(out.min_order_, order);
        }
        // `weights`/`tokens` carry no min_order; a lookup only ever builds a key as long as the SHORTEST stored
        // context (`min_order_`), so a longer context, if the format ever stored one shorter than it looks, cannot
        // be reached by `_match()` below - matching the Python reader's own "min_order <= max_order" invariant.
        return "";
    }

    bool empty() const noexcept { return index_.empty(); }

    // Add `strength * weight` onto `logits[token]` for every token this request's history's longest matching suffix
    // corrects. `hist` is the full generated-so-far token sequence (prompt + generated), most-recent last, exactly
    // as `tok` already is in ling32_serve.hpp - no copy, no re-tokenization. A miss touches nothing.
    void apply(const std::vector<int32_t>& hist, float* logits, int V, float strength) const {
        if (index_.empty() || strength == 0.0f) return;
        const EngramRow* row = match(hist);
        if (row == nullptr) return;
        for (uint32_t k = 0; k < row->n; ++k) {
            const int32_t tok = tokens_[row->off + k];
            if (tok >= 0 && tok < V) logits[tok] += strength * weights_[row->off + k];
        }
    }

private:
    static const strata::image::StTensor* find(const strata::image::StFile& f, const char* name) {
        auto it = f.tensors.find(name);
        return it == f.tensors.end() ? nullptr : &it->second;
    }
    static bool ok(const std::string& e, std::string& err) { err = e; return e.empty(); }

    // The same fallback `EngramAdapter._match` does: longest order first (capped at `max_order_`), stepping down
    // to `min_order_`, first hit wins. `hist` shorter than an order it would try simply yields no key that long.
    const EngramRow* match(const std::vector<int32_t>& hist) const {
        const int64_t avail = static_cast<int64_t>(hist.size());
        for (int64_t order = std::min<int64_t>(max_order_, avail); order >= min_order_; --order) {
            EngramKey key;
            key.ids.assign(hist.end() - order, hist.end());
            auto it = index_.find(key);
            if (it != index_.end()) return &it->second;
        }
        return nullptr;
    }

    int64_t max_order_ = 0, min_order_ = 0;
    int64_t vocab_size_ = 0;
    std::vector<int32_t> tokens_;
    std::vector<float> weights_;
    std::unordered_map<EngramKey, EngramRow, EngramKeyHash> index_;
};

}}  // namespace strata::ling32
