// src/photon/photon_hiergen.cpp - see include/strata/photon/photon_hiergen.hpp
//
// The steps are the ones docs/photon-investigation.md §2.2-§2.3 names, in the order `hiergen()` of
// engine/tests/photon/photon_hiergen_ref.py runs them, and that file is the reference this one is checked against
// (Step B0, condition C of docs/photon-acceptance.md: rel_l2 <= 1e-5, max_abs <= 1e-4).  Nothing was copied from
// the licensed `hiergen_model.h` of `kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver`; the constants of §2.3 are what
// both reproduce.
//
// Every arithmetic step is done in double and rounded to float on the way out - the reference's own convention
// (`DT = float64` for the truth, `FT = float32` for the stored values) - which is what makes a float32 engine path
// agree with it inside the tolerance.  The order of a sum is the order the reference adds in, because that is the
// part a different order shows up in.
#include "strata/photon/photon_hiergen.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace strata::photon {
namespace {

/// The sum of the squares of `n` floats, added in order, in double.  A running double accumulator is what the
/// reference does (its arrays are `float64`); pairwise summation would move the last bits for no reason.
double sum_sq(const float* p, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(p[i]) * static_cast<double>(p[i]);
    return s;
}
double sum_sq(const double* p, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += p[i] * p[i];
    return s;
}

double rms_of(const float* p, size_t n) { return n ? std::sqrt(sum_sq(p, n) / static_cast<double>(n)) : 0.0; }
double rms_of(const std::vector<float>& v) { return rms_of(v.data(), v.size()); }
double rms_of(const std::vector<double>& v) {
    return v.empty() ? 0.0 : std::sqrt(sum_sq(v.data(), v.size()) / static_cast<double>(v.size()));
}

/// softmax over `n` values, the entries the `keep` mask leaves out at 0 - `-inf` in the reference, which is the
/// same once the maximum is subtracted.  The maximum is taken over the kept entries only, so a chunk with nothing
/// kept gives a uniform 1/n instead of a NaN.
void softmax_masked(const float* scores, const char* keep, size_t n, std::vector<float>& out) {
    out.assign(n, 0.0f);
    // `-inf` in the reference is `scores` here, and an entry that is not kept is `-inf`: `exp(-inf - top)` is 0,
    // which is the reference's own zero for a padded row, and the sum is taken over all `n` entries.
    double top = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) top = std::max(top, static_cast<double>(scores[i]));
    std::vector<double> e(n, 0.0);
    double total = 0.0;
    for (size_t i = 0; i < n; ++i) {
        e[i] = keep[i] ? std::exp(static_cast<double>(scores[i]) - top) : 0.0;
        total += e[i];
    }
    if (!(total > 0.0)) return;
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(e[i] / total);
}

/// rmsnorm over one row of `width` values, eps 1e-6 - the reference's own default.
void rmsnorm(const double* x, size_t width, std::vector<float>& out) {
    const double denom = std::sqrt(sum_sq(x, width) / static_cast<double>(width) + 1e-6);
    out.assign(width, 0.0f);
    for (size_t i = 0; i < width; ++i) out[i] = static_cast<float>(x[i] / denom);
}

/// `y[i][j] = sum_r x[i][r] * w[r][j]`, `x` (m, k) and `w` (k, n) row-major, accumulated in double, stored as float.
void matmul(const float* x, size_t m, const float* w, size_t k, size_t n, std::vector<float>& y) {
    y.assign(m * n, 0.0f);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double s = 0.0;
            for (size_t r = 0; r < k; ++r) s += static_cast<double>(x[i * k + r]) * static_cast<double>(w[r * n + j]);
            y[i * n + j] = static_cast<float>(s);
        }
    }
}

}  // namespace

/// The number of pools a chunk is cut into, from the sidecar's own tensor shapes: `chunk_down` is
/// (width * groups, rank) in every published sidecar (docs/photon-investigation.md §2.2), which is the number
/// `hiergen()` takes as its `groups` and checks.  0 when the shapes do not say.
uint64_t sidecar_groups(const SidecarTensors& sc) {
    if (sc.chunk_down.empty() || sc.rank == 0 || sc.width == 0) return 0;
    const size_t per_pool = static_cast<size_t>(sc.rank) * static_cast<size_t>(sc.width);
    if (per_pool == 0 || sc.chunk_down.size() % per_pool != 0) return 0;
    return static_cast<uint64_t>(sc.chunk_down.size() / per_pool);
}

/// The engine's hidden size against the sidecar's `width`.  Both numbers appear in the refusal, because the person
/// reading it has to know which of the two the sidecar was trained at.  A 0 on either side is left to `hiergen()`:
/// a sidecar with no geometry has its own message, and an engine that has no width yet is not a mismatch.
std::string check_width(uint64_t engine_width, uint64_t sidecar_width) {
    if (engine_width == 0 || sidecar_width == 0) return "";
    if (engine_width == sidecar_width) return "";
    return "the hierarchy's sidecar is width " + std::to_string(sidecar_width) + " and this engine's hidden size is " +
           std::to_string(engine_width) + ": the sidecar was trained at another width, so its tensors do not line up with the engine's embedding rows";
}

/// The root mean square of `n` values - the figure the reference's `summary` reports over every intermediate.
/// Public so a test can recompute it over a vector it holds.
double rms_of_public(const float* p, size_t n) { return rms_of(p, n); }
double rms_of_public(const std::vector<float>& v) { return rms_of(v); }

std::string hiergen(const SidecarTensors& sc, uint64_t groups, const uint64_t* tokens, size_t n_tokens,
                    const float* rows, size_t rows_per_token, uint64_t topk, HiergenOut& out) {
    out = HiergenOut();
    if (sc.chunk == 0 || sc.prefix == 0 || sc.rank == 0 || sc.width == 0)
        return "the sidecar carries no geometry (width " + std::to_string(sc.width) + ", rank " +
               std::to_string(sc.rank) + ", chunk " + std::to_string(sc.chunk) + ", prefix " +
               std::to_string(sc.prefix) + ")";
    if (rows_per_token != sc.width)
        return "the embeddings are " + std::to_string(rows_per_token) + " wide, the sidecar's width is " +
               std::to_string(sc.width);
    if (groups == 0) return "the number of pools has to be above 0";
    if (sc.chunk % groups != 0)
        return "chunk " + std::to_string(sc.chunk) + " does not divide into " + std::to_string(groups) +
               " pools: group_size = chunk / groups has to be a whole number";

    const size_t width = static_cast<size_t>(sc.width), rank = static_cast<size_t>(sc.rank);
    const size_t chunk = static_cast<size_t>(sc.chunk), prefix = static_cast<size_t>(sc.prefix);
    const size_t groups_n = static_cast<size_t>(groups);
    const size_t group_size = chunk / groups_n;
    const size_t wide_n = groups_n * width;
    const size_t n = n_tokens;
    const size_t tail = static_cast<size_t>(std::min<uint64_t>(sc.tail, n_tokens));
    const size_t body = n - tail;
    const double slope = sc.pooling_slope;

    out.tail_tokens.assign(tokens + (n - tail), tokens + n);
    out.embeddings_rows = n;
    out.embeddings.assign(n * width, 0.0f);
    if (rows) std::copy(rows, rows + n * width, out.embeddings.begin());

    // The number of pools the sidecar was trained with, read from `chunk_down`'s own shape: it is (width * 4,
    // rank) in every published sidecar and the arithmetic lays the group planes side by side, so a `groups` that
    // is not that number is a mistake the caller has to hear about, not a shape that quietly multiplies.
    const uint64_t pools = sidecar_groups(sc);
    if (pools != groups_n)
        return "photon.chunk_down is (width * " + std::to_string(pools) + ", rank), so this sidecar pools a chunk " +
               std::to_string(pools) + " times, and `groups` is " + std::to_string(groups_n);
    out.groups = pools;

    // 2. the chunks.  The number of chunks comes from the body's length (`n_chunks = ceil(body / chunk)`,
    // `hiergen` line 244) but the rows are sliced out of the WHOLE embedding (`rows = emb[lo:lo + chunk]`, line
    // 250), so a chunk that reaches past the body reads the tail's own tokens and a chunk that reaches past the
    // prompt is zero padded up to `chunk` rows.  320 tokens with tail 16 and chunk 64 give five chunks of 64 rows,
    // the last of them rows 256..319; 48 tokens with tail 2 and chunk 8 give six chunks, the last of them rows
    // 40..47 padded to 8.
    const size_t n_chunks = (body + chunk - 1) / chunk;
    out.chunk_count = n_chunks;
    for (size_t c = 0; c < n_chunks; ++c) {
        const size_t lo = c * chunk;
        // The rows the slice really holds: everything the prompt has, capped by `chunk`.  `n - tail` is the body;
        // `n` is where a slice that runs past it stops being real data.
        const size_t real = std::min<size_t>(chunk, (n > lo) ? n - lo : 0);
        ChunkSummary cs;
        cs.first_token = static_cast<int>(tokens[lo]);
        cs.n_tokens = real;
        cs.group_size = group_size;
        cs.pooled.assign(wide_n, 0.0f);
        cs.down.assign(rank, 0.0f);
        cs.up.assign(width, 0.0f);
        cs.scores.assign(chunk, 0.0f);
        cs.weights.assign(chunk, 0.0f);

        // The chunk's rows, zero padded to `chunk` rows.  A buffer of its own keeps the padding out of the
        // caller's rows and lets every step below read exactly what the reference reads.
        std::vector<float> padded(chunk * width, 0.0f);
        std::copy(out.embeddings.begin() + lo * width, out.embeddings.begin() + (lo + real) * width,
                  padded.begin());

        // (a) the group means: `group_size = chunk / groups` consecutive rows averaged (2.2).
        for (size_t gp = 0; gp < groups_n; ++gp) {
            const size_t base = gp * group_size * width;
            for (size_t w = 0; w < width; ++w) {
                double s = 0.0;
                for (size_t r = 0; r < group_size; ++r) s += static_cast<double>(padded[base + r * width + w]);
                cs.pooled[gp * width + w] = static_cast<float>(s / static_cast<double>(group_size));
            }
        }
        // (b) the score of every token of the chunk: the log of its own mean embedding against its own weight,
        //     scaled by `pooling_slope` (2.3).  `chunk_weights` is one weight per token, not per component.
        // `keep` covers every row of the slice the reference took (`concatenate([ones(n_rows), zeros(chunk -
        // n_rows)])` over the rows BEFORE the padding), so a chunk that reaches past the body keeps those rows too
        // and only the zero padding stays out.
        std::vector<char> keep(chunk, 0);
        for (size_t i = 0; i < chunk; ++i) keep[i] = (i < real) ? 1 : 0;
        // The reference takes the log of the SQUARES elementwise and averages them
        // (`np.log(np.maximum(rows ** 2, 1e-12)).mean(axis=1)`), not the log of one mean square: over the
        // uniform embedding table the two differ by more than the tolerance.
        for (size_t i = 0; i < chunk; ++i) {
            const float* row = padded.data() + i * width;
            double s = 0.0;
            for (size_t x = 0; x < width; ++x) s += std::log(std::max(double(row[x]) * double(row[x]), 1e-12));
            const double logv = s / static_cast<double>(width);
            cs.scores[i] = static_cast<float>((logv - static_cast<double>(sc.chunk_weights[i])) * slope);
        }
        // The reference pools only the kept scores (`softmax(np.where(keep, scores, -inf))`): a short last chunk
        // puts its whole distribution on its real rows and the padded ones at 0, which is why `weights_sum` is 1
        // for every chunk and `topk` names real rows.
        softmax_masked(cs.scores.data(), keep.data(), chunk, cs.weights);
        for (float w : cs.weights) cs.weights_sum += static_cast<double>(w);
        // The token indices of this chunk by weight, most first.  `argsort(-p)[:topk]` of the reference: a sort of
        // the negated weights, which puts equal weights in index order as numpy's stable sort does.
        {
            std::vector<size_t> order(chunk);
            for (size_t i = 0; i < chunk; ++i) order[i] = i;
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (cs.weights[a] != cs.weights[b]) return cs.weights[a] > cs.weights[b];
                return a < b;
            });
            const size_t take = static_cast<size_t>(std::min<uint64_t>(topk, chunk));
            for (size_t i = 0; i < take; ++i) cs.topk.push_back(static_cast<int>(order[i]));
        }

        // (c) the two projections of the chunk's latents.  The group means are `width` wide and the first
        //     projection wants `width * groups`, so the planes are laid side by side - which is why `chunk_down`
        //     is (width * 4, rank) and not (width, rank) (2.2, 2.3).
        std::vector<float> down_f, up_f;
        matmul(cs.pooled.data(), 1, sc.chunk_down.data(), wide_n, rank, down_f);
        matmul(down_f.data(), 1, sc.chunk_up.data(), rank, width, up_f);
        cs.down.swap(down_f);
        cs.up.swap(up_f);

        // (d) the chunk's latents: the pooled rows, mixed by the chunk's own weights.  The reference sums the
        //     float64 rows against the float32 weights (`(rows.astype(DT) * p[0][:, None]).sum(axis=0)`), then
        //     keeps the float32 value (`lat.astype(FT)`) - so the float32 number is produced here too, and the
        //     double one only for the rms the reference reports.
        std::vector<double> lat(width, 0.0);
        std::vector<float> lat32(width, 0.0f);
        for (size_t i = 0; i < chunk; ++i) {
            const float* row = padded.data() + i * width;
            const double w = static_cast<double>(cs.weights[i]);
            if (w == 0.0) continue;
            for (size_t x = 0; x < width; ++x) lat[x] += static_cast<double>(row[x]) * w;
        }
        for (size_t x = 0; x < width; ++x) {
            lat32[x] = static_cast<float>(lat[x]);
            // `out.lat64` is filled, not reserved: the reference's `lat_rms` of the summary is over every chunk's
            // latents stacked (`np.stack([a["lat"] …]) ** 2`), and a vector that stays empty reports 0.
            out.lat64.push_back(lat[x]);
        }
        out.lat32.insert(out.lat32.end(), lat32.begin(), lat32.end());
        out.down32.insert(out.down32.end(), cs.down.begin(), cs.down.end());
        out.pooled32.insert(out.pooled32.end(), cs.pooled.begin(), cs.pooled.end());
        cs.pooled_rms = rms_of(cs.pooled);
        cs.lat_rms = rms_of(lat);
        out.chunks.push_back(std::move(cs));
    }
    if (out.chunks.empty()) return "";
    out.up32.assign(out.chunks.back().up.begin(), out.chunks.back().up.end());

    // 4. the context encoder.  Every chunk's latents go down to the rank and the rank back up to `width * prefix`,
    //    the gate and the bias are applied with `prefix_gain`, the result is scaled by the sidecar's own
    //    `embedding_rms`, RMS-normalised, and the first `prefix` values are the prefix the decode continues from.
    const size_t nch = out.chunks.size();
    std::vector<float> ctx_down, ctx_wide;
    matmul(out.lat32.data(), nch, sc.converter_down.data(), width, rank, ctx_down);
    matmul(ctx_down.data(), nch, sc.converter_up.data(), rank, width * prefix, ctx_wide);

    // The chunk axis is a batch axis: `wide.sum(axis=0)` of the reference adds one (width * prefix,) row of every
    // chunk into one row, so the sum below runs over `c` for each of the `width * prefix` entries.
    std::vector<double> wide(width * prefix, 0.0);
    for (size_t c = 0; c < nch; ++c)
        for (size_t i = 0; i < width * prefix; ++i)
            wide[i] += static_cast<double>(ctx_wide[c * width * prefix + i]);
    // `reshape(width, prefix)` of that C-order row puts element `w * prefix + p` at row `w`, column `p`, which is
    // what `converter_gate` and `converter_bias` are indexed by (`gate[w][p]`), so the flat index of element
    // `(w, p)` is `w * prefix + p`.  `sum(axis=1)` then adds the `prefix` columns of one row `w`.
    std::vector<float> gated(width * prefix, 0.0f);
    for (size_t w = 0; w < width; ++w)
        for (size_t p = 0; p < prefix; ++p) {
            const size_t flat = w * prefix + p;
            const double gain = static_cast<double>(sc.converter_gate[flat]) * sc.prefix_gain;
            gated[flat] = static_cast<float>(wide[flat] * gain + static_cast<double>(sc.converter_bias[flat]));
        }
    // `ctx.sum(axis=1) / embedding_rms` - one context value per prompt - then rmsnorm.
    std::vector<double> ctx(width, 0.0);
    const double rms = static_cast<double>(sc.embedding_rms.empty() ? 1.0f : sc.embedding_rms[0]);
    for (size_t w = 0; w < width; ++w) {
        double s = 0.0;
        for (size_t p = 0; p < prefix; ++p) s += static_cast<double>(gated[w * prefix + p]);
        ctx[w] = s / rms;
    }
    std::vector<float> normed;
    rmsnorm(ctx.data(), width, normed);
    // The normalised row is kept as it is: the reference's `summary["ctx"]` is that row cut to the prefix and its
    // `ctx_rms` is the root mean square of the same cut, so both are reported over one array.
    out.ctx_norm = normed;
    const size_t take = std::min(prefix, normed.size());
    out.ctx.assign(normed.begin(), normed.begin() + take);

    // The five rms figures of the reference's `summary`, each over the values it is over: `pooled` is stacked over
    // the chunks and squared over every element (`np.stack([...]) ** 2).mean()`), `lat` in double, `down` in
    // float32, `up` the last chunk's, and `ctx` the prefix after the normalisation.
    out.pooled_rms = rms_of(out.pooled32);
    out.down_rms = rms_of(out.down32);
    out.up_rms = rms_of(out.up32);
    out.lat_rms = rms_of(out.lat64);
    out.ctx_rms = rms_of(out.ctx_norm);
    return "";
}

Comparison compare_f32(const std::vector<float>& got, const std::vector<float>& want, double rel_l2_limit,
                       double max_abs_limit) {
    Comparison c;
    c.n = got.size();
    if (got.size() != want.size()) return c;
    double diff2 = 0.0, want2 = 0.0, maxd = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
        diff2 += d * d;
        want2 += static_cast<double>(want[i]) * static_cast<double>(want[i]);
        maxd = std::max(maxd, std::fabs(d));
    }
    const double denom = std::sqrt(want2);
    const double rel = denom > 0.0 ? std::sqrt(diff2) / denom : std::sqrt(diff2);
    c.ok = rel <= rel_l2_limit && maxd <= max_abs_limit;
    c.rel_l2 = rel;
    c.max_abs = maxd;
    return c;
}

}  // namespace strata::photon