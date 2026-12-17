// engine/tests/core/ink_photon_session_test.cpp - the host arithmetic of ink_photon_session.h against the reference.
//
// The reference is kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver `runtime/src/hiergen_model.h` (copy in
// `_tmp_audit/upstream/`).  Its `summarize()` / `condition()` / `multiply()` / `normalize()` are transcribed below as
// `ref::` functions, line for line and with the reference's own types, and NOT through `photon_hiergen_ref.py`, which
// carries the older reading of this tree.  The sidecar is random and non-zero (the published one is all zeros and
// would let two wrong chains agree).
//
// Checks:
//   1. summarize() of a full chunk and of a short chunk equals the reference's.
//   2. condition() is prefix x width, and equals the reference's.
//   3. condition() is NOT the old reading: summing its 16 columns into one row and cutting to 16 values is a
//      different number (the shape alone differs: 16 x 2304 against 16).
//   4. PhotonSession: the prompt split and the rollover cadence follow hiergen() (265-277, 338-368).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "ink_photon_session.h"

using strata::photon::SidecarTensors;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    std::fflush(stdout);
    if (!ok) ++g_fail;
}

// ---- the reference, transcribed (hiergen_model.h 79-153) ----
namespace ref {
static std::vector<float> multiply(const std::vector<float>& matrix, const std::vector<float>& input) {
    std::vector<float> output(matrix.size() / input.size());
    for (size_t i = 0; i < output.size(); ++i) {
        float acc = 0.0f;
        for (size_t k = 0; k < input.size(); ++k) acc = acc + input[k] * matrix[i * input.size() + k];
        output[i] = acc;
    }
    return output;
}
static float rms(const std::vector<float>& values) {
    double squares = 0;
    for (float value : values) squares += double(value) * value;
    return static_cast<float>(std::sqrt(squares / values.size()));
}
static std::vector<float> normalize(std::vector<float> row, float scale) {
    const float factor = scale / std::max(rms(row), 1.0e-6f);
    for (float& value : row) value *= factor;
    return row;
}
struct H {
    int width, rank, chunk, prefix;
    float scale;
    static constexpr int groups = 4;
    std::vector<float> chunk_weights, chunk_down, chunk_up, salience;
    std::vector<float> converter_down, converter_up, converter_gate, converter_bias;
    std::vector<float> summarize(const std::vector<std::vector<float>>& rows_in, int count) const {
        const int pad = chunk - count;
        const int group_size = chunk / groups;
        std::vector<float> pooled(groups * width, 0.0f);
        std::vector<std::vector<float>> rows;
        std::vector<float> logits;
        for (int i = 0; i < count; ++i) {
            rows.push_back(rows_in[i]);
            const auto& row = rows.back();
            float* group = pooled.data() + ((pad + i) / group_size) * width;
            for (int j = 0; j < width; ++j) group[j] += row[j] / group_size;
            float dot = 0.0f;
            if (!salience.empty())
                for (int j = 0; j < width; ++j) dot = dot + salience[j] * row[j];
            const float score = salience.empty() ? 0.0f : dot / (scale * std::sqrt(static_cast<float>(width)));
            logits.push_back(std::log(std::max(chunk_weights[pad + i], 1.0e-20f)) + score);
        }
        const float maximum = *std::max_element(logits.begin(), logits.end());
        std::vector<float> mean(width, 0.0f);
        float sum = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float weight = std::exp(logits[i] - maximum);
            sum += weight;
            for (int j = 0; j < width; ++j) mean[j] += rows[i][j] * weight;
        }
        const auto delta = multiply(chunk_up, multiply(chunk_down, pooled));
        for (int i = 0; i < width; ++i) mean[i] = mean[i] / sum + delta[i];
        return normalize(std::move(mean), scale);
    }
    std::vector<std::vector<float>> condition(std::vector<float> parent) const {
        parent = normalize(std::move(parent), 1.0f);
        const auto expanded = multiply(converter_up, multiply(converter_down, parent));
        std::vector<std::vector<float>> rows(prefix, std::vector<float>(width));
        for (int i = 0; i < prefix; ++i)
            for (int j = 0; j < width; ++j) {
                const int k = i * width + j;
                rows[i][j] = scale * (parent[j] * converter_gate[k] + expanded[k] + converter_bias[k]);
            }
        return rows;
    }
};
}  // namespace ref

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 1e30;
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - b[i];
        num += d * d;
        den += double(b[i]) * b[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

int main() {
    // A small geometry of the real shapes' kind: width 64, rank 8, chunk 32 (4 groups of 8), prefix 4, tail 8.
    const int W = 64, R = 8, C = 32, P = 4, T = 8;
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    auto fill = [&](size_t n) { std::vector<float> v(n); for (auto& x : v) x = nd(rng); return v; };

    SidecarTensors sc;
    sc.width = W; sc.rank = R; sc.chunk = C; sc.prefix = P; sc.tail = T;
    sc.chunk_weights.resize(C);
    { double s = 0; for (int i = 0; i < C; ++i) { sc.chunk_weights[i] = 0.5f + std::fabs(nd(rng)); s += sc.chunk_weights[i]; }
      for (auto& x : sc.chunk_weights) x = static_cast<float>(x / s); }
    sc.chunk_down = fill(size_t(4) * W * R);
    sc.chunk_up = fill(size_t(R) * W);
    sc.converter_down = fill(size_t(W) * R);
    sc.converter_up = fill(size_t(R) * P * W);
    sc.converter_gate = fill(size_t(W) * P);
    for (auto& x : sc.converter_gate) x += 1.0f;
    sc.converter_bias = fill(size_t(W) * P);
    sc.salience = fill(W);
    sc.embedding_rms = {0.9969f};

    ref::H r{W, R, C, P, sc.embedding_rms[0]};
    r.chunk_weights = sc.chunk_weights; r.chunk_down = sc.chunk_down; r.chunk_up = sc.chunk_up; r.salience = sc.salience;
    r.converter_down = sc.converter_down; r.converter_up = sc.converter_up;
    r.converter_gate = sc.converter_gate; r.converter_bias = sc.converter_bias;

    ink2::PhotonHierarchy h(sc);
    check(h.ready(), ("the random sidecar is complete: " + h.why()).c_str());

    std::normal_distribution<float> rowd(0.0f, 1.0f);
    std::vector<std::vector<float>> rows(C, std::vector<float>(W));
    std::vector<float> flat(size_t(C) * W);
    for (int i = 0; i < C; ++i) for (int j = 0; j < W; ++j) { rows[i][j] = rowd(rng); flat[size_t(i) * W + j] = rows[i][j]; }

    // 1. summarize: a full chunk and a short one (aligned to the chunk's end)
    for (int count : {C, 11}) {
        const auto got = h.summarize(flat.data(), count);
        const auto want = r.summarize(rows, count);
        const double d = rel_l2(got, want);
        std::printf("      summarize(count=%d): rel_l2 %.3e, rms %.6f vs %.6f\n", count, d, ref::rms(got), ref::rms(want));
        check(got.size() == size_t(W) && d < 1e-6, "summarize() equals the reference's");
    }

    // 2. condition
    const auto parent = h.summarize(flat.data(), C);
    const auto got = h.condition(parent);
    const auto want_rows = r.condition(parent);
    std::vector<float> want;
    for (const auto& row : want_rows) want.insert(want.end(), row.begin(), row.end());
    check(got.size() == size_t(P) * W, "condition() is prefix x width (16 x 2304 for the real model)");
    const double dc = rel_l2(got, want);
    std::printf("      condition: rel_l2 %.3e, row 0 [0..2] %.6f %.6f %.6f\n", dc, got[0], got[1], got[2]);
    check(dc < 1e-6, "condition() equals the reference's");

    // 3. not the old reading
    std::vector<float> old(P, 0.0f);
    for (int w = 0; w < P; ++w) for (int p = 0; p < P; ++p) old[w] += got[size_t(p) * W + w];
    check(old.size() != got.size(), "the old reading (one row of prefix values) has a different shape");

    // 4. the session's cadence
    ink2::PhotonSession s(h);
    auto embed = [&](const int32_t* toks, int n, float* out) {
        for (int i = 0; i < n; ++i) for (int j = 0; j < W; ++j) out[size_t(i) * W + j] = rows[toks[i] % C][j];
    };
    {
        std::vector<int32_t> prompt(5);   // shorter than a chunk: nothing archived
        for (int i = 0; i < 5; ++i) prompt[i] = i;
        const auto steps = s.plan_prefill(prompt, embed);
        check(s.coarse_len() == 0 && s.rollovers() == 0 && s.in_flight() == 5, "a prompt under one chunk archives nothing");
        check(steps.size() == 2 && steps[1].kind == ink2::PhotonStep::Kind::LocalTokens, "and is reset + its own tokens");
    }
    {
        const int n = 2 * C + 5;   // 69 tokens: tail 8, archive 61 = a short chunk of 29 + one of 32
        std::vector<int32_t> prompt(n);
        for (int i = 0; i < n; ++i) prompt[i] = i;
        const auto steps = s.plan_prefill(prompt, embed);
        check(s.coarse_len() == 2, "a prompt of 2 chunks + 5 archives 2 chunks (the first short)");
        check(s.in_flight() == T, "and keeps the tail of 8 as tokens");
        bool has_parent = false;
        for (const auto& st : steps) has_parent = has_parent || st.kind == ink2::PhotonStep::Kind::ApplyParent;
        check(has_parent, "and applies the parent once");
        check(s.local_len() == P + T, "the local slot holds prefix + tail");
        int rolled = 0, singles = 0;
        for (int k = 0; k < 3 * (C + T); ++k) {
            const auto st = s.on_token(1000 + k, embed);
            if (st.size() > 1) ++rolled; else ++singles;
        }
        check(rolled >= 2, "decode rolls over once per chunk + rolling tail");
        std::printf("      decode: %d rollovers, %d single steps, coarse %d, local %d\n", rolled, singles,
                    s.coarse_len(), s.local_len());
        check(s.local_len() <= P + C + T, "the local slot never grows past prefix + chunk + tail");
    }

    std::printf("%d failed\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
