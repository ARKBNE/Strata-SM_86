// engine/tests/core/ink_shortconv_rollover_test.cpp - how far each of the three readings of `SlotShortConvState`
// takes a continuation away from the reference's, across a chunk rollover
// (docs/photon-context-hook.md §6.4 item 4, owner 2026-12-16).  CPU only, no GPU, no model, no container, and ONE
// translation unit of the engine (`inking2_loop.cpp`), so the step measured is the step the backend runs and not a
// copy of it.
//
// The question.  A chunk rollover drops the K/V of the chunk that ended - `SlotKvPages::discard_after()`, which
// moves `seq_len` and returns the position the next token is written at - and the reference loses nothing else,
// because in a llama.cpp graph the recurrent state lives inside `llama_memory` and `llama_memory_seq_rm` covers it
// (`build/photon-ref/convert_unlock.cpp` 788-794).  `SlotShortConvState` is the one figure with no counterpart: a
// 3-lag history addressed by RUN ORDER and not by position (`ink_batch.h` 757-796), so the third lag of the chunk
// that ended is mixed into the next token's K and V by `shortconv4_step_f32` (`inkling2_loop.cpp` 151-179).  Three
// readings are possible and they are not equivalent:
//
//   1. **leave** - what `kv.discard_after()` alone does today (`ink_cpu_backend.cpp` 537-557): the history keeps the
//      rows of the tokens the model no longer has.
//   2. **reset** - `sconv.reset()`, the counterpart of the reference's own `local.reset()` branch
//      (`hiergen_model.h` 661-664, `llama_memory_clear`): a cold history at the position the sequence restarts at.
//   3. **snapshot at keep** - restore the history as of position `keep - 1`, the only one that matches a TRUNCATED
//      memory.  The tree already carries the mechanism: `snapshot_slot()` / `rollback_slot()`
//      (`ink_cpu_backend.cpp` 401-430) copy `sconv` per step and restore it by `keep_len - snap_seq_len`.
//
// The reference the owner named is **the state you get by re-processing the surviving prefix after the drop**: the
// session keeps `[0, keep)` and the new chunk's rows are attached from that position on (`convert_unlock.cpp`
// 788-794, `Session::attach()` 918-924), so the history the model should continue from is the one the last three
// positions of the prefix left behind - a history a cold slot produces by reading those three positions alone.
//
// What the test measures, per option: run the same token sequence over the same four channels, drop `[keep, reach)`,
// continue for `kAfter` positions, and compare each step's own output - the `out` of `shortconv4_step_f32`, which is
// what reaches `store_swa` / `store_global` and then the attention - with the reference's.  `rel_l2` is the distance
// this work's documents use elsewhere (`compare_f32`, `engine/src/photon/photon_hiergen.cpp` 307-325) and `max_abs`
// is the largest single channel.  Every figure is also printed for the first position and for the last, because the
// three readings disagree MOST on the first step after the drop and agree again once three positions have run.
//
// What a `forward_batch()` would add is not measurable here and is said rather than faked: a hidden row and a logits
// row need `trunk_f32_` and a model file, and the real state is 48 visits wide.  The channels below stand in for the
// four call sites of `ink_cpu_backend.cpp` - 733 (K), 746 (V), 847 (post-attention `o_proj`) and 1097 (post-MLP
// `moe_out`) - at the model's own widths, with a `dynamic_taps` on the two K/V ones because those are the global
// visits that get one.  The order of the three is a measurement; the claim that a hidden / logits figure would carry
// the same order is inference, and the docs label it as such.
#include "ink_batch.h"
#include <strata/inkling2/inkling2_loop.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace ink2;
using strata::inkling2::shortconv4_step_f32;

namespace {
int g_fail = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++g_fail; }
}

// ---- The geometry ------------------------------------------------------------------------------
// `kChunk` is the published sidecar's own chunk and `kKeep` the position the sequence restarts at, which is the
// figure `forward_batch()`'s call site computes as `seq_len - chunk` (`ink_cpu_backend.cpp` 538).  `kAfter` is the
// continuation each option runs past the drop; three positions is where a 4-tap conv stops reading a dropped row at
// all, and 24 is long enough for the two cold readings to be told apart from one another.
constexpr int kChunk = 512;
constexpr int kKeep = 640;
constexpr int kAfter = 24;
constexpr int kReach = kKeep + kChunk;   // 1152 - the same run `ink_photon_adapter_test` item 11 drops

// ---- One channel: one of the four call sites, at the model's own width -------------------------
struct Channel {
    const char* name;
    size_t C;        // the conv's width: `kv_dim` 1024 for K / V, `hidden` 2304 for the two post-layer convs
    size_t n_heads;  // the dynamic taps' head count; 0 is "no dynamic taps", which is the post-layer case
    bool dynamic;    // whether the step gets a `dynamic_taps` [n_heads, 4]
    bool is_k;       // K and V share one state vector in the pool and the test keeps them apart by name
};
const std::vector<Channel> kChannels = {
    {"K   kv_dim 1024, n_kv 8, dynamic taps", 1024, 8, true, true},
    {"V   kv_dim 1024, n_kv 8, dynamic taps", 1024, 8, true, false},
    {"attn hidden 2304, no taps", 2304, 0, false, false},
    {"mlp  hidden 2304, no taps", 2304, 0, false, false},
};

// The tap weights: deterministic and NOT zero.  A zero `static_w` makes every output 0 and would let a wrong history
// pass as a right one - the same reason the adapter test's sidecar carries a real chain and not only the published
// file's zeros.  Index 0 is lag 3 (t-3) and index 3 is lag 0 (t), `inkling2_loop.cpp` 160.
static void taps_of(const Channel& ch, std::vector<float>& w) {
    w.assign(ch.C * 4, 0.0f);
    for (size_t c = 0; c < ch.C; ++c)
        for (size_t lag = 0; lag < 4; ++lag)
            w[c * 4 + lag] = static_cast<float>(0.21 + 0.013 * static_cast<double>((c * 7 + lag * 29) % 53));
}
static void dyn_of(const Channel& ch, std::vector<float>& d) {
    d.assign(ch.n_heads * 4, 0.0f);
    for (size_t h = 0; h < ch.n_heads; ++h)
        for (size_t lag = 0; lag < 4; ++lag)
            d[h * 4 + lag] = static_cast<float>(0.07 + 0.011 * static_cast<double>((h * 5 + lag * 13) % 31));
}

// The row one position feeds the step, the way `forward_batch()` projects a token into `k_raw` / `v_raw` / `o_proj` /
// `moe_out`: a function of the position AND of the channel, so a history of the wrong positions shows up in the
// output and is not merely possible.
static void row_of(const Channel& ch, int pos, std::vector<float>& x) {
    x.assign(ch.C, 0.0f);
    for (size_t c = 0; c < ch.C; ++c) {
        const double a = static_cast<double>((pos * 31 + c * 7 + (ch.is_k ? 0 : 3)) % 101) * 0.01;
        const double b = static_cast<double>((pos * 13 + (ch.dynamic ? 5 : 11)) % 17) * 0.003;
        x[c] = static_cast<float>(0.5 + a + b);
    }
}

// ---- The state of ONE channel -----------------------------------------------------------------
// `SlotShortConvState` is [n_visits][3 x C] per vector and the backend indexes a visit with `+ visit * 3 * C`
// (`ink_cpu_backend.cpp` 730-731, 845, 1095).  The four call sites are four independent 1-D convs, so a channel runs
// on one `SlotShortConvState` of its own: the visit is not part of what is measured - the three readings differ
// inside ONE visit's history and not between visits - and one state per channel keeps the snapshot ring's copy of a
// step small enough to run 1152 positions of four channels without filling the machine.
struct OneState {
    SlotShortConvState sconv;
    size_t C = 0;
    void init(const Channel& ch) {
        C = ch.C;
        sconv.init(1, static_cast<int>(ch.C), static_cast<int>(ch.C));   // `nv * 3 * C` in every vector
    }
    uint16_t* hist() { return sconv.k_hist.data(); }
    size_t bytes() const { return sconv.bytes(); }
};

// ---- The run ---------------------------------------------------------------------------------
struct Outcome {
    std::vector<std::vector<float>> outs;   // the step's own output, one row per position after the drop
    size_t snapshots = 0;                   // how many whole states option 3 had to hold (the price, printed)
};

// Run `from .. to` over one channel, writing the state back in BF16 exactly as the backend does
// (`load_3lag` -> `shortconv4_step_f32` -> `store_3lag`, `ink_cpu_backend.cpp` 732-736).  `keep_each` is option 3's
// snapshot ring: one copy of the whole state after every position, which is what `snapshot_slot()` does per step.
static Outcome run_span(const Channel& ch, const std::vector<float>& w, const std::vector<float>& dyn, OneState& st,
                        int from, int to, std::vector<OneState>* keep_each) {
    Outcome o;
    std::vector<float> x(ch.C), h(3 * ch.C), out(ch.C);
    uint16_t* row = st.hist();
    for (int pos = from; pos < to; ++pos) {
        row_of(ch, pos, x);
        SlotShortConvState::load_3lag(row, h.data(), static_cast<int>(ch.C));
        shortconv4_step_f32(x.data(), w.data(), ch.dynamic ? dyn.data() : nullptr, ch.C, ch.n_heads, h.data(),
                            out.data());
        SlotShortConvState::store_3lag(h.data(), row, static_cast<int>(ch.C));
        if (keep_each != nullptr) keep_each->push_back(st);
        if (pos >= kKeep) o.outs.push_back(out);
    }
    o.snapshots = keep_each != nullptr ? keep_each->size() : 0;
    return o;
}

// Two runs of the same continuation, in the two figures this work reports.
static void rel_l2(const std::vector<float>& got, const std::vector<float>& want, double& l2, double& mx) {
    double num = 0.0, den = 0.0;
    mx = 0.0;
    for (size_t i = 0; i < got.size() && i < want.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
        num += d * d;
        den += static_cast<double>(want[i]) * static_cast<double>(want[i]);
        mx = std::max(mx, std::fabs(d));
    }
    l2 = den > 0.0 ? std::sqrt(num / den) : (num > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
}
}  // namespace

int main() {
    std::printf("ink_shortconv_rollover_test - the three readings of `SlotShortConvState` at a chunk rollover\n");
    std::printf("  run %d positions, keep %d, continue %d; the reference re-processes the prefix after the drop\n",
                kReach, kKeep, kAfter);
    std::fflush(stdout);

    for (const Channel& ch : kChannels) {
        std::vector<float> w, dyn;
        taps_of(ch, w);
        dyn_of(ch, dyn);
        std::printf("  --- %s ---\n", ch.name);

        // The reference: a cold slot that reads the last three positions of the surviving prefix and then continues
        // for `kAfter`.  Those three positions are exactly the history the step at `kKeep` has to read.
        OneState ref;
        ref.init(ch);
        Outcome r = run_span(ch, w, dyn, ref, kKeep - 3, kKeep + kAfter, nullptr);
        check(r.outs.size() == static_cast<size_t>(kAfter), "the reference continues for `kAfter` positions");
        check(!r.outs.empty() && std::isfinite(r.outs[0][0]), "and its first step is a finite number");

        for (int option = 1; option <= 3; ++option) {
            const char* label = option == 1 ? "leave" : (option == 2 ? "reset" : "snapshot at keep");
            OneState st;
            st.init(ch);
            std::vector<OneState> snaps;
            Outcome o = run_span(ch, w, dyn, st, 0, kReach, option == 3 ? &snaps : nullptr);

            switch (option) {
                case 1: break;                       // leave: the history keeps the dropped chunk's own rows
                case 2: st.sconv.reset(); break;     // the reference's `local.reset()` branch
                default:
                    check(snaps.size() >= static_cast<size_t>(kKeep),
                          "option 3 has a snapshot at every kept position");
                    st = snaps[static_cast<size_t>(kKeep) - 1];   // the state as of position `keep - 1`
                    break;
            }

            OneState after;
            after.init(ch);
            after.sconv = st.sconv;
            Outcome a = run_span(ch, w, dyn, after, kKeep, kKeep + kAfter, nullptr);

            check(a.outs.size() == r.outs.size(), "the continuation and the reference cover the same positions");

            // The figure over the whole continuation, and the same figure for the FIRST step - which is where the
            // three readings differ most, because that is the step whose history the drop touched.
            double l2 = 0.0, mx = 0.0, l2_0 = 0.0, mx_0 = 0.0;
            for (size_t i = 0; i < a.outs.size() && i < r.outs.size(); ++i) {
                double one = 0.0, onemx = 0.0;
                rel_l2(a.outs[i], r.outs[i], one, onemx);
                l2 += one;
                mx = std::max(mx, onemx);
                if (i == 0) { l2_0 = one; mx_0 = onemx; }
            }
            l2 = a.outs.empty() ? 0.0 : l2 / static_cast<double>(a.outs.size());
            std::printf("  %s  rel_l2 mean %.3e max %.3e  (first step %.3e / %.3e)\n", label, l2, mx, l2_0, mx_0);
            std::fflush(stdout);
        }
    }

    // The price of the third reading, and the two facts that make it a price and not a new number to discover:
    // `snapshot_slot()` already copies the whole state per step (`ink_cpu_backend.cpp` 401-411) and the slot's own
    // budget already counts it once (`estimate_slot_bytes()`, `ink_batch.h` 177-190, `sconv_bytes`).  What option 3
    // would add is the RING, nine of them, which is what `sconv_snaps` already is.
    {
        OneState st;
        st.init(kChannels[2]);
        const size_t one = st.bytes();
        const SlotMemBudget b = estimate_slot_bytes(131072, KvDtype::FP16, false);
        std::printf("  the state: one channel %zu B; the slot budget prices the four at %zu B; a ring of 9 is %zu B\n",
                    one, b.sconv_bytes, 9 * b.sconv_bytes);
        // One state of one channel holds `4 * 3 * C` BF16 values: `init(nv, kvd, hid)` sizes k_hist / v_hist at
        // `nv * 3 * kvd` and attn / mlp at `nv * 3 * hid`, and this test gives all four the channel's own width.
        check(one == 4u * 3u * st.C * sizeof(uint16_t), "one channel's state is four 3-lag rows of its own width");
        check(b.sconv_bytes == 48u * 3u * (1024u + 1024u + 2304u + 2304u) * 2u,
              "the slot budget's figure is 48 visits of the model's own four widths");
    }

    if (g_fail == 0) std::printf("ink_shortconv_rollover_test: all checks passed (0 failed)\n");
    else            std::printf("ink_shortconv_rollover_test: %d failed\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}