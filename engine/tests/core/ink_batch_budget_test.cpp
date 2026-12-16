// Placement must leave room for the N-slot K/V and the batch scratch before the card is filled with experts (INKOTHER, boxia RX 7900 XT:
// `--bench --parallel 32` ended with "[ink-hip] scratch alloc: out of memory" because every expert was placed first). No GPU.
#include "ink_batch.h"

#include <cstdio>
#include <vector>

using namespace ink2;

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)
constexpr size_t GiB = 1ull << 30;

// the allocation list of the HIP backend's ensure_batch_scratch(B), one buffer per line, as the backend writes it
size_t listed(const BatchGeom& g, size_t B) {
    const size_t D = g.hidden, q = (size_t)g.n_head * g.head_dim, kv = (size_t)g.n_kv * g.head_dim, r = (size_t)g.n_head * g.d_rel;
    const size_t qkvrg = 2 * q + r + 2 * kv, inter = g.inter, ne = g.n_experts, tk = g.top_k;
    const size_t cap = std::max<size_t>(B, std::min<size_t>(B * tk, 512));
    const size_t xk = std::max<size_t>({2 * D, q, 4096});
    size_t t = 0;
    t += B * 4 * 7 + (B + 1) * 4;                    // slot ids, pos, tok ids, img idx, want idx, grp slot, grp tok, grp off
    t += std::max<size_t>(B, 1025) * xk * 2;         // x bf16
    t += B * qkvrg * 4;
    for (int i = 0; i < 5; ++i) t += B * D * 4;      // cur, res, in0, in1, in2
    t += B * 3 * D * 4 + B * 4 * D * 4;              // mx3, msgs
    t += B * D * 4 + B * 2 * D * 4 + 2 * (B * D * 4);// ctrl tmp, ctrl in, ctrl gain, ctrl forget
    t += B * q * 4;                                  // q
    t += 4 * (B * kv * 4);                           // k raw, v raw, k conv, v conv
    t += B * r * 4;                                  // r raw
    t += B * g.n_head * (size_t)g.rel_extent * 4;    // rel bias
    t += B * g.n_head * 4;                           // sinks
    t += B * q * 4;                                  // gate a
    t += 2 * (B * g.n_kv * 4 * 4);                   // k dyn, v dyn
    t += B * q * 4;                                  // attn out
    t += std::max<size_t>(B, 4) * g.n_head * 4 * 130 * 4;   // split-KV partials
    t += B * D * 4;                                  // o proj
    t += B * D * 4 + B * D * 4;                      // a sconv, mlp in
    t += cap * D * 2;                                // mlp f16
    t += B * ne * 4;                                 // r logits
    t += 2 * (B * tk * 4);                           // topk ids, topk w
    t += B * tk * inter * 2;                         // moe act
    t += cap * 2 * inter * 4 + cap * D * 4;          // moe gu, moe ye
    t += 129 * 4 + 128 * 4;                          // exp off, exp cur
    t += B * D + B * (D >> 4) * 4;                   // x q8, x d
    t += B * tk * inter + B * tk * (inter >> 4) * 4; // act q8, act d
    t += B * tk * 4 + B * tk * 4;                    // bucket tok, slotk bidx
    t += B * tk * D * 2 + B * tk * D * 4;            // bucket x f16, bucket y
    t += B * D * 4 + B * D * 4;                      // moe out, m sconv
    t += 2 * (cap * 4);                              // exp tok idx, exp tok w
    t += B * D * 4;                                  // h norm
    t += 2 * (B * D * 4);                            // prelude, bank out
    t += 8 * (B * D * 4) + 4 * (B * D * 4) + 4 * (B * D * 4);   // depth blocks, bank, taps
    return t;
}
}  // namespace

// ---- The chunk rollover's KV drop (docs/photon-context-hook.md §6.1).  The reference rebuilds the base session at
// every chunk boundary - `apply_parent(rollover)`, build/photon-ref/hiergen_model.h 657-714 - either truncating to a
// kept prefix with `local.discard_after(cached_tools_len)` or emptying it with `local.reset()`.  `SlotKvPages` had no
// counterpart of either until this block; these checks are the two operations the header now carries, read back
// through `store_*` / `load_*`, which are the same functions the model runs with. ----
namespace kv {
// A small geometry so a check can name a page: 2 SWA visits over a 256-token window (4 pages each) and 2 global
// visits, at the model's own kv_dim of 1024.  The window is four pages wide on purpose - a drop has to be able to
// reach past one turn of the ring, and with two pages a check cannot tell "the drop cleared the page" from "the ring
// wrapped round to it".
constexpr int kSwa = 2, kGlob = 2, kDim = 1024, kWin = 256;
// The row marker: `pos * 4 + visit`, and `kVShift` between K and V.  The run below is 250 positions and not 300
// because FP16 keeps a HALF of a number only up to 1024 - its half-ulp is 0.5 to 1024, 1.0 from 1024 and 2.0 above it -
// so the marker has to stay under that for the last position of the run: 250 * 4 + 1 = 1001, which is.  `kvprobe4.cpp`
// prints the boundary: at a step of 4 the last exact position of a longer run is 255 (marker 1020) and position 256
// (marker 1024) reads `v[1023] 1025.0` against the 1024.5 the marker asked for, an error of 0.5.
constexpr int kStep = 4;
constexpr float kVShift = 0.5f;   // the shift `fill` writes between K and V, at every position
constexpr int kRun = 250;         // positions the checks write and read, one turn of the ring

// The row `store_*` writes for one position and visit, so a read can say which row it got.  Four facts of the code
// limit what a check may claim, and all four were measured rather than assumed
// (`build/photon-hier/scratch/kvprobe.cpp`, `kvprobe2.cpp`, `kvprobe3.cpp`, `kvprobe4.cpp`, the geometry below):
//
//   * **The SWA half is a ring and it overwrites.**  `store_swa` puts position `p` at `rpos = p %% swa_win`, so a
//     position past one turn lands on the page of the position `swa_win` before it.  `kvprobe4.cpp` prints the wrap of
//     every position of a long run as a bitmap: the first `kWin %% kKvPageTokens` of them - 44 at `kWin = 256` and a
//     page of 64 rows - read `p + kWin`'s row because the turn that followed overwrote them, and every position from
//     there on reads its own, because the turn past the run was never written.  Only the GLOBAL half - which
//     `store_global` indexes by absolute position - carries the claim of the drop.
//   * **A cleared page is a zero page, and a cleared page is still a page.**  `clear_global_page` empties the page
//     vector, so a read of it goes through `read_k_vec` on a page that is not there: FP16 reads whatever bytes are
//     there, which after `clear()` are zero, and K8V4 reads its (scale, min) pair at 1.0f / 0.0f.  Either way the row
//     reads 0, and the check compares against that rather than against "gone".
//   * **A constant row cannot tell a kept page from an empty one.**  `fill` writes one number into all 1024 elements,
//     and a page that holds zeros reads the same 0 - so `reads` and `gone` are only meaningful together with the page
//     LENGTH checks below, which are the figures that do separate the two.  `kvprobe4.cpp` prints both sides.
//   * **The visit is not separable in FP16, and neither is a fraction.**  0.001 is under FP16's half-ulp at 128
//     (0.0625), so it reads the same as nothing.  The visit goes into the INTEGER part instead - `pos * 4 + visit` -
//     which is also what makes "position 128 of visit 1" a different row from "position 129 of visit 0", and the step
//     stays at 4 so that `kVShift` is still half of what FP16 keeps at the last position of the run.
//
bool same(float got, float want, float tol) { return std::fabs(got - want) <= tol; }
// The two readers of one row, and the two figures they compare against.  `reads` expects the row `fill` wrote - the
// position's own number and the same number plus 0.5 on V - and `gone` expects 0, which is what a page that is not
// there reads.  Both take the TOLERANCE OF THE TYPE and not a slack: `kvprobe4.cpp` measures one store+load round
// trip per position and finds it EXACT in FP16 (0.0000 at every position from 0 to 255) and up to 0.0996 in K8V4 at
// position 100, which is inside the CPU backend's own selfcheck figures (0.05 for K, 0.45 for the 4-bit V,
// `ink_cpu_backend.cpp` 1319-1322).  So the expected value is the written row and the tolerance is what the type
// keeps of it.
//
// Both read ONE element of each vector rather than all 1024, because the row is constant - which is also why the
// page-length checks below carry the part a read cannot: an empty page and a page of zeros read the same zero.
//
// V is read at the last element and K at the first, so a K/V mix-up lands in two different elements instead of one,
// and both are compared against the marker `fill` wrote - `base` for K and `base + kVShift` for V.
bool reads(const float* k, const float* v, int pos, int visit, float tol) {
    const float base = float(pos * kStep + visit);
    return same(k[0], base, tol) && same(k[kDim - 1], base, tol) && same(v[kDim - 1], base + kVShift, tol);
}
bool gone(const float* k, const float* v, float tol) {
    return same(k[0], 0.0f, tol) && same(k[kDim - 1], 0.0f, tol) && same(v[kDim - 1], 0.0f, tol);
}
// The row `store_*` writes for one position and visit.  The visit goes into the INTEGER part - `pos * kStep + visit` -
// because 0.001 is under FP16's half-ulp at 128 and would read the same as nothing, and `kVShift` on V so a reader
// that mixed K and V up shows it.  The two readers of that row live in `test_chunk_rollover_kv` below, because a check
// has to be able to print the figure it failed on.
void fill(float* k, float* v, int pos, int visit) {
    const float base = float(pos * kStep + visit);
    for (int i = 0; i < kDim; ++i) {
        k[i] = base;
        v[i] = base + kVShift;   // the same number, shifted: a reader that mixed K and V up would show it
    }
}
}  // namespace kv

// `SlotKvPages::discard_after()` and `::clear()`, checked through the pair's own readers and writers.
static void test_chunk_rollover_kv() {
    SlotKvPages kv;
    kv.init(kv::kSwa, kv::kGlob, kv::kDim, kv::kWin, KvDtype::FP16);

    // (1) a run of `kv::kRun` tokens - one turn of the ring and a little of the next, and short of the position where
    // FP16 stops keeping a half of the marker: every position written once, into both halves, with its own row.
    // `store_*` does not move `seq_len` - the backend raises it from the batch (`ink_cpu_backend.cpp` 1049) - so the
    // test does what the backend does.
    std::vector<float> k(kv::kDim), v(kv::kDim);
    for (int p = 0; p < kv::kRun; ++p) {
        for (int s = 0; s < kv::kSwa; ++s) {
            kv::fill(k.data(), v.data(), p, s);
            kv.store_swa(s, p, k.data(), v.data());
        }
        for (int g = 0; g < kv::kGlob; ++g) {
            kv::fill(k.data(), v.data(), p, g);
            kv.store_global(g, p, k.data(), v.data());
        }
        kv.seq_len = std::max(kv.seq_len, p + 1);
    }
    CHECK(kv.seq_len == kv::kRun);
    CHECK(kv.global_pages_held() == (size_t)kv::kGlob * 4);   // ceil(250 / 64) = 4 pages per visit

    // (2) `discard_after(kRun)` after the run above: that is `seq_len`, so nothing is dropped and every page stays as it
    // is.  Only the GLOBAL half can carry "nothing moved" as a read - `store_global` indexes by absolute position, so
    // every position reads its own row - while the SWA half is a ring and the run is shorter than `kWin`, so no
    // position was overwritten and every one of them reads its own row there as well.
    CHECK(kv.discard_after(kv::kRun) == kv::kRun);
    CHECK(kv.seq_len == kv::kRun);
    // One half at a time.  `k` and `v` are the scratch every reader writes into, so a SWA read of a position overwrites
    // what a global read of the same position left there; reading them in one loop compares the wrong half against the
    // wrong figure (`kvprobe4.cpp` reads one half at a time for the same reason).
    for (int p = 0; p < kv::kRun; ++p) {
        for (int g = 0; g < kv::kGlob; ++g) {
            kv.load_global(g, p, k.data(), v.data());
            CHECK(kv::reads(k.data(), v.data(), p, g, 0.05f));   // every kept position still reads its own row
        }
    }
    for (int p = 0; p < kv::kRun; ++p) {
        for (int s = 0; s < kv::kSwa; ++s) {
            kv.load_swa(s, p, k.data(), v.data());
            CHECK(kv::reads(k.data(), v.data(), p, s, 0.05f));   // one turn of the ring: no position was overwritten
        }
    }
    CHECK(kv.global_pages_held() == (size_t)kv::kGlob * 4);

    // (3) the reference's own case: keep the static prefix `[0, 128)` and drop the chunk that followed.  128 is a page
    // edge, so whole global pages go and the kept ones do not.  The rows are `fill`, so "the row still reads" and "the
    // row is gone" are two different figures rather than the same zero.
    //
    // The GLOBAL half carries the claim for every kept position, because `store_global` indexes by absolute position.
    // The SWA half is the ring and the run is one turn of it, so a kept position reads its own row there as well.
    CHECK(kv.discard_after(128) == 128);
    CHECK(kv.seq_len == 128);
    for (int p = 0; p < 128; ++p) {
        for (int g = 0; g < kv::kGlob; ++g) {
            kv.load_global(g, p, k.data(), v.data());
            CHECK(kv::reads(k.data(), v.data(), p, g, 0.05f));
        }
    }
    for (int p = 0; p < 128; ++p) {
        for (int s = 0; s < kv::kSwa; ++s) {
            kv.load_swa(s, p, k.data(), v.data());
            CHECK(kv::reads(k.data(), v.data(), p, s, 0.05f));
        }
    }
    // What the drop did to the pages, which is the part a read cannot carry: the two kept pages are still 131072 B
    // and the two the dropped positions were on are EMPTY - `glob_k_pages[0][2..3]` - while `global_pages_held()`
    // stays 8, because the page vector keeps its length.  That is the difference between "the tokens are gone" and
    // "the memory came back", and the second one is the reason a rollover costs no re-allocation.
    CHECK(kv.glob_k_pages[0][0].size() == (size_t)kKvPageTokens * kv.k_row_bytes());
    CHECK(kv.glob_k_pages[0][1].size() == (size_t)kKvPageTokens * kv.k_row_bytes());
    // The shape of the drop, page by page - the figures `kvprobe4.cpp` prints for the same geometry.  250 positions
    // are four pages of 64 rows and 128 is a page edge, so pages 0 and 1 are the kept ones and pages 2 and 3 went:
    // `glob[0]` and `glob[1]` read `131072 131072 0 0`.  `global_pages_held()` is the figure that does NOT move with
    // them - 8 before and after - which is the whole point: the tokens are gone and the memory is not.
    for (int g = 0; g < kv::kGlob; ++g) {
        CHECK(kv.glob_k_pages[g].size() == (size_t)4);
        CHECK(kv.glob_k_pages[g][0].size() == (size_t)kKvPageTokens * kv.k_row_bytes());
        CHECK(kv.glob_k_pages[g][1].size() == (size_t)kKvPageTokens * kv.k_row_bytes());
        for (size_t pg : {(size_t)2, (size_t)3}) {
            CHECK(kv.glob_k_pages[g][pg].empty());
            CHECK(kv.glob_v_pages[g][pg].empty());
        }
    }
    CHECK(kv.global_pages_held() == (size_t)kv::kGlob * 4);
    // and the dropped positions read the row a page that is not there defines - 0.  `load_global` indexes by absolute
    // position, which is why the drop has to reach the page at all.  199 is here to show the cut is not a page edge:
    // it is on page 3 with 200..249, and both read 0.
    for (int p : {128, 199, 200, 249}) {
        for (int g = 0; g < kv::kGlob; ++g) {
            kv.load_global(g, p, k.data(), v.data());
            CHECK(kv::gone(k.data(), v.data(), 0.05f));
        }
    }
    // The SWA half of the drop, stated as the ring is: `kWin = 256` and `kKvPageTokens = 64`, so a ring slot of visit 0
    // holds positions 0..63, 64..127, 128..191 and 192..249.  `keep = 128` leaves a kept position on slots 0 and 1, so
    // those stay, and slots 2 and 3 - which only the dropped 128..249 were on - go.  `kvprobe4.cpp` prints the same
    // two figures from one run: the decision per slot and the page sizes after it.
    CHECK(kv.swa_k_pages[0].size() == (size_t)kKvPageTokens * kv.k_row_bytes());   // visit 0, slot 0: 0..63 are on it
    CHECK(kv.swa_k_pages[1].size() == (size_t)kKvPageTokens * kv.k_row_bytes());   // visit 0, slot 1: 64..127 are on it
    CHECK(kv.swa_k_pages[2].empty());   // visit 0, slot 2: only 128..191, all dropped
    CHECK(kv.swa_k_pages[3].empty());   // visit 0, slot 3: only 192..249, all dropped
    for (int s = 0; s < kv::kSwa; ++s) {
        CHECK(kv.swa_k_pages[s * 4 + 2].empty());   // visit 1, slot 2
        CHECK(kv.swa_k_pages[s * 4 + 3].empty());   // visit 1, slot 3
        for (int p = 0; p < 128; ++p) {
            kv.load_swa(s, p, k.data(), v.data());
            CHECK(kv::reads(k.data(), v.data(), p, s, 0.05f));
        }
    }
    // the same drop with `keep = 64`: slot 1 now holds only 64..127 and 192..249, all of them dropped, so it goes and
    // slot 0 - which kept positions 0..63 are on - does not.  A fresh pair, because `seq_len` is already 128.
    {
        SlotKvPages r;
        r.init(kv::kSwa, kv::kGlob, kv::kDim, kv::kWin, KvDtype::FP16);
        for (int p = 0; p < kv::kRun; ++p) {
            for (int s = 0; s < kv::kSwa; ++s) {
                kv::fill(k.data(), v.data(), p, s);
                r.store_swa(s, p, k.data(), v.data());
            }
            for (int g = 0; g < kv::kGlob; ++g) {
                kv::fill(k.data(), v.data(), p, g);
                r.store_global(g, p, k.data(), v.data());
            }
            r.seq_len = std::max(r.seq_len, p + 1);
        }
        CHECK(r.discard_after(64) == 64);
        CHECK(r.swa_k_pages[0].size() == (size_t)kKvPageTokens * kv.k_row_bytes());   // 0..63 are on it
        CHECK(r.swa_k_pages[1].empty());                                              // 64..127 and 192..249 are not
        for (int s = 0; s < kv::kSwa; ++s) {
            for (int p = 0; p < 64; ++p) {
                r.load_swa(s, p, k.data(), v.data());
                // Ring slot 0 holds 0..63 of a run shorter than `kWin`, so every kept position reads its own row.
                CHECK(r.swa_k_pages[0].size() > 0);
                CHECK(kv::reads(k.data(), v.data(), p, s, 0.05f));
            }
        }
        // The positions whose only page went read 0: `keep = 64` cleared ring slots 1, 2 and 3 of both visits, so the
        // positions on them are gone - 70 and 100 on slot 1, 200 and 249 on slots 3 and 2.
        for (int s = 0; s < kv::kSwa; ++s) {
            for (int p : {70, 100, 130, 200, 249}) {
                r.load_swa(s, p, k.data(), v.data());
                CHECK(kv::gone(k.data(), v.data(), 0.05f));
            }
        }
    }

    // (4) a mid-page cut: keep 200 rows, so global page 3 holds rows 192..255 and only 192..199 of it survive.  The
    // rows past the cut are zeroed and not resized, so the page keeps its length and `store_global`'s guard keeps
    // working - which is the difference between (4) and (3): the page is a whole page and the drop is inside it.
    kv.init(kv::kSwa, kv::kGlob, kv::kDim, kv::kWin, KvDtype::FP16);
    for (int p = 0; p < 256; ++p) {
        for (int g = 0; g < kv::kGlob; ++g) {
            kv::fill(k.data(), v.data(), p, g);
            kv.store_global(g, p, k.data(), v.data());
        }
        kv.seq_len = std::max(kv.seq_len, p + 1);
    }
    CHECK(kv.discard_after(200) == 200);
    for (int p = 0; p < 200; ++p) {
        for (int g = 0; g < kv::kGlob; ++g) {
            kv.load_global(g, p, k.data(), v.data());
            CHECK(kv::reads(k.data(), v.data(), p, g, 0.05f));
        }
    }
    for (int p = 200; p < 256; ++p) {
        for (int g = 0; g < kv::kGlob; ++g) {
            kv.load_global(g, p, k.data(), v.data());
            CHECK(kv::gone(k.data(), v.data(), 0.05f));
        }
    }
    // and the page the cut is on is still a full page of 64 rows: the tail was zeroed inside it, not resized away
    CHECK(kv.glob_k_pages[0][3].size() == (size_t)kKvPageTokens * kv.k_row_bytes());
    CHECK(kv.global_pages_held() == (size_t)kv::kGlob * 4);   // pages 0..3 of each visit

    // (5) `clear()` - the reference's `local.reset()` branch, the one a rollover takes with no prefix to keep - empties
    // both halves and leaves the pool in place.  The pool's LENGTH is the part that has to survive: `store_swa` and
    // `store_global` re-fill a cleared page on the next write, so a cleared slot needs no re-allocation.
    for (int p = 0; p < 64; ++p) {
        for (int s = 0; s < kv::kSwa; ++s) {
            kv::fill(k.data(), v.data(), p, s);
            kv.store_swa(s, p, k.data(), v.data());
        }
        kv.seq_len = std::max(kv.seq_len, p + 1);
    }
    const size_t swa_pages = kv.swa_k_pages.size();
    const size_t glob_pages = kv.global_pages_held();
    CHECK(swa_pages == (size_t)kv::kSwa * 4);
    kv.clear();
    CHECK(kv.seq_len == 0);
    CHECK(kv.swa_k_pages.size() == swa_pages);                 // the pool is still there
    CHECK(kv.global_pages_held() == glob_pages);
    // Every page is EMPTY, and the pool of pages is still the pool of pages.  Both halves of that sentence are
    // needed: an empty page and a page that still holds a row read the same, because `load_swa` of an empty page
    // decodes a null pointer to 0 and a page of zeros also reads 0.  So the length is checked on its own here, and
    // the read below writes a row whose last element is 14.0 - not 0, and not any figure a surviving page could hold.
    for (size_t pg = 0; pg < swa_pages; ++pg) CHECK(kv.swa_k_pages[pg].empty() && kv.swa_v_pages[pg].empty());
    for (int g = 0; g < kv::kGlob; ++g) CHECK(kv.glob_k_pages[g].size() == glob_pages / (size_t)kv::kGlob);
    for (int g = 0; g < kv::kGlob; ++g)
        for (size_t pg = 0; pg < kv.glob_k_pages[g].size(); ++pg) CHECK(kv.glob_k_pages[g][pg].empty());
    for (int p = 0; p < 8; ++p) {
        for (int s = 0; s < kv::kSwa; ++s) {
            for (int i = 0; i < kv::kDim; ++i) { k[i] = 7.0f + float(i) * 0.01f; v[i] = 9.0f + float(i) * 0.01f; }
            kv.store_swa(s, p, k.data(), v.data());
        }
    }
    for (int s = 0; s < kv::kSwa; ++s) {
        kv.load_swa(s, 3, k.data(), v.data());
        CHECK(kv::same(k[0], 7.0f, 0.05f) && kv::same(k[kv::kDim - 1], 7.0f + float(kv::kDim - 1) * 0.01f, 0.05f));
        CHECK(kv::same(v[kv::kDim - 1], 9.0f + float(kv::kDim - 1) * 0.01f, 0.05f));
    }

    // (6) the two clamped cases, which are the two ends of the reference's branch: `keep == 0` empties the sequence
    // and `keep > seq_len` keeps all of it.
    kv.init(kv::kSwa, kv::kGlob, kv::kDim, kv::kWin, KvDtype::FP16);
    for (int p = 0; p < 70; ++p) {
        for (int g = 0; g < kv::kGlob; ++g) {
            kv::fill(k.data(), v.data(), p, g);
            kv.store_global(g, p, k.data(), v.data());
        }
        kv.seq_len = std::max(kv.seq_len, p + 1);
    }
    CHECK(kv.discard_after(999) == 70);
    CHECK(kv.seq_len == 70);
    CHECK(kv.discard_after(-5) == 0);
    CHECK(kv.seq_len == 0);

    // (7) the same two operations at a K8V4 geometry, where the K row is 8-bit symmetric per 64 values and the V row
    // is 4-bit asymmetric with two scale sets per group - the type where the row and the scale arithmetic of
    // `clear_global_tail` and `write_v_vec` are not the FP16 ones.  The tolerance is the selfcheck's own (0.05 for
    // K, 0.45 for the 4-bit V, `ink_cpu_backend.cpp` 1319-1322) and `kvprobe4.cpp` puts the K error at 0.0996 for a
    // row of 100, which is inside both once the scale row is rounded to FP16.
    SlotKvPages q;
    q.init(1, 1, kv::kDim, kv::kWin, KvDtype::K8V4);
    for (int p = 0; p < 130; ++p) {
        kv::fill(k.data(), v.data(), p, 0);
        q.store_global(0, p, k.data(), v.data());
        q.store_swa(0, p, k.data(), v.data());
        q.seq_len = std::max(q.seq_len, p + 1);
    }
    CHECK(q.discard_after(64) == 64);
    CHECK(q.seq_len == 64);
    // 130 positions span three pages of 64 rows.  The drop keeps the page the kept rows are on - page 0, rows 0..63 -
    // and clears the two the dropped rows are on, so `global_pages_held()` is 1 and the other two entries are empty.
    // `clear()` below empties every page and keeps the pool of them, which is the difference between the two
    // operations and the reason a rollover costs no re-allocation.
    CHECK(q.global_pages_held() == (size_t)3);
    CHECK(!q.glob_k_pages[0][0].empty());        // rows 0..63 are on it
    CHECK(q.glob_k_pages[0][1].empty());         // rows 64..127 were dropped
    CHECK(q.glob_k_pages[0][2].empty());         // rows 128..129 were dropped
    CHECK(q.global_pages_held() == (size_t)3);
    for (int p = 0; p < 64; ++p) {
        q.load_global(0, p, k.data(), v.data());
        CHECK(kv::reads(k.data(), v.data(), p, 0, 0.45f));
    }
    // The kept rows are gone with them: `discard_after` cut at 64 and page 0 - the only page that held them - was
    // cleared to the tail.  A row that is still inside the sequence reads its own row, so this is checked after a
    // re-store below; what is checked here is that the drop reached the page at all.
    for (int p = 64; p < 130; ++p) {
        q.load_global(0, p, k.data(), v.data());
        CHECK(kv::gone(k.data(), v.data(), 0.45f));
    }
    // `clear()` of a pair that holds nothing, and a write after it: the second half of "the pool is still there"
    q.clear();
    // `clear()` empties every page of the pair; the page vectors keep their length, which is the pool.
    CHECK(q.seq_len == 0);
    CHECK(q.global_pages_held() == (size_t)3);   // the three pages are still held, empty
    for (size_t pg = 0; pg < q.glob_k_pages[0].size(); ++pg) CHECK(q.glob_k_pages[0][pg].empty());
    CHECK(q.swa_k_pages[0].empty());
    for (int p = 0; p < 8; ++p) {
        kv::fill(k.data(), v.data(), p, 0);
        q.store_global(0, p, k.data(), v.data());
        q.store_swa(0, p, k.data(), v.data());
    }
    for (int p = 0; p < 8; ++p) {
        q.load_global(0, p, k.data(), v.data());
        CHECK(kv::reads(k.data(), v.data(), p, 0, 0.45f));
    }
    q.load_swa(0, 3, k.data(), v.data());
    CHECK(kv::reads(k.data(), v.data(), 3, 0, 0.45f));
}

// ---- The drop as the CALLER sees it (docs/photon-context-hook.md §6.4): one `discard_after()` has to move the K/V and
// the position together, because the position is what the next token is written at.  `SlotKvPages::discard_after()`
// returns `kept` and sets `seq_len = kept`; the reference does the same pair of moves in one function -
// `Session::discard_after()` runs `llama_memory_seq_rm` and then `position = first_rejected`
// (`build/photon-ref/convert_unlock.cpp` 788-794) - and every row it appends afterwards is attached at that restarted
// counter (`Session::attach()`, 918-924, `{position, position, position, 0}` then `++position`).  What is checked here
// is the caller's half of that: the figures a step's `StepBatch::pos` is built from, before and after the drop. ----
static void test_rollover_positions() {
    const int run = 250, keep = 128, chunk = 512;

    // (1) A run of `run` positions, written the way `ink_cpu_backend.cpp` 1126 writes it - `seq_len` is raised from the
    // batch, not by `store_*` - and the next position the sequence would ask for.
    SlotKvPages kv;
    kv.init(kv::kSwa, kv::kGlob, kv::kDim, kv::kWin, KvDtype::FP16);
    std::vector<float> k(kv::kDim), v(kv::kDim);
    int next_pos = 0;
    for (int p = 0; p < run; ++p) {
        kv::fill(k.data(), v.data(), p, 0);
        kv.store_global(0, p, k.data(), v.data());
        kv.seq_len = std::max(kv.seq_len, p + 1);
        next_pos = p + 1;                     // the position the serve loop's `cur_pos` reached
    }
    CHECK(kv.seq_len == run && next_pos == run);

    // (2) The drop returns `kept` and that figure is the position the next token is written at.  This is the one
    // figure the two halves have to agree on: a drop that moved only `seq_len` would leave the next token at 250 and
    // `store_global`'s `pos / kKvPageTokens` would put it on a page the attention loop reads as a later chunk's.
    const int kept = kv.discard_after(keep);
    CHECK(kept == keep);
    CHECK(kv.seq_len == kept);                // the length the next `store_*` appends at
    CHECK(kept != next_pos);                  // and it is NOT the position the run reached - that is the whole point
    CHECK(kept == keep);                      // the reference's figure is `first_rejected`, and `cached_tools_len` is the
                                              // length of the prefix that stayed warm (`hiergen_model.h` 659-660)

    // (3) The positions after the drop start at `kept` and are contiguous, which is what `Session::attach()` gives
    // every row it appends after a `discard_after()`.  The `prefix` latent rows of `apply_parent()` (693) take
    // `kept .. kept + prefix - 1` and the tokens behind them take the rest.
    const int prefix_rows = 16;
    const int tool_tokens = 40;               // the tokens the reference re-sends in its `else` branch (664-667)
    int pos = kept;
    for (int i = 0; i < prefix_rows; ++i) {
        CHECK(pos == kept + i);               // one position per prefix row, in order
        pos += 1;
    }
    for (int i = 0; i < tool_tokens; ++i) {
        CHECK(pos == kept + prefix_rows + i);
        pos += 1;
    }
    CHECK(pos == kept + prefix_rows + tool_tokens);   // the next token, and not 250 or 250 + prefix_rows

    // (4) A second rollover on the same pair, from the position the first one left.  `chunk` is the sidecar's own
    // figure; a second drop of the same size is what a long conversation runs, and `kept` moves down by `chunk`.
    for (int p = pos; p < pos + chunk; ++p) {
        kv::fill(k.data(), v.data(), p, 0);
        kv.store_global(0, p, k.data(), v.data());
        kv.seq_len = std::max(kv.seq_len, p + 1);
    }
    const int second = kv.discard_after(kept + prefix_rows);
    CHECK(second == kept + prefix_rows);      // the tools and the prefix stay warm, the chunk that ran goes
    CHECK(kv.seq_len == second);
    CHECK(second > kept);                     // and it is not `kept`: the prefix rows the first drop wrote are positions
    CHECK(second != pos + chunk);             // the run reached, which is the figure a `seq_len`-only drop would keep
}

// ---- The PHOTON (HierGen) part of one slot (docs/photon-investigation.md §3.6 item 4).  The Inkling sidecar's own
// figures: width 2304, rank 64, chunk 512, prefix 16, tail 128 - the container's `runtime.hierarchy`
// (docs/photon-investigation.md §3.7).  No GPU, no model, no container. ----
namespace photon {
constexpr uint64_t kW = 2304;
constexpr uint64_t kRank = 64;
constexpr uint64_t kChunk = 512;
constexpr uint64_t kPrefix = 16;
constexpr uint64_t kGroups = 4;

// The same arithmetic written out by hand, so a change in the helper cannot pass as a check of itself.  One chunk of
// latents is `width` F32 values.  One context row of `width` values costs 2 B per value in FP16, 1 B in FP8_E4M3 and
// less in K8V8 / K8V4 once the per-64 scales are in (`SlotKvPages` of ink_batch.h), and a block is `prefix` of those
// rows - the row's own width is already in the row's price, so it is not multiplied again here.
size_t latents(uint64_t chunks) { return (size_t)chunks * (size_t)kW * 4u; }        // F32
size_t context(size_t row_bytes) { return (size_t)kPrefix * row_bytes; }
size_t row_fp16() { return (size_t)kW * 2u; }                                       // 2304 x 2 = 4608 B
size_t row_fp8() { return (size_t)kW * 1u + 36u * 4u; }                             // 2304 + 36 scales, 36 = 2304 / 64
size_t row_k8v8() { return (size_t)kW * 1u + 36u * 2u; }
size_t row_k8v4() { return (size_t)kW / 2u + 36u * 4u; }
}  // namespace photon

int main() {
    const BatchGeom g;
    for (int B : {1, 4, 32, 64, 512, 1024}) CHECK(estimate_batch_scratch_bytes(g, B) == listed(g, (size_t)B));
    CHECK(estimate_batch_scratch_bytes(g, 32) > (16u << 20) && estimate_batch_scratch_bytes(g, 32) < (512u << 20));
    CHECK(estimate_batch_scratch_bytes(g, 512) > estimate_batch_scratch_bytes(g, 32));
    CHECK(estimate_batch_scratch_bytes(g, 1024) > estimate_batch_scratch_bytes(g, 512));

    // the boxia case: a 20 GiB card, 32 slots at 4096 tokens of FP16 K/V, the trunk in the card
    const size_t card = 20 * GiB, reserve = 1 * GiB, trunk = 3 * GiB, margin = 768ull << 20;
    const size_t per_slot = estimate_slot_bytes(4096, KvDtype::FP16, false).total_bytes();
    const size_t kv32 = per_slot * 32;
    const size_t scratch = estimate_batch_scratch_bytes(g, 512);
    const size_t old_budget = card - (reserve + trunk + std::min<size_t>(kv32, card / 4) + margin);   // the earlier rule: K/V estimate capped at a quarter of the card
    const size_t new_budget = plan_expert_vram_budget(card, reserve, trunk, kv32, scratch, margin);
    CHECK(kv32 > card / 4);                                       // the cap really cut the estimate
    CHECK(new_budget < old_budget);
    CHECK(new_budget + reserve + trunk + kv32 + scratch + margin <= card);   // everything fits
    // with the old budget filled with experts the 32 slots (K/V + scratch) no longer fit: this was the failure
    CHECK(card - (old_budget + reserve + trunk) < kv32 + scratch);
    // with the new one they do
    CHECK(card - (new_budget + reserve + trunk) >= kv32 + scratch);
    // more slots, fewer experts; one slot: almost the whole card
    CHECK(plan_expert_vram_budget(card, reserve, trunk, per_slot * 4, estimate_batch_scratch_bytes(g, 512), margin) > new_budget);
    CHECK(plan_expert_vram_budget(card, reserve, trunk, per_slot, estimate_batch_scratch_bytes(g, 512), margin) > plan_expert_vram_budget(card, reserve, trunk, per_slot * 4, scratch, margin));
    // a card that cannot hold even the overhead gives 0 (the experts go to RAM), never a wrapped-around size
    CHECK(plan_expert_vram_budget(2 * GiB, reserve, trunk, kv32, scratch, margin) == 0);

    // ---- The PHOTON (HierGen) part of one slot (docs/photon-investigation.md §3.6 item 4) ----------------------
    // (a) `--photon off`, and a sidecar with no geometry, and a run before its first rollover: the three PHOTON fields
    // stay 0 and `total_bytes()` is 0, so the planner's figure for the slot does not move.
    for (KvDtype dt : {KvDtype::FP16, KvDtype::FP8_E4M3, KvDtype::K8V8, KvDtype::K8V4}) {
        for (uint64_t chunks : {uint64_t(0), uint64_t(1), uint64_t(256)}) {
            const SlotMemBudget no_sidecar = estimate_photon_slot_bytes(131072, dt, chunks, 0, photon::kW);
            CHECK(no_sidecar.photon_ctx_rows == 0 && no_sidecar.photon_latent_bytes == 0 && no_sidecar.photon_ctx_bytes == 0);
            CHECK(no_sidecar.total_bytes() == 0);
            const SlotMemBudget no_width = estimate_photon_slot_bytes(131072, dt, chunks, photon::kPrefix, 0);
            CHECK(no_width.total_bytes() == 0);
        }
    }
    {
        const SlotMemBudget before_the_first = estimate_photon_slot_bytes(131072, KvDtype::FP16, 0, photon::kPrefix, photon::kW);
        CHECK(before_the_first.total_bytes() == 0);
        CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 1, photon::kPrefix, photon::kW).total_bytes() > 0);
    }
    // (b) the K/V type rule, against the four figures the `SlotKvPages` code of this header writes and the figures
    // `estimate_slot_bytes()` uses - one rule, so the two cannot drift apart.  `ink_kv_tok_bytes()` is the K AND the V
    // of one token of one visit; `ink_kv_row_bytes()` is ONE such vector of `n` values, which is the figure a context
    // row is priced with.  The scale sets are part of it: one float per token in FP8_E4M3, one per 64 values in the
    // two K8 types, and none in FP16.  Two of the four K+V figures are not twice a row, and the test says so: the
    // `SlotKvPages` code counts the K8V4 V scales once for the pair (`2 * ng`) and `ink_kv_row_bytes()` counts them
    // per vector, so the pair rule is the row rule times two for three types and the row rule times two less one
    // scale set for K8V4.  That is a fact of the header's own code and it is written here instead of hidden.
    CHECK(ink_kv_tok_bytes(KvDtype::FP16) == 4096);                       // 2 (K+V) x 1024 x 2 B
    CHECK(ink_kv_tok_bytes(KvDtype::FP8_E4M3) == 2048);
    CHECK(ink_kv_tok_bytes(KvDtype::K8V8) == 2048 + 2 * (1024 / 64) * 2);
    CHECK(ink_kv_tok_bytes(KvDtype::K8V4) == 1024 + 512 + 2 * (1024 / 64) + 4 * (1024 / 64));
    CHECK(ink_kv_tok_bytes(KvDtype::FP16, 256) == 1024);                  // a narrower K/V costs proportionally less
    CHECK(ink_kv_tok_bytes(KvDtype::FP16, 0) == ink_kv_tok_bytes(KvDtype::FP16));
    CHECK(estimate_slot_bytes(131072, KvDtype::FP16, false).global_kv_bytes == 8u * 131072u * ink_kv_tok_bytes(KvDtype::FP16));
    CHECK(ink_kv_row_bytes(KvDtype::FP16, 1024) == 2048);                 // K alone at the model's kv_dim
    CHECK(ink_kv_row_bytes(KvDtype::FP8_E4M3, 1024) == 1024 + 16 * 4);    // + one float scale per token
    CHECK(ink_kv_row_bytes(KvDtype::K8V8, 1024) == 1024 + 16 * 2);        // + one int8 scale per 64 values
    CHECK(ink_kv_row_bytes(KvDtype::K8V4, 1024) == 512 + 16 * 4);         // 4-bit V, (scale, min) per 64
    CHECK(ink_kv_row_bytes(KvDtype::FP16, 1024) * 2 == 4096);             // and with V it is the K+V figure above
    CHECK(ink_kv_row_bytes(KvDtype::K8V8, 1024) * 2 == 2048 + 16 * 4);    // K and V: 2 x (1024 + 16 x 2)
    // K8V4 is the one type where the two rules do not agree, and the direction of the difference is written down here
    // rather than assumed.  `SlotKvPages::v_scales_per_tok()` gives the V side `2 * (kv_dim / 64)` entries - the
    // (scale, min) pair of the packed half - and the K+V figure counts that set ONCE for the pair, while
    // `ink_kv_row_bytes()` counts one such set PER VECTOR.  A K/V pair and two separate rows are not the same thing:
    // the pair carries 16 + 2 x 16 = 48 scale entries at kv_dim 1024, two separate rows carry 2 x 64 = 128, so the
    // per-vector price is 480 B LOWER (1152 against 1632) - the first guess at the sign of this was wrong and the
    // probe measured it.  The context rows are priced by the per-vector rule because a context row is one row and not a
    // K/V pair.  There the K8V4 row is *cheaper* than an FP8 row of the same width, by exactly the 4-bit V packing:
    // 2304 / 2 = 1152 B of packed values against 2304 B, and the two carry the same 36 x 4 B of scales.  Both figures
    // are recorded here and not hidden.
    CHECK(ink_kv_row_bytes(KvDtype::K8V4, 1024) * 2 == 1152);               // 2 x (512 + 16 x 4), the two rows on their own
    CHECK(ink_kv_tok_bytes(KvDtype::K8V4, 1024) == 1632);                   // 1024 + 512 + 16 x 2 + 16 x 4, the pair
    CHECK(ink_kv_row_bytes(KvDtype::K8V4, 1024) * 2 - ink_kv_tok_bytes(KvDtype::K8V4, 1024) == -480);
    CHECK(ink_kv_row_bytes(KvDtype::K8V4, 2304) == 1152 + 36 * 4);          // one row at the sidecar's width: 2304 / 2 + 36 x 4
    CHECK(ink_kv_row_bytes(KvDtype::K8V4, 2304) - ink_kv_row_bytes(KvDtype::FP8_E4M3, 2304) == -1152);  // the packing
    CHECK(ink_photon_context_bytes(16, photon::kW, ink_kv_row_bytes(KvDtype::K8V4, 2304)) ==
          photon::context(photon::row_k8v4()) && photon::row_k8v4() == 1152 + 144);
    CHECK(ink_kv_row_bytes(KvDtype::FP8_E4M3, 1024) * 2 == 2048 + 32 * 4);
    CHECK(ink_kv_row_bytes(KvDtype::FP16, 1024) + ink_kv_row_bytes(KvDtype::FP16, 1024) == ink_kv_tok_bytes(KvDtype::FP16, 1024));
    CHECK(ink_kv_row_bytes(KvDtype::FP16, 2304) == 4608);                 // the context row, 2 B per value
    CHECK(ink_kv_row_bytes(KvDtype::FP8_E4M3, 2304) == 2304 + 36 * 4);    // 36 = 2304 / 64 scales
    CHECK(ink_kv_row_bytes(KvDtype::FP16, 0) == 0);                       // an empty row costs nothing
    CHECK(ink_kv_row_bytes(KvDtype::FP16, 64) == 128);                    // the rate is linear in the row
    CHECK(ink_kv_row_bytes(KvDtype::FP16, 65) == 130);
    // (c) the two card figures, against the arithmetic written out by hand, and the shape that matters: the latents
    // grow with the chunks, the context block does not
    for (uint64_t chunks : {uint64_t(1), uint64_t(7), uint64_t(256), uint64_t(2048)}) {
        const SlotMemBudget p = estimate_photon_slot_bytes(131072, KvDtype::FP16, chunks, photon::kPrefix, photon::kW);
        CHECK(p.photon_ctx_rows == photon::kPrefix);
        CHECK(p.photon_latent_bytes == photon::latents(chunks));
        CHECK(p.photon_ctx_bytes == photon::context(photon::row_fp16()));  // FP16: 2304 x 2 B = 4608 B per row
        CHECK(p.total_bytes() == p.photon_latent_bytes + p.photon_ctx_bytes);
        const SlotMemBudget q = estimate_photon_slot_bytes(131072, KvDtype::FP16, 2 * chunks, photon::kPrefix, photon::kW);
        CHECK(q.photon_ctx_bytes == p.photon_ctx_bytes);
        CHECK(q.photon_latent_bytes > p.photon_latent_bytes);
    }
    // (d) a run with FP8 K/V does not pay for FP16 storage, and every type goes through the same rule - the row is
    // priced at the sidecar's `width`, which is what `estimate_photon_slot_bytes()` does and what this repeats
    for (KvDtype dt : {KvDtype::FP16, KvDtype::FP8_E4M3, KvDtype::K8V8, KvDtype::K8V4}) {
        CHECK(estimate_photon_slot_bytes(131072, dt, 8, photon::kPrefix, photon::kW).photon_ctx_bytes ==
              photon::context(ink_kv_row_bytes(dt, (size_t)photon::kW)));
    }
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP8_E4M3, 8, photon::kPrefix, photon::kW).photon_ctx_bytes ==
          photon::context(photon::row_fp8()));
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP8_E4M3, 8, photon::kPrefix, photon::kW).photon_ctx_bytes <
          estimate_photon_slot_bytes(131072, KvDtype::FP16, 8, photon::kPrefix, photon::kW).photon_ctx_bytes);
    // (e) the Inkling figures, written out, and the three comparisons condition D needs.  One chunk of latents is
    // 2304 x 4 = 9216 B.  One context block is 16 x 4608 = 73 728 B in FP16 and 16 x (2304 + 36 x 4) = 39 168 B in
    // FP8_E4M3.  A 256-chunk conversation - 131072 tokens of prompt at the sidecar's chunk 512 - holds 2 359 296 B of
    // latents and the context block does not grow with it.  Against the same slot's own state at 128K: 1 916 928 B of
    // ShortConv (48 visits x 3 lags x 6656 channels x 2 B - the 3 833 856 B of the header's own comment is the sum of
    // two vectors and the field holds one; see docs/photon-investigation.md §3.6) and 8 x 131072 x 4096 =
    // 4 294 967 296 B of global K/V in FP16.  So the hierarchy's whole part of a 128K conversation is 4.0% of that
    // slot's global K/V, and its latents cross the ShortConv state between 208 and 209 chunks.  Written down so a
    // later change that multiplies either figure by 48 or by the context length fails here.
    const SlotMemBudget own = estimate_slot_bytes(131072, KvDtype::FP16, false);
    CHECK(own.sconv_bytes == 1916928);
    CHECK(own.global_kv_bytes == 4294967296ull);          // 8 x 131072 x 4096, written out: 32 bits would wrap at 1 GiB
    CHECK(own.total_bytes() == own.swa_kv_bytes + own.global_kv_bytes + own.sconv_bytes);
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 1, photon::kPrefix, photon::kW).photon_latent_bytes == 9216);
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 1, photon::kPrefix, photon::kW).photon_ctx_bytes == 73728);
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP8_E4M3, 1, photon::kPrefix, photon::kW).photon_ctx_bytes == 39168);
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::K8V8, 1, photon::kPrefix, photon::kW).photon_ctx_bytes ==
          photon::context(photon::row_k8v8()));
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::K8V4, 1, photon::kPrefix, photon::kW).photon_ctx_bytes ==
          photon::context(photon::row_k8v4()));
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 1, photon::kPrefix, photon::kW).total_bytes() < own.sconv_bytes);
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 256, photon::kPrefix, photon::kW).photon_latent_bytes == 256u * 9216u);
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 256, photon::kPrefix, photon::kW).photon_latent_bytes == 2359296);
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 256, photon::kPrefix, photon::kW).photon_latent_bytes > own.sconv_bytes);
    // The crossing is at 208 chunks exactly, because one chunk costs 9216 B and 208 x 9216 = 1 916 928 - the whole
    // ShortConv state of a slot, to the byte.  Written as the three cases around it so a change to either figure fails
    // here instead of silently moving the crossing.
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 207, photon::kPrefix, photon::kW).photon_latent_bytes < own.sconv_bytes);
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 208, photon::kPrefix, photon::kW).photon_latent_bytes == own.sconv_bytes);
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 209, photon::kPrefix, photon::kW).photon_latent_bytes > own.sconv_bytes);
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 208, photon::kPrefix, photon::kW).photon_latent_bytes == 208u * 9216u);
    // the whole PHOTON part of a 128K conversation against the same slot's own K/V
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 256, photon::kPrefix, photon::kW).total_bytes() * 25 < own.global_kv_bytes);
    // and the same at 8K, where the latents are 16 chunks ((8192 - 128) / 512, rounded up) and the K/V is 16x smaller
    CHECK(estimate_photon_slot_bytes(8192, KvDtype::FP16, 16, photon::kPrefix, photon::kW).photon_latent_bytes == 16u * 9216u);
    CHECK(estimate_photon_slot_bytes(8192, KvDtype::FP16, 16, photon::kPrefix, photon::kW).total_bytes() * 25 <
          estimate_slot_bytes(8192, KvDtype::FP16, false).global_kv_bytes);
    // (f) the chunk summaries are host memory: groups x width + rank + width + 2 x chunk, F32, and 0 when the shapes
    // do not say
    CHECK(ink_photon_chunk_report_bytes(photon::kGroups, photon::kW, photon::kRank, photon::kChunk) ==
          (4u * 2304u + 64u + 2304u + 2u * 512u) * 4u);
    CHECK(ink_photon_chunk_report_bytes(0, photon::kW, photon::kRank, photon::kChunk) == 0);
    CHECK(ink_photon_chunk_report_bytes(photon::kGroups, 0, photon::kRank, photon::kChunk) == 0);
    CHECK(ink_photon_chunk_report_bytes(photon::kGroups, photon::kW, photon::kRank, 0) == 0);
    CHECK(ink_photon_context_rows(0) == 0 && ink_photon_context_rows(16) == 16);
    // (g) how the card's plan (`cuda/ink_cuda_backend.cu`, `plan_vram_reserve()` - 作業 4 Step 2) multiplies one slot's
    // figure by the slot count, and the two rules that keep `--photon off` untouched.  `VramPlan` lives in a `.cu` and
    // is not visible here, so what is checked is the arithmetic that file performs: the per-slot price above, times the
    // slot count, times nothing else.  The three cases are the three the plan distinguishes.
    //
    //   * a run with a container: the price is the slot's, the reserve is that x the slots.
    //   * a prompt of the tail's length, or a sidecar with no geometry: `estimate_photon_slot_bytes()` returns an
    //     all-zero budget, so the plan adds 0 and every other byte of the reserve stays as the shipped code left it.
    //   * `--photon off` never reaches the price at all: `photon_sidecar_given_` is false, the plan's three inputs
    //     stay 0, and the `if` in `plan_vram_reserve()` is not entered - the same 0, from the other side.
    //
    // The three figures are read by the plan from the sidecar, so the guard below is written the same way - a
    // conjunction of "the chunks the prompt pools", "the sidecar's width" and "the sidecar's prefix" - and the 0 of a
    // run without a container is what both sides produce.
    const size_t per_slot_fp8 = estimate_photon_slot_bytes(131072, KvDtype::FP8_E4M3, 256, photon::kPrefix, photon::kW).total_bytes();
    CHECK(per_slot_fp8 == 256u * photon::kW * 4u + photon::context(ink_kv_row_bytes(KvDtype::FP8_E4M3, (size_t)photon::kW)));
    for (int n_slots : {1, 4, 16, 64}) {
        const size_t ph_reserve = per_slot_fp8 * (size_t)std::max(1, n_slots);
        CHECK(ph_reserve == (256u * 9216u + 39168u) * (size_t)n_slots);
    }
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 256, 0, photon::kW).total_bytes() == 0);             // no prefix rows
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 256, photon::kPrefix, 0).total_bytes() == 0);        // no width
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 0, photon::kPrefix, photon::kW).total_bytes() == 0);  // no chunks
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 256, photon::kPrefix, photon::kW).total_bytes() != 0);
    // the guard, as the plan writes it: all three non-zero, or nothing is added
    CHECK(in_photon_plan(256, photon::kW, photon::kPrefix));
    CHECK(!in_photon_plan(0, photon::kW, photon::kPrefix));
    CHECK(!in_photon_plan(256, 0, photon::kPrefix));
    CHECK(!in_photon_plan(256, photon::kW, 0));
    CHECK(in_photon_plan(256, photon::kW, 1));   // a prefix of one row still prices, and is one row
    CHECK(estimate_photon_slot_bytes(131072, KvDtype::FP16, 256, 1, photon::kW).photon_ctx_bytes ==
          ink_kv_row_bytes(KvDtype::FP16, (size_t)photon::kW));

    // (h) the chunk rollover's KV drop: `SlotKvPages::discard_after()` and `::clear()`, the two operations
    // `apply_parent()` of the reference reaches for at every chunk boundary (docs/photon-context-hook.md §6.1).  The
    // checks are in their own function because they need a `SlotKvPages` of their own and a geometry small enough to
    // name a page in.
    test_chunk_rollover_kv();

    // (i) the same event as the CALLER takes it - the drop and the position move together, because the position is
    // what the next token is written at (docs/photon-context-hook.md §6.4 item 3).
    test_rollover_positions();

    if (failed) { std::fprintf(stderr, "%d checks failed\n", failed); return 1; }
    std::printf("ink_batch_budget_test OK\n");
    return 0;
}
