// Placement must leave room for the N-slot K/V and the batch scratch before the card is filled with experts (INKOTHER, boxia RX 7900 XT:
// `--bench --parallel 32` ended with "[ink-hip] scratch alloc: out of memory" because every expert was placed first). No GPU.
#include "ink_batch.h"

#include <cstdio>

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

    if (failed) { std::fprintf(stderr, "%d checks failed\n", failed); return 1; }
    std::printf("ink_batch_budget_test OK\n");
    return 0;
}
