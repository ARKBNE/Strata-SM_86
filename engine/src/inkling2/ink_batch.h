// engine/src/inkling2/ink_batch.h - Multi-Request Continuous Batching (1..64 slots), Paged SWA/Global KV (FP16/FP8) & ShortConv Pool
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ink2 {

constexpr int kMaxParallelSlots = 64;
constexpr int kKvPageTokens = 64;  // 64-token pages for on-demand SWA-1024 & Global KV allocation

enum class KvDtype : uint8_t {
    FP16     = 0, // 32 KiB/tok Global (8 visits x 8 kv_heads x 128 dim x 2 x 2B), 160 MiB max SWA-1024
    FP8_E4M3 = 1, // 16 KiB/tok Global (64 MiB per 4K slot!), 80 MiB max SWA-1024 -> 64 slots fit in 16-32 GB GPU!
    K8V8     = 2, // 16.5 KiB/tok Global: symmetric INT8 K & INT8 V with per-64 FP16 scales (#6520 / @merbanan)
    K8V4     = 3, // 12.75 KiB/tok Global: symmetric INT8 K + 4-bit asymmetric V with per-64 FP16 scale & min (#6520 / @merbanan)
};

inline const char* kv_dtype_name(KvDtype dt) noexcept {
    switch (dt) {
        case KvDtype::FP16:     return "fp16";
        case KvDtype::FP8_E4M3: return "fp8";
        case KvDtype::K8V8:     return "k8v8";
        case KvDtype::K8V4:     return "k8v4";
        default:                return "fp16";
    }
}

// Integer quantized KV modes (K8V8/K8V4) have dedicated storage on CPU and CUDA;
// HIP, Metal, and SYCL pools currently allocate FP16/FP8 pages only and reject integer modes at init (#6681).
inline bool kv_dtype_is_int_quant(KvDtype dt) noexcept {
    return dt == KvDtype::K8V8 || dt == KvDtype::K8V4;
}

// ---- Scalar FP16 / BF16 / FP8 E4M3FN conversion helpers (portable across CPU & GPU host prep) ----
inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            uint32_t m = mant, e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            f = sign | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline uint16_t f32_to_fp16(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | ((mant + (1u << (shift - 1))) >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

// IEEE-style FP8 E4M3FN (max finite 448.0, zero NaN emission on clamp)
inline float fp8_e4m3_to_f32(uint8_t c) noexcept {
    static const struct Lut {
        float v[256];
        Lut() {
            for (int i = 0; i < 256; ++i) {
                int exp = (i & 0x7F) >> 3;
                int man = i & 0x07;
                float val = 0.0f;
                if ((i & 0x7F) == 0x7F) val = 0.0f;
                else if (exp == 0) val = static_cast<float>(man) * (1.0f / 512.0f);
                else val = (1.0f + static_cast<float>(man) * 0.125f) * std::ldexp(1.0f, exp - 7);
                v[i] = (i & 0x80) ? -val : val;
            }
        }
    } lut;
    return lut.v[c];
}

inline uint8_t f32_to_fp8_e4m3(float x) noexcept {
    if (!(x == x)) return 0;
    uint8_t sign = x < 0.0f ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax < 1.0f / 1024.0f) return sign;
    uint32_t u;
    std::memcpy(&u, &ax, 4);
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
    if (exp < -6) {
        int man = static_cast<int>(std::lround(ax * 512.0f));
        if (man > 7) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | (man & 7));
    }
    int e4 = exp + 7;
    int man = static_cast<int>(((u & 0x7FFFFFu) + (1u << 19)) >> 20);
    if (man >= 8) { man = 0; ++e4; }
    if (e4 > 15 || (e4 == 15 && man >= 7)) return static_cast<uint8_t>(sign | 0x7Eu);
    return static_cast<uint8_t>(sign | (e4 << 3) | (man & 7));
}

// ---- Per-Slot Memory Footprint Estimator (exact Inkling-2-Mini geometry) ----
//
// The four fields below are the ones every path pays.  The three after them belong to a PHOTON (HierGen) run only and
// are **0 on every other path**, so `--photon off` prices exactly what it priced before (`total_bytes()` sums both
// halves; a zero field adds nothing).
struct SlotMemBudget {
    size_t swa_kv_bytes = 0;     // 40 SWA visits x min(max_ctx, 1024) x 2 (K+V) x 1024 x elem_bytes
    size_t global_kv_bytes = 0;  // 8 Global visits x max_ctx x 2 (K+V) x 1024 x elem_bytes
    size_t sconv_bytes = 0;      // 48 visits x 3 lags x (1024+1024+2304+2304) x 2B = 3.83 MB
    size_t dspark_bytes = 0;     // 2 SWA-1025 + 1 Global KV + f_rnn ring
    // ---- The PHOTON (HierGen) part: 0 on every path that is not a PHOTON run (see below the struct) ----
    size_t photon_ctx_rows = 0;      // context rows the card holds for this slot (0: none)
    size_t photon_latent_bytes = 0;  // the per-chunk latents, one row per pooled chunk (F32)
    size_t photon_ctx_bytes = 0;     // the context rows P(prefix), in the run's own K/V type
    size_t total_bytes() const { return swa_kv_bytes + global_kv_bytes + sconv_bytes + dspark_bytes
                                       + photon_latent_bytes + photon_ctx_bytes; }
};

// Bytes per token per visit for K + V combined, in the run's own K/V type.  This is the `SlotKvPages` rule of this
// header (its `k_row_bytes()` / `v_row_bytes()` / `k_scales_per_tok()` / `v_scales_per_tok()`), written once so the
// estimator and the PHOTON price cannot drift apart.  `kv_dim` is the model's K/V width (8 heads x 128 = 1024 on
// Inkling-2-Mini); 0 means "the default", which is the figure every path used before.
inline size_t ink_kv_tok_bytes(KvDtype kv_dtype, int kv_dim = 0) {
    const size_t d = (kv_dim > 0) ? static_cast<size_t>(kv_dim) : static_cast<size_t>(8u * 128u);
    if (kv_dtype == KvDtype::FP8_E4M3) return 2u * d;
    if (kv_dtype == KvDtype::K8V8) return 2u * d + 2u * (d / 64u) * 2u;
    if (kv_dtype == KvDtype::K8V4) return d + (d / 2u) + (d / 64u) * 2u + (d / 64u) * 4u;
    return 2u * d * 2u;  // FP16: 4096 B at kv_dim 1024
}

// Bytes of ONE row of `n` values, one vector, in the run's own K/V type: the `SlotKvPages` storage rules of this
// header (`k_row_bytes()`, `v_row_bytes()`, `k_scales_per_tok()`, `v_scales_per_tok()`), written once.  The K/V pools
// store two such rows per token per visit at `kv_dim` and the hierarchy's state stores one at its own `width`, so the
// two prices differ by that factor and by nothing else.  `n` is the number of values in a row: 1024 for a K/V vector,
// the sidecar's `width` for a context row.  The per-64 scale sets are counted at the same rate, so a row of 2304
// values carries 36 of them where a K/V row of 1024 carries 16.
inline size_t ink_kv_row_bytes(KvDtype kv_dtype, size_t n) {
    const size_t nsc = (n + 63u) / 64u;
    if (kv_dtype == KvDtype::FP16) return n * 2u;                                  // k_row_bytes() == v_row_bytes()
    if (kv_dtype == KvDtype::FP8_E4M3) return n * 1u + nsc * 4u;                   // one float scale per token, per vector
    if (kv_dtype == KvDtype::K8V8) return n * 1u + nsc * 2u;                       // K int8 + V int8 + one scale set each
    return n / 2u + nsc * 4u;                                                      // K8V4: 4-bit V, (scale, min) per 64
}

inline SlotMemBudget estimate_slot_bytes(int max_ctx, KvDtype kv_dtype, bool with_dspark) {
    const size_t kv_dim = 8u * 128u;  // 1024
    const size_t swa_len = static_cast<size_t>(std::min(max_ctx, 1024));
    const size_t kv_tok_bytes = ink_kv_tok_bytes(kv_dtype, static_cast<int>(kv_dim));
    SlotMemBudget b;
    b.swa_kv_bytes    = 40u * swa_len * kv_tok_bytes;
    b.global_kv_bytes = 8u * static_cast<size_t>(max_ctx) * kv_tok_bytes;
    b.sconv_bytes     = 48u * 3u * (1024u + 1024u + 2304u + 2304u) * 2u;  // 1,916,928 x 2 = 3,833,856 B (~3.83 MB)
    if (with_dspark) {
        b.dspark_bytes = (2u * std::min<size_t>(max_ctx, 1025u) + static_cast<size_t>(max_ctx)) * 2u * kv_dim * 2u
                       + static_cast<size_t>(max_ctx) * 2304u * 2u;
    }
    return b;
}

// ---- What one PHOTON (HierGen) slot carries beside the above (docs/photon-investigation.md §3.6 item 4) ----
//
// The hierarchy does not change what a real token costs: a chunk's tokens are read by the model and price exactly as
// they do without `--photon`, through the `estimate_slot_bytes()` above.  What is new is the state the hierarchy keeps
// for itself, and it has two parts that live on the card.  Every figure below is a count of rows and of bytes; **none
// of them is a measurement of time**, and none of them has been run on a card.
//
//   * **the per-chunk latents** - `hiergen()` writes one row of `width` values per pooled chunk
//     (`engine/src/photon/photon_hiergen.cpp` 232-246, `out.lat32` / `out.lat64`).  A run that has pooled N chunks
//     holds N of them, and the reference's own loop re-reads them on every rollover, so they stay for the length of
//     the conversation: `n_chunks x width x 4` bytes.  F32 and not the ShortConv pool's BF16, because the reference
//     stacks the latents in float32 and reports their RMS in double.
//   * **the context rows** - `P(prefix)`, `prefix` rows of `width`: the rows the reference hands to the base model as
//     embeddings and re-reads on every rollover.  The card holds **one row block per slot**, however many chunks that
//     slot has pooled, because the decoder rebuilds it from the latents above.  It is priced **in the run's own K/V
//     type** with `ink_kv_row_bytes()` at `width` and not at `kv_dim` - one row per position and not a K and a V, so
//     no factor of two - which is why a run with FP8 K/V does not quietly pay for FP16 storage.  16 rows x 2304 values
//     x 2 B = 73 728 B in FP16, and 16 x (2304 + 36 x 4) = 39 168 B in FP8_E4M3.
//
// Two more facts that belong to the plan and not to this header: the per-chunk latents grow with the number of chunks
// a conversation has pooled, so the figure a planner uses has to come from the run's own prompt length and chunk size
// (`ink_photon_chunks()` of `ink_photon_adapter.h` counts them from the sidecar), and the context block does not grow
// with either - it is rebuilt on every rollover.  Both are asserted in
// [`engine/tests/core/ink_batch_budget_test.cpp`](../../tests/core/ink_batch_budget_test.cpp).
//
// What is deliberately NOT in this budget: the `ChunkSummary` rows the reference reports (pooled / down / up / scores /
// weights) are a **host** structure - the reference keeps them in `std::vector` and this repository's `hiergen()` does
// the same - so `ink_photon_chunk_report_bytes()` below returns them for a start-up line and for the host RAM
// arithmetic, and no card byte.  The same is true of the two sessions' prompt KV of the reference's `Session`: this
// engine has one session per slot and prices its K/V in `estimate_slot_bytes()`.
inline size_t ink_photon_context_rows(uint64_t prefix) {
    return static_cast<size_t>(prefix);
}

inline size_t ink_photon_latent_bytes(uint64_t n_chunks, uint64_t width) {
    return static_cast<size_t>(n_chunks) * static_cast<size_t>(width) * 4u;   // F32
}

/// The bytes of a context block: `ctx_rows` rows, each `width` values wide, stored in the run's own K/V type.  The
/// storage rule is read here (`ink_kv_row_bytes()` at `width`) and the `width` is NOT multiplied in a second time:
/// the product is `ctx_rows x row_bytes(width)`, which is the size of the block and not of one position.  16 rows of
/// 2304 values at 2 B per value is 73 728 B, and that is the figure `ink_batch_budget_test` asserts.
inline size_t ink_photon_context_bytes(uint64_t ctx_rows, uint64_t width, size_t row_bytes) {
    if (ctx_rows == 0 || width == 0 || row_bytes == 0) return 0;
    return static_cast<size_t>(ctx_rows) * row_bytes;
}

/// Whether a run prices PHOTON state at all: the three figures the card's plan reads, all of them non-zero.
///
/// This is the guard of [`plan_vram_reserve()`](cuda/ink_cuda_backend.cu) in one place, so the rule and the test of it
/// are the same rule.  The three inputs are the chunk count the run's prompt pools into (`ink_photon_chunks()` of
/// `ink_photon_adapter.h`), the sidecar's `width` and the sidecar's `prefix`; a run without a container - `--photon
/// off`, the absent flag, a container whose `photon.*` keys are missing - hands the plan a 0 for each and this answers
/// false, which leaves `min_reserve_bytes` the shipped figure.  `--photon on` with a container that has a geometry
/// answers true even before a token has been read: the plan sizes the card BEFORE the prompt is read, so it prices the
/// state the run will keep, not the state it has kept.
inline bool in_photon_plan(uint64_t n_chunks, uint64_t width, uint64_t prefix) {
    return n_chunks != 0 && width != 0 && prefix != 0;
}

/// The PHOTON part of one slot's footprint, added to `estimate_slot_bytes()`.  `n_chunks` is the number of chunks the
/// run has pooled (0 before the first rollover), `prefix` / `width` the sidecar's own figures, `kv_dtype` the run's
/// K/V type.  A sidecar with no geometry, or a run with no chunks yet, gives an all-zero budget: the planner then
/// prices the slot exactly as it priced it before, which is the honest answer for `--photon off` and for a container
/// whose `photon.*` keys are missing.  `max_ctx` is taken and not used - the hierarchy's state does not grow with the
/// context, it grows with the number of chunks - and the parameter stays so that a caller passing the same arguments
/// to both estimators keeps compiling.
inline SlotMemBudget estimate_photon_slot_bytes(int max_ctx, KvDtype kv_dtype, uint64_t n_chunks,
                                                uint64_t prefix, uint64_t width) {
    (void)max_ctx;
    SlotMemBudget b;
    if (n_chunks == 0 || prefix == 0 || width == 0) return b;   // no PHOTON state: the untouched path
    b.photon_ctx_rows = ink_photon_context_rows(prefix);
    b.photon_latent_bytes = ink_photon_latent_bytes(n_chunks, width);
    b.photon_ctx_bytes = ink_photon_context_bytes(b.photon_ctx_rows, width,
                                                  ink_kv_row_bytes(kv_dtype, static_cast<size_t>(width)));
    return b;
}

/// The chunk summaries' own bytes, for the host-side report and not for the card (`ChunkSummary` of
/// `engine/include/strata/photon/photon_hiergen.hpp`): pooled (`groups x width`), down (`rank`), up (`width`) and the
/// two per-token vectors (`chunk` values each), all F32.  0 when the shapes do not say.
inline size_t ink_photon_chunk_report_bytes(uint64_t groups, uint64_t width, uint64_t rank, uint64_t chunk) {
    if (groups == 0 || width == 0 || chunk == 0) return 0;
    const size_t per_chunk = groups * width + rank + width + 2u * chunk;
    return per_chunk * 4u;
}

// ---- Batch scratch of B rows (the buffers a backend allocates for a step of B tokens / slots): the HIP backend's ensure_batch_scratch(B) as a formula ----
// Backends must reserve this (and the K/V of every slot they will run) BEFORE they fill the card with experts: a plan made without it ends with
// "scratch alloc: out of memory" at the first batch of 32 clients (INKOTHER, boxia, --bench --parallel 32).
struct BatchGeom {
    int hidden = 2304, n_head = 24, head_dim = 128, n_kv = 8, d_rel = 16, rel_extent = 1024, inter = 1152, n_experts = 128, top_k = 8;
};
inline size_t estimate_batch_scratch_bytes(const BatchGeom& g, int B) {
    const size_t b = static_cast<size_t>(std::max(1, B));
    const size_t D = static_cast<size_t>(g.hidden);
    const size_t q_dim = static_cast<size_t>(g.n_head) * g.head_dim;
    const size_t kv_dim = static_cast<size_t>(g.n_kv) * g.head_dim;
    const size_t r_dim = static_cast<size_t>(g.n_head) * g.d_rel;
    const size_t qkvrg = 2 * q_dim + r_dim + 2 * kv_dim;
    const size_t inter = static_cast<size_t>(g.inter);
    const size_t top_k = static_cast<size_t>(g.top_k);
    const size_t gu_cap = std::max<size_t>(b, std::min<size_t>(b * top_k, 512));
    const size_t x_bf16_k = std::max<size_t>({2 * D, q_dim, 4096});
    size_t t = 0;
    t += b * 4 * 7 + (b + 1) * 4;                              // slot ids, positions, token ids, image index, wanted index, group slot / token, group offsets
    t += std::max<size_t>(b, 1025) * x_bf16_k * 2;             // bf16 activations
    t += b * qkvrg * 4;
    t += 41 * b * D * 4;                                       // the [B, D] fp32 buffers (cur, res, inputs, mixes, messages, control, blocks, bank, taps ...)
    t += 3 * b * q_dim * 4 + 4 * b * kv_dim * 4 + b * r_dim * 4;   // q, gate, attention out / k, v raw and conv / r
    t += b * g.n_head * static_cast<size_t>(g.rel_extent) * 4 + b * g.n_head * 4;
    t += 2 * b * g.n_kv * 16;
    t += std::max<size_t>(b, 4) * g.n_head * 4 * 130 * 4;      // split-KV partials
    t += gu_cap * D * 2 + gu_cap * 2 * inter * 4 + gu_cap * D * 4 + 2 * gu_cap * 4;   // MoE per-expert scratch
    t += b * static_cast<size_t>(g.n_experts) * 4 + 2 * b * top_k * 4;
    t += b * top_k * inter * 2;
    t += (129 + 128) * 4;
    t += b * D + b * (D >> 4) * 4 + b * top_k * inter + b * top_k * (inter >> 4) * 4;   // int8 activations and scales
    t += 2 * b * top_k * 4 + b * top_k * D * 2 + b * top_k * D * 4;
    return t;
}

// Bytes of expert bodies a card may take: the card minus the runtime's reserve, the weights already in it, the K/V of every slot that will run (no
// cap: 32 clients need 32 slots) and the batch scratch, minus a margin. 0 when nothing is left (the experts then go to RAM).
inline size_t plan_expert_vram_budget(size_t card_bytes, size_t reserve_bytes, size_t resident_bytes, size_t kv_bytes_all_slots,
                                      size_t scratch_bytes, size_t margin_bytes) {
    const size_t overhead = reserve_bytes + resident_bytes + kv_bytes_all_slots + scratch_bytes + margin_bytes;
    return card_bytes > overhead ? card_bytes - overhead : 0;
}

// ---- Paged KV Cache for a single slot (on-demand 64-token page allocation -> tiny footprint for active slots!) ----
// Supports FP16, FP8_E4M3, K8V8 (per-64 INT8 K + INT8 V), and K8V4 (per-64 INT8 K + 4-bit asymmetric V)
struct SlotKvPages {
    static constexpr int kGroupSize = 64;
    KvDtype dtype = KvDtype::FP16;
    int kv_dim = 1024;
    int swa_win = 1024;
    int n_swa_visits = 40;
    int n_glob_visits = 8;
    int seq_len = 0;

    // Each page stores kKvPageTokens rows:
    //   FP16: kv_dim * 2 B for K, kv_dim * 2 B for V
    //   FP8_E4M3: kv_dim B for K, kv_dim B for V; 1 float scale/token
    //   K8V8: kv_dim B int8 K, kv_dim B int8 V; (kv_dim/64) float scales/token
    //   K8V4: kv_dim B int8 K, (kv_dim/2) B packed u4 V; (kv_dim/64) scales for K, 2*(kv_dim/64) (scale, min) for V
    int max_swa_pages = 16;  // 1024 / 64 = 16
    std::vector<std::vector<uint8_t>> swa_k_pages;  // [n_swa_visits * max_swa_pages]
    std::vector<std::vector<uint8_t>> swa_v_pages;
    std::vector<std::vector<float>>   swa_k_scales;
    std::vector<std::vector<float>>   swa_v_scales;

    // Global pages: [n_glob_visits][num_alloc_pages] grown on demand!
    std::vector<std::vector<std::vector<uint8_t>>> glob_k_pages;
    std::vector<std::vector<std::vector<uint8_t>>> glob_v_pages;
    std::vector<std::vector<std::vector<float>>>   glob_k_scales;
    std::vector<std::vector<std::vector<float>>>   glob_v_scales;

    void init(int n_swa, int n_glob, int kv_d, int swa_w, KvDtype dt) {
        dtype = dt;
        kv_dim = kv_d;
        swa_win = swa_w;
        n_swa_visits = n_swa;
        n_glob_visits = n_glob;
        max_swa_pages = (swa_w + kKvPageTokens - 1) / kKvPageTokens;
        swa_k_pages.assign(static_cast<size_t>(n_swa) * max_swa_pages, {});
        swa_v_pages.assign(static_cast<size_t>(n_swa) * max_swa_pages, {});
        swa_k_scales.assign(static_cast<size_t>(n_swa) * max_swa_pages, {});
        swa_v_scales.assign(static_cast<size_t>(n_swa) * max_swa_pages, {});
        glob_k_pages.assign(n_glob, {});
        glob_v_pages.assign(n_glob, {});
        glob_k_scales.assign(n_glob, {});
        glob_v_scales.assign(n_glob, {});
        seq_len = 0;
    }

    void reset() { seq_len = 0; }

    size_t k_row_bytes() const noexcept {
        return (dtype == KvDtype::FP16) ? static_cast<size_t>(kv_dim) * 2u : static_cast<size_t>(kv_dim);
    }
    size_t v_row_bytes() const noexcept {
        if (dtype == KvDtype::FP16) return static_cast<size_t>(kv_dim) * 2u;
        if (dtype == KvDtype::K8V4) return static_cast<size_t>(kv_dim) / 2u;
        return static_cast<size_t>(kv_dim);
    }
    size_t k_scales_per_tok() const noexcept {
        if (dtype == KvDtype::FP16) return 0u;
        if (dtype == KvDtype::FP8_E4M3) return 1u;
        return static_cast<size_t>((kv_dim + kGroupSize - 1) / kGroupSize);
    }
    size_t v_scales_per_tok() const noexcept {
        if (dtype == KvDtype::FP16) return 0u;
        if (dtype == KvDtype::FP8_E4M3) return 1u;
        if (dtype == KvDtype::K8V4) return 2u * static_cast<size_t>((kv_dim + kGroupSize - 1) / kGroupSize);
        return static_cast<size_t>((kv_dim + kGroupSize - 1) / kGroupSize);
    }

    void write_k_vec(uint8_t* page, float* scales, int slot_in_page, const float* src) const noexcept {
        if (dtype == KvDtype::FP16) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(page) + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) dst[i] = f32_to_fp16(src[i]);
        } else if (dtype == KvDtype::FP8_E4M3) {
            float amax = 0.0f;
            for (int i = 0; i < kv_dim; ++i) amax = std::max(amax, std::fabs(src[i]));
            const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
            const float inv = 1.0f / sc;
            scales[slot_in_page] = sc;
            uint8_t* dst = page + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) dst[i] = f32_to_fp8_e4m3(src[i] * inv);
        } else {
            // K8V8 & K8V4 both store K as symmetric per-64 INT8 with FP16-rounded scale
            const int ng = (kv_dim + kGroupSize - 1) / kGroupSize;
            float* sc_row = scales + static_cast<size_t>(slot_in_page) * ng;
            int8_t* dst = reinterpret_cast<int8_t*>(page) + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int g = 0; g < ng; ++g) {
                const int i0 = g * kGroupSize;
                const int i1 = std::min(kv_dim, i0 + kGroupSize);
                float amax = 0.0f;
                for (int i = i0; i < i1; ++i) amax = std::max(amax, std::fabs(src[i]));
                const float sc = fp16_to_f32(f32_to_fp16(amax / 127.0f));
                sc_row[g] = sc;
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                for (int i = i0; i < i1; ++i) {
                    int q = static_cast<int>(std::nearbyintf(src[i] * inv));
                    dst[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
                }
            }
        }
    }

    void write_v_vec(uint8_t* page, float* scales, int slot_in_page, const float* src) const noexcept {
        if (dtype != KvDtype::K8V4) {
            write_k_vec(page, scales, slot_in_page, src);
            return;
        }
        // K8V4 V path: per-64 asymmetric 4-bit (0..15) with FP16-rounded (scale, min)
        const int ng = (kv_dim + kGroupSize - 1) / kGroupSize;
        float* sc_row = scales + static_cast<size_t>(slot_in_page) * (2u * ng);
        uint8_t* dst = page + static_cast<size_t>(slot_in_page) * (kv_dim / 2);
        for (int g = 0; g < ng; ++g) {
            const int i0 = g * kGroupSize;
            const int i1 = std::min(kv_dim, i0 + kGroupSize);
            float vmin = src[i0], vmax = src[i0];
            for (int i = i0 + 1; i < i1; ++i) {
                vmin = std::min(vmin, src[i]);
                vmax = std::max(vmax, src[i]);
            }
            const float sc = fp16_to_f32(f32_to_fp16((vmax - vmin) / 15.0f));
            const float mn = fp16_to_f32(f32_to_fp16(vmin));
            sc_row[2 * g + 0] = sc;
            sc_row[2 * g + 1] = mn;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (int i = i0; i < i1; i += 2) {
                int q0 = std::clamp(static_cast<int>(std::nearbyintf((src[i] - mn) * inv)), 0, 15);
                int q1 = (i + 1 < i1) ? std::clamp(static_cast<int>(std::nearbyintf((src[i + 1] - mn) * inv)), 0, 15) : 0;
                dst[i / 2] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }

    // A page that is not allocated holds no row at all: `clear_swa_page()` / `clear_global_page()` leave it that way
    // on purpose, so the pool keeps its allocation, and a position whose page went is read through the page's own
    // null `data()`.  Every type happens to decode that to 0 today (`f32_to_fp16(0)` is the all-zero bit pattern, and
    // an int8 read of a null buffer times a null scale row is 0), but "happens to" is not a guarantee an allocator
    // keeps and a 1024-element read past a null pointer is not a read anyone wants to defend later.  So the empty
    // page is written out here, once, and the readers below stay readers of an allocated page.
    /// A page that is NOT ALLOCATED reads 0, which is what a dropped position has to read.  `clear_swa_page()` and
    /// `clear_global_page()` empty a page and leave the pool of pages alone - that is what makes a rollover cost no
    /// re-allocation - so a position whose page went is read through a page that is not there, and its value is
    /// written out here once instead of being left to whatever a null buffer decodes to.
    void read_k_vec(const uint8_t* page, const float* scales, int slot_in_page, float* dst) const noexcept {
        if (page == nullptr) { for (int i = 0; i < kv_dim; ++i) dst[i] = 0.0f; return; }
        if (dtype == KvDtype::FP16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(page) + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) dst[i] = fp16_to_f32(src[i]);
        } else if (dtype == KvDtype::FP8_E4M3) {
            const float sc = scales[slot_in_page];
            const uint8_t* src = page + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) dst[i] = fp8_e4m3_to_f32(src[i]) * sc;
        } else {
            const int ng = (kv_dim + kGroupSize - 1) / kGroupSize;
            const float* sc_row = scales + static_cast<size_t>(slot_in_page) * ng;
            const int8_t* src = reinterpret_cast<const int8_t*>(page) + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int g = 0; g < ng; ++g) {
                const int i0 = g * kGroupSize;
                const int i1 = std::min(kv_dim, i0 + kGroupSize);
                const float sc = sc_row[g];
                for (int i = i0; i < i1; ++i) dst[i] = static_cast<float>(src[i]) * sc;
            }
        }
    }

    void read_v_vec(const uint8_t* page, const float* scales, int slot_in_page, float* dst) const noexcept {
        if (page == nullptr) { for (int i = 0; i < kv_dim; ++i) dst[i] = 0.0f; return; }
        if (dtype != KvDtype::K8V4) {
            read_k_vec(page, scales, slot_in_page, dst);
            return;
        }
        const int ng = (kv_dim + kGroupSize - 1) / kGroupSize;
        const float* sc_row = scales + static_cast<size_t>(slot_in_page) * (2u * ng);
        const uint8_t* src = page + static_cast<size_t>(slot_in_page) * (kv_dim / 2);
        for (int g = 0; g < ng; ++g) {
            const int i0 = g * kGroupSize;
            const int i1 = std::min(kv_dim, i0 + kGroupSize);
            const float sc = sc_row[2 * g + 0];
            const float mn = sc_row[2 * g + 1];
            for (int i = i0; i < i1; i += 2) {
                const uint8_t b = src[i / 2];
                dst[i] = static_cast<float>(b & 0x0Fu) * sc + mn;
                if (i + 1 < i1) dst[i + 1] = static_cast<float>((b >> 4) & 0x0Fu) * sc + mn;
            }
        }
    }

    void store_swa(int swa_slot, int pos, const float* k, const float* v) {
        const int rpos = pos % swa_win;
        const int p_idx = swa_slot * max_swa_pages + (rpos / kKvPageTokens);
        const int off = rpos % kKvPageTokens;
        if (swa_k_pages[p_idx].empty()) {
            swa_k_pages[p_idx].resize(static_cast<size_t>(kKvPageTokens) * k_row_bytes());
            swa_v_pages[p_idx].resize(static_cast<size_t>(kKvPageTokens) * v_row_bytes());
            if (k_scales_per_tok() > 0) swa_k_scales[p_idx].assign(static_cast<size_t>(kKvPageTokens) * k_scales_per_tok(), 1.0f);
            if (v_scales_per_tok() > 0) swa_v_scales[p_idx].assign(static_cast<size_t>(kKvPageTokens) * v_scales_per_tok(), 1.0f);
        }
        write_k_vec(swa_k_pages[p_idx].data(), swa_k_scales[p_idx].empty() ? nullptr : swa_k_scales[p_idx].data(), off, k);
        write_v_vec(swa_v_pages[p_idx].data(), swa_v_scales[p_idx].empty() ? nullptr : swa_v_scales[p_idx].data(), off, v);
    }

    void load_swa(int swa_slot, int pos, float* k, float* v) const {
        const int rpos = pos % swa_win;
        const int p_idx = swa_slot * max_swa_pages + (rpos / kKvPageTokens);
        const int off = rpos % kKvPageTokens;
        // The same rule as `load_global`: a page that is not allocated reads 0, and a page past the end of the vector
        // is not allocated.  `clear_swa_page()` empties a page and leaves the pool of pages alone, so the ring's own
        // pages are the case this has to answer (`docs/photon-context-hook.md` §6.1).
        const bool allocated = p_idx >= 0 && p_idx < static_cast<int>(swa_k_pages.size()) && !swa_k_pages[p_idx].empty();
        read_k_vec(allocated ? swa_k_pages[p_idx].data() : nullptr,
                   allocated && !swa_k_scales[p_idx].empty() ? swa_k_scales[p_idx].data() : nullptr, off, k);
        read_v_vec(allocated ? swa_v_pages[p_idx].data() : nullptr,
                   allocated && !swa_v_scales[p_idx].empty() ? swa_v_scales[p_idx].data() : nullptr, off, v);
    }

    void store_global(int glob_slot, int pos, const float* k, const float* v) {
        const size_t pg = static_cast<size_t>(pos / kKvPageTokens);
        const int off = pos % kKvPageTokens;
        if (pg >= glob_k_pages[glob_slot].size()) {
            glob_k_pages[glob_slot].resize(pg + 1);
            glob_v_pages[glob_slot].resize(pg + 1);
            if (k_scales_per_tok() > 0) glob_k_scales[glob_slot].resize(pg + 1);
            if (v_scales_per_tok() > 0) glob_v_scales[glob_slot].resize(pg + 1);
        }
        if (glob_k_pages[glob_slot][pg].empty()) {
            glob_k_pages[glob_slot][pg].resize(static_cast<size_t>(kKvPageTokens) * k_row_bytes());
            glob_v_pages[glob_slot][pg].resize(static_cast<size_t>(kKvPageTokens) * v_row_bytes());
            if (k_scales_per_tok() > 0) glob_k_scales[glob_slot][pg].assign(static_cast<size_t>(kKvPageTokens) * k_scales_per_tok(), 1.0f);
            if (v_scales_per_tok() > 0) glob_v_scales[glob_slot][pg].assign(static_cast<size_t>(kKvPageTokens) * v_scales_per_tok(), 1.0f);
        }
        write_k_vec(glob_k_pages[glob_slot][pg].data(),
                    k_scales_per_tok() > 0 ? glob_k_scales[glob_slot][pg].data() : nullptr, off, k);
        write_v_vec(glob_v_pages[glob_slot][pg].data(),
                    v_scales_per_tok() > 0 ? glob_v_scales[glob_slot][pg].data() : nullptr, off, v);
    }

    void load_global(int glob_slot, int pos, float* k, float* v) const {
        const size_t pg = static_cast<size_t>(pos / kKvPageTokens);
        const int off = pos % kKvPageTokens;
        // A position whose page is gone reads 0 - which is what a dropped position has to read, and the case the
        // hierarchy's chunk rollover creates.  `clear_global_page()` empties the page and LEAVES THE VECTOR its
        // length, which is what keeps the pool allocated, so the guard is on the page and not on the vector: a
        // cleared page is `.empty()` and an unguarded `resize` of it is what `store_global` does next.  Asking only
        // about `size()` read the row back - `kvprobe4.cpp`, `dropped glob g0 p  128 -> k[0] 512.0` against the 0 the
        // drop is meant to produce.
        const bool allocated = pg < glob_k_pages[glob_slot].size() && !glob_k_pages[glob_slot][pg].empty();
        read_k_vec(allocated ? glob_k_pages[glob_slot][pg].data() : nullptr,
                   k_scales_per_tok() > 0 && allocated && !glob_k_scales[glob_slot][pg].empty()
                       ? glob_k_scales[glob_slot][pg].data() : nullptr, off, k);
        read_v_vec(allocated ? glob_v_pages[glob_slot][pg].data() : nullptr,
                   v_scales_per_tok() > 0 && allocated && !glob_v_scales[glob_slot][pg].empty()
                       ? glob_v_scales[glob_slot][pg].data() : nullptr, off, v);
    }

    // ---- What the hierarchy's chunk rollover needs (docs/photon-context-hook.md §6.1) ----
    //
    // PHOTON Rebuilt rebuilds the base session at every chunk boundary: `apply_parent(rollover)`
    // (build/photon-ref/hiergen_model.h 657-714) either keeps the static prefix warm with
    // `local.discard_after(cached_tools_len)` or empties the whole session with `local.reset()` and re-appends the
    // tokens in front of it.  Either way the tokens of the chunk that just ended leave the KV cache.  On this tree the
    // two operations are `discard_after()` and `clear()` below.  Both keep the page pool: a page a later position
    // writes to is allocated by `store_swa` / `store_global` exactly as it is today, so a rollover costs no
    // re-allocation, and `--photon off` never reaches either call.

    /// Drop every row from position `keep` on, in both the SWA and the global state, and leave `[0, keep)` as it is.
    /// `keep` clamps to `[0, seq_len]`, so `keep == seq_len` drops nothing and `keep == 0` empties the sequence.
    /// Returns the position the sequence now ends at.
    ///
    /// This is `Session::discard_after()` of the reference (build/photon-ref/hiergen_model.h 788-791,
    /// `llama_memory_seq_rm`), reached by `apply_parent()` (657-714) on every chunk rollover: the tokens of the chunk
    /// that just ended leave the KV cache and only the static prefix in front of them stays warm.
    ///
    /// Three rules the implementation has to keep.  The first two are read off `store_swa` / `store_global` above and
    /// the third is a measurement of what they add up to (`build/photon-hier/scratch/kvprobe2.cpp`).
    ///
    ///   * **A page is the unit of the allocator** (`kKvPageTokens` rows).  Dropping mid-page keeps the page and
    ///     zeroes the rows past `keep`; dropping whole pages clears them, which `store_*` re-fills on the next write.
    ///     Either way the page vector keeps its length, so a rollover costs no re-allocation.
    ///   * **A page is only cleared when no KEPT position reaches it.**  `store_swa` puts position `p` at
    ///     `rpos = p % swa_win` and a page of the ring holds every turn of it, so clearing "the page of position 300"
    ///     would also take position 44, which is inside `[0, keep)` and stays.  The rule is therefore per RING SLOT -
    ///     a slot goes when nothing of `[0, seq_len)` is on it, no kept position is on it and a dropped one is - which
    ///     `build/photon-hier/scratch/kvprobe4.cpp` measures as a bitmap of every kept position after the drop: the
    ///     positions whose turn was overwritten read `p + swa_win`'s row and every position from there on reads its
    ///     own, because the turn past the run was never written.  That is what makes a drop of one chunk inside a long
    ///     conversation keep the window's own pages instead of emptying the whole ring.
    ///   * **The global half is not a ring.**  `store_global` indexes by absolute position, so a dropped position's
    ///     page is cleared outright and the kept page's tail is zeroed.  A read of a dropped position is then 0, not
    ///     the old row, which is the claim the budget test makes.
    ///
    /// `seq_len` is the length the next `store_*` appends at, which is why the caller's own sequence bookkeeping -
    /// the short-conv state, `dspark_len`, the prompt checkpoint - has to move with it.  The reference does the same
    /// thing and it is one line: `Session::discard_after()` sets `position = first_rejected` beside the
    /// `llama_memory_seq_rm` (`build/photon-ref/convert_unlock.cpp` 788-794), and `Session::attach()` - the only place
    /// a position reaches the model - gives every appended row `{position, position, position, 0}` and then does
    /// `++position` (918-924).  So the position restarts with the surviving prefix and does not continue from the
    /// absolute length of the conversation, and a caller that moved only `seq_len` would leave the next token at the
    /// position the dropped chunk reached.  `docs/photon-context-hook.md` §6.4 item 3 is that reading.
    int discard_after(int keep) {
        if (seq_len <= 0) return std::max(0, seq_len);
        const int kept = std::clamp(keep, 0, seq_len);

        // SWA: a ring page goes when NOTHING of `[0, seq_len)` is on it AND a dropped position is.  Both halves are
        // asked per ring slot - `max_swa_pages` of them, so a long sequence does not cost `seq_len` steps - because
        // `store_swa` puts position `p` at `rpos = p % swa_win` and one page of the ring holds every turn of it.
        //
        // The kept half is what makes the rule: with `swa_win = 256`, `kKvPageTokens = 64` and `keep = 128`, ring slot
        // 0 holds positions 0..63, 128..191 and 256..300, so a page of the dropped range is also the page of a KEPT
        // position and may not be cleared - the kept position's own row is on it.  Slots 2 and 3 hold only 192..255
        // and 320..383 of the dropped range, so they go, and `kvprobe4.cpp` prints both figures from one run:
        // `swa[0]: 131072 131072 0 0` after the drop and the kept positions reading the ring's own rows before it.
        // `swa_win >= seq_len` is the case where the ring has never come round and every position owns its own page,
        // which is why `swa_win >= seq_len` is asked per slot and not per position: the model's own geometry is 1024
        // against a long sequence and the per-position loop got that case wrong (`docs/photon-context-hook.md` §6.1).
        for (int swa = 0; swa < n_swa_visits; ++swa) {
            const int base = swa * max_swa_pages;
            for (int slot = 0; slot < max_swa_pages; ++slot) {
                bool any_position_is_on_it = false;
                for (int q = 0; q < seq_len && !any_position_is_on_it; ++q)
                    any_position_is_on_it = (q % swa_win) / kKvPageTokens == slot;
                if (!any_position_is_on_it) continue;   // the slot was never written: nothing of it to clear
                bool a_kept_position_is_on_it = false;
                for (int q = 0; q < kept && !a_kept_position_is_on_it; ++q)
                    a_kept_position_is_on_it = (q % swa_win) / kKvPageTokens == slot;
                if (a_kept_position_is_on_it) continue;
                bool a_dropped_position_is_on_it = false;
                for (int p = kept; p < seq_len && !a_dropped_position_is_on_it; ++p)
                    a_dropped_position_is_on_it = (p % swa_win) / kKvPageTokens == slot;
                if (!a_dropped_position_is_on_it) continue;
                const int idx = base + slot;
                if (idx >= 0 && idx < static_cast<int>(swa_k_pages.size())) clear_swa_page(idx);
            }
        }

        // Global: the pages the dropped positions are on, per page, with the same two-sided rule the ring uses - a
        // page goes when nothing of `[0, kept)` is on it AND a dropped position is.  Asked per position it cost
        // `seq_len - kept` steps and got the `swa_win < seq_len` case wrong; asked per page it is `max_swa_pages`
        // steps here and the model's own geometry (1024 window, a long sequence) is the one it has to answer.
        const int last_page = (seq_len - 1) / kKvPageTokens;
        for (int g = 0; g < n_glob_visits; ++g) {
            if (g >= static_cast<int>(glob_k_pages.size())) continue;
            for (int pg = 0; pg <= last_page; ++pg) {
                bool a_kept_position_is_on_it = false;
                for (int q = 0; q < kept && !a_kept_position_is_on_it; ++q) a_kept_position_is_on_it = q / kKvPageTokens == pg;
                if (a_kept_position_is_on_it) continue;
                bool a_dropped_position_is_on_it = false;
                for (int p = kept; p < seq_len && !a_dropped_position_is_on_it; ++p) a_dropped_position_is_on_it = p / kKvPageTokens == pg;
                if (!a_dropped_position_is_on_it) continue;
                clear_global_page(g, static_cast<size_t>(pg));
            }
            // The page the cut is INSIDE keeps its head and loses its tail: zeroed, not resized, so the page stays a
            // whole page and `store_global`'s own `resize` guard keeps working.  The scales go back to the `store_*`
            // default of 1.0f, which is the neutral value a page is allocated with.
            const int cut_page = kept / kKvPageTokens;
            if (kept % kKvPageTokens == 0) continue;   // the cut is on a page edge: nothing of the kept page goes
            if (cut_page >= static_cast<int>(glob_k_pages[g].size())) continue;
            clear_global_tail(g, static_cast<size_t>(cut_page), static_cast<size_t>(kept % kKvPageTokens));
        }

        seq_len = kept;
        return kept;
    }

    /// Every row gone, in both halves - `local.reset()` of the reference (hiergen_model.h 661-664,
    /// `llama_memory_clear`), the branch a rollover takes when there is no static prefix to keep warm.  The pages
    /// keep their allocation, so a following `store_*` does not re-allocate.
    void clear() {
        for (size_t i = 0; i < swa_k_pages.size(); ++i) clear_swa_page(static_cast<int>(i));
        for (int g = 0; g < n_glob_visits; ++g) {
            if (g >= static_cast<int>(glob_k_pages.size())) continue;
            for (size_t pg = 0; pg < glob_k_pages[g].size(); ++pg) clear_global_page(g, pg);
        }
        seq_len = 0;
    }

    /// How many pages of the global pool are held, summed over the visits.  Read by the budget test so the figure a
    /// slot's global K/V is priced at and the figure the pool holds are checked against each other instead of
    /// against two copies of the same arithmetic.
    size_t global_pages_held() const noexcept {
        size_t n = 0;
        for (int g = 0; g < n_glob_visits; ++g)
            if (g >= 0 && g < static_cast<int>(glob_k_pages.size())) n += glob_k_pages[g].size();
        return n;
    }

private:
    void clear_swa_page(int idx) {
        if (idx < 0 || idx >= static_cast<int>(swa_k_pages.size())) return;
        swa_k_pages[idx].clear();
        swa_v_pages[idx].clear();
        if (idx < static_cast<int>(swa_k_scales.size())) swa_k_scales[idx].clear();
        if (idx < static_cast<int>(swa_v_scales.size())) swa_v_scales[idx].clear();
    }

    void clear_global_page(int g, size_t pg) {
        if (pg >= glob_k_pages[g].size()) return;
        glob_k_pages[g][pg].clear();
        glob_v_pages[g][pg].clear();
        if (pg < glob_k_scales[g].size()) glob_k_scales[g][pg].clear();
        if (pg < glob_v_scales[g].size()) glob_v_scales[g][pg].clear();
    }

    /// The row a position OUTSIDE the sequence reads: all zero, in both vectors.  The callers - `load_global` above and
    /// the attention loop of a backend - never ask for such a position on the `--photon off` path, so this is not part
    /// of the identity; it is the value a dropped position gets, and `--photon off` writes only inside `[0, seq_len)`.
    ///
    /// The reader of a page PAST the end has to be defined, and this is why: `clear_global_page()` leaves the page
    /// vector a whole page shorter, which is what keeps the pool allocated, and an unconditional index of it runs off
    /// the end - `kvprobe2.cpp` printed the old rows and the budget test read the same out-of-range byte 1024 times.
    /// FP16 and K8V4 both happen to decode a null page to 0 (`f32_to_fp16(0)` is the all-zero bit pattern, K8's scale
    /// row reads `1.0f` from an empty vector's null pointer), but "happens to" is not a guarantee an allocator keeps.
    void zero_row(float* k, float* v) const noexcept {
        for (int i = 0; i < kv_dim; ++i) { k[i] = 0.0f; v[i] = 0.0f; }
    }

    void clear_global_tail(int g, size_t pg, size_t from_row) {
        const size_t kb = static_cast<size_t>(kKvPageTokens) * k_row_bytes();
        const size_t vb = static_cast<size_t>(kKvPageTokens) * v_row_bytes();
        if (kb && !glob_k_pages[g][pg].empty())
            std::fill(glob_k_pages[g][pg].begin() + from_row * k_row_bytes(),
                      glob_k_pages[g][pg].begin() + kb, static_cast<uint8_t>(0));
        if (vb && !glob_v_pages[g][pg].empty())
            std::fill(glob_v_pages[g][pg].begin() + from_row * v_row_bytes(),
                      glob_v_pages[g][pg].begin() + vb, static_cast<uint8_t>(0));
        const size_t ks = static_cast<size_t>(kKvPageTokens) * k_scales_per_tok();
        const size_t vs = static_cast<size_t>(kKvPageTokens) * v_scales_per_tok();
        if (ks && pg < glob_k_scales[g].size() && !glob_k_scales[g][pg].empty())
            std::fill(glob_k_scales[g][pg].begin() + from_row * k_scales_per_tok(),
                      glob_k_scales[g][pg].begin() + ks, 1.0f);
        if (vs && pg < glob_v_scales[g].size() && !glob_v_scales[g][pg].empty())
            std::fill(glob_v_scales[g][pg].begin() + from_row * v_scales_per_tok(),
                      glob_v_scales[g][pg].begin() + vs, 1.0f);
    }
};

// ---- Compact 48-Visit 3-Lag ShortConv State Pool (3.83 MB/slot in BF16 -> 245 MB for all 64 slots!) ----
struct SlotShortConvState {
    int n_visits = 48;
    int kv_dim = 1024;
    int hidden = 2304;
    // Per visit: k[3, kv_dim], v[3, kv_dim], attn[3, hidden], mlp[3, hidden] stored in BF16 (compact!)
    // Snapshot ring for speculative rollback (up to 16 tokens)
    std::vector<uint16_t> k_hist;     // [n_visits * 3 * kv_dim]
    std::vector<uint16_t> v_hist;     // [n_visits * 3 * kv_dim]
    std::vector<uint16_t> attn_hist;  // [n_visits * 3 * hidden]
    std::vector<uint16_t> mlp_hist;   // [n_visits * 3 * hidden]

    void init(int nv, int kvd, int hid) {
        n_visits = nv;
        kv_dim = kvd;
        hidden = hid;
        k_hist.assign(static_cast<size_t>(nv) * 3 * kvd, 0);
        v_hist.assign(static_cast<size_t>(nv) * 3 * kvd, 0);
        attn_hist.assign(static_cast<size_t>(nv) * 3 * hid, 0);
        mlp_hist.assign(static_cast<size_t>(nv) * 3 * hid, 0);
    }

    void reset() {
        std::fill(k_hist.begin(), k_hist.end(), uint16_t(0));
        std::fill(v_hist.begin(), v_hist.end(), uint16_t(0));
        std::fill(attn_hist.begin(), attn_hist.end(), uint16_t(0));
        std::fill(mlp_hist.begin(), mlp_hist.end(), uint16_t(0));
    }

    size_t bytes() const noexcept {
        return (k_hist.size() + v_hist.size() + attn_hist.size() + mlp_hist.size()) * sizeof(uint16_t);
    }

    // Read 3 lags [3, C] into fp32 scratch, run step, write back BF16
    static void load_3lag(const uint16_t* src, float* dst, int C) noexcept {
        for (int i = 0; i < 3 * C; ++i) dst[i] = bf16_to_f32(src[i]);
    }
    static void store_3lag(const float* src, uint16_t* dst, int C) noexcept {
        for (int i = 0; i < 3 * C; ++i) dst[i] = f32_to_bf16(src[i]);
    }
};

// ---- Batched Step Descriptor (coalesces 1..64 active requests + chunked prefill + DSpark verify into one 48-visit pass!) ----
struct StepBatch {
    int n_tokens = 0;
    std::vector<int32_t> slot_ids;    // [n_tokens] slot index in [0..63]
    std::vector<int32_t> pos;         // [n_tokens] sequence position in slot
    std::vector<int32_t> token_ids;   // [n_tokens] input token id (ignored if img_embed_idx[i] >= 0)
    std::vector<int32_t> img_embed_idx; // [n_tokens] -1 for text token, else row index in img_embeds
    const float* img_embeds = nullptr;  // [n_img_rows, hidden] (bypasses embed_norm!)
    std::vector<uint8_t> want_logits; // [n_tokens] 1 if logits row should be written to logits_out
    bool capture_taps = false;        // 1 to capture DSpark taps [5, 23, 41, 48] into slot state
    // 1 when a wanted row belongs to a request that samples (temperature > 0, with top-k / top-p / min-p): its candidates must come from
    // the exact full-vocabulary logits. A backend with an approximate screen (HIP R9700 FAST: Q4 unembed screen) uses the screen only
    // for greedy rows (temperature 0) and for drafting. Set by the serve loop; every other backend ignores it.
    bool sampled_rows = false;

    void clear() {
        n_tokens = 0;
        slot_ids.clear();
        pos.clear();
        token_ids.clear();
        img_embed_idx.clear();
        want_logits.clear();
        img_embeds = nullptr;
        capture_taps = false;
        sampled_rows = false;
    }

    void push(int32_t slot, int32_t position, int32_t tok, bool logits, int32_t img_idx = -1) {
        slot_ids.push_back(slot);
        pos.push_back(position);
        token_ids.push_back(tok);
        img_embed_idx.push_back(img_idx);
        want_logits.push_back(logits ? 1 : 0);
        ++n_tokens;
    }

    int count_logits() const noexcept {
        int n = 0;
        for (uint8_t w : want_logits) n += (w != 0);
        return n;
    }
};

struct TapCapture {
    // Optional host capture of [4, n_tokens, hidden] for visits [5, 23, 41, 48]
    std::vector<float> taps[4];
};

}  // namespace ink2
