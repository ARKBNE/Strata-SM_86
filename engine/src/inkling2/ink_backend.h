// engine/src/inkling2/ink_backend.h - Pluggable Backend ABI for strata-inkling (CPU / CUDA / HIP / Metal / SYCL)
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "ink_batch.h"
#include "ink_manifest.h"
#include "strata/photon/photon_sidecar.hpp"

namespace ink2 {

struct ImageRec;  // defined in ink_vision.h

// DFlash 2 is the only drafter of Inkling 2 Mini on every GPU backend (owner, 2026-11-26): a model file's embedded DSpark is not used there; the CUDA backend drafts with DFlash 2 (its sidecar file),
// the other GPU backends run with their own DFlash 2 port or without a drafter (as --draft off). One exception (owner, 2026-11-27): the CPU-only engine (ink_cpu_backend.cpp) keeps its built-in DSpark as in 0.2.22, it has no DFlash 2 port.
// STRATA_INK_DRAFTER=dspark asks for the dormant DSpark code by name on the others (measurements).
inline bool dormant_dspark_allowed() {
    const char* e = std::getenv("STRATA_INK_DRAFTER");
    if (!e) return false;
    std::string s(e);
    for (auto& ch : s) ch = (char)((ch >= 'A' && ch <= 'Z') ? ch - 'A' + 'a' : ch);
    return s == "dspark";
}

struct BackendOpts {
    int max_ctx = 131072;    // 128K on every card (owner, 2026-12-02); the plan lowers it with a line when the card cannot hold it
    int parallel = 1;            // 1..64 concurrent slots
    int chunk = 512;             // prompt tokens per step; the CUDA backend picks a larger one by itself while chunk_auto (see strata/core/ink_chunk.hpp)
    bool chunk_auto = true;      // false once --chunk is given; only the CUDA backend reads it, every other backend uses chunk as it is
    int gpu_index = 0;
    int gpus = 1;                // 1..4 (--gpus 2 / --gpus 0,1 / --layer-split auto)
    std::vector<int> gpu_ids;    // optional explicit GPU ordinals (--gpus 0,1 / --devices 0,1 / IK2_GPUS)
    double ep_split = 0.5;       // GPU 1 expert share in (0, 1) (--ep-split / IK2_EP_SPLIT)
    std::string layer_split;     // "", "auto", or "K1,K2,..." (2..4 GPUs pipeline layer split, zero duplicated KV/experts!)
    int vram_reserve_mib = -1;   // >= 0 reserves N MiB free VRAM & activates hybrid offload (#6520)
    int cpu_threads = 0;         // > 0 activates CUDA-Graph mapped-memory doorbell NUMA CPU expert pool (#6520)
    int threads = 0;             // 0 = auto
    double vram_experts_gb = -1.0; // <0 = auto (3x loop-weighted vram_load_order!)
    double ram_experts_gb = -1.0;  // <0 = auto, 0 = GPU+SSD only (bounded 1-2 GiB DMA ring, 0 host arena)
    bool ssd_experts = false;      // first-class GPU+SSD / CPU+SSD direct NVMe streaming mode
    KvDtype kv_dtype = KvDtype::FP16;
    bool kv_dtype_auto = true;   // default lossless FP16; Host KV Offload handles VRAM capacity (#552)
    std::string kv_offload = "auto"; // "auto" | "on" | "off" (zero-copy mapped pinned host global KV spill)
    bool kv_prealloc = false;    // --kv-prealloc / STRATA_INK_KV_PREALLOC=1 (CUDA, one slot): map the whole max_ctx of the global K/V at start-up, so nothing grows at run time; refuse to start if it does not fit
    bool enable_dspark = true;
    bool draft_forced = false;   // --draft on (or STRATA_INK_DFLASH2_FORCE=1): load the drafter even when it would take the model out of full residency (strata/core/ink_draft_rule.hpp)
    int spec_beam = -1;          // --draft-beam N: 1 = one linear chain (the block drafter), 4 = the beam tree (default); < 0 = STRATA_INK_SPEC_BEAM or 4
    double spec_cost = -1.0;     // --draft-cost R: the MoE share of a verify step in the window-size model (default 4.2)
    double spec_plain = -1.0;    // --draft-plain X: > 0 lets a step fall back to one plain token when the drafter's expected tokens do not pay for the window (1.0 = break-even)
    bool spec_adapt = false;     // --draft-adapt: per request, drafting goes off for 40 steps when its measured gain falls below 0.93 (all backends, see ink_serve.h)
    std::string dspark_path;     // optional external mtp.safetensors or dspark-*.gguf
    std::string vision_path;
    std::string vision_reader = "auto";  // --vision-reader auto|gpu|cpu: which reader pictures use (ink_vision_policy.h); auto = the 24 GB rule on the card's real memory
    int vision_idle_s = -1;      // --vision-idle-s N: seconds without a picture before the NVIDIA GPU reader gives its memory back (< 0 = 120, 0 = never)
};

struct BackendStats {
    size_t vram_experts_loaded = 0;
    size_t ram_experts_loaded = 0;
    size_t total_experts = 0;
    size_t vram_used_bytes = 0;
    size_t vram_total_bytes = 0;
    int active_slots = 0;
    int max_slots = 1;
    KvDtype kv_dtype = KvDtype::FP16;
    uint64_t expert_selections = 0;   // routed experts counted on the batched path (decode), 0 when the backend does not count
    uint64_t expert_misses = 0;       // of those, the ones not in the card
};

// Candidate rows of forward_batch_cand: row r (in the order of the wanted-logits rows) holds `k` = min(kInkCandidates, vocab)
// ids and logits in val / idx [r * kInkCandidates + 0 .. k), and finite[r] (1 = every 67th logit of the row is finite).
struct CandRows {
    int rows = 0;
    int k = 0;
    std::vector<float> val;
    std::vector<int32_t> idx;
    std::vector<uint8_t> finite;
};

class InkBackend {
public:
    virtual ~InkBackend() = default;

    virtual const char* backend_name() const noexcept = 0;
    virtual std::string device_info() const = 0;
    virtual BackendStats stats() const = 0;
    virtual int effective_max_ctx() const { return 0; }
    virtual int effective_chunk() const { return 0; }     // the prefill chunk the backend really runs with (0: opts.chunk)
    // The last forward_batch failed only because the global K/V could not grow (no room in the card, none to spill to): the engine is fine, the
    // requests whose positions reach kv_capacity_tokens() are the ones to end (#6905); every other failure is fatal.
    virtual bool last_failure_is_kv_growth() const { return false; }
    virtual int kv_capacity_tokens() const { return 0; }
    // #6770: the context (tokens, one slot) the card can hold NOW: what is mapped plus what the free video memory still takes (CUDA, K/V in virtual memory, --kv-offload off). 0 = no such limit.
    // A prompt at or above it is refused at the start with a message instead of ending with no tokens when the K/V cannot grow (another program took video memory after the plan).
    virtual int kv_reachable_tokens() { return 0; }

    // Load Section 1 trunk + DSpark + 3x loop-weighted Section 4 experts into device/host memory
    virtual bool init(const InkModelFile& model, const BackendOpts& opts, std::string& err) = 0;

    // Slot lifecycle (0 <= slot < opts.parallel)
    virtual bool alloc_slot(int slot, int max_ctx, KvDtype kv_dtype, std::string& err) = 0;
    virtual void free_slot(int slot) = 0;
    virtual void reset_slot(int slot) = 0;
    // Speculative rollback: restore KV + ShortConv state to `keep_len` (requires snapshot taken before verify!)
    virtual void snapshot_slot(int slot) = 0;
    virtual void rollback_slot(int slot, int keep_len) = 0;

    // Optional prompt-end conversation checkpoint (#6627): saves/restores SWA KV + ShortConv + DSpark state at `seq_len`
    // so multi-turn chats and exact repeats reuse the cached prompt even when hidden thinking or trailing tokens diverge.
    virtual bool save_prompt_checkpoint(int slot, int seq_len) {
        (void)slot; (void)seq_len;
        return false;
    }
    virtual bool restore_prompt_checkpoint(int slot, int seq_len) {
        (void)slot; (void)seq_len;
        return false;
    }

    // #7620 (opt-in, --slot-cache-mib): park a slot's conversation in host RAM before another request overwrites it, and put it back later.
    // park_slot(slot, seq_len) takes the slot's valid prompt-end checkpoint at `seq_len` (the one save_prompt_checkpoint made: ShortConv, SWA rings,
    // drafter state) and COPIES the global K/V of positions [0, seq_len) out; the slot's own checkpoint is gone afterwards. It returns null when the
    // backend cannot (no checkpoint at seq_len, layer split, no host memory). unpark_slot(slot, seq_len, st) writes the K/V back into the slot's
    // global K/V and restores the checkpoint, exactly what restore_prompt_checkpoint does for a slot whose K/V is intact; the slot then holds the
    // conversation as it was at seq_len, and the checkpoint stays valid for the next request. false: nothing was changed that matters (the caller
    // reads the prompt from the start).
    struct ParkedState {
        virtual ~ParkedState() = default;
        virtual size_t bytes() const = 0;
        // 0.2.25 item 1 (--conversation-cache-dir): the state as bytes for a file; false = this state cannot be written (nothing is written, the turn reads cold)
        virtual bool serialize(std::vector<uint8_t>& out) const { (void)out; return false; }
    };
    // The same state back from bytes serialize() made (null: not this engine's layout, damaged, or not supported).
    virtual std::unique_ptr<ParkedState> parked_from_bytes(const uint8_t* p, size_t n) { (void)p; (void)n; return nullptr; }
    // What the bytes of a parked state mean on THIS backend: the layout parts a file must match to be restored here (K/V type and layout, window, drafter state).
    // "" = this backend / load cannot export a conversation (layer split, elastic tiers ...): no file is written, none is read.
    virtual std::string conversation_identity() const { return std::string(); }
    // Whether this load can park a conversation at all (park_slot / unpark_slot do something): the CUDA backend without a layer split, the mock. The serve loop reports and uses a
    // --slot-cache-mib budget only when it can: the host asks the title only when the engine says it keeps the chat (a load that cannot answers slot_cache_mib=0).
    virtual bool can_park() const { return false; }
    virtual std::unique_ptr<ParkedState> park_slot(int slot, int seq_len) {
        (void)slot; (void)seq_len;
        return nullptr;
    }
    virtual bool unpark_slot(int slot, int seq_len, ParkedState& st) {
        (void)slot; (void)seq_len; (void)st;
        return false;
    }

    // Separate shared-prefix snapshot; valid only while this slot's global KV prefix is intact.
    virtual bool supports_shared_checkpoint() const { return false; }
    virtual bool save_shared_checkpoint(int slot, int seq_len) {
        (void)slot; (void)seq_len;
        return false;
    }
    virtual bool restore_shared_checkpoint(int slot, int seq_len) {
        (void)slot; (void)seq_len;
        return false;
    }

    // Returns true when the on-device DSpark drafter is initialized and ready to serve drafts (#6633).
    virtual bool dspark_ready() const { return false; }

    // The serve loop tells the backend where a request's prompt ends (called once per request after reset_slot, before the first prefill batch). A drafter that keeps
    // a sliding window of the context (DFlash 2) can skip the prompt rows older than its window; default: ignored.
    virtual void hint_prompt_len(int slot, int prompt_len) { (void)slot; (void)prompt_len; }

    // Opt-in router tail skip (lane TAILSKIP, 2026-11-26; spec syntax in cuda/ink_tail_skip.cuh). Off by default; only the CUDA backend has it.
    // set_tail_skip("off") switches it off. tail_stats() returns [48 visits][10] counters (see kInkTailStatW) and can reset them.
    virtual bool set_tail_skip(const std::string& spec, std::string& err) { (void)spec; err = "this backend has no tail skip"; return false; }
    virtual bool tail_stats(std::vector<uint64_t>& out, bool reset) { (void)out; (void)reset; return false; }
    // calibration (spec calib=1): per layer the sum of the dropped experts' weighted outputs [24 x 2304] and the number of dropped slots [24]; reset zeroes them
    virtual bool tail_calib(std::vector<double>& sum, std::vector<uint64_t>& cnt, bool reset) { (void)sum; (void)cnt; (void)reset; return false; }

    // Batched 48-visit forward across 1..64 active slots!
    // logits_out: [batch.count_logits(), vocab_unpadded] FP32 (already softcapped by 30*tanh(z/30) and sliced to 200058).
    virtual bool forward_batch(
        const StepBatch& batch,
        float* logits_out,
        TapCapture* taps_out,
        std::string& err) = 0;

    // The same step, but a row of logits is not copied to the host: the backend returns, per wanted row, the kInkCandidates best
    // token ids with their logits (larger logit first, the smaller id first on equal logits - the order the sampler uses) and a
    // flag telling whether the row's every 67th logit is finite (what the host check looked at).  That is 128 x 8 bytes per row
    // instead of 200058 x 4, which is what limits many concurrent slots.  Exact by construction: the values are the very floats
    // forward_batch would have copied.  A backend that cannot do it returns false from supports_candidates() (the default).
    static constexpr int kInkCandidates = 128;
    virtual bool supports_candidates() const noexcept { return false; }
    // true when this backend runs its card's opt-in fast kernel set (--fast-kernels / STRATA_INK_FAST_KERNELS=1): today the HIP R9700 only.
    virtual bool fast_kernel_set_active() const noexcept { return false; }
    // true when the card table asks for candidate rows in the --bench decode loop (RTX 50 fast mode); false everywhere else, so --bench is the shipped loop.
    virtual bool prefers_candidate_rows() const noexcept { return false; }
    virtual bool forward_batch_cand(const StepBatch& batch, CandRows& out, std::string& err) {
        (void)batch; (void)out;
        err = "this backend does not return candidate rows";
        return false;
    }

    // On-device DSpark Block-8 Recurrent Markov drafting for one slot.
    // Returns number of drafted tokens (0..max_draft, typically up to 7); returns 0 if unavailable/disabled.
    virtual int dspark_draft(
        int slot,
        int32_t anchor_tok,
        int anchor_pos,
        int max_draft,
        int32_t* out_draft_ids,
        std::string& err) {
        (void)slot; (void)anchor_tok; (void)anchor_pos; (void)max_draft; (void)out_draft_ids; (void)err;
        return 0;
    }

    // The one drafter rule (strata/core/ink_draft_rule.hpp): true when the step at `ctx_pos` is a plain step (no drafting at all: neither the fused tree step nor the
    // dspark_draft + forward_batch path). The serve loop skips its whole single-stream drafting block on it. Default false (no rule).
    virtual bool draft_plain_now(int ctx_pos) const { (void)ctx_pos; return false; }

    // Optional fused on-device greedy speculative step (W=4 Adaptive Beam Tree + zero-logits-D2H verify + commit).
    // Returns n_emit in 1..min(8, max_emit) on success, 0 to fall back to dspark_draft + forward_batch, or -1 on error.
    virtual int dspark_spec_step_greedy(
        int slot,
        int32_t anchor_tok,
        int anchor_pos,
        int max_emit,
        int32_t* out_emitted,
        int* out_drafted,
        std::string& err) {
        (void)slot; (void)anchor_tok; (void)anchor_pos; (void)max_emit;
        (void)out_emitted; (void)out_drafted; (void)err;
        return 0;
    }

    // ---- One multi-user (C2..C64) drafting hook for every RTX 50 card (sm_120 family) ----
    // The card table (cuda/ink_sm120_cfg.cuh) decides whether a backend offers it and how; every default here is "not offered",
    // so the serve loop runs its original path on any other backend and on every card with the switches off.
    // supports_batched_dspark(): true only when dspark_spec_step_batched_greedy() may be called.
    virtual bool supports_batched_dspark() const noexcept { return false; }
    // batched_dspark_prefill_first(): true when all queued prompts should be read before batched decode starts (small-VRAM cards).
    virtual bool batched_dspark_prefill_first() const noexcept { return false; }
    // max_macro_prefill_tokens(): the largest single-slot prefill step the backend wants for C1 (0 = the generic chunk size).
    virtual int max_macro_prefill_tokens() const noexcept { return 0; }
    // Batched multi-slot greedy speculative step (B >= 2 concurrent slots verified in one pass).
    // out_emitted is [B * max_stride], out_n_emit / out_drafted [B]; max_stride is 8.
    // Returns total emitted tokens across all B slots (> 0) on success, 0 to fall back to plain forward_batch, or -1 on error.
    virtual int dspark_spec_step_batched_greedy(
        int B,
        const int* slots,
        const int32_t* anchor_toks,
        const int* anchor_pos,
        const int* max_emits,
        int max_stride,
        int32_t* out_emitted,
        int* out_n_emit,
        int* out_drafted,
        std::string& err) {
        (void)B; (void)slots; (void)anchor_toks; (void)anchor_pos; (void)max_emits;
        (void)max_stride; (void)out_emitted; (void)out_n_emit; (void)out_drafted; (void)err;
        return 0;
    }

    // Optional GPU Vision ViT encoder: returns true if encoded on device, false to fall back to CPU ViT.
    virtual bool encode_image(const ImageRec& img, std::vector<float>& out_embeds, std::string& err) {
        (void)img; (void)out_embeds; (void)err;
        return false;
    }

    // The memory of the main card as the backend sees it (bytes; 0 = unknown), for the picture-reader rule (ink_vision_policy.h).
    virtual size_t primary_device_bytes() const { return stats().vram_total_bytes; }

    // An elastic GPU resource (the NVIDIA picture reader) that should be given back after idle: milliseconds until the release is due (< 0: nothing is held).
    // The serve loop calls it while no request is active and, when it is due, idle_release().  Both default to nothing held.
    virtual int idle_release_in_ms() const { return -1; }
    virtual void idle_release() {}

    // Verify Section 5 selfcheck / golden ops parity on this backend
    virtual bool selfcheck(std::string& err) = 0;

    // Optional opt-in hooks (all default off/no-op unless a backend explicitly opts in):
    // (Batched multi-slot speculative verify is the one hook above, supports_batched_dspark / dspark_spec_step_batched_greedy; the HIP R9700 and Strix backends implement that one.)
    // 1. On-GPU lossless multi-branch stochastic speculative step (temperature > 0, zero full-vocab D2H).
    virtual bool supports_sampled_spec() const noexcept { return false; }
    virtual int dspark_spec_step_sampled(
        int slot,
        int32_t anchor_tok,
        int anchor_pos,
        int max_emit,
        float temperature,
        int top_k,
        float top_p,
        float min_p,
        uint64_t rng_seed,
        uint64_t rng_offset,
        int32_t* out_emitted,
        int* out_drafted,
        std::string& err) {
        (void)slot; (void)anchor_tok; (void)anchor_pos; (void)max_emit;
        (void)temperature; (void)top_k; (void)top_p; (void)min_p;
        (void)rng_seed; (void)rng_offset; (void)out_emitted; (void)out_drafted; (void)err;
        return 0;
    }

    // 2. Single-pass prefill async prompt-checkpoint mode (avoids synchronous prompt_len-1 prefill split).
    virtual bool prefers_async_prompt_ckpt() const noexcept { return false; }

    // 3. Default prefill token cap while other concurrent slots are actively decoding (0 = uncapped).
    virtual int preferred_prefill_cap_with_decoders() const noexcept { return 0; }

    // 3b. Many prompts queued at once (a burst of simultaneous users): the serve loop splits its per-step token budget over every prefilling
    // slot, which leaves a few tokens per slot, and a backend that runs one forward per slot pays its whole fixed cost (every layer's weights
    // read once) for each of those few tokens.  A backend returns N > 0 here to have the loop serve fewer slots per step, oldest first, with at
    // least N prompt tokens each (0 = the budget is split over all of them, as before).
    virtual int min_prefill_tokens_per_slot() const noexcept { return 0; }

    // 4. Optional BCO pre-warm hook for streaming prefix KV warming into an idle slot.
    virtual bool supports_bco_prewarm() const noexcept { return false; }
    virtual bool bco_prewarm(int slot, const int32_t* ids, int count, std::string& err) {
        (void)slot; (void)ids; (void)count; (void)err;
        return false;
    }
};

// Factory functions (CPU always built; GPU backends plug in via CMake compile definitions!)
std::unique_ptr<InkBackend> make_cpu_backend();

// ---- PHOTON: the sidecar of a run, handed to the backend that runs it (docs/photon-investigation.md §3.6) ----------
//
// `strata-inkling` owns the container: it opens the `.photon`, cuts the sidecar member out, checks it and reads it
// (`ink_main.cpp`, the `photon_state == 2` block).  The backends keep the four members the adapter reads
// (`ink_cpu_backend.cpp` 1356-1360, `cuda/ink_cuda_backend.cu` 3105-3111) and nothing in this header knows the
// tensors' names or shapes, so the hand-over is two declarations and one dispatcher rather than a new virtual: the
// ABI of this file does not move in this work (owner, 2026-12-15, Step 2), and a backend of an engine that has no
// PHOTON path answers `false` untouched.
//
// **Every declaration here is `extern`, and the two definitions are no longer in an anonymous namespace**
// (ink_cpu_backend.cpp 1451-1490, cuda/ink_cuda_backend.cu 3125-3160): a function of an anonymous namespace has
// internal linkage, so the dispatcher's call would have been to a different function than the one `CpuBackend` names
// as its friend, and the link failed on it (measured: `LNK2019 … ink_cpu_backend_set_photon_sidecar` from
// `ink_main.cpp.obj`).  With `extern` on both sides the CUDA pair - which the `strata_inkling_cuda` shared library
// defines - is one function across that boundary as well, and the hand-over needs no virtual on `InkBackend`, so the
// ABI of this file still does not move.
#ifdef INKLING_ENABLE_CUDA
extern bool ink_cuda_backend_set_photon_sidecar(InkBackend* b, const strata::photon::SidecarTensors& sc);
extern bool ink_cuda_backend_photon_report(const InkBackend* b, uint64_t& steps, bool& applied, std::string& why);
#endif
extern bool ink_cpu_backend_set_photon_sidecar(InkBackend* b, const strata::photon::SidecarTensors& sc);
extern bool ink_cpu_backend_photon_report(const InkBackend* b, uint64_t& steps, bool& applied, std::string& why);

// ---- 作業 4: the position the serve loop reads next, after a chunk rollover -------------------------------
//
// `forward_batch()` moves three figures together at a rollover - `SlotKvPages::seq_len` through `discard_after()`, the
// short-conv history through `restore_shortconv_at_cut()` and the hierarchy's own counters - and the one figure it
// CANNOT move is `ActiveReq::cur_pos` (`ink_serve.h` 478): the batch is built from it (`batch.push(s, rq.cur_pos, …)`,
// 1484) and the loop raises it after every step (1248, 1253, 1375, 1669), so a drop inside the backend leaves the
// next decode step at the position the dropped chunk reached.  That is the reference's counter being wrong by `chunk`
// on every rollover (`docs/photon-context-hook.md` §6.4 item 3).
//
// The shape is the same as the two above - a free function over `InkBackend`, recognised by `backend_name()`, so the
// ABI of this header does not move - and the question is the interface's own: **where does this slot's sequence now
// end.**  A backend without a PHOTON path answers `false` untouched, which is the whole of what keeps `--photon off`
// and every run without a container on the shipped path: the caller reads `cur_pos` and moves it as it always has.
extern bool ink_photon_slot_seq_len(const InkBackend* b, int slot, int& seq_len);

// ---- PHOTON redesign (ink_photon_session.h, `.ai_note/plan-photon-redesign.md` 3.2, 2026-12-17) ------------------
//
// The two-session design of the reference needs three things of a backend, and two of them are new:
//   1. feed embedding rows instead of token ids - already there: `StepBatch::img_embed_idx` / `img_embeds`;
//   2. the output-norm hidden state of the last position a slot ran (`photon_last_hidden`);
//   3. the normalised embedding of a token, for `summarize()` (`photon_embed_rows`).
// Free functions recognised by `backend_name()`, like the hand-over above, so the ABI does not move.  The CPU pair is
// defined in ink_cpu_backend.cpp, the CUDA trio in cuda/ink_cuda_backend.cu (step 4 of the plan).  The CPU backend
// keeps every slot's last row unconditionally (one 9 KiB copy per step); the card copies it down only while a session
// asked for it (`ink_photon_keep_hidden(b, true)`), because that copy needs a stream sync per forward.
extern bool ink_cpu_backend_photon_last_hidden(const InkBackend* b, int slot, std::vector<float>& out);
extern bool ink_cpu_backend_photon_embed_rows(const InkBackend* b, const int32_t* tokens, int n, float* out);
#ifdef INKLING_ENABLE_CUDA
extern bool ink_cuda_backend_photon_last_hidden(const InkBackend* b, int slot, std::vector<float>& out);
extern bool ink_cuda_backend_photon_embed_rows(const InkBackend* b, const int32_t* tokens, int n, float* out);
extern bool ink_cuda_backend_photon_keep_hidden(InkBackend* b, bool on);
#endif

inline bool ink_photon_last_hidden(const InkBackend* b, int slot, std::vector<float>& out) {
    out.clear();
    if (b == nullptr) return false;
    const std::string name = b->backend_name();
    if (name == "cpu") return ink_cpu_backend_photon_last_hidden(b, slot, out);
#ifdef INKLING_ENABLE_CUDA
    if (name.compare(0, 4, "cuda") == 0) return ink_cuda_backend_photon_last_hidden(b, slot, out);
#endif
    return false;
}

inline bool ink_photon_embed_rows(const InkBackend* b, const int32_t* tokens, int n, float* out) {
    if (b == nullptr) return false;
    const std::string name = b->backend_name();
    if (name == "cpu") return ink_cpu_backend_photon_embed_rows(b, tokens, n, out);
#ifdef INKLING_ENABLE_CUDA
    if (name.compare(0, 4, "cuda") == 0) return ink_cuda_backend_photon_embed_rows(b, tokens, n, out);
#endif
    return false;
}

/// Ask the backend to keep each slot's last output-norm row from now on.  `true` when the backend does so (the CPU
/// backend always does, so it answers `true` without a change); `false` for a backend without the primitive.
inline bool ink_photon_keep_hidden(InkBackend* b, bool on) {
    if (b == nullptr) return false;
    const std::string name = b->backend_name();
    if (name == "cpu") return true;
#ifdef INKLING_ENABLE_CUDA
    if (name.compare(0, 4, "cuda") == 0) return ink_cuda_backend_photon_keep_hidden(b, on);
#endif
    (void)on;
    return false;
}

/// Which of the two backends of this tree is `b`, by `backend_name()` - the interface's own question, so no RTTI.
///
/// `ink_photon_backend_name()` answers the name a PHOTON run's sidecar can be handed to (`"cpu"`, and the three
/// names one CUDA class reports: `"cuda"`, `"cuda-ep2"`, `"cuda-ls"`); `""` is a backend of another engine, which is
/// not an error - the hand-over simply has nobody to go to.  The name is copied out rather than pointed at, because
/// the interface answers a `const char*` of an object that does not outlive the call.
inline std::string ink_photon_backend_name(const InkBackend* b) {
    if (b == nullptr) return std::string();
    const std::string name = b->backend_name();
#ifdef INKLING_ENABLE_CUDA
    if (name.compare(0, 4, "cuda") == 0) return name;
#endif
    if (name == "cpu") return name;
    return std::string();
}

/// The sidecar of a run to the backend that runs it, and `true` when the backend took it.
///
/// `false` for a null backend, for a backend of another engine and - a case worth naming - for a backend whose PHOTON
/// path was compiled out: the run then prints the line of `ink_photon_handover_note()` instead of assuming the
/// hierarchy is on its way.  **A run without a sidecar never calls this at all**, which is what keeps `--photon off`
/// byte-identical: `photon_sidecar_given_` stays false in every backend and the adapter is never reached.
inline bool ink_photon_set_sidecar(InkBackend* b, const strata::photon::SidecarTensors& sc) {
    if (b == nullptr) return false;
    const std::string name = b->backend_name();
#ifdef INKLING_ENABLE_CUDA
    if (name.compare(0, 4, "cuda") == 0) return ink_cuda_backend_set_photon_sidecar(b, sc);
#endif
    if (name == "cpu") return ink_cpu_backend_set_photon_sidecar(b, sc);
    return false;
}

/// What the last PHOTON call of `b` answered: `steps` forwards that asked, `applied` whether the last one ran the
/// hierarchy, `why` its sentence.  `false` for the same three cases as above, and then the three arguments are left
/// as they came in.
inline bool ink_photon_report(const InkBackend* b, uint64_t& steps, bool& applied, std::string& why) {
    if (b == nullptr) return false;
    const std::string name = b->backend_name();
#ifdef INKLING_ENABLE_CUDA
    if (name.compare(0, 4, "cuda") == 0) return ink_cuda_backend_photon_report(b, steps, applied, why);
#endif
    if (name == "cpu") return ink_cpu_backend_photon_report(b, steps, applied, why);
    return false;
}

/// One line for a PHOTON run whose sidecar the backend did not take, with the backend's own name in it.  "" when the
/// hand-over went to a backend that has a PHOTON path, so a log never carries a line that says nothing happened.
inline std::string ink_photon_handover_note(const InkBackend* b) {
    if (b == nullptr) return "the backend is null, so the sidecar had nobody to go to";
    if (!ink_photon_backend_name(b).empty()) return "";
    return std::string("the sidecar was read but \"") + b->backend_name() +
           "\" has no PHOTON path in this build, so the run keeps the plain path";
}

#ifdef INKLING_ENABLE_CUDA
std::unique_ptr<InkBackend> make_cuda_backend();
// true when the GPU can run the Q8_0 dense path (int8 tensor-core GEMM: compute capability 8.0 or newer)
bool ink_cuda_q8f_supported(int gpu_index);
// true when the GPU can run a compact GGUF trunk (Q8_ROW attention and unembed, host embedding): compute capability 6.1 or newer
bool ink_cuda_compact_trunk_supported(int gpu_index);
#endif
#ifdef INKLING_ENABLE_EP_CUDA
std::unique_ptr<InkBackend> make_ep_cuda_backend();
#endif
#ifdef INKLING_ENABLE_HIP
std::unique_ptr<InkBackend> make_hip_backend();
#endif
#ifdef INKLING_ENABLE_METAL
std::unique_ptr<InkBackend> make_metal_backend();
#endif
#ifdef INKLING_ENABLE_SYCL
std::unique_ptr<InkBackend> make_sycl_backend(const BackendOpts* opts = nullptr);
// true when the selected Intel GPU is an Arc Battlemage card (the --turbo trunk compaction is for those only)
bool ink_sycl_is_battlemage(int gpu_index);
#endif

inline std::unique_ptr<InkBackend> make_default_backend(bool force_cpu = false, const BackendOpts* opts = nullptr) {
    (void)opts;
    if (!force_cpu) {
#ifdef INKLING_ENABLE_CUDA
        // Primary InkCudaBackend natively supports .strata, .gguf, safetensors, FP16/FP8/K8V8/K8V4 KV,
        // hybrid offload + GPU+SSD streaming, Dual-GPU EP, AND multi-GPU --layer-split!
        return make_cuda_backend();
#elif defined(INKLING_ENABLE_EP_CUDA)
        return make_ep_cuda_backend();
#elif defined(INKLING_ENABLE_HIP)
        return make_hip_backend();
#elif defined(INKLING_ENABLE_METAL)
        return make_metal_backend();
#elif defined(INKLING_ENABLE_SYCL)
        return make_sycl_backend(opts);
#endif
    }
    return make_cpu_backend();
}

}  // namespace ink2
