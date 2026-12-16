# Where the `prefix`-long context enters the base model (Strata-SM_86)

Status: **written for a decision, not decided.** No code changed for this page; the three options below are open
(`docs/photon-investigation.md` §3.6 item 2, owner item 3 of 2026-12-15). Every figure on this page is one of:
 
- **a fact of the reference** - a line of the copy of PHOTON Rebuilt fetched over HTTPS into `build/photon-ref/` on
  2026-12-15 (a scratch folder git ignores, so the paths below name files and not committed content), read there and
  recorded in [`docs/photon-references.md`](photon-references.md) §2, named by file and line; or
- **a fact of this tree** - a line of `engine/`, named the same way; or
- **inference**, and marked as such.

Nothing here is a measurement of a run. No card, no model file, no decode was used.

The question in one line: *`hiergen()` returns a context of `prefix` rows of `width` values (`out.ctx`, 16 x 2304 at
the Inkling sidecar's own geometry) - which tensor of the base model are those rows read as, at which point of a
forward, and how?*

---

## 0. The three options, as this tree would read them

The labels are the ones §3.6 already uses. They are restated here with the tensor each one names, because the labels
alone do not say what a code reader would do.

| option | the tensor it reads | where in a forward | what "read" means |
|---|---|---|---|
| **(a)** prefill-only injection | `out.ctx` as it is: 16 rows of `width` floats, the sidecar's own arithmetic | once per chunk, before that chunk's first real token; never again for that chunk | the 16 rows are the chunk's first positions' input |
| **(b)** the token-embedding position | the **same** 16 rows, put where a token lookup would have put its row | inside the embed step, at the head of every forward | the rows replace `token_embd[id]` for 16 positions |
| **(c)** after the embed norm, at `d_h_norm` / `cur` | the **same** 16 rows, added to or spliced in front of the rows the embed step wrote | at `d_cur` on the card (`ink_kernels.cuh` 17), at `cur` on the CPU (`ink_cpu_backend.cpp` 427-440) | the rows join the residual before the first visit |

**What all three share, and it is the largest part of the work.** `hiergen()` takes the whole prompt at once
(`engine/src/photon/photon_hiergen.cpp` 107-108) and cuts it into `ceil((n - tail) / chunk)` chunks (152). It has no
per-chunk loop, no rollover and no per-chunk state, so **a context of the second chunk does not exist today**:
`out.ctx` is one row block for the whole prompt, and `out.lat32` holds every chunk's latents at once (246). The
reference, by contrast, re-runs `hierarchy.condition(coarse.hidden())` on **every** rollover
(`build/photon-ref/hiergen_model.h` 673, called at 728, 783, 830 and 939) and feeds the result into a fresh
`prefill_latents()` (693). So whichever option is chosen, the per-chunk half of the work is the same work; the choice
decides **where the rows go**, not whether they are produced.

**The one line that is the same in all three:** the sidecar's `converter_*` tensors are read at `width` in every case
(`photon_sidecar.hpp` 24-27: `converter_down (width, rank)`, `converter_up (rank, width * prefix)`,
`converter_gate` / `converter_bias (width, prefix)`), and `hiergen()`'s own context block is `width * prefix` values
cut to `prefix` rows of `width` (`photon_hiergen.cpp` 262-294). The shape is not in question.

---

## 1. What each option means, tensor by tensor

### 1.1 The reference's own chain, which fixes three things for all three options

`LearnedHierarchy::condition(parent)` (`build/photon-ref/hiergen_model.h` 168-185):

1. `parent = normalize(std::move(parent), 1.0f)` - the parent row is RMS-normalised by `1.0 / max(rms, 1e-6)` (245-251);
2. `hidden = multiply(converter_down, parent)`, optional `silu` when `photon.nonlinear_mlp` is set (156-159, 171-175);
3. `expanded = multiply(converter_up, hidden)` - `converter_up` is `(rank, prefix * width)`, so this is one
   `prefix * width` row;
4. `rows[i][j] = scale * (parent[j] * converter_gate[i * width + j] + expanded[i * width + j] + converter_bias[i * width + j])`,
   `scale = photon.embedding_rms` (98), `i` over `prefix`, `j` over `width`.

The parent is `coarse.hidden()` (673) - the **encoder** session's own output row, `width` floats wide. The result is
handed to `local.prefill_latents(prefix_latents, true, use_mtp)` (693) and reaches the base model through
`llama_batch_ext_add_embd(batch, 0, {state.data(), 1, state.size()})` (`build/photon-ref/convert_unlock.cpp` 818-842,
the call at 832; the same call at 800 and 812 for a single row and for the encoder's batches). **The rows enter as
embeddings of the base model, one row per prefix position, in place of a token lookup.**

That fixes the **shape** (`prefix` rows of `width`), the **position** (only for the chunks after the first: *"The
first chunk has no preceding context. It starts directly from the original token embeddings. Later chunks receive only
P(prefix) and their own tokens, including during generation."*, 730-732) and the **channel** (embeddings). What it
does not fix is the layer, and §2 says why.

### 1.2 Option (a) - prefill only, read once per chunk

- **Tensor:** `out.ctx` exactly as `hiergen()` writes it (293-294: the first `prefix` values of the RMS-normalised
  `ctx_norm`), 16 rows of 2304 floats.
- **Layer:** none - the rows never meet the model's own tensors. They are a forward's input, like a token lookup.
- **How it is read:** as 16 positions' worth of rows in front of the chunk's own tokens, once, when that chunk starts.
- **What it needs that does not exist:** the prompt is read once, so the second chunk's context has to be produced by
  a second call. Two sub-questions come with it and neither is answered by the code: does `hiergen()` grow a
  per-chunk entry point, or does the caller slice the prompt and call it per chunk (which changes `out.chunk_count`
  and the tail rule); and the reference's own `condition()` reads `coarse.hidden()`, a row the *encoder* session
  produced - the closest thing in this engine is `out.chunks[c].down`, the chunk's `rank`-wide latent
  (`photon_hiergen.cpp` 222-226), which is **not** the same tensor and is an inference, not a fact.
- **Against the reference:** the reference re-reads the context on every rollover (657-714), so a prefill-only reading
  leaves a chunk that grows past its first token decoding with a stale context.

### 1.3 Option (b) - at the token-embedding position

- **Tensor:** the same 16 rows, placed where `token_embd[id]` would be looked up. In this tree that is the embed step
  itself: `k_ink_embed_norm` (`engine/src/inkling2/cuda/ink_kernels.cuh` 17-112) - a lookup, then an RMSNorm with
  `model.llm.embed_norm.weight` (107-111), then the image-row bypass (33-37) - writing `d_cur` `[M, kInkHidden]`; on
  the CPU the same two steps at `ink_cpu_backend.cpp` 431-440 (`decode_packed_row` + `rms_norm_f32`).
- **Layer:** the embed layer, before every visit.
- **How it is read:** the 16 rows replace the lookup for 16 positions. This is the literal reading of
  `llama_batch_ext_add_embd()` and the one the reference's own wording supports.
- **What it needs that does not exist:** a row source that is not a token id. `forward_batch()`'s only token input is
  `StepBatch::token_ids` (`ink_backend.h`, and `ink_cpu_backend.cpp` 452-456 where the ids are widened for the
  adapter), and the engine has no `llama_batch_ext`-style entry point: the whole step is one
  `backend->forward_batch(batch, logits, taps, err)`.
- **Against the reference:** it matches the channel exactly. The RMSNorm question stays open - the reference's rows
  are already normalised by `embedding_rms` before they arrive (`condition()` 181 multiplies by `scale`, and the
  context row itself went through `rmsnorm` at `photon_hiergen.cpp` 289), and a second RMSNorm with
  `embed_norm.weight` after them is a step the reference's chain does not have at that point.

### 1.4 Option (c) - after the embed norm, at `d_h_norm` / `cur`

- **Tensor:** the same 16 rows, added to or spliced in front of the rows the embed step already wrote. The buffers
  that exist today are `d_cur` (the embed output, `ink_runner.cuh` 3004, written at 6435-6438 and 6579-6582) and
  `d_h_norm` (the **final** output, `model.llm.norm.weight`, `ink_runner.cuh` 3017, written at 6552 and 6659, read by
  the head at `head_logits_from()` 8058-8074).
- **Layer:** two different ones, and the name conflates them. At `d_cur` it is the same position as (b) minus the
  lookup; at `d_h_norm` it is after all 48 visits, which is where the *hierarchy's own output* would be read if the
  hierarchy were the encoder - the opposite end of the forward.
- **How it is read:** a row-wise add or a splice, both of which this tree has kernels for (`k_ink_add`,
  `ink_kernels.cuh`; `k_ink_rms_norm` for the normalisation).
- **Against the reference:** the reference's rows are embeddings, i.e. *before* any norm of the base model. An add at
  `d_cur` puts a normalised row next to a normalised row, which is the closest of the three to the reference at the
  embed position; an add at `d_h_norm` puts it after the model has already run, which no line of the reference
  describes.
- **Inference, marked:** the `cur` buffer the adapter reads today (`ink_cpu_backend.cpp` 453-456, and the CUDA
  `photon_run_rows()` at `ink_cuda_backend.cu` 3020-3038, which copies `d_cur` to host memory) is the embed output, so
  (c)-at-`cur` reuses an input the code already has. That is a convenience of this tree, not a claim about the model.

### 1.5 A fourth reading, which is not on the table

`photon.salience` is read and shape-checked (`photon_sidecar.cpp` 144-145, 174) and used by nothing: `hiergen()`
scores a token by `chunk_weights` (`photon_hiergen.cpp` 194-200), while the reference's `summarize()` scores by
`salience` dot product over `salience_heads` slices (`hiergen_model.h` 129-154). A run that wants the reference's
pooling would need that tensor read as well - a second, independent gap, and one of the two the experiment in §5
touches.

---

## 2. What PHOTON Rebuilt's own specification says, and where it stops

Read from `build/photon-ref/` on 2026-12-15 (α1.4.1, 116 entries at `main`; the fetch is recorded in
`docs/photon-references.md` §2).

**It says a great deal about the order of the work and nothing about which tensor of the base model the rows stand
in for.**

| what is settled | the line it comes from |
|---|---|
| the context is `prefix` rows of `width` | `condition()` 177-183 |
| it is produced from the parent session's own output row, `coarse.hidden()` | 673 |
| it enters the base model as **embeddings**, one row per position, in place of a token lookup | `convert_unlock.cpp` 818-842 (832), `Session::prefill_latents()` |
| only the chunks after the first get one; the first chunk starts from the original token embeddings | 730-732 |
| it is re-read on **every** rollover, including during generation | 657-714, called at 728, 783, 830, 939 |
| the parent row is normalised before the converter, and the result is scaled by `embedding_rms` | 169, 181, 98 |

**Where it stops, and it stops exactly at the owner's question.** The session is a llama.cpp wrapper: `width =
llama_model_n_embd_inp(model)` (632) and `use_projected_hidden = embeddings && llama_model_n_embd_out(model) != width`
(634). Whether the injected rows stand in for the token embedding or for a post-norm hidden state is therefore decided
by `llama_model_n_embd_out(model)` and by which tensor the worker passes to `llama_set_embeddings()` (648-652, 827,
838, 845-856) - a fact of that worker's llama.cpp build, **not** a fact of PHOTON. `PHOTON-FORMAT.md` is the container
only, and `README.md` describes the feature around it (`--header-first`, `--compact-kv`, `--fast-prefill`,
`latent_serving_status`) without the geometry of the injection.

**One number this tree has that the reference's own reading does not.** The container's `base.gguf` header, read over
HTTP range requests on 2026-12-15 (`build/photon-hier/scratch/base-gguf-header.txt`, 747 tensor lines):
`token_embd.weight [2304, 201024] Q8_0` (line 75) and `token_embd_norm.weight [2304] F32` (line 76), i.e.
`n_embd_inp == n_embd_out == 2304 == width`. Under the reference's own rule that makes `use_projected_hidden`
**false**, so the injected rows are read as the plain input embedding and `llama_get_embeddings_ith()` is the output
path. That is a *conditional* reading - it holds if the reference's worker is a stock llama.cpp - and the condition
is not in the file.

---

## 3. What each option costs, and how verifiable each is

Every figure below is a count of lines or of positions, read from the tree. **None is a measurement.**

| | (a) prefill only | (b) at the embed position | (c) after the embed norm |
|---|---|---|---|
| new code in `engine/src/photon/` | the largest: a per-chunk entry point and a per-chunk context, because `hiergen()` is whole-prompt (107-152) | the smallest: none - the arithmetic already returns the block | the smallest: none |
| new code in the adapter / backends | a per-chunk cache and a rollover hook | a row source beside `StepBatch::token_ids`; a new entry point on `InkBackend` or a new field on `StepBatch` | a copy or a splice at `d_cur` / `cur`; `photon_run_rows()` already copies `M x 2304` floats to host memory (`ink_cuda_backend.cu` 3020-3038) |
| new state per slot | the per-chunk latents **and** a per-chunk context | the per-chunk latents only; the context is rebuilt per chunk | the per-chunk latents only; same |
| against `--photon off` identity | the flag guards the whole block, so the identity holds on both sides - `photon_sidecar_given_` false means the adapter is never reached (`ink_backend.h` 371-372) | the same: the identity is a matter of the guard, not of the option | the same |
| the CUDA Graph | a host round trip per chunk, outside the `M == 1` capture (`ink_runner.cuh` 7390) | inside the captured step if the rows are a device buffer; the capture key is `{M, is_tree, want_taps, kv_fp8}` (3146-3155), so a new input has to become part of the capture or of the graph's own memory | the same as (b), and an add at `d_cur` is one kernel inside the capture |
| verification against B0's reference | the weakest: B0's three cases are whole-prompt (`photon_hiergen_ref.py` 205-346, `CASES` 380-385), so a per-chunk reading has no stored `expected.json` to compare against | the strongest: B0 already compares `out.ctx` by name (`photon_hiergen_test`, `ctx` and `ctx_rms`), so the rows that enter the model are the rows the test agrees on | same as (b) for the rows, but the *placement* has no stored expectation - only the reference's wording |
| what could still be wrong after it passes | the stale-context case the reference avoids (657-714) | the extra RMSNorm the reference does not have at that point | the placement itself, which no line of the reference describes |

**The `--photon off` identity does not separate the three.** It is the same mechanism for all of them: the sidecar is
handed over only when a container was read (`ink_main.cpp` 1595-1608), `photon_sidecar_given_` stays false otherwise,
and neither backend's block is entered. What the identity protects is the flag, not the option.

---

## 4. The recommendation, with the facts and the inference apart

**Facts** (each one a line above, named):

1. the reference's rows enter as **embeddings**, in place of a token lookup (`convert_unlock.cpp` 818-842);
2. they are produced only after the first chunk and re-read on every rollover (`hiergen_model.h` 657-714, 730-732);
3. they are `prefix` rows of `width`, normalised, scaled by `embedding_rms` (`condition()` 168-185);
4. this tree's `hiergen()` is whole-prompt and has no per-chunk state (`photon_hiergen.cpp` 107-152);
5. this tree's embed step is a lookup plus an RMSNorm, in one kernel, on both backends
   (`ink_kernels.cuh` 17-112, `ink_cpu_backend.cpp` 431-440);
6. the container's own `base.gguf` has `token_embd` and `token_embd_norm` both of width 2304
   (`base-gguf-header.txt` 75-76), which under the reference's own rule is the plain-embedding branch.

**Inference** (mine, and testable only by a run):

- of the three, **(b) is the one the reference describes most literally**, and (c)-at-`d_cur` is the cheapest route
  to almost the same thing: both put `P(prefix)` at the embed position, and (b) puts it where a lookup would have put
  it while (c) adds it to what the lookup produced. The difference between them is one normalisation and one add.
- **(a) is the weakest match**, not because it is cheap but because it reads the context once where the reference
  reads it on every rollover - a difference the acceptance conditions would then have to live with.
- the per-chunk work of §1.1 is **larger than the choice itself**, and it is the same for all three. Choosing an
  option does not remove it; choosing it late removes the chance to test it against B0's stored `ctx`.

**What I would do, if the owner wants one answer:** start with **(b)** on the CPU path and the smallest possible
surface - a per-chunk context produced by a per-chunk call of the same arithmetic, injected at the embed position -
because it is the option whose *rows* are already agreed by `photon_hiergen_test`, and because it makes condition C a
comparison of tokens rather than of a placement. Keep (c)-at-`d_cur` as the fallback if the embed position turns out
to need an `InkBackend` change that the CUDA Graph does not survive; keep (a) only if a run shows the per-chunk
context is not affordable, and then say in the log which reference rule it breaks.

**Not recommended as a first step, and why:** a single option covering all three prefill modes at once. The three
modes (`forward_seq_allvram_macro`, `forward_seq_layer_major`, the chunked `eff_chunk_run_` path) already differ in
where the embed step runs (`ink_runner.cuh` 6701 / 7030 / the macro at 6775), and `docs/photon-manual-verification.md`
question 2 is exactly that open point. A hook added for one mode is a hook that can be measured; a hook added for
three is three unmeasured things at once.

---

## 5. The experiments, and what two of them measured

Three were proposed. Two have now been run, on 2026-12-16, and the numbers are below; the third still needs the card.

1. **Does the embed position survive the CUDA Graph?** (card, one start) Capture a one-token step with a device buffer
   of 16 injected rows at `d_cur` and read whether `forward_seq()` takes its capture (`ink_runner.cuh` 7390-7418) and
   whether the capture is reused on the second step (`graph_cache`, 3159). The answer decides between (b)/(c) and (a)
   on cost, and it is the same measurement 2.4 of the manual already asks for. **Not run** - it needs the card.
2. **Is the injected row's RMSNorm the reference's?** (CPU, no card) **Run**, §5.2 below.
3. **Does the base model's own tensor settle the channel?** (one download, then a header read) The container's
   `runtime.compatibility` already carries `embedding_interface` and `hidden_interface` for the Qwen4 sidecar
   ([`docs/photon-investigation.md`](photon-investigation.md) §2.1: `token-conditioned`, `backend-result`) and
   **neither key for the Inkling one** - the Inkling probe of 2026-12-15
   (`build/photon-hier/scratch/w3-sidecar-probe.txt`) printed the container's four `runtime.*` blocks and no such
   pair). Reading the same key set from a second published Inkling container - or from the reference's
   `PHOTON-ADAPTER.md`, which describes the training side - would say whether the channel is a property of the model
   family. **Not run.**

What would settle it if all three ran: (2) says whether the rows can be handed over as they are, (1) says where the
hand-over can physically live, (3) says whether the choice is a model question at all. Only (1) needs the card, and
it is already item 2.4 of the manual.

### 5.1 Experiment 4 - the embedding rows and `photon.embedding_rms`, over HTTP range

Run 2026-12-16 against the published container
`Kiyo1130/Inkling2-mini-unlock-PHOTON/Inkling2-mini-unlock-PHOTON.photon` (17 643 048 960 bytes; members
`base.gguf` at 0 / 17 629 760 704 bytes and `hierarchy.gguf` at 17 629 761 536 / 13 283 328), reading `base.gguf`'s
`token_embd.weight` [2304, 201024] `Q8_0` at offset 492 125 184 and `token_embd_norm.weight` [2304] `F32` at offset
984 231 936, `data_start` 11 979 968, 744 tensors, 62 KV keys.  Twenty fixed tokens (ids 0-19) were read.

Scripts: `build/photon-hier/scratch/exp4-rows20.py` (the measurement) and its output
`build/photon-hier/scratch/exp4-rows20.out`; the readers are `tools/photon_probe.py`'s `Reader.rows()` for the
`Q8_0` rows and gguf-py 0.19.0's `GGUFReader` for the `F32` vectors, both over the same published bytes.

**How the two readers had to be split, and why.**  `tools/photon_probe.py` decodes `Q8_0` with the fp16 scale at
byte **+30** and the 32 int8 at **+0** (`_dequant_row`, measured: over 200 consecutive blocks of this file the fp16
at +30 is positive in 200/200 inside 0.00019-0.000723, at +0 in about half of them with a spread to 2.5e4).  gguf-py
reads the same tensor through `quant_shape_to_byte_shape` and hands back `(201024, 2448)` raw bytes; taken as
ggml's `block_q8_0` (scale at +0) that gives a row RMS of 11.23 instead of 0.0219, and the two readers disagree about
where the tensor starts by 4096 bytes (`exp4-bytes.out`, `exp4-lay.out`, `exp4-off.py`).  The embedding rows are
therefore taken from `photon_probe` and the `F32` vectors from gguf-py, each with the other's answer recorded next to
it.  This is a fact about the two readers on this file, not about the file: the file's own offsets are consistent
(`492 125 184 + 492 106 752 = 984 231 936` exactly, one table of `201024 × 2448` bytes), and `runtime.source` names
`embedding_offset 504105152`, `embedding_rows 201024`, `embedding_type q8_0`.

| figure | value |
|---|---|
| `rms(token_embd[id])`, ids 0-19, mean | **0.02166163** (min 0.02108429, max 0.0221518) |
| `rms(token_embd[id] * token_embd_norm)`, mean | **0.02017011** (min 0.01772252, max 0.0254217) |
| `rms(normalise(row) * norm)` - the reference's own chain, mean | **0.9299867** (min 0.8257371, max 1.159829) |
| `photon.embedding_rms` of the published hierarchy weights | **0.99690878** |
| after / `embedding_rms` | 0.0202327 |
| before / `embedding_rms` | 0.0217288 |
| chain / `embedding_rms` | 0.93287 |
| `rms(token_embd_norm)` | 0.902066 (2304 finite, 2302 positive, 1553 in [0.5, 2.0]) |

`cos(row, norm)` is small for every token (−0.024 to +0.041), so the norm is not a per-row scalar: it rescales each
column by its own factor, and the RMS of a row changes by about 7% (0.931145) when it is applied.

The controls are the file's other `F32` vectors, read the same way: `blk.0.attn_norm.weight` rms 1.25834 (2216 of
2304 in [0.5, 2.0]), `blk.1.attn_norm.weight` 1.8579, `blk.0.ffn_norm.weight` 1.05192, `output_norm.weight` 5.59106
(11 of 2304 in [0.5, 2.0]).  Every one of them is a vector of order 1, which is what a norm vector is.

**The rule the owner set, applied.**  `embedding_rms` is 0.99690878.  Neither figure the embed position can produce
lands on it: the raw row is 0.0217 (46× below) and the row with the norm applied is 0.0202 (49× below).  The figure
that does land on it is the reference's own chain - `normalized_embedding_into()` divides the row by its own RMS and
then multiplies by the norm column, and that row's RMS is 0.930, within 7% of `embedding_rms`.  So:

- **close to (b)** - the injected row is a **normalised** embedding.  `photon.embedding_rms` is the scale the
  hierarchy's own rows carry, and it matches the RMS of a row that has been normalised and then scaled, not the RMS
  of a raw Q8_0 lookup row.  A row handed to the embed position as it is would be 46× too small.
- **(c) at `d_cur` is not settled by this measurement** and stays the fallback: it adds to what the lookup produced,
  and the lookup there is already normalised, so the two figures above do not decide whether the add is right.  It
  needs experiment 1 (the card).
- **(a)** is not taken (the owner's decision) and nothing here changes that.

Recorded under "Questions for owner" as the answer to the position: the row is normalised, the position is (b), and
(c)-at-`d_cur` remains the fallback if the embed position turns out to need an `InkBackend` change the CUDA Graph
does not survive.

### 5.2 Experiment 2 - is the injected row's RMSNorm the reference's?

Run 2026-12-16 on the CPU, against B0's stored `expected.json` for `ref-q4` (2048 / 16 / 64 / 4 / 16, 320 tokens).
Script `build/photon-hier/scratch/exp2-ctx.py`, output `build/photon-hier/scratch/exp2-ctx.out`; the reference's own
`rmsnorm` (eps 1e-6) comes from `engine/tests/photon/photon_hiergen_ref.py`, and the judgement is condition C's
tolerance (rel_l2 ≤ 1e-5, max_abs ≤ 1e-4).

The stored `summary.ctx` of that case is **two** values, `[1.09791167, -1.09193174]`, and `shapes.embedding_rms` is
`[1]` - the case's own sidecar, not the published one.  The three figures:

| comparison | rel_l2 | max_abs | verdict at 1e-5 / 1e-4 |
|---|---|---|---|
| `ctx` vs `rmsnorm(ctx)` | 8.670e-02 | 9.519e-02 | **FAIL** |
| `ctx` vs `embedding_rms * ctx` | 0.000e+00 | 0.000e+00 | **PASS** (identical) |
| `rmsnorm(ctx)` vs `embedding_rms * ctx` | 9.493e-02 | 9.519e-02 | **FAIL** |

`rms(ctx)` is 1.09492579 and `rms(rmsnorm(ctx))` is 0.999999583, so the two differ by the 9.5% a normalisation
removes.  What the case says, and what step 3 has to follow:

- **`ctx` as stored is already scaled, not normalised.**  `ctx` and `embedding_rms * ctx` are the same numbers to
  the last bit (rel_l2 exactly 0), which is only possible when `embedding_rms` is 1 - and it is, `[1]` in this
  case's `shapes`.  A second `rmsnorm` at the embed position would move the rows by 9.5%, three orders of magnitude
  past condition C's tolerance, so **the injected rows are handed over as the hierarchy produced them and are not
  re-normalised**.
- The general rule this instance proves: whether a further normalisation is allowed is decided by the case's own
  `embedding_rms`, and for `embedding_rms = 1` the answer is "no, and the difference is visible".  A case whose
  `embedding_rms` is not 1 needs the same three figures again before the same claim is made for it.

---

## 6. What is decided, what is waiting, and where

- **Decided by the owner (2026-12-16):** (a) is not taken; the injected row is a **normalised** embedding, so the
  position is **(b)** at the token-embedding position, with **(c) at `d_cur`** kept as the fallback if the embed
  position turns out to need an `InkBackend` change the CUDA Graph does not survive.  The measurement behind it is
  §5.1: `photon.embedding_rms` 0.99690878 lands on the RMS of the reference's own chain (0.930) and not on the RMS
  of a raw lookup row (0.0217) nor of that row with the norm applied (0.0202).
- **Waiting on the owner:** nothing about the position any more.  What is still open is the *layer* of the hand-over
  - the reference's worker, not PHOTON, decides it (`convert_unlock.cpp` 632-652, 827, 838, 845-856) - and
  experiment 1 (the card) for whether the embed position survives the CUDA Graph.
- **Waiting on nothing:** the per-chunk context and the per-chunk latents (作業 4 priced them,
  `estimate_photon_slot_bytes()` of `engine/src/inkling2/ink_batch.h`, read by `plan_vram_reserve()`); the four
  numbered refusals; the container, the sidecar and the shared arithmetic.
- **What this page changes:** nothing in `engine/`. It is a reading, and the reading is checked against named lines
  rather than against memory - the same rule the rest of the PHOTON docs follow.

### 6.3 作業 3 on the CPU: the injection at (b), and what the tree's own figures say

The position is (b) and the code that implements it is two edits, both behind `photon_sidecar_given_` in
`engine/src/inkling2/ink_cpu_backend.cpp` 473-540, so `--photon off` and a run without a sidecar never reach either.

- **The rows are handed over as the hierarchy produced them.** `InkPhotonRun::inject_rows()`
  (`engine/src/inkling2/ink_photon_adapter.h` 328-371) copies the context's own length at each position's offset and
  leaves every other value as the lookup wrote it.  §5.2's figure is the reason and it is carried in the doc comment:
  a second `rmsnorm` moves the rows **8.670e-02 rel_l2** against condition C's 1e-5, and `ctx` against
  `embedding_rms * ctx` is **0.000e+00** at `embedding_rms = 1`.
- **The first chunk takes the engine's own row**, which is the reference's own rule
  (`build/photon-ref/hiergen_model.h` 730-732, *"The first chunk has no preceding context. It starts directly from the
  original token embeddings."*).  A slot with nothing pooled has an empty `ctx()`, which is not `rows_per_token` long,
  and the row stays the embed step's own - the byte-identical path, not a special case of it.
- **A position no slot owns keeps the engine's own row**, and so does a context of no length or of a length longer than
  a row: the copy stops at the row's own end rather than writing past it.

Two figures the CPU's own geometry forces, both measured in `ink_photon_adapter_test` item 10 rather than assumed:

- **The context is `sc.prefix` values long and a row is `width` wide** - 16 against 2304 on the reference's
  geometry - so the injected row is the context over the first `prefix` values and the engine's own row after them.
  The first draft of the call site passed `rows_per_token` as the copy length and wrote 2304 values of a 16-long
  context; the measured row was `out[0] 0.999339` (the context) with the rest of the row still the lookup's.  The copy
  now takes `min(have, out.size() - at)`, and the test asserts both halves: `out[0..2]` are the context's
  `1.003057 1.008223 1.011808` and `out[16..18]` are the engine's own `1.016000 1.017000 1.018000`.
- **The loop is over the POSITIONS of the step, not over the slots.**  `slots` is one entry per position and
  `contexts` one per slot, and the earlier draft bounded the loop by `contexts.size()`, so a two-slot step of four
  positions wrote slot 0's context into three of them and left the fourth on the engine's own - measured at
  `out[1] 1.010000` against `ctx 1.003057`.  That shape is the call site's own (`ink_cpu_backend.cpp` 526-536 builds
  one context per position and one slot id per position), and it is what a batched step of one request looks like.

Verified on the CPU (`build/photon-hier/scratch/cfg-cpu-ink`, 2026-12-16): `ink_photon_adapter_test` **0 failed**,
`ink_photon_sidecar_handover_test` **0 failed**, `ink_batch_budget_test` **OK**, and
`python tools/check_links.py` reporting 147 current pages with every local link resolving.

The K/V half of the same event - `SlotKvPages::discard_after()` on every rollover, beside `InkPhotonRun::clear()` - is
the next step of 作業 3 and is NOT wired yet: `discard_after()` exists and is tested (§6.2) and nothing in
`ink_cpu_backend.cpp` calls it.

### 6.1 Does the reference drop the previous chunk's KV? Yes - and that decides Strata's KV management

`build/photon-ref/hiergen_model.h`, `apply_parent(rollover)`, lines 657-714. The whole policy is this one branch:

```cpp
if (rollover && cached_tools_len > 0
    && local.discard_after(cached_tools_len)) {
    // Static tools prefix [0, cached_tools_len) remains warm in KV cache.
} else {
    local.reset();                       // -> Session::reset(), hiergen_model.h:661-664
    cached_tools_len = 0;
    // ... the tools are re-appended, one token at a time ...
}
```

`Session::discard_after` (line 788) is `llama_memory_seq_rm(ctx, -1, first_rejected, -1)`; `Session::reset`
(line 661) is `llama_memory_clear(ctx, true)` - a full clear. So on **every** chunk rollover the base session's KV
memory is either (i) truncated to the first `cached_tools_len` tokens, or (ii) emptied and the tools re-sent. The
previous chunk's tokens are gone from the KV cache in both branches, and the new prefix is refilled afterwards with
`prefill_batch = 128` (line 726). `apply_parent(true)` is called at line 783 of the decode loop, once per chunk, and
the first chunk is skipped (lines 730-732).

Five facts follow for Strata, and they are facts about this tree's code, not inferences:

1. **`SlotKvPages` needs a truncation entry point.** `engine/src/inkling2/ink_batch.h:325` stores SWA state as
   `[n_swa*max_swa_pages]` pages plus `[n_swa*max_swa_pages]` scales, and global state as on-demand 64-row groups
   (`kGroupSize = 64`). `write_k_vec` / `write_v_vec` (lines 452-486) append at `seq_len` and never move anything
   back, and `store_global` / `load_global` (lines 505-546) allocate whole groups. Nothing in the class removes rows
   from the end. The reference's `discard_after` therefore has no counterpart yet: it needs a "drop everything from
   position P on" that keeps `[0, P)` warm and leaves the page pool intact.
2. **`ensure_global_kv_cap` is CUDA-only and cannot be the CPU's path.** It is `ink_runner.cuh:4304`, and the CPU
   backend never calls it. The CPU keeps its global KV in `SlotKvPages::global_pages`, allocated by
   `SlotKvPages::init` from `SlotMemBudget::global_page_groups`. A CPU-side truncation has to be written against
   `SlotKvPages`, not against the runner.
3. **`save_prompt_checkpoint` already has the shape needed.** `ink_cpu_backend.cpp:351` copies the short-conv state,
   the four SWA page and scale vectors and `dspark_len` into `prompt_*`, and `restore_prompt_checkpoint`
   (lines 365-379) writes them back and sets `seq_len`. That is exactly "truncate to a saved point", with the
   short-conv half already handled. What it does not do is the global half: `prompt_n_swa_groups` is captured but
   `prompt_swa_pages` holds SWA pages only, so a checkpoint taken before a chunk is not a checkpoint of the global
   KV. The reference's `cached_tools_len` branch is the one that needs this to be whole.

4. **`store_*` never moves `seq_len`.** It appends at `pos` and writes the page; the length of the sequence is raised
   by the backend from the batch it ran (`ink_cpu_backend.cpp:1049`, `sl.kv.seq_len = std::max(sl.kv.seq_len,
   batch.pos[b] + 1);`). Anything that reads or truncates `[0, seq_len)` therefore has to be tested the way the
   backend writes, and `discard_after`'s own `keep` clamp is `min(keep, seq_len)` on that same figure.
5. **A cleared page keeps the vector's length, so the reader has to ask about the page.** `clear()` and the drop empty
   a page and leave `swa_k_pages` / `glob_k_pages` their length - which is the property that makes a rollover cost no
   re-allocation, and also what `load_global` had to be guarded on. Guarded on the vector alone (`pg < size()`) a
   dropped GLOBAL position read the row the dropped page still held: `kvprobe4.cpp` printed
   `dropped glob g0 p  128 -> k[0] 512.0` against the `0` the drop is meant to produce, and the eight failures of
   `ink_batch_budget_test.cpp:226` were that one line. Guarded on the page (`!…[pg].empty()`) the same run prints 0
   at all three elements.

The consequence for the plan, stated once so it is not re-derived: the per-chunk state of 作業 2 must own a
"KV from position P onwards is dropped, `[0, P)` stays warm" operation on the CPU, and 作業 3's decode hookup has to
call it on every rollover, not once per request.

### 6.2 What the drop does on this tree, measured

`SlotKvPages::discard_after(int keep)` (`engine/src/inkling2/ink_batch.h`) is the counterpart of the reference's
`Session::discard_after`, and `SlotKvPages::clear()` is the counterpart of `local.reset()`. Both keep the page pool:
a page a later position writes to is allocated by `store_swa` / `store_global` exactly as before, so a rollover costs
no re-allocation. `--photon off` reaches neither call.

The rule a ring forces, which is not the rule a linear cache has. `store_swa` puts position `p` at
`rpos = p % swa_win`, so one page of the ring holds every turn of it, and "clear the page of position 276" would also
take position 20 - `276 % 256 = 20`, on ring slot 0 - inside `[0, keep)` and staying. A ring slot therefore goes only
when **nothing** of `[0, seq_len)` is on it, **no kept position** is on it and a **dropped** one is. At `swa_win = 256`,
`kKvPageTokens = 64`, `keep = 128` and a 250-position run, that clears ring slots 2 and 3 of both visits and keeps
slots 0 and 1:

```
before: seq_len 250 held 8 | glob[0]: 131072 131072 131072 131072 glob[1]: 131072 … swa[0]: 131072 131072 131072 131072 …
after : seq_len 128 held 8 | glob[0]: 131072 131072 0 0           glob[1]: 131072 131072 0 0 swa[0]: 131072 131072 0 0 …
```

(`build/photon-hier/scratch/kvprobe4.cpp`, `main_gone()`, 2026-12-16.) `held` - `global_pages_held()` - does not
move with the pages: 8 before and after. That is the difference between "the tokens are gone" and "the memory came
back", and it is why `save_prompt_checkpoint` and the planner need no new figure.

A dropped position reads **0**, in both halves: `read_k_vec` / `read_v_vec` treat a page that is not allocated as
"no page" and write zeros, rather than reading 1024 elements past the end of a vector whose length stayed. Fact (5)
above is the guard that makes that true for the global half.

Two figures a test of this has to respect, both measured in the same probe:

- **FP16 keeps a half of a number only up to 1024** - half-ulp 0.5 to 1024, 1.0 from 1024, 2.0 above. A row marker of
  `pos * 4 + visit` with `+ 0.5` on V is exact to position 255 (marker 1020) and reads `v[1023] 1025.0` against the
  1024.5 asked for from 256 on. At a step of 8 the boundary is 128. So the test's run is 250 positions and its step
  is 4, and both constants carry this figure in their comment.
- **The ring overwrites, and only in the positions of its last, partial page.** Over a 300-position run with
  `swa_win = 256` the first 44 read `p + swa_win`'s row and every position from 44 on reads its own - identically with
  nothing dropped, at `keep = 128` and at `keep = 64`, because the turn past the run was never written. 44 is the
  partial page the ring's first turn ends on - `256 - 3 * 64 = 44`, positions 212..255 of that turn - and the rows a
  later turn lands on. It is a property of the window and the run length, not of the drop; the figure the probe prints
  is the one a check should assert rather than a count derived from it. A run shorter than the window has no
  overwritten position at all, which is why the test's 250-position run checks every SWA read as a plain own-row read.

Verified: `ink_batch_budget_test` OK (`engine/tests/core/ink_batch_budget_test.cpp`, case (h), 250-position run,
`keep = 128` and `keep = 64`, plus a mid-page cut at 200), `ink_photon_adapter_test`, `ink_photon_refusals_test` and
`photon_sidecar_test` all passing in the CPU configure `build/photon-hier/scratch/cfg-cpu-ink`. `photon_hiergen_test`
reports `0 failed, 3 skipped` - the three reference folders are skipped because `photon_hiergen_ref.py` was invoked
with a `gen` positional the current argparse does not take, which is pre-existing and not this change.

## 7. Who decides what, and what each decision was measured on

| who | what | where |
|---|---|---|
| the reference | the shape, the position, the channel | `build/photon-ref/hiergen_model.h` 168-185, 657-714, 730-732; `convert_unlock.cpp` 818-842 |
| the reference's worker, not PHOTON | the layer | `convert_unlock.cpp` 632-652, 827, 838, 845-856 |
| this tree | where the rows would meet the model | `ink_kernels.cuh` 17-112; `ink_cpu_backend.cpp` 427-462; `ink_runner.cuh` 6435-6438, 6552, 8058-8074 |
| this tree | what the hierarchy returns today | `engine/src/photon/photon_hiergen.cpp` 107-305 |
| this tree | what the card would hold | `engine/src/inkling2/ink_batch.h` 192-269 |