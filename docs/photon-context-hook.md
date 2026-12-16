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

### 5.1a The facts behind the position (b), token by token

Written 2026-12-16 at the owner's request: *"位置 (b) を選んだ根拠を、`docs/photon-context-hook.md` に事実で書く"* -
the numbers of 実験 4, what §5.2's 8.670e-02 compares, and whether the decision rule (the figure closest to
`photon.embedding_rms` wins) actually lands on (b).  Every figure below was produced on 2026-12-16 and none of them is
from memory.

**The tokens.**  `build/photon-hier/scratch/exp4-rows20.py` read 20 fixed tokens, **ids 0-19**, from
`Kiyo1130/Inkling2-mini-unlock-PHOTON`'s `base.gguf` - `token_embd.weight` `[2304, 201024]` `Q8_0` at offset
492 125 184 and `token_embd_norm.weight` `[2304]` `F32` at offset 984 231 936 - over HTTP range.  Ids 0-19 are the
first twenty rows of the vocabulary, not a sample: they are the twenty the range reader reaches first, and the reason
they are the twenty is that a range read cannot choose them.  The whole table, as the script printed it:

| id | `rms(token_embd[id])` | `rms(row * norm)` | `cos(row, norm)` | `rms(normalise(row) * norm)` |
|---|---|---|---|---|
| 0 | 0.02188744 | 0.02202608 | 0.034107 | 1.005286 |
| 1 | 0.02189567 | 0.0254217 | −0.024325 | 1.159829 |
| 2 | 0.02162991 | 0.0178797 | 0.039937 | 0.8257371 |
| 3 | 0.02147287 | 0.01946062 | 0.006491 | 0.9053078 |
| 4 | 0.02137831 | 0.01870459 | −0.016197 | 0.8739776 |
| 5 | 0.0221518 | 0.01969388 | −0.002509 | 0.8881372 |
| 6 | 0.02108429 | 0.01772252 | 0.007861 | 0.8396116 |
| 7 | 0.02152578 | 0.02082466 | 0.019530 | 0.9663867 |
| 8 | 0.02198119 | 0.01997 | −0.006774 | 0.9075655 |
| 9 | 0.02149732 | 0.02039809 | 0.021205 | 0.9478419 |
| 10 | 0.02205101 | 0.02051718 | 0.014003 | 0.9294861 |
| 11 | 0.02135093 | 0.0190699 | 0.041199 | 0.8921868 |
| 12 | 0.02153835 | 0.01858854 | 0.025398 | 0.8621151 |
| 13 | 0.02177068 | 0.01968074 | −0.012154 | 0.90305 |
| 14 | 0.0216285 | 0.01986926 | 0.023671 | 0.9176808 |
| 15 | 0.0217087 | 0.01848298 | 0.009273 | 0.8505069 |
| 16 | 0.02190381 | 0.01932793 | 0.035136 | 0.8814823 |
| 17 | 0.02123827 | 0.02191582 | −0.002666 | 1.03076 |
| 18 | 0.02160659 | 0.02271513 | −0.017254 | 1.050181 |
| 19 | 0.02193109 | 0.02113292 | −0.008471 | 0.9626051 |

Means and the target: `before` **0.02166163** (min 0.02108429, max 0.0221518), `after` **0.02017011** (min 0.01772252,
max 0.0254217), `chain` **0.9299867** (min 0.8257371, max 1.159829), `photon.embedding_rms` **0.99690878**.  The three
columns move together for every one of the 20 tokens - the norm is never the reason a row is 46× small, and it is never
the reason a normalised row is 7% small - so the mean is not carrying a single outlier and the table is not a mean with
a tail on it.

**What the decision rule lands on, and it does not land on (b) by itself.**  The rule is "the figure closest to
`photon.embedding_rms` wins".  Applied to the three figures the embed position could produce:

| the row a position would produce | mean rms | distance from 0.99690878 | ratio |
|---|---|---|---|
| the raw Q8_0 lookup row | 0.02166163 | 0.97524715 | 0.0217288 |
| that row with `token_embd_norm` applied | 0.02017011 | 0.97673867 | 0.0202327 |
| the reference's own chain, `normalise(row) * norm` | 0.9299867 | **0.06692208** | **0.93287** |

The two rows the embed step can produce are 46× and 49× below the target and are the two closest to each other; the
reference's chain is within 7% of it.  So the rule picks the **row**, not the position: the injected row has to be a
row that went through `normalise()` and `* norm` before it arrives.  That is a fact about the tensor, and it does not
say which of (b) and (c) the tree puts it in.

**What does say it is the channel, and where the rule stops.**  Two more figures are read off the same run and they are
what carries the position:

- `rms(token_embd_norm)` is **0.902066** - 2304 finite, 2302 positive, 1553 in `[0.5, 2.0]` - and `cos(row, norm)` is
  between −0.024 and +0.041 for every token, so the norm vector is a per-column scaling and not a per-row scalar.
  `mean(after) / mean(before)` is **0.931145**, i.e. applying the norm moves a row's RMS by 7%, which is the same 7%
  that separates the chain (0.9299867) from the target (0.99690878).  `embedding_rms` is the scale of a **normed**
  embedding row and nothing in the model's own tensors says the model re-norms one.
- §1.3's "against the reference" was written before either measurement: the reference's rows arrive already normalised
  (`condition()` 181 multiplies by `scale`, and the context row went through `rmsnorm` at `photon_hiergen.cpp` 289), so
  a second RMSNorm with `embed_norm.weight` after them is a step the reference's chain does not have at that point.
  §5.2 measures what that costs and it is not small.

**Where the rule does not decide, and the honest statement of it.**  The decision rule compares an RMS against an RMS.
Position (b) and position (c) both hand over **the same** `prefix`-long rows (§0's table: the same 16 rows for all
three options); they differ in whether those rows are the last thing the position sees or whether something is written
into them.  Neither figure above measures that difference, so the rule cannot settle (b) against (c) - and it does not
claim to.  What the rule settles is the row, and the position is then decided by the reference's own wording rather
than by a figure: `convert_unlock.cpp` 818-842 hands the rows to `llama_batch_ext_add_embd()`, which is the
token-embedding channel, and §1.1's line 66-68 reads that as the position.  So:

- **the row is decided by measurement** - normalised, `prefix` values long, handed over as the hierarchy produced them
  and not re-normalised (§5.2);
- **the position is (b) by the channel**, with **(c) at `d_cur`** as the fallback, and the figure that would move it is
  実験 1 (does the embed position survive the CUDA Graph, `ink_runner.cuh` 7390-7418 and `graph_cache` at 3159) - the
  card's measurement, not run, and already item 2.4 of the manual.

That is the answer to the owner's third question, and it is written as an answer and not as a claim: **the rule applies
to the row and not to the position, and the position follows the reference's channel.**  The residual uncertainty is
named in one sentence so it can be closed by one measurement - if 実験 1 says the CUDA Graph does not survive the embed
position, (c) at `d_cur` takes over with the same rows and the same rule.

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

**What the 8.670e-02 is, exactly, because §5.1a leans on it.**  It is one comparison out of the three above:
`summary.ctx` of `ref-q4`'s stored `expected.json` - two floats, `[1.09791167, -1.09193174]` - against the same two
floats run through `photon_hiergen_ref.py`'s `rmsnorm` (eps 1e-6, over all `width` values, the way `hiergen()` does it
at 289).  `rel_l2 = ‖a − b‖ / ‖b‖` and `max_abs = max |a − b|` over those two values, so 8.670e-02 with a `max_abs` of
9.519e-02 is the whole row moving by 9.5%, and `rms(ctx)` 1.09492579 against `rms(rmsnorm(ctx))` 0.999999583 is the
same 9.5% read as an RMS.  It is **not** a comparison of a context against a token row and **not** a comparison against
`photon.embedding_rms` of the published container: `ref-q4`'s own `shapes.embedding_rms` is `[1]`, which is why the
second line of the table is bit-identical.  The two measurements therefore answer two different questions - 実験 4 asks
*what scale the injected row should carry*, 実験 2 asks *whether the row is normalised again on the way in* - and both
are needed before the rule of §5.1a can be applied: the first says the row is a normed one, the second says the norm is
applied once and not twice.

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

### 6.4 What the drop leaves behind: the prefix rows, the positions, and the short-conv state

Written 2026-12-16 **before** the code, at the owner's instruction - *"落とした後のプレフィックス行の処理と、
トークン位置の扱い（RoPE の位置など）を、実装の前に docs に書く"*.  Everything below is read off a named line of the
reference or of this tree; the last block is the one place where this tree has no counterpart and has to be built.

**1. Does the reference's specification assume the KV drop?  Yes, and it is one branch, read from three places.**

| what the reference does | the line |
|---|---|
| on a rollover, truncate to the static prefix and keep `[0, cached_tools_len)` warm | `hiergen_model.h` 659-660, `local.discard_after(cached_tools_len)` |
| … or empty the whole session and re-send the tools | 661-668, `local.reset()` then `local.append(tools…)` |
| the truncation itself is `llama_memory_seq_rm(…, 0, first_rejected, -1)` | `convert_unlock.cpp` 788-791 |
| `truncate()` is the same call under another name, and the MTP loop uses it | `convert_unlock.cpp` 750-752; `hiergen_model.h` 936-946, `keep_pos = pos_before + accepted + 1` |

So the drop is not a convenience the reference happens to perform: `apply_parent(true)` is on the path of every chunk
after the first (called at 728, 783, 830 and 939), and both branches of its first `if` remove the previous chunk's
tokens from the base session's KV memory.  **`SlotKvPages::discard_after()` beside `InkPhotonRun::clear()` on every
rollover is therefore the counterpart of a stated rule and not an addition to one.**

**2. What the prefix rows are, after a drop, and where they come from.**  `apply_parent()` after the truncation does
this and in this order (657-714):

1. `hierarchy.condition(coarse.hidden())` - **`prefix` rows of `width` floats**, built from the encoder session's
   current hidden row (673).  The encoder is not truncated: `coarse` keeps every chunk's latents
   (`coarse.step(summarize(…))` at 780 and 826), so the prefix of chunk *n+1* is built over chunk 1..*n*.  The base
   session loses the tokens; the encoder loses nothing.
2. A non-zero test over every row (`non_zero_prefix`, 674-678) - an all-zero prefix is **not** pre-filled and the
   chunk then starts from the tokens alone.  This is the same rule this tree's `inject_rows()` already has: an empty
   context keeps the engine's own row.
3. `local.prefill_latents(prefix_latents, true, use_mtp)` (693), which appends each row with
   `llama_batch_ext_add_embd(batch, 0, {state.data(), 1, state.size()})` (`convert_unlock.cpp` 832) and so raises the
   session's position by `prefix`.  **The prefix rows are positions of the base model's sequence** - they are not a
   side buffer - which is what makes step 4 below a position question and not a storage question.
4. Then, as ordinary tokens, in this order: the turn prefix (698), the user header (700-702), the records `recall`
   recovered (704-707), the instruction copy (708-711), and last the tokens still in flight
   (`local.append(current…)` at 785, 832, 943).  `cached_tools_len` is the length of the part that stayed warm.

On this tree the same four steps map to: `InkPhotonRun::rebuild()` (the `prefix` values), `inject_rows()` (the non-zero
rule and the write), the K/V the next `forward_batch()` stores, and `StepBatch::pos` (the positions).  **The order is
the reference's and is not reordered**: the context is rebuilt from the whole run's latents, then the rows are written
where the lookup would have written, and only then does the step run.

**3. The token positions after a drop - the RoPE question.**  The reference does **not** continue the position counter
from where the dropped tokens were.  `Session::attach()` is the one place a position is given to the model
(`convert_unlock.cpp` 918-924):

```cpp
    void attach(int index) {
        // Match llama.cpp text positions for M-RoPE embeddings. Scalar inputs read only p[0].
        const llama_pos p[4] = {position, position, position, 0};
        require(index >= 0 && llama_batch_ext_set_pos(batch.get(), index, p),
                "could not append input to the Inkling batch");
        ++position;
    }
```

and `position` is a session member (`llama_pos position = 0;`, 888) that three functions move:

| function | what it does to `position` | the line |
|---|---|---|
| `reset()` | `position = 0` | `convert_unlock.cpp` 661-664 |
| `attach()` | `++position`, one per row appended | 918-924 |
| `discard_after(first_rejected)` | `position = first_rejected` | 788-794 |

So the rule is: **the position restarts with the surviving prefix.**  After `discard_after(cached_tools_len)` the
`prefix` latent rows are attached at `cached_tools_len … cached_tools_len + prefix - 1`, the tokens after them at
`+ prefix` and on, and the next decode step reads the position from there.  The absolute length of the conversation
does not enter: the reference's own sequence, as the model sees it, is `[0, keep)` plus what is appended from `keep`
onwards, and a token that was at position 900 in the previous turn is at a position in the low hundreds after a
rollover.  M-RoPE reads `p[0]`, `p[1]`, `p[2]` and only `p[3]` is 0, so all three text axes see the same restarted
counter.

What this tree has to do to match it, and the figure it has to move: `CpuSlot` has no independent position counter.
The position of a token is `StepBatch::pos[b]` (`ink_batch.h` 797), written by the serve loop from
`ActiveReq::cur_pos` (`ink_serve.h` 478, 1484, 1520, 1555) and raised there after every step (1248, 1253, 1375,
1669); `SlotKvPages::seq_len` follows the batch, not the other way round
(`ink_cpu_backend.cpp` 1126, `sl.kv.seq_len = std::max(sl.kv.seq_len, batch.pos[b] + 1)`).  **A drop that only moved
`kv.seq_len` would leave the next token at the position the dropped chunk reached**, which is the reference's own
counter being wrong by `chunk` on every rollover, and it would also make `store_swa`'s `pos % swa_win` and
`store_global`'s `pos / kKvPageTokens` write rows the attention loop reads as belonging to the new chunk.  So the
drop has to move three figures together - the K/V length, the position the loop reads next, and the hierarchy's own
`positions_read()` - and `SlotKvPages::discard_after()` returning `kept`
(`ink_batch.h` 614-677, `seq_len = kept; return kept;`) is the shape that makes that one call.

**4. The one figure with no counterpart yet: the short-conv state.**  The K/V halves are addressed by position, so a
drop of `[keep, seq_len)` is complete once `seq_len` moves.  `SlotShortConvState` is not: it is a 3-lag history of the
last three K and V rows per visit (`ink_batch.h` 752-790, `load_3lag` / `store_3lag`, read at
`ink_cpu_backend.cpp` 687-713), written in the order the tokens ran and addressed by nothing but that order.  After a
drop, `h_tmp` still holds the third lag of the last token of the chunk that ended, and the next token's short-conv
step (`shortconv4_step_f32`, 703) mixes it into its own K and V.  The reference does not have this state - a
llama.cpp recurrent state is inside `llama_memory`, and `llama_memory_seq_rm` covers it - so **there is no reference
line to copy**, and the honest reading is that the correct figure is the history as of position `keep - 1`.  Three
answers are possible and they are not equivalent:

| what the CPU does with `sconv` at a drop | what the next token's K/V is |
|---|---|
| leave it (what `kv.seq_len = keep_len` alone does today, `ink_cpu_backend.cpp` 416) | the last three rows of the dropped chunk - a history of tokens the model no longer has |
| `sconv.reset()` (the `local.reset()` branch's counterpart, 662) | a cold history at position `keep`, which is what `local.reset()` produces for the tokens after the tools |
| save the state at `keep` on every step and restore it on the drop | the history as of position `keep - 1`, the only one that matches a truncated memory |

The third is the faithful one and it costs a snapshot per step; the second is what the reference's own `else` branch
produces and is free.  **This was a question for the owner, not a fact**, and it is the only one: the K/V drop, the
prefix rows and the positions are all settled by the lines above, and this one was not.  The owner's answer of
2026-12-16 was to decide it by proxy - *"3（キープ位置のスナップショットに戻す）を第一候補とする … ただし実装前に、3
つの選択肢について、CPU のテストで … ロールオーバー前後で、同じトークン列を続けたときの hidden / logits が、選択肢ご
とにどれだけ異なるか"* - with the reference being *"KV を落とした後にプレフィックスから処理し直したときと同じ ShortConv
の状態になる選択肢"*, and the rule: implement 3 if the measurement puts it closest, otherwise write the figures and
the reason into "Questions for owner" and wait on that point only.

*The measurement* - [`engine/tests/core/ink_shortconv_rollover_test.cpp`](../engine/tests/core/ink_shortconv_rollover_test.cpp),
run 1152 positions, `keep = 640`, `chunk = 512`, a continuation of 24 positions, on all four call sites of
`shortconv4_step_f32` and at the model's own widths (K / V at `kv_dim` 1024 with a `dynamic_taps` [8, 4], the two
post-layer convs at `hidden` 2304 with none).  Every figure is the distance of the step's own output - the `out` of
`shortconv4_step_f32`, which is what reaches `store_swa` / `store_global` and then the attention - from the
reference's, over the whole continuation (`rel_l2 mean`) and at its largest single channel (`max`), with the first
step - the one whose history the drop touched - printed beside it:

```
  --- K   kv_dim 1024, n_kv 8, dynamic taps ---
  leave  rel_l2 mean 1.058e-02 max 3.736e-01  (first step 9.631e-02 / 2.881e-01)
  reset  rel_l2 mean 4.833e-02 max 1.180e+00  (first step 5.694e-01 / 1.180e+00)
  snapshot at keep  rel_l2 mean 0.000e+00 max 0.000e+00  (first step 0.000e+00 / 0.000e+00)
  --- V   kv_dim 1024, n_kv 8, dynamic taps ---
  leave  rel_l2 mean 1.054e-02 max 3.703e-01  (first step 9.621e-02 / 2.901e-01)
  reset  rel_l2 mean 4.833e-02 max 1.183e+00  (first step 5.694e-01 / 1.183e+00)
  snapshot at keep  rel_l2 mean 0.000e+00 max 0.000e+00  (first step 0.000e+00 / 0.000e+00)
  --- attn hidden 2304, no taps ---
  leave  rel_l2 mean 9.870e-03 max 3.312e-01  (first step 9.220e-02 / 2.972e-01)
  reset  rel_l2 mean 4.402e-02 max 1.205e+00  (first step 5.240e-01 / 1.205e+00)
  snapshot at keep  rel_l2 mean 0.000e+00 max 0.000e+00  (first step 0.000e+00 / 0.000e+00)
  --- mlp  hidden 2304, no taps ---
  leave  rel_l2 mean 9.870e-03 max 3.312e-01  (first step 9.220e-02 / 2.972e-01)
  reset  rel_l2 mean 4.402e-02 max 1.205e+00  (first step 5.240e-01 / 1.205e+00)
  snapshot at keep  rel_l2 mean 0.000e+00 max 0.000e+00  (first step 0.000e+00 / 0.000e+00)
  the state: one channel 55296 B; the slot budget prices the four at 1916928 B; a ring of 9 is 17252352 B
```

Three things follow, and they are measurements of this tree and not readings of the reference.

**The first candidate is the reference, exactly.**  Restoring the state as of position `keep - 1` puts the
continuation at `0.000e+00` on every channel, at the first step and over all 24 of them.  The reference is not
"close" to option 3 - it is option 3, bit for bit: a history whose last three rows are the ones the surviving prefix
wrote is the history the model continues from, and `shortconv4_step_f32`'s `memmove` of rows 1..2 into 0..1
(`inkling2_loop.cpp` 177-178) is what makes the rest of the continuation identical as well.  So the ordering the
owner asked for is not a judgement call: **snapshot at keep (3) is closest, leave (1) is 1e-2 away on average and
reset (2) is 5x further again.**

**The other two are ordered the same way on all four channels.**  `leave` keeps the three rows of the chunk that
ended, which is a history of tokens the model no longer has, and it costs about `1e-2` of relative distance over a
24-position continuation - rising to `3.7e-01` on one channel of the first step.  `reset` throws the whole history
away and costs five times that, `4.8e-02` on the K/V channels and `4.4e-02` on the two post-layer ones, with a single
channel of the first step off by `1.2`.  The two cold readings differ from each other by a factor of five, so the
choice between them is not marginal even though both are small: `leave` is the smaller error and `reset` is the
larger one on every channel measured, and the gap does not depend on the channel's width or on whether the step
takes dynamic taps.

**What it costs, and what is already paid for it.**  Option 3 needs the state as of `keep - 1` at the moment of the
drop, so it needs a snapshot per position - which is not a new mechanism on this tree:
`snapshot_slot()` / `rollback_slot()` (`ink_cpu_backend.cpp` 401-430) already copy `sconv` into `sconv_snaps` and
restore it by `keep_len - snap_seq_len`, and the per-position write already happens inside the four short-conv steps
through `recording_snaps` (737-743, 750-756, 850-856, 1100-1106).  The prices the test prints are the slot's own:
one slot's state is `1916928 B` - the figure `estimate_slot_bytes()` already counts (`ink_batch.h` 177-190,
`sconv_bytes`) - and a ring of nine of them is `17252352 B`, which is what `sconv_snaps` of nine already is for the
speculative path.  A rollover that also restores from that ring costs the copy of one state (`1916928 B`, 3.83 MB)
per chunk and no new allocation, because the ring is sized at `alloc_slot()` and not per event.

The consequence, stated once: **option 3 is implemented**, and §6.4 item 4's table keeps its third row as the reading
the measurement chose.  What the measurement does NOT settle - and the docs say so wherever the figure is quoted - is
the hidden row and the logits row: those need `trunk_f32_` and a model file, and this test measures the short-conv
step's own output on four channels of the model's widths.  The ordering of the three is measured; that a hidden /
logits figure would carry the same ordering is inference from the fact that all four channels feed the same
`store_*` / attention path.

*The implementation.*  [`ink_cpu_backend.cpp`](../engine/src/inkling2/ink_cpu_backend.cpp) `forward_batch()`'s
rollover block takes the drop and the rollback as one event: `sl.kv.discard_after(cut)` and then
`restore_shortconv_at_cut(sl, cut)`, which reads `sconv_snaps[cut - snap_seq_len]` - the entry
`snapshot_slot()` / `recording_snaps` already keep, and the same read `rollback_slot()` makes at
`keep_len - snap_seq_len` (401-430).  Three properties of that call, all of them the reason it is written this way:

- **A slot with no snapshot is left alone, not reset.**  `recording_snaps` is what fills the ring, and it is armed by
  `snapshot_slot()`, which the serve loop calls for the speculative path.  A slot that never took one has an empty
  ring, and an empty ring reads as *leave* - the second-best answer - rather than as a zeroed history, which the
  measurement puts 5x further from the reference than leaving it.  The same guard covers a `cut` further than the
  ring's nine entries behind `snap_seq_len`, which the speculative ring was never sized for.
- **The index is derived, not counted.**  `snap_seq_len` is the position the ring's index 0 belongs to and
  `recording_snaps` writes index `st` from `st = pos - snap_seq_len + 1`, so the state as of position `p - 1` is at
  `p - snap_seq_len`.  No second counter is introduced for it, which is the mistake the first version of the K/V edge
  made (item 5 above: a counter has to count the thing the next reader acts on).
- **`--photon off` reaches neither call.**  Both sit behind `photon_sidecar_given_`, as the K/V drop does.

`photon_sconv_rolled_back_` counts the rollbacks so a run can say how many of them happened, beside
`photon_rollovers_`.  Verified 2026-12-16: `ink_shortconv_rollover_test` **0 failed**, `ink_photon_adapter_test`
**0 failed**, `ink_batch_budget_test` **OK**, `ink_photon_sidecar_handover_test` **0 failed**, in the CPU configure
`build/photon-hier/scratch/cfg-cpu-ink`.

**5. The call site, and what it measured.**  Written 2026-12-16 **after** items 1-4, at the owner's instruction -
*"ロールオーバーごとに `SlotKvPages::discard_after()` を `InkPhotonRun::clear()` の隣で呼ぶ"*.  Two things had to be
settled before the call could be written, and both are measurements of this tree and not readings of the reference.

*The event.*  `InkPhotonRun::chunk_crossed()` (`ink_photon_adapter.h` 392-410) is the counter, and it counts pooled
chunks - `chunks_pooled_` - and not positions.  The first version of this call site counted
`positions_read_ / chunk` and the test of it failed three checks in one run, because a run of 512 positions over a
`chunk` of 512 gives `512 / 512 = 1` for a run that had pooled nothing at all: a position is not a chunk, and the
guard `pool()` carries (`n_tokens == min(tail, n)`, 229) refuses a call before it moves any counter.  The figures the
test prints are the two halves of that, at the published sidecar's own geometry (chunk 512, tail 128):

| what the run is handed | `chunk_crossed()` | the printed line |
|---|---|---|
| 168 steps of **one position each** | every one `false` | `one position per step: 168 steps, 0 chunks pooled, 0 positions read` |
| 3 calls of a **chunk each** (`ink_photon_chunk_slices()`) | every one `true` | `one chunk per call: pooled 111, chunk_crossed() 111 over 3 slices` |
| one call of `tail + chunk` | `true`, and `false` on the next call | - |

So a decode step of one position never reaches a drop, a chunk-sized call reaches exactly one, and the edge is once
per chunk and not once per step - which is what the reference's own `current.size() == threshold` says
(`hiergen_model.h` 777-778) and what `pool()`'s guard makes true here.

*What the drop leaves.*  `ink_photon_adapter_test.cpp` item 11 reads the K/V back through `store_*` / `load_*` - the
functions the model runs with - over a 1152-position sequence with `keep = 1152 - 512`:

```
  the drop: run 1152 -> keep 640, seq_len 640; the kept rows read back, the dropped read 0
```

`discard_after()` returns `kept` and sets `seq_len` to the same figure, which is the reference's pair -
`position = first_rejected` beside `llama_memory_seq_rm` (`convert_unlock.cpp` 788-794) and `attach()`'s
`{position, position, position, 0}` + `++position` (918-924).  The kept positions read their own rows, the dropped ones
read 0, and the positions after the drop run contiguously from `kept` for `prefix` rows and on.  `ink_batch_budget_test.cpp`
case (i) (`test_rollover_positions()`) checks the same arithmetic from the other side: `kept == keep`, `kv.seq_len ==
kept`, `kept != next_pos`, and a second rollover whose `second` is neither `kept` nor `pos + chunk`.

*What was still not moved, and 作業 4 moved it.*  `ActiveReq::cur_pos` (`ink_serve.h` 490-503) is the serve loop's own
counter and the call site does not reach it - `forward_batch()` is called with `batch.pos[]` already written from it
and has nothing to write back.  Item 3 above is why that matters: a chunk rollover leaves `kv.seq_len` at `kept`
while `cur_pos` would carry on from the dropped chunk, so the RoPE positions of the new chunk run `chunk` ahead of the
K/V rows they are computed against.  `photon_rollovers_` on `CpuBackend` counts the drops so a run can say how many
happened.

**6. 作業 4 on the CPU: the loop reads the position back instead of pushing it in.**  Written 2026-12-16, on the
owner's instruction - *"作業 4（生成ループ、サーバーの run config のキー、`ActiveReq::cur_pos` を動かす側）"*.

*The shape: a read-back, not a second counter.*  `forward_batch()` receives `batch.pos[]`, so no code inside it can
move `cur_pos`; the only direction available is outwards.  `ActiveReq` therefore carries `last_pos` (`ink_serve.h`
503), the position the LAST step ran at, and the serve loop fills it after every step from the slot itself:

```cpp
for (int s = 0; s < P; ++s) {                                   // ink_serve.h 1633-1638
    if (!reqs[s].active) continue;
    int seq_len = 0;
    if (ink_photon_slot_seq_len(&backend, s, seq_len)) reqs[s].last_pos = seq_len;
}
```

`ink_photon_slot_seq_len()` (`ink_backend.h` 351-364, `ink_cpu_backend.cpp` 1665-1675) is the third of the free
functions over `InkBackend` the PHOTON path uses, after `ink_photon_set_sidecar()` and `ink_photon_report()`, for the
same two reasons: the header's ABI does not move, and a backend with no PHOTON path answers `false` and changes
nothing.  It returns the slot's own `SlotKvPages::seq_len` - the figure `discard_after()` set on the drop - or
`false` for a slot that is absent, unallocated, or of another backend.  Reading it back rather than counting a
correction keeps one number as the source, which is the rule item 5's first paragraph had to learn the hard way.

*The loop over the slots and not over the batch.*  The first draft walked `batch.n_tokens`, which covers only the
slots that produced a row in this step.  The prefill block needs the figure for a request whose last entry may not
carry a slot id the loop can trust, so it asks every `reqs[s].active`, and `n_want` - the logit rows - is a subset.
Two readers use the figure and both are written:

| where | what it did | what it does now (`ink_serve.h`) |
|---|---|---|
| the prefill raise, 1644-1653 | `rq.cur_pos = rq.prefill_pos;` after `rq.prefill_pos += prefill_fed[s]` | `rq.cur_pos = (rq.last_pos >= 0) ? rq.last_pos : fed_to;`, and `++photon_repositions_` when the reading is behind what was fed |
| the decode raise, 1706-1719 | `++rq.cur_pos;` before sampling | `++rq.cur_pos;` first, then `rq.cur_pos = rq.last_pos` when a reading exists |

Both then clear `last_pos` back to `-1`, so a reader that missed a step cannot reuse the previous step's figure.
`hit_len`'s `rq.cur_pos + 1 >= eff_max_ctx` (1734) and the prefill guard `rq.cur_pos >= eff_max_ctx` (1495) read the
corrected number, which is what the K/V pages can actually hold.

*Why `--photon off` is byte-identical, and not merely "unaffected".*  `last_pos` starts at `-1` in the member's own
initialiser, `prepare_req` resets it with the rest of a request's state (1045), and `ink_photon_slot_seq_len()`
answers `false` on a run with no container, so every run without a PHOTON sidecar keeps `-1` from start to finish and
takes its own counter.  The shipped lines are `++rq.cur_pos` and `rq.cur_pos = rq.prefill_pos` - the same two lines as
before the change - and `photon_repositions_` stays `0` rather than "unused".  That is the whole of the opt-in rule:
no branch is added to the default path, and the counter proves it.

*One line a PHOTON run prints.*  `photon_repositions_` (1167-1170) counts the corrections and the loop prints it once,
the first time one happens (1773-1783): `[ink-serve] N chunk rollover(s) moved a request's position back onto the
surviving prefix`.  `photon_repositions_noted_` is the "printed already" guard, so a long run does not repeat it.

*The build, and the rule the C2248 taught.*  The first build of `strata-inkling` stopped on
`C2248: 'ink2::anonymous-namespace'::CpuBackend::slots_': private` at `ink_cpu_backend.cpp` 1668-1669: the new free
function reads `cpu.slots_` and is not a friend.  The class carries two `friend` declarations of exactly this shape
already (1497-1505) and the fix is the third line of the same rule - a free function over `InkBackend` in `namespace
ink2` has to be named with its `ink2::` qualifier inside the class, or the compiler cannot match the declaration to
the friend it is granting.  With it, `cmake --build … --target strata-inkling --config Release` prints `BUILD_OK`,
and `ink_main.cpp` includes `ink_serve.h` (line 20) and calls `run_serve_loop(cfg, mf, *backend)` (1629), so the code
is on the shipped path of the binary rather than only compiled.

*The server's run-config keys were already written, and 作業 4's half of that is a reading.*  `terminal/setup.py`'s
`photon_engine_args()` (12281-12292) already emits `--native <base.gguf> --photon <container>`, or `--photon off`, and
the `install_inkling2` block records `photon_container`, `photon_box`, `photon_base`, `photon_sidecar` and
`photon_hierarchy` (14516-14525, 14558-14569) with the geometry and the sidecar's SHA-256.  No new key was needed and
none was added: the rule §5 already states holds - *"the remaining keys are records, not flags"* - and only
`strata-inkling` takes the flag, `ink_main.cpp` refusing an unknown option.  `terminal/serve/*.py` carries no `photon`
text at all, which is the same fact from the other side and not a gap.

Verified 2026-12-16 after these edits, in `build/photon-hier/scratch/cfg-cpu-ink`:
`ink_shortconv_rollover_test` **0 failed**, `ink_photon_adapter_test` **0 failed**, `ink_batch_budget_test` **OK**,
`ink_photon_sidecar_handover_test` **0 failed**, and `strata-inkling` builds.  The four tests cover the adapter, the
short-conv roll-back and the budget arithmetic; none of them drives `run_serve_loop()`, so the read-back itself is
**unconfirmed by a run** - it is compiled, on the path, and its shape is checked by reading, which is what the
paragraphs above record.  The same four in a CUDA configure (`build/photon-hier/scratch/cfg-cuda`, `strata-inkling`
**exit 0**, 0 `error C`, 11 928 064 bytes) with `ink_photon_refusals_test` added: **4 / 4 exit 0** -
`docs/photon-manual-verification.md` section 0 carries both, and its 1.2 re-measures the width refusal on both builds
(`EXIT_CPU=2`, `EXIT_CUDA=2`) after these edits.

**7. The two figures a rollover leaves, on the card as well - counted, and not measured.**  The card half of 作業 4 and
作業 5 is a count of call sites and of bytes, taken on 2026-12-16 from the tree, and every line of it is marked as a
count in `docs/photon-manual-verification.md` §2.4:

- `photon_run_rows()` (`ink_cuda_backend.cu` 3020-3038) copies `M × 2304 × 4` bytes and synchronises the stream:
  **18 432 bytes** on a decode step (`M = 1`) and **9 437 184 bytes** at the sidecar's own `chunk` of 512.
- The call is at `ink_cuda_backend.cu` 1896, in `run_single_slot_seq`'s chunk loop, which is **outside**
  `runner_->forward_seq()`; the graph capture is inside it (`ink_runner.cuh` 7390-7429).  The host round trip is
  therefore not inside the capture on the graph path - whether the capture is still taken, and whether a graph
  survives a copy between two of its launches, is 2.4's second row and is **not run**.
- All three card prefill modes reach `photon_run_rows()` once per chunk at the same line (1896), so the flag's cost is
  per chunk and not per mode.  Whether the macro path's `d_cur` holds the same rows at that moment is **unconfirmed
  static analysis** and belongs to the same run.

The K/V half has no card counterpart yet: the CPU drop is `SlotKvPages::discard_after()` and the card's own capacity
rule is `ensure_global_kv_cap()` (`ink_runner.cuh` 4304-4339), which grows the global K/V to a power-of-two capacity
and never shrinks it.  Nothing on the card drops a chunk's K/V today, and 作業 7's flip is the point at which that has
to be settled - `docs/photon-investigation.md` §3.6 items 3, 5 and 6 carry the three prefill modes' question.

## 7. Who decides what, and what each decision was measured on

| who | what | where |
|---|---|---|
| the reference | the shape, the position, the channel | `build/photon-ref/hiergen_model.h` 168-185, 657-714, 730-732; `convert_unlock.cpp` 818-842 |
| the reference's worker, not PHOTON | the layer | `convert_unlock.cpp` 632-652, 827, 838, 845-856 |
| this tree | where the rows would meet the model | `ink_kernels.cuh` 17-112; `ink_cpu_backend.cpp` 427-462; `ink_runner.cuh` 6435-6438, 6552, 8058-8074 |
| this tree | what the hierarchy returns today | `engine/src/photon/photon_hiergen.cpp` 107-305 |
| this tree | what the card would hold | `engine/src/inkling2/ink_batch.h` 192-269 |