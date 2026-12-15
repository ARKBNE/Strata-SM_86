# PHOTON acceptance (Strata-SM_86)

The verification model is **Inkling-2-Mini** — the Kiyo1130 PHOTON container, `architecture: inkling2_loop`, with a
**trained** HierGen sidecar ([`docs/photon-investigation.md`](photon-investigation.md) §2.6). It is the only PHOTON
model confirmed so far, so conditions A-E are written against it and against no other. Nothing here is a target model:
PHOTON is meant to work independently of one model, the shared code lives in [`engine/src/photon/`](../engine/src/photon)
and each engine carries a small adapter
([`docs/photon-investigation.md`](photon-investigation.md) §3.5.5). The Qwen4 route is wired and its hierarchy is
**not implemented** — waiting for a trained sidecar (§2.3: the published one is all zero and cannot verify anything).

**Status: none of A-E is met yet.** The reader is in, the shared hierarchy arithmetic is in and matches the reference,
and both adapters hand it the engine's rows — CPU (`ink_cpu_backend.cpp`) and card
(`cuda/ink_cuda_backend.cu`) — but the hierarchy does not change decoding yet, so `--photon` is still the report path
only and a run says so at start-up ([`photon_start_line()`](../engine/src/photon/photon_sidecar.cpp)). What follows is
the list as of 2026-12-15 (the owner's), each condition with what it is measured against and what is missing. The
runs that need a card, a download or port 11072 stopped are written item by item in
[`docs/photon-manual-verification.md`](photon-manual-verification.md).

---

## The conditions

### A. The container reaches a running server

`START-HERE.bat --setup`, and at the model question (`Which model? [1]:`) a `.photon` URL: download → configuration →
server start, and PHOTON is on. The non-interactive `--model <URL>` gives the same result through the same code
([`setup.py`](../terminal/setup.py)'s `_photon_source` block, `photon_fetch()`, `photon_engine_args()`). The start-up
log carries `PHOTON: on / chunk=… / sidecar=…`, and the OpenAI-compatible API returns tokens.

- Today: the route exists and is reachable (`--photon FILE_OR_URL --family …`, `--model <URL>`, the model screen).
  The log line is the **not applied** form until the hierarchy runs.
- Missing: the hierarchy itself, and a card run — the 16.4 GiB container has never been downloaded on this PC.

### B. `--photon off` is the untouched path

With `--photon off`, or with no flag at all, the greedy decode token list is **identical** to the path of before —
checked on **both** the Inkling route (`strata-inkling`) and the Qwen4 route (`strata`, `strata-q4-lite`).

- Today: verified by construction (the flag is parsed into `Opts::photon_state` / `ServeConfig` and the only code that
  reads it is the report block) and by the CPU test; **the greedy token list has not been run**, because a PHOTON run
  has never had a card to itself (port 11072 serves the 24 GB card).
- Missing: the two token lists, one per route.

### C. The hierarchy matches the reference implementation - on the CPU **and** against the card's output

Against [`photon_hiergen_ref.py`](../engine/tests/photon/photon_hiergen_ref.py) — the Step B0 reference, with its
geometry parameterised — within **rel_l2 ≤ 1e-5** and **max_abs ≤ 1e-4**, in three cases. The three are not written
down twice: they live in the reference's own `CASES` and `photon_hiergen_ref.py gen --list` prints them as
`name<TAB>argument…`, which is what the C++ test reads. Today they are:

1. a random sidecar at the **Qwen4 shape** (width 2048, rank 16, chunk 64, prefix 4, tail 16, 320 tokens);
2. a random sidecar at the **Inkling shape** (width 2304, rank 64, chunk 512, prefix 16, tail 128, 2048 tokens);
3. the **real Inkling sidecar** (§2.6), on the same 320 tokens.

**And, from stage ② (owner, 2026-12-15, item 2): the same cases with the same inputs and the same tolerances against
the CUDA output of the engine**, not only against the CPU path. A case whose free VRAM is too small is run from
`tools/photon-acceptance.bat` instead of from the build tree, and the script says which one it skipped and why.

- Today: the C++ arithmetic (`engine/src/photon/photon_hiergen.cpp`) matches the reference inside both tolerances.
  `photon_hiergen_test` reports **`0 failed, 0 skipped`** on all three cases (cases 1-3 above, built from the
  `ref-*` folders `photon_hiergen_ref.py gen` writes), and on `--dir ref-small` - a 48-token prompt with a tail, six
  chunks, the last of them short. Every intermediate is compared by name: `first_token`, `n_tokens`, `group_size`,
  `down`, `up`, `scores`, `weights`, `pooled_rms`, `lat_rms`, `weights_sum`, `topk`, the five summary figures, `ctx`
  and `tail_tokens`. The reference's `selftest` passes 3/3. The test now reads the case list from the reference
  (`photon_hiergen_ref.py gen --list`) and writes under the build folder, so `ctest -C Debug -R photon` regenerates
  everything it needs and leaves nothing beside the sources.
- Missing: the CUDA half. The CPU path is matched; nothing has been run against a card output yet (stage ②), and this
  card had ~555 MiB free on 2026-12-15 (24021 of 24576 MiB in use, the 11072 server), so the CUDA runs belong in
  [`docs/photon-manual-verification.md`](photon-manual-verification.md) item 2.3 and in the acceptance script until
  the card is free. What is measured there already is that the same five tests pass in a **CUDA** configure
  (`photon_sidecar_test`, `photon_hiergen_test`, `photon_hiergen_ref_fixtures`, `ink_photon_adapter_test`,
  `ink_photon_refusals_test`: 5 / 5, 2026-12-15) — the arithmetic against the reference, not the card's own output.
- Also missing: the hierarchy is not in a model's run yet (stage ②). The geometry comes from the sidecar in every
  case — no model value is written down in the PHOTON code (§3.5.5).

### D. It fits, and the unsupported combinations say so with numbers

A configuration that fits in **24 GB** runs beside the existing caches. A combination that does not fit, and the ones
**MTP / `--drafter` / `--expert-cache` / `--parallel` / `--kv-streaming`** name, end in an **explicit error with the
numbers** — never a quietly wrong output.

- Today: the per-chunk KV and the latents are not implemented, so nothing is priced yet. `plan_vram_reserve()` /
  `plan_prefill_chunk()` and `SlotMemBudget` are where the cost goes
  ([`docs/photon-investigation.md`](photon-investigation.md) §3.5.3).
- Missing: the budget arithmetic, the refusal list and a measurement of the 24 GB fit for a 16.4 GiB base.

### E. Quality and speed on the real model

On the **real Inkling model**, PHOTON on against off: document Q&A and needle-in-a-haystack for quality, decode tok/s
for speed, at the context lengths the model supports (**8K / 32K / 64K / 128K**). **A poor result is not a stop** — the
numbers go into these docs and into the README as they come out. The sidecar is **not** all zero (measured, §2.6), so
the comparison means something.

- Today: nothing measured. The only outside number is
  [photon-scout](https://github.com/kr4ckhe4d/photon-scout) on an AMD R9700 (0.99x - 1.08x below 64K, 1.42x at 128K,
  document Q&A 10/10 → 5/10) — **their hardware, their measurement**.
- Missing: the run. `tools/photon-acceptance.bat` is where it goes, download and start included.
- How big the run is, counted: **eight cells** (the four lengths x on / off), **one model load each**, and
  **`8 x (4 + N + M)` runs** inside them - `N` the document Q&A prompts and `M` the needle depths, both the owner's.
  The floor, one document and one needle, is 48 runs over 8 loads. **The count is written in
  [`docs/photon-manual-verification.md`](photon-manual-verification.md) 2.6; the time of a single run is not
  measured**, and the first cell run on this card is what replaces it.

---

## Running them

[`docs/photon-manual-verification.md`](photon-manual-verification.md) is the by-hand half: every item that needs a
free card, a download or the server on 11072 stopped is written there with what it is for, what to check first, how to
stop it (its PID), the command, the expected output and the criterion, how to paste the result, how to undo it and
how to roll back on failure — and the unknowns sit under its "Questions for owner" instead of being guessed.

`tools/photon-acceptance.bat` runs what can be run without a card (the reader's tests, the reference's `selftest`, the
C++ checks) and then states what needs the card and the 16.4 GiB download. Nothing in it stops the server on 11072:
check `nvidia-smi` first, since a running server holds the VRAM. From stage ② the script also carries the runs that
need a free card — condition C against a CUDA output and condition E — so that a card can be borrowed only once.

| condition | what measures it | status |
|---|---|---|
| A | the acceptance script's install step + the start-up line of the log | route in place, hierarchy pending; the 16.4 GiB container has never been downloaded on this PC |
| B | the two greedy token lists (Inkling, Qwen4) | not run |
| C | `photon_hiergen_ref.py gen` + the C++ parity test, CPU **and** CUDA | CPU: **done**, 0 failed, 0 skipped in all three cases. CUDA: the same five tests pass in a CUDA configure (2026-12-15); the card's own output is not run yet |
| D | the planner's numbers and the refusal list | the refusal rule is in and tested (`ink_photon_refusals_test`); the 24 GB fit is not priced |
| E | the acceptance script's measured run | pending |
