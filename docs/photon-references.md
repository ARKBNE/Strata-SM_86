# PHOTON (HierGen) - the sources this work was read from

Everything in [docs/photon-investigation.md](photon-investigation.md), `engine/src/photon/`,
`engine/include/strata/photon/`, `engine/tests/photon/` and `tools/photon_probe.py` was written from the sources
below. This page records **what was read, when, under which licence, and whether any code was taken over**. It is a
record, not a plan: the plan is in the investigation note.

Read on **2026-12-14** on this PC. Where a number is quoted here it is either measured by us (and says what it was
measured on) or marked as somebody else's measurement. The paper itself is recorded as "abstract page only" below:
the abstract text and the author list were read through the arXiv API
(`https://export.arxiv.org/api/query?id_list=2512.20687`) and the licence line off the abstract page
(`https://arxiv.org/abs/2512.20687`). The PDF was not read here.

---

## 1. The paper and the announcement

| source | what it is | what was read from it | licence | code copied |
|---|---|---|---|---|
| [arXiv:2512.20687](https://arxiv.org/abs/2512.20687) | *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, Akira Sakai, arXiv v2, 2026-01-08. **No affiliation is shown on the arXiv page** - see the note under the table. | **abstract page only** (the abstract text via the arXiv API, the licence line off the page): a hierarchical autoregressive model — a bottom-up encoder compresses tokens into low-rate contextual states, lightweight top-down decoders reconstruct fine-grained token representations in parallel, and recursive generation updates only the coarsest latent stream | CC BY-NC-ND 4.0 (the arXiv listing's display) | no code copied |
| [ACL 2026, 2026.acl-long.1778](https://aclanthology.org/2026.acl-long.1778/) | the same work, published | nothing beyond the paper above; listed so the citation is findable | ACL anthology | no code copied |
| [Fujitsu, research article](https://global.fujitsu/en-global/technology/research/article/topics/202606-photon-architecture) | the vendor's own description | the announcement only. It did **not** yield an author affiliation on 2026-12-14: fetching it from here returned a Vercel security page, so no sentence of it is quoted below | Fujitsu's page | no code copied |

**On the authors' affiliation**: the arXiv API and the abstract page list the five names and no institution, so no
affiliation is claimed for any of them here. The one that is known is Yuma Ichikawa, and the source for it is
PHOTON Rebuilt's own README (<https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver>), read 2026-12-14,
which opens: *"Dr. Yuma Ichikawa of Fujitsu's Artificial Intelligence Research Institute granted permission to
publish this independent implementation for noncommercial, no-fee use only."* Nothing else in this repository
attributes a person to an institution.

**The paper is not the model this fork runs.** PHOTON in the paper is a hierarchical autoregressive *model*. What is
implemented here is the **PHOTON Rebuilt format**: HierGen inference from a hierarchy sidecar attached to an
already trained GGUF model, read from a `.photon` container (§2 below). The paper is the reason the feature exists
here and the vocabulary it uses; no number in this repository comes from it, and the tensors, shapes and constants
the loader reads come from the sidecar's own metadata (§2.3 of the investigation note).

## 2. PHOTON Rebuilt (the format's reference implementation)

- <https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver>
- the mirror used while reading: <https://github.com/Tritlo/fujitsu-kozuchi-photon-rebuilt-ver>

**Licence: PHOTON Rebuilt Noncommercial No-Fee License 1.3** - non-commercial, no fee. Checked on 2026-12-14 in that
repository's own `LICENSE` file
(<https://raw.githubusercontent.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/main/LICENSE>), whose first line
carries the same title and version; §1 of it also states that the project is an independent reconstruction, not an
official PHOTON implementation. See the Licensing note at the bottom of this page.

**What was read from it** (a list, not a table: one of the rules below contains a `|` character, which a table cell
reads as a column boundary):

- `PHOTON-FORMAT.md` — the container: the magic `b"PHOTON1\n"`, the u64 header length, the JSON header and its
  4 KiB alignment, and the member table. This is what
  [`tools/photon_probe.py`](../tools/photon_probe.py) parses and what
  [`engine/include/strata/photon/photon_file.hpp`](../engine/include/strata/photon/photon_file.hpp) reproduces.
- `hiergen_model.h` — the **tensor contract**: the tensor names, their shapes, and the settings (`chunk`, `prefix`,
  `rank`, `tail`, `steps`) with their ranges. This is the table in §2.2 of the investigation note, and it is what
  `check_sidecar()` in [`engine/src/photon/photon_sidecar.cpp`](../engine/src/photon/photon_sidecar.cpp) enforces.
- the bundled `converter.py` / `bundle.py` — the validation rules the sidecar has to satisfy (the chunk weights are
  non-negative and add up to 1 within `1e-4`, every tensor is F32, `embedding_rms > 0`) and how the container is
  written.

**A second reading of the same repository, 2026-12-15**, asked one question: *does its own specification say how the
context is used in decoding* (the owner's item 3). Six files were fetched over HTTPS into
`build/photon-ref/` — a scratch folder that git ignores, read there and not committed — and read:
`PHOTON-FORMAT.md`, `README.md`, `PHOTON-ADAPTER.md`, `src/hiergen_model.h`, `src/photon_retrofit.h`,
`runtime/README.md`, then `photon.py` and `src/convert_unlock.cpp` (the last two only after the first reading showed
that `Session` is declared in the worker, not in the headers). The tree listing came from the GitHub API
(`…/git/trees/HEAD?recursive=1`, 116 entries at `main`, α1.4.1).

What the specification says, and what it leaves open. **It says a great deal about the order of the work and nothing
about where the context enters the base model:**

- `PHOTON-FORMAT.md` is the container only — the magic, the JSON header, the 4 KiB alignment, the two members, and the
  optional `photon.mtp_*` fields. **No decode step, no session, no context.** It ends where this repository's own
  `photon_file.hpp` ends.
- `hiergen_model.h` — the part that does answer the question, at a level above the engine. `LearnedHierarchy`
  (line 5) holds the tensors, `condition(parent)` (168-185) turns one parent row into `prefix` rows of `width` values
  through `converter_down` / `converter_up` / `converter_gate` / `converter_bias` scaled by `embedding_rms`, and
  `summarize()` (115-166) is the chunk's pooled-and-projected summary. The generation loop (602-…) keeps **two**
  sessions: a `coarse` one fed the chunk latents and a `local` one fed the tokens. On every chunk rollover
  `apply_parent()` (657-714) runs `hierarchy.condition(coarse.hidden())` and hands the result to
  `local.prefill_latents(prefix_latents, …)` (693), before the tools prefix, the user header, the retrieved records
  and the instruction copy. The comment at 730-732 states the rule in one sentence: *"The first chunk has no
  preceding context. It starts directly from the original token embeddings. Later chunks receive only P(prefix) and
  their own tokens, including during generation."*
- The **session** is where the answer stops. `Session::prefill_latents()` is declared in the worker
  (`src/convert_unlock.cpp` 818-842) and takes `std::vector<std::vector<float>>` — rows of `width` floats — which it
  feeds through `llama_batch_ext_add_embd()` / `llama_batch_ext_add_embd(... embedding)`: the context enters as
  **embeddings of the base model**, one row per prefix position, in place of a token lookup. It does not say which
  tensor of the base model those rows stand in for, and it does not say how the two sessions' KV are priced or
  checkpointed together. `Session` is built with `llama_model_n_embd_out(model) != width` deciding whether the
  backend returns a *projected* hidden state (634, 648-652, 845-856), which is a llama.cpp fact, not a PHOTON one.
- `README.md` describes the feature around it — `--header-first` (18-26), the `latent_serving_status` audit
  (178: `raw_only` / `teacher_only_latents` / `serving_eligible_unverified` / `unverified_worker`), `--compact-kv`,
  `--fast-prefill` — and never describes the geometry of the injection. `PHOTON-ADAPTER.md` is the training side
  (the encoder / ICAE / LoRA route), not the serving side.

**What follows for this repository.** The specification settles the *shape and the position* of the question — a
`prefix`-long row block injected as the base model's embeddings, only for the chunks after the first, re-read on
every rollover — and it settles that the answer is a model question below that level. §3.6 of
[`photon-investigation.md`](photon-investigation.md) records the three options this leaves for Inkling and keeps the
choice with the owner; nothing here was pasted, the lines above are named and read.

**Was any of it copied?** The three items above were read for names, shapes and rules, not for text. What this
repository writes is [`engine/src/photon/photon_file.cpp`](../engine/src/photon/photon_file.cpp) (300 lines),
[`photon_sidecar.cpp`](../engine/src/photon/photon_sidecar.cpp) (160),
[`photon_file.hpp`](../engine/include/strata/photon/photon_file.hpp) (153),
[`photon_sidecar.hpp`](../engine/include/strata/photon/photon_sidecar.hpp) (55),
[`engine/tests/photon/photon_sidecar_test.cpp`](../engine/tests/photon/photon_sidecar_test.cpp) (306) and
[`engine/tests/photon/photon_hiergen_ref.py`](../engine/tests/photon/photon_hiergen_ref.py) (426). The language
differs throughout (C++17 and Python against a C++ header and a Python converter), the comments are this
repository's, and no file carries a licence block from the reference. **Not fully verified**: the comparison was a
reading comparison of the files above against the sources, not a diff against the repository's working copies of
`PHOTON-FORMAT.md` and `hiergen_model.h` (those live outside git, in the investigation's scratch).

## 3. NDTNHT4/Qwen4-35B-A3B-FP8-Abliterated-IQ4_XS-PHOTON

- <https://huggingface.co/NDTNHT4/Qwen4-35B-A3B-FP8-Abliterated-IQ4_XS-PHOTON>

**How it was used**: the 18.28 GiB `.photon` container was inspected by HTTP range requests
(`tools/photon_probe.py` for the container header, `gguf-py` 0.19.0 for the sidecar's own GGUF), and the result was
written to [`tools/photon-sidecar-dump.txt`](../tools/photon-sidecar-dump.txt) and
[`tools/photon-sidecar-values.txt`](../tools/photon-sidecar-values.txt). **No weight was taken into this
repository** - nothing binary is committed, and the temporary copy was deleted after the dump.

**What was measured there** (this is our measurement of that file, §2.3 of the investigation note):

- the five projection tensors (`chunk_down`, `chunk_up`, `converter_down`, `converter_up`, `converter_bias`) are
  **all zero**, and `converter_gate` is **all one**;
- `chunk_weights` is 0.010782 - 0.021713 and sums to 1.0; `embedding_rms` is 0.00840760;
- `photon.calibration` is `backend: native`, `device: cpu`, `pooling_slope: -0.35`, `prefix_gain: 1.0`,
  `training_steps: 8`, NLL 3.7117 -> 3.6755;
- the shapes match the contract exactly (width 2048, rank 16, chunk 64, prefix 4).

So the published sidecar is an **identity path**: it exercises the format and nothing else. That is why the reference
tests of Step B0 run on a fixed-seed non-zero sidecar instead.

## 4. Unofficial implementations (related work, not used as a source)

- <https://github.com/adybag14-cyber/Photon-unofficial>
- <https://github.com/lu-zero/photon>

**Not opened as sources for this repository.** Step B0's reference was written from the format's own description
(§2.2, §2.3 above), in the general manner of a reference implementation, and the two repositories above are recorded
as **related work, not used as a source**. They are worth reading next to
[`engine/tests/photon/photon_hiergen_ref.py`](../engine/tests/photon/photon_hiergen_ref.py) if you want to compare a
second reading of the same format.

## 5. A third-party evaluation (not our measurement)

- <https://github.com/kr4ckhe4d/photon-scout>

An evaluation of PHOTON added after training, on an **AMD R9700**. Its numbers, as it reports them:

| what | what it found |
|---|---|
| document Q&A | 5/10 with the hierarchy against 10/10 without |
| decode speed below 64K context | 0.99x - 1.08x of the plain path |
| decode speed at 128K | 1.42x |

**These are its numbers on its hardware, not this repository's.** Nothing here has been re-measured, and the 3090
runs of this fork have no PHOTON decode measurement at all yet (§3.2 of the investigation note). The method -
document Q&A and a needle-in-a-haystack, on and off - is what the decision gate after Phase B copies (§3.1 of the
investigation note).

## 6. Public sidecars with trained weights (both are Inkling-2-Mini)

- <https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON>
- <https://huggingface.co/Tdamre/Photon-Unofficial-Inkling-2-Mini>

Listed as the existence proof that a **non-zero** sidecar is buildable, and as the shape of a file to compare a
hand-built Qwen4 sidecar against. **Neither is usable for Qwen4-35B-A3B** - the width, rank and chunk of an
Inkling-2-Mini model are not this model's.

The Kiyo1130 container was read on 2026-12-14 (§2.5 of the investigation note): its `hierarchy.gguf` member
(13,283,328 bytes at offset 17,629,761,536, sha256 `0cb860cc…`) was fetched by HTTP range requests and read
completely with `gguf-py` 0.19.0 - 8 metadata entries (`general.architecture = inkling2_photon`, chunk 512,
prefix 16, rank 64, steps 112, tail 128) and 9 F32 tensors whose shapes match the format's own table for width
2304. The second repository was not opened.

## 7. A related engine (not used)

- <https://github.com/CerebralCoding/refract>

**Not used as a source** for anything in this repository.

---

## Licensing note

This fork descends from [Niko1221/Strata](https://github.com/Niko1221/Strata), which is **MIT**
(`notices/` and `LICENSE` at the repository root). The PHOTON Rebuilt reference implementation is under the
**PHOTON Rebuilt Noncommercial No-Fee License 1.3** - non-commercial use at no fee, the version number taken from the
first line of its `LICENSE` file, fetched 2026-12-14 - and the PHOTON paper's arXiv listing shows **CC BY-NC-ND 4.0**.

This is a record of what was read, not a legal opinion. The policy this repository follows is the narrow one:
**the reference is consulted for the specification only** - tensor names, shapes, settings, container layout - and
the code is written here (`engine/src/photon/`, `engine/tests/photon/`), so no licensed source text or source code is
carried into the tree. If this work is ever distributed commercially, or if a stricter reading of the licence is
wanted, that is a decision for whoever owns the release, and the files above are the list to start from.