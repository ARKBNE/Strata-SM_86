# PHOTON (HierGen) in Strata-SM_86 - investigation and plan

Status: **Phase A is in the tree** (the container reader, the sidecar checks and the `--photon off|on|<file>`
switch, `engine/src/photon/` + `engine/tests/q4lite/photon_sidecar_test.cpp`), Phase B waits for the owner. §3.2
records what `--photon off` is verified against and what is still open.

PHOTON is *Parallel Hierarchical Operation for Top-down Networks*
([arXiv:2512.20687](https://arxiv.org/abs/2512.20687)), a per-layer hierarchy ("HierGen") that is trained on top of
an already trained model and applied at inference time. In this repository the target is
**Qwen4-35B-A3B on an RTX 3090 (sm_86, 24 GB)**, Windows and Linux, behind an opt-in switch that is **off by
default**.

---

## 1. What Strata looks like today (what a PHOTON run must hook into)

### 1.1 Two programs, one family

- `engine/src/program/generate.cpp` (27,342 lines) builds the `strata` program: it reads the metadata of the GGUF
  given with `--native` (or `--model`) through `strata::GgufFile` / [`gguf_split_paths()`](engine/include/strata/artifact/gguf_split.hpp),
  derives a family with [`model_family_from_arch()`](engine/include/strata/artifact/model_family.hpp)
  (`Unknown, Qwen4Exp, Qwen35Moe, Hy4Flash, Inkling2Loop, Ling32Air`) and dispatches to a dedicated engine
  (`qwen35::run()`, `hy4_flash::run()`, ...). That dispatch is the single place a PHOTON route belongs: a sidecar
  is not a new family of its own, it is a *wrapper around the Qwen4Exp path*.
- `engine/src/q4lite/q4_main.cpp` is the second program (`strata-q4-lite`), the standalone host for the `.strata
  v1.1` builds. [`ignored_flag_arity()`](engine/src/q4lite/q4_main.cpp#L108) is the table of flags this build
  accepts but ignores; a new flag has to be declared or listed there, otherwise the parser rejects it.
- The Python side names the files and the flags:
  [`terminal/strata_control/qwen4_family.py`](terminal/strata_control/qwen4_family.py) (`FAMILY`,
  `ARCH="qwen4exp_q4_lite"`, `SHAPE="q4_lite"`, `GGUF_PROGRAM="strata"`, `STRATA_PROGRAM="strata-q4-lite"`,
  `ENGINE_FILE_FLAGS = {"model": "--native", "ple": "--ple-gguf", "mtp": "--mtp", "vision": "--vision",
  "loop": "--loop-adapter"}`), [`terminal/serve/qwen4_kind.py`](terminal/serve/qwen4_kind.py)
  (`CONFIG_KEYS = ("qwen4_mtp", "qwen4_mtp_mode", "qwen4_loop")`), and
  [`terminal/setup.py`](terminal/setup.py) (`qwen4_gguf_prepare`, `qwen4_ext_listing`, `adopt.py` for `.strata`).

### 1.2 The forward path

- [`Q4Engine`](engine/src/q4lite/q4_engine.hpp): `init(GpuModel&, EngineOptions&, PleTable*, err&)` and **one**
  `forward()` used for decode (N=1), the verify batch (speculative) and prefill chunks. `EngineOptions` carries
  `max_tokens, max_ctx, kv_format, slots, kv_elastic, loop_*, moe_tc_*, capture, profile`.
- [`SessionState`](engine/include/strata/core/session.hpp): GDN recurrent state, one `QsaState*` per QSA layer,
  MoE/block scratch, `R`, the layer-range carve (`layer_lo/hi`, `qsa_ord0`), and PLE kept as *sequence* state
  (`ple_prev[2]`, `ple_token`, `ple_hist`, `PleRun ple`). `session_bytes/init/release/zero`, `session_token`,
  and the captured graphs (`session_capture`, `session_replay`, `session_replay_full`) live here.
- [`prefill`](engine/include/strata/prefill/prefill.hpp): chunked prompt processing across all 48 layers,
  `PrefillStats`, expert-cache loans. Chunk size defaults by free VRAM in the host
  (>= 20 GiB -> 1024, 14-20 -> 512, else 256).
- [`MtpDrafter`](engine/include/strata/core/mtp.hpp): the model ships one MTP layer; dense attention over seen
  cells; all 512 routed experts of the drafter are kept in VRAM (708 MB). `--spec K`, `--batch-mtp`.
- Weights: [`q4_model.hpp`](engine/src/q4lite/q4_model.hpp) (`HcWeights`, `GdnLayer`, `AttnLayer` incl. the
  `ix_qk` indexer, `MoeLayer`, `PleLayer`), loaded through
  [`NativeDense::load()`](engine/include/strata/core/native_dense.hpp) (`served_names()`,
  `weight_bytes_for()`, `gguf_carries_q8_hc()`).

### 1.3 `--expert-cache auto` and `--parallel`

- `--expert-cache auto` sizes itself from the free VRAM at start (~3.19 MiB per slot): on this card about
  **4,300-4,500 of the 10,240 (layer, expert) slots stay resident** and the rest is streamed from pinned host
  memory (or SSD) over PCIe. [`q4_tier.hpp`](engine/src/q4lite/q4_tier.hpp) gives
  `expert_hot_order()` and `q4_free_device_bytes()`, and the slabs are addressed through `slab_ptrs`, so a host
  slab is read in place. This is the working mode, not an error.
- `--parallel` / `--batch` / `--slots N` set `o.parallel`, i.e. how many sessions share the weights and the KV
  budget. `terminal/strata_control/qwen4_family.py` caps it (`PARALLEL_MAX = 64`, `PARALLEL_DEFAULT_CAP = 16`,
  `PARALLEL_ENGINE_FLOOR_GIB = 0.625` per slot).
- Related runtime switches: `--kv-resident`, `--kv-grow`, `--vram-elastic`, `--memory-limit-mib`
  ([`docs/VRAM_ELASTIC.md`](docs/VRAM_ELASTIC.md)).
- Consequence for PHOTON: HierGen adds a per-chunk latent cache and a bounded-attention KV pool on top of the
  existing cache. Every extra buffer competes with the expert slots, so PHOTON and `--parallel`/`--expert-cache
  auto` interact. The plan says: **measure first, and answer with an explicit error where a combination is not
  supported** (Phase E).

---

## 2. The `.photon` v1 format, verified against real files

References (read, not copied - see §5):

| Source | Used for |
|---|---|
| `NDTNHT4/Qwen4-35B-A3B-FP8-Abliterated-IQ4_XS-PHOTON` (HF, apache-2.0 tag) | the real 18.28 GiB container, read by HTTP range requests |
| `kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver` (GitHub repo `gh_rebuilt_*`) | the v1 format document, `hiergen_model.h`, the licence |
| the bundled `converter.py` / `bundle.py` shipped with the HF repository | the container writer and the sidecar validation rules |

### 2.1 Container (verified from the real file, [`tools/photon_probe.py`](tools/photon_probe.py))

```
b"PHOTON1\n"  <u64 header length>  JSON header (<= 128 KiB)  padding to a 4 KiB boundary
              base.gguf            hierarchy.gguf
```

`python -X utf8 tools/photon_probe.py <URL> --all --skip base.gguf` output for the NDTNHT4 file:

```
format=photon-container version=1 entries=['base.gguf', 'hierarchy.gguf']
  base.gguf:      offset=0             size=19622558304  sha256=c92d0c24...
  hierarchy.gguf: offset=19622559744   size=1377824      sha256=38018038...
runtime.format      = photon-hiergen-portable-v1
runtime.source      = {"architecture":"qwen4exp","bytes":19622558304,"embedding_offset":430453856,
                       "embedding_rows":248320,"embedding_type":"iq4_xs","path":"base.gguf",
                       "tensor_count":1053,"width":2048}
runtime.hierarchy   = {"source_sha256":"c92d0c24...","chunk_size":64,"prefix_tokens":4,"training_steps":8,
                       "prompt_tail_tokens":16,"weights":"hierarchy.gguf","retrieval_tokens":0,
                       "tool_context_tokens":0,"active_turn_tokens":0,"weights_sha256":"38018038..."}
runtime.compatibility = {"context":1048576,"embedding_interface":"token-conditioned",
                         "hidden_interface":"backend-result","logits_max_abs_error":8.540775775909424,
                         "logits_relative_l2":0.4111409248750459,"sampled_tokens":8}
runtime.calibration keys = backend, device, train_examples, validation_examples, train_examples_used,
                           validation_nll_initial, validation_nll_final, pooling_slope, prefix_gain,
                           train_sha256, validation_sha256
```

Facts that matter for the loader:

- `base.gguf` is a plain `qwen4exp` GGUF (1,053 tensors, width 2048, vocab rows 248,320, embedding in `iq4_xs`),
  stored **unaltered**, and `runtime.hierarchy.source_sha256` is its sha256 - so the base part can be handed to
  the existing `--native` path as it is, and the sidecar can be tied to it by hash.
- The sidecar is 1.3 MiB. That is nothing on a 24 GB card.
- `runtime.compatibility.logits_max_abs_error = 8.54`, `logits_relative_l2 = 0.41` over 8 sampled tokens: the
  reference implementation itself reports a coarse logit match. Any parity tolerance we choose must be stated
  next to that number, not invented.

### 2.2 The HierGen sidecar (three independent sources agree)

Tensors, all `F32`, from `converter.py`'s `validate_weights()` and `hiergen_model.h`:

| name | shape | note |
|---|---|---|
| `photon.chunk_weights` | `(chunk,)` | non-negative, `|sum - 1| < 1e-4` |
| `photon.chunk_down` | `(width * 4, rank)` | |
| `photon.chunk_up` | `(rank, width)` | |
| `photon.converter_down` | `(width, rank)` | |
| `photon.converter_up` | `(rank, width * prefix)` | |
| `photon.converter_gate` | `(width, prefix)` | |
| `photon.converter_bias` | `(width, prefix)` | |
| `photon.embedding_rms` | `(1,)` | must be > 0 |
| `photon.salience` | `(width,)` | **optional**; `salience_scale = scale * sqrt(width)` |
| `photon.mtp_down` / `photon.mtp_up` | `(2*width, mtp_rank)` / `(mtp_rank, mtp_steps*width)` | **optional** (MTP bundle) |

Metadata keys (`photon.chunk_size`, `photon.prefix_tokens`, `photon.rank`, `photon.prompt_tail_tokens`,
`photon.training_steps`, `photon.source_sha256`, optional `photon.nonlinear_mlp`, `photon.salience_heads`,
`photon.mtp_steps`, `photon.mtp_rank`), constraints: `4 <= chunk <= 2048` and `chunk % 4 == 0`, `2 <= prefix <= 32`,
`1 <= rank <= 256`, `0 <= tail < chunk`, `training_steps > 0`. The architecture string is `photon_hiergen` (or
`inkling2_photon`). Inference pools a chunk by `group_size = chunk / groups`, applies the log chunk weights and the
salience dot product, then a softmax over the resulting logits.

### 2.3 Phase A step 1 - the sidecar dumped from the real file

`hierarchy.gguf` (1,377,824 bytes at offset 19,622,559,744) is fetched whole by HTTP range requests, parsed with
`gguf-py` 0.19.0, and the temporary copy is deleted again (nothing binary is committed). Raw output:
[`tools/photon-sidecar-dump.txt`](tools/photon-sidecar-dump.txt),
[`tools/photon-sidecar-values.txt`](tools/photon-sidecar-values.txt).

Measured, and it **replaces** the table of §2.2:

| name | shape (measured) | values |
|---|---|---|
| `photon.chunk_down` | `(8192, 16)` = (width*4, rank) | **all zero** |
| `photon.chunk_up` | `(16, 2048)` = (rank, width) | **all zero** |
| `photon.converter_down` | `(2048, 16)` = (width, rank) | **all zero** |
| `photon.converter_up` | `(16, 8192)` = (rank, width*prefix) | **all zero** |
| `photon.converter_bias` | `(2048, 4)` = (width, prefix) | **all zero** |
| `photon.converter_gate` | `(2048, 4)` = (width, prefix) | **all one** |
| `photon.embedding_rms` | `(1,)` | 0.00840760 |
| `photon.chunk_weights` | `(64,)` | 0.010782 - 0.021713, sum 1.00000000 |

Metadata: `general.architecture = photon_hiergen`; `photon.source_sha256 = c92d0c24...` (the base GGUF);
`photon.chunk_size = 64`, `prefix_tokens = 4`, `rank = 16`, `prompt_tail_tokens = 16`, `training_steps = 8`;
`photon.calibration` = `{"backend":"native","device":"cpu","pooling_slope":-0.35,"prefix_gain":1.0,
train/validation examples 8/4, nll 3.7117 -> 3.6755}`. The file's sha256 matches the container entry
(`38018038...`). No `photon.salience`, no `photon.mtp_*`, no `photon.nonlinear_mlp`, no `salience_heads` keys.

Consequences for the plan:

1. **Shapes, dtypes and metadata match §2.2 exactly** (width 2048, rank 16, prefix 4, chunk 64). The loader
   contract in §2.2 stands.
2. **The trained weights are zero.** All five projection tensors are `0.0` and the gate is `1.0`. The hierarchy
   therefore reduces to the identity path for this sidecar: a chunk of 64 tokens is pooled with `chunk_weights`
   (uniform 1/64 in practice) and passed through unchanged. `embedding_rms` is the only non-trivial constant
   (0.0084 = 1/sqrt(14200)-class scale). This is what the repository's README itself calls
   "practicely broken lol", and it means **this file is a format specimen, not a quality model**: PHOTON quality
   cannot be measured with it. A trained sidecar is a prerequisite for Phases B-E and is an owner decision.
3. `pooling_slope = -0.35` and `prefix_gain = 1.0` are calibration constants that a Phase B implementation needs
   (they are in the metadata, not in the tensors), so the loader must read `photon.calibration` too.
4. `tools/photon_probe.py` still cannot parse a member's own GGUF header (`hierarchy.gguf: header not readable`);
   the dump above comes from `gguf-py`. The probe is kept for the container header and the `runtime` manifest only.
5. The **base model is `Qwen4-35B-A3B-FP8`** (the repository's tag). On this card the served models are the
   Q8 / Q4 builds, so the FP8 bundle is a format reference, not the run target.

---

## 3. Plan (waits for approval)

Design policy:

- **Opt-in, off by default.** `--photon on|off`, default `off`; with `off` the engine path is untouched and the
  output must stay byte-identical (no new default, no reordering of an existing path).
- The sidecar is a *sidecar*: `base.gguf` goes to the existing `--native` loader. The `.photon` reader only
  extracts the member, checks `photon.source_sha256` against the base GGUF it is about to load, and hands the
  weights to a new `engine/src/photon/` module.
- Everything new lives under `engine/src/photon/` + `engine/include/strata/photon/`, mirroring the
  `q4lite`/`hy4flash_gguf` layout and the `StrataFileReader` style of
  [`q4_file.hpp`](engine/include/strata/q4lite/q4_file.hpp).
- Phase order A-E, one commit each, **stop and report after each**.

- [x] **Step A - container + sidecar loading (done, 2026-12-14).** `strata::photon::PhotonFile::open()` (magic, u64
  header length, JSON header, 4 KiB alignment, member offsets payload-relative), the sidecar tensor reader
  (names/shapes/types from §2.2, all F32, `check_sidecar` + `read_sidecar`), and the `--photon off|on|<file>` flag
  wired into `q4_main.cpp`'s parser plus the container report in `main()`. Two deviations from the plan above, both
  for the same reason - the model runs from `engine/src/q4lite`, not from `generate.cpp`:
  the `photon_hiergen` family entry is **not** in `model_family.hpp` (nothing there reads a `.photon`; the family
  check belongs to `--native` GGUF files) and `generate.cpp` is **not** touched (no dispatch to change until Phase
  B has a hierarchy to run). The sidecar's tensor table was dumped from the real file with gguf-py and is §2.3.
  / Target: `engine/src/photon/photon_file.cpp`, `engine/src/photon/photon_sidecar.cpp`,
  `engine/include/strata/photon/photon_file.hpp`, `engine/include/strata/photon/photon_sidecar.hpp`,
  `engine/src/q4lite/q4_main.cpp`, `engine/src/q4lite/CMakeLists.txt`,
  `engine/tests/q4lite/photon_sidecar_test.cpp`
- [ ] **Step B - hierarchical prefill.** Chunk the prompt (`chunk = 64`, `tail = 16`), coarse latent per chunk
  (`chunk_down/chunk_up`, log `chunk_weights`), context encoder (`converter_down/up/gate/bias`, `prefix = 4`),
  `embedding_rms` and salience pooling. Verify: a small deterministic case against a reference implementation with
  a stated tolerance. / Target: `engine/src/photon/hiergen_prefill.*`
- [ ] **Step C - top-down decoder + per-chunk KV.** Bounded attention inside a chunk, a per-chunk KV pool,
  interaction with `SessionState`'s QSA state and `--kv-*` formats. Verify: KV budget arithmetic printed against
  the free VRAM. / Target: `engine/src/photon/*`, `engine/include/strata/core/session.hpp`
- [ ] **Step D - generation loop + server wiring.** The HierGen decode loop, `--photon` as a run-config key in
  `serve/qwen4_kind.py`, sampling unchanged. Verify: `--photon off` byte-identical; on/off quality (document Q&A,
  needle-in-a-haystack, referencing photon-scout's method). / Target: `engine/src/program/generate.cpp`,
  `terminal/serve/*`, `terminal/strata_control/*`
- [-] **Step A2 - `--photon off` is byte-identical.** The switch is added so that the `off` value takes the
  untouched path. Done: the flag is parsed into `Opts::photon_state` and the only code that reads it is the report
  block in `main()`, so `off` (and the absent flag) reach the pre-PHOTON code unchanged - see §3.2. Open: the
  greedy token list over a fixed prompt, which needs the card (11072 is serving; 788 MiB free of 24,576 MiB).
- [ ] **Step B0 - reference data generator (before Phase B).** `tests/photon/` gets a Python reference
  implementation (written ourselves, in the manner of `photon/core.py` of `adybag14-cyber/Photon-unofficial`, not
  copied) plus a script that produces the expected outputs for a fixed small case: the sidecar tensors, the
  chunk weights, the pooled latents and the top-k of the final logits. That data is what Phase B's C++ parity test
  compares against.
- [ ] **Step E - MTP, expert cache, `--parallel`.** `photon.mtp_*` when present; measure the VRAM HierGen adds
  against `--expert-cache auto` and `--parallel`, and report an explicit error for a combination that does not fit.
  / Target: `engine/include/strata/core/mtp.hpp`, `engine/src/q4lite/q4_tier.hpp`, docs

### 3.1 Verification policy (owner's conditions 3-6)

- **Against the reference implementation**: same sidecar, same input, a **tight** tolerance - fp rounding level
  (relative L2 <= 1e-5, max abs <= 1e-4 on the reference's own fp32 path), because both sides run the same
  arithmetic.
- **Against the base model**: **quality only**. The published reference reports `logits_max_abs_error 8.54` and
  `logits_relative_l2 0.41`, so a logit match against the plain path is not required and not claimed.
- **`--photon off`**: byte-identical to the existing path - greedy token list and output hash, recorded below.
- **Decision gate after Phase B**: measure quality (document Q&A, needle-in-a-haystack) with the trained sidecar.
  If HierGen is clearly worse than plain generation, **stop before Phase C**, report the numbers and wait for the
  owner's decision.
- Note from §2.3: the published sidecar carries **zero** weights, so it can only exercise the format and the
  identity path, not quality. A trained sidecar is a prerequisite for the quality measurements.

### 3.2 `--photon off` byte-identity

What is checked, and what is measured on this PC (2026-12-14).

- **Verified by construction.** `--photon` is only read by [`parse_args()`](../engine/src/q4lite/q4_main.cpp:222)
  into `Opts::photon_state`, and [`main()`](../engine/src/q4lite/q4_main.cpp:354) touches it in one block: state 2
  (a container) prints the container's report, state 3 (`on` without a container) prints a note, and every other
  state - the flag absent, and `off` - prints nothing and runs the code that was there before. `grep -c photon
  engine/src/q4lite/q4_main.cpp` gives **20** hits and not one of them is inside the model, the engine, the KV or
  the decode loop (the include, the namespace alias, the three `Opts` fields, the parser and the report block), so
  the off path is the same machine code the previous release ran. The diff of
  `engine/src/q4lite/CMakeLists.txt` is the two `photon_*.cpp` files added to `q4lite_core` and the test target;
  the diff of `q4_main.cpp` is the include, the namespace alias, the three `Opts` fields, the argument parsing and
  the report block - five hunks, nothing else.
- **Verified on the CPU test** (`photon_sidecar_test`, 14 checks, all pass, exit 0): the container, the member
  offsets, the hierarchy, the sidecar's bytes, `check_sidecar`, the width, the five settings, `chunk_weights`
  summing to 1 and the tensor sizes. The test writes its own sidecar with fixed-seed non-zero random weights
  (`std::mt19937 rng(12345)`, uniform -0.5..0.5, `chunk_weights` normalised to sum 1), so a transposed axis or a
  wrong tensor order shows up as a failure instead of passing quietly - the reason the owner asked for non-zero
  weights in Step B0 as well. Run with `photon_sidecar_test.exe [a .photon path]`: the optional argument adds the
  real-file report (members, hierarchy, calibration). See `engine/tests/q4lite/photon_sidecar_test.cpp`.
- **Verified at run time on this card** (both invocations of `strata-q4-lite 0.1.75.2`, `engine/build-photon/`,
  CUDA 13.3 + MSVC, sm_86):

  | command | result |
  |---|---|
  | `strata-q4-lite --model <trunk40 … .gguf> --info` | `open: Invalid .strata magic (expected STRATA\x00\x01)` |
  | `strata-q4-lite --model <same> --photon off --info` | the same line, in the same order, exit 0 |

  The `--photon off` flag is parsed before the model is opened and the model is a GGUF, not a `.strata`, so this run
  stops at the open. It shows that the flag costs nothing before the model is loaded; it is not a decode run.
- **The greedy decode run is still open, and it needs the card.** `--ids … --gen N` prints `ids:` (the greedy token
  list, `q4_main.cpp:733`), which is the artefact condition 3 asks for. It loads the experts first, and the card is
  full while the 11072 server is up: 23,539 MiB used of 24,576 MiB, 788 MiB free
  (`nvidia-smi --query-gpu=memory.used,memory.free`), `strata.exe` PID 6652. So the run is either (a) with the owner
  stopping 11072 for a few minutes, or (b) against a second copy of the engine on a different port - which does not
  fit either: a second copy needs its own experts. The measurement stays open until the card is free; the owner
  decides when, since stopping 11072 is his call.
- The reference to compare against is the committed `terminal/strata.exe` (`component:strata-q4-lite`, the same
  q4_lite geometry) or the 11072 server's own engine component; both are the pre-PHOTON engine, so the ids of the
  new build under `--photon off` have to equal the ids the old build prints.

Verification deliverables (whole PHOTON work): one script per check, a results table (prefill/decode tok/s at
8K/32K/64K/128K, on vs off, measured on this card), and a final honest report of where PHOTON helped and where it
did not.

Risks:

1. **VRAM.** HierGen's per-chunk cache is new memory on a card that already streams experts. If it does not fit,
   the answer is an explicit error naming the two switches, not a silent fallback.
2. **Logit divergence.** The reference reports `max_abs_error 8.54`; a parity test must therefore compare against
   a reference implementation with a stated tolerance, not against "close enough".
3. **Base quant.** The published bundle is FP8; our runs use the Q8/Q4 builds, so the sidecar's calibration
   (`runtime.calibration`) does not describe our weights. Quality must be measured, not assumed.
4. **`--parallel`.** Per-slot KV plus a per-session hierarchy may not fit; Phase E may reduce the supported
   parallel count and say so in the docs.
5. **Pre-existing reds** (`getrandom` vision fallback, py-tools exit-6 flake, snapshot timeout, cmake-cpu not
   re-run) stay red; `tools/check` must not gain new ones.

---

## 4. What happens when it does not fit in 24 GB

Decision proposed: **error, with the numbers in the message.** The engine reports the HierGen cache size it needs
and the free VRAM after `--expert-cache auto` sizing, and names the switch to lower (`--parallel`,
`--expert-cache off|auto`, `--kv <format>`). A silent downgrade would change the output and hide the fact.

## 5. Licence and citation

`kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver` is under the **PHOTON Rebuilt Noncommercial No-Fee License 1.3**, so
its `hiergen_model.h` is read for the algorithm, not copied. The bundled `converter.py` / `bundle.py` in the
NDTNHT4 repository (apache-2.0 tag) document the container and the tensor contract; they are quoted above as
shapes and constants only. Every file this work adds names its reference in a header comment.