# PHOTON (HierGen) in Strata-SM_86 - investigation and plan

Status: **Phase A is committed** (`46a995246`, the container reader, the sidecar checks and the `--photon
off|on|<file>` switch, `engine/src/photon/` + `engine/tests/photon/photon_sidecar_test.cpp`); the reader is one shared
target, `strata_photon` (`44679cb1b`), and the flag is in **three** programs (`1031ed2ad`, `generate.cpp`;
`fa59eb4da`, `strata-inkling`). **§3.5 is the Inkling path**: which program runs a Kiyo1130 `base.gguf`, where its
PHOTON hooks are, and which acceptance conditions are written against it. **§3.7 is the container's own `base.gguf`
header, read over HTTP range requests** (owner's Q1, 2026-12-15: 62 metadata keys and 744 tensor names, types and
shapes of a 17 629 760 704-byte file, with no download of it). **Step B0 is done**
(§3.3: the reference and the expected-data generator on a fixed-seed NON-ZERO sidecar). **The sidecar probe is
settled** (§2.5: `gguf-py` reads both published sidecars completely, the fixed header layout is written down and
verified by three consistency checks, and `check_sidecar` accepts both architecture names). **Stage ① of the three is
done**: the shared hierarchy arithmetic (`engine/src/photon/photon_hiergen.cpp`) matches `photon_hiergen_ref.py`
inside condition C's tolerances on all three sidecar cases - `photon_hiergen_test: 0 failed, 0 skipped` - and the
insertion into a model's forward path is stage ② (§3.5.5). **Stage ② is written and built, not run on the card**
(`c7315c4c8`, `a4ac939a6`, `62d9bb8bb`), and **§3.6 says where the hierarchy's output enters decoding and what the
flip of `photon_hierarchy_applied()` still needs**. §2.4 says which
program a normal run uses and what that means for Phase B; §3.2 records what `--photon off` is verified against;
§3.4 is the design sketch of Phase B **on the Qwen4 route** (prepared, not implemented - the trained sidecar is
missing); §3.5.5 is the design policy the two routes share. **Phase B is stopped on the Qwen4 route** and resumes on
its two conditions (§3 Step B). **The Inkling route is the live one**: its sidecar is trained (§2.6), so the
hierarchy is being built there and verified against that container.

PHOTON is *Parallel Hierarchical Operation for Top-down Networks*
([arXiv:2512.20687](https://arxiv.org/abs/2512.20687)), a per-layer hierarchy ("HierGen") that is trained on top of
an already trained model and applied at inference time. This checkout has **no target model**: the aim is that PHOTON
is usable independently of any one model, and the code is written that way - the sidecar read, the geometry and the
hierarchy's arithmetic in one shared module, a small adapter per engine where the base model is computed (§3.5.5).
The only PHOTON model confirmed so far is **Inkling-2-Mini** (Kiyo1130, `architecture: inkling2_loop`, a trained
sidecar), and it is the **verification model** for acceptance A-E. **Qwen4-35B-A3B** is kept as a
**supported-model route**: wired, hierarchy not implemented, waiting for a trained sidecar. The hardware is an RTX
3090 (sm_86, 24 GB), Windows and Linux, behind an opt-in switch that is **off by default**.

---

## 1. What Strata looks like today (what a PHOTON run must hook into)

### 1.1 Two programs, one family

- `engine/src/program/generate.cpp` (27,342 lines) builds the `strata` program: it reads the metadata of the GGUF
  given with `--native` (or `--model`) through `strata::GgufFile` and
  [`gguf_split_paths()`](../engine/include/strata/artifact/gguf_split.hpp), derives a family with
  [`model_family_from_arch()`](../engine/include/strata/artifact/model_family.hpp)
  (`Unknown, Qwen4Exp, Qwen35Moe, Hy4Flash, Inkling2Loop, Ling32Air`) and dispatches to a dedicated engine
  (`qwen35::run()`, `hy4_flash::run()`, ...). That dispatch is the single place a PHOTON route belongs: a sidecar
  is not a new family of its own, it is a *wrapper around the Qwen4Exp path*.
- `engine/src/q4lite/q4_main.cpp` is the second program (`strata-q4-lite`), the standalone host for the `.strata
  v1.1` builds. [`ignored_flag_arity()`](../engine/src/q4lite/q4_main.cpp#L108) is the table of flags this build
  accepts but ignores; a new flag has to be declared or listed there, otherwise the parser rejects it.
- The Python side names the files and the flags:
  [`terminal/strata_control/qwen4_family.py`](../terminal/strata_control/qwen4_family.py) (`FAMILY`,
  `ARCH="qwen4exp_q4_lite"`, `SHAPE="q4_lite"`, `GGUF_PROGRAM="strata"`, `STRATA_PROGRAM="strata-q4-lite"`,
  `ENGINE_FILE_FLAGS = {"model": "--native", "ple": "--ple-gguf", "mtp": "--mtp", "vision": "--vision",
  "loop": "--loop-adapter"}`), [`terminal/serve/qwen4_kind.py`](../terminal/serve/qwen4_kind.py)
  (`CONFIG_KEYS = ("qwen4_mtp", "qwen4_mtp_mode", "qwen4_loop")`), and
  [`terminal/setup.py`](../terminal/setup.py) (`qwen4_gguf_prepare`, `qwen4_ext_listing`, `adopt.py` for `.strata`).

### 1.2 The forward path

- [`Q4Engine`](../engine/src/q4lite/q4_engine.hpp): `init(GpuModel&, EngineOptions&, PleTable*, err&)` and **one**
  `forward()` used for decode (N=1), the verify batch (speculative) and prefill chunks. `EngineOptions` carries
  `max_tokens, max_ctx, kv_format, slots, kv_elastic, loop_*, moe_tc_*, capture, profile`.
- [`SessionState`](../engine/include/strata/core/session.hpp): GDN recurrent state, one `QsaState*` per QSA layer,
  MoE/block scratch, `R`, the layer-range carve (`layer_lo/hi`, `qsa_ord0`), and PLE kept as *sequence* state
  (`ple_prev[2]`, `ple_token`, `ple_hist`, `PleRun ple`). `session_bytes/init/release/zero`, `session_token`,
  and the captured graphs (`session_capture`, `session_replay`, `session_replay_full`) live here.
- [`prefill`](../engine/include/strata/prefill/prefill.hpp): chunked prompt processing across all 48 layers,
  `PrefillStats`, expert-cache loans. Chunk size defaults by free VRAM in the host
  (>= 20 GiB -> 1024, 14-20 -> 512, else 256).
- [`MtpDrafter`](../engine/include/strata/core/mtp.hpp): the model ships one MTP layer; dense attention over seen
  cells; all 512 routed experts of the drafter are kept in VRAM (708 MB). `--spec K`, `--batch-mtp`.
- Weights: [`q4_model.hpp`](../engine/src/q4lite/q4_model.hpp) (`HcWeights`, `GdnLayer`, `AttnLayer` incl. the
  `ix_qk` indexer, `MoeLayer`, `PleLayer`), loaded through
  [`NativeDense::load()`](../engine/include/strata/core/native_dense.hpp) (`served_names()`,
  `weight_bytes_for()`, `gguf_carries_q8_hc()`).

### 1.3 `--expert-cache auto` and `--parallel`

- `--expert-cache auto` sizes itself from the free VRAM at start (~3.19 MiB per slot): on this card about
  **4,300-4,500 of the 10,240 (layer, expert) slots stay resident** and the rest is streamed from pinned host
  memory (or SSD) over PCIe. [`q4_tier.hpp`](../engine/src/q4lite/q4_tier.hpp) gives
  `expert_hot_order()` and `q4_free_device_bytes()`, and the slabs are addressed through `slab_ptrs`, so a host
  slab is read in place. This is the working mode, not an error.
- `--parallel` / `--batch` / `--slots N` set `o.parallel`, i.e. how many sessions share the weights and the KV
  budget. `terminal/strata_control/qwen4_family.py` caps it (`PARALLEL_MAX = 64`, `PARALLEL_DEFAULT_CAP = 16`,
  `PARALLEL_ENGINE_FLOOR_GIB = 0.625` per slot).
- Related runtime switches: `--kv-resident`, `--kv-grow`, `--vram-elastic`, `--memory-limit-mib`
  ([`docs/VRAM_ELASTIC.md`](VRAM_ELASTIC.md)).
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

### 2.1 Container (verified from the real file, [`tools/photon_probe.py`](../tools/photon_probe.py))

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
[`tools/photon-sidecar-dump.txt`](../tools/photon-sidecar-dump.txt),
[`tools/photon-sidecar-values.txt`](../tools/photon-sidecar-values.txt).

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
   cannot be measured with it. A trained sidecar is a prerequisite for Phases B-E and is an owner decision. **This
   is why the Qwen4 route carries no hierarchy today** ("not implemented, waiting for a trained sidecar", §3.5.5):
   with an identity sidecar an on/off comparison would show nothing.
3. `pooling_slope = -0.35` and `prefix_gain = 1.0` are calibration constants that a Phase B implementation needs
   (they are in the metadata, not in the tensors), so the loader must read `photon.calibration` too.
4. `tools/photon_probe.py` reads a member's own GGUF header (§2.5): both published sidecars parse with the one
   fixed layout below, over HTTP range requests, without downloading a member.
5. The **base model is `Qwen4-35B-A3B-FP8`** (the repository's tag). On this card the served models are the
   Q8 / Q4 builds, so the FP8 bundle is a format reference, not the run target.

### 2.5 The sidecar's GGUF header - the fixed layout (S-probe, 2026-12-14)

The owner's instruction for the sidecar probe: read the real file with `gguf-py` first; if that fails, treat the
file as a non-standard GGUF and parse a **measured, fixed** layout - no width brute force - and verify the result
against the file itself.

**What was read** (all four by HTTP range requests, no whole-file download):

| file | member | bytes | sha256 | read with |
|---|---|---|---|---|
| <https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON/resolve/main/Inkling2-mini-unlock-PHOTON.photon> | `hierarchy.gguf` (offset 17629761536) | 13,283,328 | `0cb860cc…` | `gguf-py` 0.19.0 `GGUFReader`, and the fixed layout below |
| the same container | `base.gguf` | 17,629,760,704 | `7899c36e…` | header only (`tools/photon_probe.py`) |
| <https://huggingface.co/NDTNHT4/Qwen4-35B-A3B-FP8-Abliterated-IQ4_XS-PHOTON/resolve/main/Qwen4-35B-A3B-FP8-Abliterated-IQ4_XS.photon> | `hierarchy.gguf` (offset 19622559744) | 1,377,824 | `38018038…` | `gguf-py` 0.19.0 `GGUFReader`, and the fixed layout below |
| the same container | `base.gguf` | 19,622,558,304 | `c92d0c24…` | header only |

Both member copies were fetched to `build/photon-hier/hierarchy.gguf` and
`build/photon-hier/hierarchy-qwen4.gguf` (gitignored) and their sha256 matched the container entry.

**gguf-py reads both files completely.** `GGUFReader` on the Inkling member gives 8 metadata fields and 9
tensors, every tensor's data inside the file, `data_offset = 992`; on the Qwen4 member 11 fields and 8 tensors,
`data_offset = 1280`. So item 1 of the instruction is satisfied and the fixed layout is written down as a
description of what those readers see, not as a fallback.

**The layout** (little endian; `tools/photon_probe.py` parses exactly this, `build/photon-hier/check_layout.py`
walks it byte for byte and compares every entry with `gguf-py`):

```
magic "GGUF" | u32 version (3) | u64 n_tensors | u64 n_kv
metadata, n_kv entries:   u64 name length | name | u32 value type | value
    4 = uint32:  four bytes
    8 = string:  u64 byte count | bytes
    1 = array:   u32 element type | u64 element count, and NO payload - the values are tensor data
tensor infos, n_tensors entries:
    u64 name length | name | u32 n_dims | u64 dims[n_dims] | u32 ggml type | u64 data offset
padding to a 32-byte boundary, then the tensor data
```

Measured on the Inkling member: the eight metadata entries run from byte 24 to **461**
(`general.architecture = inkling2_photon`, `photon.chunk_size = 512`, `prefix_tokens = 16`, `rank = 64`,
`training_steps = 112`, `prompt_tail_tokens = 128`, `source_sha256`, `training_objective`); the nine tensor
infos run from **461 to 966** and the tensor data starts at **992**. The Qwen4 member has the same layout with
eight metadata entries, eight tensors and data at **1280**.

**The three consistency checks** (all on the Inkling member, `build/photon-hier/check_layout.py`):

1. *offsets, sizes, alignment and the file length* - every tensor's bytes lie inside the file, every data
   offset is a multiple of 4 and the data region starts on a 32-byte boundary. The last tensor ends at
   13,283,300 of 13,283,328 bytes. **PASS.**
2. *the metadata end against the tensor-data start* - the metadata ends at 461, the first tensor info starts
   there, the infos end at 966 and the data at 992; the first tensor's own offset is 0, so its data is at
   992 + 0. **PASS.**
3. *the tensors against the `photon.*` settings* - width 2304 (from `photon.salience`), chunk 512, rank 64,
   prefix 16, tail 128 < chunk, steps 112 > 0, and every shape as §2.2 states it:
   `(512,)`, `(2304,)`, `(9216, 64)`, `(64, 2304)`, `(2304, 64)`, `(64, 36864)`, `(2304, 16)`, `(2304, 16)`,
   `(1,)`; all nine tensors are F32. **PASS.**

The same walk compared entry by entry with `gguf-py`'s own `ReaderField`/`ReaderTensor` gives **0 mismatches**
on both files (8 metadata entries and 9 tensors on the Inkling member).

**`check_sidecar`** now accepts both architecture names the published sidecars carry, `photon_hiergen` and
`inkling2_photon`, and nothing else is relaxed: the settings' ranges, every tensor shape and the F32 rule are
checked the same way for both (`engine/src/photon/photon_sidecar.cpp`, `SIDECAR_ARCHS`). `photon_sidecar_test`
covers all three cases - the format's own name, `inkling2_photon` and a refusal of another architecture - and
passes 19/19.

### 2.6 The Inkling sidecar's tensor values (2026-12-14)

The same figures as §2.3's table and [`tools/photon-sidecar-values.txt`](../tools/photon-sidecar-values.txt),
for the file of §2.5 (13,283,328 bytes, sha256 `0cb860cc…`, read with `gguf-py` 0.19.0 and NumPy):

```
meta general.architecture = [8, 15, b'inkling2_photon']
meta photon.chunk_size = [4, 1, 512]
meta photon.prefix_tokens = [4, 1, 16]
meta photon.rank = [4, 1, 64]
meta photon.prompt_tail_tokens = [4, 1, 128]
meta photon.training_steps = [4, 1, 112]
meta photon.source_sha256 = [8, 64, b'7899c36e69527e24400ddc9c615ca11ea83158e9790b58eeb891d5bfa7a6350c']
meta photon.training_objective = [8, 59, b'ground-truth next-token likelihood and local reconstruction']
sha256 0cb860cc83781acb16a184d7918c193dd3d8375479043ab338f00785b6bfcd9f
file 13283328 bytes  data_offset 992
tensor photon.chunk_weights [512] 2048 min 0.001137 max 0.003089 mean 0.001953
tensor photon.salience [2304] 9216 min -0.006370 max 0.005461 mean -0.000029
tensor photon.chunk_down [9216x64] 2359296 min -0.017020 max 0.016723 mean 0.000005
tensor photon.chunk_up [64x2304] 589824 min -0.009743 max 0.009474 mean 0.000001
tensor photon.converter_down [2304x64] 589824 min -0.030836 max 0.030903 mean -0.000049
tensor photon.converter_up [64x36864] 9437184 min -0.010213 max 0.010306 mean 0.000000
tensor photon.converter_gate [2304x16] 147456 min 0.990771 max 1.008664 mean 0.999728
tensor photon.converter_bias [2304x16] 147456 min -0.008815 max 0.008077 mean 0.000070
tensor photon.embedding_rms [1] 4 min 0.996909 max 0.996909 mean 0.996909
chunk_weights sum 1.00000003 min 0.00113713
embedding_rms 0.99690878
all-zero tensors: 0 of 9 -> none
```

**These weights are trained, not the identity path.** None of the nine tensors is all zero, the gate sits at
0.9997 +- 0.009 around 1.0 and the projections carry real values at the 1e-2 scale; `photon.chunk_weights`
sums to 1.0 and `photon.salience` is a real 2304-vector. So:

- acceptance conditions A-E are written against **this container and no other**, because it is the only PHOTON model
  confirmed so far; condition E (real-model quality and decode speed) in particular has a **usable sidecar**: unlike
  §2.3's specimen, this one can answer "does the hierarchy help", and the identity check of Phase A is not its only
  meaning;
- the `inkling2_photon` sidecar is the file the end-to-end run should serve, since `check_sidecar` now accepts
  it (§2.5) and its `base.gguf` is the model the container names (`photon.source_sha256 = 7899c36e…`);
- the shapes match §2.2's contract for a 2304-wide model: width 2304 = 36 * 64, prefix 16, chunk 512.

---

### 2.4 Which program the normal Qwen4-35B-A3B run uses

Measured on this PC, 2026-12-14, from the running server and the tree's own tables - not from memory.

- **The server that is up now (port 11072) runs `strata`, the GGUF program - not `strata-q4-lite`.**
  `netstat -ano | findstr 11072` gives PID 20944 (`python.exe`, `terminal/serve/server.py --engine strata --config
  <the run config of the served model> --port 11072`), and its child (PID 6652) is the component's own program:
  `%LOCALAPPDATA%\Strata\components\shapes\q4_lite\engine\0.1.79-windows-x86_64-cuda-cuda13\strata.exe --serve
  --pack <the pack> --native <trunk GGUF> --native-dense-gguf <the same> --ple-gguf <the PLE shard> …`
  So: the **`q4_lite` shape component**, the program named **`strata`**, built from
  [`engine/src/program/generate.cpp`](../engine/src/program/generate.cpp) - the `q4_lite` geometry it is compiled
  with (`STRATA_GEOMETRY=q4_lite`, `STRATA_Q4_OPT`; the CMake project line is what pins the version) - reading a
  **GGUF** model (`--native`, `--native-dense-gguf`, `--ple-gguf`).
- **The rule that picks it.** [`terminal/strata_control/qwen4_family.py`](../terminal/strata_control/qwen4_family.py)
  holds one table for the whole family: `PROGRAM_BY_SOURCE_BACKEND = {("strata","cuda"): "strata-q4-lite",
  ("gguf","cuda"): "strata", …}`, so the program follows the **source of the model**: a `.strata` build (the owner's
  Compact / Balanced / Ultra tiers) runs on the standalone host `strata-q4-lite`, an **Unsloth-style GGUF build runs
  on `strata`**. This PC serves GGUF builds (Q8 / Q4 / IQ quants and the external repositories), so the normal run is
  the `strata` program. `package_has_program()` / `PACKAGE_PROGRAMS = {"cuda": ("strata", "strata-q4-lite"), …}` says
  both programs ship in one component folder, which is why one component serves both.
- **Both programs are in this repository, and they are different code.** `engine/CMakeLists.txt` builds `strata`
  (`project(strata VERSION 0.1.75.2)` at its line 13) and only `add_subdirectory(tests)`, `src/split`,
  `src/ling32` and `src/inkling2` beside it, while
  [`engine/src/q4lite/`](../engine/src/q4lite) is a **standalone CMake project of its own** with its own
  `CMakeLists.txt`, producing `strata-q4-lite`. `generate.cpp` carries the `qwen4exp` native paths
  (`--native`, `--native-dense-gguf`, `NativeDense::load()`, the `STRATA_Q4_OPT` conditionals); `q4_main.cpp`
  carries the `.strata v1.1` host. `q4_main.cpp`'s own header says what it is: *"strata-q4-lite: the
  Qwen4-35B-A3B **.strata** engine"*.
- **Consequence for PHOTON (a correction of §3's plan).** Step A put `--photon` and the sidecar reader into
  `engine/src/q4lite`, so the flag exists in the program that the `.strata` tiers use and **not** in the program the
  normal GGUF run uses. That is why `strata-q4-lite --model <a .gguf>` answers
  `open: Invalid .strata magic` (§3.2): the host it was tested in reads `.strata`, while the served model is GGUF.
  Phase B therefore has to hook the hierarchy into `generate.cpp`'s `qwen4exp` path for a normal run, and keep the
  `q4lite` copy for the `.strata` tiers - or move the shared part into `engine/src/photon/` (already the case for the
  loader) and call it from both. The loader is program-independent; the hook is not. Recorded here so the next phase
  does not rediscover it.

## 3. Plan (waits for approval)

Design policy:

- **Opt-in, off by default.** `--photon on|off`, default `off`; with `off` the engine path is untouched and the
  output must stay byte-identical (no new default, no reordering of an existing path).
- The sidecar is a *sidecar*: `base.gguf` goes to the existing `--native` loader. The `.photon` reader only
  extracts the member, checks `photon.source_sha256` against the base GGUF it is about to load, and hands the
  weights to a new `engine/src/photon/` module.
- Everything new lives under `engine/src/photon/` + `engine/include/strata/photon/`, mirroring the
  `q4lite`/`hy4flash_gguf` layout and the `StrataFileReader` style of
  [`q4_file.hpp`](../engine/include/strata/q4lite/q4_file.hpp).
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
  `engine/tests/photon/photon_sidecar_test.cpp`
- [ ] **Step B - hierarchical prefill. NOT STARTED (owner, 2026-12-14).** Chunk the prompt (`chunk = 64`,
  `tail = 16`), coarse latent per chunk (`chunk_down/chunk_up`, the chunk weights), context encoder
  (`converter_down/up/gate/bias`, `prefix = 4`), `embedding_rms` and salience pooling. Verify: a small
  deterministic case against §3.3's reference with a stated tolerance.
  **It resumes only when both are true:**
  1. a **trained, non-zero** HierGen sidecar for Qwen4-35B-A3B exists - obtained, or built by hand with the
     converter's calibration (§2.2's tensor contract and §2.3's constants are what a hand-built one has to fill);
     the published one is the identity path (§2.3), so it cannot show a quality difference;
  2. the **owner says to start**.
  Nothing before that is a reason to open the phase: B0's data and the design of §3.4 are ready and waiting.
  **On this route the phase stays "not implemented (waiting for a trained sidecar)".** The same arithmetic is being
  built on the Inkling route, where a trained sidecar exists (§3.5); the Qwen4 route then needs the adapter of
  §3.5.5 and nothing else, unless the geometry does not match.
  / Target: `engine/src/photon/hiergen_prefill.*`, `engine/src/program/generate.cpp`,
  `engine/src/inkling2/ink_main.cpp` and `engine/src/inkling2/cuda/ink_cuda_backend.cu` (§3.5)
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
- [x] **Step B0 - reference data generator (done, 2026-12-14, §3.3).** `engine/tests/photon/photon_hiergen_ref.py`:
  a Python reference implementation written from the format's own description (in the manner of `photon/core.py` of
  `adybag14-cyber/Photon-unofficial`, not copied from it or from the licensed `hiergen_model.h`) plus a generator
  script for the expected outputs: a **fixed-seed NON-ZERO** random sidecar at the real shapes, the chunk weights,
  the per-token salience scores, the pooled latents, the per-chunk `down`/`up` projections, the `topk` of the
  pooling and the whole context encoder, with the RMS of every stage, in `expected.json`. That data is what Phase
  B's C++ parity test will compare against. **Phase B itself does not start** (owner: no trained sidecar for
  Qwen4-35B-A3B, so the quality gate of §3.1 cannot be measured).
  / Target: `engine/tests/photon/photon_hiergen_ref.py`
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

- **Verified by construction.** `--photon` is only read by [`parse_args()`](../engine/src/q4lite/q4_main.cpp)
  (line 222) into `Opts::photon_state`, and [`main()`](../engine/src/q4lite/q4_main.cpp) (line 354) touches it in one
  block: state 2
  (a container) prints the container's report, state 3 (`on` without a container) prints a note, and every other
  state - the flag absent, and `off` - prints nothing and runs the code that was there before. `grep -c photon
  engine/src/q4lite/q4_main.cpp` gives **20** hits and not one of them is inside the model, the engine, the KV or
  the decode loop (the include, the namespace alias, the three `Opts` fields, the parser and the report block), so
  the off path is the same machine code the previous release ran. The diff of
  `engine/src/q4lite/CMakeLists.txt` is the two `photon_*.cpp` files added to `q4lite_core` and the test target;
  the diff of `q4_main.cpp` is the include, the namespace alias, the three `Opts` fields, the argument parsing and
  the report block - five hunks, nothing else.
- **Verified on the CPU test** (`photon_sidecar_test`, 19 checks, all pass, exit 0): the container, the member
  offsets, the hierarchy, the sidecar's bytes, `check_sidecar`, the width, the five settings, `chunk_weights`
  summing to 1 and the tensor sizes, plus the three architecture cases of §2.5 - `photon_hiergen` accepted,
  `inkling2_photon` accepted and read, another architecture refused with the file's own name in the message. The
  test writes its own sidecar with fixed-seed non-zero random weights (`std::mt19937 rng(12345)`, uniform
  -0.5..0.5, `chunk_weights` normalised to sum 1), so a transposed axis or a wrong tensor order shows up as a
  failure instead of passing quietly - the reason the owner asked for non-zero weights in Step B0 as well. Run with
  `photon_sidecar_test.exe [a .photon path]`: the optional argument adds the real-file report (members, hierarchy,
  calibration) and runs `check_sidecar` on the member it finds. See
  `engine/tests/photon/photon_sidecar_test.cpp`.
- **Verified at run time on this card** (both invocations of `strata-q4-lite 0.1.75.2`, `engine/build-photon/`,
  CUDA 13.3 + MSVC, sm_86):

  | command | result |
  |---|---|
  | `strata-q4-lite --model <trunk40 … .gguf> --info` | `open: Invalid .strata magic (expected STRATA\x00\x01)` |
  | `strata-q4-lite --model <same> --photon off --info` | the same line, in the same order, exit 0 |

  The `--photon off` flag is parsed before the model is opened and the model is a GGUF, not a `.strata`, so this run
  stops at the open. It shows that the flag costs nothing before the model is loaded; it is not a decode run.
- **The on-card identity test moves to `strata` (the `generate.cpp` program). Owner's decision, 2026-12-14.**
  A `strata-q4-lite` run proves nothing about the normal route, because §2.4 measured that a normal run does not use
  it: the served model is a GGUF build and runs on `strata`. So the greedy comparison is **not** run on
  `strata-q4-lite` at all - it waits until `--photon` exists in `strata` (`engine/src/program/generate.cpp`), and
  only then is `strata --ids … --gen N` with and without `--photon off` compared token for token.
  The card is not the obstacle any more: 11072 keeps serving (`strata.exe` PID 6652, 23,539 MiB used of 24,576,
  788 MiB free at the time of writing) and the owner's rule is that **11072 is not stopped** for this.
  The reference to compare against is the pre-PHOTON `strata` of the same component folder
  (`AppData\Local\Strata\components\shapes\q4_lite\engine\…\strata.exe`), so the ids of the new build under
  `--photon off` have to equal the ids the old build prints.

### 3.3 Step B0 - the reference and its data (done, 2026-12-14)

[`engine/tests/photon/photon_hiergen_ref.py`](../engine/tests/photon/photon_hiergen_ref.py): the HierGen reference
plus the generator of the expected data, in the manner of
[`engine/tests/q4lite/q4_attn_ref.py`](../engine/tests/q4lite/q4_attn_ref.py) (numpy/torch float64 truth, `gen` /
`selftest` subcommands, a `manifest.json` of shapes and raw little-endian files). Written from the format's own
description (§2.2, §2.3), not copied from `photon/core.py` or from the licensed `hiergen_model.h`.

**The sidecar it runs on is a fixed-seed NON-ZERO random one** (`make_sidecar`, `default_rng(seed + i)`, one stream
per tensor, `chunk_weights` uniform 0.5..1.5 normalised to sum 1, the gate `+ 1.0` so it is not all one, and
`embedding_rms = 0.0084076` - the real file's own constant). §2.3 makes this a requirement, not a preference: with
the published all-zero sidecar every projection vanishes, so a transposed axis or a wrong tensor order stays
invisible and the test passes with any arithmetic at all.

The steps of `hiergen()` and where each one takes its shape from:

| step | what it computes | shape it produces |
|---|---|---|
| embeddings | `default_rng(seed + 999).uniform(-1, 1, (1 << 16, width))`, one row per token id | `(n, width)` |
| chunking | `chunk` tokens per chunk, the last `tail` of the prompt kept token by token, a short last chunk zero padded | `n_chunks` |
| pooling | `group_size = chunk / groups`, the group means, one salience score per token, a softmax over the chunk | `(groups, width)`, `(1, chunk)` |
| projections | the group means flattened to `groups * width` through `chunk_down` `(width * 4, rank)` and back through `chunk_up` `(rank, width)` | `(rank,)`, `(width,)` |
| context | every chunk's latents through `converter_down` `(width, rank)` and `converter_up` `(rank, width * prefix)`, gated by `converter_gate` and `converter_bias` with `prefix_gain`, scaled by `embedding_rms`, RMS-normed | `(width, prefix)` → the `prefix`-long context |

Every intermediate carries the shape it has, and every step `assert`s it, so a disagreement says **which** step
disagrees. `pooling_slope` and `prefix_gain` come from `photon.calibration`, as §2.3 says they must.

**Measured:**

| command | result |
|---|---|
| `python -X utf8 -I engine/tests/photon/photon_hiergen_ref.py selftest` | 3 / 3 checks passed |
| `… gen --out engine/build-photon/photon_ref --tokens 48` (64 / 4 / 8 / 2 / 2) | 6 chunks, `group_size` 2, `weights_sum` 1.0, ctx `[-1.043961, 1.192534]`, `embeddings.f32` (6, 8, 64) rms 0.579158 |
| `… gen --out engine/build-photon/photon_ref_real --real --tokens 300` (2048 / 16 / 64 / 4 / 16) | 5 chunks, `group_size` 16, ctx `[0.09313, -1.908438, 0.058569, 0.099184]`, tensor shapes `(64,) (8192,16) (16,2048) (2048,16) (16,8192) (2048,4) (2048,4) (1,)`, `embeddings.f32` (5, 64, 2048) rms 0.558443 |

The third check is the one that matters: **transposing `photon.chunk_up` changes the answer**, which an all-zero
sidecar would not. The generated files are `sidecar.gguf` (GGUF v3, this repository's own layout, the settings as
U32 metadata so `meta_u64` can read them), one `photon.*.f32` per tensor, `tokens.i32`, `embeddings.f32` (the rows
the reference used, so a C++ run reads them instead of rebuilding a table and hoping), `expected.json` (every
intermediate) and `manifest.json` (shapes, seed, `rel_l2 1e-5`, `max_abs 1e-4`). Both output folders are under
`engine/build-photon/`, which is git-ignored.

**Not done in B0, by the owner's decision:** the C++ side does not read these files yet (no parity test runs
against them), and Phase B (the hierarchical prefill) does not start - there is no trained sidecar for
Qwen4-35B-A3B, so the quality gate of §3.1 cannot be measured. Phase B resumes when §3 Step B's two conditions hold.

### 3.4 Design sketch for Phase B (no code yet, owner's request of 2026-12-14)

Two things are written down so that Phase B starts from a decision instead of from a blank page. Neither is
approved work; both are proposals.

**a. The sidecar / container loader becomes one library, called from both programs.**

Today the loader is `engine/src/photon/{photon_file,photon_sidecar}.cpp` and it is compiled into
`engine/src/q4lite`'s own CMake target only, because that is where Step A was wired (§2.4). The proposal:

- one CMake target, `strata_photon`, from `engine/src/photon/`, built from the same sources the
  `photon_sidecar_test` checks already cover - no new code, only a target of its own;
- `engine/src/q4lite/CMakeLists.txt` links it instead of listing the two `.cpp` files (its target compiles them
  today);
- `engine/CMakeLists.txt` adds `add_subdirectory(src/photon)` next to `src/split`, `src/ling32` and
  `src/inkling2`, and links the target into the `strata` program - the one a normal run uses;
- the interface stays the one Phase A fixed and `check_sidecar` already enforces: `PhotonFile::open()`,
  `read_member()`, `check_sidecar()`, `read_sidecar()`, `sidecar_report()`. Both programs then print the same
  report, so `--photon <file> --info` reads the same lines whichever program runs it. That is what makes the two
  routes testable against each other instead of against memory.

What this does NOT do: share the *arithmetic*. The hierarchy itself (chunking, pooling, the projections) stays one
module in `engine/src/photon/` that both programs call, so `--photon off` means the same thing in either.

**b. Where `generate.cpp`'s `qwen4exp` path would be hooked.** The line numbers are from the tree of 2026-12-14 in a
27,000-line file: they are a map, not a contract.

| hook | what is there | what HierGen needs |
|---|---|---|
| prompt chunking | `Opts::prefill_chunk` / `prefill_auto` (parsing around 4210, the chunk search around 25440-25600), `strata::prefill::Prefill::init()` around 25744, `PrefillStats` around 25860 | the sidecar's `chunk = 64` is a different number from the prompt chunk, so the hierarchy runs on its own grid inside a prompt chunk and the two must not be confused. The VRAM question of §4 is priced per prompt chunk: that is where a per-chunk latent cache has to be added |
| the running state | `strata::core::SessionState ss` (around 6531), captured through `session_capture` (around 11230), `session_capture_token` (around 11759), `session_token` (around 25939) | the per-chunk latent cache and the bounded-attention pool are per-session state: beside the QSA and GDN state, under the same layer carve a split uses, and `session_bytes` has to price them or `--expert-cache auto` sizes itself against a cache that does not exist |
| KV | `--kv` / `--kv-resident` / `--kv-grow`, `strata::core::ExpertCache`, the QSA K/V handling inside the session | a per-chunk KV pool competes with the expert slots on the same card (§1.3). Phase E's rule applies: a combination that does not fit answers with an explicit error naming the switches |
| the decode loop | the serial decode window (around 23094-24250) and the pipelined `--pipeline-windows` variant (around 23218), with `session_replay` around 11568 | the top-down decode (Phase C) has to sit below BOTH loops, or a hook is right half of the time |
| the switch | the option table (around 875-1400) and the usage text | `--photon off|on|<file>` as it exists in [`q4_main.cpp`](../engine/src/q4lite/q4_main.cpp), declared where this program's parser accepts it |

The order this gives: (1) the shared loader target of a., (2) `--photon` in `generate.cpp` with the report block,
still off by default, (3) the identity test of §3.2 on `strata`, (4) the hierarchy module and the parity test
against §3.3's `expected.json`. Steps 1-3 need no trained sidecar; step 4 does.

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

## 3.5 The Inkling path: which program runs a Kiyo1130 `base.gguf`, and where PHOTON hooks into it

Added 2026-12-14, before the Phase B kernels, at the owner's request.  §3.4 is the Qwen4 design sketch; this section
is read from the Inkling-2-Mini engine and does not reuse it.

Read from the tree of 2026-12-14 (the line numbers of the files named below). The container of §2.5 / §2.6 names
`runtime.source.architecture = inkling2_loop`, `width 2304`, `embedding_rows 201024`, `embedding_type q8_0`,
`tensor_count 744` and `runtime.hierarchy` chunk 512 / prefix 16 / steps 112 / tail 128 / retrieval 32 / tool 768 /
active 384 (`build/photon-hier/container-header.json`, printed from the real
`Kiyo1130/Inkling2-mini-unlock-PHOTON/resolve/main/Inkling2-mini-unlock-PHOTON.photon`).

### 3.5.1 The program is `strata-inkling`, not `strata`

- **The engine.** `add_executable(strata-inkling …/ink_main.cpp)` in
  [`engine/src/inkling2/CMakeLists.txt`](../engine/src/inkling2/CMakeLists.txt), registered from
  [`engine/CMakeLists.txt`](../engine/CMakeLists.txt) `option(STRATA_BUILD_INKLING2 … ON)` /
  `option(STRATA_BUILD_INKLING … ON)` (lines 1091-1094). The CUDA plug-in is
  [`engine/src/inkling2/cuda/CMakeLists.txt`](../engine/src/inkling2/cuda/CMakeLists.txt): `strata_inkling_cuda`
  (`ink_cuda_backend.cu`, plus `../../core/vmm.cpp` for the growing K/V) and the sm_120a/121a unit
  `strata_inkling_cuda_sm120` (`ink_moe_fp4_sm120.cu`), both linked into `strata-inkling` with
  `INKLING_ENABLE_CUDA=1`. The CUDA arch list defaults from `CMAKE_CUDA_ARCHITECTURES`, else from the toolkit
  (`CUDA >= 13` -> `75;80;86;89;120`), overridable with `STRATA_INK_CUDA_ARCHS`.
- **`strata` does not run this architecture.** `generate.cpp`'s `model_family_from_arch()`
  ([`engine/include/strata/artifact/model_family.hpp`](../engine/include/strata/artifact/model_family.hpp)) maps
  `inkling2`, `inkling2_loop` and `inkling2_loop_text` to `ModelFamily::Inkling2Loop`, and that is only used to
  read the metadata of a GGUF - the `strata` program's own engines are the Qwen4/Qwen3.5/Hy4/Ling32 paths.
  The Inkling-2-Mini arithmetic lives in `engine/src/inkling2/`, which `engine/CMakeLists.txt` adds as its own
  subdirectory and whose `strata-inkling` target shares no code with `strata`.
- **How the host names it.**
  [`terminal/strata_control/inkling_family.py`](../terminal/strata_control/inkling_family.py):
  `ARCH = "inkling2_loop"`, `SHAPE = "inkling2"`, `COMPONENT = "strata-inkling"`,
  `EXE = "strata-inkling.exe"` (Windows) / `strata-inkling`, `TAG = "inkling-2-mini-"` (the run config file
  `strata-inkling-2-mini-sq-20.json`). [`shape_engine.py`](../terminal/strata_control/shape_engine.py)
  `component_id("inkling2") -> "strata-inkling"`, `reference()` -> `"component:strata-inkling"` in a run config's
  `exe`, and
  [`updater.py`](../terminal/strata_control/updater.py) `_config_component_id` maps the arch `inkling2` /
  `inkling2_loop` to that component. [`serve/inkling_kind.py`](../terminal/serve/inkling_kind.py) reads the same
  `ARCH` / `EXE_PREFIX` to decide that a server is Inkling.
- **The model file.** `InkModelFile::open()`
  ([`engine/src/inkling2/ink_manifest.h`](../engine/src/inkling2/ink_manifest.h) 457-515) picks its loader from the
  file: safetensors first, then `GgufAdapter::is_gguf_path()` (the GGUF magic), else `.strata`. The GGUF loader is
  [`engine/src/inkling2/ink_gguf_loader.h`](../engine/src/inkling2/ink_gguf_loader.h) (`struct GgufAdapter`, 319),
  and it **refuses any other architecture** - line 391: `general.architecture` must be `inkling2` or
  `inkling2_loop`, otherwise `open` returns `"GGUF architecture is '<x>', expected 'inkling2' or 'inkling2_loop'"`.
  Its metadata reading (lines 431-488) takes `block_count`, `embedding_length`, `expert_feed_forward_length`, the
  attention heads, `expert_count`, `expert_used_count`, `sliding_window`, the loop keys and
  `unpadded_vocab_size`, and builds the visit schedule.
- **Consequence for a `.photon` container.** The container's `base.gguf` is an ordinary GGUF with
  `architecture = inkling2_loop` and the width the sidecar says (2304), i.e. a file this loader accepts; the
  container itself is not one, and `InkModelFile::open()` has no branch for it. The `.photon` member has to be
  written out and handed over as the `--native` path (or the loader has to grow a container branch).

### 3.5.2 The model's shape, from the loader's own reading

The Inkling-2-Mini constants are fixed in
[`engine/src/inkling2/cuda/ink_cuda.cuh`](../engine/src/inkling2/cuda/ink_cuda.cuh) 174-203: 24 physical layers,
48 visits, core 6..18 run `num_passes = 3` times, hidden 2304, inter 1152, 24 query / 8 KV heads of 128
(KV dim 1024), SWA window 1024, 128 experts, top-k 8, padded vocab 201024 / unpadded 200058, ShortConv channels
6656. `InkCfg` and `build_visit_schedule()`
([`ink_manifest.h`](../engine/src/inkling2/ink_manifest.h) 95-167) turn that into the visit map:
`n_visits = core_start + num_passes * core_len + (n_phys - core_end)`, and per visit `visit_is_swa` /
`visit_kv_slot` -> **40 sliding-window visits and 8 global visits**. The sidecar of §2.6 is `rank 64`, width 2304,
`chunk 512`, `prefix 16`, i.e. it was trained on the same width - the tensors it holds
(`photon.chunk_down [9216x64]`, `photon.converter_up [64x36864]` with 36864 = 16 * 2304) match `rank * hidden` and
`prefix * hidden`.

### 3.5.3 The hook positions (read from `strata-inkling`'s code, not from §3.4)

| hook | what is there today | what HierGen needs |
|---|---|---|
| the switch | [`ink_main.cpp`](../engine/src/inkling2/ink_main.cpp) `main()` 1075-1273 is the whole parser; the model arrives as `--native` / `--model` -> `cfg.model_path` (1124-1125) and is opened at 1428-1434 | `--photon off\|on\|<file>` parsed into `ServeConfig`, and the container's `base.gguf` written out and passed as `--native`. `unknown option` (1269-1271) is a hard refusal today, so a new flag must be declared here |
| prefill | `backend->forward_batch(batch, logits, taps, err)` is the one entry point for every step (`ink_main.cpp` 1478 for the prompt, 1505 for each decode token). Inside the CUDA backend, [`ink_cuda_backend.cu`](../engine/src/inkling2/cuda/ink_cuda_backend.cu) `forward_batch_impl` (1416) splits a prompt into `eff_chunk_run_` tokens and can take the macro paths `forward_seq_allvram_macro` (`ink_runner.cuh` 6701, 8704 tokens) and `forward_seq_layer_major` (7030); the chunk itself is chosen by `plan_prefill_chunk()` (264) | the sidecar's `chunk = 512` is its own grid, not the prompt chunk: the hierarchy runs on it inside one prompt chunk, so the two must not be confused. A per-chunk latent cache has to be sized before the experts are placed, because `plan_vram_reserve()` / `plan_prefill_chunk()` are the only place that sizes memory |
| the decode loop | the same `forward_batch` with `M = 1`, plus the backends' speculative hooks (`dspark_draft`, `dspark_spec_step_greedy`, `dspark_spec_step_batched_greedy`) and `--fast-kernels` / `--turbo` presets that change the kernel set | the top-down decode has to sit under all of them, or a hook is right part of the time. `ink_runner.cuh`'s `InkCudaRunner` (2953) is where a visit loop actually runs |
| KV | `ink_batch.h`: `KvDtype` FP16 / FP8_E4M3 / K8V8 / K8V4 (16-32 KiB per token for the 8 global visits), `kKvPageTokens = 64`, `SlotKvPages` (206), `SlotMemBudget` (134). `InkCudaBackend::forward_batch_impl` grows the global K/V through `runner_->ensure_global_kv_cap()` (`ink_runner.cuh` 4304, CUDA virtual memory, `--kv-prealloc` maps the whole context up front), and `--kv-offload` spills it to mapped host RAM | a per-chunk KV pool is new memory beside that: it competes with the expert slots on the same card, exactly as §1.3 says for the Qwen path. `kv_bytes_per_position()` (324) is where the per-token cost is priced today |
| session state | the per-slot state is `SlotShortConvState` (`ink_batch.h` 537: 48 visits x 3 lags x 6656 channels, **1 916 928 B** per slot as `estimate_slot_bytes()` computes it) plus the two K/V pools; `alloc_slot` / `reset_slot` / `snapshot_slot` / `rollback_slot` / `save_prompt_checkpoint` / `restore_prompt_checkpoint` are the ABI's state hooks (`ink_backend.h` 105-121), the CUDA backend's prompt checkpoint copies the ShortConv state and the 40 SWA rings (`ink_cuda_backend.cu` 1026-1130), and `--slot-cache-mib` / `--conversation-cache-dir` park a whole conversation (`park_slot`, `conversation_identity`, 1225-1344) | the per-chunk latents and the bounded-attention pool are per-slot state: they belong beside the ShortConv state, must be copied by the checkpoint paths and priced by `SlotMemBudget`, and the `conversation_identity()` string has to say what they are or a file written by one build would be read by another. **The price is in and asserted** (作業 4 Step 1-2, 2026-12-15: `estimate_photon_slot_bytes()`, one chunk 9 216 B, one context block 73 728 B FP16, the crossing with the ShortConv state at 208 chunks exactly); the buffers themselves are not allocated and no checkpoint copies one |

The shared reader already exists for this program: `strata_photon` is built from `engine/src/photon/` and
`engine/CMakeLists.txt` re-declares it for a CPU-only configure, so linking it into `strata-inkling`
(`engine/src/inkling2/CMakeLists.txt`, next to `strata_inkling_core`) needs no new code. What is missing is the
hook: `--photon` in `ink_main.cpp`'s parser - **done, `fa59eb4da`** - and the hierarchy call inside
`forward_batch`'s path, which is what §3.5.4's third box is. The last four rows of the table are this engine's
adapter of §3.5.5, read from its own code: they are the only place a model's names and figures may appear, and every
geometry in them comes from the sidecar.

**Where the hierarchy actually sits (read 2026-12-15, the same table from the other side).** The token row is turned
into `d_cur` (`[max_batch, kInkHidden]`) by `k_ink_embed_norm` (`ink_kernels.cuh` 17: a lookup, an RMSNorm with
`model.llm.embed_norm.weight`, and an image-row bypass) at the head of every forward - `forward_seq()`
(`ink_runner.cuh` 7380), `emit_visits_prefix_to()` (6576), `emit_visits_coda_from()` (6644) and the all-VRAM macro
(6775); the final hidden state of every row is `d_h_norm`, which the head reads (`head_logits_from`, 8060). So the
shared arithmetic of stage ① (`engine/src/photon/photon_hiergen.cpp`, `hiergen()` over a `SidecarTensors` and a token
row) has exactly one input and one output that a model's own code must connect: the row of tokens it pools, and the
per-chunk latents it writes back. Nothing in `strata_photon` knows about `d_cur`, `d_h_norm` or a visit; the engine
names them. That is the adapter of §3.5.5's questions 2 and 3, and the price of question 3 is what
`plan_vram_reserve()` / `SlotMemBudget` have to add.

Two facts of the same reading that change what a run may do. `kInkHidden = 2304` is a **constant** of
`ink_cuda.cuh` 180 and `check_sidecar` reads a sidecar's width from its own tensors and refuses a shape that does not
hold (`photon_sidecar.cpp` 129-145), but **nothing today compares the two**: the engine's width is not a check the
PHOTON code has yet, so a sidecar of another width would load and report. Adding that comparison (the two numbers in
the refusal) belongs to stage ②, with the rest of the adapter. And
`forward_seq()` captures a **CUDA graph** for a one-token step (`use_cuda_graph`, 7390-7418): a per-chunk latent
write that is not part of that capture, or a host round trip inside it, either breaks the capture - which falls back
to eager mode and prints one line - or has to be excluded from it. Which of the two the hook needs is not decided
here; it is the first thing stage ② measures.

### 3.5.4 The plan for this program (owner, 2026-12-14; the questions, 2026-12-15)

This is the **verification route**: `strata-q4-lite` and `strata`, where `--photon` is wired today, are
supported-model routes and report only (§3.5.5). What follows is the work on Inkling, in this order.

- [x] **Link `strata_photon` into `strata-inkling`** and add `--photon off|on|<file>` to
  [`ink_main.cpp`](../engine/src/inkling2/ink_main.cpp)'s parser, default `off`. `off` must be byte-identical to the
  path of today: the flag is parsed into `ServeConfig` and the only code that reads it is the container report, the
  same shape as `generate.cpp`'s `Opts::photon_state`. **Done** (`fa59eb4da`): the guarded `strata_photon`
  declaration and the link in `engine/src/inkling2/CMakeLists.txt`, the flag in `ink_main.cpp`, the report next to
  the other read-only commands; CUDA sm_86 and a CPU-only configure both build, `photon_sidecar_test` 19/19, the flag
  run four ways. / Target: `engine/src/inkling2/CMakeLists.txt`, `engine/src/inkling2/ink_main.cpp`
- [ ] **How the container reaches the engine.** Two candidates, and the choice is written down here rather than
  discovered later:
  - **(i) first candidate - `setup.py` extracts the members and passes `base.gguf` as `--native`.** The `.photon`
    file is unpacked once by the setup run (both members saved, each with its own SHA-256), the sidecar's path is
    recorded, and the engine is started with `--native <the base.gguf>` plus `--photon <the container>`. This keeps
    `ink_gguf_loader.h` untouched: it already reads exactly the file the container names, and every other Inkling
    path (`InkModelFile::open()`, the safetensors and `.strata` branches, the tests) stays as it is. **This is now
    the installed route**: `terminal/setup.py`'s `inkling_photon_install` + `install_inkling2` cut both members out
    (`photon_fetch()`), record the sidecar under `photon_sidecar`, and write the engine line
    `--native <base.gguf> --photon <container>` (`photon_engine_args()`). The container IS the model for the run, so
    no pinned build list changes; `--check` reads the header only and a `--gguf-dir` of the person's own files gets
    `--photon off` with a warning, because the engine opens a file and not an address. Reachable from the command
    line (`--photon FILE_OR_URL --family inkling-2-mini`) and from the model question: a `.photon` address or a path
    typed at `"Which model? [1]:"` is read through the same code (`setup.py`'s `free_answer_at` /
    `photon_container_url`, `main()`'s `_photon_source` block), and so is the non-interactive `--model <URL>`.
    Which families may be installed from a container is one list (`setup.py`'s `PHOTON_ROUTE_FAMILIES`), so a new
    engine joins it and no other line changes. **Not yet started on a card.**
  - **The questions of a PHOTON install** (owner, 2026-12-15): the container replaces the pinned build table, so only
    the build-dependent answers - the size, which the container's own member table gives (`_photon_build_entry`) -
    come from the container instead of from a table. Everything else is the family's own code: the context question
    is asked for a PHOTON run as well, and a `--context N` the person named is refused or warned about by the same
    rule, planned against the entry derived from the container's `base.gguf`. The thinking / effort / Loop /
    control-vector questions live in another family's installer (`qwen4_*` in `setup.py`) and this family has none of
    them today; nothing in the PHOTON code adds one. `test_photon_container.py` records which questions a PHOTON
    install does ask (`a._asked == ["Context?"]`).
  - **(ii) a `.photon` branch in the loader**, only if (i) turns out to be not enough. What (i) cannot cover: the
    engine being handed a `.photon` path directly (a person's own file, `--native x.photon`), and keeping the two
    members as one unit if the base file is later re-quantised. Both would need the loader to know the container.
  - Decision: **(i)**. Reason: the smallest change to the program that runs the model, and the sidecar's
    `photon.source_sha256` is checked against the very file that is passed, which is the check §2.5 already makes.
    (ii) is a fallback, not a plan.
- [ ] **Phase B's kernels go into `strata-inkling` at the §3.5.3 hook positions.** The Inkling geometry is *read*,
  not assumed: width 2304, rank 64, chunk 512, prefix 16, tail 128 - the sidecar's own values (`photon.rank`,
  `photon.chunk_size`, `photon.prefix_tokens`, `photon.prompt_tail_tokens`) and the container's `runtime.hierarchy`,
  cross-checked against the loader's reading of the base file. The per-chunk cache is priced beside the expert
  slots (`plan_vram_reserve()` / `plan_prefill_chunk()`), and the session state follows §3.5.3's last row.
  / Target: `engine/src/photon/*`, `engine/src/inkling2/cuda/*`, `engine/src/inkling2/ink_main.cpp`
- [x] **The run config gets a PHOTON argument only when the engine takes one.** `strata-inkling` refuses an
  unknown option today (`ink_main.cpp` 1269-1271), so until `--photon` exists there, `setup.py` writes no PHOTON
  argument for this family - a config that names a flag the engine does not have does not start. **Now met**:
  `fa59eb4da` put `--photon` in `strata-inkling`, so a PHOTON install's run config carries
  `--native <base.gguf> --photon <container>` and every other route carries `--photon off`. The remaining keys are
  records, not flags: `photon_container`, `photon_box`, `photon_base`, `photon_sidecar`, `photon_hierarchy`
  (chunk size, prefix tokens, prompt tail tokens, training steps, the source SHA-256).

Unconfirmed, recorded in `.ai_note.md` under "Questions for owner" rather than guessed here: whether the
`inkling2_loop` `base.gguf` of the Kiyo1130 container loads in `strata-inkling` as it stands (the file is 16.4 GiB
and has not been downloaded on this PC), which of the CUDA backends' prefill modes a PHOTON run may use, and how
the hierarchy interacts with the DFlash 2 drafter that every GPU backend drafts with.

### 3.5.5 The design policy: no model inside the PHOTON code (owner, 2026-12-15)

The owner's premise is that PHOTON must not be tied to one model, so the code is split in two, and the line between
them is the line this policy protects.

**Shared, in `engine/src/photon/` + `engine/include/strata/photon/` (the `strata_photon` target):**

| what | where | model-specific? |
|---|---|---|
| the `.photon` v1 container: magic, header, members, the source SHA-256 | `photon_file.*` | no |
| the sidecar: names, shapes, dtypes, `check_sidecar`, `read_sidecar`, `SidecarTensors` | `photon_sidecar.*` | no |
| the geometry a hierarchy run needs - `width`, `rank`, `chunk_size`, `prefix_tokens`, `prompt_tail_tokens`, the per-chunk weights, `embedding_rms`, salience - **read from the sidecar and the container's `runtime.hierarchy`, never written as literals** | `SidecarTensors`, `photon_start_line()` | no |
| the hierarchy's arithmetic: chunk down/up, the context encoder, the pooling, the top-down reconstruction, and the start-up line | `photon_hiergen.*` (the whole `strata_photon` target: `hiergen()` over the sidecar's geometry) | no |
| the start-up line and the single switch `photon_hierarchy_applied()` | `photon_sidecar.*`, the header | no |

**Per engine, a small adapter** - the only place a model's own name or shape may appear. It answers four questions
for the engine that runs the base model:

1. *where the geometry comes from* - the sidecar's tensors and the container's `runtime.hierarchy` (both are already
   model-independent inputs);
2. *where in the base model's forward path the hierarchy is called* - §3.5.3's hook table for `strata-inkling`,
   §3.4 for the `qwen4exp` path of `generate.cpp`;
3. *what the per-chunk latents cost and where they live* - the engine prices them (`plan_vram_reserve()`,
   `SlotMemBudget` here) because that is engine knowledge;
4. *what has to be refused* - `--drafter`, `--expert-cache`, `--parallel`, `--kv-streaming`, MTP, with the numbers.

**What is implemented against this policy now.** `strata_photon` is linked by three engines
(`engine/src/inkling2/CMakeLists.txt`, `engine/CMakeLists.txt`, `engine/src/q4lite/CMakeLists.txt`) and every number
printed by the PHOTON report comes from the sidecar: the Inkling container's `width 2304` / `rank 64` / `chunk 512` /
`prefix 16` and the Qwen4 container's `width 2048` / `rank 64` / `chunk 64` / `prefix 4` are read, not assumed, and
`photon_sidecar_test` runs the same checks over a sidecar of a different geometry. The adapter for the Inkling
forward path is the work of §3.5.4 (Phase B on that route).

**The hierarchy arithmetic (stage ①, 2026-12-15).** `engine/src/photon/photon_hiergen.cpp` is the shared half of the
algorithm - `hiergen()` over a `SidecarTensors` and a token row, plus `compare_f32()` for the parity test - and it
takes `width`, `rank`, `chunk`, `prefix`, `tail`, the group count and the pooling slope from the sidecar alone, so no
model figure appears in it. `engine/tests/photon/photon_hiergen_test.cpp` compares it with
`engine/tests/photon/photon_hiergen_ref.py` inside condition C's tolerances (rel_l2 ≤ 1e-5, max_abs ≤ 1e-4) over
`first_token`, `n_tokens`, `group_size`, `down`, `up`, `scores`, `weights`, `pooled_rms`, `lat_rms`, `weights_sum`,
`topk`, the five summary figures, `ctx` and `tail_tokens`; the run is `photon_hiergen_test: 0 failed, 0 skipped` for
`ref-q4`, `ref-ink` and `ref-real-ink`, and for `--dir ref-small` (48 tokens, tail 2, chunk 8: six chunks, the last of
them short). Three rules came out of that agreement and are stated in the code, because they are the ones the
reference decides and a reader cannot see them in either file alone:

1. the number of chunks comes from the **body's** length (`n_chunks = ceil(body / chunk)`) while the rows are sliced
   out of the **whole** embedding (`rows = emb[lo:lo + chunk]`), so a chunk that reaches past the body reads the
   tail's own tokens and a chunk past the prompt is zero padded;
2. `n_tokens` and `keep` are the length of that slice (`min(chunk, n - lo)`), which is why a short last chunk keeps
   its whole distribution on its real rows and `weights_sum` is 1 for every chunk;
3. the context encoder's `reshape(width, prefix)` is a C-order reshape, so the flat index of `converter_gate` and
   `converter_bias` is `w * prefix + p`, not `p * width + w`.

What is still missing on this row is the insertion into a model's forward path (§3.5.3's hook table, stage ②): the
arithmetic has no KV cache, no top-down decoder and no per-chunk budget yet.

**The routes, and their status, as facts.**

| route | `--photon` | the hierarchy | status |
|---|---|---|---|
| `strata-inkling` (Inkling-2-Mini, `inkling2_loop`) | wired (`fa59eb4da`) | **the shared arithmetic is built and verified** (`photon_hiergen.cpp`, stage ①); the insertion into the forward path is stage ② | the **verification** route: the trained sidecar of §2.6 exists, so acceptance A-E can be measured against this container |
| `strata` (GGUF, the `qwen4exp` path) | wired (`1031ed2ad`) | **not implemented in the route** - waiting for a trained sidecar | a supported-model route; §3.4's design sketch is what its adapter would need. `hiergen()` itself runs at the Qwen4 shape (`ref-q4`) |
| `strata-q4-lite` (`.strata` v1.1) | wired (`46a995246`) | **not implemented in the route** - waiting for a trained sidecar | the same, and it prints its own start-up line because it runs no hierarchy of its own |
| `terminal/setup.py`'s install route | `--photon FILE_OR_URL --family …` | - | family-agnostic: it reads whatever `runtime.source.architecture` the container names, and refuses one whose family has no install route yet (`setup.py`, the family resolution) |

Adding a route later is an adapter, not a change to the PHOTON code: a `--photon` flag in that program's parser, the
hook positions of §3.5.3 read from that program's own code, and the refusal list of item 4.

**How the work is accepted, and in which order** (owner, 2026-12-15). The conditions A-E - the container reaching a
running server, `--photon off` leaving the greedy tokens untouched on both routes, agreement with the reference
(rel_l2 ≤ 1e-5, max_abs ≤ 1e-4 in three sidecar cases), the 24 GB fit with explicit numbered errors, and the real
model's quality and speed at 8K / 32K / 64K / 128K - are written out, with what is missing per condition, at the head
of [`docs/photon-acceptance.md`](photon-acceptance.md). They are measured against the **Inkling** route only. The three
stages that come next run in this order:

1. the shared hierarchy arithmetic in `engine/src/photon/`, matching `photon_hiergen_ref.py` within condition C's
   tolerances in the three cases (a random sidecar at the Qwen4 shape, a random sidecar at the Inkling shape, the real
   Inkling sidecar), with a parity test in `engine/tests/photon/` - no card needed. **Done: `photon_hiergen_test: 0
   failed, 0 skipped` on all three, plus `--dir ref-small`; `photon_sidecar_test` passes; the reference's `selftest`
   is 3/3.**
2. the Inkling insertion on §3.5.3's hooks and the explicit errors of condition D, in the commit that flips
   `photon_hierarchy_applied()` - **the next step**.
3. `tools/photon-acceptance.bat`, which runs the card-free parts and states the rest - the 16.4 GiB download and the
    start are **in the script**, and the AI runs none of them. **Stage (2) is `c7315c4c8`, `a4ac939a6` and
    `62d9bb8bb`; stage (3) is `9d1d35698`, and `tools/photon-acceptance.bat` ran its card-free part end to end on this
    PC (`38 passed` for the reader, `selftest: 3 / 3`, `photon_hiergen_test: 0 failed, 0 skipped`, the width refusal at
    exit 2).** What is left of the three is §3.6's list and the card.

The automatic switch-on of the install route is reading (a): the run config carries `--photon <container>` (today's
`photon_engine_args()`), so the person never types the flag. Reading (b), an engine-side resolve of a container the
engine was not handed, is not implemented.

### 3.6 Where the hierarchy's output enters decoding, and what the flip still needs (owner, 2026-12-15)

Written after stages (2) and (3) so the next step starts from a measured list and not from memory. Every figure below
is read from the tree of 2026-12-15 or measured on this PC; a number that neither says is under "Questions for owner".

**What one call returns, and where the rows come from.** `ink_photon_hierarchy()`
([`engine/src/inkling2/ink_photon_adapter.h`](../engine/src/inkling2/ink_photon_adapter.h) 93-112) takes a
`SidecarTensors`, the engine's hidden size, the token ids and the rows the engine's embed step wrote, calls
`hiergen()` with `sidecar_groups(sc)` as the pool count, and returns an `InkPhotonHierarchy`: `applied`, `why` and a
`HiergenOut`. The rows are `cur` in `CpuBackend::forward_batch`
([`ink_cpu_backend.cpp`](../engine/src/inkling2/ink_cpu_backend.cpp) 426-462, `cur` at 426, the call at 453-455) and
`d_cur` on the card ([`ink_cuda_backend.cu`](../engine/src/inkling2/cuda/ink_cuda_backend.cu) 2939-2957, the call at
1815). They are the embed_norm RMSNorm of every row of the step - the same rows `k_ink_embed_norm` writes
(§3.5.3) - and `rows_per_token` is `InkCfg::hidden` / `kInkHidden`, 2304.

**Every value `hiergen()` produces, and where each one would be added.** `rows_per_token` equals `sc.width` (a refusal
otherwise, `photon_hiergen.cpp` 114-116), so "width" is 2304 throughout this table and the shapes are the Inkling
sidecar's of §2.6.

| value | shape | where it is computed | what the base model would do with it |
|---|---|---|---|
| `out.embeddings` | `(n * width,)` | the caller's own rows, copied (`photon_hiergen.cpp` 132-135) | nothing; it is returned so a caller without a table of its own needs no agreement on a file |
| `out.chunks[i].pooled` | `(groups * width,)` = 9216 | `photon_hiergen.cpp` 176-183, the group means | the only input of the next row |
| `out.chunks[i].down` | `(rank,)` = 64 | 222-226, `pooled @ chunk_down (9216, 64)` then `@ chunk_up (64, 2304)` | the chunk's latent, reported and kept in `down32` |
| `out.chunks[i].up` | `(width,)` = 2304 | 224, `down @ chunk_up` | the chunk's reconstruction; `up32` keeps the **last** chunk's (254) |
| `out.chunks[i].scores` | `(chunk,)` = 512 | 194-200, `(log max(row^2, 1e-12) mean - chunk_weights[i]) * pooling_slope` | the pooling's input |
| `out.chunks[i].weights` | `(chunk,)` | 204, the masked softmax over `scores` | mixes the chunk's rows into `lat` |
| `out.chunks[i].topk` | up to 8 indices | 208-217, a stable sort of the weights | reporting only (`kInkPhotonTopk`, the adapter's own constant) |
| `out.lat32` / `lat64` | `(chunk_count * width,)` | 232-246, the rows of a chunk against their weights | the context encoder's input |
| `out.ctx_norm` | `(width,)` = 2304 | 288-292, the rmsnorm of the gated, `embedding_rms`-scaled context | `ctx_rms` is measured over it |
| **`out.ctx`** | `(prefix,)` = **16** | 293-294, the first `prefix` values of `ctx_norm` | **the prefix the decode would continue from - the one value that reaches anything, and today nothing** |
| `out.tail_tokens` | `min(tail, n)` = 128 ids | 132 | nothing yet: §3.5.4's "kept token by token" has no reader |
| `out.pooled_rms`, `down_rms`, `up_rms`, `lat_rms`, `ctx_rms` | scalars | 296-303 | reporting and the parity test |

**What the output does to the tokens today: nothing.** Of `ph`, the two call sites keep three scalars - `ph.why`,
`ph.applied` and the step counter (`ink_cpu_backend.cpp` 456-458, `ink_cuda_backend.cu` 2953-2955) - into the
backends' own members (`ink_cpu_backend.cpp` 1356-1360, `ink_cuda_backend.cu` 3105-3111), and `ph.out` is a local of
the block: when the call returns it is gone, `HiergenOut` having no owner anywhere. The three members are read by
`ink_cpu_backend_photon_report()` (`ink_cpu_backend.cpp` 1479-1490) and `ink_cuda_backend_photon_report()`
(`ink_cuda_backend.cu` 3148), and **neither has a caller in the tree**. The logits a step returns are computed from
`cur` / `d_cur` alone: 48 visits over the rows in the same order as before (`ink_cpu_backend.cpp` 490-520), `logits_out`
filled at the end, and the sampler reads `logits` in `ink_main.cpp` 1623-1636. Two things hold that, and they are
independent: the switch `photon_hierarchy_applied()` is `false`
([`photon_sidecar.hpp`](../engine/include/strata/photon/photon_sidecar.hpp) 64), and the code that would read a
context does not exist. `hiergen()`'s own arithmetic is the whole of the hierarchy that runs - there is no KV write, no
per-chunk cache and no decode step in `engine/src/photon/` today.

**A second gap found while reading, not guessed - and now closed:** nothing used to hand a sidecar to a backend.
`ink_cpu_backend_set_photon_sidecar()` and `ink_cuda_backend_set_photon_sidecar()` existed, and nothing called either:
`ink_main.cpp` included `ink_photon_refusals.h` (19) but no adapter header, held no sidecar member of its own, and the
`SidecarTensors` the `photon_state == 2` block read (1420-1521) stayed inside that block. The backends are built after
the block closes, so a run's `photon_sidecar_given_` was false, both call sites answered at their first line
(`ink_cpu_backend.cpp` 448, `ink_cuda_backend.cu` 2942), and the adapter was reached in the tree only from
`engine/tests/core/ink_photon_adapter_test.cpp`, which builds its own sidecar by hand. **Owner's item 2 of 2026-12-15
implemented it.**

The hand-over is four pieces of code, and none of them moves an ABI:

- the sidecar leaves the report block. `ink_main.cpp` 1085-1086 declares `photon_sidecar` and `photon_sidecar_read`
  beside `photon_state`, and 1462-1463 copies the checked tensors out before `printf`ing the `sidecar:` line, so
  nothing is read twice;
- `ink_backend.h` 328-396 declares both setter/reporter pairs `extern` - the CUDA pair under `#ifdef
  INKLING_ENABLE_CUDA` - and adds four `inline` helpers (`ink_photon_backend_name()`, `ink_photon_set_sidecar()`,
  `ink_photon_report()`, `ink_photon_handover_note()`). The backends are recognised by `backend_name()`, the question
  the interface already asks, so there is **no new virtual and no RTTI**;
- `ink_main.cpp` 1590-1607 calls `ink_photon_set_sidecar()` between `make_default_backend()` (1573) and `init()`
  (1613), which is where the backends' own comments say the tensors have to be, and prints one line naming the backend
  and the four geometry figures. The read-only commands (`--info`, `--selfcheck`, the five corpus checks, `--bench`)
  return before a backend exists and keep their output exactly as it was, because the manual's items 1.1 and 1.2 quote
  those logs;
- both backends' definitions moved **out** of their anonymous namespace (`ink_cpu_backend.cpp` 1451-1490,
  `ink_cuda_backend.cu` 3125-3160) and their `friend` lines were qualified (`friend bool ink2::ink_cpu_backend_set_photon_sidecar(…)`).

**Measured, 2026-12-15, on this PC, no card and no model file.** Two things were built and run:

| check | command | result |
|---|---|---|
| the new test | `cfg-cuda\src\inkling2\ink_photon_sidecar_handover_test.exe` | `ink_photon_sidecar_handover_test: all checks passed (0 failed)`, exit 0 |
| the manual's 1.1, unchanged | `strata-inkling.exe --photon build\photon-hier\photon_test_bundle.photon --draft off --parallel 1 --selfcheck` | exit **2**, the same width line naming 2304 against 32, and **no new line** - `build/photon-hier/scratch/ink-photon-selfcheck-handover.log` |

Both trees build: the CPU configuration links `strata-inkling`, and the CUDA configuration ends at `[17/18] Linking
CXX executable src\inkling2\strata-inkling.exe` with no `error` and no `FAILED` line
(`build/photon-hier/scratch/build-cuda-handover2.log`).

What the test proves and what it does not. It builds a `SidecarTensors` (width 2304, rank 64, chunk 512, prefix 16,
tail 128) and shows that `make_cpu_backend()` accepts it through `ink_photon_set_sidecar()`, that
`ink_photon_report()` then answers `true` with `steps == 0` and `applied == false`, that a `nullptr` and a foreign
backend (a stub whose `backend_name()` is `"sycl"`) take nothing, that `ink_photon_handover_note()` names both, and
that a `nullptr` backend leaves its three output arguments untouched. The **adapter receiving a sidecar** is proved by
the same structure the existing [`ink_photon_adapter_test.cpp`](../engine/tests/core/ink_photon_adapter_test.cpp)
uses: the setter's own member is what `forward_batch()` reads, and `ink_photon_hierarchy()` hands `sc` to `hiergen()`,
so a sidecar that reaches the backend is a sidecar the adapter is called with. What is **not** run is a decode: no
model file is on this PC's tree, so `forward_batch()` with a real sidecar has not executed here, and the line the run
prints says so in as many words.

**What is implemented, and what is not.**

| part | state |
|---|---|
| the container reader, the sidecar check, `--photon off\|on\|<file>` in three programs | **done** (`46a995246`, `1031ed2ad`, `fa59eb4da`) |
| the shared arithmetic `hiergen()`, matched to the reference in three cases | **done** (`868dc1bcf`, `0 failed, 0 skipped`) |
| the adapter, and both call sites, CPU and CUDA | **done** (`c7315c4c8`, `62d9bb8bb`) - the CUDA one compiled, not run on the card |
| the numbered refusals and the width comparison | **done** (`a4ac939a6`, `strata-inkling --selfcheck` exit 2 naming 2304 against 32) |
| handing a sidecar to the backend that runs the model | **done** (`ink_backend.h` 328-393, `ink_main.cpp` 1590-1607, both backends, `3504965c5`) - the tensors arrive and the test passes; **the output still reaches nothing**, see the paragraph above |
| reading `out.ctx` in the decode (a top-down decoder) | **missing** (§3 Step C, not started) - so a run's sidecar arrives at the backend and still changes no token |
| the per-chunk latent cache and the context block, **priced** by `SlotMemBudget` and read by `plan_vram_reserve()` | **done as arithmetic** (作業 4 Step 1-2, 2026-12-15): `estimate_photon_slot_bytes()` + three PHOTON fields of `SlotMemBudget`, one chunk 9 216 B, one context block 73 728 B in FP16 / 39 168 B in FP8_E4M3, the crossing with the ShortConv state at 208 chunks exactly, `--photon off` adding 0. **Not measured on a card, and the state is not stored yet** - nothing allocates it, so no run has held one byte of it |
| the per-chunk KV pool (`SlotMemBudget`'s other PHOTON term) | **missing** - the hierarchy writes latents and a context block, and a bounded-attention pool is a second thing §3.5.3 names |
| the generation loop and the server wiring of a PHOTON run | **missing** (§3 Step D; the run config carries the flag only) |
| `photon.salience` | read and shape-checked (`photon_sidecar.cpp` 144-145, 174) and **used by nothing**: `hiergen()` scores a token by `chunk_weights`, not by a salience dot product (§2.2's "salience dot product" is not what runs) |
| `photon.mtp_down` / `photon.mtp_up` | read (`has_mtp()`) and refused when present (`ink_photon_refusals.h` 162-166); no hierarchy of their own |
| the MTP / expert-cache / `--parallel` measurements of step E | **missing** |

**What turning `photon_hierarchy_applied()` to `true` takes** - the owner's item 3, and the reason it is not a one-line
change. The switch has two readers, `ink_photon_hierarchy_ready()` (the adapter, 67-68) and `photon_start_line()`
(`photon_sidecar.cpp` 206), and both must become true *together with* work that does not exist yet:

1. **hand the sidecar to the backend** (`ink_main.cpp`, after `make_default_backend()` at 1573): **done, 2026-12-15**
   - a free function over `InkBackend` recognised by `backend_name()`, so the ABI of `ink_backend.h` does not move,
   and `--photon off` keeps its byte-identical path because `photon_sidecar_read` stays false for it;
2. **decide where a `prefix`-long context is read** - `d_h_norm`, or the residual `cur` before the visits. The code
   names neither; §3.5.3's table is the map, and the choice is a model question, not a PHOTON one. **Written out for a
   decision on 2026-12-15, in [`docs/photon-context-hook.md`](photon-context-hook.md)** - which tensor, which layer,
   what each option costs, the recommendation with the facts and the inference apart, and three proposed experiments,
   none run. **The owner's item 3 of 2026-12-15 asked whether PHOTON Rebuilt's own specification settles it. Partly it
   does**, and the record is in [`docs/photon-references.md`](photon-references.md) §2's second reading; what the
   reference fixes, in its own order of work:
   - `LearnedHierarchy::condition(parent)` turns **one** parent row into `prefix` rows of `width` values
     (`src/hiergen_model.h` 168-185, `converter_down` / `converter_up` / `converter_gate` / `converter_bias`, scaled
     by `embedding_rms`) - the same `prefix × width` block `hiergen()` calls `out.ctx` here;
   - it is produced from `coarse.hidden()`, the parent session's own output row, and handed to the base model as
     **embeddings**: `local.prefill_latents(prefix_latents, …)` (673, 693) feeds rows of `width` floats through
     `llama_batch_ext_add_embd()` (`src/convert_unlock.cpp` 818-842), i.e. **in place of a token lookup**;
   - **the first chunk gets none of it** - it starts from the original token embeddings, and every chunk after the
     first receives only `P(prefix)` and its own tokens, *including during generation* (the reference's own comment,
     730-732; the rollover path is `apply_parent()` 657-714, called at 728, 783 and 830).
   What the reference does **not** fix is the layer: `Session` is a llama.cpp wrapper, and whether the injected rows
   stand in for the token embedding or for a post-norm hidden state is decided by `llama_model_n_embd_out(model) !=
   width` and by which tensor the worker passes to `llama_set_embeddings()` (634, 648-652, 845-856) - a fact of that
   worker, not of PHOTON. So the *shape*, the *position* (only after the first chunk, re-read on every rollover) and
   the *channel* (embeddings) are settled; the *hook* is the owner's question 2, still open, with three options below;
3. **per-chunk state**: the latents and the bounded-attention pool beside `SlotShortConvState`, copied by
   `save_prompt_checkpoint` / `restore_prompt_checkpoint`, priced by `SlotMemBudget`, and named by
   `conversation_identity()` (§3.5.3's last row). **The price is in** (item 4 below); the storage, the checkpoint
   copies and the identity string are not;
4. **price the memory** so `plan_vram_reserve()` / `plan_prefill_chunk()` carry a PHOTON figure, and answer condition D
   with a number instead of a refusal for the five names. **Half done, 2026-12-15 (作業 4 Step 1-2)**:
   - `SlotMemBudget` carries `photon_ctx_rows` / `photon_latent_bytes` / `photon_ctx_bytes`, `total_bytes()` sums
     them, and `estimate_photon_slot_bytes()` of `engine/src/inkling2/ink_batch.h` is the one place that prices them -
     `n_chunks x width x 4` of F32 latents plus one `prefix`-row block per slot in the run's own K/V type
     (`ink_kv_row_bytes()`, the `SlotKvPages` rule written once). `ink_photon_chunks()` of the adapter supplies the
     chunk count, so no figure is a literal and the count is the one `hiergen()` reaches on its own;
   - `plan_vram_reserve()` (`cuda/ink_cuda_backend.cu`) reads it through `in_photon_plan()` after the K/V type is
     chosen and adds `x max_slots` to `min_reserve_bytes`; the one start-up line is printed from the plan the loader
     is given, not from the planner, because the planner runs more than once per start;
   - **`--photon off` is byte-identical**: the three fields stay 0, `total_bytes()` sums 0, the guard is not entered
     and no line prints. `ink_batch_budget_test` asserts the price and both sides of that;
   - **still missing**: `plan_prefill_chunk()` (deliberately - the chunk comes from the free memory after the experts
     and the hierarchy's state does not change how large a prompt chunk is), the 24 GB fit as a **measurement**
     (condition D's real question, `docs/photon-manual-verification.md` 2.5), and the five names still answered by
     `ink_photon_refusals.h` rather than by the planner.
5. **the CUDA Graph** question of §3.5.3 (`use_cuda_graph`, `ink_runner.cuh` 7390): whether a host round trip inside a
   captured step survives, or the hook is excluded from the capture. Measured nowhere (`docs/photon-manual-verification.md` 2.4);
6. **the decode loop and the server**, `--photon` as a run-config key, sampling unchanged (§3 Step D);
7. **the two conditions the flip needs**: B on both routes (the identical greedy list, `--photon off` against no flag)
   and C on the CPU **and** the card's output (`docs/photon-manual-verification.md` 2.2 and 2.3). Until both are
   measured, the line stays `hierarchy NOT applied yet`.

The order above is a reading of §3.5.3's hook table and of the acceptance page, not an approved plan; step 2 in
particular is the one the owner's four questions leave open (§3.5.5 questions 2 and 3, and 2 and 3 of "Questions for
owner" below).

**Step 2's three options, with the reference's constraint in front of each.** The reference says the rows enter as
embeddings, which rules out one of them and narrows the other two. **The full version - which tensor, which layer,
what each one costs, the recommendation with the facts and the inference apart, and three proposed experiments - is
[`docs/photon-context-hook.md`](photon-context-hook.md), written for the owner's decision on 2026-12-15.** The table
below is the short form and the two files agree:

| option | what it would be | against the reference |
|---|---|---|
| (a) a **prefill-only** injection: the `prefix` rows are read before the first real token of each chunk and never again | the cheapest: no per-chunk state, no second session, the existing `forward_batch()` prefill path unchanged | the reference re-reads `P(prefix)` on **every** rollover (657-714), so a chunk that grows past the first would decode with a stale context. It also needs `hiergen()` to be re-run per chunk, which today it is not - `hiergen()` takes the whole prompt at once (`photon_hiergen.cpp` 107-152) |
| (b) **inject at the token-embedding position**: the `prefix` rows replace the lookup of the first `prefix` positions of a chunk | the literal reading of `llama_batch_ext_add_embd()`; the base model needs no new hook, and Inkling's embed step is exactly a lookup plus `embed_norm` (`k_ink_embed_norm`, `ink_kernels.cuh` 17-112; the CPU half at `ink_cpu_backend.cpp` 431-440) | needs a row source that is not a token id, so `forward_batch()`'s `toks` argument cannot stay the only input; the engine has no `llama_batch_ext`-style entry point today |
| (c) **inject after the embed norm**, at `d_h_norm` / `cur`: the `prefix` rows are added or spliced in front of the step's rows | the smallest change to the call sites, and `cur` is already the buffer the adapter reads (§3.5.3) | the reference's rows are *embeddings*, before any norm, so this adds a second normalisation the reference does not have; it is the one option whose numbers could be argued to differ from the reference's by construction. `d_cur` and `d_h_norm` are **different places** - the embed output (`ink_runner.cuh` 6435-6438) and the final output after 48 visits (6552, 8058-8074) - and the label names both |

Nothing above is chosen: the owner's question 2 asks for one pinned mode and numbered errors for the rest, and the
answer is recorded here and in "Questions for owner" when it comes.

**Two facts the longer reading added, and neither is a code change.** The first is that the per-chunk work is larger
than the choice and is the same for all three: `hiergen()` is whole-prompt with no per-chunk state, while the
reference re-runs `condition()` on every rollover, so a context of the second chunk does not exist today whatever
option is taken. The second is that the reference's own rule stops one line above the question -
`use_projected_hidden = embeddings && llama_model_n_embd_out(model) != width` (`build/photon-ref/convert_unlock.cpp`
634) - and the container's `base.gguf` carries `token_embd.weight [2304, 201024]` and `token_embd_norm.weight [2304]`
(`build/photon-hier/scratch/base-gguf-header.txt` 75-76), which under that rule is the plain-embedding branch. Both
are **conditional readings** and are written as such in `docs/photon-context-hook.md` §1.1, §2 and §4.

### 3.7 The container's `base.gguf` header, read over HTTP (owner's Q1, 2026-12-15)

**The question.** *"16 GB は DL しない。コンテナの base.gguf の GGUF ヘッダ部だけを HTTP range で読み、メタデータ
キーとテンソル名・型・shape を docs に記録するか、読めなければその理由を書く。"*

**The answer: it reads, and it is recorded here.** `tools/photon_probe.py` walks the header of the member with
HTTP range requests, and the whole run - container header, both members' geometry, 62 metadata keys and 744 tensor
infos of a 17 629 760 704-byte `base.gguf` - is one command and about fifteen seconds:

```sh
python -X utf8 tools/photon_probe.py https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON/resolve/main/Inkling2-mini-unlock-PHOTON.photon base.gguf --tensors 800
```

The full report is `build/photon-hier/scratch/base-gguf-header.txt` (820 lines; `build/` is git-ignored, so the
tables that matter are below). Nothing of the 16 GiB payload is downloaded: the reader asks for a window at a
time and never past the header.

**What the container says.** `format=photon-container version=1`, two members:

| member | offset | size | sha256 |
|---|---|---|---|
| `base.gguf` | 0 | 17 629 760 704 | `7899c36e…350c` |
| `hierarchy.gguf` | 17 629 761 536 | 13 283 328 | `0cb860cc…cd9f` |

`runtime.format = photon-hiergen-portable-v1`; `runtime.source` names `architecture inkling2_loop`, `width 2304`,
`embedding_rows 201024`, `embedding_type q8_0`, `embedding_offset 504105152`, `tensor_count 744`;
`runtime.hierarchy` carries `chunk_size 512`, `prefix_tokens 16`, `training_steps 112`, `prompt_tail_tokens 128`,
`retrieval_tokens 32`, `tool_context_tokens 768`, `active_turn_tokens 384` and the two member hashes;
`runtime.compatibility` is `context 1048576`, `logits_max_abs_error 0.0`, `logits_relative_l2 0.0`,
`sampled_tokens 8`.

**`base.gguf`'s own header: GGUF v3, 62 keys, 744 tensors, tensor data at byte 11 979 968.** The metadata, in the
file's own order:

| key | type | value |
|---|---|---|
| `general.architecture` | string | `inkling2_loop` |
| `general.type` | string | `model` |
| `general.name` | string | `Inkling-2-Mini` |
| `general.size_label` | string | `128x1.8B` |
| `inkling2_loop.block_count` | uint32 | 24 |
| `inkling2_loop.context_length` | uint32 | 1 048 576 |
| `inkling2_loop.embedding_length` | uint32 | 2304 |
| `inkling2_loop.feed_forward_length` | uint32 | 1152 |
| `inkling2_loop.attention.head_count` | array int32 x24 | 24 in every layer |
| `inkling2_loop.attention.head_count_kv` | array int32 x24 | 8 in every layer |
| `inkling2_loop.attention.layer_norm_rms_epsilon` | float32 | 1e-06 |
| `inkling2_loop.expert_count` | uint32 | 128 |
| `inkling2_loop.expert_used_count` | uint32 | 8 |
| `inkling2_loop.attention.key_length` / `value_length` | uint32 | 128 / 128 |
| `inkling2_loop.loop.count` / `loop.start` / `loop.end` / `loop.gate_rank` | uint32 | 3 / 6 / 18 / 64 |
| `inkling2_loop.vocab_size` / `vocab_size_unpadded` | uint32 | 201 024 / 200 058 |
| `inkling2_loop.expert_feed_forward_length` | uint32 | 1152 |
| `inkling2_loop.attention.key_length_swa` / `value_length_swa` | uint32 | 128 / 128 |
| `inkling2_loop.rope.dimension_count` | uint32 | **0** |
| `inkling2_loop.attention.sliding_window` | uint32 | 1024 |
| `inkling2_loop.attention.sliding_window_pattern` | array bool x24 | SWA on layers 0-4, 6-10, 12-16, 18-22; off on 5, 11, 17, 23 |
| `inkling2_loop.shortconv.l_cache` | uint32 | 4 |
| `inkling2_loop.expert_weights_scale` | float32 | 8.0 |
| `inkling2_loop.activation.situ_beta` / `situ_linear_beta` | float32 | 4.0 / 25.0 |
| `inkling2_loop.attn_res.block_size` | uint32 | 6 |
| `inkling2_loop.final_logit_softcapping` | float32 | 30.0 |
| `inkling2_loop.attention.relative_length` / `relative_extent` | uint32 | 16 / 1024 |
| `inkling2_loop.attention.qk_clip` / `relative_clip` | float32 | 22.627417 / 8.0 |
| `inkling2_loop.attention.log_scale_floor` | uint32 | 8192 |
| `inkling2_loop.attention.log_scale_alpha` | float32 | 0.1 |
| `tokenizer.ggml.model` / `tokenizer.ggml.pre` | string | `gpt2` / `inkling2` |
| `tokenizer.ggml.tokens` | array string x200 058 | 1 906 310 bytes of text, walked to the last element |
| `tokenizer.ggml.token_type` | array int32 x200 058 | 800 232 bytes |
| `tokenizer.ggml.bos_token_id` / `eos_token_id` / `unk_token_id` / `pad_token_id` | uint32 | see the report |
| `quantize.imatrix.chunks_count` | uint32 | see the report |
| `tokenizer.chat_template`, `general.basename` | string | see the report |
| `general.sampling.temp` / `top_k` / `top_p` / `min_p` | float32 / int32 / float32 / float32 | the file's own sampling defaults |

Two of those matter for the work below. **`rope.dimension_count` is 0** while `attention.relative_length` is 16 and
`relative_extent` is 1024: the model's positions come from the relative-attention table, not from a RoPE dimension
count, which is why `InkCfg` carries the relative tables at all (§3.5.2). And **`context_length` is 1 048 576**, the
same figure `runtime.compatibility.context` carries - a 1 M-token context, which is the number condition D has to be
priced against, not a default.

**The 744 tensor infos, by type:**

| type | tensors |
|---|---|
| F32 | 518 |
| Q8_0 | 154 |
| NVFP4 | 40 |
| BF16 | 32 |

By name prefix: `blk` x739, `output` x1, `output_norm` x1, `output_res_query` x1, `token_embd` x1,
`token_embd_norm` x1. The per-block tensor kinds are `attn_*` (24 each for `q`, `k`, `v`, `output`, `gate`, `post_conv`,
`rel`, `rel_bias`, `rel_clip`, `q_clip`, `sink_proj`), `attn_{k,v}_conv_proj` and their inp-norms (4 each),
`ffn_down_exps` / `ffn_gate_up_exps` (44 each, Q8_0), `ffn_gate_inp`, `ffn_norm`, `ffn_post_conv`, `ffn_res_query`
(24 each), the loop control set `loop_{q,k,v,ffn}_ctrl_{down,forget,gain}` and `loop_msg_query` (12 each), and
`exp_probs_b` (24). Blocks are not uniform: `blk.0` has 23 tensors, `blk.10`/`blk.13`/… 37, `blk.11`/`blk.17` 41,
`blk.20`-`blk.22` 22, `blk.23` 26 - the loop-control tensors are not in every block. The commonest shapes are
`F32 [2304]` x102, `F32 [64, 2304]` x96, `F32 [128]` x64, `Q8_0 [2304, 3072]` x48, `Q8_0 [2304, 1024]` x48,
`F32 [4, 1024]` x48.

**Four facts the reading itself produced, and one of them is a bug in this tool.**

- **The value-type table was wrong.** The first run stopped on the eighth key with `head_count has value type 9`.
  The bytes say `09 | 05 | 18 00 00 00 … | 18` x24: id **9 is array**, element type **5 is int32**, count 24, values
  inline. gguf-py's own numbering (`site-packages/gguf/constants.py` 4158-4170) is `UINT8 0 … FLOAT64 12`, and its
  `_get_field_parts` (228-255) reads strings and arrays element by element.
- **An array is walked to its last element or not walked at all.** Stopping at a fixed count put the next key's name
  where the last element's bytes are: the reader reported `Rad` - a fragment of a token - as a key, and then a string
  of 14 922 178 928 bytes. 200058 strings are 1 906 310 bytes of the header and 200058 int32 are 800 232 more, so
  the walk's own ceiling had to rise with them (`HEADER_WALK`, 64 MiB).
- **A range request costs a constant, not a byte.** Measured against this container
  (`build/photon-hier/scratch/probe_rate.py`, `probe_off.py`): 1 MiB in 1.49 s, 8 MiB in 1.70 s, 32 MiB in 1.93 s,
  and a repeated 16 MiB in 1.00-1.79 s whatever the offset. The window is therefore 16 MiB (`WINDOW`) and
  `Header.take()` keeps it (`pos`), because the version that re-asked on every `take()` spent 273 requests and
  4.5 GiB on **one** metadata key and was still running.
- **The type table was recalled, and it was wrong.** Id 40 is **NVFP4** in `GGMLQuantizationType`
  (`constants.py` 5678-5713) and the table here had no entry for it, so 40 tensors - the `token_embd*` rows - were
  printed as `ggml_type_40`. Three more ids were misnamed as well: 20 is IQ4_NL, 24 is I8 and 39 is MXFP4. The table
  is now the enum's own.

The same reader on a bare `.gguf` (a file taken out of a container) reads the same header: `format=bare-gguf`,
62 keys, `data_start` 11 979 968, no truncation (`build/photon-hier/scratch/local-header.txt`), which is the check
that the walk depends on the network and not on the container's own bookkeeping.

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

The full source record - every repository and page consulted, what was read from each, its licence, and the
comparison that found no pasted code - is [`docs/photon-references.md`](photon-references.md). The public summary
of this work in progress is the "PHOTON support (work in progress)" section of [`README.md`](../README.md).