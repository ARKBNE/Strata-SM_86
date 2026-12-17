# Strata — Qwen4-35B-A3B on Consumer GPUs

> **This fork**: a checkout of [Niko1221/Strata](https://github.com/Niko1221/Strata) with a
> **Qwen4-35B-A3B engine tuned for RTX 3090 (sm_86)** — one C++/CUDA engine plus a Python server/CLI.
> A fresh clone starts with nothing installed: the first run asks which model to download and sets up the
> engine for your GPU. The upstream project's own README (fork positioning, benchmarks, branches) is kept
> as **[README_org.md](README_org.md)**.
>
> **Model benchmarks**: adopted from **[UkisAI/Benchmark_configs](https://github.com/UkisAI/Benchmark_configs)**
> (GPQA, MMLU-Pro, C-Eval, IFBench, LiveCodeBench v6, ERQA, AIME 2024/2025, HMMT) — run with
> `START-HERE.bat --bench` and kept per model for comparing models (see below).

---

## What This System Is

| Part | What it is | Where |
|---|---|---|
| **Engine** | C++/CUDA (also HIP/SYCL/Metal) inference engine for Qwen4-35B-A3B | `engine/` sources; the built binary ships in `terminal/strata.exe` |
| **Server / CLI** | OpenAI- and Anthropic-compatible HTTP server, `strata` command | `terminal/serve/`, `terminal/strata.py` |
| **Setup** | Interactive / scripted install and start: engine, model download, config write | `terminal/setup.py` (launched by `START-HERE.bat` / `setup.sh`) |
| **Desktop app** | Tauri shell + web UI (upstream's app) | `app/` |

Nothing is pre-installed: a fresh checkout has **no model, no run config and no data folder**. The first
run of `START-HERE.bat` asks which model to install, downloads it (tens of GB), and starts the server.
The Q8-class experts do not fit a 24 GB card: `--expert-cache auto` keeps what fits on the GPU and
streams the rest from RAM/SSD — that is the working mode, not an error.

---

## PHOTON support (work in progress)

**PHOTON** — *Parallel Hierarchical Operation for TOp-down Networks*
([arXiv:2512.20687](https://arxiv.org/abs/2512.20687), Yuma Ichikawa and others, of Fujitsu's Artificial
Intelligence Research Institute — the arXiv listing names no affiliation; that one is from
[docs/photon-references.md](docs/photon-references.md) §1) — is a hierarchical
autoregressive model: a bottom-up encoder compresses tokens into low-rate latent streams, lightweight top-down
decoders reconstruct the fine-grained token representations in parallel, and recursive generation updates only the
coarsest latent stream. That description is the paper's abstract, which is what was read of it here.

What this fork implements is **not the paper's model but the PHOTON Rebuilt format**: HierGen inference from a
hierarchy *sidecar* bolted onto an already trained GGUF model, read from a `.photon` container
([`docs/photon-references.md`](docs/photon-references.md) §2). The aim is that PHOTON works **without depending on
one particular model**: the sidecar's read, the geometry (`width`, `rank`, `chunk`, …) and the hierarchy's
arithmetic live in one shared place, and each engine only has a small adapter where the base model is computed
([docs/photon-investigation.md](docs/photon-investigation.md) §3.5.5). The work is **incomplete**: the reader is in,
the hierarchy is not.

**The models.** The only PHOTON model that has been confirmed so far is **Inkling-2-Mini** — the Kiyo1130 container,
`architecture: inkling2_loop`, with a **trained** sidecar
([docs/photon-investigation.md](docs/photon-investigation.md) §2.6) - and it is used here as the **verification
model**: the acceptance checks A-E are written against it and nothing else. No trained sidecar has been found for
**Qwen4-35B-A3B**; the `--photon` wiring of that route is kept ready so a PHOTON-capable Qwen4 can be run as soon as
one exists, and its hierarchy is **not implemented** ("waiting for a trained sidecar").

**Where `--photon` stands, per program** — the switch is `off|on|<file>`, default `off`, and in all three it only
*reports* so far. On the Inkling route a run additionally **hands the sidecar to the backend** that runs the model,
which changes no token yet (below):

| program | `--photon` | route |
|---|---|---|
| [`strata-inkling`](engine/src/inkling2) (Inkling-2-Mini) | wired (`fa59eb4da`) | the **verification** route: the plan, the hook positions and the acceptance conditions are in [docs/photon-investigation.md](docs/photon-investigation.md) §3.5 |
| [`strata`](engine/src/program/generate.cpp) (GGUF) | wired (`1031ed2ad`) | supported-model route: wired, hierarchy **not implemented** (trained sidecar pending) |
| [`strata-q4-lite`](engine/src/q4lite) (`.strata` v1.1) | wired (`46a995246`) | supported-model route: wired, hierarchy **not implemented** (trained sidecar pending) |

**Done** (commits `46a995246`, `a85fdb809`, `b506e70a9`, `f57a909ba`, `44679cb1b`, `1031ed2ad`, `a2349c0f4`,
`c80c754c9`, `fa59eb4da`):

- the `.photon` v1 container reader and the HierGen sidecar checks
  ([`engine/src/photon/`](engine/src/photon), the shared `strata_photon` target, 25 CPU checks in
  [`photon_sidecar_test`](engine/tests/photon/photon_sidecar_test.cpp)), and the `--photon off|on|<file>` switch in
  all three programs above;
- the same container layout read in Python
  ([`terminal/strata_control/photon_container.py`](terminal/strata_control/photon_container.py), 25 checks in
  [`test_photon_container.py`](terminal/tests/terminal/test_photon_container.py)) and a `setup.py --model <a PHOTON container> --check`
  that reads a container's header — the model, the sidecar, the family its `runtime.source` names, the hierarchy's
  chunk / prefix / tail (`setup.py`'s `photon_read()`);
- and the install route that goes with it: `--model <a PHOTON container>` (a file, a download address or its Hugging Face repository; `--photon` is retired) reads the header, checks the
  family it names against the container's own `runtime.source.architecture`, cuts both members out into the model
  folder with the SHA-256 each one declares (`photon_fetch()`), and writes a run config whose engine line is
  `--native <the container's base.gguf> --photon <the container on the disk>` — the container IS the model, so no
  pinned build list changes and the pinned builds keep their own configs. `--check` still reads the header only, and a
  `--gguf-dir` of the person's own files is served with `--photon off` and a warning, because the engine opens a file
  and not an address (`docs/photon-investigation.md` §3.5.4, decision (i));
- the sidecar's tensor values measured from the real Inkling file, nine tensors, none of them all zero
  ([`docs/photon-investigation.md`](docs/photon-investigation.md) §2.6,
  [`tools/photon-sidecar-values.txt`](tools/photon-sidecar-values.txt));
- a Python reference implementation of the hierarchy and an expected-data generator over a **fixed-seed non-zero
  random sidecar** ([`engine/tests/photon/photon_hiergen_ref.py`](engine/tests/photon/photon_hiergen_ref.py),
  `selftest` 3/3). A zero sidecar is not usable as a reference: every projection vanishes, so a transposed axis stays
  invisible.

- and the sidecar now **reaches the backend that runs the model** on the Inkling route: `strata-inkling` keeps the
  checked tensors of the container and hands them over between `make_default_backend()` and `init()`
  ([`engine/src/inkling2/ink_main.cpp`](engine/src/inkling2/ink_main.cpp) 1590-1607), through free functions over
  `InkBackend` recognised by `backend_name()`, so the ABI of [`ink_backend.h`](engine/src/inkling2/ink_backend.h) does
  not move and no other engine's backend is touched. Measured 2026-12-15: the new
  [`ink_photon_sidecar_handover_test`](engine/tests/core/ink_photon_sidecar_handover_test.cpp) passes (0 failed) and
  the CPU and CUDA trees both build.
- and the container's own `base.gguf` header can be read **without the download**:
  [`tools/photon_probe.py`](tools/photon_probe.py) walks a member's GGUF header over HTTP range requests and reports
  the metadata keys and the tensor names, types and shapes. Run against the Kiyo1130 container on 2026-12-15 it read
  62 metadata keys and 744 tensor infos of a 17 629 760 704-byte `base.gguf` in about fifteen seconds and one
  windowed request per 16 MiB (`inkling2_loop.context_length` 1 048 576, `attention.head_count` 24 x int32,
  `rope.dimension_count` 0, 518 F32 + 154 Q8_0 + 40 NVFP4 + 32 BF16 tensors). The tables are
  [docs/photon-investigation.md](docs/photon-investigation.md) §3.7.

**Not done**: Phases B and later — hierarchical prefill, the top-down decoder, the generation loop and the server
wiring — in every program. The on-card `--photon off` identity test is planned for once the hierarchy runs. What is
in, on the Inkling route: the shared arithmetic matching the reference (`868dc1bcf`), the one adapter path with its
CPU call site (`c7315c4c8`), the explicit numbered refusals and the engine-width / sidecar-`width` comparison beside
the report block (`a4ac939a6`), the same call site on the card (`62d9bb8bb`, built, **not run on a GPU**), and the
hand-over above. **What is *not* in is the other half of the same fact, and it is the one that shows in the tokens:**
the hierarchy's output reaches nothing. `hiergen()` produces a `prefix`-long context (`out.ctx`, 16 values on the
Inkling sidecar) and it is a local of the call — `HiergenOut` has no owner anywhere — while the logits of every step
are computed from the engine's own embedding rows alone, so a run `--photon` on and a run `--photon off` today
produce the same text. `photon_hierarchy_applied()` is `false`
([`photon_sidecar.hpp`](engine/include/strata/photon/photon_sidecar.hpp) 64), and turning it is seven items of work,
listed with their state in [docs/photon-investigation.md](docs/photon-investigation.md) §3.6. The runs that need a free
card, a download or port 11072 stopped are written item by item in
[docs/photon-manual-verification.md](docs/photon-manual-verification.md).

**What a run says at start-up.** While the hierarchy is not in, a PHOTON run ends its start-up report with one line,
written by `photon_start_line()` in [`engine/src/photon/photon_sidecar.cpp`](engine/src/photon/photon_sidecar.cpp) and
printed by all three programs:

```
PHOTON: sidecar loaded; hierarchy NOT applied yet (decoding runs as a plain GGUF) - chunk 64 prefix 4, sidecar width
32 rank 16 (trained weights)
```

so nobody reads `--photon <file>` as a claim that the hierarchy ran. From the commit where it runs,
`photon_hierarchy_applied()` (in [`engine/include/strata/photon/photon_sidecar.hpp`](engine/include/strata/photon/photon_sidecar.hpp))
turns and the same line becomes `PHOTON: on / chunk 64 / sidecar width 32 rank 16 (trained weights)` — the switch and
the text live in one place, and the sentence is checked by `photon_sidecar_test`. A container without a sidecar member
has no geometry to report and says so instead.

**What counts as done** is the condition list A-E of
[`docs/photon-acceptance.md`](docs/photon-acceptance.md), measured against the Inkling route: the container reaches a
running server, `--photon off` leaves the greedy token list untouched, the hierarchy matches
[`photon_hiergen_ref.py`](engine/tests/photon/photon_hiergen_ref.py) within rel_l2 ≤ 1e-5 / max_abs ≤ 1e-4 in three
sidecar cases, the configuration fits in 24 GB with the unsupported combinations ending in explicit numbered errors,
and the real model's quality and speed are written down at 8K / 32K / 64K / 128K — a poor result is a measurement, not
a stop.

**How big the last of those runs is, counted.** Condition E is **eight cells** — the four context lengths x the two
switches — with **one model load of the 16.42 GiB `base.gguf` per cell**, and **`8 x (4 + N + M)` runs** inside them:
one decode figure and one prefill figure per cell, `N` document Q&A prompts and `M` needle depths, both sets the
owner's. One document and one needle, the floor, is **48 runs over 8 loads**. The whole of section 2 of the manual is
**19 model loads** and that many runs; **not one of them has been timed on this PC**, so the manual's table counts
work and claims no clock, and the per-run figure of condition E reads **"not measured"** until a cell is run
([`docs/photon-manual-verification.md`](docs/photon-manual-verification.md) 2 and 2.6).

**The order this work is going in** (the owner's): (1) `setup.py` reads a `.photon`, downloads it, checks each
member's SHA-256, saves the members and records the sidecar's path — **done** on the command line
(`--model <a PHOTON container>` or the model question; no menu entry of its own, and no PHOTON run has been started on this PC: nothing below §3.5.4
of the plan has a card to run on); (2) the shared hierarchy arithmetic in [`engine/src/photon/`](engine/src/photon),
matching the reference in the three cases above — **done**:
[`photon_hiergen.cpp`](engine/src/photon/photon_hiergen.cpp) agrees with
[`photon_hiergen_ref.py`](engine/tests/photon/photon_hiergen_ref.py) inside both tolerances
(`photon_hiergen_test: 0 failed, 0 skipped` on the Qwen4 shape, the Inkling shape, the real Inkling sidecar and a
48-token prompt whose last chunk is short, [`photon_hiergen_test.cpp`](engine/tests/photon/photon_hiergen_test.cpp));
(3) the CUDA hierarchy on the Inkling route — the prefill chunking,
the top-down decoder and the per-chunk KV, with the geometry read from the sidecar, and the explicit errors for MTP,
`--drafter`, `--expert-cache`, `--parallel` and `--kv-streaming` — **the next step**; (4) only then PHOTON turned on by
itself, in the commit where the hierarchy runs and the two checks pass. The automatic activation is deliberately last,
and it is reading (a) — the run config carries `--photon <container>` and the person never types the flag: with the
report path alone, `--photon on|<file>` would print that PHOTON is on while doing nothing.

**Quality is unverified.** Nothing has been measured against the plain path yet, because no PHOTON run has been made
on a card. For the models this repository can see, the sidecars are: the Inkling-2-Mini one **trained** (§2.6, nine
tensors, none of them all zero), and for Qwen4-35B-A3B none at all — the sidecar of
[NDTNHT4/Qwen4-35B-A3B-FP8-Abliterated-IQ4_XS-PHOTON](https://huggingface.co/NDTNHT4/Qwen4-35B-A3B-FP8-Abliterated-IQ4_XS-PHOTON)
was measured here and its five projections are **all zero** with the gate all one, an identity path that cannot show
a quality difference, so that model cannot be used for verification
([docs/photon-investigation.md](docs/photon-investigation.md) §2.3).

**One caution from outside**: [photon-scout](https://github.com/kr4ckhe4d/photon-scout), on an AMD R9700, reports a
bolted-on PHOTON at 0.99x - 1.08x of the plain path below 64K context, 1.42x at 128K, and document Q&A dropping from
10/10 to 5/10. **Their hardware, their measurement**, not this repository's — and a reason for the decision gate of
the plan: it measures quality (document Q&A, needle-in-a-haystack) once Phase B is done and **stops before Phase C**
if HierGen is clearly worse
([docs/photon-investigation.md](docs/photon-investigation.md) §3.1), rather than measuring speed.

The point of the section is that PHOTON is being attempted without tying it to one model, on a 3090-generation card,
with the plan, the measurements and the open questions written down rather than implied. The next hands are welcome.

### How to help

- **Phases B and up** — the CUDA kernels for the hierarchy. Step B0's reference implementation and its generated
  expected data are the passing criterion, so a kernel change is checked against numbers, not against a look.
- **A second PHOTON model** — another container with a **trained** sidecar (any base model) is what would show
  whether the adapters hold up outside Inkling-2-Mini; a Qwen4 one would also unlock the quality gate there.
- **A calibrated hierarchy sidecar for Qwen4-35B-A3B** — an offer of one, or a write-up of how to build it, is the
  single thing that unlocks the quality gate.
- **A review of the hook design** — the `qwen4exp` path of `generate.cpp`
  ([docs/photon-investigation.md](docs/photon-investigation.md) §3.4: prefill chunking, session state, KV, the two
  decode loops) and the Inkling-2-Mini engine `strata-inkling` (§3.5: its parser, `forward_batch`, the per-slot KV
  and ShortConv state), both read from the code and not from each other.
- **Where to read**: [docs/photon-investigation.md](docs/photon-investigation.md) (the plan, the measured sidecar,
  what is verified) and [docs/photon-references.md](docs/photon-references.md) (every source, its licence, and
  whether any code was taken over).

---

## Setup

### Windows

Requirements: Windows 10/11 x64, an NVIDIA or AMD GPU and driver, MSVC (Build Tools 2022),
CMake + Ninja, Python 3.10+. `START-HERE.bat` installs the Python venv and the engine for you on the
first run.

1. **Clone repository** — to step 2

   or build it from source (CUDA 13.3 + the system MSVC, `q4_lite` geometry, sm_86):

   ```bat
   cmake -S engine -B engine/build-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release ^
     -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite ^
     -DCMAKE_CUDA_ARCHITECTURES=86 ^
     -DCMAKE_CUDA_COMPILER="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\nvcc.exe" ^
     -DCMAKE_CUDA_HOST_COMPILER=cl.exe ^
     -DSTRATA_BUILD_HY4_FLASH=OFF
   cmake --build engine/build-q4 --target strata -j
   ```

   Use **CUDA 13.3 + the system MSVC** (not the bundled `msvc2022/cuda` toolchain): CUDA 13.3's MSVC is
   19.44/19.5x and matches the system headers; the bundled 19.3x-era `nvcc` rejects them. The configure
   line names `strata` (the GGUF engine, the one `terminal/strata.exe` is); `STRATA_WITH_LOOP` is on by
   default for the `q4_lite` geometry, so the Loop path (`--loop on`, `STRATA_LOOP_PREFILL_SINGLE`) is in
   the binary.

2. **Install / serve a model** — the setup installs and starts the model in one run. Interactively:

   ```bat
   START-HERE.bat
   ```

   The first run asks which model to install (the Qwen3.8-Flash-Next family and its fine-tunes,
   Qwen3.6-35B-A3B, Qwen4-35B-A3B, Hy4-Flash, Inkling-2-Mini, Ling-3.2-Air), downloads it (tens of GB),
   asks for the data folder and starts the server. Non-interactive, with any `--model` you like:

   ```bat
   START-HERE.bat --family qwen4-35b-a3b --model UD-Q4_K_XL --yes
   ```

3. **Run the server** — after the install, every later run of `START-HERE.bat` starts the installed
   model again (several installed: it lists them and asks). The server starts in that window and
   prints its address, the API endpoints and the chat page address.

4. **API**: the endpoints are printed on start (default `http://127.0.0.1:8080/v1`); the chat page is
   on `/`. The model id and the API key are whatever the install wrote into the run config.

#### An external Hugging Face repository as `--model`

`--model` also accepts a Hugging Face repository — a page URL or `hf:owner/repo`, optionally with a
`#variant` suffix — and downloads that repository's files into an ordinary install (`--family` is
optional: a repository address selects the Qwen4-35B-A3B install on its own):

```bat
START-HERE.bat --model https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF --yes
START-HERE.bat --model hf:oracomputing/Qwen4-35B-A3B-Ora-GGUF#Qwen4-35B-A3B-Ora-3.5bpw --yes
```

An interactive setup offers the same thing: the model menu has a Hugging Face URL entry, and the
question asks for a page URL or `hf:owner/repo` (with `#variant` to pick one of the repository's
builds). The repository is verified header-only (no download during verification): its `.gguf` files
are grouped into shard 1 / shard 2 / picture-reader roles, the smallest non-mmproj variant is picked
(the choice is announced; `#<variant>` names another), and a repository without Qwen4-35B-A3B GGUF
files is refused with one sentence. `--inspect <page URL> [variant]` reads the same listing without
installing anything. The install's run config, log and start script are named by the repository's
file-safe key (`qwen4_family.external_key`), never by the `owner/repo` string — a `/` in a file name
is a folder, and the model would be invisible to its own start.

### `START-HERE.bat` arguments

`START-HERE.bat` (and `setup.sh` on Linux) is a thin wrapper: it installs Python for your user account if
it is missing, creates `terminal/.venv` on the first run, and passes every argument straight to
`setup.py`. With one model installed it starts that model without a question; with two or more it lists
them and asks which one (`install another model` reopens setup). The full option list is
`setup.py --help`; the ones worth knowing:

| Argument | What it does |
|---|---|
| `--yes` | Take the recommended answers, ask nothing (recommended). |
| `--setup` | Install another model or change settings, even when one is installed. |
| `--no-start` | Install only, do not start the model. |
| `--bench [NAME]` | Run one of the adopted model benchmarks ([UkisAI/Benchmark_configs](https://github.com/UkisAI/Benchmark_configs)): `aime_2024`, `aime_2025`, `ceval`, `erqa`, `gpqa`, `hmmt`, `ifbench`, `lcb`, `mmlu_pro`. Without `NAME` it lists them and asks. |
| `--bench-flag "FLAGS"` | With `--bench`: an argument the benchmark script takes, e.g. `--bench-flag "--limit 2"` (a smoke test) or `"--seeds 0"`. |
| `--bench-list` / `--bench-compare` | List the adopted benchmarks and the kept runs / print the kept runs' scores side by side. |
| `--update` | Update the installed engine, Python packages and model. |
| `--rollback-engine` | Put back the engine an update replaced (kept on disk). |
| `--build` | Compile the engine from source (`engine/`) for this GPU. |
| `--check` | Only check this PC (GPU, driver, RAM, disk) and exit. |
| `--calibrate` | Tune the engine's settings for this PC (~15–30 min). |
| `--family <name>` | Which model family: `qwen4-35b-a3b`, `qwen`, `swift`, `coder`, `unsloth`, `gyro`, `nvfp4`, `qwen36`, `ornith`, `hy4-flash`, `inkling-2-mini`, `ling-3.2-air`. |
| `--model <name>` | Which size, or an external repository: `UD-Q8_K_XL`, `Compact`/`Balanced`/`Ultra`, `UD-Q4_K_XL`, …, or `hf:<owner>/<repo>[#variant]` / a Hugging Face page URL (the last two select the Qwen4-35B-A3B install on their own; `--family` is optional with them). |
| `--context CONTEXT` | Context length: `8192`, `32768`, `65536`, `262144`, `524288`, `1048576` (the trained `262144` and below; past it the setup adds a yarn factor, at least 1). |
| `--kv <type>` | KV-cache type: `int8`, `q4_0`, `k8v4`, `fp16`, `fp8`, `k8v8`. |
| `--rope-scaling <mode>` | `none`, `linear`, `yarn` (+ `--rope-scale F`; past the trained `262144` the factor is the final context over `262144`, at least 1 — an explicit `none` is refused for such a context). |
| `--vision <mode>` | Picture reading: `yes`, `no`, `none`, `gpu`, `cpu` (`--vision-tokens N` caps the image tokens, default 1024). |
| `--experimental-speed-projection on\|off\|GGUF` | The engine's experimental speed projection (off by default). |
| `--port <n>` | The server's port (default: the one the install was made with). |
| `--host <addr>` / `--api-key <key>` | Listen beyond this PC (`--host 0.0.0.0`, or `--host ::` for IPv6); clients must send the key (several keys, comma-separated). |
| `--browser` / `--no-browser` | Open (or never open) the chat page when the model is ready. |
| `--gpu <n>` / `--gpus <list>` | Which GPU(s) to use, numbered as `nvidia-smi` numbers them (AMD: as `rocm-smi` numbers them). |
| `--gpu-roles <list>` | A role for each GPU: `main`, `helper` or `off` (e.g. `main,helper`). |
| `--layer-split <cut>` | With `--gpus`: where each later GPU's layers start. |
| `--data-dir <dir>` / `--move-data` | Where the model files go (~70–120 GB); `--move-data` moves what is already there. |
| `--models-dir <dir>` | Where an installed model's files live. |
| `--gguf-dir <dir>` | Use GGUF files you already have (with `--gguf-file ROLE=PATH` for a file of yours). |
| `--custom-label <name>` | With `--gguf-dir`: your own model files (a fine-tune, a merge). |
| `--source` / `--set-source` | Download source: `auto`, `huggingface`, `modelscope`. |
| `--inspect <source> [variant]` | Read a repository's listing without installing anything. |
| `--delete-model [MODEL]` | Take one installed model off this PC: the files setup downloaded and prepared for it (tens of GB) and its run settings. Without `MODEL` it lists what is installed and asks. The run shows its plan first, and the answer's default is NO — `--delete-model NAME --yes` is the one way to say it up front. A file another installed model uses stays (shard 2 and the picture reader are one file for every quant), and nothing is deleted while a model is serving. |
| `--keep-files` | With `--delete-model`: the model's run settings only, its files stay. |
| `--prebuilt <url-or-dir>` | Where the ready-made engine is, if the download should not be used. |
| `--cuda <version>` | NVIDIA: the CUDA toolkit of this model's engine: `12`, `13`, `auto` (default). |
| `--output jsonl` | Machine-readable setup output (use with `--yes --no-start`). |
| `--draft-vocab <lang>` | The drafter's vocabulary language: `cjk`, `en`, `cyrillic`, `fr`, `latin`, `arabic`. |
| `--low-ram <mode>` | `auto`, `on`, `off`, `resident`, `mmap` (UD-Q4_K_XL / UD-IQ4_XS experts in RAM). |
| `--resident-budget-gib N` | UD-Q4_K_XL's or UD-IQ4_XS's experts held in RAM. |
| `--tier <auto\|A\|B\|C>` | Ling-3.2-Air only: where its experts go. |
| `--vram-budget-gib N` / `--ram-budget-gib N` | Ling-3.2-Air only: cap the card / RAM the engine holds. |
| `--expert-skip <off\|medium>` | Ling-3.2-Air only: `medium` = faster, slightly less exact. |
| `--turbo-ssd` | Ling-3.2-Air only: faster, may change answers. |
| `--cpu-coexec N` | Ling-3.2-Air only: N CPU threads work on experts not on the card. |
| `--thinking on\|off` | Qwen4-35B-A3B / Ling-3.2-Air: think before answering (`on` = `--effort high`). |
| `--loop on\|off` | Qwen4-35B-A3B: Loop (2 steps) — slower, higher quality with less thinking. An interactive setup asks for it. |
| `--uncensored on\|off` | Qwen4-35B-A3B: remove the model's refusals while it runs — a 0.3 MB control vector the engine reads, nothing is edited in the model. Off by default; an interactive setup asks, `--yes` keeps an earlier answer. |
| `--effort <level>` | Qwen4-35B-A3B: how much it thinks (`off`, `low`, `high`, `xhigh`; default `high`). |
| `--ple q4\|q8` | Qwen4-35B-A3B: the PLE table to download and use (default `q4`, or `q8` = Q8_0, 21.8 GB, when the RAM holds it). |
| `--vram-reserve-mib N` | VRAM in MiB the engine leaves free for other programs (default 700). |
| `--peer-reserve-mib N` | Qwen3.6-35B-A3B on two GPUs: VRAM the second-card expert tier leaves free there (default 600). |
| `--mtp <on\|off\|auto>` | The draft layer (MTP): `off` frees ~1 GB of VRAM for the expert cache. |
| `--drafter <name>` | Which drafter: `mtp` (default), `dflash2`, `dfly2`, `dspark`, `off`. |
| `--parallel N` | Up to n requests decode together (batch slots, opt-in). |
| `--replicas N` | Several GPUs: run n independent engines, each on its own equal group of the chosen cards. |
| `--replica-profile` | Two or more GPUs, Qwen3.8 IQ3_S/IQ3_XXS/Q2_0: one engine per card behind the server, experts shared in RAM, batch switches on (~1.8x throughput at 8–16 requests on 4 Radeon AI PRO R9700). |
| `--kv-streaming <auto\|on\|off>` | From a 64K context: keep the KV cache in RAM and only the attention window in VRAM. |
| `--backend <name>` | `cuda` (NVIDIA), `hip` (AMD), `sycl` (Intel Arc, experimental). |

### Model benchmarks (`START-HERE.bat --bench`)

The accuracy benchmarks are **not kept in this repository**: they come from
**[UkisAI/Benchmark_configs](https://github.com/UkisAI/Benchmark_configs)** (one script per benchmark, the official
prompts and graders, the sampling profile every published number uses). `--bench` fetches that repository into
`<data folder>/benchmark/configs` once per data folder, at the pinned commit
(`b17d9b9f18c26b6c149471283021c42380dbbf1c`, adopted 2026-12-12), and installs the packages the benchmark scripts
import from [`terminal/requirements-benchmark.txt`](terminal/requirements-benchmark.txt).

```bat
START-HERE.bat --bench gpqa                        % the model that is installed, GPQA Diamond
START-HERE.bat --bench lcb --bench-flag "--limit 2" --bench-flag "--seeds 0"   % a smoke test
START-HERE.bat --bench-list                        % the benchmarks and the runs kept so far
START-HERE.bat --bench-compare                     % every kept run's score, side by side
```

What one run does: the model's own server is started with its run config (or a server already serving at the
config's port is used), the benchmark script runs against `--api-base`, the server is stopped again, and the
answers and the score are filed under `<data folder>/benchmark/runs/<benchmark>/<model>/<UTC time>/` — `raw/`
(one JSON per answer, resumable), `status.json`, `score_<benchmark>.json` and `run.json`, which records the model,
the flags and the Benchmark_configs commit the run used. Every run is a folder of its own, so running the same
benchmark for another model puts its results beside it and `--bench-compare` lists them; the tool also runs
standalone (`terminal/tools/strata_bench_repo.py --bench NAME --url http://127.0.0.1:8080`).

The speed check of this checkout (`tools/BENCH.bat`, `tools/bench.sh`, ~10 minutes) is separate and unchanged;
setup no longer offers it after an install.

### Swap the model after the first install

You do not have to start over. A model swap is: **install the new model (it lands in the same data
folder), then start its server** — `START-HERE.bat --setup` (the new `--model`, `--yes` if you want no
questions) installs it, and the next plain `START-HERE.bat` starts it; the previous install's files
are kept, and `START-HERE.bat --delete-model` takes an old model off the disk.

```bat
START-HERE.bat --setup --model UD-Q8_K_XL --yes
```

Any other `--model` value works here too: another pinned quant, or a Hugging Face repository
(previous section). Stop the old server before starting the new one — one server at a time on a 24 GB
card, the port and the weights collide otherwise.

### Linux (source checkout)

Same layout, POSIX tools (`./setup.sh` is the wrapper):

```sh
# install + serve (the engine is downloaded for your card, or built with --build)
./setup.sh --family qwen4-35b-a3b --model UD-Q4_K_XL --yes
```

(Upstream's installer — `curl … install.sh | sh`, `strata launch` — is documented in
[README_org.md](README_org.md) and `docs/AI_SETUP.md`.)

### Mac

Not the target of this checkout (the Metal engine path is `install_qwen4_metal`, `.strata` tiers only).
See `docs/MAC.md`.

---

## Notices

- **Nothing is pre-installed**: a fresh clone has no model, no run config and no data folder. The first
  `START-HERE.bat` run asks which model to install and downloads it.
- **One server at a time on a 24 GB card**: each instance takes several GiB of VRAM base plus the expert
  cache. Stop the old one before starting a new server (the port and the weights collide otherwise).
- **Run config**: the setup writes `terminal/strata-<model>.json` (git-ignored, `/terminal/strata-*.json`)
  and a start script `terminal/run-<model>.bat` / `.sh` beside it. The config's `model_name` is
  functional, not cosmetic — keep it a known build id.
- **Models are installed outside git** in the data folder the setup asks for (the GGUF shards, packs, PLE
  table, expert profile, vision mmproj, Loop adapter) and referenced by absolute paths in the run config.
- **`nvidia-smi` per-process memory is `[N/A]`** on some drivers: only totals are usable.
- **Engine build**: `terminal/strata.exe` is the `q4_lite` / sm_86 build with `STRATA_WITH_LOOP` on, built
  with CUDA 13.3 + the system MSVC and `STRATA_BUILD_HY4_FLASH=OFF` (the HY4-Flash GGUF CUDA engine's CCCL
  headers fail MSVC's traditional preprocessor). It has not been run through `python tools/check`.
- **Model-quality benchmarks** (`terminal/tools/`, kept out of the fast checks): the adopted accuracy benchmarks
  run through `START-HERE.bat --bench` (`terminal/tools/strata_bench_repo.py`, scripts from
  [UkisAI/Benchmark_configs](https://github.com/UkisAI/Benchmark_configs), kept in the data folder) and the
  recovered-model scripts - `bench_recovered_speed.py` (prefill/decode tok/s against a running server),
  `bench_recovered_repo_eval.py` and `bench_recovered_repo_eval2.py` (repo-understanding, TypeScript and
  engine-C++ evals with rubric scoring) and `bench_recovered_check_ts.js` (the TypeScript answer of the
  second eval, runnable with `node`). They print their own numbers; run them against a serving model.
- **Project state**: the maintainers keep a shared handoff note for the assistants working here, in their
  own local workspace; it is not part of the repository, and nothing in it is needed to build or run a clone.
- **PHOTON support is experimental and off by default**: nothing changes unless `--photon` is used. That is checked
  structurally — the flag is parsed into one option and only a report block reads it, so `off` reaches the code that
  was there before — and the on-card identity run is still open (see
  [docs/photon-investigation.md](docs/photon-investigation.md) §3.2), so read it as "by construction", not as a
  measured equality.

---

## Credits

- **Upstream engine:** [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT)
- **PHOTON / HierGen:** the paper ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687), Yuma Ichikawa, Naoya Takagi,
  Takumi Nakagawa, Yuzi Kanazawa, Akira Sakai — the listing shows no affiliation, and Yuma Ichikawa is the Fujitsu
  researcher named in PHOTON Rebuilt's own README; the arXiv listing shows **CC BY-NC-ND 4.0**),
  [Fujitsu's description](https://global.fujitsu/en-global/technology/research/article/topics/202606-photon-architecture),
  the reference implementation
  [kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver)
  (non-commercial licence) and the sidecar sample
  [NDTNHT4/Qwen4-35B-A3B-FP8-Abliterated-IQ4_XS-PHOTON](https://huggingface.co/NDTNHT4/Qwen4-35B-A3B-FP8-Abliterated-IQ4_XS-PHOTON);
  every source, what was read from it and the licence note in
  [docs/photon-references.md](docs/photon-references.md)
- **Benchmark scripts:** [UkisAI/Benchmark_configs](https://github.com/UkisAI/Benchmark_configs) (fetched at
  `b17d9b9f18c26b6c149471283021c42380dbbf1c`, 2026-12-12; not vendored — kept in the data folder)
- **Models:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [ISTA-DASLab](https://huggingface.co/ISTA-DASLab), [Unsloth](https://huggingface.co/unsloth)
- **Fork history, benchmarks, branches:** [README_org.md](README_org.md)
