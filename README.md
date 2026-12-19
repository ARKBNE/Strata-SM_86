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

## PHOTON (experimental)

**PHOTON** — *Parallel Hierarchical Operation for TOp-down Networks*
([arXiv:2512.20687](https://arxiv.org/abs/2512.20687), Yuma Ichikawa and others, of Fujitsu's Artificial
Intelligence Research Institute — the arXiv listing names no affiliation; that one is from
[docs/photon-references.md](docs/photon-references.md) §1) — is a hierarchical autoregressive model: a bottom-up
encoder compresses tokens into low-rate latent streams, lightweight top-down decoders reconstruct the fine-grained
token representations, and generation updates only the coarsest stream. That description is the paper's abstract.

What this fork runs is **not the paper's model but the PHOTON Rebuilt format**: HierGen inference from a hierarchy
*sidecar* bolted onto an already trained GGUF model, both shipped in one `.photon` container
([`docs/photon-references.md`](docs/photon-references.md) §2). The engine follows the runtime of
[kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver):
two sessions over one model — a **coarse** session reads one summary row per archived 512-token chunk, and a
**local** session is rebuilt at every chunk switch from the sidecar's 16 parent rows plus the tokens still in flight.
Tokens are sampled from the local session.

### The model

The one PHOTON model this tree runs is **Inkling-2-Mini PHOTON** —
[Kiyo1130/Inkling2-mini-unlock-PHOTON](https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON), one
17.6 GB container (the Inkling-2-Mini `base.gguf` and a trained HierGen sidecar). It is a numbered entry of the setup
menu (see [Setup](#inkling-2-mini-photon)). No trained sidecar has been found for Qwen4-35B-A3B
([docs/photon-investigation.md](docs/photon-investigation.md) §2.3), so the Qwen4 route reads a container but runs
the plain path.

### What the local session keeps as original tokens

The reference keeps only a little of the prompt as text (a 768-token tool declaration, a 192-token request, the
newest call). That is enough for a short chat, and too little for an agent client such as Roo Code: its first
request is about 22 000 tokens (an 8 881-token tool declaration, the user's request inside a 2 700-token message of
environment details), and every tool round adds a call, a result and another short message. With the reference's
budgets the model saw no tool names, then no request, then no earlier rounds. So the local session keeps, as
original tokens, in this order:

| What | Up to | Why |
|---|---|---|
| the tool declaration (`<|message_system|>tool_declare`) | 16 384 tokens, whole or not at all | the model calls only tools it can read |
| the 16 parent rows of the coarse session | — | the summary of everything archived |
| the request: the newest user message of 512+ tokens | 4 096 tokens, whole | Roo's short per-round messages are not the request |
| the work since the request (calls, results, the client's messages) | the newest 8 192 tokens | the model sees what it already ran |
| PromptRecall (no tool declaration only) | 32 tokens per window | lines of an archived prompt that match the question |

The constants are `PhotonSession::kToolDeclMax` ([`ink_photon_session.h`](engine/src/inkling2/ink_photon_session.h))
and `kUserTurnMax`, `kRequestMin`, `kRecentMax`, `kToolResultMax`
([`ink_photon_recall.h`](engine/src/inkling2/ink_photon_recall.h)); their checks are in
[`ink_photon_recall_test`](engine/tests/core/ink_photon_recall_test.cpp). A long agent task therefore keeps a local
session of about 20 000 positions, and the speed gain over the plain path is smaller than on a long document.

### What was checked, and on what

**Run on real hardware, not simulated**: every PHOTON commit below was built and tested on an actual RTX 3090
(sm_86) on 2026-12-18 — CPU and CUDA builds, the CPU test suite, and a live `strata-inkling` server on port 11072 —
before being committed. Five commits fixed real failures a card run turned up (a tool declaration cut mid-schema, a
lost request, a lost tool history), each confirmed fixed on the same card before the next one started.

- a 5 170-token prompt with a code at its start: answered correctly (the plain path too); a two-chunk recall of the
  code's line, read in 0.5 s instead of 4.1 s;
- Roo Code (Zoo) with PHOTON on: summarised a task file correctly; built a 10-row table of `terminal/tools`
  in 7 requests with no loop (the sizes match the disk); edited, built, tested and committed one file; then, in a
  second check, built the engine twice, ran its CPU tests, placed the binary, wrote its own notes and pushed to
  `origin/main` — the whole chain with no loop and no lost step.

**Not measured yet**: quality against the plain path on long documents, speed on a full agent task, any card other
than the RTX 3090, and any backend other than CUDA. The CPU checks are `ink_photon_session_test`,
`ink_photon_serve_test` and `ink_photon_recall_test`; the container reader's are
[`test_photon_container.py`](terminal/tests/terminal/test_photon_container.py).

### Turning it on and off

The run config's `"photon"` key (`"auto"` for an installed container) hands the container to the engine, and
`"env": {"STRATA_PHOTON_HIERARCHY": "1"}` turns on the two-session path. A PHOTON install writes both; a person
writes neither. To run the same container on the plain path, set `"STRATA_PHOTON_HIERARCHY": "0"` — a setup run
again keeps that `0`. With the switch on, the start-up log says
`PHOTON hierarchy: ON (experimental, STRATA_PHOTON_HIERARCHY=1)` and, per request,
`PHOTON slot 0: prefill N tokens -> coarse R rows, tools T + turn U token(s), ...`; when a PHOTON chat goes wrong,
read `T` and `U` first. Costs to know: the switch allocates a second slot per conversation (about 1.2 GB less free
VRAM on a 24 GB card), and prefix reuse, checkpoints, parking and drafting are off for PHOTON requests.

The older adapter path (`rebuild()` / `inject_rows()` in `ink_photon_adapter.h`, `photon_hierarchy_applied()`) is
still in the tree and unused by the two-session path; it is to be removed. Its plan and measurements remain in
[docs/photon-investigation.md](docs/photon-investigation.md), [docs/photon-acceptance.md](docs/photon-acceptance.md)
and [docs/photon-manual-verification.md](docs/photon-manual-verification.md).

**One caution from outside**: [photon-scout](https://github.com/kr4ckhe4d/photon-scout), on an AMD R9700, reports a
bolted-on PHOTON at 0.99x - 1.08x of the plain path below 64K context and 1.42x at 128K, with document Q&A dropping
from 10/10 to 5/10 — their hardware and their measurement, not this repository's.

### How to help

- **A second PHOTON model** — another container with a **trained** sidecar (any base model), or one for
  Qwen4-35B-A3B, would show whether the two-session path holds up outside Inkling-2-Mini.
- **Measurements** — document Q&A and needle-in-a-haystack at 8K / 32K / 64K / 128K, PHOTON on and off, on any card;
  the condition list is [docs/photon-acceptance.md](docs/photon-acceptance.md).
- **Where to read**: [docs/photon-references.md](docs/photon-references.md) (every source, its licence, and whether
  any code was taken over) and the header comments of
  [`ink_photon_session.h`](engine/src/inkling2/ink_photon_session.h) and
  [`ink_photon_recall.h`](engine/src/inkling2/ink_photon_recall.h).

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
   Qwen3.6-35B-A3B, Qwen4-35B-A3B, Hy4-Flash, Inkling-2-Mini, Ling-3.2-Air, Muse-Glimmer-1.5-30B),
   downloads it (tens of GB), asks for the data folder and starts the server. Non-interactive, with any
   `--model` you like:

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

#### Muse Glimmer 1.5 30B

The model menu also lists **Muse Glimmer 1.5 30B** — Meta's dense 30B model
([`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), one
14.6 GiB file in this build), on an NVIDIA card. It has an engine path of its own
([`engine/src/museglimmer/`](engine/src/museglimmer): the dense GQA 32:2, four-norm geometry — interleaved RoPE
5e5, `[1,1,1,0]` sliding-window schedule, per-tensor Q4_K types, soft-capped logits), built as a separate
program (`strata-muse-glimmer`, the `strata-ling32` pattern) and installed by
[`terminal/setup.py`](terminal/setup.py) with `--family muse`:

```bat
START-HERE.bat --family muse --model INT4-Q4_K --yes
```

The text model runs on that one file this phase: the picture encoder (mmproj) and the DFlash-2 drafter sidecar
are not wired in yet, and no full decode run has been made on real hardware — the engine is built and its
metadata reader is checked against the real file, the geometry against Meta's reference model
(`pytorch/executorch`, `examples/models/muse-glimmer/model/model.py`).

#### Inkling-2-Mini PHOTON

The model menu (`START-HERE.bat`, or `START-HERE.bat --setup` after a first install) lists
**Inkling-2-Mini PHOTON** as a numbered entry after the families, on an NVIDIA card. Choosing it installs
[Kiyo1130/Inkling2-mini-unlock-PHOTON](https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON): the
container's file list and its `SHA256SUMS` are read, the 17.6 GB container is downloaded and checked, its
`base.gguf` and sidecar are taken out into the model folder, and the run config is written with the PHOTON switches
of [Turning it on and off](#turning-it-on-and-off). Nothing in the config is edited by hand. The same install from
the command line, or from a pasted address at the model question:

```bat
START-HERE.bat --model https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON
```

`--model` takes the repository page, a file's `blob/` or `resolve/` address, `hf:owner/repo[#path]` or a `.photon` on
the disk. The two-session path needs a `strata-inkling` built from this tree (branch `photon-redesign` until it is
merged); an engine without it ignores the switch and runs the container's `base.gguf` on the plain path.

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
- **PHOTON is experimental**: it runs only for an installed PHOTON container with `STRATA_PHOTON_HIERARCHY=1`
  in its run config; every other model, and a container with the switch at `0`, takes the plain path. Its
  quality against the plain path is not measured (see [PHOTON](#photon-experimental)).

---

## Engramer-based repo memory (optional)

`engram_build.bat` / `engram_build.sh` build an Engramer suffix-to-logit memory for one local
git repository: they extract facts from its README, CHANGELOG and recent git history (and,
when asked, this machine's CPU/RAM/GPU spec), paraphrase them into question+answer training
documents, and fit them with the `engramer` Python package into one `.safetensors` file plus
a `facts.txt` manifest for review — the file the engine's `--engram` flag reads.

```bat
engram_build.bat C:\path\to\komga-Lite
./engram_build.sh C:/path/to/komga-Lite
```

The output lands in `tools/engram/data/<repo-slug>/`; point a Strata run at it with
`--engram tools/engram/data/<repo-slug>/engramer.safetensors`.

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
