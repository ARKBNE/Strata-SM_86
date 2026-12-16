# PHOTON, verified by hand (Strata-SM_86)

What [`docs/photon-acceptance.md`](photon-acceptance.md) asks for and what needs a **free graphics card**, a
**download** or the **server on port 11072 stopped** is written here, item by item. Every item has the same eight
parts: what it is for, what to check first, how to stop the server (its PID is **read every time, never written into
this page** - 2.0), the command, the output that is expected and the criterion, how to paste the answer back, how to
undo it and how to roll back when it fails.

**The two lists at a glance.** Section 1 is four items (1.1-1.4) and needs a build tree only - no card, no download,
no stop; all four together are `tools\photon-acceptance.bat`, one command. Section 2 is seven items (2.0-2.6), each of
them a stop of 11072: 2.0 is the stop itself, 2.1-2.6 are what the card is bought for. Section 2's item table is at
the head of that section with the disk figure and, where a minutes column used to be, **the number of model loads and
of runs each item is made of** - counts, because the durations below are two and the rest are not. The questions this
page cannot answer are under "Questions for owner" at the end.

**The items that have a measurement on this PC.** Two runs of 2026-12-16, on two different PCs, and one run this page
did itself. The owner's, on his card with 11072 stopped: 2.1's install and the start of the served model, and 2.2's
two greedy runs - the same 32 tokens out of `--photon off` and of `--photon <container>`, which is condition B. This
page's own, on the editing PC with the card at 802 MiB free: 2.3 in the CUDA configure (`0 failed, 0 skipped`, from a
folder the generator wrote), and 2.2's second half over the CPU build (`--bench`, exit 0 both ways). The load times
70.20 s and 13.79 s and the `2.29 MiB` start-up line are the owner's; the `[bench]` figures are the CPU build's.

Everything else of section 2 is **counts and not durations**: 2.5 has a rule and a start-up line but no 24 GB fit, and
2.6 has eight cells, a command and no figure inside one. A served model and a `--bench` run are not the same program
path, and an 8-token prefill is smaller than one chunk, so no figure of this page is a speed claim.

Every other figure on this page is either **measured on this PC on 2026-12-15** and written with what it was measured
on (section 0 and the "measured" lines of section 1), or **counted from the items themselves** - the number of model
loads and of runs, which section 2's table and 2.6 carry - or left open under "Questions for owner" at the end. A
count is the one kind of figure that survives not having run anything; a duration is not, which is why the measurements
above are written with what they were run on and nothing is timed anywhere else.

The verification model is **Inkling-2-Mini** — the Kiyo1130 container, `architecture: inkling2_loop`, with a trained
HierGen sidecar ([`docs/photon-investigation.md`](photon-investigation.md) §2.6). It is the only PHOTON model
confirmed so far, so every item below is written against it and against no other.

**The folder names the commands below need.** They are placeholders, not paths of one machine: the owner's
checkout, the run folder and the model download live on three different drives, and this page is read on
others. Each command block still shows its own `set` lines, so a block reads and runs as written; this list is
what the names stand for.

| placeholder | stands for |
|---|---|
| `<this clone>` | the Strata checkout the checks are run from - the folder that holds `terminal\`, `engine\` and `build\` |
| `<run folder>` | the folder `strata launch` serves the model from (the run config, `models\`) |
| `<photon data folder>` | the folder the `.photon` container and its `models\inkling-2-mini\` members were downloaded into |

---

## 0. What is already measured, and where it came from

| what | how it was measured | the number |
|---|---|---|
| the shared hierarchy agrees with the reference | `photon_hiergen_test` in the CPU configure `build/photon-hier/scratch/cfg-photon`, cases `ref-q4`, `ref-ink`, `ref-real-ink` | `0 failed, 0 skipped` (commit `868dc1bcf`) |
| the same, in a CUDA configure, after the CUDA call site | `cmake --build …/cfg-cuda --target photon_sidecar_test photon_hiergen_test ink_photon_adapter_test ink_photon_refusals_test` and `ctest -C Release -R photon` / `-R ink_photon`, 2026-12-15 | **5 / 5 tests passed, 0 failed** (`photon_sidecar_test`, `photon_hiergen_test`, `photon_hiergen_ref_fixtures`, `ink_photon_adapter_test`, `ink_photon_refusals_test`); the parity test itself: `photon_hiergen_test: 0 failed, 0 skipped` |
| the CUDA backend compiles | `cmake --build …/cfg-cuda --target strata-inkling strata_inkling_cuda strata_inkling_cuda_sm120 strata_photon`, CUDA 13.3, `STRATA_INK_CUDA_ARCHS=86`, Release | exit 0, `ink_cuda_backend.cu.obj` compiled, 0 `error C` (commit `62d9bb8bb`) |
| the CUDA backend compiles again, after 作業 4's read-back | the same target, `cmake --build build\photon-hier\scratch\cfg-cuda --target strata-inkling --config Release`, inside `vcvars64.bat`, 2026-12-16 | exit 0, 0 `error C`, `strata-inkling.exe` 11 928 064 bytes at 13:53 (`build/photon-hier/scratch/build-5a.log`). The tree's own Ninja build has **no** MSVC include path of its own: a build run outside `vcvars64.bat` answers `fatal error C1083: 'algorithm'` for all three test targets (`…/build-5b.log`), which is the same rule 1.2 records |
| the CUDA tests pass after it | `ink_photon_adapter_test`, `ink_batch_budget_test`, `ink_photon_refusals_test`, `…/cfg-cuda/src/inkling2/ink_photon_sidecar_handover_test`, 2026-12-16 | **4 / 4, exit 0 each**: `all checks passed (0 failed)` x 3 and `ink_batch_budget_test OK` (`test-5a..5d.log`) |
| the engine runs and still lists the flag | `strata-inkling --version`, `--help` from `…/cfg-cuda/src/inkling2/` | `strata-inkling 0.1.74` (re-measured 2026-12-16 on the build that carries 作業 4, exit 0); `--photon off\|on\|FILE` still printed |
| the container's own model file loads | `strata-inkling --info <base.gguf>` on the extracted member, CUDA build, 2026-12-16 | exit 0, one line: `arch=inkling2_loop format=gguf build=GGUF-NVFP4 layers=24 visits=48 hidden=2304 vocab=200058 experts=128 eos=200006 drafter=none images=1 image_pad=200054 parallel=64` — **the 16.4 GiB `base.gguf` of the Kiyo1130 container loads** (question 1) |
| the served model, the owner's run | **the owner's card**, his build: `strata-inkling.exe --native <base.gguf> [--photon <container>] --draft off --gpu 0`, the engine's own default test prompt, 2026-12-16, 11072 stopped | `--photon off`: **32 tokens**, load trunk **0.50 s** / experts **70.20 s** (first), free after the load 6098 MiB, runner+KV 1685 MiB, final free 4413 MiB. With the container: the **same 32 tokens** (condition B), load experts **13.79 s** (second), runner+KV 1657 MiB, final free 4441 MiB, and `PHOTON: 2.29 MiB held back for the hierarchy` |
| the card | `nvidia-smi`, 2026-12-15 | **RTX 3090, 24576 MiB total, 24021 MiB used, driver 621.24** — about 555 MiB free, so nothing GPU-heavy was run on it |
| the card, during this page's own run | `nvidia-smi --query-gpu=…`, 2026-12-16 | 24576 MiB total, **23774 MiB used, driver 621.24** — 802 MiB free, so 2.2-2.6's GPU figures stay the owner's and only the CPU build was run here |
| the reference test, in the CUDA configure, from a folder the generator wrote | `photon_hiergen_test --out <folder> --topk 8` after `photon_hiergen_ref.py` wrote the three cases, 2026-12-16 | **`photon_hiergen_test: 0 failed, 0 skipped`**, every intermediate of all three cases compared by name (`…/scratch/hiergen-test-cuda.log`) |
| the server on 11072 | `netstat -ano \| findstr :11072`, then the process table | a `python.exe` listening on 11072, run as `terminal/serve/server.py --engine strata --config <run config>.json --port 11072 --open`, with a parent process of its own. **The PID is a number of one moment and is not written into this page: read it again before every stop, and read the parent with it** |

Two build trees of `strata-inkling` exist in the editing folder:

- `build/photon-hier/scratch/cfg-cpu-ink/…` — `STRATA_ENABLE_CUDA=OFF`, the CPU backend only. **No card, no GPU run.**
- `build/photon-hier/scratch/cfg-cuda/…` — `STRATA_ENABLE_CUDA=ON`, CUDA 13.3, arch 86, built inside `vcvars64.bat`
  with `CUDACXX` exported (the VS 2022 Build Tools have no CUDA toolset and `-DCMAKE_CUDA_COMPILER` splits at the
  space in `Program Files`). Both are configured with `-DSTRATA_BUILD_TESTS=ON`, so both carry the four test
  executables.

**Rebuild a tree before quoting it.** Both are Ninja trees, so a build runs inside
`call "…\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"` and, for the CUDA one, with
`set "CUDACXX=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\nvcc.exe"`. Measured 2026-12-15: a
`strata-inkling.exe` of `cfg-cpu-ink` from the previous evening printed **no** `settings:` lines and **no** width
line, and a rebuild outside `vcvars64.bat` failed with three `fatal error C1083: 'cstdint'` before linking clean
inside it (item 1.2). A log of a stale binary is a log of another program.

A container of the reference is `build/photon-hier/photon_test_bundle.photon`: the **test bundle**, a 16-byte
`base.gguf` and a 22500-byte sidecar at **width 32**. It is the right file for every item in section 1 and the wrong
one for every item in section 2 — a width-32 sidecar against the engine's 2304 is refused with both numbers, which
is itself one of the checks below.

---

## 1. The checks that need a build tree only

Each one is run from the repository root, `<this clone>`. None of them touches the card, the model files or port
11072.  **All four together, with no build knowledge at all, are one command:**
`tools\photon-acceptance.bat`, which runs the same checks in order, writes every log under
`build\photon-hier\scratch\` and offers section 2 at the end.  Its own run on 2026-12-15 is the measurement this page
quotes: eleven steps, `[1]` 38 passed, `[9]` exit 2 by design.

| item | what it is for | the command in this section |
|---|---|---|
| 1.1 | the container is reported and a width mismatch ends the run with exit 2 | `strata-inkling --photon <bundle> --selfcheck` (the CUDA build) |
| 1.2 | the same report on the CPU build, so the numbers are the engine's and not a card's | the same, `--cpu` |
| 1.3 | condition D's five names, numbered and never renumbered | `ink_photon_refusals_test.exe` |
| 1.4 | the reference checks itself | `photon_hiergen_ref.py selftest` |

### 1.1 The engine reports the container, and stops where the widths differ

**For.** Condition D of the acceptance page, and §3.5.3's one comparison that was missing anywhere in the code: the
engine's hidden size against the sidecar's `width`. It has to say which number is which and end the run, not decode
a wrong answer.

**Check first.** `build\photon-hier\scratch\cfg-cuda\src\inkling2\strata-inkling.exe` exists and
`build\photon-hier\photon_test_bundle.photon` exists.

**Stop the server?** No.

```bat
build\photon-hier\scratch\cfg-cuda\src\inkling2\strata-inkling.exe ^
  --photon build\photon-hier\photon_test_bundle.photon ^
  --draft off --parallel 1 --selfcheck
```

**Expected, and the criterion.** Exit code **2**. On stderr one line beginning `strata-inkling: PHOTON:` that names
both numbers — the engine's `kInkHidden / InkCfg::hidden` (2304) and the sidecar's `width` (32) — and on stdout the
member table, the `hierarchy:` line, the `sidecar:` line and the `settings:` lines. Measured 2026-12-15 with the
command above, log `build/photon-hier/scratch/ink-photon-selfcheck-cuda-clean.log`:

```
strata-inkling: PHOTON: this engine's hidden size (kInkHidden / InkCfg::hidden, 2304) against the sidecar's `width` (32): …
photon build\photon-hier\photon_test_bundle.photon: format v1, 2 members, sidecar hierarchy.gguf
  base.gguf offset 0 size 16
  hierarchy.gguf offset 16 size 22500
  hierarchy: chunk 64 prefix 4 tail 16 steps 8 source aa
  sidecar: width 32 rank 16 chunk 64 prefix 4, trained weights
```

The criterion is: **exit code 2, and the line names 2304 and 32.** A run that exits 0 with a decoded token list is a
failure here — that is the quietly wrong output condition D forbids.

**Paste.** The whole log, and `echo %ERRORLEVEL%`.

**Undo.** Nothing. It writes one file beside the container (`<container>.hierarchy.gguf`), which is a build artifact.

**Roll back on failure.** `git checkout -- engine/src/inkling2/ink_main.cpp engine/src/inkling2/ink_photon_refusals.h`
and re-run; both are Step 3's files, commit `a4ac939a6`.

### 1.2 The same report on the CPU build, with no refusal

**For.** The same report block, on the build without CUDA, to show that the numbers printed are the engine's own and
not a card's — `InkCfg::hidden` on the CPU is the same figure as `kInkHidden` on the card, and neither is written
out anywhere (Step 3's own comment, `ink_main.cpp` 1440-1445).

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cmake --build build\photon-hier\scratch\cfg-cpu-ink --target strata-inkling
build\photon-hier\scratch\cfg-cpu-ink\src\inkling2\strata-inkling.exe ^
  --photon build\photon-hier\photon_test_bundle.photon ^
  --cpu --draft off --parallel 1 --selfcheck
```

**Expected, and the criterion.** Exit code **2**, and the same width line as 1.1 — the two builds must agree on the
number. Measured 2026-12-15 after rebuilding the target, log
`build/photon-hier/scratch/ink-photon-selfcheck-clean3.log`:

```
strata-inkling: PHOTON: this engine's hidden size (kInkHidden / InkCfg::hidden, 2304) against the sidecar's `width` (32): …
  sidecar: width 32 rank 16 chunk 64 prefix 4, trained weights
  settings: --cpu (yes)
```

**Re-measured 2026-12-16, on the build that carries 作業 3's K/V and short-conv drop and 作業 4's read-back.** Both
builds, the same command, through PowerShell (`*>` for the combined stream: `cmd`'s `%errorlevel%` is not expanded by
the shell this page's commands run in, and a `&`-chained command reports the exit code of the last command, not the
one asked for): `EXIT_CPU=2`, `EXIT_CUDA=2`, and the two logs agree line for line on the figures
(`build/photon-hier/scratch/ink-photon-selfcheck-16.log`, `…-16cuda.log`):

```
strata-inkling: PHOTON: this engine's hidden size (kInkHidden / InkCfg::hidden, 2304) against the sidecar's `width` (32): …
  hierarchy: chunk 64 prefix 4 tail 16 steps 8 source aa
  sidecar: width 32 rank 16 chunk 64 prefix 4, trained weights
  base: the container's own model, sha256 aa (the sidecar names aa)
  settings: --cpu (yes)   /   settings: --cpu (no)      <- the two builds' only difference
  settings: the engine's hidden size 2304 against the sidecar's `width` 32
```

The refusal is reached BEFORE any model file is opened, so this figure is a count of the start-up report and not a
decode: it says the two builds print the same two numbers for the same container, which is what condition A and D ask
for before a card is involved.

and, beside it, the `settings:` lines this build prints and the CUDA build's do not (Step 3's report block,
`ink_photon_run_report`).

**The rebuild is part of the item, not a step around it.** The `strata-inkling.exe` of `cfg-cpu-ink` that was there
on 2026-12-15 was from 23:26 of the previous day and printed **no** `settings:` lines and **no** width line at all,
ending in `[selfcheck] PASS backend=cpu` with exit code 0 — the marker of a build older than Step 3. The Ninja tree
is also configured without a compiler on the PATH: the build has to run **inside `vcvars64.bat`** or every
`#include <cstdint>` is `fatal error C1083` (measured, `build/photon-hier/scratch/build-cpu-ink-step4.log`, 3
errors; the same target inside `vcvars64.bat` links clean, `…-step4b.log`, 6 / 6). Quote the log of a build whose
`strata-inkling.exe` timestamp is older than the commit it is supposed to show.

**Paste / undo / roll back** as in 1.1. The files are Step 3's; the CPU build is configured by
`build/photon-hier/scratch/cfg-cpu-ink` (`STRATA_ENABLE_CUDA=OFF`).

### 1.3 What a PHOTON run refuses, numbered

**For.** Condition D's five names. Each line starts with its own number and the numbers never move, so a script that
greps `PHOTON 3:` keeps working.

**Check first.** `build\photon-hier\scratch\cfg-cuda\ink_photon_refusals_test.exe`.

```bat
build\photon-hier\scratch\cfg-cuda\ink_photon_refusals_test.exe
```

**Expected, and the criterion.** Exit code 0 and every check `ok`. Measured 2026-12-15 through `ctest -R ink_photon`:
**2 / 2 passed**. The five names are the drafter, the expert cache, `--parallel`, the K/V and MTP; each refusal names
the setting, its number and the switch that lowers it.

**Undo / roll back.** `engine/src/inkling2/ink_photon_refusals.h`, `engine/tests/core/ink_photon_refusals_test.cpp`
(commit `a4ac939a6`).

### 1.4 The reference's own selftest

**For.** Condition C's reference is only a reference if it checks itself.

```bat
python engine\tests\photon\photon_hiergen_ref.py selftest
```

**Expected, and the criterion.** `selftest: 3/3` (measured repeatedly, most recently in the `photon_hiergen_ref_fixtures`
CTest step: **Passed 3.35 s**, 2026-12-15). An interpreter with NumPy is needed; the configure's own probe writes
`build/photon-hier/scratch/cfg-cuda/photon_test/probe-numpy.py` and tries, in order, `-DPHOTON_REF_PYTHON`, the
configured Python, `engine/.venv`, `terminal/.venv`, `python3`, `python`.

---

## 2. The checks that need the card to itself

The card holds the 11072 server: **24021 of 24576 MiB used on 2026-12-15**. Every item in this section needs the
server down, because a second model does not fit beside it and because a speed figure measured against it is a
contention figure, not a speed figure — the same lesson is behind the MTP A/B wall times of 2026-12-12, which
were measured with the 11072 server holding the card and are therefore not an MTP speed verdict.

Every item below needs 2.0 - the PID read, the server stopped by it, and the server started again afterwards. The
table is the list for one sitting. **The last column counts work; it does not tell the time.** Four of section 2's
items have now been run - 2.1, 2.2 and 2.3 on the owner's card and on this PC's builds, and 2.2's CPU half - and one
figure of the work inside them is measured: a load of the 16.4 GiB file costs **70.20 s** cold and **13.79 s** warm
(2.1). A column of minutes would still be a column of guesses for the runs, so the counts stay: what a column can
honestly say is how many model loads an item needs and how many runs go inside them. That replaces a column of minutes
("10 min", "20 - 40 min", "hours, unbounded") that was never measured anywhere: those were guesses written in the
shape of measurements.

| item | what it is for | stop 11072? | what it is made of |
|---|---|---|---|
| 2.0 | read the PID, stop the server, start it again | it *is* the stop | one stop, no model load |
| 2.1 | condition A: a `.photon` URL reaches a running server | yes | one install + one start (**1 load**) + the 16.43 GiB download, whose time is **not measured** (2.1) |
| 2.2 | condition B: `--photon off` is the untouched path | yes | two greedy runs, one start each (**2 loads**) |
| 2.3 | condition C on the card: the hierarchy against a CUDA output | yes | one test run, one start (**1 load**) |
| 2.4 | Step 4's three run-time facts (the D2H copy, the CUDA Graph, C on the card) | yes | two `--bench` runs and one capture, each in its own start (**3 loads**) |
| 2.5 | condition D: does it fit in 24 GB, and what it refuses | yes, four starts | four starts, each printing one refusal line (**4 loads**) |
| 2.6 | condition E: quality and speed at 8K / 32K / 64K / 128K, on and off | yes | **8 loads** (four context lengths x on / off) and **`8 x (4 + N + M)` runs** inside them - counted in 2.6, and **not timed** |
| **total, without 2.6** | 2.0 → 2.5, one card and one disk window | **six stops of 11072** | **11 model loads** (1 + 2 + 1 + 3 + 4) and one download whose time is not measured |
| **total, with 2.6** | everything, four context lengths and both switches | **up to 14 stops** | **19 model loads** (the 11 above and 2.6's eight) and **`8 x (4 + N + M)` runs**; the wall-clock time of all of it is **not measured**, and the one figure that would bound it - the time of a single run of 2.6 - is not measured either |

Where the counts come from, so that they can be replaced by measurements: every one of these items starts a model on
the card, and 2.1 / 2.5 / 2.6 start the **16.42 GiB** `base.gguf` that 2.1 downloads (the sizes are in 2.1's own
table, measured from the container header). So one such start is a real 16.42 GiB of file on a card whose 24 GB the
running server already fills; 2.2, 2.3 and 2.4 load the same file or a build's own test bundle, and 2.5 loads it four
times over. The rest of each line is that item's own work: a `--check` that downloads nothing (2.1 step 1), two
`--bench` runs and one graph capture (2.4), four starts with four refusal lines (2.5), and 2.6's four context lengths
x two switches - which 2.6 counts into `8 x (4 + N + M)` runs, `N` and `M` being the owner's prompt set and needle
plan.

**A count is not a duration.** 19 loads and 48 runs - the floor of 2.6, one document and one needle - say how many
times the work happens and nothing about how long one of them takes on this card, and the two totals carry no clock
for the same reason. Two figures stay *not measured* and are not guessed, under "Questions for owner": the time 2.1's
download takes (the line and the network - the first run on this PC is the measurement) and the time one run of 2.6
takes (2.6's own "what one run is"). Together they decide whether one borrow of the card covers 2.1 → 2.3 → 2.6 or
each item gets its own, which is question 8 below.

### 2.0 Stopping and restarting the server

**For.** Every item below.

**Check first.**

```bat
netstat -ano | findstr :11072
nvidia-smi --query-gpu=memory.total,memory.used,driver_version --format=csv
```

**The PID is read every time, and no item of this page fixes one.** It has moved at least three times on this PC:
**6652**, the `strata.exe` child §3.2 of [`photon-investigation.md`](photon-investigation.md) read on 2026-12-14;
then **5588** and **19764** on 2026-12-15, the last being the LISTENING `python.exe` the `netstat` above answers
(the middle number is the owner's, from the run he watched; the two others are in those two pages). So every step
below takes the number at the moment it runs:

```bat
netstat -ano | findstr :11072 | findstr LISTENING
```

The last column of the LISTENING row is the PID. Read the process table for it before killing anything:

```bat
tasklist /FI "PID eq <that number>"
```

**Stop it**, with the number just read:

```bat
taskkill /PID <that number> /T /F
```

`/T` takes the child with it — the child is the component's own `strata.exe`, which is the process holding the VRAM.
**Only by PID, and only after asking**: the rule is that the run folder `<run folder>` and 11072 are not touched
without the owner's word, and this is that word.

**The criterion that the card is free.** `nvidia-smi` afterwards shows the model's memory gone; on this card that
means `memory.used` back near 0 MiB rather than ~24000.

**Undo (start it again).** From the run folder, the command the process table showed:

```bat
cd /d <run folder>\terminal
.venv\Scripts\python.exe serve\server.py --engine strata --config strata-qwen4-35b-a3b-quasar-qat-qwen4-35b-a3b-gguf.json --port 11072 --open
```

or, from a terminal with `strata` on the PATH: `strata launch --status` then `strata launch`.

### 2.1 Condition A — a `.photon` URL reaches a running server

**For.** The whole task: download → configuration → a server that answers. The 16.4 GiB container has never been
downloaded on this PC.

**Measured 2026-12-16, the owner's run (his card, 11072 stopped, `strata-inkling.exe --native <base.gguf>
[--photon <container>] --draft off --gpu 0`, the engine's own default test prompt).** The second half of this item:

| what | what it showed |
|---|---|
| the install, then the start with `--photon off` | the 16.4 GiB `base.gguf` (**GGUF-NVFP4**) loaded and **32 token ids** came out. Load: trunk **0.50 s**, experts **70.20 s** (the first load), free after the load **6098 MiB**, runner + KV **1685 MiB**, final free **4413 MiB** |
| the same command with `--photon <container>` | **the same 32 tokens** - condition B, see 2.2 - and the start-up report `sidecar loaded; hierarchy NOT applied yet …`, the width comparison against 2304 and `PHOTON: 2.29 MiB held back for the hierarchy`. Load: experts **13.79 s** (the second), runner + KV **1657 MiB**, final free **4441 MiB** |

Both with `strata-inkling.exe --native <base.gguf> [--photon <container>] --draft off --gpu 0` and the engine's own
default test prompt. So: **the container's model file loads in `strata-inkling`, and the container is accepted beside
it.** The two load times are the two halves of one measurement - 70.20 s is the first load of the file on this disk
and 13.79 s the second - and neither is a figure of the PHOTON work; it is what a load costs on this PC, measured
once. `2.29 MiB` is the planner's per-slot price (2.5's table), which the run holds back before it starts.

**How long it takes, and what it writes.** The numbers below are the container's own member sizes
(`build/photon-hier/container-header.json`, the header read by range requests, `docs/photon-investigation.md` §2.5):

| what | bytes | GiB |
|---|---|---|
| `base.gguf` | 17,629,760,704 | 16.42 |
| `hierarchy.gguf` (the sidecar) | 13,283,328 | 0.012 |
| **the container, both members** | **17,643,044,032** | **16.43** |

`photon_fetch()` needs `todo + box_size` bytes free (`terminal/setup.py` 12199-12232) - the container to download and
the two members cut out of it - so plan on **about 33 GiB** in the model folder for one install. The install writes
one run config and one model folder; `--delete-model` takes both away again, `--keep-files` keeps the 16.4 GiB. The
wall-clock time of the download is **not measured here** and is not guessed: it is the line and the network, and the
first run on this PC is the measurement.

**Where that room is, measured on this PC (2026-12-15).** `C:` carries 181.1 GiB free of 499.0, so the 33 GiB fits
there with room; `D:` carries 1003.9 GiB free of 1407.6. The run folder `<run folder>` already holds **92.16
GiB** in seven `.gguf` / `.photon` / `.part` files (its `models\` folder, counted with `build\diskprobe.py`, the folder
itself only walked and read) - the free figure above is that folder's disk, not the folder's own size. Which of the
two drives the install writes to is the config's `--gguf-dir`, not this page's to decide.

**Check first.**

- free disk in the model folder: the container is 17,629,760,704 bytes of `base.gguf` plus 13,283,328 of
  `hierarchy.gguf`, and `photon_fetch()` needs `todo + box_size` bytes free (`terminal/setup.py` 12199-12232);
- `nvidia-smi` — a free card, and no other model resident;
- the run folder or the editing folder, whichever this run is in (`terminal/setup.py`, `START-HERE.bat`).

**Stop the server?** Yes, if the card is not free: 2.0.

**The command.** The container, and the two ways into it:

```bat
cd /d <run folder>
START-HERE.bat --setup --family inkling-2-mini --photon <the .photon download address> --yes
```

or non-interactive, the same code:

```bat
cd /d <run folder>\terminal
python -X utf8 setup.py --family inkling-2-mini --photon <the .photon download address> --yes
```

The published address is
`https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON/resolve/main/Inkling2-mini-unlock-PHOTON.photon`
([`docs/photon-investigation.md`](photon-investigation.md) §2.5). To read the header before downloading anything:

```bat
python -X utf8 setup.py --photon <the .photon download address> --check
```

**Expected, and the criterion.**

1. `--check` prints `PHOTON container: inkling2_loop -> inkling-2-mini`, the two members with their sizes and the
   first 12 hex digits of their SHA-256, and the `hierarchy:` line — and downloads nothing
   (`photon_plan_only`, `setup.py` 12265-12277);
2. the install prints `PHOTON install: <container> -> <tag>.json`, takes both members out with the SHA-256 the
   container declares, and writes a run config whose engine line is `--native <base.gguf> --photon <container>`
   (`inkling_photon_install`, `install_inkling2` step 5 `photon_fetch()`);
3. the start-up log of the running server carries
   `strata generate: PHOTON: sidecar loaded; hierarchy NOT applied yet (decoding runs as a plain GGUF) - chunk 512 prefix 16, sidecar width 2304 rank 64 (trained weights)` — the figures come from the container, never from a literal;
4. the OpenAI-compatible API answers: `GET /v1/models` lists the config's `model_name`, and one chat completion
   returns tokens.

**Paste.** The `--check` output, the install log from `PHOTON install:` to the start-up line, and the `/v1/models`
answer.

**Undo.** `START-HERE.bat --delete-model` (or `--keep-files` to keep the 16.4 GiB) — the install wrote one run config
and one model folder; the pinned builds keep theirs.

**Roll back on failure.** The install route is `terminal/setup.py` (commits `879ff624c`, `1b7b72864`, `41291fd05`,
`732a5f721`) and the container reader is `terminal/strata_control/photon_container.py`. Nothing of the engine is
involved until the server starts, so a failed download leaves only files under the model folder.

**Open in this item** — see "Questions for owner" 1 and 2: which prefill mode a PHOTON run may use, and how the
hierarchy and the DFlash 2 drafter interact. A refusal already covers the drafter (1.3), and the run today prints the
**not applied** line.

### 2.2 Condition B — `--photon off` is the untouched path

**For.** The rule the whole work rests on: with `--photon off`, or with no flag at all, the greedy decode is the same
token list as before.

**What the two runs are.** `strata-inkling` decodes straight from the command line: `--native` opens the model and
the program prints the generated ids on **one line, comma separated, with a final newline**
(`ink_main.cpp` 1670-1683). Sampling is greedy unless told otherwise - `--temp` defaults to `0.0f`
(1090) and `SampleOpts::greedy()` is `temperature <= 0.0f` (`ink_serve.h` 70) - so **no flag has to be given** for
condition B. The prompt is `--prompt-ids`, a list of ids or `@file` (1260-1266); with none, the program uses its own
ten-id test prompt (1643-1645), which is what the owner's run used. `--gen N` is how many tokens, and its default is
32 (1089) - the same default the owner's 32 tokens are. `--bench` is a **different** code path (`cmd_bench`, 136)
and prints tok/s instead of tokens; it belongs to 2.4.

**Check first.** A card to itself (2.0), the container downloaded (2.1), and the model file next to it.

**The command.** The same prompt, the same count, run twice - once with the flag off and once with the container -
each in its own file:

```bat
cd /d <this clone>
set BASE=<photon data folder>\models\inkling-2-mini\base.gguf
set BOX=<photon data folder>\models\inkling-2-mini\Inkling2-mini-unlock-PHOTON.photon
set ENG=build\photon-hier\scratch\cfg-cuda\src\inkling2\strata-inkling.exe

%ENG% --native %BASE% --photon off    --draft off --gpu 0 > ph-off.log 2>&1
%ENG% --native %BASE% --photon %BOX%  --draft off --gpu 0 > ph-on.log  2>&1

fc ph-off.log ph-on.log
echo %ERRORLEVEL%
```

Two things about this command that the code fixes and that are easy to get wrong. `--draft off` is **needed**, not
polite: with a container and the drafter on, `--bench` answers `strata-inkling: PHOTON 1: --draft / --dspark on …`
and ends (`ink_photon_refusals.h`, 1.3's first refusal) - measured on this PC 2026-12-16 with the CPU build, the
`--bench` route of 2.4. And `--photon off` is the default (`ink_main.cpp` 1286-1291), so the first line and the same
run with **no flag at all** have to give the same file; that third run is the one that proves the untouched path, and
it is worth one more minute.

`fc` answers `FC: no differences encountered` and exit `0` when the two files are the same. The two logs do carry one
difference that is not the model: the container run prints the `photon …` report and the `settings:` lines before the
tokens, so a `fc` over the whole file compares those too. Compare the token line, or run each into its own file and
read the last line:

```bat
for %F in (ph-off.log ph-on.log) do @echo %F: & type %F
```

**Expected, and the criterion.** The two token lists are **identical**, and both equal the list a build of before
this work prints for the same prompt.

**Measured 2026-12-16, the owner's run (his card, 11072 stopped, `strata-inkling.exe --native <base.gguf>
[--photon <container>] --draft off --gpu 0`, the engine's own default test prompt, `--gen` left at its default of 32).**
The same 32 tokens out of both runs - **condition B met** - and the start-up log of the second carries the container
report, the width comparison against 2304, `hierarchy NOT applied yet` and `PHOTON: 2.29 MiB held back for the
hierarchy`. What is **not** in it is the per-step hash and the command line as run, so the bitwise half of the
criterion is still open; the token lists are the owner's figure.

`INK_LOGITS_HASH=1` is the way to make the comparison bitwise: it prints `[logits-hash] step N <16 hex>` on stderr
for every step, FNV-1a over the raw logits bytes (`ink_main.cpp` 1660-1669), so two runs either agree on every line
or differ on one. It is an environment variable and not a flag, so it belongs in the same `cmd` window as the runs -
`set INK_LOGITS_HASH=1` before them - and the two logs then differ in that block alone.

**The second half of condition C: the same run on the CPU, which needs no card.** `strata-inkling` takes `--cpu`
(`ink_main.cpp` 1254-1255) and the decode prints the same token line on either backend, so a CUDA run and a CPU run
of the same prompt can be compared where the card is not free. This page's own run, 2026-12-16, on this PC with 11072
up (23774 of 24576 MiB used), on the CPU build only:

```bat
build\photon-hier\scratch\cfg-cpu-ink\src\inkling2\strata-inkling.exe ^
  --bench --native %BASE% --prompt-len 8 --gen 2 --cpu --threads 4 --draft off
build\photon-hier\scratch\cfg-cpu-ink\src\inkling2\strata-inkling.exe ^
  --bench --native %BASE% --prompt-len 8 --gen 2 --cpu --threads 4 --draft off --photon %BOX%
```

Both exit 0 and both print one line of the same shape, the second with the container report above the bench line:

```
[bench] backend=cpu format=gguf parallel=1 gpus=1 kv=fp16 prompt=8 gen=2 | prefill=1.9 ppts (4.28s) | decode=2.1 tps agg (2.1 tps/slot, 0.95s)
```

Three cautions, all of them findings of this run and not of the code. `--bench` is a **different code path** from the
decode of 2.2 (`cmd_bench`, 136-235), it takes `--prompt-len` and not `--prompt-ids`, and its prompt is synthetic
(`100 + ((s * 31 + p + k) % 1000)`, 223) or read from `STRATA_INK_BENCH_CORPUS` (173-207) - so what the two runs
above compare is the two backends over the same synthetic prompt, and nothing about a decode. The two `prefill`
figures are `1.4` and `1.9 ppts` and the two `decode` figures `1.9` and `2.1 tps`, on an 8-token prompt that is
smaller than the chunk; they are the CPU build's own numbers and carry no speed claim. And a PHOTON run **refuses the
drafter**: `--bench … --photon <container>` without `--draft off` answers `strata-inkling: PHOTON 1: --draft /
--dspark on …` and stops (1.3's first refusal, `ink_photon_refusals.h`), which is why both lines above carry it -
measured 2026-12-16, log `build/photon-hier/scratch/bench-cpu-3.log` against `bench-cpu-4.log`.

**The comparison itself, on the card.** The same two `--bench` runs on the CUDA build, the same `--prompt-len` and
`--gen`, once with the container and once without, and the two `[bench]` lines pasted side by side. That is 2.4's
first row and it is **not run yet**: this page's card had 802 MiB free while 11072 was up.

**Paste.** Both token lists, the `--bench` lines above, and - when the card runs - 2.4's two lines.

**Undo / roll back.** The engine's flag parsing is `ink_main.cpp`; the call site of the CPU adapter is
`ink_cpu_backend.cpp` 441-462 and the CUDA one is `cuda/ink_cuda_backend.cu` `photon_run_rows`. Both are Step 2 and
Step 4 (`c7315c4c8`, `62d9bb8bb`); rolling back either file leaves `--photon off` byte-identical by construction,
because `photon_sidecar_given_` stays false.

### 2.3 Condition C on the card — the parity test, in the CUDA configure

**For.** The owner's item 2 of the four-point message: condition C is not CPU-only. The same cases, the same inputs,
the same tolerances (rel_l2 ≤ 1e-5, max_abs ≤ 1e-4), run from the configure the card work is built in.

**What this item measures, and what it does not.** Both builds run `engine/src/photon/photon_hiergen.cpp` out of one
source tree, so the parity test compares the same arithmetic in both and the figure is the same code; what differs
between the two configure trees is the compiler, the target and the link. Running it in the CUDA configure is still
worth the minute, because that is the configure the card work is built in and a target that does not carry the
hierarchy shows up there and nowhere else. **It is not a decode** - no model file is opened - so what it says is about
the arithmetic and not about the model on the card.

**Check first.** A card to itself is **not** needed for this item (it loads no model); the CUDA build tree and the
reference's case list are. `python engine\tests\photon\photon_hiergen_ref.py gen --list` prints `name<TAB>argument…`,
which is the table the C++ test reads, so the two sides cannot drift over which shapes are compared.

**The command.** Four lines, in this order: the environment, the build, the cases, the test. `--out` says where the
cases live; the test compares what is in that folder and skips when there is nothing in it (the last paragraph of this
item), so the third line - the generator - is what makes the fourth one a comparison rather than three skips.

```bat
cd /d <this clone>
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cmake --build build\photon-hier\scratch\cfg-cuda --target photon_hiergen_test --config Release
python -c "import sys;sys.path.insert(0,'engine/tests/photon');import photon_hiergen_ref as m;from pathlib import Path;[print(n, m.write_case(m.parser(), list(a), Path('build/photon-hier/scratch/cases')/n, 12345, 8, 4)) for n, a in m.CASES]"
build\photon-hier\scratch\cfg-cuda\photon_hiergen_test.exe --out build\photon-hier\scratch\cases --topk 8
```

(The second line is not decoration: both build trees are Ninja and neither carries an MSVC include path of its own, so
a build outside `vcvars64.bat` answers `fatal error C1083` for all three test targets - section 0, item 1.2.)

**Measured 2026-12-16 in the CUDA configure (`cfg-cuda`, CUDA 13.3, arch 86), the same command:**
**`photon_hiergen_test: 0 failed, 0 skipped`**, every intermediate of all three cases compared by name - the last
line of `build/photon-hier/scratch/hiergen-test-cuda.log` is

```
  ok   …\ref-real-ink ctx - rel_l2 0.000000, max_abs 0.000000
  ref-real-ink: 5 chunks, ctx rms -0.158796, lat rms 0.074751
photon_hiergen_test: 0 failed, 0 skipped
```

**The one thing the run found that the page did not say.** The test writes the cases itself into the folder `--out`
names, through `engine/tests/photon/photon_hiergen_ref.py` - and **that generator takes its options as a second
`gen`**. `write_case()` prepends the word again to the arguments it is handed (`photon_hiergen_ref.py`,
`write_case()`'s `p.parse_args(["gen"] + list(argv) + …)`), so the first parse - the one `main()` has already done -
sees `gen gen` and the run ends with `error: unrecognized arguments: gen`, exit 2. Both ends work and the middle does
not: `… --list` is fine (it prints the case table and returns before `write_case`), `… selftest` is fine, and calling
`write_case()` from Python with the case's arguments - **without** the leading `gen` - writes all three
(`wrote …: 2304 x 64, chunk 512, prefix 16, tail 128, seed 12345, 2048 tokens, 4 groups`). So the third line of the
command block above is that Python call and not `photon_hiergen_ref.py gen --out …`, and it is the line that was run.
One more line is worth running first, because it is the table the C++ test reads and it works unchanged:

```bat
python engine\tests\photon\photon_hiergen_ref.py gen --list
```

A reader who runs the test into an **empty** folder sees three `skip …` lines and `0 failed` - the stated skip of
`engine/tests/photon/photon_hiergen_test.cpp` 717-745 - and not a failure; the comparison is the run over a folder the
generator wrote, which is what the block above does. The `gen gen` doubling is a defect of the generator and is
**not fixed by this page** - it is written here as the reason the command has a Python line in it, and fixing it (one
line, in `write_case()`) is the next small change this tree wants.

**Expected, and the criterion.** `photon_hiergen_test: 0 failed, 0 skipped`, every intermediate compared by name.
The CPU half of that is measured (section 0) and the CUDA half is now measured too; what is still not run is a
**decode** with the container on the card, which is 2.2's and 2.4's business.

**Paste.** The test's own last line and the case table it read.

**Undo / roll back.** `engine/tests/photon/photon_hiergen_test.cpp`, `engine/src/photon/photon_hiergen.cpp`
(`868dc1bcf`) and the adapter (`c7315c4c8`).

### 2.4 Step 4's three run-time items (`--bench`, on the card)

**For.** The three facts that Step 4's code says are needed to know what it costs. They are written into
`photon_run_rows()`'s own comment and are measured nowhere until now.

**The command.** `--bench` is the program's timing route (`cmd_bench`, `engine/src/inkling2/ink_main.cpp` 136) and
its own options are `--prompt-len N` and `--gen N` (`--help`, 1283): a synthetic prompt of `N` tokens, `M` generated
tokens, one line of `prefill=` / `decode=` at the end. `--parallel` is the slot count and defaults to 1. The two runs
below are the same command with and without the container, on the same build, on the same card, with the free MiB
read before each:

```bat
cd /d <this clone>
set BASE=<photon data folder>\models\inkling-2-mini\base.gguf
set BOX=<photon data folder>\models\inkling-2-mini\Inkling2-mini-unlock-PHOTON.photon
set ENG=build\photon-hier\scratch\cfg-cuda\src\inkling2\strata-inkling.exe

nvidia-smi --query-gpu=memory.used,memory.free,driver_version --format=csv
%ENG% --bench --native %BASE% --photon off --draft off --gpu 0 --parallel 1 --prompt-len 2048 --gen 64
nvidia-smi --query-gpu=memory.used,memory.free,driver_version --format=csv
%ENG% --bench --native %BASE% --photon %BOX% --draft off --gpu 0 --parallel 1 --prompt-len 2048 --gen 64
```

`--draft off` is not optional: a PHOTON run with the drafter on answers the first numbered refusal and stops
(1.3; measured on this PC 2026-12-16, `build/photon-hier/scratch/bench-cpu-3.log`). `--prompt-len 2048` and
`--gen 64` are this page's figures and not a rule: `cmd_bench` raises `max_ctx` to `prompt_len + gen_len + 16` when
the two do not fit and prints `[bench] clamping …` when it has to (145-163), and a clamped run is not the run it was
started for. Run them in one `cmd` window so the `nvidia-smi` lines land between the two.

**Check first.** A card to itself, and a build of `cfg-cuda` (section 0).

| item | how to measure it | what to paste |
|---|---|---|
| **the D2H copy** | the copy in `photon_run_rows` is `M × kInkHidden` floats (`M × 2304 × 4` bytes) on the forward's own stream, followed by `cudaStreamSynchronize`. Time the two `--bench` commands above - the same `--prompt-len` and `--gen`, the same card and the same build, once with the container and once without - and quote both `decode=` figures with the free MiB read before each run | the two `[bench]` lines, `nvidia-smi` before each |
| **the CUDA Graph's scope** | `forward_seq()` captures a graph only under `use_cuda_graph && !swa_in_host && !ls_active && !has_img_step && no passes override && M == 1 && slot0 == 0 && !hybrid.needs_eager() && !elastic_kv.needs_eager_for_pos` (`ink_runner.cuh` 7390). Whether a capture survives a host round trip inside a step is a run-time fact: `--parallel 1` **is** `M = 1`, `slot0 = 0`, so the second command of the pair above is the one with the flag on - read whether the capture is taken | the flag's own start-up line, the two `[bench]` lines |
| **condition C against the card** | 2.3, from the CUDA configure | the test's last line |
| **where the context enters (question 9)** | the same capture, with 16 rows of `width` floats sitting where a token lookup would have put them (`d_cur`, `ink_runner.cuh` 6435-6438) instead of a copy to host memory. That is the one measurement that separates the three options on cost, and it is the same start as the row above - [`docs/photon-context-hook.md`](photon-context-hook.md) §5 experiment 1 | whether the capture is taken and reused, and the two `[bench]` lines |
| **the CPU half of the same pair** | the same two commands on `cfg-cpu-ink`, with `--cpu --threads 4`, which needs neither the card nor a stop of 11072 | the two `[bench]` lines and what they do **not** say (2.3) |

**Measured on this PC, 2026-12-16, the CPU build - the command shape and not a card figure.** `--prompt-len 8 --gen 2`
on the 16.4 GiB `base.gguf`, once with `--photon off` and once with the container, both with `--draft off`, exit 0
both (`build/photon-hier/scratch/bench-cpu-2.log` and `bench-cpu-4.log`):

```
[bench] backend=cpu format=gguf parallel=1 gpus=1 kv=fp16 prompt=8 gen=2 | prefill=1.4 ppts (4.90s) | decode=2.1 tps agg (2.1 tps/slot, 0.94s)
[bench] backend=cpu format=gguf parallel=1 gpus=1 kv=fp16 prompt=8 gen=2 | prefill=1.9 ppts (4.28s) | decode=2.1 tps agg (2.1 tps/slot, 0.95s)
```

An 8-token prompt is below the sidecar's own chunk of 512, so **these four numbers say nothing about speed**: they
are the two commands working, on the build that needs no card, and the second log also carries the container report
and the `hierarchy NOT applied yet` line. The pair on the card - `--prompt-len 2048 --gen 64`, which is what the
table above asks for - is the measurement this item exists for and it is **not run yet**: 11072 was up (23774 of
24576 MiB) while this page was written.

**What the reading of the code adds, and it is NOT a measurement.**  The four items above are run-time facts and stay
unmeasured.  Three figures below are counted from the source on 2026-12-16 and are labelled as counts, because a
reader who has the tree open can check them and a reader who has a card can check them better:

- **The D2H copy's size, per call.**  `photon_run_rows()` (`ink_cuda_backend.cu` 3020-3038) copies
  `M × kInkHidden × sizeof(float)` = `M × 2304 × 4` bytes and then synchronises the stream.  At the sidecar's own
  `chunk` of 512 that is **9 437 184 bytes** (9.0 MiB) per pooled chunk, and per step it is `M` rows — a decode step is
  `M = 1`, **18 432 bytes**.  Both are a count of the launch at `ink_runner.cuh` 6435-6438 and the size of the buffer
  it writes (`al(d_cur, MB * kInkHidden)`, 3758), not a timing.
- **Whether the host round trip is inside the captured graph.**  `photon_run_rows()` is called from
  `run_single_slot_seq`'s loop (`ink_cuda_backend.cu` 1896), which is **outside** `runner_->forward_seq()`; the
  capture is taken inside `forward_seq()` at `ink_runner.cuh` 7390-7429 and the call at 1896 runs after it returns.
  So the copy is not inside the capture on the graph path.  What the first measurement above has to establish is the
  other half: whether the capture is still TAKEN, and whether the graph survives a host copy that runs between two
  launches of it.
- **Where the rows would enter on the card.**  The 2.4 row "where the context enters (question 9)" is answered by
  `d_cur`, the buffer `k_ink_embed_norm` writes at `ink_runner.cuh` 6435-6438 and `6579-6582`, and the copy at
  `ink_cuda_backend.cu` 3028-3030 is the same rows taken off the card.  The card's own three prefill modes -
  `forward_seq_allvram_macro` (8704 tokens), `forward_seq_layer_major` and the chunked `eff_chunk_run_` path - all
  call `photon_run_rows()` once per `run_single_slot_seq` chunk, at the same place (1896), so the flag's cost is per
  chunk and not per mode.  **That is a count of call sites**, and whether the macro path's own `d_cur` holds the same
  rows at the moment of the copy (`ink_runner.cuh` 6775-6777 writes them through `pack_cur`) is **unconfirmed static
  analysis** and belongs to the same run.

**Criterion.** Nothing is a pass or a fail today — these are the first measurements. What they have to carry is a
number with what it was measured on, which is the rule of `AGENTS.md`: a claim without a measurement is not a claim.

**Paste / undo / roll back.** As 2.3. The files are `engine/src/inkling2/cuda/ink_cuda_backend.cu` and
`engine/src/inkling2/cuda/CMakeLists.txt` (commit `62d9bb8bb`, rebuilt for 作業 4 as `15c08bd28`); `git checkout --
<either>` restores the pre-Step-4 build, and `--photon off` is unchanged either way.

### 2.5 Condition D — does it fit in 24 GB

**For.** The acceptance page's D: a configuration that fits beside the existing caches, and the ones that do not end
in an explicit numbered error.

**Check first.** A card to itself; the free MiB of `nvidia-smi`.

**The command.** The 2.1 install and run, with the four names added one at a time. The engine is `strata-inkling` and
the model is the container's own `base.gguf`, so the command that produces a refusal is a complete one and not an
ellipsis - measured on this PC 2026-12-16 on the CPU build, where `--draft dspark` already gives the first refusal
with the container:

```bat
cd /d <this clone>
set BASE=<photon data folder>\models\inkling-2-mini\base.gguf
set BOX=<photon data folder>\models\inkling-2-mini\Inkling2-mini-unlock-PHOTON.photon
set ENG=build\photon-hier\scratch\cfg-cuda\src\inkling2\strata-inkling.exe

%ENG% --native %BASE% --photon %BOX% --parallel 4    --gpu 0 --gen 4
%ENG% --native %BASE% --photon %BOX% --vram-experts-gb 8 --gpu 0 --gen 4
%ENG% --native %BASE% --photon %BOX% --kv-offload on   --gpu 0 --gen 4
%ENG% --native %BASE% --photon %BOX% --draft dspark   --gpu 0 --gen 4
```

Each one has to end in a `strata-inkling: PHOTON <n>: …` line naming the setting and the switch that lowers it, and
the run ends - not a decoded token list. (The `--gen 4` is a token count so that a run that does **not** refuse is
still short; the refusals are answered at start-up, before any token.)

**Expected, and the criterion.** Every one of the four prints its own `strata-inkling: PHOTON <n>: …` line with the
number and the switch that lowers it, and the run ends — no quietly wrong output. The five names and their numbers
are in `ink_photon_refusals.h` (1.3 runs the rule without a model).

**Paste.** The four refusals, each with the command that produced it.

**What is priced now, and what still is not** (作業 4, 2026-12-15). The per-slot price is in
(`estimate_photon_slot_bytes()` of `engine/src/inkling2/ink_batch.h`, read by `plan_vram_reserve()` of
`engine/src/inkling2/cuda/ink_cuda_backend.cu`), and the figures are:

| what | at the Inkling sidecar's own geometry (width 2304, prefix 16, chunk 512) |
|---|---|
| one chunk's latents | `width x 4` B F32 = **9 216 B** |
| one context block | FP16 **73 728 B**, FP8_E4M3 **39 168 B** (16 rows x one row of `width`) |
| a 256-chunk conversation, one slot | **2 359 296 B** of latents; the context block does not grow with it |
| the same slot's own ShortConv state | **1 916 928 B** |
| where the latents cross it | **208 chunks exactly** (`208 x 9216 = 1 916 928`) |
| one slot's global K/V at 128K, FP16 | **4 294 967 296 B** - the whole PHOTON part above is **4.0 %** of it |

These are **counts of rows and of bytes, not measurements**: no card, no model, no run. `ink_batch_budget_test`
asserts them (`build/photon-hier/scratch/cfg-cuda` and `cfg-cpu-ink`, 2026-12-15, both `OK`).

**The start-up line, now measured.** A PHOTON run prints `[InkCUDA] PHOTON: <MiB> held back for the hierarchy (…)`,
and the owner's run of 2026-12-16 printed it with **2.29 MiB**: `strata-inkling.exe --native <base.gguf> --photon
<container> --draft off --gpu 0` on the run folder's build. The line above is the same rule this table prices - the
planner holds the per-slot state back before the model starts - and 2.29 MiB is what one slot costs at the Inkling
sidecar's own geometry (width 2304, prefix 16, chunk 512), `--parallel 1`.

**The 24 GB fit itself is still not measured**, and it is the part this item asks for: run 2.1 with `--parallel 4`
and read the free MiB afterwards. `plan_prefill_chunk()` carries no PHOTON figure on purpose - the chunk is chosen
from the memory left *after* the experts, and the hierarchy's state does not change how large a prompt chunk is.

**Undo / roll back.** As 1.3. The four refusals are unaffected: they are answered by `ink_photon_refusals.h` and not
by the planner, so the price above changes no refusal and no number in it.

### 2.6 Condition E — quality and speed on the real model

**Read this first: while `photon_hierarchy_applied()` is `false`, an "on" run and an "off" run are the same path.**
The switch is one line, `photon_sidecar.hpp` 64, and the run answers with `hierarchy NOT applied yet (decoding runs
as a plain GGUF)` - measured on both the owner's served run and this page's own `--bench` runs of 2026-12-16. So
every comparison this item makes today - the two token lists of 2.2, the two `--bench` lines of 2.4, the quality
scores below - compares a run that read the sidecar and held 2.29 MiB back against a run that did not, and the
difference the two show is **the price of the state, not the work of the hierarchy**. That is a real measurement
(2.2's condition B is exactly it: the untouched path) but it is **not** the condition-E answer, and a column filled
today would be a column of "the same number twice".

The item becomes meaningful in the commit where the switch flips - the owner's own rule, "Questions for owner" 7 -
and the plan below is written for that day. Until then, run it if the card is free and the log is worth keeping, and
do not read a result into the README.

**For.** The last condition: PHOTON on against off on the real Inkling model — document Q&A and needle-in-a-haystack
for quality, decode tok/s for speed, at 8K / 32K / 64K / 128K. **A poor result is not a stop**; the numbers go into
the docs and the README as they come out.

**Check first.** A card to itself; the 16.4 GiB container downloaded (2.1); `nvidia-smi` free of every other model.

**How many runs this item is, and what one run is.** The table at the head of section 2 used to give this item
*"hours, unbounded"*. That is not an estimate, it is the absence of one, and it is replaced here by the two things
that can be written without a run: **how many runs the item is made of**, and **what one run is made of**. The
wall-clock time of either is **not measured** and is not guessed.

The unit is a **cell**: one context length, one switch. Four lengths (8K / 32K / 64K / 128K) x two switches
(`--photon <container>` and `--photon off`) = **eight cells**, and **one model load per cell**, since a run holds the
card for its own configuration. Inside a cell there are four kinds of run:

| run inside a cell | what it produces | how many | why that many |
|---|---|---|---|
| the decode figure | decode tok/s at the cell's context length | **1** | one timed decode per cell, which is one column of the results table (`docs/photon-investigation.md` §3.5 asks for prefill **and** decode tok/s at 8K / 32K / 64K / 128K, on vs off) |
| the prefill figure | prefill tok/s at the same length | **1** | the same deliverable, the other half; a different measurement, not a repeat of the decode run |
| document Q&A | one quality score | **N**, one per prompt | the prompt set is the same in both switches, so every prompt is one score and the set is the average the acceptance page compares |
| needle-in-a-haystack | one quality score | **M**, one per needle depth | a needle at one depth is a different question from a needle at another, and the acceptance page names the method rather than one position |

**So the item is `8 x (4 + N + M)` runs over `8` model loads.** `N` (the document Q&A set) and `M` (the needle depths)
are the owner's, not this page's to fix, which is why the count is written with them in it instead of as a number. The
floor - one document, one needle - is `8 x 6 = 48` runs and `8` loads. **These are counts**: they say how many times
the work happens and nothing about how long one of them takes, and no time is claimed here.

**What one run is, and which part of it has been measured.** A run is `--prompt-len` at the cell's length and then
`--gen` tokens (`cmd_bench()`, `engine/src/inkling2/ink_main.cpp` 136; it raises `max_ctx` to `prompt_len +
gen_len + 16` when the two do not fit and prints `[bench] clamping …` when it has to, and a clamped run is not the
cell it was run for). Its wall-clock time has three parts:

| part | the size of it | its time |
|---|---|---|
| the model load | **17 629 760 704 bytes** of `base.gguf`, read from the container header by range requests ([`photon-investigation.md`](photon-investigation.md) §3.7, and 2.1's table) - **the size is measured** | **measured once**: trunk **0.50 s**, experts **70.20 s** on the first load and **13.79 s** on the second, 2026-12-16 (2.1) |
| the prefill | `prompt_len` tokens: **8192 / 32768 / 65536 / 131072**, the four lengths the acceptance page names - **measured as a count of tokens** | **not measured at those lengths.** The only prefill figure on this PC is the CPU build's `prefill=1.4` / `1.9 ppts` over 8 tokens (2.4), which is below one chunk and is not a cell |
| the decode | `gen` tokens, one forward each | **not measured** |

The load is a figure now and the other two are not, and the load figure is **not** a cell: it is the served model of
2.1, `--native <base.gguf> --photon off|<container> --draft off --gpu 0`, one cold load and one warm load of the same
file, not a `--bench` run at 8K, 32K, 64K or 128K. So the per-run figure for 2.6 still reads *"not measured"*, the
first cell run on this card is the measurement that replaces it, and question 8 (the free-card window) stays open on
its real question: the count of runs is known, the price of one cell is not.

**The command.** One cell, the first length, both switches: the 2.2 pair with `--bench` and the cell's own
`--prompt-len` / `--gen` on it. The same `--max-context` is not passed - `cmd_bench()` raises it to
`prompt_len + gen_len + 16` itself, which is what the clamping line reports. `--draft off` is not optional (1.3: a
PHOTON run refuses a drafter, and the refusal is the first line of the log), and `--gpu 0` is the same card both runs
have to be on.

```bat
cd /d <this clone>
set BASE=<photon data folder>\models\inkling-2-mini\base.gguf
set BOX=<photon data folder>\models\inkling-2-mini\Inkling2-mini-unlock-PHOTON.photon
set ENG=build\photon-hier\scratch\cfg-cuda\src\inkling2\strata-inkling.exe

nvidia-smi
%ENG% --bench --native %BASE% --photon off   --draft off --gpu 0 --prompt-len 8192  --gen 128 > cell-off-8k.log 2>&1
nvidia-smi
%ENG% --bench --native %BASE% --photon %BOX% --draft off --gpu 0 --prompt-len 8192  --gen 128 > cell-on-8k.log 2>&1
```

(Repeat the block with `--prompt-len 32768`, `65536` and `131072`, renaming the two log files each time; the other
three numbers are in the same command line and nothing else changes. `cmd_bench()` raises `max_ctx` to
`prompt_len + gen_len + 16` when the two do not fit and prints a `[bench] clamping …` line when it has to clamp - a
clamped run is not the cell it was run for, so that line is part of what gets pasted. Time each run: the two `>` lines
and the `nvidia-smi` around them are where the wall-clock figure comes from, and the time is the figure 2.6 is missing.
`--prompt-len 8192` is the length this page picked, not a rule: 2.1's run left **4413 MiB** free after an
`--photon off` load, so a second model beside it is not what this command asks for - it replaces it.)

**Expected, and the criterion.** Two columns per context length, both filled, both with the free MiB and the driver
version beside them. The only outside figure today is
[photon-scout](https://github.com/kr4ckhe4d/photon-scout) on an AMD R9700 (0.99x-1.08x below 64K, 1.42x at 128K,
document Q&A 10/10 → 5/10) — **their hardware, their measurement**, and not a reason to expect the same here.

**Paste.** Both columns, the two build hashes, `nvidia-smi` before each, and - so that the next reader can price the
rest of section 2 - **the wall-clock time of every run, with the `N` and `M` it was run with and the `--prompt-len` /
`--gen` of the run**. That is the measurement this item exists to produce: the counts above are the structure, the
times are what was missing from it.

**Undo / roll back.** Nothing on the card: a run writes nothing but its log. The documents are
`docs/photon-acceptance.md` and the README's PHOTON section.

---

## 3. The acceptance script

`tools/photon-acceptance.bat` (Step 6) runs what needs no card — the four test executables, the reference's
`selftest`, the parity test over the three cases — and then states what the card and the 16.4 GiB download are for,
carrying the download and the start **inside** it (the owner's stage 3). Nothing in it stops 11072 by itself; the
stops of section 2 are the owner's, one at a time, with the PID read again each time.

| condition | what measures it | today |
|---|---|---|
| A | the install step + the start-up line of the log | **the second half is measured**, the owner's run of 2026-12-16 (2.1): the 16.4 GiB `base.gguf` loads and the container is accepted beside it, `PHOTON: 2.29 MiB held back for the hierarchy`. The **download** is still not measured - no timing on this PC for either - and the start-up report on the test bundle agrees line for line on both builds (1.2, `EXIT_CPU=2` / `EXIT_CUDA=2`) |
| B | the two greedy token lists | **measured, the owner's run** (2.2): the same 32 tokens out of `--photon off` and of `--photon <container>`. The **bitwise** half - `INK_LOGITS_HASH=1` over both logs - is the one line still to paste |
| C | the parity test, CPU **and** CUDA | **both done**: CPU `0 failed, 0 skipped`, and the CUDA configure now too - `photon_hiergen_test: 0 failed, 0 skipped` over a folder the generator wrote, 2026-12-16 (2.3). Neither is a **decode**: no model file is opened by either |
| D | the planner's numbers and the refusal list | the refusal rule is in and tested (`ink_photon_refusals_test`, exit 0 on 2026-12-16 after 作業 4), and the start-up price is now a figure - **2.29 MiB** at `--parallel 1` (2.5, the owner's run). The **24 GB fit** is not priced: no `--parallel 4` run with the free MiB read after it |
| E | the measured run | **one load figure** - trunk 0.50 s, experts 70.20 s cold and 13.79 s warm, 2026-12-16 (2.1, 2.6) - and **no cell**: no prefill or decode figure at 8K / 32K / 64K / 128K, and no quality score. `photon_hierarchy_applied()` is still `false`, so an "on" and an "off" run are the same path today (2.6's first note) |

---

## Questions for owner

Not guessed; each one is an open point the code does not answer.

1. **Does the Kiyo1130 `base.gguf` load in `strata-inkling` as it stands? - yes, both halves, 2026-12-16.** The
   container names `architecture = inkling2_loop`, width 2304, `embedding_rows 201024`, `q8_0` embedding and 744
   tensors, and `ink_gguf_loader.h` accepts both `inkling2` and `inkling2_loop`; the extracted member now answers
   `strata-inkling --info <base.gguf>` with exit 0 and
   `arch=inkling2_loop format=gguf build=GGUF-NVFP4 layers=24 visits=48 hidden=2304 vocab=200058 experts=128 eos=200006 drafter=none images=1 image_pad=200054 parallel=64`
   (section 0), and the owner's run then **served** that file and decoded 32 tokens out of it (2.1). So the metadata
   keys, the expert types and the tensor names of the real file are confirmed by two runs, and the decision the owner
   already made (decision (i): `setup.py` extracts the members and passes `base.gguf` as `--native`) holds. What
   remains of this question is not the file but the **download**: no timing of the 16.4 GiB fetch exists on this PC,
   and 2.1's own numbers are still counted from the container header.
2. **Which prefill mode may a PHOTON run use?** The CUDA backend has three (`forward_seq_allvram_macro`, 8704 tokens;
   `forward_seq_layer_major`; the chunked `eff_chunk_run_` path) and the sidecar's own chunk is 512. Whether the
   hierarchy runs in all three, only in the chunked one, or has to pin the mode is not answered by the code.
3. **How does the hierarchy interact with the DFlash 2 drafter?** Every GPU backend drafts, and a verify step commits
   K/V and ShortConv state. Whether the per-chunk latents have to be rolled back with them, or drafting is off while
   PHOTON is on, is undecided — today it is a refusal (1.3, `PHOTON 1:`), not a guess.
4. **Is the 24 GB fit the Inkling acceptance target too?** Condition D was written for the Qwen4-35B-A3B PHOTON. The
   Inkling file is 16.4 GiB of base weights on the same card, with 128 experts × 24 layers and 8 global K/V visits per
   slot. Whether the numbers should be re-priced for the Inkling run is the owner's call.
5. **How does the run folder get the `strata-inkling` binary of this source?** `setup.py --update` writes `engine/`
   (the Strata engine) only, and a shape engine is a feed component, so the `engine/…` files of this work reach
   `<run folder>` only if the component is rebuilt from here — `strata components install-file`,
   `START-HERE.bat --update --build`, or a copy of a freshly built `strata-inkling.exe` into the component folder.
   And does `engine-cuda12/` need the same rebuild, or is this PC on CUDA 13 only?
6. **Is `<run folder>` a git clone with a branch and an `origin`?** `update_pull()` needs one; the answer
   decides whether the owner can move this work with `--update` or has to copy the files by hand. (Measured
   2026-12-15 from the running process table: the 11072 server runs
   `<run folder>\terminal\serve\server.py`, so that folder exists and serves; nothing in it was read, written,
   started or stopped by this work.)
7. **When does `photon_hierarchy_applied()` flip?** The owner's rule is the commit where the hierarchy actually
   affects decoding and conditions B and C pass on the CPU **and** on the card. Until then every adapter call answers
   `applied = false` and every run prints the **not applied** line — which is the state of all four commits
   (`868dc1bcf`, `c7315c4c8`, `a4ac939a6`, `62d9bb8bb`) and of the two after them (`15c08bd28`, the K/V and
   short-conv drop with the read-back; `c70096b13`, this page's own §2.4 and 1.2 figures).
   **作業 7, why the switch is still `false` - the four facts, each of them a check this page can repeat:**
   - **The switch is one line and it is read in one place.**  `photon_sidecar.hpp` 64,
     `inline bool photon_hierarchy_applied() { return false; }`, reached through `ink_photon_hierarchy_switch()`
     (`ink_photon_adapter.h` 68) and from `ink_photon_hierarchy_ready()` (96), whose refusal is the sentence a run
     prints: *"the hierarchy is not switched on yet (photon_hierarchy_applied() is false), so the run keeps the plain
     path"*.  `photon_sidecar.cpp` 206 is the only other reader, in `photon_start_line()`.
   - **The CPU side is written and tested, and the test does not go through the switch.**  `InkPhotonRun::pool()`
     refuses on the GEOMETRY only (`ink_photon_adapter.h` 215-217, `ready()` -> `ink_photon_geometry_ready()`), so
     `ink_photon_adapter_test` can pool, rebuild and roll a chunk with the switch off - which is the reason the
     per-chunk latents of 作業 2 were exercised at all while the switch was off.  What the switch would move is the
     INJECTION (`ink_photon_adapter.h` 362-377, called at `ink_cpu_backend.cpp` 612) and the drop of the same event
     (555-591).  Both sit behind `photon_sidecar_given_`, so `--photon off` reaches neither, which is condition B's
     rule satisfied by construction and not by a branch.
   - **Condition C passes on the arithmetic and NOT on a decode - in both configure trees.**  `photon_hiergen_test`
     `0 failed, 0 skipped` on the CPU (section 0) and now in the CUDA configure as well, over a folder the generator
     wrote (2.3, 2026-12-16); neither drives `run_serve_loop()`, and 作業 4's read-back has the same gap.  A decode
     figure does exist since 2026-12-16 - the owner's two greedy runs gave the same 32 tokens - but it is a decode of
     the **plain path**, with the switch off, which is exactly what condition B asks for and exactly what the flip
     would change.
   - **The card half has run, and it is the same path.**  The owner's served run of 2026-12-16 (2.1, 2.2) loaded the
     16.4 GiB file on the card twice and printed `hierarchy NOT applied yet` both times; 2.3's parity test now runs in
     the CUDA configure and 2.4's `--bench` pair is written as a command, with the CPU half measured.  What is still
     open is a card figure that says something about PHOTON: 2.4's two `[bench]` lines and 2.6's eight cells.
   Flipping the line today would turn the injection on for every run that has a sidecar, with B met on the untouched
   path only and no cell measured on either backend, which is why the flip is the last step of the plan and not a step
   of it.
8. **What is the free-card window?** Sections 2.1-2.6 each need the card and 2.1 needs 16.4 GiB of disk. The order
   the owner asked for is the three stages; whether one borrow of the card covers 2.1 → 2.3 → 2.6, or each gets its
   own, decides how the acceptance script's own stops are written. **The counts on that decision are known and most of
   its price is not**: 2.1 → 2.5 is 11 model loads and 2.6 adds 8 more with `8 x (4 + N + M)` runs inside them (section
   2's table, and 2.6). One part of the price is now a figure - a load of the 16.4 GiB file costs **70.20 s** cold and
   **13.79 s** warm on the owner's card (2.1) - so eleven loads are between about 2.5 and 13 minutes of loading alone,
   and the rest of the window is the runs inside them: prefill and decode at four lengths, which is **not measured**
   (2.6's table). The first cell of 2.6 is what turns "one window or several" into a figure.
9. **Where does the `prefix`-long context enter the base model?** Three options - (a) prefill only, (b) at the
   token-embedding position, (c) after the embed norm at `d_h_norm` / `cur` - are written out for a decision in
   [`docs/photon-context-hook.md`](photon-context-hook.md): what the reference's own specification settles
   (`condition()` 168-185, `apply_parent()` 657-714, the comment at 730-732, `prefill_latents()` 818-842), where it
   stops (`use_projected_hidden`, `convert_unlock.cpp` 634 - a fact of the reference's worker and not of PHOTON), what
   each option costs against `--photon off` and against the CUDA Graph, and three experiments that would settle it.
   **None of the three is run and no code changed for the page.** Two of them need no card - the RMSNorm comparison
   runs on B0's own `expected.json`, the third reads a container header over HTTP - and the one that does is 2.4's
   CUDA Graph item, already listed there.

---

## How a result is pasted back

Each item above ends with what to paste. Write it under the item's heading in this page, in a fenced block, with:

- the **date** and the **build** (which configure, which commit — `git rev-parse --short HEAD`);
- the **command**, exactly as run;
- the **output** and the **exit code**;
- `nvidia-smi` before the run, when a card was involved;
- and, when it did not pass, what was tried before it failed.

A finding that comes from reading code and not from a run is marked **unconfirmed static analysis** and stays out of
the tables of section 0. That is the rule of `AGENTS.md`: never submit a measurement, a log or a reproduction step
that was not produced.
