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
of runs each item is made of** - counts, because nothing in section 2 has been timed on this PC and a count is the only
figure that survives that. The questions this page cannot answer are under "Questions for owner" at the end.

Nothing in section 2 has been run yet. Every figure on this page is either **measured on this PC on 2026-12-15** and
written with what it was measured on (section 0 and the "measured" lines of section 1), or **counted from the items
themselves** - the number of model loads and of runs, which section 2's table and 2.6 carry - or left open under
"Questions for owner" at the end. A count is the one kind of figure that survives not having run anything; a
duration is not.

The verification model is **Inkling-2-Mini** — the Kiyo1130 container, `architecture: inkling2_loop`, with a trained
HierGen sidecar ([`docs/photon-investigation.md`](photon-investigation.md) §2.6). It is the only PHOTON model
confirmed so far, so every item below is written against it and against no other.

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
| the card | `nvidia-smi`, 2026-12-15 | **RTX 3090, 24576 MiB total, 24021 MiB used, driver 621.24** — about 555 MiB free, so nothing GPU-heavy was run on it |
| the server on 11072 | `netstat -ano \| findstr :11072`, then the process table | the listener is **PID 19764**, `python.exe`, `terminal/serve/server.py --engine strata --config D:\AI\Strata-SM_86\terminal\strata-qwen4-35b-a3b-quasar-qat-qwen4-35b-a3b-gguf.json --port 11072 --open`, its parent **PID 15832**. **The PID moves: read it again before every stop** |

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

Each one is run from the repository root, `c:\Users\owner\Documents\GitHub\Strata-SM_86`. None of them touches the
card, the model files or port 11072.  **All four together, with no build knowledge at all, are one command:**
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
contention figure, not a speed figure (the same lesson is recorded in `.ai_note.md` under Failed Attempts for the MTP
A/B).

Every item below needs 2.0 - the PID read, the server stopped by it, and the server started again afterwards. The
table is the list for one sitting. **The last column counts work; it does not tell the time.** Nothing in section 2
has been run on this PC, so what a column can honestly say is how many model loads an item needs and how many runs go
inside them. It replaces a column of minutes ("10 min", "20 - 40 min", "hours, unbounded") that was never measured
anywhere: those were guesses written in the shape of measurements, and the counts below are what the same lines say
without a run.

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
**Only by PID, and only after asking**: the rule is that the run folder `D:\AI\Strata-SM_86` and 11072 are not touched
without the owner's word, and this is that word.

**The criterion that the card is free.** `nvidia-smi` afterwards shows the model's memory gone; on this card that
means `memory.used` back near 0 MiB rather than ~24000.

**Undo (start it again).** From the run folder, the command the process table showed:

```bat
cd /d D:\AI\Strata-SM_86\terminal
.venv\Scripts\python.exe serve\server.py --engine strata --config strata-qwen4-35b-a3b-quasar-qat-qwen4-35b-a3b-gguf.json --port 11072 --open
```

or, from a terminal with `strata` on the PATH: `strata launch --status` then `strata launch`. The owner's own
one-click entry point is `D:\Desktop\Start-Strata-Q8.bat`.

### 2.1 Condition A — a `.photon` URL reaches a running server

**For.** The whole task: download → configuration → a server that answers. The 16.4 GiB container has never been
downloaded on this PC.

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
there with room; `D:` carries 1003.9 GiB free of 1407.6. The run folder `D:\AI\Strata-SM_86` already holds **92.16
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
cd /d D:\AI\Strata-SM_86
START-HERE.bat --setup --family inkling-2-mini --photon <the .photon download address> --yes
```

or non-interactive, the same code:

```bat
cd /d D:\AI\Strata-SM_86\terminal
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

**Check first.** A card to itself (2.0) and a model file of the Inkling route.

```bat
build\photon-hier\scratch\cfg-cuda\src\inkling2\strata-inkling.exe --native <base.gguf> --photon off --draft off --gpu 0
build\photon-hier\scratch\cfg-cuda\src\inkling2\strata-inkling.exe --native <base.gguf> --draft off --gpu 0
```

**Expected, and the criterion.** The two token lists are **identical**, and both equal the list a build of before
this work prints for the same prompt. `INK_LOGITS_HASH=1` prints an FNV-1a of every step's raw logits bytes on
stderr (`ink_main.cpp` 1613-1622), which makes the comparison bitwise instead of by eye.

**Paste.** Both lists, and both hash runs.

**Undo / roll back.** The engine's flag parsing is `ink_main.cpp`; the call site of the CPU adapter is
`ink_cpu_backend.cpp` 441-462 and the CUDA one is `cuda/ink_cuda_backend.cu` `photon_run_rows`. Both are Step 2 and
Step 4 (`c7315c4c8`, `62d9bb8bb`); rolling back either file leaves `--photon off` byte-identical by construction,
because `photon_sidecar_given_` stays false.

### 2.3 Condition C on the card — the hierarchy against a CUDA output

**For.** The owner's item 2 of the four-point message: condition C is not CPU-only. The same cases, the same inputs,
the same tolerances (rel_l2 ≤ 1e-5, max_abs ≤ 1e-4) against the card's output.

**Check first.** A card to itself, and `tools/photon-acceptance.bat`'s own case list:
`python engine\tests\photon\photon_hiergen_ref.py gen --list` prints `name<TAB>argument…`, which is the table the C++
test reads, so the two sides cannot drift over which shapes are compared.

**The command.**

```bat
cd /d D:\AI\Strata-SM_86
build\photon-hier\scratch\cfg-cuda\photon_hiergen_test.exe --out build\photon-hier\scratch\cfg-cuda\photon_test --topk 8
```

**Expected, and the criterion.** `photon_hiergen_test: 0 failed, 0 skipped`, every intermediate compared by name.
The CPU half of that is measured (0. above); the CUDA half — the same cases run through `strata-inkling` with a card —
is **not run yet** and is what this item is for.

**Paste.** The test's own last line and the case table it read.

**Undo / roll back.** `engine/tests/photon/photon_hiergen_test.cpp`, `engine/src/photon/photon_hiergen.cpp`
(`868dc1bcf`) and the adapter (`c7315c4c8`).

### 2.4 Step 4's three run-time items (the CUDA call site, unmeasured)

**For.** The three facts that Step 4's code says are needed to know what it costs. They are written into
`photon_run_rows()`'s own comment and are measured nowhere until now.

**Check first.** A card to itself, and a build of `cfg-cuda` (section 0).

| item | how to measure it | what to paste |
|---|---|---|
| **the D2H copy** | the copy in `photon_run_rows` is `M × kInkHidden` floats (`M × 2304 × 4` bytes) on the forward's own stream, followed by `cudaStreamSynchronize`. Time `--bench --prompt-len N --gen M` with `--photon <container>` and without it, on the same card and the same build, and quote both tok/s and the free MiB before each run | the two tok/s lines, `nvidia-smi` before each |
| **the CUDA Graph's scope** | `forward_seq()` captures a graph only under `use_cuda_graph && !swa_in_host && !ls_active && !has_img_step && no passes override && M == 1 && slot0 == 0 && !hybrid.needs_eager() && !elastic_kv.needs_eager_for_pos` (`ink_runner.cuh` 7390). Whether a capture survives a host round trip inside a step is a run-time fact: run a `--bench` at `M = 1`, `slot0 = 0` with the flag on and read whether the capture is taken | the flag's own start-up line, the two tok/s |
| **condition C against the card** | 2.3, on a card output | the test's last line |
| **where the context enters (question 9)** | the same capture, with 16 rows of `width` floats sitting where a token lookup would have put them (`d_cur`, `ink_runner.cuh` 6435-6438) instead of a copy to host memory. That is the one measurement that separates the three options on cost, and it is the same start as the row above - [`docs/photon-context-hook.md`](photon-context-hook.md) §5 experiment 1 | whether the capture is taken and reused, and the two tok/s |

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

**The command.** The 2.1 install and run, with the five names added one at a time:

```bat
… --parallel 4
… --vram-experts-gb 8
… --kv-offload on
… --draft dspark
```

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
asserts them (`build/photon-hier/scratch/cfg-cuda` and `cfg-cpu-ink`, 2026-12-15, both `OK`), and the start-up line a
PHOTON run prints is `[InkCUDA] PHOTON: <MiB> held back for the hierarchy (…)`.

**The 24 GB fit itself is still not measured**, and it is the part this item asks for: run 2.1 with `--parallel 4`
and read the free MiB afterwards. `plan_prefill_chunk()` carries no PHOTON figure on purpose - the chunk is chosen
from the memory left *after* the experts, and the hierarchy's state does not change how large a prompt chunk is.

**Undo / roll back.** As 1.3. The four refusals are unaffected: they are answered by `ink_photon_refusals.h` and not
by the planner, so the price above changes no refusal and no number in it.

### 2.6 Condition E — quality and speed on the real model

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
| the model load | **17 629 760 704 bytes** of `base.gguf`, read from the container header by range requests ([`photon-investigation.md`](photon-investigation.md) §3.7, and 2.1's table) - **measured** | **not measured** |
| the prefill | `prompt_len` tokens: **8192 / 32768 / 65536 / 131072**, the four lengths the acceptance page names - **measured as a count of tokens** | **not measured** |
| the decode | `gen` tokens, one forward each | **not measured** |

The only figures that exist are the size of the file and the two lengths. Every time is **not measured**, so the
per-run figure for 2.6 reads *"not measured"* and the first cell run on this card is the measurement that replaces it.
That is also why question 8 (the free-card window) stays open: the count is known, the price of one unit is not.

**The command.** The 2.1 run, once with the container and once with `--photon off`, the same prompt set, the same
`--max-context`:

```bat
… --photon <container>  --prompt-len 8192  --gen 128
… --photon off          --prompt-len 8192  --gen 128
```

(repeat with `--prompt-len 32768`, `65536`, `131072`. `cmd_bench()` raises `max_ctx` to `prompt_len + gen_len + 16`
when the two do not fit and prints a `[bench] clamping …` line when it has to clamp - a clamped run is not the cell it
was run for, so that line is part of what gets pasted.)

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
| A | the install step + the start-up line of the log | route in place; **never downloaded on this PC**. The start-up report itself is measured on both builds and agrees line for line (1.2, 2026-12-16, `EXIT_CPU=2` / `EXIT_CUDA=2`) |
| B | the two greedy token lists | not run |
| C | the parity test, CPU **and** CUDA | CPU **done** (`0 failed, 0 skipped`, and 5 / 5 tests in a CUDA configure on 2026-12-15); CUDA output **not run** |
| D | the planner's numbers and the refusal list | the refusal rule is in and tested (`ink_photon_refusals_test`, exit 0 on 2026-12-16 after 作業 4); the 24 GB fit is **not priced** |
| E | the measured run | nothing measured |

---

## Questions for owner

Not guessed; each one is an open point the code does not answer.

1. **Does the Kiyo1130 `base.gguf` load in `strata-inkling` as it stands?** The container names
   `architecture = inkling2_loop`, width 2304, `embedding_rows 201024`, `q8_0` embedding and 744 tensors, and
   `ink_gguf_loader.h` accepts both `inkling2` and `inkling2_loop`, so on paper it fits — but the file is 16.4 GiB and
   has never been downloaded here, so the metadata keys, the expert types and the tensor names are **unconfirmed for
   this file**. The owner answered half of it (decision (i): `setup.py` extracts the members and passes `base.gguf` as
   `--native`); what is left is the contents of the real file, which only a download settles.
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
   `D:\AI\Strata-SM_86` only if the component is rebuilt from here — `strata components install-file`,
   `START-HERE.bat --update --build`, or a copy of a freshly built `strata-inkling.exe` into the component folder.
   And does `engine-cuda12/` need the same rebuild, or is this PC on CUDA 13 only?
6. **Is `D:\AI\Strata-SM_86` a git clone with a branch and an `origin`?** `update_pull()` needs one; the answer
   decides whether the owner can move this work with `--update` or has to copy the files by hand. (Measured
   2026-12-15 from the running process table: the 11072 server runs
   `D:\AI\Strata-SM_86\terminal\serve\server.py`, so that folder exists and serves; nothing in it was read, written,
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
   - **Condition C's CPU half passes on the arithmetic and NOT on a decode.**  `photon_hiergen_test` `0 failed,
     0 skipped` and the CUDA configure's 5 / 5 (section 0, 2026-12-15) compare the hierarchy against the reference
     over the same rows; neither drives `run_serve_loop()`, and 作業 4's read-back has the same gap.  A decode figure
     - the two greedy token lists of condition B - has never been produced with a container on this PC, because the
     container that would produce it is 16.4 GiB and has never been downloaded here (question 1).
   - **The card half has never run.**  Condition C on the card, 2.3 and 2.4, and the `--bench` numbers of 2.6 are all
     open, so the second half of the owner's rule - B and C on the CPU **and** on the card - is open on both sides.
   Flipping the line today would turn the injection on for every run that has a sidecar, with no B and no C measured
   on either backend, which is why the flip is the last step of the plan and not a step of it.
8. **What is the free-card window?** Sections 2.1-2.6 each need the card and 2.1 needs 16.4 GiB of disk. The order
   the owner asked for is the three stages; whether one borrow of the card covers 2.1 → 2.3 → 2.6, or each gets its
   own, decides how the acceptance script's own stops are written. **The counts on that decision are known and its
   price is not**: 2.1 → 2.5 is 11 model loads and 2.6 adds 8 more with `8 x (4 + N + M)` runs inside them (section 2's
   table, and 2.6), while the time of one load and the time of one run are both **not measured** on this PC. The
   first cell of 2.6 is what turns "one window or several" into a figure.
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
