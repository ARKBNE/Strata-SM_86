#!/usr/bin/env python3
"""The model benchmarks of UkisAI/Benchmark_configs, run against a Strata server, kept for comparing models.

    START-HERE.bat --bench [NAME]      (Windows)      ./setup.sh --bench [NAME]      (Linux)
    python tools/strata_bench_repo.py --config strata-<model>.json --bench gpqa
    python tools/strata_bench_repo.py --list
    python tools/strata_bench_repo.py --compare

The benchmark scripts themselves are NOT kept in this repository.  They come from
https://github.com/UkisAI/Benchmark_configs (`benchmarks/`: one script per benchmark, the official prompts and
graders, the sampling profile every published number uses) and are fetched once into
<data folder>/benchmark/configs at the commit recorded in REPO_PIN below; the commit each run used is written
into the run's own run.json, so a number can always be traced to the scripts that produced it.

What one run does: start the server with the model's run config (or use one already serving at --url), run one
benchmark script against it (--api-base, --out, API_KEY), stop the server again, and copy the answers and the
score into <data folder>/benchmark/runs/<benchmark>/<model>/<UTC time>/: raw/ (one JSON per answer, resumable),
status.json, score_<benchmark>.json and run.json (benchmark, model, the score fields, the commit, the settings).
Every run is a folder of its own, so several models can be measured and put side by side with --compare.

A benchmark needs Python packages of its own (the upstream setup.sh installs datasets, huggingface_hub, numpy,
sympy, ... and clones five grader repositories); `--bench` in setup installs them first.  Standard library only
here, like tools/strata_bench.py.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

#: the benchmark repository this file adopts (https://github.com/UkisAI/Benchmark_configs)
REPO = "UkisAI/Benchmark_configs"
REPO_URL = f"https://github.com/{REPO}"
#: the commit the benchmarks were adopted at (2026-12-12, its `main`); a run records the one it actually used
REPO_PIN = "b17d9b9f18c26b6c149471283021c42380dbbf1c"
CODELOAD = "https://codeload.github.com/UkisAI/Benchmark_configs/zip/{rev}"
#: the upstream one-time setup's pip line (benchmarks/setup.sh); the agent CLIs (`uv tool install`) belong to
#: Terminal-Bench / DeepSWE, which need the agent harness - not installed here
BENCH_PACKAGES = ["datasets", "huggingface_hub", "numpy", "tqdm", "sympy", "antlr4-python3-runtime==4.11",
                  "anthropic==0.42.0"]
#: the benchmark scripts (upstream's table in benchmarks/README.md)
BENCHMARKS = ("aime_2024", "aime_2025", "ceval", "erqa", "gpqa", "hmmt", "ifbench", "lcb", "mmlu_pro")


def usable_key(value) -> str:
    """An API key as a client may send it: "" for nothing, blanks, or "none" in any case (the server's word for no
    key, #4483) - the same rule tools/strata_bench.py applies."""
    if isinstance(value, (list, tuple)):                    # a config may list several keys: the first is the client's
        value = value[0] if value else None
    text = "" if value is None else str(value).strip()
    return "" if text.lower() == "none" else text


# --------------------------------------------------------------------------------------------------------- the folder
def data_folder(settings: dict | None = None, default: Path | None = None) -> Path:
    """Where the benchmark files go: the data folder of the settings (setup's choice), else `default`.  A remembered
    folder that cannot be used falls back to the default, as setup.data_folder_in_place() does."""
    if settings and settings.get("data_dir"):
        folder = Path(settings["data_dir"])
        try:
            folder.mkdir(parents=True, exist_ok=True)
            probe = folder / ".strata-write-test"
            probe.write_text("", encoding="utf-8")
            probe.unlink()
            return folder
        except OSError:
            pass
    return default or ROOT.parent / "Strata-data"


def repo_folder(base: Path) -> Path:
    """The fetched copy of the benchmark repository."""
    return base / "benchmark" / "configs"


def stamp_path(base: Path) -> Path:
    """The file that records which commit the copy is at."""
    return repo_folder(base) / "STRATA_BENCH_REPO.json"


def read_stamp(base: Path) -> dict:
    """{"repo": ..., "commit": ..., "rev": ..., "fetched_at": ...} of the local copy, {} when there is none."""
    try:
        s = json.loads(stamp_path(base).read_text(encoding="utf-8"))
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


def benchmarks_of(base: Path) -> list[str]:
    """The benchmark scripts the local copy has (upstream's names, without .py), in a stable order."""
    folder = repo_folder(base)
    have = [p.stem for p in folder.glob("*.py") if p.stem in BENCHMARKS]
    return sorted(have, key=BENCHMARKS.index) if have else []


def has_benchmarks(base: Path) -> bool:
    return bool(benchmarks_of(base))


# --------------------------------------------------------------------------------------------------------- fetch
def fetch(base: Path, rev: str = REPO_PIN, opener=None, say=print) -> dict:
    """The benchmark repository into <base>/benchmark/configs, at `rev` (the pinned commit by default), and a stamp
    beside it.  Returns the stamp.  Nothing is fetched when the copy is already at that revision."""
    stamp = read_stamp(base)
    if stamp.get("commit") == rev:
        return stamp
    opener = opener or _urlopen
    folder = repo_folder(base)
    say(f"  Fetching the benchmark scripts from {REPO_URL} ({rev[:12]} ...)")
    with opener(CODELOAD.format(rev=rev), timeout=120) as r:
        blob = r.read()
    temp = folder.with_name(folder.name + ".new")
    if temp.exists():
        shutil.rmtree(temp, ignore_errors=True)
    temp.mkdir(parents=True)
    zip_path = temp / "configs.zip"
    zip_path.write_bytes(blob)
    with zipfile.ZipFile(zip_path) as z:
        # GitHub's zip carries one top folder (UkisAI-Benchmark_configs-<sha>/); keep its benchmarks/
        names = [n for n in z.namelist() if "/benchmarks/" in n and not n.endswith("/")]
        for name in names:
            inner = name.split("/benchmarks/", 1)[1]
            if not inner or Path(inner).is_dir():
                continue
            out = temp / "benchmarks" / inner
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(name))
    if folder.exists():
        shutil.rmtree(folder)
    (temp / "benchmarks").rename(folder)
    zip_path.unlink(missing_ok=True)
    new = {"repo": REPO_URL, "commit": rev, "rev": rev, "fetched_at": datetime.datetime.now(datetime.timezone.utc)
           .isoformat(timespec="seconds")}
    stamp_path(base).parent.mkdir(parents=True, exist_ok=True)
    stamp_path(base).write_text(json.dumps(new, indent=1), encoding="utf-8")
    say(f"  Benchmark scripts: {folder} ({len(benchmarks_of(base))} benchmarks)")
    return new


def _urlopen(req, timeout=60):
    return urllib.request.urlopen(req, timeout=timeout)


def load_settings() -> dict:
    """Strata's remembered settings (`%APPDATA%/Strata/settings.json`, `STRATA_SETTINGS_FILE`), the same file setup.py
    reads, so --bench with no --data-dir files its runs where the model files are."""
    own = os.environ.get("STRATA_SETTINGS_FILE")
    if own:
        path = Path(own)
    elif sys.platform == "win32":
        path = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "Strata" / "settings.json"
    else:
        path = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "strata" / "settings.json"
    try:
        s = json.loads(path.read_text(encoding="utf-8"))
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


# --------------------------------------------------------------------------------------------------------- the server
def find_configs(folder: Path = ROOT) -> list[Path]:
    """This folder's run configs, newest first (the newest one is the model used last)."""
    out = []
    for p in Path(folder).glob("strata-*.json"):
        if p.name.endswith(".shared-settings.json"):
            continue
        try:
            c = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(c, dict) and c.get("exe") and isinstance(c.get("args"), list):
            out.append(p)
    return sorted(out, key=lambda p: p.stat().st_mtime, reverse=True)


def server_base(host, port) -> str:
    """The address to talk to for a locally started server: the config's `host` is what the server binds, which a
    wildcard is not connectable as written (strata_bench.server_base, the same rule)."""
    host = host or "127.0.0.1"
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    authority = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return f"http://{authority}:{port}"


def http_json(base: str, path: str, key: str = "", timeout: float = 20):
    req = urllib.request.Request(base + path, headers={"Authorization": "Bearer " + key} if key else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def try_json(base: str, path: str, key: str = "", timeout: float = 20):
    try:
        return http_json(base, path, key, timeout)
    except Exception:                                       # noqa: BLE001 - a server that is not answering yet
        return None


def is_strata(base: str, key: str) -> bool:
    h = try_json(base, "/health", key, 5)
    return bool(h and h.get("service") == "strata")


def start_server(cfg_path: Path, port: int, gpu: str | None, log_path: Path):
    """The server with the model's own settings, logged to `log_path` (strata_bench.start_server, without the
    profile-save copy: a benchmark run keeps the user's saved expert profile out of it)."""
    cmd = [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "strata", "--config", str(cfg_path),
           "--port", str(port)]
    if gpu:
        cmd += ["--gpu", str(gpu)]
    logf = open(log_path, "w", encoding="utf-8", errors="replace")
    return subprocess.Popen(cmd, cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT)


def wait_ready(base: str, key: str, proc, timeout: float, log=print) -> bool:
    t0, last = time.time(), 0
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            return False
        h = try_json(base, "/health", key, 5)
        if h and h.get("service") == "strata" and h.get("loaded"):
            return True
        if time.time() - last > 30:
            log(f"  still loading ({int(time.time() - t0)} s) ...")
            last = time.time()
        time.sleep(3)
    return False


def stop_server(proc) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(90)
    except subprocess.TimeoutExpired:
        proc.kill()


# --------------------------------------------------------------------------------------------------------- one run
def model_of(cfg: dict, cfg_path: Path) -> str:
    """The model name a run is filed under: the config's `model_name` (what the server serves), else its tag."""
    name = str(cfg.get("model_name") or "").strip()
    if name:
        return name
    stem = Path(cfg_path).stem
    return stem[len("strata-"):] if stem.startswith("strata-") else stem


def safe_name(text: str, limit: int = 80) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", str(text or "").strip()).strip("-")
    return s[:limit].strip("-") or "model"


def run_folder(base: Path, benchmark: str, model: str) -> Path:
    """Where one run's answers and score are kept: <base>/benchmark/runs/<benchmark>/<model>/."""
    return base / "benchmark" / "runs" / safe_name(benchmark, 40) / safe_name(model)


def newest_run(base: Path, benchmark: str, model: str) -> Path | None:
    """The newest run folder of this benchmark and model (by run.json's `at`, then the folder name)."""
    parent = run_folder(base, benchmark, model)
    if not parent.is_dir():
        return None
    best, best_key = None, ""
    for d in parent.iterdir():
        if not d.is_dir():
            continue
        try:
            meta = json.loads((d / "run.json").read_text(encoding="utf-8"))
            key = str(meta.get("at") or d.name)
        except (OSError, ValueError):
            key = d.name
        if key > best_key:
            best, best_key = d, key
    return best


def score_of(folder: Path, benchmark: str) -> dict:
    """The score file a run wrote (score_<benchmark>.json), {} when there is none."""
    p = Path(folder) / f"score_{benchmark}.json"
    try:
        s = json.loads(p.read_text(encoding="utf-8"))
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


def keep_run(out: Path, base: Path, benchmark: str, model: str, meta: dict) -> Path:
    """Copy the benchmark's own output (raw/, status.json, score_*.json) into a run folder of its own and write
    run.json.  The upstream scripts write into the --out folder they are given; here every run is kept under
    benchmark/runs/<benchmark>/<model>/<time>/ so that the runs of the other models of the same benchmark stay
    beside it, and --compare can read them."""
    stamp = meta.get("stamp") or {}
    # the folder the script writes into is <base>/benchmark/runs/.work/<benchmark>/<model>/<time>: the kept folder
    # drops the .work step and keeps that time, so a rerun of the same minute files over its own run
    work = Path(out)
    time_part = work.name if len(work.parts) > 1 else ""
    dest = run_folder(base, benchmark, model) / safe_name(time_part or
                                                         datetime.datetime.now(datetime.timezone.utc)
                                                         .strftime("%Y%m%dT%H%M%SZ"), 40)
    dest.mkdir(parents=True, exist_ok=True)
    keep = [p for p in work.iterdir() if p.name in ("raw", "status.json") or p.name.startswith("score_")]
    for p in keep:
        target = dest / p.name
        if p.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(p, target)
        else:
            shutil.copy2(p, target)
    score = score_of(dest, benchmark)
    run = {"benchmark": benchmark, "model": model, "at": datetime.datetime.now(datetime.timezone.utc)
           .isoformat(timespec="seconds"),
           "repo": stamp.get("repo") or REPO_URL, "commit": stamp.get("commit") or REPO_PIN,
           "config": str(meta.get("config") or ""), "server": str(meta.get("server") or ""),
           "flags": meta.get("flags") or {}, "score": score,
           "mean_accuracy": score.get("mean"), "n": score.get("n"), "errors": score.get("errors"),
           "truncated": score.get("truncated"),
           "mean_output_tokens": score.get("mean_output_tokens"), "elapsed_s": meta.get("elapsed_s")}
    (dest / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    return dest


def _inside(path: Path, base: Path) -> bool:
    try:
        Path(path).relative_to(base)
        return True
    except ValueError:
        return False


# --------------------------------------------------------------------------------------------------------- run one
def run_one(base: Path, benchmark: str, cfg_path: Path | None, cfg: dict, api_key: str = "", url: str = "",
            model: str = "", flags: list[str] | None = None, gpu: str | None = None,
            ready_timeout: float = 3600, say=print, env_extra: dict | None = None) -> dict:
    """One benchmark against one model: start the server (unless --url), run the script, keep the answers.
    Returns {"folder", "score", "returncode", "started", "log"}."""
    benchmark = safe_name(benchmark, 40).lower().removesuffix(".py")
    script = repo_folder(base) / f"{benchmark}.py"
    if not script.is_file():
        raise FileNotFoundError(f"{REPO_URL}: {benchmark} is not in the local copy ({repo_folder(base)}) - "
                                f"fetch it first (setup's --bench does that)")
    model = model or (model_of(cfg, cfg_path) if cfg_path else "model")
    log_path = base / "benchmark" / "logs" / f"{benchmark}-{safe_name(model)}-{int(time.time())}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # the upstream script writes into its own --out folder; a private one keeps this run apart, and keep_run()
    # files its answers and score under benchmark/runs/<benchmark>/<model>/<time>/
    out = base / "benchmark" / "runs" / ".work" / safe_name(benchmark, 40) / safe_name(model) / \
        datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)
    started, proc = False, None
    t0 = time.time()
    try:
        if url:
            base_url = url.rstrip("/")
            if not is_strata(base_url, api_key):
                raise RuntimeError(f"no Strata server answers at {base_url} (give --url of a running one)")
        else:
            if cfg_path is None:
                raise RuntimeError("no Strata model is set up here: run START-HERE.bat first, or pass --url")
            port = int(cfg.get("port") or 8080)
            base_url = server_base(cfg.get("host"), port)
            if is_strata(base_url, api_key):
                say(f"  Using the Strata server already running at {base_url}.")
            else:
                say(f"  Starting {Path(cfg_path).name} on port {port} (loading takes 1-3 minutes; the PC may be slow "
                    f"meanwhile) ...")
                proc = start_server(cfg_path, port, gpu, log_path)
                started = True
                if not wait_ready(base_url, api_key, proc, ready_timeout, say):
                    tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:] \
                        if log_path.exists() else []
                    raise RuntimeError("the server did not become ready; last log lines:\n" + "\n".join(tail))
        api_base = base_url + "/v1" if not base_url.endswith("/v1") else base_url
        cmd = [sys.executable, str(script), "--api-base", api_base, "--model", model, "--out", str(out)]
        cmd += [str(x) for x in (flags or [])]
        say(f"  Running {benchmark}.py against {api_base} (model: {model}) ...")
        env = {**os.environ, "API_BASE": api_base, "MODEL": model, "PYTHONUTF8": "1"}
        if api_key:
            env["API_KEY"] = api_key
        env.update(env_extra or {})
        with open(log_path, "a", encoding="utf-8", errors="replace") as logf:
            rc = subprocess.run(cmd, cwd=str(repo_folder(base)), env=env, stdout=logf,
                                stderr=subprocess.STDOUT).returncode
        meta = {"config": str(cfg_path), "server": api_base, "flags": flags or [], "stamp": read_stamp(base),
                "elapsed_s": round(time.time() - t0, 1)}
        dest = keep_run(out, base, benchmark, model, meta)
        score = score_of(dest, benchmark)
        mean = score.get("mean")
        got = f"mean accuracy {mean:.2f}%" if isinstance(mean, (int, float)) else "no score file"
        say(f"  {benchmark}: {got} (n={score.get('n')}, errors={score.get('errors')}) -> {dest}")
        if rc:
            say(f"  {benchmark}.py exited {rc}: see {log_path}")
        return {"folder": dest, "score": score, "returncode": rc, "started": started, "log": log_path}
    finally:
        if started:
            stop_server(proc)


# --------------------------------------------------------------------------------------------------------- compare
def runs_index(base: Path) -> dict[str, dict[str, list[Path]]]:
    """{benchmark: {model: [newest run folder, ... newest first]}} over <base>/benchmark/runs/."""
    root = base / "benchmark" / "runs"
    out: dict[str, dict[str, list[Path]]] = {}
    if not root.is_dir():
        return out
    for bench in sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")):
        for model in sorted(d for d in bench.iterdir() if d.is_dir()):
            runs = [d for d in model.iterdir() if d.is_dir() and (d / "run.json").is_file()]
            if runs:
                runs.sort(key=lambda d: str(json.loads((d / "run.json").read_text(encoding="utf-8")).get("at")
                                            or d.name), reverse=True)
                out.setdefault(bench.name, {})[model.name] = runs
    return out


def compare(base: Path, benchmark: str = "", model: str = "") -> list[dict]:
    """Every kept run's own score, newest first: the table --compare prints (one row per run)."""
    index = runs_index(base)
    rows = []
    for bench, models in index.items():
        if benchmark and safe_name(benchmark, 40).lower().removesuffix(".py") != safe_name(bench, 40).lower():
            continue
        for name, runs in models.items():
            if model and safe_name(model) != name:
                continue
            for run in runs:
                try:
                    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    meta = {}
                rows.append({"benchmark": bench, "model": name, "at": meta.get("at") or run.name,
                             "commit": meta.get("commit"), "mean": meta.get("mean_accuracy"),
                             "n": meta.get("n"), "errors": meta.get("errors"),
                             "truncated": meta.get("truncated"), "tokens": meta.get("mean_output_tokens"),
                             "folder": str(run)})
    rows.sort(key=lambda r: (r["benchmark"], str(r["model"]), str(r["at"])), reverse=True)
    return rows


def compare_table(rows: list[dict]) -> str:
    """A plain-text table of compare()'s rows."""
    if not rows:
        return "  (nothing kept yet)"
    lines = [f"  {'benchmark':<12} {'model':<34} {'mean %':>8} {'n':>6} {'err':>4} {'trunc':>6}  {'at':<20}"]
    for r in rows:
        mean = r["mean"]
        lines.append(f"  {r['benchmark']:<12} {r['model'][:34]:<34} "
                     f"{('%.2f' % mean) if isinstance(mean, (int, float)) else '-':>8} "
                     f"{str(r['n'] or '-'):>6} {str(r['errors'] or '-'):>4} {str(r['truncated'] or '-'):>6}  "
                     f"{str(r['at'])[:19]:<20}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run a Benchmark_configs benchmark against a Strata model and keep it "
                                             "(see the top of this file).")
    ap.add_argument("--config", help="the model config to run (default: the newest strata-*.json of this folder)")
    ap.add_argument("--url", help="use the server already running at this address (http://127.0.0.1:8080) instead "
                                  "of starting one")
    ap.add_argument("--gpu", help="start the server on this GPU only (as the server's --gpu)")
    ap.add_argument("--api-key", default=os.environ.get("STRATA_KEY", ""),
                    help="the server's API key, if it has one (or STRATA_KEY)")
    ap.add_argument("--data-dir", help="where the benchmark files and the runs go (default: the data folder)")
    ap.add_argument("--bench", help="which benchmark: " + ", ".join(BENCHMARKS))
    ap.add_argument("--flag", action="append", default=[], metavar="FLAG",
                    help="an argument the benchmark script takes (--seeds 0, --limit 2 --seeds 0 is a smoke test)")
    ap.add_argument("--rev", default=REPO_PIN, help="the Benchmark_configs revision to use (default: the pin)")
    ap.add_argument("--ready-timeout", type=float, default=3600, help="seconds to wait for the model to load")
    ap.add_argument("--list", action="store_true", help="list the kept runs and the available benchmarks, and stop")
    ap.add_argument("--compare", action="store_true", help="print the kept runs' scores side by side and stop")
    a = ap.parse_args(argv)
    base = Path(a.data_dir) if a.data_dir else data_folder(load_settings(), default=ROOT.parent / "Strata-data")
    if a.list or a.compare:
        if a.list:
            stamp = read_stamp(base)
            print(f"  {REPO_URL} @ {(stamp.get('commit') or REPO_PIN)[:12]}"
                  f"{'' if stamp.get('commit') else ' (not fetched here yet)'}")
            print("  Benchmarks: " + (", ".join(benchmarks_of(base)) or "(fetch them: setup --bench)"))
            for bench, models in runs_index(base).items():
                for name, runs in models.items():
                    print(f"  {bench:<12} {name:<34} {len(runs)} run(s), newest {runs[0].name}")
        else:
            print(compare_table(compare(base)))
        return 0
    if not a.bench:
        ap.error("--bench NAME is needed (or --list / --compare). Available: " + ", ".join(BENCHMARKS))
    found = find_configs()
    cfg_path = Path(a.config) if a.config else (found[0] if found else None)
    if not a.url and (cfg_path is None or not cfg_path.is_file()):
        print("No Strata model is set up in this folder: run START-HERE.bat first, or give --url of a running "
              "server.", file=sys.stderr)
        return 2
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig")) if cfg_path else {}
    key = a.api_key or usable_key(cfg.get("api_key"))
    try:
        fetch(base, a.rev)
        result = run_one(base, a.bench, cfg_path, cfg, api_key=key, url=a.url or "", gpu=a.gpu,
                         ready_timeout=a.ready_timeout, flags=a.flag)
    except Exception as e:                                  # noqa: BLE001 - said, not a traceback
        print(f"  [X]  {e}", file=sys.stderr)
        return 1
    return 0 if result["returncode"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())