"""tools/engram/main.py - the CLI entry point of the Engramer repo-memory generator.

    engram_build.bat <local-repo-path> [--tokenizer PATH_OR_HF_ID] [--include-machine-spec|--no-machine-spec] [--out DIR]

Builds a `.safetensors` suffix-to-logit memory for a local git repository (the file the
engine's `--engram` flag reads, engine/src/inkling2/ink_engram.h): extracts facts from
the repository (README, CHANGELOG, git log), optionally adds this machine's spec,
paraphrases every fact into training documents (templates.py), fits them with
EngramAdapter.fit_texts() and writes the result to `tools/engram/data/<slug>/` together
with a `facts.txt` manifest of everything that went in.

Never clones anything, never touches the C++ build, and needs only: `engramer` (the
memory fit), `transformers` (the tokenizer) and Python's standard library.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

#: This package's folder (…/tools/engram) and the repository root (two levels up).
PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.engram import generate, machine_spec          # noqa: E402
from tools.engram.extractors import Fact                 # noqa: E402
from tools.engram.extractors import changelog, git_log, readme  # noqa: E402

#: The fallback tokenizer source when --tokenizer is not given.  The Inkling-2-Mini
#: o200k vocabulary is what the engine's --engram flag is built for; the public HF
#: repository of the model carries the tokenizer files (thinkingmachines/Inkling-2-Mini).
DEFAULT_TOKENIZER = "thinkingmachines/Inkling-2-Mini"

#: The data folders searched for a local PHOTON tokenizer (the Strata packs folder an
#: installed PHOTON container carries): STRATA_DATA when the owner set it, the checkout's
#: own Strata-data/, and the user's home folder.  The first that holds the files wins;
#: a machine without them falls through to the run config below, then to DEFAULT_TOKENIZER.
PHOTON_TOKENIZER = "packs/inkling-2-mini-photon-inkling2-mini-unlock-photon/tokenizer"

#: The run configs of an installed PHOTON container name their own tokenizer folder with
#: the absolute path setup.py wrote ("tokenizer" key, e.g. D:\…\packs\<container>\tokenizer).
#: That folder is "the Inkling-2-Mini tokenizer path this repo already uses for PHOTON",
#: so it is the first default candidate on a machine that has the container installed.
#: A run config without a readable "tokenizer" folder is simply skipped.
RUN_CONFIG_GLOB = "terminal/strata-inkling-*.json"


def candidate_data_folders() -> list[Path]:
    """The Strata data folders a local PHOTON tokenizer may sit in (in order)."""
    bases: list[Path] = []
    env = os.environ.get("STRATA_DATA", "").strip()
    if env:
        bases.append(Path(env))
    bases.append(REPO_ROOT / "Strata-data")
    bases.append(Path.home() / "Strata-data")
    return bases


def run_config_tokenizer() -> str | None:
    """The "tokenizer" folder of an installed PHOTON run config in this checkout, when it
    exists and holds a Strata tokenizer folder (vocab.json + merges.txt).  setup.py writes
    the folder as an absolute path into `terminal/strata-inkling-<container>.json`; this
    resolves the same source without hardcoding a machine-specific path.  The folder is
    Strata's own layout, so `generate.load_tokenizer()` repairs it when it loads it."""
    import json

    for cfg in sorted(REPO_ROOT.glob(RUN_CONFIG_GLOB)):
        try:
            data = json.loads(cfg.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        tok = str(data.get("tokenizer") or "")
        if tok and (Path(tok) / "vocab.json").is_file():
            return tok
    return None


def default_tokenizer(candidates: list[Path]) -> str:
    """The tokenizer source when --tokenizer is not given, in order: the "tokenizer"
    folder of an installed PHOTON run config in this checkout, the first candidate data
    folder that holds the PHOTON packs folder, else the public Inkling-2-Mini HF
    repository (the o200k vocabulary the --engram memory is built for)."""
    from_config = run_config_tokenizer()
    if from_config:
        return from_config
    for base in candidates:
        folder = base / PHOTON_TOKENIZER
        if (folder / "vocab.json").is_file():
            return str(folder)
    return DEFAULT_TOKENIZER

#: The name of the memory file save_pretrained() writes (engramer's own constant name).
MEMORY_FILE = "engramer.safetensors"


def die(message: str, code: int = 1) -> None:
    """One plain error line, non-zero exit - the tool's failure style (no traceback)."""
    print(f"engram: {message}", file=sys.stderr)
    raise SystemExit(code)


# --------------------------------------------------------------------------- validation


def validate_repo(raw: str) -> Path:
    """The local git repository `raw` names, or a clear error (never a URL, never a clone)."""
    if raw.lower().startswith(("http://", "https://")):
        die(f"{raw!r} looks like a URL: give the path of an already-cloned repository "
            "(this tool never clones anything)")
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        die(f"{path} does not exist")
    if not path.is_dir():
        die(f"{path} is not a directory")
    if not (path / ".git").exists():
        die(f"{path} is not a git repository (no .git folder)")
    return path


def repo_slug(path: Path) -> str:
    """The filesystem-safe slug of the repository: the origin remote's owner/name, else
    the folder name (e.g. "Strata-SM_86-PHOTON", "komga-Lite")."""
    url = ""
    try:
        out = subprocess.run(["git", "-C", str(path), "remote", "get-url", "origin"],
                             capture_output=True, timeout=30, check=False)
        if out.returncode == 0:
            url = out.stdout.decode("utf-8", errors="replace").strip()
    except (OSError, subprocess.TimeoutExpired):
        url = ""
    name = ""
    if url:
        name = re.sub(r"\.git$", "", url.rstrip("/").split("/")[-1] or "")
    name = name or path.name
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.") or path.name


# --------------------------------------------------------------------------- machine spec


def machine_spec_answered(flag: bool | None) -> bool:
    """True when the machine spec goes in: a CLI flag wins; otherwise a plain y/n
    question (default no) when stdin is a TTY, and "no" when it is not (no hang)."""
    if flag is True:
        return True
    if flag is False:
        return False
    if not sys.stdin.isatty():
        return False
    try:
        answer = input("Include this machine's hardware spec (CPU / RAM / GPU) as facts? [y/N] ")
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes", "ja", "はい")


# --------------------------------------------------------------------------- the steps


def extract_facts(repo: Path) -> tuple[list[Fact], Counter]:
    """Every repository fact: readme, changelog, git log. Returns the facts and a
    {source: count} tally for the summary."""
    facts: list[Fact] = []
    for name in readme.README_FILES:
        facts += readme.extract(repo, name)
    facts += changelog.extract(repo, changelog.CHANGELOG_FILE)
    facts += git_log.extract(repo)
    return facts, Counter(f.source for f in facts)


def write_manifest(out: Path, facts: list[Fact], slug: str, repo: Path) -> Path:
    """facts.txt: every fact that went in (subject | value | source), for a human review."""
    manifest = out / "facts.txt"
    lines = [f"# Engramer repo memory for {slug} ({repo}) - every fact used, for review.",
             f"# {len(facts)} facts, {len(facts) * 2}-{len(facts) * 4} training documents.", ""]
    for f in facts:
        lines.append(f"{f.subject}\t{f.value}\t{f.source}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="engram_build",
        description="Build an Engramer suffix-to-logit memory from a local git repository "
                    "(a .safetensors file for the engine's --engram flag).",
        epilog="Examples:\n"
               "  engram_build.bat C:\\path\\to\\komga-Lite\n"
               "  engram_build.bat . --no-machine-spec --tokenizer thinkingmachines/Inkling-2-Mini\n"
               "The tokenizer flag takes a local path or a Hugging Face model id "
               f"(default: {DEFAULT_TOKENIZER}).",
    )
    ap.add_argument("repo", metavar="REPO_PATH", help="a local path of an already-cloned git repository (never a URL)")
    ap.add_argument("--tokenizer", default=None, metavar="PATH_OR_HF_ID",
                    help="the tokenizer source: a local directory/file or an HF model id "
                         f"(default: {DEFAULT_TOKENIZER}, the Inkling-2-Mini o200k vocabulary "
                         "the engine's --engram memory is built for, or a local PHOTON "
                         "tokenizer folder when a Strata data folder holds one)")
    ap.add_argument("--out", metavar="DIR", help="output directory (default: tools/engram/data/<repo-slug>/)")
    spec = ap.add_mutually_exclusive_group()
    spec.add_argument("--include-machine-spec", dest="machine_spec", action="store_true", default=None,
                      help="also extract this machine's CPU / RAM / GPU as facts")
    spec.add_argument("--no-machine-spec", dest="machine_spec", action="store_false",
                      help="skip the machine-spec question (for scripting)")
    args = ap.parse_args(argv)

    repo = validate_repo(args.repo)
    slug = repo_slug(repo)
    out = Path(args.out).expanduser().resolve() if args.out else PKG_DIR / "data" / slug
    tokenizer_source = args.tokenizer or default_tokenizer(candidate_data_folders())

    # ---- facts
    facts, tally = extract_facts(repo)
    included_spec = machine_spec_answered(args.machine_spec)
    if included_spec:
        facts += machine_spec.detect()
        facts += [Fact("machine OS", machine_spec.os_description(), "machine-spec")]
        tally = Counter(f.source for f in facts)

    if not facts:
        die(f"no facts were extracted from {repo} (nothing readable: no README, no CHANGELOG, no git history)")

    # ---- dependencies (clear one-line errors, never a traceback)
    try:
        tokenizer = generate.load_tokenizer(tokenizer_source)
    except generate.MissingDependency as exc:
        die(str(exc))
    try:
        EngramAdapter = generate.load_engramer()
    except generate.MissingDependency as exc:
        die(str(exc))

    # ---- fit, save, manifest
    try:
        adapter = generate.build(facts, tokenizer, repo=slug)
    except generate.MissingDependency as exc:
        die(str(exc))
    out.mkdir(parents=True, exist_ok=True)
    adapter.save_pretrained(out)
    manifest = write_manifest(out, facts, slug, repo)
    memory = out / MEMORY_FILE

    # ---- summary
    print(f"engram: {slug} - {len(facts)} facts extracted:")
    for source, count in sorted(tally.items()):
        print(f"  {source}: {count}")
    print(f"  machine spec: {'included' if included_spec else 'not included'}")
    print(f"  documents: {len(generate.documents_for(facts, repo=slug))}")
    print(f"  output: {memory}")
    print(f"  manifest: {manifest}")
    print(f"  use it with:  --engram {memory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())