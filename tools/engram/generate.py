"""The glue of the Engramer generator: facts + tokenizer -> fitted EngramAdapter.

Kept out of `main.py` so it stays testable and reusable: `build()` expands the facts
into documents (`templates.py`), tokenizes them, fits the adapter (`EngramAdapter.fit_texts`)
and returns it.  The caller (`main.py`) saves the result and writes the manifest.
"""
from __future__ import annotations

from pathlib import Path

from .extractors import Fact
from . import templates

#: The repository root (…/tools/engram/generate.py -> …).  The data-folder candidates
#: and the checkout's own Strata-data/ are looked up from it.
REPO_ROOT = Path(__file__).resolve().parent.parent.parent

#: The install hint of the engramer package (printed when the import fails).
ENGRAMER_INSTALL_HINT = "pip install git+https://github.com/Summer110622/Engramer.git"


class MissingDependency(Exception):
    """A dependency the tool cannot work without (engramer / transformers)."""


def load_engramer():
    """Import engramer.EngramAdapter; raise MissingDependency with a one-line hint."""
    try:
        from engramer import EngramAdapter        # noqa: PLC0415
    except ImportError as exc:
        raise MissingDependency(
            f"the 'engramer' package is not available ({exc}); install it with: {ENGRAMER_INSTALL_HINT}"
        ) from exc
    return EngramAdapter


#: A repaired copy of a Strata tokenizer folder is written into the Strata data folder
#: (the owner's, not the checkout's), next to the other installed files.
_REPAIRED_NAME = "engram-tokenizer"


def _data_folder() -> Path:
    """The Strata data folder the repaired tokenizer is written into: STRATA_DATA when
    the owner set it, else the first candidate that holds a `packs/` folder (the checkout's
    own `Strata-data/` included), else the user's home folder.

    The candidate list matches `main.candidate_data_folders()` so a run never writes the
    repair somewhere a later run would not look for it.
    """
    import os

    env = os.environ.get("STRATA_DATA", "").strip()
    if env:
        return Path(env)
    for base in (REPO_ROOT / "Strata-data", Path.home() / "Strata-data"):
        if (base / "packs").is_dir():
            return base
    return Path.home() / "Strata-data"


def _repair_strata_tokenizer(folder: Path, out: Path) -> None:
    """Write a full HF `tokenizer.json` (and a `chat_template.jinja` next to it) into
    `out` from a Strata packs/…/tokenizer folder: vocab.json (token -> id), merges.txt
    and token_type.json - Strata's own layout, the one tools/inkling_tokenizer.convert()
    writes from an HF tokenizer.json.  The repair runs that conversion backwards: the
    vocab pairs back into `model.vocab`, the merges back into `model.merges`, the
    token_type ids 3/4 back into `added_tokens`, and the pre-tokenizer is the o200k rule
    the folder's placeholder declares.  A folder without token_type.json gets an empty
    `added_tokens` list (the ids and the merges are what the fit uses).
    """
    import json

    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    merges = [m for m in (folder / "merges.txt").read_text(encoding="utf-8").split("\n") if m.strip()]
    ids_to_tokens = {int(i): t for t, i in vocab.items()}
    base = {t: int(i) for t, i in vocab.items()}
    added: list[dict] = []
    types: list[int] | None = None
    if (folder / "token_type.json").is_file():
        types = json.loads((folder / "token_type.json").read_text(encoding="utf-8"))
    if types:
        for aid, kind in enumerate(types):
            if kind in (3, 4) and aid in ids_to_tokens:   # 3 = special, 4 = added
                # The tokenizers-rs AddedToken serializer reads single_word / lstrip /
                # rstrip / normalized; a missing one fails the whole file's load
                # ("missing field `single_word`"), so they are all written.
                added.append({"id": aid, "content": ids_to_tokens[aid], "special": kind == 3,
                              "single_word": False, "lstrip": False, "rstrip": False,
                              "normalized": True})
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenizer.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "truncation": None,
                "padding": None,
                "added_tokens": added,
                "normalizer": None,
                "pre_tokenizer": {
                    "type": "Sequence",
                    "pretokenizers": [
                        # The tokenizers-rs Split serializer reads `single_word`, not
                        # `invert` (tokenizers 0.2x); both are written so the file loads
                        # on either side.  The rule is the o200k split rule the Strata
                        # folder declares (terminal/tools/strata_tokenizer.O200K_PATTERN).
                        {"type": "Split", "pattern": {"Regex": r"(?i)\p{N}{1,3}|[^\p{N}\p{M}]+"},
                         "behavior": "Isolated", "invert": False, "single_word": False},
                        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
                    ],
                },
                "post_processor": None,
                "decoder": None,
                "model": {
                    "type": "BPE",
                    "dropout": None,
                    "unk_token": None,
                    "continuing_subword_prefix": None,
                    "end_of_word_suffix": None,
                    "fuse_unk": False,
                    "vocab": base,
                    "merges": [m.split() for m in merges],
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    tmpl = folder / "chat_template.jinja"
    if not tmpl.is_file() and folder.parent.name == "tokenizer":
        tmpl = folder.parent.parent / "chat_template.jinja"
    if tmpl.is_file():
        (out / "chat_template.jinja").write_text(tmpl.read_text(encoding="utf-8"), encoding="utf-8")


def _repaired_tokenizer_folder(source: str) -> Path | None:
    """Repair a local Strata packs/…/tokenizer folder into `<data>/engram-tokenizer/` and
    return its path, or None when the folder is not a Strata one (or cannot be repaired).

    The Strata layout (vocab.json + merges.txt + token_type.json + a small placeholder
    tokenizer.json) is not a Hugging Face layout: AutoTokenizer reads it as a GPT-2
    tokenizer and fails on the placeholder.  The repair writes a full tokenizer.json from
    those files (see `_repair_strata_tokenizer`) into the data folder, which
    AutoTokenizer then reads; a later run reuses the copy.  Nothing of this runs for a
    plain HF layout or a remote model id.
    """
    path = Path(source).expanduser()
    if not path.is_dir() or not (path / "vocab.json").is_file() or not (path / "merges.txt").is_file():
        return None
    out = _data_folder() / _REPAIRED_NAME
    if (out / "tokenizer.json").is_file():
        return out                                   # an earlier repair: reuse it
    try:
        _repair_strata_tokenizer(path, out)
    except Exception:
        return None
    return out if (out / "tokenizer.json").is_file() else None


def load_tokenizer(source: str):
    """Load a tokenizer through transformers.AutoTokenizer; raise MissingDependency on failure.

    A local Strata packs/…/tokenizer folder that AutoTokenizer cannot read as-is is
    repaired once into the data folder (see `_repaired_tokenizer_folder`) and loaded
    from there; a plain HF layout and a remote model id are loaded directly.
    """
    try:
        from transformers import AutoTokenizer    # noqa: PLC0415
    except ImportError as exc:
        raise MissingDependency(
            f"the 'transformers' package is not available ({exc}); install it with: pip install transformers"
        ) from exc
    try:
        return AutoTokenizer.from_pretrained(source)
    except Exception as exc:                       # a bad path, no network for an HF id, ...
        repaired = _repaired_tokenizer_folder(source)
        if repaired is None:
            raise MissingDependency(f"the tokenizer could not be loaded from {source!r}: {exc}") from exc
        try:
            return AutoTokenizer.from_pretrained(str(repaired))
        except Exception as exc2:
            raise MissingDependency(
                f"the tokenizer could not be loaded from {source!r}: {exc}; "
                f"the repaired copy at {repaired} failed too: {exc2}"
            ) from exc2


def documents_for(facts: list[Fact], repo: str = "") -> list[str]:
    """The training documents of `facts` (templates.py expansion). Testable without engramer."""
    return templates.expand(facts, repo=repo)


def build(facts: list[Fact], tokenizer, repo: str = ""):
    """Fit an EngramAdapter on the facts' documents and return it.

    `EngramAdapter.fit_texts()` takes the document strings and tokenizes them itself
    (add_special_tokens=False, no padding).  The caller decides what to save (see
    `main.py`); this function only fits.
    """
    EngramAdapter = load_engramer()
    docs = documents_for(facts, repo=repo)
    if not docs:
        raise MissingDependency("no facts were extracted, so there is nothing to fit")
    return EngramAdapter.fit_texts(docs, tokenizer)


def output_dir(root: Path, slug: str) -> Path:
    """tools/engram/data/<slug>/ - the generated memory folder of one repository."""
    return root / "tools" / "engram" / "data" / slug