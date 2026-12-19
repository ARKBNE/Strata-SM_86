"""The shared `Fact` dataclass of the Engramer generator and the fact-extraction helpers.

`Fact(subject, value, source)`: `source` names the extractor / file it came from
(`"readme"`, `"changelog"`, `"git"`, `"machine-spec"`) - for the traceability line in
`facts.txt` and for debugging, not used in training itself.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Fact:
    """One durable fact extracted from a repository (or from this machine)."""

    subject: str
    value: str
    source: str


#: Headings that carry feature / usage information worth remembering (readme bullets
#: below such a heading are facts; bullets elsewhere are not).
FEATURE_HEADINGS = re.compile(
    r"^(feature|usage|use|what|how|quick\s*start|getting\s*started|install|requirement|"
    r"command|option|flag|argument|setting|configuration|model|tool|capability|memory|"
    r"engram|photons|engine|build|run|start)",
    re.IGNORECASE,
)

#: The "key: value" shape we take as a fact line (plain prose like "This is: fine" in a
#: sentence is skipped by the length / colon-position checks at the call site).
KEY_VALUE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _\-/.]{1,60}?)\s*:\s*(.+?)\s*$")


def clean_line(text: str) -> str:
    """Strip one Markdown line to plain text: inline code backticks, bold/italic markers,
    leading bullet/list decoration and trailing whitespace. Returns "" for noise lines."""
    t = text.strip()
    t = re.sub(r"^\s{0,3}[-*+]\s+", "", t)          # bullet marker
    t = re.sub(r"^\s{0,3}\d+[.)]\s+", "", t)        # ordered list marker
    t = re.sub(r"^\s{0,3}>\s?", "", t)              # blockquote marker
    t = t.replace("`", "")
    t = t.replace("\\|", "|")                       # an escaped pipe is a literal pipe
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = re.sub(r"\*([^*]+)\*", r"\1", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)  # link text only
    return t.strip()


def strip_heading(text: str) -> str:
    """The heading text of a `#`/`##`/... line, or None when the line is not a heading."""
    m = re.match(r"^\s{0,3}(#{1,6})\s*(.+?)\s*#*\s*$", text)
    return clean_line(m.group(2)) if m else None


def is_code_fence(text: str) -> bool:
    """True for a ``` / ~~~ fence line (code blocks hold no facts)."""
    return bool(re.match(r"^\s{0,3}(```|~~~)", text))