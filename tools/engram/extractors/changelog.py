"""The CHANGELOG.md extractor of the Engramer generator.

Version headings and their immediate bullet points become facts of the shape
("version X changed: ...").  A missing file yields an empty list; it never raises.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import Fact, clean_line, is_code_fence

CHANGELOG_FILE = "CHANGELOG.md"

#: A version heading: `## [0.2.28] - 2026-12-16`, `## 0.2.28`, `## v0.2.28`, `## [Unreleased]`.
VERSION_HEADING = re.compile(r"^\s{0,3}#{1,4}\s*\[?(v?[\w.\-]+)\]?\s*(?:[-–(]\s*(.+?)\s*)?\]?")


def extract(repo: Path, name: str = CHANGELOG_FILE) -> list[Fact]:
    """Every fact of CHANGELOG.md. Empty when the file is absent. Never raises."""
    path = repo / name
    if not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return parse(text, name)


def parse(text: str, name: str) -> list[Fact]:
    """Parse a changelog text into facts: one fact per version per change bullet."""
    facts: list[Fact] = []
    seen: set[tuple[str, str]] = set()

    def add(subject: str, value: str) -> None:
        subject, value = subject.strip(), value.strip()
        if not subject or not value or (subject, value) in seen:
            return
        if len(value) > 300:
            return
        seen.add((subject, value))
        facts.append(Fact(subject, value, name))

    current: str | None = None
    in_code = False
    for raw in text.splitlines():
        if is_code_fence(raw):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = VERSION_HEADING.match(raw)
        if m:
            version = m.group(1)
            date = (m.group(2) or "").strip()
            current = f"version {version}" + (f" ({date})" if date else "")
            add(f"changelog: {current}", f"version {version} exists in {name}")
            continue
        if current is None:
            continue
        # bullet points immediately under the current version heading
        b = re.match(r"^\s{0,3}[-*+]\s+(.*)$", raw)
        if b:
            line = clean_line(b.group(1))
            if line:
                add(f"changelog: {current}", line)
    return facts