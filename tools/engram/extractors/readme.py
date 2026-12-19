"""The README.md / README_org.md extractor of the Engramer generator.

Takes, when the files are there: the title line, description lines, Markdown table rows
(header + data), bullet list items under feature-ish headings, and "key: value" lines.
A missing file or a README with no structure yields an empty list - it never raises.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import Fact, FEATURE_HEADINGS, KEY_VALUE, clean_line, is_code_fence, strip_heading

#: Files read, in this order, when they exist (both may be absent).
README_FILES = ("README.md", "README_org.md")

#: A Markdown table separator row (`|---|---|`, `:--:`, ...).
TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}?:?\s*(\|\s*:?-{3,}?:?\s*)*\|?\s*$")

#: The longest fact line kept (a table row or bullet can be long; a whole paragraph is not a fact).
MAX_FACT_LEN = 300

#: An inline code span: one run of backticks and the text between them (`` `x` `` or
#: `` ``x` ``).  A pipe inside such a span belongs to the cell (the README's
#: `` `<|message_system|>tool_declare` `` is one cell, not four).
CODE_SPAN = re.compile(r"(`+)(?:.+?)\1", re.DOTALL)


def split_table_row(line: str) -> list[str] | None:
    """The cleaned cells of one Markdown table row, or None when the row has a cell that
    would be empty after cleaning.

    Plain ``line.split("|")`` cuts a cell that contains a pipe inside an inline code span
    (the o200k special tokens are written as ``<|message_system|>`` and the README keeps
    them in backticks), which yields fragments ("the tool declaration (", "message_system",
    …) instead of the cell.  The row is therefore split on the pipes that are NOT inside a
    code span: the leading/trailing bars are removed, the remaining text is walked span by
    span, and only the pipes between spans become cell borders.  Each cell is then cleaned
    (backticks stripped, markers removed) by `clean_line`.

    A ``\\|`` (backslash-escaped pipe) is Markdown's own "a literal pipe inside a cell", as
    this README writes it in ``on\\|off`` or ``<auto\\|on\\|off>`` rows: it does not split a
    cell and the backslash is dropped.  An escaped pipe inside a code span stays as the
    span holds it, and the row keeps the escaped form when the cell is cleaned anyway.
    """
    body = line
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    cells: list[str] = []
    current: list[str] = []
    i = 0
    while i < len(body):
        m = CODE_SPAN.match(body, i)
        if m:
            current.append(m.group(0))          # the whole span stays in the cell
            i = m.end()
            continue
        ch = body[i]
        if ch == "\\" and i + 1 < len(body) and body[i + 1] == "|":
            current.append("|")                 # an escaped pipe: part of the cell
            i += 2
            continue
        if ch == "|":
            cells.append("".join(current))
            current = []
        else:
            current.append(ch)
        i += 1
    cells.append("".join(current))
    cleaned = [clean_line(c) for c in cells]
    if any(not c for c in cleaned):
        return None
    return cleaned


def extract(repo: Path, name: str) -> list[Fact]:
    """Every fact of one README file (`name` = "README.md" / "README_org.md"). Empty when
    the file is absent, unreadable, or holds nothing structured."""
    path = repo / name
    if not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return parse(text, name)


def parse(text: str, name: str) -> list[Fact]:
    """Parse README markdown text into facts. Source label is the file name."""
    facts: list[Fact] = []
    seen: set[tuple[str, str]] = set()

    def add(subject: str, value: str) -> None:
        subject, value = subject.strip(), value.strip()
        if not subject or not value or (subject, value) in seen:
            return
        if len(value) > MAX_FACT_LEN or len(subject) > 120:
            return
        seen.add((subject, value))
        facts.append(Fact(subject, value, name))

    in_table = False
    header_cells: list[str] | None = None
    heading = ""          # the nearest heading above the current line
    heading_word = ""     # first word of the heading, for the feature check
    in_code = False
    lines = text.splitlines()
    title_taken = False

    for raw in lines:
        if is_code_fence(raw):
            in_code = not in_code
            in_table = False
            header_cells = None
            continue
        if in_code:
            continue

        # ---- Markdown table rows: header + separator + data rows become facts
        if raw.strip().startswith("|") and raw.strip().endswith("|"):
            cells = split_table_row(raw.strip())
            if cells is None:
                in_table = False
                header_cells = None
                continue
            if TABLE_SEPARATOR.match(raw):
                continue                                    # the `|---|---|` line itself
            if header_cells is None:
                header_cells = cells
                in_table = True
                continue
            # data row: join it with its header ("column: value" per cell)
            in_table = True
            for col, cell in zip(header_cells, cells):
                if col and cell:
                    add(f"table {name} ({col})", cell)
            continue
        in_table = False
        header_cells = None

        # ---- headings: track the current one for the feature check
        h = strip_heading(raw)
        if h:
            heading = h
            heading_word = re.split(r"[\s:,(]", h, 1)[0].lower() if h else ""
            if not title_taken:                            # the first heading is the title
                add(f"{name} title", h)
                title_taken = True
            continue

        line = clean_line(raw)
        if not line:
            continue

        # ---- "key: value" style lines (skip markdown links, fenced blocks, list rows)
        m = KEY_VALUE.match(raw)
        if m:
            key, value = m.group(1), m.group(2)
            if "http" in key or "|" in key or len(value) < 2:
                continue
            add(key, value)
            continue

        # ---- bullet list items: kept when the heading above is feature-ish, or when
        # the bullet is a short statement (a README without structure still yields them)
        if re.match(r"^\s{0,3}[-*+]\s+", raw):
            featureish = bool(FEATURE_HEADINGS.match(heading_word))
            if featureish or len(line) <= 80:
                subject = f"{name} bullet ({heading or 'general'})"
                add(subject, line)
            continue

        # ---- description lines: short prose lines directly under the title heading
        if heading and not title_taken:
            pass
        if heading and heading_word and not title_taken and len(line) < 200 and re.search(r"[.!?]$", line):
            add(f"{name} description", line)
            title_taken = True

    return facts