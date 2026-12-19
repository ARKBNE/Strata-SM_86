"""The git-log extractor of the Engramer generator.

Runs three bounded git commands in the target repository and turns their output into a
handful of durable facts: the current branch, the origin remote, and the most recent
commits (bounded to RECENT_COMMITS - a handful, not the whole history).

Every git call is wrapped in try/except: a missing git binary, a detached HEAD with no
branch, or a repository without an origin remote simply yields no facts for that item.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from . import Fact

#: The number of commits kept (a bounded, small set of durable facts).
RECENT_COMMITS = 10

#: How many commits `git log` asks for (a little margin over RECENT_COMMITS).
LOG_QUERY_COUNT = 50


def extract(repo: Path) -> list[Fact]:
    """The git facts of `repo` (an already-cloned path with a `.git`). Never raises."""

    def git(*args: str) -> str:
        """git -C repo <args>, stdout as text; "" when git is missing or the command fails.

        Bytes are decoded as UTF-8 with errors="replace" (git's own encoding is UTF-8; the
        console's code page, e.g. cp932 on Windows, would raise on a Japanese commit
        message).  text=True is avoided for the same reason.
        """
        try:
            out = subprocess.run(
                ["git", "-C", str(repo), *args],
                capture_output=True, timeout=30, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return ""
        text = out.stdout.decode("utf-8", errors="replace") if out.stdout else ""
        return text.strip() if out.returncode == 0 else ""

    facts: list[Fact] = []
    seen: set[tuple[str, str]] = set()

    def add(subject: str, value: str) -> None:
        subject, value = subject.strip(), value.strip()
        if not subject or not value or (subject, value) in seen:
            return
        if len(value) > 240:
            return
        seen.add((subject, value))
        facts.append(Fact(subject, value, "git"))

    # ---- the current branch
    branch = git("branch", "--show-current")
    if branch:
        add("git branch", f"the current branch is {branch}")

    # ---- the origin remote
    remote = git("remote", "get-url", "origin")
    if remote:
        add("git origin", f"origin points to {remote}")
    else:
        remotes = git("remote", "-v")
        first = remotes.splitlines()[0].split("\t")[0].strip() if remotes else ""
        if first:
            add("git origin", f"a remote named {first} is configured")

    # ---- the most recent commits (bounded)
    log = git("log", "--oneline", f"-{LOG_QUERY_COUNT}")
    if log:
        commits = log.splitlines()[:RECENT_COMMITS]
        for i, line in enumerate(commits):
            parts = line.strip().split(" ", 1)
            if len(parts) != 2:
                continue
            hash_, message = parts
            subject = "git commit" if i else "git recent commit"
            add(f"git: {subject}", f"a recent commit is {hash_} {message}")

    return facts