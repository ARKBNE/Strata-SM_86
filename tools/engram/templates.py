"""Paraphrase expansion: one `Fact` becomes 2-4 short question+answer training documents.

The strings below are data-driven templates (placeholders `{subject}` / `{value}` /
`{repo}`), mixed Japanese and English, kept here and not in `main.py` so they can be
extended over time.  A fact whose subject already reads like a sentence (a bullet, a
changelog line) gets the "statement" templates; a key/value fact gets the "key" ones.
Each fact produces between 2 and 4 documents - never fewer, never more than 4.
"""
from __future__ import annotations

from .extractors import Fact

#: The statement-style templates (the value is a sentence or a bullet / changelog line).
STATEMENT_TEMPLATES = (
    "このリポジトリについて: {subject} は {value}。",
    "{subject}: {value}",
    "このリポジトリの {subject} について一言で言うと、{value}。",
    "About this repository: {subject} is {value}.",
)

#: The key/value templates (the subject is a short key, the value a short fact).
KEY_TEMPLATES = (
    "{repo} の {subject} は何か? 答え: {value}",
    "{repo}: what is {subject}? {value}",
    "このリポジトリの {subject} の値は? 答え: {value}",
    "{repo}: the value of {subject} is {value}.",
)

#: How many documents one fact produces (2 to 4, mixed languages).
MIN_DOCUMENTS = 2
MAX_DOCUMENTS = 4


def _split_subject(subject: str) -> tuple[str, bool]:
    """(subject as used in the text, is_key_value).

    A subject like "README.md title" or "git branch" is a key; anything that reads as
    a sentence (a bullet, a changelog line) is a statement.
    """
    key_like = len(subject.split()) <= 4 and not subject.endswith((".", "。", "!", "？", "?"))
    return subject, key_like


def expand(facts: list[Fact], repo: str = "") -> list[str]:
    """The flat list of training document strings for `EngramAdapter.fit_texts()`."""
    out: list[str] = []
    for fact in facts:
        subject, key = _split_subject(fact.subject)
        templates = KEY_TEMPLATES if key else STATEMENT_TEMPLATES
        documents: list[str] = []
        for template in templates:
            text = template.format(subject=subject, value=fact.value, repo=repo)
            text = " ".join(text.split())          # no double spaces, no newlines
            if text and text not in documents:
                documents.append(text)
        out.extend(documents[:MAX_DOCUMENTS])
    return out