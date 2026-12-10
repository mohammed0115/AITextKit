"""A Sudanese Arabic glossary: dialect word or phrase -> meaning in Modern Standard Arabic.

The data (``data/sudanese_glossary.csv``, 1,000 entries) was supplied by a native speaker
of Sudanese Arabic for this library. It explains words; it is not a translator. Several
entries have more than one meaning, and the glossary says so in the meaning text
("... حسب السياق"); the right one depends on context, which this module does not judge.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from functools import cache
from importlib import resources

from .lexicons import candidate_keys
from .normalize import match_key
from .tokenize import words

__all__ = ["GlossaryEntry", "GlossaryHit", "explain_words", "sudanese_glossary"]

_MAX_PHRASE_WORDS = 3


@dataclass(frozen=True, slots=True)
class GlossaryEntry:
    """One glossary line: the dialect form and its meaning in Modern Standard Arabic."""

    word: str
    meaning_msa: str


@dataclass(frozen=True, slots=True)
class GlossaryHit:
    """A glossary entry found in a text: the words as written and the entry."""

    found: str
    entry: GlossaryEntry

    def to_dict(self) -> dict[str, str]:
        return {"found": self.found, "word": self.entry.word, "meaning_msa": self.entry.meaning_msa}


@cache
def sudanese_glossary() -> tuple[GlossaryEntry, ...]:
    """All glossary entries, in file order."""
    raw = resources.files("aitextkit").joinpath("data/sudanese_glossary.csv").read_text("utf-8")
    reader = csv.DictReader(io.StringIO(raw))
    return tuple(GlossaryEntry(row["word"], row["meaning_msa"]) for row in reader)


@cache
def _index() -> dict[str, GlossaryEntry]:
    out: dict[str, GlossaryEntry] = {}
    for entry in sudanese_glossary():
        out.setdefault(match_key(entry.word), entry)
    return out


def explain_words(text: str) -> tuple[GlossaryHit, ...]:
    """Glossary entries found in ``text``: longest phrases first (up to three words), then
    single words, also behind a leading و/ف or an article. Each span is reported once."""
    index = _index()
    tokens = words(text)
    hits: list[GlossaryHit] = []
    i = 0
    while i < len(tokens):
        matched = 0
        for n in range(min(_MAX_PHRASE_WORDS, len(tokens) - i), 0, -1):
            span = tokens[i : i + n]
            key = match_key(" ".join(span))
            keys = [key] if n > 1 else candidate_keys(key)
            entry = next((index[k] for k in keys if k in index), None)
            if entry is not None:
                hits.append(GlossaryHit(" ".join(span), entry))
                matched = n
                break
        i += matched or 1
    return tuple(hits)
