"""A small Arabic-aware tokenizer (no dictionary, no model).

Tokens, in text order:

* a *word*: a run of letters (any script), where Arabic diacritics, Quranic marks and the
  tatweel inside the run stay part of the word (Python's ``\\w`` alone splits
  ``مَدْرَسَة`` at every mark);
* a *number*: a run of digits (ASCII, Arabic-Indic or Persian), with inner ``.`` ``,``
  ``٫`` ``٬`` separators kept (``3.5``, ``١٬٠٠٠``);
* a *symbol*: any other single non-space character (punctuation, emoji ...).

What it does not do: split clitics (``والكتاب`` is one word), find sentence boundaries or
handle languages written without spaces.
"""

from __future__ import annotations

import re

__all__ = ["TOKEN_PATTERN", "token_kinds", "tokenize", "words"]

_MARKS = "\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06dc\u06df-\u06e4\u06e7\u06e8\u06ea-\u06ed\u0640"
_LETTER = r"[^\W\d_]"
_WORD = f"{_LETTER}(?:{_LETTER}|[{_MARKS}]|\u200c(?={_LETTER}))*"
_NUMBER = r"\d+(?:[.,\u066b\u066c]\d+)*"
#: The compiled token pattern (word | number | any other non-space character).
TOKEN_PATTERN = re.compile(f"(?P<word>{_WORD})|(?P<number>{_NUMBER})|(?P<symbol>[^\\s])")
_WORD_ONLY = re.compile(_WORD)


def tokenize(text: str) -> list[str]:
    """Split ``text`` into words, numbers and single symbols (rules in the module docstring).

    ``text``: the text to split.
    """
    return [m.group() for m in TOKEN_PATTERN.finditer(text)]


def token_kinds(text: str) -> list[tuple[str, str]]:
    """``(kind, token)`` pairs; kind is ``word``, ``number`` or ``symbol``."""
    out: list[tuple[str, str]] = []
    for m in TOKEN_PATTERN.finditer(text):
        kind = m.lastgroup
        assert kind is not None
        out.append((kind, m.group()))
    return out


def words(text: str) -> list[str]:
    """Only the word tokens of ``text``.

    ``text``: the text to split.
    """
    return _WORD_ONLY.findall(text)
