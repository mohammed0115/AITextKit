"""Detection and masking of URLs, e-mail addresses, phone numbers, mentions, hashtags and
emoji.

Privacy rule: reports carry *counts* and character offsets, never the values. E-mail
addresses and phone numbers are personal data (``PII_KINDS``); ``mask_entities`` replaces
them (by default) with a placeholder such as ``[EMAIL]``.

Patterns (heuristics, see docs/limitations.md):

* ``url``: ``http://``, ``https://`` or ``www.`` followed by non-space characters;
* ``email``: ``local@domain.tld`` (Unicode letters allowed);
* ``phone``: an optional ``+`` then 9-15 digits, possibly separated by spaces, dots,
  dashes or parentheses; Arabic-Indic and Persian digits count as digits; a run of digits
  that is part of a word or a date-like ``2026-12-10`` (8 digits) is not a phone;
* ``mention``: ``@`` + 2 or more ASCII letters, digits or ``_``, not inside an e-mail;
* ``hashtag``: ``#`` + letters, digits or ``_`` (Arabic letters included);
* ``emoji``: code points in the main emoji blocks (pictographs, symbols, dingbats).

Matching runs on a copy of the text in which Arabic-Indic and Persian digits are replaced
one-for-one by ASCII digits, so offsets are offsets in the original text. The digit map and
the phone separators are those of ``aitextkit.phones``: a phone found here can be checked
against the per-country mobile rules with ``normalize_phone``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .errors import InvalidParameterError
from .phones import DIGIT_MAP, PHONE_SEPARATORS

__all__ = [
    "DEFAULT_MASK_KINDS",
    "ENTITY_KINDS",
    "PII_KINDS",
    "EntityReport",
    "MaskedText",
    "detect_entities",
    "mask_entities",
]

#: Every kind detected, in report order.
ENTITY_KINDS: tuple[str, ...] = ("url", "email", "phone", "mention", "hashtag", "emoji")
#: Kinds that are personal data.
PII_KINDS: tuple[str, ...] = ("email", "phone")
#: Kinds ``mask_entities`` replaces by default.
DEFAULT_MASK_KINDS: tuple[str, ...] = ("email", "phone", "url", "mention")

# One digit map and one separator set with aitextkit.phones (T-027): a candidate found here
# is what normalize_phone validates.
_DIGIT_MAP = DIGIT_MAP
_URL = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[^\W\d_]{2,}")
_PHONE = re.compile(r"(?<![\w+])\+?\(?\d[\d" + re.escape(PHONE_SEPARATORS) + r"]{6,22}\d(?![\w])")
_MENTION = re.compile(r"(?<![\w@.])@[A-Za-z0-9_]{2,}")
_HASHTAG = re.compile(r"(?<![\w#])#\w+")
_EMOJI = re.compile("[\U0001f000-\U0001faff\U00002600-\U000027bf\U0001fc00-\U0001fcff⭐⭕⌚⌛]")
_DATE = re.compile(r"^\d{4}[-./]\d{1,2}[-./]\d{1,2}$|^\d{1,2}[-./]\d{1,2}[-./]\d{4}$")


@dataclass(frozen=True, slots=True)
class EntityReport:
    """``counts`` per kind (every kind of ``ENTITY_KINDS``, zero included) and ``spans``
    ``(kind, start, end)`` sorted by start. Values are never kept."""

    counts: dict[str, int]
    spans: tuple[tuple[str, int, int], ...]

    @property
    def pii(self) -> int:
        """E-mail addresses plus phone numbers."""
        return sum(self.counts[k] for k in PII_KINDS)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping: counts, PII total and spans (offsets only)."""
        return {
            "counts": dict(self.counts),
            "pii": self.pii,
            "spans": [{"kind": k, "start": s, "end": e} for k, s, e in self.spans],
        }


def _phone_ok(value: str) -> bool:
    digits = sum(ch.isdigit() for ch in value)
    if not 9 <= digits <= 15:
        return False
    return not _DATE.match(value.strip())


def detect_entities(text: str) -> EntityReport:
    """Find URLs, e-mail addresses, phone numbers, mentions, hashtags and emoji in ``text``
    (patterns in the module docstring); counts and offsets only, never the values.

    ``text``: the text to scan.
    """
    if not isinstance(text, str):
        raise InvalidParameterError("text must be a string")
    work = text.translate(_DIGIT_MAP)
    taken = bytearray(len(work))
    spans: list[tuple[str, int, int]] = []

    def claim(kind: str, start: int, end: int) -> None:
        if any(taken[start:end]):
            return
        taken[start:end] = b"\x01" * (end - start)
        spans.append((kind, start, end))

    for m in _URL.finditer(work):
        end = m.end()
        while end > m.start() and work[end - 1] in ".,;:!?)]}،؛؟":
            end -= 1
        claim("url", m.start(), end)
    for m in _EMAIL.finditer(work):
        claim("email", m.start(), m.end())
    for m in _PHONE.finditer(work):
        if _phone_ok(m.group()):
            claim("phone", m.start(), m.end())
    for m in _MENTION.finditer(work):
        claim("mention", m.start(), m.end())
    for m in _HASHTAG.finditer(work):
        claim("hashtag", m.start(), m.end())
    for m in _EMOJI.finditer(work):
        claim("emoji", m.start(), m.end())
    spans.sort(key=lambda s: (s[1], s[0]))
    counts = {k: 0 for k in ENTITY_KINDS}
    for kind, _, _ in spans:
        counts[kind] += 1
    return EntityReport(counts, tuple(spans))


@dataclass(frozen=True, slots=True)
class MaskedText:
    """``text`` with the chosen kinds replaced by ``[KIND]`` placeholders, and ``counts``
    of the replacements per kind."""

    text: str
    counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping (the masked text included)."""
        return {"text": self.text, "counts": dict(self.counts)}


def mask_entities(text: str, kinds: Iterable[str] = DEFAULT_MASK_KINDS) -> MaskedText:
    """Replace e-mail addresses, phone numbers, URLs and mentions (or the chosen ``kinds``)
    by placeholders such as ``[EMAIL]`` and ``[PHONE]``.

    ``text``: the text to mask. ``kinds``: entity kinds to replace (from ``url``,
    ``email``, ``phone``, ``mention``, ``hashtag``, ``emoji``).
    """
    chosen = tuple(kinds)
    unknown = [k for k in chosen if k not in ENTITY_KINDS]
    if unknown:
        raise InvalidParameterError(f"unknown entity kinds {unknown}; use {list(ENTITY_KINDS)}")
    report = detect_entities(text)
    out: list[str] = []
    pos = 0
    counts = {k: 0 for k in chosen}
    for kind, start, end in report.spans:
        if kind not in counts:
            continue
        out.append(text[pos:start])
        out.append(f"[{kind.upper()}]")
        counts[kind] += 1
        pos = end
    out.append(text[pos:])
    return MaskedText("".join(out), counts)
