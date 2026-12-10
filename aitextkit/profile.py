"""Profile of one text: lengths, script mix, language and dialect hints, flags, entities.

``profile_text(text)`` measures, without changing the text:

* lengths: characters, lines, tokens, words (``aitextkit.tokenize``);
* character classes: letters by script (Arabic, Latin, other), digits, punctuation and
  symbols, whitespace, Arabic diacritics, tatweel, Persian/Urdu letters;
* ``language``: ``ar``, ``en``, ``mixed`` or ``unknown`` from the script shares plus small
  function-word lists, with a confidence (``low`` / ``medium`` / ``high``) and the basis.
  Arabic *script* is not the Arabic *language* (Persian, Urdu ... use it too); Latin text
  that is not recognised as English is ``unknown``;
* ``dialect``: for Arabic only, *possible dialectal features*: marker words found per
  variety (``aitextkit.lexicons.DIALECT_MARKERS``), always with ``reliable: false`` and a
  caveat. Most texts, and almost all Modern Standard Arabic, show none; shared words make
  several varieties match at once. Never use it as a label;
* flags: empty, whitespace-only, runs of 4 or more repeated characters, all-caps Latin;
* invisible characters (zero-width, bidi controls) and entity counts (URLs, e-mail
  addresses, phone numbers, mentions, hashtags, emoji): counts only, never values.

The result carries a ``Guidance`` block and serialises to schema ``aitextkit.text_profile``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from .entities import EntityReport, detect_entities
from .errors import InvalidParameterError
from .guidance import Guidance, build_guidance, caveat_text, next_step_text, summary_text
from .lexicons import (
    ARABIC_FUNCTION_WORDS,
    DIALECT_MARKERS,
    DIALECTS,
    ENGLISH_FUNCTION_WORDS,
    PERSIAN_URDU_LETTERS,
)
from .normalize import BIDI_CONTROLS, DIACRITICS, TATWEEL, find_controls, match_key
from .tokenize import TOKEN_PATTERN

__all__ = [
    "LANGUAGES",
    "PROFILE_SCHEMA_ID",
    "PROFILE_SCHEMA_VERSION",
    "DialectHint",
    "LanguageHint",
    "ScriptCounts",
    "TextProfile",
    "char_counts",
    "dialect_hint",
    "language_hint",
    "profile_text",
]

PROFILE_SCHEMA_ID = "aitextkit.text_profile"
PROFILE_SCHEMA_VERSION = "1.0.0"
#: Values of ``LanguageHint.language``.
LANGUAGES: tuple[str, ...] = ("ar", "en", "mixed", "unknown")
CONFIDENCES: tuple[str, ...] = ("low", "medium", "high")

_REPEAT = re.compile(r"(.)\1{3,}", re.S)
# Gulf and Iraqi informal writing also uses these two.
_REGIONAL_ARABIC = frozenset("چگ")


def _is_arabic(ch: str) -> bool:
    o = ord(ch)
    return (
        0x0600 <= o <= 0x06FF
        or 0x0750 <= o <= 0x077F
        or 0x08A0 <= o <= 0x08FF
        or 0xFB50 <= o <= 0xFDFF
        or 0xFE70 <= o <= 0xFEFF
    )


def _is_latin(ch: str) -> bool:
    o = ord(ch)
    return o < 0x0250 or 0x1E00 <= o <= 0x1EFF


@dataclass(frozen=True, slots=True)
class ScriptCounts:
    """Character classes of a text (every count in characters)."""

    chars: int
    letters: int
    arabic: int
    latin: int
    other: int
    digits: int
    punctuation: int
    whitespace: int
    diacritics: int
    tatweel: int
    upper: int
    persian_urdu: int

    def share(self, n: int) -> float:
        """``n`` as a share of all letters (0 when there is none)."""
        return n / self.letters if self.letters else 0.0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "chars": self.chars,
            "letters": self.letters,
            "arabic_letters": self.arabic,
            "latin_letters": self.latin,
            "other_letters": self.other,
            "digits": self.digits,
            "punctuation": self.punctuation,
            "whitespace": self.whitespace,
            "diacritics": self.diacritics,
            "tatweel": self.tatweel,
            "upper": self.upper,
            "persian_urdu_letters": self.persian_urdu,
        }
        out["arabic_share"] = round(self.share(self.arabic), 6)
        out["latin_share"] = round(self.share(self.latin), 6)
        out["other_share"] = round(self.share(self.other), 6)
        return out


def char_counts(text: str) -> ScriptCounts:
    """Count the character classes of ``text`` (letters split by script)."""
    letters = arabic = latin = other = digits = punct = space = 0
    diacritics = tatweel = upper = persian = 0
    for ch in text:
        if ch.isalpha() and ch != TATWEEL:
            letters += 1
            if _is_arabic(ch):
                arabic += 1
                if ch in PERSIAN_URDU_LETTERS and ch not in _REGIONAL_ARABIC:
                    persian += 1
            elif _is_latin(ch):
                latin += 1
                if ch.isupper():
                    upper += 1
            else:
                other += 1
        elif ch.isdigit():
            digits += 1
        elif ch.isspace():
            space += 1
        elif ch in DIACRITICS:
            diacritics += 1
        elif ch == TATWEEL:
            tatweel += 1
        elif unicodedata.category(ch)[0] in "PS":
            punct += 1
    return ScriptCounts(
        len(text),
        letters,
        arabic,
        latin,
        other,
        digits,
        punct,
        space,
        diacritics,
        tatweel,
        upper,
        persian,
    )


@dataclass(frozen=True, slots=True)
class LanguageHint:
    """``language`` (``LANGUAGES``), ``confidence`` (low, medium, high) and the ``basis``
    in words. A hint from script shares and function words, not a language model."""

    language: str
    confidence: str
    basis: str

    def to_dict(self) -> dict[str, Any]:
        return {"language": self.language, "confidence": self.confidence, "basis": self.basis}


def language_hint(counts: ScriptCounts, word_list: list[str]) -> LanguageHint:
    """The language hint from character counts and the words of a text (rules in the
    module docstring)."""
    if counts.letters == 0:
        return LanguageHint("unknown", "low", "no letters")
    ar, la = counts.share(counts.arabic), counts.share(counts.latin)
    n = len(word_list)
    if ar >= 0.8:
        hits = sum(1 for w in word_list if match_key(w) in ARABIC_FUNCTION_WORDS)
        basis = f"Arabic-script letters {ar:.0%}, {hits} Arabic function word(s) in {n} word(s)"
        if counts.persian_urdu:
            return LanguageHint(
                "ar", "low", basis + f"; {counts.persian_urdu} Persian/Urdu letter(s)"
            )
        if n >= 5 and hits >= 1:
            return LanguageHint("ar", "high", basis)
        return LanguageHint("ar", "medium" if n >= 3 or hits else "low", basis)
    if la >= 0.8:
        hits = sum(1 for w in word_list if w.casefold() in ENGLISH_FUNCTION_WORDS)
        basis = f"Latin letters {la:.0%}, {hits} English function word(s) in {n} word(s)"
        if hits and (hits / max(n, 1) >= 0.1 or n < 5):
            return LanguageHint("en", "high" if n >= 5 else "medium", basis)
        return LanguageHint("unknown", "low", basis + ": Latin script, not recognised as English")
    if ar >= 0.2 and la >= 0.2:
        return LanguageHint(
            "mixed", "medium", f"Arabic-script letters {ar:.0%}, Latin letters {la:.0%}"
        )
    return LanguageHint(
        "unknown",
        "low",
        f"Arabic-script letters {ar:.0%}, Latin letters {la:.0%}, other letters "
        f"{counts.share(counts.other):.0%}",
    )


@dataclass(frozen=True, slots=True)
class DialectHint:
    """Possible dialectal features of an Arabic text: ``markers`` found per variety (marker
    words in their MATCHING form), ``candidates`` (varieties with the most distinct markers,
    sorted), ``checked`` (whether the text was Arabic enough to look). ``reliable`` is
    always false."""

    checked: bool
    markers: dict[str, tuple[str, ...]]
    candidates: tuple[str, ...]
    reliable: bool = False

    @property
    def found(self) -> bool:
        return any(self.markers.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked": self.checked,
            "markers": {d: list(m) for d, m in self.markers.items()},
            "candidates": list(self.candidates),
            "reliable": self.reliable,
            "caveat": caveat_text("text.dialect_heuristic"),
        }


_ARTICLES = ("وال", "فال", "بال", "كال", "لل", "ال")


def _marker_keys(key: str) -> list[str]:
    """The word and its forms without a leading conjunction and/or article."""
    options = [key]
    if len(key) > 3 and key[0] in "وف":
        options.append(key[1:])
    for base in list(options):
        for art in _ARTICLES:
            if base.startswith(art) and len(base) - len(art) >= 3:
                options.append(base[len(art) :])
                break
    return list(dict.fromkeys(options))


def dialect_hint(word_list: list[str], checked: bool = True) -> DialectHint:
    """Marker words per variety among ``word_list``. Besides the word itself, forms
    without a leading و or ف and without a leading article (ال, بال, وال, فال, كال, لل)
    are tried, as long as at least 3 letters remain."""
    found: dict[str, set[str]] = {d: set() for d in DIALECTS}
    if checked:
        for w in word_list:
            for k in _marker_keys(match_key(w)):
                for d in DIALECT_MARKERS.get(k, ()):
                    found[d].add(k)
    markers = {d: tuple(sorted(found[d])) for d in DIALECTS}
    best = max((len(m) for m in markers.values()), default=0)
    candidates = tuple(d for d in DIALECTS if best and len(markers[d]) == best)
    return DialectHint(checked, markers, candidates)


@dataclass(frozen=True, slots=True)
class TextProfile:
    """Everything ``profile_text`` measured about one text (see the module docstring)."""

    counts: ScriptCounts
    lines: int
    tokens: int
    words: int
    mean_word_chars: float
    language: LanguageHint
    dialect: DialectHint
    empty: bool
    whitespace_only: bool
    repeated_runs: int
    repeated_chars: int
    all_caps: bool
    controls: dict[str, int]
    entities: EntityReport

    @property
    def bidi_controls(self) -> int:
        return sum(
            n for name, n in self.controls.items() if chr(int(name[2:6], 16)) in BIDI_CONTROLS
        )

    def findings(self) -> tuple[str, ...]:
        """Codes of what is worth a remark (each has wording in ``aitextkit.guidance``)."""
        out: list[str] = []
        if self.empty or self.whitespace_only:
            out.append("text.empty")
        if self.controls:
            out.append("text.controls")
        if self.entities.pii:
            out.append("text.pii")
        if self.language.language == "mixed":
            out.append("text.mixed_script")
        if self.language.language == "unknown" and self.counts.letters:
            out.append("text.language_unknown")
        if self.counts.persian_urdu:
            out.append("text.persian_letters")
        if self.dialect.found:
            out.append("text.dialect_features")
        if self.repeated_runs:
            out.append("text.repeated_chars")
        if self.all_caps:
            out.append("text.all_caps")
        return tuple(out)

    def guidance(self) -> Guidance:
        """Plain-language summary, caveats and next steps."""
        c = self.counts
        summary = summary_text(
            "text_profile",
            chars=c.chars,
            words=self.words,
            language=self.language.language,
            confidence=self.language.confidence,
            arabic=c.share(c.arabic),
            latin=c.share(c.latin),
        )
        values: dict[str, Any] = {
            "count": sum(self.controls.values()),
            "bidi": self.bidi_controls,
            "emails": self.entities.counts["email"],
            "phones": self.entities.counts["phone"],
            "letters": c.persian_urdu,
            "candidates": ", ".join(self.dialect.candidates),
            "markers": len(set().union(*self.dialect.markers.values())),
            "runs": self.repeated_runs,
        }
        codes = self.findings()
        return build_guidance(
            summary,
            [caveat_text(code, **values) for code in codes],
            [next_step_text(code) for code in codes],
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping, schema ``aitextkit.text_profile`` (no text, no entity values)."""
        return {
            "schema": PROFILE_SCHEMA_ID,
            "schema_version": PROFILE_SCHEMA_VERSION,
            "counts": self.counts.to_dict(),
            "lines": self.lines,
            "tokens": self.tokens,
            "words": self.words,
            "mean_word_chars": round(self.mean_word_chars, 6),
            "language": self.language.to_dict(),
            "dialect": self.dialect.to_dict(),
            "flags": {
                "empty": self.empty,
                "whitespace_only": self.whitespace_only,
                "repeated_runs": self.repeated_runs,
                "repeated_chars": self.repeated_chars,
                "all_caps": self.all_caps,
            },
            "controls": dict(self.controls),
            "entities": {"counts": dict(self.entities.counts), "pii": self.entities.pii},
            "findings": list(self.findings()),
            "guidance": self.guidance().to_dict(),
        }


def profile_text(text: str) -> TextProfile:
    """Measure one text: lengths, script mix, language and dialect hints, flags, invisible
    characters and entity counts (never values); the text is not changed.

    ``text``: the text to profile.
    """
    if not isinstance(text, str):
        raise InvalidParameterError("text must be a string")
    counts = char_counts(text)
    tokens = 0
    word_list: list[str] = []
    for m in TOKEN_PATTERN.finditer(text):
        tokens += 1
        if m.lastgroup == "word":
            word_list.append(m.group())
    lang = language_hint(counts, word_list)
    dialect = dialect_hint(word_list, checked=lang.language in ("ar", "mixed"))
    runs = _REPEAT.findall(text)
    repeated_chars = sum(len(m.group()) for m in _REPEAT.finditer(text))
    return TextProfile(
        counts=counts,
        lines=len(text.splitlines()),
        tokens=tokens,
        words=len(word_list),
        mean_word_chars=(sum(len(w) for w in word_list) / len(word_list)) if word_list else 0.0,
        language=lang,
        dialect=dialect,
        empty=text == "",
        whitespace_only=bool(text) and not text.strip(),
        repeated_runs=len(runs),
        repeated_chars=repeated_chars,
        all_caps=counts.latin >= 5 and counts.upper == counts.latin,
        controls=find_controls(text),
        entities=detect_entities(text),
    )
