"""Arabic-first text normalisation: documented steps, each switchable, every change counted.

``normalize_text(text, options)`` applies the steps below in this order and returns a
``NormalizedText`` that says how many characters each step removed or replaced. Nothing is
changed silently; lossy steps are named in ``lossy_steps`` and in the guidance.

=====================  =========  ======================================================
Step (option)          Default    What it does
=====================  =========  ======================================================
``remove_controls``    on         Remove zero-width characters (ZWSP, ZWNJ, ZWJ, WJ,
                                  BOM, soft hyphen), bidirectional controls (LRM, RLM,
                                  ALM, LRE/RLE/PDF/LRO/RLO, LRI/RLI/FSI/PDI) and C0/C1
                                  control characters other than tab, line feed and
                                  carriage return. Each removed kind is REPORTED by
                                  name: bidi controls can make text display differently
                                  from what it contains (spoofing).
``unicode_form``       NFC        ``NFC`` composes; ``NFKC`` also folds compatibility
                                  forms (Arabic presentation forms and ligatures to base
                                  letters, full-width Latin to ASCII); ``none`` skips.
``remove_tatweel``     on         Remove the tatweel (kashida, U+0640), a stretching
                                  character with no meaning.
``remove_diacritics``  off        Remove tashkeel (fatha, damma, kasra, sukun, shadda,
                                  tanwin, dagger alef, Quranic marks). Lossy.
``unify_alef``         off        أ إ آ ٱ ٲ ٳ -> ا. Lossy (the hamza is lost).
``unify_persian``      off        Persian keheh ک -> ك and Farsi yeh ی -> ي (text typed on
                                  a Persian keyboard). Lossy for Persian or Urdu text.
``alef_maqsura_to_ya`` off        ى -> ي. Lossy: some words differ only by this letter
                                  (على / علي).
``taa_marbuta_to_ha``  off        ة -> ه. Lossy: a feminine ending becomes a pronoun
                                  ending in writing (مدرسة / مدرسه).
``ascii_digits``       off        Arabic-Indic ٠-٩ and Persian ۰-۹ digits -> 0-9.
``punctuation``        keep       ``unify``: curly and angle quotes -> ``"`` or ``'``,
                                  dashes -> ``-``, ellipsis -> ``...``; ``ascii``: also
                                  ، ؛ ؟ ٪ ٫ ٬ -> , ; ? % . ,
``casefold``           off        Unicode case folding (Latin and other cased scripts).
``whitespace``         on         Every space separator and tab -> one space, runs
                                  collapsed, spaces around line breaks removed, CR LF
                                  -> LF, three or more line breaks -> two, ends
                                  stripped.
=====================  =========  ======================================================

``MATCHING`` is the preset the dataset layer uses to compare texts and to build n-gram
features (NFKC, diacritics and tatweel removed, alef, Persian letters, alef maqsura and
taa marbuta unified, ASCII digits and punctuation, case folded): two spellings of one
sentence that differ only in these ways become equal. It is meant for matching, never for
showing or storing text.
"""

from __future__ import annotations

import dataclasses
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

from .errors import InvalidParameterError
from .guidance import Guidance, build_guidance, caveat_text, next_step_text, summary_text

__all__ = [
    "BIDI_CONTROLS",
    "DIACRITICS",
    "LOSSY_STEPS",
    "MATCHING",
    "STEPS",
    "TATWEEL",
    "ZERO_WIDTH",
    "NormalizeOptions",
    "NormalizedText",
    "control_name",
    "find_controls",
    "match_key",
    "normalize_text",
]

TATWEEL = "ـ"
#: Tashkeel and Quranic annotation marks removed by ``remove_diacritics``.
DIACRITICS: frozenset[str] = frozenset(
    chr(c)
    for r in (
        range(0x0610, 0x061B),
        range(0x064B, 0x0660),
        (0x0670,),
        range(0x06D6, 0x06DD),
        range(0x06DF, 0x06E5),
        (0x06E7, 0x06E8),
        range(0x06EA, 0x06EE),
    )
    for c in r
)
#: Bidirectional formatting controls (reported: they can make text display differently).
BIDI_CONTROLS: frozenset[str] = frozenset(
    chr(c)
    for c in (
        *(0x200E, 0x200F, 0x061C, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E),
        *(0x2066, 0x2067, 0x2068, 0x2069),
    )
)
#: Zero-width and invisible characters.
ZERO_WIDTH: frozenset[str] = frozenset(
    chr(c)
    for c in (
        *(0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x00AD, 0x180E),
        *(0x2061, 0x2062, 0x2063, 0x2064, 0xFFF9, 0xFFFA, 0xFFFB),
    )
)
_KEEP_CONTROLS = frozenset("\t\n\r")

_ALEF = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ٲ": "ا", "ٳ": "ا"}
_PERSIAN = {"ک": "ك", "ی": "ي"}
_DIGITS = {chr(0x0660 + i): str(i) for i in range(10)} | {
    chr(0x06F0 + i): str(i) for i in range(10)
}
_PUNCT_UNIFY = {
    "“": '"',
    "”": '"',
    "„": '"',
    "‟": '"',
    "«": '"',
    "»": '"',
    "‘": "'",
    "’": "'",
    "‚": "'",
    "‛": "'",
    "‹": "'",
    "›": "'",
    "–": "-",
    "—": "-",
    "―": "-",
    "‒": "-",
    "−": "-",
    "…": "...",
}
_PUNCT_ASCII = _PUNCT_UNIFY | {"،": ",", "؛": ";", "؟": "?", "٪": "%", "٫": ".", "٬": ","}

#: Every step, in the order applied.
STEPS: tuple[str, ...] = (
    "remove_controls",
    "unicode_form",
    "remove_tatweel",
    "remove_diacritics",
    "unify_alef",
    "unify_persian",
    "alef_maqsura_to_ya",
    "taa_marbuta_to_ha",
    "ascii_digits",
    "punctuation",
    "casefold",
    "whitespace",
)
#: Steps that lose information a reader may need (named in ``NormalizedText.lossy_steps``).
LOSSY_STEPS: tuple[str, ...] = (
    "remove_diacritics",
    "unify_alef",
    "unify_persian",
    "alef_maqsura_to_ya",
    "taa_marbuta_to_ha",
)


@dataclass(frozen=True, slots=True)
class NormalizeOptions:
    """Which normalisation steps run (table in the module docstring)."""

    remove_controls: bool = True
    unicode_form: Literal["NFC", "NFKC", "none"] = "NFC"
    remove_tatweel: bool = True
    remove_diacritics: bool = False
    unify_alef: bool = False
    unify_persian: bool = False
    alef_maqsura_to_ya: bool = False
    taa_marbuta_to_ha: bool = False
    ascii_digits: bool = False
    punctuation: Literal["keep", "unify", "ascii"] = "keep"
    casefold: bool = False
    whitespace: bool = True

    def __post_init__(self) -> None:
        if self.unicode_form not in ("NFC", "NFKC", "none"):
            raise InvalidParameterError("unicode_form must be 'NFC', 'NFKC' or 'none'")
        if self.punctuation not in ("keep", "unify", "ascii"):
            raise InvalidParameterError("punctuation must be 'keep', 'unify' or 'ascii'")
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if f.name not in ("unicode_form", "punctuation") and not isinstance(value, bool):
                raise InvalidParameterError(f"NormalizeOptions.{f.name} must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping of the options."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def lossy(self) -> tuple[str, ...]:
        """The lossy steps these options turn on."""
        return tuple(s for s in LOSSY_STEPS if getattr(self, s))


#: The preset used to compare texts and build features (see the module docstring).
MATCHING = NormalizeOptions(
    unicode_form="NFKC",
    remove_diacritics=True,
    unify_alef=True,
    unify_persian=True,
    alef_maqsura_to_ya=True,
    taa_marbuta_to_ha=True,
    ascii_digits=True,
    punctuation="ascii",
    casefold=True,
)


def control_name(ch: str) -> str:
    """``U+202E RIGHT-TO-LEFT OVERRIDE`` style name of an invisible character."""
    return f"U+{ord(ch):04X} {unicodedata.name(ch, 'CONTROL')}"


def _is_removed_control(ch: str) -> bool:
    if ch in BIDI_CONTROLS or ch in ZERO_WIDTH:
        return True
    return unicodedata.category(ch) == "Cc" and ch not in _KEEP_CONTROLS


def find_controls(text: str) -> dict[str, int]:
    """Every invisible or control character ``remove_controls`` would remove, counted by
    ``control_name``; empty when there is none."""
    counts = Counter(ch for ch in text if _is_removed_control(ch))
    return {control_name(ch): n for ch, n in sorted(counts.items())}


_SPACE_CHARS = "".join(
    chr(c) for c in range(0x10000) if unicodedata.category(chr(c)) == "Zs" and chr(c) != " "
)
_SPACES = re.compile(f"[ \t{_SPACE_CHARS}]+")
_SPACE_AROUND_NL = re.compile(r" *\n *")
_MANY_NL = re.compile(r"\n{3,}")


def _whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACES.sub(" ", text)
    text = _SPACE_AROUND_NL.sub("\n", text)
    text = _MANY_NL.sub("\n\n", text)
    return text.strip()


def _translate(text: str, mapping: dict[str, str]) -> tuple[str, int]:
    n = sum(1 for ch in text if ch in mapping)
    if not n:
        return text, 0
    table: dict[str, str | int | None] = dict(mapping)
    return text.translate(str.maketrans(table)), n


def _remove(text: str, chars: frozenset[str]) -> tuple[str, int]:
    kept = "".join(ch for ch in text if ch not in chars)
    return kept, len(text) - len(kept)


def _unicode(text: str, form: Literal["NFC", "NFKC"]) -> tuple[str, int]:
    if unicodedata.is_normalized(form, text):
        return text, 0
    out = unicodedata.normalize(form, text)
    changed = sum(1 for ch in text if unicodedata.normalize(form, ch) != ch)
    # characters replaced; composed sequences count the characters they lost
    return out, max(changed, len(text) - len(out), 1)


def _apply(text: str, o: NormalizeOptions) -> tuple[str, dict[str, int], dict[str, int]]:
    changes: dict[str, int] = {}
    controls: dict[str, int] = {}
    if o.remove_controls:
        controls = find_controls(text)
        if controls:
            text = "".join(ch for ch in text if not _is_removed_control(ch))
        changes["remove_controls"] = sum(controls.values())
    if o.unicode_form != "none":
        text, changes["unicode_form"] = _unicode(text, o.unicode_form)
    if o.remove_tatweel:
        text, changes["remove_tatweel"] = _remove(text, frozenset(TATWEEL))
    if o.remove_diacritics:
        text, changes["remove_diacritics"] = _remove(text, DIACRITICS)
    if o.unify_alef:
        text, changes["unify_alef"] = _translate(text, _ALEF)
    if o.unify_persian:
        text, changes["unify_persian"] = _translate(text, _PERSIAN)
    if o.alef_maqsura_to_ya:
        text, changes["alef_maqsura_to_ya"] = _translate(text, {"ى": "ي"})
    if o.taa_marbuta_to_ha:
        text, changes["taa_marbuta_to_ha"] = _translate(text, {"ة": "ه"})
    if o.ascii_digits:
        text, changes["ascii_digits"] = _translate(text, _DIGITS)
    if o.punctuation != "keep":
        table = _PUNCT_UNIFY if o.punctuation == "unify" else _PUNCT_ASCII
        text, changes["punctuation"] = _translate(text, table)
    if o.casefold:
        folded = text.casefold()
        changes["casefold"] = sum(1 for a, b in zip(text, folded, strict=False) if a != b) + abs(
            len(text) - len(folded)
        )
        text = folded
    if o.whitespace:
        before = text
        text = _whitespace(text)
        changes["whitespace"] = (
            0 if text == before else max(1, len(before) - len(text) + _count_odd_spaces(before))
        )
    return text, changes, controls


def _count_odd_spaces(text: str) -> int:
    return sum(1 for ch in text if ch == "\t" or ch in _SPACE_CHARS)


def match_key(text: str) -> str:
    """``text`` normalised with ``MATCHING`` (no report): the form texts are compared in."""
    return _apply(text, MATCHING)[0]


@dataclass(frozen=True, slots=True)
class NormalizedText:
    """The normalised ``text``, the ``options`` used, ``changes`` (characters removed or
    replaced per step that ran), ``controls`` (removed invisible characters by name) and
    ``lossy_steps`` (lossy steps that changed something)."""

    text: str
    options: NormalizeOptions
    changes: dict[str, int]
    controls: dict[str, int]
    original_chars: int

    @property
    def lossy_steps(self) -> tuple[str, ...]:
        return tuple(s for s in LOSSY_STEPS if self.changes.get(s, 0) > 0)

    @property
    def bidi_controls(self) -> int:
        """How many bidirectional controls were removed."""
        return sum(
            n for name, n in self.controls.items() if chr(int(name[2:6], 16)) in BIDI_CONTROLS
        )

    def guidance(self) -> Guidance:
        """Plain-language summary of what changed."""
        changed = {k: v for k, v in self.changes.items() if v}
        summary = summary_text(
            "normalize",
            steps=", ".join(f"{k} {v}" for k, v in changed.items()) or "none",
            chars=self.original_chars,
            after=len(self.text),
        )
        caveats: list[str | None] = []
        steps: list[str | None] = []
        if self.controls:
            caveats.append(
                caveat_text(
                    "normalize.controls_removed",
                    count=sum(self.controls.values()),
                    bidi=self.bidi_controls,
                )
            )
            steps.append(next_step_text("normalize.controls_removed"))
        if self.lossy_steps:
            caveats.append(caveat_text("normalize.lossy_steps", listed=", ".join(self.lossy_steps)))
            steps.append(next_step_text("normalize.lossy_steps"))
        return build_guidance(summary, caveats, steps)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping (the normalised text included)."""
        return {
            "text": self.text,
            "options": self.options.to_dict(),
            "changes": dict(self.changes),
            "controls": dict(self.controls),
            "lossy_steps": list(self.lossy_steps),
            "original_chars": self.original_chars,
            "chars": len(self.text),
            "guidance": self.guidance().to_dict(),
        }


def normalize_text(text: str, options: NormalizeOptions | None = None) -> NormalizedText:
    """Normalise ``text`` step by step and report every change (steps in the module
    docstring).

    ``text``: the text to normalise. ``options``: which steps run (``NormalizeOptions``;
    default: controls removed, NFC, tatweel removed, whitespace tidied, nothing lossy).
    """
    if not isinstance(text, str):
        raise InvalidParameterError("text must be a string")
    o = options or NormalizeOptions()
    out, changes, controls = _apply(text, o)
    return NormalizedText(out, o, changes, controls, len(text))
