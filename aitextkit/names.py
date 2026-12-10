"""Arabic person names: normalisation, parts, similarity and duplicate candidates.

Names are compared, never transliterated and never corrected: ``normalize_name`` gives the
form two spellings of one name meet in, for comparison only (show and store the original).

Rules of ``normalize_name`` (``NAME_RULES_VERSION`` changes whenever one changes), in order:

1. Unicode NFKC (presentation forms and the ligature ﷲ become plain letters); invisible
   characters (zero-width, bidi controls) removed.
2. Diacritics (tashkeel, dagger alef, Quranic marks) and tatweel removed.
3. Arabic-Indic and Persian digits -> ASCII digits.
4. Letter forms: أ إ آ ٱ ٲ ٳ -> ا; ؤ -> و; ئ -> ي; ة -> ه; ى -> ي; Persian ک -> ك and
   ی -> ي. The hamza on a seat is dropped because names are written both ways
   (فائز / فايز, مؤمن / مومن, هانئ / هاني); the hamza on the line ء is KEPT, because it
   separates different names (علاء / علا).
5. Latin letters case-folded (names in Latin script are compared, not transliterated).
6. Every character that is not a letter or a digit becomes a space (punctuation, quotes,
   dashes, dots); spaces collapsed, ends stripped.
7. Compounds joined into one part:

   * ``عبد`` + the next word (عبد الله / عبدالله, عبد الرحمن, عبد العزيز ...);
   * ``ابو`` / ``ابا`` / ``ابي`` + the next word, written ``ابو...`` (أبو بكر / أبوبكر /
     أبا بكر -> ابوبكر);
   * a word of ``DIVINE_SUFFIXES`` (الله, الدين, الرحمن, الرسول, النبي) is joined to the
     word before it (فتح الله, نور الدين, حسب الرسول).

8. ``ابن`` -> ``بن`` (nasab particle); with ``drop_particles=True`` the particles ``بن``
   and ``بنت`` are removed (they are not parts of the person's names). A first word is
   never treated as a particle.

``normalize_name`` is idempotent: normalising its output gives the same output.

``name_similarity`` compares two names part by part *in order* (given name, father,
grandfather, ...: the Arabic nasab). Each aligned pair of parts gets the Jaro-Winkler
similarity (Winkler 1990, the usual string metric of record linkage for short name
strings; it rewards a shared start); below ``TOKEN_FLOOR`` (0.88) a pair counts as
*different* (0), so names that differ in one letter at the start (محمد / احمد: brothers)
do not look alike. Parts are weighted ``PART_WEIGHTS`` (the given name most); a missing
part (3-part vs 4-part name) costs ``MISSING_PART_PENALTY`` each; with fewer than 3 parts
in the shorter name the score is capped (``COVERAGE``), because one or two parts say
little. The result is in [0, 1] and deterministic. Decisions T-023..T-025.

``find_name_duplicates`` groups records whose names score at least ``threshold``:
candidates for a person to review. Children of one family or one class can share most of
their names: NEVER merge records automatically on this score (docs/limitations.md L13).

The normaliser and the similarity are plain functions of strings, so a host (a data-quality
engine, an agent) can receive them as callables without importing this library's types.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .errors import InvalidParameterError, ResourceLimitError
from .guidance import Guidance, build_guidance, caveat_text, next_step_text, summary_text
from .normalize import BIDI_CONTROLS, DIACRITICS, TATWEEL, ZERO_WIDTH
from .phones import DIGIT_MAP

__all__ = [
    "COVERAGE",
    "DIVINE_SUFFIXES",
    "MAX_NAME_CHARS",
    "MISSING_PART_PENALTY",
    "NAME_RULES_VERSION",
    "PART_WEIGHTS",
    "TOKEN_FLOOR",
    "NameDuplicates",
    "NameGroup",
    "NamePair",
    "find_name_duplicates",
    "jaro_winkler",
    "name_key",
    "name_parts",
    "name_similarity",
    "normalize_name",
]

#: Version of the normalisation rules; stored keys must be rebuilt when it changes.
NAME_RULES_VERSION = "1"
#: Longest name read, in characters (longer input raises ``InvalidParameterError``).
MAX_NAME_CHARS = 512
#: Words joined to the word before them (compound given names).
DIVINE_SUFFIXES: frozenset[str] = frozenset({"الله", "الدين", "الرحمن", "الرسول", "النبي"})
#: Jaro-Winkler similarity below which two parts count as different.
TOKEN_FLOOR = 0.88
#: Weight of each aligned part (given name, father, grandfather, then the rest).
PART_WEIGHTS: tuple[float, ...] = (1.0, 0.8, 0.6, 0.5)
#: Weight of parts after the ones in ``PART_WEIGHTS``.
LATER_PART_WEIGHT = 0.4
#: Score lost per part present in one name and missing in the other.
MISSING_PART_PENALTY = 0.03
#: Highest score by the number of parts of the shorter name (3 or more: 1.0).
COVERAGE: dict[int, float] = {1: 0.6, 2: 0.9}

_LETTERS = {
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ٲ": "ا",
    "ٳ": "ا",
    "ؤ": "و",
    "ئ": "ي",
    "ة": "ه",
    "ى": "ي",
    "ک": "ك",
    "ی": "ي",
}
_TABLE = (
    {ord(k): v for k, v in _LETTERS.items()}
    | DIGIT_MAP
    | {ord(c): None for c in DIACRITICS | BIDI_CONTROLS | ZERO_WIDTH | {TATWEEL}}
)
_ABU = frozenset({"ابو", "ابا", "ابي"})
_PARTICLES = frozenset({"بن", "بنت"})


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_TABLE).casefold()
    # casefold and NFKC can bring back forms the table maps; translate once more.
    text = text.translate(_TABLE)
    return "".join(ch if ch.isalnum() else " " for ch in text)


def _join(words: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(words):
        w = words[i]
        if (w == "عبد" or w in _ABU) and i + 1 < len(words):
            nxt = words[i + 1]
            w = ("ابو" if w in _ABU else w) + nxt
            i += 1
        elif w in DIVINE_SUFFIXES and out:
            out[-1] += w
            i += 1
            continue
        out.append(w)
        i += 1
    return out


def _check_text(text: Any) -> str:
    if not isinstance(text, str):
        raise InvalidParameterError("a name must be a string")
    if len(text) > MAX_NAME_CHARS:
        raise InvalidParameterError(f"a name is longer than {MAX_NAME_CHARS} characters")
    return text


def _words(text: str, drop_particles: bool) -> list[str]:
    words = _join(_clean(_check_text(text)).split())
    words = ["بن" if (w == "ابن" and k) else w for k, w in enumerate(words)]
    if drop_particles:
        words = [w for k, w in enumerate(words) if not (k and w in _PARTICLES)]
    return words


def normalize_name(text: str, *, drop_particles: bool = False) -> str:
    """The comparison form of an Arabic person name (rules in the module docstring,
    version ``NAME_RULES_VERSION``): letter forms unified, diacritics and punctuation
    removed, compounds such as عبد الله joined. Never transliterated; for comparing only.

    ``text``: the name as written. ``drop_particles``: remove the nasab particles بن /
    ابن / بنت.
    """
    return " ".join(_words(text, drop_particles))


def name_parts(text: str, *, drop_particles: bool = True) -> tuple[str, ...]:
    """The normalised parts of a name, in order (given name, father, grandfather, ...).

    ``text``: the name as written. ``drop_particles``: leave out بن / ابن / بنت (default).
    """
    return tuple(_words(text, drop_particles))


def name_key(text: str, *, parts: int = 3) -> str:
    """The first ``parts`` normalised parts joined by a space: a blocking key that puts
    spellings of one name (and names sharing their first parts) together.

    ``text``: the name as written. ``parts``: how many leading parts to keep (1 or more).
    """
    if not isinstance(parts, int) or isinstance(parts, bool) or parts < 1:
        raise InvalidParameterError("parts must be an integer of 1 or more")
    return " ".join(name_parts(text)[:parts])


def jaro_winkler(a: str, b: str, *, prefix_scale: float = 0.1) -> float:
    """Jaro-Winkler similarity of two strings in [0, 1] (common prefix up to 4
    characters, scale ``prefix_scale``); 1.0 for equal strings, 0.0 if either is empty.

    ``a``: first string. ``b``: second string. ``prefix_scale``: prefix weight (0 to 0.25).
    """
    if not 0.0 <= prefix_scale <= 0.25:
        raise InvalidParameterError("prefix_scale must be between 0 and 0.25")
    if a == b:
        return 1.0 if a else 0.0
    if not a or not b:
        return 0.0
    if a > b:  # the greedy matching is order-dependent in rare cases: make it symmetric
        a, b = b, a
    window = max(0, max(len(a), len(b)) // 2 - 1)
    used_b = [False] * len(b)
    matched_a: list[str] = []
    for i, ch in enumerate(a):
        for j in range(max(0, i - window), min(len(b), i + window + 1)):
            if not used_b[j] and b[j] == ch:
                used_b[j] = True
                matched_a.append(ch)
                break
    m = len(matched_a)
    if m == 0:
        return 0.0
    matched_b = [b[j] for j in range(len(b)) if used_b[j]]
    transpositions = sum(x != y for x, y in zip(matched_a, matched_b, strict=True)) / 2
    jaro = (m / len(a) + m / len(b) + (m - transpositions) / m) / 3
    prefix = 0
    for x, y in zip(a[:4], b[:4], strict=False):
        if x != y:
            break
        prefix += 1
    return jaro + prefix * prefix_scale * (1 - jaro)


def _part_scores(pa: Sequence[str], pb: Sequence[str]) -> tuple[float, tuple[str, ...]]:
    n = min(len(pa), len(pb))
    if n == 0:
        return 0.0, ("missing",) * max(len(pa), len(pb))
    total = weight_sum = 0.0
    verdicts: list[str] = []
    for i in range(n):
        weight = PART_WEIGHTS[i] if i < len(PART_WEIGHTS) else LATER_PART_WEIGHT
        if pa[i] == pb[i]:
            sim, verdict = 1.0, "exact"
        else:
            sim = jaro_winkler(pa[i], pb[i])
            sim, verdict = (sim, "similar") if sim >= TOKEN_FLOOR else (0.0, "different")
        total += weight * sim
        weight_sum += weight
        verdicts.append(verdict)
    missing = abs(len(pa) - len(pb))
    verdicts += ["missing"] * missing
    score = total / weight_sum
    score = min(score, COVERAGE.get(n, 1.0)) - MISSING_PART_PENALTY * missing
    return round(max(0.0, min(1.0, score)), 4), tuple(verdicts)


def name_similarity(a: str, b: str) -> float:
    """Similarity in [0, 1] of two Arabic person names, part by part in nasab order (given
    name, father, grandfather ...), robust to spelling variants and to one name having
    fewer parts; a swapped father and grandfather scores low. Rules in the module
    docstring.

    ``a``: first name as written. ``b``: second name as written.
    """
    return _part_scores(name_parts(a), name_parts(b))[0]


@dataclass(frozen=True, slots=True)
class NamePair:
    """Two records whose names score ``score`` >= the threshold; ``parts`` says, per part
    in order, ``exact``, ``similar``, ``different`` or ``missing``. ``names``: the two
    normalised names, only when the caller asked for them (``include_names=True``)."""

    a: str | int
    b: str | int
    score: float
    parts: tuple[str, ...]
    names: tuple[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping (``names`` only when present)."""
        out: dict[str, Any] = {
            "a": self.a,
            "b": self.b,
            "score": self.score,
            "parts": list(self.parts),
        }
        if self.names is not None:
            out["names"] = list(self.names)
        return out


@dataclass(frozen=True, slots=True)
class NameGroup:
    """Records joined by candidate pairs (connected: a chain of similar names can join
    records that are not similar to each other). ``ids`` in input order."""

    ids: tuple[str | int, ...]
    pairs: tuple[NamePair, ...]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {"ids": list(self.ids), "pairs": [p.to_dict() for p in self.pairs]}


@dataclass(frozen=True, slots=True)
class NameDuplicates:
    """Candidate duplicate groups of ``find_name_duplicates``, with what was compared.

    ``records``: records read. ``skipped``: records with no usable name (empty, or longer
    than ``MAX_NAME_CHARS``). ``blocks``: blocks of equal ``block_by`` values. ``pairs_compared``:
    name pairs scored. ``threshold``: the score a pair needed.
    """

    groups: tuple[NameGroup, ...]
    records: int
    skipped: int
    blocks: int
    pairs_compared: int
    threshold: float
    rules_version: str = NAME_RULES_VERSION

    def guidance(self) -> Guidance:
        """What the result says, what to watch for, what to do next."""
        records_in = sum(len(g.ids) for g in self.groups)
        caveats = [caveat_text("names.review_required")]
        steps = [next_step_text("names.review_required")]
        if self.skipped:
            caveats.append(caveat_text("names.skipped", count=self.skipped))
            steps.append(next_step_text("names.skipped"))
        return build_guidance(
            summary_text(
                "names",
                records=self.records,
                groups=len(self.groups),
                grouped=records_in,
                pairs=self.pairs_compared,
                threshold=self.threshold,
            ),
            caveats,
            steps,
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping: ids, scores and part verdicts (names only if asked)."""
        return {
            "rules_version": self.rules_version,
            "threshold": self.threshold,
            "records": self.records,
            "skipped": self.skipped,
            "blocks": self.blocks,
            "pairs_compared": self.pairs_compared,
            "groups": [g.to_dict() for g in self.groups],
            "guidance": self.guidance().to_dict(),
        }


def _block_value(value: Any) -> str:
    return "" if value is None else " ".join(str(value).split()).casefold()


def _record_id(record: Mapping[str, Any], id_field: str, position: int) -> str | int:
    value = record.get(id_field)
    if value is None or value == "":
        return position
    if isinstance(value, bool) or not isinstance(value, str | int):
        return str(value)
    return value


def find_name_duplicates(
    records: Sequence[dict[str, Any]],
    *,
    id_field: str = "id",
    key_fields: Sequence[str] = ("name",),
    block_by: Sequence[str] = (),
    threshold: float = 0.9,
    include_names: bool = False,
    max_pairs: int = 5_000_000,
) -> NameDuplicates:
    """Candidate duplicate records by Arabic person name: groups of record ids whose names
    score ``threshold`` or more with ``name_similarity``, with the score and which parts
    matched. Candidates for a person to review, never to merge automatically.

    ``records``: rows as objects (dicts). ``id_field``: field holding each record's id
    (the 0-based position when missing). ``key_fields``: fields joined in order to make the
    full name (for example first, father, grandfather and family name columns).
    ``block_by``: fields that must be equal for two records to be compared (for example
    class or gender). ``threshold``: lowest score of a candidate pair (0 to 1).
    ``include_names``: also return the normalised names of each pair (personal data).
    ``max_pairs``: most name pairs compared; more raises ``ResourceLimitError``.
    """
    given: object = records
    if isinstance(given, str | bytes) or not isinstance(given, Iterable):
        raise InvalidParameterError("records must be a list of objects")
    rows: list[Any] = list(given)
    if not all(isinstance(r, Mapping) for r in rows):
        raise InvalidParameterError("every record must be an object (a dict)")
    fields = tuple(key_fields)
    if not fields or not all(isinstance(f, str) for f in fields):
        raise InvalidParameterError("key_fields must name at least one field")
    if isinstance(threshold, bool) or not isinstance(threshold, int | float):
        raise InvalidParameterError("threshold must be a number")
    if not 0.0 <= float(threshold) <= 1.0:
        raise InvalidParameterError("threshold must be between 0 and 1")
    blocks: dict[tuple[str, ...], list[int]] = {}
    parts: list[tuple[str, ...]] = []
    ids: list[str | int] = []
    skipped = 0
    for pos, row in enumerate(rows):
        ids.append(_record_id(row, id_field, pos))
        raw = " ".join(str(row.get(f) or "") for f in fields)
        if len(raw) > MAX_NAME_CHARS:
            parts.append(())
        else:
            parts.append(name_parts(raw))
        if not parts[-1]:
            skipped += 1
            continue
        blocks.setdefault(tuple(_block_value(row.get(f)) for f in block_by), []).append(pos)
    total = sum(len(m) * (len(m) - 1) // 2 for m in blocks.values())
    if total > max_pairs:
        raise ResourceLimitError(
            "too many name pairs to compare; add block_by fields or raise max_pairs",
            limit_name="max_pairs",
            limit_value=max_pairs,
            observed_value=total,
            unit="pairs",
        )
    found: list[tuple[int, int, float, tuple[str, ...]]] = []
    for members in blocks.values():
        for i, x in enumerate(members):
            for y in members[i + 1 :]:
                score, verdicts = _part_scores(parts[x], parts[y])
                if score >= threshold:
                    found.append((x, y, score, verdicts))
    parent = list(range(len(rows)))

    def root(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for x, y, _, _ in found:
        rx, ry = root(x), root(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)
    by_root: dict[int, list[tuple[int, int, float, tuple[str, ...]]]] = {}
    for item in sorted(found, key=lambda t: (t[0], t[1])):
        by_root.setdefault(root(item[0]), []).append(item)
    groups = []
    for r in sorted(by_root):
        members = sorted({p for x, y, _, _ in by_root[r] for p in (x, y)})
        pairs = tuple(
            NamePair(
                ids[x],
                ids[y],
                s,
                v,
                (" ".join(parts[x]), " ".join(parts[y])) if include_names else None,
            )
            for x, y, s, v in by_root[r]
        )
        groups.append(NameGroup(tuple(ids[m] for m in members), pairs))
    return NameDuplicates(
        tuple(groups), len(rows), skipped, len(blocks), total, round(float(threshold), 4)
    )
