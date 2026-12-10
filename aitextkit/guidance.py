"""The plain-language guidance block of every result, and its one wording table.

Every result a caller gets back as a whole (``NormalizedText``, ``TextProfile``,
``TextIndex``, ``TextQA``, ``TextRecords``) carries a ``Guidance(summary, caveats,
next_steps)`` block: what the result says, what to watch for, and what to do next. The
shape is the same as the guidance block of the sister libraries, so an agent can read all
of them the same way; this module imports nothing from them (nor from this library).

All the words come from ``WORDING``, one table keyed by the stable codes the library
emits:

* ``finding``: remarks about one text or one file (``text.*``, ``input.*``,
  ``normalize.*``);
* ``caveat``: dataset-level caveats (``dataset.*``, ``qa.*``, ``records.*``);
* ``advice``: next steps that do not belong to one caveat (``<family>.advice.*``);
* ``summary``: the one-line summary of each result (``<family>.summary``).

Texts are ``str.format`` templates; the emitting code passes its numbers. A code missing
from the table raises ``KeyError`` (a test fails on any emitted code without wording).
Wording never contains the user's text, e-mail addresses or phone numbers: only counts.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "GUIDANCE_JSON_SCHEMA",
    "KINDS",
    "WORDING",
    "Guidance",
    "Wording",
    "build_guidance",
    "caveat_text",
    "codes_of_kind",
    "meaning",
    "next_step_text",
    "summary_text",
    "validate_guidance",
]

#: Kinds of entry in ``WORDING``.
KINDS: tuple[str, ...] = ("finding", "caveat", "advice", "summary")


@dataclass(frozen=True, slots=True)
class Guidance:
    """What a result means, what to watch for, and what to do next.

    ``summary``: one or two plain sentences with the measured numbers. ``caveats``: risks
    and assumptions that apply to this result; empty when none of the known risky cases
    was detected, which is not a guarantee that the result is sound. ``next_steps``:
    concrete actions, most important first.
    """

    summary: str
    caveats: tuple[str, ...] = ()
    next_steps: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """A JSON-safe mapping of the block."""
        return {
            "summary": self.summary,
            "caveats": list(self.caveats),
            "next_steps": list(self.next_steps),
        }


def build_guidance(
    summary: str,
    caveats: Iterable[str | None] = (),
    next_steps: Iterable[str | None] = (),
) -> Guidance:
    """A ``Guidance`` without empty entries and without repeats (first-seen order kept)."""
    return Guidance(
        summary=summary,
        caveats=tuple(dict.fromkeys(t for t in caveats if t)),
        next_steps=tuple(dict.fromkeys(t for t in next_steps if t)),
    )


@dataclass(frozen=True, slots=True)
class Wording:
    """The words of one code.

    ``meaning``: what the code means, in a fixed sentence (catalogues, the capability
    descriptor). ``text``: the caveat (or summary) template shown in a result; ``None``
    for advice. ``next_step``: the action template, or ``None``. ``parts``: optional
    fragments the emitting code adds to ``text`` when a condition holds.
    """

    kind: str
    meaning: str
    text: str | None = None
    next_step: str | None = None
    parts: Mapping[str, str] = field(default_factory=dict)


def _f(meaning: str, text: str, next_step: str | None = None) -> Wording:
    return Wording("finding", meaning, text, next_step)


def _c(
    meaning: str,
    text: str,
    next_step: str | None = None,
    parts: Mapping[str, str] | None = None,
) -> Wording:
    return Wording("caveat", meaning, text, next_step, dict(parts or {}))


def _a(meaning: str, next_step: str) -> Wording:
    return Wording("advice", meaning, None, next_step)


def _s(meaning: str, text: str) -> Wording:
    return Wording("summary", meaning, text)


# Steps shared by several codes: one string each.
_LIMIT = "Raise the limit that was reached (LoadLimits / QALimits) and run again."
_DUPLICATES = (
    "Look at the clusters (TextQA.clusters()): keep one text per cluster if the copies add "
    "nothing; near-duplicate clusters are candidates, not proof."
)
_BALANCE = (
    "Split with stratification by label, report per-label metrics, and collect more texts "
    "for the smallest labels (or weight them)."
)
_SHORTCUT = (
    "Make the labels look alike apart from their content (similar length, language and "
    "source), or check that a model is not learning the difference instead of the meaning."
)
_MASK = (
    "Mask personal data before sharing or training (aitextkit.mask_entities replaces "
    "e-mail addresses and phone numbers with placeholders)."
)
_CONTROLS = (
    "Normalise the texts (normalize_text removes these characters by default) and check "
    "where they came from: hidden bidi controls can make text look different from what it "
    "contains."
)
_DIALECT = (
    "Treat dialect markers as a hint for a person to look at, never as a label; to study "
    "dialects, label a sample by hand."
)

#: Every code the library emits (and its advice and summaries), with its words.
WORDING: dict[str, Wording] = {
    # ---- loading ------------------------------------------------------------------------
    "input.legacy_encoding": _f(
        "the bytes were not UTF-8 and were read with the legacy fallback (Windows-1256)",
        "Encoding: the file is not UTF-8; it was read as Windows-1256 (legacy Arabic). If "
        "letters look wrong, the guess was wrong.",
        "Check a few texts by eye; re-save the file as UTF-8, or pass the right encoding.",
    ),
    "input.utf16_or_utf32": _f(
        "the file is UTF-16 or UTF-32 (found by its byte-order mark)",
        "Encoding: the file is UTF-16 or UTF-32 (byte-order mark); it was read correctly.",
    ),
    "input.bom_removed": _f(
        "a byte-order mark was found and removed",
        "Encoding: a byte-order mark was removed from the start of the file.",
    ),
    # ---- one text (TextProfile, NormalizedText) ----------------------------------------
    "text.empty": _f(
        "the text is empty or holds only whitespace",
        "The text is empty or holds only whitespace.",
        "Drop empty texts before training or analysis.",
    ),
    "text.controls": _f(
        "invisible characters (zero-width or bidi controls) are present",
        "Security: {count} invisible character(s), {bidi} of them bidi control(s): the text "
        "can display differently from what it contains.",
        _CONTROLS,
    ),
    "text.pii": _f(
        "the text holds e-mail addresses or phone numbers (counted, never shown)",
        "Privacy: {emails} e-mail address(es) and {phones} phone number(s) found (values not "
        "shown).",
        _MASK,
    ),
    "text.mixed_script": _f(
        "Arabic-script and Latin letters are mixed",
        "The text mixes Arabic-script and Latin letters (code-switching, names or "
        "transliteration): language-specific steps may treat parts of it wrongly.",
    ),
    "text.language_unknown": _f(
        "the language hint could not name ar or en",
        "Language: not recognised as Arabic or English by the script and function-word hint "
        "(it is not a language model).",
    ),
    "text.persian_letters": _f(
        "letters used in Persian or Urdu but not in standard Arabic spelling",
        "Script: {letters} letter(s) used in Persian or Urdu (or typed on a Persian keyboard): "
        "Arabic script does not mean Arabic language.",
        "If the text is Arabic, unify the letters (NormalizeOptions.unify_persian).",
    ),
    "text.dialect_features": _f(
        "marker words typical of a regional variety were found (a heuristic)",
        "Possible dialectal features ({markers} marker word(s); most: {candidates}). This is "
        "a keyword heuristic, not a reliable dialect label.",
        _DIALECT,
    ),
    "text.dialect_heuristic": _f(
        "the fixed caveat of every dialect hint",
        "Heuristic: a few marker words per variety; many are shared between varieties or "
        "have another meaning in Modern Standard Arabic, and most texts show none. Not a "
        "reliable dialect label.",
    ),
    "text.repeated_chars": _f(
        "runs of 4 or more repeated characters",
        "{runs} run(s) of 4 or more repeated characters (laughter, emphasis or noise).",
    ),
    "text.all_caps": _f(
        "every Latin letter is upper case",
        "Every Latin letter is upper case (shouting, a heading or a code).",
    ),
    "normalize.controls_removed": _f(
        "invisible characters were removed by normalisation, by name",
        "Security: {count} invisible character(s) removed, {bidi} of them bidi control(s) "
        "(see controls).",
        _CONTROLS,
    ),
    "normalize.lossy_steps": _f(
        "lossy normalisation steps changed the text",
        "Lossy steps changed the text ({listed}): use the result to compare or count, and "
        "keep the original to show or store.",
        "Keep the original text next to the normalised one.",
    ),
    "normalize.summary": _s(
        "one line about a normalisation",
        "{chars} character(s) in, {after} out; changes per step: {steps}.",
    ),
    "text_profile.summary": _s(
        "one line about a text profile",
        "{chars} character(s), {words} word(s); language hint {language} ({confidence} "
        "confidence); Arabic-script letters {arabic:.0%}, Latin {latin:.0%}.",
    ),
    # ---- phone numbers (PhoneResult.reason) ---------------------------------------------
    "phone.ok": _f(
        "a valid mobile number of a country in the phone rule table",
        "Valid mobile number.",
    ),
    "phone.empty": _f(
        "no digits were given",
        "No phone number was given.",
        "Ask for the number, or leave the field empty on purpose.",
    ),
    "phone.too_long": _f(
        "the input is far longer than any phone number",
        "This is too long to be one phone number.",
        "Put one phone number per field.",
    ),
    "phone.bad_characters": _f(
        "the input holds letters or symbols that are not part of a phone number",
        "The phone number holds letters or symbols (only digits, spaces, dashes, dots, "
        "brackets and a leading + are expected).",
        "Re-type the number with digits only; put a second number in its own field.",
    ),
    "phone.unsupported_country": _f(
        "no rule exists for the country asked for national numbers",
        "There is no phone rule for this country; numbers can be checked for Sudan (SD), "
        "Saudi Arabia (SA) and Egypt (EG).",
        "Write the number in international form (+ and the country code), or check it by hand.",
    ),
    "phone.unknown_country_code": _f(
        "the international number starts with a country code that has no rule",
        "The country code of this international number has no rule (Sudan +249, Saudi "
        "Arabia +966 and Egypt +20 are checked).",
        "Check the number by hand.",
    ),
    "phone.wrong_length": _f(
        "the number has too many or too few digits for its country",
        "The phone number has too many or too few digits for its country.",
        "Check for a missing or extra digit and re-type the number.",
    ),
    "phone.not_mobile": _f(
        "the number does not start with a mobile prefix of its country",
        "The number does not start with a mobile prefix of its country (a landline, a "
        "typing mistake or an unassigned range).",
        "Check the first digits; ask for a mobile number if one is needed.",
    ),
    # ---- names (NameDuplicates) -----------------------------------------------------------
    "names.review_required": _c(
        "the fixed caveat of every name duplicate result",
        "Name matching is a heuristic: different people can have the same or nearly the "
        "same names (brothers, cousins, children named after one grandfather), and one "
        "person can be written in ways it does not join.",
        "A person reviews every group (with other fields such as birth date and guardian) "
        "before any record is merged or deleted; never merge automatically on the score.",
    ),
    "names.skipped": _c(
        "records without a usable name were not compared",
        "{count} record(s) have no usable name (empty, or too long) and were not compared.",
        "Fill in the missing names, then run the check again.",
    ),
    "names.summary": _s(
        "one line about a name duplicate check",
        "{records} record(s), {pairs} name pair(s) compared; {groups} candidate group(s) "
        "holding {grouped} record(s) at score {threshold} or more.",
    ),
    # ---- dataset index (TextIndex) ------------------------------------------------------
    "dataset.empty": _c(
        "no usable text was found",
        "No usable text was found.",
        "Check text_column and the source; texts must be non-empty.",
    ),
    "dataset.truncated": _c(
        "a row or file limit stopped the index: it is incomplete",
        "A limit stopped reading: the index is INCOMPLETE (max_rows or max_files).",
        "Raise the limit in LoadLimits or index a smaller source.",
    ),
    "dataset.problem_rows": _c(
        "some rows or files cannot be used (empty, missing text, too long, unreadable ...)",
        "{count} row(s) or file(s) cannot be used ({listed}).",
        "Fix or remove the rows listed under problems.",
    ),
    "dataset.legacy_encoding": _c(
        "some texts were read with the legacy fallback encoding",
        "{count} file(s) were not UTF-8 and were read as Windows-1256 (legacy Arabic).",
        "Check those texts by eye and re-save them as UTF-8.",
    ),
    "dataset.duplicate_texts": _c(
        "some texts are identical (same text_id)",
        "{ids} text(s) appear more than once ({refs} rows or files with identical text).",
        "Review index.duplicates(): keep one copy, or keep copies in the same split.",
    ),
    "dataset.duplicates_across_splits": _c(
        "identical texts sit in more than one split",
        "{count} of them sit in more than one split: identical texts in training and "
        "evaluation make scores look better than they are.",
    ),
    "dataset.duplicates_across_labels": _c(
        "identical texts carry different labels",
        "{count} of them carry different labels: at least one label is wrong.",
    ),
    "dataset.unlabelled": _c(
        "usable texts without a label in a labelled source",
        "{count} usable text(s) have no label.",
    ),
    "dataset.single_label": _c(
        "only one label was found",
        "Only one label was found ({label!r}): nothing to classify.",
    ),
    "dataset.few_texts_per_label": _c(
        "some labels have fewer than 10 usable texts",
        "Labels with fewer than {limit} usable texts: {listed}.",
    ),
    "dataset.label_imbalance": _c(
        "the largest label has 10 times as many texts as the smallest, or more",
        "The largest label has {ratio:.0f}x as many texts as the smallest ({high} vs {low}).",
    ),
    "dataset.similar_labels": _c(
        "labels that are equal after normalisation (case, spaces, Arabic letter forms)",
        "Labels that differ only in case, spaces or Arabic letter forms: {pairs}.",
        "Merge the label spellings into one.",
    ),
    "dataset.advice.no_split": _a(
        "the index has no split",
        "No split was given: when you make one, keep identical and near-identical texts "
        "(same group_id after check_texts) in the same split.",
    ),
    "dataset.advice.check": _a(
        "the index holds texts; the deeper check is a separate step",
        "Exact copies are found here; to find copies after normalisation, near-duplicates, "
        "leakage between splits, label conflicts and personal data, run check_texts(index).",
    ),
    "dataset.summary": _s(
        "one line about a text index",
        "{rows} row(s) or file(s) indexed ({layout}), {usable} usable, {labels} label(s), "
        "{caveats} caveat(s).",
    ),
    # ---- dataset check (TextQA) ---------------------------------------------------------
    "qa.index_truncated": _c(
        "the index the check ran on was incomplete",
        "The index was INCOMPLETE (a limit was reached): so is this check.",
        _LIMIT,
    ),
    "qa.max_texts": _c(
        "QALimits.max_texts reached: later texts were not checked",
        "QALimits.max_texts reached: later texts were not checked (not_checked).",
        _LIMIT,
    ),
    "qa.max_pair_checks": _c(
        "QALimits.max_pair_checks reached: the near-duplicate search stopped",
        "QALimits.max_pair_checks reached: the near-duplicate search stopped.",
        _LIMIT,
    ),
    "qa.max_listed": _c(
        "QALimits.max_listed reached: not every leak or label conflict is listed",
        "QALimits.max_listed reached: not every leak or label conflict is listed.",
    ),
    "qa.no_texts": _c(
        "the index has no usable text to check",
        "The index has no usable text to check.",
    ),
    "qa.split_leakage": _c(
        "identical or near-identical texts sit in more than one split",
        "{count} group(s) of identical or near-identical texts sit in more than one split: "
        "scores measured on the evaluation split look better than they are.",
        "Move each group listed under leaks into a single split (or re-split by group_id) "
        "and measure again: scores from the current split are optimistic.",
    ),
    "qa.label_conflicts": _c(
        "identical or near-identical texts carry more than one label",
        "{count} cluster(s) of identical or near-identical texts carry more than one label: "
        "at least one label is wrong, or the label depends on something the text does not "
        "say.",
        "Review the clusters under label_conflicts: correct the wrong labels or remove the "
        "ambiguous texts.",
    ),
    "qa.exact_duplicates": _c(
        "distinct texts equal after normalisation (diacritics, letter forms, digits, case, spaces)",
        "{count} set(s) of {texts} distinct texts are equal after normalisation "
        "(diacritics, alef forms, digits, punctuation, case or spacing differ).",
        _DUPLICATES,
    ),
    "qa.near_duplicates": _c(
        "clusters of texts whose character 5-gram sets overlap above the threshold",
        "{clusters} cluster(s) join {texts} distinct texts whose character 5-gram Jaccard "
        "similarity is {threshold} or more (lightly edited copies or templates).",
        _DUPLICATES,
    ),
    "qa.empty_texts": _c(
        "rows or files whose text is empty or whitespace only",
        "{count} row(s) or file(s) hold an empty text (not checked, not in the records).",
        "Drop the empty rows, or fill in their text.",
    ),
    "qa.too_short": _c(
        "texts with fewer words than QALimits.min_words",
        "{count} text(s) have fewer than {limit} word(s): too short to say much, and too "
        "short for the near-duplicate search (only exact matches are found among them).",
        "Decide whether very short texts belong in the dataset (the qa column too_short "
        "marks them).",
    ),
    "qa.few_texts_per_label": _c(
        "some labels have fewer than 10 distinct texts",
        "Labels with fewer than {limit} distinct texts: {listed}.",
        _BALANCE,
    ),
    "qa.label_imbalance": _c(
        "the largest label has 10 times as many distinct texts as the smallest, or more",
        "The largest label has {ratio:.1f}x as many distinct texts as the smallest "
        "({high_label} {high} vs {low_label} {low}).",
        _BALANCE,
    ),
    "qa.length_differs_by_label": _c(
        "median word count differs between labels by a factor of 2 or more",
        "Median length differs between labels by {ratio:.1f}x ({high_label} {high:.0f} vs "
        "{low_label} {low:.0f} words): a model can learn the length instead of the meaning.",
        _SHORTCUT,
    ),
    "qa.language_differs_by_label": _c(
        "the main language hint differs between labels",
        "The main language hint differs between labels ({listed}): a model can learn the "
        "language instead of the meaning.",
        _SHORTCUT,
    ),
    "qa.mixed_languages": _c(
        "the texts have more than one language hint",
        "Language hints in the texts: {listed}. Language-specific steps (normalisation, "
        "word lists) fit some texts better than others.",
    ),
    "qa.pii": _c(
        "texts holding e-mail addresses or phone numbers (counted, never shown)",
        "Privacy: {texts} text(s) hold personal data: {emails} e-mail address(es), {phones} "
        "phone number(s) (values not shown).",
        _MASK,
    ),
    "qa.controls": _c(
        "texts holding invisible characters (zero-width or bidi controls)",
        "Security: {texts} text(s) hold invisible characters, {bidi} of them bidi "
        "control(s): such text can display differently from what it contains.",
        _CONTROLS,
    ),
    "qa.dialect_features": _c(
        "texts with possible dialectal features (a heuristic)",
        "{texts} Arabic text(s) show possible dialectal features ({listed}). A keyword "
        "heuristic, not a reliable dialect label.",
        _DIALECT,
    ),
    "qa.advice.group_id": _a(
        "checked texts carry a group_id",
        "Use group_id as the group column when splitting or cross-validating, so identical "
        "and near-identical texts never straddle folds.",
    ),
    "qa.summary": _s(
        "one line about a text check",
        "{texts} distinct text(s) checked; {leaks} leak group(s), {conflicts} label "
        "conflict(s), {clusters} duplicate cluster(s); {caveats} caveat(s).",
    ),
    # ---- text records (TextRecords) -----------------------------------------------------
    "records.empty": _c(
        "the records have no rows",
        "No usable text: the records have no rows.",
    ),
    "records.incomplete": _c(
        "a limit stopped the index or the check: the records are incomplete",
        "A limit stopped the index or the check: the records are INCOMPLETE.",
    ),
    "records.excluded": _c(
        "distinct texts left out of the records by their QA status",
        "{count} text(s) are not in the records ({listed}).",
        "Fix or remove the texts that were excluded (see the QA), then run again.",
    ),
    "records.leak": _c(
        "rows of a group that has texts in more than one split",
        "{count} row(s) belong to a group with texts in more than one split: the split "
        "column leaks; split or cross-validate by group_id instead.",
        "Do not use the split column as it is: re-split by group_id.",
    ),
    "records.label_conflict": _c(
        "rows identical or near-identical to texts with another label",
        "{count} row(s) are identical or near-identical to texts with another label.",
        "Review the rows with label_conflict = true and fix their labels.",
    ),
    "records.unlabelled": _c(
        "rows without a label",
        "{count} row(s) have no label (empty target).",
        "Drop the rows without a label before training a classifier.",
    ),
    "records.single_label": _c(
        "the rows carry only one label",
        "Only one label: nothing to classify.",
    ),
    "records.few_groups": _c(
        "fewer than 5 groups: too few for grouped 5-fold cross-validation",
        "Only {count} group(s): grouped cross-validation needs at least as many groups as folds.",
    ),
    "records.no_features": _c(
        "no feature column was requested",
        "No feature columns were requested.",
    ),
    "records.advice.feature_role": _a(
        "the records have rows",
        "Train on the columns whose role is 'feature' (schema.json) and nothing else: "
        "text_id, ref, split and the qa/meta columns identify or describe rows and must "
        "never be model inputs.",
    ),
    "records.advice.target_group": _a(
        "the records have rows",
        "Use label as the target and group_id as the group column (for example GroupKFold), "
        "so identical and near-identical texts never straddle folds.",
    ),
    "records.advice.qa_filter": _a(
        "the records have rows",
        "Filter rows on the qa columns (for example too_short, pii_count) if you want; do "
        "not train on them.",
    ),
    "records.advice.baseline": _a(
        "the records have rows",
        "These features (lengths, script shares, hashed character n-grams) are a lexical "
        "baseline with no understanding of meaning; learned sentence embeddings are a "
        "separate optional extra, not in this version.",
    ),
    "records.summary": _s(
        "one line about text records",
        "{rows} row(s), {features} feature column(s), {groups} group(s), {excluded} text(s) "
        "excluded; {caveats} caveat(s).",
    ),
}


def _entry(code: str) -> Wording:
    try:
        return WORDING[code]
    except KeyError:
        raise KeyError(f"no wording for code {code!r}: add it to aitextkit.guidance") from None


def meaning(code: str) -> str:
    """The fixed meaning of ``code``."""
    return _entry(code).meaning


def caveat_text(code: str, *parts: str, **values: Any) -> str:
    """The caveat (or finding) text of ``code`` filled with ``values``, followed by the named
    optional ``parts`` (filled with the same values). Unused values are ignored."""
    entry = _entry(code)
    if entry.kind not in ("caveat", "finding") or entry.text is None:
        raise KeyError(f"{code!r} is a {entry.kind} entry, not a caveat")
    text = entry.text.format(**values)
    for name in parts:
        text += entry.parts[name].format(**values)
    return text


def next_step_text(code: str, **values: Any) -> str | None:
    """The next step of ``code`` filled with ``values``; ``None`` when it has none."""
    step = _entry(code).next_step
    return None if step is None else step.format(**values)


def summary_text(family: str, **values: Any) -> str:
    """The one-line summary of a result family (``normalize``, ``text_profile``,
    ``dataset``, ``qa``, ``records``) filled with ``values``."""
    entry = _entry(f"{family}.summary")
    assert entry.text is not None
    return entry.text.format(**values)


def codes_of_kind(kind: str, prefix: str = "") -> tuple[str, ...]:
    """The codes of one kind (``KINDS``), optionally starting with ``prefix``, sorted."""
    return tuple(sorted(c for c, w in WORDING.items() if w.kind == kind and c.startswith(prefix)))


_TEXTS: dict[str, Any] = {"type": "array", "items": {"type": "string"}}

#: JSON Schema of ``Guidance.to_dict()``, shared by every result schema.
GUIDANCE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["summary", "caveats", "next_steps"],
    "properties": {"summary": {"type": "string"}, "caveats": _TEXTS, "next_steps": _TEXTS},
    "additionalProperties": False,
}


def validate_guidance(data: Any, where: str = "guidance") -> list[str]:
    """Structural check of a ``Guidance.to_dict()`` payload. [] means valid."""
    if not isinstance(data, dict):
        return [f"{where}: not an object"]
    errors = [f"{where}: missing {k}" for k in GUIDANCE_JSON_SCHEMA["required"] if k not in data]
    errors += [
        f"{where}: unknown key {k!r}" for k in data if k not in GUIDANCE_JSON_SCHEMA["required"]
    ]
    if errors:
        return errors
    if not isinstance(data["summary"], str):
        errors.append(f"{where}.summary: not a string")
    for key in ("caveats", "next_steps"):
        if not isinstance(data[key], list) or not all(isinstance(t, str) for t in data[key]):
            errors.append(f"{where}.{key}: not a list of strings")
    return errors
