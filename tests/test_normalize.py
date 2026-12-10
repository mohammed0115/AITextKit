"""Arabic-first normalisation: one table row per step, defaults, reporting, MATCHING."""

from __future__ import annotations

import pytest

from aitextkit import MATCHING, InvalidParameterError, NormalizeOptions, normalize_text
from aitextkit.normalize import LOSSY_STEPS, STEPS, find_controls, match_key

OFF = NormalizeOptions(remove_controls=False, unicode_form="none", remove_tatweel=False,
                       whitespace=False)  # fmt: skip


def only(**on: object) -> NormalizeOptions:
    base = OFF.to_dict()
    base.update(on)
    return NormalizeOptions(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("step", "options", "before", "after", "count"),
    [
        ("remove_tatweel", only(remove_tatweel=True), "جـــميل", "جميل", 3),
        ("remove_diacritics", only(remove_diacritics=True), "مَدْرَسَةٌ", "مدرسة", 5),
        ("remove_diacritics", only(remove_diacritics=True), "هٰذا", "هذا", 1),
        ("unify_alef", only(unify_alef=True), "أحمد إلى آخر ٱلكتاب", "احمد الى اخر الكتاب", 4),
        ("unify_persian", only(unify_persian=True), "کتاب علی", "كتاب علي", 2),
        ("alef_maqsura_to_ya", only(alef_maqsura_to_ya=True), "على مستشفى", "علي مستشفي", 2),
        ("taa_marbuta_to_ha", only(taa_marbuta_to_ha=True), "مدرسة جميلة", "مدرسه جميله", 2),
        ("ascii_digits", only(ascii_digits=True), "٢٠٢٦ و ۱۲", "2026 و 12", 6),
        ("punctuation", only(punctuation="unify"), "«قال» — “نعم”…", '"قال" - "نعم"...', 6),
        ("punctuation", only(punctuation="ascii"), "ماذا؟ نعم، لا؛ ٥٪", "ماذا? نعم, لا; ٥%", 4),
        ("casefold", only(casefold=True), "Hello WORLD", "hello world", 6),
        ("unicode_form", only(unicode_form="NFKC"), "ﻻ ﷲ", "لا الله", 2),
        ("unicode_form", only(unicode_form="NFC"), "أ", "أ", 1),
    ],
)
def test_step_table(
    step: str, options: NormalizeOptions, before: str, after: str, count: int
) -> None:
    out = normalize_text(before, options)
    assert out.text == after
    assert out.changes[step] == count


def test_whitespace() -> None:
    out = normalize_text("  سطر أول \t\r\n\n\n\n  ثاني  ", only(whitespace=True))
    assert out.text == "سطر أول\n\nثاني"
    assert out.changes["whitespace"] > 0


def test_defaults_are_not_lossy() -> None:
    text = "أَهْلاً بِكُمْ في مَدْرَسَةِ القرية على الطريق ٢٠٢٦"
    out = normalize_text(text)
    assert out.text == text
    assert out.lossy_steps == ()
    assert NormalizeOptions().lossy() == ()
    assert set(MATCHING.lossy()) == set(LOSSY_STEPS)


def test_controls_removed_and_reported_by_name() -> None:
    text = "مرحبا\u202e\u200bعالم\u2066x\u2069\u0007"
    out = normalize_text(text)
    assert out.text == "مرحباعالمx"
    assert out.controls == {
        "U+0007 CONTROL": 1,
        "U+200B ZERO WIDTH SPACE": 1,
        "U+202E RIGHT-TO-LEFT OVERRIDE": 1,
        "U+2066 LEFT-TO-RIGHT ISOLATE": 1,
        "U+2069 POP DIRECTIONAL ISOLATE": 1,
    }
    assert out.bidi_controls == 3
    g = out.guidance()
    assert any("bidi" in c for c in g.caveats)
    assert find_controls("سطر\nجديد\tمع") == {}


def test_lossy_steps_named_in_guidance() -> None:
    out = normalize_text("مَدْرَسَة على", MATCHING)
    assert set(out.lossy_steps) == {"remove_diacritics", "alef_maqsura_to_ya", "taa_marbuta_to_ha"}
    assert any("Lossy" in c for c in out.guidance().caveats)
    d = out.to_dict()
    assert d["guidance"]["summary"].startswith(str(len("مَدْرَسَة على")))


def test_never_silent_every_step_counted() -> None:
    out = normalize_text("x", MATCHING)
    assert set(out.changes) == set(STEPS)


def test_matching_joins_spelling_variants() -> None:
    variants = [
        "ذهبَ الطالبُ إلى المدرسةِ صباحاً",
        "ذهب الطالب الى المدرسه صباحا",
        "ذهـــب  الطالب إلى المدرسة صباحاً\u200f",
    ]
    assert len({match_key(v) for v in variants}) == 1
    assert match_key("Hello ٣") == "hello 3"


def test_invalid_options() -> None:
    with pytest.raises(InvalidParameterError):
        NormalizeOptions(unicode_form="NFD")  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        NormalizeOptions(punctuation="all")  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        NormalizeOptions(casefold="yes")  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        normalize_text(b"x")  # type: ignore[arg-type]
