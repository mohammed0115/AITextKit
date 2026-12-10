"""Text profile: script mix, language hints, dialect hint caveat, flags, privacy."""

from __future__ import annotations

import json

import pytest

from aitextkit import profile_text
from aitextkit.dataset import validate_profile
from aitextkit.guidance import WORDING

MSA = "ذهب الطالب إلى المدرسة في الصباح مع أخيه الصغير."
EN = "The students went to the school in the morning with their teachers."


@pytest.mark.parametrize(
    ("text", "language", "confidence"),
    [
        (MSA, "ar", "high"),
        ("مدرسة", "ar", "low"),
        ("كتاب جديد جميل", "ar", "medium"),
        (EN, "en", "high"),
        ("the book", "en", "medium"),
        ("Les étudiants sont allés à l'école ce matin avec plaisir", "unknown", "low"),
        ("ذهبت إلى المكتب ثم opened the laptop and started", "mixed", "medium"),
        ("Привет мир как дела", "unknown", "low"),
        ("12345 !!!", "unknown", "low"),
        ("", "unknown", "low"),
    ],
)
def test_language_hint(text: str, language: str, confidence: str) -> None:
    p = profile_text(text)
    assert (p.language.language, p.language.confidence) == (language, confidence)
    assert validate_profile(p.to_dict()) == []


def test_script_shares() -> None:
    p = profile_text("سلام hello")
    c = p.counts
    assert (c.arabic, c.latin, c.letters) == (4, 5, 9)
    d = p.to_dict()["counts"]
    assert d["arabic_share"] == pytest.approx(4 / 9, abs=1e-6)
    assert "text.mixed_script" in p.findings()


def test_persian_letters_lower_confidence() -> None:
    p = profile_text("این یک کتاب خوب است و من آن را دوست دارم")
    assert p.language.language == "ar"
    assert p.language.confidence == "low"
    assert p.counts.persian_urdu > 0
    assert "text.persian_letters" in p.findings()


@pytest.mark.parametrize(
    ("text", "dialect"),
    [
        ("يا زول شنو الحاصل هسي", "sudanese"),
        ("الجو وايد حلو الحين شلون الحال", "gulf"),
        ("انا عايز اروح دلوقتي ازاي", "egyptian"),
        ("شو بدك هلق كتير منيح", "levantine"),
    ],
)
def test_dialect_hint_is_marked_as_heuristic(text: str, dialect: str) -> None:
    p = profile_text(text)
    assert dialect in p.dialect.candidates
    d = p.to_dict()["dialect"]
    assert d["reliable"] is False
    assert "not a reliable dialect label" in d["caveat"].lower()
    assert any("not a reliable dialect label" in c for c in p.guidance().caveats)
    assert "text.dialect_features" in p.findings()


def test_msa_and_english_show_no_dialect() -> None:
    assert profile_text(MSA).dialect.candidates == ()
    en = profile_text(EN)
    assert en.dialect.checked is False
    assert en.to_dict()["dialect"]["reliable"] is False


def test_flags() -> None:
    assert profile_text("").empty
    ws = profile_text("   \n")
    assert ws.whitespace_only
    assert "text.empty" in ws.findings()
    laugh = profile_text("هههههههه جميل!!!!")
    assert laugh.repeated_runs == 2
    assert laugh.repeated_chars == 12
    assert profile_text("THIS IS LOUD").all_caps
    assert not profile_text("This is calm").all_caps


def test_controls_and_pii_counted_never_shown() -> None:
    text = "ادفع\u202e للحساب someone@example.org أو 0912345678"
    p = profile_text(text)
    assert p.bidi_controls == 1
    assert p.entities.pii == 2
    payload = json.dumps(p.to_dict(), ensure_ascii=False)
    assert "someone@example.org" not in payload
    assert "0912345678" not in payload
    assert {"text.controls", "text.pii"} <= set(p.findings())


def test_findings_have_wording() -> None:
    for code in ("text.empty", "text.controls", "text.pii", "text.mixed_script"):
        assert code in WORDING


def test_sudanese_glossary_sentence_is_a_sudanese_candidate() -> None:
    profile = profile_text("هوي يا زول كيفنك، الشافع دوبني جا من الحوش زاتو")
    assert profile.dialect.candidates == ("sudanese",)
    assert profile.dialect.to_dict()["reliable"] is False


def test_msa_homographs_from_the_glossary_do_not_mark_dialect() -> None:
    profile = profile_text("كان البرد شديدا فسمح المدير للطلاب بالبقاء ساكتين في الفصل")
    assert profile.dialect.candidates == ()


def test_dialect_marker_found_behind_the_article() -> None:
    profile = profile_text("الزول مشى البيت الصباح")
    assert "زول" in profile.dialect.markers["sudanese"]


def test_article_is_not_stripped_below_three_letters() -> None:
    profile = profile_text("الدا في الكتاب")
    assert profile.dialect.markers["sudanese"] == ()
