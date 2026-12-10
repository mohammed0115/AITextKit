from __future__ import annotations

from aitextkit import explain_words, profile_text, sudanese_glossary


def test_glossary_has_the_supplied_entries() -> None:
    entries = sudanese_glossary()
    assert len(entries) == 1000
    assert all(e.word and e.meaning_msa for e in entries)


def test_words_and_phrases_are_explained_longest_first() -> None:
    hits = {h.found: h.entry.meaning_msa for h in explain_words("يا زول ما تشوف شر، الحاصل شنو؟")}
    assert hits["ما تشوف شر"] == "أتمنى لك الشفاء"
    assert hits["الحاصل شنو"] == "ماذا حدث"


def test_words_behind_article_and_conjunction_are_explained() -> None:
    hits = {h.found: h.entry.word for h in explain_words("والشافع مشى الدكان")}
    assert hits["والشافع"] == "شافع"
    assert hits["الدكان"] == "دكان"


def test_glossary_markers_make_sudanese_the_candidate() -> None:
    profile = profile_text("الكديسة قاعدة في البنبر جنب الراكوبة")
    assert profile.dialect.candidates == ("sudanese",)


def test_msa_text_with_homographs_stays_without_dialect() -> None:
    profile = profile_text("كان البناء متينا والجدار شديد الصلابة في الخلوة")
    assert profile.dialect.candidates == ()
