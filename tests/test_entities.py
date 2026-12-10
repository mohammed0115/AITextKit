"""Entities: detection counts and offsets (never values), masking, Arabic-Indic digits."""

from __future__ import annotations

import json

import pytest

from aitextkit import InvalidParameterError, detect_entities, mask_entities

EMAIL = "someone.name@example.org"
PHONE = "0912 345 678"
PHONE_AR = "٠٩١٢٣٤٥٦٧٨"


def test_detects_every_kind() -> None:
    text = (
        f"راسلني على {EMAIL} أو اتصل {PHONE} أو {PHONE_AR} وزوروا https://example.org/page. "
        "تابع @user_name و #مسارات_جديدة 😀"
    )
    r = detect_entities(text)
    assert r.counts == {"url": 1, "email": 1, "phone": 2, "mention": 1, "hashtag": 1, "emoji": 1}
    assert r.pii == 3
    for kind, start, end in r.spans:
        assert 0 <= start < end <= len(text)
        if kind == "url":
            assert text[start:end] == "https://example.org/page"
    payload = json.dumps(r.to_dict(), ensure_ascii=False)
    assert EMAIL not in payload
    assert "345" not in payload


@pytest.mark.parametrize(
    "text",
    ["2026-12-10", "سنة 2026", "رقم 12345", "3.14159", "١٠/١٢/٢٠٢٦"],
)
def test_not_phones(text: str) -> None:
    assert detect_entities(text).counts["phone"] == 0


@pytest.mark.parametrize("text", ["+249 912 345 678", "(0912) 345-678", "00249912345678"])
def test_phones(text: str) -> None:
    assert detect_entities(f"اتصل {text} الآن").counts["phone"] == 1


def test_email_is_not_a_mention() -> None:
    r = detect_entities(EMAIL)
    assert r.counts["email"] == 1
    assert r.counts["mention"] == 0


def test_mask_defaults_and_kinds() -> None:
    text = f"البريد {EMAIL} والهاتف {PHONE_AR} #وسم"
    m = mask_entities(text)
    assert m.text == "البريد [EMAIL] والهاتف [PHONE] #وسم"
    assert m.counts == {"email": 1, "phone": 1, "url": 0, "mention": 0}
    assert mask_entities(text, ["hashtag"]).text.endswith("[HASHTAG]")
    with pytest.raises(InvalidParameterError):
        mask_entities(text, ["ssn"])
    with pytest.raises(InvalidParameterError):
        detect_entities(None)  # type: ignore[arg-type]
