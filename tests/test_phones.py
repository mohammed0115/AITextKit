"""Mobile phone validation per country (synthetic numbers only), and its agreement with the
entity detector."""

from __future__ import annotations

import pytest

from aitextkit import PHONE_RULES, InvalidParameterError, detect_entities, normalize_phone
from aitextkit import capabilities as caps
from aitextkit.guidance import WORDING
from aitextkit.phones import PHONE_REASONS


@pytest.mark.parametrize(
    ("text", "country", "e164", "national"),
    [
        ("0912345678", "SD", "+249912345678", "0912345678"),
        ("٠٩١٢٣٤٥٦٧٨", "SD", "+249912345678", "0912345678"),
        ("۰۹۹۱۲۳۴۵۶۷", "SD", "+249991234567", "0991234567"),
        ("0912 345 678", "SD", "+249912345678", "0912345678"),
        ("(0912) 345-678", "SD", "+249912345678", "0912345678"),
        ("+249 912 345 678", "SD", "+249912345678", "0912345678"),
        ("+249 (0) 912 345 678", "SD", "+249912345678", "0912345678"),
        ("00249912345678", "SD", "+249912345678", "0912345678"),
        ("249912345678", "SD", "+249912345678", "0912345678"),
        ("912345678", "SD", "+249912345678", "0912345678"),
        ("0123456789", "SD", "+249123456789", "0123456789"),
        ("0101234567", "SD", "+249101234567", "0101234567"),
        ("0961234567", "sd", "+249961234567", "0961234567"),
        ("0501234567", "SA", "+966501234567", "0501234567"),
        ("٠٥٥١٢٣٤٥٦٧", "SA", "+966551234567", "0551234567"),
        ("+966 55 123 4567", "SD", "+966551234567", "0551234567"),
        ("01012345678", "EG", "+201012345678", "01012345678"),
        ("0155 123 4567", "EG", "+201551234567", "01551234567"),
        ("+20 11 1234 5678", "SA", "+201112345678", "01112345678"),
    ],
)
def test_valid_mobiles(text: str, country: str, e164: str, national: str) -> None:
    r = normalize_phone(text, country=country)
    assert (r.valid, r.e164, r.national, r.reason) == (True, e164, national, "phone.ok")
    assert r.country in PHONE_RULES


@pytest.mark.parametrize(
    ("text", "country", "reason"),
    [
        ("", "SD", "phone.empty"),
        ("  - ", "SD", "phone.empty"),
        ("0912abc678", "SD", "phone.bad_characters"),
        ("09123+45678", "SD", "phone.bad_characters"),
        ("0912345678", "XX", "phone.unsupported_country"),
        ("+44 20 7946 0000", "SD", "phone.unknown_country_code"),
        ("091234567", "SD", "phone.wrong_length"),
        ("09123456789", "SD", "phone.wrong_length"),
        ("0183123456", "SD", "phone.not_mobile"),
        ("0951234567", "SD", "phone.not_mobile"),
        ("0501234567", "SD", "phone.not_mobile"),
        ("0112345678", "SA", "phone.not_mobile"),
        ("01312345678", "EG", "phone.not_mobile"),
        ("0101234567", "EG", "phone.wrong_length"),
        ("1" * 70, "SD", "phone.too_long"),
    ],
)
def test_invalid(text: str, country: str, reason: str) -> None:
    r = normalize_phone(text, country=country)
    assert not r.valid
    assert r.e164 is None
    assert r.national is None
    assert r.reason == reason
    assert r.message
    assert "912" not in r.to_dict()["message"]


def test_result_shape_and_wording() -> None:
    assert set(PHONE_REASONS) <= set(WORDING)
    r = normalize_phone("0912345678")
    assert r.to_dict() == {
        "valid": True,
        "e164": "+249912345678",
        "national": "0912345678",
        "country": "SD",
        "reason": "phone.ok",
        "message": "Valid mobile number.",
    }
    assert normalize_phone("0912").next_step
    with pytest.raises(InvalidParameterError):
        normalize_phone(912345678)  # type: ignore[arg-type]


def test_rule_table_is_documented_data() -> None:
    for code, rule in PHONE_RULES.items():
        assert rule.country == code
        assert rule.source
        assert rule.checked == "2026-12-10"
        assert rule.to_dict()["mobile_prefixes"]


def test_every_valid_national_form_is_detected_as_a_phone() -> None:
    samples = ["0912345678", "٠٩١٢٣٤٥٦٧٨", "+249 912 345 678", "0501234567", "01012345678"]
    for s in samples:
        assert (
            normalize_phone(s, country="SD").valid
            or normalize_phone(s, country="SA").valid
            or (normalize_phone(s, country="EG").valid)
        )
        assert detect_entities(f"الرقم {s} للتواصل").counts["phone"] == 1, s


def test_through_the_registry() -> None:
    c = caps.get_capability("text.phone.normalize")
    assert not c.gated
    r = caps.call("text.phone.normalize", {"text": "٠٥٠١٢٣٤٥٦٧", "country": "SA"})
    assert r.e164 == "+966501234567"
    with pytest.raises(InvalidParameterError):
        caps.call("text.phone.normalize", {"text": "1", "country": "XX"})
