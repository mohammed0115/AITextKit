"""Mobile phone numbers: validation and normalisation per country, from one rule table.

``normalize_phone(text, country="SD")`` reads one phone number as people type it (Arabic-
Indic or Persian digits, spaces, dashes, dots, brackets, a ``+`` or ``00`` international
prefix, a stray trunk ``0`` after the country code) and returns a ``PhoneResult``: whether
it is a valid *mobile* number of a country in ``PHONE_RULES``, its E.164 form
(``+249912345678``), its national form (``0912345678``), the country, and a stable
``reason`` code (``phone.ok`` or why not).

Reading order:

1. Arabic-Indic (٠-٩) and Persian (۰-۹) digits -> ASCII; invisible direction marks removed;
   the separators in ``PHONE_SEPARATORS`` removed.
2. Anything left that is not a digit (or a leading ``+``): ``phone.bad_characters``.
3. ``+`` or ``00`` prefix: international. The longest calling code of ``PHONE_RULES`` that
   starts the digits names the country (``phone.unknown_country_code`` otherwise); one
   trunk ``0`` written after the code (``+249 0912...``) is dropped.
4. Otherwise national, for ``country``: a leading trunk ``0`` is dropped; digits that start
   with the calling code and have exactly its length plus the national length
   (``249912345678``) are read as international without the prefix; a number written
   without its trunk ``0`` (``912345678``) is accepted.
5. The national significant number must have the rule's length (``phone.wrong_length``)
   and start with one of its mobile prefixes (``phone.not_mobile`` otherwise: fixed lines,
   short codes and unassigned ranges are not valid *mobile* numbers).

The rule table is data (``PHONE_RULES``), each rule with its source and the date it was
checked. Prefixes say nothing reliable about the operator (mobile number portability), so
no operator is reported. No network, no external library (decision T-026).

``aitextkit.entities`` finds phone *candidates* in free text with the same digit map and
separators (``DIGIT_MAP``, ``PHONE_SEPARATORS``); ``normalize_phone`` validates each one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .errors import InvalidParameterError
from .guidance import caveat_text, next_step_text

__all__ = [
    "DIGIT_MAP",
    "PHONE_REASONS",
    "PHONE_RULES",
    "PHONE_SEPARATORS",
    "PhoneResult",
    "PhoneRule",
    "normalize_phone",
]

#: Arabic-Indic and Persian (Eastern Arabic-Indic) digits -> ASCII digits, one for one.
DIGIT_MAP: dict[int, str] = {0x0660 + i: str(i) for i in range(10)} | {
    0x06F0 + i: str(i) for i in range(10)
}
#: Characters people put inside phone numbers; removed before validation.
PHONE_SEPARATORS = " -.()"
# Other spaces and invisible direction marks that copy-paste brings along.
_DROP = frozenset(
    "\u00a0\u2007\u2009\u202f\u200b\u200e\u200f\u061c\u202a\u202b\u202c\u2066\u2067\u2068\u2069"
)
_TABLE = DIGIT_MAP | {ord(c): None for c in PHONE_SEPARATORS} | {ord(c): None for c in _DROP}
#: The longest input read (characters, before separators are removed).
MAX_PHONE_CHARS = 64


@dataclass(frozen=True, slots=True)
class PhoneRule:
    """Mobile numbering of one country.

    ``country``: ISO 3166-1 alpha-2 code. ``calling_code``: E.164 country code without
    ``+``. ``trunk_prefix``: the national prefix dialled before the national number.
    ``nsn_length``: digits of the national significant number (after the trunk prefix).
    ``mobile_prefixes``: the starts of mobile national significant numbers. ``source`` and
    ``checked``: where the rule comes from and when it was checked.
    """

    country: str
    calling_code: str
    trunk_prefix: str
    nsn_length: int
    mobile_prefixes: tuple[str, ...]
    source: str
    checked: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "country": self.country,
            "calling_code": self.calling_code,
            "trunk_prefix": self.trunk_prefix,
            "nsn_length": self.nsn_length,
            "mobile_prefixes": list(self.mobile_prefixes),
            "source": self.source,
            "checked": self.checked,
        }


#: Country -> mobile numbering rule (see each rule's source; decision T-026).
PHONE_RULES: dict[str, PhoneRule] = {
    "SD": PhoneRule(
        "SD",
        "249",
        "0",
        9,
        ("90", "91", "92", "93", "96", "99", "10", "11", "12"),
        "Sudan Telecommunications and Post Regulatory Authority, 'Sudan Numbering Plan and "
        "Mobile Number Portability Service' (ITU-T workshop, 25 April 2018): mobile access "
        "codes 90, 91, 96 (Zain), 92, 93, 99 (MTN), 10, 11, 12 (Sudatel), format +249 XX "
        "XXX XXXX. Code 95 of the 2005 ITU notice is absent from the 2018 table and left out",
        "2026-12-10",
    ),
    "SA": PhoneRule(
        "SA",
        "966",
        "0",
        9,
        ("5",),
        "Saudi national numbering: mobile numbers are 05X XXX XXXX nationally, +966 5X XXX "
        "XXXX internationally (every 5X block accepted; operator blocks change and are "
        "portable)",
        "2026-12-10",
    ),
    "EG": PhoneRule(
        "EG",
        "20",
        "0",
        10,
        ("10", "11", "12", "15"),
        "Egyptian national numbering: mobile numbers are 01X XXXX XXXX with X in 0, 1, 2, 5 "
        "(the four mobile networks since 2015), +20 1X XXXX XXXX internationally",
        "2026-12-10",
    ),
}

#: Every ``PhoneResult.reason`` code.
PHONE_REASONS: tuple[str, ...] = (
    "phone.ok",
    "phone.empty",
    "phone.too_long",
    "phone.bad_characters",
    "phone.unsupported_country",
    "phone.unknown_country_code",
    "phone.wrong_length",
    "phone.not_mobile",
)


@dataclass(frozen=True, slots=True)
class PhoneResult:
    """One phone number read and checked.

    ``valid``: a mobile number of ``country`` by ``PHONE_RULES``. ``e164``: ``+`` and the
    digits (``None`` unless valid). ``national``: trunk prefix and national number
    (``None`` unless valid). ``country``: the country whose rule was applied (the calling
    code's country for an international number; ``None`` when no rule applied).
    ``reason``: ``phone.ok`` or a code of ``PHONE_REASONS`` saying why not.
    """

    valid: bool
    e164: str | None
    national: str | None
    country: str | None
    reason: str

    @property
    def message(self) -> str:
        """The plain-language wording of ``reason`` (never the number)."""
        return caveat_text(self.reason)

    @property
    def next_step(self) -> str | None:
        """What to do about ``reason``, or ``None``."""
        return next_step_text(self.reason)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping, with the wording of the reason."""
        return {
            "valid": self.valid,
            "e164": self.e164,
            "national": self.national,
            "country": self.country,
            "reason": self.reason,
            "message": self.message,
        }


def _invalid(reason: str, country: str | None = None) -> PhoneResult:
    return PhoneResult(False, None, None, country, reason)


def _check(rule: PhoneRule, nsn: str) -> PhoneResult:
    if len(nsn) != rule.nsn_length:
        return _invalid("phone.wrong_length", rule.country)
    if not nsn.startswith(rule.mobile_prefixes):
        return _invalid("phone.not_mobile", rule.country)
    return PhoneResult(
        True, f"+{rule.calling_code}{nsn}", f"{rule.trunk_prefix}{nsn}", rule.country, "phone.ok"
    )


def _international(digits: str) -> PhoneResult:
    matches = [r for r in PHONE_RULES.values() if digits.startswith(r.calling_code)]
    if not matches:
        return _invalid("phone.unknown_country_code")
    rule = max(matches, key=lambda r: len(r.calling_code))
    nsn = digits[len(rule.calling_code) :]
    if rule.trunk_prefix and nsn.startswith(rule.trunk_prefix):
        nsn = nsn[len(rule.trunk_prefix) :]
    return _check(rule, nsn)


def normalize_phone(text: str, *, country: str = "SD") -> PhoneResult:
    """Validate and normalise one mobile phone number; ``PhoneResult`` with the E.164 and
    national forms, or the reason it is not valid (rules in ``PHONE_RULES``).

    ``text``: the number as typed (Arabic-Indic digits, spaces, dashes, brackets, ``+`` or
    ``00`` accepted). ``country``: ISO code of the country a national number (no ``+`` or
    ``00``) belongs to: ``SD``, ``SA`` or ``EG``.
    """
    if not isinstance(text, str):
        raise InvalidParameterError("text must be a string")
    if not isinstance(country, str):
        raise InvalidParameterError("country must be a string")
    if len(text) > MAX_PHONE_CHARS:
        return _invalid("phone.too_long")
    work = text.strip().translate(_TABLE)
    if not work:
        return _invalid("phone.empty")
    plus = work.startswith("+")
    digits = work[1:] if plus else work
    if not digits.isascii() or not digits.isdigit():
        return _invalid("phone.bad_characters")
    if plus:
        return _international(digits)
    if digits.startswith("00"):
        return _international(digits[2:])
    rule = PHONE_RULES.get(country.strip().upper())
    if rule is None:
        return _invalid("phone.unsupported_country")
    if rule.trunk_prefix and digits.startswith(rule.trunk_prefix):
        return _check(rule, digits[len(rule.trunk_prefix) :])
    if digits.startswith(rule.calling_code) and len(digits) == len(rule.calling_code) + (
        rule.nsn_length
    ):
        return _check(rule, digits[len(rule.calling_code) :])
    return _check(rule, digits)
