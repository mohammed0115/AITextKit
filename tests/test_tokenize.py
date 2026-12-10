"""The Arabic-aware tokenizer keeps diacritics inside words."""

from __future__ import annotations

from aitextkit import tokenize, words
from aitextkit.tokenize import token_kinds


def test_diacritics_and_tatweel_stay_in_words() -> None:
    assert tokenize("مَدْرَسَةٌ جـــميلة") == ["مَدْرَسَةٌ", "جـــميلة"]


def test_numbers_symbols_and_mixed() -> None:
    assert tokenize("السعر 3.5 دولار، و١٬٠٠٠ ريال!") == [
        "السعر",
        "3.5",
        "دولار",
        "،",
        "و",
        "١٬٠٠٠",
        "ريال",
        "!",
    ]
    assert tokenize("Hello عالم 😀") == ["Hello", "عالم", "😀"]
    assert words("قال: hello, 42 مرة") == ["قال", "hello", "مرة"]
    assert [k for k, _ in token_kinds("a 1 .")] == ["word", "number", "symbol"]


def test_empty() -> None:
    assert tokenize("") == []
    assert tokenize("   \n ") == []
