"""Arabic person names: normalisation rules, parts, similarity, duplicate candidates.

Every name here is a synthetic combination of common generic given names.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys

import pytest

from aitextkit import (
    NAME_RULES_VERSION,
    InvalidParameterError,
    ResourceLimitError,
    find_name_duplicates,
    name_key,
    name_parts,
    name_similarity,
    normalize_name,
)
from aitextkit import capabilities as caps
from aitextkit.names import MAX_NAME_CHARS, jaro_winkler


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("أحمد", "احمد"),
        ("إبراهيم", "ابراهيم"),
        ("آمنة", "امنه"),
        ("ٱسماء", "اسماء"),
        ("فاطمة", "فاطمه"),
        ("مصطفى", "مصطفي"),
        ("مُحَمَّد", "محمد"),
        ("محمـــد", "محمد"),
        ("فائزة", "فايزه"),
        ("مؤمن", "مومن"),
        ("عبد الله", "عبدالله"),
        ("عبد الرحمن", "عبدالرحمن"),
        ("أبو بكر", "ابوبكر"),
        ("أبا بكر", "ابوبكر"),
        ("فتح الله", "فتحالله"),
        ("نور الدين", "نورالدين"),
        ("حسب الرسول", "حسبالرسول"),
        ("عبد اللّٰه", "عبدالله"),
        ("ﷲ", "الله"),
        ("  محمد   علي.  ", "محمد علي"),
        ("«محمد» - علي", "محمد علي"),
        ("محمد ابن علي", "محمد بن علي"),
        ("علي ٣", "علي 3"),
        ("Omar ALI", "omar ali"),
    ],
)
def test_normalize_rules(a: str, b: str) -> None:
    assert normalize_name(a) == normalize_name(b)


def test_hamza_on_the_line_is_kept() -> None:
    assert normalize_name("علاء") != normalize_name("علا")
    assert normalize_name("علاء") == "علاء"


def test_invisible_characters_removed() -> None:
    zwj, rlm = chr(0x200D), chr(0x200F)
    assert normalize_name(f"مح{zwj}مد {rlm}علي") == "محمد علي"


def test_particles() -> None:
    assert normalize_name("محمد بن علي") == "محمد بن علي"
    assert normalize_name("محمد بن علي", drop_particles=True) == "محمد علي"
    assert normalize_name("فاطمة بنت عمر", drop_particles=True) == "فاطمه عمر"
    assert name_parts("محمد ابن علي بن عمر") == ("محمد", "علي", "عمر")
    assert name_parts("محمد بن علي", drop_particles=False) == ("محمد", "بن", "علي")
    # A first word is never a particle.
    assert name_parts("بنت") == ("بنت",)


def test_never_transliterates() -> None:
    assert normalize_name("Mohamed") == "mohamed"
    assert normalize_name("محمد") != normalize_name("Mohamed")


def test_parts_and_key() -> None:
    name = "مُحمّد أحمد عبد الله الحسن"
    assert name_parts(name) == ("محمد", "احمد", "عبدالله", "الحسن")
    assert name_key(name) == "محمد احمد عبدالله"
    assert name_key(name, parts=1) == "محمد"
    assert name_key("") == ""
    with pytest.raises(InvalidParameterError):
        name_key(name, parts=0)


def test_rules_version_is_stable() -> None:
    assert NAME_RULES_VERSION == "1"


# ---- similarity ------------------------------------------------------------------------


def test_spelling_variants_score_one() -> None:
    assert name_similarity("مُحَمَّد أحمد عبد الله", "محمد احمد عبدالله") == 1.0
    assert name_similarity("فاطمة عمر حسن", "فاطمه عمر حسن") == 1.0


def test_three_versus_four_parts_scores_high() -> None:
    s = name_similarity("فاطمة عمر حسن", "فاطمة عمر حسن عثمان")
    assert 0.95 <= s < 1.0


def test_swapped_father_and_grandfather_scores_lower() -> None:
    same = name_similarity("محمد أحمد علي", "محمد أحمد علي")
    swapped = name_similarity("محمد أحمد علي", "محمد علي أحمد")
    assert same == 1.0
    assert swapped < 0.6


def test_different_given_names_of_brothers_score_low() -> None:
    # One letter at the start differs: different people, not a spelling variant.
    assert name_similarity("محمد أحمد علي", "أحمد أحمد علي") < 0.7


def test_typo_in_one_part_scores_high() -> None:
    assert name_similarity("فاطمة علي حسن", "فاطنة علي حسن") >= 0.9


def test_short_names_are_capped() -> None:
    assert name_similarity("محمد", "محمد") == 0.6
    assert name_similarity("محمد علي", "محمد علي") == 0.9
    assert name_similarity("", "محمد علي") == 0.0


def test_jaro_winkler_reference_values() -> None:
    # Classic textbook values for the metric.
    assert round(jaro_winkler("MARTHA", "MARHTA"), 4) == 0.9611
    assert round(jaro_winkler("DWAYNE", "DUANE"), 4) == 0.84
    assert round(jaro_winkler("DIXON", "DICKSONX"), 4) == 0.8133
    assert jaro_winkler("", "") == 0.0
    assert jaro_winkler("abc", "xyz") == 0.0
    with pytest.raises(InvalidParameterError):
        jaro_winkler("a", "b", prefix_scale=0.5)


_ALPHABET = [
    *"ابتثجحخدذرسشصضطظعغفقكلمنهويءأإآٱؤئةى",
    " ",
    " ",
    "ـ",
    "َ",
    "ّ",
    "ْ",
    ".",
    "-",
    "٣",
    " عبد ",
    " ابو ",
    " الله ",
    " بن ",
    " ابن ",
    " بنت ",
    " الدين ",
    "ﷲ",
    "A",
]


def _random_names(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(_ALPHABET) for _ in range(rng.randint(0, 30))) for _ in range(n)]


@pytest.mark.parametrize("drop", [False, True])
def test_normalisation_is_idempotent(drop: bool) -> None:
    for text in _random_names(2000, 7):
        once = normalize_name(text, drop_particles=drop)
        assert normalize_name(once, drop_particles=drop) == once, text


def test_similarity_properties() -> None:
    names = _random_names(300, 11)
    rng = random.Random(3)
    for a in names:
        b = rng.choice(names)
        s = name_similarity(a, b)
        assert 0.0 <= s <= 1.0
        assert s == name_similarity(b, a)
        assert name_similarity(a, a) == name_similarity(normalize_name(a), a)


def test_determinism_across_processes() -> None:
    code = (
        "from aitextkit import name_similarity, normalize_name;"
        "print(normalize_name('أبو بكر عبد الله'), name_similarity('حسن علي', 'حسين علي'))"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONIOENCODING": "utf-8"},
        ).stdout
        for seed in ("1", "2")
    }
    assert len(outs) == 1


def test_bad_input() -> None:
    with pytest.raises(InvalidParameterError):
        normalize_name(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        normalize_name("م" * (MAX_NAME_CHARS + 1))


# ---- duplicates --------------------------------------------------------------------------

RECORDS = [
    {"id": "s1", "first": "محمد", "father": "أحمد", "grand": "عبد الله", "class": "3A"},
    {"id": "s2", "first": "مُحمد", "father": "احمد", "grand": "عبدالله", "class": "3a"},
    {"id": "s3", "first": "أحمد", "father": "أحمد", "grand": "عبد الله", "class": "3A"},
    {"id": "s4", "first": "فاطمة", "father": "عمر", "grand": "حسن", "class": "4B"},
    {"id": "s5", "first": "فاطمه", "father": "عمر", "grand": "حسن عثمان", "class": "4B"},
    {"id": "s6", "first": "محمد", "father": "أحمد", "grand": "عبد الله", "class": "5C"},
    {"id": "s7", "first": "", "father": "", "grand": "", "class": "3A"},
]
FIELDS = ("first", "father", "grand")


def test_duplicate_groups_ids_only() -> None:
    r = find_name_duplicates(RECORDS, key_fields=FIELDS, block_by=("class",))
    assert [g.ids for g in r.groups] == [("s1", "s2"), ("s4", "s5")]
    first = r.groups[0].pairs[0]
    assert (first.a, first.b, first.score, first.parts) == ("s1", "s2", 1.0, ("exact",) * 3)
    assert r.groups[1].pairs[0].parts == ("exact", "exact", "exact", "missing")
    assert r.skipped == 1
    assert r.records == 7
    payload = json.dumps(r.to_dict(), ensure_ascii=False)
    for word in ("محمد", "فاطم", "عمر", "حسن"):
        assert word not in payload
    g = r.guidance()
    assert "never merge" in g.next_steps[0]
    assert any("no usable name" in c for c in g.caveats)


def test_without_blocks_compares_everyone() -> None:
    r = find_name_duplicates(RECORDS, key_fields=FIELDS)
    assert [g.ids for g in r.groups] == [("s1", "s2", "s6"), ("s4", "s5")]
    assert r.pairs_compared == 15


def test_include_names_on_request() -> None:
    r = find_name_duplicates(RECORDS, key_fields=FIELDS, block_by=("class",), include_names=True)
    assert r.groups[0].pairs[0].names == ("محمد احمد عبدالله", "محمد احمد عبدالله")


def test_ids_default_to_position_and_are_deterministic() -> None:
    rows = [{"name": "علي عمر حسن"}, {"name": "علي عمر حسن"}, {"name": "سارة علي"}]
    r = find_name_duplicates(rows)
    assert r.groups[0].ids == (0, 1)
    assert find_name_duplicates(list(reversed(rows))).groups[0].ids == (1, 2)
    assert r.to_dict() == find_name_duplicates(rows).to_dict()


def test_duplicate_limits_and_errors() -> None:
    rows = [{"id": i, "name": "علي عمر حسن"} for i in range(10)]
    with pytest.raises(ResourceLimitError):
        find_name_duplicates(rows, max_pairs=10)
    with pytest.raises(InvalidParameterError):
        find_name_duplicates("abc")  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        find_name_duplicates([1, 2])  # type: ignore[list-item]
    with pytest.raises(InvalidParameterError):
        find_name_duplicates(rows, threshold=2)
    with pytest.raises(InvalidParameterError):
        find_name_duplicates(rows, key_fields=())


def test_through_the_registry() -> None:
    c = caps.get_capability("text.names.duplicates")
    assert not c.gated
    r = caps.call(
        "text.names.duplicates",
        {"records": RECORDS, "key_fields": list(FIELDS), "block_by": ["class"]},
    )
    assert caps.result_to_json(r)["groups"][0]["ids"] == ["s1", "s2"]
    assert caps.call("text.names.similarity", {"a": "عبد الله علي", "b": "عبدالله علي"}) == 0.9
    assert caps.call("text.names.normalize", {"text": "أبو بكر"}) == "ابوبكر"
