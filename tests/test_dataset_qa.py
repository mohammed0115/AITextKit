"""check_texts: normalised and near duplicates, leakage, conflicts, balance, privacy."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aitextkit import InvalidParameterError
from aitextkit.dataset import QALimits, check_texts, index_texts, validate_qa
from aitextkit.dataset.minhash import jaccard, near_pairs, shingle_hashes, signatures

from .synth import two_class_rows, write_csv

BASE = "ذهب الطالب إلى المدرسة في الصباح الباكر مع أخيه الصغير وصديقه"


def _qa(tmp_path: Path, rows: list[dict[str, str]], **kw: object) -> tuple:  # type: ignore[type-arg]
    cols = {k for r in rows for k in r}
    idx = index_texts(
        write_csv(tmp_path / "t.csv", rows),
        label_column="label" if "label" in cols else None,
        split_column="split" if "split" in cols else None,
        group_column="group" if "group" in cols else None,
    )
    return idx, check_texts(idx, **kw)  # type: ignore[arg-type]


def test_diacritics_variant_is_a_normalised_duplicate(tmp_path: Path) -> None:
    rows = [
        {"text": BASE, "label": "a", "split": "train"},
        {
            "text": "ذهبَ الطالبُ إلى المدرسةِ في الصباحِ الباكرِ مع أخيهِ الصغيرِ وصديقِهِ",
            "label": "a",
            "split": "test",
        },
        {
            "text": "ذهب الطالب الى المدرسه في الصباح الباكر مع اخيه الصغير وصديقه",
            "label": "b",
            "split": "train",
        },
        {"text": "الطعام في المطبخ لذيذ جدا اليوم", "label": "b", "split": "train"},
    ]
    idx, qa = _qa(tmp_path, rows)
    ids = [r.text_id for r in idx.records]
    assert len(set(ids)) == 4  # different bytes
    t = {x.text_id: x for x in qa.texts}
    assert t[ids[0]].cluster_id == t[ids[1]].cluster_id == t[ids[2]].cluster_id == min(ids[:3])
    assert t[ids[3]].cluster_id == ids[3]
    assert qa.totals["normalised_clusters"] == 1
    assert qa.totals["normalised_texts"] == 3
    assert t[ids[0]].leak
    assert t[ids[0]].label_conflict
    codes = [c.code for c in qa.caveats()]
    assert {"qa.split_leakage", "qa.label_conflicts", "qa.exact_duplicates"} <= set(codes)
    assert qa.leaks[0]["splits"] == {"test": 1, "train": 2}
    assert validate_qa(qa.to_dict()) == []


def test_near_duplicate_arabic_sentences(tmp_path: Path) -> None:
    rows = [
        {"text": BASE, "split": "train"},
        {"text": BASE + " أيضا", "split": "test"},
        {"text": "الجو بارد والرياح قوية في المساء والغيوم كثيفة فوق المدينة", "split": "train"},
    ]
    idx, qa = _qa(tmp_path, rows)
    a, b, c = (r.text_id for r in idx.records)
    t = {x.text_id: x for x in qa.texts}
    assert t[a].near_dup
    assert t[b].near_dup
    assert not t[c].near_dup
    assert t[a].cluster_id == t[b].cluster_id == min(a, b)
    assert t[a].group_id == t[a].cluster_id
    assert qa.clusters()[0]["kind"] == "near"
    assert "qa.near_duplicates" in [x.code for x in qa.caveats()]
    assert "qa.split_leakage" in [x.code for x in qa.caveats()]
    _, off = _qa(tmp_path, rows, near_duplicates=False)
    assert off.totals["near_clusters"] == 0
    _, strict = _qa(tmp_path, rows, near_threshold=1.0)
    assert strict.totals["near_clusters"] == 0


def test_declared_groups_join_and_leak(tmp_path: Path) -> None:
    rows = [
        {"text": "السماء صافية والشمس مشرقة اليوم", "group": "g1", "split": "train"},
        {"text": "الخبز طازج والحساء ساخن في المطبخ", "group": "g1", "split": "test"},
        {"text": "المطر غزير في المساء على المدينة", "group": "g2", "split": "train"},
    ]
    idx, qa = _qa(tmp_path, rows)
    a, b, c = (r.text_id for r in idx.records)
    t = {x.text_id: x for x in qa.texts}
    assert t[a].group_id == t[b].group_id == min(a, b)
    assert t[a].cluster_id == a
    assert t[b].cluster_id == b
    assert t[c].group_id == c
    assert t[a].leak
    assert not t[c].leak


def test_short_empty_pii_controls_dialect(tmp_path: Path) -> None:
    rows = [
        {"text": "نعم"},
        {"text": "   "},
        {"text": "راسلني على someone@example.org أو اتصل 0912345678 مساء"},
        {"text": "انتبه\u202e لهذا النص المخفي في الرسالة"},
        {"text": "يا زول شنو الحاصل معاك هسي في البيت"},
    ]
    _, qa = _qa(tmp_path, rows)
    codes = {c.code for c in qa.caveats()}
    assert {
        "qa.too_short",
        "qa.empty_texts",
        "qa.pii",
        "qa.controls",
        "qa.dialect_features",
    } <= codes
    assert qa.totals["emails"] == 1
    assert qa.totals["phones"] == 1
    assert qa.totals["bidi_controls"] == 1
    payload = json.dumps(qa.to_dict(), ensure_ascii=False)
    assert "someone@example.org" not in payload
    assert "0912345678" not in payload
    assert "راسلني" not in payload
    dialect = next(c.message for c in qa.caveats() if c.code == "qa.dialect_features")
    assert "not a reliable dialect label" in dialect


def test_per_label_shortcuts(tmp_path: Path) -> None:
    rows = [{"text": f"كلمة {i}", "label": "short"} for i in range(12)]
    rows += [{"text": f"This is a much longer English sentence number {i}", "label": "long"}
             for i in range(12)]  # fmt: skip
    _, qa = _qa(tmp_path, rows, min_words=1)
    codes = {c.code for c in qa.caveats()}
    assert {"qa.length_differs_by_label", "qa.language_differs_by_label", "qa.mixed_languages"} <= (
        codes
    )
    classes = {c["label"]: c for c in qa.classes}
    assert classes["short"]["main_language"] == "ar"
    assert classes["long"]["main_language"] == "en"


def test_limits(tmp_path: Path) -> None:
    rows = two_class_rows(30)
    _, qa = _qa(tmp_path, rows, limits=QALimits(max_texts=10))
    assert qa.totals["not_checked"] == 20
    assert "qa.max_texts" in [c.code for c in qa.caveats()]
    assert sum(1 for t in qa.texts if t.status == "not_checked") == 20
    with pytest.raises(InvalidParameterError):
        QALimits(max_texts=0)


def test_invalid_arguments(tmp_path: Path) -> None:
    idx, _ = _qa(tmp_path, [{"text": "نص"}])
    with pytest.raises(InvalidParameterError):
        check_texts(idx, near_threshold=0)
    with pytest.raises(InvalidParameterError):
        check_texts(idx, min_words=-1)
    with pytest.raises(InvalidParameterError):
        check_texts("index")  # type: ignore[arg-type]


def test_deterministic(tmp_path: Path) -> None:
    rows = two_class_rows(60)
    _, a = _qa(tmp_path, rows)
    _, b = _qa(tmp_path, rows)
    assert a.to_json() == b.to_json()


def test_minhash_primitives() -> None:
    s1 = shingle_hashes("abcdefghij")
    s2 = shingle_hashes("abcdefghik")
    assert len(s1) == 6
    assert jaccard(s1, s1) == 1.0
    assert 0 < jaccard(s1, s2) < 1
    assert shingle_hashes("abc") == frozenset()
    sig = signatures([s1, s1])
    assert (sig[0] == sig[1]).all()
    pairs, checks, stopped = near_pairs([s1, s1, frozenset()], 0.9, 10)
    assert pairs == [(0, 1, 1.0)]
    assert checks == 1
    assert not stopped
