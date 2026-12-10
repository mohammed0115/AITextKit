"""index_texts: tables and folders, layouts, statuses, problems, legacy encodings."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from aitextkit import InvalidParameterError, LoadLimits
from aitextkit.dataset import index_texts, validate_index
from aitextkit.dataset.index import text_id_of

from .synth import write_csv, write_jsonl

ROWS = [
    {"text": "الطقس جميل اليوم", "label": "weather", "split": "Train", "g": "a"},
    {"text": "الطقس جميل اليوم", "label": "weather", "split": "validation", "g": "b"},
    {"text": "الطعام لذيذ جدا", "label": "cooking", "split": "test", "g": ""},
    {"text": "", "label": "cooking", "split": "test", "g": ""},
]


def test_table_index(tmp_path: Path) -> None:
    src = write_csv(tmp_path / "t.csv", ROWS)
    idx = index_texts(
        src, text_column="text", label_column="label", split_column="split", group_column="g"
    )
    assert [r.status for r in idx.records] == ["ok", "ok", "ok", "empty"]
    assert [r.ref for r in idx.records] == ["row:1", "row:2", "row:3", "row:4"]
    assert [r.split for r in idx.records[:3]] == ["train", "val", "test"]
    assert idx.records[2].group is None
    assert idx.records[0].text_id == text_id_of("الطقس جميل اليوم")
    assert idx.text(idx.records[0].text_id or "") == "الطقس جميل اليوم"
    assert idx.duplicates() == {idx.records[0].text_id: ("row:1", "row:2")}
    codes = [c.code for c in idx.caveats()]
    assert "dataset.duplicate_texts" in codes
    assert "dataset.duplicates_across_splits" in codes
    assert "dataset.problem_rows" in codes
    d = idx.to_dict()
    assert validate_index(d) == []
    assert "الطقس" not in json.dumps(d, ensure_ascii=False)
    assert d["guidance"]["summary"].startswith("4 row(s)")


def test_missing_columns_and_text(tmp_path: Path) -> None:
    src = write_jsonl(tmp_path / "t.jsonl", [{"text": "نص"}, {"other": "x"}, {"text": None}])
    idx = index_texts(src)
    assert [r.status for r in idx.records] == ["ok", "missing_text", "missing_text"]
    with pytest.raises(InvalidParameterError, match="columns not found"):
        index_texts(src, label_column="label")
    with pytest.raises(InvalidParameterError):
        index_texts(tmp_path / "nothing.csv")


def test_too_long_text(tmp_path: Path) -> None:
    src = write_csv(tmp_path / "t.csv", [{"text": "ا" * 50}, {"text": "قصير"}])
    idx = index_texts(src, limits=LoadLimits(max_text_chars=10))
    assert [r.status for r in idx.records] == ["too_long", "ok"]
    assert idx.problems[0].code == "text.too_long"


def _tree(root: Path, files: dict[str, bytes]) -> Path:
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return root


def test_class_folders_with_legacy_file(tmp_path: Path) -> None:
    root = _tree(
        tmp_path / "ds",
        {
            "weather/a.txt": "السماء صافية".encode(),
            "weather/b.txt": "المطر غزير".encode("cp1256"),
            "cooking/c.txt": "\ufeffالخبز طازج".encode(),
            "cooking/notes.md": b"ignored",
            ".hidden/d.txt": b"hidden",
            "loose.txt": "بلا تصنيف".encode(),
            "weather/bin.txt": b"\x00\x01",
        },
    )
    idx = index_texts(root)
    assert idx.layout == "class_folders"
    by_ref = {r.ref: r for r in idx.records}
    assert set(by_ref) == {
        "cooking/c.txt",
        "loose.txt",
        "weather/a.txt",
        "weather/b.txt",
        "weather/bin.txt",
    }
    assert by_ref["weather/b.txt"].legacy_encoding
    assert by_ref["weather/b.txt"].status == "ok"
    assert by_ref["weather/bin.txt"].status == "unreadable"
    assert by_ref["loose.txt"].label is None
    assert idx.text(by_ref["cooking/c.txt"].text_id or "") == "الخبز طازج"
    assert idx.ignored_files == 1
    codes = [c.code for c in idx.caveats()]
    assert {"dataset.legacy_encoding", "dataset.unlabelled", "dataset.problem_rows"} <= set(codes)
    assert validate_index(idx.to_dict()) == []


def test_split_class_folders(tmp_path: Path) -> None:
    root = _tree(
        tmp_path / "ds",
        {
            "train/pos/a.txt": "جيد جدا".encode(),
            "Validation/neg/b.txt": "سيء جدا".encode(),
            "test/pos/c.txt": "ممتاز".encode(),
        },
    )
    idx = index_texts(root)
    assert idx.layout == "split_class_folders"
    assert {(r.split, r.label) for r in idx.records} == {
        ("train", "pos"),
        ("val", "neg"),
        ("test", "pos"),
    }
    flat = _tree(tmp_path / "flat", {"a.txt": b"one", "b.txt": b"two"})
    assert index_texts(flat).layout == "flat"
    with pytest.raises(InvalidParameterError):
        index_texts(flat, label_column="x")


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need privileges on Windows")
def test_symlinks_skipped(tmp_path: Path) -> None:
    root = _tree(tmp_path / "ds", {"a/x.txt": "نص".encode()})
    outside = _tree(tmp_path / "out", {"secret.txt": "سر".encode()})
    (root / "a" / "link.txt").symlink_to(outside / "secret.txt")
    (root / "b").symlink_to(outside, target_is_directory=True)
    idx = index_texts(root)
    assert [r.ref for r in idx.records] == ["a/x.txt"]
    assert sorted(p.code for p in idx.problems) == ["walk.symlink_skipped"] * 2


def test_max_files(tmp_path: Path) -> None:
    root = _tree(tmp_path / "ds", {f"f{i}.txt": b"text" for i in range(5)})
    idx = index_texts(root, limits=LoadLimits(max_files=3))
    assert idx.truncated
    assert len(idx.records) == 3
    assert "dataset.truncated" in [c.code for c in idx.caveats()]


def test_labels_balance_and_similar(tmp_path: Path) -> None:
    rows = [{"text": f"نص رقم {i}", "label": "أ" if i < 22 else "ا"} for i in range(24)]
    rows += [{"text": "شيء آخر", "label": "ب"}]
    idx = index_texts(write_csv(tmp_path / "t.csv", rows), label_column="label")
    codes = [c.code for c in idx.caveats()]
    assert "dataset.similar_labels" in codes
    assert "dataset.label_imbalance" in codes
    assert "dataset.few_texts_per_label" in codes


def test_deterministic(tmp_path: Path) -> None:
    src = write_csv(tmp_path / "t.csv", ROWS)
    a = index_texts(src, label_column="label").to_json()
    b = index_texts(src, label_column="label").to_json()
    assert a == b
