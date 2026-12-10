"""build_records: roles, features, CSV safety, sidecar, round trip, determinism."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aitextkit import InvalidParameterError
from aitextkit.dataset import (
    CSV_DIALECT,
    build_records,
    check_texts,
    index_texts,
    ngram_vector,
    read_records,
    validate_records_schema,
)

from .synth import two_class_rows, write_csv

ROOT = Path(__file__).resolve().parent.parent


def _records(tmp_path: Path, rows: list[dict[str, str]], **kw: object):  # type: ignore[no-untyped-def]
    idx = index_texts(
        write_csv(tmp_path / "t.csv", rows),
        label_column="label",
        split_column="split",
        group_column="author",
    )
    qa = check_texts(idx)
    return idx, qa, build_records(idx, qa, **kw)  # type: ignore[arg-type]


def test_roles_and_columns(tmp_path: Path) -> None:
    _, _, rec = _records(tmp_path, two_class_rows(40))
    roles = {c.name: c.role for c in rec.columns}
    assert roles["text_id"] == "id"
    assert roles["ref"] == "path"
    assert roles["label"] == "target"
    assert roles["group_id"] == "group"
    assert roles["split"] == "split"
    for name, role in roles.items():
        assert (role == "feature") == name.startswith("feat.")
    assert {"status", "cluster_id", "too_short", "pii_count", "language"} <= {
        c.name for c in rec.columns if c.role == "qa"
    }
    feats = rec.feature_names
    assert len(feats) == 4 + 4 + 5 + 256
    assert not {"text_id", "ref", "split", "group_id", "label"} & set(feats)
    fams = {f["name"]: f["dims"] for f in rec.feature_families()}
    assert fams == {"length": 4, "script": 4, "chars": 5, "ngram": 256}
    assert validate_records_schema(rec.to_dict()) == []


def test_feature_values(tmp_path: Path) -> None:
    _, _, rec = _records(tmp_path, two_class_rows(10), features=["script", "ngram"], ngram_dims=32)
    names = [c.name for c in rec.columns]
    row = rec.rows[0]
    assert row[names.index("feat.script.arabic_share")] == 1.0
    vec = [row[names.index(f"feat.ngram.{i:02d}")] for i in range(32)]
    assert sum(v * v for v in vec) == pytest.approx(1.0)


def test_ngram_vector_is_arabic_aware() -> None:
    a = ngram_vector("ذهبَ الطالبُ إلى المدرسةِ", 64)
    b = ngram_vector("ذهب الطالب الى المدرسه", 64)
    assert a == b
    assert ngram_vector("", 16) == [0.0] * 16
    with pytest.raises(InvalidParameterError):
        ngram_vector("x", 4)
    with pytest.raises(InvalidParameterError):
        ngram_vector("x", 16, (3, 2))


def test_write_read_round_trip(tmp_path: Path) -> None:
    rows = two_class_rows(20)
    rows[0]["label"] = "=cmd()"
    rows[1]["label"] = "'quoted"
    _, _, rec = _records(tmp_path, rows)
    out = tmp_path / "rec"
    rec.write(out)
    sidecar = json.loads((out / "schema.json").read_text(encoding="utf-8"))
    data = (out / "records.csv").read_bytes()
    assert sidecar["files"]["csv"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert sidecar["csv"] == CSV_DIALECT
    assert validate_records_schema(sidecar) == []
    cells = list(csv.reader(io.StringIO(data.decode("utf-8"))))
    labels = {r[cells[0].index("label")] for r in cells[1:]}
    assert "'=cmd()" in labels
    assert "''quoted" in labels
    back = read_records(out)
    assert back.rows == rec.rows
    assert back.columns == rec.columns
    assert read_records(out / "records.csv").rows == rec.rows
    (out / "records.csv").write_bytes(data + b"x")
    with pytest.raises(InvalidParameterError, match="SHA-256"):
        read_records(out)


def test_texts_never_written(tmp_path: Path) -> None:
    rows = two_class_rows(10)
    rows[0]["text"] = "رسالة سرية إلى someone@example.org"
    _, _, rec = _records(tmp_path, rows)
    rec.write(tmp_path / "rec")
    blob = (tmp_path / "rec" / "records.csv").read_text(encoding="utf-8")
    blob += (tmp_path / "rec" / "schema.json").read_text(encoding="utf-8")
    assert "سرية" not in blob
    assert "someone@example.org" not in blob


def test_caveats_and_guidance(tmp_path: Path) -> None:
    _, _, rec = _records(tmp_path, two_class_rows(20))
    codes = {c.code for c in rec.caveats()}
    assert "records.leak" in codes  # authors span splits in this synthetic set
    g = rec.guidance()
    assert any("role is 'feature'" in s for s in g.next_steps)
    assert any("group_id" in s for s in g.next_steps)


def test_mismatched_qa_refused(tmp_path: Path) -> None:
    idx, _, _ = _records(tmp_path, two_class_rows(10))
    (tmp_path / "b").mkdir()
    idx2, qa2, _ = _records(tmp_path / "b", two_class_rows(12))
    with pytest.raises(InvalidParameterError, match="fingerprints"):
        build_records(idx, qa2)
    with pytest.raises(InvalidParameterError):
        build_records(idx2, qa2, features=["colour"])
    with pytest.raises(InvalidParameterError):
        build_records(idx2, qa2, features="ngram")


_SCRIPT = """
import sys, hashlib
sys.path.insert(0, sys.argv[2])
from aitextkit.dataset import index_texts, check_texts, build_records
idx = index_texts(sys.argv[1], label_column="label", split_column="split", group_column="author")
qa = check_texts(idx)
rec = build_records(idx, qa)
print(hashlib.sha256(rec.csv_bytes()).hexdigest())
print(hashlib.sha256(qa.to_json().encode()).hexdigest())
"""


def test_deterministic_across_processes(tmp_path: Path) -> None:
    src = write_csv(tmp_path / "t.csv", two_class_rows(60))
    outs = set()
    for seed in ("0", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        res = subprocess.run(
            [sys.executable, "-c", _SCRIPT, str(src), str(ROOT)],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        outs.add(res.stdout.strip())
    assert len(outs) == 1
