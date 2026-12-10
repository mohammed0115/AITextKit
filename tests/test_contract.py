"""End-to-end contract: records -> grouped cross-validation on synthetic two-class Arabic texts.

Reads the written files by roles (as a downstream tabular tool would): features are the
columns with role ``feature`` only; ``label`` is the target and ``group_id`` the group.
With pandas + scikit-learn installed the sklearn path runs too; the stdlib path always runs.
"""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

import pytest

from aitextkit.dataset import build_records, check_texts, index_texts

from .synth import sentence


def _rows(n: int = 160, seed: int = 11) -> list[dict[str, str]]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        topic = "weather" if i % 2 == 0 else "cooking"
        text = sentence(rng, topic, rng.randint(6, 11))
        if i % 7 == 0:  # some texts with diacritics
            text = text.replace("ا", "اَ")
        rows.append({"text": text, "label": topic, "author": f"a{i // 4:03d}"})
    return rows


def _write(tmp_path: Path) -> Path:
    src = tmp_path / "t.csv"
    with src.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["text", "label", "author"])
        w.writeheader()
        w.writerows(_rows())
    idx = index_texts(src, label_column="label", group_column="author")
    qa = check_texts(idx)
    build_records(idx, qa).write(tmp_path / "rec")
    return tmp_path / "rec"


def _load(folder: Path) -> tuple[list[list[float]], list[str], list[str], list[str]]:
    sidecar = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
    cols = sidecar["columns"]
    feats = [c["name"] for c in cols if c["role"] == "feature"]
    target = next(c["name"] for c in cols if c["role"] == "target")
    group = next(c["name"] for c in cols if c["role"] == "group")
    never = [c["name"] for c in cols if c["role"] in ("id", "path", "qa", "meta", "split")]
    assert not set(never) & set(feats)
    with (folder / "records.csv").open(encoding="utf-8", newline="") as fh:
        data = list(csv.DictReader(fh))
    x = [[float(r[f]) for f in feats] for r in data]
    return x, [r[target] for r in data], [r[group] for r in data], feats


def _centroid_accuracy(x: list[list[float]], y: list[str], groups: list[str]) -> float:
    ordered = sorted(set(groups))
    fold = {g: i % 5 for i, g in enumerate(ordered)}
    right = total = 0
    for k in range(5):
        train = [i for i, g in enumerate(groups) if fold[g] != k]
        test = [i for i, g in enumerate(groups) if fold[g] == k]
        assert not {groups[i] for i in train} & {groups[i] for i in test}
        cents: dict[str, list[float]] = {}
        for label in set(y):
            members = [x[i] for i in train if y[i] == label]
            cents[label] = [sum(col) / len(members) for col in zip(*members, strict=True)]
        for i in test:
            best = min(cents, key=lambda c: math.dist(x[i], cents[c]))
            right += best == y[i]
            total += 1
    return right / total


def test_grouped_cv_stdlib(tmp_path: Path) -> None:
    x, y, groups, feats = _load(_write(tmp_path))
    assert len(set(groups)) >= 5
    assert all(f.startswith("feat.") for f in feats)
    assert _centroid_accuracy(x, y, groups) >= 0.85


def test_grouped_cv_sklearn(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    sk_model = pytest.importorskip("sklearn.model_selection")
    sk_linear = pytest.importorskip("sklearn.linear_model")
    folder = _write(tmp_path)
    sidecar = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
    roles = {c["name"]: c["role"] for c in sidecar["columns"]}
    df = pd.read_csv(folder / "records.csv", keep_default_na=False, dtype={"label": str})
    feats = [c for c, r in roles.items() if r == "feature"]
    target = next(c for c, r in roles.items() if r == "target")
    group = next(c for c, r in roles.items() if r == "group")
    scores = sk_model.cross_val_score(
        sk_linear.LogisticRegression(max_iter=2000),
        df[feats],
        df[target],
        groups=df[group],
        cv=sk_model.GroupKFold(n_splits=5),
    )
    assert scores.mean() >= 0.85
