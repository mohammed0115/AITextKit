"""Synthetic Arabic and English texts for the tests (generic sentences, no real data)."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

WEATHER = [
    "السماء",
    "ممطرة",
    "الشمس",
    "مشرقة",
    "الرياح",
    "قوية",
    "الغيوم",
    "كثيفة",
    "الحرارة",
    "مرتفعة",
    "الطقس",
    "بارد",
    "المطر",
    "غزير",
    "الجو",
    "معتدل",
]
COOKING = [
    "الطعام",
    "لذيذ",
    "الأرز",
    "مطبوخ",
    "الخبز",
    "طازج",
    "الملح",
    "قليل",
    "السكر",
    "كثير",
    "المطبخ",
    "نظيف",
    "الحساء",
    "ساخن",
    "الخضار",
    "مقطعة",
]
FILLERS = ["اليوم", "في", "هذا", "الصباح", "جدا", "كان", "مع", "بعد", "الظهر"]
TOPICS = {"weather": WEATHER, "cooking": COOKING}


def sentence(rng: random.Random, topic: str, n_words: int = 8) -> str:
    """One synthetic sentence: mostly topic words, some fillers."""
    words = [
        rng.choice(TOPICS[topic]) if rng.random() < 0.75 else rng.choice(FILLERS)
        for _ in range(n_words)
    ]
    return " ".join(words) + "."


def two_class_rows(n: int = 120, seed: int = 7) -> list[dict[str, str]]:
    """Rows with text, label, split and an author group (3 texts per author)."""
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    for i in range(n):
        topic = "weather" if i % 2 == 0 else "cooking"
        rows.append(
            {
                "text": sentence(rng, topic, rng.randint(7, 12)),
                "label": topic,
                "split": "train" if i % 5 else "test",
                "author": f"a{i // 6:03d}",
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, str]], delimiter: str = ",") -> Path:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter=delimiter)
        w.writeheader()
        w.writerows(rows)
    return path


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return path
