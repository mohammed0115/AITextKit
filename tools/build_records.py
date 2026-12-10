#!/usr/bin/env python3
"""Turn a text dataset into a table of text features with column roles; local only.

python tools/build_records.py <table-or-folder> --out records/
    [--text-column text] [--label-column label] [--split-column split]
    [--group-column author] [--encoding cp1256] [--features length,script,chars,ngram]
    [--ngram-dims 256] [--threshold 0.7] [--min-words 3] [--no-near]
    [--qa-out qa.json] [--index-out index.json]

Indexes the source (a .csv/.tsv/.jsonl/.json table or a folder of .txt files), checks it
and writes ``records.csv`` + ``schema.json`` into ``--out``. Prints the plain-language
summaries. Exit code 1 if a text was excluded, a limit was reached, texts leak between
splits or there are no rows.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aitextkit.dataset import DEFAULT_FEATURES, build_records, check_texts, index_texts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="folder for the records files")
    ap.add_argument("--text-column", default="text")
    ap.add_argument("--label-column", default=None)
    ap.add_argument("--split-column", default=None)
    ap.add_argument("--group-column", default=None)
    ap.add_argument("--encoding", default=None, help="force an encoding (default: detect)")
    ap.add_argument("--features", default=",".join(DEFAULT_FEATURES))
    ap.add_argument("--ngram-dims", type=int, default=256)
    ap.add_argument("--threshold", type=float, default=0.7, help="near-duplicate Jaccard")
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--no-near", action="store_true", help="skip the near-duplicate search")
    ap.add_argument("--qa-out", type=Path, default=None, help="write the QA as JSON")
    ap.add_argument("--index-out", type=Path, default=None, help="write the index as JSON")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    index = index_texts(
        a.source,
        text_column=a.text_column,
        label_column=a.label_column,
        split_column=a.split_column,
        group_column=a.group_column,
        encoding=a.encoding,
    )
    if a.index_out:
        a.index_out.write_text(index.to_json(), encoding="utf-8")
    qa = check_texts(
        index, near_threshold=a.threshold, near_duplicates=not a.no_near, min_words=a.min_words
    )
    if a.qa_out:
        a.qa_out.write_text(qa.to_json(), encoding="utf-8")
    features = [f.strip() for f in a.features.split(",") if f.strip()]
    records = build_records(index, qa, features=features, ngram_dims=a.ngram_dims)
    records.write(a.out)
    for result in (index, qa, records):
        g = result.guidance()
        print(g.summary)
        for c in g.caveats:
            print(f"  - {c}")
    clean = bool(records.rows) and not records.excluded
    truncated = records.index_truncated or records.qa_truncated
    return 0 if clean and not truncated and not qa.leaks else 1


if __name__ == "__main__":
    sys.exit(main())
