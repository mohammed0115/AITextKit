"""``index_texts``: one record per row or file of a text dataset (schema
``aitextkit.text_index``).

Sources:

* a table file (``.csv``, ``.tsv``, ``.jsonl``, ``.json``): one text per row from
  ``text_column``; optional ``label_column``, ``split_column`` and ``group_column``;
* a folder of ``.txt`` files: one text per file. Labels come from class subfolders
  (``<label>/<file>.txt``); when every top-level folder is a split name (``train``,
  ``val``, ``test`` and aliases), the layout is ``<split>/<label>/<file>.txt``. Hidden
  entries are skipped; symbolic links are skipped and reported.

``text_id`` is the SHA-256 of the text in Unicode NFC, UTF-8 encoded (no other change), so
identical texts share an id wherever they are. The texts stay in memory with the index
(``TextIndex.text``) for ``check_texts`` and ``build_records``; they are never written
into the index JSON, which holds ids, references (``row:<n>`` or the file path relative to
the folder), labels, splits, groups, statuses and counts only.
"""

from __future__ import annotations

import hashlib
import json
import os
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .._version import __version__
from ..errors import InvalidParameterError, TextLoadError, TextTooLargeError
from ..guidance import Guidance, build_guidance, next_step_text, summary_text
from ..loader import LoadLimits, decode_bytes, load_table
from ..normalize import match_key
from .model import Caveat, canonical_sha256, make_caveat

__all__ = [
    "INDEX_SCHEMA_ID",
    "INDEX_SCHEMA_VERSION",
    "LAYOUTS",
    "PROBLEM_CODES",
    "SPLIT_ALIASES",
    "STATUSES",
    "IndexProblem",
    "TextIndex",
    "TextRecord",
    "index_texts",
]

INDEX_SCHEMA_ID = "aitextkit.text_index"
INDEX_SCHEMA_VERSION = "1.0.0"

#: Record statuses; only ``ok`` texts are checked and become records.
STATUSES: tuple[str, ...] = ("ok", "empty", "too_long", "missing_text", "unreadable", "too_large")
#: Layouts ``index_texts`` reports.
LAYOUTS: tuple[str, ...] = (
    "table",
    "flat",
    "class_folders",
    "split_folders",
    "split_class_folders",
)
#: Every problem code an index can carry.
PROBLEM_CODES: tuple[str, ...] = (
    "row.wrong_width",
    "row.not_object",
    "row.bad_json",
    "text.missing",
    "text.empty",
    "text.too_long",
    "file.unreadable",
    "file.too_large",
    "walk.symlink_skipped",
    "walk.max_files",
)
#: Split names (any case) and what they mean.
SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "dev": "val",
    "test": "test",
    "testing": "test",
}
#: A label with fewer usable texts than this is named in the caveats.
MIN_PER_LABEL = 10
#: Largest / smallest label count at or above this is named in the caveats.
IMBALANCE_RATIO = 10.0


def _split_value(value: str | None) -> str | None:
    if value is None or not value.strip():
        return None
    v = value.strip().lower()
    return SPLIT_ALIASES.get(v, v)


def _plain(value: str | None) -> str | None:
    return None if value is None or not value.strip() else value.strip()


def text_id_of(text: str) -> str:
    """The ``text_id`` of a text: SHA-256 of its NFC form in UTF-8."""
    return hashlib.sha256(unicodedata.normalize("NFC", text).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class TextRecord:
    """One row or file: ``ref`` (``row:<n>`` or relative path), ``order`` (0-based source
    order), ``text_id`` (``None`` unless the text was read), ``label``, ``split``,
    ``group`` (declared), ``status`` (``STATUSES``), ``chars`` and ``legacy_encoding``."""

    ref: str
    order: int
    text_id: str | None
    label: str | None
    split: str | None
    group: str | None
    status: str
    chars: int
    legacy_encoding: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref": self.ref,
            "order": self.order,
            "text_id": self.text_id,
            "label": self.label,
            "split": self.split,
            "group": self.group,
            "status": self.status,
            "chars": self.chars,
            "legacy_encoding": self.legacy_encoding,
        }


@dataclass(frozen=True, slots=True)
class IndexProblem:
    """Something that kept a row or file out: ``ref``, ``code`` (``PROBLEM_CODES``) and a
    message without text content."""

    ref: str
    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"ref": self.ref, "code": self.code, "message": self.message}


@dataclass(frozen=True)
class TextIndex:
    """What ``index_texts`` found (see the module docstring). The texts are held in memory
    (``text(text_id)``), never serialised."""

    source_kind: str
    source_name: str
    source_format: str
    encoding: str | None
    warnings: tuple[str, ...]
    layout: str
    settings: dict[str, Any]
    records: tuple[TextRecord, ...]
    problems: tuple[IndexProblem, ...]
    truncated: bool
    ignored_files: int = 0
    _texts: dict[str, str] = field(default_factory=dict, repr=False, compare=False)

    # ---- access -------------------------------------------------------------------------
    @property
    def ok_records(self) -> tuple[TextRecord, ...]:
        return tuple(r for r in self.records if r.status == "ok")

    def text(self, text_id: str) -> str:
        """The text with this id (only texts of ``ok`` records are kept)."""
        try:
            return self._texts[text_id]
        except KeyError:
            raise InvalidParameterError(
                f"no text with id {text_id[:12]}... in this index"
            ) from None

    @property
    def has_texts(self) -> bool:
        """Whether every ``ok`` record's text is in memory."""
        return all(r.text_id in self._texts for r in self.ok_records)

    def counts_by_label(self) -> dict[str | None, int]:
        """Usable rows per label (``None``: unlabelled), sorted by label."""
        c = Counter(r.label for r in self.ok_records)
        return dict(sorted(c.items(), key=lambda kv: (kv[0] is None, kv[0] or "")))

    def counts_by_split(self) -> dict[str | None, int]:
        """Usable rows per split (``None``: no split)."""
        c = Counter(r.split for r in self.ok_records)
        return dict(sorted(c.items(), key=lambda kv: (kv[0] is None, kv[0] or "")))

    def duplicates(self) -> dict[str, tuple[str, ...]]:
        """``text_id`` -> refs, for usable texts that appear more than once."""
        refs: dict[str, list[str]] = defaultdict(list)
        for r in self.ok_records:
            assert r.text_id is not None
            refs[r.text_id].append(r.ref)
        return {k: tuple(v) for k, v in sorted(refs.items()) if len(v) > 1}

    def fingerprint(self) -> str:
        """SHA-256 of the records in canonical JSON: ties a check to this index."""
        return canonical_sha256([r.to_dict() for r in self.records])

    # ---- plain language -----------------------------------------------------------------
    def caveats(self) -> tuple[Caveat, ...]:
        """Dataset-level caveats (codes ``dataset.*``)."""
        out: list[Caveat] = []
        ok = self.ok_records
        if not ok:
            out.append(make_caveat("dataset.empty"))
        if self.truncated:
            out.append(make_caveat("dataset.truncated"))
        if self.problems:
            codes = Counter(p.code for p in self.problems)
            listed = ", ".join(f"{c} {n}" for c, n in sorted(codes.items()))
            out.append(make_caveat("dataset.problem_rows", count=len(self.problems), listed=listed))
        legacy = sum(1 for r in self.records if r.legacy_encoding)
        if self.source_kind == "table" and "input.legacy_encoding" in self.warnings:
            legacy = 1
        if legacy:
            out.append(make_caveat("dataset.legacy_encoding", count=legacy))
        dups = self.duplicates()
        if dups:
            out.append(
                make_caveat(
                    "dataset.duplicate_texts",
                    ids=len(dups),
                    refs=sum(len(v) for v in dups.values()),
                )
            )
            by_id: dict[str, list[TextRecord]] = defaultdict(list)
            for r in ok:
                if r.text_id in dups:
                    by_id[r.text_id].append(r)
            splits = sum(1 for rs in by_id.values() if len({r.split for r in rs}) > 1)
            labels = sum(
                1 for rs in by_id.values() if len({r.label for r in rs if r.label is not None}) > 1
            )
            if splits:
                out.append(make_caveat("dataset.duplicates_across_splits", count=splits))
            if labels:
                out.append(make_caveat("dataset.duplicates_across_labels", count=labels))
        labels_count = self.counts_by_label()
        named = {k: v for k, v in labels_count.items() if k is not None}
        labelled = self.layout in ("class_folders", "split_class_folders") or bool(
            self.settings.get("label_column")
        )
        if labelled and None in labels_count and named:
            out.append(make_caveat("dataset.unlabelled", count=labels_count[None]))
        if labelled and len(named) == 1:
            out.append(make_caveat("dataset.single_label", label=next(iter(named))))
        if len(named) >= 2:
            few = {k: v for k, v in named.items() if v < MIN_PER_LABEL}
            if few:
                listed = ", ".join(f"{k} {v}" for k, v in few.items())
                out.append(
                    make_caveat("dataset.few_texts_per_label", limit=MIN_PER_LABEL, listed=listed)
                )
            high, low = max(named.values()), min(named.values())
            if low and high / low >= IMBALANCE_RATIO:
                out.append(
                    make_caveat("dataset.label_imbalance", ratio=high / low, high=high, low=low)
                )
            norm: dict[str, list[str]] = defaultdict(list)
            for k in named:
                norm[" ".join(match_key(k).split())].append(k)
            pairs = [" / ".join(sorted(v)) for v in norm.values() if len(v) > 1]
            if pairs:
                out.append(make_caveat("dataset.similar_labels", pairs="; ".join(sorted(pairs))))
        return tuple(out)

    def next_steps(self) -> tuple[str, ...]:
        """What to do next, most important first."""
        steps: list[str | None] = [next_step_text(c.code) for c in self.caveats()]
        if self.ok_records and not any(r.split for r in self.ok_records):
            steps.append(next_step_text("dataset.advice.no_split"))
        if self.ok_records:
            steps.append(next_step_text("dataset.advice.check"))
        return tuple(dict.fromkeys(s for s in steps if s))

    def summary(self) -> str:
        """One plain line about the index."""
        return summary_text(
            "dataset",
            rows=len(self.records),
            layout=self.layout,
            usable=len(self.ok_records),
            labels=len([k for k in self.counts_by_label() if k is not None]),
            caveats=len(self.caveats()),
        )

    def guidance(self) -> Guidance:
        """Summary, caveats and next steps as one block."""
        return build_guidance(
            self.summary(), [c.message for c in self.caveats()], self.next_steps()
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping, schema ``aitextkit.text_index`` (no text content)."""
        labels = self.counts_by_label()
        splits = self.counts_by_split()
        return {
            "schema": INDEX_SCHEMA_ID,
            "schema_version": INDEX_SCHEMA_VERSION,
            "producer": {"name": "aitextkit", "version": __version__},
            "source": {
                "kind": self.source_kind,
                "name": self.source_name,
                "format": self.source_format,
                "encoding": self.encoding,
                "warnings": list(self.warnings),
            },
            "settings": dict(self.settings),
            "layout": self.layout,
            "counts": {
                "records": len(self.records),
                "usable": len(self.ok_records),
                "distinct_texts": len({r.text_id for r in self.ok_records}),
                "problems": len(self.problems),
                "ignored_files": self.ignored_files,
                "by_status": dict(sorted(Counter(r.status for r in self.records).items())),
                "by_label": [{"label": k, "count": v} for k, v in labels.items()],
                "by_split": [{"split": k, "count": v} for k, v in splits.items()],
            },
            "truncated": self.truncated,
            "index_fingerprint": self.fingerprint(),
            "records": [r.to_dict() for r in self.records],
            "problems": [p.to_dict() for p in self.problems],
            "caveats": [c.to_dict() for c in self.caveats()],
            "next_steps": list(self.next_steps()),
            "guidance": self.guidance().to_dict(),
        }

    def to_json(self, indent: int | None = 2) -> str:
        """``to_dict()`` as JSON text (non-ASCII kept)."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, sort_keys=False)


class _Builder:
    def __init__(self, limits: LoadLimits) -> None:
        self.limits = limits
        self.records: list[TextRecord] = []
        self.problems: list[IndexProblem] = []
        self.texts: dict[str, str] = {}

    def add(
        self,
        ref: str,
        text: str | None,
        label: str | None,
        split: str | None,
        group: str | None,
        legacy: bool = False,
    ) -> None:
        order = len(self.records)
        if text is None:
            self.records.append(
                TextRecord(ref, order, None, label, split, group, "missing_text", 0)
            )
            self.problems.append(IndexProblem(ref, "text.missing", "no text in the text column"))
            return
        if not text.strip():
            self.records.append(
                TextRecord(ref, order, None, label, split, group, "empty", len(text), legacy)
            )
            self.problems.append(IndexProblem(ref, "text.empty", "the text is empty or whitespace"))
            return
        if len(text) > self.limits.max_text_chars:
            self.records.append(
                TextRecord(ref, order, None, label, split, group, "too_long", len(text), legacy)
            )
            self.problems.append(
                IndexProblem(
                    ref,
                    "text.too_long",
                    f"{len(text)} characters, more than LoadLimits.max_text_chars "
                    f"({self.limits.max_text_chars})",
                )
            )
            return
        tid = text_id_of(text)
        self.texts.setdefault(tid, unicodedata.normalize("NFC", text))
        self.records.append(
            TextRecord(ref, order, tid, label, split, group, "ok", len(text), legacy)
        )

    def bad(self, ref: str, code: str, message: str, status: str) -> None:
        order = len(self.records)
        self.records.append(TextRecord(ref, order, None, None, None, None, status, 0))
        self.problems.append(IndexProblem(ref, code, message))


def _index_table(
    path: Path,
    text_column: str,
    label_column: str | None,
    split_column: str | None,
    group_column: str | None,
    encoding: str | None,
    limits: LoadLimits,
) -> TextIndex:
    table = load_table(path, encoding=encoding, limits=limits)
    wanted = {"text_column": text_column}
    for name, col in (
        ("label_column", label_column),
        ("split_column", split_column),
        ("group_column", group_column),
    ):
        if col is not None:
            wanted[name] = col
    missing = {k: v for k, v in wanted.items() if v not in table.columns}
    if missing and table.rows:
        raise InvalidParameterError(
            f"columns not found: {missing}; the table has {list(table.columns)}"
        )
    b = _Builder(limits)
    problem_rows = {p.row: p for p in table.problems}
    rows = dict(table.rows)
    for number in sorted(set(rows) | set(problem_rows)):
        ref = f"row:{number}"
        if number in problem_rows:
            p = problem_rows[number]
            b.problems.append(IndexProblem(ref, p.code, p.message))
            continue
        row = rows[number]
        b.add(
            ref,
            row.get(text_column),
            _plain(row.get(label_column)) if label_column else None,
            _split_value(row.get(split_column)) if split_column else None,
            _plain(row.get(group_column)) if group_column else None,
        )
    return TextIndex(
        source_kind="table",
        source_name=path.name,
        source_format=table.format,
        encoding=table.encoding,
        warnings=table.warnings,
        layout="table",
        settings={
            "text_column": text_column,
            "label_column": label_column,
            "split_column": split_column,
            "group_column": group_column,
        },
        records=tuple(b.records),
        problems=tuple(b.problems),
        truncated=table.truncated,
        _texts=b.texts,
    )


def _walk(root: Path, limits: LoadLimits) -> tuple[list[str], list[IndexProblem], bool, int]:
    files: list[str] = []
    problems: list[IndexProblem] = []
    ignored = 0
    truncated = False
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        keep: list[str] = []
        for d in sorted(dirnames):
            if d.startswith("."):
                continue
            if (here / d).is_symlink():
                rel = (here / d).relative_to(root).as_posix()
                problems.append(IndexProblem(rel, "walk.symlink_skipped", "symbolic link skipped"))
                continue
            keep.append(d)
        dirnames[:] = keep
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            full = here / name
            rel = full.relative_to(root).as_posix()
            if full.is_symlink():
                problems.append(IndexProblem(rel, "walk.symlink_skipped", "symbolic link skipped"))
                continue
            if full.suffix.lower() != ".txt":
                ignored += 1
                continue
            if len(files) >= limits.max_files:
                truncated = True
                problems.append(IndexProblem(rel, "walk.max_files", "LoadLimits.max_files reached"))
                return sorted(files), problems, truncated, ignored
            files.append(rel)
    return sorted(files), problems, truncated, ignored


def _layout(files: list[str]) -> str:
    tops = {f.split("/")[0] for f in files if "/" in f}
    if not tops:
        return "flat"
    if all(t.lower() in SPLIT_ALIASES for t in tops):
        deep = any(f.count("/") >= 2 for f in files)
        return "split_class_folders" if deep else "split_folders"
    return "class_folders"


def _index_folder(root: Path, encoding: str | None, limits: LoadLimits) -> TextIndex:
    files, walk_problems, truncated, ignored = _walk(root, limits)
    layout = _layout(files)
    b = _Builder(limits)
    b.problems.extend(walk_problems)
    for rel in files:
        parts = rel.split("/")
        label: str | None = None
        split: str | None = None
        if layout == "class_folders" and len(parts) >= 2:
            label = parts[0]
        elif layout in ("split_folders", "split_class_folders"):
            split = _split_value(parts[0]) if len(parts) >= 2 else None
            if layout == "split_class_folders" and len(parts) >= 3:
                label = parts[1]
        path = root / rel
        try:
            size = path.stat().st_size
            if size > limits.max_bytes:
                raise TextTooLargeError("too large", limit_name="max_bytes")
            data = path.read_bytes()
            decoded = decode_bytes(data, encoding=encoding)
        except TextTooLargeError:
            b.bad(rel, "file.too_large", "more bytes than LoadLimits.max_bytes", "too_large")
            continue
        except (OSError, TextLoadError) as exc:
            code = getattr(exc, "code", "load.failed")
            b.bad(rel, "file.unreadable", f"cannot be read as text ({code})", "unreadable")
            continue
        b.add(rel, decoded.text, label, split, None, decoded.legacy_encoding)
    return TextIndex(
        source_kind="folder",
        source_name=root.name,
        source_format="txt",
        encoding=encoding,
        warnings=(),
        layout=layout,
        settings={
            "text_column": None,
            "label_column": None,
            "split_column": None,
            "group_column": None,
        },
        records=tuple(b.records),
        problems=tuple(b.problems),
        truncated=truncated,
        ignored_files=ignored,
        _texts=b.texts,
    )


def index_texts(
    source: str | os.PathLike[str],
    *,
    text_column: str = "text",
    label_column: str | None = None,
    split_column: str | None = None,
    group_column: str | None = None,
    encoding: str | None = None,
    limits: LoadLimits | None = None,
) -> TextIndex:
    """Index a text dataset: a CSV/TSV/JSONL/JSON table (one text per row) or a folder of
    ``.txt`` files (labels from class subfolders, splits from split folders).

    ``source``: the table file or the folder. ``text_column``: column holding the text
    (tables). ``label_column``: column holding the label (tables; optional).
    ``split_column``: column holding train/val/test (tables; optional). ``group_column``:
    column whose equal values must stay in one fold, e.g. one author or one conversation
    (tables; optional). ``encoding``: force an encoding instead of detecting it.
    ``limits``: byte, row, file and text-length limits (``LoadLimits``).
    """
    limits = limits or LoadLimits()
    path = Path(source)
    if path.is_dir():
        if label_column or split_column or group_column:
            raise InvalidParameterError(
                "label_column, split_column and group_column apply to tables; a folder takes "
                "labels from class subfolders and splits from split folders"
            )
        return _index_folder(path, encoding, limits)
    if not path.is_file():
        raise InvalidParameterError(f"{path.name!r} is neither a file nor a folder")
    return _index_table(
        path, text_column, label_column, split_column, group_column, encoding, limits
    )
