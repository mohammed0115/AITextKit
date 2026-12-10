"""``build_records``: one row per distinct checked text, text features as columns (schema
``aitextkit.records``).

The records join a ``TextIndex`` and its ``TextQA`` on ``text_id`` and add lexical
features. Every column has a *role* from a closed set, written to a sidecar ``schema.json``
next to the CSV, so a downstream tabular library knows what it may train on
(``feature``), what to predict (``target``), how to group folds (``group``) and what it
must never use as an input (``id``, ``path``, ``qa``, ``meta``, ``split``). The roles, the
sidecar keys and the CSV dialect are the same as the sister image library's records.

Feature families (all ``float64``, never empty):

* ``length`` (4): ``log1p`` of characters, words and lines; mean word length in
  characters;
* ``script`` (4): shares of Arabic-script, Latin and other letters among letters;
  diacritics per Arabic-script letter;
* ``chars`` (5): digits, punctuation/symbols, whitespace and characters in runs of 4+
  repeated characters, each per character; upper-case share of Latin letters;
* ``ngram`` (``ngram_dims``, default 256): a *hashed bag of character n-grams*. The text
  is put in its ``MATCHING`` form (diacritics and tatweel removed, alef / alef maqsura /
  taa marbuta unified, ASCII digits, case folded), split into word and number tokens,
  each padded as ``<token>``; every character n-gram with ``n`` in ``ngram_range``
  (default 2-4) is hashed with BLAKE2b (8 bytes, little-endian) to column ``h mod dims``
  with sign ``+1`` if bit 63 of ``h`` is 0 else ``-1`` (signed feature hashing, so
  collisions cancel on average); counts are summed and the vector is L2-normalised
  (all zeros when the text has no token). Deterministic on every platform.

The texts themselves are not written: ``ref`` points back to the row or file.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .._version import __version__
from ..errors import InvalidParameterError
from ..guidance import Guidance, build_guidance, next_step_text, summary_text
from ..normalize import MATCHING, match_key
from ..profile import TextProfile, profile_text
from ..tokenize import TOKEN_PATTERN
from ._csv import ESCAPE_MARK, FORMULA_PREFIXES, escape_text, unescape_text
from .index import TextIndex
from .model import Caveat, make_caveat
from .qa import TextQA

__all__ = [
    "CSV_DIALECT",
    "CSV_NAME",
    "DEFAULT_FEATURES",
    "DTYPES",
    "FEATURE_FAMILIES",
    "RECORDS_SCHEMA_ID",
    "RECORDS_SCHEMA_VERSION",
    "ROLES",
    "SIDECAR_NAME",
    "SINGLE_ROLES",
    "RecordColumn",
    "TextRecords",
    "build_records",
    "ngram_vector",
    "read_records",
]

RECORDS_SCHEMA_ID = "aitextkit.records"
RECORDS_SCHEMA_VERSION = "1.0.0"

#: Closed set of column roles; only ``feature`` columns are model inputs.
ROLES: tuple[str, ...] = ("id", "path", "target", "group", "split", "feature", "qa", "meta")
#: Column value types: text, 64-bit float, 64-bit integer, boolean.
DTYPES: tuple[str, ...] = ("string", "float64", "int64", "bool")
#: Roles that at most one column may carry (``id``: exactly one).
SINGLE_ROLES: tuple[str, ...] = ("id", "path", "target", "group", "split")
#: Feature families and what they hold.
FEATURE_FAMILIES: dict[str, str] = {
    "length": "log1p of characters, words and lines; mean word length in characters",
    "script": "Arabic-script / Latin / other letter shares; diacritics per Arabic letter",
    "chars": "digit, punctuation, whitespace and repeated-run shares; Latin upper-case share",
    "ngram": "signed hashed bag of character n-grams of the MATCHING form, L2-normalised",
}
DEFAULT_FEATURES: tuple[str, ...] = ("length", "script", "chars", "ngram")
CSV_NAME = "records.csv"
SIDECAR_NAME = "schema.json"
#: How the CSV is written (also in the sidecar, key ``csv``).
CSV_DIALECT: dict[str, Any] = {
    "encoding": "utf-8",
    "delimiter": ",",
    "quotechar": '"',
    "line_terminator": "\n",
    "header": True,
    "null": "",
    "true": "true",
    "false": "false",
    "text_escape": {
        "applies_to": "string columns",
        "prefixes": list(FORMULA_PREFIXES),
        "mark": ESCAPE_MARK,
        "rule": "a string cell starting with one of prefixes or with mark is written with "
        "mark in front; readers remove one leading mark",
    },
}
#: A group count below this is named in the caveats (too few for 5 grouped folds).
MIN_GROUPS = 5

_NORMALISATION = {
    "length": {
        "feat.length.log_chars": "log1p(characters)",
        "feat.length.log_words": "log1p(words)",
        "feat.length.log_lines": "log1p(lines)",
        "feat.length.mean_word_chars": "mean characters per word (0 without words)",
    },
    "script": {
        "feat.script.arabic_share": "Arabic-script letters / letters, 0-1",
        "feat.script.latin_share": "Latin letters / letters, 0-1",
        "feat.script.other_share": "other letters / letters, 0-1",
        "feat.script.diacritic_ratio": "diacritics / Arabic-script letters (0 without any)",
    },
    "chars": {
        "feat.chars.digit_ratio": "digits / characters, 0-1",
        "feat.chars.punct_ratio": "punctuation and symbols / characters, 0-1",
        "feat.chars.space_ratio": "whitespace / characters, 0-1",
        "feat.chars.repeat_ratio": "characters in runs of 4+ repeats / characters, 0-1",
        "feat.chars.upper_ratio": "upper-case Latin letters / Latin letters, 0-1",
    },
}


@dataclass(frozen=True)
class RecordColumn:
    """One column: name, role (``ROLES``), dtype (``DTYPES``), whether it can be empty, and
    for ``feature`` columns its family and normalisation."""

    name: str
    role: str
    dtype: str
    nullable: bool
    description: str
    family: str | None = None
    normalisation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "dtype": self.dtype,
            "nullable": self.nullable,
            "description": self.description,
            "family": self.family,
            "normalisation": self.normalisation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecordColumn:
        return cls(
            name=str(data["name"]),
            role=str(data["role"]),
            dtype=str(data["dtype"]),
            nullable=bool(data["nullable"]),
            description=str(data["description"]),
            family=None if data.get("family") is None else str(data["family"]),
            normalisation=None if data.get("normalisation") is None else str(data["normalisation"]),
        )


def _c(name: str, role: str, dtype: str, nullable: bool, description: str) -> RecordColumn:
    return RecordColumn(name, role, dtype, nullable, description)


#: Columns before the features.
KEY_COLUMNS: tuple[RecordColumn, ...] = (
    _c("text_id", "id", "string", False, "SHA-256 of the text in NFC (the index text_id)"),
    _c("ref", "path", "string", False, "first row (row:<n>) or file holding the text"),
    _c("label", "target", "string", True, "label of that row or file (empty: unlabelled)"),
    _c("split", "split", "string", True, "split of that row or file (empty: none)"),
    _c("group_id", "group", "string", False, "duplicate cluster and declared group (check_texts)"),
)
#: Columns after the features (the QA facts of the text).
QA_COLUMNS: tuple[RecordColumn, ...] = (
    _c("status", "qa", "string", False, "QA status (always ok: other texts are excluded)"),
    _c("n_refs", "meta", "int64", False, "rows or files holding this exact text"),
    _c("chars", "meta", "int64", False, "characters"),
    _c("words", "meta", "int64", False, "words"),
    _c("language", "qa", "string", False, "language hint: ar, en, mixed or unknown"),
    _c("cluster_id", "qa", "string", False, "identical, normalised-equal or near-identical texts"),
    _c("near_dup", "qa", "bool", False, "the cluster was joined by a near-duplicate link"),
    _c("leak", "qa", "bool", False, "the group has rows in more than one split"),
    _c("label_conflict", "qa", "bool", False, "the cluster has rows with more than one label"),
    _c("too_short", "qa", "bool", False, "fewer words than min_words"),
    _c("pii_count", "qa", "int64", False, "e-mail addresses + phone numbers (values not kept)"),
    _c("controls", "qa", "int64", False, "invisible characters (zero-width, bidi controls)"),
    _c("dialect_hint", "qa", "string", True, "possible dialectal features (heuristic; | joined)"),
)


def _check_features(
    features: Sequence[str], ngram_dims: int, ngram_range: tuple[int, int]
) -> tuple[str, ...]:
    if isinstance(features, str):
        raise InvalidParameterError("features must be a list of family names, not one string")
    chosen = tuple(dict.fromkeys(features))
    unknown = [f for f in chosen if f not in FEATURE_FAMILIES]
    if unknown:
        raise InvalidParameterError(
            f"unknown feature families {unknown}; use {list(FEATURE_FAMILIES)}"
        )
    if (
        isinstance(ngram_dims, bool)
        or not isinstance(ngram_dims, int)
        or not 8 <= ngram_dims <= 8192
    ):
        raise InvalidParameterError("ngram_dims must be an integer in 8-8192")
    lo, hi = ngram_range
    if not (isinstance(lo, int) and isinstance(hi, int) and 1 <= lo <= hi <= 8):
        raise InvalidParameterError("ngram_range must be (low, high) with 1 <= low <= high <= 8")
    return tuple(f for f in FEATURE_FAMILIES if f in chosen)


def feature_columns(
    families: Sequence[str] = DEFAULT_FEATURES,
    ngram_dims: int = 256,
    ngram_range: tuple[int, int] = (2, 4),
) -> tuple[RecordColumn, ...]:
    """The feature columns ``build_records`` writes for these families."""
    out: list[RecordColumn] = []
    for fam in _check_features(families, ngram_dims, ngram_range):
        if fam == "ngram":
            width = len(str(ngram_dims - 1))
            norm = (
                f"signed BLAKE2b feature hashing of character {ngram_range[0]}-{ngram_range[1]}"
                f"-grams into {ngram_dims} columns, L2-normalised"
            )
            out += [
                RecordColumn(
                    f"feat.ngram.{i:0{width}d}",
                    "feature",
                    "float64",
                    False,
                    f"hashed character n-gram bucket {i}",
                    "ngram",
                    norm,
                )
                for i in range(ngram_dims)
            ]
        else:
            out += [
                RecordColumn(name, "feature", "float64", False, FEATURE_FAMILIES[fam], fam, norm)
                for name, norm in _NORMALISATION[fam].items()
            ]
    return tuple(out)


_HASH_CACHE: dict[str, int] = {}


def _gram_hash(gram: str) -> int:
    h = _HASH_CACHE.get(gram)
    if h is None:
        h = int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "little")
        if len(_HASH_CACHE) < 1_000_000:
            _HASH_CACHE[gram] = h
    return h


def ngram_vector(text: str, dims: int = 256, ngram_range: tuple[int, int] = (2, 4)) -> list[float]:
    """The hashed character n-gram vector of ``text`` (rules in the module docstring)."""
    _check_features(("ngram",), dims, ngram_range)
    key = match_key(text)
    counts: Counter[str] = Counter()
    lo, hi = ngram_range
    for m in TOKEN_PATTERN.finditer(key):
        if m.lastgroup == "symbol":
            continue
        token = f"<{m.group()}>"
        for n in range(lo, hi + 1):
            for i in range(len(token) - n + 1):
                counts[token[i : i + n]] += 1
    vec = np.zeros(dims, dtype=np.float64)
    for gram, c in counts.items():
        h = _gram_hash(gram)
        vec[h % dims] += -c if (h >> 63) & 1 else c
    norm = float(np.sqrt(np.dot(vec, vec)))
    if norm > 0:
        vec /= norm
    return [float(v) for v in vec]


def _family_values(fam: str, p: TextProfile) -> list[float]:
    c = p.counts
    chars = c.chars or 1
    if fam == "length":
        return [
            math.log1p(c.chars),
            math.log1p(p.words),
            math.log1p(p.lines),
            p.mean_word_chars,
        ]
    if fam == "script":
        return [
            c.share(c.arabic),
            c.share(c.latin),
            c.share(c.other),
            (c.diacritics / c.arabic) if c.arabic else 0.0,
        ]
    return [
        c.digits / chars,
        c.punctuation / chars,
        c.whitespace / chars,
        p.repeated_chars / chars,
        (c.upper / c.latin) if c.latin else 0.0,
    ]


def _cell(value: Any, column: RecordColumn) -> str:
    if value is None:
        return ""
    if column.dtype == "bool":
        return "true" if value else "false"
    if column.dtype == "float64":
        return repr(float(value))
    if column.dtype == "int64":
        return str(int(value))
    return escape_text(str(value))


def _parse(cell: str, column: RecordColumn) -> Any:
    if cell == "":
        return None if column.nullable or column.dtype != "string" else ""
    if column.dtype == "bool":
        if cell not in ("true", "false"):
            raise InvalidParameterError(f"column {column.name!r}: {cell!r} is not true/false")
        return cell == "true"
    if column.dtype == "float64":
        value = float(cell)
        if not math.isfinite(value):
            raise InvalidParameterError(f"column {column.name!r}: not a finite number")
        return value
    if column.dtype == "int64":
        return int(cell)
    return unescape_text(cell)


@dataclass(frozen=True)
class TextRecords:
    """The records table: ``columns``, ``rows`` (tuples in column order) and the sidecar
    facts. ``write(folder)`` writes ``records.csv`` + ``schema.json``."""

    columns: tuple[RecordColumn, ...]
    rows: tuple[tuple[Any, ...], ...]
    index_fingerprint: str
    settings: dict[str, Any]
    excluded: dict[str, int]
    index_truncated: bool
    qa_truncated: bool
    producer: dict[str, str] = field(
        default_factory=lambda: {"name": "aitextkit", "version": __version__}
    )

    # ---- access -------------------------------------------------------------------------
    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns if c.role == "feature")

    def column(self, name: str) -> list[Any]:
        """The values of one column."""
        names = [c.name for c in self.columns]
        if name not in names:
            raise InvalidParameterError(f"no column {name!r}")
        i = names.index(name)
        return [row[i] for row in self.rows]

    def feature_families(self) -> list[dict[str, Any]]:
        fams: dict[str, list[RecordColumn]] = {}
        for c in self.columns:
            if c.role == "feature":
                assert c.family is not None
                fams.setdefault(c.family, []).append(c)
        return [
            {
                "name": name,
                "dims": len(cols),
                "description": FEATURE_FAMILIES.get(name, cols[0].description),
                "normalisation": "; ".join(dict.fromkeys(c.normalisation or "" for c in cols)),
            }
            for name, cols in fams.items()
        ]

    # ---- plain language -----------------------------------------------------------------
    def caveats(self) -> tuple[Caveat, ...]:
        """Caveats about the table (codes ``records.*``)."""
        out: list[Caveat] = []
        if not self.rows:
            out.append(make_caveat("records.empty"))
        if self.index_truncated or self.qa_truncated:
            out.append(make_caveat("records.incomplete"))
        if self.excluded:
            listed = ", ".join(f"{k} {v}" for k, v in sorted(self.excluded.items()))
            out.append(
                make_caveat("records.excluded", count=sum(self.excluded.values()), listed=listed)
            )
        if not self.rows:
            return tuple(out)
        names = [c.name for c in self.columns]
        leak = sum(1 for r in self.rows if r[names.index("leak")])
        if leak:
            out.append(make_caveat("records.leak", count=leak))
        conflict = sum(1 for r in self.rows if r[names.index("label_conflict")])
        if conflict:
            out.append(make_caveat("records.label_conflict", count=conflict))
        labels = self.column("label")
        unlabelled = sum(1 for v in labels if v is None)
        named = {v for v in labels if v is not None}
        if unlabelled and named:
            out.append(make_caveat("records.unlabelled", count=unlabelled))
        if len(named) == 1:
            out.append(make_caveat("records.single_label"))
        groups = len(set(self.column("group_id")))
        if groups < MIN_GROUPS:
            out.append(make_caveat("records.few_groups", count=groups))
        if not self.feature_names:
            out.append(make_caveat("records.no_features"))
        return tuple(out)

    def next_steps(self) -> tuple[str, ...]:
        steps: list[str | None] = [next_step_text(c.code) for c in self.caveats()]
        if self.rows:
            for code in ("feature_role", "target_group", "qa_filter", "baseline"):
                steps.append(next_step_text(f"records.advice.{code}"))
        return tuple(dict.fromkeys(s for s in steps if s))

    def summary(self) -> str:
        return summary_text(
            "records",
            rows=len(self.rows),
            features=len(self.feature_names),
            groups=len(set(self.column("group_id"))) if self.rows else 0,
            excluded=sum(self.excluded.values()),
            caveats=len(self.caveats()),
        )

    def guidance(self) -> Guidance:
        return build_guidance(
            self.summary(), [c.message for c in self.caveats()], self.next_steps()
        )

    # ---- files --------------------------------------------------------------------------
    def csv_bytes(self) -> bytes:
        """The CSV file, byte for byte as ``write`` stores it."""
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
        w.writerow([c.name for c in self.columns])
        for row in self.rows:
            w.writerow([_cell(v, c) for v, c in zip(row, self.columns, strict=True)])
        return buf.getvalue().encode("utf-8")

    def to_dict(self) -> dict[str, Any]:
        """The sidecar ``schema.json`` content (schema ``aitextkit.records``)."""
        data = self.csv_bytes()
        return {
            "schema": RECORDS_SCHEMA_ID,
            "schema_version": RECORDS_SCHEMA_VERSION,
            "producer": dict(self.producer),
            "index_fingerprint": self.index_fingerprint,
            "rows": len(self.rows),
            "files": {
                "csv": {
                    "name": CSV_NAME,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "bytes": len(data),
                },
                "parquet": None,
            },
            "csv": CSV_DIALECT,
            "columns": [c.to_dict() for c in self.columns],
            "feature_families": self.feature_families(),
            "settings": dict(self.settings),
            "excluded": dict(self.excluded),
            "index_truncated": self.index_truncated,
            "qa_truncated": self.qa_truncated,
            "guidance": self.guidance().to_dict(),
            "caveats": [c.to_dict() for c in self.caveats()],
            "next_steps": list(self.next_steps()),
        }

    def write(self, folder: str | os.PathLike[str]) -> None:
        """Write ``records.csv`` and ``schema.json`` into ``folder`` (created if missing).

        ``folder``: the folder to write into.
        """
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        (out / CSV_NAME).write_bytes(self.csv_bytes())
        sidecar = json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"
        (out / SIDECAR_NAME).write_text(sidecar, encoding="utf-8", newline="\n")


def build_records(
    index: TextIndex,
    qa: TextQA,
    *,
    features: Sequence[str] = DEFAULT_FEATURES,
    ngram_dims: int = 256,
    ngram_range: tuple[int, int] = (2, 4),
) -> TextRecords:
    """One row per distinct checked text with lexical features and column roles (families
    in the module docstring); write it with ``TextRecords.write``.

    ``index``: the ``TextIndex`` (texts in memory). ``qa``: its ``TextQA`` (same
    index_fingerprint). ``features``: feature families (length, script, chars, ngram).
    ``ngram_dims``: columns of the hashed n-gram bag (8-8192). ``ngram_range``: smallest
    and largest n of the character n-grams.
    """
    if not isinstance(index, TextIndex) or not isinstance(qa, TextQA):
        raise InvalidParameterError("build_records needs a TextIndex and its TextQA")
    if qa.index_fingerprint != index.fingerprint():
        raise InvalidParameterError("the QA was not built on this index (fingerprints differ)")
    families = _check_features(features, ngram_dims, tuple(ngram_range))  # type: ignore[arg-type]
    rng = (int(ngram_range[0]), int(ngram_range[1]))
    feats = feature_columns(families, ngram_dims, rng)
    columns = (*KEY_COLUMNS, *feats, *QA_COLUMNS)
    rows: list[tuple[Any, ...]] = []
    excluded: Counter[str] = Counter()
    for t in qa.texts:
        if t.status != "ok":
            excluded[t.status] += 1
            continue
        text = index.text(t.text_id)
        p = qa.profile(t.text_id) or profile_text(text)
        values: list[Any] = [t.text_id, t.ref, t.label, t.split, t.group_id]
        for fam in families:
            values += (
                ngram_vector(text, ngram_dims, rng) if fam == "ngram" else _family_values(fam, p)
            )
        values += [
            t.status,
            t.n_refs,
            t.chars,
            t.words,
            t.language,
            t.cluster_id,
            t.near_dup,
            t.leak,
            t.label_conflict,
            t.too_short,
            t.pii,
            t.controls,
            "|".join(t.dialect) or None,
        ]
        rows.append(tuple(values))
    settings = {
        "features": list(families),
        "include_quality_as_features": False,
        "ngram_dims": ngram_dims,
        "ngram_range": list(rng),
        "normalisation": MATCHING.to_dict(),
    }
    return TextRecords(
        columns=columns,
        rows=tuple(rows),
        index_fingerprint=index.fingerprint(),
        settings=settings,
        excluded=dict(sorted(excluded.items())),
        index_truncated=index.truncated,
        qa_truncated=bool(qa.limits_reached),
    )


def read_records(path: str | os.PathLike[str]) -> TextRecords:
    """Read records written by ``TextRecords.write``: the sidecar is validated and the CSV's
    SHA-256, header and cells are checked against it.

    ``path``: the records folder, its schema.json or its records.csv.
    """
    from .schemas import validate_records_schema

    p = Path(path)
    folder = p if p.is_dir() else p.parent
    sidecar_path = folder / SIDECAR_NAME
    if not sidecar_path.is_file():
        raise InvalidParameterError(f"no {SIDECAR_NAME} in {folder.name!r}")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    errors = validate_records_schema(sidecar)
    if errors:
        raise InvalidParameterError("invalid records sidecar: " + "; ".join(errors[:5]))
    csv_name = sidecar["files"]["csv"]["name"]
    data = (folder / csv_name).read_bytes()
    if hashlib.sha256(data).hexdigest() != sidecar["files"]["csv"]["sha256"]:
        raise InvalidParameterError("records.csv does not match the SHA-256 in schema.json")
    columns = tuple(RecordColumn.from_dict(c) for c in sidecar["columns"])
    reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""))
    header = next(reader)
    if header != [c.name for c in columns]:
        raise InvalidParameterError("the CSV header does not match the sidecar columns")
    rows = tuple(
        tuple(_parse(v, c) for v, c in zip(cells, columns, strict=True)) for cells in reader
    )
    if len(rows) != sidecar["rows"]:
        raise InvalidParameterError("the CSV row count does not match the sidecar")
    return TextRecords(
        columns=columns,
        rows=rows,
        index_fingerprint=sidecar["index_fingerprint"],
        settings=sidecar["settings"],
        excluded=sidecar["excluded"],
        index_truncated=sidecar["index_truncated"],
        qa_truncated=sidecar["qa_truncated"],
        producer=sidecar["producer"],
    )
