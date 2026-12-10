"""JSON Schemas (draft 2020-12) of the dataset results and their validators.

``docs/schemas/*.schema.json`` hold the same schemas; a test keeps them equal to the code.
The validators check the structure with the library's JSON Schema subset validator
(``aitextkit._jsonschema``) and, for the records sidecar, the rules a JSON Schema cannot
say simply (one ``id`` column, a feature column iff its name starts with ``feat.`` ...).
"""

from __future__ import annotations

from typing import Any

from .._jsonschema import validate_instance
from ..guidance import GUIDANCE_JSON_SCHEMA
from ..profile import LANGUAGES, PROFILE_SCHEMA_ID, PROFILE_SCHEMA_VERSION
from .index import INDEX_SCHEMA_ID, INDEX_SCHEMA_VERSION, LAYOUTS, PROBLEM_CODES, STATUSES
from .qa import QA_SCHEMA_ID, QA_SCHEMA_VERSION
from .records import CSV_DIALECT, DTYPES, RECORDS_SCHEMA_ID, RECORDS_SCHEMA_VERSION, ROLES

__all__ = [
    "INDEX_JSON_SCHEMA",
    "PROFILE_JSON_SCHEMA",
    "QA_JSON_SCHEMA",
    "RECORDS_SIDECAR_SCHEMA",
    "SCHEMAS",
    "validate_index",
    "validate_profile",
    "validate_qa",
    "validate_records_schema",
]

_DIALECT = "https://json-schema.org/draft/2020-12/schema"
_TEXT: dict[str, Any] = {"type": "string"}
_NTEXT: dict[str, Any] = {"type": ["string", "null"]}
_TEXTS: dict[str, Any] = {"type": "array", "items": _TEXT}
_INT: dict[str, Any] = {"type": "integer", "minimum": 0}
_NUM: dict[str, Any] = {"type": "number"}
_SHARE: dict[str, Any] = {"type": "number", "minimum": 0, "maximum": 1}
_FLAG: dict[str, Any] = {"type": "boolean"}
_SHA256: dict[str, Any] = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
_FILE_NAME: dict[str, Any] = {"type": "string", "pattern": "^[A-Za-z0-9._-]+$"}
_COUNTS: dict[str, Any] = {"type": "object", "additionalProperties": _INT}
_PRODUCER: dict[str, Any] = {
    "type": "object",
    "required": ["name", "version"],
    "properties": {"name": _TEXT, "version": _TEXT},
    "additionalProperties": False,
}
_CAVEATS: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "required": ["code", "message"],
        "properties": {"code": _TEXT, "message": _TEXT},
        "additionalProperties": False,
    },
}


def _obj(props: dict[str, Any], extra: bool = False) -> dict[str, Any]:
    return {
        "type": "object",
        "required": list(props),
        "properties": props,
        "additionalProperties": extra,
    }


def _version(v: str) -> dict[str, Any]:
    major = v.split(".")[0]
    return {"type": "string", "pattern": rf"^{major}\.\d+\.\d+$"}


def _head(
    schema_id: str, version: str, props: dict[str, Any], optional: tuple[str, ...] = ("guidance",)
) -> dict[str, Any]:
    body = _obj(props)
    body["required"] = [k for k in props if k not in optional]
    return {"$schema": _DIALECT, "$id": f"{schema_id}/{version}", **body}


#: Schema of ``TextProfile.to_dict()``.
PROFILE_JSON_SCHEMA: dict[str, Any] = _head(
    PROFILE_SCHEMA_ID,
    PROFILE_SCHEMA_VERSION,
    {
        "schema": {"const": PROFILE_SCHEMA_ID},
        "schema_version": _version(PROFILE_SCHEMA_VERSION),
        "counts": _obj(
            {
                **{
                    k: _INT
                    for k in (
                        "chars",
                        "letters",
                        "arabic_letters",
                        "latin_letters",
                        "other_letters",
                        "digits",
                        "punctuation",
                        "whitespace",
                        "diacritics",
                        "tatweel",
                        "upper",
                        "persian_urdu_letters",
                    )
                },
                "arabic_share": _SHARE,
                "latin_share": _SHARE,
                "other_share": _SHARE,
            }
        ),
        "lines": _INT,
        "tokens": _INT,
        "words": _INT,
        "mean_word_chars": _NUM,
        "language": _obj(
            {
                "language": {"enum": list(LANGUAGES)},
                "confidence": {"enum": ["low", "medium", "high"]},
                "basis": _TEXT,
            }
        ),
        "dialect": _obj(
            {
                "checked": _FLAG,
                "markers": {"type": "object", "additionalProperties": _TEXTS},
                "candidates": _TEXTS,
                "reliable": {"const": False},
                "caveat": _TEXT,
            }
        ),
        "flags": _obj(
            {
                "empty": _FLAG,
                "whitespace_only": _FLAG,
                "repeated_runs": _INT,
                "repeated_chars": _INT,
                "all_caps": _FLAG,
            }
        ),
        "controls": _COUNTS,
        "entities": _obj({"counts": _COUNTS, "pii": _INT}),
        "findings": _TEXTS,
        "guidance": GUIDANCE_JSON_SCHEMA,
    },
)

_LABEL_COUNT = {
    "type": "array",
    "items": _obj({"label": _NTEXT, "count": _INT}),
}
_SPLIT_COUNT = {
    "type": "array",
    "items": _obj({"split": _NTEXT, "count": _INT}),
}

#: Schema of ``TextIndex.to_dict()``.
INDEX_JSON_SCHEMA: dict[str, Any] = _head(
    INDEX_SCHEMA_ID,
    INDEX_SCHEMA_VERSION,
    {
        "schema": {"const": INDEX_SCHEMA_ID},
        "schema_version": _version(INDEX_SCHEMA_VERSION),
        "producer": _PRODUCER,
        "source": _obj(
            {
                "kind": {"enum": ["table", "folder"]},
                "name": _TEXT,
                "format": {"enum": ["csv", "tsv", "jsonl", "json", "txt"]},
                "encoding": _NTEXT,
                "warnings": _TEXTS,
            }
        ),
        "settings": _obj(
            {
                "text_column": _NTEXT,
                "label_column": _NTEXT,
                "split_column": _NTEXT,
                "group_column": _NTEXT,
            }
        ),
        "layout": {"enum": list(LAYOUTS)},
        "counts": _obj(
            {
                "records": _INT,
                "usable": _INT,
                "distinct_texts": _INT,
                "problems": _INT,
                "ignored_files": _INT,
                "by_status": _COUNTS,
                "by_label": _LABEL_COUNT,
                "by_split": _SPLIT_COUNT,
            }
        ),
        "truncated": _FLAG,
        "index_fingerprint": _SHA256,
        "records": {
            "type": "array",
            "items": _obj(
                {
                    "ref": {"type": "string", "minLength": 1},
                    "order": _INT,
                    "text_id": {"anyOf": [_SHA256, {"type": "null"}]},
                    "label": _NTEXT,
                    "split": _NTEXT,
                    "group": _NTEXT,
                    "status": {"enum": list(STATUSES)},
                    "chars": _INT,
                    "legacy_encoding": _FLAG,
                }
            ),
        },
        "problems": {
            "type": "array",
            "items": _obj({"ref": _TEXT, "code": {"enum": list(PROBLEM_CODES)}, "message": _TEXT}),
        },
        "caveats": _CAVEATS,
        "next_steps": _TEXTS,
        "guidance": GUIDANCE_JSON_SCHEMA,
    },
)

_STATS = _obj({"min": _NUM, "median": _NUM, "mean": _NUM, "max": _NUM})

#: Schema of ``TextQA.to_dict()``.
QA_JSON_SCHEMA: dict[str, Any] = _head(
    QA_SCHEMA_ID,
    QA_SCHEMA_VERSION,
    {
        "schema": {"const": QA_SCHEMA_ID},
        "schema_version": _version(QA_SCHEMA_VERSION),
        "producer": _PRODUCER,
        "index_fingerprint": _SHA256,
        "settings": _obj(
            {
                "near_threshold": _SHARE,
                "near_duplicates": _FLAG,
                "min_words": _INT,
                "shingle": _INT,
                "num_perm": _INT,
                "bands": _INT,
                "normalisation": {"type": "object"},
                "limits": _obj({"max_texts": _INT, "max_pair_checks": _INT, "max_listed": _INT}),
            }
        ),
        "totals": _obj(
            {
                **{
                    k: _INT
                    for k in (
                        "rows",
                        "usable_rows",
                        "distinct_texts",
                        "checked",
                        "not_checked",
                        "empty_rows",
                        "too_short",
                        "normalised_clusters",
                        "normalised_texts",
                        "near_clusters",
                        "near_texts",
                        "near_links",
                        "pair_checks",
                        "leak_groups",
                        "conflict_clusters",
                        "groups",
                        "pii_texts",
                        "emails",
                        "phones",
                        "urls",
                        "control_texts",
                        "bidi_controls",
                        "dialect_texts",
                    )
                },
                "languages": _COUNTS,
                "dialects": _COUNTS,
            }
        ),
        "limits_reached": {
            "type": "array",
            "items": {"enum": ["max_texts", "max_pair_checks", "max_listed"]},
        },
        "index_truncated": _FLAG,
        "classes": {
            "type": "array",
            "items": _obj(
                {
                    "label": _NTEXT,
                    "texts": _INT,
                    "rows": _INT,
                    "words": _STATS,
                    "chars": _STATS,
                    "languages": _COUNTS,
                    "main_language": {"enum": list(LANGUAGES)},
                    "arabic_share_mean": _SHARE,
                    "too_short": _INT,
                    "pii_texts": _INT,
                    "dialect_texts": _INT,
                }
            ),
        },
        "leaks": {
            "type": "array",
            "items": _obj({"group_id": _SHA256, "splits": _COUNTS, "texts": _INT, "rows": _INT}),
        },
        "label_conflicts": {
            "type": "array",
            "items": _obj({"cluster_id": _SHA256, "labels": _COUNTS, "texts": _INT}),
        },
        "clusters": {
            "type": "array",
            "items": _obj(
                {
                    "cluster_id": _SHA256,
                    "texts": _INT,
                    "kind": {"enum": ["normalised", "near", "both"]},
                    "members": {"type": "array", "items": _SHA256, "minItems": 2},
                }
            ),
        },
        "texts": {
            "type": "array",
            "items": _obj(
                {
                    "text_id": _SHA256,
                    "ref": _TEXT,
                    "n_refs": _INT,
                    "label": _NTEXT,
                    "split": _NTEXT,
                    "status": {"enum": ["ok", "not_checked"]},
                    "chars": _INT,
                    "words": _INT,
                    "tokens": _INT,
                    "language": {"enum": list(LANGUAGES)},
                    "language_confidence": {"enum": ["low", "medium", "high"]},
                    "arabic_share": _SHARE,
                    "latin_share": _SHARE,
                    "too_short": _FLAG,
                    "cluster_id": _SHA256,
                    "group_id": _SHA256,
                    "cluster_size": _INT,
                    "duplicate": _FLAG,
                    "near_dup": _FLAG,
                    "leak": _FLAG,
                    "label_conflict": _FLAG,
                    "emails": _INT,
                    "phones": _INT,
                    "urls": _INT,
                    "pii": _INT,
                    "controls": _INT,
                    "bidi_controls": _INT,
                    "dialect": _TEXTS,
                }
            ),
        },
        "caveats": _CAVEATS,
        "next_steps": _TEXTS,
        "guidance": GUIDANCE_JSON_SCHEMA,
    },
)

_COLUMN: dict[str, Any] = _obj(
    {
        "name": {"type": "string", "minLength": 1},
        "role": {"enum": list(ROLES)},
        "dtype": {"enum": list(DTYPES)},
        "nullable": _FLAG,
        "description": _TEXT,
        "family": _NTEXT,
        "normalisation": _NTEXT,
    }
)

#: Schema of the records sidecar ``schema.json`` (``TextRecords.to_dict()``).
RECORDS_SIDECAR_SCHEMA: dict[str, Any] = _head(
    RECORDS_SCHEMA_ID,
    RECORDS_SCHEMA_VERSION,
    {
        "schema": {"const": RECORDS_SCHEMA_ID},
        "schema_version": _version(RECORDS_SCHEMA_VERSION),
        "producer": _PRODUCER,
        "index_fingerprint": _SHA256,
        "rows": _INT,
        "files": _obj(
            {
                "csv": _obj({"name": _FILE_NAME, "sha256": _SHA256, "bytes": _INT}),
                "parquet": {"anyOf": [_FILE_NAME, {"type": "null"}]},
            }
        ),
        "csv": {"const": CSV_DIALECT},
        "columns": {"type": "array", "minItems": 1, "items": _COLUMN},
        "feature_families": {
            "type": "array",
            "items": _obj(
                {
                    "name": _TEXT,
                    "dims": {"type": "integer", "minimum": 1},
                    "description": _TEXT,
                    "normalisation": _TEXT,
                }
            ),
        },
        "settings": {
            "type": "object",
            "required": ["features", "include_quality_as_features"],
            "properties": {
                "features": _TEXTS,
                "include_quality_as_features": _FLAG,
                "ngram_dims": _INT,
                "ngram_range": {"type": "array", "items": _INT, "minItems": 2, "maxItems": 2},
                "normalisation": {"type": "object"},
            },
            "additionalProperties": False,
        },
        "excluded": _COUNTS,
        "index_truncated": _FLAG,
        "qa_truncated": _FLAG,
        "guidance": GUIDANCE_JSON_SCHEMA,
        "caveats": _CAVEATS,
        "next_steps": _TEXTS,
    },
    optional=("guidance", "caveats", "next_steps"),
)

#: File name in ``docs/schemas`` -> schema.
SCHEMAS: dict[str, dict[str, Any]] = {
    "text_profile.schema.json": PROFILE_JSON_SCHEMA,
    "text_index.schema.json": INDEX_JSON_SCHEMA,
    "text_qa.schema.json": QA_JSON_SCHEMA,
    "records.schema.json": RECORDS_SIDECAR_SCHEMA,
}


def validate_profile(data: Any) -> list[str]:
    """Check a ``TextProfile.to_dict()`` payload. [] means valid."""
    return validate_instance(PROFILE_JSON_SCHEMA, data, "profile")


def validate_index(data: Any) -> list[str]:
    """Check a ``TextIndex.to_dict()`` payload. [] means valid."""
    return validate_instance(INDEX_JSON_SCHEMA, data, "index")


def validate_qa(data: Any) -> list[str]:
    """Check a ``TextQA.to_dict()`` payload. [] means valid."""
    return validate_instance(QA_JSON_SCHEMA, data, "qa")


def validate_records_schema(data: Any) -> list[str]:
    """Check a records sidecar (``schema.json`` content). [] means valid.

    Besides the structure: unique column names, exactly one ``id`` column (non-null
    string) and at most one ``path``, ``target``, ``group``, ``split`` column, ``feature``
    exactly for names starting with ``feat.`` (float64, with family and normalisation;
    other columns have neither), and ``feature_families`` matching the columns."""
    errors = validate_instance(RECORDS_SIDECAR_SCHEMA, data, "records")
    if errors:
        return errors
    columns = data["columns"]
    names = [c["name"] for c in columns]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        errors.append(f"columns: repeated names {dup}")
    for role in ("id", "path", "target", "group", "split"):
        n = sum(1 for c in columns if c["role"] == role)
        if role == "id" and n != 1:
            errors.append(f"columns: exactly one id column, found {n}")
        elif n > 1:
            errors.append(f"columns: at most one {role} column, found {n}")
    dims: dict[str, int] = {}
    for c in columns:
        is_feature = c["role"] == "feature"
        if c["role"] == "id" and (c["dtype"] != "string" or c["nullable"]):
            errors.append(f"column {c['name']!r}: the id column is a non-null string")
        if is_feature != c["name"].startswith("feat."):
            errors.append(f"column {c['name']!r}: role feature iff the name starts with 'feat.'")
        if is_feature:
            if c["dtype"] != "float64":
                errors.append(f"column {c['name']!r}: features are float64")
            if not c["family"] or not c["normalisation"]:
                errors.append(f"column {c['name']!r}: a feature needs a family and normalisation")
            else:
                dims[c["family"]] = dims.get(c["family"], 0) + 1
        elif c["family"] is not None or c["normalisation"] is not None:
            errors.append(f"column {c['name']!r}: family and normalisation only for features")
    declared = {f["name"]: f["dims"] for f in data["feature_families"]}
    if declared != dims:
        errors.append(f"feature_families {declared} do not match the feature columns {dims}")
    return errors
