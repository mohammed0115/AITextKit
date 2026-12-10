"""Dataset layer: index a text dataset, check it, and build a feature table with column roles.

    from aitextkit.dataset import index_texts, check_texts, build_records

    index = index_texts("reviews.csv", text_column="text", label_column="label")
    qa = check_texts(index)
    records = build_records(index, qa)
    records.write("records/")          # records.csv + schema.json

Schemas: ``aitextkit.text_index``, ``aitextkit.text_qa``, ``aitextkit.records`` (JSON
Schemas in ``aitextkit.dataset.schemas`` and ``docs/schemas``). Not imported by
``import aitextkit``'s top-level names other than these functions.
"""

from __future__ import annotations

from .index import (
    INDEX_SCHEMA_ID,
    INDEX_SCHEMA_VERSION,
    LAYOUTS,
    PROBLEM_CODES,
    SPLIT_ALIASES,
    STATUSES,
    IndexProblem,
    TextIndex,
    TextRecord,
    index_texts,
)
from .model import Caveat
from .qa import (
    DEFAULT_MIN_WORDS,
    DEFAULT_NEAR_THRESHOLD,
    QA_SCHEMA_ID,
    QA_SCHEMA_VERSION,
    QALimits,
    QAText,
    TextQA,
    check_texts,
)
from .records import (
    CSV_DIALECT,
    DEFAULT_FEATURES,
    DTYPES,
    FEATURE_FAMILIES,
    RECORDS_SCHEMA_ID,
    RECORDS_SCHEMA_VERSION,
    ROLES,
    RecordColumn,
    TextRecords,
    build_records,
    ngram_vector,
    read_records,
)
from .schemas import (
    INDEX_JSON_SCHEMA,
    PROFILE_JSON_SCHEMA,
    QA_JSON_SCHEMA,
    RECORDS_SIDECAR_SCHEMA,
    SCHEMAS,
    validate_index,
    validate_profile,
    validate_qa,
    validate_records_schema,
)

__all__ = [
    "CSV_DIALECT",
    "DEFAULT_FEATURES",
    "DEFAULT_MIN_WORDS",
    "DEFAULT_NEAR_THRESHOLD",
    "DTYPES",
    "FEATURE_FAMILIES",
    "INDEX_JSON_SCHEMA",
    "INDEX_SCHEMA_ID",
    "INDEX_SCHEMA_VERSION",
    "LAYOUTS",
    "PROBLEM_CODES",
    "PROFILE_JSON_SCHEMA",
    "QA_JSON_SCHEMA",
    "QA_SCHEMA_ID",
    "QA_SCHEMA_VERSION",
    "RECORDS_SCHEMA_ID",
    "RECORDS_SCHEMA_VERSION",
    "RECORDS_SIDECAR_SCHEMA",
    "ROLES",
    "SCHEMAS",
    "SPLIT_ALIASES",
    "STATUSES",
    "Caveat",
    "IndexProblem",
    "QALimits",
    "QAText",
    "RecordColumn",
    "TextIndex",
    "TextQA",
    "TextRecord",
    "TextRecords",
    "build_records",
    "check_texts",
    "index_texts",
    "ngram_vector",
    "read_records",
    "validate_index",
    "validate_profile",
    "validate_qa",
    "validate_records_schema",
]
