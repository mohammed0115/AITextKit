"""Schemas in docs equal the code; validators; every emitted code has wording."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from aitextkit import ERROR_CODES, guidance
from aitextkit._jsonschema import KEYWORDS
from aitextkit.capabilities import list_capabilities
from aitextkit.capabilities.types import CAPABILITY_JSON_SCHEMA
from aitextkit.dataset import (
    PROBLEM_CODES,
    SCHEMAS,
    validate_index,
    validate_qa,
    validate_records_schema,
)
from aitextkit.guidance import WORDING, Guidance, build_guidance, validate_guidance

ROOT = Path(__file__).resolve().parent.parent
ALL_SCHEMAS = {**SCHEMAS, "capability.schema.json": CAPABILITY_JSON_SCHEMA}


def test_docs_schemas_equal_code() -> None:
    folder = ROOT / "docs" / "schemas"
    assert {p.name for p in folder.glob("*.json")} == set(ALL_SCHEMAS)
    for name, schema in ALL_SCHEMAS.items():
        on_disk = json.loads((folder / name).read_text(encoding="utf-8"))
        assert on_disk == json.loads(json.dumps(schema)), name


def _keywords(node: Any, out: set[str]) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            out.add(k)
            if k in ("properties",):
                for sub in v.values():
                    _keywords(sub, out)
            elif k in ("items", "additionalProperties") and isinstance(v, dict):
                _keywords(v, out)
            elif k == "anyOf":
                for sub in v:
                    _keywords(sub, out)


def test_schemas_use_only_supported_keywords() -> None:
    for name, schema in ALL_SCHEMAS.items():
        used: set[str] = set()
        _keywords(schema, used)
        assert used <= KEYWORDS, (name, used - KEYWORDS)


def test_validators_reject_broken_documents() -> None:
    assert validate_index({}) != []
    assert validate_qa({"schema": "aitextkit.text_qa"}) != []
    assert validate_records_schema([]) != []


def test_records_validator_rules() -> None:
    col = {"role": "meta", "dtype": "string", "nullable": False, "description": "",
           "family": None, "normalisation": None}  # fmt: skip
    base: dict[str, Any] = {
        "schema": "aitextkit.records",
        "schema_version": "1.0.0",
        "producer": {"name": "x", "version": "1"},
        "index_fingerprint": "0" * 64,
        "rows": 0,
        "files": {"csv": {"name": "records.csv", "sha256": "0" * 64, "bytes": 0}, "parquet": None},
        "csv": json.loads(json.dumps(SCHEMAS["records.schema.json"]["properties"]["csv"]["const"])),
        "columns": [{**col, "name": "text_id", "role": "id"}, {**col, "name": "feat.x"}],
        "feature_families": [],
        "settings": {"features": [], "include_quality_as_features": False},
        "excluded": {},
        "index_truncated": False,
        "qa_truncated": False,
    }
    errors = validate_records_schema(base)
    assert any("role feature iff" in e for e in errors)
    base["columns"] = [{**col, "name": "a"}]
    assert any("exactly one id" in e for e in validate_records_schema(base))


_CODE = re.compile(r"""["']((?:text|input|normalize|dataset|qa|records)\.[a-z_.]+)["']""")


def test_every_code_in_source_has_wording() -> None:
    found: set[str] = set()
    for path in (ROOT / "aitextkit").rglob("*.py"):
        if path.name == "guidance.py":
            continue
        for m in _CODE.finditer(path.read_text(encoding="utf-8")):
            code = m.group(1)
            if code.count(".") >= 1 and not code.endswith("."):
                found.add(code)
    ignored = set(ERROR_CODES) | set(PROBLEM_CODES) | {c.id for c in list_capabilities()}
    ignored |= {"records.csv", "records.schema.json"}
    found -= ignored
    missing = sorted(c for c in found if c not in WORDING and not c.endswith(".summary"))
    assert missing == []


def test_every_wording_code_is_used() -> None:
    source = "\n".join(
        p.read_text(encoding="utf-8")
        for p in (ROOT / "aitextkit").rglob("*.py")
        if p.name != "guidance.py"
    )
    dynamic = {"qa.max_texts", "qa.max_pair_checks", "qa.max_listed"}
    dynamic |= {c for c in WORDING if c.startswith("records.advice.") or c.endswith(".summary")}
    unused = [c for c in WORDING if c not in dynamic and f'"{c}"' not in source]
    assert unused == []


def test_wording_shapes() -> None:
    for _code, w in WORDING.items():
        assert w.kind in guidance.KINDS
        assert w.meaning
        if w.kind in ("finding", "caveat", "summary"):
            assert w.text
        if w.kind == "advice":
            assert w.next_step
            assert w.text is None
    assert guidance.codes_of_kind("summary") == (
        "dataset.summary",
        "names.summary",
        "normalize.summary",
        "qa.summary",
        "records.summary",
        "text_profile.summary",
    )


def test_guidance_block() -> None:
    g = build_guidance("s", ["a", None, "a", "b"], ["x", "", "x"])
    assert g == Guidance("s", ("a", "b"), ("x",))
    assert validate_guidance(g.to_dict()) == []
    assert validate_guidance({"summary": 1, "caveats": [], "next_steps": []}) != []
    assert validate_guidance({"summary": "", "caveats": []}) != []


def test_no_personal_values_in_wording() -> None:
    for w in WORDING.values():
        for part in (w.text or "", w.next_step or ""):
            assert "@" not in part
