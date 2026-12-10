"""Capability registry: coverage, schemas, gates, availability, tool export and calls."""

from __future__ import annotations

import importlib
import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from aitextkit import ERROR_CODES, ApprovalRequiredError, InvalidParameterError
from aitextkit import capabilities as caps
from aitextkit._jsonschema import validate_instance
from aitextkit.capabilities.types import CAPABILITY_JSON_SCHEMA
from aitextkit.dataset import TextIndex, TextQA, TextRecords

from .synth import two_class_rows, write_csv

ROOT = Path(__file__).resolve().parent.parent


def _public_functions() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in caps.PUBLIC_MODULES:
        mod = importlib.import_module(name)
        for attr in mod.__all__:
            obj = getattr(mod, attr)
            if inspect.isfunction(obj):
                out[f"{name}.{attr}"] = obj
    return out


def test_every_public_function_has_an_entry_or_a_reason() -> None:
    covered = {c.call for c in caps.list_capabilities()}
    missing = sorted(
        n
        for n, f in _public_functions().items()
        if f not in covered and n not in caps.NOT_CAPABILITIES
    )
    assert missing == []
    stale = sorted(n for n in caps.NOT_CAPABILITIES if n not in _public_functions())
    assert stale == []


def test_ids_and_records_validate() -> None:
    ids = [c.id for c in caps.list_capabilities()]
    assert len(ids) == len(set(ids))
    assert "text.profile" in ids
    assert "text.dataset.records.build" in ids
    for c in caps.list_capabilities():
        d = c.to_dict(available=caps.is_available(c))
        assert validate_instance(CAPABILITY_JSON_SCHEMA, d, c.id) == []
        assert "__" not in c.id
        assert all(e in ERROR_CODES for e in c.errors)
        assert c.example
        assert caps.validate_arguments(c.id, c.example) == [], c.id


def test_gate_rule() -> None:
    for c in caps.list_capabilities():
        reads_text = any(p.kind in ("text_file", "text_source") for p in c.params)
        writes = "writes_files" in c.side_effects
        assert c.gated == (reads_text or writes), c.id
        assert ("reads_folder" in c.side_effects) <= c.gated
    gated = {c.id for c in caps.list_capabilities() if c.gated}
    assert gated == {
        "text.load",
        "text.load_table",
        "text.dataset.index",
        "text.dataset.records.write",
    }


def test_tool_export_shapes() -> None:
    plain = caps.export_tools("json_schema")
    assert plain["text.profile"]["$schema"].startswith("https://json-schema.org/")
    fp = caps.export_tools("function_parameters")
    assert {t["type"] for t in fp} == {"function"}
    names = [t["function"]["name"] for t in fp]
    assert "text__dataset__index" in names
    ins = caps.export_tools("input_schema")
    by_name = {t["name"]: t for t in ins}
    assert "approval" in by_name["text__dataset__index"]["description"]
    for t in ins:
        assert caps.get_capability(t["name"]).id == caps.capability_id_for_tool(t["name"])
    with pytest.raises(InvalidParameterError):
        caps.export_tools("yaml")
    with pytest.raises(InvalidParameterError, match="Did you mean"):
        caps.get_capability("text.profil")


def test_describe_and_availability() -> None:
    d = caps.describe_capabilities()
    assert d["schema"] == caps.CAPABILITY_LIST_SCHEMA
    assert d["library"]["name"] == "aitextkit"
    assert set(d["extras"]) == set(caps.EXTRA_PACKAGES)
    assert caps.extra_installed(None)
    assert not caps.extra_installed("no-such-extra")
    assert len(caps.available()) == len(caps.list_capabilities())


def test_listing_imports_no_optional_package() -> None:
    code = (
        "import sys; from aitextkit import capabilities as c; c.describe_capabilities(); "
        "c.export_tools('input_schema'); "
        "print(any(m in sys.modules for m in ('pandas', 'sklearn')))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_call_string_capabilities() -> None:
    p = caps.call("text.profile", {"text": "ذهب الطالب إلى المدرسة صباحا"})
    assert caps.result_to_json(p)["language"]["language"] == "ar"
    n = caps.call(
        "text__normalize",
        {"text": "مَدْرَسَة", "options": {"remove_diacritics": True, "unicode_form": "NFKC"}},
    )
    assert n.text == "مدرسة"
    m = caps.call("text.mask", {"text": "a@example.org", "kinds": ["email"]})
    assert m.text == "[EMAIL]"
    assert caps.call("text.tokenize", {"text": "أ ب"}) == ["أ", "ب"]
    with pytest.raises(InvalidParameterError):
        caps.call("text.profile", {"text": 3})
    with pytest.raises(InvalidParameterError):
        caps.call("text.profile", {"text": "x", "extra": 1})
    with pytest.raises(InvalidParameterError):
        caps.call("text.mask", {"text": "x", "kinds": ["ssn"]})


def test_gated_pipeline_through_the_registry(tmp_path: Path) -> None:
    src = write_csv(tmp_path / "t.csv", two_class_rows(30))
    args = {"source": str(src), "label_column": "label", "split_column": "split",
            "group_column": "author", "limits": {"max_rows": 1000}}  # fmt: skip
    with pytest.raises(ApprovalRequiredError):
        caps.call("text.dataset.index", args)
    index = caps.call("text.dataset.index", args, approve=True)
    assert isinstance(index, TextIndex)
    qa = caps.call("text.dataset.check", {"index": {"$step": "index"}}, results={"index": index})
    assert isinstance(qa, TextQA)
    records = caps.call(
        "text.dataset.records.build",
        {
            "index": {"$step": "index"},
            "qa": {"$step": "qa"},
            "ngram_dims": 16,
            "ngram_range": [1, 3],
        },
        results={"index": index, "qa": qa},
    )
    assert isinstance(records, TextRecords)
    write = {"records": {"$step": "records"}, "folder": str(tmp_path / "rec")}
    with pytest.raises(ApprovalRequiredError):
        caps.call("text.dataset.records.write", write, results={"records": records})
    caps.call("text.dataset.records.write", write, results={"records": records}, approve=True)
    back = caps.call("text.dataset.records.read", {"path": str(tmp_path / "rec")})
    assert back.rows == records.rows
    assert json.dumps(caps.result_to_json(qa))
    with pytest.raises(InvalidParameterError, match="no earlier result"):
        caps.call("text.dataset.check", {"index": {"$step": "nope"}}, results={})
    with pytest.raises(InvalidParameterError, match="expected a TextIndex"):
        caps.call("text.dataset.check", {"index": {"$step": "q"}}, results={"q": qa})


def test_load_capabilities_are_gated(tmp_path: Path) -> None:
    p = tmp_path / "a.txt"
    p.write_text("نص قصير", encoding="utf-8")
    with pytest.raises(ApprovalRequiredError) as err:
        caps.call("text.load", {"source": str(p)})
    assert err.value.code == "capability.approval_required"
    assert caps.call("text.load", {"source": str(p)}, approve=True).text == "نص قصير"


def test_tools_script_runs() -> None:
    out = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "capabilities.py"), "--tools", "input_schema"],
        capture_output=True,
        text=True,
        check=True,
        encoding="utf-8",
    )
    assert any(t["name"] == "text__profile" for t in json.loads(out.stdout))
