"""Safe loading: encodings (BOMs, Windows-1256 fallback reported), limits, tables, errors."""

from __future__ import annotations

import codecs
import json
import pickle
from pathlib import Path

import pytest

from aitextkit import (
    ERROR_CODES,
    EncodingDetectionError,
    InvalidParameterError,
    LoadLimits,
    MalformedInputError,
    ResourceLimitError,
    TextLoadError,
    TextTooLargeError,
    UnsupportedFormatError,
    decode_bytes,
    load_table,
    load_text,
)

ARABIC = "مرحبا بكم في المكتبة العامة"


@pytest.mark.parametrize(
    ("data", "encoding", "warnings"),
    [
        (ARABIC.encode("utf-8"), "utf-8", ()),
        (codecs.BOM_UTF8 + ARABIC.encode("utf-8"), "utf-8", ("input.bom_removed",)),
        (
            codecs.BOM_UTF16_LE + ARABIC.encode("utf-16-le"),
            "utf-16-le",
            ("input.bom_removed", "input.utf16_or_utf32"),
        ),
        (
            codecs.BOM_UTF16_BE + ARABIC.encode("utf-16-be"),
            "utf-16-be",
            ("input.bom_removed", "input.utf16_or_utf32"),
        ),
        (
            codecs.BOM_UTF32_LE + ARABIC.encode("utf-32-le"),
            "utf-32-le",
            ("input.bom_removed", "input.utf16_or_utf32"),
        ),
    ],
)
def test_decode_by_bom(data: bytes, encoding: str, warnings: tuple[str, ...]) -> None:
    d = decode_bytes(data)
    assert d.text == ARABIC
    assert d.encoding == encoding
    assert d.warnings == warnings
    assert not d.legacy_encoding


def test_windows_1256_fallback_is_reported() -> None:
    d = decode_bytes(ARABIC.encode("cp1256"))
    assert d.text == ARABIC
    assert d.encoding == "cp1256"
    assert d.legacy_encoding
    assert d.warnings == ("input.legacy_encoding",)


def test_windows_1256_file(tmp_path: Path) -> None:
    p = tmp_path / "legacy.txt"
    p.write_bytes(ARABIC.encode("cp1256"))
    loaded = load_text(p)
    assert loaded.text == ARABIC
    assert loaded.encoding == "cp1256"
    assert "input.legacy_encoding" in loaded.warnings
    assert loaded.to_dict()["warnings"] == ["input.legacy_encoding"]


def test_non_utf8_without_arabic_is_refused() -> None:
    with pytest.raises(EncodingDetectionError):
        decode_bytes("café crème".encode("latin-1"))
    assert decode_bytes("café".encode("latin-1"), encoding="latin-1").text == "café"


def test_no_fallback_refuses() -> None:
    with pytest.raises(EncodingDetectionError):
        decode_bytes(ARABIC.encode("cp1256"), fallback=None)


def test_binary_is_refused() -> None:
    with pytest.raises(UnsupportedFormatError):
        decode_bytes(b"abc\x00def")


def test_forced_encoding_and_unknown_encoding() -> None:
    assert decode_bytes(ARABIC.encode("cp1256"), encoding="cp1256").text == ARABIC
    d = decode_bytes(codecs.BOM_UTF8 + b"abc", encoding="utf-8")
    assert d.text == "abc"
    assert d.bom
    with pytest.raises(InvalidParameterError):
        decode_bytes(b"abc", encoding="no-such-encoding")
    with pytest.raises(EncodingDetectionError):
        decode_bytes(b"\xff\xfe\xfd", encoding="utf-8")


def test_load_text_limits(tmp_path: Path) -> None:
    p = tmp_path / "a.txt"
    p.write_bytes(b"x" * 100)
    assert load_text(p, limits=LoadLimits(max_bytes=100)).bytes == 100
    with pytest.raises(TextTooLargeError) as err:
        load_text(p, limits=LoadLimits(max_bytes=99))
    assert err.value.limit_name == "max_bytes"
    assert err.value.observed_value == 100
    with pytest.raises(TextTooLargeError) as err2:
        load_text(p, limits=LoadLimits(max_line_chars=50))
    assert err2.value.limit_name == "max_line_chars"


def test_load_text_rejects_other_types(tmp_path: Path) -> None:
    p = tmp_path / "a.csv"
    p.write_text("text\nx\n", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError):
        load_text(p)
    with pytest.raises(TextLoadError):
        load_text(tmp_path / "missing.txt")


def test_limits_validation() -> None:
    with pytest.raises(InvalidParameterError):
        LoadLimits(max_rows=0)
    with pytest.raises(InvalidParameterError):
        LoadLimits(max_bytes=True)


def test_csv_tsv_jsonl_json(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text('text,label\n"سطر، أول",x\nثاني,y\n', encoding="utf-8")
    (tmp_path / "a.tsv").write_text("text\tlabel\nسطر\tx\n", encoding="utf-8")
    (tmp_path / "a.jsonl").write_text(
        '{"text": "نص", "n": 3, "ok": true, "x": null, "tags": ["a"]}\n\n{"text": "ب"}\n',
        encoding="utf-8",
    )
    (tmp_path / "a.json").write_text(json.dumps([{"text": "أ"}, {"text": "ب"}]), encoding="utf-8")
    csv_t = load_table(tmp_path / "a.csv")
    assert csv_t.columns == ("text", "label")
    assert csv_t.rows[0] == (1, {"text": "سطر، أول", "label": "x"})
    assert load_table(tmp_path / "a.tsv").rows[0][1]["text"] == "سطر"
    jl = load_table(tmp_path / "a.jsonl")
    assert jl.rows[0][1] == {"text": "نص", "n": "3", "ok": "true", "x": None, "tags": '["a"]'}
    assert [r[0] for r in jl.rows] == [1, 3]
    assert len(load_table(tmp_path / "a.json").rows) == 2


def test_row_problems(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("text,label\na,b,c\nok,y\n", encoding="utf-8")
    t = load_table(tmp_path / "a.csv")
    assert [p.code for p in t.problems] == ["row.wrong_width"]
    assert len(t.rows) == 1
    (tmp_path / "b.jsonl").write_text('{"text": "a"}\nnot json\n[1, 2]\n', encoding="utf-8")
    t2 = load_table(tmp_path / "b.jsonl")
    assert [(p.row, p.code) for p in t2.problems] == [(2, "row.bad_json"), (3, "row.not_object")]
    assert "not json" not in json.dumps(t2.to_dict())


def test_table_limits(tmp_path: Path) -> None:
    rows = "".join(f"t{i}\n" for i in range(10))
    (tmp_path / "a.csv").write_text("text\n" + rows, encoding="utf-8")
    t = load_table(tmp_path / "a.csv", limits=LoadLimits(max_rows=4))
    assert t.truncated
    assert len(t.rows) == 4
    header = ",".join(f"c{i}" for i in range(5))
    (tmp_path / "w.csv").write_text(header + "\n" + "1,2,3,4,5\n", encoding="utf-8")
    with pytest.raises(TextTooLargeError):
        load_table(tmp_path / "w.csv", limits=LoadLimits(max_columns=4))


def test_malformed_tables(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("", encoding="utf-8")
    with pytest.raises(MalformedInputError):
        load_table(tmp_path / "a.csv")
    (tmp_path / "b.csv").write_text("text,text\n1,2\n", encoding="utf-8")
    with pytest.raises(MalformedInputError):
        load_table(tmp_path / "b.csv")
    (tmp_path / "c.csv").write_text('text\n"open quote\n', encoding="utf-8")
    with pytest.raises(MalformedInputError):
        load_table(tmp_path / "c.csv")
    (tmp_path / "d.json").write_text("[" * 100_000, encoding="utf-8")
    with pytest.raises(MalformedInputError):
        load_table(tmp_path / "d.json")
    (tmp_path / "e.xml").write_text("<a/>", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError):
        load_table(tmp_path / "e.xml")


def test_json_is_never_executed(tmp_path: Path) -> None:
    payload = "{\"text\": \"__import__('os').system('exit 1')\"}\n"
    (tmp_path / "a.jsonl").write_text(payload, encoding="utf-8")
    t = load_table(tmp_path / "a.jsonl")
    assert t.rows[0][1]["text"].startswith("__import__")


def test_error_codes_and_pickle() -> None:
    assert len(ERROR_CODES) == len(set(ERROR_CODES))
    err = TextTooLargeError("x", limit_name="max_bytes", limit_value=1, observed_value=2, unit="b")
    back = pickle.loads(pickle.dumps(err))
    assert isinstance(back, ResourceLimitError)
    assert (back.limit_name, back.limit_value, back.observed_value, back.unit) == (
        "max_bytes",
        1,
        2,
        "b",
    )
    assert back.code == "limit.text_too_large"
