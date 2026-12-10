"""Safe loading of text files: encoding detection, limits, tables without code execution.

What it does:

* ``decode_bytes``: bytes -> text. A byte-order mark decides first (UTF-8, UTF-16 LE/BE,
  UTF-32 LE/BE; the mark is removed). Without a mark the bytes must be strict UTF-8; if
  they are not, the fallback encoding (default Windows-1256, the legacy Arabic code page)
  is tried and its use is *reported* (``input.legacy_encoding``), never silent. A NUL byte
  in a file without a UTF-16/32 mark means binary data: refused.
* ``load_text``: one ``.txt`` file -> ``LoadedText`` (text, encoding, SHA-256 of the bytes).
* ``load_table``: ``.csv``, ``.tsv``, ``.jsonl`` or ``.json`` -> ``TextTable`` (column names
  and string cells). CSV/TSV go through the standard ``csv`` module; JSON through
  ``json.loads``: no ``eval``, no pickle, nothing executed. Rows that cannot be used are
  reported as row problems, not raised.

Every limit is checked before the work it guards (bytes before decoding, rows while
reading). Messages and reports never contain the text itself.
"""

from __future__ import annotations

import codecs
import csv
import hashlib
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import (
    EncodingDetectionError,
    InvalidParameterError,
    MalformedInputError,
    TextLoadError,
    TextTooLargeError,
    UnsupportedFormatError,
)

__all__ = [
    "LOAD_WARNINGS",
    "TABLE_EXTENSIONS",
    "TEXT_EXTENSIONS",
    "DecodedText",
    "LoadLimits",
    "LoadedText",
    "RowProblem",
    "TextTable",
    "decode_bytes",
    "load_table",
    "load_text",
]

#: Extensions read as one document.
TEXT_EXTENSIONS: tuple[str, ...] = (".txt",)
#: Extensions read as a table (one text per row).
TABLE_EXTENSIONS: tuple[str, ...] = (".csv", ".tsv", ".jsonl", ".json")

#: Warning codes a load can carry (all have wording in ``aitextkit.guidance``).
LOAD_WARNINGS: tuple[str, ...] = (
    "input.legacy_encoding",
    "input.utf16_or_utf32",
    "input.bom_removed",
)

_BOMS: tuple[tuple[bytes, str], ...] = (
    (codecs.BOM_UTF32_LE, "utf-32-le"),
    (codecs.BOM_UTF32_BE, "utf-32-be"),
    (codecs.BOM_UTF8, "utf-8"),
    (codecs.BOM_UTF16_LE, "utf-16-le"),
    (codecs.BOM_UTF16_BE, "utf-16-be"),
)
# Arabic letters (basic block) a correct Windows-1256 decode of Arabic text produces.
_ARABIC_LETTERS = frozenset(chr(c) for c in range(0x0621, 0x064B))


@dataclass(frozen=True, slots=True)
class LoadLimits:
    """Limits applied while reading untrusted text.

    ``max_bytes``: largest file read (64 MiB). ``max_rows``: data rows read from one table;
    later rows are not read and the table is marked truncated. ``max_columns``: columns of
    a table. ``max_line_chars``: longest physical line accepted (a guard against one huge
    line). ``max_text_chars``: longest single text a dataset accepts; longer texts are
    marked ``too_long``, not truncated. ``max_files``: files a folder walk visits.
    """

    max_bytes: int = 64 * 1024 * 1024
    max_rows: int = 1_000_000
    max_columns: int = 256
    max_line_chars: int = 1_000_000
    max_text_chars: int = 100_000
    max_files: int = 100_000

    def __post_init__(self) -> None:
        for name in (
            "max_bytes",
            "max_rows",
            "max_columns",
            "max_line_chars",
            "max_text_chars",
            "max_files",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise InvalidParameterError(f"LoadLimits.{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class DecodedText:
    """Text decoded from bytes and how: ``encoding`` used, ``bom`` found, ``warnings``
    (codes from ``LOAD_WARNINGS``)."""

    text: str
    encoding: str
    bom: bool
    warnings: tuple[str, ...] = ()

    @property
    def legacy_encoding(self) -> bool:
        """Whether the fallback (legacy) encoding was used."""
        return "input.legacy_encoding" in self.warnings


def _check_encoding(name: str) -> str:
    try:
        return codecs.lookup(name).name
    except LookupError:
        raise InvalidParameterError(f"unknown encoding {name!r}") from None


def decode_bytes(
    data: bytes, *, encoding: str | None = None, fallback: str | None = "cp1256"
) -> DecodedText:
    """Decode ``data`` to text (rules in the module docstring).

    ``encoding``: force this encoding (no detection; a BOM of that encoding is still
    removed). ``fallback``: encoding tried when the bytes are not UTF-8 (``None``: none).
    Raises ``UnsupportedFormatError`` for binary data and ``EncodingDetectionError`` when
    nothing decodes.
    """
    if encoding is not None:
        name = _check_encoding(encoding)
        bom = False
        for mark, enc in _BOMS:
            if data.startswith(mark) and codecs.lookup(enc).name == name:
                data, bom = data[len(mark) :], True
                break
        try:
            text = data.decode(name)
        except UnicodeDecodeError:
            raise EncodingDetectionError(f"the bytes are not valid {name}") from None
        return DecodedText(text, name, bom, ("input.bom_removed",) if bom else ())
    for mark, enc in _BOMS:
        if data.startswith(mark):
            warnings = ["input.bom_removed"]
            if not enc.startswith("utf-8"):
                warnings.append("input.utf16_or_utf32")
            try:
                text = data[len(mark) :].decode(enc)
            except UnicodeDecodeError:
                raise EncodingDetectionError(
                    f"the bytes after the {enc} mark are invalid"
                ) from None
            return DecodedText(text, enc, True, tuple(warnings))
    if b"\x00" in data:
        raise UnsupportedFormatError("the bytes contain NUL characters: binary data, not text")
    try:
        return DecodedText(data.decode("utf-8"), "utf-8", False)
    except UnicodeDecodeError:
        pass
    if fallback is None:
        raise EncodingDetectionError("the bytes are not valid UTF-8 and no fallback was given")
    fb = _check_encoding(fallback)
    try:
        text = data.decode(fb)
    except UnicodeDecodeError:
        raise EncodingDetectionError(f"the bytes are neither UTF-8 nor {fb}") from None
    if fb == "cp1256" and not any(ch in _ARABIC_LETTERS for ch in text):
        raise EncodingDetectionError(
            "the bytes are not UTF-8, and read as Windows-1256 they hold no Arabic letter: "
            "pass the encoding explicitly"
        )
    return DecodedText(text, fb, False, ("input.legacy_encoding",))


def _read_bytes(source: str | os.PathLike[str], limits: LoadLimits) -> tuple[Path, bytes]:
    path = Path(source)
    if not path.is_file():
        raise TextLoadError(f"not a file: {path.name!r}")
    size = path.stat().st_size
    if size > limits.max_bytes:
        raise TextTooLargeError(
            f"{path.name!r} has {size} bytes, more than the limit",
            limit_name="max_bytes",
            limit_value=limits.max_bytes,
            observed_value=size,
            unit="bytes",
        )
    with path.open("rb") as fh:
        data = fh.read(limits.max_bytes + 1)
    if len(data) > limits.max_bytes:  # the file grew while being read
        raise TextTooLargeError(
            f"{path.name!r} is larger than the limit",
            limit_name="max_bytes",
            limit_value=limits.max_bytes,
            observed_value=len(data),
            unit="bytes",
        )
    return path, data


def _check_lines(text: str, name: str, limits: LoadLimits) -> int:
    lines = text.splitlines() or [""]
    longest = max(len(line) for line in lines)
    if longest > limits.max_line_chars:
        raise TextTooLargeError(
            f"{name!r} has a line of {longest} characters, more than the limit",
            limit_name="max_line_chars",
            limit_value=limits.max_line_chars,
            observed_value=longest,
            unit="characters",
        )
    return len(text.splitlines())


@dataclass(frozen=True, slots=True)
class LoadedText:
    """One text file: ``name`` (file name only), ``text``, ``encoding``, ``bom``,
    ``warnings``, ``bytes`` and ``sha256`` of the file, ``lines``."""

    name: str
    text: str
    encoding: str
    bom: bool
    warnings: tuple[str, ...]
    bytes: int
    sha256: str
    lines: int

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping (the text included: the caller asked to read it)."""
        return {
            "name": self.name,
            "encoding": self.encoding,
            "bom": self.bom,
            "warnings": list(self.warnings),
            "bytes": self.bytes,
            "sha256": self.sha256,
            "lines": self.lines,
            "chars": len(self.text),
            "text": self.text,
        }


def load_text(
    source: str | os.PathLike[str],
    *,
    encoding: str | None = None,
    limits: LoadLimits | None = None,
) -> LoadedText:
    """Read one text file safely (encoding detected and reported, limits checked).

    ``source``: path of a ``.txt`` file. ``encoding``: force an encoding instead of
    detecting it. ``limits``: byte and line-length limits (``LoadLimits``).
    """
    limits = limits or LoadLimits()
    path = Path(source)
    if path.suffix.lower() not in TEXT_EXTENSIONS:
        raise UnsupportedFormatError(
            f"{path.name!r}: only {list(TEXT_EXTENSIONS)} are read as one text "
            f"(tables: {list(TABLE_EXTENSIONS)} through load_table)"
        )
    path, data = _read_bytes(path, limits)
    decoded = decode_bytes(data, encoding=encoding)
    lines = _check_lines(decoded.text, path.name, limits)
    return LoadedText(
        name=path.name,
        text=decoded.text,
        encoding=decoded.encoding,
        bom=decoded.bom,
        warnings=decoded.warnings,
        bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        lines=lines,
    )


@dataclass(frozen=True, slots=True)
class RowProblem:
    """A table row that cannot be used: ``row`` (1-based data row or JSON line number),
    ``code`` (``row.*``) and a message without cell values."""

    row: int
    code: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"row": self.row, "code": self.code, "message": self.message}


#: Row problem codes ``load_table`` can report.
ROW_PROBLEMS: tuple[str, ...] = ("row.wrong_width", "row.not_object", "row.bad_json")


@dataclass(frozen=True)
class TextTable:
    """A table of text cells: ``columns`` in file order, ``rows`` as ``(row number,
    {column: value or None})``, ``problems``, ``truncated`` (``max_rows`` reached)."""

    name: str
    format: str
    encoding: str
    bom: bool
    warnings: tuple[str, ...]
    columns: tuple[str, ...]
    rows: tuple[tuple[int, dict[str, str | None]], ...]
    problems: tuple[RowProblem, ...] = ()
    truncated: bool = False
    sha256: str = ""
    bytes: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe summary of the table (no cell values)."""
        return {
            "name": self.name,
            "format": self.format,
            "encoding": self.encoding,
            "bom": self.bom,
            "warnings": list(self.warnings),
            "columns": list(self.columns),
            "rows": len(self.rows),
            "problems": [p.to_dict() for p in self.problems],
            "truncated": self.truncated,
            "bytes": self.bytes,
            "sha256": self.sha256,
        }


def _cell(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _csv_rows(
    text: str, delimiter: str, name: str, limits: LoadLimits
) -> tuple[tuple[str, ...], list[tuple[int, dict[str, str | None]]], list[RowProblem], bool]:
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    try:
        header = next(reader, None)
        if header is None:
            raise MalformedInputError(f"{name!r} is empty: a header row is required")
        columns = tuple(h.strip() for h in header)
        if len(columns) > limits.max_columns:
            raise TextTooLargeError(
                f"{name!r} has {len(columns)} columns, more than the limit",
                limit_name="max_columns",
                limit_value=limits.max_columns,
                observed_value=len(columns),
                unit="columns",
            )
        if len(set(columns)) != len(columns) or not all(columns):
            raise MalformedInputError(f"{name!r}: column names must be unique and non-empty")
        rows: list[tuple[int, dict[str, str | None]]] = []
        problems: list[RowProblem] = []
        truncated = False
        number = 0
        for cells in reader:
            if not cells:
                continue
            number += 1
            if number > limits.max_rows:
                truncated = True
                break
            if len(cells) != len(columns):
                problems.append(
                    RowProblem(
                        number,
                        "row.wrong_width",
                        f"{len(cells)} cell(s), the header has {len(columns)}",
                    )
                )
                continue
            rows.append((number, {c: v for c, v in zip(columns, cells, strict=True)}))
    except csv.Error as exc:
        raise MalformedInputError(f"{name!r}: not valid CSV ({exc})") from None
    return columns, rows, problems, truncated


def _json_rows(
    text: str, fmt: str, name: str, limits: LoadLimits
) -> tuple[tuple[str, ...], list[tuple[int, dict[str, str | None]]], list[RowProblem], bool]:
    items: list[tuple[int, Any]] = []
    problems: list[RowProblem] = []
    truncated = False
    stripped = text.lstrip()
    if fmt == "json" and stripped.startswith("["):
        try:
            data = json.loads(text)
        except (ValueError, RecursionError):
            raise MalformedInputError(f"{name!r}: not valid JSON") from None
        if not isinstance(data, list):
            raise MalformedInputError(f"{name!r}: a JSON file must be an array of objects")
        if len(data) > limits.max_rows:
            data, truncated = data[: limits.max_rows], True
        items = list(enumerate(data, start=1))
    else:
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            if len(items) + len(problems) >= limits.max_rows:
                truncated = True
                break
            try:
                items.append((number, json.loads(line)))
            except (ValueError, RecursionError):
                problems.append(RowProblem(number, "row.bad_json", "the line is not valid JSON"))
    columns: dict[str, None] = {}
    rows: list[tuple[int, dict[str, str | None]]] = []
    for number, obj in items:
        if not isinstance(obj, dict):
            problems.append(RowProblem(number, "row.not_object", "the value is not a JSON object"))
            continue
        row = {str(k): _cell(v) for k, v in obj.items()}
        for k in row:
            columns.setdefault(k, None)
        if len(columns) > limits.max_columns:
            raise TextTooLargeError(
                f"{name!r} has more than {limits.max_columns} distinct keys",
                limit_name="max_columns",
                limit_value=limits.max_columns,
                observed_value=len(columns),
                unit="columns",
            )
        rows.append((number, row))
    problems.sort(key=lambda p: p.row)
    return tuple(columns), rows, problems, truncated


def load_table(
    source: str | os.PathLike[str],
    *,
    encoding: str | None = None,
    limits: LoadLimits | None = None,
) -> TextTable:
    """Read a CSV, TSV, JSON Lines or JSON file as a table of text cells, safely.

    ``source``: path of a ``.csv``, ``.tsv``, ``.jsonl`` or ``.json`` file (a ``.json``
    file is an array of objects or JSON Lines). ``encoding``: force an encoding instead of
    detecting it. ``limits``: byte, row, column and line-length limits (``LoadLimits``).
    """
    limits = limits or LoadLimits()
    path = Path(source)
    suffix = path.suffix.lower()
    if suffix not in TABLE_EXTENSIONS:
        raise UnsupportedFormatError(
            f"{path.name!r}: tables must be one of {list(TABLE_EXTENSIONS)}"
        )
    path, data = _read_bytes(path, limits)
    decoded = decode_bytes(data, encoding=encoding)
    _check_lines(decoded.text, path.name, limits)
    fmt = suffix[1:]
    if fmt in ("csv", "tsv"):
        delimiter = "," if fmt == "csv" else "\t"
        columns, rows, problems, truncated = _csv_rows(decoded.text, delimiter, path.name, limits)
    else:
        columns, rows, problems, truncated = _json_rows(decoded.text, fmt, path.name, limits)
    return TextTable(
        name=path.name,
        format=fmt,
        encoding=decoded.encoding,
        bom=decoded.bom,
        warnings=decoded.warnings,
        columns=columns,
        rows=tuple(rows),
        problems=tuple(problems),
        truncated=truncated,
        sha256=hashlib.sha256(data).hexdigest(),
        bytes=len(data),
    )
