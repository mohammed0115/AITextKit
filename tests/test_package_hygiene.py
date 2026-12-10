"""Package hygiene: independence from other kits, no vendor names, public names exist."""

from __future__ import annotations

import ast
import codecs
import re
import subprocess
import sys
from pathlib import Path

import aitextkit
import aitextkit.dataset

ROOT = Path(__file__).resolve().parent.parent
STDLIB = set(sys.stdlib_module_names)


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module.split(".")[0])
    return out


def test_only_numpy_and_stdlib_at_runtime() -> None:
    for path in (ROOT / "aitextkit").rglob("*.py"):
        third = _imports(path) - STDLIB - {"aitextkit"}
        assert third <= {"numpy"}, (path.name, third)


def test_no_other_kit_is_imported() -> None:
    for path in (ROOT / "aitextkit").rglob("*.py"):
        assert not _imports(path) & {"aidatasetkit", "aiimagekit", "hikma_agent"}


def test_public_names_exist() -> None:
    for mod in (aitextkit, aitextkit.dataset):
        for name in mod.__all__:
            assert hasattr(mod, name), name


# Vendor and assistant names that must never appear in the repository, stored rot13-encoded
# so this file does not contain them either.
_NAMES = ("pynhqr", "naguebcvp", "bcranv", "pungtcg", "pbcvybg", "trzvav", "pb-nhguberq-ol")
_FORBIDDEN = re.compile(
    r"\b(" + "|".join(re.escape(codecs.decode(n, "rot13")) for n in _NAMES) + r")\b", re.I
)


def test_no_vendor_or_assistant_names_in_tracked_files() -> None:
    files = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    hits = []
    for rel in files:
        path = ROOT / rel
        if path.suffix in (".png", ".jpg") or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if _FORBIDDEN.search(text):
            hits.append(rel)
    assert hits == []
    assert files, "git ls-files returned nothing: run the tests from a git checkout"


_INVISIBLE = re.compile("[\u200b-\u200f\u202a-\u202e\u2066-\u2069\u061c\u2060\ufeff\u00ad]")


def test_no_literal_invisible_characters_in_tracked_files() -> None:
    """Bidi controls and zero-width characters appear only as escapes (\\uXXXX)."""
    files = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    hits = [
        rel
        for rel in files
        if (ROOT / rel).suffix in (".py", ".md", ".json", ".yml", ".toml")
        and _INVISIBLE.search((ROOT / rel).read_text(encoding="utf-8"))
    ]
    assert hits == []


def test_import_is_light() -> None:
    code = (
        "import sys, aitextkit; print(sorted(m for m in ('pandas','sklearn') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
