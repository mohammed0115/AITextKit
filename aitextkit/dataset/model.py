"""Shared pieces of the dataset results: a caveat and canonical JSON hashing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from ..guidance import caveat_text

__all__ = ["Caveat", "canonical_sha256", "make_caveat"]


@dataclass(frozen=True, slots=True)
class Caveat:
    """One caveat: a stable ``code`` (wording in ``aitextkit.guidance``) and its ``message``."""

    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


def make_caveat(code: str, *parts: str, **values: Any) -> Caveat:
    """A ``Caveat`` whose message comes from the wording table."""
    return Caveat(code, caveat_text(code, *parts, **values))


def canonical_sha256(data: Any) -> str:
    """SHA-256 of ``data`` as canonical JSON (sorted keys, no spaces, UTF-8)."""
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
