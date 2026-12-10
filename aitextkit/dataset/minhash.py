"""Near-duplicate search: MinHash signatures with LSH banding, confirmed by exact Jaccard.

Each text (already in its ``MATCHING`` form, spaces collapsed) becomes the set of its
character ``k``-grams (``SHINGLE`` = 5). A shingle is hashed with BLAKE2b (8 bytes,
little-endian) — stable across platforms and runs, unlike Python's ``hash``. The MinHash
signature has ``NUM_PERM`` = 64 values: for permutation ``i``,
``min over shingles of ((a_i * x + b_i) mod 2**64) >> 32`` (multiply-shift hashing; the
``a_i`` are odd), with ``a_i``, ``b_i`` drawn from BLAKE2b of a fixed label, so the
signatures never change between runs or machines.

Candidates come from LSH: 16 bands of 4 rows; two texts that agree on every row of one
band are a candidate pair (probability ``1 - (1 - J**4)**16``: 0.99 at Jaccard 0.7, 0.64
at 0.5). Every candidate is then confirmed by the *exact* Jaccard similarity of the two
shingle sets, so the reported links never rest on the estimate; a true pair can only be
missed by the banding (rarely, near the threshold).
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

__all__ = [
    "BANDS",
    "NUM_PERM",
    "ROWS",
    "SHINGLE",
    "jaccard",
    "near_pairs",
    "shingle_hashes",
    "signatures",
]

SHINGLE = 5
NUM_PERM = 64
BANDS = 16
ROWS = NUM_PERM // BANDS


def _stable_u64(label: str) -> int:
    return int.from_bytes(hashlib.blake2b(label.encode(), digest_size=8).digest(), "little")


_A = np.array([_stable_u64(f"aitextkit.minhash.a.{i}") | 1 for i in range(NUM_PERM)], np.uint64)
_B = np.array([_stable_u64(f"aitextkit.minhash.b.{i}") for i in range(NUM_PERM)], np.uint64)


def shingle_hashes(text: str, k: int = SHINGLE) -> frozenset[int]:
    """The 64-bit hashes of the character ``k``-grams of ``text`` (empty if shorter)."""
    if len(text) < k:
        return frozenset()
    grams = {text[i : i + k] for i in range(len(text) - k + 1)}
    return frozenset(
        int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little")
        for g in grams
    )


def signatures(sets: Sequence[frozenset[int]]) -> npt.NDArray[np.uint64]:
    """MinHash signatures, one row of ``NUM_PERM`` values per non-empty set."""
    out = np.empty((len(sets), NUM_PERM), dtype=np.uint64)
    shift = np.uint64(32)
    for i, s in enumerate(sets):
        x = np.fromiter(s, dtype=np.uint64, count=len(s))
        values = (_A[:, None] * x[None, :] + _B[:, None]) >> shift
        out[i] = values.min(axis=1)
    return out


def jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    """Exact Jaccard similarity of two sets (0 when both are empty)."""
    if not a and not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def near_pairs(
    sets: Sequence[frozenset[int]], threshold: float, max_pair_checks: int
) -> tuple[list[tuple[int, int, float]], int, bool]:
    """Pairs ``(i, j, jaccard)`` with ``i < j`` and exact Jaccard >= ``threshold``.

    Returns the pairs (sorted), the number of exact checks made, and whether
    ``max_pair_checks`` stopped the search."""
    idx = [i for i, s in enumerate(sets) if s]
    if len(idx) < 2:
        return [], 0, False
    sig = signatures([sets[i] for i in idx])
    candidates: set[tuple[int, int]] = set()
    stopped = False
    for band in range(BANDS):
        buckets: dict[bytes, list[int]] = defaultdict(list)
        block = sig[:, band * ROWS : (band + 1) * ROWS]
        for row, key in enumerate(block):
            buckets[key.tobytes()].append(idx[row])
        for members in buckets.values():
            if len(members) > 1:
                for a in range(len(members)):
                    for b in range(a + 1, len(members)):
                        if len(candidates) >= max_pair_checks:
                            stopped = True
                            break
                        candidates.add((members[a], members[b]))
    pairs: list[tuple[int, int, float]] = []
    checks = 0
    for i, j in sorted(candidates):
        if checks >= max_pair_checks:
            stopped = True
            break
        checks += 1
        sim = jaccard(sets[i], sets[j])
        if sim >= threshold:
            pairs.append((i, j, sim))
    return pairs, checks, stopped
