"""``check_texts``: the quality check of a text dataset (schema ``aitextkit.text_qa``).

Built on a ``TextIndex`` (its texts in memory), without reading the source again. Each
distinct ``text_id`` of an ``ok`` record is profiled once (``aitextkit.profile_text``) and
put in its ``MATCHING`` form (``aitextkit.normalize``):

* **exact duplicates**: identical texts share a ``text_id`` (index); texts that differ
  only by diacritics, alef forms, alef maqsura / taa marbuta, digits, punctuation, case,
  tatweel, invisible characters or spacing have the same ``MATCHING`` form and are joined
  into one cluster;
* **near duplicates** (``near_duplicates=True``): character 5-gram sets of the
  ``MATCHING`` forms, MinHash + LSH candidates confirmed by exact Jaccard >=
  ``near_threshold`` (default 0.7; ``aitextkit.dataset.minhash``). Texts with fewer than
  ``min_words`` words take part in exact matching only;
* **clusters and groups**: clusters are connected components of those links;
  ``cluster_id`` = smallest ``text_id`` of the cluster. ``group_id`` = smallest
  ``text_id`` after also joining texts that share a declared group (``group_column``).
  Both are stable: the same data gives the same ids;
* **leakage**: groups whose rows sit in more than one split; **label conflicts**:
  clusters whose rows carry more than one label;
* **per label**: distinct texts, rows, word-count statistics, language hints, Arabic
  share, too-short texts, texts with personal data;
* **dataset**: empty rows, too-short texts, language mix, personal data (counts of
  e-mail addresses and phone numbers, never values), invisible characters (bidi
  spoofing), possible dialectal features (a heuristic, always said so).
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .._version import __version__
from ..errors import InvalidParameterError
from ..guidance import Guidance, build_guidance, next_step_text, summary_text
from ..normalize import MATCHING, match_key
from ..profile import TextProfile, profile_text
from .index import TextIndex, TextRecord
from .minhash import BANDS, NUM_PERM, SHINGLE, near_pairs, shingle_hashes
from .model import Caveat, make_caveat

__all__ = [
    "DEFAULT_MIN_WORDS",
    "DEFAULT_NEAR_THRESHOLD",
    "QA_SCHEMA_ID",
    "QA_SCHEMA_VERSION",
    "QALimits",
    "QAText",
    "TextQA",
    "check_texts",
]

QA_SCHEMA_ID = "aitextkit.text_qa"
QA_SCHEMA_VERSION = "1.0.0"
DEFAULT_NEAR_THRESHOLD = 0.7
DEFAULT_MIN_WORDS = 3
MIN_PER_LABEL = 10
IMBALANCE_RATIO = 10.0
LENGTH_RATIO = 2.0
#: A language hint is named in ``qa.mixed_languages`` from this share of texts on.
MIXED_SHARE = 0.1


@dataclass(frozen=True, slots=True)
class QALimits:
    """``max_texts``: distinct texts checked (later ones are ``not_checked``).
    ``max_pair_checks``: LSH candidate pairs kept and exact Jaccard checks made.
    ``max_listed``: leaks, conflicts and clusters listed in full."""

    max_texts: int = 200_000
    max_pair_checks: int = 5_000_000
    max_listed: int = 1000

    def __post_init__(self) -> None:
        for name in ("max_texts", "max_pair_checks", "max_listed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise InvalidParameterError(f"QALimits.{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class QAText:
    """The check of one distinct text (fields as in ``to_dict``)."""

    text_id: str
    ref: str
    order: int
    n_refs: int
    label: str | None
    split: str | None
    status: str
    chars: int
    words: int
    tokens: int
    language: str
    language_confidence: str
    arabic_share: float
    latin_share: float
    too_short: bool
    cluster_id: str
    group_id: str
    cluster_size: int
    duplicate: bool
    near_dup: bool
    leak: bool
    label_conflict: bool
    emails: int
    phones: int
    urls: int
    controls: int
    bidi_controls: int
    dialect: tuple[str, ...]

    @property
    def pii(self) -> int:
        return self.emails + self.phones

    def to_dict(self) -> dict[str, Any]:
        return {
            "text_id": self.text_id,
            "ref": self.ref,
            "n_refs": self.n_refs,
            "label": self.label,
            "split": self.split,
            "status": self.status,
            "chars": self.chars,
            "words": self.words,
            "tokens": self.tokens,
            "language": self.language,
            "language_confidence": self.language_confidence,
            "arabic_share": round(self.arabic_share, 6),
            "latin_share": round(self.latin_share, 6),
            "too_short": self.too_short,
            "cluster_id": self.cluster_id,
            "group_id": self.group_id,
            "cluster_size": self.cluster_size,
            "duplicate": self.duplicate,
            "near_dup": self.near_dup,
            "leak": self.leak,
            "label_conflict": self.label_conflict,
            "emails": self.emails,
            "phones": self.phones,
            "urls": self.urls,
            "pii": self.pii,
            "controls": self.controls,
            "bidi_controls": self.bidi_controls,
            "dialect": list(self.dialect),
        }


def _stats(values: list[int]) -> dict[str, float]:
    if not values:
        return {"min": 0, "median": 0, "mean": 0, "max": 0}
    return {
        "min": min(values),
        "median": float(statistics.median(values)),
        "mean": round(statistics.fmean(values), 6),
        "max": max(values),
    }


@dataclass(frozen=True)
class TextQA:
    """What ``check_texts`` found (see the module docstring)."""

    index_fingerprint: str
    settings: dict[str, Any]
    texts: tuple[QAText, ...]
    classes: tuple[dict[str, Any], ...]
    leaks: tuple[dict[str, Any], ...]
    label_conflicts: tuple[dict[str, Any], ...]
    cluster_list: tuple[dict[str, Any], ...]
    totals: dict[str, Any]
    limits_reached: tuple[str, ...]
    index_truncated: bool
    _profiles: dict[str, TextProfile] = field(default_factory=dict, repr=False, compare=False)

    @property
    def checked(self) -> tuple[QAText, ...]:
        return tuple(t for t in self.texts if t.status == "ok")

    def text(self, text_id: str) -> QAText:
        """The check of one text."""
        for t in self.texts:
            if t.text_id == text_id:
                return t
        raise InvalidParameterError(f"no text with id {text_id[:12]}... in this check")

    def clusters(self) -> tuple[dict[str, Any], ...]:
        """Clusters of two or more distinct texts (``cluster_id``, ``texts``, ``kind``,
        ``members``), largest first."""
        return self.cluster_list

    def profile(self, text_id: str) -> TextProfile | None:
        """The profile computed for a checked text (in memory only)."""
        return self._profiles.get(text_id)

    # ---- plain language -----------------------------------------------------------------
    def caveats(self) -> tuple[Caveat, ...]:
        """Dataset-level caveats (codes ``qa.*``)."""
        t = self.totals
        out: list[Caveat] = []
        if self.index_truncated:
            out.append(make_caveat("qa.index_truncated"))
        for name in self.limits_reached:
            out.append(make_caveat(f"qa.{name}"))
        checked = self.checked
        if not checked:
            out.append(make_caveat("qa.no_texts"))
        if self.leaks:
            out.append(make_caveat("qa.split_leakage", count=t["leak_groups"]))
        if self.label_conflicts:
            out.append(make_caveat("qa.label_conflicts", count=t["conflict_clusters"]))
        if t["normalised_clusters"]:
            out.append(
                make_caveat(
                    "qa.exact_duplicates",
                    count=t["normalised_clusters"],
                    texts=t["normalised_texts"],
                )
            )
        if t["near_clusters"]:
            out.append(
                make_caveat(
                    "qa.near_duplicates",
                    clusters=t["near_clusters"],
                    texts=t["near_texts"],
                    threshold=self.settings["near_threshold"],
                )
            )
        if t["empty_rows"]:
            out.append(make_caveat("qa.empty_texts", count=t["empty_rows"]))
        if t["too_short"]:
            out.append(
                make_caveat("qa.too_short", count=t["too_short"], limit=self.settings["min_words"])
            )
        named = [c for c in self.classes if c["label"] is not None]
        if len(named) >= 2:
            few = [c for c in named if c["texts"] < MIN_PER_LABEL]
            if few:
                listed = ", ".join(f"{c['label']} {c['texts']}" for c in few)
                out.append(
                    make_caveat("qa.few_texts_per_label", limit=MIN_PER_LABEL, listed=listed)
                )
            hi = max(named, key=lambda c: (c["texts"], c["label"]))
            lo = min(named, key=lambda c: (c["texts"], c["label"]))
            if lo["texts"] and hi["texts"] / lo["texts"] >= IMBALANCE_RATIO:
                out.append(
                    make_caveat(
                        "qa.label_imbalance",
                        ratio=hi["texts"] / lo["texts"],
                        high_label=hi["label"],
                        high=hi["texts"],
                        low_label=lo["label"],
                        low=lo["texts"],
                    )
                )
            hi = max(named, key=lambda c: (c["words"]["median"], c["label"]))
            lo = min(named, key=lambda c: (c["words"]["median"], c["label"]))
            if lo["words"]["median"] and hi["words"]["median"] / lo["words"]["median"] >= (
                LENGTH_RATIO
            ):
                out.append(
                    make_caveat(
                        "qa.length_differs_by_label",
                        ratio=hi["words"]["median"] / lo["words"]["median"],
                        high_label=hi["label"],
                        high=hi["words"]["median"],
                        low_label=lo["label"],
                        low=lo["words"]["median"],
                    )
                )
            mains = {c["label"]: c["main_language"] for c in named if c["texts"]}
            if len(set(mains.values())) > 1:
                listed = ", ".join(f"{k}: {v}" for k, v in mains.items())
                out.append(make_caveat("qa.language_differs_by_label", listed=listed))
        langs = t["languages"]
        total = sum(langs.values())
        common = {k: v for k, v in langs.items() if total and v / total >= MIXED_SHARE}
        if len(common) > 1:
            listed = ", ".join(f"{k} {v / total:.0%}" for k, v in common.items())
            out.append(make_caveat("qa.mixed_languages", listed=listed))
        if t["pii_texts"]:
            out.append(
                make_caveat("qa.pii", texts=t["pii_texts"], emails=t["emails"], phones=t["phones"])
            )
        if t["control_texts"]:
            out.append(
                make_caveat("qa.controls", texts=t["control_texts"], bidi=t["bidi_controls"])
            )
        if t["dialect_texts"]:
            listed = ", ".join(f"{k} {v}" for k, v in t["dialects"].items())
            out.append(make_caveat("qa.dialect_features", texts=t["dialect_texts"], listed=listed))
        return tuple(out)

    def next_steps(self) -> tuple[str, ...]:
        """What to do next, most important first."""
        steps: list[str | None] = [next_step_text(c.code) for c in self.caveats()]
        if self.checked:
            steps.append(next_step_text("qa.advice.group_id"))
        return tuple(dict.fromkeys(s for s in steps if s))

    def summary(self) -> str:
        """One plain line about the check."""
        return summary_text(
            "qa",
            texts=len(self.checked),
            leaks=self.totals["leak_groups"],
            conflicts=self.totals["conflict_clusters"],
            clusters=len(self.cluster_list),
            caveats=len(self.caveats()),
        )

    def guidance(self) -> Guidance:
        """Summary, caveats and next steps as one block."""
        return build_guidance(
            self.summary(), [c.message for c in self.caveats()], self.next_steps()
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping, schema ``aitextkit.text_qa`` (no text content, no entity values)."""
        return {
            "schema": QA_SCHEMA_ID,
            "schema_version": QA_SCHEMA_VERSION,
            "producer": {"name": "aitextkit", "version": __version__},
            "index_fingerprint": self.index_fingerprint,
            "settings": dict(self.settings),
            "totals": json.loads(json.dumps(self.totals)),
            "limits_reached": list(self.limits_reached),
            "index_truncated": self.index_truncated,
            "classes": [dict(c) for c in self.classes],
            "leaks": [dict(x) for x in self.leaks],
            "label_conflicts": [dict(x) for x in self.label_conflicts],
            "clusters": [dict(x) for x in self.cluster_list],
            "texts": [t.to_dict() for t in self.texts],
            "caveats": [c.to_dict() for c in self.caveats()],
            "next_steps": list(self.next_steps()),
            "guidance": self.guidance().to_dict(),
        }

    def to_json(self, indent: int | None = 2) -> str:
        """``to_dict()`` as JSON text (non-ASCII kept)."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def _not_checked(text_id: str, rows: list[TextRecord]) -> QAText:
    first = rows[0]
    return QAText(
        text_id=text_id,
        ref=first.ref,
        order=first.order,
        n_refs=len(rows),
        label=first.label,
        split=first.split,
        status="not_checked",
        chars=first.chars,
        words=0,
        tokens=0,
        language="unknown",
        language_confidence="low",
        arabic_share=0.0,
        latin_share=0.0,
        too_short=False,
        cluster_id=text_id,
        group_id=text_id,
        cluster_size=1,
        duplicate=len(rows) > 1,
        near_dup=False,
        leak=False,
        label_conflict=False,
        emails=0,
        phones=0,
        urls=0,
        controls=0,
        bidi_controls=0,
        dialect=(),
    )


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _components(uf: _UnionFind, n: int) -> dict[int, list[int]]:
    out: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        out[uf.find(i)].append(i)
    return out


def check_texts(
    index: TextIndex,
    *,
    near_threshold: float = DEFAULT_NEAR_THRESHOLD,
    near_duplicates: bool = True,
    min_words: int = DEFAULT_MIN_WORDS,
    limits: QALimits | None = None,
) -> TextQA:
    """Check a text dataset: duplicates after normalisation, near-duplicates, leakage
    between splits, label conflicts, class balance, lengths and languages per label,
    empty and too-short texts, personal data and invisible characters (counts only).

    ``index``: the ``TextIndex`` from ``index_texts`` (texts in memory).
    ``near_threshold``: character 5-gram Jaccard similarity from which two texts are
    near-duplicates (0-1, default 0.7). ``near_duplicates``: run the near-duplicate search.
    ``min_words``: texts with fewer words are marked too_short. ``limits``: ``QALimits``.
    """
    if not isinstance(index, TextIndex):
        raise InvalidParameterError("index must be a TextIndex from index_texts")
    if not 0.0 < float(near_threshold) <= 1.0:
        raise InvalidParameterError("near_threshold must be in (0, 1]")
    if isinstance(min_words, bool) or not isinstance(min_words, int) or min_words < 0:
        raise InvalidParameterError("min_words must be a non-negative integer")
    if not index.has_texts:
        raise InvalidParameterError("the index holds no texts in memory: index the source again")
    limits = limits or QALimits()
    reached: list[str] = []

    refs: dict[str, list[TextRecord]] = defaultdict(list)
    for r in index.ok_records:
        assert r.text_id is not None
        refs[r.text_id].append(r)
    all_ids = list(refs)
    ids = all_ids[: limits.max_texts]
    if len(all_ids) > limits.max_texts:
        reached.append("max_texts")
    n = len(ids)
    profiles: dict[str, TextProfile] = {}
    keys: list[str] = []
    for tid in ids:
        text = index.text(tid)
        profiles[tid] = profile_text(text)
        keys.append(" ".join(match_key(text).split()))

    uf = _UnionFind(n)
    by_key: dict[str, list[int]] = defaultdict(list)
    for i, key in enumerate(keys):
        by_key[key].append(i)
    for members in by_key.values():
        for m in members[1:]:
            uf.union(members[0], m)

    near_links: list[tuple[int, int]] = []
    checks = 0
    if near_duplicates and n > 1:
        reps = [m[0] for m in by_key.values() if profiles[ids[m[0]]].words >= max(min_words, 1)]
        sets = [shingle_hashes(keys[i]) for i in reps]
        pairs, checks, stopped = near_pairs(sets, float(near_threshold), limits.max_pair_checks)
        if stopped:
            reached.append("max_pair_checks")
        for a, b, _ in pairs:
            near_links.append((reps[a], reps[b]))
            uf.union(reps[a], reps[b])
    comps = _components(uf, n)
    cluster_of = {i: root for root, members in comps.items() for i in members}
    cluster_id = {root: min(ids[i] for i in members) for root, members in comps.items()}
    near_roots = {uf.find(a) for a, _ in near_links}
    norm_roots = {
        uf.find(m[0]) for m in by_key.values() if len(m) > 1
    }  # joined by the MATCHING form

    # groups: clusters joined by declared groups
    guf = _UnionFind(n)
    for i in range(n):
        guf.union(i, cluster_of[i])
    position = {tid: i for i, tid in enumerate(ids)}
    declared: dict[str, list[int]] = defaultdict(list)
    for tid in ids:
        for r in refs[tid]:
            if r.group is not None:
                declared[r.group].append(position[tid])
    for members in declared.values():
        for m in members[1:]:
            guf.union(members[0], m)
    gcomps = _components(guf, n)
    group_of = {i: root for root, members in gcomps.items() for i in members}
    group_id = {root: min(ids[i] for i in members) for root, members in gcomps.items()}

    # leaks (per group) and label conflicts (per cluster)
    leaks: list[dict[str, Any]] = []
    leak_roots: set[int] = set()
    for root, members in sorted(gcomps.items(), key=lambda kv: group_id[kv[0]]):
        splits = Counter(r.split for i in members for r in refs[ids[i]] if r.split is not None)
        if len(splits) > 1:
            leak_roots.add(root)
            leaks.append(
                {
                    "group_id": group_id[root],
                    "splits": dict(sorted(splits.items())),
                    "texts": len(members),
                    "rows": sum(len(refs[ids[i]]) for i in members),
                }
            )
    conflicts: list[dict[str, Any]] = []
    conflict_roots: set[int] = set()
    for root, members in sorted(comps.items(), key=lambda kv: cluster_id[kv[0]]):
        labels = Counter(r.label for i in members for r in refs[ids[i]] if r.label is not None)
        if len(labels) > 1:
            conflict_roots.add(root)
            conflicts.append(
                {
                    "cluster_id": cluster_id[root],
                    "labels": dict(sorted(labels.items())),
                    "texts": len(members),
                }
            )
    clusters: list[dict[str, Any]] = []
    for root, members in comps.items():
        if len(members) < 2:
            continue
        kind = (
            "both"
            if root in near_roots and root in norm_roots
            else ("near" if root in near_roots else "normalised")
        )
        clusters.append(
            {
                "cluster_id": cluster_id[root],
                "texts": len(members),
                "kind": kind,
                "members": sorted(ids[i] for i in members),
            }
        )
    clusters.sort(key=lambda c: (-c["texts"], c["cluster_id"]))
    if max(len(leaks), len(conflicts), len(clusters)) > limits.max_listed:
        reached.append("max_listed")

    texts: list[QAText] = []
    for i, tid in enumerate(ids):
        p = profiles[tid]
        first = refs[tid][0]
        root = cluster_of[i]
        texts.append(
            QAText(
                text_id=tid,
                ref=first.ref,
                order=first.order,
                n_refs=len(refs[tid]),
                label=first.label,
                split=first.split,
                status="ok",
                chars=p.counts.chars,
                words=p.words,
                tokens=p.tokens,
                language=p.language.language,
                language_confidence=p.language.confidence,
                arabic_share=p.counts.share(p.counts.arabic),
                latin_share=p.counts.share(p.counts.latin),
                too_short=p.words < min_words,
                cluster_id=cluster_id[root],
                group_id=group_id[group_of[i]],
                cluster_size=len(comps[root]),
                duplicate=len(refs[tid]) > 1 or len(comps[root]) > 1,
                near_dup=root in near_roots,
                leak=group_of[i] in leak_roots,
                label_conflict=root in conflict_roots,
                emails=p.entities.counts["email"],
                phones=p.entities.counts["phone"],
                urls=p.entities.counts["url"],
                controls=sum(p.controls.values()),
                bidi_controls=p.bidi_controls,
                dialect=p.dialect.candidates,
            )
        )
    for tid in all_ids[limits.max_texts :]:
        texts.append(_not_checked(tid, refs[tid]))
    texts.sort(key=lambda t: t.order)
    checked = [t for t in texts if t.status == "ok"]

    by_label: dict[str | None, list[QAText]] = defaultdict(list)
    for t in checked:
        by_label[t.label].append(t)
    classes: list[dict[str, Any]] = []
    for label in sorted(by_label, key=lambda k: (k is None, k or "")):
        rows = by_label[label]
        langs = Counter(t.language for t in rows)
        classes.append(
            {
                "label": label,
                "texts": len(rows),
                "rows": sum(t.n_refs for t in rows),
                "words": _stats([t.words for t in rows]),
                "chars": _stats([t.chars for t in rows]),
                "languages": dict(sorted(langs.items())),
                "main_language": min(langs.items(), key=lambda kv: (-kv[1], kv[0]))[0],
                "arabic_share_mean": round(statistics.fmean(t.arabic_share for t in rows), 6),
                "too_short": sum(t.too_short for t in rows),
                "pii_texts": sum(1 for t in rows if t.pii),
                "dialect_texts": sum(1 for t in rows if t.dialect),
            }
        )
    dialects: Counter[str] = Counter(d for t in checked for d in t.dialect)
    near_cluster_list = [c for c in clusters if c["kind"] != "normalised"]
    norm_groups = [m for m in by_key.values() if len(m) > 1]
    totals: dict[str, Any] = {
        "rows": len(index.records),
        "usable_rows": len(index.ok_records),
        "distinct_texts": len(all_ids),
        "checked": len(checked),
        "not_checked": len(all_ids) - len(checked),
        "empty_rows": sum(1 for r in index.records if r.status in ("empty", "missing_text")),
        "too_short": sum(t.too_short for t in checked),
        "normalised_clusters": len(norm_groups),
        "normalised_texts": sum(len(m) for m in norm_groups),
        "near_clusters": len(near_cluster_list),
        "near_texts": sum(c["texts"] for c in near_cluster_list),
        "near_links": len(near_links),
        "pair_checks": checks,
        "leak_groups": len(leaks),
        "conflict_clusters": len(conflicts),
        "groups": len(gcomps),
        "languages": dict(sorted(Counter(t.language for t in checked).items())),
        "pii_texts": sum(1 for t in checked if t.pii),
        "emails": sum(t.emails for t in checked),
        "phones": sum(t.phones for t in checked),
        "urls": sum(t.urls for t in checked),
        "control_texts": sum(1 for t in checked if t.controls),
        "bidi_controls": sum(t.bidi_controls for t in checked),
        "dialect_texts": sum(1 for t in checked if t.dialect),
        "dialects": dict(sorted(dialects.items())),
    }
    settings = {
        "near_threshold": float(near_threshold),
        "near_duplicates": bool(near_duplicates),
        "min_words": min_words,
        "shingle": SHINGLE,
        "num_perm": NUM_PERM,
        "bands": BANDS,
        "normalisation": MATCHING.to_dict(),
        "limits": {
            "max_texts": limits.max_texts,
            "max_pair_checks": limits.max_pair_checks,
            "max_listed": limits.max_listed,
        },
    }
    cap = limits.max_listed
    return TextQA(
        index_fingerprint=index.fingerprint(),
        settings=settings,
        texts=tuple(texts),
        classes=tuple(classes),
        leaks=tuple(leaks[:cap]),
        label_conflicts=tuple(conflicts[:cap]),
        cluster_list=tuple(clusters[:cap]),
        totals=totals,
        limits_reached=tuple(reached),
        index_truncated=index.truncated,
        _profiles=profiles,
    )
