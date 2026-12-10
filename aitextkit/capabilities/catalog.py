"""The capability registry: one entry per public operation.

Each entry below is a *declaration*: the callable itself and only what the code cannot say
(which arguments are paths or earlier results; which stay at their defaults and why; the
output schema; limits; code families; side effects; the gate; privacy notes;
preconditions; an example). Names, defaults, required arguments, JSON types and
descriptions are read from the function (``introspect``), so the registry cannot drift
from the code: an argument with no JSON form that is neither declared nor hidden stops the
registry from building.

Gate rule (test-enforced): a capability is gated exactly when it reads user text from a
file or folder (an argument of kind ``text_file`` or ``text_source``) or writes files.

``PUBLIC_MODULES`` lists the modules whose public functions must each have an entry or a
reason in ``NOT_CAPABILITIES`` (a test fails otherwise).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from ..dataset import (
    FEATURE_FAMILIES,
    INDEX_SCHEMA_ID,
    INDEX_SCHEMA_VERSION,
    QA_SCHEMA_ID,
    QA_SCHEMA_VERSION,
    RECORDS_SCHEMA_ID,
    RECORDS_SCHEMA_VERSION,
    QALimits,
    TextRecords,
    build_records,
    check_texts,
    index_texts,
    read_records,
)
from ..entities import ENTITY_KINDS, detect_entities, mask_entities
from ..errors import ERROR_CODES
from ..glossary import explain_words
from ..loader import LoadLimits, load_table, load_text
from ..names import (
    find_name_duplicates,
    name_key,
    name_parts,
    name_similarity,
    normalize_name,
)
from ..normalize import normalize_text
from ..phones import PHONE_RULES, normalize_phone
from ..profile import PROFILE_SCHEMA_ID, PROFILE_SCHEMA_VERSION, profile_text
from ..tokenize import tokenize
from .introspect import (
    STEP_SCHEMA,
    CapabilityDeclarationError,
    dataclass_defaults,
    param_specs,
    summary_text,
)
from .types import Capability, ParamKind, ParamSpec, SideEffect

__all__ = ["GATING_KINDS", "NOT_CAPABILITIES", "PUBLIC_MODULES", "build_capabilities"]

K, S = ParamKind, SideEffect

#: Modules whose every public function needs an entry here or in ``NOT_CAPABILITIES``.
PUBLIC_MODULES: tuple[str, ...] = ("aitextkit", "aitextkit.dataset")

#: Argument kinds that make a capability gated.
GATING_KINDS: frozenset[str] = frozenset({K.TEXT_FILE, K.TEXT_SOURCE, K.OUT_FILE, K.OUT_FOLDER})

#: Public functions that are not capabilities, with the reason.
NOT_CAPABILITIES: dict[str, str] = {
    "aitextkit.decode_bytes": "takes raw bytes (no JSON form); text.load reads a file with it",
    "aitextkit.words": "the word-only form of text.tokenize",
    "aitextkit.dataset.ngram_vector": "an array helper used by text.dataset.records.build",
    "aitextkit.dataset.validate_index": "a validator readers use on a stored result",
    "aitextkit.dataset.validate_profile": "a validator readers use on a stored result",
    "aitextkit.dataset.validate_qa": "a validator readers use on a stored result",
    "aitextkit.dataset.validate_records_schema": "a validator readers use on a stored result",
}

_READS_TEXT = "reads user text, which may be private or hold personal data"
_WRITES = "writes files"
_NO_VALUES = "E-mail addresses and phone numbers are counted, never returned; results hold no text."
_NO_PATHS = "Results hold file names or paths relative to the source only."
_STRING_ONLY = "Works on the string given; nothing is read or kept."
_NAME_FORM = (
    "Returns the comparison form of the name given (a person's name is personal data): "
    "use it to compare, never to show or store in place of the original."
)
_NAME_REVIEW = (
    "different people can have the same or nearly the same names (brothers, cousins): a "
    "score is a reason for a person to look, never a reason to merge records"
)
_SAMPLE_NAME = "محمد أحمد عبد الله"
_LOAD_ERRORS = (
    "load.failed",
    "load.unsupported_format",
    "load.encoding_failed",
    "limit.text_too_large",
)


def _limits(*classes: type) -> dict[str, dict[str, Any]]:
    return {c.__name__: dataclass_defaults(c) for c in classes}


@dataclass(frozen=True)
class _Decl:
    id: str
    function: Callable[..., Any]
    output_type: str
    output_schema: str | None = None
    output_version: str | None = None
    output_pointer: str = ""
    kinds: Mapping[str, str | tuple[str, str]] = field(default_factory=dict)
    hidden: Mapping[str, str] = field(default_factory=dict)
    enums: Mapping[str, Sequence[str]] = field(default_factory=dict)
    descriptions: Mapping[str, str] = field(default_factory=dict)
    limits: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    codes: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    side_effects: tuple[str, ...] = ()
    gate: str = ""
    privacy: tuple[str, ...] = ()
    preconditions: tuple[str, ...] = ()
    example: Mapping[str, Any] = field(default_factory=dict)
    extra: str | None = None
    param_extras: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    #: For a method: (name of the STEP argument holding the object, its type name).
    bound: tuple[str, str] | None = None


_SAMPLE = "ذهب الطالب إلى المدرسة صباحا."


def _declarations() -> list[_Decl]:
    families = tuple(FEATURE_FAMILIES)
    return [
        _Decl(
            "text.load",
            load_text,
            "LoadedText",
            kinds={"source": K.TEXT_FILE},
            limits=_limits(LoadLimits),
            codes=("input.*",),
            errors=_LOAD_ERRORS,
            side_effects=(S.READS_FILE,),
            gate=f"{_READS_TEXT} (the whole file is returned)",
            privacy=("The text is returned as it is: personal data in it is not masked.",),
            example={"source": "notes.txt"},
        ),
        _Decl(
            "text.load_table",
            load_table,
            "TextTable",
            kinds={"source": K.TEXT_FILE},
            descriptions={
                "source": "path of a .csv, .tsv, .jsonl or .json file of user text that is read"
            },
            limits=_limits(LoadLimits),
            codes=("input.*", "row.*"),
            errors=(*_LOAD_ERRORS, "load.malformed"),
            side_effects=(S.READS_FILE,),
            gate=_READS_TEXT,
            privacy=("The JSON form lists columns, row counts and problems; no cell values.",),
            example={"source": "texts.csv"},
        ),
        _Decl(
            "text.normalize",
            normalize_text,
            "NormalizedText",
            codes=("normalize.*",),
            errors=("input.invalid_parameter",),
            privacy=(_STRING_ONLY,),
            preconditions=(
                "lossy steps (diacritics, alef, alef maqsura, taa marbuta, Persian letters) "
                "are off by default; turn them on to compare texts, not to store them",
            ),
            example={"text": _SAMPLE, "options": {"remove_diacritics": True}},
        ),
        _Decl(
            "text.profile",
            profile_text,
            "TextProfile",
            PROFILE_SCHEMA_ID,
            PROFILE_SCHEMA_VERSION,
            codes=("text.*",),
            errors=("input.invalid_parameter",),
            privacy=(_STRING_ONLY, _NO_VALUES),
            preconditions=(
                "language and dialect hints are heuristics (script shares and short word "
                "lists), not models; a dialect hint is never a reliable label",
            ),
            example={"text": _SAMPLE},
        ),
        _Decl(
            "text.glossary.explain",
            explain_words,
            "tuple[GlossaryHit, ...]",
            errors=("input.invalid_parameter",),
            privacy=(_STRING_ONLY,),
            preconditions=(
                "a glossary lookup of Sudanese Arabic words and phrases with their meaning in "
                "Modern Standard Arabic; it explains words, it does not translate sentences, "
                "and words with several meanings are returned with all of them",
            ),
            example={"text": "يا زول الحاصل شنو؟"},
        ),
        _Decl(
            "text.entities",
            detect_entities,
            "EntityReport",
            errors=("input.invalid_parameter",),
            privacy=(_STRING_ONLY, "Counts and character offsets only, never the values."),
            example={"text": _SAMPLE},
        ),
        _Decl(
            "text.mask",
            mask_entities,
            "MaskedText",
            enums={"kinds": ENTITY_KINDS},
            errors=("input.invalid_parameter",),
            privacy=(_STRING_ONLY, "Returns the text with the chosen kinds replaced."),
            example={"text": _SAMPLE, "kinds": ["email", "phone"]},
        ),
        _Decl(
            "text.names.normalize",
            normalize_name,
            "str",
            errors=("input.invalid_parameter",),
            privacy=(_STRING_ONLY, _NAME_FORM),
            preconditions=(
                "Arabic person names only; letter forms, diacritics and compounds are unified "
                "for comparison (rules versioned by NAME_RULES_VERSION), never transliterated",
            ),
            example={"text": _SAMPLE_NAME},
        ),
        _Decl(
            "text.names.parts",
            name_parts,
            "tuple[str, ...]",
            errors=("input.invalid_parameter",),
            privacy=(_STRING_ONLY, _NAME_FORM),
            example={"text": _SAMPLE_NAME},
        ),
        _Decl(
            "text.names.key",
            name_key,
            "str",
            errors=("input.invalid_parameter",),
            privacy=(_STRING_ONLY, _NAME_FORM),
            preconditions=("a blocking key for grouping records before comparing them",),
            example={"text": _SAMPLE_NAME, "parts": 2},
        ),
        _Decl(
            "text.names.similarity",
            name_similarity,
            "float",
            errors=("input.invalid_parameter",),
            privacy=(_STRING_ONLY, "Returns a score only, never the names."),
            preconditions=(_NAME_REVIEW,),
            example={"a": _SAMPLE_NAME, "b": "محمد احمد عبدالله"},
        ),
        _Decl(
            "text.names.duplicates",
            find_name_duplicates,
            "NameDuplicates",
            output_pointer="names duplicate groups (ids, scores, part verdicts)",
            codes=("names.*",),
            errors=("input.invalid_parameter", "limit.exceeded"),
            privacy=(
                "Works on the records given; nothing is read or kept.",
                "Results carry record ids, scores and part verdicts; names only when the "
                "caller sets include_names.",
            ),
            preconditions=(_NAME_REVIEW, "records are objects with an id field and name fields"),
            example={
                "records": [
                    {"id": "r1", "name": _SAMPLE_NAME, "class": "3"},
                    {"id": "r2", "name": "محمد احمد عبدالله", "class": "3"},
                ],
                "block_by": ["class"],
            },
        ),
        _Decl(
            "text.phone.normalize",
            normalize_phone,
            "PhoneResult",
            enums={"country": tuple(PHONE_RULES)},
            codes=("phone.*",),
            errors=("input.invalid_parameter",),
            privacy=(
                _STRING_ONLY,
                "Returns the number given in E.164 and national form (personal data): use it "
                "to store or check the caller's own field, never to report numbers.",
            ),
            preconditions=(
                "mobile numbers of Sudan, Saudi Arabia and Egypt only (PHONE_RULES); no network "
                "lookup: a valid number is well-formed, not proven to be in service",
            ),
            example={"text": "٠٩١٢ ٣٤٥ ٦٧٨", "country": "SD"},
        ),
        _Decl(
            "text.tokenize",
            tokenize,
            "list[str]",
            privacy=(_STRING_ONLY,),
            example={"text": _SAMPLE},
        ),
        _Decl(
            "text.dataset.index",
            index_texts,
            "TextIndex",
            INDEX_SCHEMA_ID,
            INDEX_SCHEMA_VERSION,
            kinds={"source": K.TEXT_SOURCE},
            limits=_limits(LoadLimits),
            codes=("dataset.*", "text.*", "row.*", "file.*", "walk.*"),
            errors=(*_LOAD_ERRORS, "load.malformed", "input.invalid_parameter"),
            side_effects=(S.READS_FILE, S.READS_FOLDER),
            gate=f"{_READS_TEXT}: every row or file of the source",
            privacy=(_NO_PATHS, "The texts stay in memory; the JSON form holds no text."),
            example={"source": "texts.csv", "text_column": "text", "label_column": "label"},
        ),
        _Decl(
            "text.dataset.check",
            check_texts,
            "TextQA",
            QA_SCHEMA_ID,
            QA_SCHEMA_VERSION,
            kinds={"index": (K.STEP, "TextIndex")},
            limits=_limits(QALimits),
            codes=("qa.*",),
            errors=("input.invalid_parameter",),
            privacy=(_NO_VALUES,),
            preconditions=("'index' is a TextIndex from text.dataset.index in this session",),
            example={"index": {"$step": "index"}},
        ),
        _Decl(
            "text.dataset.records.build",
            build_records,
            "TextRecords",
            RECORDS_SCHEMA_ID,
            RECORDS_SCHEMA_VERSION,
            kinds={"index": (K.STEP, "TextIndex"), "qa": (K.STEP, "TextQA")},
            enums={"features": families},
            codes=("records.*",),
            errors=("input.invalid_parameter",),
            privacy=("The records hold features and ids, never the texts.",),
            preconditions=(
                "'qa' was built on 'index' (same index_fingerprint)",
                "train on the columns with role 'feature' only; use 'group_id' as the group column",
            ),
            example={
                "index": {"$step": "index"},
                "qa": {"$step": "qa"},
                "features": list(families),
            },
        ),
        _Decl(
            "text.dataset.records.read",
            read_records,
            "TextRecords",
            RECORDS_SCHEMA_ID,
            RECORDS_SCHEMA_VERSION,
            kinds={"path": K.FILE},
            codes=("records.*",),
            errors=("input.invalid_parameter",),
            side_effects=(S.READS_FILE,),
            privacy=("Reads a feature table and its sidecar; they hold no text.",),
            example={"path": "records"},
        ),
        _Decl(
            "text.dataset.records.write",
            TextRecords.write,
            "None",
            RECORDS_SCHEMA_ID,
            RECORDS_SCHEMA_VERSION,
            kinds={"folder": K.OUT_FOLDER},
            codes=("records.*",),
            side_effects=(S.WRITES_FILES,),
            gate=f"{_WRITES} (records.csv and schema.json)",
            privacy=("The files hold features and ids, never the texts.",),
            example={"records": {"$step": "records"}, "folder": "records"},
            bound=("records", "TextRecords"),
        ),
    ]


def _build(decl: _Decl) -> Capability:
    fn = decl.function
    params = param_specs(
        fn,
        decl.kinds,
        decl.hidden,
        decl.enums,
        decl.descriptions,
        skip_first=decl.bound is not None,
    )
    if decl.bound is not None:
        name, type_name = decl.bound
        text = f'the {type_name} to call this on, from an earlier call: {{"$step": "<name>"}}'
        self_param = ParamSpec(
            name, ParamKind.STEP, {**STEP_SCHEMA, "description": text}, True, text, type_name
        )
        params = (self_param, *params)
    unknown = [e for e in decl.errors if e not in ERROR_CODES]
    if unknown:
        raise CapabilityDeclarationError(f"{decl.id}: unknown error codes {unknown}")
    if not summary_text(fn):
        raise CapabilityDeclarationError(f"{decl.id}: the function has no docstring summary")
    if not decl.example:
        raise CapabilityDeclarationError(f"{decl.id}: needs an example")
    gating = any(p.kind in GATING_KINDS for p in params)
    if gating != bool(decl.gate):
        raise CapabilityDeclarationError(
            f"{decl.id}: gated iff it reads user text from files or writes files"
        )
    return Capability(
        id=decl.id,
        engine=decl.id.split(".")[1],
        function=f"{fn.__module__}.{fn.__qualname__}",
        summary=summary_text(fn),
        params=params,
        hidden=dict(decl.hidden),
        output_type=decl.output_type,
        output_schema=decl.output_schema,
        output_version=decl.output_version,
        output_pointer=decl.output_pointer,
        limits={k: dict(v) for k, v in decl.limits.items()},
        codes=decl.codes,
        errors=decl.errors,
        side_effects=decl.side_effects,
        gated=bool(decl.gate),
        gate_reason=decl.gate,
        privacy=decl.privacy,
        preconditions=decl.preconditions,
        example=dict(decl.example),
        extra=decl.extra,
        param_extras={k: dict(v) for k, v in decl.param_extras.items()},
        bound_to=decl.bound[0] if decl.bound else "",
        call=fn,
    )


@lru_cache(maxsize=1)
def build_capabilities() -> tuple[Capability, ...]:
    """Every capability, sorted by id. ``CapabilityDeclarationError`` on a defect."""
    caps = sorted((_build(d) for d in _declarations()), key=lambda c: c.id)
    ids = [c.id for c in caps]
    if len(set(ids)) != len(ids):
        raise CapabilityDeclarationError("duplicate capability ids")
    return tuple(caps)
