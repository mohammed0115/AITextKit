"""AITextKit: general-purpose text intelligence, Arabic first.

Modules:

* ``aitextkit.loader``: safe loading (encoding detection with a reported Windows-1256
  fallback, limits, tables without code execution);
* ``aitextkit.normalize``: Arabic-first normalisation, every step switchable and counted;
* ``aitextkit.entities``: URLs, e-mail addresses, phone numbers, mentions, hashtags,
  emoji: counts and masking (values never reported);
* ``aitextkit.tokenize``: a small Arabic-aware tokenizer;
* ``aitextkit.names``: Arabic person-name normalisation, similarity and duplicate
  candidates (ids and scores, for a person to review);
* ``aitextkit.phones``: mobile phone validation and E.164 normalisation per country;
* ``aitextkit.profile``: one text's lengths, script mix, language and dialect hints;
* ``aitextkit.dataset``: index -> QA -> records with column roles;
* ``aitextkit.guidance``: the plain-language block of every result and its wording table;
* ``aitextkit.capabilities``: the machine-readable registry for agents and tools.

No model, no network, no download. Heuristic hints (language, dialect) say so in every
result.
"""

from __future__ import annotations

from ._version import __version__
from .dataset import build_records, check_texts, index_texts, read_records
from .entities import (
    ENTITY_KINDS,
    PII_KINDS,
    EntityReport,
    MaskedText,
    detect_entities,
    mask_entities,
)
from .errors import (
    ERROR_CODES,
    AITextKitError,
    ApprovalRequiredError,
    EncodingDetectionError,
    InvalidParameterError,
    MalformedInputError,
    ResourceLimitError,
    TextLoadError,
    TextTooLargeError,
    UnsupportedFormatError,
)
from .glossary import GlossaryEntry, GlossaryHit, explain_words, sudanese_glossary
from .guidance import Guidance
from .loader import LoadedText, LoadLimits, TextTable, decode_bytes, load_table, load_text
from .names import (
    NAME_RULES_VERSION,
    NameDuplicates,
    find_name_duplicates,
    name_key,
    name_parts,
    name_similarity,
    normalize_name,
)
from .normalize import MATCHING, NormalizedText, NormalizeOptions, normalize_text
from .phones import PHONE_RULES, PhoneResult, normalize_phone
from .profile import TextProfile, profile_text
from .tokenize import tokenize, words

__all__ = [
    "ENTITY_KINDS",
    "ERROR_CODES",
    "MATCHING",
    "NAME_RULES_VERSION",
    "PHONE_RULES",
    "PII_KINDS",
    "AITextKitError",
    "ApprovalRequiredError",
    "EncodingDetectionError",
    "EntityReport",
    "GlossaryEntry",
    "GlossaryHit",
    "Guidance",
    "InvalidParameterError",
    "LoadLimits",
    "LoadedText",
    "MalformedInputError",
    "MaskedText",
    "NameDuplicates",
    "NormalizeOptions",
    "NormalizedText",
    "PhoneResult",
    "ResourceLimitError",
    "TextLoadError",
    "TextProfile",
    "TextTable",
    "TextTooLargeError",
    "UnsupportedFormatError",
    "__version__",
    "build_records",
    "check_texts",
    "decode_bytes",
    "detect_entities",
    "explain_words",
    "find_name_duplicates",
    "index_texts",
    "load_table",
    "load_text",
    "mask_entities",
    "name_key",
    "name_parts",
    "name_similarity",
    "normalize_name",
    "normalize_phone",
    "normalize_text",
    "profile_text",
    "read_records",
    "sudanese_glossary",
    "tokenize",
    "words",
]
