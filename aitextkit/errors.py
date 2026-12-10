"""Library exceptions. Every error AITextKit raises on purpose derives from ``AITextKitError``.

Every class carries a stable class-level ``code`` (``<group>.<condition>``), registered in
``ERROR_CODES``. Limit violations derive from ``ResourceLimitError`` and carry the same four
fields everywhere: ``limit_name``, ``limit_value``, ``observed_value`` and ``unit``. Errors
survive a pickle round-trip, fields included. Messages never contain the text being read.
"""

from __future__ import annotations

from typing import Any, ClassVar

__all__ = [
    "ERROR_CODES",
    "AITextKitError",
    "ApprovalRequiredError",
    "EncodingDetectionError",
    "InvalidParameterError",
    "MalformedInputError",
    "ResourceLimitError",
    "TextLoadError",
    "TextTooLargeError",
    "UnsupportedFormatError",
]


class AITextKitError(Exception):
    """Base class of all library errors."""

    code: ClassVar[str] = "error"

    def __reduce__(self) -> tuple[Any, ...]:
        # Rebuild from the message, then restore keyword fields (process workers).
        return (self.__class__, self.args, dict(self.__dict__))


class TextLoadError(AITextKitError):
    """The input could not be read as text."""

    code: ClassVar[str] = "load.failed"


class UnsupportedFormatError(TextLoadError):
    """The file type is not on the allow-list, or the bytes look binary."""

    code: ClassVar[str] = "load.unsupported_format"


class EncodingDetectionError(TextLoadError):
    """The bytes are not valid in the requested encoding, nor in UTF-8 or the fallback."""

    code: ClassVar[str] = "load.encoding_failed"


class MalformedInputError(TextLoadError):
    """A CSV, TSV, JSON or JSON Lines file cannot be parsed as a table."""

    code: ClassVar[str] = "load.malformed"


class ResourceLimitError(AITextKitError):
    """A configured resource limit was exceeded."""

    code: ClassVar[str] = "limit.exceeded"

    def __init__(
        self,
        message: str,
        *,
        limit_name: str = "",
        limit_value: int | float | None = None,
        observed_value: int | float | None = None,
        unit: str = "",
    ) -> None:
        super().__init__(message)
        self.limit_name = limit_name
        self.limit_value = limit_value
        self.observed_value = observed_value
        self.unit = unit


class TextTooLargeError(TextLoadError, ResourceLimitError):
    """The input breaks a byte, row, column or line-length limit."""

    code: ClassVar[str] = "limit.text_too_large"


class InvalidParameterError(AITextKitError, ValueError):
    """A parameter is outside its valid range."""

    code: ClassVar[str] = "input.invalid_parameter"


class ApprovalRequiredError(AITextKitError):
    """A gated capability was called without a person's approval (``aitextkit.capabilities``):
    it reads a file or folder of user text, or writes files."""

    code: ClassVar[str] = "capability.approval_required"


#: code -> exception class, for every error the library defines.
ERROR_CODES: dict[str, type[AITextKitError]] = {
    cls.code: cls
    for cls in (
        AITextKitError,
        TextLoadError,
        UnsupportedFormatError,
        EncodingDetectionError,
        MalformedInputError,
        ResourceLimitError,
        TextTooLargeError,
        InvalidParameterError,
        ApprovalRequiredError,
    )
}
