from __future__ import annotations

CLEANUP_FAILURE_CODES = frozenset({
    "ocr_cleanup_failed", "ocr_cleanup_unconfirmed", "pdf_cleanup_failed",
})


class ParsingError(ValueError):
    """Safe parser failure that never includes document content."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.cleanup_failures: tuple[str, ...] = ()

    def record_cleanup_failure(self, code: str) -> None:
        """Attach fixed, content-free diagnostics without replacing this error."""
        if code not in CLEANUP_FAILURE_CODES:
            raise ValueError("Unknown parser cleanup failure code")
        self.cleanup_failures = tuple(dict.fromkeys((*self.cleanup_failures, code)))


class EmptyDocumentError(ParsingError):
    def __init__(self) -> None:
        super().__init__("empty_document", "Document contains no extractable text")


class MalformedDocumentError(ParsingError):
    def __init__(self, message: str = "Document is malformed or unsupported") -> None:
        super().__init__("malformed_document", message)


class EncryptedDocumentError(ParsingError):
    def __init__(self) -> None:
        super().__init__("encrypted_document", "Encrypted PDFs are not supported")


class OversizedDocumentError(ParsingError):
    def __init__(self, limit_name: str) -> None:
        super().__init__(
            "oversized_document",
            f"Document exceeds configured {limit_name} limit",
        )


class ParsingTimeoutError(ParsingError):
    def __init__(self) -> None:
        super().__init__("parsing_timeout", "PDF parsing exceeded its wall-clock limit")


class ParserProcessError(ParsingError):
    def __init__(self, message: str = "PDF parser subprocess failed") -> None:
        super().__init__("parser_process_failed", message)


class ParserResourceLimitError(ParsingError):
    def __init__(self) -> None:
        super().__init__(
            "parser_resource_limit_unavailable",
            "PDF parser memory isolation is unavailable on this platform",
        )


class ParserMemoryLimitError(ParsingError):
    def __init__(self) -> None:
        super().__init__(
            "parser_memory_limit_exceeded",
            "PDF parser exceeded its memory limit",
        )
