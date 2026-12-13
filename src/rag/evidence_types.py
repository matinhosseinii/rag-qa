"""Database-free evidence field types shared by retrieval and generation."""
from typing import Annotated, Literal
from pydantic import BeforeValidator, StringConstraints

ChunkId = Annotated[str, StringConstraints(strict=True, pattern=r"^[0-9a-f]{64}$")]


def _extraction_sources(value: object) -> list[str] | None:
    # Missing, empty, or malformed metadata is unknown, never implicitly native.
    # Reject the entire malformed field rather than exposing partial raw values.
    if not isinstance(value, (list, tuple)) or not value or not all(
        isinstance(item, str) and item in ("native", "ocr") for item in value
    ):
        return None
    return list(dict.fromkeys(value))


ExtractionSources = Annotated[
    list[Literal["native", "ocr"]] | None, BeforeValidator(_extraction_sources),
]

