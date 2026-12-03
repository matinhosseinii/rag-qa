from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass(slots=True)
class Block:
    page_number: int
    kind: str
    text: str
    bbox: list[float] | None = None
    level: int | None = None


@dataclass(slots=True)
class Table:
    page_number: int
    text: str
    rows: list[list[str]] = field(default_factory=list)


@dataclass(slots=True)
class Page:
    page_number: int
    text: str
    blocks: list[Block] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)


@dataclass(slots=True)
class Extraction:
    parser: str
    status: Literal["success", "error"]
    source: str
    duration_seconds: float
    text: str = ""
    pages: list[Page] = field(default_factory=list)
    error_type: str | None = None
    error_message: str | None = None
    parser_version: str | None = None
    unprovenanced_block_count: int = 0
    metrics: dict[str, int | float | bool | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
