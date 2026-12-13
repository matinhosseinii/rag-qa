from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from rag.parsing.quality import QualityIssue

BlockKind = Literal[
    "heading",
    "paragraph",
    "list",
    "table",
    "code",
    "pdf_text",
]


class ParsedBlock(BaseModel):
    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=0)
    kind: BlockKind
    text: str = Field(min_length=1, repr=False)
    raw_text: str = Field(min_length=1, repr=False)
    heading_path: tuple[str, ...] = ()
    page_number: int | None = Field(default=None, ge=1)
    bbox: tuple[float, float, float, float] | None = None
    extraction_source: Literal["native", "ocr"] = "native"
    language: str | None = None
    warnings: tuple[str, ...] = ()

    def diagnostic_metadata(self) -> dict[str, object]:
        return {
            "index": self.index,
            "kind": self.kind,
            "page_number": self.page_number,
            "bbox": self.bbox,
            "warnings": self.warnings,
            "text_character_count": len(self.text),
            "raw_text_character_count": len(self.raw_text),
        }


class RawPdfSpan(BaseModel):
    model_config = ConfigDict(frozen=True)

    page_number: int = Field(ge=1)
    block_index: int = Field(ge=0)
    line_index: int = Field(ge=0)
    span_index: int = Field(ge=0)
    text: str = Field(repr=False)
    bbox: tuple[float, float, float, float] | None = None

    def diagnostic_metadata(self) -> dict[str, object]:
        return {
            "page_number": self.page_number,
            "block_index": self.block_index,
            "line_index": self.line_index,
            "span_index": self.span_index,
            "bbox": self.bbox,
            "text_character_count": len(self.text),
        }


class PageExtraction(BaseModel):
    model_config = ConfigDict(frozen=True)
    page_number: int = Field(ge=1)
    native_text: str = Field(repr=False)
    ocr_text: str | None = Field(default=None, repr=False)
    selected_source: Literal["native", "ocr"] = "native"
    issues: tuple["QualityIssue", ...] = ()


class ParsedDocument(BaseModel):
    model_config = ConfigDict(frozen=True)

    document_id: UUID
    media_type: Literal["text/markdown", "application/pdf"]
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    blocks: tuple[ParsedBlock, ...] = Field(repr=False)
    pages: tuple[PageExtraction, ...] = Field(default=(), repr=False)
    raw_pdf_spans: tuple[RawPdfSpan, ...] = Field(default=(), repr=False)
    warnings: tuple[str, ...] = ()
    source_version: str | None = None

    def diagnostic_metadata(self) -> dict[str, object]:
        return {
            "document_id": str(self.document_id),
            "media_type": self.media_type,
            "content_sha256": self.content_sha256,
            "source_version": self.source_version,
            "warnings": self.warnings,
            "block_count": len(self.blocks),
            "raw_pdf_span_count": len(self.raw_pdf_spans),
            "pages": [{"page_number": p.page_number, "selected_source": p.selected_source,
                       "issues": [i.model_dump() for i in p.issues]} for p in self.pages],
            "blocks": [block.diagnostic_metadata() for block in self.blocks],
        }


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    document_id: UUID
    ordinal: int = Field(ge=0)
    text: str = Field(min_length=1, repr=False)
    token_count: int = Field(ge=1)
    heading_path: tuple[str, ...] = ()
    page_numbers: tuple[int, ...] = ()
    block_indices: tuple[int, ...]
    block_kinds: tuple[BlockKind, ...]
    extraction_sources: tuple[Literal["native", "ocr"], ...] = ()
    warnings: tuple[str, ...] = ()

    def diagnostic_metadata(self) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": str(self.document_id),
            "ordinal": self.ordinal,
            "token_count": self.token_count,
            "page_numbers": self.page_numbers,
            "block_indices": self.block_indices,
            "block_kinds": self.block_kinds,
            "warnings": self.warnings,
            "text_character_count": len(self.text),
        }
