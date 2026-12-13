from __future__ import annotations

from typing import Self

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator ,model_validator


class ParsingSettings(BaseModel):
    """Validated parsing limits supplied by the central application settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ocr_enabled: bool = False
    ocr_provider: str = "none"
    ocr_bina_model_dir: Path | None = Field(default=None, repr=False)
    ocr_cpu_threads: int = Field(default=1, ge=1, le=8)
    ocr_languages: tuple[str, ...] = ("fas", "eng")
    ocr_timeout_seconds: float = Field(default=10, gt=0, le=60)
    ocr_memory_limit_bytes: int = Field(default=1024 * 1024 * 1024, ge=64 * 1024 * 1024)
    ocr_max_pages: int = Field(default=5, ge=1, le=100)
    ocr_max_pixels: int = Field(default=4_000_000, ge=1, le=20_000_000)
    quality_min_alnum: int = Field(default=16, ge=1)
    pdf_max_bytes: int = Field(default=25 * 1024 * 1024, ge=1)
    pdf_max_pages: int = Field(default=500, ge=1)
    pdf_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    pdf_memory_limit_bytes: int = Field(default=1024 * 1024 * 1024, ge=64 * 1024 * 1024)
    pdf_max_serialized_result_bytes: int = Field(
        default=64 * 1024 * 1024, ge=1024
    )
    extracted_text_max_chars: int = Field(default=5_000_000, ge=1)
    markdown_max_chars: int = Field(default=5_000_000, ge=1)
    markdown_max_ast_tokens: int = Field(default=100_000, ge=1)
    markdown_max_nesting_depth: int = Field(default=32, ge=1, le=256)
    parsed_max_blocks: int = Field(default=20_000, ge=1)
    chunk_max_tokens: int = Field(default=512, ge=16)
    chunk_overlap_tokens: int = Field(default=64, ge=0)
    chunk_max_chunks: int = Field(default=20_000, ge=1)

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> Self:
        if self.chunk_overlap_tokens >= self.chunk_max_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_max_tokens")
        return self


    @field_validator("ocr_bina_model_dir")
    @classmethod
    def validate_model_dir(cls, value: Path | None) -> Path | None:
        if value is not None and not value.is_absolute():
            raise ValueError("Bina model directory must be absolute")
        return value