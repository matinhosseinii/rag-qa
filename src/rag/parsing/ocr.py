"""Optional local OCR contract; no downloads or network provisioning.

Providers receive only a bounded RGB raster, never a PDF page. The parser owns
deadlines and process cleanup. Providers must not detach engine subprocesses.
"""
from typing import Protocol
from dataclasses import dataclass
from pathlib import Path
from rag.parsing.exceptions import ParsingError


class OCRUnavailable(ParsingError):
    def __init__(self):
        super().__init__("ocr_not_provisioned", "Local OCR adapter is not provisioned")


class OCRTimeoutError(ParsingError):
    def __init__(self):
        super().__init__("ocr_timeout", "OCR page exceeded its wall-clock limit")


class OCRFailedError(ParsingError):
    def __init__(self):
        super().__init__("ocr_failed", "OCR page extraction failed")


@dataclass(frozen=True, slots=True)
class OCRImage:
    width: int
    height: int
    samples: bytes


class OCRProvider(Protocol):
    def extract(self, image: OCRImage, *, languages: tuple[str, ...], timeout_seconds: float,
                max_pixels: int) -> str: ...


def create_provider(name: str, *, model_dir: Path | None = None,
                    cpu_threads: int = 1) -> OCRProvider:
    if name == "bina":
        from rag.parsing.bina import BinaOCRProvider

        return BinaOCRProvider(model_dir=model_dir, cpu_threads=cpu_threads)
    # Both 'none' and unknown names fail explicitly; no hidden provider fallback.
    raise OCRUnavailable()
