from __future__ import annotations

import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
from typing import Protocol

from benchmarks.pdf_parsers.models import Block, Extraction, Page, Table


class ParserAdapter(Protocol):
    name: str

    def extract(self, path: Path) -> Extraction: ...


def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


class PyMuPDFAdapter:
    name = "pymupdf"

    def extract(self, path: Path) -> Extraction:
        started = perf_counter()
        try:
            import pymupdf

            pages: list[Page] = []
            with pymupdf.open(path) as document:
                if document.needs_pass:
                    raise ValueError("Encrypted PDF requires a password")
                for index, pdf_page in enumerate(document):
                    page_number = index + 1
                    raw = pdf_page.get_text("dict", sort=False)
                    blocks: list[Block] = []
                    page_parts: list[str] = []
                    for raw_block in raw.get("blocks", []):
                        if raw_block.get("type") != 0:
                            continue
                        lines: list[str] = []
                        for line in raw_block.get("lines", []):
                            line_text = "".join(
                                span.get("text", "") for span in line.get("spans", [])
                            ).strip()
                            if line_text:
                                lines.append(line_text)
                        text = "\n".join(lines).strip()
                        if not text:
                            continue
                        page_parts.append(text)
                        blocks.append(
                            Block(
                                page_number=page_number,
                                kind="text",
                                text=text,
                                bbox=[float(value) for value in raw_block.get("bbox", [])]
                                or None,
                            )
                        )

                    tables: list[Table] = []
                    try:
                        found_tables = pdf_page.find_tables()
                        for found in found_tables.tables:
                            rows = [
                                ["" if cell is None else str(cell) for cell in row]
                                for row in found.extract()
                            ]
                            table_text = "\n".join(" | ".join(row) for row in rows)
                            tables.append(
                                Table(
                                    page_number=page_number,
                                    text=table_text,
                                    rows=rows,
                                )
                            )
                    except Exception as exc:
                        raise RuntimeError(
                            f"PyMuPDF table extraction failed on page {page_number}: {exc}"
                        ) from exc

                    pages.append(
                        Page(
                            page_number=page_number,
                            text="\n\n".join(page_parts),
                            blocks=blocks,
                            tables=tables,
                        )
                    )
            text = "\n\n".join(page.text for page in pages if page.text)
            if not text.strip():
                raise ValueError("PDF has no extractable digital text")
            return Extraction(
                parser=self.name,
                status="success",
                source=str(path),
                duration_seconds=perf_counter() - started,
                text=text,
                pages=pages,
                parser_version=_package_version("PyMuPDF"),
            )
        except Exception as exc:
            return Extraction(
                parser=self.name,
                status="error",
                source=str(path),
                duration_seconds=perf_counter() - started,
                error_type=type(exc).__name__,
                error_message=str(exc),
                parser_version=_package_version("PyMuPDF"),
            )


class DoclingAdapter:
    name = "docling"

    def __init__(self, artifacts_path: Path, document_timeout: float) -> None:
        if not artifacts_path.is_dir():
            raise ValueError("Docling artifacts path must be an existing directory")
        self.artifacts_path = artifacts_path
        self.document_timeout = document_timeout

    def extract(self, path: Path) -> Extraction:
        started = perf_counter()
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            from docling.datamodel.base_models import ConversionStatus, InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption

            options = PdfPipelineOptions(
                artifacts_path=self.artifacts_path,
                do_ocr=False,
                do_table_structure=True,
                document_timeout=self.document_timeout,
                enable_remote_services=False,
                allow_external_plugins=False,
            )
            converter = DocumentConverter(
                allowed_formats=[InputFormat.PDF],
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=options)
                },
            )
            result = converter.convert(path, raises_on_error=False)
            if result.status != ConversionStatus.SUCCESS or result.errors:
                details = "; ".join(str(error) for error in result.errors)
                raise RuntimeError(
                    f"Docling conversion status is {result.status}: {details}"
                )

            document = result.document
            page_map: dict[int, Page] = {
                int(page_number): Page(page_number=int(page_number), text="")
                for page_number in document.pages
            }
            unprovenanced_block_count = 0
            for item, level in document.iterate_items():
                label = str(getattr(item, "label", "unknown")).split(".")[-1].lower()
                provenance = getattr(item, "prov", None) or []
                page_numbers = sorted(
                    {int(prov.page_no) for prov in provenance if prov.page_no is not None}
                )
                if not page_numbers:
                    if str(getattr(item, "text", "")).strip():
                        unprovenanced_block_count += 1
                    continue
                page_number = page_numbers[0]
                page = page_map.setdefault(
                    page_number, Page(page_number=page_number, text="")
                )
                if label == "table":
                    try:
                        markdown = item.export_to_markdown(doc=document)
                    except Exception as exc:
                        raise RuntimeError(
                            f"Docling table export failed on page {page_number}: {exc}"
                        ) from exc
                    page.tables.append(Table(page_number=page_number, text=markdown))
                    continue
                text = str(getattr(item, "text", "")).strip()
                if text:
                    page.blocks.append(
                        Block(
                            page_number=page_number,
                            kind=label,
                            text=text,
                            level=int(level) if level is not None else None,
                        )
                    )

            for page in page_map.values():
                page.text = "\n\n".join(block.text for block in page.blocks)
            pages = [page_map[number] for number in sorted(page_map)]
            text = document.export_to_markdown()
            if not text.strip():
                raise ValueError("Docling produced no extractable digital text")
            return Extraction(
                parser=self.name,
                status="success",
                source=str(path),
                duration_seconds=perf_counter() - started,
                text=text,
                pages=pages,
                parser_version=_package_version("docling"),
                unprovenanced_block_count=unprovenanced_block_count,
            )
        except Exception as exc:
            return Extraction(
                parser=self.name,
                status="error",
                source=str(path),
                duration_seconds=perf_counter() - started,
                error_type=type(exc).__name__,
                error_message=str(exc),
                parser_version=_package_version("docling"),
            )
