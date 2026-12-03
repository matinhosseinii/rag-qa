from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

from benchmarks.pdf_parsers.adapters import ParserAdapter
from benchmarks.pdf_parsers.evaluation import HUMAN_INSPECTION_ITEMS, automatic_metrics
from benchmarks.pdf_parsers.models import Extraction


def _document_key(path: Path) -> str:
    digest = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:8]
    safe_stem = "".join(character if character.isalnum() else "-" for character in path.stem)
    return f"{safe_stem.strip('-') or 'document'}-{digest}"


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def run_benchmark(
    pdf_paths: Sequence[Path],
    output_dir: Path,
    adapters: Iterable[ParserAdapter],
) -> list[Extraction]:
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[Extraction] = []
    for pdf_path in pdf_paths:
        document_dir = output_dir / _document_key(pdf_path)
        document_dir.mkdir(parents=True, exist_ok=True)
        for adapter in adapters:
            extraction = adapter.extract(pdf_path)
            if extraction.status == "success":
                extraction.metrics = automatic_metrics(extraction)
            parser_dir = document_dir / adapter.name
            parser_dir.mkdir(parents=True, exist_ok=True)
            (parser_dir / "extracted.txt").write_text(
                extraction.text, encoding="utf-8"
            )
            _write_json(parser_dir / "structured.json", extraction.to_dict())
            results.append(extraction)

    _write_json(output_dir / "report.json", _report_data(results))
    (output_dir / "report.md").write_text(
        render_markdown_report(results), encoding="utf-8"
    )
    return results


def _report_data(results: Sequence[Extraction]) -> dict[str, object]:
    documents: dict[str, dict[str, object]] = {}
    for result in results:
        document = documents.setdefault(result.source, {"parsers": {}})
        parsers = document["parsers"]
        assert isinstance(parsers, dict)
        parsers[result.parser] = {
            "status": result.status,
            "duration_seconds": round(result.duration_seconds, 4),
            "parser_version": result.parser_version,
            "metrics": result.metrics,
            "error_type": result.error_type,
            "error_message": result.error_message,
        }
    return {
        "documents": documents,
        "automatic_measurements_note": (
            "Counts and structural coverage are automatic signals, not correctness scores."
        ),
        "human_inspection_required": list(HUMAN_INSPECTION_ITEMS),
    }


def render_markdown_report(results: Sequence[Extraction]) -> str:
    grouped: dict[str, list[Extraction]] = {}
    for result in results:
        grouped.setdefault(result.source, []).append(result)

    lines = [
        "# Persian PDF parser comparison",
        "",
        "Automatic measurements below are diagnostic counts, not extraction-quality scores.",
        "Reading order, semantic structure, and fidelity require human inspection.",
        "",
    ]
    for source, document_results in grouped.items():
        lines.extend(
            [
                f"## `{source}`",
                "",
                "| Parser | Status | Characters | ZWNJ | Mixed RTL/LTR lines | Headings | Paragraphs | Tables | Page provenance |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for result in document_results:
            metrics = result.metrics
            lines.append(
                "| "
                + " | ".join(
                    str(value)
                    for value in (
                        result.parser,
                        result.status,
                        metrics.get("character_count", "—"),
                        metrics.get("zwnj_count", "—"),
                        metrics.get("mixed_rtl_ltr_line_count", "—"),
                        metrics.get("heading_block_count", "—"),
                        metrics.get("paragraph_block_count", "—"),
                        metrics.get("table_count", "—"),
                        metrics.get("page_provenance_coverage", "—"),
                    )
                )
                + " |"
            )
        lines.append("")
        for result in document_results:
            lines.append(
                f"- `{result.parser}` {result.parser_version or 'unknown'}, "
                f"{result.duration_seconds:.3f}s"
            )
            if result.status == "error":
                lines.append(
                    f"  - Error: `{result.error_type or 'unknown'}` — {result.error_message or ''}"
                )
        lines.extend(["### Human inspection checklist", ""])
        lines.extend(f"- [ ] {item}" for item in HUMAN_INSPECTION_ITEMS)
        lines.append("")
    return "\n".join(lines)
