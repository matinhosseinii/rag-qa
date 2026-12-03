from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from benchmarks.pdf_parsers.adapters import DoclingAdapter, PyMuPDFAdapter
from benchmarks.pdf_parsers.runner import run_benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare Docling and PyMuPDF on Persian digital PDFs."
    )
    parser.add_argument("pdfs", nargs="+", type=Path, help="Local PDF paths")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/results"),
        help="Directory for extracted text, structured JSON, and reports",
    )
    parser.add_argument(
        "--docling-artifacts",
        type=Path,
        required=True,
        help="Existing directory of pre-downloaded Docling model artifacts",
    )
    parser.add_argument(
        "--docling-timeout-seconds", type=float, default=120.0
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.docling_timeout_seconds <= 0:
        raise SystemExit("--docling-timeout-seconds must be positive")
    paths = [path.resolve() for path in args.pdfs]
    invalid = [path for path in paths if not path.is_file() or path.suffix.lower() != ".pdf"]
    if invalid:
        raise SystemExit(
            "Inputs must be existing PDF files: " + ", ".join(map(str, invalid))
        )
    artifacts = args.docling_artifacts.resolve()
    if not artifacts.is_dir():
        raise SystemExit(
            "Docling artifacts directory does not exist. Prefetch models explicitly: "
            f"{artifacts}"
        )

    results = run_benchmark(
        paths,
        args.output_dir.resolve(),
        [
            DoclingAdapter(artifacts, args.docling_timeout_seconds),
            PyMuPDFAdapter(),
        ],
    )
    errors = [result for result in results if result.status == "error"]
    if errors:
        for result in errors:
            print(
                f"ERROR {result.parser} {result.source}: "
                f"{result.error_type}: {result.error_message}"
            )
        return 1
    print(f"Benchmark report: {args.output_dir.resolve() / 'report.md'}")
    return 0
