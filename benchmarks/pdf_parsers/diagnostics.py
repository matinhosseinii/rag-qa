from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from benchmarks.pdf_parsers.evaluation import ARABIC_PRESENTATION_RANGES


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _in_ranges(character: str, ranges: tuple[tuple[int, int], ...]) -> bool:
    codepoint = ord(character)
    return any(start <= codepoint <= end for start, end in ranges)


def _paragraph_count(text: str) -> int:
    return sum(bool(part.strip()) for part in re.split(r"\n\s*\n", text))


def unicode_diagnostics(text: str) -> dict[str, Any]:
    """Return evidence-oriented Unicode signals without changing *text*."""

    marks: list[dict[str, Any]] = []
    valid_hamza_carriers = set("اأإآوؤيىیئهۀةە")
    for index, character in enumerate(text):
        if not unicodedata.category(character).startswith("M"):
            continue
        previous = text[index - 1] if index else ""
        next_character = text[index + 1] if index + 1 < len(text) else ""
        previous_normalized = unicodedata.normalize("NFKC", previous)
        detached = not previous or previous.isspace() or unicodedata.category(
            previous
        ).startswith(("P", "Z"))
        unexpected_hamza_carrier = character == "\u0654" and (
            not previous_normalized
            or previous_normalized[-1] not in valid_hamza_carriers
        )
        marks.append(
            {
                "index": index,
                "character": character,
                "codepoint": f"U+{ord(character):04X}",
                "name": unicodedata.name(character, "UNKNOWN"),
                "previous_character": previous or None,
                "next_character": next_character or None,
                "detached": detached,
                "unexpected_hamza_carrier": unexpected_hamza_carrier,
                "context": text[max(0, index - 8) : index + 9],
            }
        )

    digit_lines = [
        line for line in text.splitlines() if any(character.isdigit() for character in line)
    ]
    return {
        "sha256": _sha256(text),
        "character_count": len(text),
        "paragraph_count": _paragraph_count(text),
        "presentation_form_count": sum(
            _in_ranges(character, ARABIC_PRESENTATION_RANGES) for character in text
        ),
        "combining_marks": marks,
        "suspicious_combining_mark_count": sum(
            mark["detached"] or mark["unexpected_hamza_carrier"] for mark in marks
        ),
        "lines_containing_digits": digit_lines,
        "zwnj_count": text.count("\u200c"),
    }


def nfkc_diagnostic(text: str) -> tuple[str, dict[str, Any]]:
    """Create a separately labelled NFKC view; never replace extracted evidence."""

    normalized = unicodedata.normalize("NFKC", text)
    return normalized, {
        "transformation": "Unicode NFKC only",
        "changed": normalized != text,
        "input": unicode_diagnostics(text),
        "output": unicode_diagnostics(normalized),
        "bidi_reordering_performed": False,
        "warning": (
            "NFKC is a compatibility normalization, not an RTL reading-order fix. "
            "The normalized text is diagnostic output and must not replace raw extraction."
        ),
    }


def compare_docling_structure(
    docling: dict[str, Any], pymupdf: dict[str, Any]
) -> dict[str, Any]:
    docling_blocks = [
        block["text"]
        for page in docling.get("pages", [])
        for block in page.get("blocks", [])
        if block.get("text", "").strip()
    ]
    pymupdf_blocks = [
        block["text"]
        for page in pymupdf.get("pages", [])
        for block in page.get("blocks", [])
        if block.get("text", "").strip()
    ]
    internal_text = "\n\n".join(docling_blocks)
    exported_text = str(docling.get("text", ""))
    return {
        "docling_internal_block_count": len(docling_blocks),
        "docling_exported_paragraph_count": _paragraph_count(exported_text),
        "docling_internal_block_join_matches_export": internal_text == exported_text,
        "docling_export_dropped_internal_boundaries": (
            len(docling_blocks) > 1
            and _paragraph_count(exported_text) < len(docling_blocks)
        ),
        "pymupdf_block_count_for_comparison": len(pymupdf_blocks),
        "note": (
            "A cross-parser block-count difference is a diagnostic signal, not proof "
            "of the rendered PDF's intended paragraph structure."
        ),
    }


def _dict_text(page: Any, *, sort: bool, raw: bool = False) -> tuple[str, list[int]]:
    mode = "rawdict" if raw else "dict"
    value = page.get_text(mode, sort=sort)
    blocks: list[str] = []
    bidi_levels: list[int] = []
    for block in value.get("blocks", []):
        if block.get("type") != 0:
            continue
        lines: list[str] = []
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            bidi_levels.extend(
                int(span["bidi"]) for span in spans if span.get("bidi") is not None
            )
            if raw:
                line_text = "".join(
                    character.get("c", "")
                    for span in spans
                    for character in span.get("chars", [])
                ).strip()
            else:
                line_text = "".join(
                    span.get("text", "") for span in spans
                ).strip()
            if line_text:
                lines.append(line_text)
        if lines:
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks), bidi_levels


def _blocks_text(page: Any, *, sort: bool) -> str:
    blocks = [
        str(block[4]).strip()
        for block in page.get_text("blocks", sort=sort)
        if len(block) > 6 and block[6] == 0 and str(block[4]).strip()
    ]
    return "\n\n".join(blocks)


def _words_text(page: Any, *, sort: bool) -> str:
    lines: list[str] = []
    current_key: tuple[int, int] | None = None
    current_block: int | None = None
    words: list[str] = []
    for word in page.get_text("words", sort=sort):
        block_number, line_number = int(word[5]), int(word[6])
        key = (block_number, line_number)
        if current_key is not None and key != current_key:
            separator = "\n\n" if block_number != current_block else "\n"
            lines.append(" ".join(words) + separator)
            words = []
        current_key = key
        current_block = block_number
        words.append(str(word[4]))
    if words:
        lines.append(" ".join(words))
    return "".join(lines).strip()


def extract_pymupdf_api_variants(path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """Extract API variants for comparison without selecting or repairing one."""

    import pymupdf

    variants: dict[str, list[str]] = {
        "text_sort_false": [],
        "text_sort_true": [],
        "blocks_sort_false": [],
        "blocks_sort_true": [],
        "dict_sort_false": [],
        "dict_sort_true": [],
        "rawdict_sort_false": [],
        "words_sort_false": [],
        "words_sort_true": [],
    }
    bidi_levels: list[int] = []
    with pymupdf.open(path) as document:
        if document.needs_pass:
            raise ValueError("Encrypted PDF requires a password")
        for page in document:
            variants["text_sort_false"].append(page.get_text("text", sort=False).strip())
            variants["text_sort_true"].append(page.get_text("text", sort=True).strip())
            variants["blocks_sort_false"].append(_blocks_text(page, sort=False))
            variants["blocks_sort_true"].append(_blocks_text(page, sort=True))
            dict_text, page_bidi = _dict_text(page, sort=False)
            variants["dict_sort_false"].append(dict_text)
            bidi_levels.extend(page_bidi)
            variants["dict_sort_true"].append(_dict_text(page, sort=True)[0])
            variants["rawdict_sort_false"].append(
                _dict_text(page, sort=False, raw=True)[0]
            )
            variants["words_sort_false"].append(_words_text(page, sort=False))
            variants["words_sort_true"].append(_words_text(page, sort=True))

    joined = {
        name: "\n\n".join(page_text for page_text in pages if page_text)
        for name, pages in variants.items()
    }
    current = joined["dict_sort_false"]
    metadata = {
        "current_benchmark_api": "dict_sort_false",
        "variant_comparison": {
            name: {
                "equals_current_benchmark_output": text == current,
                "unicode": unicode_diagnostics(text),
            }
            for name, text in joined.items()
        },
        "span_bidi_level_counts": {
            str(level): count for level, count in sorted(Counter(bidi_levels).items())
        },
        "warning": (
            "API equality and Unicode counts do not establish logical reading order. "
            "Compare every variant with the rendered PDF."
        ),
    }
    return joined, metadata


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def run_diagnostics(
    *, results_dir: Path, fixtures_dir: Path, output_dir: Path
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    output_resolved = output_dir.resolve()
    document_dirs = sorted(
        path
        for path in results_dir.iterdir()
        if path.is_dir()
        and path.resolve() != output_resolved
        and ((path / "docling").exists() or (path / "pymupdf").exists())
    )
    if not document_dirs:
        raise ValueError(f"No document result directories found in {results_dir}")

    for document_dir in document_dirs:
        docling_path = document_dir / "docling" / "structured.json"
        pymupdf_path = document_dir / "pymupdf" / "structured.json"
        if not docling_path.is_file() or not pymupdf_path.is_file():
            raise ValueError(f"Incomplete parser results in {document_dir}")
        docling = _read_json(docling_path)
        pymupdf_result = _read_json(pymupdf_path)
        source_stem = Path(str(docling["source"])).stem
        fixture = fixtures_dir / f"{source_stem}.pdf"
        if not fixture.is_file():
            raise ValueError(f"Fixture not found for {document_dir.name}: {fixture}")

        variants, variant_metadata = extract_pymupdf_api_variants(fixture)
        normalized, nfkc = nfkc_diagnostic(variants["dict_sort_false"])
        destination = output_dir / source_stem
        destination.mkdir(parents=True, exist_ok=True)
        variants_dir = destination / "pymupdf-api-variants"
        variants_dir.mkdir(exist_ok=True)
        for name, text in variants.items():
            (variants_dir / f"{name}.txt").write_text(text, encoding="utf-8")
        (destination / "pymupdf-nfkc-diagnostic.txt").write_text(
            normalized, encoding="utf-8"
        )

        record = {
            "document_id": source_stem,
            "source_fixture": str(fixture),
            "docling_structure": compare_docling_structure(docling, pymupdf_result),
            "docling_unicode": unicode_diagnostics(str(docling.get("text", ""))),
            "pymupdf_api": variant_metadata,
            "pymupdf_nfkc": nfkc,
        }
        _write_json(destination / "diagnostics.json", record)
        records.append(record)

    _write_json(output_dir / "diagnostics.json", {"documents": records})
    (output_dir / "diagnostics.md").write_text(
        render_diagnostics_report(records), encoding="utf-8"
    )
    return records


def render_diagnostics_report(records: Sequence[dict[str, Any]]) -> str:
    lines = [
        "# Persian PDF extraction diagnostics",
        "",
        "These are diagnostic signals, not automatic fidelity scores. Raw parser output "
        "is never replaced; NFKC output and PyMuPDF API variants are saved separately.",
        "",
        "| Document | Docling blocks | Export lost internal boundaries | PyMuPDF blocks | "
        "Docling suspicious marks | PyMuPDF presentation forms after NFKC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for record in records:
        structure = record["docling_structure"]
        docling_unicode = record["docling_unicode"]
        normalized = record["pymupdf_nfkc"]["output"]
        lines.append(
            f"| `{record['document_id']}` | "
            f"{structure['docling_internal_block_count']} | "
            f"{structure['docling_export_dropped_internal_boundaries']} | "
            f"{structure['pymupdf_block_count_for_comparison']} | "
            f"{docling_unicode['suspicious_combining_mark_count']} | "
            f"{normalized['presentation_form_count']} |"
        )
    lines.extend(
        [
            "",
            "Human inspection remains required for word order, punctuation, numeric "
            "identifiers, semantic combining marks, paragraph intent, and ZWNJ fidelity.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Diagnose existing Persian PDF benchmark results without re-running Docling."
    )
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--fixtures-dir", type=Path, default=Path("benchmarks/fixtures"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("benchmarks/results/diagnostics")
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        records = run_diagnostics(
            results_dir=args.results_dir.resolve(),
            fixtures_dir=args.fixtures_dir.resolve(),
            output_dir=args.output_dir.resolve(),
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Diagnostic analysis failed: {exc}") from exc
    print(f"Analyzed {len(records)} documents: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
