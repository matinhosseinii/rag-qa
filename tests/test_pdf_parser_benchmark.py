import json
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest

from benchmarks.pdf_parsers.adapters import DoclingAdapter
from benchmarks.pdf_parsers.diagnostics import (
    compare_docling_structure,
    nfkc_diagnostic,
    unicode_diagnostics,
)
from benchmarks.pdf_parsers.evaluation import automatic_metrics
from benchmarks.pdf_parsers.export_mock_kb_fixtures import export_pdf_fixtures
from benchmarks.pdf_parsers.models import Block, Extraction, Page, Table
from benchmarks.pdf_parsers.runner import run_benchmark
from rag.mock_kb.models import AttachmentMetadata

ATTACHMENT_ID = UUID("33333333-3333-4333-8333-333333333333")
OTHER_ATTACHMENT_ID = UUID("44444444-4444-4444-8444-444444444444")


def attachment(attachment_id: UUID, content_type: str) -> AttachmentMetadata:
    return AttachmentMetadata.model_validate(
        {
            "type": "attachment",
            "id": str(attachment_id),
            "page_id": "11111111-1111-4111-8111-111111111111",
            "filename": "confidential-name.pdf",
            "content_type": content_type,
            "size_bytes": 12,
            "uploaded_by": "22222222-2222-4222-8222-222222222222",
            "created_at": "2026-12-03T10:00:00Z",
            "deleted_at": None,
        }
    )


class FakeFixtureClient:
    def __init__(self, pages: list[list[object]], content: bytes = b"%PDF-test") -> None:
        self.pages = pages
        self.content = content
        self.requested_ids: list[UUID] = []
        self.limit: int | None = None

    async def iter_document_pages(self, *, cursor=None, limit: int = 100):
        self.limit = limit
        for items in self.pages:
            yield SimpleNamespace(items=items)

    async def get_document_content(self, document):
        self.requested_ids.append(document.id)
        return self.content


class FakeAdapter:
    def __init__(self, name: str, extraction: Extraction) -> None:
        self.name = name
        self.extraction = extraction

    def extract(self, path: Path) -> Extraction:
        self.extraction.source = str(path)
        return self.extraction


def successful_extraction(parser: str, source: str = "fixture.pdf") -> Extraction:
    text = "# عنوان\n\nاین یک متن فارسی با نیم\u200cفاصله و API v2 است."
    return Extraction(
        parser=parser,
        status="success",
        source=source,
        duration_seconds=0.1,
        text=text,
        pages=[
            Page(
                page_number=1,
                text=text,
                blocks=[
                    Block(page_number=1, kind="heading", text="عنوان"),
                    Block(page_number=1, kind="paragraph", text=text),
                ],
                tables=[
                    Table(
                        page_number=1,
                        text="ستون | value",
                        rows=[["ستون", "value"]],
                    )
                ],
            )
        ],
        parser_version="test",
    )


def test_automatic_metrics_are_signals_not_quality_scores() -> None:
    extraction = successful_extraction("fake")

    metrics = automatic_metrics(extraction)

    assert metrics["zwnj_count"] == 1
    assert metrics["mixed_rtl_ltr_line_count"] == 1
    assert metrics["heading_block_count"] == 1
    assert metrics["paragraph_block_count"] == 1
    assert metrics["table_count"] == 1
    assert metrics["page_provenance_coverage"] == 1.0
    assert metrics["near_empty"] is False


def test_benchmark_writes_separate_parser_outputs_and_report(tmp_path: Path) -> None:
    pdf = tmp_path / "persian fixture.pdf"
    pdf.write_bytes(b"%PDF-test-placeholder")
    output = tmp_path / "results"

    results = run_benchmark(
        [pdf],
        output,
        [
            FakeAdapter("docling", successful_extraction("docling")),
            FakeAdapter("pymupdf", successful_extraction("pymupdf")),
        ],
    )

    document_dirs = [path for path in output.iterdir() if path.is_dir()]
    assert len(document_dirs) == 1
    document_dir = document_dirs[0]
    for parser in ("docling", "pymupdf"):
        assert (document_dir / parser / "extracted.txt").is_file()
        structured = json.loads(
            (document_dir / parser / "structured.json").read_text(encoding="utf-8")
        )
        assert structured["status"] == "success"
        assert structured["pages"][0]["page_number"] == 1
    report = (output / "report.md").read_text(encoding="utf-8")
    assert "Automatic measurements" in report
    assert "Human inspection checklist" in report
    assert "- [ ]" in report
    assert len(results) == 2


def test_parser_failure_is_recorded_and_not_scored_as_success(tmp_path: Path) -> None:
    pdf = tmp_path / "broken.pdf"
    pdf.write_bytes(b"not-a-pdf")
    failure = Extraction(
        parser="docling",
        status="error",
        source=str(pdf),
        duration_seconds=0.2,
        error_type="RuntimeError",
        error_message="conversion failed",
    )

    results = run_benchmark(
        [pdf], tmp_path / "results", [FakeAdapter("docling", failure)]
    )

    assert results[0].status == "error"
    assert results[0].metrics == {}
    report_data = json.loads(
        (tmp_path / "results" / "report.json").read_text(encoding="utf-8")
    )
    parser_result = report_data["documents"][str(pdf)]["parsers"]["docling"]
    assert parser_result["status"] == "error"
    assert parser_result["error_message"] == "conversion failed"


def test_suspicious_unicode_is_counted_for_human_review() -> None:
    extraction = successful_extraction("fake")
    extraction.text += "\ufffd \ufb8e"

    metrics = automatic_metrics(extraction)

    assert metrics["replacement_character_count"] == 1
    assert metrics["arabic_presentation_form_count"] == 1


def test_nfkc_diagnostic_normalizes_forms_without_claiming_rtl_repair() -> None:
    raw = ".۷۱-ﺳﭙﻬﺮ"

    normalized, diagnostic = nfkc_diagnostic(raw)

    assert normalized == ".۷۱-سپهر"
    assert normalized.startswith(".۷۱-")
    assert diagnostic["changed"] is True
    assert diagnostic["input"]["presentation_form_count"] == 4
    assert diagnostic["output"]["presentation_form_count"] == 0
    assert diagnostic["bidi_reordering_performed"] is False


def test_unicode_diagnostics_preserve_and_flag_suspicious_combining_marks() -> None:
    text = "متن ٔه و شناسٔه"

    diagnostic = unicode_diagnostics(text)

    assert diagnostic["character_count"] == len(text)
    assert diagnostic["suspicious_combining_mark_count"] == 2
    assert diagnostic["combining_marks"][0]["detached"] is True
    assert diagnostic["combining_marks"][1]["unexpected_hamza_carrier"] is True
    assert diagnostic["sha256"]


def test_docling_structure_comparison_distinguishes_internal_from_export_loss() -> None:
    docling = {
        "text": "عنوان\n\nبند دوم",
        "pages": [
            {
                "blocks": [
                    {"text": "عنوان"},
                    {"text": "بند دوم"},
                ]
            }
        ],
    }
    pymupdf = {
        "pages": [
            {
                "blocks": [
                    {"text": "عنوان"},
                    {"text": "بند دوم"},
                ]
            }
        ]
    }

    comparison = compare_docling_structure(docling, pymupdf)

    assert comparison["docling_internal_block_count"] == 2
    assert comparison["docling_internal_block_join_matches_export"] is True
    assert comparison["docling_export_dropped_internal_boundaries"] is False


def test_docling_single_internal_block_is_not_mislabeled_as_export_loss() -> None:
    docling = {
        "text": "عنوان بند دوم بند سوم بند چهارم",
        "pages": [{"blocks": [{"text": "عنوان بند دوم بند سوم بند چهارم"}]}],
    }
    pymupdf = {
        "pages": [
            {
                "blocks": [
                    {"text": "عنوان"},
                    {"text": "بند دوم"},
                    {"text": "بند سوم"},
                    {"text": "بند چهارم"},
                ]
            }
        ]
    }

    comparison = compare_docling_structure(docling, pymupdf)

    assert comparison["docling_internal_block_count"] == 1
    assert comparison["pymupdf_block_count_for_comparison"] == 4
    assert comparison["docling_export_dropped_internal_boundaries"] is False


def test_docling_requires_preexisting_local_artifacts(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="artifacts"):
        DoclingAdapter(tmp_path / "missing-models", document_timeout=120)


@pytest.mark.anyio
async def test_fixture_export_paginates_filters_and_uses_uuid_filename(
    tmp_path: Path,
) -> None:
    pdf = attachment(ATTACHMENT_ID, "application/pdf; charset=binary")
    not_pdf = attachment(OTHER_ATTACHMENT_ID, "text/plain")
    client = FakeFixtureClient([[pdf, not_pdf], [pdf]])

    summary = await export_pdf_fixtures(client, output_dir=tmp_path, limit=17)

    assert summary.downloaded == 1
    assert summary.skipped_duplicate == 1
    assert client.limit == 17
    assert client.requested_ids == [ATTACHMENT_ID]
    assert (tmp_path / f"{ATTACHMENT_ID}.pdf").read_bytes() == b"%PDF-test"
    assert not (tmp_path / f"{OTHER_ATTACHMENT_ID}.pdf").exists()


@pytest.mark.anyio
async def test_fixture_export_does_not_overwrite_without_opt_in(
    tmp_path: Path,
) -> None:
    destination = tmp_path / f"{ATTACHMENT_ID}.pdf"
    destination.write_bytes(b"existing")
    client = FakeFixtureClient([[attachment(ATTACHMENT_ID, "application/pdf")]])

    summary = await export_pdf_fixtures(client, output_dir=tmp_path)

    assert summary.skipped_existing == 1
    assert summary.downloaded == 0
    assert client.requested_ids == []
    assert destination.read_bytes() == b"existing"


@pytest.mark.anyio
async def test_fixture_export_overwrites_only_when_requested(tmp_path: Path) -> None:
    destination = tmp_path / f"{ATTACHMENT_ID}.pdf"
    destination.write_bytes(b"existing")
    client = FakeFixtureClient(
        [[attachment(ATTACHMENT_ID, "application/pdf")]], content=b"%PDF-new"
    )

    summary = await export_pdf_fixtures(
        client, output_dir=tmp_path, overwrite=True
    )

    assert summary.downloaded == 1
    assert destination.read_bytes() == b"%PDF-new"
