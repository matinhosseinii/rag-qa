"""No network, models, databases or installed OCR engine required."""
from uuid import UUID
import pytest
import pymupdf
from rag.parsing.config import ParsingSettings
from rag.parsing.pdf import _parse_pdf_in_worker
from rag.parsing.chunking import StructureAwareChunker
from rag.parsing.quality import assess
from rag.parsing.unicode import normalize_extracted_text

ID = UUID(int=42)


def pdf(text=None, pages=1):
    d = pymupdf.open()
    for _ in range(pages):
        p = d.new_page()
        if text:
            p.insert_text((72, 72), text)
    data = d.tobytes()
    d.close()
    return data


@pytest.mark.parametrize('text', [
    'JWT PostgreSQL FastAPI /api/v1/users 192.168.1.23 2026-12-06 ID-17',
    'شناسهٔ مانور بازیابی: آبی-۸۸',
    'راهنمای FastAPI /api/v1 برای PostgreSQL نسخه 17',
    'شناسه همکار-۳۶ تاریخ ۱۴۰۵/۰۲/۱۰ IP 192.168.1.23',
])
def test_normalization_never_reorders_identifiers(text):
    assert normalize_extracted_text(text).text == text
    assert not any(i.severity == 'error' for i in assess(text))


def test_marks_and_presentation_forms_are_warnings_not_corruption():
    assert not any(i.severity == 'error' for i in assess('ﻣﯽ\u200cﺷﻮﺩ شناسٔه'))
    assert 'suspicious_combining_mark' in normalize_extracted_text('شناسٔه').warnings
    assert normalize_extracted_text('ﻣﯽ\u200cﺷﻮﺩ').text == 'می\u200cشود'


def test_invalid_and_nearly_empty_detection():
    assert assess('')[0].severity == 'error'
    assert assess('abc')[0].code == 'nearly_empty_page'
    assert any(i.code == 'repeated_unmapped_characters' for i in assess('x\ufffd\ufffd'))












def test_original_runbook_is_preserved_and_flagged():
    from pathlib import Path
    data = (Path(__file__).parent / 'fixtures/pdf/runbook-malformed.pdf').read_bytes()
    d = _parse_pdf_in_worker(ID, data, ParsingSettings(), 'original')
    assert any('۸۸' in b.text and 'آبی' in b.text for b in d.blocks)
    assert not any('آبی-۸۸' in b.text for b in d.blocks)
    assert 'mixed_rtl_numeric_order_unverified' in d.warnings
    assert 'suspicious_combining_mark' in d.warnings
    assert d.pages[0].native_text and d.raw_pdf_spans
    assert all(b.page_number == 1 for b in d.blocks)
    assert all(c.extraction_sources == ('native',) for c in StructureAwareChunker(ParsingSettings()).chunk(d))






def test_correct_logical_pdf_and_pages():
    from pathlib import Path
    data = (Path(__file__).parent / 'fixtures/pdf/runbook-logical.pdf').read_bytes()
    d = _parse_pdf_in_worker(ID, data, ParsingSettings(), 'logical')
    assert any('آبی-۸۸' in b.text for b in d.blocks)
    assert all(b.page_number == 1 for b in d.blocks)
    assert not any(i.severity == 'error' for p in d.pages for i in p.issues)




@pytest.mark.parametrize('value', [
    'می‌شود FastAPI JWT PostgreSQL /api/v1/users 192.168.1.23',
    'شناسه-۱۷ تاریخ ۱۴۰۵/۰۲/۱۰ English ID-63 2026-12-06',
])
def test_logical_mixed_pdf_preserved(value):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), ' ')
    xref = page.get_contents()[-1]
    original = doc.xref_stream(xref)
    replacement = pymupdf.get_pdf_str(value).encode('ascii')
    doc.update_stream(xref, b'/Span <</ActualText ' + replacement + b'>> BDC\n' + original + b'\nEMC')
    data = doc.tobytes()
    doc.close()
    d = _parse_pdf_in_worker(ID, data, ParsingSettings(), 'mixed')
    assert d.blocks[0].text == value
    assert d.blocks[0].page_number == 1
    assert d.blocks[0].raw_text == value




def test_private_use_mapping_is_only_a_warning():
    issues = assess('Custom font symbol \ue000 in a legitimate document')
    assert any(i.code == 'private_use_mapping_review' for i in issues)
    assert not any(i.severity == 'error' for i in issues)


def test_public_parser_reports_page_issues_without_bodies():
    from rag.parsing import PyMuPDFParser
    d = PyMuPDFParser(ParsingSettings()).parse(ID, pdf('short'), source_version='v1')
    assert d.pages[0].page_number == 1
    assert d.pages[0].selected_source == 'native'
    assert d.pages[0].native_text == 'short'
    assert any(i.code == 'nearly_empty_page' for i in d.pages[0].issues)
    diagnostics = d.diagnostic_metadata()
    assert 'native_text' not in diagnostics['pages'][0]
    assert 'short' not in str(diagnostics)


@pytest.mark.parametrize('fixture', ['runbook-malformed.pdf', 'runbook-logical.pdf', None])
def test_committed_baseline_text_chunks_and_ids_unchanged(fixture):
    # Execute the committed implementations in memory; never check out or edit files.
    import subprocess
    import types
    from pathlib import Path
    baseline_pdf = types.ModuleType('baseline_pdf')
    exec(subprocess.check_output(['git', 'show', 'HEAD:src/rag/parsing/pdf.py'], text=True), baseline_pdf.__dict__)
    baseline_chunks = types.ModuleType('baseline_chunks')
    import sys
    sys.modules[baseline_chunks.__name__] = baseline_chunks
    try:
        exec(subprocess.check_output(['git', 'show', 'HEAD:src/rag/parsing/chunking.py'], text=True), baseline_chunks.__dict__)
        data = (Path(__file__).parent / 'fixtures/pdf' / fixture).read_bytes() if fixture else pdf('JWT /api/v1 192.168.1.23 date 2026-12-06 ID-17', pages=2)
        settings = ParsingSettings(chunk_max_tokens=16, chunk_overlap_tokens=3)
        old = baseline_pdf._parse_pdf_in_worker(ID, data, settings, 'original')
        new = _parse_pdf_in_worker(ID, data, settings, 'original')
        assert [(b.raw_text, b.text, b.page_number, b.bbox) for b in old.blocks] == [(b.raw_text, b.text, b.page_number, b.bbox) for b in new.blocks]
        assert old.raw_pdf_spans == new.raw_pdf_spans
        before = baseline_chunks.StructureAwareChunker(settings).chunk(old)
        after = StructureAwareChunker(settings).chunk(new)
        assert [(c.chunk_id, c.text, c.page_numbers, c.block_indices, c.ordinal) for c in before] == [(c.chunk_id, c.text, c.page_numbers, c.block_indices, c.ordinal) for c in after]
    finally:
        sys.modules.pop(baseline_chunks.__name__, None)


@pytest.mark.anyio
async def test_qdrant_provenance_is_additive_and_old_hits_remain_valid():
    from unittest.mock import Mock
    from types import SimpleNamespace
    from rag.config import Settings
    from rag.qdrant import VersionedQdrantIndex
    from rag.retrieval import SearchHit
    d = _parse_pdf_in_worker(ID, pdf('short'), ParsingSettings(), '1')
    chunks = StructureAwareChunker(ParsingSettings()).chunk(d)
    settings = Settings(_env_file=None)
    client = Mock()
    client.upsert.return_value = SimpleNamespace(status='completed')
    index = VersionedQdrantIndex(client, settings)
    fingerprint = 'f' * 64
    index.collection_name = 'test_' + fingerprint
    await index.upsert_chunks(document_type='attachment', document_id=ID,
        generation_id=UUID(int=12), source_version='1', fingerprint=fingerprint,
        chunks=chunks, vectors=[[1.0] * settings.embedding_dimensions for _ in chunks])
    payload = client.upsert.call_args.kwargs['points'][0].payload
    assert payload['extraction_sources'] == ['native']
    assert 'nearly_empty_page' in payload['extraction_warnings']
    old_hit = dict(document_type='attachment', document_id=str(ID), chunk_id=chunks[0].chunk_id,
                   text=chunks[0].text, heading_path=[], page_number=1)
    assert SearchHit.model_validate(old_hit) == SearchHit.model_validate({**old_hit,
        'extraction_sources': payload['extraction_sources'], 'extraction_warnings': payload['extraction_warnings']})
