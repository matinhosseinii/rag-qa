"""Manual opt-in smoke test; never provisions source, weights or runtimes."""
import os
from pathlib import Path
from uuid import UUID

import pytest

from rag.parsing.config import ParsingSettings
from rag.parsing.pdf import PyMuPDFParser


@pytest.mark.bina
def test_locally_provisioned_bina_scanned_pdf():
    model_dir = os.environ.get('RAG_TEST_BINA_MODEL_DIR')
    scan = os.environ.get('RAG_TEST_BINA_SCAN_PDF')
    if not model_dir or not scan:
        pytest.skip('Set both RAG_TEST_BINA_MODEL_DIR and RAG_TEST_BINA_SCAN_PDF to opt in')
    # Keep the actual parsing defaults unless the developer explicitly supplies
    # measured resource budgets. Do not silently grant larger limits for tests.
    overrides = {}
    for name in ('ocr_timeout_seconds', 'ocr_memory_limit_bytes', 'ocr_max_pixels',
                 'ocr_max_pages', 'ocr_cpu_threads', 'pdf_timeout_seconds'):
        value = os.environ.get('RAG_PARSING_' + name.upper())
        if value is not None:
            overrides[name] = value
    settings = ParsingSettings(ocr_enabled=True, ocr_provider='bina',
        ocr_bina_model_dir=Path(model_dir), **overrides)
    parsed = PyMuPDFParser(settings).parse(UUID(int=73), Path(scan).read_bytes(),
                                          source_version='manual-bina-smoke')
    assert any(page.selected_source == 'ocr' for page in parsed.pages)
    assert any(block.extraction_source == 'ocr' and block.text.strip() for block in parsed.blocks)
