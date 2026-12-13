"""Bina adapter tests: synthetic source/assets and fake native runtimes only."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from uuid import UUID

import pymupdf
import pytest

from rag.parsing.bina import BinaOCRProvider, _ASSETS
from rag.parsing.config import ParsingSettings
from rag.parsing.exceptions import OversizedDocumentError
from rag.parsing.ocr import OCRFailedError, OCRImage, OCRUnavailable, create_provider

TEXT = 'شناسه آبی-۸۸ FastAPI /api/v1 192.168.1.23 + < >'
IMAGE = OCRImage(2, 1, bytes([255, 0, 0, 0, 255, 0]))


class FakeImage:
    def __init__(self, mode, size, data):
        assert mode == 'RGB'
        self.mode, self.size, self.data = mode, size, data

    def tobytes(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def _fake_modules():
    pil = ModuleType('PIL')
    pil.Image = SimpleNamespace(frombytes=FakeImage)
    cv2 = ModuleType('cv2')
    cv2.setNumThreads = lambda n: None
    ort = ModuleType('onnxruntime')
    ort.SessionOptions = SimpleNamespace
    def session(path, options, *, providers):
        assert providers == ['CPUExecutionProvider']
        assert options.intra_op_num_threads == 1
        assert Path(path).name in ('reader.onnx', 'det_main.onnx', 'det_print.onnx')
        assert Path(path).is_absolute()
        return object()
    ort.InferenceSession = session
    return {'PIL': pil, 'cv2': cv2, 'onnxruntime': ort}


@pytest.fixture
def runtime(monkeypatch):
    for name, module in _fake_modules().items():
        monkeypatch.setitem(sys.modules, name, module)
    # Avoid leaking environment changes from direct (non-child) adapter tests.
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS'):
        monkeypatch.setenv(name, '1')


def assets(tmp_path, *, output=None, init_failure=False, inference_failure=False):
    directory = tmp_path / 'bina'
    directory.mkdir()
    for name in _ASSETS:
        (directory / name).write_bytes(b'fake model data')
    (directory / 'vocab.json').write_text(json.dumps({'chars': ['ا', 'ب']}))
    (directory / 'bina_rtl.py').write_text('def flip(text, **kwargs): return text\n')
    # Mimic upstream's ROOT, sys.path insertion, absolute helper import, and API.
    # These files are test fixtures, never representations of real ONNX weights.
    source = '''
import sys
from pathlib import Path
import onnxruntime as ort
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bina_rtl import flip
try:
    import torch
except ImportError:
    torch = None
class Microscopy:
    def __init__(self, **kwargs):
        assert torch is None
        assert kwargs == dict(device='cpu', backend='onnx', reader='reader.onnx',
                             single=False, threads=1, parallel=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = kwargs['threads']
        for name in ('reader.onnx', 'det_main.onnx', 'det_print.onnx'):
            ort.InferenceSession(str(ROOT / name), options,
                                providers=['CPUExecutionProvider'])
        if INIT_FAILURE:
            raise RuntimeError('sensitive model path: ' + str(ROOT))
    def __call__(self, image):
        assert image.mode == 'RGB'
        assert len(image.tobytes()) == image.size[0] * image.size[1] * 3
        if INFERENCE_FAILURE:
            raise RuntimeError('sensitive image content')
        return OUTPUT
'''
    source = source.replace('INIT_FAILURE', repr(init_failure))
    source = source.replace('INFERENCE_FAILURE', repr(inference_failure))
    source = source.replace('OUTPUT', repr({'text': TEXT} if output is None else output))
    (directory / 'microscopy.py').write_text(source, encoding='utf-8')
    return directory


def extract(provider, image=IMAGE, **kwargs):
    return provider.extract(image, languages=('fas', 'eng'), timeout_seconds=10,
                            max_pixels=kwargs.get('max_pixels', 4_000_000))


def test_factory_is_lazy_and_selects_bina(tmp_path):
    provider = create_provider('bina', model_dir=tmp_path / 'not-provisioned')
    assert isinstance(provider, BinaOCRProvider)
    with pytest.raises(OCRUnavailable):
        extract(provider)
    for name in ('none', 'unknown'):
        with pytest.raises(OCRUnavailable):
            create_provider(name)


@pytest.mark.parametrize('path', [None, Path('relative'), Path('/nonexistent-bina-test')])
def test_missing_or_nonabsolute_directory(path):
    with pytest.raises(OCRUnavailable):
        extract(BinaOCRProvider(path))


@pytest.mark.parametrize('name', _ASSETS)
@pytest.mark.parametrize('failure', ['missing', 'pointer', 'empty'])
def test_unavailable_assets_are_rejected_before_imports(tmp_path, name, failure, monkeypatch):
    directory = assets(tmp_path)
    if failure == 'missing':
        (directory / name).unlink()
    else:
        (directory / name).write_bytes(b'' if failure == 'empty' else
            b'version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 123\n')
    import rag.parsing.bina as module
    def unexpected_load(*args):
        raise AssertionError('incomplete assets must fail before model imports')
    monkeypatch.setattr(module, '_load_microscopy', unexpected_load)
    with pytest.raises(OCRUnavailable) as caught:
        extract(BinaOCRProvider(directory))
    assert str(directory) not in str(caught.value)


def test_rgb_conversion_constructor_and_verbatim_text(tmp_path, runtime, monkeypatch):
    directory = assets(tmp_path)
    calls = []
    def frombytes(mode, size, data):
        calls.append((mode, size, data))
        return FakeImage(mode, size, data)
    monkeypatch.setattr(sys.modules['PIL'].Image, 'frombytes', frombytes)
    original_path = list(sys.path)
    original_rtl = sys.modules.get('bina_rtl')
    assert extract(BinaOCRProvider(directory)) == TEXT
    assert calls == [('RGB', (2, 1), IMAGE.samples)]
    assert sys.path == original_path
    assert sys.modules.get('bina_rtl') is original_rtl


@pytest.mark.parametrize('output', [{}, {'text': None}, {'text': 42}, ['text'], 'body'])
def test_invalid_output(tmp_path, runtime, output):
    with pytest.raises(OCRFailedError):
        extract(BinaOCRProvider(assets(tmp_path, output=output)))


@pytest.mark.parametrize('phase', ['init', 'inference'])
def test_model_failures_are_typed_and_safe(tmp_path, runtime, phase):
    directory = assets(tmp_path, init_failure=phase == 'init', inference_failure=phase == 'inference')
    with pytest.raises(OCRUnavailable if phase == 'init' else OCRFailedError) as caught:
        extract(BinaOCRProvider(directory))
    assert 'sensitive' not in str(caught.value)
    assert str(directory) not in str(caught.value)


def test_pixels_and_rgb_length_are_checked_without_model_loading():
    with pytest.raises(OversizedDocumentError):
        extract(BinaOCRProvider(), max_pixels=1)
    with pytest.raises(OCRFailedError):
        extract(BinaOCRProvider(), OCRImage(2, 1, b'short'))


def test_settings_mapping_and_absolute_path(tmp_path):
    from pydantic import ValidationError
    from rag.config import Settings
    settings = Settings.model_construct(parsing_ocr_bina_model_dir=tmp_path,
                                         parsing_ocr_cpu_threads=2)
    assert settings.parsing.ocr_bina_model_dir == tmp_path
    assert settings.parsing.ocr_cpu_threads == 2
    assert not ParsingSettings().ocr_enabled
    with pytest.raises(ValidationError):
        ParsingSettings(ocr_bina_model_dir='relative')


def _worker_with_fake_runtime(*args):
    # Spawn does not inherit parent mocks. Install fake native dependencies in
    # this child before entering the real resource-bounded OCR worker.
    sys.modules.update(_fake_modules())
    from rag.parsing.pdf import _ocr_worker
    _ocr_worker(*args)


def pdf(*pages):
    with pymupdf.open() as doc:
        for text in pages:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)
        return doc.tobytes()


def _parse_with_fake_runtime(monkeypatch, settings, data):
    # A wrapper around the PDF target installs the OCR target replacement in the
    # spawned supervisor too; parent-only monkeypatches cannot cross spawn.
    import rag.parsing.pdf as module
    monkeypatch.setattr(module, '_pdf_worker', _pdf_worker_with_fake_runtime)
    return module.PyMuPDFParser(settings).parse(UUID(int=72), data, source_version='bina-test')


def _pdf_worker_with_fake_runtime(*args):
    import rag.parsing.pdf as module
    module._ocr_worker = _worker_with_fake_runtime
    module._pdf_worker(*args)


def test_public_scanned_and_native_pages_preserve_chunks(tmp_path, monkeypatch):
    from rag.parsing.chunking import StructureAwareChunker
    settings = ParsingSettings(ocr_enabled=True, ocr_provider='bina',
        ocr_bina_model_dir=assets(tmp_path))
    parsed = _parse_with_fake_runtime(monkeypatch, settings, pdf('healthy native text', ''))
    assert [p.selected_source for p in parsed.pages] == ['native', 'ocr']
    assert parsed.pages[0].ocr_text is None
    assert parsed.pages[1].native_text == '' and parsed.pages[1].ocr_text == TEXT
    assert parsed.source_version == 'bina-test'
    chunks = StructureAwareChunker(settings).chunk(parsed)
    assert [c.extraction_sources for c in chunks] == [('native',), ('ocr',)]
    assert [c.page_numbers for c in chunks] == [(1,), (2,)]


def test_public_missing_assets_error_and_native_bypass(tmp_path):
    from rag.parsing.pdf import PyMuPDFParser
    settings = ParsingSettings(ocr_enabled=True, ocr_provider='bina',
                               ocr_bina_model_dir=tmp_path)
    parser = PyMuPDFParser(settings)
    assert parser.parse(UUID(int=72), pdf('short')).blocks[0].text == 'short'
    with pytest.raises(OCRUnavailable):
        parser.parse(UUID(int=72), pdf(''))
    disabled = PyMuPDFParser(settings.model_copy(update={'ocr_enabled': False}))
    assert disabled.parse(UUID(int=72), pdf('healthy text')).pages[0].ocr_text is None


def test_public_bina_initialization_memory_failure(tmp_path, monkeypatch):
    from rag.parsing.exceptions import ParserMemoryLimitError
    directory = assets(tmp_path)
    path = directory / 'microscopy.py'
    path.write_text('raise MemoryError("must not escape")\n')
    settings = ParsingSettings(ocr_enabled=True, ocr_provider='bina', ocr_bina_model_dir=directory)
    with pytest.raises(ParserMemoryLimitError):
        _parse_with_fake_runtime(monkeypatch, settings, pdf(''))


def test_public_bina_initialization_deadline(tmp_path, monkeypatch):
    from rag.parsing.ocr import OCRTimeoutError
    directory = assets(tmp_path)
    (directory / 'microscopy.py').write_text(
        'import threading\nthreading.Event().wait()\n')
    settings = ParsingSettings(ocr_enabled=True, ocr_provider='bina',
        ocr_bina_model_dir=directory, ocr_timeout_seconds=1, pdf_timeout_seconds=20)
    with pytest.raises(OCRTimeoutError):
        _parse_with_fake_runtime(monkeypatch, settings, pdf(''))


def test_missing_optional_dependencies_are_safe(tmp_path, monkeypatch, runtime):
    # An explicit absent entry wins even if Pillow happens to be installed.
    monkeypatch.setitem(sys.modules, 'PIL', None)
    with pytest.raises(OCRUnavailable):
        extract(BinaOCRProvider(assets(tmp_path)))
