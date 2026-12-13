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


class FakeOCR:
    def __init__(self, text='OCR JWT /api/v1 192.168.1.23', marker=None):
        self.text = text
        self.marker = str(marker) if marker is not None else None
    def extract(self, page, **kwargs):
        if self.marker is not None:
            from pathlib import Path
            Path(self.marker).write_text("invoked")
        assert page.width * page.height <= kwargs['max_pixels']
        assert len(page.samples) == page.width * page.height * 3
        assert kwargs['languages'] == ('fas', 'eng')
        return self.text


class HangingOCR:
    def extract(self, image, **kwargs):
        import time
        while True:
            time.sleep(1)


class FailingOCR:
    def extract(self, image, **kwargs):
        raise RuntimeError('sensitive document text must never escape')


class PixelCheckingOCR:
    def extract(self, image, **kwargs):
        assert image.width * image.height <= kwargs['max_pixels']
        assert len(image.samples) == image.width * image.height * 3
        return 'bounded RGB raster'


class ExitingOCR:
    def extract(self, image, **kwargs):
        import os
        os._exit(0)  # Unexpected EOF after the ready/ack handshake.


class MemoryCheckingOCR:
    def __init__(self, budget):
        self.budget = budget

    def extract(self, image, **kwargs):
        import resource
        assert resource.getrlimit(resource.RLIMIT_AS) == (self.budget, self.budget)
        return 'independent OCR memory budget'


def _worker_stalled_before_session(connection, content, page_index, settings, provider, deadline, supervisor_pid):
    import os
    from pathlib import Path
    Path(provider.marker).write_text(str(os.getpid()))
    connection.recv_bytes()  # No READY; only cancellation can unblock startup.


def _worker_failed_before_session(connection, content, page_index, settings, provider, deadline, supervisor_pid):
    connection.close()


def test_timeout_before_session_initialization(monkeypatch, tmp_path):
    import os
    import rag.parsing.pdf as module
    from rag.parsing.ocr import OCRTimeoutError
    marker = tmp_path / 'startup-pid'
    monkeypatch.setattr(module, '_ocr_worker', _worker_stalled_before_session)
    # Signaling an unconfirmed process group is always a bug, even if ESRCH
    # would hide it on a particular run.
    def unexpected_group_signal(*args):
        raise AssertionError('unconfirmed process group was signaled')
    monkeypatch.setattr(module.os, 'killpg', unexpected_group_signal)
    with pytest.raises(OCRTimeoutError):
        module._extract_ocr(pdf(), 0, ParsingSettings(ocr_timeout_seconds=3),
                            FakeOCR(marker=marker))
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)


def test_child_failure_before_ready(monkeypatch):
    import rag.parsing.pdf as module
    from rag.parsing.ocr import OCRFailedError
    monkeypatch.setattr(module, '_ocr_worker', _worker_failed_before_session)
    with pytest.raises(OCRFailedError):
        module._extract_ocr(pdf(), 0, ParsingSettings(), None)


def test_child_exit_and_unexpected_pipe_closure():
    from rag.parsing import PyMuPDFParser
    from rag.parsing.ocr import OCRFailedError
    with pytest.raises(OCRFailedError):
        PyMuPDFParser(ParsingSettings(ocr_enabled=True),
            ocr_provider=ExitingOCR()).parse(ID, pdf())


def test_provider_invocation_marker(tmp_path):
    from rag.parsing import PyMuPDFParser
    marker = tmp_path / 'invocation'
    d = PyMuPDFParser(ParsingSettings(ocr_enabled=True),
        ocr_provider=FakeOCR(marker=marker)).parse(ID, pdf())
    assert marker.read_text() == 'invoked'
    assert d.pages[0].selected_source == 'ocr'


def test_ocr_memory_budget_defaults_mapping_and_independence():
    from rag.config import Settings
    from rag.parsing import PyMuPDFParser
    from pydantic import ValidationError
    assert ParsingSettings().ocr_enabled is False
    assert ParsingSettings().ocr_memory_limit_bytes == 1024 ** 3
    budget = 2 * 1024 ** 3
    central = Settings.model_construct(parsing_ocr_memory_limit_bytes=budget)
    assert central.parsing.ocr_memory_limit_bytes == budget
    with pytest.raises(ValidationError):
        ParsingSettings(ocr_memory_limit_bytes=1)
    settings = ParsingSettings(ocr_enabled=True, pdf_memory_limit_bytes=1024 ** 3,
                               ocr_memory_limit_bytes=budget)
    d = PyMuPDFParser(settings, ocr_provider=MemoryCheckingOCR(budget)).parse(ID, pdf())
    assert d.blocks[0].text == 'independent OCR memory budget'


def test_partial_ipc_frame_obeys_deadline():
    import os
    import struct
    import time
    from multiprocessing.connection import Pipe
    from rag.parsing.pdf import _read_frame
    from rag.parsing.ocr import OCRTimeoutError
    reader, writer = Pipe(duplex=False)
    try:
        os.write(writer.fileno(), struct.pack('!i', 100) + b'partial')
        with pytest.raises(OCRTimeoutError):
            _read_frame(reader, 1024, time.monotonic() + 0.05, OCRTimeoutError)
    finally:
        reader.close()
        writer.close()


def test_blocked_ipc_write_obeys_deadline():
    import time
    from multiprocessing.connection import Pipe
    from rag.parsing.pdf import _write_frame
    from rag.parsing.ocr import OCRTimeoutError
    reader, writer = Pipe(duplex=False)
    try:
        # No reader consumes this payload; a finite pipe must fill.
        with pytest.raises(OCRTimeoutError):
            _write_frame(writer, b'x' * (4 * 1024 * 1024), time.monotonic() + 0.05)
    finally:
        reader.close()
        writer.close()


def test_cleanup_handles_already_exited_child(monkeypatch):
    from types import SimpleNamespace
    import rag.parsing.pdf as module
    joins = []
    process = SimpleNamespace(pid=12345, join=lambda *, timeout: joins.append(timeout),
                              is_alive=lambda: False)
    def missing_group(*args):
        raise ProcessLookupError()
    def no_children(*args):
        assert args[1] == module.os.WNOHANG
        raise ChildProcessError()
    monkeypatch.setattr(module.os, 'waitid', lambda *args: None)
    monkeypatch.setattr(module.os, 'killpg', missing_group)
    monkeypatch.setattr(module.os, 'waitpid', no_children)
    assert module._stop_ocr_process(process, True)
    assert len(joins) == 1 and 0 <= joins[0] <= module._CLEANUP_SECONDS


def test_cleanup_deadline_is_bounded(monkeypatch):
    from types import SimpleNamespace
    import rag.parsing.pdf as module
    process = SimpleNamespace(pid=12345, join=lambda *, timeout: None,
                              is_alive=lambda: False)
    times = iter([10.0, 10.0, 12.0])
    monkeypatch.setattr(module.time, 'monotonic', lambda: next(times))
    monkeypatch.setattr(module.os, 'waitid', lambda *args: None)
    monkeypatch.setattr(module.os, 'killpg', lambda *args: None)
    monkeypatch.setattr(module.os, 'waitpid', lambda *args: (0, 0))
    assert module._stop_ocr_process(process, True) is False


@pytest.mark.parametrize('group_ready', [False, True])
def test_reaped_child_pid_is_never_signaled(monkeypatch, group_ready):
    from types import SimpleNamespace
    import rag.parsing.pdf as module
    def no_owned_child(*args):
        raise ChildProcessError()
    def unsafe_signal(*args):
        raise AssertionError('a reaped or reused PID must never be signaled')
    monkeypatch.setattr(module.os, 'waitid', no_owned_child)
    monkeypatch.setattr(module.os, 'kill', unsafe_signal)
    monkeypatch.setattr(module.os, 'killpg', unsafe_signal)
    assert module._stop_ocr_process(SimpleNamespace(pid=12345), group_ready) is False


def test_leader_is_not_reaped_until_after_group_signal(monkeypatch):
    from types import SimpleNamespace
    import rag.parsing.pdf as module
    events = []
    def inspect_child(kind, pid, flags):
        assert kind == module.os.P_PID and pid == 12345
        assert flags == module.os.WEXITED | module.os.WNOHANG | module.os.WNOWAIT
        events.append('inspect_without_reaping')
    def signal_group(pid, sig):
        assert events == ['inspect_without_reaping']
        events.append('signal')
    def join(*, timeout):
        assert timeout <= module._CLEANUP_SECONDS
        events.append('reap_leader')
    def no_children(*args):
        raise ChildProcessError()
    monkeypatch.setattr(module.os, 'waitid', inspect_child)
    monkeypatch.setattr(module.os, 'killpg', signal_group)
    monkeypatch.setattr(module.os, 'waitpid', no_children)
    process = SimpleNamespace(pid=12345, join=join, is_alive=lambda: False)
    assert module._stop_ocr_process(process, True)
    assert events == ['inspect_without_reaping', 'signal', 'reap_leader']


@pytest.mark.parametrize('cleanup_raises', [False, True])
@pytest.mark.parametrize('original_failure', ['timeout', 'success'])
@pytest.mark.parametrize('pending_document_timeout', [False, True])
def test_ocr_cleanup_error_precedence(monkeypatch, cleanup_raises, original_failure,
                                      pending_document_timeout):
    from multiprocessing.connection import Pipe
    from types import SimpleNamespace
    import rag.parsing.pdf as module
    from rag.parsing import ParsingTimeoutError
    from rag.parsing.ocr import OCRFailedError, OCRTimeoutError
    process = SimpleNamespace(pid=12345, start=lambda: None)
    context = SimpleNamespace(Pipe=lambda **kwargs: Pipe(duplex=True),
                              Process=lambda **kwargs: process)
    monkeypatch.setattr(module.multiprocessing, 'get_context', lambda _: context)
    monkeypatch.setattr(module, '_OCR_CLEANUP_PENDING', SimpleNamespace(value=False))
    responses = iter([b'R', b'Susable OCR'])
    def read(*args):
        if original_failure == 'timeout':
            raise OCRTimeoutError()
        return next(responses)
    def cleanup(*args):
        if cleanup_raises:
            raise OSError('sensitive cleanup exception detail')
        return False
    monkeypatch.setattr(module, '_read_frame', read)
    monkeypatch.setattr(module, '_write_frame', lambda *args: None)
    monkeypatch.setattr(module, '_stop_ocr_process', cleanup)
    masks = []
    def mask(how, signals):
        masks.append(how)
        if len(masks) == 4 and pending_document_timeout:
            raise ParsingTimeoutError()  # Delivered while cleanup restores mask.
        return set()
    monkeypatch.setattr(module.signal, 'pthread_sigmask', mask)
    with pytest.raises(OCRTimeoutError if original_failure == 'timeout' else OCRFailedError) as caught:
        module._extract_ocr(b'placeholder', 0, ParsingSettings(), None)
    assert caught.value.cleanup_failures == ('ocr_cleanup_failed',)
    assert 'sensitive' not in str(caught.value)
    assert module._OCR_CLEANUP_PENDING.value is True


def _pdf_worker_combined_failure(connection, document_id, content, settings_data,
                                 source_version, provider, pending, deadline):
    import rag.parsing.pdf as module
    from rag.parsing import ParsingTimeoutError
    from rag.parsing.ocr import OCRTimeoutError
    error = (OCRTimeoutError() if settings_data['ocr_provider'] == 'ocr_timeout'
             else ParsingTimeoutError())
    error.record_cleanup_failure('ocr_cleanup_failed')
    try:
        module._write_frame(connection,
            module._serialize_error(error.code, str(error), 1024, error.cleanup_failures), deadline)
    finally:
        connection.close()


@pytest.mark.parametrize('code', ['ocr_timeout', 'parsing_timeout'])
def test_combined_failure_survives_public_parser_boundary(monkeypatch, code):
    import rag.parsing.pdf as module
    from rag.parsing import ParsingTimeoutError
    from rag.parsing.ocr import OCRTimeoutError
    monkeypatch.setattr(module, '_pdf_worker', _pdf_worker_combined_failure)
    stop = module._stop_process
    def failed_cleanup(process):
        assert stop(process)  # Reap the real synthetic worker, then inject failure.
        return False
    monkeypatch.setattr(module, '_stop_process', failed_cleanup)
    parser = module.PyMuPDFParser(ParsingSettings(ocr_enabled=True, ocr_provider=code))
    with pytest.raises(OCRTimeoutError if code == 'ocr_timeout' else ParsingTimeoutError) as caught:
        parser.parse(ID, b'placeholder')
    assert caught.value.code == code
    assert caught.value.cleanup_failures == ('ocr_cleanup_failed', 'pdf_cleanup_failed')


def test_parent_timeout_does_not_signal_ocr_pids(monkeypatch):
    import rag.parsing.pdf as module
    from rag.parsing import ParsingTimeoutError
    def no_cross_owner_signal(*args, **kwargs):
        raise AssertionError('only the PDF supervisor owns OCR signaling')
    def timed_out(*args):
        raise ParsingTimeoutError()
    monkeypatch.setattr(module, '_signal_ocr', no_cross_owner_signal)
    monkeypatch.setattr(module, '_read_frame', timed_out)
    with pytest.raises(ParsingTimeoutError):
        module.PyMuPDFParser(ParsingSettings()).parse(ID, b'placeholder')


def test_cleanup_diagnostics_are_content_free_and_allowlisted():
    import rag.parsing.pdf as module
    from rag.parsing.ocr import OCRTimeoutError
    response = module._serialize_error('ocr_timeout', 'safe timeout', 1024,
        ('ocr_cleanup_failed', 'private document fragment'))
    assert b'private document fragment' not in response
    kind, error = module._decode_response(response)
    assert kind == 'error'
    with pytest.raises(OCRTimeoutError) as caught:
        module._raise_worker_error(*error)
    assert caught.value.cleanup_failures == ('ocr_cleanup_failed',)


@pytest.mark.parametrize('supervisor_finishes_cleanup', [False, True])
def test_parent_observes_cleanup_status_after_supervisor_stops(monkeypatch, supervisor_finishes_cleanup):
    from multiprocessing.connection import Pipe
    from types import SimpleNamespace
    import rag.parsing.pdf as module
    from rag.parsing import ParsingTimeoutError
    pending = SimpleNamespace(value=True)
    process = SimpleNamespace(pid=12345, start=lambda: None, close=lambda: None)
    context = SimpleNamespace(Pipe=lambda **kwargs: Pipe(duplex=False),
        Value=lambda *args, **kwargs: pending, Process=lambda **kwargs: process)
    def timeout(*args):
        raise ParsingTimeoutError()
    def stop(owned):
        assert owned is process
        if supervisor_finishes_cleanup:
            pending.value = False
        return True
    def no_signal(*args, **kwargs):
        raise AssertionError('parent must not signal an OCR PID')
    monkeypatch.setattr(module.multiprocessing, 'get_context', lambda _: context)
    monkeypatch.setattr(module, '_read_frame', timeout)
    monkeypatch.setattr(module, '_stop_process', stop)
    monkeypatch.setattr(module, '_signal_ocr', no_signal)
    with pytest.raises(ParsingTimeoutError) as caught:
        module.PyMuPDFParser(ParsingSettings()).parse(ID, b'placeholder')
    assert caught.value.cleanup_failures == (() if supervisor_finishes_cleanup
        else ('ocr_cleanup_unconfirmed',))


@pytest.mark.parametrize('parent_alive', [False, True])
def test_parent_death_setup_handles_already_dead_supervisor(monkeypatch, parent_alive):
    import ctypes
    from types import SimpleNamespace
    import rag.parsing.pdf as module
    calls = []
    def prctl(*args):
        calls.append(args)
        return 0
    class ChildExit(BaseException):
        pass
    def exit_child(status):
        assert status == 1
        raise ChildExit()
    def no_numeric_signal(*args):
        raise AssertionError('must not signal a possibly reused parent PID')
    monkeypatch.setattr(ctypes, 'CDLL', lambda *args, **kwargs: SimpleNamespace(prctl=prctl))
    monkeypatch.setattr(module.os, 'getppid', lambda: 12345 if parent_alive else 54321)
    monkeypatch.setattr(module.os, '_exit', exit_child)
    monkeypatch.setattr(module.os, 'kill', no_numeric_signal)
    if parent_alive:
        module._arm_parent_death(12345)
    else:
        with pytest.raises(ChildExit):
            module._arm_parent_death(12345)
    assert calls == [(1, module.signal.SIGKILL, 0, 0, 0)]


class EngineChildOCR:
    def __init__(self, marker, hang):
        self.marker = str(marker)
        self.hang = hang

    def extract(self, image, **kwargs):
        import os
        import subprocess
        import sys
        import time
        from pathlib import Path
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'])
        Path(self.marker).write_text(f'{os.getpid()} {child.pid}')
        if self.hang:
            while True:
                time.sleep(1)
        return 'engine process cleanup'


@pytest.mark.parametrize('mode', ['success', 'page_timeout', 'document_timeout'])
def test_engine_descendants_are_killed_and_reaped(tmp_path, mode):
    import os
    from rag.parsing import PyMuPDFParser
    from rag.parsing import ParsingTimeoutError
    from rag.parsing.ocr import OCRTimeoutError
    marker = tmp_path / 'engine-pids'
    parser = PyMuPDFParser(ParsingSettings(ocr_enabled=True,
        ocr_timeout_seconds=20 if mode == 'document_timeout' else 3,
        pdf_timeout_seconds=6 if mode == 'document_timeout' else 20),
        ocr_provider=EngineChildOCR(marker, mode != 'success'))
    if mode != 'success':
        with pytest.raises(ParsingTimeoutError if mode == 'document_timeout' else OCRTimeoutError):
            parser.parse(ID, pdf())
    else:
        parser.parse(ID, pdf())
    for pid in map(int, marker.read_text().split()):
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_late_page_failure_returns_no_partial_document():
    from rag.parsing import PyMuPDFParser
    from rag.parsing.ocr import OCRFailedError
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), 'first page is healthy')
    doc.new_page()
    data = doc.tobytes()
    doc.close()
    with pytest.raises(OCRFailedError):
        PyMuPDFParser(ParsingSettings(ocr_enabled=True),
            ocr_provider=FailingOCR()).parse(ID, data)


@pytest.mark.parametrize('provider,error_code', [
    (None, 'ocr_not_provisioned'),
    (FailingOCR(), 'ocr_failed'),
    (FakeOCR(''), 'ocr_failed'),
    (FakeOCR('\ufffd\ufffd'), 'ocr_failed'),
])
def test_public_ocr_errors_are_typed_and_safe(provider, error_code):
    from rag.parsing import PyMuPDFParser
    from rag.parsing.ocr import OCRFailedError, OCRUnavailable
    parser = PyMuPDFParser(ParsingSettings(ocr_enabled=True), ocr_provider=provider)
    with pytest.raises((OCRFailedError, OCRUnavailable)) as caught:
        parser.parse(ID, pdf())
    assert caught.value.code == error_code
    assert 'sensitive document' not in str(caught.value)


@pytest.mark.parametrize('overall', [False, True])
def test_public_ocr_deadlines_and_cleanup(overall):
    import multiprocessing
    from rag.parsing import PyMuPDFParser, ParsingTimeoutError
    from rag.parsing.ocr import OCRTimeoutError
    before = {p.pid for p in multiprocessing.active_children()}
    settings = ParsingSettings(ocr_enabled=True,
        ocr_timeout_seconds=20 if overall else 1,
        pdf_timeout_seconds=0.5 if overall else 20)
    with pytest.raises(ParsingTimeoutError if overall else OCRTimeoutError):
        PyMuPDFParser(settings, ocr_provider=HangingOCR()).parse(ID, pdf())
    assert {p.pid for p in multiprocessing.active_children()} <= before


@pytest.mark.parametrize('size', [(14400, 14400), (14400, 1)])
def test_public_pixel_bound(size):
    from rag.parsing import PyMuPDFParser
    doc = pymupdf.open()
    doc.new_page(width=size[0], height=size[1])
    data = doc.tobytes()
    doc.close()
    d = PyMuPDFParser(ParsingSettings(ocr_enabled=True, ocr_max_pixels=10000),
        ocr_provider=PixelCheckingOCR()).parse(ID, data)
    assert d.blocks[0].text == 'bounded RGB raster'


def test_public_mixed_pages_and_disabled_identity():
    from rag.parsing import PyMuPDFParser
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), 'healthy native text')
    doc.new_page()
    data = doc.tobytes()
    doc.close()
    d = PyMuPDFParser(ParsingSettings(ocr_enabled=True),
        ocr_provider=FakeOCR()).parse(ID, data, source_version='v2')
    assert [p.selected_source for p in d.pages] == ['native', 'ocr']
    assert d.pages[1].ocr_text and d.pages[0].ocr_text is None
    chunks = StructureAwareChunker(ParsingSettings()).chunk(d)
    assert [c.extraction_sources for c in chunks] == [('native',), ('ocr',)]
    assert [c.page_numbers for c in chunks] == [(1,), (2,)]
    native = pdf('short')
    before = PyMuPDFParser(ParsingSettings()).parse(ID, native)
    after = PyMuPDFParser(ParsingSettings(), ocr_provider=FailingOCR()).parse(ID, native)
    assert before == after
    assert StructureAwareChunker(ParsingSettings()).chunk(before) == StructureAwareChunker(ParsingSettings()).chunk(after)


def test_disabled_ocr_keeps_empty_document_failure(tmp_path):
    from rag.parsing import EmptyDocumentError
    marker = tmp_path / 'disabled-invocation'
    fake = FakeOCR(marker=marker)
    with pytest.raises(EmptyDocumentError):
        _parse_pdf_in_worker(ID, pdf(), ParsingSettings(), '1', fake)
    assert not marker.exists()


def test_page_ocr_limits_and_chunk_provenance():
    from rag.parsing import OversizedDocumentError, PyMuPDFParser
    settings = ParsingSettings(ocr_enabled=True, ocr_max_pages=1)
    parser = PyMuPDFParser(settings, ocr_provider=FakeOCR())
    with pytest.raises(OversizedDocumentError):
        parser.parse(ID, pdf(pages=2), source_version='v1')
    d = parser.parse(ID, pdf(), source_version='v1')
    assert d.pages[0].selected_source == 'ocr'
    assert d.pages[0].native_text == ''
    chunks = StructureAwareChunker(settings).chunk(d)
    assert chunks[0].document_id == ID and chunks[0].page_numbers == (1,)
    assert chunks[0].extraction_sources == ('ocr',)
    assert 'ocr_selected' in chunks[0].warnings


def test_healthy_native_does_not_call_ocr(tmp_path):
    from rag.parsing import PyMuPDFParser
    marker = tmp_path / 'healthy-invocation'
    fake = FakeOCR(marker=marker)
    d = PyMuPDFParser(ParsingSettings(ocr_enabled=True), ocr_provider=fake).parse(
        ID, pdf('JWT PostgreSQL /api/v1 192.168.1.23'), source_version='1')
    assert not marker.exists()
    assert d.pages[0].selected_source == 'native'
    assert d.blocks[0].raw_text == d.blocks[0].text


def test_ocr_unprovisioned_fails_closed():
    from rag.parsing.ocr import OCRUnavailable
    with pytest.raises(OCRUnavailable):
        _parse_pdf_in_worker(ID, pdf(), ParsingSettings(ocr_enabled=True), '1')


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


def test_disagreement_preserves_native(monkeypatch):
    # Inject an invalid mapping in a synthetic native page, without a font dependency.
    original = pymupdf.Page.get_text
    def extraction(page, mode, **kwargs):
        result = original(page, mode, **kwargs)
        if mode == 'dict':
            result['blocks'][0]['lines'][0]['spans'][0]['text'] = 'native\ufffd'
        return result
    monkeypatch.setattr(pymupdf.Page, 'get_text', extraction)
    d = _parse_pdf_in_worker(ID, pdf('native text'), ParsingSettings(ocr_enabled=True), '1', FakeOCR('different text'))
    assert d.pages[0].ocr_text == 'different text'
    assert d.pages[0].selected_source == 'native'
    assert d.blocks[0].text == 'native\ufffd'
    assert 'ocr_native_disagreement' in d.warnings


def test_settings_ocr_mapping():
    from rag.config import Settings
    s = Settings.model_construct(parsing_ocr_enabled=True, parsing_ocr_provider='local-test')
    assert s.parsing.ocr_enabled and s.parsing.ocr_provider == 'local-test'


def test_correct_logical_pdf_and_pages():
    from pathlib import Path
    data = (Path(__file__).parent / 'fixtures/pdf/runbook-logical.pdf').read_bytes()
    d = _parse_pdf_in_worker(ID, data, ParsingSettings(), 'logical')
    assert any('آبی-۸۸' in b.text for b in d.blocks)
    assert all(b.page_number == 1 for b in d.blocks)
    assert not any(i.severity == 'error' for p in d.pages for i in p.issues)


def test_ocr_output_bound():
    from rag.parsing import OversizedDocumentError
    with pytest.raises(OversizedDocumentError):
        _parse_pdf_in_worker(ID, pdf(), ParsingSettings(ocr_enabled=True, extracted_text_max_chars=4), '1', FakeOCR('too much text'))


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


def test_image_only_page_uses_optional_provider():
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), False)
    pix.clear_with(255)
    page.insert_image(pymupdf.Rect(10, 10, 100, 100), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    d = _parse_pdf_in_worker(ID, data, ParsingSettings(ocr_enabled=True), 'scan', FakeOCR())
    assert d.pages[0].selected_source == 'ocr'
    assert d.blocks[0].extraction_source == 'ocr'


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
    assert SearchHit.model_validate(old_hit).extraction_sources is None
    assert SearchHit.model_validate({**old_hit,
        'extraction_sources': payload['extraction_sources'],
        'extraction_warnings': payload['extraction_warnings']}).extraction_sources == ['native']
