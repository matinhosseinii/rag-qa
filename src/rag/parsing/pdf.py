from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import select
import struct
import signal
import sys
import time
from multiprocessing.connection import Connection
from typing import Any
from uuid import UUID

from rag.parsing.config import ParsingSettings
from rag.parsing.exceptions import (
    CLEANUP_FAILURE_CODES,
    EmptyDocumentError,
    EncryptedDocumentError,
    MalformedDocumentError,
    OversizedDocumentError,
    ParserMemoryLimitError,
    ParserProcessError,
    ParserResourceLimitError,
    ParsingError,
    ParsingTimeoutError,
)
from rag.parsing.models import ParsedBlock, ParsedDocument, RawPdfSpan, PageExtraction
from rag.parsing.quality import assess, QualityIssue
from rag.parsing.ocr import (
    OCRFailedError, OCRImage, OCRProvider, OCRTimeoutError, OCRUnavailable,
    create_provider,
)
from rag.parsing.unicode import normalize_extracted_text

_SUCCESS_RESPONSE = b"S"
_ERROR_RESPONSE = b"E"
_OCR_CLEANUP_PENDING = None
_CLEANUP_SECONDS = 1.0
_WORKER_STOP_SECONDS = 2.0
_READY_RESPONSE = b"R"
_START_RESPONSE = b"G"


def _cancel_worker(signum, frame) -> None:
    # Unwind the OCR supervisor so it kills and reaps its child before exiting.
    raise ParsingTimeoutError()


def _enable_ocr_reaping() -> None:
    # Linux subreaper: engine grandchildren orphaned by a killed OCR adapter
    # are adopted here, rather than left to an unrelated PID 1 to reap.
    import ctypes
    import sys

    if sys.platform != "linux":
        raise ParserResourceLimitError()
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
            raise ParserResourceLimitError()
    except (AttributeError, OSError) as exc:
        raise ParserResourceLimitError() from exc


def _render_ocr_image(page, maximum: int) -> OCRImage:
    import pymupdf

    width, height = page.rect.width, page.rect.height
    if not all(math.isfinite(v) and v > 0 for v in (width, height)):
        raise OversizedDocumentError("OCR page dimensions")
    # Start at 300 DPI, then reduce uniformly. Bounding integer dimensions BEFORE
    # allocation includes MuPDF's outward rounding and very thin page geometry.
    scale = min(300 / 72, math.sqrt(maximum / width / height))
    for _ in range(64):
        bounds = (page.rect * pymupdf.Matrix(scale, scale)).irect
        if bounds.width > 0 and bounds.height > 0 and bounds.width * bounds.height <= maximum:
            break
        scale *= 0.5
    else:
        raise OversizedDocumentError("OCR pixel")
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale),
                              colorspace=pymupdf.csRGB, alpha=False)
    if pixmap.width * pixmap.height > maximum:
        raise OversizedDocumentError("OCR pixel")
    return OCRImage(pixmap.width, pixmap.height, pixmap.samples)


def _read_frame(connection: Connection, maximum: int, deadline: float,
                timeout_error: type[ParsingError]) -> bytes:
    """Read Connection.send_bytes framing without a blocking recv or thread.

    A poll alone is insufficient: the writer can stall halfway through a frame.
    """
    fd = connection.fileno()
    os.set_blocking(fd, False)

    def read_exact(count: int) -> bytes:
        result = bytearray()
        while len(result) < count:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
                raise timeout_error()
            try:
                part = os.read(fd, min(count - len(result), 65536))
            except BlockingIOError:
                continue
            if not part:
                raise EOFError("Parser pipe closed before frame completion")
            result.extend(part)
        return bytes(result)

    size = struct.unpack("!i", read_exact(4))[0]
    if size == -1:
        size = struct.unpack("!Q", read_exact(8))[0]
    if size < 0 or size > maximum:
        raise ParserProcessError("Parser response exceeded its size limit")
    return read_exact(size)


def _write_frame(connection: Connection, response: bytes, deadline: float,
                 timeout_error: type[ParsingError] = OCRTimeoutError) -> None:
    """Bound writes as well as reads, including the ready/ack exchange."""
    fd = connection.fileno()
    os.set_blocking(fd, False)
    header = (struct.pack("!i", len(response)) if len(response) <= 0x7fffffff
              else struct.pack("!iQ", -1, len(response)))
    for data in (header, response):
        pending = memoryview(data)
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([], [fd], [], remaining)[1]:
                raise timeout_error()
            try:
                written = os.write(fd, pending[:65536])
            except BlockingIOError:
                continue
            if written == 0:
                raise BrokenPipeError()
            pending = pending[written:]


def _arm_parent_death(supervisor_pid: int) -> None:
    import ctypes

    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            raise ParserResourceLimitError()
    except (AttributeError, OSError) as exc:
        raise ParserResourceLimitError() from exc
    # Close the race where the parent died before prctl was armed. Never signal
    # the old numeric parent PID, which may already have been reused.
    if os.getppid() != supervisor_pid:
        os._exit(1)


def _ocr_worker(connection, content, page_index, settings, provider, deadline,
                supervisor_pid) -> None:
    try:
        _arm_parent_death(supervisor_pid)
        os.setsid()
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
        _apply_memory_limit(settings.ocr_memory_limit_bytes)
        _write_frame(connection, _READY_RESPONSE, deadline)
        # No rendering, provider initialization or descendants until the PDF
        # supervisor has recorded ownership of our confirmed process group.
        if _read_frame(connection, 1, deadline, OCRTimeoutError) != _START_RESPONSE:
            raise OCRFailedError()
        import pymupdf

        with pymupdf.open(stream=content, filetype="pdf") as document:
            image = _render_ocr_image(document.load_page(page_index), settings.ocr_max_pixels)
        adapter = provider if provider is not None else create_provider(
            settings.ocr_provider, model_dir=settings.ocr_bina_model_dir,
            cpu_threads=settings.ocr_cpu_threads)
        text = adapter.extract(image, languages=settings.ocr_languages,
                               timeout_seconds=max(0, deadline - time.monotonic()),
                               max_pixels=settings.ocr_max_pixels)
        if not isinstance(text, str):
            raise OCRFailedError()
        if len(text) > settings.extracted_text_max_chars:
            raise OversizedDocumentError("OCR character")
        response = _SUCCESS_RESPONSE + text.encode("utf-8")
        if len(response) > settings.pdf_max_serialized_result_bytes:
            raise OversizedDocumentError("OCR response")
        _write_frame(connection, response, deadline)
    except BaseException as exc:
        if isinstance(exc, ParsingError):
            code, message = exc.code, str(exc)
        elif isinstance(exc, MemoryError):
            code, message = "parser_memory_limit_exceeded", "OCR memory limit exceeded"
        else:
            code, message = "ocr_failed", "OCR page extraction failed"
        try:
            _write_frame(connection, _serialize_error(code, message,
                settings.pdf_max_serialized_result_bytes,
                exc.cleanup_failures if isinstance(exc, ParsingError) else ()), deadline)
        except (OSError, ParsingError):
            pass  # Supervisor owns timeout/closed-pipe reporting and cleanup.
    finally:
        connection.close()


def _signal_ocr(pid: int, group_ready: bool) -> None:
    if pid <= 0:
        raise OCRFailedError()
    try:
        if group_ready:
            os.killpg(pid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _stop_ocr_process(process, group_ready: bool) -> bool:
    """Kill only a confirmed group; otherwise kill the direct startup child."""
    deadline = time.monotonic() + _CLEANUP_SECONDS
    # WNOWAIT verifies child ownership without reaping an exited leader. Keeping
    # that leader unreaped pins its PID/PGID until the only group signal is sent.
    try:
        os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return False  # Already reaped elsewhere: do not signal a reusable PID.
    _signal_ocr(process.pid, group_ready)
    process.join(timeout=max(0, deadline - time.monotonic()))
    if process.is_alive():
        return False
    if group_ready:
        while True:
            try:
                pid, _ = os.waitpid(-process.pid, os.WNOHANG)
            except ChildProcessError:
                return True
            except InterruptedError:
                if time.monotonic() >= deadline:
                    return False
                continue
            if time.monotonic() >= deadline:
                return False
            if pid == 0:
                # Poll only during bounded cleanup, never waitpid(..., 0).
                time.sleep(min(0.01, max(0, deadline - time.monotonic())))
    return True


def _extract_ocr(content, page_index, settings, provider) -> str:
    context = multiprocessing.get_context("spawn")
    supervisor, child = context.Pipe(duplex=True)
    deadline = time.monotonic() + settings.ocr_timeout_seconds
    process = context.Process(target=_ocr_worker,
        args=(child, content, page_index, settings, provider, deadline, os.getpid()), name="rag-ocr-page")
    group_ready = False
    primary: BaseException | None = None
    try:
        old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        try:
            if _OCR_CLEANUP_PENDING is not None:
                _OCR_CLEANUP_PENDING.value = True
            process.start()
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
        child.close()
        response = _read_frame(supervisor, settings.pdf_max_serialized_result_bytes,
                               deadline, OCRTimeoutError)
        if response == _READY_RESPONSE:
            group_ready = True
            _write_frame(supervisor, _START_RESPONSE, deadline)
            response = _read_frame(supervisor, settings.pdf_max_serialized_result_bytes,
                                   deadline, OCRTimeoutError)
        if time.monotonic() >= deadline:
            raise OCRTimeoutError()
        if response[:1] == _ERROR_RESPONSE:
            error = json.loads(response[1:])
            _raise_worker_error(error["code"], error["message"], error.get("cleanup_failures", ()))
        if not group_ready or response[:1] != _SUCCESS_RESPONSE:
            raise OCRFailedError()
        return response[1:].decode("utf-8")
    except ParsingError as exc:
        primary = exc
        raise
    except Exception as exc:
        primary = OCRFailedError()
        raise primary from exc
    except BaseException as exc:
        primary = exc
        raise
    finally:
        # Keep the first typed failure; cleanup diagnostics never replace it.
        old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        cleanup_failed = False
        try:
            child.close()
            supervisor.close()
            if process.pid is not None:
                clean = _stop_ocr_process(process, group_ready)
                cleanup_failed = not clean
                if clean:
                    process.close()
            if not cleanup_failed and _OCR_CLEANUP_PENDING is not None:
                _OCR_CLEANUP_PENDING.value = False
        except Exception:
            cleanup_failed = True
        finally:
            cleanup_error = None
            if cleanup_failed:
                if primary is None:
                    cleanup_error = OCRFailedError()
                    cleanup_error.record_cleanup_failure("ocr_cleanup_failed")
                else:
                    _record_cleanup_failure(primary, "ocr_cleanup_failed", OCRFailedError())
            try:
                signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
            except ParsingTimeoutError:
                if primary is None and cleanup_error is None:
                    raise
                # The first failure wins; the caller independently enforces the
                # overall deadline. Do not replace an OCR error during unmasking.
            if cleanup_error is not None:
                raise cleanup_error


def _record_cleanup_failure(primary: BaseException | None, code: str,
                            fallback: ParsingError) -> None:
    if isinstance(primary, ParsingError):
        primary.record_cleanup_failure(code)
    elif primary is not None:
        primary.add_note(code)  # Preserve cancellation/interrupts too.
    else:
        fallback.record_cleanup_failure(code)
        raise fallback


def _bbox(value: object) -> tuple[float, float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))


def _apply_memory_limit(limit_bytes: int, *, ceiling_bytes: int | None = None) -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, ceiling_bytes or limit_bytes))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ImportError, AttributeError, OSError, ValueError) as exc:
        raise ParserResourceLimitError() from exc


def _serialize_success(
    document: ParsedDocument, maximum_bytes: int
) -> bytes:
    response = _SUCCESS_RESPONSE + document.model_dump_json().encode("utf-8")
    if len(response) > maximum_bytes:
        raise OversizedDocumentError("serialized PDF result")
    return response


def _serialize_error(code: str, message: str, maximum_bytes: int,
                     cleanup_failures: tuple[str, ...] = ()) -> bytes:
    body = json.dumps(
        {"code": code, "message": message,
         "cleanup_failures": [c for c in cleanup_failures if c in CLEANUP_FAILURE_CODES]},
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    response = _ERROR_RESPONSE + body
    if len(response) > maximum_bytes:
        return _ERROR_RESPONSE + b'{"code":"parser_process_failed","message":"PDF parser subprocess failed"}'
    return response


def _parse_pdf_in_worker(
    document_id: UUID,
    content: bytes,
    settings: ParsingSettings,
    source_version: str | None,
    ocr_provider=None,
) -> ParsedDocument:
    try:
        import pymupdf

        document = pymupdf.open(stream=content, filetype="pdf")
    except MemoryError as exc:
        raise ParserMemoryLimitError() from exc
    except Exception as exc:
        raise MalformedDocumentError("PDF could not be opened") from exc

    blocks: list[ParsedBlock] = []
    raw_spans: list[RawPdfSpan] = []
    document_warnings: list[str] = []
    extracted_chars = 0
    page_records = []
    ocr_attempts = 0
    retained_ocr_chars = 0
    try:
        if document.needs_pass:
            raise EncryptedDocumentError()
        if document.page_count > settings.pdf_max_pages:
            raise OversizedDocumentError("PDF page")
        for page_index in range(document.page_count):
            page_number = page_index + 1
            try:
                page = document.load_page(page_index)
                structured: dict[str, Any] = page.get_text("dict", sort=False)
            except MemoryError as exc:
                raise ParserMemoryLimitError() from exc
            except Exception as exc:
                raise MalformedDocumentError(
                    f"PDF text extraction failed on page {page_number}"
                ) from exc

            native = "\n\n".join(
                "\n".join("".join(str(sp.get("text", "")) for sp in line.get("spans", []))
                          for line in block.get("lines", []))
                for block in structured.get("blocks", []) if block.get("type") == 0)
            if extracted_chars + retained_ocr_chars + len(native) > settings.extracted_text_max_chars:
                raise OversizedDocumentError("extracted text character")
            issues = list(assess(native, settings.quality_min_alnum))
            native_normalized = normalize_extracted_text(native)
            issues.extend(QualityIssue(code=code) for code in native_normalized.warnings)
            ocr_text = None
            selected_source = "native"
            # Short or mixed-direction text alone is not evidence of corruption.
            if settings.ocr_enabled and any(i.severity == "error" for i in issues):
                if ocr_attempts >= settings.ocr_max_pages:
                    raise OversizedDocumentError("OCR page")
                else:
                    ocr_attempts += 1
                    ocr_text = _extract_ocr(content, page_index, settings, ocr_provider)
                    if not isinstance(ocr_text, str):
                        raise ParserProcessError("Invalid OCR output")
                    if len(ocr_text) + retained_ocr_chars + extracted_chars + len(native) > settings.extracted_text_max_chars:
                        raise OversizedDocumentError("OCR character")
                    retained_ocr_chars += len(ocr_text)
                    ocr_normalized = normalize_extracted_text(ocr_text)
                    ocr_issues = assess(ocr_normalized.text, settings.quality_min_alnum)
                    if not ocr_normalized.text.strip() or any(i.severity == "error" for i in ocr_issues):
                        raise OCRFailedError()
                    if not native.strip():
                        selected_source = "ocr"
                        issues.append(QualityIssue(code="ocr_selected"))
                    elif normalize_extracted_text(ocr_text).text != native_normalized.text:
                        issues.append(QualityIssue(code="ocr_native_disagreement"))
            page_records.append(PageExtraction(page_number=page_number, native_text=native,
                ocr_text=ocr_text, selected_source=selected_source, issues=tuple(issues)))
            document_warnings.extend(i.code for i in issues)
            if selected_source == "ocr":
                if len(blocks) >= settings.parsed_max_blocks:
                    raise OversizedDocumentError("parsed block")
                normalized_ocr = normalize_extracted_text(ocr_text)
                blocks.append(ParsedBlock(index=len(blocks), kind="pdf_text",
                    text=normalized_ocr.text, raw_text=ocr_text, page_number=page_number, extraction_source="ocr",
                    bbox=_bbox(tuple(page.rect)),
                    warnings=tuple(i.code for i in issues) + ("ocr_selected",) + normalized_ocr.warnings))
                continue

            for raw_block in structured.get("blocks", []):
                if raw_block.get("type") != 0:
                    continue
                raw_lines: list[str] = []
                pending_spans: list[tuple[int, int, str, object]] = []
                for line_index, line in enumerate(raw_block.get("lines", [])):
                    line_parts: list[str] = []
                    for span_index, span in enumerate(line.get("spans", [])):
                        span_text = str(span.get("text", ""))
                        line_parts.append(span_text)
                        pending_spans.append(
                            (line_index, span_index, span_text, span.get("bbox"))
                        )
                    raw_lines.append("".join(line_parts))
                raw_text = "\n".join(raw_lines)
                if not raw_text.strip():
                    continue
                extracted_chars += len(raw_text)
                if extracted_chars > settings.extracted_text_max_chars:
                    raise OversizedDocumentError("extracted text character")
                if len(blocks) >= settings.parsed_max_blocks:
                    raise OversizedDocumentError("parsed block")

                normalized = normalize_extracted_text(raw_text)
                document_warnings.extend(normalized.warnings)
                block_index = len(blocks)
                blocks.append(
                    ParsedBlock(
                        index=block_index,
                        kind="pdf_text",
                        text=normalized.text,
                        raw_text=raw_text,
                        page_number=page_number,
                        bbox=_bbox(raw_block.get("bbox")),
                        warnings=tuple(dict.fromkeys((*normalized.warnings, *(i.code for i in issues)))),
                    )
                )
                raw_spans.extend(
                    RawPdfSpan(
                        page_number=page_number,
                        block_index=block_index,
                        line_index=line_index,
                        span_index=span_index,
                        text=span_text,
                        bbox=_bbox(span_bbox),
                    )
                    for line_index, span_index, span_text, span_bbox in pending_spans
                )
    except ParsingError:
        raise
    except MemoryError as exc:
        raise ParserMemoryLimitError() from exc
    except Exception as exc:
        raise MalformedDocumentError("PDF text extraction failed") from exc
    finally:
        document.close()

    if not blocks:
        raise EmptyDocumentError()
    return ParsedDocument(
        document_id=document_id,
        media_type="application/pdf",
        content_sha256=hashlib.sha256(content).hexdigest(),
        blocks=tuple(blocks),
        raw_pdf_spans=tuple(raw_spans),
        pages=tuple(page_records),
        warnings=tuple(dict.fromkeys(document_warnings)),
        source_version=source_version,
    )


def _pdf_worker(
    connection: Connection,
    document_id: UUID,
    content: bytes,
    settings_data: dict[str, object],
    source_version: str | None,
    ocr_provider=None,
    ocr_cleanup_pending=None,
    deadline: float | None = None,
) -> None:
    global _OCR_CLEANUP_PENDING
    _OCR_CLEANUP_PENDING = ocr_cleanup_pending
    if deadline is None:
        deadline = time.monotonic() + float(settings_data.get("pdf_timeout_seconds", 30))

    def send_response(response: bytes) -> None:
        _write_frame(connection, response, deadline, ParsingTimeoutError)

    try:
        signal.signal(signal.SIGTERM, _cancel_worker)
        os.environ.clear()
        # Console-script spawn has already imported rag.worker in this isolated
        # child. Do not replay that application entry point in the nested OCR
        # interpreter after credentials have been cleared. Targets/providers are
        # imported by their own modules; ordinary standalone parser probes keep
        # their main module for pickle compatibility.
        if "rag.worker" in sys.modules:
            main = sys.modules["__main__"]
            main.__dict__.pop("__file__", None)
            main.__spec__ = None
        settings = ParsingSettings.model_validate(settings_data)
        _apply_memory_limit(settings.pdf_memory_limit_bytes, ceiling_bytes=(
            max(settings.pdf_memory_limit_bytes, settings.ocr_memory_limit_bytes)
            if settings.ocr_enabled else settings.pdf_memory_limit_bytes))
        if settings.ocr_enabled:
            _enable_ocr_reaping()
        document = _parse_pdf_in_worker(
            document_id, content, settings, source_version, ocr_provider
        )
        send_response(
            _serialize_success(
                document, settings.pdf_max_serialized_result_bytes
            )
        )
    except ParsingError as exc:
        send_response(
            _serialize_error(
                exc.code,
                str(exc),
                int(settings_data.get("pdf_max_serialized_result_bytes", 1024)),
                exc.cleanup_failures,
            )
        )
    except MemoryError:
        send_response(
            _serialize_error(
                "parser_memory_limit_exceeded",
                "PDF parser exceeded its memory limit",
                int(settings_data.get("pdf_max_serialized_result_bytes", 1024)),
            )
        )
    except BaseException:
        try:
            send_response(
                _serialize_error(
                    "parser_process_failed",
                    "PDF parser subprocess failed",
                    int(settings_data.get("pdf_max_serialized_result_bytes", 1024)),
                )
            )
        except BaseException:
            pass
    finally:
        connection.close()


def _decode_response(response: bytes) -> tuple[str, object]:
    try:
        if response[:1] == _SUCCESS_RESPONSE:
            return "success", ParsedDocument.model_validate_json(response[1:])
        if response[:1] == _ERROR_RESPONSE:
            error = json.loads(response[1:])
            code, message = error.get("code"), error.get("message")
            if isinstance(code, str) and isinstance(message, str):
                return "error", (code, message, error.get("cleanup_failures", ()))
        raise ParserProcessError("PDF parser returned an invalid response")
    except ParsingError:
        raise
    except Exception as exc:
        raise ParserProcessError("PDF parser response transfer failed") from exc


def _raise_worker_error(code: str, message: str, cleanup_failures=()) -> None:
    try:
        _raise_typed_worker_error(code, message)
    except ParsingError as exc:
        if isinstance(cleanup_failures, (list, tuple)):
            for failure in cleanup_failures:
                if isinstance(failure, str) and failure in CLEANUP_FAILURE_CODES:
                    exc.record_cleanup_failure(failure)
        raise


def _raise_typed_worker_error(code: str, message: str) -> None:
    if code == "ocr_not_provisioned":
        raise OCRUnavailable()
    if code == "ocr_timeout":
        raise OCRTimeoutError()
    if code == "ocr_failed":
        raise OCRFailedError()
    if code == "parsing_timeout":
        raise ParsingTimeoutError()
    if code == "empty_document":
        raise EmptyDocumentError()
    if code == "encrypted_document":
        raise EncryptedDocumentError()
    if code == "malformed_document":
        raise MalformedDocumentError(message)
    if code == "oversized_document":
        raise OversizedDocumentError("worker resource")
    if code == "parser_memory_limit_exceeded":
        raise ParserMemoryLimitError()
    if code == "parser_resource_limit_unavailable":
        raise ParserResourceLimitError()
    raise ParserProcessError(message)


def _stop_process(process: multiprocessing.Process) -> bool:
    try:
        if process.pid is None:
            return True
        if process.is_alive():
            process.terminate()
            process.join(timeout=_WORKER_STOP_SECONDS)
        if process.is_alive():
            process.kill()
            process.join(timeout=_CLEANUP_SECONDS)
        else:
            process.join(timeout=0)
        return not process.is_alive()
    except (ProcessLookupError, AssertionError, ValueError):
        return True


class PyMuPDFParser:
    """Run digital PDF extraction in a time- and memory-bounded subprocess."""

    def __init__(self, settings: ParsingSettings, *, ocr_provider: OCRProvider | None = None) -> None:
        self.settings = settings
        self.ocr_provider = ocr_provider

    def parse(
        self,
        document_id: UUID,
        content: bytes,
        *,
        source_version: str | None = None,
    ) -> ParsedDocument:
        if len(content) > self.settings.pdf_max_bytes:
            raise OversizedDocumentError("PDF byte")
        if not content:
            raise EmptyDocumentError()

        deadline = time.monotonic() + self.settings.pdf_timeout_seconds
        context = multiprocessing.get_context("spawn")
        receive_connection, send_connection = context.Pipe(duplex=False)
        ocr_cleanup_pending = context.Value("b", False, lock=False)
        process = context.Process(
            target=_pdf_worker,
            args=(
                send_connection,
                document_id,
                content,
                self.settings.model_dump(mode="python"),
                source_version,
                self.ocr_provider if self.settings.ocr_enabled else None,
                ocr_cleanup_pending,
                deadline,
            ),
            name="rag-pdf-parser",
            daemon=False,
        )
        primary: BaseException | None = None
        try:
            try:
                process.start()
            except Exception as exc:
                raise ParserProcessError("PDF parser subprocess could not start") from exc
            send_connection.close()
            try:
                response = _read_frame(receive_connection,
                    self.settings.pdf_max_serialized_result_bytes, deadline, ParsingTimeoutError)
            except (EOFError, OSError) as exc:
                raise ParserProcessError("PDF parser response transfer failed") from exc
            response_type, response_value = _decode_response(response)
            if response_type == "error":
                # Once received, a typed worker failure is primary. Worker
                # shutdown is cleanup, not another extraction deadline check.
                code, message, cleanup_failures = response_value
                _raise_worker_error(str(code), str(message), cleanup_failures)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ParsingTimeoutError()
            process.join(timeout=remaining)
            if process.is_alive() or time.monotonic() >= deadline:
                raise ParsingTimeoutError()
            if response_type != "success" or not isinstance(response_value, ParsedDocument):
                raise ParserProcessError("PDF parser returned an invalid response")
            return response_value
        except BaseException as exc:
            primary = exc
            raise
        finally:
            cleanup_failed = False
            try:
                send_connection.close()
                receive_connection.close()
                if not _stop_process(process):
                    cleanup_failed = True
                elif process.pid is not None:
                    process.close()
            except Exception:
                cleanup_failed = True
            # This shared bit is diagnostic only. The caller never receives or
            # signals an OCR PID/PGID, even if the supervisor failed to clean up.
            if ocr_cleanup_pending.value:
                if primary is None:
                    primary = ParserProcessError("OCR cleanup could not be confirmed")
                    primary.record_cleanup_failure("ocr_cleanup_unconfirmed")
                    if cleanup_failed:
                        primary.record_cleanup_failure("pdf_cleanup_failed")
                    raise primary
                _record_cleanup_failure(primary, "ocr_cleanup_unconfirmed", ParserProcessError())
            if cleanup_failed:
                _record_cleanup_failure(primary, "pdf_cleanup_failed", ParserProcessError())
