from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import queue
import threading
import time
from multiprocessing.connection import Connection
from typing import Any
from uuid import UUID

from rag.parsing.config import ParsingSettings
from rag.parsing.exceptions import (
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
from rag.parsing.unicode import normalize_extracted_text

_SUCCESS_RESPONSE = b"S"
_ERROR_RESPONSE = b"E"


def _bbox(value: object) -> tuple[float, float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))


def _apply_memory_limit(limit_bytes: int) -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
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


def _serialize_error(code: str, message: str, maximum_bytes: int) -> bytes:
    body = json.dumps(
        {"code": code, "message": message},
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
            issues = list(assess(native, settings.quality_min_alnum))
            issues.extend(QualityIssue(code=code)
                          for code in normalize_extracted_text(native).warnings)
            page_records.append(PageExtraction(page_number=page_number,
                native_text=native, issues=tuple(issues)))
            document_warnings.extend(i.code for i in issues)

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
) -> None:
    try:
        os.environ.clear()
        settings = ParsingSettings.model_validate(settings_data)
        _apply_memory_limit(settings.pdf_memory_limit_bytes)
        document = _parse_pdf_in_worker(
            document_id, content, settings, source_version
        )
        connection.send_bytes(
            _serialize_success(
                document, settings.pdf_max_serialized_result_bytes
            )
        )
    except ParsingError as exc:
        connection.send_bytes(
            _serialize_error(
                exc.code,
                str(exc),
                int(settings_data.get("pdf_max_serialized_result_bytes", 1024)),
            )
        )
    except MemoryError:
        connection.send_bytes(
            _serialize_error(
                "parser_memory_limit_exceeded",
                "PDF parser exceeded its memory limit",
                int(settings_data.get("pdf_max_serialized_result_bytes", 1024)),
            )
        )
    except BaseException:
        try:
            connection.send_bytes(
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


def _receive_response(
    connection: Connection,
    maximum_bytes: int,
    output: queue.Queue[tuple[str, object]],
) -> None:
    try:
        response = connection.recv_bytes(maxlength=maximum_bytes)
        if not response or len(response) > maximum_bytes:
            raise ParserProcessError("PDF parser response exceeded its size limit")
        response_type, body = response[:1], response[1:]
        if response_type == _SUCCESS_RESPONSE:
            document = ParsedDocument.model_validate_json(body)
            output.put_nowait(("success", document))
            return
        if response_type == _ERROR_RESPONSE:
            error = json.loads(body.decode("utf-8"))
            code = error.get("code")
            message = error.get("message")
            if not isinstance(code, str) or not isinstance(message, str):
                raise ParserProcessError("PDF parser returned an invalid error response")
            output.put_nowait(("error", (code, message)))
            return
        raise ParserProcessError("PDF parser returned an invalid response")
    except BaseException as exc:
        failure = (
            exc
            if isinstance(exc, ParsingError)
            else ParserProcessError("PDF parser response transfer failed")
        )
        try:
            output.put_nowait(("failure", failure))
        except queue.Full:
            pass


def _raise_worker_error(code: str, message: str) -> None:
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


def _stop_process(process: multiprocessing.Process) -> None:
    try:
        alive = process.is_alive()
    except (AssertionError, ValueError):
        return
    if not alive:
        process.join(timeout=0)
        return
    process.terminate()
    process.join(timeout=0.1)
    if process.is_alive():
        process.kill()
        process.join(timeout=0.1)


class PyMuPDFParser:
    """Run digital PDF extraction in a time- and memory-bounded subprocess."""

    def __init__(self, settings: ParsingSettings) -> None:
        self.settings = settings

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
        process = context.Process(
            target=_pdf_worker,
            args=(
                send_connection,
                document_id,
                content,
                self.settings.model_dump(mode="python"),
                source_version,
            ),
            name="rag-pdf-parser",
            daemon=True,
        )
        try:
            process.start()
        except Exception as exc:
            receive_connection.close()
            send_connection.close()
            raise ParserProcessError("PDF parser subprocess could not start") from exc
        send_connection.close()
        if time.monotonic() >= deadline:
            receive_connection.close()
            _stop_process(process)
            raise ParsingTimeoutError()

        responses: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)
        receiver = threading.Thread(
            target=_receive_response,
            args=(
                receive_connection,
                self.settings.pdf_max_serialized_result_bytes,
                responses,
            ),
            name="rag-pdf-response-receiver",
            daemon=True,
        )
        receiver.start()
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ParsingTimeoutError()
            try:
                response_type, response_value = responses.get(timeout=remaining)
            except queue.Empty as exc:
                raise ParsingTimeoutError() from exc

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ParsingTimeoutError()
            process.join(timeout=remaining)
            if process.is_alive():
                raise ParsingTimeoutError()

            if response_type == "failure":
                if isinstance(response_value, ParsingError):
                    raise response_value
                raise ParserProcessError()
            if response_type == "error":
                code, message = response_value
                _raise_worker_error(str(code), str(message))
            if response_type != "success" or not isinstance(
                response_value, ParsedDocument
            ):
                raise ParserProcessError("PDF parser returned an invalid response")
            return response_value
        finally:
            receive_connection.close()
            _stop_process(process)
            receiver.join(timeout=0.1)
