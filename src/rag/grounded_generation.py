"""Shared grounded generation without retrieval, databases or permission clients."""
import asyncio
import logging
import math
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, computed_field
from rag.evidence_types import ChunkId, ExtractionSources
from rag.mock_kb.models import DocumentType
from rag.generation import (
    AnswerStatus, GenerationRateLimited, InvalidModelOutput, ModelAnswer, create_generation_provider,
)

logger = logging.getLogger(__name__)
_INLINE_CITATION = re.compile(r"\[\s*E\d+\b", re.IGNORECASE)
OCR_WARNING = (
    "بخشی از این پاسخ بر اساس متن استخراج‌شده با OCR تهیه شده است و ممکن است شامل خطا باشد. "
    "برای اطمینان از جزئیات، به‌ویژه تاریخ‌ها، اعداد و مفاد قرارداد، اصل سند را بررسی کنید."
)


class Citation(BaseModel):
    citation_id: str
    document_type: DocumentType
    document_id: UUID
    chunk_id: ChunkId
    title: str | None = None
    filename: str | None = None
    heading_path: list[str]
    page_number: int | None = None
    page_numbers: list[int] | None = None
    extraction_sources: ExtractionSources = None


def ocr_warning_for_citations(citations: list[Citation]) -> str | None:
    return OCR_WARNING if any("ocr" in (item.extraction_sources or ()) for item in citations) else None


class QAResponse(BaseModel):
    status: AnswerStatus
    answer: str
    generation_source: Literal["llm", "system"]
    citations: list[Citation]

    @computed_field
    @property
    def ocr_warning(self) -> str | None:
        # Read-only output derived from the actual trusted citation list. It is
        # neither a model-generated claim nor a second persistent source of truth.
        return ocr_warning_for_citations(self.citations)


def _persian(query: str) -> bool:
    return bool(re.search(r"[\u0600-\u06ff]", query))


def _abstain(query: str, source: Literal["llm", "system"]) -> QAResponse:
    return QAResponse(
        status="insufficient_evidence", generation_source=source, citations=[],
        answer=("شواهد مجاز برای پاسخ کافی نیست." if _persian(query)
                else "There is not enough authorized evidence to answer."),
    )


def render_answer(query: str, output: ModelAnswer, manifest: dict) -> QAResponse:
    if output.status == "insufficient_evidence":
        if output.statements:
            raise InvalidModelOutput("abstention_has_claims")
        return _abstain(query, "llm")
    if not output.statements:
        raise InvalidModelOutput("missing_claims")

    refs = set()
    lines = []
    sides = set()
    for statement in output.statements:
        text = statement.text.strip()
        ids = statement.evidence_ids
        if not text or _INLINE_CITATION.search(text):
            raise InvalidModelOutput("invalid_statement_text")
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= manifest.keys():
            raise InvalidModelOutput("unresolvable_citations")
        refs.update(ids)
        sides.add(frozenset(ids))
        lines.append(text + " " + " ".join(f"[{label}]" for label in ids))
    if output.status == "conflicting_evidence":
        if len(sides) < 2:
            raise InvalidModelOutput("missing_conflicting_sources")
        lines.insert(0, "منابع با یکدیگر اختلاف دارند." if _persian(query) else "The sources disagree.")
    if output.status == "partial":
        lines.append("برای بخش‌های دیگر شواهد کافی نیست." if _persian(query)
                     else "The evidence does not answer the remaining parts.")
    citations = [
        Citation(citation_id=label, **chunk.hit.model_dump(exclude={"text"}))
        for label, chunk in manifest.items() if label in refs
    ]
    return QAResponse(status=output.status, answer="\n".join(lines),
                      generation_source="llm", citations=citations)


def _retry_delay(value: str | None, retries: int) -> float:
    if value:
        try:
            seconds = float(value)
        except ValueError:
            try:
                date = parsedate_to_datetime(value)
                if date.tzinfo is None:
                    return float("inf")
                seconds = (date - datetime.now(UTC)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                return float("inf")
        return max(0.0, seconds) if math.isfinite(seconds) else float("inf")
    return float(2**retries)



async def generate_validated(settings, query, records, manifest, generation_cutoff, *,
                             provider_factory=None, on_attempt=None, observer=None,
                             renderer=render_answer, retry_delay=_retry_delay):
    """Production QA retry loop; optional callbacks preserve permission rechecks.

    Callers own the overall timeout, fixed manifest and empty-evidence short circuit.
    The observer receives decoded outputs/events, never provider response bodies.
    """
    loop = asyncio.get_running_loop()
    malformed = rate_retries = 0
    wait_spent = 0.0
    factory = provider_factory or create_generation_provider
    async with factory(settings) as provider:
        while True:
            if on_attempt is not None:
                await on_attempt()
            if loop.time() >= generation_cutoff:
                raise TimeoutError
            if observer is not None:
                observer('attempt', None)
            try:
                generated = await provider.generate(query, records)
                if observer is not None:
                    observer('output', generated)
                result = renderer(query, generated, manifest)
                return generated, result
            except InvalidModelOutput as exc:
                if observer is not None:
                    observer('invalid_output', exc)
                if malformed >= settings.generation_malformed_max_retries:
                    raise
                malformed += 1
                logger.info('qa_generation_retry category=invalid_output')
            except GenerationRateLimited as exc:
                if observer is not None:
                    observer('rate_limit', exc)
                delay = retry_delay(exc.retry_after, rate_retries)
                if (rate_retries >= settings.generation_rate_limit_max_retries
                        or wait_spent + delay > settings.generation_rate_limit_max_wait_seconds
                        or loop.time() + delay >= generation_cutoff):
                    raise
                rate_retries += 1
                wait_spent += delay
                logger.info('qa_generation_retry category=rate_limit')
                await asyncio.sleep(delay)
