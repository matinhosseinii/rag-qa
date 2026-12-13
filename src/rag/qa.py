"""Single-turn grounded QA orchestration."""

import asyncio
import logging
import math
import re
from dataclasses import replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, computed_field

from rag.config import Settings
from rag.generation import (
    AnswerStatus, GenerationRateLimited, InvalidModelOutput, ModelAnswer, create_generation_provider,
    prompt_token_bound, require_context_fit, GenerationUnavailable,
)
from rag.mock_kb.models import DocumentType
from rag.retrieval import (
    AuthorizedEvidence, ChunkId, ExtractionSources, SearchRequest, retrieve_evidence, revalidate_evidence,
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


def select_evidence(settings: Settings, evidence: AuthorizedEvidence, query: str = "") -> AuthorizedEvidence:
    selected = []
    seen = set()
    per_document = {}
    remaining = settings.generation_max_context_characters
    for chunk in evidence.chunks:
        identity = chunk.identity
        key = (identity.key, identity.chunk_id)
        length = len(chunk.hit.text)
        if key in seen or per_document.get(identity.key, 0) >= 2 or length > remaining:
            continue
        records = [{"id": f"E{i}", "text": item.hit.text}
                   for i, item in enumerate([*selected, chunk], 1)]
        if (settings.generation_provider == "ollama" and
                prompt_token_bound(settings, query, records) + settings.generation_max_output_tokens > settings.ollama_num_ctx):
            continue
        seen.add(key)
        per_document[identity.key] = per_document.get(identity.key, 0) + 1
        remaining -= length
        selected.append(chunk)
        if len(selected) == settings.generation_max_context_chunks:
            break
    return replace(evidence, chunks=tuple(selected))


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


async def ask(settings: Settings, request: SearchRequest, user_id: UUID, deadline: float) -> QAResponse:
    response, _ = await ask_with_manifest(settings, request, user_id, deadline)
    return response


async def ask_with_manifest(settings: Settings, request: SearchRequest, user_id: UUID, deadline: float,
                            *, recheck_context=None):
    loop = asyncio.get_running_loop()
    generation_cutoff = deadline - settings.qa_final_check_reserve_seconds
    async with asyncio.timeout_at(generation_cutoff):
        retrieved = await retrieve_evidence(settings, request, user_id)
        if not retrieved.chunks:
            return _abstain(request.query, "system"), {}
        require_context_fit(settings, request.query, [])
        evidence = select_evidence(settings, retrieved, request.query)
        if not evidence.chunks:
            raise GenerationUnavailable("evidence_exceeds_context_budget")
        manifest = {f"E{i}": chunk for i, chunk in enumerate(evidence.chunks, 1)}
        records = [{"id": label, "text": chunk.hit.text} for label, chunk in manifest.items()]
        malformed = rate_retries = 0
        wait_spent = 0.0
        async with create_generation_provider(settings) as provider:
            while True:
                await revalidate_evidence(settings, user_id, evidence)
                if recheck_context is not None:
                    await recheck_context()
                if loop.time() >= generation_cutoff:
                    raise TimeoutError
                try:
                    generated = await provider.generate(request.query, records)
                    result = render_answer(request.query, generated, manifest)
                    break
                except InvalidModelOutput:
                    if malformed >= settings.generation_malformed_max_retries:
                        raise
                    malformed += 1
                    logger.info("qa_generation_retry category=invalid_output")
                except GenerationRateLimited as exc:
                    delay = _retry_delay(exc.retry_after, rate_retries)
                    if (rate_retries >= settings.generation_rate_limit_max_retries
                            or wait_spent + delay > settings.generation_rate_limit_max_wait_seconds
                            or loop.time() + delay >= generation_cutoff):
                        raise
                    rate_retries += 1
                    wait_spent += delay
                    logger.info("qa_generation_retry category=rate_limit")
                    await asyncio.sleep(delay)
    await revalidate_evidence(settings, user_id, evidence)
    if recheck_context is not None:
        await recheck_context()
    return result, manifest
