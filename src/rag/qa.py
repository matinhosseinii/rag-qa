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
from rag.grounded_generation import (
    Citation, QAResponse, OCR_WARNING, ocr_warning_for_citations,
    _persian, _abstain, render_answer, _retry_delay, generate_validated,
)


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
        async def on_attempt():
            await revalidate_evidence(settings, user_id, evidence)
            if recheck_context is not None:
                await recheck_context()

        _, result = await generate_validated(
            settings, request.query, records, manifest, generation_cutoff,
            provider_factory=create_generation_provider, on_attempt=on_attempt,
            renderer=render_answer, retry_delay=_retry_delay,
        )
    await revalidate_evidence(settings, user_id, evidence)
    if recheck_context is not None:
        await recheck_context()
    return result, manifest
