from __future__ import annotations

import asyncio
import logging
import math
import random
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Callable
from uuid import UUID

from sqlalchemy.orm import Session

from rag.config import Settings
from rag.embedding import EmbeddingError, EmbeddingProvider, EmbeddingRateLimitError
from rag.index_repository import IndexRepository
from rag.index_models import IngestionBootstrap
from rag.mock_kb.client import MockKBClient
from rag.mock_kb.errors import MockKBError, MockKBNotFoundError
from rag.mock_kb.models import AttachmentMetadata, ChangeEvent, DocumentKey, DocumentMetadata, DocumentType, PageMetadata
from rag.parsing import MarkdownParser, ParsingError, PyMuPDFParser, StructureAwareChunker
from rag.qdrant import QdrantIndexError, VersionedQdrantIndex

logger = logging.getLogger(__name__)


class IngestionError(Exception):
    code = "ingestion_failed"


class SourceChangedError(IngestionError):
    code = "source_changed"


class UnsupportedChangeEventError(IngestionError):
    code = "unsupported_change_event"


class EmbeddingRateLimitExhaustedError(IngestionError):
    code = "embedding_rate_limit_exhausted"


def source_version(metadata: DocumentMetadata) -> str:
    return str(metadata.version) if isinstance(metadata, PageMetadata) else str(metadata.id)


def safe_metadata(metadata: DocumentMetadata) -> dict:
    if isinstance(metadata, PageMetadata):
        return {"space_id": str(metadata.space_id), "parent_id": str(metadata.parent_id) if metadata.parent_id else None, "title": metadata.title, "updated_at": metadata.updated_at.isoformat()}
    return {"page_id": str(metadata.page_id), "filename": metadata.filename, "content_type": metadata.content_type, "size_bytes": metadata.size_bytes, "created_at": metadata.created_at.isoformat()}


def error_code(exc: BaseException) -> str:
    if isinstance(exc, IngestionError): return exc.code
    if isinstance(exc, MockKBNotFoundError): return "source_not_found"
    if isinstance(exc, MockKBError): return "mock_kb_unavailable"
    if isinstance(exc, ParsingError): return exc.code
    if isinstance(exc, EmbeddingError): return exc.code
    if isinstance(exc, QdrantIndexError): return "qdrant_failed"
    return "internal_error"


@dataclass(slots=True)
class IngestionService:
    settings: Settings
    mock_kb: MockKBClient
    embeddings: EmbeddingProvider
    qdrant: VersionedQdrantIndex
    session_factory: Callable[[], Session]
    _last_embedding_request_started: float | None = field(
        default=None, init=False, repr=False
    )

    @staticmethod
    def _retry_after_seconds(value: str | None) -> float | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            return None
        try:
            seconds = float(value)
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(value)
                if retry_at.tzinfo is None:
                    return None
                seconds = (retry_at - datetime.now(UTC)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                return None
        if not math.isfinite(seconds):
            return None
        if seconds < 0:
            return 0.0
        return seconds

    async def _respect_embedding_interval(self) -> None:
        interval = self.settings.embedding_min_request_interval_seconds
        if interval <= 0 or self._last_embedding_request_started is None:
            return
        remaining = interval - (time.monotonic() - self._last_embedding_request_started)
        if remaining > 0:
            await asyncio.sleep(remaining)

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        retries = 0
        cumulative_wait = 0.0
        while True:
            await self._respect_embedding_interval()
            self._last_embedding_request_started = time.monotonic()
            try:
                return await self.embeddings.embed_documents(texts)
            except EmbeddingRateLimitError as exc:
                if retries >= self.settings.embedding_rate_limit_max_retries:
                    raise EmbeddingRateLimitExhaustedError() from exc
                retry_after = self._retry_after_seconds(exc.retry_after)
                if retry_after is None:
                    exponential = min(
                        self.settings.embedding_rate_limit_max_delay_seconds,
                        self.settings.embedding_rate_limit_base_delay_seconds
                        * (2**retries),
                    )
                    retry_after = min(
                        self.settings.embedding_rate_limit_max_delay_seconds,
                        exponential
                        + random.uniform(
                            0.0,
                            exponential
                            * self.settings.embedding_rate_limit_jitter_ratio,
                        ),
                    )
                remaining_budget = (
                    self.settings.embedding_rate_limit_max_cumulative_wait_seconds
                    - cumulative_wait
                )
                # Never retry sooner than a valid provider Retry-After value.
                if retry_after > remaining_budget:
                    raise EmbeddingRateLimitExhaustedError() from exc
                retries += 1
                cumulative_wait += retry_after
                if retry_after > 0:
                    await asyncio.sleep(retry_after)

    def _repository(self) -> tuple[Session, IndexRepository]:
        session = self.session_factory()
        return session, IndexRepository(session)

    async def index_document(self, key: DocumentKey) -> None:
        generation_id = None
        session, repository = self._repository()
        try:
            metadata = await self.mock_kb.get_document(key)
            if metadata.deleted_at is not None:
                repository.mark_deleted(key.type.value, key.id)
                return
            version = source_version(metadata)
            if repository.is_current(key.type.value, key.id, version, self.embeddings.identity.fingerprint):
                return
            generation = repository.begin_generation(key.type.value, key.id, version, safe_metadata(metadata), self.embeddings.identity.fingerprint)
            generation_id = generation.id
            content = await self.mock_kb.get_document_content(key)
            if key.type is DocumentType.PAGE:
                parsed = MarkdownParser(self.settings.parsing).parse(key.id, content, source_version=version)
            else:
                if not isinstance(metadata, AttachmentMetadata) or metadata.content_type != "application/pdf":
                    raise IngestionError("unsupported attachment")
                parser = PyMuPDFParser(self.settings.parsing)
                parsed = await asyncio.to_thread(
                    parser.parse,
                    key.id,
                    content,
                    source_version=version,
                )
            chunks = StructureAwareChunker(self.settings.parsing).chunk(parsed)
            vectors: list[list[float]] = []
            for start in range(0, len(chunks), self.settings.embedding_batch_size):
                vectors.extend(
                    await self._embed_batch(
                        [
                            chunk.text
                            for chunk in chunks[
                                start : start + self.settings.embedding_batch_size
                            ]
                        ]
                    )
                )
            await self.qdrant.ensure_collection(self.embeddings.identity.fingerprint)
            await self.qdrant.upsert_chunks(document_type=key.type.value, document_id=key.id, generation_id=generation.id, source_version=version, fingerprint=self.embeddings.identity.fingerprint, chunks=chunks, vectors=vectors)
            await self.qdrant.verify_generation(
                generation.id,
                [chunk.chunk_id for chunk in chunks],
                self.embeddings.identity.fingerprint,
            )
            repository.complete_generation(generation.id, len(chunks))
            current = await self.mock_kb.get_document(key)
            if current.deleted_at is not None or source_version(current) != version:
                raise SourceChangedError()
            repository.activate_generation(generation.id, version)
            if self.settings.ingestion_cleanup_obsolete_generations:
                for obsolete_id in repository.obsolete_generations(generation.document_id, self.embeddings.identity.fingerprint):
                    await self._best_effort_delete(obsolete_id)
            logger.info("Indexed document type=%s id=%s generation=%s chunks=%d", key.type.value, key.id, generation.id, len(chunks))
        except MockKBNotFoundError:
            repository.mark_deleted(key.type.value, key.id)
            if generation_id is not None:
                await self._best_effort_delete(generation_id)
        except Exception as exc:
            code = error_code(exc)
            if generation_id is not None:
                repository.fail_generation(generation_id, code)
                await self._best_effort_delete(generation_id)
            logger.warning("Document indexing failed type=%s id=%s code=%s", key.type.value, key.id, code)
            raise
        finally:
            session.close()

    async def _best_effort_delete(self, generation_id) -> None:
        try:
            await self.qdrant.delete_generation(generation_id)
        except QdrantIndexError:
            logger.warning("Generation cleanup deferred generation=%s", generation_id)

    async def bootstrap(self) -> None:
        checkpoint_page = await self.mock_kb.get_changes(after=0, limit=1)
        session, repository = self._repository()
        bootstrap = repository.get_or_create_bootstrap(checkpoint_page.checkpoint)
        bootstrap_id = bootstrap.id
        status = bootstrap.status.value
        cursor = bootstrap.scan_cursor
        session.close()
        if status == "complete":
            # A restart performs one bounded reconciliation from the durable
            # checkpoint. This closes source-verification races without adding
            # Commit 5 polling or webhook behavior.
            await self.replay(bootstrap_id)
            return
        if status == "scanning":
            while True:
                page = await self.mock_kb.list_documents(cursor=cursor, limit=self.settings.ingestion_document_page_size)
                for metadata in page.items:
                    await self.index_document(DocumentKey(type=metadata.type, id=metadata.id))
                cursor = page.next_cursor
                session, repository = self._repository()
                repository.save_scan_progress(bootstrap_id, cursor, len(page.items))
                session.close()
                if cursor is None:
                    break
        await self.replay(bootstrap_id)

    async def replay(self, bootstrap_id) -> None:
        session, repository = self._repository()
        bootstrap = session.get(IngestionBootstrap, bootstrap_id)
        if bootstrap is None:
            session.close()
            raise IngestionError("bootstrap state is missing")
        after = bootstrap.durable_checkpoint
        session.close()
        while True:
            page = await self.mock_kb.get_changes(after=after, limit=self.settings.ingestion_change_page_size)
            for event in page.items:
                try:
                    if event.sequence <= after:
                        raise IngestionError(
                            "change feed contains duplicate or backward progress"
                        )
                    await self._process_event(bootstrap_id, event)
                except Exception as exc:
                    session, repository = self._repository()
                    repository.record_change_failure(event, error_code(exc))
                    session.close()
                    raise
                session, repository = self._repository()
                repository.advance_checkpoint(bootstrap_id, event.sequence)
                session.close()
                after = event.sequence
            if page.items:
                # Confirm the boundary with another fetch. Events arriving during
                # replay are therefore processed before bootstrap completion.
                continue
            if page.next_after != after or page.checkpoint != after:
                raise IngestionError("empty change page does not confirm replay boundary")
            if not page.items:
                session, repository = self._repository()
                repository.complete_bootstrap(bootstrap_id)
                session.close()
                return

    async def _process_event(self, bootstrap_id, event: ChangeEvent) -> None:
        resource = event.resource_type.lower().replace("-", "_")
        normalized_event = event.event_type.lower().replace("-", "_")
        action = normalized_event.split(".")[-1]
        permission_action = any(
            token in normalized_event
            for token in ("permission", "restriction", "access")
        )
        if resource in {"group", "groups", "user", "users", "service_account", "service_accounts", "serviceaccount"}:
            # These events affect authorization, not indexed content. Commit 6
            # must still perform authoritative permission/user checks; the
            # durable barrier makes the invalidation explicit and auditable.
            session, repository = self._repository()
            repository.note_authorization_change(bootstrap_id, event.sequence)
            session.close()
            return
        if resource in {"space", "spaces"}:
            if permission_action or action in {"deleted", "removed", "archived"}:
                await self._invalidate_and_rescan("space_access_changed")
            elif action not in {"created", "updated", "renamed", "restored"}:
                raise UnsupportedChangeEventError()
            session, repository = self._repository()
            repository.note_authorization_change(bootstrap_id, event.sequence)
            session.close()
            return
        if resource in {"permission", "permissions", "document_permission", "document_permissions", "access_rule", "access_rules"}:
            await self._invalidate_and_rescan("permission_changed")
            session, repository = self._repository()
            repository.note_authorization_change(bootstrap_id, event.sequence)
            session.close()
            return
        try:
            document_type = DocumentType(
                {"pages": "page", "attachments": "attachment"}.get(resource, resource)
            )
        except ValueError as exc:
            raise UnsupportedChangeEventError() from exc
        key = DocumentKey(type=document_type, id=event.resource_id)
        if action in {"deleted", "removed", "archived"}:
            session, repository = self._repository()
            repository.mark_deleted(document_type.value, event.resource_id)
            session.close()
            return
        if action not in {
            "created", "updated", "restored", "replaced",
            "permission_changed", "permissions_updated", "restrictions_updated",
        } and not permission_action:
            raise UnsupportedChangeEventError()
        session, repository = self._repository()
        repository.exclude_for_update(document_type.value, event.resource_id)
        session.close()
        await self.index_document(key)
        if permission_action:
            session, repository = self._repository()
            repository.note_authorization_change(bootstrap_id, event.sequence)
            session.close()

    async def _invalidate_and_rescan(self, code: str) -> None:
        session, repository = self._repository()
        repository.invalidate_all_documents(code)
        session.close()
        cursor = None
        seen: set[tuple[str, UUID]] = set()
        while True:
            page = await self.mock_kb.list_documents(
                cursor=cursor, limit=self.settings.ingestion_document_page_size
            )
            for metadata in page.items:
                seen.add((metadata.type.value, metadata.id))
                await self.index_document(
                    DocumentKey(type=metadata.type, id=metadata.id)
                )
            cursor = page.next_cursor
            if cursor is None:
                session, repository = self._repository()
                repository.mark_unseen_deleted(seen)
                session.close()
                return
