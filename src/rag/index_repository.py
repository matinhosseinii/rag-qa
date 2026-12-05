from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from rag.index_models import (
    BootstrapStatus,
    ChangeFeedFailure,
    DocumentState,
    GenerationStatus,
    IndexedDocument,
    IndexGeneration,
    IngestionBootstrap,
    SynchronizationWakeup,
    WebhookDelivery,
)


class StaleGenerationError(Exception):
    pass


class LifecycleError(Exception):
    pass


class IndexRepository:
    """All lifecycle mutations lock the document row and commit atomically."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def _lock(self, value: int) -> None:
        signed = value & ((1 << 63) - 1)
        self.session.execute(select(func.pg_advisory_xact_lock(signed)))

    def begin_generation(
        self, document_type: str, source_id: uuid.UUID, source_version: str,
        metadata: dict, embedding_fingerprint: str,
    ) -> IndexGeneration:
        self._lock(source_id.int)
        document = self.session.scalar(
            select(IndexedDocument).where(
                IndexedDocument.document_type == document_type,
                IndexedDocument.source_id == source_id,
            ).with_for_update()
        )
        if document is None:
            document = IndexedDocument(
                document_type=document_type, source_id=source_id,
                source_version=source_version, source_metadata=metadata,
                state=DocumentState.UPDATING,
            )
            self.session.add(document)
            self.session.flush()
        else:
            # Exclusion is immediate: retrieval can only use READY + active id.
            if document.active_generation_id is not None:
                previous = self.session.get(IndexGeneration, document.active_generation_id)
                if previous is not None:
                    previous.status = GenerationStatus.OBSOLETE
            if document.pending_generation_id is not None:
                abandoned = self.session.get(IndexGeneration, document.pending_generation_id)
                if abandoned is not None:
                    abandoned.status = GenerationStatus.OBSOLETE
                    abandoned.failure_code = "worker_restarted"
            document.state = DocumentState.UPDATING
            document.active_generation_id = None
            document.source_version = source_version
            document.source_metadata = metadata
            document.failure_code = None
            document.last_attempt_at = datetime.now(UTC)
        generation = IndexGeneration(
            document_id=document.id, source_version=source_version,
            embedding_fingerprint=embedding_fingerprint,
            status=GenerationStatus.INDEXING,
        )
        self.session.add(generation)
        self.session.flush()
        document.pending_generation_id = generation.id
        self.session.commit()
        return generation

    def exclude_for_update(self, document_type: str, source_id: uuid.UUID) -> None:
        self._lock(source_id.int)
        document = self.session.scalar(
            select(IndexedDocument).where(
                IndexedDocument.document_type == document_type,
                IndexedDocument.source_id == source_id,
            ).with_for_update()
        )
        if document is not None:
            if document.active_generation_id is not None:
                active = self.session.get(IndexGeneration, document.active_generation_id)
                if active is not None:
                    active.status = GenerationStatus.OBSOLETE
            document.state = DocumentState.UPDATING
            document.active_generation_id = None
            document.failure_code = None
            self.session.commit()

    def is_current(self, document_type: str, source_id: uuid.UUID, source_version: str, fingerprint: str) -> bool:
        document = self.session.scalar(select(IndexedDocument).where(IndexedDocument.document_type == document_type, IndexedDocument.source_id == source_id))
        if document is None or document.state is not DocumentState.READY or document.source_version != source_version or document.active_generation_id is None:
            return False
        generation = self.session.get(IndexGeneration, document.active_generation_id)
        return generation is not None and generation.status is GenerationStatus.ACTIVE and generation.embedding_fingerprint == fingerprint

    def complete_generation(self, generation_id: uuid.UUID, chunk_count: int) -> None:
        generation = self.session.get(IndexGeneration, generation_id)
        if generation is None:
            raise LifecycleError("generation is missing")
        document = self.session.scalar(
            select(IndexedDocument).where(
                IndexedDocument.id == generation.document_id
            ).with_for_update()
        )
        self.session.refresh(generation)
        if (
            document is None
            or document.pending_generation_id != generation.id
            or generation.status is not GenerationStatus.INDEXING
        ):
            self.session.rollback()
            raise StaleGenerationError("generation was superseded before completion")
        generation.expected_chunk_count = chunk_count
        generation.indexed_chunk_count = chunk_count
        generation.status = GenerationStatus.COMPLETE
        generation.completed_at = datetime.now(UTC)
        self.session.commit()

    def activate_generation(
        self, generation_id: uuid.UUID, authoritative_source_version: str
    ) -> None:
        generation = self.session.get(IndexGeneration, generation_id)
        if generation is None:
            raise LifecycleError("generation is missing")
        document = self.session.scalar(
            select(IndexedDocument).where(IndexedDocument.id == generation.document_id).with_for_update()
        )
        self.session.refresh(generation)
        if document is None or document.pending_generation_id != generation.id:
            raise StaleGenerationError("generation is no longer pending")
        if generation.source_version != authoritative_source_version or document.source_version != authoritative_source_version:
            raise StaleGenerationError("source changed while indexing")
        if generation.status is not GenerationStatus.COMPLETE or generation.expected_chunk_count != generation.indexed_chunk_count:
            raise LifecycleError("generation is incomplete")
        previous = document.active_generation_id
        document.active_generation_id = generation.id
        document.pending_generation_id = None
        document.state = DocumentState.READY
        document.failure_code = None
        generation.status = GenerationStatus.ACTIVE
        generation.activated_at = datetime.now(UTC)
        if previous is not None and previous != generation.id:
            old = self.session.get(IndexGeneration, previous)
            if old is not None:
                old.status = GenerationStatus.OBSOLETE
        self.session.commit()

    def fail_generation(self, generation_id: uuid.UUID, code: str) -> bool:
        generation = self.session.get(IndexGeneration, generation_id)
        if generation is None:
            return False
        document = self.session.scalar(
            select(IndexedDocument).where(IndexedDocument.id == generation.document_id).with_for_update()
        )
        self.session.refresh(generation)
        if document is None or document.pending_generation_id != generation.id:
            self.session.rollback()
            return False
        if generation.status not in {GenerationStatus.INDEXING, GenerationStatus.COMPLETE}:
            self.session.rollback()
            return False
        generation.status = GenerationStatus.FAILED
        generation.failure_code = code[:64]
        document.state = DocumentState.FAILED
        document.active_generation_id = None
        document.pending_generation_id = None
        document.failure_code = code[:64]
        document.retry_count += 1
        self.session.commit()
        return True

    def mark_deleted(self, document_type: str, source_id: uuid.UUID) -> None:
        self._lock(source_id.int)
        document = self.session.scalar(
            select(IndexedDocument).where(
                IndexedDocument.document_type == document_type,
                IndexedDocument.source_id == source_id,
            ).with_for_update()
        )
        if document is None:
            document = IndexedDocument(
                document_type=document_type, source_id=source_id,
                source_metadata={}, state=DocumentState.DELETED,
            )
            self.session.add(document)
        else:
            if document.active_generation_id is not None:
                active = self.session.get(IndexGeneration, document.active_generation_id)
                if active is not None:
                    active.status = GenerationStatus.OBSOLETE
            if document.pending_generation_id is not None:
                pending = self.session.get(IndexGeneration, document.pending_generation_id)
                if pending is not None:
                    pending.status = GenerationStatus.FAILED
                    pending.failure_code = "source_not_found"
            document.state = DocumentState.DELETED
            document.active_generation_id = None
            document.pending_generation_id = None
            document.failure_code = None
        self.session.commit()

    def obsolete_generations(self, document_id: uuid.UUID, fingerprint: str) -> list[uuid.UUID]:
        return list(self.session.scalars(select(IndexGeneration.id).where(IndexGeneration.document_id == document_id, IndexGeneration.embedding_fingerprint == fingerprint, IndexGeneration.status == GenerationStatus.OBSOLETE)))

    def invalidate_all_documents(self, code: str, *, commit: bool = True) -> None:
        documents = list(
            self.session.scalars(select(IndexedDocument).with_for_update())
        )
        for document in documents:
            for generation_id in (
                document.active_generation_id,
                document.pending_generation_id,
            ):
                if generation_id is not None:
                    generation = self.session.get(IndexGeneration, generation_id)
                    if generation is not None:
                        generation.status = GenerationStatus.OBSOLETE
                        generation.failure_code = code[:64]
            document.state = DocumentState.UPDATING
            document.active_generation_id = None
            document.pending_generation_id = None
            document.failure_code = code[:64]
        if commit:
            self.session.commit()

    def mark_unseen_deleted(self, seen: set[tuple[str, uuid.UUID]]) -> None:
        documents = list(
            self.session.scalars(
                select(IndexedDocument).where(
                    IndexedDocument.state == DocumentState.UPDATING
                ).with_for_update()
            )
        )
        for document in documents:
            if (document.document_type, document.source_id) not in seen:
                document.state = DocumentState.DELETED
                document.active_generation_id = None
                document.pending_generation_id = None
                document.failure_code = None
        self.session.commit()

    def resumable_documents(self) -> list[IndexedDocument]:
        return list(self.session.scalars(select(IndexedDocument).where(IndexedDocument.state.in_([DocumentState.UPDATING, DocumentState.FAILED]))))

    def get_or_create_bootstrap(self, checkpoint: int) -> IngestionBootstrap:
        self._lock(0x524147424F4F54)
        bootstrap = self.session.scalar(select(IngestionBootstrap).order_by(IngestionBootstrap.created_at.desc()).limit(1).with_for_update())
        if bootstrap is None:
            bootstrap = IngestionBootstrap(status=BootstrapStatus.SCANNING, initial_checkpoint=checkpoint, durable_checkpoint=checkpoint)
            self.session.add(bootstrap)
            self.session.commit()
        return bootstrap

    def save_scan_progress(self, bootstrap_id: uuid.UUID, cursor: str | None, count: int) -> None:
        bootstrap = self.session.get(IngestionBootstrap, bootstrap_id)
        assert bootstrap is not None
        bootstrap.scan_cursor = cursor
        bootstrap.scanned_count += count
        if cursor is None:
            bootstrap.status = BootstrapStatus.REPLAYING
        self.session.commit()

    def advance_checkpoint(self, bootstrap_id: uuid.UUID, sequence: int) -> None:
        bootstrap = self.session.scalar(
            select(IngestionBootstrap).where(
                IngestionBootstrap.id == bootstrap_id
            ).with_for_update()
        )
        if bootstrap is None:
            raise LifecycleError("bootstrap is missing")
        if sequence <= bootstrap.durable_checkpoint:
            raise LifecycleError("checkpoint must advance strictly")
        bootstrap.durable_checkpoint = sequence
        self.session.query(ChangeFeedFailure).filter(ChangeFeedFailure.sequence == sequence).delete()
        self.session.commit()

    def note_authorization_change(self, bootstrap_id: uuid.UUID, sequence: int) -> None:
        bootstrap = self.session.scalar(
            select(IngestionBootstrap).where(
                IngestionBootstrap.id == bootstrap_id
            ).with_for_update()
        )
        if bootstrap is None:
            raise LifecycleError("bootstrap is missing")
        bootstrap.authorization_checkpoint = max(
            bootstrap.authorization_checkpoint, sequence
        )
        self.session.commit()

    def record_change_failure(self, event, code: str) -> None:
        failure = self.session.get(ChangeFeedFailure, event.sequence)
        if failure is None:
            failure = ChangeFeedFailure(sequence=event.sequence, event_type=event.event_type, resource_type=event.resource_type, resource_id=event.resource_id, error_code=code[:64])
            self.session.add(failure)
        else:
            failure.attempts += 1
            failure.error_code = code[:64]
            failure.last_attempt_at = datetime.now(UTC)
        self.session.commit()

    def complete_bootstrap(self, bootstrap_id: uuid.UUID) -> None:
        bootstrap = self.session.get(IngestionBootstrap, bootstrap_id)
        assert bootstrap is not None
        bootstrap.status = BootstrapStatus.COMPLETE
        bootstrap.completed_at = datetime.now(UTC)
        self.session.commit()

    def record_webhook_wakeup(
        self,
        delivery_id: uuid.UUID,
        notified_checkpoint: int,
        *,
        retention_seconds: int,
        max_records: int,
    ) -> bool:
        """Durably deduplicate a delivery and coalesce it into one wake-up row.

        The notified checkpoint is only diagnostic metadata. It is
        never copied to the authoritative ingestion checkpoint.
        """
        # Serialize pruning and inserts in the same order across receivers.
        wakeup = self.session.get(SynchronizationWakeup, 1, with_for_update=True)
        if wakeup is None:
            raise LifecycleError("synchronization wake-up row is missing")
        inserted = self.session.execute(
            insert(WebhookDelivery)
            .values(
                delivery_id=delivery_id,
                notified_checkpoint=notified_checkpoint,
                received_at=func.clock_timestamp(),
            )
            .on_conflict_do_nothing(index_elements=[WebhookDelivery.delivery_id])
            .returning(WebhookDelivery.delivery_id)
        ).scalar_one_or_none()
        if inserted is None:
            self.session.rollback()
            return False

        wakeup.requested_generation += 1
        wakeup.max_notified_checkpoint = max(
            wakeup.max_notified_checkpoint, notified_checkpoint
        )

        cutoff = datetime.now(UTC) - timedelta(seconds=retention_seconds)
        self.session.execute(
            delete(WebhookDelivery).where(WebhookDelivery.received_at < cutoff)
        )
        overflow_ids = select(WebhookDelivery.delivery_id).order_by(
            WebhookDelivery.received_at.desc(), WebhookDelivery.delivery_id
        ).offset(max_records)
        self.session.execute(
            delete(WebhookDelivery).where(
                WebhookDelivery.delivery_id.in_(overflow_ids)
            )
        )
        self.session.commit()
        return True

    def pending_wakeup_generation(self) -> int | None:
        wakeup = self.session.get(SynchronizationWakeup, 1)
        if wakeup is None or wakeup.requested_generation <= wakeup.consumed_generation:
            return None
        return wakeup.requested_generation

    def consume_wakeup_through(self, generation: int) -> None:
        # A delivery arriving during synchronization increments requested_generation
        # past `generation` and remains pending for the next pass.
        self.session.execute(
            update(SynchronizationWakeup)
            .where(
                SynchronizationWakeup.id == 1,
                SynchronizationWakeup.consumed_generation < generation,
            )
            .values(consumed_generation=generation)
        )
        self.session.commit()
