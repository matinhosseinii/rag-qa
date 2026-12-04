from __future__ import annotations

import enum
import uuid
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from rag.db import Base


class DocumentState(enum.StrEnum):
    UPDATING = "updating"
    READY = "ready"
    FAILED = "failed"
    DELETED = "deleted"


class GenerationStatus(enum.StrEnum):
    PENDING = "pending"
    INDEXING = "indexing"
    COMPLETE = "complete"
    ACTIVE = "active"
    FAILED = "failed"
    OBSOLETE = "obsolete"


class BootstrapStatus(enum.StrEnum):
    SCANNING = "scanning"
    REPLAYING = "replaying"
    COMPLETE = "complete"


class IndexedDocument(Base):
    __tablename__ = "indexed_documents"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_type: Mapped[str] = mapped_column(String(32), nullable=False)
    source_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    source_version: Mapped[str | None] = mapped_column(String(255))
    source_metadata: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    state: Mapped[DocumentState] = mapped_column(Enum(DocumentState, name="document_state", values_callable=lambda values: [item.value for item in values]), nullable=False)
    active_generation_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("index_generations.id", use_alter=True, name="fk_document_active_generation"))
    pending_generation_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("index_generations.id", use_alter=True, name="fk_document_pending_generation"))
    failure_code: Mapped[str | None] = mapped_column(String(64))
    retry_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_attempt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    generations: Mapped[list["IndexGeneration"]] = relationship(back_populates="document", foreign_keys="IndexGeneration.document_id")
    __table_args__ = (
        UniqueConstraint("document_type", "source_id", name="uq_indexed_document_identity"),
        CheckConstraint("document_type IN ('page','attachment')", name="ck_document_type"),
        CheckConstraint("retry_count >= 0", name="ck_document_retry_count"),
        CheckConstraint("state != 'ready' OR active_generation_id IS NOT NULL", name="ck_ready_has_active_generation"),
        CheckConstraint("state = 'ready' OR active_generation_id IS NULL", name="ck_nonready_excludes_active_generation"),
        Index("ix_indexed_documents_state", "state"),
    )


class IndexGeneration(Base):
    __tablename__ = "index_generations"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("indexed_documents.id", ondelete="CASCADE"), nullable=False)
    source_version: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[GenerationStatus] = mapped_column(Enum(GenerationStatus, name="generation_status", values_callable=lambda values: [item.value for item in values]), nullable=False)
    embedding_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    expected_chunk_count: Mapped[int | None] = mapped_column(Integer)
    indexed_chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failure_code: Mapped[str | None] = mapped_column(String(64))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    document: Mapped[IndexedDocument] = relationship(back_populates="generations", foreign_keys=[document_id])
    __table_args__ = (
        CheckConstraint("indexed_chunk_count >= 0", name="ck_generation_indexed_count"),
        CheckConstraint("expected_chunk_count IS NULL OR expected_chunk_count >= 0", name="ck_generation_expected_count"),
        Index("ix_generation_document_status", "document_id", "status"),
    )


class IngestionBootstrap(Base):
    __tablename__ = "ingestion_bootstraps"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    status: Mapped[BootstrapStatus] = mapped_column(Enum(BootstrapStatus, name="bootstrap_status", values_callable=lambda values: [item.value for item in values]), nullable=False)
    initial_checkpoint: Mapped[int] = mapped_column(BigInteger, nullable=False)
    durable_checkpoint: Mapped[int] = mapped_column(BigInteger, nullable=False)
    authorization_checkpoint: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    scan_cursor: Mapped[str | None] = mapped_column(String(2048))
    scanned_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failure_code: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        CheckConstraint("initial_checkpoint >= 0 AND durable_checkpoint >= 0 AND authorization_checkpoint >= 0", name="ck_bootstrap_checkpoints"),
        CheckConstraint("scanned_count >= 0", name="ck_bootstrap_scanned_count"),
    )


class ChangeFeedFailure(Base):
    __tablename__ = "change_feed_failures"
    sequence: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    error_code: Mapped[str] = mapped_column(String(64), nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    last_attempt_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (CheckConstraint("attempts >= 1", name="ck_change_failure_attempts"),)


class CollectionRoute(Base):
    __tablename__ = "collection_route"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    collection_name: Mapped[str] = mapped_column(String(255), nullable=False)
    embedding_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    layout_version: Mapped[str] = mapped_column(String(32), nullable=False)
    analyzer_version: Mapped[str | None] = mapped_column(String(32))
    revision: Mapped[int] = mapped_column(BigInteger, nullable=False)
    phase: Mapped[str] = mapped_column(String(16), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ready_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        CheckConstraint("id = 1 AND revision >= 1", name="ck_collection_route_singleton"),
        CheckConstraint("phase IN ('maintenance', 'reconciling', 'ready')", name="ck_collection_route_phase"),
    )


class WebhookDelivery(Base):
    __tablename__ = "webhook_deliveries"
    delivery_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    notified_checkpoint: Mapped[int] = mapped_column(BigInteger, nullable=False)
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    __table_args__ = (
        CheckConstraint("notified_checkpoint >= 0", name="ck_webhook_checkpoint"),
        Index("ix_webhook_deliveries_received_at", "received_at"),
    )


class SynchronizationWakeup(Base):
    __tablename__ = "synchronization_wakeups"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    requested_generation: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    consumed_generation: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    max_notified_checkpoint: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    __table_args__ = (
        CheckConstraint("id = 1", name="ck_single_synchronization_wakeup"),
        CheckConstraint(
            "requested_generation >= consumed_generation AND consumed_generation >= 0",
            name="ck_wakeup_generations",
        ),
        CheckConstraint("max_notified_checkpoint >= 0", name="ck_wakeup_checkpoint"),
    )
