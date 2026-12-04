from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import BigInteger, DateTime, ForeignKey, Index, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from rag.db import Base


class Conversation(Base):
    __tablename__ = "conversations"
    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    owner_user_id: Mapped[UUID] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    last_activity_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    reservation_token: Mapped[UUID | None] = mapped_column()
    reservation_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        Index("ix_conversations_owner_created", "owner_user_id", "created_at"),
        Index("ix_conversations_created_id", "created_at", "id"),
    )


class ConversationTurn(Base):
    __tablename__ = "conversation_turns"
    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    conversation_id: Mapped[UUID] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    sequence_number: Mapped[int] = mapped_column(BigInteger)
    idempotency_key: Mapped[str] = mapped_column(String(128))
    request_digest: Mapped[str] = mapped_column(String(64))
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(32))
    generation_source: Mapped[str] = mapped_column(String(8))
    citations: Mapped[list[dict]] = mapped_column(JSONB)
    evidence_count: Mapped[int] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        UniqueConstraint("conversation_id", "sequence_number"),
        UniqueConstraint("conversation_id", "idempotency_key"),
    )


class TurnEvidence(Base):
    __tablename__ = "turn_evidence"
    turn_id: Mapped[UUID] = mapped_column(ForeignKey("conversation_turns.id", ondelete="CASCADE"), primary_key=True)
    label: Mapped[str] = mapped_column(String(8), primary_key=True)
    # CandidateIdentity plus provenance, without original chunk text.
    provenance: Mapped[dict] = mapped_column(JSONB)


class TurnRequest(Base):
    __tablename__ = "conversation_turn_requests"
    conversation_id: Mapped[UUID] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), primary_key=True)
    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    digest: Mapped[str] = mapped_column(String(64))
