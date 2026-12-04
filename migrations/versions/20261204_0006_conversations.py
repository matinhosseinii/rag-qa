"""Persist owned conversations and their authorized evidence manifests."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "20261204_0006"
down_revision = "20261204_0005"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "conversations",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("owner_user_id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_activity_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("deleted_at", sa.DateTime(timezone=True)),
        sa.Column("reservation_token", sa.Uuid()),
        sa.Column("reservation_expires_at", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_conversations_owner_created", "conversations", ["owner_user_id", "created_at"])
    op.create_index("ix_conversations_created_id", "conversations", ["created_at", "id"])
    op.create_table(
        "conversation_turn_requests",
        sa.Column("conversation_id", sa.Uuid(), sa.ForeignKey("conversations.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("key", sa.String(128), primary_key=True),
        sa.Column("digest", sa.String(64), nullable=False),
    )
    op.create_table(
        "conversation_turns",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("conversation_id", sa.Uuid(), sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("sequence_number", sa.BigInteger(), nullable=False),
        sa.Column("idempotency_key", sa.String(128), nullable=False),
        sa.Column("request_digest", sa.String(64), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("answer", sa.Text(), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("generation_source", sa.String(8), nullable=False),
        sa.Column("citations", JSONB(), nullable=False),
        sa.Column("evidence_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("conversation_id", "sequence_number"),
        sa.UniqueConstraint("conversation_id", "idempotency_key"),
    )
    op.create_table(
        "turn_evidence",
        sa.Column("turn_id", sa.Uuid(), sa.ForeignKey("conversation_turns.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("label", sa.String(8), primary_key=True),
        sa.Column("provenance", JSONB(), nullable=False),
    )


def downgrade():
    op.drop_table("turn_evidence")
    op.drop_table("conversation_turns")
    op.drop_table("conversation_turn_requests")
    op.drop_table("conversations")
