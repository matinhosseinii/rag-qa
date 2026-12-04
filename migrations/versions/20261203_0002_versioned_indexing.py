"""Versioned document indexing and bootstrap recovery state.

Revision ID: 20261203_0002
Revises: 20261203_0001
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "20261203_0002"
down_revision = "20261203_0001"
branch_labels = None
depends_on = None

document_state = postgresql.ENUM("updating", "ready", "failed", "deleted", name="document_state", create_type=False)
generation_status = postgresql.ENUM("pending", "indexing", "complete", "active", "failed", "obsolete", name="generation_status", create_type=False)
bootstrap_status = postgresql.ENUM("scanning", "replaying", "complete", name="bootstrap_status", create_type=False)


def upgrade() -> None:
    document_state.create(op.get_bind(), checkfirst=True)
    generation_status.create(op.get_bind(), checkfirst=True)
    bootstrap_status.create(op.get_bind(), checkfirst=True)
    op.create_table(
        "indexed_documents",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("document_type", sa.String(32), nullable=False),
        sa.Column("source_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("source_version", sa.String(255)),
        sa.Column("source_metadata", postgresql.JSONB(), nullable=False),
        sa.Column("state", document_state, nullable=False),
        sa.Column("active_generation_id", postgresql.UUID(as_uuid=True)),
        sa.Column("pending_generation_id", postgresql.UUID(as_uuid=True)),
        sa.Column("failure_code", sa.String(64)),
        sa.Column("retry_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("last_attempt_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("document_type", "source_id", name="uq_indexed_document_identity"),
        sa.CheckConstraint("document_type IN ('page','attachment')", name="ck_document_type"),
        sa.CheckConstraint("retry_count >= 0", name="ck_document_retry_count"),
        sa.CheckConstraint("state != 'ready' OR active_generation_id IS NOT NULL", name="ck_ready_has_active_generation"),
        sa.CheckConstraint("state = 'ready' OR active_generation_id IS NULL", name="ck_nonready_excludes_active_generation"),
    )
    op.create_index("ix_indexed_documents_state", "indexed_documents", ["state"])
    op.create_table(
        "index_generations",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("indexed_documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("source_version", sa.String(255), nullable=False),
        sa.Column("status", generation_status, nullable=False),
        sa.Column("embedding_fingerprint", sa.String(64), nullable=False),
        sa.Column("expected_chunk_count", sa.Integer()),
        sa.Column("indexed_chunk_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("failure_code", sa.String(64)),
        sa.Column("started_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("activated_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("indexed_chunk_count >= 0", name="ck_generation_indexed_count"),
        sa.CheckConstraint("expected_chunk_count IS NULL OR expected_chunk_count >= 0", name="ck_generation_expected_count"),
    )
    op.create_index("ix_generation_document_status", "index_generations", ["document_id", "status"])
    op.create_foreign_key("fk_document_active_generation", "indexed_documents", "index_generations", ["active_generation_id"], ["id"])
    op.create_foreign_key("fk_document_pending_generation", "indexed_documents", "index_generations", ["pending_generation_id"], ["id"])
    op.create_table(
        "ingestion_bootstraps",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("status", bootstrap_status, nullable=False),
        sa.Column("initial_checkpoint", sa.BigInteger(), nullable=False),
        sa.Column("durable_checkpoint", sa.BigInteger(), nullable=False),
        sa.Column("scan_cursor", sa.String(2048)),
        sa.Column("scanned_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("failure_code", sa.String(64)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("initial_checkpoint >= 0 AND durable_checkpoint >= 0", name="ck_bootstrap_checkpoints"),
        sa.CheckConstraint("scanned_count >= 0", name="ck_bootstrap_scanned_count"),
    )
    op.create_table(
        "change_feed_failures",
        sa.Column("sequence", sa.BigInteger(), primary_key=True),
        sa.Column("event_type", sa.String(64), nullable=False),
        sa.Column("resource_type", sa.String(64), nullable=False),
        sa.Column("resource_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("error_code", sa.String(64), nullable=False),
        sa.Column("attempts", sa.Integer(), server_default="1", nullable=False),
        sa.Column("last_attempt_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("attempts >= 1", name="ck_change_failure_attempts"),
    )


def downgrade() -> None:
    op.drop_table("change_feed_failures")
    op.drop_table("ingestion_bootstraps")
    op.drop_constraint("fk_document_pending_generation", "indexed_documents", type_="foreignkey")
    op.drop_constraint("fk_document_active_generation", "indexed_documents", type_="foreignkey")
    op.drop_index("ix_generation_document_status", table_name="index_generations")
    op.drop_table("index_generations")
    op.drop_index("ix_indexed_documents_state", table_name="indexed_documents")
    op.drop_table("indexed_documents")
    bootstrap_status.drop(op.get_bind())
    generation_status.drop(op.get_bind())
    document_state.drop(op.get_bind())
