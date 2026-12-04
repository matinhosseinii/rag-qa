"""Add durable webhook wake-up and bounded delivery deduplication.

Revision ID: 20261204_0004
Revises: 20261203_0003
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "20261204_0004"
down_revision = "20261203_0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "synchronization_wakeups",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("requested_generation", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("consumed_generation", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("max_notified_checkpoint", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("id = 1", name="ck_single_synchronization_wakeup"),
        sa.CheckConstraint("requested_generation >= consumed_generation AND consumed_generation >= 0", name="ck_wakeup_generations"),
        sa.CheckConstraint("max_notified_checkpoint >= 0", name="ck_wakeup_checkpoint"),
    )
    op.execute("INSERT INTO synchronization_wakeups (id) VALUES (1)")
    op.create_table(
        "webhook_deliveries",
        sa.Column("delivery_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("notified_checkpoint", sa.BigInteger(), nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("notified_checkpoint >= 0", name="ck_webhook_checkpoint"),
    )
    op.create_index("ix_webhook_deliveries_received_at", "webhook_deliveries", ["received_at"])


def downgrade() -> None:
    op.drop_index("ix_webhook_deliveries_received_at", table_name="webhook_deliveries")
    op.drop_table("webhook_deliveries")
    op.drop_table("synchronization_wakeups")
