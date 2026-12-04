"""Add durable authorization invalidation checkpoint.

Revision ID: 20261203_0003
Revises: 20261203_0002
"""
from alembic import op
import sqlalchemy as sa

revision = "20261203_0003"
down_revision = "20261203_0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "ingestion_bootstraps",
        sa.Column(
            "authorization_checkpoint",
            sa.BigInteger(),
            server_default="0",
            nullable=False,
        ),
    )
    op.drop_constraint(
        "ck_bootstrap_checkpoints", "ingestion_bootstraps", type_="check"
    )
    op.create_check_constraint(
        "ck_bootstrap_checkpoints",
        "ingestion_bootstraps",
        "initial_checkpoint >= 0 AND durable_checkpoint >= 0 "
        "AND authorization_checkpoint >= 0",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_bootstrap_checkpoints", "ingestion_bootstraps", type_="check"
    )
    op.create_check_constraint(
        "ck_bootstrap_checkpoints",
        "ingestion_bootstraps",
        "initial_checkpoint >= 0 AND durable_checkpoint >= 0",
    )
    op.drop_column("ingestion_bootstraps", "authorization_checkpoint")
