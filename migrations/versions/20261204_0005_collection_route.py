"""Add authoritative collection routing."""

import sqlalchemy as sa
from alembic import op

revision = "20261204_0005"
down_revision = "20261204_0004"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "collection_route",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("collection_name", sa.String(255), nullable=False),
        sa.Column("embedding_fingerprint", sa.String(64), nullable=False),
        sa.Column("layout_version", sa.String(32), nullable=False),
        sa.Column("analyzer_version", sa.String(32)),
        sa.Column("revision", sa.BigInteger(), nullable=False),
        sa.Column("phase", sa.String(16), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("published_at", sa.DateTime(timezone=True)),
        sa.Column("ready_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("id = 1 AND revision >= 1", name="ck_collection_route_singleton"),
        sa.CheckConstraint("phase IN ('maintenance', 'reconciling', 'ready')", name="ck_collection_route_phase"),
    )


def downgrade():
    op.drop_table("collection_route")
