"""persist API experiment idempotency keys

Revision ID: 4a61d229b2f3
Revises: af319be72c84
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "4a61d229b2f3"
down_revision: str | Sequence[str] | None = "af319be72c84"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "api_idempotency_records",
        sa.Column("key", sa.String(length=128), nullable=False),
        sa.Column("request_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("experiment_id", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["experiment_id"], ["experiments.id"]),
        sa.PrimaryKeyConstraint("key"),
        sa.UniqueConstraint("experiment_id"),
    )


def downgrade() -> None:
    op.drop_table("api_idempotency_records")
