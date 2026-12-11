"""link runtime configuration snapshots to inference requests

Revision ID: af319be72c84
Revises: 8a32e9d4c671
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "af319be72c84"
down_revision: str | Sequence[str] | None = "8a32e9d4c671"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("runtime_configurations") as batch_op:
        batch_op.add_column(sa.Column("request_id", sa.String(), nullable=True))
        batch_op.create_foreign_key(
            "fk_runtime_configurations_request_id",
            "inference_requests",
            ["request_id"],
            ["id"],
        )
        batch_op.create_unique_constraint(
            "uq_runtime_configurations_request_id",
            ["request_id"],
        )


def downgrade() -> None:
    with op.batch_alter_table("runtime_configurations") as batch_op:
        batch_op.drop_constraint("uq_runtime_configurations_request_id", type_="unique")
        batch_op.drop_constraint("fk_runtime_configurations_request_id", type_="foreignkey")
        batch_op.drop_column("request_id")
