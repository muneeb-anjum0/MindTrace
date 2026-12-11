"""allow unverified execution-device telemetry to remain unknown

Revision ID: e821c6f98472
Revises: b317c19642a0
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e821c6f98472"
down_revision: str | Sequence[str] | None = "b317c19642a0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("execution_telemetry") as batch:
        batch.alter_column("cpu_fallback", existing_type=sa.Boolean(), nullable=True)


def downgrade() -> None:
    # Unknown device use cannot be represented by the old schema.
    connection = op.get_bind()
    if connection.execute(
        sa.text("SELECT count(*) FROM execution_telemetry WHERE cpu_fallback IS NULL")
    ).scalar_one():
        raise RuntimeError("cannot downgrade while CPU fallback telemetry is unknown")
    with op.batch_alter_table("execution_telemetry") as batch:
        batch.alter_column("cpu_fallback", existing_type=sa.Boolean(), nullable=False)
