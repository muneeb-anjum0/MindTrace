"""record lease owners for task attempts

Revision ID: ed57c1a0e793
Revises: e821c6f98472
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "ed57c1a0e793"
down_revision: str | Sequence[str] | None = "e821c6f98472"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("execution_attempts", sa.Column("owner_id", sa.String(), nullable=True))
    # Only the current active task owner is reliable in the old schema.
    op.execute(
        "UPDATE execution_attempts SET owner_id = ("
        "SELECT worker_id FROM execution_tasks WHERE "
        "execution_tasks.id = execution_attempts.task_id "
        "AND execution_tasks.attempt_count = execution_attempts.attempt_number) "
        "WHERE EXISTS (SELECT 1 FROM execution_tasks WHERE "
        "execution_tasks.id = execution_attempts.task_id AND "
        "execution_tasks.attempt_count = execution_attempts.attempt_number AND "
        "execution_tasks.worker_id IS NOT NULL)"
    )


def downgrade() -> None:
    op.drop_column("execution_attempts", "owner_id")
