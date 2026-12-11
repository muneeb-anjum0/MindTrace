"""record methodology provenance without guessing legacy values

Revision ID: b317c19642a0
Revises: 4a61d229b2f3
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b317c19642a0"
down_revision: str | Sequence[str] | None = "4a61d229b2f3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("experiments", sa.Column("mutation_engine_version", sa.String(), nullable=True))
    op.add_column("experiments", sa.Column("evaluator_version", sa.String(), nullable=True))
    op.add_column("execution_attempts", sa.Column("evaluator_version", sa.String(), nullable=True))
    op.add_column("evaluation_results", sa.Column("evaluator_version", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("evaluation_results", "evaluator_version")
    op.drop_column("execution_attempts", "evaluator_version")
    op.drop_column("experiments", "evaluator_version")
    op.drop_column("experiments", "mutation_engine_version")
