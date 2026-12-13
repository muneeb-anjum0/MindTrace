"""Record run trash state and runtime parallel configuration.

Revision ID: f392d1a706bc
Revises: ed57c1a0e793
"""

import sqlalchemy as sa
from alembic import op

revision = "f392d1a706bc"
down_revision = "ed57c1a0e793"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("experiments", sa.Column("deleted_at", sa.DateTime(timezone=True)))
    op.add_column("runtime_configurations", sa.Column("parallel_slots", sa.Integer()))
    op.add_column("runtime_configurations", sa.Column("server_context_size", sa.Integer()))


def downgrade() -> None:
    op.drop_column("runtime_configurations", "server_context_size")
    op.drop_column("runtime_configurations", "parallel_slots")
    op.drop_column("experiments", "deleted_at")
