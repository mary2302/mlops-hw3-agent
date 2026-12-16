"""Publish the active public document versions for the agent."""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"


def upgrade() -> None:
    op.create_table(
        "knowledge_versions",
        sa.Column("document_id", sa.String(), primary_key=True),
        sa.Column("active_version", sa.Integer(), nullable=False),
        sa.Column("collection", sa.String(), nullable=False),
        sa.Column("model_digest", sa.String(64), nullable=False),
        sa.CheckConstraint("active_version > 0", name="positive_version"),
        schema="agent",
    )


def downgrade() -> None:
    op.drop_table("knowledge_versions", schema="agent")
