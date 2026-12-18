"""Bind immutable ticket drafts to their owner, dialog and confirmation."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0005"
down_revision = "0004"


def upgrade() -> None:
    op.create_table(
        "proposals",
        sa.Column("proposal_id", sa.Uuid(), primary_key=True),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("dialog_id", sa.String(128), nullable=False),
        sa.Column("payload", JSONB(), nullable=False),
        sa.Column("payload_hash", sa.String(64), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("ticket_id", sa.String(), nullable=True),
        sa.CheckConstraint(
            "status IN ('pending', 'superseded', 'confirmed', 'completed')",
            name="proposal_status",
        ),
        sa.CheckConstraint(
            "(status = 'completed') = (ticket_id IS NOT NULL)", name="proposal_result"
        ),
        schema="agent",
    )
    op.create_index(
        "one_pending_proposal", "proposals", ["user_id", "dialog_id"],
        unique=True, schema="agent", postgresql_where=sa.text("status = 'pending'"),
    )
    # The runtime role may change state and record a result, never rewrite a draft.
    op.execute("REVOKE UPDATE, DELETE ON agent.proposals FROM nimbus_agent")
    op.execute("GRANT UPDATE (status, ticket_id) ON agent.proposals TO nimbus_agent")


def downgrade() -> None:
    op.drop_table("proposals", schema="agent")
