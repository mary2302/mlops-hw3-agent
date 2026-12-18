"""Store completed dialog turns, request lifecycles and versioned personal memory."""

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"


def upgrade() -> None:
    op.create_table(
        "dialogs",
        sa.Column("user_id", sa.String(), primary_key=True),
        sa.Column("dialog_id", sa.String(128), primary_key=True),
        schema="agent",
    )
    op.create_table(
        "requests",
        sa.Column("request_id", sa.Uuid(), primary_key=True),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("dialog_id", sa.String(128), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("outcome", sa.String()),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("deadline", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.ForeignKeyConstraint(
            ["user_id", "dialog_id"], ["agent.dialogs.user_id", "agent.dialogs.dialog_id"]
        ),
        sa.CheckConstraint(
            "status IN ('running','completed','failed','cancelled','timed_out')",
            name="request_status",
        ),
        schema="agent",
    )
    op.create_index(
        "one_running_request", "requests", ["user_id", "dialog_id"], schema="agent",
        unique=True, postgresql_where=sa.text("status = 'running'"),
    )
    op.create_index("dialog_history", "requests", ["user_id", "dialog_id", "started_at"],
                    schema="agent")
    op.create_table(
        "messages",
        sa.Column("request_id", sa.Uuid(), sa.ForeignKey("agent.requests.request_id"), primary_key=True),
        sa.Column("role", sa.String(), primary_key=True),
        sa.Column("text", sa.String(), nullable=False),
        sa.CheckConstraint("role IN ('user','assistant')", name="message_role"),
        schema="agent",
    )
    op.create_table(
        "memory_facts",
        sa.Column("memory_id", sa.Uuid(), primary_key=True),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("key", sa.String(128), nullable=False),
        sa.Column("value", sa.String()),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("changed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("deleted_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint("user_id", "key", name="memory_owner_key"),
        sa.CheckConstraint("version > 0", name="memory_version"),
        sa.CheckConstraint("(value IS NULL) = (deleted_at IS NOT NULL)", name="memory_deleted"),
        schema="agent",
    )


def downgrade() -> None:
    for name in ("memory_facts", "messages", "requests", "dialogs"):
        op.drop_table(name, schema="agent")
