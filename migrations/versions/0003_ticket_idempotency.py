"""Keep the idempotency result and ticket in the same transaction."""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"


def upgrade() -> None:
    # Historical and seeded tickets have no corresponding HTTP operation.
    op.add_column("tickets", sa.Column("idempotency_key", sa.String(128)), schema="domain")
    op.add_column("tickets", sa.Column("payload_hash", sa.String(64)), schema="domain")
    op.create_check_constraint(
        "ticket_operation_pair", "tickets",
        "(idempotency_key IS NULL) = (payload_hash IS NULL)", schema="domain",
    )
    op.create_unique_constraint(
        "ticket_operation", "tickets", ["user_id", "idempotency_key"], schema="domain",
    )


def downgrade() -> None:
    op.drop_constraint("ticket_operation", "tickets", schema="domain", type_="unique")
    op.drop_constraint("ticket_operation_pair", "tickets", schema="domain", type_="check")
    op.drop_column("tickets", "payload_hash", schema="domain")
    op.drop_column("tickets", "idempotency_key", schema="domain")
