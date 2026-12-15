"""Isolate the two services in a dedicated NimbusDesk PostgreSQL cluster."""

import os

from alembic import op
from psycopg import sql

revision = "0001"
down_revision = None


def upgrade() -> None:
    connection = op.get_bind().connection.driver_connection
    for schema in ("agent", "domain"):
        role = f"nimbus_{schema}"
        password = os.environ[f"{schema.upper()}_DB_PASSWORD"]
        # Only the SCRAM verifier goes into the SQL statement.
        verifier = connection.pgconn.encrypt_password(
            password.encode(), role.encode(), b"scram-sha-256"
        ).decode()
        connection.execute(
            sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                sql.Identifier(role), sql.Literal(verifier)
            )
        )
        op.execute(f"CREATE SCHEMA {schema}")
        op.execute(f"GRANT USAGE ON SCHEMA {schema} TO {role}")
        op.execute(
            f"ALTER DEFAULT PRIVILEGES IN SCHEMA {schema} "
            f"GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO {role}"
        )
        op.execute(
            f"ALTER DEFAULT PRIVILEGES IN SCHEMA {schema} "
            f"GRANT USAGE ON SEQUENCES TO {role}"
        )


def downgrade() -> None:
    for schema in ("domain", "agent"):
        op.execute(f"DROP SCHEMA {schema} RESTRICT")
        op.execute(f"DROP ROLE nimbus_{schema}")
