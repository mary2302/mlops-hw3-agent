from alembic import context
from sqlalchemy import create_engine

from nimbus.config import database_url
from nimbus.storage.models import Base

engine = create_engine(database_url(), hide_parameters=True)
with engine.connect() as connection:
    context.configure(
        connection=connection,
        target_metadata=Base.metadata,
        include_schemas=True,
        include_name=lambda name, kind, parents: kind != "schema" or name in ("domain", "agent"),
    )
    with context.begin_transaction():
        context.run_migrations()
