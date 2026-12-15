"""Load a validated service snapshot through the Domain API database role."""

import sys

from sqlalchemy import Connection, create_engine
from sqlalchemy.dialects.postgresql import insert

from nimbus.config import database_url
from nimbus.domain.state import ServiceState
from nimbus.storage.models import Account, Identity, ServiceStatus, Ticket


def seed_domain(connection: Connection, state: ServiceState) -> None:
    # Load parent rows first. Existing reference data follows the input snapshot.
    for model, records in (
        (Account, state.accounts),
        (Identity, state.identities),
        (ServiceStatus, state.service_statuses),
    ):
        if not records:
            continue
        table = model.__table__
        stmt = insert(table)
        update = {c.name: stmt.excluded[c.name] for c in table.columns if not c.primary_key}
        connection.execute(
            stmt.on_conflict_do_update(index_elements=table.primary_key.columns, set_=update),
            [row.model_dump() for row in records],
        )

    # Tickets are live data. Never replace an existing ticket or reset its status.
    if state.tickets:
        connection.execute(
            insert(Ticket).on_conflict_do_nothing(index_elements=[Ticket.ticket_id]),
            [row.model_dump() for row in state.tickets],
        )


def main() -> None:
    state = ServiceState.model_validate_json(sys.stdin.buffer.read())
    engine = create_engine(database_url(), hide_parameters=True)
    with engine.begin() as connection:
        seed_domain(connection, state)
    print(
        f"Processed {len(state.accounts)} accounts, {len(state.identities)} identities, "
        f"{len(state.service_statuses)} service statuses, {len(state.tickets)} source tickets."
    )


if __name__ == "__main__":
    main()
