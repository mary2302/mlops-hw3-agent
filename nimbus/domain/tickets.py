"""Idempotent ticket creation within the caller's transaction."""

from hashlib import sha256
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from nimbus.domain.state import AccountData
from nimbus.storage.models import ServiceStatus, Ticket


class TicketCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_min_length=1)

    service_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$", max_length=128)
    subject: str = Field(pattern=r"\S", max_length=256)
    description: str = Field(pattern=r"\S", max_length=8192)
    priority: Literal["P1", "P2", "P3"]

    def fingerprint(self) -> str:
        # Pydantic serializes fields in model order regardless of input key order.
        return sha256(self.model_dump_json().encode()).hexdigest()


class TicketResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$", max_length=128)


class KeyConflict(Exception):
    pass


class InvalidService(Exception):
    pass


class InvalidPriority(Exception):
    pass


def check_priority(priority: str, status: str) -> None:
    if priority == "P1" and status != "outage":
        raise InvalidPriority


async def create_ticket(
    db: AsyncSession, user_id: str, account: AccountData, key: str, payload: TicketCreate
) -> tuple[str, bool]:
    """Return (ticket_id, created). Replays survive changes in service status."""
    digest = payload.fingerprint()
    lookup = select(Ticket.ticket_id, Ticket.payload_hash).where(
        Ticket.user_id == user_id,
        Ticket.tenant_id == account.tenant_id,
        Ticket.idempotency_key == key,
    )
    previous = (await db.execute(lookup)).one_or_none()
    if previous is None:
        service = await db.get(ServiceStatus, (payload.service_id, account.region))
        if service is None:
            raise InvalidService
        check_priority(payload.priority, service.status)

        statement = (
            insert(Ticket)
            .values(
                ticket_id=f"T{uuid4().hex}",
                user_id=user_id,
                tenant_id=account.tenant_id,
                status="open",
                idempotency_key=key,
                payload_hash=digest,
                **payload.model_dump(),
            )
            .on_conflict_do_nothing(constraint="ticket_operation")
            .returning(Ticket.ticket_id)
        )
        ticket_id = await db.scalar(statement)
        if ticket_id is not None:
            return ticket_id, True
        # A concurrent transaction won the unique key. READ COMMITTED gives
        # this next SELECT a fresh snapshot containing its committed result.
        previous = (await db.execute(lookup)).one()

    if previous.payload_hash != digest:
        raise KeyConflict
    return previous.ticket_id, False
