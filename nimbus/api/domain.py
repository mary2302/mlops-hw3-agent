"""Read-only NimbusDesk operations scoped to the authenticated user."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Path, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from nimbus.api.auth import authenticated_user, unauthorized
from nimbus.api.health import create_app
from nimbus.domain.state import AccountData, ServiceStatusData, TicketData
from nimbus.storage.models import Account, Identity, ServiceStatus, Ticket

app = create_app("domain")


async def session(request: Request) -> AsyncIterator[AsyncSession]:
    async with AsyncSession(request.app.state.engine) as db:
        yield db


Database = Annotated[AsyncSession, Depends(session)]
ResourceId = Annotated[str, Path(pattern=r"^[a-zA-Z0-9_-]+$", max_length=128)]


@dataclass(frozen=True)
class UserContext:
    user_id: str
    account: AccountData


async def current_user(
    request: Request, user_id: Annotated[str, Depends(authenticated_user)], db: Database
) -> UserContext:
    # The read routes have no query parameters, including tenant or region overrides.
    if request.query_params:
        raise HTTPException(422, "Unexpected query parameters")
    account = await db.scalar(
        select(Account).join(Identity).where(Identity.user_id == user_id)
    )
    if account is None:
        raise unauthorized()
    return UserContext(user_id, AccountData.model_validate(account, from_attributes=True))


User = Annotated[UserContext, Depends(current_user)]


@app.get("/account")
async def get_account(user: User) -> AccountData:
    return user.account


@app.get("/services/{service_id}/status")
async def get_service_status(service_id: ResourceId, user: User, db: Database) -> ServiceStatusData:
    status = await db.get(ServiceStatus, (service_id, user.account.region))
    if status is None:
        raise HTTPException(404, "Service not found")
    return ServiceStatusData.model_validate(status, from_attributes=True)


@app.get("/tickets/{ticket_id}")
async def get_ticket(ticket_id: ResourceId, user: User, db: Database) -> TicketData:
    # Filter in SQL so another user's ticket never enters the response pipeline.
    ticket = await db.scalar(
        select(Ticket).where(
            Ticket.ticket_id == ticket_id,
            Ticket.user_id == user.user_id,
            Ticket.tenant_id == user.account.tenant_id,
        )
    )
    if ticket is None:
        raise HTTPException(404, "Ticket not found")
    return TicketData.model_validate(ticket, from_attributes=True)
