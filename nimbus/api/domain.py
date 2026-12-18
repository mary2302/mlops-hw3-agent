"""NimbusDesk operations scoped to the authenticated user."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated, Any
from uuid import UUID, uuid4

from fastapi import Depends, Header, HTTPException, Path, Request, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from nimbus.api.auth import agent_token, authenticated_user, bearer, require_agent, unauthorized
from nimbus.api.health import create_app
from nimbus.domain.state import AccountData, ServiceStatusData, TicketData
from nimbus.domain.tickets import (
    InvalidPriority, InvalidService, KeyConflict, TicketCreate, TicketResult, create_ticket,
)
from nimbus.observability import Trace, config_version, safe_ticket_id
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
    # The domain routes have no query parameters, including tenant or region overrides.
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


@app.post(
    "/tickets",
    status_code=201,
    responses={
        200: {"model": TicketResult, "description": "Previously created ticket"},
        401: {"description": "Invalid user credentials"},
        403: {"description": "Invalid agent credentials"},
        404: {"description": "Unknown regional service"},
        409: {"description": "Key reused with different content"},
    },
)
async def post_ticket(
    payload: TicketCreate,
    user: User,
    db: Database,
    response: Response,
    request: Request,
    idempotency_key: Annotated[
        str, Header(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")
    ],
    agent: Annotated[None, Depends(require_agent)],
) -> TicketResult:
    if len(request.headers.getlist("idempotency-key")) != 1:
        raise HTTPException(422, "Expected one Idempotency-Key")
    request_id = parse_uuid(request.headers.get("x-request-id")) or uuid4()
    prefix, _, value = idempotency_key.partition(":")
    trace = Trace(
        request_id, "confirmation", config_version(request.app.state.settings),
        service="domain", proposal_id=parse_uuid(value) if prefix == "proposal" else None,
    )
    try:
        with trace.span("ticket_write"):
            ticket_id, created = await create_ticket(
                db, user.user_id, user.account, idempotency_key, payload
            )
            await db.commit()
    except KeyConflict:
        raise HTTPException(409, "Idempotency key already used for different content") from None
    except InvalidService:
        raise HTTPException(404, "Service not found") from None
    except InvalidPriority:
        raise HTTPException(422, "P1 requires a confirmed regional outage") from None

    response.status_code = 201 if created else 200
    trace.event("ticket_committed", ticket_id=safe_ticket_id(ticket_id),
                created=created, http_status=response.status_code)
    return TicketResult(ticket_id=ticket_id)


def parse_uuid(value: str | None) -> UUID | None:
    try:
        return UUID(value) if value else None
    except ValueError:
        return None


# OpenAPI interprets separate security objects as alternatives. The write
# endpoint requires both credentials in a single security requirement.
_default_openapi = app.openapi


def domain_openapi() -> dict[str, Any]:
    schema = _default_openapi()
    schema["paths"]["/tickets"]["post"]["security"] = [
        {bearer.scheme_name: [], agent_token.scheme_name: []}
    ]
    return schema


app.openapi = domain_openapi
