"""Agent API. Only the authenticated confirmation route can submit a ticket."""

import asyncio

from typing import Annotated
from uuid import UUID, uuid4

import httpx
from fastapi import Depends, HTTPException, Path, Request, Response
from pydantic import SecretStr, ValidationError

from nimbus.agent.proposals import (
    Confirmation, Conflict, NotFound, PendingProposal, ProposalInput, Proposals,
)
from nimbus.agent.tools import ToolError, ToolRegistry
from nimbus.api.auth import authenticated_user
from nimbus.api.conversations import router
from nimbus.api.health import create_app
from nimbus.domain.tickets import TicketResult
from nimbus.observability import Trace, config_version, safe_ticket_id

app = create_app("agent")
app.include_router(router)
PROPOSALS = "/dialogs/{dialog_id}/proposals"


async def proposals(
    request: Request,
    dialog_id: Annotated[str, Path(pattern=r"^[a-zA-Z0-9_-]+$", max_length=128)],
    user_id: Annotated[str, Depends(authenticated_user)],
) -> Proposals:
    if request.query_params:
        raise HTTPException(422, "Unexpected query parameters")
    return Proposals(request.app.state.engine, user_id, dialog_id)


Store = Annotated[Proposals, Depends(proposals)]


@app.get(PROPOSALS + "/pending")
async def pending(store: Store) -> PendingProposal | None:
    return await store.pending()


@app.post(PROPOSALS, status_code=201)
async def prepare(data: ProposalInput, store: Store, request: Request) -> PendingProposal:
    state = request.app.state
    token = SecretStr(request.headers["authorization"].split(" ", 1)[1])
    registry = ToolRegistry(state.settings, state.http, state.engine, token)
    checked = await registry.execute("create_ticket", data.draft.model_dump())
    if isinstance(checked.data, ToolError):
        code = {"not_found": 404, "invalid_priority": 422, "invalid_arguments": 422,
                "unauthorized": 401, "forbidden": 403}.get(checked.data.error, 503)
        raise HTTPException(code, checked.data.error)
    try:
        return await store.prepare(data)
    except Conflict:
        raise HTTPException(409, "Reload the current pending proposal before editing") from None


@app.post(PROPOSALS + "/{proposal_id}/confirm")
async def confirm(
    proposal_id: UUID, data: Confirmation, store: Store, request: Request, response: Response,
) -> TicketResult:
    trace = Trace(uuid4(), "confirmation", config_version(request.app.state.settings), proposal_id=proposal_id)
    headers = {"X-Request-ID": trace.request_id}
    trace.event("request_started", authenticated=True)
    try:
        result = await submit_confirmation(proposal_id, data, store, request, trace)
    except HTTPException as exc:
        trace.finish("failed", f"http_{exc.status_code}")
        raise HTTPException(exc.status_code, exc.detail, headers=headers) from None
    except asyncio.CancelledError:
        trace.finish("cancelled", "request_cancelled")
        raise
    except Exception:
        trace.finish("failed", "internal_error")
        raise
    trace.finish("completed", "ticket_confirmed")
    response.headers.update(headers)
    return result


async def submit_confirmation(
    proposal_id: UUID, data: Confirmation, store: Proposals, request: Request, trace: Trace,
) -> TicketResult:
    try:
        with trace.span("confirmation_check"):
            action = await store.confirm(proposal_id, data.payload_hash)
    except NotFound:
        raise HTTPException(404, "Proposal not found") from None
    except Conflict:
        raise HTTPException(409, "Proposal superseded or content mismatch") from None
    if isinstance(action, TicketResult):
        trace.event("confirmation_reused", ticket_id=safe_ticket_id(action.ticket_id))
        return action

    state = request.app.state
    # Never forward a caller's idempotency key or substitute client-supplied content.
    try:
        with trace.span("domain_write"):
            response = await state.http.post(
                f"{str(state.settings.domain_url).rstrip('/')}/tickets",
                headers={
                    "Authorization": request.headers["authorization"],
                    "X-Agent-Token": state.write_token,
                    "Idempotency-Key": f"proposal:{proposal_id}",
                    "X-Request-ID": trace.request_id,
                },
                json=action.model_dump(), timeout=state.settings.domain_timeout_seconds,
                follow_redirects=False,
            )
        if response.status_code in (404, 409, 422):
            raise HTTPException(response.status_code, "Domain rejected this ticket")
        if response.status_code not in (200, 201):
            raise HTTPException(502, "Ticket submission failed")
        result = TicketResult.model_validate_json(response.content)
    except (httpx.HTTPError, ValidationError) as exc:
        reason = "transport_error" if isinstance(exc, httpx.HTTPError) else "invalid_response"
        trace.event("domain_write_unknown", reason=reason)
        raise HTTPException(502, "Result unknown. Retry the same confirmation") from None
    trace.event("domain_write_result", http_status=response.status_code,
                ticket_id=safe_ticket_id(result.ticket_id))
    with trace.span("confirmation_publish"):
        await store.complete(proposal_id, result)
    return result
