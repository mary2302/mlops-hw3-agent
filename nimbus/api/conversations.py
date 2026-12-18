"""Authenticated dialog and explicit memory operations."""

import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass
from time import monotonic
from typing import Annotated
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from starlette.requests import ClientDisconnect

from nimbus.agent.context import Conversation
from nimbus.agent.dialogs import Busy, DialogStore, Expired, Turn, request_state
from nimbus.agent.engine import AgentContext, AgentResult, TextDelta, ToolEvent, ToolStarted, stream_agent
from nimbus.agent.llm import GroqModel, ModelError
from nimbus.agent.memory import Fact, FactInput, Memory, MemoryUnavailable
from nimbus.agent.proposals import Conflict, ProposalInput
from nimbus.agent.tools import ResourceId, ToolRegistry
from nimbus.api.auth import authenticated_user
from nimbus.api.sse import EventStream, frame, until_disconnect
from nimbus.observability import Trace, config_version

router = APIRouter()


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=4096)


async def owner(request: Request, user: Annotated[str, Depends(authenticated_user)]) -> str:
    if request.query_params:
        raise HTTPException(422, "Unexpected query parameters")
    return user


def memory(request: Request) -> Memory:
    state = request.app.state
    return Memory(state.engine, state.http, state.settings)


User = Annotated[str, Depends(owner)]
Facts = Annotated[Memory, Depends(memory)]


@router.put("/memory/{key}")
async def remember(key: ResourceId, data: FactInput, user: User, facts: Facts) -> dict:
    indexed = await facts.put(user, key, data.value)
    return {"saved": True, "indexed": indexed}


@router.get("/memory/{key}")
async def recall(key: ResourceId, user: User, facts: Facts) -> Fact:
    fact = await facts.get(user, key)
    if fact is None:
        raise HTTPException(404, "Fact not found")
    return fact


@router.delete("/memory/{key}")
async def forget(key: ResourceId, user: User, facts: Facts) -> dict:
    indexed = await facts.delete(user, key)
    if indexed is None:
        raise HTTPException(404, "Fact not found")
    return {"deleted": True, "indexed": indexed}


@router.post("/memory/search")
async def search(data: Question, user: User, facts: Facts) -> list[Fact]:
    try:
        return await facts.search(user, data.text)
    except MemoryUnavailable:
        raise HTTPException(503, "Memory search unavailable") from None


@router.get("/requests/{request_id}")
async def status(request_id: UUID, request: Request, user: User) -> dict:
    row = await request_state(request.app.state.engine, user, request_id)
    if row is None:
        raise HTTPException(404, "Request not found")
    return row


@router.get("/dialogs/{dialog_id}/messages")
async def history(dialog_id: ResourceId, request: Request, user: User) -> list[Turn]:
    return await DialogStore(request.app.state.engine, user, dialog_id).history(100)


@dataclass(frozen=True)
class TurnEnd:
    result: dict
    state: str
    http_error: int | None = None


TurnEvent = ToolStarted | ToolEvent | TextDelta | TurnEnd
SUCCESS = frozenset({"completed", "confirmation_required", "insufficient_evidence"})
logger = logging.getLogger(__name__)


def tool_payload(event: ToolEvent) -> dict:
    return dict(name=event.name, call_id=event.call_id,
                result=json.loads(event.result), sources=event.sources)


async def run_turn(
    question: str, request: Request, store: DialogStore, facts: Memory, request_id: UUID,
    *, live: bool, trace: Trace,
) -> AsyncGenerator[TurnEvent, None]:
    state = request.app.state
    token = SecretStr(request.headers["authorization"].split(" ", 1)[1])
    registry = ToolRegistry(state.settings, state.http, state.engine, token)
    previous = await store.proposals.pending()
    conversation = Conversation(store, facts, previous, trace)
    result = None
    async with httpx.AsyncClient(trust_env=False) as provider:
        model = GroqModel(state.settings.llm, provider)
        context = AgentContext(model, registry, state.settings.agent, conversation, trace=trace)
        async with aclosing(stream_agent(question, context, live=live)) as events:
            async for event in events:
                if isinstance(event, AgentResult):
                    result = event
                    break
                yield event
    if result is None:
        raise ModelError("Agent did not produce an outcome")
    proposal = None
    if result.status in SUCCESS:
        draft = None
        if result.draft:
            draft = ProposalInput(
                draft=result.draft.draft, replaces=previous.proposal_id if previous else None,
            )
        turn = Turn(request_id=request_id, question=question, answer=result.text)
        with trace.span("history_publish"):
            proposal = await store.publish(turn, result.status, draft)
        if proposal is not None:
            trace.event("proposal_saved", proposal_id=str(proposal.proposal_id))
        terminal = "completed"
    else:
        terminal = "timed_out" if result.status == "timed_out" else "failed"
        await store.stop(request_id, terminal, result.status)
    yield TurnEnd(dict(status=result.status, text=result.text, citation_error=result.citation_error,
                       proposal=proposal), terminal)


async def turn_events(
    question: str, request: Request, store: DialogStore, facts: Memory,
    request_id: UUID, deadline: float, *, live: bool, trace: Trace,
) -> AsyncGenerator[TurnEvent, None]:
    try:
        async with aclosing(run_turn(
            question, request, store, facts, request_id, live=live, trace=trace,
        )) as turn:
            while True:
                async with asyncio.timeout_at(deadline):
                    event = await anext(turn)
                yield event
                if isinstance(event, TurnEnd):
                    return
    except (TimeoutError, Expired):
        code, state, outcome = 504, "timed_out", "timed_out"
    except Conflict:
        code, state, outcome = 409, "failed", "proposal_changed"
    except MemoryUnavailable:
        code, state, outcome = 503, "failed", "memory_unavailable"
    except ModelError:
        code, state, outcome = 503, "failed", "model_unavailable"
    except Exception as exc:
        logger.error("Request %s failed with %s", request_id, type(exc).__name__)
        code, state, outcome = 500, "failed", "internal_error"
    await store.stop(request_id, state, outcome)
    yield TurnEnd(dict(status=outcome), state, code)


async def stream_frames(
    events: AsyncGenerator[TurnEvent, None], trace: Trace, dialog_id: str,
) -> AsyncGenerator[str, None]:
    request_id = trace.request_id
    yield frame("request_started", request_id, {"dialog_id": dialog_id, "state": "running"})
    async with aclosing(events):
        async for event in events:
            if isinstance(event, ToolStarted):
                yield frame("tool_started", request_id, dict(name=event.name, call_id=event.call_id))
            elif isinstance(event, ToolEvent):
                yield frame("tool_completed", request_id, tool_payload(event))
            elif isinstance(event, TextDelta):
                yield frame("text_delta", request_id, {"text": event.text})
                # The generator resumes after the ASGI send for this frame.
                trace.sent_text(event.text)
            else:
                result = event.result
                trace.finish(event.state, result["status"])
                if proposal := result.get("proposal"):
                    yield frame("proposal", request_id, {"proposal": proposal})
                kind = "request_completed" if event.state == "completed" else "request_failed"
                payload = dict(state=event.state, status=result["status"])
                # Fallbacks and diagnostics are separate from model text fragments.
                if result["status"] != "completed" and result.get("text"):
                    payload["message"] = result["text"]
                if reason := result.get("citation_error"):
                    payload["citation_error"] = reason
                yield frame(kind, request_id, payload)


@router.post("/dialogs/{dialog_id}/messages", responses={200: {"content": {"text/event-stream": {}}}})
async def message(
    dialog_id: ResourceId, data: Question, request: Request, user: User, facts: Facts,
) -> dict:
    state = request.app.state
    store = DialogStore(state.engine, user, dialog_id)
    timeout = state.settings.agent.timeout_seconds
    started_at = monotonic()
    deadline = asyncio.get_running_loop().time() + timeout
    try:
        async with asyncio.timeout_at(deadline):
            request_id = await store.start(timeout)
    except Busy:
        raise HTTPException(409, "Dialog already has a running request") from None
    except TimeoutError:
        raise HTTPException(504, "Could not register request before the deadline") from None

    live = any(
        item.split(";", 1)[0].strip().lower() == "text/event-stream"
        for item in request.headers.get("accept", "").split(",")
    )
    trace = Trace(request_id, "chat", config_version(state.settings), started_at=started_at)
    trace.event("request_started", mode="sse" if live else "json", authenticated=True)
    events = turn_events(data.text, request, store, facts, request_id, deadline, live=live, trace=trace)

    async def cancel_if_running() -> None:
        if not trace.finished:
            await store.stop(request_id, "cancelled", "cancelled")
            trace.finish("cancelled", "client_disconnected")

    if live:
        return EventStream(stream_frames(events, trace, dialog_id), cancel_if_running)

    async def collect() -> dict:
        tools = []
        async with aclosing(events):
            async for event in events:
                if isinstance(event, ToolEvent):
                    tools.append(tool_payload(event))
                if isinstance(event, TurnEnd):
                    trace.finish(event.state, event.result["status"])
                    if event.http_error is not None:
                        raise HTTPException(event.http_error, {
                            "request_id": str(request_id), "outcome": event.result["status"],
                        })
                    return dict(request_id=request_id, dialog_id=dialog_id,
                                tools=tools, **event.result)
        raise RuntimeError("Turn did not produce a terminal event")

    try:
        return await until_disconnect(collect, request.receive)
    except ClientDisconnect:
        await cancel_if_running()
        raise HTTPException(499, "Client disconnected") from None
    except asyncio.CancelledError:
        await cancel_if_running()
        raise
