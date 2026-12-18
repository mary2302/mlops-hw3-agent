"""Allowlisted model tools. Only the application supplies credentials and endpoints."""

import json
from dataclasses import dataclass
from typing import Annotated, Literal

import httpx
from langchain_core.messages import ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

from nimbus.agent.retrieval import search_knowledge
from nimbus.agent.llm import TRANSIENT_HTTP, ToolSchema
from nimbus.agent.sources import Decision, KnowledgeContext, prepare_context
from nimbus.config import Settings
from nimbus.domain.state import AccountData, Record, ServiceStatusData, TicketData
from nimbus.domain.tickets import InvalidPriority, TicketCreate, check_priority

ResourceId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]+$", max_length=128)]


class SearchQuery(Record):
    """Search current public documentation for rules, limits or instructions."""

    model_config = ConfigDict(title="search_knowledge")
    query: str = Field(pattern=r"\S", max_length=2048)


class AccountQuery(Record):
    """Read the authenticated user's current plan, storage usage and region."""

    model_config = ConfigDict(title="get_account")


class ServiceQuery(Record):
    """Check a service in the authenticated user's region."""

    model_config = ConfigDict(title="get_service_status")
    service_id: ResourceId


class TicketQuery(Record):
    """Check the status of one ticket owned by the authenticated user."""

    model_config = ConfigDict(title="get_ticket")
    ticket_id: ResourceId


class DraftQuery(TicketCreate):
    """Prepare a ticket draft. Separate user confirmation is required for submission."""

    model_config = ConfigDict(title="create_ticket")


class AccountView(Record):
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class TicketView(Record):
    ticket_id: str
    service_id: str
    priority: Literal["P1", "P2", "P3"]
    status: str


class TicketDraft(Record):
    state: Literal["confirmation_required"] = "confirmation_required"
    draft: TicketCreate


class ToolError(Record):
    error: Literal[
        "unknown_tool", "invalid_arguments", "unauthorized", "forbidden", "not_found",
        "invalid_priority", "timeout", "unavailable", "invalid_response",
    ]


@dataclass(frozen=True)
class ToolResult:
    data: AccountView | ServiceStatusData | TicketView | TicketDraft | KnowledgeContext | ToolError
    decisions: tuple[Decision, ...] = ()
    retryable: bool = False

    def trace_summary(self) -> dict:
        data = self.data
        if isinstance(data, ToolError):
            return {"status": "error", "error": data.error}
        if isinstance(data, KnowledgeContext):
            return {"status": "ok", **data.planning_result()}
        if isinstance(data, ServiceStatusData):
            return {"status": "ok", "service_status": data.status}
        if isinstance(data, TicketView):
            return {"status": "ok", "priority": data.priority}
        if isinstance(data, TicketDraft):
            return {"status": data.state, "priority": data.draft.priority}
        if isinstance(data, AccountView) and data.plan in {"Starter", "Team", "Business"}:
            return {"status": "ok", "plan": data.plan}
        return {"status": "ok"}

    def message(self, call_id: str) -> ToolMessage:
        """Return only information needed to choose the next action."""
        data = self.data
        if isinstance(data, KnowledgeContext):
            content = json.dumps(data.planning_result())
        elif isinstance(data, TicketDraft):
            content = data.model_dump_json(include={"state"})
        elif isinstance(data, ServiceStatusData):
            content = data.model_dump_json(exclude={"description"})
        else:
            content = data.model_dump_json()
        return ToolMessage(
            content=content, tool_call_id=call_id,
            status="error" if isinstance(data, ToolError) else "success",
        )

    def final_message(self, call_id: str) -> ToolMessage:
        """Use only for the tool-free final stream. Never send diagnostics."""
        if isinstance(self.data, (KnowledgeContext, ServiceStatusData)):
            return ToolMessage(content=self.data.model_dump_json(), tool_call_id=call_id)
        return self.message(call_id)


class ToolRegistry:
    """One instance per authenticated request. The registry has no write capability."""

    _by_name = {schema.model_config["title"]: schema for schema in (
        SearchQuery, AccountQuery, ServiceQuery, TicketQuery, DraftQuery,
    )}
    schemas: tuple[ToolSchema, ...] = tuple(_by_name.values())
    tool_names = frozenset(_by_name)

    def __init__(
        self, settings: Settings, client: httpx.AsyncClient, engine: AsyncEngine, token: SecretStr
    ):
        self.settings = settings
        self.client = client
        self.engine = engine
        self._token = token
        if ids := settings.agent.ticket_service_ids:
            # Use a fresh schema per registry. Never mutate the shared baseline.
            draft = convert_to_openai_tool(DraftQuery)
            params = draft["function"]["parameters"]
            params["properties"]["service_id"]["enum"] = list(ids)
            self.schemas = tuple(draft if schema is DraftQuery else schema for schema in self.schemas)

    async def _get[T: BaseModel](self, path: str, schema: type[T]) -> T:
        response = await self.client.get(
            f"{str(self.settings.domain_url).rstrip('/')}{path}",
            headers={"Authorization": f"Bearer {self._token.get_secret_value()}"},
            timeout=self.settings.domain_timeout_seconds, follow_redirects=False,
        )
        response.raise_for_status()
        return schema.model_validate_json(response.content)

    async def _status(self, service_id: str) -> ServiceStatusData:
        result = await self._get(f"/services/{service_id}/status", ServiceStatusData)
        if result.service_id != service_id:
            raise ValueError("Unexpected service")
        return result

    async def execute(self, name: str, arguments: object) -> ToolResult:
        schema = self._by_name.get(name) if isinstance(name, str) else None
        if schema is None:
            return ToolResult(ToolError(error="unknown_tool"))
        try:
            args = schema.model_validate(arguments)
        except ValidationError:
            return ToolResult(ToolError(error="invalid_arguments"))

        ids = self.settings.agent.ticket_service_ids
        if isinstance(args, DraftQuery) and ids and args.service_id not in ids:
            return ToolResult(ToolError(error="invalid_arguments"))

        try:
            return await self._dispatch(args)
        except InvalidPriority:
            return ToolResult(ToolError(error="invalid_priority"))
        except httpx.HTTPStatusError as exc:
            # Dependency error bodies may contain private data. Never forward them.
            code = exc.response.status_code
            if schema is not SearchQuery and code in (401, 403, 404):
                errors = {401: "unauthorized", 403: "forbidden", 404: "not_found"}
                return ToolResult(ToolError(error=errors[code]))
            return ToolResult(ToolError(error="unavailable"), retryable=code in TRANSIENT_HTTP)
        except httpx.TimeoutException:
            return ToolResult(ToolError(error="timeout"), retryable=True)
        except httpx.TransportError:
            return ToolResult(ToolError(error="unavailable"), retryable=True)
        except (httpx.HTTPError, SQLAlchemyError, RuntimeError):
            return ToolResult(ToolError(error="unavailable"))
        except (ValueError, KeyError, TypeError):
            return ToolResult(ToolError(error="invalid_response"))

    async def _dispatch(self, args: BaseModel) -> ToolResult:
        if isinstance(args, AccountQuery):
            account = await self._get("/account", AccountData)
            return ToolResult(AccountView.model_validate(account, from_attributes=True))
        if isinstance(args, ServiceQuery):
            return ToolResult(await self._status(args.service_id))
        if isinstance(args, TicketQuery):
            ticket = await self._get(f"/tickets/{args.ticket_id}", TicketData)
            if ticket.ticket_id != args.ticket_id:
                raise ValueError("Unexpected ticket")
            return ToolResult(TicketView.model_validate(ticket, from_attributes=True))
        if isinstance(args, DraftQuery):
            service = await self._status(args.service_id)
            check_priority(args.priority, service.status)
            return ToolResult(TicketDraft(draft=args))
        if isinstance(args, SearchQuery):
            hits = await search_knowledge(args.query, self.settings, self.client, self.engine)
            context, trace = prepare_context(hits, self.settings.retrieval.context_min_score)
            return ToolResult(context, tuple(trace))
        raise AssertionError("Missing handler for registered schema")
