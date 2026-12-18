"""One request through a bounded LangGraph. Only the final node sees document text."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing, nullcontext
from dataclasses import dataclass, replace
from operator import add
from typing import Annotated, Literal, NotRequired, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from nimbus.agent.context import Conversation
from nimbus.agent.llm import AgentModel, ModelError, TransientModelError
from nimbus.agent.sources import (
    ABSTENTION, NO_EVIDENCE, CitationError, CitationStream, Decision, InvalidCitation,
    KnowledgeContext, check_rule_answer,
)
from nimbus.agent.tools import TicketDraft, ToolError, ToolRegistry, ToolResult
from nimbus.config import AgentSettings
from nimbus.observability import Trace


@dataclass
class RetryBudget:
    remaining: int
    delay_seconds: float

    async def wait(self) -> bool:
        if not self.remaining:
            return False
        self.remaining -= 1
        await asyncio.sleep(self.delay_seconds)
        return True


@dataclass(frozen=True)
class AgentContext:
    model: AgentModel
    registry: ToolRegistry
    settings: AgentSettings
    conversation: Conversation | None = None
    retries: RetryBudget | None = None
    live: bool = False
    trace: Trace | None = None


@dataclass(frozen=True)
class ToolStarted:
    name: str
    call_id: str


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolEvent:
    name: str
    call_id: str
    result: str
    sources: tuple[Decision, ...]


@dataclass(frozen=True)
class AgentResult:
    status: Literal[
        "completed", "confirmation_required", "insufficient_evidence", "invalid_citations",
        "tool_error", "model_error", "timed_out", "step_limit", "repeat_limit",
    ]
    text: str
    draft: TicketDraft | None = None
    citation_error: CitationError | None = None


@dataclass(frozen=True)
class Exchange:
    request: AIMessage
    result: ToolResult

    @property
    def call(self):
        return self.request.tool_calls[0]


class AgentState(TypedDict):
    question: str
    history: Annotated[list[Exchange], add]
    pending: NotRequired[AIMessage | None]
    outcome: NotRequired[AgentResult]


async def messages(state: AgentState, ctx: AgentContext, *, final: bool) -> list[BaseMessage]:
    settings = ctx.settings
    prompt = settings.answer_prompt if final else settings.planning_prompt
    chat: list[BaseMessage] = [SystemMessage(content=prompt)]
    if ctx.conversation:
        chat.extend(await ctx.conversation.prefix(state["question"], settings, final=final))
    chat.append(HumanMessage(content=state["question"]))
    for step in state["history"]:
        call_id = step.call["id"]
        result = step.result.final_message(call_id) if final else step.result.message(call_id)
        chat.extend([step.request, result])
    return chat


async def plan(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context
    history = state["history"]
    if len(history) >= ctx.settings.max_steps:
        return {"outcome": AgentResult("step_limit", "Исчерпан лимит шагов агента.")}
    chat = await messages(state, ctx, final=False)
    attempt = 0
    while True:
        attempt += 1
        try:
            span = ctx.trace.span("llm_call", phase="plan", attempt=attempt) if ctx.trace else nullcontext()
            with span:
                reply = await ctx.model.decide(chat, ctx.registry.schemas)
            break
        except TransientModelError:
            if ctx.retries is None or not await ctx.retries.wait():
                raise
    if reply.invalid_tool_calls or len(reply.tool_calls) > 1:
        raise ModelError("Invalid tool decision")
    if not reply.tool_calls:
        # Planner text is a readiness signal. Never publish it as the answer.
        return {"pending": None}

    call = reply.tool_calls[0]
    if not call["id"] or any(step.call["id"] == call["id"] for step in history):
        raise ModelError("Missing or reused tool call ID")
    repeats = sum(
        step.call["name"] == call["name"] and step.call["args"] == call["args"]
        for step in history
    )
    if repeats >= ctx.settings.max_identical_calls:
        return {"outcome": AgentResult("repeat_limit", "Остановлен повтор одинакового вызова.")}
    return {"pending": AIMessage(content="", tool_calls=[call])}


async def execute(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    request = state["pending"]
    assert request is not None
    call = request.tool_calls[0]
    ctx = runtime.context
    tool = call["name"] if call["name"] in ToolRegistry.tool_names else "unknown_tool"
    step = len(state["history"]) + 1
    if ctx.live:
        runtime.stream_writer(ToolStarted(call["name"], call["id"]))
    attempt = 0
    while True:
        attempt += 1
        span = ctx.trace.span("tool_call", tool=tool, step=step, attempt=attempt) if ctx.trace else nullcontext()
        with span:
            result = await ctx.registry.execute(call["name"], call["args"])
        if ctx.trace:
            ctx.trace.event("tool_result", tool=tool, step=step, attempt=attempt,
                            result=result.trace_summary())
            if isinstance(result.data, KnowledgeContext):
                ctx.trace.event("knowledge_retrieval", step=step, sources=[
                    decision.model_dump() for decision in result.decisions
                ])
        if not result.retryable or ctx.retries is None or not await ctx.retries.wait():
            break
    update = {"history": [Exchange(request, result)], "pending": None}
    if isinstance(result.data, ToolError):
        error = result.data.error
        if error == "not_found":
            text = "Запрошенный объект не найден или недоступен."
        elif error in ("forbidden", "unauthorized"):
            text = "Нет доступа к запрошенным данным."
        else:
            text = "Не удалось выполнить запрос к инструменту."
        update["outcome"] = AgentResult("tool_error", text)
    elif isinstance(result.data, TicketDraft):
        update["outcome"] = AgentResult(
            "confirmation_required", "Подготовлен черновик. Для отправки нужно подтверждение.",
            draft=result.data,
        )
    return update


async def answer(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context
    searches = [
        step.result.data for step in state["history"]
        if isinstance(step.result.data, KnowledgeContext)
    ]
    documents = tuple(doc for search in searches for doc in search.untrusted_documents)
    if searches and not documents:
        return {"outcome": AgentResult("insufficient_evidence", NO_EVIDENCE)}

    context = KnowledgeContext(untrusted_documents=documents)
    guard = CitationStream(context) if ctx.live else None
    chat = await messages(state, ctx, final=True)
    chunks = []
    span = ctx.trace.span("llm_call", phase="answer", attempt=1) if ctx.trace else nullcontext()
    try:
        with span:
            async with aclosing(ctx.model.stream_answer(chat)) as answer_stream:
                async for part in answer_stream:
                    chunks.append(part)
                    if guard and (delta := guard.feed(part)):
                        runtime.stream_writer(TextDelta(delta))
    except InvalidCitation as exc:
        return invalid_citations(exc.reason)
    draft = "".join(chunks).strip()
    if not draft:
        raise ModelError("Empty answer")
    if draft == ABSTENTION:
        return {"outcome": AgentResult("insufficient_evidence", NO_EVIDENCE)}
    if searches or "[" in draft or "]" in draft:
        checked = check_rule_answer(context, draft)
        if checked.status == "invalid_citations":
            return invalid_citations(checked.citation_error)
        if checked.status == "insufficient_evidence":
            return {"outcome": AgentResult(checked.status, checked.text)}
        if ctx.trace:
            ctx.trace.event("citations_validated", citations=sorted({
                source.citation for source in documents if source.citation in draft
            }))
    return {"outcome": AgentResult("completed", draft)}


def invalid_citations(reason: CitationError | None) -> dict:
    return {"outcome": AgentResult(
        "invalid_citations", "Не удалось проверить ссылки в ответе. Попробуйте уточнить вопрос.",
        citation_error=reason,
    )}


def route(state: AgentState) -> str:
    if "outcome" in state:
        return END
    return "execute" if state["pending"] is not None else "answer"


def build_graph():
    graph = StateGraph(AgentState, context_schema=AgentContext)
    graph.add_node("plan", plan)
    graph.add_node("execute", execute)
    graph.add_node("answer", answer)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", route, ["execute", "answer", END])
    graph.add_conditional_edges(
        "execute", lambda state: END if "outcome" in state else "plan", ["plan", END]
    )
    graph.add_edge("answer", END)
    return graph.compile()


GRAPH = build_graph()


async def stream_agent(
    question: str, context: AgentContext, *, live: bool = False,
) -> AsyncIterator[ToolStarted | ToolEvent | TextDelta | AgentResult]:
    """Expose only safe tool summaries and one terminal result to the caller."""
    if not question.strip():
        raise ValueError("Empty question")
    context = replace(context, live=live, retries=RetryBudget(
        context.settings.max_retries, context.settings.retry_delay_seconds,
    ))
    updates = GRAPH.astream(
        {"question": question.strip(), "history": []},
        context=context, stream_mode=["custom", "updates"] if live else "updates", version="v2",
        config={"recursion_limit": 2 * context.settings.max_steps + 4},
    )
    deadline = asyncio.get_running_loop().time() + context.settings.timeout_seconds
    try:
        async with aclosing(updates):
            while True:
                async with asyncio.timeout_at(deadline):
                    part = await anext(updates, None)
                if part is None:
                    break
                if part["type"] == "custom":
                    yield part["data"]
                    continue
                for change in part["data"].values():
                    for step in change.get("history", []):
                        call_id = step.call["id"]
                        yield ToolEvent(
                            step.call["name"], call_id, step.result.message(call_id).content,
                            step.result.decisions,
                        )
                    if "outcome" in change:
                        yield change["outcome"]
                        return
    except TimeoutError:
        yield AgentResult("timed_out", "Время ожидания ответа истекло.")
    except ModelError as exc:
        yield AgentResult("model_error", str(exc))
