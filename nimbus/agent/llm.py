"""Model boundary for one planning step and a tool-free final stream."""

import os
from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing
from typing import Protocol

import httpx
from langchain_core.messages import AIMessage, BaseMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, SecretStr

from nimbus.config import LLMSettings

# The registry supplies descriptions and argument schemas, never executable tools.
ToolSchema = type[BaseModel] | dict
TRANSIENT_HTTP = frozenset({408, 429, 502, 503, 504})


class AgentModel(Protocol):
    async def decide(
        self, messages: Sequence[BaseMessage], tools: Sequence[ToolSchema]
    ) -> AIMessage: ...

    def stream_answer(self, messages: Sequence[BaseMessage]) -> AsyncIterator[str]: ...


class ModelError(RuntimeError):
    """Safe to report without including provider responses or request headers."""


class TransientModelError(ModelError):
    """The planner may retry this provider failure within the request budget."""


class GroqModel:
    def __init__(self, settings: LLMSettings, client: httpx.AsyncClient):
        key = os.getenv("GROQ_API_KEY", "").strip()
        if not key:
            raise ModelError("GROQ_API_KEY is required for Groq")
        self._chat = ChatGroq(
            api_key=SecretStr(key),
            model=settings.model,
            http_async_client=client,
            timeout=settings.timeout_seconds,
            max_retries=0,
            temperature=settings.temperature,
            reasoning_effort=settings.reasoning_effort,
            model_kwargs={
                "max_completion_tokens": settings.max_completion_tokens,
                "include_reasoning": False,
            },
        )

    async def decide(
        self, messages: Sequence[BaseMessage], tools: Sequence[ToolSchema]
    ) -> AIMessage:
        if not tools:
            raise ValueError("Planning requires at least one tool schema")
        planner = self._chat.bind_tools(tools, tool_choice="auto", parallel_tool_calls=False)
        try:
            reply = await planner.ainvoke(list(messages))
        except Exception as exc:
            raise _request_error(exc) from None
        if reply.invalid_tool_calls or len(reply.tool_calls) > 1:
            raise ModelError("Expected at most one well-formed tool call")
        finish = reply.response_metadata.get("finish_reason")
        if reply.tool_calls:
            call = reply.tool_calls[0]
            if finish != "tool_calls" or not call["id"] or not call["name"]:
                raise ModelError("Incomplete tool call")
            # The next step needs the call ID and arguments, not provider metadata.
            return AIMessage(content="", tool_calls=reply.tool_calls)
        if finish != "stop" or not reply.text.strip():
            raise ModelError("Incomplete planning response")
        return AIMessage(content=reply.text)

    async def stream_answer(self, messages: Sequence[BaseMessage]) -> AsyncIterator[str]:
        # bind_tools returns a separate runnable. The base chat has no tools.
        finish = None
        has_text = False
        try:
            async with aclosing(self._chat.astream(list(messages))) as stream:
                async for chunk in stream:
                    if chunk.tool_call_chunks or chunk.invalid_tool_calls:
                        raise ModelError("Unexpected tool call in final answer")
                    finish = chunk.response_metadata.get("finish_reason") or finish
                    if chunk.text:
                        has_text = has_text or bool(chunk.text.strip())
                        yield chunk.text
        except ModelError:
            raise
        except Exception as exc:
            raise _request_error(exc) from None
        if not has_text or finish != "stop":
            raise ModelError("Empty or incomplete final answer")


def _request_error(exc: Exception) -> ModelError:
    status = getattr(exc, "status_code", None)
    suffix = f" (HTTP {status})" if isinstance(status, int) else ""
    kind = (
        TransientModelError
        if status in TRANSIENT_HTTP or isinstance(exc.__cause__, httpx.TransportError)
        else ModelError
    )
    return kind(f"Model request failed{suffix}")
