"""Offline demonstration and reusable scripted model for contract tests."""

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from nimbus.agent.llm import AgentModel, ToolSchema
from nimbus.agent.tools import AccountQuery


class ScriptedModel:
    """Each instance plays one explicit script, independent of question wording."""

    def __init__(self, decisions: Sequence[AIMessage], chunks: Sequence[str]):
        self.decisions = deque(decisions)
        self.chunks = tuple(chunks)

    async def decide(
        self, messages: Sequence[BaseMessage], tools: Sequence[ToolSchema]
    ) -> AIMessage:
        if not self.decisions:
            raise AssertionError("Unexpected extra planning step")
        return self.decisions.popleft()

    async def stream_answer(self, messages: Sequence[BaseMessage]) -> AsyncIterator[str]:
        for chunk in self.chunks:
            yield chunk


async def demo() -> None:
    print("Offline demo with a scripted model and a sample account")
    model: AgentModel = ScriptedModel(
        decisions=[AIMessage(content="", tool_calls=[
            {"id": "call_1", "name": "get_account", "args": {}}
        ])],
        chunks=["Тариф", " — Team."],
    )
    messages: list[BaseMessage] = [HumanMessage(content="Какой у меня тариф?")]
    decision = await model.decide(messages, [AccountQuery])
    call, = decision.tool_calls
    print("Tool request", call)
    AccountQuery.model_validate(call["args"])
    result = ToolMessage(content='{"plan":"Team"}', tool_call_id=call["id"])
    print("Sample tool result", result.tool_call_id, result.content)
    messages.extend([decision, result])
    async for chunk in model.stream_answer(messages):
        print("Text delta", repr(chunk))


if __name__ == "__main__":
    asyncio.run(demo())
