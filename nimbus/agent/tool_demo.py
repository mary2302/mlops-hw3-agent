"""Exercise the registry with sample tool calls, real Domain API and local search."""

import asyncio
import sys

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import create_async_engine

from nimbus.agent.model_demo import ScriptedModel
from nimbus.agent.tools import ToolRegistry
from nimbus.config import database_url, load_settings

CALLS = [
    ("get_account", {}),
    ("get_service_status", {"service_id": "upload"}),
    ("get_ticket", {"ticket_id": "T100"}),
    ("get_ticket", {"ticket_id": "T101"}),
    ("get_account", {"tenant_id": "borealis"}),
    ("create_ticket", {
        "service_id": "upload", "priority": "P2",
        "subject": "Медленная загрузка", "description": "Загрузка занимает несколько минут.",
    }),
    ("search_knowledge", {"query": "Можно загрузить файл 800 МиБ на Team?"}),
]


async def demo() -> None:
    token = SecretStr(sys.stdin.read().strip())
    if not token.get_secret_value():
        raise SystemExit("Missing demo credential")
    settings = load_settings()
    engine = create_async_engine(database_url(), hide_parameters=True)
    model = ScriptedModel([
        AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{i}"}])
        for i, (name, args) in enumerate(CALLS, 1)
    ], chunks=[])
    messages: list[BaseMessage] = [HumanMessage(content="Проверка инструментов")]
    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            registry = ToolRegistry(settings, client, engine, token)
            for _ in CALLS:
                decision = await model.decide(messages, registry.schemas)
                call, = decision.tool_calls
                result = await registry.execute(call["name"], call["args"])
                reply = result.message(call["id"])
                messages.extend([decision, reply])
                print(reply.tool_call_id, call["name"], reply.status, reply.content)
                for item in result.decisions:
                    print(" ", item.document_id, item.version, item.reason)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(demo())
