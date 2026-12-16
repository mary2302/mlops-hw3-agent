"""One real question. Read the credential and question on separate stdin lines."""

import asyncio
import json
import sys
from dataclasses import asdict

import httpx
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import create_async_engine

from nimbus.agent.engine import AgentContext, ToolEvent, stream_agent
from nimbus.agent.llm import GroqModel, ModelError
from nimbus.agent.tools import ToolRegistry
from nimbus.config import database_url, load_settings


async def main() -> None:
    token = SecretStr(sys.stdin.readline().strip())
    question = sys.stdin.readline().strip()
    if not token.get_secret_value() or not question:
        raise SystemExit("Expected demo credentials and a non-empty question")
    settings = load_settings()
    engine = create_async_engine(database_url(), hide_parameters=True)
    try:
        async with httpx.AsyncClient(trust_env=False) as domain, httpx.AsyncClient(
            trust_env=False
        ) as provider:
            registry = ToolRegistry(settings, domain, engine, token)
            model = GroqModel(settings.llm, provider)
            context = AgentContext(model, registry, settings.agent)
            async for event in stream_agent(question, context):
                body = asdict(event)
                if isinstance(event, ToolEvent):
                    body["result"] = json.loads(event.result)
                    body["sources"] = [source.model_dump() for source in event.sources]
                elif event.draft:
                    body["draft"] = event.draft.model_dump()
                print(json.dumps(body, ensure_ascii=False), flush=True)
    except ModelError as exc:
        raise SystemExit(str(exc)) from None
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
