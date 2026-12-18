"""Evaluation-only ASGI entry points, mounted outside the production image."""

import os

from nimbus.api.domain import app as domain_app
from nimbus.api.agent import app as agent
from nimbus.agent.memory import Memory
from nimbus.agent import engine

fault = os.getenv("EVALUATION_FAULT")
lost = False


async def domain(scope, receive, send):
    """Drop the first 201 body after commit. Uvicorn closes the incomplete response."""
    async def forward(message):
        global lost
        if (fault == "lost_write_response_once" and not lost
                and scope.get("path") == "/tickets" and scope.get("method") == "POST"
                and message["type"] == "http.response.start" and message["status"] == 201):
            lost = True
            await send(message)
            raise ConnectionResetError("Evaluation: drop response after commit")
        await send(message)

    await domain_app(scope, receive, forward)


original_messages = engine.messages


async def observed_messages(state, ctx, *, final):
    messages = await original_messages(state, ctx, final=final)
    if ctx.trace:
        ctx.trace.event("evaluation_context", phase="answer" if final else "plan",
                        private_marker=any("PRIVATE-" in m.content for m in messages))
    return messages


engine.messages = observed_messages


if fault == "stale_vector_memory":
    from unittest.mock import patch

    original_delete = Memory.delete

    async def delayed_delete(self, owner, key):
        # Commit the real deletion but postpone the vector write. Probe the surviving
        # point with its own vector, even if the agent skips search for empty memory.
        with patch.object(self, "sync", return_value=False):
            indexed = await original_delete(self, owner, key)
        response = await self.client.post(self.url + "/points/scroll", json={
            "filter": {"must": [{"key": "user_id", "match": {"value": owner}}]},
            "with_payload": True, "with_vector": True, "limit": 1,
        })
        response.raise_for_status()
        point, = response.json()["result"]["points"]
        query = await self.client.post(self.url + "/points/query", json={
            "query": point["vector"], "limit": 1, "with_payload": True,
        })
        query.raise_for_status()
        hit, = query.json()["result"]["points"]
        if hit["id"] != point["id"]:
            raise RuntimeError("Missing stale vector")
        print("EVALUATION_STALE_VECTOR", hit["id"], hit["payload"]["version"], flush=True)
        return indexed

    Memory.delete = delayed_delete
