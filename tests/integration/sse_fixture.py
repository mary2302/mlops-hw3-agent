"""Exercise SSE over a real TCP connection with the production ASGI app."""

import asyncio
import json
import os
import socket
import sys
from unittest.mock import patch

import httpx
import uvicorn
from langchain_core.messages import AIMessage

from nimbus.agent.llm import ModelError
from nimbus.agent.model_demo import ScriptedModel
from nimbus.api.agent import app

READY = AIMessage(content="ГОТОВО")
ACCOUNT = AIMessage(content="", tool_calls=[{"name": "get_account", "args": {}, "id": "account"}])


async def events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    name, data = None, None
    async for line in response.aiter_lines():
        if line.startswith("event: "):
            name = line.removeprefix("event: ")
        elif line.startswith("data: "):
            data = json.loads(line.removeprefix("data: "))
        elif not line and name and data:
            yield name, data
            name, data = None, None


def post(api, path):
    return api.stream("POST", path, json={"text": "Question"}, headers={"Accept": "text/event-stream"})


class PausedAnswer(ScriptedModel):
    def __init__(self, with_tool=False):
        super().__init__([ACCOUNT, READY] if with_tool else [READY], [])
        self.paused = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = asyncio.Event()

    async def stream_answer(self, messages):
        try:
            yield "First"
            self.paused.set()
            await self.release.wait()
            yield " second"
        finally:
            self.closed.set()


async def progressive(api, path):
    model = PausedAnswer(with_tool=True)
    with patch("nimbus.api.conversations.GroqModel", return_value=model):
        async with post(api, path) as response:
            stream = events(response)
            first = [await anext(stream) for _ in range(4)]
            assert [event for event, _ in first] == [
                "request_started", "tool_started", "tool_completed", "text_delta",
            ]
            request_id = first[0][1]["request_id"]
            assert all(data["request_id"] == request_id for _, data in first)
            assert first[1][1]["call_id"] == first[2][1]["call_id"] == "account"
            assert first[3][1]["text"] == "First"
            await asyncio.wait_for(model.paused.wait(), 3)
            assert (await api.get(path)).json() == []
            assert (await api.get(f"/requests/{request_id}")).json()["status"] == "running"
            assert (await api.post(path, json={"text": "Concurrent"})).status_code == 409
            model.release.set()
            tail = [event async for event in stream]
            assert [(name, data.get("text")) for name, data in tail] == [
                ("text_delta", " second"), ("request_completed", None),
            ]
            assert all(data["request_id"] == request_id for _, data in tail)
        assert (await api.get(path)).json()[0]["answer"] == "First second"


async def disconnect(api, path):
    model = PausedAnswer()
    with patch("nimbus.api.conversations.GroqModel", return_value=model):
        async with post(api, path) as response:
            stream = events(response)
            name, first = await anext(stream)
            assert name == "request_started"
            assert (await anext(stream))[0] == "text_delta"
            await asyncio.wait_for(model.paused.wait(), 3)
        await asyncio.wait_for(model.closed.wait(), 3)
        status_path = f"/requests/{first['request_id']}"
        for _ in range(40):
            state = (await api.get(status_path)).json()["status"]
            if state != "running":
                break
            await asyncio.sleep(0.025)
        assert state == "cancelled"
        assert (await api.get(path)).json() == []
        assert not model.release.is_set()


async def failures(api, dialog):
    class Interrupted(ScriptedModel):
        async def stream_answer(self, messages):
            yield "Partial"
            raise ModelError("Interrupted")

    for suffix, model, expected in (
        ("broken", Interrupted([READY], []), "failed"),
        ("timeout", PausedAnswer(), "timed_out"),
    ):
        path = f"/dialogs/{dialog}-{suffix}/messages"
        settings = app.state.settings
        try:
            if suffix == "timeout":
                app.state.settings = settings.model_copy(update={
                    "agent": settings.agent.model_copy(update={"timeout_seconds": 0.6}),
                })
            with patch("nimbus.api.conversations.GroqModel", return_value=model):
                async with post(api, path) as response:
                    items = [item async for item in events(response)]
        finally:
            app.state.settings = settings
        assert items[-1][0] == "request_failed"
        assert items[-1][1]["state"] == expected
        assert (await api.get(f"/requests/{items[0][1]['request_id']}")).json()["status"] == expected
        assert (await api.get(path)).json() == []


async def proposal(api, dialog):
    base = f"/dialogs/{dialog}-proposal"
    draft = AIMessage(content="", tool_calls=[{
        "name": "create_ticket", "id": "draft",
        "args": {
            "service_id": "upload", "priority": "P2", "subject": "Upload",
            "description": "Upload is slow.",
        },
    }])
    model = ScriptedModel([draft], [])
    with patch("nimbus.api.conversations.GroqModel", return_value=model):
        async with post(api, f"{base}/messages") as response:
            items = [item async for item in events(response)]
    assert [name for name, _ in items] == [
        "request_started", "tool_started", "tool_completed", "proposal", "request_completed",
    ]
    assert items[-1][1]["status"] == "confirmation_required"
    assert (await api.get(f"{base}/proposals/pending")).json() == items[-2][1]["proposal"]


async def main():
    dialog = sys.argv[1]
    token = os.environ["NIMBUS_TOKEN_alice"]
    config = uvicorn.Config(app, log_level="error", lifespan="on", access_log=False)
    server = uvicorn.Server(config)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(15):
                while not server.started:
                    await asyncio.sleep(0.01)
                async with httpx.AsyncClient(
                    base_url=f"http://127.0.0.1:{port}",
                    headers={"Authorization": f"Bearer {token}"}, trust_env=False, timeout=5,
                ) as api:
                    await progressive(api, f"/dialogs/{dialog}/messages")
                    await disconnect(api, f"/dialogs/{dialog}-disconnect/messages")
                    await failures(api, dialog)
                    await proposal(api, dialog)
        finally:
            server.should_exit = True
            await serving


asyncio.run(main())
