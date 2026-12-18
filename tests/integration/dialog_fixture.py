"""Run real Agent API and storage in the test container, substituting only the models."""

import asyncio
import json
import os
import sys
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage

from nimbus.agent.dialogs import DialogStore
from nimbus.agent.llm import ModelError
from nimbus.agent.memory import Memory, rebuild
from nimbus.agent.model_demo import ScriptedModel
from nimbus.api.agent import app

READY = AIMessage(content="ГОТОВО")


def auth(user):
    return {"Authorization": "Bearer " + os.environ["NIMBUS_TOKEN_" + user]}


async def vector(texts, client, settings):
    return [[1.0, 0.0] if "other-vector" not in text else [0.0, 1.0] for text in texts]


class Spy(ScriptedModel):
    async def decide(self, messages, tools):
        self.plan = messages
        return await super().decide(messages, tools)

    def stream_answer(self, messages):
        self.final = messages
        return super().stream_answer(messages)


async def ask(api, path, model, text="Question"):
    with patch("nimbus.api.conversations.GroqModel", return_value=model):
        response = await api.post(path, json={"text": text})
        assert response.status_code == 200, response.text
        return response.json()


async def proposals(api, dialog):
    draft = json.loads(sys.argv[3])
    path = f"/dialogs/{dialog}"
    pending = path + "/proposals/pending"

    async def send(question, data=None):
        reply = READY if data is None else AIMessage(
            content="", tool_calls=[{"id": "demo", "name": "create_ticket", "args": data}],
        )
        return await ask(api, path + "/messages", Spy([reply], ["Требуется подтверждение."]), question)

    first = await send("Подготовь обращение", draft)
    assert first["status"] == "confirmation_required"
    assert (await api.get(pending)).json() == first["proposal"]
    assert (await send("да"))["status"] == "completed"
    assert (await api.get(pending)).json() == first["proposal"]
    revised = {**draft, "subject": "Search problem with report.csv"}
    second = await send("Уточни тему", revised)
    assert second["proposal"]["proposal_id"] != first["proposal"]["proposal_id"]
    assert second["proposal"]["draft"] == revised


async def setup(api, dialog):
    path = f"/dialogs/{dialog}/messages"
    assert (await api.put("/memory/style", json={"value": "Linux"})).json()["indexed"]
    assert (await api.put("/memory/other", json={"value": "other-vector"})).json()["indexed"]
    assert (await api.put("/memory/style", headers=auth("boris"),
                          json={"value": "PRIVATE"})).json()["indexed"]
    model = Spy([READY], ["Linux"])
    result = await ask(api, path, model, "First")
    assert result["status"] == "completed"
    assert "Linux" in repr(model.final) and "Linux" not in repr(model.plan)
    assert "PRIVATE" not in repr(model.final) and "other-vector" not in repr(model.final)
    # Simulate a corrupt reference that claims another user's point belongs to Alice.
    state = app.state
    index = Memory(state.engine, state.http, state.settings)
    response = await state.http.post(index.url + "/points/scroll", json={
        "filter": {"must": [{"key": "user_id", "match": {"value": "boris"}}]},
        "with_payload": True, "with_vector": False,
    })
    point = response.json()["result"]["points"][0]
    assert "PRIVATE" not in str(point) and "value" not in point["payload"]
    point["payload"]["user_id"] = "alice"

    def corrupt(request):
        conditions = json.loads(request.content)["filter"]["must"]
        assert {"key": "user_id", "match": {"value": "alice"}} in conditions
        return httpx.Response(200, json={"result": {"points": [point]}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(corrupt)) as client:
        assert await Memory(state.engine, client, state.settings).search("alice", "question") == []


async def memory(api, dialog):
    path = f"/dialogs/{dialog}/messages"
    other = f"/dialogs/{dialog}-new/messages"
    assert (await api.get(path)).json()[0]["answer"] == "Linux"
    assert (await api.get(path, headers=auth("olga"))).json() == []
    assert (await api.get("/memory/style", headers=auth("olga"))).status_code == 404
    assert (await api.get("/memory/style")).json()["value"] == "Linux"
    assert (await api.get("/memory/style?user_id=boris")).status_code == 422
    assert (await api.put("/memory/style", json={"value": "X", "user_id": "boris"})).status_code == 422
    model = Spy([READY], ["Linux"])
    result = await ask(api, other, model)
    assert "Linux" in repr(model.final) and "First" not in repr(model.final)
    assert "PRIVATE" not in repr(model.final)
    request = "/requests/" + result["request_id"]
    assert (await api.get(request)).json()["status"] == "completed"
    assert (await api.get(request, headers=auth("anton"))).status_code == 404
    model = Spy([READY], ["Follow-up"])
    await ask(api, path, model, "Second")
    assert "First" in repr(model.final) and "First" in repr(model.plan)
    with patch.object(Memory, "sync", return_value=False):
        saved = await api.put("/memory/style", json={"value": "macOS"})
        assert saved.json() == {"saved": True, "indexed": False}
        assert (await api.post("/memory/search", json={"text": "OS"})).json() == []
    with patch("nimbus.agent.memory.load_settings", return_value=app.state.settings):
        await rebuild()
    assert (await api.get("/memory/style")).json()["value"] == "macOS"
    model = Spy([READY], ["macOS"])
    await ask(api, path, model)
    assert "macOS" in repr(model.final) and "Linux" not in repr(model.final)
    with patch.object(Memory, "sync", return_value=False):
        deleted = await api.delete("/memory/style")
        assert deleted.json() == {"deleted": True, "indexed": False}
    assert (await api.get("/memory/style")).status_code == 404
    model = Spy([READY], ["No saved fact"])
    await ask(api, path, model)
    assert not any(value in repr(model.final) for value in ("Linux", "macOS", "PRIVATE"))
    assert len((await api.get(path)).json()) == 4
    assert (await api.get("/memory/style", headers=auth("boris"))).json()["value"] == "PRIVATE"
    assert (await api.delete("/memory/other")).json()["indexed"]
    assert (await api.delete("/memory/style", headers=auth("boris"))).json()["indexed"]


async def budget(api, dialog):
    path = f"/dialogs/{dialog}/messages"
    expected = sys.argv[3]
    steps = 1 if expected == "step_limit" else 2
    settings = app.state.settings
    limits = settings.agent.model_copy(update={"max_steps": steps, "max_identical_calls": 1})
    calls = [
        AIMessage(content="", tool_calls=[{"id": str(i), "name": "get_account", "args": {}}])
        for i in range(steps)
    ]
    app.state.settings = settings.model_copy(update={"agent": limits})
    try:
        result = await ask(api, path, Spy(calls, []))
    finally:
        app.state.settings = settings
    assert result["status"] == expected and result["text"].strip()
    assert [tool["name"] for tool in result["tools"]] == ["get_account"]
    state = (await api.get("/requests/" + result["request_id"])).json()
    assert (state["status"], state["outcome"]) == ("failed", expected)
    assert (await api.get(path)).json() == []
    recovered = await ask(api, path, Spy([READY], ["OK"]))
    assert recovered["status"] == "completed"
    assert [turn["request_id"] for turn in (await api.get(path)).json()] == [recovered["request_id"]]


async def concurrency(api, dialog):
    path = f"/dialogs/{dialog}/messages"
    started, release = asyncio.Event(), asyncio.Event()

    class Waiting(Spy):
        async def decide(self, messages, tools):
            started.set()
            await release.wait()
            return READY

    async def send_blocked():
        return await api.post(path, json={"text": "First"})

    with patch("nimbus.api.conversations.GroqModel", return_value=Waiting([], ["Done"])):
        task = asyncio.create_task(send_blocked())
        await asyncio.wait_for(started.wait(), 5)
        try:
            assert (await send_blocked()).status_code == 409
            assert (await api.get(path)).json() == []
            result = await ask(api, f"/dialogs/{dialog}-parallel/messages", Spy([READY], ["OK"]))
            assert result["status"] == "completed"
            # The same dialog ID is independent for another owner, even while Alice is busy.
            with patch("nimbus.api.conversations.GroqModel", return_value=Spy([READY], ["Boris only"])):
                other = await api.post(path, headers=auth("boris"), json={"text": "Other question"})
            assert other.json()["status"] == "completed"
            assert (await api.get(path)).json() == []
        finally:
            release.set()
        assert (await task).status_code == 200
    assert [turn["answer"] for turn in (await api.get(path)).json()] == ["Done"]
    theirs = await api.get(path, headers=auth("boris"))
    assert [turn["answer"] for turn in theirs.json()] == ["Boris only"]

    class Broken(Spy):
        async def stream_answer(self, messages):
            yield "Private partial"
            raise ModelError("Interrupted")

    result = await ask(api, path, Broken([READY], []))
    assert result["status"] == "model_error"
    assert (await api.get("/requests/" + result["request_id"])).json()["status"] == "failed"
    assert len((await api.get(path)).json()) == 1
    started.clear()
    release.clear()
    with patch("nimbus.api.conversations.GroqModel", return_value=Waiting([], [])):
        task = asyncio.create_task(send_blocked())
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    assert len((await api.get(path)).json()) == 1
    store = DialogStore(app.state.engine, "alice", dialog)
    stale = await store.start(0.01)
    await asyncio.sleep(0.03)
    model = Spy([READY], ["Recovered"])
    assert (await ask(api, path, model))["status"] == "completed"
    assert "Other question" not in repr(model.plan)
    assert "Boris only" not in repr(model.final)
    assert (await api.get(f"/requests/{stale}")).json()["status"] == "timed_out"


async def main():
    async with app.router.lifespan_context(app):
        settings = app.state.settings
        app.state.settings = settings.model_copy(update={
            "embeddings": settings.embeddings.model_copy(update={"dimensions": 2}),
            "memory": settings.memory.model_copy(update={"collection": "memory_fixture"}),
        })
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://agent", headers=auth("alice")) as api:
            actions = {"setup": setup, "memory": memory, "proposals": proposals,
                       "concurrency": concurrency, "budget": budget}
            await actions[sys.argv[1]](api, sys.argv[2])


with patch("nimbus.agent.memory.embed", vector), patch("nimbus.agent.memory.model_digest", return_value="a"*64):
    asyncio.run(main())
