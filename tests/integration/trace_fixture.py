"""Produce a cited SSE turn on the isolated stack with scripted model output."""

import asyncio
import json
import os
import sys
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage

from nimbus.agent.cli import read_events
from nimbus.agent.llm import ModelError
from nimbus.agent.model_demo import ScriptedModel
from nimbus.api.agent import app

READY = AIMessage(content="ГОТОВО")


def call(name, call_id, **args):
    return AIMessage(content="", tool_calls=[{"id": call_id, "name": name, "args": args}])


async def vectors(texts, client, settings):
    return [[1.0, 0.0] for _ in texts]


class Interrupted(ScriptedModel):
    async def decide(self, messages, tools):
        raise ModelError("Private provider detail")


async def main():
    async with app.router.lifespan_context(app):
        settings = app.state.settings
        app.state.settings = settings.model_copy(update={
            "embeddings": settings.embeddings.model_copy(update={"dimensions": 2, "batch_size": 1}),
        })
        token = os.environ["NIMBUS_TOKEN_alice"]
        headers = {"Authorization": "Bearer " + token, "Accept": "text/event-stream"}
        model = ScriptedModel([
            call("get_account", "account-private-id"),
            call("search_knowledge", "source-private-id", query="лимит PRIVATE_QUERY"),
            READY,
        ], ["Для Team лимит одного файла — ", "1024 МиБ [upload_", "limits v2]."])

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://agent", headers=headers) as api:
            dialog = sys.argv[1]
            question = "Почему не загружается файл 1300 МиБ на моём тарифе?"
            results = {}
            for key, active, text in (
                ("ordinary", model, question),
                ("no_text", ScriptedModel([READY], ["НЕТ_ДАННЫХ"]), "Private fallback wording"),
                ("failure", Interrupted([], []), "Private interrupted wording"),
            ):
                path = f"/dialogs/{dialog}-{key}/messages"
                with patch("nimbus.api.conversations.GroqModel", return_value=active):
                    response = await api.post(path, json={"text": text})
                assert response.status_code == 200
                frames = list(read_events(response.text.splitlines()))
                request_id = frames[0][1]["request_id"]
                answer = "".join(data["text"] for name, data in frames if name == "text_delta")
                results[key] = {"request_id": request_id, "terminal": frames[-1][0], "answer": answer}
                if key == "ordinary":
                    turns = (await api.get(path)).json()
                    assert turns[0]["question"] == question and turns[0]["answer"] == answer
            print(json.dumps({"sample": results, "ordinary_question": question}, ensure_ascii=False))


with (
    patch("nimbus.agent.retrieval.embed", vectors),
    patch("nimbus.agent.retrieval.model_digest", return_value="a" * 64),
):
    asyncio.run(main())
