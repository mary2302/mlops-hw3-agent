import asyncio
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from pydantic import ValidationError

from nimbus.agent import retrieval

DIGEST = "a" * 64
PAYLOAD = {
    "index": "nimbusdesk/knowledge", "scope": "public", "status": "current",
    "model_digest": DIGEST, "document_id": "rule", "version": 2, "chunk_id": 0,
    "title": "Limits", "text": "One file", "source_kind": "manual",
}


def run(points, versions, *, question="  How large? ", digests=(DIGEST, DIGEST)):
    settings = retrieval.load_settings()
    config = settings.retrieval.model_copy(update={"top_k": 2, "score_threshold": 0.45})
    settings = settings.model_copy(update={"retrieval": config})
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"result": {"points": points}})

    async def search():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await retrieval.search_knowledge(question, settings, client, AsyncMock())

    with (
        patch.object(retrieval, "model_digest", side_effect=digests),
        patch.object(retrieval, "embed", return_value=[[1, 0]]) as embed,
        patch.object(retrieval, "active_versions", side_effect=versions),
    ):
        hits = asyncio.run(search())
        assert embed.await_args.args[0] == ["How large?"]
        return hits, requests


def test_dense_search_request_and_ranking():
    versions = {"rule": 2, "note": 1}
    note = {**PAYLOAD, "document_id": "note", "version": 1, "source_kind": "imported_note"}
    hits, requests = run([
        {"score": 0.9, "payload": PAYLOAD},
        {"score": 0.6, "payload": note},
    ], [versions, versions])
    assert [(h.payload.document_id, h.score) for h in hits] == [("rule", 0.9), ("note", 0.6)]
    request, = requests
    assert request.method == "POST" and request.url.path == "/collections/knowledge/points/query"
    body = json.loads(request.content)
    assert body["query"] == [1, 0]
    assert body["limit"] == 2 and body["score_threshold"] == 0.45
    assert body["with_payload"] and not body["with_vector"]
    assert {m["key"]: m["match"]["value"] for m in body["filter"]["must"]} == {
        "index": "nimbusdesk/knowledge", "scope": "public",
        "status": "current", "model_digest": DIGEST,
    }


def test_empty_public_snapshot_never_sends_an_open_query():
    assert run([], [{}]) == ([], [])


@pytest.mark.parametrize("current", [{}, {"rule": 3}])
def test_change_during_search(current):
    hits, _ = run([{"score": 1, "payload": PAYLOAD}], [{"rule": 2}, current])
    assert hits == []


@pytest.mark.parametrize("change", [{"status": "obsolete"}, {"scope": "tenant"}, {"version": 0}])
def test_invalid_response_rejected(change):
    with pytest.raises(ValidationError):
        run([{"score": 1, "payload": {**PAYLOAD, **change}}], [{"rule": 2}])


def test_model_change_and_blank_query():
    with pytest.raises(RuntimeError, match="model changed"):
        run([], [], digests=(DIGEST, "b" * 64))
    with pytest.raises(ValueError, match="Empty"):
        run([], [], question="   ")
