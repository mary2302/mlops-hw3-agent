import asyncio
import json

import httpx
import pytest

from nimbus.agent.embeddings import embed, model_digest
from nimbus.config import EmbeddingSettings


SETTINGS = EmbeddingSettings(
    model="test", base_url="http://ollama:11434", dimensions=2, batch_size=2, timeout_seconds=2
)


def run(texts, handler):
    async def request():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await embed(texts, client, SETTINGS)

    return asyncio.run(request())


def test_batched_vectors_keep_input_order():
    batches = []

    def handler(request):
        assert request.url == "http://ollama:11434/api/embed"
        data = json.loads(request.content)
        assert data["model"] == "test" and data["truncate"] is False
        batches.append(data["input"])
        vectors = [[int(item), 1] for item in data["input"]]
        return httpx.Response(200, json={"model": "test", "embeddings": vectors})

    assert run(["1", "2", "3"], handler) == [[1, 1], [2, 1], [3, 1]]
    assert run([], handler) == []
    assert batches == [["1", "2"], ["3"]]


@pytest.mark.parametrize("model,vectors", [
    ("other", [[1, 2]]),
    ("test", []),
    ("test", [[1]]),
    ("test", [[0, 0]]),
    ("test", [[1, "NaN"]]),
])
def test_bad_embedding_response(model, vectors):
    def handler(request):
        return httpx.Response(200, json={"model": model, "embeddings": vectors})

    with pytest.raises(ValueError):
        run(["query"], handler)


@pytest.mark.parametrize("name,digest,error", [
    ("test", "a" * 64, None),
    ("test", "unknown", ValueError),
    ("other", "a" * 64, RuntimeError),
])
def test_model_digest(name, digest, error):
    def handler(request):
        assert request.url == "http://ollama:11434/api/tags"
        return httpx.Response(200, json={"models": [{"name": name, "digest": digest}]})

    async def request():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await model_digest(client, SETTINGS)

    if error:
        with pytest.raises(error):
            asyncio.run(request())
    else:
        assert asyncio.run(request()) == digest
