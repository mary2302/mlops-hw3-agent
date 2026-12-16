"""Publish a full snapshot of the public knowledge base from JSONL."""

import asyncio
import sys
from itertools import batched

import httpx
from sqlalchemy import Connection, create_engine, delete, insert, text
from sqlalchemy.pool import NullPool

from nimbus.agent.embeddings import embed, model_digest
from nimbus.agent.knowledge import Chunk, prepare_chunks
from nimbus.config import Settings, database_url, load_settings
from nimbus.storage.models import KnowledgeVersion


async def count_points(client: httpx.AsyncClient, url: str, conditions: dict) -> int:
    response = await client.post(
        f"{url}/points/count", json={"exact": True, "filter": conditions}
    )
    response.raise_for_status()
    return response.json()["result"]["count"]


async def ensure_collection(
    client: httpx.AsyncClient, url: str, dimensions: int, digest: str
) -> None:
    info = await client.get(url)
    if info.status_code == 404:
        created = await client.put(url, json={"vectors": {"size": dimensions, "distance": "Cosine"}})
        created.raise_for_status()
        return
    info.raise_for_status()
    vectors = info.json()["result"]["config"]["params"]["vectors"]
    if vectors.get("size") != dimensions or vectors.get("distance") != "Cosine":
        raise ValueError("Incompatible vectors. Choose a new knowledge_collection and reindex")
    # Reject foreign points too, before any upsert or cleanup.
    compatible = {"must": [
        {"key": "index", "match": {"value": "nimbusdesk/knowledge"}},
        {"key": "model_digest", "match": {"value": digest}},
    ]}
    if await count_points(client, url, {"must_not": [compatible]}):
        raise ValueError("Incompatible model or data. Choose a new knowledge_collection and reindex")


def point(chunk: Chunk, vector: list[float], digest: str) -> dict:
    doc = chunk.document
    return {
        "id": str(chunk.point_id),
        "vector": vector,
        "payload": {
            "index": "nimbusdesk/knowledge",
            "model_digest": digest,
            "document_id": doc.document_id,
            "version": doc.version,
            "chunk_id": chunk.chunk_id,
            "title": doc.title,
            "text": chunk.text,
            "scope": doc.scope,
            "status": doc.status,
            "source_kind": doc.source_kind,
        },
    }


async def write(client: httpx.AsyncClient, method: str, url: str, body: dict) -> None:
    response = await client.request(method, url, params={"wait": "true"}, json=body)
    response.raise_for_status()
    if response.json()["result"]["status"] != "completed":
        raise RuntimeError("Qdrant write did not complete")


def publish_versions(
    connection: Connection, chunks: list[Chunk], collection: str, digest: str
) -> None:
    versions = {c.document.document_id: c.document.version for c in chunks}
    # One transaction also retires documents removed or made private in this snapshot.
    connection.execute(delete(KnowledgeVersion))
    if versions:
        connection.execute(insert(KnowledgeVersion), [
            {"document_id": key, "active_version": version,
             "collection": collection, "model_digest": digest}
            for key, version in versions.items()
        ])
    connection.commit()


async def index_knowledge(
    lines: list[str], settings: Settings, client: httpx.AsyncClient, connection: Connection
) -> int:
    if not any(line.strip() for line in lines):
        raise ValueError("Refusing an empty knowledge snapshot")
    chunks = prepare_chunks(lines)
    model = settings.embeddings
    url = f"{str(settings.qdrant_url).rstrip('/')}/collections/{settings.knowledge_collection}"

    # The session lock spans the commit and cleanup. NullPool closes the session on exit.
    if not connection.scalar(text("SELECT pg_try_advisory_lock(hashtext('nimbusdesk.knowledge'))")):
        raise RuntimeError("Another knowledge indexing job is running")
    connection.commit()
    digest = await model_digest(client, model)
    await ensure_collection(client, url, model.dimensions, digest)
    vectors = await embed([c.embedding_input for c in chunks], client, model)
    if digest != await model_digest(client, model):
        raise RuntimeError("Ollama model changed during indexing")

    ids = [str(chunk.point_id) for chunk in chunks]
    for batch in batched(zip(chunks, vectors, strict=True), model.batch_size):
        points = [point(chunk, vector, digest) for chunk, vector in batch]
        await write(client, "PUT", f"{url}/points", {"points": points})
    if ids and await count_points(client, url, {"must": [{"has_id": ids}]}) != len(ids):
        raise RuntimeError("Incomplete knowledge snapshot in Qdrant")

    publish_versions(connection, chunks, settings.knowledge_collection, digest)
    stale = {"must": [{"key": "index", "match": {"value": "nimbusdesk/knowledge"}}]}
    if ids:
        stale["must_not"] = [{"has_id": ids}]
    if await count_points(client, url, stale):
        await write(client, "POST", f"{url}/points/delete", {"filter": stale})
    total = await count_points(client, url, {})
    if total != len(ids):
        raise RuntimeError("Unexpected point count after cleanup. Retry indexing")
    return total


async def main() -> None:
    settings = load_settings()
    engine = create_engine(database_url(), hide_parameters=True, poolclass=NullPool)
    async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
        with engine.connect() as connection:
            count = await index_knowledge(sys.stdin.readlines(), settings, client, connection)
    print(f"{settings.knowledge_collection}: {count} public current points")


if __name__ == "__main__":
    asyncio.run(main())
