"""Dense retrieval of published public knowledge. Returned text is untrusted."""

import argparse
import asyncio
import json
import sys
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, FiniteFloat, NonNegativeInt, PositiveInt
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from nimbus.agent.embeddings import embed, model_digest
from nimbus.config import Settings, database_url, load_settings
from nimbus.storage.models import KnowledgeVersion


class Fragment(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_min_length=1)

    index: Literal["nimbusdesk/knowledge"]
    scope: Literal["public"]
    status: Literal["current"]
    model_digest: str
    document_id: str
    version: PositiveInt
    chunk_id: NonNegativeInt
    title: str
    text: str
    source_kind: Literal["manual", "imported_note"]


class SearchHit(BaseModel):
    score: FiniteFloat
    payload: Fragment


async def active_versions(engine: AsyncEngine, collection: str, digest: str) -> dict[str, int]:
    async with engine.connect() as connection:
        rows = await connection.execute(select(KnowledgeVersion.__table__))
        versions = {}
        for row in rows:
            if row.collection != collection or row.model_digest != digest:
                raise RuntimeError("Knowledge index does not match collection or model. Run make index")
            versions[row.document_id] = row.active_version
        return versions


def knowledge_filter(versions: dict[str, int], digest: str) -> dict:
    # Match each ID with its own version. Independent lists would allow stale pairs.
    return {
        "must": [
            {"key": "index", "match": {"value": "nimbusdesk/knowledge"}},
            {"key": "scope", "match": {"value": "public"}},
            {"key": "status", "match": {"value": "current"}},
            {"key": "model_digest", "match": {"value": digest}},
        ],
        "should": [
            {"must": [
                {"key": "document_id", "match": {"value": key}},
                {"key": "version", "match": {"value": version}},
            ]}
            for key, version in versions.items()
        ],
    }


async def search_knowledge(
    question: str, settings: Settings, client: httpx.AsyncClient, engine: AsyncEngine
) -> list[SearchHit]:
    if not question.strip():
        raise ValueError("Empty search query")
    model = settings.embeddings
    collection = settings.knowledge_collection
    digest = await model_digest(client, model)
    vector, = await embed([question.strip()], client, model)
    if await model_digest(client, model) != digest:
        raise RuntimeError("Ollama model changed during search")

    versions = await active_versions(engine, collection, digest)
    if not versions:
        return []
    config = settings.retrieval
    body = {
        "query": vector,
        "filter": knowledge_filter(versions, digest),
        "limit": config.top_k,
        "with_payload": True,
        "with_vector": False,
    }
    if config.score_threshold is not None:
        body["score_threshold"] = config.score_threshold
    response = await client.post(
        f"{str(settings.qdrant_url).rstrip('/')}/collections/{collection}/points/query",
        json=body, timeout=config.timeout_seconds,
    )
    response.raise_for_status()
    hits = [SearchHit.model_validate(p) for p in response.json()["result"]["points"]]
    # A publication or access revocation may have happened during the HTTP call.
    current = await active_versions(engine, collection, digest)
    return [
        hit for hit in hits
        if hit.payload.model_digest == digest
        and versions.get(hit.payload.document_id) == hit.payload.version
        and current.get(hit.payload.document_id) == hit.payload.version
    ][:config.top_k]


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", action="store_true", help="One input question per line")
    args = parser.parse_args()
    settings = load_settings()
    engine = create_async_engine(database_url(), hide_parameters=True)
    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            for question in sys.stdin:
                hits = await search_knowledge(question, settings, client, engine)
                if args.jsonl:
                    print(json.dumps([h.model_dump() for h in hits], ensure_ascii=False))
                    continue
                if not hits:
                    print("No matching public fragments.")
                for rank, hit in enumerate(hits, 1):
                    p = hit.payload
                    print(f"{rank}. {p.document_id} v{p.version} #{p.chunk_id} "
                          f"score={hit.score:.6f} [{p.source_kind}]")
                    print(f"{p.title}\n{p.text}\n")
                break
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
