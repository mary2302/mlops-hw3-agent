"""PostgreSQL owns personal facts. Qdrant only suggests versioned references."""

import asyncio
from uuid import UUID, uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field, PositiveInt
from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

from nimbus.agent.embeddings import embed, model_digest
from nimbus.agent.index import write
from nimbus.config import Settings, database_url, load_settings
from nimbus.storage.models import MemoryFact

INDEX = "nimbusdesk/memory"


class FactInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    value: str = Field(min_length=1, max_length=512)


class Fact(BaseModel):
    key: str
    value: str
    version: PositiveInt


class Reference(BaseModel):
    memory_id: UUID
    user_id: str
    version: PositiveInt
    model_digest: str
    index: str


class MemoryUnavailable(Exception):
    pass


class Memory:
    def __init__(self, engine: AsyncEngine, client: httpx.AsyncClient, settings: Settings):
        self.engine = engine
        self.client = client
        self.model = settings.embeddings
        self.config = settings.memory
        self.url = f"{str(settings.qdrant_url).rstrip('/')}/collections/{self.config.collection}"

    async def get(self, owner: str, key: str) -> Fact | None:
        async with AsyncSession(self.engine) as db:
            row = await db.scalar(select(MemoryFact).where(
                MemoryFact.user_id == owner, MemoryFact.key == key, MemoryFact.deleted_at.is_(None)
            ))
            return Fact.model_validate(row, from_attributes=True) if row else None

    async def put(self, owner: str, key: str, value: str) -> bool:
        async with self.engine.begin() as conn:
            memory_id = await conn.scalar(
                insert(MemoryFact).values(
                    memory_id=uuid4(), user_id=owner, key=key, value=value,
                    version=1, changed_at=func.clock_timestamp(),
                ).on_conflict_do_update(
                    constraint="memory_owner_key",
                    set_=dict(value=value, version=MemoryFact.version + 1,
                              changed_at=func.clock_timestamp(), deleted_at=None),
                ).returning(MemoryFact.memory_id)
            )
        return await self.sync(memory_id)

    async def delete(self, owner: str, key: str) -> bool | None:
        async with self.engine.begin() as conn:
            memory_id = await conn.scalar(
                update(MemoryFact).where(
                    MemoryFact.user_id == owner, MemoryFact.key == key, MemoryFact.deleted_at.is_(None)
                ).values(value=None, version=MemoryFact.version + 1,
                         deleted_at=func.clock_timestamp(), changed_at=func.clock_timestamp())
                .returning(MemoryFact.memory_id)
            )
        return await self.sync(memory_id) if memory_id else None

    async def _vector(self, text: str) -> tuple[str, list[float]]:
        digest = await model_digest(self.client, self.model)
        vector, = await embed([text], self.client, self.model)
        if digest != await model_digest(self.client, self.model):
            raise MemoryUnavailable
        return digest, vector

    async def sync(self, memory_id: UUID) -> bool:
        # The fact has already committed. Serialize repairs and writes for this row only.
        try:
            async with AsyncSession(self.engine) as db, db.begin():
                row = await db.get(MemoryFact, memory_id, with_for_update=True)
                if row is None:
                    return True
                info = await self.client.get(self.url)
                if row.deleted_at is not None:
                    if info.status_code != 404:
                        info.raise_for_status()
                        await write(self.client, "POST", f"{self.url}/points/delete",
                                    {"points": [str(memory_id)]})
                    return True
                if info.status_code == 404:
                    created = await self.client.put(self.url, json={
                        "vectors": {"size": self.model.dimensions, "distance": "Cosine"}
                    })
                    if created.status_code != 409:  # concurrent first write
                        created.raise_for_status()
                    info = await self.client.get(self.url)
                info.raise_for_status()
                vectors = info.json()["result"]["config"]["params"]["vectors"]
                if vectors["size"] != self.model.dimensions or vectors["distance"] != "Cosine":
                    return False
                digest, vector = await self._vector(f"{row.key}: {row.value}")
                ref = Reference(memory_id=memory_id, user_id=row.user_id, version=row.version,
                                model_digest=digest, index=INDEX)
                await write(self.client, "PUT", f"{self.url}/points", {"points": [{
                    "id": str(memory_id), "vector": vector, "payload": ref.model_dump(mode="json"),
                }]})
                return True
        except (httpx.HTTPError, ValueError, KeyError, TypeError, RuntimeError, MemoryUnavailable):
            return False

    async def search(self, owner: str, query: str) -> list[Fact]:
        async with self.engine.connect() as conn:
            exists = await conn.scalar(select(MemoryFact.memory_id).where(
                MemoryFact.user_id == owner, MemoryFact.deleted_at.is_(None),
            ).limit(1))
        if not exists:
            return []
        try:
            digest, vector = await self._vector(query)
            filters = {"index": INDEX, "user_id": owner, "model_digest": digest}
            response = await self.client.post(f"{self.url}/points/query", json={
                "query": vector, "limit": self.config.top_k,
                "score_threshold": self.config.score_threshold,
                "filter": {"must": [
                    {"key": k, "match": {"value": v}} for k, v in filters.items()
                ]},
                "with_payload": True, "with_vector": False,
            })
            response.raise_for_status()
            refs = []
            for hit in response.json()["result"]["points"][:self.config.top_k]:
                ref = Reference.model_validate(hit["payload"])
                if (ref.user_id == owner and ref.model_digest == digest and ref.index == INDEX
                        and str(ref.memory_id) == hit["id"]):
                    refs.append(ref)
        except (httpx.HTTPError, ValueError, KeyError, TypeError, RuntimeError):
            raise MemoryUnavailable from None

        # Preserve ranking but never use text from Qdrant, even if supplied.
        async with AsyncSession(self.engine) as db:
            rows = await db.scalars(select(MemoryFact).where(
                MemoryFact.user_id == owner, MemoryFact.deleted_at.is_(None),
                MemoryFact.memory_id.in_([ref.memory_id for ref in refs]),
            ))
            current = {(row.memory_id, row.version): Fact.model_validate(row, from_attributes=True)
                       for row in rows}
        return [current[key] for ref in refs if (key := (ref.memory_id, ref.version)) in current]


async def rebuild() -> None:
    settings = load_settings()
    engine = create_async_engine(database_url(), hide_parameters=True)
    try:
        async with engine.connect() as conn:
            ids = (await conn.scalars(select(MemoryFact.memory_id))).all()
        async with httpx.AsyncClient(trust_env=False) as client:
            memory = Memory(engine, client, settings)
            failures = sum([not await memory.sync(key) for key in ids])
            print(f"Memory index: {len(ids)} rows, {failures} failures")
            if failures:
                raise SystemExit(1)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(rebuild())
