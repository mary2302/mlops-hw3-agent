"""Batched Ollama embeddings for documents, search queries and memory."""

import math
import re

import httpx
from pydantic import BaseModel, FiniteFloat

from nimbus.config import EmbeddingSettings


class EmbeddingResponse(BaseModel):
    model: str
    embeddings: list[list[FiniteFloat]]


async def model_digest(client: httpx.AsyncClient, settings: EmbeddingSettings) -> str:
    response = await client.get(
        f"{str(settings.base_url).rstrip('/')}/api/tags", timeout=settings.timeout_seconds
    )
    response.raise_for_status()
    for entry in response.json()["models"]:
        if entry["name"] == settings.model:
            digest = entry["digest"]
            if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("Invalid Ollama model digest")
            return digest
    raise RuntimeError(f"Run ollama pull {settings.model} first")


async def embed(
    texts: list[str], client: httpx.AsyncClient, settings: EmbeddingSettings
) -> list[list[float]]:
    vectors = []
    for start in range(0, len(texts), settings.batch_size):
        batch = texts[start : start + settings.batch_size]
        response = await client.post(
            f"{str(settings.base_url).rstrip('/')}/api/embed",
            json={"model": settings.model, "input": batch, "truncate": False},
            timeout=settings.timeout_seconds,
        )
        response.raise_for_status()
        result = EmbeddingResponse.model_validate_json(response.content)
        if result.model != settings.model or len(result.embeddings) != len(batch):
            raise ValueError("Unexpected embedding model or batch length")
        for vector in result.embeddings:
            if len(vector) != settings.dimensions or not math.hypot(*vector):
                raise ValueError("Wrong embedding size or zero vector")
            vectors.append(vector)
    return vectors
