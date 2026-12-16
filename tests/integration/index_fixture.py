"""Run inside the test agent with fixed embeddings and real storage services."""

import asyncio
import sys
from unittest.mock import patch

from nimbus.agent import index, retrieval, sources

settings = index.load_settings()
model = settings.embeddings.model_copy(update={"dimensions": 2, "batch_size": 1})
settings = settings.model_copy(update={"embeddings": model})


async def vectors(texts, client, settings):
    # Make the second Qdrant upsert fail after the first batch was accepted.
    return [[1.0] if "bad-vector" in text else [1.0, 0.0] for text in texts]


module = retrieval if "--jsonl" in sys.argv or "--draft" in sys.argv else index
digest = sys.argv.pop(1)
with (
    patch.object(module, "load_settings", return_value=settings),
    patch.object(sources, "load_settings", return_value=settings),
    patch.object(module, "embed", vectors),
    patch.object(module, "model_digest", return_value=digest),
):
    asyncio.run(sources.main() if "--draft" in sys.argv else module.main())
