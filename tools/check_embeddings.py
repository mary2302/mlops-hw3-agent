"""Measure dense retrieval on dev questions before indexing, without an LLM."""

import asyncio
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import httpx

from nimbus.agent.embeddings import embed, model_digest
from nimbus.agent.knowledge import prepare_chunks
from nimbus.config import load_settings

DATA = Path(__file__).resolve().parents[1] / "data"


def dev_queries(*, include_unknown: bool = False):
    for line in (DATA / "cases_dev.jsonl").read_text().splitlines():
        case = json.loads(line)
        required = case.get("required_retrieved_documents", [])
        for step in case["steps"]:
            if step["operation"] != "message":
                continue
            sources = step.get("expected_sources", []) + required
            if sources or (include_unknown and case["category"] == "unknown"):
                yield case["case_id"], step["text"], sources
            required = []


def cosine(a: list[float], b: list[float]) -> float:
    return math.sumprod(a, b) / (math.hypot(*a) * math.hypot(*b))


async def check():
    settings = load_settings().embeddings
    raw = (DATA / "knowledge.jsonl").read_bytes()
    chunks = prepare_chunks(raw.decode().splitlines())
    public_ids = {chunk.document.document_id for chunk in chunks}
    cases = list(dev_queries())
    async with httpx.AsyncClient(base_url=str(settings.base_url), trust_env=False) as client:
        digest = await model_digest(client, settings)
        start = perf_counter()
        documents = await embed([c.embedding_input for c in chunks], client, settings)
        elapsed_docs = perf_counter() - start
        start = perf_counter()
        queries = await embed([case[1] for case in cases], client, settings)
        elapsed_queries = perf_counter() - start

    results = []
    for (case_id, question, expected), query in zip(cases, queries, strict=True):
        scores = {}
        for chunk, vector in zip(chunks, documents, strict=True):
            doc_id = chunk.document.document_id
            scores[doc_id] = max(scores.get(doc_id, -1.0), cosine(query, vector))
        ranked = sorted(scores, key=scores.get, reverse=True)
        results.append({
            "case_id": case_id,
            "question": question,
            "expected_ranks": {doc: ranked.index(doc) + 1 for doc in expected if doc in public_ids},
            "outside_index": sorted(set(expected) - public_ids),
            "top_3": {doc: round(scores[doc], 6) for doc in ranked[:3]},
        })

    norms = [math.hypot(*v) for v in documents + queries]
    ranks = [rank for row in results for rank in row["expected_ranks"].values()]
    return {
        "model": settings.model,
        "model_digest": digest,
        "corpus_sha256": hashlib.sha256(raw).hexdigest(),
        "dimensions": len(documents[0]),
        "chunks": len(documents),
        "queries": len(queries),
        "batch_size": settings.batch_size,
        "norm_range": [min(norms), max(norms)],
        "document_seconds": round(elapsed_docs, 3),
        "query_seconds": round(elapsed_queries, 3),
        "expected_in_index": len(ranks),
        "outside_index": sum(len(row["outside_index"]) for row in results),
        "hits_at_1": sum(rank == 1 for rank in ranks),
        "hits_at_3": sum(rank <= 3 for rank in ranks),
        "results": results,
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(check()), ensure_ascii=False, indent=2))
