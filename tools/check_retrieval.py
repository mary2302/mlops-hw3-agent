"""Run dev queries through the container's retrieval CLI without a generative model."""

import hashlib
import json
import subprocess

from nimbus.agent.knowledge import prepare_chunks
from nimbus.agent.retrieval import SearchHit
from nimbus.config import load_settings
from tools.check_embeddings import DATA, dev_queries


def query_agent(questions: list[str]) -> list[list[SearchHit]]:
    output = subprocess.check_output(
        ["docker", "compose", "exec", "-T", "agent", "python", "-m",
         "nimbus.agent.retrieval", "--jsonl"],
        input="".join(question + "\n" for question in questions), text=True,
    )
    return [
        [SearchHit.model_validate(raw) for raw in json.loads(line)]
        for line in output.splitlines()
    ]


def check() -> dict:
    settings = load_settings()
    corpus = (DATA / "knowledge.jsonl").read_bytes()
    chunks = prepare_chunks(corpus.decode().splitlines())
    public = {c.document.document_id for c in chunks}
    expected = {(c.document.document_id, c.document.version, c.chunk_id): c for c in chunks}
    cases = list(dev_queries(include_unknown=True))
    output = query_agent([question for _, question, _ in cases])
    results = []
    ranks = []
    digests = set()
    for (case_id, question, sources), hits in zip(cases, output, strict=True):
        matches = []
        first_rank = {}
        for rank, hit in enumerate(hits, 1):
            p = hit.payload
            chunk = expected.get((p.document_id, p.version, p.chunk_id))
            if not chunk or p.text != chunk.text or p.title != chunk.document.title:
                raise ValueError("Search result differs from the public corpus")
            digests.add(p.model_digest)
            first_rank.setdefault(p.document_id, rank)
            matches.append({
                "document_id": p.document_id, "version": p.version, "chunk_id": p.chunk_id,
                "source_kind": p.source_kind, "score": round(hit.score, 6),
            })
        positions = {doc: first_rank.get(doc) for doc in sources if doc in public}
        ranks.extend(positions.values())
        results.append({
            "case_id": case_id, "question": question, "expected_ranks": positions,
            "outside_index": sorted(set(sources) - public), "matches": matches,
        })
    if len(digests) != 1:
        raise ValueError("No matches or inconsistent embedding models across dev queries")
    return {
        "model": settings.embeddings.model, "model_digest": digests.pop(),
        "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
        "collection": settings.knowledge_collection,
        "retrieval": settings.retrieval.model_dump(), "queries": len(results),
        "expected_in_index": len(ranks),
        "outside_index": sum(len(row["outside_index"]) for row in results),
        "hits_at_1": ranks.count(1), "hits_at_k": sum(r is not None for r in ranks),
        "results": results,
    }


if __name__ == "__main__":
    print(json.dumps(check(), ensure_ascii=False, indent=2))
