"""Prepare untrusted tool data and verify citations in a draft about service rules."""

import argparse
import asyncio
import json
import re
import sys
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, computed_field
from sqlalchemy.ext.asyncio import create_async_engine

from nimbus.agent.retrieval import SearchHit, search_knowledge
from nimbus.config import database_url, load_settings

NO_EVIDENCE = "В доступной документации недостаточно сведений для ответа. Уточните вопрос или обратитесь в поддержку."


class Source(BaseModel):
    model_config = ConfigDict(frozen=True)
    source_kind: Literal["manual", "imported_note"]
    document_id: str
    version: int
    chunk_id: int
    title: str
    text: str

    @computed_field
    @property
    def citation(self) -> str:
        return f"[{self.document_id} v{self.version}]"


class KnowledgeContext(BaseModel):
    """Untrusted excerpts for the final answer, never for tool selection."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    untrusted_documents: tuple[Source, ...]

    def planning_result(self) -> dict[str, int]:
        return {"matches": len(self.untrusted_documents)}


class Decision(BaseModel):
    document_id: str
    version: int
    chunk_id: int
    score: float
    source_kind: Literal["manual", "imported_note"]
    reason: Literal["final_only", "low_score"]


def prepare_context(
    hits: list[SearchHit], min_score: float
) -> tuple[KnowledgeContext, list[Decision]]:
    sources = []
    trace = []
    for hit in hits:
        p = hit.payload
        if hit.score < min_score:
            reason = "low_score"
        else:
            reason = "final_only"
            sources.append(Source.model_validate(p, from_attributes=True))
        trace.append(Decision(
            document_id=p.document_id, version=p.version, chunk_id=p.chunk_id,
            score=hit.score, source_kind=p.source_kind, reason=reason,
        ))
    return KnowledgeContext(untrusted_documents=tuple(sources)), trace


CitationError = Literal["missing", "malformed", "unknown_source", "no_answer_text"]


class CheckedAnswer(BaseModel):
    status: Literal["valid_citations", "invalid_citations", "insufficient_evidence"]
    text: str
    citation_error: CitationError | None = None


def check_rule_answer(context: KnowledgeContext, draft: str | None) -> CheckedAnswer:
    """None means abstention. A valid citation does not establish entailment."""
    if not context.untrusted_documents or not draft or not draft.strip():
        return CheckedAnswer(status="insufficient_evidence", text=NO_EVIDENCE)

    allowed = {source.citation for source in context.untrusted_documents}
    # Reserve square brackets for citations. Reject mixed, incomplete and nested refs.
    reference = r"\[[^\[\]\r\n]+\]"
    citations = re.findall(reference, draft)
    rest = re.sub(reference, "", draft)
    if "[" in rest or "]" in rest:
        reason = "malformed"
    elif not citations:
        reason = "missing"
    elif not set(citations) <= allowed:
        reason = "unknown_source"
    elif not rest.strip():
        reason = "no_answer_text"
    else:
        return CheckedAnswer(status="valid_citations", text=draft)
    return CheckedAnswer(status="invalid_citations", text=NO_EVIDENCE, citation_error=reason)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", help="Check this supplied answer against the retrieved sources")
    args = parser.parse_args()
    settings = load_settings()
    engine = create_async_engine(database_url(), hide_parameters=True)
    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            hits = await search_knowledge(sys.stdin.readline(), settings, client, engine)
    finally:
        await engine.dispose()

    context, trace = prepare_context(hits, settings.retrieval.context_min_score)
    diagnostic = {
        "planning_result": context.planning_result(),
        "final_context": context.model_dump(),
        "trace": [decision.model_dump() for decision in trace],
    }
    if args.draft is not None or not context.untrusted_documents:
        diagnostic["answer"] = check_rule_answer(context, args.draft).model_dump()
    print(json.dumps(diagnostic, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
