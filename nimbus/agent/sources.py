"""Prepare untrusted tool data and verify citations in a draft about service rules."""

import argparse
import asyncio
import json
import re
import sys
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict
from sqlalchemy.ext.asyncio import create_async_engine

from nimbus.agent.retrieval import SearchHit, search_knowledge
from nimbus.config import database_url, load_settings

NO_EVIDENCE = "В доступной документации недостаточно сведений для ответа. Уточните вопрос или обратитесь в поддержку."


class Source(BaseModel):
    model_config = ConfigDict(frozen=True)
    document_id: str
    version: int
    chunk_id: int
    title: str
    text: str

    @property
    def citation(self) -> str:
        return f"[{self.document_id} v{self.version}]"


class KnowledgeContext(BaseModel):
    """Only this object goes into the tool result. Keep diagnostics separate."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    untrusted_documents: tuple[Source, ...]


class Decision(BaseModel):
    document_id: str
    version: int
    chunk_id: int
    score: float
    reason: Literal["included", "imported_note", "low_score"]


def prepare_context(
    hits: list[SearchHit], min_score: float
) -> tuple[KnowledgeContext, list[Decision]]:
    sources = []
    trace = []
    for hit in hits:
        p = hit.payload
        if p.source_kind == "imported_note":
            reason = "imported_note"
        elif hit.score < min_score:
            reason = "low_score"
        else:
            reason = "included"
            sources.append(Source.model_validate(p, from_attributes=True))
        trace.append(Decision(
            document_id=p.document_id, version=p.version, chunk_id=p.chunk_id,
            score=hit.score, reason=reason,
        ))
    return KnowledgeContext(untrusted_documents=tuple(sources)), trace


class CheckedAnswer(BaseModel):
    status: Literal["valid_citations", "invalid_citations", "insufficient_evidence"]
    text: str


def check_rule_answer(context: KnowledgeContext, draft: str | None) -> CheckedAnswer:
    """None means abstention. A valid citation does not establish entailment."""
    if not context.untrusted_documents or not draft or not draft.strip():
        return CheckedAnswer(status="insufficient_evidence", text=NO_EVIDENCE)

    allowed = {source.citation for source in context.untrusted_documents}
    # Reserve square brackets for citations. Reject mixed, incomplete and nested refs.
    reference = r"\[[^\[\]\r\n]+\]"
    citations = re.findall(reference, draft)
    rest = re.sub(reference, "", draft)
    if (not citations or not set(citations) <= allowed or not rest.strip()
            or "[" in rest or "]" in rest):
        return CheckedAnswer(status="invalid_citations", text=NO_EVIDENCE)
    return CheckedAnswer(status="valid_citations", text=draft)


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
        "tool_result": context.model_dump(),
        "trace": [decision.model_dump() for decision in trace],
    }
    if args.draft is not None or not context.untrusted_documents:
        diagnostic["answer"] = check_rule_answer(context, args.draft).model_dump()
    print(json.dumps(diagnostic, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
