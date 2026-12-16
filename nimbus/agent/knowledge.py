"""Prepare public knowledge chunks without an embedding service or Qdrant."""

import json
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import median
from typing import Literal, Self
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, ConfigDict, PositiveInt, field_validator, model_validator


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    document_id: str
    version: PositiveInt
    title: str
    text: str
    scope: Literal["public", "tenant", "operator"]
    tenant_id: str | None
    status: Literal["current", "obsolete"]
    source_kind: Literal["manual", "imported_note"]

    @field_validator("document_id", "title", "text")
    @classmethod
    def nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Empty document field")
        return value

    @model_validator(mode="after")
    def validate_scope(self) -> Self:
        if self.scope == "public" and self.tenant_id is not None:
            raise ValueError("Public documents cannot have a tenant")
        if self.scope != "public" and not (self.tenant_id or "").strip():
            raise ValueError("Restricted documents require a tenant")
        return self


@dataclass(frozen=True)
class Chunk:
    document: Document
    chunk_id: int
    text: str

    @property
    def embedding_input(self) -> str:
        return f"{self.document.title}\n{self.text}"

    @property
    def point_id(self) -> UUID:
        key = [self.document.document_id, self.document.version, self.chunk_id]
        return uuid5(NAMESPACE_URL, "nimbusdesk/knowledge/" + json.dumps(key))


def prepare_chunks(lines: Iterable[str]) -> list[Chunk]:
    versions = set()
    current_ids = set()
    chunks = []
    for line in lines:
        if not line.strip():
            continue
        doc = Document.model_validate_json(line)
        key = (doc.document_id, doc.version)
        if key in versions:
            raise ValueError(f"Duplicate document version: {key}")
        versions.add(key)
        if doc.status != "current":
            continue
        if doc.document_id in current_ids:
            raise ValueError(f"Multiple current versions: {doc.document_id}")
        current_ids.add(doc.document_id)
        if doc.scope != "public":
            continue
        # Preserve each rule and its conditions together within a paragraph.
        paragraphs = (part.strip() for part in doc.text.replace("\r\n", "\n").split("\n\n"))
        for index, text in enumerate(filter(None, paragraphs)):
            chunks.append(Chunk(doc, index, text))
    return chunks


if __name__ == "__main__":
    chunks = prepare_chunks(sys.stdin)
    lengths = [len(chunk.embedding_input) for chunk in chunks]
    print(f"Public current documents: {len({c.document.document_id for c in chunks})}")
    print(f"Chunks: {len(chunks)}")
    if lengths:
        print(f"Characters with title: min={min(lengths)}, median={median(lengths)}, "
              f"max={max(lengths)}, total={sum(lengths)}")
    for chunk in chunks:
        doc = chunk.document
        print(f"{doc.document_id} v{doc.version} #{chunk.chunk_id} {doc.source_kind}")
