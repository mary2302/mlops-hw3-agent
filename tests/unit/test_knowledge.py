import json
from pathlib import Path

import pytest

from nimbus.agent.knowledge import prepare_chunks


def document(**overrides):
    values = {
        "document_id": "example",
        "version": 1,
        "title": "Правило",
        "text": "Условие. Исключение.",
        "scope": "public",
        "tenant_id": None,
        "status": "current",
        "source_kind": "manual",
    }
    return json.dumps({**values, **overrides})


def test_supplied_knowledge():
    lines = Path("data/knowledge.jsonl").read_text().splitlines()
    chunks = prepare_chunks(lines)
    expected = {
        (doc["document_id"], doc["version"])
        for doc in map(json.loads, lines)
        if doc["status"] == "current" and doc["scope"] == "public"
    }
    assert {(c.document.document_id, c.document.version) for c in chunks} == expected
    assert len({c.point_id for c in chunks}) == len(chunks)
    assert any(c.document.source_kind == "imported_note" for c in chunks)


def test_public_current_only_even_when_obsolete_has_higher_version():
    chunks = prepare_chunks([
        document(scope="operator", tenant_id="company", document_id="ops"),
        document(scope="tenant", tenant_id="company", document_id="local"),
        document(version=4, status="obsolete"),
        document(version=2),
    ])
    assert len(chunks) == 1
    assert chunks[0].document.version == 2
    assert chunks[0].embedding_input == "Правило\nУсловие. Исключение."


def test_separate_paragraphs_with_windows_newlines():
    chunks = prepare_chunks([document(text="Тема 1\r\n\r\nТема 2")])
    assert [c.text for c in chunks] == ["Тема 1", "Тема 2"]


def test_stable_chunk_ids_and_new_version():
    text = "Первая часть.\nПродолжение.\n\nВторая часть."
    chunks = prepare_chunks([document(text=text)])
    assert [c.text for c in chunks] == ["Первая часть.\nПродолжение.", "Вторая часть."]
    assert [c.chunk_id for c in chunks] == [0, 1]
    assert chunks[0].point_id != chunks[1].point_id
    assert chunks[0].point_id == prepare_chunks([document(text=text)])[0].point_id
    assert chunks[0].point_id != prepare_chunks([document(text=text, version=2)])[0].point_id


@pytest.mark.parametrize("lines", [
    [document(), document()],
    [document(), document(version=2)],
    [document(tenant_id="company")],
    [document(text="   ")],
])
def test_ambiguous_or_invalid_corpus_is_rejected(lines):
    with pytest.raises(ValueError):
        prepare_chunks(lines)
