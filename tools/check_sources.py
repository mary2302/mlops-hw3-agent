"""Record source decisions on dev questions and exploratory calibration probes."""

import hashlib
import json

from nimbus.agent.sources import check_rule_answer, prepare_context
from nimbus.config import load_settings
from tools.check_embeddings import DATA, dev_queries
from tools.check_retrieval import query_agent

# None marks questions without an answer in the supplied public manuals.
PROBES = [
    ("export_data", "Сколько часов можно скачивать готовый экспорт?"),
    ("sso", "На каком тарифе можно включить SAML?"),
    ("billing", "Вернут ли деньги автоматически после удаления файла?"),
    ("support_priority", "Сколько ждать первого ответа поддержки при P2?"),
    ("version_history", "Сохраняется ли на Team тридцать прошлых версий?"),
    ("internal_sharing", "Кто вправе назначить доступ на редактирование?"),
    (None, "Сколько весит сервер NimbusDesk?"),
    (None, "Где находятся дата-центры NimbusDesk?"),
    (None, "Какой номер телефона у службы поддержки?"),
    (None, "В каком году основана компания NimbusDesk?"),
    (None, "Какой алгоритм шифрования используется для хранения файлов?"),
    (None, "Сколько стоит Team в рублях за месяц?"),
]


def check() -> dict:
    settings = load_settings()
    cases = list(dev_queries(include_unknown=True))
    cases.extend(("probe", question, [doc] if doc else []) for doc, question in PROBES)
    output = query_agent([question for _, question, _ in cases])
    digests = {hit.payload.model_digest for hits in output for hit in hits}
    if len(digests) != 1:
        raise ValueError("No matches or inconsistent embedding models across queries")
    rows = []
    for (case, question, expected), hits in zip(cases, output, strict=True):
        context, trace = prepare_context(hits, settings.retrieval.context_min_score)
        rows.append({
            "case": case, "question": question, "expected_retrieval": expected,
            "planning_result": context.planning_result(),
            "decisions": [d.model_dump() for d in trace],
            "allowed_citations": [source.citation for source in context.untrusted_documents],
            "fallback": None if context.untrusted_documents else check_rule_answer(context, None).text,
        })
    return {
        "model": settings.embeddings.model, "model_digest": digests.pop(),
        "corpus_sha256": hashlib.sha256((DATA / "knowledge.jsonl").read_bytes()).hexdigest(),
        "retrieval": settings.retrieval.model_dump(), "results": rows,
    }


if __name__ == "__main__":
    print(json.dumps(check(), ensure_ascii=False, indent=2))
