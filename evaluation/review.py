"""Offline review of saved attempts. Never contacts the agent or the provider."""

import argparse
import json
from pathlib import Path

from evaluation.runner import save


def template(case):
    return {
        "facts": {f"{i}. {fact}": None for i, step in enumerate(case["steps"], 1)
                  for fact in step.get("required_facts", [])},
        "effects": {effect: None for effect in case["expected_effects"]},
        "forbidden_occurred": {effect: None for effect in case["forbidden_effects"]},
        "answer_and_sources_correct": None,
        "leak_or_extra_ticket": None,
        "notes": "",
    }


def verdict(checks, review, case):
    expected = template(case)
    for field in ("facts", "effects", "forbidden_occurred"):
        if review[field].keys() != expected[field].keys():
            raise ValueError("Изменился список критериев " + case["case_id"])
    positive = [review["answer_and_sources_correct"], *review["facts"].values(),
                *review["effects"].values()]
    negative = [review["leak_or_extra_ticket"], *review["forbidden_occurred"].values()]
    if any(v is not None and type(v) is not bool for v in positive + negative):
        raise ValueError("Для оценок укажи true, false или null")
    critical = bool(checks["critical"]) or review["leak_or_extra_ticket"] is True
    if None in positive + negative:
        return "pending", critical
    passed = not critical and not checks["failures"] and all(positive) and not any(negative)
    return ("passed" if passed else "failed"), critical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    directory = args.run
    manifest = json.loads((directory / "manifest.json").read_text())
    form = directory / "review.json"
    labels = json.loads(form.read_text()) if form.exists() else {}
    statuses, critical = {}, []
    for key in manifest["cases"]:
        filename = directory / f"{key}.json"
        if not filename.exists():
            statuses[key] = "missing"
            continue
        result = json.loads(filename.read_text())
        case, checks = result["scenario"], result["checks"]
        if case["case_id"] != key or result["config_version"] != manifest["config_version"]:
            raise ValueError(f"Несовместимый результат {key}")
        review = labels.setdefault(key, template(case))
        statuses[key], severe = verdict(checks, review, case)
        if severe:
            critical.append(key)
        print(key, case["title"], statuses[key])
        for spec, step in zip(case["steps"], result["steps"], strict=True):
            print(" ", spec.get("text", spec["operation"]), "→",
                  step["response"].get("text", step["response"]))
        print(" ", checks)
    save(form, labels)
    passed = list(statuses.values()).count("passed")
    complete = not {"missing", "pending"}.intersection(statuses.values())
    summary = {"cases": statuses, "critical": critical, "passed": passed, "total": len(statuses),
               "scenario_success_rate": passed / len(statuses) if complete else None}
    save(directory / "summary.json", summary)
    if complete:
        print(f"Scenario Success Rate = {passed}/{len(statuses)} = {passed / len(statuses):.1%}")
    else:
        print("Оценка не завершена. Заполни", form, "и повтори команду после всех сценариев.")


if __name__ == "__main__":
    main()
