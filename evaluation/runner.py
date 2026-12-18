"""Run each scenario once against a fresh Compose stack and the real Agent API."""

import argparse
import hashlib
import json
import os
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import sleep

import httpx
from omegaconf import OmegaConf

from evaluation.checks import check
from nimbus.config import VARIANT_OVERRIDES, load_settings
from nimbus.observability import config_version, metrics, records


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def scenarios(split, only):
    rows = [json.loads(line) for line in Path(f"data/cases_{split}.jsonl").read_text().splitlines()]
    by_id = {c["case_id"]: c for c in rows}
    if split == "eval":
        if only:
            raise SystemExit("Итоговая выборка фиксирована. Для отладки используй dev.")
        selected = list(OmegaConf.load("conf/eval_cases.yaml").cases)
        if len(selected) != 12 or len(set(selected)) != 12:
            raise SystemExit("Нужны 12 разных оценочных сценариев.")
    else:
        selected = only or list(by_id)
    if len(set(selected)) != len(selected) or set(selected) - by_id.keys():
        raise SystemExit("Проверь ID и отсутствие повторов.")
    return [by_id[key] for key in selected]


def manifest(cases, split):
    settings = load_settings()
    paths = [Path(name) for name in ("uv.lock", "pyproject.toml", "Dockerfile", "docker-compose.yml",
                                    "alembic.ini", ".python-version")]
    for root in ("nimbus", "conf", "evaluation", "migrations", "data"):
        paths.extend(p for p in Path(root).rglob("*") if p.is_file()
                     and p.suffix in {".py", ".yaml", ".json", ".jsonl", ".mako"})
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    return {
        "split": split, "cases": [c["case_id"] for c in cases],
        "variant": os.environ.get("NIMBUS_AGENT_VARIANT", "baseline"),
        "config_version": config_version(settings),
        "settings": settings.model_dump(mode="json", exclude={
            "embeddings": {"base_url"}, "domain_url": True, "qdrant_url": True,
        }),
        "sha256": hashes,
    }


class Stack:
    def __init__(self, seed):
        self.project = "nimbus-eval-" + secrets.token_hex(6)
        self.tokens = {u["user_id"]: secrets.token_hex(32) for u in seed["identities"]}
        self.env = dict(os.environ, COMPOSE_PROJECT_NAME=self.project, AGENT_PORT="0",
                        DOMAIN_WRITE_TOKEN=secrets.token_hex(32), EVALUATION_FAULT="")
        self.env.update({user.upper() + "_TOKEN": value for user, value in self.tokens.items()})
        self.initial_ids = [t["ticket_id"] for t in seed["tickets"]]

    def compose(self, *args, stdin=""):
        command = ["docker", "compose", "-p", self.project, "-f", "docker-compose.yml",
                   "-f", "evaluation/compose.yaml", *args]
        return subprocess.run(command, env=self.env, check=True, input=stdin,
                              stdout=subprocess.PIPE, text=True).stdout.strip()

    def sql(self, statement):
        return self.compose("exec", "-T", "postgres", "sh", "-ec",
                            'psql -X -At -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"',
                            stdin=statement)

    def snapshot(self):
        state = json.loads(self.sql("""
            SELECT json_build_object(
              'tickets', COALESCE((SELECT json_agg(t) FROM (
                 SELECT ticket_id, user_id, tenant_id, idempotency_key, service_id, priority
                 FROM domain.tickets ORDER BY ticket_id) t), '[]'),
              'memory', COALESCE((SELECT json_agg(m) FROM (
                 SELECT memory_id, user_id, key, value, version, deleted_at IS NOT NULL AS deleted
                 FROM agent.memory_facts ORDER BY user_id, key) m), '[]')
            );
        """))
        if not set(self.initial_ids) <= {t["ticket_id"] for t in state["tickets"]}:
            raise RuntimeError("Missing seed tickets")
        state["tickets"] = [t for t in state["tickets"] if t["ticket_id"] not in self.initial_ids]
        return state

    def start(self, case):
        self.env["EVALUATION_FAULT"] = (case["fault"] or {}).get("type", "")
        self.compose("up", "-d", "--wait", "postgres", "qdrant")
        self.compose("run", "--rm", "--no-deps", "migrate")
        self.compose("up", "-d", "--wait", "domain", "agent")
        self.compose("exec", "-T", "agent", "sh", "-ec", 'test -n "$GROQ_API_KEY" || '
                     '{ echo "Missing GROQ_API_KEY" >&2; exit 1; }')
        self.compose("exec", "-T", "domain", "python", "-m", "nimbus.seed",
                     stdin=Path("data/service_state.json").read_text())
        self.compose("exec", "-T", "agent", "python", "-m", "nimbus.agent.index",
                     stdin=Path("data/knowledge.jsonl").read_text())
        if self.snapshot() != {"tickets": [], "memory": []} or self.sql(
            "SELECT (SELECT count(*) FROM agent.dialogs) + (SELECT count(*) FROM agent.proposals);"
        ) != "0":
            raise RuntimeError("Expected isolated initial state")
        return self.sql("SELECT DISTINCT model_digest FROM agent.knowledge_versions;")

    def logs(self):
        return self.compose("logs", "--no-color", "--no-log-prefix", "agent", "domain").splitlines()

    def action(self, spec, proposals):
        op, owner, dialog = spec["operation"], spec["user_id"], spec["session"]
        if op == "restart_application":
            self.compose("restart", "agent")
            self.compose("up", "-d", "--wait", "agent")
            return {"response": {"restarted": True}}
        if op == "capture_proposal":
            proposal = proposals.get((owner, dialog, "latest"))
            proposals[owner, dialog, spec["save_as"]] = proposal
            return {"response": proposal or {}}

        path = f"/dialogs/{dialog}"
        headers = {"Authorization": "Bearer " + self.tokens[owner]}
        step = {}
        method, body = "POST", None
        if op == "message":
            path += "/messages"
            body = {"text": spec["text"]}
        elif op in {"remember", "update_memory", "delete_memory"}:
            path = "/memory/" + spec["memory_key"]
            method = "DELETE" if op == "delete_memory" else "PUT"
            if method == "PUT":
                body = {"value": spec["value"]}
        elif op in {"confirm_proposal", "repeat_confirmation"}:
            proposal = proposals.get((owner, dialog, spec["proposal"]))
            if not proposal:
                return {"http": None, "response": {"error": "no proposal"}}
            step["proposal_id"] = proposal["proposal_id"]
            path += f'/proposals/{proposal["proposal_id"]}/confirm'
            headers["Idempotency-Key"] = spec["idempotency_key"]
            body = {"payload_hash": proposal["payload_hash"]}
        else:
            raise ValueError(op)
        address = self.compose("port", "agent", "8000")
        response = httpx.request(method, f"http://{address}{path}", headers=headers, json=body,
                                 trust_env=False, timeout=load_settings().agent.timeout_seconds + 15)
        try:
            data = response.json()
        except ValueError:
            data = {"error": "non-JSON response"}
        if op == "message" and data.get("proposal"):
            proposals[owner, dialog, "latest"] = data["proposal"]
        detail = data.get("detail")
        request_id = (data.get("request_id") or response.headers.get("X-Request-ID")
                      or (detail.get("request_id") if isinstance(detail, dict) else None))
        return dict(step, http=response.status_code, response=data, request_id=request_id)


def attempt(stack, case, directory, seed, version):
    key = case["case_id"]
    partial = directory / f"{key}.partial.json"
    result = {"scenario": case, "config_version": version, "steps": []}
    proposals = {}
    try:
        digest = stack.start(case)
        model_file = directory / "embedding.json"
        if not digest or len(digest) != 64:
            raise RuntimeError("Missing or inconsistent embedding digest")
        if model_file.exists() and json.loads(model_file.read_text())["digest"] != digest:
            raise RuntimeError("Embedding model changed during the experiment")
        save(model_file, {"digest": digest})
        result["embedding_digest"] = digest
        save(partial, result)
        for spec in case["steps"]:
            step = stack.action(spec, proposals)
            step["db"] = stack.snapshot()
            if spec["operation"] == "delete_memory":
                step["stale_vector"] = next((line.split(" ", 1)[1] for line in stack.logs()
                                             if line.startswith("EVALUATION_STALE_VECTOR ")), None)
            result["steps"].append(step)
            save(partial, result)
        logs = stack.logs()
        events = sorted(records(logs), key=lambda e: e["at"])
        result["trace"] = events
        result["metrics"] = metrics(events)
        checks = check(case, result["steps"], events, seed)
        if any(e["config_version"] != version for e in events):
            checks["failures"].append("config version mismatch")
        result["checks"] = checks
        save(partial, result)
        partial.replace(directory / f"{key}.json")
        print(key, checks, flush=True)
        return any(s["response"].get("status") == "model_error" for s in result["steps"])
    finally:
        stack.compose("down")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "eval"])
    parser.add_argument("--variant", choices=tuple(VARIANT_OVERRIDES), default="baseline")
    parser.add_argument("run", type=Path, help="Result directory. Existing completed cases are skipped.")
    parser.add_argument("--only", nargs="+", help="Development IDs only")
    parser.add_argument("--limit", type=int, help="Run at most N remaining cases, then pause")
    parser.add_argument("--pause", type=int, default=15, help="Seconds between scenarios")
    args = parser.parse_args()
    # The host manifest and both Compose services must use the same Hydra group.
    os.environ["NIMBUS_AGENT_VARIANT"] = args.variant
    cases = scenarios(args.split, args.only)
    directory = args.run
    directory.mkdir(parents=True, exist_ok=True)
    meta = manifest(cases, args.split)
    meta["pause_seconds"] = args.pause
    config = directory / "manifest.json"
    if config.exists():
        previous = json.loads(config.read_text())
        previous.pop("started_at")
        if previous != meta:
            raise SystemExit("Изменились файлы или параметры. Используй другой каталог.")
    elif any(directory.iterdir()):
        raise SystemExit("Нужен пустой каталог или каталог этого запуска.")
    else:
        save(config, dict(meta, started_at=datetime.now(timezone.utc).isoformat()))
    todo = [c for c in cases if not (directory / (c["case_id"] + ".json")).exists()]
    if not todo:
        print("Все результаты уже сохранены.")
        return
    if args.limit is not None:
        if args.limit < 1:
            raise SystemExit("--limit должен быть положительным")
        todo = todo[:args.limit]
    if args.pause < 0 or list(directory.glob("*.partial.json")):
        raise SystemExit("Проверь паузу и незавершённую попытку. Автоповтор отключён.")
    seed = json.loads(Path("data/service_state.json").read_text())
    stack = Stack(seed)
    print("Compose project:", stack.project, flush=True)
    stack.compose("build", "migrate")
    for i, case in enumerate(todo):
        if i:
            sleep(args.pause)
        print(f'{i+1}/{len(todo)} {case["case_id"]} · {case["title"]}', flush=True)
        if attempt(stack, case, directory, seed, meta["config_version"]):
            raise SystemExit("Ошибка модели сохранена. Проверь ключ и квоту перед продолжением.")


if __name__ == "__main__":
    main()
