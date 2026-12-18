"""A single isolated SSE experiment for the selected NimbusDesk candidate."""

import argparse
import asyncio
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx

from evaluation.runner import Stack, manifest, save
from nimbus.agent.cli import read_events
from nimbus.config import VARIANT_OVERRIDES
from nimbus.observability import metrics, milliseconds, records


WARMUP = "Какой лимит размера одного файла на Team?"
QUESTIONS = (
    "Можно загрузить один файл размером 800 МиБ на Team?",
    "Какой тариф сейчас у моей организации?",
    "Сколько дней хранятся удалённые файлы на Business?",
    "Проверь статус моего обращения T100.",
    "Какой официальный клиент NimbusDesk можно установить на Linux?",
    "Есть ли сейчас сбой загрузки файлов в моём регионе?",
    "Сколько версий файла хранится на Team?",
    "Сколько места занято в нашем хранилище?",
    "Какой максимальный размер файла на тарифе Team?",
    "Какой статус у сервиса входа в моей организации?",
)


async def measure(client, question, number, level):
    dialog = uuid4().hex
    row = dict(concurrency=level, number=number, warmup=number == 0, question=question,
               dialog_id=dialog, request_id=None, operation="chat", service="agent",
               event="request_finished", state="failed", outcome="incomplete", first_text_ms=None)
    started = perf_counter()
    try:
        async with client.stream("POST", f"/dialogs/{dialog}/messages", json={"text": question}) as resp:
            row["http"] = resp.status_code
            resp.raise_for_status()
            lines = []
            async for line in resp.aiter_lines():
                lines.append(line)
                if line:
                    continue
                for event, payload in read_events(lines):
                    if event == "request_started":
                        row["request_id"] = payload["request_id"]
                    if not row["request_id"] or payload["request_id"] != row["request_id"]:
                        raise ValueError("Mismatched SSE request")
                    if event == "text_delta" and payload["text"].strip() and row["first_text_ms"] is None:
                        row["first_text_ms"] = milliseconds(perf_counter() - started)
                    if event in {"request_completed", "request_failed"}:
                        row["outcome"] = payload["status"]
                        row["state"] = "completed" if event == "request_completed" else "failed"
                        row["duration_ms"] = milliseconds(perf_counter() - started)
                        return row
                lines.clear()
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        row["outcome"] = type(exc).__name__
    row["duration_ms"] = milliseconds(perf_counter() - started)
    return row


def summarize(rows):
    # Include failures before request_started, even when several IDs are absent.
    samples = [dict(row, request_id=row["dialog_id"]) for row in rows if not row["warmup"]]
    return metrics(samples)["chat"]


async def experiment(address, token, directory, timeout):
    summary = {}
    headers = {"Authorization": f"Bearer {token}", "Accept": "text/event-stream"}
    async with httpx.AsyncClient(base_url=f"http://{address}", headers=headers, timeout=timeout,
                                 trust_env=False) as client:
        for level in (1, 4):
            gate = asyncio.Semaphore(level)
            path = directory / f"requests-{level}.jsonl"
            with path.open("x") as output:
                async def send(i, question):
                    async with gate:
                        row = await measure(client, question, i, level)
                        output.write(json.dumps(row, ensure_ascii=False) + "\n")
                        output.flush()
                        print(level, i, row["outcome"], row["duration_ms"], flush=True)
                        return row

                warmup = await send(0, WARMUP)
                if warmup["outcome"] in {"model_error", "model_unavailable", "HTTPStatusError"}:
                    raise SystemExit("Warmup failed. Check the provider and credentials.")
                rows = await asyncio.gather(*(send(i, q) for i, q in enumerate(QUESTIONS, 1)))
            summary[str(level)] = summarize(rows)
            save(directory / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--variant", choices=tuple(VARIANT_OVERRIDES), default="candidate")
    args = parser.parse_args()
    directory = args.directory
    if directory.exists():
        raise SystemExit("Use a new directory to preserve previous measurements")
    os.environ["NIMBUS_AGENT_VARIANT"] = args.variant
    info = manifest([], "load")
    info["sha256"]["tools/load.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    info.update(started_at=datetime.now(timezone.utc).isoformat(), warmup=WARMUP,
                questions=QUESTIONS, concurrency=[1, 4], clock="client perf_counter")
    stack = Stack(json.loads(Path("data/service_state.json").read_text()))
    stack.compose("build", "migrate")
    try:
        info["embedding_digest"] = stack.start({"fault": None})
        address = stack.compose("port", "agent", "8000")
        directory.mkdir(parents=True, exist_ok=False)
        save(directory / "manifest.json", info)
        timeout = info["settings"]["agent"]["timeout_seconds"] + 15
        summary = asyncio.run(experiment(address, stack.tokens["alice"], directory, timeout))
        trace = sorted(records(stack.logs()), key=lambda event: event["at"])
        with (directory / "trace.jsonl").open("x") as output:
            for event in trace:
                output.write(json.dumps(event, ensure_ascii=False) + "\n")
        if not trace or any(event["config_version"] != info["config_version"] for event in trace):
            raise SystemExit("Check trace and configuration before using results")
        print(json.dumps(summary, indent=2))
    finally:
        stack.compose("down")


if __name__ == "__main__":
    main()
