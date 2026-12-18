"""Request traces on stdout and a small metrics reader for exported JSON lines."""

import argparse
import asyncio
import json
import logging
import re
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from statistics import median
from time import monotonic
from typing import Any
from uuid import UUID

from nimbus.config import Settings

logger = logging.getLogger("nimbus.trace")
logger.addHandler(logging.StreamHandler(sys.stdout))
logger.setLevel(logging.INFO)
logger.propagate = False


def config_version(settings: Settings) -> str:
    """Hash effective model, prompts, budgets and retrieval settings."""
    data = settings.model_dump(mode="json", exclude={
        "embeddings": {"base_url"}, "domain_url": True, "qdrant_url": True,
    })
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def milliseconds(seconds: float) -> float:
    return round(seconds * 1000, 3)


def safe_ticket_id(value: str) -> str | None:
    return value if re.fullmatch(r"T[0-9a-f]{32}", value) else None


class Trace:
    def __init__(
        self, request_id: UUID, operation: str, version: str, *,
        service: str = "agent", proposal_id: UUID | None = None, started_at: float | None = None,
    ):
        self.request_id = str(request_id)
        self.operation = operation
        self.version = version
        self.service = service
        self.proposal_id = proposal_id
        self.started_at = monotonic() if started_at is None else started_at
        self.first_text_ms: float | None = None
        self.finished = False

    def event(self, name: str, **fields: Any) -> None:
        """Callers supply a fixed schema of metadata, never raw inputs or responses."""
        record = {
            "trace_schema": 1, "service": self.service, "operation": self.operation,
            "request_id": self.request_id, "event": name, "config_version": self.version,
            "at": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
            "elapsed_ms": milliseconds(monotonic() - self.started_at), **fields,
        }
        if self.proposal_id is not None:
            record["proposal_id"] = str(self.proposal_id)
        logger.info(json.dumps(record, ensure_ascii=True, separators=(",", ":")))

    @contextmanager
    def span(self, name: str, **fields: Any) -> Iterator[None]:
        started = monotonic()
        self.event(name + "_started", **fields)
        state = "completed"
        try:
            yield
        except asyncio.CancelledError:
            state = "cancelled"
            raise
        except Exception:
            state = "failed"
            raise
        finally:
            self.event(name + "_finished", state=state,
                       duration_ms=milliseconds(monotonic() - started), **fields)

    def sent_text(self, delta: str) -> None:
        if self.first_text_ms is None and delta.strip():
            self.first_text_ms = milliseconds(monotonic() - self.started_at)
            self.event("first_text_sent", first_text_ms=self.first_text_ms)

    def finish(self, state: str, outcome: str) -> None:
        if self.finished:
            return
        self.finished = True
        self.event("request_finished", state=state, outcome=outcome,
                   first_text_ms=self.first_text_ms,
                   duration_ms=milliseconds(monotonic() - self.started_at))


def records(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("trace_schema") == 1:
            yield record


def metrics(entries: Iterable[dict[str, Any]]) -> dict[str, dict]:
    groups: dict[str, dict[str, dict]] = {}
    for entry in entries:
        if entry["event"] == "request_finished" and entry["service"] == "agent":
            groups.setdefault(entry["operation"], {})[entry["request_id"]] = entry
    results = {}
    for operation, by_id in groups.items():
        items = list(by_id.values())
        errors = sum(item["state"] != "completed" for item in items)
        first_texts = [item["first_text_ms"] for item in items if item["first_text_ms"] is not None]
        results[operation] = {
            "requests": len(items), "errors": errors, "error_rate": errors / len(items),
            "samples_with_text": len(first_texts),
            "median_first_text_ms": round(median(first_texts), 3) if first_texts else None,
            "median_duration_ms": round(median(item["duration_ms"] for item in items), 3),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-id", type=UUID)
    parser.add_argument("--metrics", action="store_true", help="Summarize terminal requests by operation")
    args = parser.parse_args()
    entries = records(sys.stdin)
    if args.request_id:
        entries = (item for item in entries if item["request_id"] == str(args.request_id))
    if args.metrics:
        print(json.dumps(metrics(entries), indent=2))
    else:
        for item in entries:
            print(json.dumps(item, ensure_ascii=False))


if __name__ == "__main__":
    main()
