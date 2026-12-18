"""Demo client for the authenticated Agent API, running inside the agent container."""

import argparse
import json
import os
import sys
from collections.abc import Iterable, Iterator
from uuid import uuid4

import httpx
from pydantic import TypeAdapter

from nimbus.agent.tools import ResourceId
from nimbus.config import load_settings


def read_events(lines: Iterable[str]) -> Iterator[tuple[str, dict]]:
    """Decode the Agent API's named, JSON-encoded SSE events."""
    name = ""
    data = []
    for line in lines:
        if not line:
            if name and data:
                yield name, json.loads("\n".join(data))
            name, data = "", []
        elif line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))


def ask_stream(url: str, headers: dict, body: dict, timeout: float) -> None:
    with httpx.stream(
        "POST", url, headers={**headers, "Accept": "text/event-stream"},
        json=body, trust_env=False, timeout=timeout,
    ) as response:
        if response.is_error:
            raise SystemExit(f"Agent API HTTP {response.status_code}: {response.read().decode()}")
        for name, payload in read_events(response.iter_lines()):
            if name == "text_delta":
                print(payload["text"], end="", flush=True)
            else:
                print(json.dumps({"event": name, **payload}, ensure_ascii=False),
                      file=sys.stderr, flush=True)
            if name == "request_failed":
                raise SystemExit(1)
            if name == "request_completed":
                print(flush=True)
                return
    raise SystemExit("SSE ended before the terminal event")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=[
        "ask", "ask-stream", "history", "remember", "recall", "forget", "find-memory",
    ])
    command = parser.parse_args().command
    live = command == "ask-stream"
    if live:
        command = "ask"
    resource = TypeAdapter(ResourceId)
    if command in {"ask", "history"}:
        dialog = resource.validate_python(os.getenv("DIALOG_ID") or uuid4().hex)
        path = f"/dialogs/{dialog}/messages"
    elif command == "find-memory":
        path = "/memory/search"
    else:
        key = resource.validate_python(os.getenv("MEMORY_KEY", ""))
        path = f"/memory/{key}"
    method = {"remember": "PUT", "ask": "POST", "find-memory": "POST", "forget": "DELETE"}.get(command, "GET")
    body = None
    if method in ("POST", "PUT"):
        body = {"value" if command == "remember" else "text": sys.stdin.readline().strip()}
    token = os.environ["NIMBUS_TOKEN_alice"]
    url = f"http://localhost:8000{path}"
    headers = {"Authorization": f"Bearer {token}"}
    timeout = load_settings().agent.timeout_seconds + 5
    if live:
        try:
            ask_stream(url, headers, body, timeout)
        except KeyboardInterrupt:
            raise SystemExit(130) from None
        return
    response = httpx.request(
        method, url, headers=headers, json=body, trust_env=False, timeout=timeout,
    )
    if response.is_error:
        raise SystemExit(f"Agent API HTTP {response.status_code}: {response.text}")
    result = response.json()
    if command == "ask":
        for event in result.pop("tools"):
            print(json.dumps(event, ensure_ascii=False))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
