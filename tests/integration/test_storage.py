"""Run explicitly with make test-storage on a dedicated Compose project."""

import json
import os
import subprocess
from contextlib import contextmanager
from urllib.request import Request, urlopen
from uuid import uuid4

import pytest

from . import PROJECT


def compose(*args: str) -> str:
    return subprocess.check_output(
        [
            "docker", "compose", "-p", PROJECT,
            "-f", "docker-compose.yml", "-f", "tests/integration/compose.test.yml",
            *args,
        ], text=True
    ).strip()


def sql(statement: str) -> str:
    return compose(
        "exec", "-T", "postgres", "sh", "-ec",
        'psql -v ON_ERROR_STOP=1 -At -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "$1"',
        "sh", statement,
    )


def collection(method: str, name: str, body: dict | None = None) -> dict:
    address = compose("port", "qdrant", "6333")
    request = Request(
        f"http://{address}/collections/{name}",
        method=method,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=10) as response:
        return json.load(response)["result"]


@contextmanager
def storage_stack():
    try:
        compose("up", "-d", "--wait", "postgres", "qdrant")
        yield
    finally:
        compose("down")


@pytest.mark.skipif(os.getenv("TEST_STORAGE") != "1", reason="requires dedicated Docker stack")
def test_persistence_after_recreate():
    marker = uuid4().hex
    name = f"probe_{marker}"
    with storage_stack():
        sql(f"CREATE TABLE {name} AS SELECT '{marker}' AS value")
        collection("PUT", name, {"vectors": {"size": 3, "distance": "Cosine"}})

        compose("up", "-d", "--force-recreate", "--wait", "postgres", "qdrant")
        assert sql(f"SELECT value FROM {name}") == marker
        assert collection("GET", name)["config"]["params"]["vectors"]["size"] == 3
        sql(f"DROP TABLE {name}")
        collection("DELETE", name)
