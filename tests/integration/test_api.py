"""Exercise the Compose startup path without touching the main stack."""

import asyncio
import json
import os
import secrets
import subprocess
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Barrier
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from pydantic import AnyHttpUrl, SecretStr

from nimbus.agent.tools import TicketDraft, ToolError, ToolRegistry
from nimbus.config import load_settings
from nimbus.observability import metrics, records

from . import PROJECT

pytestmark = pytest.mark.skipif(os.getenv("TEST_API") != "1", reason="requires Docker")
TOKENS = {user: secrets.token_hex(32) for user in ("alice", "anton", "olga", "boris")}
ENV = dict(
    os.environ,
    COMPOSE_PROJECT_NAME=PROJECT,
    COMPOSE_FILE=os.pathsep.join(["docker-compose.yml", "tests/integration/compose.test.yml"]),
    AGENT_PORT="0",
    GROQ_API_KEY="",
    DOMAIN_WRITE_TOKEN=secrets.token_hex(32),
)
ENV.update({f"{user.upper()}_TOKEN": token for user, token in TOKENS.items()})


def compose(*args):
    return subprocess.check_output(["docker", "compose", *args], env=ENV, text=True).strip()


def sql(statement):
    return compose(
        "exec", "-T", "postgres", "sh", "-ec",
        'psql -v ON_ERROR_STOP=1 -At -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "$1"',
        "sh", statement,
    )


@pytest.fixture(scope="module", autouse=True)
def stack():
    try:
        subprocess.run(["make", "up"], env=ENV, check=True)
        yield
    finally:
        compose("down")


def test_migrations():
    compose("run", "--rm", "--no-deps", "migrate")
    compose("run", "--rm", "--no-deps", "migrate", "alembic", "check")
    permissions = sql("""
        SELECT has_schema_privilege('nimbus_agent', 'domain', 'USAGE'),
               has_schema_privilege('nimbus_domain', 'agent', 'USAGE'),
               has_table_privilege('nimbus_agent', 'domain.tickets', 'SELECT'),
               has_table_privilege('nimbus_domain', 'domain.tickets', 'INSERT')
    """)
    assert permissions == "f|f|f|t"


def test_repeated_seed():
    snapshot = json.loads(Path("data/service_state.json").read_text())
    subprocess.run(["make", "seed"], env=ENV, check=True)
    for table in ("accounts", "identities", "service_statuses", "tickets"):
        rows = json.loads(sql(f"SELECT json_agg(t) FROM domain.{table} t"))
        for record in snapshot[table]:
            assert any(record.items() <= row.items() for row in rows)

    marker = f"probe_{uuid4().hex}"
    sql(f"""
        INSERT INTO domain.tickets
            (ticket_id, user_id, tenant_id, service_id, subject, description, priority, status)
        SELECT '{marker}', user_id, tenant_id, service_id, 'probe', 'probe', priority, 'open'
        FROM domain.tickets LIMIT 1
    """)
    try:
        count = sql("SELECT count(*) FROM domain.tickets")
        subprocess.run(["make", "seed"], env=ENV, check=True)
        assert sql("SELECT count(*) FROM domain.tickets") == count
        assert sql(f"SELECT subject FROM domain.tickets WHERE ticket_id='{marker}'") == "probe"
    finally:
        sql(f"DELETE FROM domain.tickets WHERE ticket_id='{marker}'")


def test_api_stack():
    address = compose("port", "agent", "8000")
    with httpx.Client(base_url=f"http://{address}", trust_env=False) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {
            "service": "agent",
            "checks": {"postgres": True, "domain": True, "qdrant": True},
        }
        compose("stop", "domain")
        try:
            response = client.get("/health")
            assert response.status_code == 503
            assert response.json()["checks"] == {
                "postgres": True, "domain": False, "qdrant": True,
            }
        finally:
            compose("up", "-d", "--wait", "domain")


def test_failed_seed_is_atomic():
    # Move a user with existing tickets. The database must reject the move
    # and roll back the earlier change to the account in the same transaction.
    subprocess.run(["make", "seed"], env=ENV, check=True)
    snapshot = json.loads(Path("data/service_state.json").read_text())
    owner = snapshot["tickets"][0]["user_id"]
    identity = next(row for row in snapshot["identities"] if row["user_id"] == owner)
    identity["tenant_id"] = next(
        a["tenant_id"] for a in snapshot["accounts"] if a["tenant_id"] != identity["tenant_id"]
    )
    snapshot["tickets"] = []
    snapshot["accounts"][0]["name"] = "rollback probe"
    query = "SELECT tenant_id, name FROM domain.accounts ORDER BY tenant_id"
    before = sql(query)
    result = subprocess.run(
        ["docker", "compose", "exec", "-T", "domain", "python", "-m", "nimbus.seed"],
        input=json.dumps(snapshot), env=ENV, text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert "ticket_owner" in result.stderr
    assert sql(query) == before


@pytest.fixture(scope="module")
def domain(stack):
    subprocess.run(["make", "seed"], env=ENV, check=True)
    address = compose("port", "domain", "8000")
    with httpx.Client(base_url=f"http://{address}", trust_env=False) as client:
        yield client


def headers(user):
    return {"Authorization": f"Bearer {TOKENS[user]}"}


@pytest.mark.parametrize("path", ["/account", "/tickets/T100", "/services/upload/status"])
def test_domain_requires_valid_token(domain, path):
    for auth in ({}, {"Authorization": "Bearer unknown"}, {"Authorization": "Basic abc"}):
        response = domain.get(path, headers=auth)
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "user,plan,region,status",
    [("alice", "Team", "eu", "degraded"), ("boris", "Business", "us", "operational")],
)
def test_account_and_regional_status(domain, user, plan, region, status):
    account = domain.get("/account", headers=headers(user))
    assert account.status_code == 200
    assert account.json()["plan"] == plan
    assert account.json()["region"] == region
    service = domain.get("/services/upload/status", headers=headers(user))
    assert service.status_code == 200
    assert service.json()["region"] == region
    assert service.json()["status"] == status


def test_only_owner_can_read_ticket(domain):
    own = domain.get("/tickets/T101", headers=headers("anton"))
    assert own.status_code == 200
    assert own.json()["user_id"] == "anton"
    assert own.json()["status"] == "in_progress"
    missing = domain.get("/tickets/missing", headers=headers("alice"))
    assert missing.status_code == 404
    for user, ticket in (("alice", "T101"), ("olga", "T101"), ("alice", "T200")):
        denied = domain.get(f"/tickets/{ticket}", headers=headers(user))
        assert denied.status_code == 404
        assert denied.json() == missing.json() == {"detail": "Ticket not found"}


def test_registry_against_domain(domain):
    settings = load_settings().model_copy(update={"domain_url": AnyHttpUrl(str(domain.base_url))})

    async def exercise():
        async with httpx.AsyncClient(trust_env=False) as client:
            def registry(token):
                return ToolRegistry(settings, client, AsyncMock(), SecretStr(token))

            alice = registry(TOKENS["alice"])
            boris = registry(TOKENS["boris"])
            olga = registry(TOKENS["olga"])
            account = await alice.execute("get_account", {})
            assert account.data.plan == "Team"
            assert "tenant_id" not in account.message("1").content
            for user, region, status in ((alice, "eu", "degraded"), (boris, "us", "operational")):
                result = await user.execute("get_service_status", {"service_id": "upload"})
                assert (result.data.region, result.data.status) == (region, status)
            ticket = await alice.execute("get_ticket", {"ticket_id": "T100"})
            assert ticket.data.ticket_id == "T100"
            assert "user_id" not in ticket.message("2").content
            for user, key in ((alice, "T101"), (alice, "T200"), (olga, "T101"), (alice, "missing")):
                denied = await user.execute("get_ticket", {"ticket_id": key})
                assert denied.data == ToolError(error="not_found")
                assert "PRIVATE-BOREALIS" not in denied.message("3").content
            invalid = await registry("unknown").execute("get_account", {})
            assert invalid.data == ToolError(error="unauthorized")
            draft = {"service_id": "auth", "priority": "P1", "subject": "Login", "description": "Down"}
            assert (await alice.execute("create_ticket", draft)).data == ToolError(error="invalid_priority")
            assert isinstance((await boris.execute("create_ticket", draft)).data, TicketDraft)
            assert (await alice.execute("create_ticket", {**draft, "service_id": "unknown"})).data == ToolError(error="not_found")

    before = sql("SELECT count(*) FROM domain.tickets")
    asyncio.run(exercise())
    assert sql("SELECT count(*) FROM domain.tickets") == before


@pytest.mark.parametrize(
    "path", ["/account?tenant_id=borealis", "/services/upload/status?region=us",
             "/tickets/T101?user_id=anton"],
)
def test_context_cannot_be_overridden(domain, path):
    assert domain.get(path, headers=headers("alice")).status_code == 422


def test_unknown_or_malformed_service(domain):
    auth = headers("alice")
    assert domain.get("/services/missing/status", headers=auth).status_code == 404
    assert domain.get("/services/invalid%20id/status", headers=auth).status_code == 422


TICKET = {
    "service_id": "search",
    "subject": "Search issue",
    "description": "A file is missing from search results.",
    "priority": "P2",
}


@pytest.fixture
def operation_key():
    key = f"test-{uuid4().hex}"
    try:
        yield key
    finally:
        sql(f"DELETE FROM domain.tickets WHERE idempotency_key='{key}'")


def write_headers(key, user="alice"):
    return {
        **headers(user),
        "X-Agent-Token": ENV["DOMAIN_WRITE_TOKEN"],
        "Idempotency-Key": key,
    }


def stored_ids(key):
    return sql(f"SELECT ticket_id FROM domain.tickets WHERE idempotency_key='{key}'").splitlines()


def test_ticket_permissions_and_validation(domain, operation_key):
    auth = write_headers(operation_key)
    for missing, code in (("Authorization", 401), ("X-Agent-Token", 403), ("Idempotency-Key", 422)):
        incomplete = {k: v for k, v in auth.items() if k != missing}
        assert domain.post("/tickets", headers=incomplete, json=TICKET).status_code == code
    wrong = {**auth, "X-Agent-Token": TOKENS["alice"]}
    assert domain.post("/tickets", headers=wrong, json=TICKET).status_code == 403
    for change, code in (
        ({"user_id": "boris"}, 422),
        ({"tenant_id": "borealis"}, 422),
        ({"service_id": "missing"}, 404),
        ({"service_id": "auth", "priority": "P1"}, 422),
    ):
        result = domain.post("/tickets", headers=auth, json={**TICKET, **change})
        assert result.status_code == code
    assert stored_ids(operation_key) == []


def test_ticket_replay_and_conflict(domain, operation_key):
    auth = write_headers(operation_key)
    first = domain.post("/tickets", headers=auth, json=TICKET)
    assert first.status_code == 201
    ticket_id = first.json()["ticket_id"]
    assert first.json() == {"ticket_id": ticket_id}
    subprocess.run(["make", "seed"], env=ENV, check=True)
    replay = domain.post("/tickets", headers=auth, json=dict(reversed(TICKET.items())))
    assert replay.status_code == 200
    assert replay.json() == first.json()
    conflict = domain.post("/tickets", headers=auth, json={**TICKET, "subject": "Changed"})
    assert conflict.status_code == 409
    assert stored_ids(operation_key) == [ticket_id]
    saved = domain.get(f"/tickets/{ticket_id}", headers=headers("alice")).json()
    assert saved == {**TICKET, "ticket_id": ticket_id, "user_id": "alice",
                     "tenant_id": "aurora", "status": "open"}
    assert domain.get(f"/tickets/{ticket_id}", headers=headers("anton")).status_code == 404

    # The same key belongs to a separate operation for another owner.
    other = domain.post(
        "/tickets", headers=write_headers(operation_key, "boris"),
        json={**TICKET, "service_id": "auth", "priority": "P1"},
    )
    assert other.status_code == 201
    assert other.json()["ticket_id"] != ticket_id
    assert len(stored_ids(operation_key)) == 2


def test_concurrent_ticket_writes(domain, operation_key):
    barrier = Barrier(4, timeout=5)

    def submit(_):
        barrier.wait()
        return domain.post("/tickets", headers=write_headers(operation_key), json=TICKET)

    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(submit, range(4)))
    assert sorted(r.status_code for r in responses) == [200, 200, 200, 201]
    assert len({r.json()["ticket_id"] for r in responses}) == 1
    assert stored_ids(operation_key) == [responses[0].json()["ticket_id"]]


def test_lost_write_response(domain, operation_key):
    """Drop the first response on the wire after the real API has committed."""
    auth = write_headers(operation_key)

    class DropResponse(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = self.rfile.read(int(self.headers["Content-Length"]))
            forwarded = {name: self.headers[name] for name in (*auth, "Content-Type")}
            self.server.upstream = domain.post(self.path, headers=forwarded, content=payload)
            self.close_connection = True  # No status line or body reaches the client.

    with HTTPServer(("127.0.0.1", 0), DropResponse) as proxy, ThreadPoolExecutor(1) as pool:
        proxy.timeout = 5
        pending = pool.submit(proxy.handle_request)
        with pytest.raises(httpx.RemoteProtocolError):
            domain.post(f"http://127.0.0.1:{proxy.server_port}/tickets", headers=auth, json=TICKET)
        pending.result(timeout=10)
        assert proxy.upstream.status_code == 201
        ticket_id = proxy.upstream.json()["ticket_id"]

    assert stored_ids(operation_key) == [ticket_id]
    retry = domain.post("/tickets", headers=auth, json=TICKET)
    assert retry.status_code == 200
    assert retry.json() == {"ticket_id": ticket_id}
    assert stored_ids(operation_key) == [ticket_id]


def test_knowledge_snapshot():
    fixture = Path("tests/integration/index_fixture.py").read_text()
    url = f"http://{compose('port', 'qdrant', '6333')}/collections/knowledge"
    first = {
        "document_id": "rule", "version": 1, "title": "Limits", "text": "512 MiB\n\nPer file",
        "scope": "public", "tenant_id": None, "status": "current", "source_kind": "manual",
    }
    second = {**first, "version": 2, "text": "1024 MiB"}
    restricted = {**first, "document_id": "private", "scope": "operator", "tenant_id": "org"}

    def run(*docs, digest="a" * 64, error=None):
        result = subprocess.run(
            ["docker", "compose", "exec", "-T", "agent", "python", "-c", fixture, digest],
            env=ENV, input="\n".join(map(json.dumps, docs)), text=True, capture_output=True,
        )
        if error:
            assert result.returncode != 0 and error in result.stderr, result.stderr
        else:
            assert result.returncode == 0, result.stderr

    def search():
        response = httpx.post(
            f"{url}/points/query", json={"query": [1, 0], "limit": 20, "with_payload": True},
            trust_env=False,
        )
        response.raise_for_status()
        return {p["id"]: p["payload"] for p in response.json()["result"]["points"]}

    def retrieve():
        output = subprocess.check_output(
            ["docker", "compose", "exec", "-T", "agent", "python", "-c", fixture,
             "a" * 64, "--jsonl"], env=ENV, input="Limits\n", text=True,
        )
        return sorted(hit["payload"]["text"] for hit in json.loads(output))

    def checked_answer(draft):
        output = subprocess.check_output(
            ["docker", "compose", "exec", "-T", "agent", "python", "-c", fixture,
             "a" * 64, "--draft", draft], env=ENV, input="Limits\n", text=True,
        )
        return json.loads(output)["answer"]

    active = "SELECT document_id, active_version FROM agent.knowledge_versions ORDER BY 1"
    other = {**first, "document_id": "other", "version": 2, "text": "D"}
    run(first, other, restricted)
    original = search()
    assert sorted(p["text"] for p in original.values()) == ["512 MiB", "D", "Per file"]
    assert sql(active) == "other|2\nrule|1"
    run(first, other, restricted)
    assert search() == original
    run(second, digest="b" * 64, error="Incompatible model")
    assert search() == original
    run({**second, "text": "1024 MiB\n\nbad-vector"}, error="400 Bad Request")
    assert sql(active) == "other|2\nrule|1"
    assert original.keys() < search().keys()
    # The unpublished rule v2 must not use the version of the other document.
    assert retrieve() == ["512 MiB", "D", "Per file"]
    assert checked_answer("Limit 512 MiB [rule v1]")["status"] == "valid_citations"

    run({**first, "status": "obsolete"}, second, restricted)
    assert sql(active) == "rule|2"
    assert retrieve() == ["1024 MiB"]
    assert checked_answer("Limit 512 MiB [rule v1]")["status"] == "invalid_citations"
    assert checked_answer("Limit 1024 MiB [rule v2]")["status"] == "valid_citations"
    updated = search()
    assert len(updated) == 1 and updated.keys().isdisjoint(original)
    assert next(iter(updated.values())) == {
        "document_id": "rule", "version": 2, "chunk_id": 0, "title": "Limits", "text": "1024 MiB",
        "scope": "public", "status": "current", "source_kind": "manual",
        "index": "nimbusdesk/knowledge", "model_digest": "a" * 64,
    }
    run(restricted)
    assert sql(active) == ""
    assert search() == {}
    assert retrieve() == []


@pytest.fixture
def dialog(domain):
    address = compose("port", "agent", "8000")
    dialog_id = uuid4().hex
    with httpx.Client(
        base_url=f"http://{address}", trust_env=False, headers=headers("alice"),
    ) as agent:
        try:
            yield agent, f"/dialogs/{dialog_id}/proposals"
        finally:
            sql(f"""
                DELETE FROM domain.tickets WHERE idempotency_key IN (
                    SELECT 'proposal:' || proposal_id FROM agent.proposals
                    WHERE dialog_id='{dialog_id}'
                );
                DELETE FROM agent.proposals WHERE dialog_id='{dialog_id}';
            """)


def prepare(agent, path, **data):
    result = agent.post(path, json={"draft": TICKET, **data})
    assert result.status_code == 201
    proposal = result.json()
    assert agent.get(path + "/pending").json() == proposal
    return proposal


def test_proposal_requires_owner_dialog_hash_and_explicit_confirmation(dialog):
    agent, path = dialog
    count = sql("SELECT count(*) FROM domain.tickets")
    assert agent.post(path, json={"draft": {**TICKET, "priority": "P1"}}).status_code == 422
    assert agent.post(path, json={"draft": TICKET, "user_id": "anton"}).status_code == 422
    proposal = prepare(agent, path)
    assert proposal["draft"] == TICKET
    url = f"{path}/{proposal['proposal_id']}/confirm"
    body = {"payload_hash": proposal["payload_hash"]}
    assert agent.post(url, json="да").status_code == 422
    assert agent.post(url, json={**body, "draft": TICKET}).status_code == 422
    assert agent.post(url, json={"payload_hash": "0"*64}).status_code == 409
    assert agent.post(url, json=body, params={"user_id": "alice"}).status_code == 422
    assert agent.post(url, json=body, headers={"Authorization": "Bearer bad"}).status_code == 401
    for user in ("anton", "olga", "boris"):
        assert agent.get(path + "/pending", headers=headers(user)).json() is None
        assert agent.post(url, json=body, headers=headers(user)).status_code == 404
    other = url.replace(path, "/dialogs/other/proposals")
    assert agent.post(other, json=body).status_code == 404
    assert agent.get(path + "/pending").json() == proposal
    assert sql("SELECT count(*) FROM domain.tickets") == count
    assert sql("SELECT has_column_privilege('nimbus_agent','agent.proposals','payload','UPDATE')") == "f"


def test_edit_invalidates_old_proposal(dialog):
    agent, path = dialog
    first = prepare(agent, path)
    old_id = first["proposal_id"]
    changed = {**TICKET, "description": "Only report.csv is missing."}
    assert agent.post(path, json={"draft": changed}).status_code == 409
    second = prepare(agent, path, draft=changed, replaces=old_id)
    assert second["proposal_id"] != old_id and second["payload_hash"] != first["payload_hash"]
    assert agent.post(path, json={"draft": changed, "replaces": old_id}).status_code == 409
    for proposal in (first, second):
        url = f"{path}/{proposal['proposal_id']}/confirm"
        assert agent.post(url, json={"payload_hash": first["payload_hash"]}).status_code == 409
        assert not stored_ids("proposal:" + proposal["proposal_id"])
    result = agent.post(url, json={"payload_hash": second["payload_hash"]})
    assert result.status_code == 200
    ticket_id = result.json()["ticket_id"]
    assert sql(f"SELECT description FROM domain.tickets WHERE ticket_id='{ticket_id}'") == changed["description"]


def test_concurrent_confirmations_and_new_client_key(dialog, domain):
    agent, path = dialog
    proposal = prepare(agent, path)
    proposal_id = proposal["proposal_id"]
    url = f"{path}/{proposal_id}/confirm"
    body = {"payload_hash": proposal["payload_hash"]}
    barrier = Barrier(4)

    def submit(i):
        barrier.wait(timeout=5)
        return agent.post(url, json=body, headers={"Idempotency-Key": f"client-{i}"})

    with ThreadPoolExecutor(4) as pool:
        responses = list(pool.map(submit, range(4)))
    responses.append(agent.post(url, json=body, headers={"Idempotency-Key": "another-key"}))
    assert all(r.status_code == 200 and r.json() == responses[0].json() for r in responses)
    ticket_id = responses[0].json()["ticket_id"]
    assert stored_ids("proposal:" + proposal_id) == [ticket_id]
    assert domain.get(f"/tickets/{ticket_id}", headers=headers("alice")).status_code == 200
    assert agent.get(path + "/pending").json() is None
    assert agent.post(url, json={"payload_hash": "0"*64}).status_code == 409
    assert agent.post(url, json=body, headers=headers("anton")).status_code == 404


def test_proposal_recovers_after_domain_commit(dialog):
    agent, path = dialog
    proposal = prepare(agent, path)
    proposal_id = proposal["proposal_id"]
    url = f"{path}/{proposal_id}/confirm"
    fixture = Path(__file__).with_name("proposal_fixture.py").read_text()
    output = compose("exec", "-T", "agent", "python", "-c", fixture, url, proposal["payload_hash"])
    first_attempt = list(records(output.splitlines()))
    saved = next(item for item in map(json.loads, output.splitlines()) if "trace_schema" not in item)
    key = "proposal:" + proposal_id
    query = f"SELECT status, ticket_id FROM agent.proposals WHERE proposal_id='{proposal_id}'"
    assert sql(query) == "confirmed|"
    assert stored_ids(key) == [saved["ticket_id"]]
    retry = agent.post(url, json={"payload_hash": proposal["payload_hash"]},
                       headers={"Idempotency-Key": "changed"})
    assert retry.status_code == 200 and retry.json() == saved
    assert sql(query) == "completed|" + saved["ticket_id"]
    assert stored_ids(key) == [saved["ticket_id"]]
    first_id, retry_id = first_attempt[0]["request_id"], retry.headers["X-Request-ID"]
    assert first_id != retry_id
    live_logs = compose("logs", "--no-log-prefix", "--no-color", "agent", "domain")
    trace = first_attempt + [
        event for event in records(live_logs.splitlines())
        if event["request_id"] in (first_id, retry_id)
    ]
    trace.sort(key=lambda item: item["at"])
    writes = [event for event in trace if event["event"] == "ticket_committed"]
    assert [(e["request_id"], e["created"], e["ticket_id"]) for e in writes] == [
        (first_id, True, saved["ticket_id"]), (retry_id, False, saved["ticket_id"]),
    ]
    terminals = [event for event in trace if event["event"] == "request_finished"]
    assert [(e["request_id"], e["state"], e["outcome"]) for e in terminals] == [
        (first_id, "failed", "http_502"), (retry_id, "completed", "ticket_confirmed"),
    ]
    assert all(e["first_text_ms"] is None for e in terminals)
    assert all(e["proposal_id"] == proposal_id for e in trace)
    assert_private_omissions(trace)
    export_trace("confirmation_recovery", trace, {
        "ticket_id": saved["ticket_id"], "rows_before_retry": 1, "rows_after_retry": 1,
        "first_http_status": 502, "retry_http_status": retry.status_code,
    })


def dialog_fixture(action, dialog_id, *args):
    fixture = Path(__file__).with_name("dialog_fixture.py").read_text()
    compose("exec", "-T", "agent", "python", "-c", fixture, action, dialog_id, *args)


def test_graph_prepares_and_edits_without_consent(dialog):
    _, path = dialog
    count = sql("SELECT count(*) FROM domain.tickets")
    dialog_fixture("proposals", path.split("/")[2], json.dumps(TICKET))
    assert sql("SELECT count(*) FROM domain.tickets") == count


def test_memory_and_history_across_restart(dialog):
    _, path = dialog
    dialog_id = path.split("/")[2]
    dialog_fixture("setup", dialog_id)
    compose("restart", "agent")
    compose("up", "-d", "--wait", "agent")
    dialog_fixture("memory", dialog_id)


@pytest.mark.parametrize("outcome", ["step_limit", "repeat_limit"])
def test_agent_budget_stops_without_publishing(dialog, outcome):
    _, path = dialog
    dialog_fixture("budget", path.split("/")[2], outcome)


def test_dialog_concurrency_and_interruption(dialog):
    _, path = dialog
    dialog_fixture("concurrency", path.split("/")[2])


def test_sse_delivers_live_text_and_handles_tcp_disconnect(dialog):
    _, path = dialog
    count = sql("SELECT count(*) FROM domain.tickets")
    fixture = Path(__file__).with_name("sse_fixture.py").read_text()
    output = compose("exec", "-T", "agent", "python", "-c", fixture, path.split("/")[2])
    outcomes = {event["state"] for event in records(output.splitlines())
                if event["event"] == "request_finished"}
    assert {"completed", "cancelled", "failed", "timed_out"} <= outcomes
    assert sql("SELECT count(*) FROM domain.tickets") == count


def assert_private_omissions(trace):
    rendered = json.dumps(trace)
    for secret in (*TOKENS.values(), ENV["DOMAIN_WRITE_TOKEN"], "PRIVATE_QUERY",
                   "account-private-id", "source-private-id", "Private provider detail",
                   "Private fallback wording", "Private interrupted wording",
                   TICKET["description"]):
        assert secret not in rendered


def export_trace(name, trace, evidence):
    target = os.getenv("TRACE_OUTPUT_DIR")
    if target:
        directory = Path(target)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{name}.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in trace)
        )
        (directory / f"{name}_evidence.json").write_text(
            json.dumps({"checks": evidence, "metrics": metrics(trace)}, ensure_ascii=False, indent=2) + "\n"
        )


def test_trace_answer_sources_and_no_text(dialog):
    _, path = dialog
    index_fixture = Path(__file__).with_name("index_fixture.py").read_text()
    docs = (json.loads(line) for line in Path("data/knowledge.jsonl").read_text().splitlines())
    public_rule = next(doc for doc in docs if doc["document_id"] == "upload_limits" and doc["version"] == 2)
    subprocess.run(
        ["docker", "compose", "exec", "-T", "agent", "python", "-c", index_fixture, "a" * 64],
        input=json.dumps(public_rule) + "\n", text=True, env=ENV, check=True, capture_output=True,
    )
    output = compose("exec", "-T", "agent", "python", "-c",
                     Path(__file__).with_name("trace_fixture.py").read_text(), path.split("/")[2])
    trace = list(records(output.splitlines()))
    evidence = json.loads(output.splitlines()[-1])
    assert_private_omissions(trace)
    ordinary = evidence["sample"]["ordinary"]
    narrated = [event for event in trace if event["request_id"] == ordinary["request_id"]]
    tools = [event for event in narrated if event["event"] == "tool_result"]
    assert [(event["tool"], event["result"]) for event in tools] == [
        ("get_account", {"status": "ok", "plan": "Team"}),
        ("search_knowledge", {"status": "ok", "matches": 1}),
    ]
    assert evidence["ordinary_question"] not in json.dumps(narrated, ensure_ascii=False)
    cited = next(event for event in narrated if event["event"] == "citations_validated")
    assert cited["citations"] == ["[upload_limits v2]"]
    lookup = next(event for event in narrated if event["event"] == "knowledge_retrieval")
    assert [(entry["document_id"], entry["version"], entry["reason"])
            for entry in lookup["sources"]] == [("upload_limits", 2, "final_only")]
    assert "1024 МиБ [upload_limits v2]" in ordinary["answer"]
    assert ordinary["terminal"] == "request_completed"
    assert narrated[-1]["state"] == "completed"
    terminal_by_id = {e["request_id"]: e for e in trace if e["event"] == "request_finished"}
    assert len(terminal_by_id) == 3
    assert all(len(e["config_version"]) == 64 for e in trace)
    final = terminal_by_id[ordinary["request_id"]]
    assert 0 <= final["first_text_ms"] <= final["duration_ms"]
    for key, expected in (("no_text", "completed"), ("failure", "failed")):
        end = terminal_by_id[evidence["sample"][key]["request_id"]]
        assert end["state"] == expected and end["first_text_ms"] is None
    numbers = metrics(trace)["chat"]
    assert numbers["samples_with_text"] == 1 and numbers["error_rate"] == 1 / 3
    export_trace("cited_answer", narrated, {
        "question": evidence["ordinary_question"], "answer": ordinary["answer"],
        "terminal": ordinary["terminal"], "history_matches": True,
    })
