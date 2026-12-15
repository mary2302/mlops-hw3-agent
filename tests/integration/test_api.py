"""Exercise the Compose startup path without touching the main stack."""

import json
import os
import secrets
import subprocess
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

pytestmark = pytest.mark.skipif(os.getenv("TEST_API") != "1", reason="requires Docker")
TOKENS = {user: secrets.token_hex(32) for user in ("alice", "anton", "olga", "boris")}
ENV = dict(
    os.environ,
    COMPOSE_PROJECT_NAME="nimbusdesk-check",
    COMPOSE_FILE=os.pathsep.join(["docker-compose.yml", "tests/integration/compose.test.yml"]),
    AGENT_PORT="0",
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
        assert all(record in rows for record in snapshot[table])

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
