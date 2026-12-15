import asyncio
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from sqlalchemy.exc import OperationalError

from nimbus.api.health import create_app


async def request_health(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.get("/health")


@pytest.mark.parametrize("service", ["agent", "domain"])
def test_postgres_unavailable(service):
    app = create_app(service)
    app.state.engine = MagicMock()
    app.state.engine.connect.side_effect = OperationalError(None, None, Exception("secret"))
    app.state.http = AsyncMock()
    app.state.http.get.return_value = httpx.Response(200)
    response = asyncio.run(request_health(app))
    assert response.status_code == 503
    assert response.json()["checks"]["postgres"] is False
    assert "secret" not in response.text
    if service == "domain":
        app.state.http.get.assert_not_called()


@pytest.mark.parametrize("failure", [None, "qdrant", "domain"])
def test_agent_dependencies(failure):
    app = create_app("agent")
    app.state.engine = MagicMock()
    conn = app.state.engine.connect.return_value.__aenter__.return_value
    conn.scalar.return_value = True

    async def get(url):
        if url == "http://domain:8000/health":
            return httpx.Response(503 if failure == "domain" else 200)
        assert url == "http://qdrant:6333/readyz"
        if failure == "qdrant":
            raise httpx.ConnectTimeout("timeout")
        return httpx.Response(200)

    app.state.http = AsyncMock()
    app.state.http.get.side_effect = get
    response = asyncio.run(request_health(app))
    assert response.status_code == (503 if failure else 200)
    assert response.json()["checks"] == {
        "postgres": True,
        "domain": failure != "domain",
        "qdrant": failure != "qdrant",
    }
