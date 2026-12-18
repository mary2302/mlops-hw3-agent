import asyncio
import os
from contextlib import asynccontextmanager
from typing import Literal
from urllib.parse import urljoin

import httpx
from fastapi import FastAPI, Response
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import create_async_engine

from nimbus.api.auth import load_tokens
from nimbus.config import database_url, load_settings


def create_app(service: Literal["agent", "domain"]) -> FastAPI:
    settings = load_settings()
    timeout = settings.health_timeout_seconds

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.tokens = load_tokens(os.environ)
        secret = os.environ["DOMAIN_WRITE_TOKEN"]
        if not secret or not secret.isascii() or secret in app.state.tokens:
            raise ValueError("Invalid or reused domain write token")
        app.state.write_token = secret
        engine = create_async_engine(database_url(), pool_pre_ping=True, hide_parameters=True)
        app.state.engine = engine
        try:
            async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                app.state.http = client
                yield
        finally:
            await engine.dispose()

    app = FastAPI(title=f"NimbusDesk {service.title()} API", lifespan=lifespan)

    async def database_ready() -> bool:
        try:
            async with asyncio.timeout(timeout):
                async with app.state.engine.connect() as conn:
                    return await conn.scalar(
                        text("SELECT has_schema_privilege(current_user, :schema, 'USAGE')"),
                        {"schema": service},
                    )
        except (SQLAlchemyError, OSError, TimeoutError):
            return False

    async def http_ready(url: str) -> bool:
        try:
            async with asyncio.timeout(timeout):
                response = await app.state.http.get(url)
                return response.status_code == 200
        except (httpx.HTTPError, TimeoutError):
            return False

    @app.get("/health")
    async def health(response: Response):
        checks = {"postgres": database_ready()}
        if service == "agent":
            checks["domain"] = http_ready(urljoin(str(settings.domain_url), "/health"))
            checks["qdrant"] = http_ready(urljoin(str(settings.qdrant_url), "/readyz"))
        results = dict(zip(checks, await asyncio.gather(*checks.values()), strict=True))
        if not all(results.values()):
            response.status_code = 503
        return {"service": service, "checks": results}

    return app
