"""Executed only inside the isolated agent container after a proposal is prepared."""

import asyncio
import json
import os
import sys

import httpx

from nimbus.api.agent import app


async def lost_response(path: str, digest: str) -> None:
    async with app.router.lifespan_context(app):
        real_client = app.state.http

        async def lose_reply(request):
            response = await real_client.send(request)
            assert response.status_code == 201
            print(json.dumps(response.json()))
            raise httpx.ReadError("Lost after commit")

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(lose_reply)) as broken,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api,
        ):
            app.state.http = broken
            response = await api.post(
                path, json={"payload_hash": digest},
                headers={"Authorization": f"Bearer {os.environ['NIMBUS_TOKEN_alice']}"},
            )
            assert response.status_code == 502


asyncio.run(lost_response(*sys.argv[1:]))
