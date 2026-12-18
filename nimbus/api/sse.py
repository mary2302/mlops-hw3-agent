"""SSE framing and cancellation for a streamed POST response."""

import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Callable

from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse
from starlette.requests import ClientDisconnect
from starlette.types import Receive, Scope, Send


def frame(event: str, request_id: str, payload: dict) -> str:
    data = json.dumps(jsonable_encoder({"request_id": request_id, **payload}), ensure_ascii=False)
    return f"event: {event}\ndata: {data}\n\n"


async def until_disconnect[T](work: Callable[[], Awaitable[T]], receive: Receive) -> T:
    async def listen() -> None:
        while (await receive())["type"] != "http.disconnect":
            pass

    async def run() -> T:
        return await work()

    active = asyncio.create_task(run())
    disconnect = asyncio.create_task(listen())
    try:
        finished, _ = await asyncio.wait({active, disconnect}, return_when=asyncio.FIRST_COMPLETED)
        if active in finished:
            return active.result()
        disconnect.result()
        raise ClientDisconnect()
    finally:
        active.cancel()
        disconnect.cancel()
        await asyncio.gather(active, disconnect, return_exceptions=True)


class EventStream(StreamingResponse):
    media_type = "text/event-stream"

    def __init__(self, events: AsyncGenerator[str, None], on_close: Callable[[], Awaitable[None]]):
        super().__init__(events, headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        self.events = events
        self.on_close = on_close

    async def stream_response(self, send: Send) -> None:
        try:
            await super().stream_response(send)
        finally:
            # When send fails between frames, close in the same task that drove the graph.
            await self.events.aclose()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Watch receive even on ASGI >= 2.4, while a node may be waiting to produce data.
        try:
            await until_disconnect(lambda: self.stream_response(send), receive)
        except (OSError, ClientDisconnect):
            # A send error can beat the disconnect notification.
            pass
        finally:
            await self.on_close()
