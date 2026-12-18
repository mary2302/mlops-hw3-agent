import asyncio

from nimbus.agent.cli import read_events
from nimbus.api.sse import EventStream, frame


def test_sse_framing_round_trips_multiline_unicode():
    line = frame("text_delta", "request-id", {"text": "Привет\nмир"})
    assert list(read_events(line.splitlines())) == [
        ("text_delta", {"request_id": "request-id", "text": "Привет\nмир"}),
    ]


def test_send_error_closes_generator_and_releases_request():
    calls = []

    async def run():
        async def events():
            try:
                yield "first"
                raise AssertionError("continued after disconnect")
            finally:
                calls.append("iterator closed")

        async def cleanup():
            calls.append("request released")

        async def receive():
            await asyncio.Event().wait()

        async def send(message):
            if message["type"] == "http.response.body":
                raise BrokenPipeError

        await EventStream(events(), cleanup)({"type": "http"}, receive, send)

    asyncio.run(run())
    assert calls == ["iterator closed", "request released"]
