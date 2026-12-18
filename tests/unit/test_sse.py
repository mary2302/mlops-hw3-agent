import asyncio
from unittest.mock import patch

import httpx

from nimbus.agent.cli import read_events
from nimbus.api.sse import EventStream, frame
from tools.load import measure, summarize


def test_load_records_only_first_text_and_excludes_warmup():
    async def run():
        started = frame("request_started", "id", {})
        content = started + frame("text_delta", "id", {"text": " "})
        content += frame("text_delta", "id", {"text": "OK"})
        content += frame("request_completed", "id", {"status": "completed"})
        replies = iter([content, started + frame("request_failed", "id", {"status": "timed_out"})])
        transport = httpx.MockTransport(lambda request: httpx.Response(200, text=next(replies)))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            with patch("tools.load.perf_counter", side_effect=[0, 0.2, 1, 2, 5]):
                return [await measure(client, "question", i, 1) for i in (1, 2)]

    success, error = asyncio.run(run())
    result = summarize([dict(error, warmup=True), success, error])
    assert result["median_first_text_ms"] == 200 and result["samples_with_text"] == 1
    assert result["median_duration_ms"] == 2000 and result["error_rate"] == 0.5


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
