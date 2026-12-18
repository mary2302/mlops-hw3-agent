import json
from unittest.mock import patch
from uuid import uuid4

from pydantic import AnyHttpUrl

from nimbus.agent.tools import AccountView, ToolResult
from nimbus.config import load_settings
from nimbus.observability import Trace, config_version, metrics, records


def test_config_version_tracks_parameters_without_addresses():
    settings = load_settings()
    version = config_version(settings)
    assert len(version) == 64 and config_version(load_settings()) == version
    alternative = settings.model_copy(update={"domain_url": AnyHttpUrl("http://example.org")})
    assert config_version(alternative) == version
    changed = settings.model_copy(update={"agent": settings.agent.model_copy(update={"max_steps": 4})})
    assert config_version(changed) != version


def test_timing_counts_only_first_nonempty_fragment():
    trace = Trace(uuid4(), "chat", "test", started_at=10)
    with patch("nimbus.observability.logger.info") as log:
        with patch("nimbus.observability.monotonic", return_value=10.1):
            trace.event("request_started")
            trace.sent_text(" \n ")
        with patch("nimbus.observability.monotonic", return_value=10.25):
            trace.sent_text("private fragment")
        with patch("nimbus.observability.monotonic", return_value=10.5):
            trace.sent_text("other private fragment")
            trace.finish("completed", "completed")
            trace.finish("cancelled", "client_disconnected")
    lines = [call.args[0] for call in log.call_args_list]
    assert "private fragment" not in "\n".join(lines)
    events = list(records(["non JSON", *lines]))
    assert [event["event"] for event in events] == ["request_started", "first_text_sent", "request_finished"]
    assert events[-1]["first_text_ms"] == 250
    assert events[-1]["duration_ms"] == 500


def test_metrics_separate_operations_and_use_only_terminal_events():
    def finished(key, state, ttft, elapsed, *, operation="chat"):
        return {"request_id": key, "service": "agent", "operation": operation,
                "event": "request_finished", "state": state, "first_text_ms": ttft, "duration_ms": elapsed}

    a = finished("a", "completed", 10, 40)
    b = finished("b", "failed", None, 60)
    c = finished("c", "cancelled", 20, 100)
    d = finished("d", "completed", None, 30, operation="confirmation")
    result = metrics([{"event": "request_started"}, a, a, b, c, d])
    assert result["chat"] == {
        "requests": 3, "errors": 2, "error_rate": 2 / 3, "samples_with_text": 2,
        "median_first_text_ms": 15, "median_duration_ms": 60,
    }
    assert result["confirmation"]["median_first_text_ms"] is None
    assert result["confirmation"]["error_rate"] == 0


def test_tool_summary_omits_account_fields():
    result = ToolResult(AccountView(
        plan="private-plan", region="private-region", storage_used_gib=5, storage_limit_gib=10,
    ))
    assert json.dumps(result.trace_summary()) == '{"status": "ok"}'
