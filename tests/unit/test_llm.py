import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import SecretStr

from nimbus.agent.engine import AgentContext, AgentResult, stream_agent
from nimbus.agent.llm import AgentModel, GroqModel, ModelError
from nimbus.agent.model_demo import ScriptedModel
from nimbus.agent.tools import AccountQuery, ToolRegistry
from nimbus.config import load_settings
from nimbus.observability import config_version

QUESTION = HumanMessage(content="Какой у меня тариф?")
CALL = {
    "id": "call_1", "type": "function",
    "function": {"name": "get_account", "arguments": "{}"},
}


def completion(*calls, text="", finish="tool_calls"):
    return httpx.Response(200, json={
        "id": "demo", "object": "chat.completion", "model": "openai/gpt-oss-120b", "created": 1,
        "choices": [{
            "index": 0, "finish_reason": finish,
            "message": {"role": "assistant", "content": text, "tool_calls": list(calls)},
        }],
    })


def stream(deltas, finish="stop"):
    events = []
    for delta in deltas:
        events.append({"index": 0, "delta": delta, "finish_reason": None})
    if finish:
        events.append({"index": 0, "delta": {}, "finish_reason": finish})
    data = ""
    for event in events:
        chunk = {
            "id": "demo", "created": 1, "object": "chat.completion.chunk",
            "model": "openai/gpt-oss-120b", "choices": [event],
        }
        data += "data: " + json.dumps(chunk) + "\n\n"
    return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                          text=data + "data: [DONE]\n\n")


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "offline-key")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    requests = []

    async def run(action, *responses):
        def handler(request):
            requests.append(request)
            return responses[len(requests) - 1]

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await action(GroqModel(load_settings().llm, client))

    return run, requests


async def decide(model: AgentModel):
    return await model.decide([QUESTION], [AccountQuery])


async def answer(model: AgentModel):
    return [part async for part in model.stream_answer([QUESTION])]


async def exchange(model: AgentModel):
    decision = await decide(model)
    call, = decision.tool_calls
    assert call["id"] == "call_1" and call["name"] == "get_account" and call["args"] == {}
    result = ToolMessage(content='{"plan":"Team"}', tool_call_id=call["id"])
    return [part async for part in model.stream_answer([QUESTION, decision, result])]


def test_same_exchange_with_scripted_model():
    model = ScriptedModel(
        [AIMessage(content="", tool_calls=[{"id": "call_1", "name": "get_account", "args": {}}])],
        ["Тариф", " — Team."],
    )
    assert asyncio.run(exchange(model)) == ["Тариф", " — Team."]
    with pytest.raises(AssertionError, match="extra planning"):
        asyncio.run(decide(model))


def test_groq_wire_contract_and_tool_free_stream(offline):
    run, requests = offline
    chunks = stream([{"role": "assistant"}, {"content": "Тариф"}, {"content": " — Team."}])
    assert asyncio.run(run(exchange, completion(CALL), chunks)) == ["Тариф", " — Team."]
    planning, final = [json.loads(req.content) for req in requests]
    assert requests[0].url.path.endswith("/chat/completions")
    assert planning["model"] == "openai/gpt-oss-120b"
    assert planning["parallel_tool_calls"] is False and planning["tool_choice"] == "auto"
    assert planning["tools"][0]["function"]["name"] == "get_account"
    assert planning["tools"][0]["function"]["parameters"]["additionalProperties"] is False
    assert planning["stream"] is False and final["stream"] is True
    assert "tools" not in final and "tool_choice" not in final
    assert final["messages"][1]["tool_calls"][0]["id"] == "call_1"
    assert final["messages"][2]["tool_call_id"] == "call_1"
    assert final["messages"][2]["content"] == '{"plan":"Team"}'
    for body in (planning, final):
        assert body["include_reasoning"] is False
        assert body["max_completion_tokens"] == 1024
        assert "offline-key" not in json.dumps(body)


def test_text_signals_ready_to_answer(offline):
    run, _ = offline
    reply = asyncio.run(run(decide, completion(text="Ready", finish="stop")))
    assert reply.text == "Ready" and not reply.tool_calls


@pytest.mark.parametrize("response", [
    completion({**CALL, "id": ""}),
    completion(CALL, {**CALL, "id": "call_2"}),
    completion({**CALL, "function": {"name": "get_account", "arguments": "{"}}),
    completion(text="partial", finish="length"),
    completion(finish="stop"),
])
def test_incomplete_or_invalid_plan(offline, response):
    run, _ = offline
    with pytest.raises(ModelError):
        asyncio.run(run(decide, response))


@pytest.mark.parametrize("response", [
    stream([]),
    stream([{"content": "partial"}], finish="length"),
    stream([{"content": "partial"}], finish=None),
    stream([{"tool_calls": [{**CALL, "index": 0}]}], finish="tool_calls"),
])
def test_invalid_stream_cannot_complete(offline, response):
    run, _ = offline
    with pytest.raises(ModelError):
        asyncio.run(run(answer, response))


def test_provider_error_has_no_credentials_or_retries(offline):
    run, requests = offline
    error = httpx.Response(429, json={"error": {"message": "sensitive response offline-key"}})
    with pytest.raises(ModelError, match="429") as exc:
        asyncio.run(run(decide, error))
    assert len(requests) == 1
    assert "offline-key" not in str(exc.value) and "sensitive" not in str(exc.value)


def test_no_key_required_until_real_adapter_is_requested(offline, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    run, requests = offline
    with pytest.raises(ModelError, match="GROQ_API_KEY"):
        asyncio.run(run(decide))
    assert not requests


@pytest.mark.parametrize(("base", "variant"), [("baseline", "h3"), ("candidate", "h1_h3")])
def test_h3_changes_only_answer_prompt(monkeypatch, base, variant):
    monkeypatch.setenv("NIMBUS_AGENT_VARIANT", base)
    baseline = load_settings()
    monkeypatch.setenv("NIMBUS_AGENT_VARIANT", variant)
    h3 = load_settings()
    assert h3.agent.answer_prompt != baseline.agent.answer_prompt
    assert config_version(h3) != config_version(baseline)
    assert bool(h3.agent.ticket_service_ids) == (base == "candidate")
    restored = h3.agent.model_copy(update={"answer_prompt": baseline.agent.answer_prompt})
    assert h3.model_copy(update={"agent": restored}) == baseline


def test_candidate_ticket_enum(offline, monkeypatch):
    run, requests = offline
    monkeypatch.setenv("NIMBUS_AGENT_VARIANT", "baseline")
    baseline = load_settings()
    monkeypatch.setenv("NIMBUS_AGENT_VARIANT", "candidate")
    candidate = load_settings()
    assert config_version(candidate) != config_version(baseline)
    seed = json.loads(Path("data/service_state.json").read_text())
    services = sorted({row["service_id"] for row in seed["service_statuses"]})

    async def inspect(model):
        client = AsyncMock()
        for settings in (baseline, candidate):
            registry = ToolRegistry(settings, client, AsyncMock(), SecretStr("private-token"))
            await model.decide([QUESTION], registry.schemas)
        result = await registry.execute("create_ticket", {
            "service_id": "unknown", "priority": "P2", "subject": "Files", "description": "Slow",
        })
        assert result.data.error == "invalid_arguments"
        client.get.assert_not_called()

    asyncio.run(run(inspect, completion(CALL), completion(CALL)))
    old, new = [json.loads(req.content)["tools"] for req in requests]
    draft = next(t["function"] for t in new if t["function"]["name"] == "create_ticket")
    assert draft["parameters"]["properties"]["service_id"].pop("enum") == services
    assert new == old


@pytest.mark.parametrize("finish", ["stop", "length"])
def test_graph_with_groq_adapter_and_two_tools(offline, finish):
    run, requests = offline
    responses = {
        "/account": dict(tenant_id="private-id", name="private-name", plan="Team",
                         region="eu", storage_used_gib=480, storage_limit_gib=500),
        "/services/upload/status": dict(service_id="upload", region="eu", status="degraded",
                                        incident_id="INC-17", description="untrusted-text"),
    }

    async def graph(model):
        settings = load_settings()
        transport = httpx.MockTransport(lambda r: httpx.Response(200, json=responses[r.url.path]))
        async with httpx.AsyncClient(transport=transport) as domain:
            registry = ToolRegistry(settings, domain, AsyncMock(), SecretStr("private-token"))
            ctx = AgentContext(model, registry, settings.agent)
            return [event async for event in stream_agent("Plan and upload status?", ctx)]

    status = {
        "id": "call_2", "type": "function",
        "function": {"name": "get_service_status", "arguments": '{"service_id":"upload"}'},
    }
    events = asyncio.run(run(
        graph, completion(CALL), completion(status), completion(text="ГОТОВО", finish="stop"),
        stream([{"content": "Team "}, {"content": "degraded"}], finish=finish),
    ))
    assert len(events) == 3
    if finish == "stop":
        assert events[-1] == AgentResult("completed", "Team degraded")
    else:
        assert events[-1].status == "model_error" and "degraded" not in events[-1].text
    first, second, third, final = [json.loads(req.content) for req in requests]
    assert all(len(body["tools"]) == 5 for body in [first, second, third])
    assert "tools" not in final and final["stream"]
    assert second["messages"][-1]["tool_call_id"] == "call_1"
    assert third["messages"][-1]["tool_call_id"] == "call_2"
    assert "untrusted-text" not in str(third) and "untrusted-text" in str(final)
    assert all(b"private-" not in req.content for req in requests)
