"""Endpoint reasoning settings and OpenAI-compatible request fallback."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from binance_agent.agents.budget import RunBudget, run_budget_scope
from binance_agent.agents.call_guard import SessionCallGuard, call_guard_scope
from binance_agent.agents.runtime import AgentRuntime, RuntimeModelCandidate
from binance_agent.app import server
from binance_agent.infra.settings import (
    LlmConfig,
    LlmEndpoint,
    ResearchConfig,
    Settings,
    load_settings,
)
from binance_agent.llm.registry import LlmRegistry


@asynccontextmanager
async def _script_model(
    *responses: str | httpx.Response,
) -> AsyncIterator[tuple[ChatOpenAI, list[dict[str, Any]]]]:
    script = iter(responses)
    requests: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        response = next(script)
        if isinstance(response, httpx.Response):
            return response
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": response}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        yield (
            ChatOpenAI(
                model="test-model",
                api_key="test-key",
                base_url="https://example.invalid/v1",
                http_async_client=client,
                max_retries=0,
            ),
            requests,
        )


def _endpoint(name: str, **options: Any) -> LlmEndpoint:
    return LlmEndpoint(
        name=name, base_url=f"https://{name}.invalid/v1", api_key_ref="KEY", model=name, **options
    )


def _registry(config: LlmConfig) -> LlmRegistry:
    return LlmRegistry(
        config,
        model_factory=lambda endpoint, model: FakeListChatModel(
            responses=[f"{endpoint.name}/{model}"]
        ),
    )


def test_reasoning_effort_defaults_and_registry_updates() -> None:
    assert _endpoint("example").reasoning_effort == "medium"
    path = Path(__file__).resolve().parents[1] / "config" / "config.toml"
    endpoint = load_settings(path).llm.endpoints[0]
    assert endpoint.reasoning_effort == "medium"
    assert endpoint.max_retries == 7

    config = LlmConfig()
    registry = _registry(config)
    registry.upsert_endpoint("default", "https://example.invalid/v1", "first")
    assert config.endpoints[0].reasoning_effort == "medium"
    registry.upsert_endpoint(
        "default", "https://example.invalid/v1", "first", reasoning_effort="none"
    )
    registry.upsert_endpoint("default", "https://example.invalid/v1", "updated")

    view = registry.config_view(include_secret_status=False)
    runtime_config = registry.runtime_config_for("technical")
    assert (
        config.endpoints[0].reasoning_effort == view["endpoints"][0]["reasoning_effort"] == "none"
    )
    assert runtime_config["reasoning_effort"] == "none"
    assert registry.runtime_candidates_for("technical")[0].reasoning_effort == "none"


def test_verified_fallbacks_keep_endpoint_effort_in_research_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = LlmConfig(
        active_endpoint="primary",
        endpoints=[
            _endpoint("primary", reasoning_effort="medium"),
            _endpoint("unverified", reasoning_effort="low", fallback_verified=False),
            _endpoint("verified", reasoning_effort="high", fallback_verified=True),
        ],
        agent_models={"technical": ("primary", "custom")},
    )
    registry = _registry(config)
    candidates = registry.runtime_candidates_for("technical")
    assert [(c.endpoint, c.reasoning_effort) for c in candidates] == [
        ("primary", "medium"),
        ("unverified", "low"),
        ("verified", "high"),
    ]
    assert registry.fallbacks_for_agent("technical") == [c.model for c in candidates[1:]]
    assert candidates[0].model is registry.for_agent("technical")

    settings = Settings(llm=config, research=ResearchConfig(enabled=True), profile="demo")
    app = FastAPI()
    app.state.content_fetcher = SimpleNamespace(fetch=None)
    monkeypatch.setattr(
        "binance_agent.agents.topic.build_topic_graph", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(server, "build_graph", lambda *args, **kwargs: kwargs["runtime_config_for"])
    research_runtime_config = server._build_runtime_graph(settings, registry, app)
    assert research_runtime_config("technical")["candidates"] == [candidates[0], candidates[2]]


@pytest.mark.parametrize(
    ("effort", "expected"),
    [
        ("medium", {"reasoning_effort": "medium"}),
        ("low", {"reasoning_effort": "low"}),
        ("high", {"reasoning_effort": "high"}),
        ("none", {"thinking": {"type": "disabled"}}),  # extra_body is merged on the wire
        (None, {}),
        ("unsupported", {}),
    ],
)
async def test_main_request_binds_reasoning_effort(
    effort: str | None, expected: dict[str, Any]
) -> None:
    async with _script_model("ok") as (model, requests):
        candidate = RuntimeModelCandidate(model=model, endpoint="primary", reasoning_effort=effort)
        runtime = AgentRuntime(candidates=[candidate])
        text, _ = await runtime._ainvoke_text(candidate, [HumanMessage(content="hello")])

    assert text == "ok"
    assert {
        k: v for k, v in requests[0].items() if k in {"reasoning_effort", "thinking"}
    } == expected


@pytest.mark.parametrize("attempt_kind", ["repair", "compact"])
async def test_auxiliary_requests_omit_reasoning_effort(attempt_kind: str) -> None:
    async with _script_model("{}") as (model, requests):
        candidate = RuntimeModelCandidate(model=model, endpoint="primary", reasoning_effort="high")
        await AgentRuntime(candidates=[candidate])._ainvoke_text(
            candidate, [HumanMessage(content="hello")], json_mode=True, attempt_kind=attempt_kind
        )

    assert "reasoning_effort" not in requests[0]


@pytest.mark.parametrize("effort", ["medium", "none"])
async def test_400_compatibility_retry_uses_same_attempt_and_is_cached(effort: str) -> None:
    field = "thinking" if effort == "none" else "reasoning_effort"
    rejection = httpx.Response(
        400,
        json={"error": {"message": f"Unsupported parameter: {field}"}},
        headers={"Retry-After": "60"},
    )
    fallback = FakeListChatModel(responses=["fallback"])
    async with _script_model(rejection, '{"node":1}', '{"node":2}') as (model, requests):
        budget = RunBudget(max_requests=3, wall_deadline_s=5)
        with run_budget_scope(budget):
            first = await AgentRuntime(
                model,
                fallbacks=[fallback],
                reasoning_effort=effort,
                max_retries=0,
                structured_output=True,
            ).invoke_structured("first", "system", {}, fallback_data={})
            second = await AgentRuntime(
                model,
                reasoning_effort=effort,
                max_retries=0,
            ).invoke_structured("second", "system", {}, fallback_data={})

    assert first.ok and first.endpoint == "primary" and first.attempts == 1
    assert second.ok and second.endpoint == "primary" and second.attempts == 1
    assert (first.data, second.data) == ({"node": 1}, {"node": 2})
    assert len(requests) == budget.requests_reserved == 3
    assert field in requests[0]
    assert {k: v for k, v in requests[0].items() if k != field} == requests[1]
    assert field not in requests[2]


@pytest.mark.parametrize(
    ("status", "message", "plain_retry"),
    [
        (400, "Malformed request", False),
        (429, "Unsupported reasoning_effort", False),
        (400, "Invalid option", True),
    ],
)
async def test_provider_fallback_remains_available(
    status: int, message: str, plain_retry: bool
) -> None:
    responses = [httpx.Response(status, json={"error": {"message": message}})]
    if plain_retry:
        responses.append(httpx.Response(400, json={"error": {"message": "Invalid option"}}))
    fallback = FakeListChatModel(responses=["fallback"])
    async with _script_model(*responses) as (model, requests):
        result = await AgentRuntime(
            model, fallbacks=[fallback], reasoning_effort="high", max_retries=0
        ).invoke_text("technical", "system", {}, fallback_text="unavailable")

    assert result.ok and result.endpoint == "fallback-1" and result.attempts == 2
    assert len(requests) == 1 + plain_retry
    if plain_retry:
        assert "reasoning_effort" not in requests[1]


async def test_call_guard_distinguishes_reasoning_effort() -> None:
    async with _script_model("medium response", "high response") as (model, requests):
        with call_guard_scope(SessionCallGuard()):
            results = [
                await AgentRuntime(model, reasoning_effort=effort).invoke_text(
                    "technical", "system", {"price": 10}, fallback_text="unavailable"
                )
                for effort in ("medium", "high", "medium", "high")
            ]

    assert [r.text for r in results] == ["medium response", "high response"] * 2
    assert [r.duplicate_blocked for r in results] == [False, False, True, True]
    assert results[2].duplicate_fingerprint != results[3].duplicate_fingerprint
    assert [request["reasoning_effort"] for request in requests] == ["medium", "high"]


def _read_ui_files() -> tuple[str, str]:
    ui_dir = Path(__file__).resolve().parents[1] / "src" / "binance_agent" / "desktop" / "ui"
    return (
        (ui_dir / "index.html").read_text(encoding="utf-8"),
        (ui_dir / "app.js").read_text(encoding="utf-8"),
    )


async def test_upsert_endpoint_persists_reasoning_effort_and_ui_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BINANCE_AGENT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BINANCE_AGENT_RUNTIME_CONFIG", str(tmp_path / "runtime_config.json"))
    app = server.create_app(Settings(profile="default"))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8000",
            headers={"Origin": "http://127.0.0.1:8000"},
        ) as client,
    ):
        res = await client.post(
            "/config/llm/endpoint",
            json={
                "name": "backup",
                "base_url": "https://backup.invalid/v1",
                "model": "gpt-test",
                "reasoning_effort": "low",
                "fallback_verified": True,
                "max_concurrency": 2,
            },
        )
        assert res.status_code == 200, res.text
        cfg = (await client.get("/config")).json()
    backup = next(e for e in cfg["llm"]["endpoints"] if e["name"] == "backup")
    assert backup["reasoning_effort"] == "low"
    assert backup["fallback_verified"] is True

    html, js = _read_ui_files()
    assert 'id="endpoint-reasoning"' in html
    assert 'id="fallback-verified"' in html
    assert "endpoint-reasoning" in js and "fallback-verified" in js
