"""AgentRuntime:统一 LLM 调用层的超时、fallback、JSON repair 与安全降级测试。"""

from __future__ import annotations

import asyncio
from typing import Any, cast

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from openai import BadRequestError, RateLimitError

from binance_agent.agents.budget import RunBudget, run_budget_scope
from binance_agent.agents.runtime import AgentRuntime


class _ScriptLLM:
    def __init__(self, script: list[Any], *, delay: float = 0.0) -> None:
        self.script = list(script)
        self.delay = delay
        self.calls: list[Any] = []

    def bind(self, **kwargs: Any) -> _ScriptLLM:
        return self

    async def ainvoke(self, messages: Any) -> AIMessage:
        self.calls.append(messages)
        if self.delay:
            await asyncio.sleep(self.delay)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, AIMessage):
            return item
        return AIMessage(content=str(item))


def _rate_limit(retry_after: str | None = None) -> RateLimitError:
    response = httpx.Response(
        429,
        request=httpx.Request("POST", "https://example.invalid/v1/chat/completions"),
        headers={"Retry-After": retry_after} if retry_after is not None else {},
    )
    return RateLimitError("rate limited", response=response, body=None)


@pytest.mark.parametrize("with_budget", [False, True])
@pytest.mark.parametrize("failures", [7, 8])
async def test_rate_limit_waits_seven_times_then_recovers_or_exhausts(
    monkeypatch: Any, with_budget: bool, failures: int
) -> None:
    budget = RunBudget(max_requests=8) if with_budget else None
    waits = []
    original_sleep = asyncio.sleep

    async def sleep(delay: float) -> None:
        waits.append(delay)
        if budget is not None:
            budget.endpoint_pool.cooldown_until.clear()
        await original_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    llm = _ScriptLLM([*[_rate_limit() for _ in range(failures)], '{"supported":true}'])
    with run_budget_scope(budget):
        result = await AgentRuntime(cast(BaseChatModel, llm)).invoke_structured(
            "evidence_verifier", "verify", {"facts": []}, fallback_data={"supported": False}
        )

    assert len(llm.calls) == result.attempts == 8
    assert result.ok is (failures == 7)
    assert waits == pytest.approx([0.8, 1.6, 3.2, 6.4, 12.8, 25.6, 51.2], abs=0.02)
    assert all(messages == llm.calls[0] for messages in llm.calls)
    if budget is not None:
        assert budget.requests_settled == 8
        assert all(row["status"] != "pending" for row in budget.attempts)


async def test_rate_limit_respects_longer_server_wait(monkeypatch: Any) -> None:
    budget = RunBudget(max_requests=2)
    waits = []
    original_sleep = asyncio.sleep

    async def sleep(delay: float) -> None:
        waits.append(delay)
        budget.endpoint_pool.cooldown_until.clear()
        await original_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    llm = _ScriptLLM([_rate_limit("5"), '{"supported":true}'])
    with run_budget_scope(budget):
        result = await AgentRuntime(cast(BaseChatModel, llm)).invoke_structured(
            "evidence_verifier", "verify", {}, fallback_data={}
        )
    assert result.ok
    assert waits == pytest.approx([5], abs=0.02)


async def test_rate_limit_pauses_active_deadline_and_wall_deadline_interrupts() -> None:
    from binance_agent.agents.budget import BudgetDeadlineInterrupted

    # Active 0.1s deadline pauses during 429 cooldown when wall deadline is generous.
    llm = _ScriptLLM([_rate_limit(), '{"supported":true}'])
    budget = RunBudget(deadline_s=0.1, wall_deadline_s=10.0, max_requests=9)
    with run_budget_scope(budget):
        result = await AgentRuntime(cast(BaseChatModel, llm)).invoke_structured(
            "evidence_verifier", "verify", {}, fallback_data={}
        )
    assert result.ok
    assert len(llm.calls) == 2

    # When wall deadline is reached during cooldown, BudgetDeadlineInterrupted propagates before resending.
    llm_wall = _ScriptLLM([_rate_limit(), '{"supported":true}'])
    wall_budget = RunBudget(deadline_s=10.0, wall_deadline_s=0.1, max_requests=9)
    with (
        run_budget_scope(wall_budget),
        pytest.raises(BudgetDeadlineInterrupted) as exc_info,
    ):
        await AgentRuntime(cast(BaseChatModel, llm_wall)).invoke_structured(
            "evidence_verifier", "verify", {}, fallback_data={}
        )
    assert exc_info.value.reason == "wall_deadline"
    assert len(llm_wall.calls) == 1
    assert wall_budget.attempts[-1]["status"] == "not_sent"


async def test_json_repair_rate_limit_waits_before_retrying(monkeypatch: Any) -> None:
    waits = []

    async def sleep(delay: float) -> None:
        waits.append(delay)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    llm = _ScriptLLM(["invalid json", _rate_limit(), '{"supported":true}'])
    result = await AgentRuntime(cast(BaseChatModel, llm)).invoke_structured(
        "evidence_verifier", "verify", {}, fallback_data={}
    )
    assert result.ok and len(llm.calls) == 3
    assert waits == [0.8]


async def test_rejected_parameters_skip_to_fallback() -> None:
    response = httpx.Response(
        400, request=httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    )
    primary = _ScriptLLM([BadRequestError("invalid parameter", response=response, body=None)])
    fallback = _ScriptLLM(['{"supported":true}'])
    result = await AgentRuntime(
        cast(BaseChatModel, primary), fallbacks=[cast(BaseChatModel, fallback)]
    ).invoke_structured("evidence_verifier", "verify", {}, fallback_data={})
    assert result.ok and result.model_index == 1
    assert len(primary.calls) == len(fallback.calls) == 1
    assert result.errors[0].category == "bad_request"


async def test_runtime_timeout_falls_back_to_next_model() -> None:
    primary = _ScriptLLM(['{"stance":"bullish","confidence":0.9}'], delay=0.05)
    fallback = _ScriptLLM(['{"stance":"neutral","confidence":0.4}'])
    runtime = AgentRuntime(
        cast(BaseChatModel, primary),
        fallbacks=[cast(BaseChatModel, fallback)],
        timeout_s=0.01,
        max_retries=0,
    )

    result = await runtime.invoke_structured(
        "technical",
        "system",
        {"symbol": "BTCUSDT"},
        fallback_data={"stance": "neutral", "confidence": 0.2},
    )

    assert result.data == {"stance": "neutral", "confidence": 0.4}
    assert result.ok
    assert result.model_index == 1
    assert any(error.category == "timeout" for error in result.errors)
    assert result.latency_ms >= 0


async def test_runtime_repairs_bad_json_with_second_call() -> None:
    llm = _ScriptLLM(["这不是 JSON", '{"stance":"bearish","confidence":0.6}'])
    runtime = AgentRuntime(cast(BaseChatModel, llm), timeout_s=1.0, max_retries=0)

    result = await runtime.invoke_structured(
        "technical",
        "system",
        {"symbol": "BTCUSDT"},
        fallback_data={"stance": "neutral", "confidence": 0.2},
    )

    assert result.data == {"stance": "bearish", "confidence": 0.6}
    assert result.ok
    assert result.repaired
    assert len(llm.calls) == 2


async def test_runtime_uses_safe_fallback_when_repair_still_fails() -> None:
    llm = _ScriptLLM(["bad json", "still bad"])
    runtime = AgentRuntime(cast(BaseChatModel, llm), timeout_s=1.0, max_retries=0)

    result = await runtime.invoke_structured(
        "technical",
        "system",
        {"symbol": "BTCUSDT"},
        fallback_data={"stance": "neutral", "confidence": 0.2},
    )

    assert result.data == {"stance": "neutral", "confidence": 0.2}
    assert not result.ok
    assert result.error_category == "json_parse"


async def test_runtime_does_not_swallow_cancellation() -> None:
    llm = _ScriptLLM([asyncio.CancelledError()])
    runtime = AgentRuntime(cast(BaseChatModel, llm), timeout_s=1.0, max_retries=0)

    try:
        await runtime.invoke_structured(
            "technical",
            "system",
            {"symbol": "BTCUSDT"},
            fallback_data={"stance": "neutral", "confidence": 0.2},
        )
    except asyncio.CancelledError:
        return
    raise AssertionError("CancelledError should propagate")


async def test_runtime_records_endpoint_and_aggregates_token_usage_across_repair() -> None:
    llm = _ScriptLLM(
        [
            AIMessage(
                content="bad json",
                usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
            ),
            AIMessage(
                content='{"stance":"neutral"}',
                usage_metadata={"input_tokens": 4, "output_tokens": 3, "total_tokens": 7},
            ),
        ]
    )
    runtime = AgentRuntime(cast(BaseChatModel, llm), timeout_s=1.0, max_retries=0)

    result = await runtime.invoke_structured(
        "technical",
        "system",
        {"symbol": "BTCUSDT"},
        fallback_data={"stance": "neutral"},
    )

    assert result.endpoint == "primary"
    assert result.token_usage == {"input_tokens": 14, "output_tokens": 5, "total_tokens": 19}


async def _openai_error(cls: type, *, body: Any = None) -> BaseException:
    """构造一个可用的 openai 异常实例(需要真实 httpx response 提供 request)。"""
    import httpx

    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(status_code=200, request=request, json=body or {})
    if cls.__name__ == "APIConnectionError":
        return cls(request=request)
    return cls("boom", response=response, body=body)


async def _runtime_error_category(exc: BaseException) -> str:
    """构造运行时并注入一个失败脚本,返回首个错误的 category。"""
    llm = _ScriptLLM([exc])
    runtime = AgentRuntime(cast(BaseChatModel, llm), timeout_s=1.0, max_retries=0)
    result = await runtime.invoke_structured(
        "technical",
        "system",
        {"symbol": "BTCUSDT"},
        fallback_data={"stance": "neutral", "confidence": 0.2},
    )
    assert result.errors
    return result.errors[0].category


async def test_runtime_classifies_openai_rate_limit() -> None:
    import openai

    exc = await _openai_error(openai.RateLimitError)
    assert await _runtime_error_category(exc) == "rate_limit"


async def test_runtime_classifies_openai_auth_error() -> None:
    import openai

    exc = await _openai_error(openai.AuthenticationError)
    assert await _runtime_error_category(exc) == "auth"


async def test_runtime_classifies_openai_permission_denied() -> None:
    import openai

    exc = await _openai_error(openai.PermissionDeniedError)
    assert await _runtime_error_category(exc) == "auth"


async def test_runtime_classifies_openai_5xx() -> None:
    import openai

    exc = await _openai_error(openai.InternalServerError)
    assert await _runtime_error_category(exc) == "http_5xx"


async def test_runtime_classifies_openai_content_policy() -> None:
    import openai

    exc = await _openai_error(
        openai.BadRequestError, body={"error": {"code": "content_policy_violation"}}
    )
    assert await _runtime_error_category(exc) == "content_policy"


async def test_runtime_classifies_openai_network_error() -> None:
    import openai

    exc = await _openai_error(openai.APIConnectionError)
    assert await _runtime_error_category(exc) == "network"
