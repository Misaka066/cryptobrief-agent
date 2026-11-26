from __future__ import annotations

import asyncio
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, TypedDict, cast

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from openai import RateLimitError

from binance_agent.agents import budget as budget_module
from binance_agent.agents.budget import (
    BudgetDeadlineInterrupted,
    BudgetExceeded,
    RunBudget,
    current_run_budget,
    run_budget_scope,
)
from binance_agent.agents.collaboration import AgentEngine
from binance_agent.agents.runtime import AgentRuntime
from binance_agent.app.checkpoints import SQLiteCheckpointSaver
from binance_agent.app.collaboration_store import CollaborationStore
from binance_agent.app.research_sessions import RunManager
from binance_agent.app.security import AnalysisLimiter
from binance_agent.app.server import _graph_astream
from binance_agent.infra.settings import Settings
from binance_agent.intel.evidence import evidence_document


class Clock:
    def __init__(self) -> None:
        self.mono = 0.0
        self.wall = 1_800_000_000.0

    def monotonic(self) -> float:
        return self.mono

    def time(self) -> float:
        return self.wall

    def advance(self, seconds: float) -> None:
        self.mono += seconds
        self.wall += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    result = Clock()
    monkeypatch.setattr(budget_module, "time", result)
    return result


@pytest.fixture
def fast_cooldown(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    async def sleep(seconds: float) -> None:
        clock.advance(seconds)

    monkeypatch.setattr(
        budget_module,
        "asyncio",
        SimpleNamespace(
            Lock=asyncio.Lock,
            Semaphore=asyncio.Semaphore,
            CancelledError=asyncio.CancelledError,
            sleep=sleep,
        ),
    )


class Model:
    def __init__(self, reply: Callable[[int], str]) -> None:
        self.reply = reply
        self.calls = 0

    def bind(self, **kwargs: Any) -> Model:
        return self

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        self.calls += 1
        return AIMessage(
            content=self.reply(self.calls),
            usage_metadata={"input_tokens": 12, "output_tokens": 8, "total_tokens": 20},
        )


def rate_limit(seconds: float) -> RateLimitError:
    return RateLimitError(
        "rate limited",
        response=httpx.Response(
            429,
            headers={"Retry-After": str(seconds)},
            request=httpx.Request("POST", "https://example.invalid"),
        ),
        body=None,
    )


@pytest.mark.usefixtures("fast_cooldown")
async def test_retry_after_pauses_active_time_beyond_600_seconds(clock: Clock) -> None:
    def reply(call: int) -> str:
        clock.advance(10)
        if call <= 3:
            raise rate_limit(250)
        return '{"supported": true}'

    budget = RunBudget(max_requests=5, wall_deadline_s=3600)
    with run_budget_scope(budget):
        result = await AgentRuntime(cast(BaseChatModel, Model(reply))).invoke_structured(
            "verifier", "verify", {}, fallback_data={}
        )

    assert result.ok and result.attempts == 4
    snapshot = budget.snapshot()
    assert snapshot["active_elapsed_s"] == 40
    assert snapshot["paused_wait_s"] == 750
    assert snapshot["last_interrupt_reason"] is None
    assert budget.remaining_active_s() == 560
    assert budget.remaining_wall_s() == 2810
    assert [attempt["retry_after_s"] for attempt in snapshot["attempts"][:3]] == [250] * 3


@pytest.mark.usefixtures("fast_cooldown")
async def test_wall_deadline_caps_cooldown_wait(clock: Clock) -> None:
    budget = RunBudget(wall_deadline_s=3600, endpoint_concurrency=1)
    first = await budget.reserve("primary", "first")
    await budget.settle(first, outcome="error", retry_after_s=3700)
    with pytest.raises(BudgetDeadlineInterrupted) as error:
        await budget.reserve("primary", "retry")
    assert isinstance(error.value, BudgetExceeded)
    assert error.value.reason == "wall_deadline"
    assert budget.remaining_wall_s() == 0
    assert budget.remaining_active_s() == 600
    assert budget.snapshot()["paused_wait_s"] == 3600
    assert budget.attempts[-1]["status"] == "not_sent"
    assert budget.attempts[-1]["reason"] == "wall_deadline"
    clock.mono = 0  # A new process may have a different monotonic origin.
    restored = RunBudget.from_snapshot(budget.snapshot())
    assert restored.snapshot()["paused_wait_s"] == 3600
    assert restored.remaining_wall_s() == 0


async def test_queued_admission_yields_until_in_flight_request_finishes(clock: Clock) -> None:
    budget = RunBudget(endpoint_concurrency=1, wall_deadline_s=3600)
    first = await budget.reserve("primary", "first")
    queued = asyncio.create_task(budget.reserve("primary", "queued"))
    await asyncio.sleep(0)
    clock.advance(600)
    await budget.settle(first, outcome="cancelled", possibly_billed=True)
    with pytest.raises(BudgetDeadlineInterrupted) as error:
        await queued
    assert error.value.reason == "active_deadline"
    assert budget.snapshot()["active_elapsed_s"] == 600
    assert budget.snapshot()["paused_wait_s"] == 0
    assert budget.attempts[-1]["status"] == "not_sent"


def test_legacy_wall_deadline_snapshot_keeps_remaining_time(clock: Clock) -> None:
    budget = RunBudget.from_snapshot({"deadline_at": clock.wall + 20, "deadline_clock": "wall"})
    assert budget.remaining_s() == 20
    assert budget.remaining_active_s() is None


class State(TypedDict, total=False):
    symbol: str
    input_revision: int
    evidence_documents: list[dict[str, Any]]
    fact: str
    final_advice: dict[str, Any]


@pytest.fixture
async def manager(tmp_path):
    app = FastAPI()
    app.state.analysis_limiter = AnalysisLimiter(1)
    app.state.active_research_runs = set()
    path = tmp_path / "research.sqlite"
    store = CollaborationStore(path)
    settings = Settings.model_validate(
        {"research": {"enabled": True, "max_requests": 10, "deadline_s": 600}}
    )

    async def prepare(run_id, symbol, market, question):
        budget = current_run_budget()
        assert budget is not None
        budget.max_cost_usd = 1
        budget.endpoint_prices["primary"] = {"input_per_million": 1, "output_per_million": 1}
        return {"symbol": symbol}

    with SQLiteCheckpointSaver(path) as checkpointer:
        result = RunManager(
            app,
            settings,
            store,
            AgentEngine(store, checkpointer),
            prepare=prepare,
            stream_graph=_graph_astream,
            fingerprint=lambda: "stage-1",
        )
        try:
            yield result
        finally:
            if result.tasks:
                await asyncio.gather(*result.tasks.values())
            store.close()


def set_graph(manager: RunManager, collect, judge):
    graph = StateGraph(State)
    graph.add_node("collect", collect)
    graph.add_node("judge", judge)
    graph.add_edge(START, "collect")
    graph.add_edge("collect", "judge")
    graph.add_edge("judge", END)
    manager.app.state.graph = graph.compile(checkpointer=manager.engine.checkpointer)


async def wait_for_run(manager: RunManager, run_id: str) -> dict[str, Any]:
    if task := manager.tasks.get(run_id):
        await asyncio.wait_for(task, timeout=5)
    record = manager.store.get(run_id)
    assert record is not None
    return record


def assert_interrupted(manager: RunManager, run_id: str, session_id: str, reason: str):
    record = manager.store.get(run_id)
    assert record["status"] == "interrupted" and record["resumable"]
    assert not record.get("report") and not record.get("final_advice")
    events = manager.store.events(session_id)
    assert "final" not in [event["event"] for event in events]
    assert events[-1]["event"] == "interrupted"
    progress = events[-2]["payload"]
    assert events[-2]["event"] == "research_progress"
    assert progress["status"] == "deadline_interrupted"
    assert progress["reason"] == reason
    snapshot = manager.store.budget(run_id)
    assert snapshot["last_interrupt_reason"] == reason
    assert progress["active_elapsed_s"] == snapshot["active_elapsed_s"]
    assert progress["paused_wait_s"] == snapshot["paused_wait_s"]
    return snapshot


@pytest.mark.parametrize("reason", ["active_deadline", "wall_deadline"])
async def test_runtime_deadline_preserves_checkpoint_and_resume_completes(
    manager: RunManager, clock: Clock, reason: str
) -> None:
    evidence = evidence_document(title="Retained evidence", url="https://example.invalid/evidence")
    collected = 0

    def reply(call: int) -> str:
        if reason == "active_deadline" and call == 1:
            clock.advance(600)
        elif reason == "wall_deadline":
            if call == 1:
                return "invalid JSON"
            if call == 2:
                clock.wall += 3600
        return '{"rationale": "Checkpoint evidence reviewed"}'

    model = Model(reply)
    fallback = Model(lambda call: '{"rationale": "Unexpected fallback"}')
    runtime = AgentRuntime(cast(BaseChatModel, model), fallbacks=[cast(BaseChatModel, fallback)])

    async def collect(state: State) -> dict[str, Any]:
        nonlocal collected
        collected += 1
        return {"fact": evidence.title, "evidence_documents": [evidence.model_dump(mode="json")]}

    async def judge(state: State) -> dict[str, Any]:
        assert state["fact"] == evidence.title
        result = await runtime.invoke_structured(
            "evidence_verifier", "verify", {}, fallback_data={}
        )
        return {
            "final_advice": {
                "symbol": state["symbol"],
                "direction": "neutral",
                "decision_type": "no_trade",
                "confidence": 0,
                "rationale": result.data["rationale"],
            }
        }

    set_graph(manager, collect, judge)
    session, turn = await manager.new_session_turn("BTCUSDT", "fapi", "question")
    run_id = turn["run_id"]
    await wait_for_run(manager, run_id)
    before = assert_interrupted(manager, run_id, session["session_id"], reason)
    checkpoint = await manager.app.state.graph.aget_state({"configurable": {"thread_id": run_id}})
    assert checkpoint.next == ("judge",)
    assert manager.engine.checkpointer.is_thread_pinned(run_id)
    assert manager.store.load_evidence(run_id)[0].evidence_id == evidence.evidence_id
    assert before["active_elapsed_s"] == (600 if reason == "active_deadline" else 0)
    assert before["requests_reserved"] == (1 if reason == "active_deadline" else 2)
    assert before["cost_committed_usd"] > 0
    if reason == "wall_deadline":
        assert before["attempts"][-1]["kind"] == "repair"
    assert fallback.calls == 0

    response = await manager.control(run_id, "resume", "resume-request")
    assert response["status"] == "running"
    record = await wait_for_run(manager, run_id)
    assert record["status"] == "completed" and not record["resumable"]
    assert record["report"]["advice"]["rationale"] == "Checkpoint evidence reviewed"
    assert not manager.engine.checkpointer.is_thread_pinned(run_id)
    assert collected == 1 and fallback.calls == 0
    after = manager.store.budget(run_id)
    assert after["wall_deadline_at"] == clock.wall + 3600
    assert after["active_deadline_s"] == before["active_elapsed_s"] + 600
    assert after["last_interrupt_reason"] is None
    assert after["requests_reserved"] == before["requests_reserved"] + 1
    assert after["cost_committed_usd"] == pytest.approx(
        before["cost_committed_usd"] + after["attempts"][-1]["committed_cost_usd"]
    )
    assert after["attempts"][:-1] == before["attempts"]
    assert [event["event"] for event in manager.store.events(session["session_id"])].count(
        "final"
    ) == 1


async def test_active_deadline_at_round_start_interrupts_before_graph(
    manager: RunManager, clock: Clock
) -> None:
    prepare = manager.prepare

    async def delayed_prepare(*args):
        state = await prepare(*args)
        clock.advance(600)
        return state

    async def forbidden(state: State) -> dict[str, Any]:
        pytest.fail("expired active budget must not start graph work")

    manager.prepare = delayed_prepare
    set_graph(manager, forbidden, forbidden)
    session, turn = await manager.new_session_turn("BTCUSDT", "fapi", "question")
    await wait_for_run(manager, turn["run_id"])
    snapshot = assert_interrupted(manager, turn["run_id"], session["session_id"], "active_deadline")
    assert snapshot["active_elapsed_s"] == 600
    assert snapshot["requests_reserved"] == 0


async def test_wall_deadline_interrupts_graph_without_model_requests(manager: RunManager) -> None:
    manager.settings.research.wall_deadline_s = 0.2
    finished = asyncio.Event()

    async def collect(state: State) -> dict[str, Any]:
        try:
            await asyncio.Future()
        finally:
            finished.set()

    async def judge(state: State) -> dict[str, Any]:
        pytest.fail("graph should interrupt before judging")

    set_graph(manager, collect, judge)
    session, turn = await manager.new_session_turn("BTCUSDT", "fapi", "question")
    await wait_for_run(manager, turn["run_id"])
    assert finished.is_set()
    snapshot = assert_interrupted(manager, turn["run_id"], session["session_id"], "wall_deadline")
    assert snapshot["requests_reserved"] == 0


@pytest.mark.parametrize("limit", ["requests", "cost"])
async def test_request_and_cost_exhaustion_still_finalize_incomplete(
    manager: RunManager, limit: str
) -> None:
    async def forbidden(state: State) -> dict[str, Any]:
        pytest.fail("exhausted budget must not start graph work")

    set_graph(manager, forbidden, forbidden)
    store = manager.store
    session = store.create_session("BTCUSDT", "fapi", "session")
    turn = store.start_turn(session["session_id"], "question", "turn", manager.fingerprint())
    run_id = turn["run_id"]
    store.save_initial(run_id, {"symbol": "BTCUSDT"})
    budget = RunBudget(
        max_requests=1 if limit == "requests" else 10,
        max_cost_usd=0.01 if limit == "cost" else None,
        wall_deadline_s=3600,
    )
    attempt = await budget.reserve("search", "evidence", kind="tool", fixed_cost_usd=0.01)
    await budget.settle(attempt)
    with pytest.raises(BudgetExceeded, match=r"request|monetary") as error:
        await budget.reserve("search", "another", kind="tool", fixed_cost_usd=0.01)
    assert not isinstance(error.value, BudgetDeadlineInterrupted)
    store.append_event(run_id, "research_budget", budget.snapshot())
    store.status(run_id, "interrupted", "fixture")
    await manager.control(run_id, "resume", "resume-request")
    record = await wait_for_run(manager, run_id)
    assert record["status"] == "completed" and not record["resumable"]
    assert record["final_advice"]["no_trade_reason"] == "collaboration_incomplete"
    assert record["report"]["completeness"] == "insufficient_evidence"
    assert store.budget(run_id)["last_interrupt_reason"] is None
    assert store.events(session["session_id"])[-1]["event"] == "final"
