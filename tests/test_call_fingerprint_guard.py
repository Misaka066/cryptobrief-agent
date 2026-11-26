from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from openai import APIConnectionError, InternalServerError
from pydantic import BaseModel

from binance_agent.agents.budget import BudgetDeadlineInterrupted, RunBudget, run_budget_scope
from binance_agent.agents.call_guard import (
    SessionCallGuard,
    call_guard_scope,
    compute_call_fingerprint,
)
from binance_agent.agents.collaboration import AgentEngine, collaboration_scope
from binance_agent.agents.context import stable_json
from binance_agent.agents.graph import build_graph
from binance_agent.agents.nodes import _planner_tool_call
from binance_agent.agents.reports import report_evidence
from binance_agent.agents.research import _call_tool, build_news_research_graph
from binance_agent.agents.runtime import AgentRuntime
from binance_agent.agents.state import AgentState, StrategyAdvice
from binance_agent.agents.tools import ToolDefinition, ToolRegistry
from binance_agent.app.checkpoints import SQLiteCheckpointSaver
from binance_agent.app.collaboration_store import CollaborationStore
from binance_agent.infra.settings import ResearchConfig
from binance_agent.intel.evidence import evidence_document, validate_fact_citation
from binance_agent.intel.models import EvidenceDocument, FactCard
from test_agent_runtime import _rate_limit, _ScriptLLM
from test_collaboration import Model, app_fixture, scope_for, wait_finished
from test_llm_action_planner import _fakes as _planner_models
from test_llm_action_planner import _initial_state as _planner_state
from test_news_research_graph import ResearchModel, initial

_URL = "https://home.treasury.gov/news/press-releases/jy0364"


def _spent(budget: RunBudget) -> tuple[int, int, float]:
    return budget.requests_reserved, len(budget.attempts), budget.cost_committed_usd


def test_fingerprint_matches_stable_json_contract() -> None:
    value = {"kind": "tool", "name": "tool:search", "args": {"b": 2, "a": 1}, "evidence_hash": "x"}
    digest = hashlib.sha256(stable_json(value).encode()).hexdigest()
    assert compute_call_fingerprint("tool", "tool:search", {"a": 1, "b": 2}, "x") == digest
    assert compute_call_fingerprint("tool", "tool:search", {"a": 1, "b": 2}, "y") != digest


@pytest.mark.parametrize("name", ["search", "public_html"])
async def test_research_tool_duplicates_survive_sqlite_reopen(tmp_path: Path, name: str) -> None:
    path = tmp_path / "sessions.sqlite"
    # Opening an existing installation creates the missing table as well.
    CollaborationStore(path).close()
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE session_call_fingerprints")
    store = CollaborationStore(path)
    budget = RunBudget(max_requests=3, max_cost_usd=0.1)
    events: list[dict[str, Any]] = []
    document = evidence_document(
        url=_URL, text="A literal example uses sk-fixture-example.", level="body"
    )
    expected = [{"url": _URL}] if name == "search" else document
    args = {"query": "suex sanctions"} if name == "search" else {"url": _URL, "level": "body"}
    evidence_hash = "snapshot-hash" if name == "search" else ""
    calls = 0

    async def operation() -> Any:
        nonlocal calls
        calls += 1
        return expected

    async def invoke() -> Any:
        return await _call_tool(
            name,
            "task",
            operation,
            fixed_cost_usd=0.015,
            canonical_args=args,
            evidence_hash=evidence_hash,
            tool_events=events,
        )

    try:
        with run_budget_scope(budget), call_guard_scope(SessionCallGuard("session-a", store=store)):
            assert await invoke() == expected
            spent = _spent(budget)
            assert spent == (1, 1, 0.015)
            assert await invoke() == expected
            assert _spent(budget) == spent
    finally:
        store.close()

    store = CollaborationStore(path)
    try:
        with run_budget_scope(budget), call_guard_scope(SessionCallGuard("session-a", store=store)):
            assert await invoke() == expected
            assert _spent(budget) == spent
            assert calls == 1
        fingerprint = compute_call_fingerprint("tool", f"tool:{name}", args, evidence_hash)
        hit = store.get_call_fingerprint("session-a", fingerprint)
        assert hit is not None
        assert len(events) == 2 and events[0] == events[1]
        assert events[0] == {
            "tool": name,
            "status": "duplicate_call_blocked",
            "duplicate_blocked": True,
            "fingerprint": fingerprint,
            "first_call_ref": hit["first_call_ref"],
        }

        with run_budget_scope(budget), call_guard_scope(SessionCallGuard("session-b", store=store)):
            assert await invoke() == expected
        assert calls == budget.requests_reserved == 2
    finally:
        store.close()


async def test_concurrent_fetch_waits_for_success_and_never_caches_unavailable_body() -> None:
    guard = SessionCallGuard()
    budget = RunBudget(max_requests=3)
    args = {"url": _URL, "level": "body"}
    fingerprint = compute_call_fingerprint("tool", "tool:public_html", args, "")
    seen = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def operation() -> EvidenceDocument:
        nonlocal calls
        calls += 1
        if calls == 1:
            failed = evidence_document(url=_URL, level="body", status="failed")
            failed.fetch_error = "timeout"
            return failed
        seen.set()
        await release.wait()
        return evidence_document(url=_URL, level="body", text="Treasury designated SUEX.")

    async def invoke(events: list[dict[str, Any]]) -> EvidenceDocument:
        return await _call_tool(
            "public_html",
            "task",
            operation,
            fixed_cost_usd=0,
            canonical_args=args,
            tool_events=events,
        )

    events: list[dict[str, Any]] = []
    with call_guard_scope(guard), run_budget_scope(budget):
        assert (await invoke(events)).status == "failed"
        assert await guard.check(fingerprint) is None
        first = asyncio.create_task(invoke(events))
        await seen.wait()
        second = asyncio.create_task(invoke(events))
        await asyncio.sleep(0)
        assert not second.done() and calls == 2
        release.set()
        assert await first == await second
    assert _spent(budget) == (2, 2, 0)
    assert [event["status"] for event in events] == ["duplicate_call_blocked"]


class _ToolValue(BaseModel):
    value: int = 1


async def test_registry_and_planner_reuse_only_successful_calls() -> None:
    attempts = 0
    budget = RunBudget(max_requests=3, max_cost_usd=0.1)

    async def handler(data: BaseModel, _: dict[str, Any]) -> BaseModel:
        nonlocal attempts
        attempts += 1
        reservation = await budget.reserve("test", "planner", kind="tool", fixed_cost_usd=0.01)
        if attempts == 1:
            await budget.settle(reservation, outcome="failed")
            raise httpx.ConnectError("offline")
        await budget.settle(reservation, outcome="ok")
        return data

    registry = ToolRegistry([ToolDefinition("market_snapshot", _ToolValue, _ToolValue, handler)])
    steps: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    context = {"analysis_at": "first"}
    with call_guard_scope(SessionCallGuard()), run_budget_scope(budget):
        failed = await registry.invoke("market_snapshot", {}, context=context)
        assert not failed.ok and failed.errors[0]["category"] != "duplicate_blocked"
        first = await registry.invoke("market_snapshot", {}, context=context)
        spent = _spent(budget)
        assert first.ok and spent == (2, 2, 0.02)
        duplicate = await _planner_tool_call(
            registry,
            "market_snapshot",
            {"value": 1},
            step_no=1,
            thought="refresh",
            steps=steps,
            tool_events=events,
            context=context,
        )
        assert _spent(budget) == spent
        assert duplicate["output"]["cached_output"] == first.output
        assert duplicate["output"]["first_call_ref"]
        assert duplicate["errors"][0]["category"] == "duplicate_blocked"
        assert duplicate["duplicate_blocked"] and duplicate["latency_ms"] == 0
        assert steps[0]["observation"]["duplicate_blocked"] and events == [duplicate]
        assert (await registry.invoke("market_snapshot", {}, context={"analysis_at": "second"})).ok
    assert attempts == budget.requests_reserved == 3


@pytest.mark.parametrize(
    ("first_role", "second_role"),
    [
        ("research_supervisor:review:evt_1", "research_supervisor:review:evt_1"),
        ("evidence_verifier:evt_1:r0", "evidence_verifier:evt_1:r1"),
    ],
)
async def test_runtime_reuses_result_before_budget_reservation_and_rechecks_new_evidence(
    first_role: str, second_role: str
) -> None:
    response = AIMessage(
        content='{"supported": true}',
        usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
    )
    model = _ScriptLLM([response, response])
    runtime = AgentRuntime(cast(BaseChatModel, model), max_retries=0)
    budget = RunBudget(
        max_requests=2,
        max_cost_usd=0.1,
        endpoint_prices={"primary": {"input_per_million": 1, "output_per_million": 2}},
    )
    with call_guard_scope(SessionCallGuard()), run_budget_scope(budget):
        first = await runtime.invoke_structured(
            first_role, "verify", {"documents": ["first"]}, fallback_data={}
        )
        spent = _spent(budget)
        assert first.ok and first.attempts == spent[0] == 1 and spent[2] > 0
        duplicate = await runtime.invoke_structured(
            second_role, "verify", {"documents": ["first"]}, fallback_data={}
        )
        assert duplicate.ok and duplicate.duplicate_blocked
        assert duplicate.attempts == 0 and duplicate.token_usage == {}
        assert duplicate.duplicate_fingerprint and duplicate.first_call_ref
        assert (duplicate.data, duplicate.text) == (first.data, first.text)
        assert _spent(budget) == spent
        changed = await runtime.invoke_structured(
            second_role, "verify", {"documents": ["first", "new"]}, fallback_data={}
        )
        assert changed.ok and not changed.duplicate_blocked
    assert len(model.calls) == budget.requests_reserved == 2


@pytest.mark.parametrize("category", ["network", "rate_limit", "http_5xx", "timeout"])
async def test_runtime_retries_failed_attempts_and_records_only_the_first_success(
    monkeypatch: pytest.MonkeyPatch,
    category: str,
) -> None:
    request = httpx.Request("POST", "https://example.invalid/model")
    error = {
        "network": APIConnectionError(request=request),
        "rate_limit": _rate_limit(),
        "http_5xx": InternalServerError(
            "unavailable", response=httpx.Response(503, request=request), body=None
        ),
        "timeout": TimeoutError("transport timed out"),
    }[category]
    guard = SessionCallGuard()
    budget = RunBudget(max_requests=4)
    original_sleep = asyncio.sleep

    async def skip_cooldown(_: float) -> None:
        budget.endpoint_pool.cooldown_until.clear()
        await original_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", skip_cooldown)
    model = _ScriptLLM([error, error, error, '{"supported":true}'])
    runtime = AgentRuntime(cast(BaseChatModel, model), max_retries=1)
    role, prompt, payload = "evidence_verifier:evt", "verify", {"documents": ["one"]}
    fingerprint = compute_call_fingerprint(
        "node",
        role,
        {"system_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "json_mode": True},
        hashlib.sha256(stable_json(payload).encode()).hexdigest(),
    )
    with call_guard_scope(guard), run_budget_scope(budget):
        failed = await runtime.invoke_structured(role, prompt, payload, fallback_data={})
        assert not failed.ok and failed.attempts == 2
        assert [item.category for item in failed.errors] == [category, category]
        assert await guard.check(fingerprint) is None
        success = await runtime.invoke_structured(role, prompt, payload, fallback_data={})
        assert success.ok and success.attempts == 2 and not success.duplicate_blocked
        hit = await guard.check(fingerprint)
        assert hit is not None
        duplicate = await runtime.invoke_structured(role, prompt, payload, fallback_data={})
    assert duplicate.duplicate_blocked and duplicate.first_call_ref == hit.first_call_ref
    assert duplicate.attempts == 0 and len(model.calls) == budget.requests_reserved == 4


async def test_durable_participant_stops_repeating_review_and_accepts_inform(
    tmp_path: Path,
) -> None:
    store = CollaborationStore(tmp_path / "sessions.sqlite")
    saver = SQLiteCheckpointSaver(store.path)
    try:
        engine = AgentEngine(store, saver)
        session = store.create_session("BTCUSDT", "fapi", "session")
        session_id = session["session_id"]
        run = store.start_turn(session_id, "SUEX 处置", "turn", "config")
        guard = SessionCallGuard(session_id, store=store)
        budget = RunBudget(max_requests=2)
        model = _ScriptLLM(['{"follow_up":true}', '{"follow_up":false}'])
        runtime = AgentRuntime(cast(BaseChatModel, model), max_retries=0)
        role = "research_supervisor:review:evt"

        async def invoke() -> Any:
            return await runtime.invoke_structured(role, "review", {"facts": []}, fallback_data={})

        with call_guard_scope(guard), run_budget_scope(budget):
            with collaboration_scope(scope_for(store, engine, run)):
                first = await invoke()
                assert first.ok and not first.duplicate_blocked
                second = await invoke()
                assert second.duplicate_blocked and second.attempts == 0
            store.inform(session_id, run["run_id"], "加上适用范围", "inform")
            with collaboration_scope(scope_for(store, engine, run, revision=1)):
                third = await invoke()
                assert third.ok and not third.duplicate_blocked
                assert third.data == {"follow_up": False}
        assert len(model.calls) == budget.requests_reserved == 2
    finally:
        saver.close()
        store.close()


async def test_run_manager_reuses_body_but_refreshes_snapshot_on_new_turn(tmp_path: Path) -> None:
    fetches = 0
    snapshots = 0
    events: list[dict[str, Any]] = []

    async def fetch() -> EvidenceDocument:
        nonlocal fetches
        fetches += 1
        return evidence_document(url=_URL, text="Treasury designated SUEX.", level="body")

    async def snapshot(data: BaseModel, _: dict[str, Any]) -> BaseModel:
        nonlocal snapshots
        snapshots += 1
        return data

    registry = ToolRegistry([ToolDefinition("market_snapshot", _ToolValue, _ToolValue, snapshot)])

    async def work(_: AgentState) -> dict[str, Any]:
        await _call_tool(
            "public_html",
            "task",
            fetch,
            fixed_cost_usd=0.0,
            canonical_args={"url": _URL, "level": "body"},
            tool_events=events,
        )
        fresh = await registry.invoke("market_snapshot", {})
        duplicate = await registry.invoke("market_snapshot", {})
        assert fresh.ok and duplicate.errors[0]["category"] == "duplicate_blocked"
        return {
            "final_advice": StrategyAdvice(
                symbol="BTCUSDT", decision_type="no_trade", rationale="fixture", confidence=0
            ),
        }

    async with app_fixture(tmp_path, Model()) as (app, manager, _):
        builder = StateGraph(AgentState)
        builder.add_node("research", work)
        builder.add_edge(START, "research")
        builder.add_edge("research", END)
        app.state.graph = builder.compile(checkpointer=app.state.graph_checkpointer)
        session = manager.store.create_session("BTCUSDT", "fapi", "session")
        for index in range(2):
            run = await manager.turn(session["session_id"], "研究 SUEX", f"turn-{index}")
            finished = await wait_finished(manager, run["run_id"])
            assert finished["status"] == "completed", finished["record"].get("error")

    assert fetches == 1 and snapshots == 2
    assert [event["status"] for event in events] == ["duplicate_call_blocked"]


class _ResearchModel(_ScriptLLM):
    def __init__(self, *, follow_up: bool = False, join_candidates: bool = False) -> None:
        super().__init__([])
        self.follow_up = follow_up
        self.join_candidates = join_candidates
        self.payloads: dict[str, list[dict[str, Any]]] = {}

    async def ainvoke(self, messages: Any) -> AIMessage:
        prompt = str(messages[0].content)
        payload = json.loads(messages[-1].content)
        if "candidates" in payload:
            role = "plan"
            groups = [[identity] for identity in payload["candidates"]]
            data = {
                "tasks": [
                    {
                        "candidate_ids": identities,
                        "question": "核实公告",
                        "critical": True,
                        "completion": "保留适用范围",
                    }
                    for identities in (
                        [list(payload["candidates"])] if self.join_candidates else groups
                    )
                ]
            }
        elif "金融事件研究者" in prompt:
            role = "extract"
            doc = next(d for d in payload["documents"] if d["level"] == "body")
            gaps = [f"{doc['evidence_id']}: covered_chars=0, unread_saved_text"]
            if self.follow_up or self.join_candidates:
                gaps.append("仍需核实一个新增条件")
            data = {
                "facts": [
                    {
                        "statement": "Treasury acted against SUEX.",
                        "evidence_id": doc["evidence_id"],
                        "quote": doc["text"][:180],
                        "confirmation_status": "confirmed_in_source",
                    }
                ],
                "gaps": gaps,
                "conflicts": [],
            }
        elif "verdicts" in prompt:
            role = "verify"
            data = {
                "verdicts": [{"index": i, "supported": True} for i in range(len(payload["facts"]))]
            }
        else:
            role = "review"
            data = {"follow_up": self.follow_up, "missing": [], "query": " SUEX   criteria "}
        self.payloads.setdefault(role, []).append(payload)
        return AIMessage(content=json.dumps(data))


@pytest.mark.parametrize("join_candidates", [False, True])
async def test_official_neighbor_is_screened_with_report_citation(join_candidates: bool) -> None:
    neighbor = _URL.replace("jy0364", "jy0363")
    urls = {neighbor, _URL}
    documents = {
        url: evidence_document(
            url=url,
            title=title,
            text=text,
            source="U.S. Department of the Treasury",
            source_kind="official",
            level="body",
        )
        for url, title, text in [
            (
                neighbor,
                "New Blog Post by Deputy Secretary Wally Adeyemo on Centering "
                "American Rescue Plan Implementation on Racial Equity",
                "Today U.S. Department of the Treasury Deputy Secretary Wally Adeyemo published "
                "a new blog post detailing the department\u2019s work to put racial equity front "
                "and center in its first six months of implementing the American Rescue Plan.",
            ),
            (
                _URL,
                "Treasury Takes Robust Actions to Counter Ransomware",
                "Today\u2019s actions include the Department of the Treasury\u2019s Office of Foreign "
                "Assets Control\u2019s (OFAC) designation of SUEX OTC, S.R.O. (SUEX), a virtual "
                "currency exchange, for its part in facilitating financial transactions for "
                "ransomware actors.",
            ),
        ]
    }
    fetched: list[str] = []
    persisted: dict[str, EvidenceDocument] = {}

    async def fetch(url: str) -> EvidenceDocument:
        fetched.append(url)
        return documents[url]

    def persist(_: str, docs: list[EvidenceDocument]) -> None:
        persisted.update((doc.evidence_id, doc) for doc in docs)

    model = _ResearchModel(join_candidates=join_candidates)
    graph = build_news_research_graph(
        lambda _: cast(BaseChatModel, model),
        config=ResearchConfig(enabled=True, max_tasks=2, max_documents=4),
        fetch=fetch,
        persist=persist,
        load=lambda _: list(persisted.values()),
    )
    with call_guard_scope(SessionCallGuard()), run_budget_scope(RunBudget(max_requests=6)):
        result = await graph.ainvoke(
            {
                "symbol": "BTCUSDT",
                "research_run_id": "test",
                "analysis_at": "2021-09-21T23:59:59-04:00",
                "research_question": "这些公告记载了哪项美国机构针对虚拟资产活动的具体处置?",
                "intel_snapshot": {
                    "news_items": [
                        {"url": doc.url, "title": doc.title, "source_kind": doc.source_kind}
                        for doc in documents.values()
                    ]
                },
            }
        )
    assert set(fetched) == urls and len(fetched) == 2
    (extraction,) = model.payloads["extract"]
    (verification,) = model.payloads["verify"]
    if join_candidates:
        (review,) = model.payloads["review"]
        assert neighbor not in stable_json(review)
        assert documents[neighbor].evidence_id not in stable_json(review)
    else:
        assert "review" not in model.payloads
    for payload in (extraction, verification):
        assert documents[neighbor].evidence_id not in stable_json(payload)
    assert {doc["url"] for doc in extraction["documents"]} == {_URL}
    assert {doc["url"] for doc in verification["documents"]} == {_URL}
    assert all(
        item["status"] == "pending_in_current_batch"
        and item["reason"] is None
        and "covered_chars" not in item
        for item in extraction["document_coverage"]
    )
    research = result["news_research"]
    screened_id = documents[neighbor].evidence_id
    assert persisted[screened_id] == documents[neighbor]
    coverage = next(
        row for row in research["document_coverage"] if row["evidence_id"] == screened_id
    )
    assert coverage["status"] == "screened_irrelevant" and coverage["complete"]
    assert coverage["covered_chars"] == coverage["total_chars"] > 0
    assert coverage["unprocessed_intervals"] == coverage["processed_intervals"] == []
    assert research["reading_complete"]
    assert not any(
        "covered_chars=0" in gap or "unread_saved_text" in gap for gap in research["gaps"]
    )
    assert bool(research["gaps"]) is join_candidates
    fact = FactCard.model_validate(
        next(row for row in research["facts"] if row["evidence_id"] == screened_id)
    )
    assert fact.support == "supported" and fact.quote in documents[neighbor].text
    assert validate_fact_citation(fact, persisted)["citation_valid"]
    assert {row["url"] for row in report_evidence(research)["sources"]} == urls


async def test_planner_rerun_reuses_success_without_treating_duplicate_as_failure() -> None:
    models = _planner_models(planner_response='{"action":"rerun_quality_check","reason":"recheck"}')
    graph = build_graph(
        lambda role: models[role],
        enable_strategy_planner=True,
        enable_strategy_planner_llm_actions=True,
        planner_max_steps=4,
    )
    with call_guard_scope(SessionCallGuard()):
        result = await graph.ainvoke(_planner_state(complete_market=True))
    assert result["planner_decision"]["decision_type"] == "proceed"
    quality_events = [
        event for event in result["tool_events"] if event["tool"] == "data_quality_check"
    ]
    first, duplicate = quality_events
    assert first["ok"] and duplicate["duplicate_blocked"]
    assert not duplicate["ok"] and duplicate["output"]["cached_output"] == first["output"]


async def test_repeat_review_stops_follow_up_and_fetch_uses_canonical_url() -> None:
    state = initial()
    item = state["intel_snapshot"]["news_items"][0]
    item["fetched_at"] = state["analysis_at"]
    item["summary"] = ""
    url = item["url"]
    item["url"] = url.replace("news.example.com", "NEWS.example.com:443") + "#first"
    calls: list[str] = []
    searches: list[str] = []
    model = _ResearchModel(follow_up=True)

    async def fetch(target: str) -> EvidenceDocument:
        calls.append(target)
        return evidence_document(url=target, level="body", text=item["title"] + " Original text.")

    async def search(query: str) -> list[dict[str, Any]]:
        searches.append(query)
        return [{"url": url + "#second"}]

    graph = build_news_research_graph(
        lambda _: cast(BaseChatModel, model),
        config=ResearchConfig(enabled=True, max_tasks=1, max_documents=2, max_rounds=2),
        fetch=fetch,
        search=search,
    )
    budget = RunBudget(max_requests=10)
    guard = SessionCallGuard()
    with call_guard_scope(guard), run_budget_scope(budget):
        first = await graph.ainvoke(state)
        spent = _spent(budget)
        second = await graph.ainvoke(state)
        assert _spent(budget) == spent
    (first_task,) = first["news_research"]["tasks"]
    (second_task,) = second["news_research"]["tasks"]
    assert first_task["rounds"] == 2 and second_task["rounds"] == 1
    assert len(calls) == len(searches) == len(model.payloads["review"]) == 1
    search_hash = hashlib.sha256(f"{state['symbol']}|{state['analysis_at']}".encode()).hexdigest()
    search_fp = compute_call_fingerprint(
        "tool", "tool:search", {"query": "suex criteria"}, search_hash
    )
    assert await guard.check(search_fp) is not None
    assert any(
        event["tool"] == "public_html" and event.get("duplicate_blocked")
        for event in first_task["tool_events"]
    )
    assert any(
        event["agent"] == "research_supervisor"
        and event["duplicate_blocked"]
        and event["attempts"] == 0
        for event in second["runtime_events"]
    )


async def test_fetch_deadline_interrupt_propagates_out_of_prepare() -> None:
    async def fetch(_: str) -> EvidenceDocument:
        raise BudgetDeadlineInterrupted("active deadline")

    graph = build_news_research_graph(
        lambda _: ResearchModel(responses=["unused"]),
        config=ResearchConfig(enabled=True),
        fetch=fetch,
    )
    with call_guard_scope(SessionCallGuard()), pytest.raises(BudgetDeadlineInterrupted):
        await graph.ainvoke(initial())


async def test_preflight_reuses_duplicate_blocked_cached_snapshot() -> None:
    from binance_agent.agents.preflight import _refetch_once

    class _SnapIn(BaseModel):
        symbol: str
        market: str = "api"
        venue: str = "binance"
        instrument_id: str | None = None

    class _SnapOut(BaseModel):
        intel_snapshot: dict[str, Any]

    calls = 0

    async def intel_handler(_: _SnapIn, __: dict[str, Any]) -> _SnapOut:
        nonlocal calls
        calls += 1
        return _SnapOut(intel_snapshot={"symbol": "BTCUSDT", "news_items": [{"title": "SUEX"}]})

    registry = ToolRegistry([ToolDefinition("intel_snapshot", _SnapIn, _SnapOut, intel_handler)])
    guard = SessionCallGuard("preflight-reuse")
    with call_guard_scope(guard):
        first = await _refetch_once(
            registry=registry,
            kind="intel",
            symbol="BTCUSDT",
            market="api",
            venue="binance",
            instrument_id=None,
            context={},
        )
        second = await _refetch_once(
            registry=registry,
            kind="intel",
            symbol="BTCUSDT",
            market="api",
            venue="binance",
            instrument_id=None,
            context={},
        )
    assert calls == 1
    assert first["attempt"]["ok"] is True
    assert second["attempt"]["ok"] is True
    assert second["attempt"]["reason"] == "refetch reused from session call guard"
    assert second["tool_event"]["output"]["duplicate_blocked"] is True
    assert second["snapshot"] == {"symbol": "BTCUSDT", "news_items": [{"title": "SUEX"}]}
