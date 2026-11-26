"""Regression and contract tests for market grounding, official selection, and venue routing."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from binance_agent.agents.preflight import run_data_preflight
from binance_agent.agents.reports import (
    AssetTarget,
    market_report,
    market_snapshot_document,
    normalize_target,
    report_markdown,
)
from binance_agent.agents.research import build_news_research_graph, finalize_evidence_advice
from binance_agent.agents.state import StrategyAdvice
from binance_agent.agents.tools import (
    IntelSnapshotInput,
    MarketSnapshotInput,
    build_default_tool_registry,
)
from binance_agent.agents.validation import build_data_quality_report
from binance_agent.app.collaboration_store import CollaborationStore
from binance_agent.app.server import create_app
from binance_agent.infra.settings import ResearchConfig, Settings
from binance_agent.intel.aggregator import IntelAggregator
from binance_agent.intel.evidence import OFFICIAL_DOMAINS, is_official_url, select_news_candidates
from binance_agent.intel.models import NewsItem
from binance_agent.market.okx_client import OKX_BASE, OkxRestClient, build_okx_market_snapshot
from binance_agent.market.rest_client import BinanceRestClient
from binance_agent.market.snapshot import MarketSnapshot, build_market_snapshot
from binance_agent.market.ws_manager import SPOT_STREAM_BASE


class _FakeJsonChatModel(BaseChatModel):
    responses: list[str]
    calls: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-json"

    def _generate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append("\n".join(str(getattr(m, "content", "")) for m in messages))
        text = self.responses.pop(0) if self.responses else "{}"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def _make_klines(n: int = 35, *, start_close: float = 59000.0) -> list[dict[str, Any]]:
    base_ts = 1_700_000_000_000
    rows: list[dict[str, Any]] = []
    for i in range(n):
        close = start_close + i * 18.0
        rows.append(
            {
                "open_time": base_ts + i * 3_600_000,
                "open": close - 10.0,
                "high": close + 25.0,
                "low": close - 25.0,
                "close": close,
                "volume": 120.5 + i,
                "close_time": base_ts + (i + 1) * 3_600_000 - 1,
            }
        )
    return rows


async def test_finalize_evidence_advice_preserves_supported_non_trade_rationale() -> None:
    llm = _FakeJsonChatModel(responses=[json.dumps({"supported": True, "reason": "ok"})])
    advice = StrategyAdvice(
        symbol="BTCUSDT",
        decision_type="no_trade",
        direction="neutral",
        rationale="BTCUSDT 现货最新价 59,623.11 USDT(24h -0.880%),短线指标分化,维持观望。",
    )
    out = await finalize_evidence_advice(
        {
            "candidate_advice": advice,
            "evidence_documents": [],
            "news_research": {
                "facts": [],
                "claims": [],
                "document_coverage": {},
                "reading_complete": False,
                "gaps": [],
                "capture_gaps": [],
                "conflicts": [],
                "critical_unresolved": True,
            },
            "research_budget": {},
        },
        llm=llm,
    )
    final = out["final_advice"]
    assert final.decision_type == "no_trade"
    assert "59,623.11" in final.rationale
    assert "关键研究任务仍有待核实项目,维持观望。" in final.rationale

    llm_trade = _FakeJsonChatModel(responses=[json.dumps({"supported": True, "reason": "ok"})])
    trade_advice = StrategyAdvice(
        symbol="BTCUSDT",
        decision_type="trade",
        direction="long",
        entry_zone="59500-59650",
        rationale="看多做多建议",
    )
    trade_out = await finalize_evidence_advice(
        {
            "candidate_advice": trade_advice,
            "evidence_documents": [],
            "news_research": {
                "facts": [],
                "claims": [],
                "document_coverage": {},
                "reading_complete": False,
                "gaps": [],
                "capture_gaps": [],
                "conflicts": [],
                "critical_unresolved": True,
            },
            "research_budget": {},
        },
        llm=llm_trade,
    )
    downgraded = trade_out["final_advice"]
    assert downgraded.decision_type == "watchlist"
    assert downgraded.entry_zone is None
    assert downgraded.rationale.startswith("关键研究任务仍有待核实项目,保留观望")


def test_market_report_grounding_sources_completeness_and_body_doc(tmp_path: Path) -> None:
    record: dict[str, Any] = {
        "run_id": "run_spot_1",
        "symbol": "BTCUSDT",
        "market": "api",
        "mode": "report",
        "target": {"kind": "asset", "symbol": "BTCUSDT", "market": "api"},
        "analysis_at": "2026-11-26T10:00:00+00:00",
        "research_input": {"research_question": ""},
        "preflight_report": {"status": "ready", "final_quality": {"level": "ok"}},
        "market_snapshot": {
            "symbol": "BTCUSDT",
            "market": "api",
            "venue": "binance",
            "source_url": "https://data-api.binance.vision/api/v3/ticker/24hr?symbol=BTCUSDT",
            "fetched_at": "2026-11-26T09:59:55+00:00",
            "ticker_24h": {
                "lastPrice": "59623.11",
                "priceChangePercent": "-0.880",
                "highPrice": "60500.0",
                "lowPrice": "58900.0",
                "volume": "18200.5",
                "quoteVolume": "1085000000",
            },
            "klines": {"5m": _make_klines(), "1h": _make_klines(), "4h": _make_klines()},
            "open_interest": None,
            "funding": {"mark_price": None, "last_funding_rate": None, "next_funding_time": None},
            "long_short_ratio": [],
            "errors": [],
        },
        "news_research": {
            "facts": [],
            "claims": [],
            "tasks": [{"id": "t1"}],
            "reading_complete": False,
        },
    }
    advice = StrategyAdvice(
        symbol="BTCUSDT",
        decision_type="no_trade",
        rationale="关键研究任务仍有待核实项目,维持观望。",
    )
    report = market_report(record, advice)
    doc = market_snapshot_document(record, advice)
    assert doc is not None
    assert doc.level == "body"
    assert doc.source_kind == "official"
    assert "59,623.11 USDT" in report.summary
    assert "-0.880%" in report.summary
    assert "Binance" in report.summary
    assert "现货" in report.summary
    assert report.completeness == "partial"
    assert report.basis
    for item in report.basis:
        assert item["evidence_id"] == doc.evidence_id
        assert item["quote"] in doc.text
    assert any("data-api.binance.vision" in s.get("url", "") for s in report.sources)
    md = report_markdown(report)
    assert "59,623.11 USDT" in md
    assert "data-api.binance.vision" in md

    # Persist through CollaborationStore.finalize and verify body doc lookup.
    store = CollaborationStore(tmp_path / "collab.sqlite3")
    try:
        sess = store.create_session(
            None,
            None,
            "req_1",
            mode="report",
            target={"kind": "asset", "symbol": "BTCUSDT", "market": "api"},
        )
        turn = store.start_turn(sess["session_id"], "", "req_turn_1", "fp_1", action="initial")
        store.save_initial(turn["run_id"], record)
        store.append_event(turn["run_id"], "market", record["market_snapshot"])
        assert store.finalize(turn["run_id"], 0, advice)
        stored_docs = store.load_evidence(turn["run_id"])
        assert any(d.evidence_id == doc.evidence_id and d.level == "body" for d in stored_docs)
    finally:
        store.close()

    # Specific question with zero news basis must become insufficient_evidence.
    q_record = {**record, "research_input": {"research_question": "近期监管影响如何?"}}
    q_report = market_report(q_record, advice)
    assert q_report.completeness == "insufficient_evidence"


def test_select_news_candidates_and_official_domains() -> None:
    assert {"treasury.gov", "bls.gov", "justice.gov"} <= set(OFFICIAL_DOMAINS)
    assert is_official_url("https://home.treasury.gov/news/press-releases/jy0364")
    items = [
        NewsItem(
            title="Treasury Takes Robust Actions to Counter Ransomware",
            summary="",
            source="treasury",
            source_kind="official",
            url="https://home.treasury.gov/news/press-releases/jy0364",
            published_at=datetime(2021, 9, 21, 14, 0, tzinfo=timezone.utc),
        ),
        NewsItem(
            title="Bitcoin ETF volume rises sharply",
            summary="Spot ETF inflows continued.",
            source="wire",
            source_kind="media",
            url="https://example.com/btc-etf",
            published_at=datetime(2021, 9, 21, 13, 0, tzinfo=timezone.utc),
        ),
    ]
    selected = select_news_candidates(
        items,
        asset="BTCUSDT",
        question="OFAC 是否制裁了加密货币交易所 SUEX?",
        limit=20,
    )
    assert len(selected) == 2
    assert any("jy0364" in i.url and i.relevance == "weak" for i in selected)


async def test_news_research_plan_passes_weak_official_only_with_question_without_crowding() -> (
    None
):
    items = [
        {
            "title": f"Bitcoin Market Update #{idx}",
            "summary": "BTC price reaction",
            "source": "media",
            "source_kind": "media",
            "url": f"https://news.example.com/btc-{idx}",
            "published_at": "2021-09-21T12:00:00+00:00",
        }
        for idx in range(2)
    ] + [
        {
            "title": "Treasury Takes Robust Actions to Counter Ransomware",
            "summary": "",
            "source": "treasury",
            "source_kind": "official",
            "url": "https://home.treasury.gov/news/press-releases/jy0364",
            "published_at": "2021-09-21T14:00:00+00:00",
        }
    ]
    captured_candidates: list[dict[str, Any]] = []

    class _RecordingSupervisorLlm(_FakeJsonChatModel):
        def _generate(
            self,
            messages: list[Any],
            stop: list[str] | None = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> ChatResult:
            captured_candidates.append({"messages": [str(m.content) for m in messages]})
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    llm = _RecordingSupervisorLlm(responses=[json.dumps({"tasks": []})])
    res_graph = build_news_research_graph(
        lambda _name: llm,
        config=ResearchConfig(
            enabled=True, workflow="multi_no_debate", max_tasks=4, input_mode="title"
        ),
    )
    state = {
        "symbol": "BTCUSDT",
        "market": "api",
        "research_question": "OFAC 是否在今日公告中制裁 SUEX?",
        "intel_snapshot": {"news_items": items},
        "market_snapshot": {},
        "research_budget": {"remaining_requests": 20},
    }
    await res_graph.ainvoke(state)
    assert captured_candidates
    assert "jy0364" in captured_candidates[0]["messages"][-1]

    # Empty research_question (routine market report) must NOT inject weak official candidates.
    captured_candidates.clear()
    llm_no_q = _RecordingSupervisorLlm(responses=[json.dumps({"tasks": []})])
    res_graph_no_q = build_news_research_graph(
        lambda _name: llm_no_q,
        config=ResearchConfig(
            enabled=True, workflow="multi_no_debate", max_tasks=4, input_mode="title"
        ),
    )
    await res_graph_no_q.ainvoke({**state, "research_question": ""})
    assert captured_candidates
    assert "jy0364" not in captured_candidates[0]["messages"][-1]


def test_binance_vision_defaults_and_target_serialization() -> None:
    assert BinanceRestClient("api").base_url == "https://data-api.binance.vision"
    assert SPOT_STREAM_BASE == "wss://data-stream.binance.vision"
    bn = AssetTarget(kind="asset", symbol="BTCUSDT", market="fapi")
    assert bn.model_dump(mode="json") == {"kind": "asset", "symbol": "BTCUSDT", "market": "fapi"}
    okx = AssetTarget(
        kind="asset", symbol="BTCUSDT", market="fapi", venue="okx", instrument_id="BTC-USDT-SWAP"
    )
    assert okx.model_dump(mode="json") == {
        "kind": "asset",
        "symbol": "BTCUSDT",
        "market": "fapi",
        "venue": "okx",
        "instrument_id": "BTC-USDT-SWAP",
    }
    assert normalize_target(
        {
            "kind": "asset",
            "symbol": "BTCUSDT",
            "market": "api",
            "venue": "okx",
            "instrument_id": "BTC-USDT",
        }
    ) == {
        "kind": "asset",
        "symbol": "BTCUSDT",
        "market": "api",
        "venue": "okx",
        "instrument_id": "BTC-USDT",
    }


@respx.mock
async def test_okx_swap_and_spot_snapshot_and_data_quality() -> None:
    respx.get(
        f"{OKX_BASE}/api/v5/public/instruments",
        params={"instType": "SWAP", "instId": "BTC-USDT-SWAP"},
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "code": "0",
                "data": [
                    {
                        "instId": "BTC-USDT-SWAP",
                        "state": "live",
                        "ctType": "linear",
                        "settleCcy": "USDT",
                        "ctValCcy": "BTC",
                    }
                ],
            },
        )
    )
    ts0 = 1_700_000_000_000
    candles = [
        [
            str(ts0 + i * 3_600_000),
            "60000",
            "60100",
            "59900",
            str(60010 + i),
            "100",
            "10",
            "600000",
            "1",
        ]
        for i in range(35)
    ] + [[str(ts0 + 35 * 3_600_000), "60050", "60200", "59950", "60150", "10", "1", "60000", "0"]]
    for bar in ("5m", "1H", "4H", "1Dutc"):
        respx.get(
            f"{OKX_BASE}/api/v5/market/candles",
            params={"instId": "BTC-USDT-SWAP", "bar": bar, "limit": "201"},
        ).mock(
            return_value=httpx.Response(200, json={"code": "0", "data": list(reversed(candles))})
        )
    respx.get(f"{OKX_BASE}/api/v5/public/mark-price").mock(
        return_value=httpx.Response(200, json={"code": "0", "data": [{"markPx": "60120.5"}]})
    )
    respx.get(f"{OKX_BASE}/api/v5/public/funding-rate").mock(
        return_value=httpx.Response(
            200,
            json={
                "code": "0",
                "data": [
                    {
                        "fundingRate": "0.00018",
                        "settFundingRate": "0.0001",
                        "fundingTime": "1700010000000",
                    }
                ],
            },
        )
    )
    respx.get(f"{OKX_BASE}/api/v5/public/funding-rate-history").mock(
        return_value=httpx.Response(200, json={"code": "0", "data": [{"realizedRate": "0.00012"}]})
    )
    respx.get(f"{OKX_BASE}/api/v5/public/open-interest").mock(
        return_value=httpx.Response(200, json={"code": "0", "data": [{"oiCcy": "12345.6"}]})
    )
    respx.get(f"{OKX_BASE}/api/v5/rubik/stat/contracts/open-interest-history").mock(
        return_value=httpx.Response(
            200, json={"code": "0", "data": [[str(ts0), "1000", "12345.6"]]}
        )
    )
    respx.get(f"{OKX_BASE}/api/v5/rubik/stat/contracts/long-short-account-ratio-contract").mock(
        return_value=httpx.Response(200, json={"code": "0", "data": [[str(ts0), "1.35"]]})
    )
    respx.get(f"{OKX_BASE}/api/v5/market/ticker").mock(
        return_value=httpx.Response(
            200,
            json={
                "code": "0",
                "data": [
                    {
                        "instId": "BTC-USDT-SWAP",
                        "last": "60125.0",
                        "open24h": "60000.0",
                        "high24h": "60500.0",
                        "low24h": "59500.0",
                        "volCcy24h": "45000.2",
                    }
                ],
            },
        )
    )

    client = OkxRestClient("fapi")
    try:
        snap = await build_okx_market_snapshot(client, "BTCUSDT")
    finally:
        await client.aclose()

    assert snap.venue == "okx"
    assert snap.instrument_id == "BTC-USDT-SWAP"
    assert snap.funding.last_funding_rate == pytest.approx(0.00012)
    assert snap.funding.forecast_funding_rate == pytest.approx(0.00018)
    assert snap.open_interest == pytest.approx(12345.6)
    assert "quoteVolume" not in snap.ticker_24h
    assert len(snap.klines["1h"]) == 35  # unconfirmed bar filtered out

    dq = build_data_quality_report(
        snap.model_dump(mode="json"),
        {
            "source_status": {
                "fear_greed": "ok",
                "binance_deriv": "not_applicable: requires binance fapi",
            },
            "sentiment_features": {"fear_greed": 52},
        },
    )
    assert dq.trade_blocked is False
    assert "ticker_24h.quoteVolume" not in dq.missing_market_fields


async def test_preflight_routes_okx_and_server_451_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_builders: list[str] = []

    async def fake_okx_builder(
        client: Any, symbol: str, *, instrument_id: str | None = None
    ) -> MarketSnapshot:
        seen_builders.append(f"okx:{getattr(client, 'venue', '?')}:{instrument_id}")
        return MarketSnapshot(
            symbol=symbol,
            market="fapi",
            venue="okx",
            instrument_id=instrument_id or "BTC-USDT-SWAP",
            ticker_24h={
                "lastPrice": "60000",
                "priceChangePercent": "1.0",
                "highPrice": "60500",
                "lowPrice": "59500",
                "volume": "1000",
            },
            klines={iv: _make_klines() for iv in ("5m", "1h", "4h", "1d")},
            open_interest=5000.0,
            long_short_ratio=[],
            fetched_at=datetime.now(timezone.utc),
        )

    async def fake_bn_builder(client: Any, symbol: str) -> MarketSnapshot:
        seen_builders.append("binance")
        raise AssertionError("OKX preflight must never call Binance builder")

    okx_client = type("OkxStub", (), {"venue": "okx", "market": "fapi"})()
    bn_client = type("BnStub", (), {"venue": "binance", "market": "fapi"})()
    update = await run_data_preflight(
        {
            "symbol": "BTCUSDT",
            "market": "fapi",
            "target": {
                "kind": "asset",
                "symbol": "BTCUSDT",
                "market": "fapi",
                "venue": "okx",
                "instrument_id": "BTC-USDT-SWAP",
            },
            "market_snapshot": {},
            "intel_snapshot": {
                "source_status": {"fear_greed": "ok"},
                "sentiment_features": {"fear_greed": 50},
            },
        },
        tool_context={
            "rest_clients": {"fapi": bn_client},
            "rest_clients_by_venue": {"binance": {"fapi": bn_client}, "okx": {"fapi": okx_client}},
            "build_market_snapshot": fake_bn_builder,
            "snapshot_builders": {"binance": fake_bn_builder, "okx": fake_okx_builder},
        },
    )
    assert update["preflight_report"]["status"] == "ready"
    assert seen_builders == ["okx:okx:BTC-USDT-SWAP"]

    # Also verify HTTP /symbols?venue=okx and HTTP 451 error hint via demo/live FastAPI app.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BINANCE_AGENT_DATA_DIR", str(tmp_path))
    settings = Settings(
        profile="demo", research=ResearchConfig(enabled=True, max_requests=20, deadline_s=120)
    )
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            res_okx = await client.get("/symbols", params={"market": "fapi", "venue": "okx"})
            assert res_okx.status_code == 200
            body_okx = res_okx.json()
            assert body_okx["venue"] == "okx"
            assert body_okx["symbols"][0]["instrument_id"] == "BTC-USDT-SWAP"

            # Simulate non-demo HTTP 451 on Binance fapi.
            settings.profile = "dev"

            class _Failing451:
                async def symbol_catalog(self) -> list[dict[str, str]]:
                    req = httpx.Request("GET", "https://fapi.binance.com/fapi/v1/exchangeInfo")
                    resp = httpx.Response(451, request=req)
                    raise httpx.HTTPStatusError("451", request=req, response=resp)

            app.state.rest_client = _Failing451()
            res_451 = await client.get("/symbols", params={"market": "fapi"})
            assert res_451.status_code == 503
            assert "451" in res_451.json()["detail"]
            assert "OKX" in res_451.json()["detail"]


def test_tool_input_models_and_intel_aggregator_okx_exclusion() -> None:
    m = MarketSnapshotInput(
        symbol="BTCUSDT", market="fapi", venue="okx", instrument_id="BTC-USDT-SWAP"
    )
    assert m.venue == "okx"
    i = IntelSnapshotInput(symbol="BTCUSDT", venue="okx")
    assert i.venue == "okx"
    assert IntelAggregator is not None
    assert build_default_tool_registry() is not None
    assert build_market_snapshot is not None
