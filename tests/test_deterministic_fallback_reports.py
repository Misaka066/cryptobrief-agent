from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from binance_agent.agents.reports import market_report, market_snapshot_document
from binance_agent.agents.state import StrategyAdvice
from binance_agent.app.collaboration_store import CollaborationStore
from binance_agent.intel.evidence import (
    evidence_document,
    validate_fact_citation,
)
from binance_agent.intel.models import EvidenceDocument, FactCard
from binance_agent.market.okx_client import OKX_BASE, OkxRestClient, build_okx_market_snapshot
from binance_agent.market.rest_client import FAPI_BASE, BinanceRestClient
from binance_agent.market.snapshot import MarketSnapshot, build_market_snapshot

_INST = "BTC-USDT-SWAP"
_HEADLINE = "OKX BTC-USDT-SWAP(永续合约)快照价 60,025.00 USDT,24 小时涨跌 +0.042%"
_FACT = "公告确认交易所须在新规生效前登记。"
_SCREENED = "已读官方正文(相邻公告),正文未涉及当前问句关注的加密活动。"
_OBSERVATIONS = [
    "补齐缺失公告后重新评估",
    "技术面多周期信号趋于一致后重新评估",
    "观察 1h 收盘是否站稳 63500 后重新评估",
    "价格站稳 63500 后重新评估是否做多",
]
_ORDER_CONDITIONS = [
    "63154-62800 可入场",
    "反弹至 63154-63500 做空",
    "跌至 62800 分批买入",
    "突破 64000 卖出",
]


def _record(snapshot: MarketSnapshot) -> dict[str, Any]:
    return {
        "mode": "report",
        "symbol": snapshot.symbol,
        "market": snapshot.market,
        "target": {
            "kind": "asset",
            "symbol": snapshot.symbol,
            "market": snapshot.market,
            "venue": snapshot.venue,
            "instrument_id": snapshot.instrument_id,
        },
        "market_snapshot": snapshot.model_dump(mode="json"),
        "research_input": {"research_question": "公告涉及交易所登记吗?资金面如何?"},
    }


async def _okx_snapshot(*, funding_failure: bool = False) -> MarketSnapshot:
    rows_by_endpoint = {
        "instruments": [{"instId": _INST, "ctValCcy": "BTC", "settleCcy": "USDT"}],
        "ticker": [
            {
                "last": "60025",
                "open24h": "60000",
                "high24h": "60500",
                "low24h": "59500",
                "volCcy24h": "32500",
            }
        ],
        "mark-price": [{"markPx": "60024.75"}],
        "funding-rate": [{"fundingRate": "0.00018", "fundingTime": "1700010000000"}],
        "funding-rate-history": [{"realizedRate": "0.00012"}],
        "open-interest": [{"oiCcy": "12345.6"}],
        "open-interest-history": [["1700000000000", "1000", "12345.6"]],
        "long-short-account-ratio-contract": [["1700000000000", "1.35"]],
    }

    def respond(request: httpx.Request) -> httpx.Response:
        endpoint = request.url.path.rsplit("/", 1)[-1]
        if endpoint == "candles":
            bar = request.url.params["bar"]
            candles = []
            for index in range(35):
                close, step = {
                    "1Dutc": (59000 + index**2, 86_400_000),
                    "4H": (61000 - index**2, 14_400_000),
                    "1H": (60000 + index % 2 * 10, 3_600_000),
                    "5m": (60025, 300_000),
                }[bar]
                candles.append(
                    [
                        1700000000000 + index * step,
                        close,
                        close + 20,
                        close - 20,
                        close,
                        100,
                        10,
                        600000,
                        1,
                    ]
                )
            return httpx.Response(200, json={"code": "0", "data": list(reversed(candles))})
        if endpoint == "funding-rate" and funding_failure:
            return httpx.Response(200, json={"code": "1", "msg": "not available"})
        return httpx.Response(200, json={"code": "0", "data": rows_by_endpoint[endpoint]})

    with respx.mock as router:
        route = router.get(url__regex=rf"^{re.escape(OKX_BASE)}/api/v5/").mock(side_effect=respond)
        client = OkxRestClient()
        try:
            snapshot = await build_okx_market_snapshot(client, "BTCUSDT", instrument_id=_INST)
        finally:
            await client.aclose()
        requested_urls = {str(call.request.url) for call in route.calls}
    assert set(snapshot.source_urls.values()) <= requested_urls
    return snapshot


@pytest.fixture
async def okx_snapshot() -> MarketSnapshot:
    return await _okx_snapshot()


def _news_evidence() -> tuple[list[EvidenceDocument], dict[str, Any]]:
    documents = [
        evidence_document(
            url=f"https://example.invalid/official/{index}",
            title=title,
            source="监管机构",
            source_kind="official",
            text=quote,
            level="body",
        )
        for index, (title, quote) in enumerate(
            [
                ("交易所登记公告", "Exchanges must register before the effective date."),
                ("相邻公告", "The notice concerns property registration."),
            ]
        )
    ]
    return documents, {
        "documents": [doc.model_dump(mode="json") for doc in documents],
        "facts": [
            FactCard(
                fact_id=f"news-{doc.evidence_id}",
                statement=statement,
                evidence_id=doc.evidence_id,
                quote=doc.text,
                support="supported",
            ).model_dump(mode="json")
            for doc, statement in zip(documents, (_FACT, _SCREENED), strict=True)
        ]
        + [{"support": "unresolved", "statement": "未经核验的消息"}],
        "reading_complete": False,
    }


@pytest.mark.parametrize("trigger", ["unsupported", "unresolved", "stored_gate", "explicit_gate"])
def test_fallback_synthesizes_market_and_verified_news(okx_snapshot: MarketSnapshot, trigger: str):
    record = _record(okx_snapshot)
    _, research = _news_evidence()
    record["news_research"] = research
    if trigger == "stored_gate":
        research["final_verification"] = {"publication_status": "deterministic_gate"}
    original_rationale = {
        "unsupported": "最终新闻解释未获证据支持,保留观望。未经核验的消息",
        "unresolved": "关键研究任务仍有待核实项目,保留观望。未经核验的消息",
    }.get(trigger, "未经核验的消息")
    advice = StrategyAdvice(
        symbol="BTCUSDT",
        decision_type="watchlist",
        rationale=original_rationale,
        evidence_gaps=["待复核公告生效日期"],
        reentry_conditions=[*_ORDER_CONDITIONS, *_OBSERVATIONS],
    )
    report = market_report(record, advice, deterministic_gate=trigger == "explicit_gate")
    headline, technicals, funding, news, boundary = report.summary.split("\n\n")
    assert headline.startswith(_HEADLINE)
    assert "1d EMA12 高于 EMA26" in technicals
    assert "4h EMA12 低于 EMA26" in technicals
    assert "5m EMA12 等于 EMA26" in technicals
    assert re.search(r"1d RSI14 [\d.]+\(偏强\)", technicals)
    assert re.search(r"4h RSI14 [\d.]+\(偏弱\)", technicals)
    assert re.search(r"1h RSI14 [\d.]+\(中性\)", technicals)
    assert "1d MACD 柱为正" in technicals
    assert "4h MACD 柱为负" in technicals
    assert "5m MACD 柱为零" in technicals
    for interval in ("1d", "4h", "1h", "5m"):
        for indicator in ("EMA12", "RSI14", "MACD 柱", "布林"):
            assert f"{interval} {indicator}" in technicals
    for metric in (
        "标记价 60,024.75 USDT",
        "已结算资金费率 0.00012",
        "预测资金费率 0.00018",
        "未平仓量 12,345.60 BTC",
        "最新多空账户比 1.35",
    ):
        assert metric in funding
    assert _FACT in news and "重点已核验公告" in news
    assert _SCREENED in news and "已读但未涉及问句对象之官方公告" in news
    assert "未经核验的消息" not in report.summary
    assert "现有已核验材料与行情快照不足以推导标的未来价格方向，维持观望。" in boundary  # noqa: RUF001
    assert "待复核公告生效日期" in boundary
    assert report.conditions == _OBSERVATIONS
    assert advice.rationale == original_rationale
    assert report.completeness == "partial"


@pytest.mark.parametrize("decision_type", ["no_trade", "watchlist"])
def test_non_trade_cleans_conditions_and_recommendations(decision_type: str):
    snapshot = MarketSnapshot(symbol="BTCUSDT", market="api", ticker_24h={"lastPrice": "63000"})
    advice = StrategyAdvice(
        symbol=snapshot.symbol,
        decision_type=decision_type,
        rationale="维持观望。",
        reentry_conditions=[*_ORDER_CONDITIONS, *_OBSERVATIONS],
        no_trade_reason="价格站上 63500 可做多",
    )
    report = market_report(_record(snapshot), advice)
    assert report.conditions == _OBSERVATIONS
    assert report.recommendations == []
    assert report.advice is not None and report.advice.reentry_conditions == _OBSERVATIONS
    assert report.advice.no_trade_reason is None
    assert advice.reentry_conditions == [*_ORDER_CONDITIONS, *_OBSERVATIONS]


@pytest.mark.parametrize(
    ("market", "venue", "label"),
    [
        ("api", "binance", "现货"),
        ("fapi", "okx", "永续合约"),
        ("fapi", "binance", "合约"),
    ],
)
def test_market_scope_is_resolved_from_target(market: str, venue: str, label: str):
    snapshot = MarketSnapshot(symbol="BTCUSDT", market=market, venue=venue)
    report = market_report(
        _record(snapshot), {"rationale": "现货/合约市场数据不足,现货/合约继续观望。"}
    )
    assert report.summary == f"{label}数据不足,{label}继续观望。"


def test_spot_fallback_explains_missing_funding_and_news():
    snapshot = MarketSnapshot(symbol="BTCUSDT", market="api", ticker_24h={"lastPrice": "63000"})
    record = _record(snapshot)
    record["news_research"] = {"capture_gaps": [{"reason": "fetch failed"}]}
    report = market_report(record, {"rationale": "最终新闻解释未获证据支持"})
    assert "当前为现货视角，无合约资金费率与持仓量输入" in report.summary  # noqa: RUF001
    assert "仍有正文抓取缺口" in report.summary
    assert "已闭合 K 线不足或无效" in report.summary
    assert report.completeness == "insufficient_evidence"


def test_okx_derivative_sources_reference_persisted_body(
    okx_snapshot: MarketSnapshot, tmp_path: Path
):
    endpoints = {
        "ticker",
        "mark_price",
        "funding_rate",
        "funding_rate_history",
        "open_interest",
        "long_short_ratio",
    }
    assert endpoints <= okx_snapshot.source_urls.keys()
    record = _record(okx_snapshot)
    news_documents, record["news_research"] = _news_evidence()
    advice = StrategyAdvice(symbol="BTCUSDT", decision_type="no_trade", rationale="维持观望。")
    document = market_snapshot_document(record, advice)
    assert document is not None
    store = CollaborationStore(tmp_path / "collab.sqlite3")
    try:
        session = store.create_session(
            None, None, "source_session", mode="report", target=record["target"]
        )
        turn = store.start_turn(session["session_id"], "", "source_turn", "fixture", "initial")
        run_id = turn["run_id"]
        store.save_initial(run_id, record)
        store.append_event(run_id, "market", record["market_snapshot"])
        store.append_event(run_id, "news_research", record["news_research"])
        store.save_evidence(run_id, news_documents)
        assert store.finalize(run_id, 0, advice)
        report = store.get(run_id)["report"]
        sources = {item["url"]: item for item in report["sources"]}
        documents = {doc.evidence_id: doc for doc in store.load_evidence(run_id)}
        stored = documents[document.evidence_id]
        for key in endpoints:
            url = okx_snapshot.source_urls[key]
            source = sources[url]
            assert source["level"] == "body" and source["evidence_id"] == stored.evidence_id
            assert url == stored.url or (url in stored.links and url in stored.text)
        assert all(source["evidence_id"] in documents for source in sources.values())
        assert {item["statement"] for item in report["basis"]} >= {_FACT, _SCREENED}
        for index, fact in enumerate(report["basis"]):
            result = validate_fact_citation(FactCard(fact_id=f"fact-{index}", **fact), documents)
            assert result["citation_valid"], result
    finally:
        store.close()


async def test_failed_okx_endpoint_is_excluded_and_settled_rate_retained():
    snapshot = await _okx_snapshot(funding_failure=True)
    assert "funding_rate" not in snapshot.source_urls
    assert "funding_rate_history" in snapshot.source_urls
    assert snapshot.funding.last_funding_rate == pytest.approx(0.00012)
    assert snapshot.funding.forecast_funding_rate is None
    report = market_report(_record(snapshot), {"rationale": "最终新闻解释未获证据支持"})
    assert "已结算资金费率 0.00012" in report.summary
    assert all("/public/funding-rate?" not in source["url"] for source in report.sources)


@respx.mock
async def test_binance_funding_source_follows_used_endpoint():
    responses = {
        "/fapi/v1/ticker/24hr": {"lastPrice": "60000"},
        "/fapi/v1/premiumIndex": {"markPrice": "59999"},
        "/fapi/v1/fundingRate": [{"fundingRate": "0.0001"}],
        "/fapi/v1/openInterest": {"openInterest": "25000"},
        "/futures/data/openInterestHist": [],
        "/futures/data/globalLongShortAccountRatio": [
            {"timestamp": 1700000000000, "longShortRatio": "1.1"}
        ],
    }
    routes = [
        respx.get(FAPI_BASE + path).respond(200, json=data) for path, data in responses.items()
    ]
    client = BinanceRestClient()
    try:
        snapshot = await build_market_snapshot(client, "BTCUSDT", intervals=())
    finally:
        await client.aclose()
    assert snapshot.source_urls == {
        key: str(routes[index].calls.last.request.url)
        for index, key in enumerate(
            ("ticker", "mark_price", "funding", "open_interest", "", "long_short_ratio")
        )
        if key
    }
    report = market_report(_record(snapshot), {"rationale": "观望"})
    assert set(snapshot.source_urls.values()) <= {source["url"] for source in report.sources}


def test_legacy_snapshot_without_source_urls():
    assert MarketSnapshot.model_validate_json('{"symbol":"BTCUSDT"}').source_urls == {}


def test_market_report_integrates_and_clears_risk_and_invalidation_fields() -> None:
    snapshot = MarketSnapshot(symbol="BTCUSDT", market="api", ticker_24h={"lastPrice": "63000"})
    advice = StrategyAdvice(
        symbol=snapshot.symbol,
        direction="long",
        decision_type="trade",
        entry_zone="62800-63000",
        stop_loss="61500",
        targets=["65500"],
        confidence=0.72,
        rationale="现货量价偏强",
        reentry_conditions=["放量突破 64000 后跟进观察"],
        invalidation="1h 收盘跌破 61500 则看多失效",
        unpaid_risks=["下周代币解锁"],
        counterparty_risk="短线追多盘较集中",
    )
    ok_report = market_report(_record(snapshot), advice)
    assert any("逻辑失效条件:1h 收盘跌破 61500" in item for item in ok_report.conditions)
    assert any("外部事件风险:下周代币解锁" in item for item in ok_report.risks)
    assert any("对手盘与拥挤风险:短线追多盘较集中" in item for item in ok_report.risks)

    fb_report = market_report(_record(snapshot), advice, deterministic_gate=True)
    assert fb_report.advice is not None
    assert fb_report.advice.invalidation is None
    assert fb_report.advice.unpaid_risks == []
    assert fb_report.advice.counterparty_risk is None
    assert not any("逻辑失效条件" in item for item in fb_report.conditions)
    assert not any("外部事件风险" in item or "对手盘" in item for item in fb_report.risks)
