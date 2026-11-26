from __future__ import annotations

import json
from datetime import date
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from binance_agent.agents import topic
from binance_agent.agents.reports import _clean_user_facing_text, market_report, report_markdown
from binance_agent.infra.settings import ResearchConfig
from binance_agent.intel.body_filter import screen_official_body_relevance
from binance_agent.intel.evidence import evidence_document, validate_fact_citation
from binance_agent.intel.models import EvidenceDocument, FactCard

_ANALYSIS_AT = "2026-11-25T18:42:23+00:00"
_RECENT_QUESTION = (
    "SEC 11 月 25 日的公告说 12 月 3 日会讨论美国上市公司股份代币化。"
    "谁主持、安排了什么议题？这份公告是否表明相关政策已经通过或生效？"  # noqa: RUF001
)
_SEC_ITEM = {
    "title": "SEC Investor Advisory Committee to Host Dec. 3 Virtual Meeting",
    "source": "SEC",
    "url": "https://www.sec.gov/newsroom/press-releases/2026-118-sec-investor-advisory-committee-host-dec-3-virtual-meeting",
    "published_at": "2026-11-25T00:00:00+00:00",
}


@pytest.mark.parametrize(
    ("question", "planned_day", "days", "item_on_call", "fallback"),
    [
        (
            _RECENT_QUESTION,
            "2025-11-25",
            ["2025-11-25", "2026-11-25"],
            2,
            "anchored_to_analysis_year",
        ),
        (
            _RECENT_QUESTION,
            "2025-11-25",
            ["2025-11-25", "2026-11-25", None],
            3,
            "widened_after_empty",
        ),
        (
            _RECENT_QUESTION,
            "2026-11-25",
            ["2026-11-25", None],
            2,
            "widened_after_empty",
        ),
        (
            "2021 年 9 月 21 日美国财政部发布了哪一则公告?",
            "2021-09-21",
            ["2021-09-21"],
            None,
            None,
        ),
    ],
)
async def test_topic_discovery_date_fallback(
    monkeypatch: pytest.MonkeyPatch,
    question: str,
    planned_day: str,
    days: list[str | None],
    item_on_call: int | None,
    fallback: str | None,
) -> None:
    query = "official announcement"
    model = FakeListChatModel(
        responses=[
            json.dumps(
                {
                    "queries": [query],
                    "time_scope": "明确日期",
                    "start_date": planned_day,
                    "end_date": planned_day,
                }
            )
        ]
    )
    date_calls: list[dict[str, date]] = []
    canonical_calls: list[dict[str, str]] = []

    async def gather(symbol: str | None, *, research_question: str, **dates: date) -> dict:
        assert symbol is None
        assert research_question == query
        date_calls.append(dates)
        return {"news_items": [_SEC_ITEM] if len(date_calls) == item_on_call else []}

    call_tool = topic._call_tool

    async def capture_tool_call(name: str, task_id: str, operation: Any, **kwargs: Any) -> Any:
        canonical_calls.append(kwargs["canonical_args"])
        return await call_tool(name, task_id, operation, **kwargs)

    monkeypatch.setattr(topic, "_call_tool", capture_tool_call)
    graph = topic.build_topic_graph(
        lambda _: model,
        config=ResearchConfig(),
        runtime_config_for=lambda _: {},
        gather=gather,
    )
    result = await graph.ainvoke(
        {
            "research_question": question,
            "target": {"kind": "independent"},
            "analysis_at": _ANALYSIS_AT,
        },
        interrupt_after=["topic_discovery"],
    )

    expected_dates = [{"start_date": day, "end_date": day} if day else {} for day in days]
    assert date_calls == [
        {key: date.fromisoformat(value) for key, value in dates.items()} for dates in expected_dates
    ]
    assert canonical_calls == [{"symbol": "", "query": query, **dates} for dates in expected_dates]
    assert result["intel_snapshot"]["news_items"] == ([_SEC_ITEM] if item_on_call else [])
    discovery = result["discovery"]
    if fallback is None:
        assert "date_fallback" not in discovery
    else:
        assert discovery["date_fallback"] == fallback
    for key in ("start_date", "end_date"):
        if days[-1] is None:
            assert key not in discovery
        else:
            assert discovery[key] == days[-1]


@pytest.mark.parametrize(
    ("target", "reference", "expected"),
    [
        ("2025-12-01", "2026-11-25", "2025-12-01"),
        ("2024-02-29", "2026-02-28", "2026-02-28"),
        ("2020-02-29", "2025-02-27", "2024-02-29"),
    ],
)
def test_anchor_date_to_analysis(target: str, reference: str, expected: str) -> None:
    assert topic._anchor_date_to_analysis(
        date.fromisoformat(target), date.fromisoformat(reference)
    ) == date.fromisoformat(expected)


def test_report_polishes_user_facing_text() -> None:
    url = "https://example.test/2026-11-25?market=api&state=unresolved"
    summary = (
        "BTCUSDT（Binance 现货，market=api 标为现货）报 59,623.11 USDT，24 小时涨跌幅 -0.880%。"  # noqa: RUF001
        f" 引用 valid 21、invalid 0。 状态为 unresolved，详见 {url}"  # noqa: RUF001
    )
    report = market_report(
        {"symbol": "BTCUSDT", "mode": "report"},
        {
            "rationale": summary,
            "no_trade_reason": "公开资料状态为 unresolved",
            "reentry_conditions": ["复核资料 (critical_unresolved)"],
            "risk_warnings": ["funding 分析师无数据源", "资金面仍有待核实事项，market=fapi。"],  # noqa: RUF001
        },
    )
    assert report.summary == _clean_user_facing_text(summary)
    markdown = report_markdown(report)
    for text in (
        report.summary,
        *report.recommendations,
        *report.conditions,
        *report.risks,
        markdown,
    ):
        for token in (
            "unresolved",
            "valid 21",
            "invalid 0",
            "market=api",
            "market=fapi",
            "funding 分析师无数据源",
        ):
            assert token not in text.replace(url, "")
    assert "引用核验通过" in report.summary
    assert "59,623.11 USDT" in report.summary
    assert "-0.880%" in report.summary
    assert url in report.summary
    assert report.conditions == ["复核资料 （存在关键待核实事项）"]  # noqa: RUF001
    assert report.recommendations == ["公开资料仍有待核实事项"]
    assert report.risks[0] == "现货无衍生品资金面数据"


def test_report_polish_preserves_failed_citation_count() -> None:
    assert _clean_user_facing_text("valid 21/ invalid 2") == (
        "21 条引用核验通过，2 条未通过"  # noqa: RUF001
    )


@pytest.mark.parametrize(
    ("release", "headline", "day", "opening"),
    [
        (
            "9279-26",
            "Chairman Selig Announces Inaugural CFTC Innovation Advisory Committee Meeting on August 20 in Washington",
            "August 10, 2026",
            "WASHINGTON — Chairman Michael S. Selig, sponsor of the Innovation Advisory Committee, "
            "today announced the IAC will host its inaugural meeting at 1 p.m. EST on Aug. 20, in Washington.",
        ),
        (
            "9281-26",
            "CFTC Exercises Emergency Authority to Ensure Market Stability",
            "August 11, 2026",
            "WASHINGTON — The Commodity Futures Trading Commission today exercised its emergency authority "
            "in response to KalshiEX, LLC’s notification of a market emergency and ordered the exchange to "  # noqa: RUF001
            "continue to operate in accordance with the Commodity Exchange Act’s Core Principles.",  # noqa: RUF001
        ),
    ],
)
def test_cftc_opening_quote_skips_release_metadata(
    release: str, headline: str, day: str, opening: str
) -> None:
    header = f"Release Number {release}"
    doc = EvidenceDocument(
        evidence_id=release,
        title=headline,
        level="body",
        text=f"{header}\n{headline}\n{day}\n{opening}\nA second paragraph follows.",
    )
    decision = screen_official_body_relevance(
        question="CFTC 对 Goliath 作了什么处置?", symbol="", document=doc
    )
    assert not decision.relevant
    assert decision.quote != header
    assert decision.quote == opening
    assert decision.quote in doc.text
    fact = FactCard(
        fact_id="irrelevant",
        statement=decision.statement,
        evidence_id=doc.evidence_id,
        quote=decision.quote,
    )
    assert validate_fact_citation(fact, {doc.evidence_id: doc})["citation_valid"]


def test_substantive_opening_within_extended_window() -> None:
    opening = "The agency issued its full statement today."
    doc = EvidenceDocument(
        evidence_id="extended",
        level="body",
        text=f"FOR IMMEDIATE RELEASE\n{'x' * 1500}\n{opening}",
    )
    decision = screen_official_body_relevance(question="", symbol="", document=doc)
    assert decision.quote == opening


async def test_topic_conclude_preserves_verified_facts_when_final_verifier_rejects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sec_url = "https://www.sec.gov/newsroom/press-releases/2026-118-sec-investor-advisory-committee-host-dec-3-virtual-meeting"
    sec_text = (
        "The Securities and Exchange Commission's Investor Advisory Committee will hold a virtual public "
        "meeting on Dec. 3, at 9:30 a.m. ET to discuss tokenized securities."
    )
    doc = evidence_document(
        url=sec_url,
        title="SEC Investor Advisory Committee to Host Dec. 3 Virtual Meeting",
        source="SEC",
        source_kind="official",
        text=sec_text,
        level="body",
    )

    async def fake_research(state: dict[str, Any]) -> dict[str, Any]:
        return {
            "news_research": {
                "tasks": [{"task_id": "t1", "status": "unresolved"}],
                "facts": [
                    {
                        "fact_id": "f1",
                        "statement": "SEC 投资者咨询委员会将于 12 月 3 日讨论代币化证券。",
                        "evidence_id": doc.evidence_id,
                        "quote": sec_text,
                        "scope": ["虚拟公开会议"],
                        "uncertainty": [],
                        "support": "model_supported",
                        "source_kind": "official",
                    }
                ],
                "documents": [
                    {k: v for k, v in doc.model_dump(mode="json").items() if k != "text"}
                ],
                "document_coverage": [{"evidence_id": doc.evidence_id, "complete": True}],
                "gaps": [],
                "conflicts": [],
                "reading_complete": True,
                "critical_unresolved": False,
            },
            "evidence_documents": [doc.model_dump(mode="json")],
        }

    monkeypatch.setattr(topic, "build_news_research_graph", lambda *_, **__: fake_research)
    model = FakeListChatModel(
        responses=[
            json.dumps(
                {
                    "queries": ["SEC Dec 3 tokenized securities"],
                    "time_scope": "2026-11-25",
                    "start_date": "2026-11-25",
                    "end_date": "2026-11-25",
                }
            ),
            json.dumps(
                {
                    "summary": "尚未通过生效的过度表述",
                    "recommendations": [],
                    "conditions": [],
                    "risks": [],
                    "gaps": [],
                }
            ),
            json.dumps({"supported": False, "reason": "overstated negation"}),
        ]
    )

    async def gather(_symbol: str | None, **_: Any) -> dict[str, Any]:
        return {"news_items": [_SEC_ITEM], "source_status": {"sec_rss": "ok"}}

    graph = topic.build_topic_graph(
        lambda _: model,
        config=ResearchConfig(enabled=True, max_rounds=1),
        runtime_config_for=lambda _: {"max_retries": 0},
        gather=gather,
    )
    out = await graph.ainvoke(
        {
            "mode": "topic",
            "title": "SEC 11 月 25 日公告",
            "target": {"kind": "independent"},
            "analysis_at": "2026-11-25T18:42:23Z",
            "research_question": "SEC 11 月 25 日公告说了什么?",
            "runtime_events": [],
            "tool_events": [],
            "analyst_reports": [],
            "debate_turns": [],
            "planner_steps": [],
            "debate_round": 0,
            "max_debate_rounds": 1,
            "input_revision": 0,
        }
    )
    rep = out["final_report"]
    assert rep["completeness"] == "insufficient_evidence"
    assert "SEC 投资者咨询委员会将于 12 月 3 日讨论代币化证券" in rep["summary"]
    assert "专题综合说明未通过最终核验" in rep["summary"]
    assert "专题结论尚未通过最终证据核验" in rep["gaps"]
