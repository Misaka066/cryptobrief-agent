"""Pine 导出与只读 HTTP 路由的离线测试。"""

from typing import Any
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI

from binance_agent.agents.pine import (
    _escape_pine_str,
    _parse_trade_levels,
    can_export_pine,
    report_pine_script,
)
from binance_agent.agents.reports import ReportResult
from binance_agent.agents.state import StrategyAdvice
from binance_agent.app.reports import register_report_routes
from binance_agent.llm.registry import LlmRegistry


def _report(**updates: Any) -> ReportResult:
    advice = StrategyAdvice(
        symbol="BTCUSDT",
        direction="long",
        entry_zone="100 ~ 110",
        stop_loss="90",
        targets=["140", "120 ~ 130"],
    ).model_copy(update=updates)
    return ReportResult(
        kind="market",
        title="条件价位",
        analysis_at="2026-11-28",
        summary="研究",
        completeness="complete",
        advice=advice,
    )


def test_long_export() -> None:
    report = _report()
    assert can_export_pine(report)
    assert _parse_trade_levels(report) == {
        "symbol": "BTCUSDT",
        "direction": "long",
        "entry": 105.0,
        "entry_low": 100.0,
        "entry_high": 110.0,
        "stop": 90.0,
        "t1": 125.0,
        "t2": 140.0,
        "risk": 15.0,
    }
    script = report_pine_script(report)
    assert script == report_pine_script(report)
    for fragment in (
        "//@version=6",
        'indicator("CryptoBrief · BTCUSDT", overlay=true',
        "entry = input.float(105.0",
        "t1 = input.float(125.0",
        "t2 = input.float(140.0",
        "if barstate.islast",
        "if entry_low != entry_high",
        'text="1R"',
        "math.max(entry, reward)",
        "table.new(position.bottom_right, 2, 8",
        '"偏多"',
        '"未提供"',
        "仅供研究参考,非投资建议",
    ):
        assert fragment in script
    for label in ("Entry", "Stop", "Target 1", "Target 2"):
        assert f'"{label}", style=label.style_label_left' in script
    assert script.count("line.new(") == 4
    assert script.count("box.new(") == 3
    assert "strategy(" not in script and "strategy." not in script


def test_short_export() -> None:
    report = _report(direction="short", entry_zone="100", stop_loss="110", targets=["80"])
    assert can_export_pine(report)
    levels = _parse_trade_levels(report)
    assert levels is not None
    assert (levels["entry"], levels["t1"], levels["t2"], levels["risk"]) == (100, 80, None, 10)
    script = report_pine_script(report)
    assert "t2 = input.float(0.0" in script
    assert '"偏空"' in script
    assert "    if t2 > 0\n        line.new" in script
    assert "reward = t2 > 0 ? t2 : t1" in script


def test_short_targets_sorted_and_filtered() -> None:
    levels = _parse_trade_levels(
        _report(direction="short", entry_zone="100", stop_loss="110", targets=["70", "120", "90"])
    )
    assert levels is not None
    assert (levels["t1"], levels["t2"]) == (90, 70)


@pytest.mark.parametrize(
    "updates",
    [
        {"decision_type": "no_trade"},
        {"decision_type": "watchlist"},
        {"direction": "neutral"},
        {"entry_zone": None},
        {"stop_loss": None},
        {"stop_loss": "未知"},
        {"stop_loss": "105"},
        {"stop_loss": "120"},
        {"targets": []},
        {"targets": ["未知"]},
        {"targets": ["90", "105"]},
        {"direction": "short", "stop_loss": "90"},
        {"direction": "short", "stop_loss": "120", "targets": ["110"]},
    ],
)
def test_reject_invalid_advice(updates: dict[str, Any]) -> None:
    report = _report(**updates)
    assert not can_export_pine(report)
    with pytest.raises(ValueError, match="当前研报不包含可导出的条件性交易价位"):
        report_pine_script(report)


@pytest.mark.parametrize("updates", [{"kind": "topic"}, {"synthetic": True}, {"advice": None}])
def test_reject_non_market_report(updates: dict[str, Any]) -> None:
    report = _report().model_copy(update=updates)
    assert not can_export_pine(report)
    with pytest.raises(ValueError):
        report_pine_script(report)


def test_escape_external_strings() -> None:
    raw = 'A"B\\C\nD\tE\x00\u202e'
    assert _escape_pine_str(raw) == "A'B/C D E"
    for limit in (0, 1, 2, 3, 8, 80):
        assert len(_escape_pine_str("x" * 100, limit)) <= limit
    assert _escape_pine_str("x" * 100).endswith("...")
    report = _report(symbol=raw, invalidation=raw).model_copy(update={"analysis_at": raw})
    script = report_pine_script(report)
    assert script.count("A'B/C D E") == 4
    assert raw not in script
    assert "\\" not in script


@pytest.mark.parametrize("exportable", [True, False])
async def test_pine_route_without_llm(monkeypatch: pytest.MonkeyPatch, exportable: bool) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("导出不能构造或调用 LLM")

    monkeypatch.setattr(LlmRegistry, "for_agent", forbidden)
    monkeypatch.setattr(LlmRegistry, "_model", forbidden)
    report = _report(decision_type="trade" if exportable else "watchlist")
    record = {"status": "completed", "report": report.model_dump(mode="json")}
    store = Mock(spec=["get"])
    store.get.return_value = record
    app = FastAPI()
    app.state.run_store = store
    register_report_routes(app)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/runs/saved/report.pine")
    store.get.assert_called_once_with("saved")
    assert response.status_code == (200 if exportable else 409)
    if exportable:
        assert response.text == report_pine_script(report)
        assert response.headers["content-type"] == "text/plain; charset=utf-8"
    else:
        assert response.json()["detail"] == "当前研报不包含可导出的条件性交易价位"
