"""效果闭环统计聚合 stats 的纯函数单测:命中率、平均 R、confidence 分桶。"""

from __future__ import annotations

from typing import Any

from binance_agent.eval.stats import aggregate, format_summary


def _rec(
    outcome: str, *, confidence: float, r: float | None, decision_type: str = "trade"
) -> dict[str, Any]:
    return {
        "outcome": outcome,
        "confidence": confidence,
        "r_realized": r,
        "decision_type": decision_type,
    }


def test_hit_rate_counts_only_decisive_outcomes() -> None:
    records = [
        _rec("target_hit", confidence=0.9, r=1.5),
        _rec("target_hit", confidence=0.85, r=2.0),
        _rec("stop_hit", confidence=0.7, r=-1.0),
        _rec("not_entered", confidence=0.6, r=None),
        _rec("open", confidence=0.5, r=0.3),
    ]
    stats = aggregate(records)
    overall = stats["overall"]
    assert overall["count"] == 5
    assert overall["target_hit"] == 2
    assert overall["stop_hit"] == 1
    # 命中率仅在决胜样本(止盈+止损=3)上计:2/3
    assert overall["hit_rate"] == round(2 / 3, 4)
    # 平均 R 仅统计有数值的(1.5, 2.0, -1.0, 0.3),忽略 not_entered 的 None
    assert overall["avg_r"] == round((1.5 + 2.0 - 1.0 + 0.3) / 4, 4)


def test_confidence_buckets_partition_records() -> None:
    records = [
        _rec("target_hit", confidence=0.9, r=1.5),  # [0.8,1.0]
        _rec("stop_hit", confidence=0.82, r=-1.0),  # [0.8,1.0]
        _rec("target_hit", confidence=0.5, r=1.2),  # [0.4,0.6)
    ]
    buckets = aggregate(records)["by_confidence_bucket"]
    assert set(buckets) == {"[0.8,1.0]", "[0.4,0.6)"}
    assert buckets["[0.8,1.0]"]["count"] == 2
    assert buckets["[0.8,1.0]"]["hit_rate"] == 0.5  # 1 止盈 / (1+1)
    assert buckets["[0.4,0.6)"]["count"] == 1
    assert buckets["[0.4,0.6)"]["hit_rate"] == 1.0


def test_by_decision_type_split() -> None:
    records = [
        _rec("target_hit", confidence=0.9, r=1.5, decision_type="trade"),
        _rec("not_applicable", confidence=0.2, r=None, decision_type="no_trade"),
    ]
    by_dt = aggregate(records)["by_decision_type"]
    assert set(by_dt) == {"trade", "no_trade"}
    assert by_dt["trade"]["target_hit"] == 1
    assert by_dt["no_trade"]["not_applicable"] == 1


def test_empty_records_have_null_rates() -> None:
    stats = aggregate([])
    assert stats["total"] == 0
    assert stats["overall"]["hit_rate"] is None
    assert stats["overall"]["avg_r"] is None
    assert stats["by_confidence_bucket"] == {}


def test_no_decisive_outcomes_hit_rate_none() -> None:
    records = [
        _rec("not_entered", confidence=0.5, r=None),
        _rec("open", confidence=0.6, r=0.2),
    ]
    assert aggregate(records)["overall"]["hit_rate"] is None


def test_format_summary_renders_without_error() -> None:
    records = [
        _rec("target_hit", confidence=0.9, r=1.5),
        _rec("stop_hit", confidence=0.85, r=-1.0),
    ]
    text = format_summary(aggregate(records))
    assert "命中率" in text
    assert "分桶" in text  # 有决胜样本时输出分桶行


def test_format_summary_handles_empty() -> None:
    text = format_summary(aggregate([]))
    assert "总计 0 条" in text
    assert "N/A" in text  # 无命中率时占位


def test_net_average_filters_invalid_values_and_groups_regimes() -> None:
    records = [
        {"outcome": "target_hit", "net_r_realized": 1.2, "volatility_regime": "low"},
        {"outcome": "stop_hit", "net_r_realized": -1.1, "volatility_regime": "normal"},
        {"outcome": "open", "net_r_realized": 0.5, "volatility_regime": "high"},
        *[{"net_r_realized": value} for value in (None, True, "2", float("nan"), float("inf"))],
        {"outcome": "target_hit"},
    ]
    stats = aggregate(records)
    assert stats["overall"]["net_avg_r"] == 0.2
    groups = stats["by_volatility_regime"]
    assert list(groups) == ["low", "normal", "high"]
    assert [groups[key]["net_avg_r"] for key in groups] == [1.2, -1.1, 0.5]
    assert "净平均 R +0.20" in format_summary(stats)
    assert aggregate([])["overall"]["net_avg_r"] is None
    assert aggregate([])["by_volatility_regime"] == {}


def test_loss_streak_uses_maturity_order_and_ignores_nondecisive() -> None:
    records = [
        {"outcome": "stop_hit", "created_at": "2026-01-03"},
        {
            "outcome": "target_hit",
            "resolved_at": "2026-01-02T01:00:00+01:00",
            "created_at": "2025-01-01",
        },
        {"outcome": "stop_hit", "resolved_at": "bad", "evaluation_ended_at": "2026-01-01Z"},
        {"outcome": "stop_hit"},
        {"outcome": "open", "resolved_at": "2026-01-04"},
    ]
    stats = aggregate(records)
    assert stats["loss_streak"] == {"current": 1, "max": 2}
    assert "连败: 当前 1 / 历史最大 2" in format_summary(stats)
    assert aggregate([])["loss_streak"] == {"current": 0, "max": 0}


def test_decisive_sort_is_stable_for_missing_and_equal_timestamps() -> None:
    from binance_agent.eval.stats import _sorted_decisive

    records = [
        {"outcome": "stop_hit", "resolved_at": "2026-01-01T00:00:00Z"},
        {"outcome": "target_hit", "created_at": "invalid"},
        {"outcome": "stop_hit"},
        {"outcome": "target_hit", "resolved_at": "2026-01-01T08:00:00+08:00"},
    ]
    assert _sorted_decisive(records) == [records[1], records[2], records[0], records[3]]


def test_decay_insufficient_counts_only_decisive() -> None:
    for count in (0, 9):
        stats = aggregate([{"outcome": "target_hit"}] * count + [{"outcome": "open"}] * 20)
        assert stats["decay"] == {"insufficient": True, "decisive": count, "min_decisive": 10}
        assert "衰减警告" not in format_summary(stats)


def test_decay_hit_rate_drop_and_stable_history() -> None:
    older = [{"outcome": "target_hit"}] * 5
    for recent, expected in ((older, False), ([{"outcome": "stop_hit"}] * 5, True)):
        stats = aggregate(older + recent)
        decay = stats["decay"]
        assert decay["insufficient"] is False
        assert decay["decisive"] == 10
        assert decay["fading"] is expected
        assert decay["hit_rate_delta"] == (-1.0 if expected else 0.0)
        assert ("衰减警告" in format_summary(stats)) is expected


def test_decay_net_r_turns_nonpositive_and_odd_split() -> None:
    for recent_net, expected in ((0.0, True), (-0.1, True), (0.1, False), (None, False)):
        records = [
            {
                "outcome": "target_hit",
                "net_r_realized": 1 if idx < 5 else recent_net,
                "resolved_at": f"2026-01-{idx + 1:02d}T00:00:00Z",
            }
            for idx in range(11)
        ]
        decay = aggregate(list(reversed(records)))["decay"]
        assert decay["older_half"]["count"] == 5
        assert decay["recent_half"]["count"] == 6
        assert decay["hit_rate_delta"] == 0.0
        assert decay["fading"] is expected
