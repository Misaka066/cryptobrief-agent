"""M3 指标纯函数测试:固定输入校验数值正确性。"""

from __future__ import annotations

import numpy as np

from binance_agent.indicators import ta


def test_sma() -> None:
    out = ta.sma([1, 2, 3, 4, 5], 3)
    assert np.isnan(out[1])
    assert out[2] == 2.0  # (1+2+3)/3
    assert out[-1] == 4.0  # (3+4+5)/3


def test_ema_recursion() -> None:
    out = ta.ema([1, 2, 3], 2)  # alpha = 2/3
    assert out[0] == 1.0
    assert abs(out[1] - (2 / 3 * 2 + 1 / 3 * 1)) < 1e-9
    assert abs(out[2] - (2 / 3 * 3 + 1 / 3 * out[1])) < 1e-9


def test_rsi_extremes() -> None:
    increasing = list(range(1, 30))
    assert ta.rsi(increasing, 14)[-1] == 100.0  # 无下跌 → 100
    decreasing = list(range(30, 1, -1))
    assert ta.rsi(decreasing, 14)[-1] == 0.0  # 无上涨 → 0


def test_macd_hist_identity() -> None:
    macd_line, signal_line, hist = ta.macd(list(range(1, 60)))
    assert len(macd_line) == len(signal_line) == len(hist) == 59
    assert abs(hist[-1] - (macd_line[-1] - signal_line[-1])) < 1e-9


def test_bollinger_constant_series() -> None:
    upper, middle, lower = ta.bollinger([5.0] * 25, 20)
    assert abs(upper[-1] - 5.0) < 1e-9
    assert abs(middle[-1] - 5.0) < 1e-9
    assert abs(lower[-1] - 5.0) < 1e-9  # std=0 → 三线重合


def test_atr_constant_true_range() -> None:
    lows = [float(i) for i in range(16)]
    highs = [x + 1 for x in lows]
    closes = [x + 0.5 for x in lows]
    out = ta.atr(highs, lows, closes, 14)
    assert abs(out[-1] - 1.5) < 1e-9  # 每根 TR 恒为 1.5


def test_summarize_keys_and_values() -> None:
    closes = [float(i) for i in range(1, 40)]
    highs = [c + 0.5 for c in closes]
    lows = [c - 0.5 for c in closes]
    summary = ta.summarize(highs, lows, closes)

    assert summary["close"] == 39.0
    assert summary["rsi14"] == 100.0
    assert summary["atr14"] is not None
    for key in ("sma20", "ema12", "macd", "boll_upper", "boll_position"):
        assert key in summary


def test_atr_percentile_counts_ties_and_requires_ten_values() -> None:
    assert ta.atr_percentile([101.0] * 23, [99.0] * 23, [100.0] * 23) is None
    assert ta.atr_percentile([101.0] * 24, [99.0] * 24, [100.0] * 24) == 1.0
    assert ta.atr_percentile([], [], []) is None


def test_atr_percentile_uses_recent_window_and_custom_period() -> None:
    # period=1 时 ATR 等于当根高低差;只统计最后 4 根中的 3 个较小或相等值。
    widths = np.array([10.0] * 10 + [2.0, 4.0, 1.0, 3.0])
    closes = np.full(len(widths), 100.0)
    assert (
        ta.atr_percentile(
            closes + widths / 2,
            closes - widths / 2,
            closes,
            period=1,
            lookback=4,
        )
        == 0.75
    )


def test_realized_vol_ewma_known_returns() -> None:
    closes = np.exp(np.arange(21) * 0.01)
    assert ta.realized_vol_ewma(closes) == 0.01
    assert ta.realized_vol_ewma([100.0] * 21) == 0.0
    # span=2,alpha=2/3:方差从 0.01 递推至 0.03。
    assert ta.realized_vol_ewma(np.exp([0.0, 0.1, -0.1]), span=2) == round(
        float(np.sqrt(0.03)),
        6,
    )


def test_realized_vol_ewma_missing_invalid_and_nonfinite() -> None:
    for closes in (
        [],
        [100.0] * 20,
        [100.0] * 20 + [0.0],
        [100.0] * 20 + [-1.0],
        [100.0] * 20 + [np.nan],
        [100.0] * 20 + [np.inf],
    ):
        assert ta.realized_vol_ewma(closes) is None


def test_summarize_volatility_values_and_insufficient_data() -> None:
    summary = ta.summarize([101.0] * 40, [99.0] * 40, [100.0] * 40)
    assert summary["atr14"] == 2.0
    assert summary["atr_pct"] == 0.02
    assert summary["atr_percentile"] == 1.0
    assert summary["realized_vol"] == 0.0
    for size in (0, 10):
        summary = ta.summarize([101.0] * size, [99.0] * size, [100.0] * size)
        assert all(summary[key] is None for key in ("atr_pct", "atr_percentile", "realized_vol"))
    assert ta.summarize([1.0] * 40, [-1.0] * 40, [0.0] * 40)["atr_pct"] is None
