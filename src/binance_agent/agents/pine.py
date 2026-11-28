"""确定性导出只读 Pine v6 指标,展示研报价位与研究说明。"""

from __future__ import annotations

import unicodedata
from typing import Any

from .reports import ReportResult
from .validation import extract_prices


def _parse_trade_levels(report: ReportResult) -> dict[str, Any] | None:
    advice = report.advice
    if (
        report.synthetic
        or report.kind != "market"
        or advice is None
        or advice.decision_type != "trade"
        or advice.direction not in {"long", "short"}
    ):
        return None
    entry_prices = extract_prices(advice.entry_zone)
    stop_prices = extract_prices(advice.stop_loss)
    target_nums = []
    for target in advice.targets:
        prices = extract_prices(target)
        if prices:
            target_nums.append(sum(prices) / len(prices))
    if not entry_prices or not stop_prices or not target_nums:
        return None
    entry_low, entry_high = min(entry_prices), max(entry_prices)
    entry = (entry_low + entry_high) / 2.0
    stop = stop_prices[0]
    if advice.direction == "long":
        if stop >= entry:
            return None
        valid = sorted(t for t in target_nums if t > entry)
    else:
        if stop <= entry:
            return None
        valid = sorted((t for t in target_nums if t < entry), reverse=True)
    if not valid:
        return None
    return {
        "symbol": advice.symbol,
        "direction": advice.direction,
        "entry": entry,
        "entry_low": entry_low,
        "entry_high": entry_high,
        "stop": stop,
        "t1": valid[0],
        "t2": valid[1] if len(valid) > 1 else None,
        "risk": abs(entry - stop),
    }


def can_export_pine(report: ReportResult) -> bool:
    return _parse_trade_levels(report) is not None


def _escape_pine_str(value: Any, max_len: int = 80) -> str:
    # 换行等空白先归一化,其余控制字符直接剥离。
    text = "".join(
        " " if char.isspace() else char
        for char in str(value)
        if char.isspace() or not unicodedata.category(char).startswith("C")
    )
    text = " ".join(text.split()).replace("\\", "/").replace('"', "'").strip()
    limit = max(0, max_len)
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..." if limit >= 3 else text[:limit]


def report_pine_script(report: ReportResult) -> str:
    levels = _parse_trade_levels(report)
    if levels is None:
        raise ValueError("当前研报不包含可导出的条件性交易价位")
    assert report.advice is not None
    symbol = _escape_pine_str(levels["symbol"])
    lines = [
        "//@version=6",
        f'indicator("CryptoBrief · {symbol}", overlay=true, max_lines_count=20, max_boxes_count=10, max_labels_count=10)',
        "",
    ]
    for key, label in (
        ("entry", "Entry"),
        ("entry_low", "Entry low"),
        ("entry_high", "Entry high"),
        ("stop", "Stop"),
        ("t1", "Target 1"),
        ("t2", "Target 2"),
    ):
        value = levels[key] if levels[key] is not None else 0.0
        lines.append(f'{key} = input.float({value!r}, "{label}")')
    lines.extend(
        [
            "",
            "var info = table.new(position.bottom_right, 2, 8, bgcolor=color.new(color.black, 15))",
            "if barstate.islast",
            "    // 清理上一根末端 K 线的绘图,只保留当前价位展示。",
            "    for item in line.all",
            "        line.delete(item)",
            "    for item in label.all",
            "        label.delete(item)",
            "    for item in box.all",
            "        box.delete(item)",
            "    left = math.max(0, bar_index - 30)",
            "    right = bar_index + 10",
            "    reward = t2 > 0 ? t2 : t1",
            '    box.new(left, math.max(entry, stop), right, math.min(entry, stop), border_color=color.red, bgcolor=color.new(color.red, 85), text="1R")',
            '    box.new(left, math.max(entry, reward), right, math.min(entry, reward), border_color=color.green, bgcolor=color.new(color.green, 85), text="Reward")',
            "    if entry_low != entry_high",
            '        box.new(left, math.max(entry_low, entry_high), right, math.min(entry_low, entry_high), border_color=color.blue, bgcolor=color.new(color.blue, 85), text="Entry zone")',
        ]
    )
    for key, label, color in (
        ("entry", "Entry", "blue"),
        ("stop", "Stop", "red"),
        ("t1", "Target 1", "green"),
        ("t2", "Target 2", "green"),
    ):
        indent = "    "
        if key == "t2":
            lines.append("    if t2 > 0")
            indent += "    "
        lines.extend(
            [
                f"{indent}line.new(left, {key}, right, {key}, color=color.{color})",
                f'{indent}label.new(right, {key}, "{label}", style=label.style_label_left, color=color.{color}, textcolor=color.white)',
            ]
        )
    rows = [
        ("Symbol", f'"{symbol}"'),
        ("Direction", '"偏多"' if levels["direction"] == "long" else '"偏空"'),
        ("Analysis time", f'"{_escape_pine_str(report.analysis_at)}"'),
        ("Entry", "str.tostring(entry)"),
        ("Stop", "str.tostring(stop)"),
        ("Targets", 'str.tostring(t1) + (t2 > 0 ? " / " + str.tostring(t2) : "")'),
        ("Invalidation", f'"{_escape_pine_str(report.advice.invalidation or "未提供")}"'),
        ("Disclaimer", '"仅供研究参考,非投资建议"'),
    ]
    for row, (label, value) in enumerate(rows):
        lines.append(f'    table.cell(info, 0, {row}, "{label}", text_color=color.white)')
        lines.append(f"    table.cell(info, 1, {row}, {value}, text_color=color.white)")
    return "\n".join(lines) + "\n"
