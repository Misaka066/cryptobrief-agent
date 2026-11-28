"""Saved product reports shared by the reader, history and Markdown export."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, Literal, cast
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_serializer,
)

from ..indicators import ta
from ..intel.evidence import evidence_document
from ..intel.models import EvidenceDocument
from .state import DISCLAIMER, StrategyAdvice

_REPORT_INTERVALS = ("1d", "4h", "1h", "5m")
_FALLBACK_PREFIXES = ("最终新闻解释未获证据支持", "关键研究任务仍有待核实项目")
_MARKET_ALTERNATIVES = re.compile(r"现货\s*[/\uff0f]\s*合约(?:市场)?")
_FUNDING_QUESTION = re.compile(
    r"资金面|资金费率|未平仓量|持仓量|多空比|多空账户比|"
    r"funding|open[ _-]?interest|\boi\b|long[ _/-]?short",
    re.I,
)
_ORDER_ACTIONS = r"入场|进场|入市|开仓|建仓|加仓|减仓|平仓|买入|买进|卖出|抛售|做多|做空|开多|开空|挂单|下单|止损|止盈"
_ORDER_ACTION = re.compile(_ORDER_ACTIONS)
_ORDER_DIRECTIVE = re.compile(
    rf"(?:可(?:以|考虑)?|建议|考虑|宜|应|直接|尝试|执行)\s*(?:{_ORDER_ACTIONS})"
)
_ORDER_MENTION = re.compile(
    rf"(?:不(?:可|宜|应|要|建议|考虑)?|禁止|避免|暂停|暂缓)\s*(?:{_ORDER_ACTIONS})"
    rf"|(?:评估|复核|观察|确认|核实)(?:能否|是否|有无)(?:适合|需要|考虑)?\s*(?:{_ORDER_ACTIONS})"
    rf"|(?:{_ORDER_ACTIONS})(?:信号|压力|力度|意愿|成交量|风险)"
)
_PRICE_NUMBER = re.compile(
    r"(?<![a-zA-Z\d])\d+(?:[.,]\d+)*(?![a-zA-Z\d%])|[零〇一二两三四五六七八九十百千万亿]{2,}"
)
_DERIVATIVE_ENDPOINTS = {
    "mark_price": "标记价",
    "funding": "资金费率",
    "funding_rate": "资金费率",
    "funding_rate_history": "历史资金费率",
    "open_interest": "未平仓量",
    "long_short_ratio": "多空账户比",
}


class AssetTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["asset"] = "asset"
    symbol: str = Field(min_length=2, max_length=40, pattern=r"^[A-Za-z0-9]+$")
    market: Literal["api", "fapi"]
    venue: Literal["binance", "okx"] = "binance"
    instrument_id: str | None = Field(
        default=None, min_length=2, max_length=60, pattern=r"^[A-Za-z0-9_-]+$"
    )

    @field_validator("symbol")
    @classmethod
    def upper(cls, value: str) -> str:
        return value.upper()

    @field_validator("venue", mode="before")
    @classmethod
    def normalize_venue(cls, value: Any) -> str:
        if value is None or value == "":
            return "binance"
        return str(value).strip().lower()

    @field_validator("instrument_id", mode="before")
    @classmethod
    def normalize_instrument_id(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip().upper()
        return cleaned or None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: Any) -> dict[str, Any]:
        data = dict(handler(self))
        if self.venue == "binance" and self.instrument_id is None:
            data.pop("venue", None)
            data.pop("instrument_id", None)
        elif self.instrument_id is None:
            data.pop("instrument_id", None)
        return data


class IndependentTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["independent"] = "independent"


ResearchTarget = Annotated[AssetTarget | IndependentTarget, Field(discriminator="kind")]
_TARGET_ADAPTER: TypeAdapter[ResearchTarget] = TypeAdapter(ResearchTarget)


def normalize_target(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, BaseModel):
        return dict(value.model_dump(mode="json"))
    return dict(_TARGET_ADAPTER.validate_python(value).model_dump(mode="json"))


class ReportResult(BaseModel):
    version: Literal[1] = 1
    kind: Literal["market", "topic", "legacy"]
    title: str
    target: ResearchTarget | None = None
    analysis_at: str
    question: str = ""
    input_revision: int = 0
    summary: str
    recommendations: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    basis: list[dict[str, Any]] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    coverage: list[dict[str, str]] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    completeness: Literal["complete", "partial", "insufficient_evidence"]
    advice: StrategyAdvice | None = None
    synthetic: bool = False
    disclaimer: str = DISCLAIMER


def report_evidence(research: dict[str, Any]) -> dict[str, Any]:
    """Only expose facts that passed both citation and semantic checks."""
    facts = [
        f for f in research.get("facts", []) if f.get("support") in {"supported", "model_supported"}
    ]
    ids = {f.get("evidence_id") for f in facts}
    return {
        "basis": [
            {k: f.get(k) for k in ("statement", "evidence_id", "quote", "scope", "uncertainty")}
            for f in facts
        ],
        "sources": [
            {
                k: d.get(k)
                for k in (
                    "evidence_id",
                    "title",
                    "url",
                    "source",
                    "published_at",
                    "fetched_at",
                    "level",
                )
            }
            for d in research.get("documents", [])
            if d.get("evidence_id") in ids
        ],
    }


def _to_decimal(value: Any) -> Decimal | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        dec = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return dec if dec.is_finite() else None


def _fmt_number(
    value: Any, *, min_decimals: int = 2, max_decimals: int = 8, signed: bool = False
) -> str:
    dec = _to_decimal(value)
    if dec is None:
        return str(value)
    abs_dec = abs(dec)
    text = f"{dec:,.{max_decimals}f}" if abs_dec == 0 or abs_dec >= 1 else f"{dec:.{max_decimals}f}"
    if "." in text:
        whole, frac = text.split(".", 1)
        frac = frac.rstrip("0")
        if len(frac) < min_decimals:
            frac = frac.ljust(min_decimals, "0")
        text = f"{whole}.{frac}" if frac else whole
    if signed and dec > 0:
        text = f"+{text}"
    return text


def _parse_iso_dt(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str) and value.strip():
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return None


def _target_field(target: Any, name: str) -> Any:
    if isinstance(target, dict):
        return target.get(name)
    return getattr(target, name, None)


def _market_label(market: str, venue: str) -> str:
    return "现货" if market == "api" else ("永续合约" if venue == "okx" else "合约")


def _active_market_snapshot(
    record: dict[str, Any], advice: StrategyAdvice | None
) -> dict[str, Any] | None:
    if (record.get("preflight_report") or {}).get("status") == "blocked":
        return None
    if advice is not None and (
        advice.no_trade_reason == "collaboration_incomplete"
        or advice.rationale == "数据预检未通过,未启动任何 LLM 分析节点。"
    ):
        return None
    snapshot = record.get("market_snapshot") or (record.get("initial_state") or {}).get(
        "market_snapshot"
    )
    if not isinstance(snapshot, dict) or not snapshot:
        return None
    ticker = snapshot.get("ticker_24h") or {}
    if _to_decimal(ticker.get("lastPrice")) is None:
        return None
    return snapshot


def _market_technicals(
    snapshot: dict[str, Any],
) -> dict[str, tuple[int, datetime, dict[str, float | None]]]:
    klines = snapshot.get("klines") or {}
    technicals = {}
    for interval in _REPORT_INTERVALS:
        rows = klines.get(interval) or []
        if len(rows) < 30:
            continue
        try:
            highs = [float(r["high"]) for r in rows]
            lows = [float(r["low"]) for r in rows]
            closes = [float(r["close"]) for r in rows]
            close_at = datetime.fromtimestamp(int(rows[-1]["close_time"]) / 1000, tz=timezone.utc)
        except (KeyError, TypeError, ValueError, OverflowError, OSError):
            continue
        technicals[interval] = (len(rows), close_at, ta.summarize(highs, lows, closes))
    return technicals


def _build_market_evidence(
    record: dict[str, Any], advice: StrategyAdvice | None = None
) -> dict[str, Any]:
    snapshot = _active_market_snapshot(record, advice)
    if snapshot is None:
        return {
            "headline": "",
            "basis": [],
            "sources": [],
            "document": None,
            "technicals": {},
            "derivatives": "",
        }

    target = record.get("target")
    venue = str(snapshot.get("venue") or _target_field(target, "venue") or "binance").lower()
    venue_label = "OKX" if venue == "okx" else "Binance"
    market_code = str(
        snapshot.get("market") or _target_field(target, "market") or record.get("market") or "fapi"
    )
    market_label = _market_label(market_code, venue)
    symbol = str(
        snapshot.get("symbol") or _target_field(target, "symbol") or record.get("symbol") or ""
    ).upper()
    instrument_id = str(
        snapshot.get("instrument_id") or _target_field(target, "instrument_id") or symbol
    )
    quote_asset = str(
        snapshot.get("quote_asset")
        or (
            "USDT"
            if symbol.endswith("USDT")
            else "USDC"
            if symbol.endswith("USDC")
            else "USD"
            if symbol.endswith("USD")
            else ""
        )
    )
    base_asset = str(
        snapshot.get("base_asset")
        or (
            symbol[: -len(quote_asset)]
            if quote_asset and symbol.endswith(quote_asset) and len(symbol) > len(quote_asset)
            else ""
        )
    )
    fetched_raw = snapshot.get("fetched_at")
    fetched_dt = _parse_iso_dt(fetched_raw)
    fetched_text = str(fetched_raw or (fetched_dt.isoformat() if fetched_dt else "时点未知"))
    source_urls = snapshot.get("source_urls")
    if not isinstance(source_urls, dict):
        source_urls = {}
    source_url = str(snapshot.get("source_url") or source_urls.get("ticker") or "")
    host = urlsplit(source_url).hostname if source_url else ""
    source_name = f"{venue_label} 公开行情" + (f" ({host})" if host else "")
    source_title = f"{venue_label} {market_label}公开行情快照 ({instrument_id})"

    ticker = snapshot.get("ticker_24h") or {}
    last_text = _fmt_number(ticker.get("lastPrice"), min_decimals=2, max_decimals=8)
    last_unit = f" {quote_asset}" if quote_asset else ""
    pct_dec = _to_decimal(ticker.get("priceChangePercent"))
    pct_text = (
        _fmt_number(pct_dec, min_decimals=3, max_decimals=3, signed=True) + "%"
        if pct_dec is not None
        else "未知"
    )
    low_text = (
        _fmt_number(ticker.get("lowPrice"), min_decimals=2, max_decimals=8) + last_unit
        if _to_decimal(ticker.get("lowPrice")) is not None
        else "未知"
    )
    high_text = (
        _fmt_number(ticker.get("highPrice"), min_decimals=2, max_decimals=8) + last_unit
        if _to_decimal(ticker.get("highPrice")) is not None
        else "未知"
    )
    vol_dec = _to_decimal(ticker.get("volume"))
    vol_text = (
        _fmt_number(vol_dec, min_decimals=2, max_decimals=4)
        + (f" {base_asset}" if base_asset else "")
        if vol_dec is not None
        else None
    )
    qvol_dec = _to_decimal(ticker.get("quoteVolume"))
    qvol_text = (
        _fmt_number(qvol_dec, min_decimals=2, max_decimals=2) + last_unit
        if qvol_dec is not None
        else None
    )

    headline = (
        f"{venue_label} {instrument_id}({market_label})快照价 {last_text}{last_unit},"
        f"24 小时涨跌 {pct_text}(24 小时区间 {low_text}-{high_text},快照时间 {fetched_text})。"
    )

    entries: list[tuple[str, str, list[str], list[str]]] = []
    lines: list[str] = []

    ticker_parts = [f"venue={venue_label}", f"instrument={instrument_id}", f"market={market_code}"]
    for key in (
        "lastPrice",
        "priceChangePercent",
        "highPrice",
        "lowPrice",
        "volume",
        "quoteVolume",
    ):
        if ticker.get(key) not in (None, ""):
            ticker_parts.append(f"{key}={ticker[key]}")
    if fetched_raw:
        ticker_parts.append(f"fetched_at={fetched_raw}")
    ticker_quote = " | ".join(ticker_parts)
    ticker_statement = (
        f"{venue_label} {instrument_id} {market_label} 24 小时快照({fetched_text}):"
        f"最新价 {last_text}{last_unit},24 小时涨跌 {pct_text},"
        f"24 小时最高 {high_text}、最低 {low_text}"
    )
    if vol_text is not None:
        ticker_statement += f",24 小时成交量 {vol_text}"
    if qvol_text is not None:
        ticker_statement += f",24 小时成交额 {qvol_text}"
    ticker_statement += "。"
    ticker_uncertainty: list[str] = []
    if qvol_text is None:
        ticker_uncertainty.append("上游未提供等价滚动 24 小时计价币成交额")
    lines.append(ticker_quote)
    entries.append(
        (
            ticker_statement,
            ticker_quote,
            [venue_label, instrument_id, market_label],
            ticker_uncertainty,
        )
    )

    technicals = _market_technicals(snapshot)
    interval_summaries: list[str] = []
    interval_quotes: list[str] = []
    for interval, (count, close_at, summary) in technicals.items():
        interval_summaries.append(
            f"{interval}({count} 根,收盘 {summary.get('close')},RSI14 {summary.get('rsi14')},"
            f"MACD柱 {summary.get('macd_hist')},EMA12/26 {summary.get('ema12')}/{summary.get('ema26')},"
            f"布林上/中/下轨 {summary.get('boll_upper')}/{summary.get('boll_middle')}/{summary.get('boll_lower')},"
            f"ATR14 {summary.get('atr14')})"
        )
        interval_quotes.append(
            f"kline[{interval}] count={count} close_at={close_at.isoformat()} close={summary.get('close')} "
            f"ema12={summary.get('ema12')} ema26={summary.get('ema26')} rsi14={summary.get('rsi14')} "
            f"macd_hist={summary.get('macd_hist')} boll_upper={summary.get('boll_upper')} "
            f"boll_middle={summary.get('boll_middle')} boll_lower={summary.get('boll_lower')} "
            f"atr14={summary.get('atr14')}"
        )

    if interval_summaries:
        ta_quote = " ; ".join(interval_quotes)
        ta_statement = "多周期已闭合 K 线技术指标(基于快照原始 K 线计算):" + ";".join(
            interval_summaries
        )
        lines.append(ta_quote)
        entries.append((ta_statement, ta_quote, [instrument_id, "多周期 K 线指标"], []))

    deriv_statement = ""
    endpoint_titles: dict[str, list[str]] = {}
    if market_code == "fapi":
        funding = snapshot.get("funding") or {}
        mark_price = funding.get("mark_price")
        last_rate = funding.get("last_funding_rate")
        forecast_rate = funding.get("forecast_funding_rate")
        oi = snapshot.get("open_interest")
        lsr = snapshot.get("long_short_ratio") or []
        latest_lsr = lsr[-1].get("long_short_ratio") if lsr and isinstance(lsr[-1], dict) else None
        deriv_parts: list[str] = []
        deriv_quotes: list[str] = []
        if mark_price is not None:
            deriv_parts.append(f"标记价 {_fmt_number(mark_price)}{last_unit}")
            deriv_quotes.append(f"mark_price={mark_price}")
        if last_rate is not None:
            deriv_parts.append(f"已结算资金费率 {last_rate}")
            deriv_quotes.append(f"last_funding_rate={last_rate}")
        if forecast_rate is not None:
            deriv_parts.append(f"预测资金费率 {forecast_rate}")
            deriv_quotes.append(f"forecast_funding_rate={forecast_rate}")
        if oi is not None:
            oi_unit = f" {base_asset}" if base_asset else ""
            deriv_parts.append(
                f"未平仓量 {_fmt_number(oi, min_decimals=2, max_decimals=4)}{oi_unit}"
            )
            deriv_quotes.append(f"open_interest={oi}{oi_unit}")
        if latest_lsr is not None:
            deriv_parts.append(f"最新多空账户比 {latest_lsr}")
            deriv_quotes.append(f"long_short_ratio={latest_lsr}")
        if deriv_parts:
            deriv_quote = " | ".join(deriv_quotes)
            deriv_statement = (
                f"{venue_label} {instrument_id} 衍生品资金面指标:" + ",".join(deriv_parts) + "。"
            )
            lines.append(deriv_quote)
            entries.append((deriv_statement, deriv_quote, [instrument_id, market_label], []))
        for key, label in _DERIVATIVE_ENDPOINTS.items():
            url = source_urls.get(key)
            if isinstance(url, str) and url != source_url:
                try:
                    parsed = urlsplit(url)
                except ValueError:
                    continue
                if parsed.scheme in {"http", "https"} and parsed.hostname:
                    labels = endpoint_titles.setdefault(url, [])
                    if label not in labels:
                        labels.append(label)
        lines.extend(f"{'、'.join(labels)}来源 {url}" for url, labels in endpoint_titles.items())

    published_dt = max((close_at for _, close_at, _ in technicals.values()), default=fetched_dt)
    doc = evidence_document(
        url=source_url,
        source=source_name,
        title=source_title,
        text="\n".join(lines),
        links=list(endpoint_titles),
        published_at=published_dt,
        fetched_at=fetched_dt,
        level="body",
        source_kind="official",
    )
    basis = [
        {
            "statement": statement,
            "evidence_id": doc.evidence_id,
            "quote": quote,
            "scope": scope,
            "uncertainty": uncertainty,
        }
        for statement, quote, scope, uncertainty in entries
    ]
    primary_source = {
        "evidence_id": doc.evidence_id,
        "title": doc.title,
        "url": doc.url,
        "source": doc.source,
        "published_at": doc.published_at.isoformat() if doc.published_at else None,
        "fetched_at": doc.fetched_at.isoformat() if doc.fetched_at else fetched_text,
        "level": doc.level,
    }
    # 所有子端点引用同一份已保存的快照文档。
    sources = [primary_source] + [
        {
            **primary_source,
            "url": url,
            "title": f"{venue_label} {'、'.join(labels)} ({instrument_id})",
        }
        for url, labels in endpoint_titles.items()
    ]
    return {
        "headline": headline,
        "last_price": last_text,
        "pct_text": pct_text,
        "venue_label": venue_label,
        "venue": venue,
        "market_code": market_code,
        "market_label": market_label,
        "price": _to_decimal(ticker.get("lastPrice")),
        "technicals": technicals,
        "derivatives": deriv_statement,
        "basis": basis,
        "sources": sources,
        "document": doc,
    }


def market_snapshot_document(record: dict[str, Any], advice: Any = None) -> EvidenceDocument | None:
    """Build the deterministic body EvidenceDocument for a run's market snapshot."""
    parsed_advice: StrategyAdvice | None = None
    if isinstance(advice, StrategyAdvice):
        parsed_advice = advice
    elif isinstance(advice, dict):
        parsed_advice = StrategyAdvice.model_validate(
            {"symbol": record.get("symbol") or "UNKNOWN", "decision_type": "no_trade", **advice}
        )
    elif isinstance(record.get("final_advice"), dict):
        parsed_advice = StrategyAdvice.model_validate(
            {
                "symbol": record.get("symbol") or "UNKNOWN",
                "decision_type": "no_trade",
                **record["final_advice"],
            }
        )
    return cast(EvidenceDocument | None, _build_market_evidence(record, parsed_advice)["document"])


def _needs_market_headline(rationale: str, market_ev: dict[str, Any]) -> bool:
    if not market_ev["headline"]:
        return False
    compact = rationale.replace(",", "")
    plain_price = market_ev["last_price"].replace(",", "")
    pct_plain = market_ev["pct_text"].lstrip("+")
    has_price = plain_price in compact
    has_pct = market_ev["pct_text"] in rationale or pct_plain in rationale
    has_market = market_ev["market_label"] in rationale
    has_venue = (
        True
        if market_ev["venue"] == "binance"
        else market_ev["venue_label"].lower() in rationale.lower()
    )
    return not (has_price and has_pct and has_market and has_venue)


def _observation_conditions(rows: list[str]) -> list[str]:
    conditions = []
    for row in rows:
        text = _ORDER_MENTION.sub("", row)
        if _ORDER_DIRECTIVE.search(text) or (
            _ORDER_ACTION.search(text) and _PRICE_NUMBER.search(text)
        ):
            continue
        conditions.append(row)
    return conditions


def _technical_state(interval: str, metrics: dict[str, float | None], price: Decimal) -> str:
    fast, slow, rsi, macd, upper, middle, lower = (
        _to_decimal(metrics.get(key))
        for key in (
            "ema12",
            "ema26",
            "rsi14",
            "macd_hist",
            "boll_upper",
            "boll_middle",
            "boll_lower",
        )
    )
    ema_state = "EMA12/EMA26 缺失"
    if fast is not None and slow is not None:
        ema_state = (
            "EMA12 " + ("高于" if fast > slow else "低于" if fast < slow else "等于") + " EMA26"
        )
    rsi_state = "RSI14 缺失"
    if rsi is not None:
        strength = "偏强" if rsi >= 70 else "偏弱" if rsi <= 30 else "中性"
        rsi_state = f"RSI14 {_fmt_number(rsi, max_decimals=6)}({strength})"
    macd_state = "MACD 柱缺失"
    if macd is not None:
        macd_state = "MACD 柱" + ("为正" if macd > 0 else "为负" if macd < 0 else "为零")
    boll_state = "布林轨缺失"
    if upper is not None and middle is not None and lower is not None:
        if price > upper:
            boll_state = "布林上轨之上"
        elif price < lower:
            boll_state = "布林下轨之下"
        elif price == middle:
            boll_state = "布林中轨"
        elif price == upper:
            boll_state = "布林上轨"
        elif price == lower:
            boll_state = "布林下轨"
        else:
            boll_state = "布林中轨与上轨之间" if price > middle else "布林下轨与中轨之间"
        boll_state = f"现价位于 {interval} {boll_state}"
    return (
        f"- {interval} {ema_state}, {interval} {rsi_state}, {interval} {macd_state}, {boll_state}。"
    )


def synthesize_deterministic_fallback(
    record: dict[str, Any],
    advice: StrategyAdvice,
    market_ev: dict[str, Any],
    news_ev: dict[str, Any],
) -> tuple[str, list[str]]:
    """Synthesize a watch report from computed market evidence and verified news facts."""
    details = market_ev if "technicals" in market_ev else _build_market_evidence(record, advice)
    paragraphs = [market_ev.get("headline") or details["headline"] or "当前缺少可用的行情快照。"]
    technicals = details["technicals"]
    price = details.get("price")
    states = [
        _technical_state(interval, technicals[interval][2], price)
        if interval in technicals and price is not None
        else f"- {interval} 已闭合 K 线不足或无效。"
        for interval in _REPORT_INTERVALS
    ]
    paragraphs.append("多周期技术状态\n" + "\n".join(states))

    market_code = (
        details.get("market_code")
        or _target_field(record.get("target"), "market")
        or record.get("market")
    )
    question = (record.get("research_input") or {}).get("research_question") or ""
    if market_code == "fapi":
        paragraphs.append(details["derivatives"] or "当前快照缺少可用的衍生品资金面数据。")
    elif market_code == "api" and _FUNDING_QUESTION.search(question):
        paragraphs.append("当前为现货视角，无合约资金费率与持仓量输入。")  # noqa: RUF001

    statements = list(
        dict.fromkeys(fact["statement"] for fact in news_ev["basis"] if fact.get("statement"))
    )
    relevant, screened = [], []
    for statement in statements:
        if statement.startswith("已读官方正文"):
            screened.append(statement)
        else:
            relevant.append(statement)
    research = record.get("news_research") or {}
    reading_gaps = []
    if research.get("capture_gaps"):
        reading_gaps.append("仍有正文抓取缺口")
    if research.get("reading_complete") is False:
        reading_gaps.append("阅读覆盖尚未完成或未获确认")
    news_lines = []
    if relevant:
        news_lines.extend(
            ["重点已核验公告与新闻事实", *(f"- {statement}" for statement in relevant[:3])]
        )
    else:
        note = "、".join(reading_gaps) or "本轮尚无通过核验且涉及问句对象的新闻事实"
        news_lines.append(f"已核验新闻事实缺口。{note}。")
    if screened:
        news_lines.extend(
            [
                "已读但未涉及问句对象之官方公告",
                *(f"- {statement}" for statement in screened[:3]),
            ]
        )
    paragraphs.append("\n".join(news_lines))

    trigger = next(
        (prefix for prefix in _FALLBACK_PREFIXES if advice.rationale.lstrip().startswith(prefix)),
        None,
    )
    gaps = list(dict.fromkeys([*advice.evidence_gaps, *reading_gaps]))
    if trigger and not any(trigger in gap for gap in gaps):
        gaps.insert(0, trigger)
    if research.get("critical_unresolved") and not any("关键研究任务" in gap for gap in gaps):
        gaps.append("关键研究任务仍有待核实项目")
    pending = gaps[:3] or ["重新核对发布说明及其引用材料"]
    paragraphs.append(
        "\n".join(
            [
                "现有已核验材料与行情快照不足以推导标的未来价格方向，维持观望。",  # noqa: RUF001
                "待核实项",
                *(f"- {gap}" for gap in pending),
            ]
        )
    )
    conditions = _observation_conditions(advice.reentry_conditions)
    return "\n\n".join(paragraphs), conditions or ["补齐并复核证据后重新评估"]


def _clean_user_facing_text(text: str) -> str:
    """Polish display text while preserving URLs and report values."""
    parts = re.split(r"(https?://[^\s<>，、。！？；（）]+)", text, flags=re.I)  # noqa: RUF001
    for index in range(0, len(parts), 2):
        original = parts[index]
        polished = re.sub(
            r"\(critical_unresolved\)|（critical_unresolved）",  # noqa: RUF001
            "（存在关键待核实事项）",  # noqa: RUF001
            original,
        )
        polished = re.sub(
            r"(?:引用[ \t]*)?(?<![A-Za-z0-9_])valid (\d+)[、,/]\s*invalid (\d+)\b",
            lambda match: (
                "引用核验通过"
                if int(match[1]) > 0 and int(match[2]) == 0
                else f"{match[1]} 条引用核验通过，{match[2]} 条未通过"  # noqa: RUF001
            ),
            polished,
        )
        polished = re.sub(
            r"(?:状态|仍)?为\s*unresolved(?![A-Za-z0-9_])", "仍有待核实事项", polished
        )
        polished = re.sub(
            r"(?<![A-Za-z0-9_])(?:critical_)?unresolved(?![A-Za-z0-9_])",
            lambda match: "存在关键待核实事项" if match[0].startswith("critical_") else "待核实",
            polished,
        )
        polished = re.sub(r"funding\s*分析师无数据源", "现货无衍生品资金面数据", polished)
        polished = re.sub(
            r"（([^（）\n]*?)，market=(?:api|fapi)[ \t]*(?:标为[^）\n]*)?）",  # noqa: RUF001
            r"（\1）",  # noqa: RUF001
            polished,
        )
        polished = re.sub(
            r"(?<![A-Za-z0-9_])market=(api|fapi)(?![A-Za-z0-9_])",
            lambda match: "现货" if match[1] == "api" else "合约",
            polished,
        )
        if polished != original:
            polished = re.sub(r"[ \t]{2,}", " ", polished)
            polished = re.sub(r"([，、。；,;])(?:[ \t]*\1)+", r"\1", polished)  # noqa: RUF001
        parts[index] = polished
    return "".join(parts)


def market_report(
    record: dict[str, Any], advice: Any, *, deterministic_gate: bool = False
) -> ReportResult:
    """Organize already gated results; never call a model to rewrite the report."""
    value = (
        advice
        if isinstance(advice, StrategyAdvice)
        else StrategyAdvice.model_validate(
            {"symbol": record.get("symbol"), "decision_type": "no_trade", **advice}
        )
    )
    research = record.get("news_research") or {}
    news_evidence = report_evidence(research)
    market_evidence = _build_market_evidence(record, value)
    basis = [*market_evidence["basis"], *news_evidence["basis"]]
    sources = [*market_evidence["sources"], *news_evidence["sources"]]
    gaps = list(dict.fromkeys(value.evidence_gaps))
    verification = research.get("final_verification") or {}
    fallback = (
        deterministic_gate
        or value.rationale.lstrip().startswith(_FALLBACK_PREFIXES)
        or (
            verification.get("publication_status") == "deterministic_gate"
            and verification.get("status") != "supported"
        )
    )
    rationale = value.rationale
    target = record.get("target")
    target_market = _target_field(target, "market")
    if target_market in {"api", "fapi"}:
        venue = _target_field(target, "venue") or "binance"
        rationale = _MARKET_ALTERNATIVES.sub(_market_label(target_market, venue), rationale)

    reason = value.no_trade_reason
    conditions = list(value.reentry_conditions)
    risks = list(value.risk_warnings)
    if fallback:
        summary, conditions = synthesize_deterministic_fallback(
            record, value, market_evidence, news_evidence
        )
        rationale = summary
        reason = "维持观望。"
    else:
        summary = rationale
        if _needs_market_headline(summary, market_evidence):
            summary = f"{market_evidence['headline']} {summary}".strip()
        if value.invalidation:
            inv_text = f"逻辑失效条件:{value.invalidation}"
            if inv_text not in conditions and value.invalidation not in conditions:
                conditions.append(inv_text)
        if value.decision_type in {"no_trade", "watchlist"}:
            conditions = _observation_conditions(conditions)
            if reason and not _observation_conditions([reason]):
                reason = None
        for item in value.unpaid_risks:
            text = str(item).strip()
            if text:
                label = text if text.startswith("外部事件风险") else f"外部事件风险:{text}"
                if label not in risks:
                    risks.append(label)
        if value.counterparty_risk:
            cp = value.counterparty_risk.strip()
            if cp:
                cp_label = cp if cp.startswith("对手盘") else f"对手盘与拥挤风险:{cp}"
                if cp_label not in risks:
                    risks.append(cp_label)

    published_fields: dict[str, Any] = {
        "rationale": rationale,
        "reentry_conditions": conditions,
        "no_trade_reason": reason,
    }
    if fallback:
        published_fields.update(
            {
                "decision_type": "watchlist"
                if value.decision_type == "trade"
                else value.decision_type,
                "direction": "neutral",
                "entry_zone": None,
                "stop_loss": None,
                "targets": [],
                "invalidation": None,
                "unpaid_risks": [],
                "counterparty_risk": None,
            }
        )
    published_advice = value.model_copy(update=published_fields)

    question = (record.get("research_input") or {}).get("research_question", "")
    has_question = bool(question.strip())
    is_incomplete = (
        value.no_trade_reason == "collaboration_incomplete"
        or (record.get("preflight_report") or {}).get("status") == "blocked"
        or value.rationale == "数据预检未通过,未启动任何 LLM 分析节点。"
    )
    quality_level = ((record.get("preflight_report") or {}).get("final_quality") or {}).get("level")
    if is_incomplete or not basis or (has_question and not news_evidence["basis"]):
        completeness: Literal["complete", "partial", "insufficient_evidence"] = (
            "insufficient_evidence"
        )
    elif (
        fallback
        or gaps
        or (research.get("tasks") and not research.get("reading_complete"))
        or quality_level == "degraded"
    ):
        completeness = "partial"
    else:
        completeness = "complete"

    return ReportResult(
        kind="market" if record.get("mode") == "report" else "legacy",
        title=f"{value.symbol} 市场研报"
        if record.get("mode") == "report"
        else f"{value.symbol} 历史研究",
        target=record.get("target"),
        analysis_at=record.get("analysis_at")
        or research.get("analysis_at")
        or record.get("created_at")
        or "",
        question=question,
        input_revision=record.get("input_revision", 0),
        summary=_clean_user_facing_text(summary),
        recommendations=[_clean_user_facing_text(reason)] if reason else [],
        conditions=[_clean_user_facing_text(condition) for condition in conditions],
        risks=[_clean_user_facing_text(risk) for risk in risks],
        basis=basis,
        sources=sources,
        gaps=gaps,
        completeness=completeness,
        coverage=[
            {"source": source, "status": status}
            for source, status in (record.get("intel_snapshot") or {})
            .get("source_status", {})
            .items()
        ],
        advice=published_advice,
        synthetic=bool(research.get("synthetic")),
    )


def incomplete_report(record: dict[str, Any], reason: str) -> ReportResult:
    return ReportResult(
        kind="topic",
        title=record.get("title") or "专题研究",
        target=record.get("target"),
        analysis_at=record.get("analysis_at") or record.get("created_at") or "",
        input_revision=record.get("input_revision", 0),
        question=(record.get("research_input") or {}).get("research_question", ""),
        summary=reason,
        gaps=[reason],
        completeness="insufficient_evidence",
    )


def _format_target_scope(target: ResearchTarget | None) -> str:
    if isinstance(target, AssetTarget):
        if target.venue == "okx":
            inst = target.instrument_id or target.symbol
            market_label = "现货" if target.market == "api" else "永续合约"
            quote = "USDT" if inst.endswith("USDT") or "USDT" in inst else ""
            unit_note = f"(计价 {quote})" if quote else ""
            return f"OKX · {inst} · {market_label}{unit_note}"
        return f"{target.symbol} · {'现货' if target.market == 'api' else '合约'}"
    if target is None:
        return "历史研究(原版本未记录研究意图)"
    return "独立专题"


def report_markdown(report: ReportResult) -> str:
    """Export the selected immutable report, excluding runtime and secret fields."""

    def text(value: Any) -> str:
        # Markdown can itself contain executable HTML when read in other tools.
        return str(value or "").replace("<", "&lt;").replace(">", "&gt;")

    scope = _format_target_scope(report.target)
    lines = [
        f"# {text(report.title)}",
        "",
        f"范围:{scope}",
        f"分析时点:{text(report.analysis_at)}",
        f"完整性:{ {'complete': '完整', 'partial': '部分完成', 'insufficient_evidence': '证据不足'}[report.completeness] }",
    ]
    if report.synthetic:
        lines += ["", "合成示例,仅展示界面,不代表真实市场或模型效果。"]
    lines += ["", "## 直接结论", "", text(report.summary)]
    for title, rows in (
        ("建议与条件", report.recommendations + report.conditions),
        ("重要风险", report.risks),
    ):
        if rows:
            lines += ["", f"## {title}", ""] + [f"- {text(row)}" for row in rows]
    if report.advice and report.advice.decision_type == "trade":
        a = report.advice
        lines += [
            "",
            "## 条件性价位",
            "",
            f"方向:{a.direction}",
            f"入场:{text(a.entry_zone)}",
            f"止损:{text(a.stop_loss)}",
            f"目标:{text(' / '.join(a.targets))}",
        ]
    lines += ["", "## 主要依据", ""]
    for fact in report.basis:
        lines += [f"- {text(fact.get('statement'))}"]
        if fact.get("quote"):
            lines += [f"  原文:{text(fact['quote'])}"]
    lines += ["", "## 来源与缺口", ""]
    for source in report.sources:
        lines += [f"- {text(source.get('source'))} · {text(source.get('title'))}"]
        if source.get("url"):
            lines += [f"  {text(source.get('url'))}"]
        lines += [
            f"  发布时间:{text(source.get('published_at')) or '未知'};获取时间:{text(source.get('fetched_at'))}"
        ]
    lines += [f"- {text(gap)}" for gap in report.gaps]
    if report.coverage:
        lines += ["", "资料覆盖:"] + [
            f"- {text(row.get('source'))}: {text(row.get('status'))}" for row in report.coverage
        ]
    return "\n".join([*lines, "", text(report.disclaimer), ""])
