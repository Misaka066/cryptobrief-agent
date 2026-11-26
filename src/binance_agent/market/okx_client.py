"""OKX 公开只读行情客户端与标准化快照构建器。

仅访问公共行情/统计端点,不使用签名或交易密钥;遵循闭合 K 线与基础币单位契约,
不将张数或预测资金费率伪装为已结算数值,缺失的滚动 24 小时计价币成交额显式保留缺失。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlencode

import httpx

from ..infra.retry import parse_retry_after
from .cache import TTLCache
from .snapshot import (
    DEFAULT_INTERVALS,
    Kline,
    LongShortRatio,
    MarketSnapshot,
    _to_float,
    _to_int,
)

logger = logging.getLogger(__name__)

OKX_BASE = "https://www.okx.com"
_TICKER_PATH = "/api/v5/market/ticker"
_MARK_PRICE_PATH = "/api/v5/public/mark-price"
_FUNDING_RATE_PATH = "/api/v5/public/funding-rate"
_FUNDING_RATE_HISTORY_PATH = "/api/v5/public/funding-rate-history"
_OPEN_INTEREST_PATH = "/api/v5/public/open-interest"
_LONG_SHORT_RATIO_PATH = "/api/v5/rubik/stat/contracts/long-short-account-ratio-contract"
_OKX_BARS: dict[str, tuple[str, int]] = {
    "5m": ("5m", 300),
    "1h": ("1H", 3600),
    "4h": ("4H", 14400),
    "1d": ("1Dutc", 86400),
}
_COMMON_NAMES: dict[str, str] = {
    "BTC": "Bitcoin / 比特币",
    "ETH": "Ethereum / 以太坊",
    "SOL": "Solana",
    "BNB": "BNB",
    "DOGE": "Dogecoin / 狗狗币",
    "XRP": "XRP",
    "ADA": "Cardano",
}


class OkxRestClient:
    def __init__(
        self,
        market: str = "fapi",
        *,
        timeout: float = 10.0,
        cache: TTLCache | None = None,
        base_url: str | None = None,
        proxy: str | None = None,
    ) -> None:
        if market not in {"api", "fapi"}:
            raise ValueError(f"未知市场: {market}")
        self.venue = "okx"
        self.market = market
        self.inst_type = "SWAP" if market == "fapi" else "SPOT"
        self.has_derivatives = market == "fapi"
        client_kwargs: dict[str, Any] = {
            "base_url": (base_url or OKX_BASE).rstrip("/"),
            "timeout": timeout,
            "headers": {"Accept": "application/json"},
        }
        if proxy:
            client_kwargs["proxy"] = proxy
        self._client = httpx.AsyncClient(**client_kwargs)
        self._cache = cache or TTLCache()

    @property
    def base_url(self) -> str:
        return str(self._client.base_url).rstrip("/")

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _get(
        self,
        path: str,
        params: dict[str, Any],
        *,
        ttl: float = 0.0,
        max_retries: int = 2,
    ) -> list[Any]:
        cache_key = (
            f"okx#{self.market}#{path}?{'&'.join(f'{k}={params[k]}' for k in sorted(params))}"
        )
        if ttl:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return list(cached)
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                resp = await asyncio.wait_for(self._client.get(path, params=params), 15.0)
            except (httpx.HTTPError, TimeoutError, asyncio.TimeoutError) as exc:
                last_exc = exc
                if attempt < max_retries:
                    await asyncio.sleep(min(1.5**attempt, 4.0))
                    continue
                raise
            if resp.status_code == 200:
                payload = resp.json()
                if not isinstance(payload, dict) or str(payload.get("code")) != "0":
                    msg = payload.get("msg") if isinstance(payload, dict) else "invalid_payload"
                    raise ValueError(f"OKX API error: {msg}")
                rows = payload.get("data")
                if not isinstance(rows, list):
                    raise ValueError("OKX API data is not a list")
                if ttl:
                    self._cache.set(cache_key, rows, ttl)
                return rows
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                retry_after = parse_retry_after(resp.headers.get("Retry-After"))
                await asyncio.sleep(min(retry_after or 1.5**attempt, 8.0))
                continue
            resp.raise_for_status()
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"OKX 请求失败: {path}")

    async def instruments(self, inst_id: str | None = None) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"instType": self.inst_type}
        if inst_id:
            params["instId"] = inst_id
        rows = await self._get(
            "/api/v5/public/instruments", params, ttl=3600 if not inst_id else 60
        )
        return [row for row in rows if isinstance(row, dict)]

    async def symbol_catalog(self) -> list[dict[str, str]]:
        rows = await self.instruments()
        items: list[dict[str, str]] = []
        seen: set[str] = set()
        for row in rows:
            if row.get("state") != "live":
                continue
            inst_id = row.get("instId")
            if not isinstance(inst_id, str) or not inst_id or inst_id in seen:
                continue
            if self.market == "fapi":
                if row.get("ctType") != "linear" or row.get("settleCcy") != "USDT":
                    continue
                base = row.get("ctValCcy")
                quote = "USDT"
            else:
                if row.get("quoteCcy") != "USDT":
                    continue
                base = row.get("baseCcy")
                quote = "USDT"
            if not isinstance(base, str) or not base:
                continue
            seen.add(inst_id)
            symbol = f"{base.upper()}USDT"
            items.append(
                {
                    "symbol": symbol,
                    "instrument_id": inst_id,
                    "venue": "okx",
                    "base_asset": base.upper(),
                    "quote_asset": quote,
                    "name": _COMMON_NAMES.get(base.upper(), base.upper()),
                    "market": self.market,
                }
            )
        priority = {"BTCUSDT": 0, "ETHUSDT": 1, "SOLUSDT": 2, "BNBUSDT": 3}
        items.sort(key=lambda r: (priority.get(r["symbol"], 99), r["symbol"], r["instrument_id"]))
        return items

    async def resolve_instrument(
        self, symbol: str, instrument_id: str | None = None
    ) -> tuple[str, dict[str, Any] | None]:
        clean_symbol = symbol.upper()
        if instrument_id:
            inst_id = instrument_id.upper()
            rows = await self.instruments(inst_id)
            meta = next((r for r in rows if r.get("instId") == inst_id), None)
            return inst_id, meta
        base = (
            clean_symbol[:-4]
            if clean_symbol.endswith("USDT") and len(clean_symbol) > 4
            else clean_symbol
        )
        default_inst = f"{base}-USDT-SWAP" if self.market == "fapi" else f"{base}-USDT"
        rows = await self.instruments(default_inst)
        meta = next((r for r in rows if r.get("instId") == default_inst), None)
        if meta is not None:
            return default_inst, meta
        catalog = await self.symbol_catalog()
        matched = next((item for item in catalog if item["symbol"] == clean_symbol), None)
        if matched:
            rows = await self.instruments(matched["instrument_id"])
            meta = next((r for r in rows if r.get("instId") == matched["instrument_id"]), None)
            return matched["instrument_id"], meta
        return default_inst, None

    async def klines(self, inst_id: str, interval: str, limit: int = 201) -> list[Any]:
        bar, _ = _OKX_BARS[interval]
        return await self._get(
            "/api/v5/market/candles",
            {"instId": inst_id, "bar": bar, "limit": str(limit)},
            ttl=10,
        )

    async def raw_ticker(self, inst_id: str) -> dict[str, Any]:
        rows = await self._get(_TICKER_PATH, {"instId": inst_id}, ttl=5)
        if not rows or not isinstance(rows[0], dict):
            raise ValueError(f"OKX ticker 缺失: {inst_id}")
        return rows[0]

    async def ticker_24h(self, symbol: str, *, instrument_id: str | None = None) -> dict[str, Any]:
        inst_id, _ = await self.resolve_instrument(symbol, instrument_id)
        tick = await self.raw_ticker(inst_id)
        return _normalize_ticker(tick, swap=self.has_derivatives)

    async def funding_rate(self, inst_id: str) -> dict[str, Any]:
        rows = await self._get(_FUNDING_RATE_PATH, {"instId": inst_id}, ttl=10)
        return rows[0] if rows and isinstance(rows[0], dict) else {}

    async def funding_rate_history(self, inst_id: str, limit: int = 1) -> list[dict[str, Any]]:
        rows = await self._get(
            _FUNDING_RATE_HISTORY_PATH, {"instId": inst_id, "limit": str(limit)}, ttl=60
        )
        return [r for r in rows if isinstance(r, dict)]

    async def mark_price(self, inst_id: str) -> dict[str, Any]:
        rows = await self._get(_MARK_PRICE_PATH, {"instType": "SWAP", "instId": inst_id}, ttl=10)
        return rows[0] if rows and isinstance(rows[0], dict) else {}

    async def open_interest(self, inst_id: str) -> dict[str, Any]:
        rows = await self._get(_OPEN_INTEREST_PATH, {"instType": "SWAP", "instId": inst_id}, ttl=30)
        return rows[0] if rows and isinstance(rows[0], dict) else {}

    async def open_interest_hist(
        self, inst_id: str, period: str = "1H", limit: int = 12
    ) -> list[Any]:
        return await self._get(
            "/api/v5/rubik/stat/contracts/open-interest-history",
            {"instId": inst_id, "period": period, "limit": str(limit)},
            ttl=60,
        )

    async def long_short_ratio_hist(
        self, inst_id: str, period: str = "1H", limit: int = 12
    ) -> list[Any]:
        return await self._get(
            _LONG_SHORT_RATIO_PATH,
            {"instId": inst_id, "period": period, "limit": str(limit)},
            ttl=60,
        )


def _normalize_ticker(tick: dict[str, Any], *, swap: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for src, dst in (("last", "lastPrice"), ("high24h", "highPrice"), ("low24h", "lowPrice")):
        if _to_float(tick.get(src)) is not None:
            out[dst] = str(tick[src])
    vol_key = "volCcy24h" if swap else "vol24h"
    if _to_float(tick.get(vol_key)) is not None:
        out["volume"] = str(tick[vol_key])
    if not swap and _to_float(tick.get("volCcy24h")) is not None:
        out["quoteVolume"] = str(tick["volCcy24h"])
    try:
        last_dec = Decimal(str(tick.get("last", "")))
        open_dec = Decimal(str(tick.get("open24h", "")))
        if last_dec.is_finite() and open_dec.is_finite() and open_dec > 0:
            pct = (last_dec / open_dec - Decimal(1)) * Decimal(100)
            out["priceChangePercent"] = f"{pct:.3f}"
    except (InvalidOperation, ZeroDivisionError):
        pass
    return out


def _parse_okx_candles(raw: Any, *, seconds: int, swap: bool) -> tuple[list[Kline], int]:
    if not isinstance(raw, list):
        return [], 1
    klines: list[Kline] = []
    skipped = 0
    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) < 9:
            skipped += 1
            continue
        if str(row[8]) != "1":
            continue
        open_time = _to_int(row[0])
        values = [
            _to_float(row[1]),
            _to_float(row[2]),
            _to_float(row[3]),
            _to_float(row[4]),
            _to_float(row[6 if swap else 5]),
        ]
        if open_time is None or any(v is None for v in values):
            skipped += 1
            continue
        klines.append(
            Kline(
                open_time=open_time,
                open=values[0],  # type: ignore[arg-type]
                high=values[1],  # type: ignore[arg-type]
                low=values[2],  # type: ignore[arg-type]
                close=values[3],  # type: ignore[arg-type]
                volume=values[4],  # type: ignore[arg-type]
                close_time=open_time + seconds * 1000 - 1,
            )
        )
    klines.sort(key=lambda k: k.open_time)
    return klines, skipped


async def build_okx_market_snapshot(
    client: OkxRestClient,
    symbol: str,
    intervals: Sequence[str] = DEFAULT_INTERVALS,
    *,
    instrument_id: str | None = None,
) -> MarketSnapshot:
    symbol = symbol.upper()
    intervals = tuple(iv for iv in intervals if iv in _OKX_BARS)
    inst_id, meta = await client.resolve_instrument(symbol, instrument_id)
    base_asset = (
        str(meta.get("ctValCcy") if client.has_derivatives else meta.get("baseCcy"))
        if isinstance(meta, dict)
        and (meta.get("ctValCcy") if client.has_derivatives else meta.get("baseCcy"))
        else (symbol[:-4] if symbol.endswith("USDT") and len(symbol) > 4 else None)
    )
    quote_asset = (
        str(meta.get("settleCcy") if client.has_derivatives else meta.get("quoteCcy"))
        if isinstance(meta, dict)
        and (meta.get("settleCcy") if client.has_derivatives else meta.get("quoteCcy"))
        else ("USDT" if symbol.endswith("USDT") else None)
    )

    def endpoint_url(path: str, **params: str) -> str:
        return f"{client.base_url}{path}?{urlencode(params)}"

    ticker_url = endpoint_url(_TICKER_PATH, instId=inst_id)
    snapshot = MarketSnapshot(
        symbol=symbol,
        market=client.market,
        venue="okx",
        instrument_id=inst_id,
        base_asset=base_asset,
        quote_asset=quote_asset,
        source_url=ticker_url,
        fetched_at=datetime.now(timezone.utc),
    )

    kline_coros = [client.klines(inst_id, iv) for iv in intervals]
    deriv_coros = (
        [
            client.mark_price(inst_id),
            client.funding_rate(inst_id),
            client.funding_rate_history(inst_id, limit=1),
            client.open_interest(inst_id),
            client.open_interest_hist(inst_id),
            client.long_short_ratio_hist(inst_id),
        ]
        if client.has_derivatives
        else []
    )
    results = await asyncio.gather(
        *kline_coros, *deriv_coros, client.raw_ticker(inst_id), return_exceptions=True
    )

    n = len(intervals)
    for iv, res in zip(intervals, results[:n], strict=True):
        if isinstance(res, BaseException):
            snapshot.errors.append(f"klines[{iv}]: {res}")
        else:
            _, seconds = _OKX_BARS[iv]
            parsed, skipped = _parse_okx_candles(res, seconds=seconds, swap=client.has_derivatives)
            snapshot.klines[iv] = parsed
            if skipped:
                snapshot.errors.append(f"klines[{iv}]: skipped_invalid_rows: {skipped}")

    if client.has_derivatives:
        mark_res, fund_res, fund_hist_res, oi_res, oi_hist_res, lsr_res = results[n : n + 6]
        mark_px = _to_float(mark_res.get("markPx")) if isinstance(mark_res, dict) else None
        if isinstance(mark_res, BaseException):
            snapshot.errors.append(f"markPrice: {mark_res}")
        elif mark_px is None:
            snapshot.errors.append("markPrice: invalid_or_missing_value")
        else:
            snapshot.funding.mark_price = mark_px
            snapshot.source_urls["mark_price"] = endpoint_url(
                _MARK_PRICE_PATH, instType="SWAP", instId=inst_id
            )

        realized_rate = None
        if isinstance(fund_hist_res, BaseException):
            snapshot.errors.append(f"fundingRateHistory: {fund_hist_res}")
        elif (
            isinstance(fund_hist_res, list) and fund_hist_res and isinstance(fund_hist_res[0], dict)
        ):
            realized_rate = _to_float(fund_hist_res[0].get("realizedRate"))

        snapshot.funding.last_funding_rate = realized_rate
        if realized_rate is not None:
            snapshot.source_urls["funding_rate_history"] = endpoint_url(
                _FUNDING_RATE_HISTORY_PATH, instId=inst_id, limit="1"
            )

        if isinstance(fund_res, BaseException):
            snapshot.errors.append(f"fundingRate: {fund_res}")
        elif isinstance(fund_res, dict):
            snapshot.funding.forecast_funding_rate = _to_float(fund_res.get("fundingRate"))
            snapshot.funding.next_funding_time = _to_int(fund_res.get("fundingTime"))
            settled_fallback = _to_float(fund_res.get("settFundingRate"))
            snapshot.funding.last_funding_rate = (
                realized_rate if realized_rate is not None else settled_fallback
            )
            if snapshot.funding.last_funding_rate is None:
                snapshot.errors.append("fundingRate: missing_settled_rate")
            if (
                snapshot.funding.forecast_funding_rate is not None
                or snapshot.funding.next_funding_time is not None
                or (realized_rate is None and settled_fallback is not None)
            ):
                snapshot.source_urls["funding_rate"] = endpoint_url(
                    _FUNDING_RATE_PATH, instId=inst_id
                )
        else:
            snapshot.errors.append("fundingRate: invalid_payload")

        if isinstance(oi_res, BaseException):
            snapshot.errors.append(f"openInterest: {oi_res}")
        elif isinstance(oi_res, dict):
            snapshot.open_interest = _to_float(oi_res.get("oiCcy"))
            if snapshot.open_interest is None:
                snapshot.errors.append("openInterest: invalid_value")
            else:
                snapshot.source_urls["open_interest"] = endpoint_url(
                    _OPEN_INTEREST_PATH, instType="SWAP", instId=inst_id
                )
        else:
            snapshot.errors.append("openInterest: invalid_payload")

        if isinstance(oi_hist_res, BaseException):
            snapshot.errors.append(f"openInterestHist: {oi_hist_res}")
        elif isinstance(oi_hist_res, list):
            parsed_oi: list[dict[str, Any]] = []
            for row in oi_hist_res:
                if not isinstance(row, (list, tuple)) or len(row) < 3:
                    continue
                ts = _to_int(row[0])
                oi_coin = _to_float(row[2])
                if ts is None or oi_coin is None:
                    continue
                parsed_oi.append({"timestamp": ts, "sumOpenInterest": str(row[2])})
            parsed_oi.sort(key=lambda item: int(item["timestamp"]))
            snapshot.open_interest_hist = parsed_oi[-12:]

        if isinstance(lsr_res, BaseException):
            snapshot.errors.append(f"longShortRatio: {lsr_res}")
        elif isinstance(lsr_res, list):
            parsed_lsr: list[LongShortRatio] = []
            for row in lsr_res:
                if not isinstance(row, (list, tuple)) or len(row) < 2:
                    continue
                ts = _to_int(row[0])
                ratio = _to_float(row[1])
                if ts is None or ratio is None:
                    continue
                parsed_lsr.append(LongShortRatio(timestamp=ts, long_short_ratio=ratio))
            parsed_lsr.sort(key=lambda item: item.timestamp)
            snapshot.long_short_ratio = parsed_lsr[-12:]
            if snapshot.long_short_ratio:
                snapshot.source_urls["long_short_ratio"] = endpoint_url(
                    _LONG_SHORT_RATIO_PATH, instId=inst_id, period="1H", limit="12"
                )

    ticker_res = results[-1]
    if isinstance(ticker_res, BaseException):
        snapshot.errors.append(f"ticker24h: {ticker_res}")
    elif isinstance(ticker_res, dict):
        snapshot.ticker_24h = _normalize_ticker(ticker_res, swap=client.has_derivatives)
        if snapshot.ticker_24h:
            snapshot.source_urls["ticker"] = ticker_url
        expected_keys = 5 if client.has_derivatives else 6
        if len(snapshot.ticker_24h) < expected_keys:
            snapshot.errors.append("ticker24h: invalid_or_missing_value")
    else:
        snapshot.errors.append("ticker24h: invalid_payload")

    snapshot.fetched_at = datetime.now(timezone.utc)
    return snapshot
