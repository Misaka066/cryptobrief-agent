"""只读探测行情入口与官方监管源的网络可用性。"""

from __future__ import annotations

import asyncio
import ipaddress
import re
import ssl
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Protocol

import httpx

from ..intel.content import Resolver, resolve_public_ips, validate_public_url

_MARKET_PROBES = {
    "binance_fapi": "https://fapi.binance.com/fapi/v1/ticker/24hr?symbol=BTCUSDT",
    "binance_api": "https://api.binance.com/api/v3/ticker/24hr?symbol=BTCUSDT",
    "binance_vision_spot": "https://data-api.binance.vision/api/v3/ticker/24hr?symbol=BTCUSDT",
    "okx_swap": "https://www.okx.com/api/v5/market/ticker?instId=BTC-USDT-SWAP",
    "okx_spot": "https://www.okx.com/api/v5/market/ticker?instId=BTC-USDT",
}
_OFFICIAL_PROBES = {
    host: f"https://{host}/"
    for host in (
        "home.treasury.gov",
        "ofac.treasury.gov",
        "www.fincen.gov",
        "www.sec.gov",
        "www.cftc.gov",
    )
}
_DEFAULT_PROBES = {**_MARKET_PROBES, **_OFFICIAL_PROBES}
_TLS_ERROR = re.compile(
    r"\[(?:ssl|tls):|\bsslerror\b|\b(?:ssl|tls)\s+(?:error|eof|handshake|alert)\b"
    r"|unexpected_eof_while_reading|eof occurred in violation of protocol"
    r"|certificate verify failed",
    re.IGNORECASE,
)


class _HttpGetter(Protocol):
    async def __call__(
        self, url: str, *, resolved_ips: tuple[str, ...], timeout: float, proxy: str | None
    ) -> int: ...


async def _get_status(
    url: str, *, resolved_ips: tuple[str, ...], timeout: float, proxy: str | None
) -> int:
    original = httpx.URL(url)
    # Explicit proxy routing matches the app's fixed market URLs. Use the same
    # Host and SNI pinning as HttpxPinnedTransport for direct probes.
    target = original if proxy else original.copy_with(host=resolved_ips[0])
    async with (
        httpx.AsyncClient(proxy=proxy, trust_env=False, follow_redirects=False) as client,
        client.stream(
            "GET",
            target,
            headers={"Host": original.netloc.decode(), "User-Agent": "binance-agent/0.2"},
            extensions={"sni_hostname": original.host} if not proxy else None,
            timeout=timeout,
        ) as response,
    ):
        return response.status_code


def _is_tls_error(exc: BaseException) -> bool:
    while True:
        if isinstance(exc, ssl.SSLError) or _TLS_ERROR.search(str(exc)):
            return True
        if exc.__cause__ is None:
            return False
        exc = exc.__cause__


def _result(status: str, message: str, *, http_status: int | None = None) -> dict[str, Any]:
    return {"status": status, "message": message, "http_status": http_status}


def _blocked(host: str) -> dict[str, Any]:
    return _result(
        "fake_ip_blocked_by_ssrf_policy",
        f"SSRF 策略已拦截 {host} 的非公网 DNS 地址。"
        "请在代理工具中为该域名关闭 Fake-IP 或配置直连并使用真实公网 DNS 解析。",
    )


def _http_result(name: str, status: int) -> dict[str, Any]:
    if status == 200:
        return _result("ok", f"{name} 可用。", http_status=status)
    message = f"{name} 返回 HTTP {status}。"
    if name == "binance_fapi" and status == 451:
        message += "建议切换至 OKX 永续 `okx:fapi` 或更换不会返回 HTTP 451 的代理。"
    return _result(f"http_{status}", message, http_status=status)


async def _probe(
    name: str,
    url: str,
    *,
    proxy: str | None,
    timeout: float,
    resolver: Resolver,
    http_getter: _HttpGetter,
) -> dict[str, Any]:
    try:
        host = validate_public_url(url)
    except ValueError as exc:
        if str(exc) == "non_public_ip":
            return _blocked(name)
        return _result("network_error", f"{name} 的探测地址无效。")

    try:
        ips = await resolver(host)
        if not ips:
            return _result("network_error", f"{host} 的 DNS 未返回地址。")
        if any(not ipaddress.ip_address(ip).is_global for ip in ips):
            return _blocked(host)
    except ValueError as exc:
        if str(exc) == "non_public_dns_result":
            return _blocked(host)
        return _result("network_error", f"{host} 的 DNS 返回了无效地址。")
    except OSError:
        return _result("network_error", f"{host} 的本地 DNS 解析失败。请检查 DNS 配置。")

    try:
        status = await http_getter(url, resolved_ips=ips, timeout=timeout, proxy=proxy)
    except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError) as exc:
        if _is_tls_error(exc):
            return _result(
                "tls_eof_error", f"{name} 的 TLS 握手或 SSL 连接失败。请检查代理和证书配置。"
            )
        if isinstance(exc, httpx.ProxyError) and str(exc).split(maxsplit=1)[:1] == ["451"]:
            return _http_result(name, 451)
        return _result("network_error", f"{name} 请求超时或连接失败。请检查网络和代理配置。")
    return _http_result(name, status)


async def diagnose_network_connectivity(
    *,
    proxy: str | None = None,
    timeout_s: float = 6.0,
    probes: Mapping[str, str] | None = None,
    resolver: Resolver | None = None,
    http_getter: _HttpGetter | None = None,
) -> dict[str, Any]:
    """并行探测。单个目标的 DNS 与 HTTP 共用时限。

    可注入异步 DNS 解析器与返回 HTTP 状态码的异步 GET。显式代理只用于固定行情入口。
    """
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    checked_at = datetime.now(timezone.utc).isoformat()
    targets = _DEFAULT_PROBES if probes is None else dict(probes)

    async def check(name: str, url: str) -> tuple[str, dict[str, Any]]:
        try:
            result = await asyncio.wait_for(
                _probe(
                    name,
                    url,
                    proxy=proxy if url in _MARKET_PROBES.values() else None,
                    timeout=timeout_s,
                    resolver=resolver or resolve_public_ips,
                    http_getter=http_getter or _get_status,
                ),
                timeout=timeout_s,
            )
        except asyncio.TimeoutError:
            result = _result("network_error", f"{name} 的 DNS 或 HTTP 探测超时。")
        return name, result

    endpoints = dict(await asyncio.gather(*(check(name, url) for name, url in targets.items())))
    binance_ok = endpoints.get("binance_fapi", {}).get("status") == "ok"
    okx_ok = endpoints.get("okx_swap", {}).get("status") == "ok"
    messages = [entry["message"] for entry in endpoints.values() if entry["status"] != "ok"]
    if not messages:
        messages = [f"{len(endpoints)} 个探测目标均可用。" if endpoints else "没有配置探测目标。"]
    return {
        "checked_at": checked_at,
        "proxy_configured": bool(proxy),
        "endpoints": endpoints,
        "recommended_contract_venue": "okx" if not binance_ok and okx_ok else "binance",
        "summary_messages": messages,
    }
