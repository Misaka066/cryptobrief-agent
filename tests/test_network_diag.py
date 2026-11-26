import asyncio
import ssl
from datetime import datetime, timedelta
from unittest.mock import AsyncMock
from urllib.parse import urlsplit

import httpx
import pytest

from binance_agent.infra import network_diag
from binance_agent.infra.network_diag import diagnose_network_connectivity

_PUBLIC_IPS = ("1.1.1.1",)
_FAPI = "https://fapi.binance.com/fapi/v1/ticker/24hr?symbol=BTCUSDT"
_SWAP = "https://www.okx.com/api/v5/market/ticker?instId=BTC-USDT-SWAP"
_TREASURY = "https://home.treasury.gov/"


async def test_binance_http_451_recommends_okx_perpetual_and_honors_proxy():
    resolver = AsyncMock(return_value=_PUBLIC_IPS)

    async def get(url, *, resolved_ips, timeout, proxy):
        assert resolved_ips == _PUBLIC_IPS
        assert timeout == 6.0
        assert proxy == "http://private-user:secret@localhost:7890"
        return 451 if url == _FAPI else 200

    report = await diagnose_network_connectivity(
        proxy="http://private-user:secret@localhost:7890",
        probes={"binance_fapi": _FAPI, "okx_swap": _SWAP},
        resolver=resolver,
        http_getter=get,
    )
    assert report["proxy_configured"] is True
    assert report["endpoints"]["binance_fapi"]["status"] == "http_451"
    assert report["endpoints"]["binance_fapi"]["http_status"] == 451
    assert report["endpoints"]["okx_swap"]["status"] == "ok"
    assert report["recommended_contract_venue"] == "okx"
    assert any(
        "okx:fapi" in message and "OKX 永续" in message for message in report["summary_messages"]
    )
    assert "secret" not in str(report)
    assert {call.args[0] for call in resolver.await_args_list} == {
        "fapi.binance.com",
        "www.okx.com",
    }


async def test_proxy_connect_http_451_is_recognized():
    report = await diagnose_network_connectivity(
        probes={"binance_fapi": _FAPI},
        resolver=AsyncMock(return_value=_PUBLIC_IPS),
        http_getter=AsyncMock(side_effect=httpx.ProxyError("451 Unavailable For Legal Reasons")),
    )
    assert report["endpoints"]["binance_fapi"]["status"] == "http_451"
    assert report["recommended_contract_venue"] == "binance"


@pytest.mark.parametrize("ips", [("198.18.12.44",), ("1.1.1.1", "192.168.0.2"), ("fd00::1",)])
async def test_non_global_dns_is_blocked_before_http(ips):
    getter = AsyncMock(return_value=200)
    report = await diagnose_network_connectivity(
        proxy="http://localhost:7890",
        probes={"treasury": _TREASURY},
        resolver=AsyncMock(return_value=ips),
        http_getter=getter,
    )
    assert report["endpoints"]["treasury"]["status"] == "fake_ip_blocked_by_ssrf_policy"
    assert any("Fake-IP" in msg and "真实公网 DNS" in msg for msg in report["summary_messages"])
    getter.assert_not_awaited()


async def test_default_dns_policy_rejection_is_surfaced(monkeypatch):
    getaddrinfo = AsyncMock(return_value=[(2, 1, 6, "", ("198.18.5.12", 0))])
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
    getter = AsyncMock(return_value=200)
    report = await diagnose_network_connectivity(probes={"treasury": _TREASURY}, http_getter=getter)
    assert report["endpoints"]["treasury"]["status"] == "fake_ip_blocked_by_ssrf_policy"
    assert getaddrinfo.await_args.args[0] == "home.treasury.gov"
    getter.assert_not_awaited()


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ssl.SSLEOFError("closed"), "tls_eof_error"),
        (httpx.ConnectError("[SSL: UNEXPECTED_EOF_WHILE_READING]"), "tls_eof_error"),
        (httpx.ConnectTimeout("slow connection"), "network_error"),
        (httpx.ConnectError("connection refused"), "network_error"),
    ],
)
async def test_classifies_http_transport_errors(error, status):
    report = await diagnose_network_connectivity(
        probes={"treasury": _TREASURY},
        resolver=AsyncMock(return_value=_PUBLIC_IPS),
        http_getter=AsyncMock(side_effect=error),
    )
    assert report["endpoints"]["treasury"]["status"] == status
    assert report["endpoints"]["treasury"]["http_status"] is None


async def test_probe_deadline_covers_dns():
    async def resolve(host):
        await asyncio.Event().wait()
        return _PUBLIC_IPS

    getter = AsyncMock(return_value=200)
    report = await diagnose_network_connectivity(
        timeout_s=0.01, probes={"treasury": _TREASURY}, resolver=resolve, http_getter=getter
    )
    assert report["endpoints"]["treasury"]["status"] == "network_error"
    assert "超时" in report["endpoints"]["treasury"]["message"]
    getter.assert_not_awaited()


async def test_all_default_probes_ok_keep_binance():
    resolver = AsyncMock(return_value=_PUBLIC_IPS)
    getter = AsyncMock(return_value=200)
    report = await diagnose_network_connectivity(resolver=resolver, http_getter=getter)
    urls = {
        _FAPI,
        "https://api.binance.com/api/v3/ticker/24hr?symbol=BTCUSDT",
        "https://data-api.binance.vision/api/v3/ticker/24hr?symbol=BTCUSDT",
        _SWAP,
        "https://www.okx.com/api/v5/market/ticker?instId=BTC-USDT",
        _TREASURY,
        "https://ofac.treasury.gov/",
        "https://www.fincen.gov/",
        "https://www.sec.gov/",
        "https://www.cftc.gov/",
    }
    assert {call.args[0] for call in getter.await_args_list} == urls
    assert {call.args[0] for call in resolver.await_args_list} == {
        urlsplit(url).hostname for url in urls
    }
    assert len(report["endpoints"]) == 10
    assert all(entry["status"] == "ok" for entry in report["endpoints"].values())
    assert report["recommended_contract_venue"] == "binance"
    assert report["proxy_configured"] is False
    assert datetime.fromisoformat(report["checked_at"]).utcoffset() == timedelta(0)
    assert report["summary_messages"] == ["10 个探测目标均可用。"]


async def test_direct_official_probe_pins_public_ip_and_does_not_follow_redirect(monkeypatch):
    async def handle(request):
        assert request.method == "GET"
        assert request.url.host == _PUBLIC_IPS[0]
        assert request.headers["Host"] == "home.treasury.gov"
        assert request.extensions["sni_hostname"] == "home.treasury.gov"
        return httpx.Response(302, headers={"Location": "http://192.168.0.2/"})

    client_type = httpx.AsyncClient

    def client_factory(**kwargs):
        assert kwargs == {"proxy": None, "trust_env": False, "follow_redirects": False}
        return client_type(transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(network_diag.httpx, "AsyncClient", client_factory)
    report = await diagnose_network_connectivity(
        proxy="http://localhost:7890",
        probes={"treasury": _TREASURY},
        resolver=AsyncMock(return_value=_PUBLIC_IPS),
    )
    assert report["endpoints"]["treasury"]["status"] == "http_302"


def _read_ui_files() -> tuple[str, str]:
    from pathlib import Path

    ui_dir = Path(__file__).resolve().parents[1] / "src" / "binance_agent" / "desktop" / "ui"
    return (
        (ui_dir / "index.html").read_text(encoding="utf-8"),
        (ui_dir / "app.js").read_text(encoding="utf-8"),
    )


async def test_diagnostics_network_route_and_ui_controls(tmp_path, monkeypatch):
    from binance_agent.app.server import create_app
    from binance_agent.infra.settings import Settings

    monkeypatch.setenv("BINANCE_AGENT_DATA_DIR", str(tmp_path))
    settings = Settings(profile="default")
    settings.network.proxy = "http://127.0.0.1:7890"
    app = create_app(settings)
    seen: list[dict[str, object]] = []

    async def fake_diag(*, proxy=None, timeout_s=6.0):
        seen.append({"proxy": proxy, "timeout_s": timeout_s})
        return {
            "checked_at": "2026-11-26T00:00:00+00:00",
            "proxy_configured": bool(proxy),
            "endpoints": {
                "binance_fapi": {"status": "http_451", "message": "HTTP 451", "http_status": 451},
                "okx_swap": {"status": "ok", "message": "okx_swap 可用。", "http_status": 200},
            },
            "recommended_contract_venue": "okx",
            "summary_messages": ["binance_fapi HTTP 451"],
        }

    app.state.network_diagnostics_fn = fake_diag
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000"
        ) as client,
    ):
        resp = await client.get("/diagnostics/network?timeout_s=3.5")
    assert resp.status_code == 200
    assert seen == [{"proxy": "http://127.0.0.1:7890", "timeout_s": 3.5}]
    assert resp.json()["recommended_contract_venue"] == "okx"

    html, js = _read_ui_files()
    assert 'id="switch-okx-fapi"' in html
    assert 'id="run-network-diag"' in html
    assert 'id="network-diag-output"' in html
    assert "switch-okx-fapi" in js and "okx:fapi" in js
    assert "/diagnostics/network" in js and "network-diag-output" in js
