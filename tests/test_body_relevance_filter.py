import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from binance_agent.intel.body_filter import (
    screen_official_body_relevance,
    screen_official_documents,
)
from binance_agent.intel.evidence import make_evidence_id, validate_fact_citation
from binance_agent.intel.models import EvidenceDocument, FactCard

_OUTPUT = Path(__file__).resolve().parents[1] / "output"
_REAL = _OUTPUT / "flow-real-model-20261126"
_HOLDOUT = _OUTPUT / "flow-remediation-20261126" / "holdout-inputs.json"
_TREASURY_CASES = ("jy0364", "jy0768", "jy0916", "jy1006", "jy1193", "jy1933")
_HAS_REAL_CORPUS = (_REAL / "recent-inputs.json").is_file() and all(
    (_REAL / f"input-{cid}.json").is_file() for cid in _TREASURY_CASES
)
_HAS_HOLDOUT_CORPUS = _HOLDOUT.is_file()
_FED_RELEASE = "monetary20261124a.htm"
_LIVE_RELEVANT = {"2026-118", "2026-116", "2026-115", "2026-113"}
_LIVE_REJECTED = {"2026-117", "2026-114"}


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _release_id(url: str) -> str:
    slug = urlsplit(url).path.rsplit("/", 1)[-1]
    sec = re.match(r"2026-\d+", slug)
    return sec[0] if sec else slug


def _documents(case: dict) -> list[EvidenceDocument]:
    documents = []
    for row in case["bodies"].values():
        text = row["text"]
        assert text.strip(), row["url"]
        fields = {"level": "body", **row}
        if "evidence_id" not in fields:
            fields["evidence_id"] = make_evidence_id(
                url=row["url"], source=row["source"], title=row["title"], text=text, level="body"
            )
        document = EvidenceDocument.model_validate(fields)
        assert document.status == "available" and document.level == "body"
        assert document.text == text
        documents.append(document)
    return documents


def _replay(case: dict, *, accepted: set[str], rejected: set[str]) -> None:
    documents = _documents(case)
    symbol = (case.get("market") or {}).get("symbol", case["news"]["symbol"])
    kept, dropped = screen_official_documents(
        question=case["question"], symbol=symbol, documents=documents
    )
    assert [_release_id(doc.url) for doc in kept] == [
        _release_id(doc.url) for doc in documents if _release_id(doc.url) in accepted
    ]
    assert {_release_id(doc.url) for doc in kept} == accepted
    assert [_release_id(doc.url) for doc, _ in dropped] == [
        _release_id(doc.url) for doc in documents if _release_id(doc.url) in rejected
    ]
    assert {_release_id(doc.url) for doc, _ in dropped} == rejected
    for doc, decision in dropped:
        assert not decision.relevant and not decision.matched_signals
        assert decision.statement == (
            f"已读官方正文（{doc.title}），正文未涉及当前问句关注的资产、加密活动或指定监管处置对象。"  # noqa: RUF001
        )
        assert 20 <= len(decision.quote) <= 280
        assert decision.quote in doc.text[:1500]
        fact = FactCard(
            fact_id="irrelevant",
            event_id="",
            task_id="",
            statement=decision.statement,
            evidence_id=doc.evidence_id,
            quote=decision.quote,
        )
        assert validate_fact_citation(fact, {doc.evidence_id: doc})["citation_valid"]


@pytest.mark.skipif(
    not _HAS_REAL_CORPUS,
    reason="requires local unredistributable output/ replay corpus",
)
@pytest.mark.parametrize(
    ("case_id", "accepted", "rejected"),
    [
        ("jy0364", {"jy0364"}, {"jy0363", "jy0365"}),  # SUEX
        ("jy0768", {"jy0768"}, {"jy0767", "jy0769"}),  # Blender.io
        ("jy0916", {"jy0916"}, {"jy0915", "jy0917"}),  # Tornado Cash
        ("jy1006", {"jy1006"}, {"jy1005", "jy1007"}),  # Bittrex
        ("jy1193", {"jy1193"}, {"jy1192", "jy1194"}),  # Bitzlato
        ("jy1933", {"jy1933", "jy1934"}, {"jy1932"}),  # Sinbad.io and a blockchain speech
    ],
)
def test_replays_treasury_cases(case_id, accepted, rejected):
    _replay(_read(_REAL / f"input-{case_id}.json"), accepted=accepted, rejected=rejected)


@pytest.mark.skipif(
    not _HAS_REAL_CORPUS,
    reason="requires local unredistributable output/ replay corpus",
)
@pytest.mark.parametrize("case_id", ["recent_spot", "recent_topic"])
def test_replays_recent_sec_and_fed(case_id):
    case = next(case for case in _read(_REAL / "recent-inputs.json") if case["case"] == case_id)
    _replay(case, accepted={"2026-118"}, rejected={_FED_RELEASE})


@pytest.mark.skipif(
    not _HAS_REAL_CORPUS,
    reason="requires local unredistributable output/ replay corpus",
)
@pytest.mark.parametrize(
    ("question", "expected_signal"),
    [
        ("这份公告是否涉及加密资产或比特币?", None),
        ("这次美联储会议讨论了什么?", "federal reserve"),
        ("这份公告如何解释贴现率?", "discount rate"),
        ("利率和货币政策对 BTC 有何影响?", "federal reserve"),
    ],
)
def test_recent_spot_fed_relevance_depends_on_question(question, expected_signal):
    case = next(
        case for case in _read(_REAL / "recent-inputs.json") if case["case"] == "recent_spot"
    )
    doc = next(doc for doc in _documents(case) if _release_id(doc.url) == _FED_RELEASE)
    decision = screen_official_body_relevance(question=question, symbol="BTCUSDT", document=doc)
    assert decision.relevant is (expected_signal is not None)
    if expected_signal is None:
        assert decision.quote in doc.text
    else:
        assert expected_signal in decision.matched_signals


@pytest.mark.skipif(
    not _HAS_HOLDOUT_CORPUS,
    reason="requires local unredistributable output/ holdout corpus",
)
@pytest.mark.parametrize(
    ("case_id", "accepted", "rejected"),
    [
        ("holdout_cftc_9280", {"9280-26"}, {"9279-26", "9281-26"}),  # Goliath Ventures
        ("holdout_cftc_9264", {"9264-26"}, {"9263-26", "9265-26"}),  # Argent Capital
        ("holdout_cftc_9280_neighbours", set(), {"9279-26", "9281-26"}),
        ("live_binance_vision_spot", _LIVE_RELEVANT, _LIVE_REJECTED),
        ("live_okx_swap", _LIVE_RELEVANT, _LIVE_REJECTED),
    ],
)
def test_replays_holdout_and_live_cases(case_id, accepted, rejected):
    _replay(_read(_HOLDOUT)[case_id], accepted=accepted, rejected=rejected)


@pytest.mark.parametrize(
    ("question", "symbol", "title", "text", "signals"),
    [
        (
            "CFTC 对goliath采取了什么措施?",
            "",
            "GOLIATH announcement",
            "Court notice.",
            ("goliath",),
        ),
        ("查 Argent Capital 案", "", "Court notice", "The court heard ARGENT.", ("argent",)),
        ("查公告 9264-26", "", "", "Release number 9264-26.", ("9264-26",)),
        ("查公告 jy0364", "", "", "Release JY0364.", ("jy0364",)),
        ("价格如何?", "SOLUSDT", "", "The agency discussed Solana.", ("solana",)),
        ("价格如何?", "BTCUSDT", "BTCUSDT", "A report.", ("btcusdt",)),
        ("价格如何?", "BTCUSDT", "", "Subcrypto, wrappedBTC, and BTCUSDT123.", ()),
        (
            "CFTC Treasury SEC OFAC FinCEN Exchange Commission Enforcement Fraud BTC USDT USD US",
            "BTCUSDT",
            "CFTC Enforcement",
            "The Treasury and SEC discussed fraud at a commission hearing about an exchange.",
            (),
        ),
        (
            "加密资产及股指期货商品池欺诈",
            "BTCUSDT",
            "",
            "The commodity pool reported equity index futures positions.",
            ("commodity pool", "equity index futures"),
        ),
        (
            "加密资产及股指期货商品池欺诈",
            "BTCUSDT",
            "",
            "The agency settled a commodity pool fraud case.",
            (),
        ),
        ("代币化议题", "", "", f"{'Nothing. ' * 200}The shares were tokenized.", ("tokenized",)),
    ],
)
def test_relevance_signal_boundaries(question, symbol, title, text, signals):
    doc = EvidenceDocument(evidence_id="e", level="body", title=title, text=text)
    decision = screen_official_body_relevance(question=question, symbol=symbol, document=doc)
    assert decision.relevant is bool(signals)
    assert decision.matched_signals == signals


@pytest.mark.parametrize(
    ("status", "text"), [("failed", "Something."), ("unavailable", ""), ("available", " \n")]
)
def test_unavailable_or_empty_body_passes_through(status, text):
    doc = EvidenceDocument(evidence_id="e", level="body", status=status, text=text)
    decision = screen_official_body_relevance(question="", symbol="BTCUSDT", document=doc)
    assert decision.relevant
    assert decision.reason == "unavailable_or_empty_pass_through"


@pytest.mark.parametrize(
    ("text", "quote"),
    [
        (
            "\nShort. The U.S. Treasury released its statement today. Other details follow.",
            "The U.S. Treasury released its statement today.",
        ),
        (
            "\n\nA complete opening line without punctuation\nMore details.",
            "A complete opening line without punctuation",
        ),
        ("x" * 2490 + "\nThis line extends beyond the quote window.", ""),
    ],
)
def test_irrelevant_quote_comes_from_a_complete_opening_sentence_or_line(text, quote):
    doc = EvidenceDocument(evidence_id="e", level="body", text=text)
    decision = screen_official_body_relevance(question="", symbol="BTCUSDT", document=doc)
    assert not decision.relevant
    assert decision.quote == quote
