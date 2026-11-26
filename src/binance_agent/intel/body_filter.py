"""为调用方提供的官方正文执行确定性相关性预筛。"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import EvidenceDocument

_FLAGS = re.IGNORECASE | re.ASCII
_ASSET_NAMES = {
    "ada": ("cardano",),
    "avax": ("avalanche",),
    "bch": ("bitcoin cash",),
    "bnb": ("binance coin",),
    "btc": ("bitcoin",),
    "doge": ("dogecoin",),
    "eth": ("ether", "ethereum"),
    "link": ("chainlink",),
    "ltc": ("litecoin",),
    "sol": ("solana",),
    "trx": ("tron",),
    "xrp": ("ripple",),
}
_QUOTE_SUFFIX = re.compile(r"(?<=\w)[-_/]?(?:usdt|usdc|fdusd|busd|usd|eur)$")

# Signals are stable labels. Patterns also accept common inflections and hyphenation.
_DOMAIN_SIGNALS = {
    "bitcoin": r"bitcoin",
    "btc": r"btc",
    "ether": r"ether",
    "ethereum": r"ethereum",
    "crypto": r"crypto",
    "cryptocurrency": r"cryptocurrenc(?:y|ies)",
    "crypto asset": r"crypto[\s-]+assets?",
    "virtual currency": r"virtual[\s-]+currenc(?:y|ies)",
    "digital asset": r"digital[\s-]+assets?",
    "stablecoin": r"stablecoins?",
    "blockchain": r"blockchains?",
    "tokenized": r"tokenized",
    "tokenizing": r"tokenizing",
    "tokenization": r"tokenization",
    "mixer": r"mixers?",
    "tumbler": r"tumblers?",
    "defi": r"defi",
    "web3": r"web3",
    "ransomware": r"ransomware",
    "virtual asset": r"virtual[\s-]+assets?",
    "darknet market": r"darknet[\s-]+markets?",
    "wallet address": r"wallet[\s-]+address(?:es)?",
}
_QUESTION_TOKEN = re.compile(r"\b[a-z0-9]+(?:[-_][a-z0-9]+)*\b", _FLAGS)
_CASE_NUMBER = re.compile(r"(?:[a-z]+[0-9]{2,}|[0-9]{3,}-[0-9]{2,})", _FLAGS)
_GENERIC_TOKENS = frozenset(
    """
    cftc sec ofac fincen btc usdt usdc usd us usa doj
    treasury exchange commission enforcement fraud agency agencies bank board committee department
    company capital management ventures markets group corporation incorporated limited llc inc ltd
    charges charged charge against announced announces report press release latest new update
    settlement settled settles order court financial retail trading traders investor investors
    actions filed filing regulators regulator complaint alleged alleges analysis
    american united states cryptocurrency crypto assets asset digital virtual currency case policy
    interest rate rates federal reserve fed fomc monetary discount commodity pool equity index futures
    what which where when whose who how why are was were does did has have can could would should
    the this that these those with about and for from into over under after before please explain
    """.split()  # noqa: SIM905
)
_CJK_BEFORE = re.compile(r"[\u4e00-\u9fff]\s*$")
_CJK_AFTER = re.compile(r"\s*[\u4e00-\u9fff]")
_FED_QUESTION = re.compile(
    r"美联储|联邦储备|利率|货币政策|加息|降息"
    r"|\b(?:federal\s+reserve|fed|fomc|interest\s+rates?|monetary\s+policy)\b",
    _FLAGS,
)
_DISCOUNT_QUESTION = re.compile(r"贴现率|\bdiscount[\s-]+rates?\b", _FLAGS)
_SENTENCE_END = re.compile(r"""[.!?]["'”’)]*(?=\s|$)|[。！？][”’）]*""")  # noqa: RUF001
_ABBREVIATION = re.compile(
    r"\b(?:(?:[a-z]\.)+|(?:mr|mrs|ms|dr|prof|inc|ltd|co|corp|st|no|vs"
    r"|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.)$",
    _FLAGS,
)
_BOILERPLATE_HEADER = re.compile(
    r"(?:release\s+(?:number|no\.?)\s*:?\s*[a-z0-9-]+"
    r"|for immediate release|press release|media advisory"
    r"|(?:u\.s\.\s+)?department of (?:the )?treasury"
    r"|commodity futures trading commission|cftc"
    r"|[a-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}"
    r"|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4})[.!?:]?",
    _FLAGS,
)


@dataclass(frozen=True, slots=True)
class BodyScreenDecision:
    relevant: bool
    reason: str
    matched_signals: tuple[str, ...]
    statement: str
    quote: str


def _bounded(pattern: str) -> re.Pattern[str]:
    return re.compile(rf"\b(?:{pattern})\b", _FLAGS)


_DOMAIN_PATTERNS = {label: _bounded(pattern) for label, pattern in _DOMAIN_SIGNALS.items()}
_COMMODITY_POOL = _bounded(r"commodity[\s-]+pools?")
_EQUITY_INDEX_FUTURES = _bounded(r"equity[\s-]+index[\s-]+futures")
_DISCOUNT_RATE = _bounded(r"discount[\s-]+rates?")
_FEDERAL_RESERVE = _bounded(r"federal[\s-]+reserve")


def _question_entities(question: str) -> tuple[str, ...]:
    entities: dict[str, None] = {}
    for match in _QUESTION_TOKEN.finditer(question):
        word = match[0]
        normalized = word.lower()
        if len(word) < 3 or normalized in _GENERIC_TOKENS:
            continue
        # Proper-name casing and English terms embedded in Chinese both signal
        # an entity. Release/case identifiers also survive case folding.
        if _CASE_NUMBER.fullmatch(word) or (
            word.isalpha()
            and (
                not word.islower()
                or _CJK_BEFORE.search(question[: match.start()])
                or _CJK_AFTER.match(question[match.end() :])
                or word == question.strip()
            )
        ):
            entities[normalized] = None
    return tuple(entities)


def _opening_quote(text: str) -> str:
    """Select a verbatim opening sentence or line, or return empty if none fits."""
    window = text[:2500]
    lines = window.splitlines(keepends=True)
    fallback = None
    for index, line in enumerate(lines):
        at_cut = index == len(lines) - 1 and len(window) < len(text) and line == line.rstrip("\r\n")
        if at_cut and text[len(window)] in "\r\n":
            at_cut = False
        whole_line = line.strip()
        if not whole_line:
            continue
        if fallback is None:
            fallback = whole_line if not at_cut and len(whole_line) <= 280 else ""
        if _BOILERPLATE_HEADER.fullmatch(whole_line):
            continue
        start = 0
        for ending in _SENTENCE_END.finditer(line):
            end = ending.end()
            if at_cut and end == len(line) and not text[len(window)].isspace():
                continue
            if _ABBREVIATION.search(line[start:end]):
                continue
            sentence = line[start:end].strip()
            if (
                20 <= len(sentence) <= 280
                and len(_QUESTION_TOKEN.findall(sentence)) >= 4
                and not _BOILERPLATE_HEADER.fullmatch(sentence)
            ):
                return sentence
            start = end
    return fallback or ""


def screen_official_body_relevance(
    *, question: str, symbol: str, document: EvidenceDocument
) -> BodyScreenDecision:
    """使用标题和完整正文筛查一篇官方文档。拒绝理由的引文取自正文开头。"""
    if document.status != "available" or not document.text.strip():
        return BodyScreenDecision(True, "unavailable_or_empty_pass_through", (), "", "")

    def appears(pattern: re.Pattern[str]) -> bool:
        return bool(pattern.search(document.title) or pattern.search(document.text))

    pair = symbol.strip().lower()
    base = _QUOTE_SUFFIX.sub("", pair.removesuffix("-swap"))
    signals = {
        term: None
        for term in (pair, base, *_ASSET_NAMES.get(base, ()), *_question_entities(question))
        if term and appears(_bounded(re.escape(term)))
    }
    signals.update((label, None) for label, pattern in _DOMAIN_PATTERNS.items() if appears(pattern))
    if (
        ("商品池" in question or _COMMODITY_POOL.search(question))
        and ("股指期货" in question or _EQUITY_INDEX_FUTURES.search(question))
        and appears(_COMMODITY_POOL)
        and appears(_EQUITY_INDEX_FUTURES)
    ):
        signals.update({"commodity pool": None, "equity index futures": None})
    if _DISCOUNT_QUESTION.search(question) and appears(_DISCOUNT_RATE):
        signals["discount rate"] = None
    if _FED_QUESTION.search(question) and appears(_FEDERAL_RESERVE):
        signals["federal reserve"] = None
    if signals:
        return BodyScreenDecision(True, "matched_relevance_signals", tuple(signals), "", "")

    return BodyScreenDecision(
        False,
        "no_relevance_signals",
        (),
        f"已读官方正文（{document.title}），正文未涉及当前问句关注的资产、加密活动或指定监管处置对象。",  # noqa: RUF001
        _opening_quote(document.text),
    )


def screen_official_documents(
    *, question: str, symbol: str, documents: list[EvidenceDocument]
) -> tuple[list[EvidenceDocument], list[tuple[EvidenceDocument, BodyScreenDecision]]]:
    """按输入顺序返回放行文档与附有判定的拦截文档。"""
    relevant: list[EvidenceDocument] = []
    rejected: list[tuple[EvidenceDocument, BodyScreenDecision]] = []
    for document in documents:
        decision = screen_official_body_relevance(
            question=question, symbol=symbol, document=document
        )
        if decision.relevant:
            relevant.append(document)
        else:
            rejected.append((document, decision))
    return relevant, rejected
