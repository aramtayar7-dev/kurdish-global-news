"""
Kurdish Global News Bot — 8:30 AM Erbil Morning Briefing + Market Snapshot

Selects the top 5 highest-scoring published stories from the last 12 hours
(Supabase or SQLite) with clickable Telegram post links, fetches a lightweight
market snapshot (Brent Crude `BZ=F`, Gold `GC=F`, and `USD/IQD` exchange rate)
with strict 5s timeouts and partial-failure resilience, and formats one crisp
Central Kurdish (Sorani) post (`☀️ پوختەی بەیانیان — @KurdishGlobalNews`).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import html
import logging
import re
from typing import Any, Optional

import aiohttp
from bs4 import BeautifulSoup

import config
from config import CHANNEL_HANDLE, TELEGRAM_CHANNEL_ID
from processing.content_formatter import resolve_category_display
from processing.digest_generator import (
    DIGEST_READ_MORE_LABEL,
    format_kurdish_date,
    resolve_digest_story_url,
    sanitize_digest_bullet_text,
)
from storage.database import get_kurdistan_date_str
from storage.models import Article
from storage.utils import parse_utc_timestamp

logger = logging.getLogger("core.morning_briefing")

MORNING_BRIEFING_HEADER_PREFIX = "☀️ پوختەی بەیانیان"
MORNING_BRIEFING_STATE_KEY = "morning_briefing_last_date"
DEFAULT_MARKET_TIMEOUT_SECONDS = 5.0
USD_IQD_MARKET_FETCH_LIMIT = 10

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1d&range=2d"
TELEGRAM_PUBLIC_WEB_CHANNEL_URL = "https://t.me/s/{username}"

_EASTERN_TO_ASCII_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_USD_100_RATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Forward: `$100 = 168,250`, `100$ = 168,250`, `$100=168250`, `100$ : 168,250`, `100 دۆلار = 168,250`
    re.compile(
        r"(?:(?:\$\s*100|100\s*\$|(?<![0-9])100\s*(?:دۆلار|دولار|USD))(?![0-9]))"
        r"\s*(?:==|=|:|[-–—]|بە|بۆ)\s*"
        r"(?P<rate>\d{3}[,٬،.]\d{3}|\d{6})(?![0-9])",
        re.IGNORECASE,
    ),
    # Reversed RTL/LTR: `168,250 = $100`, `168,250 دینار = 100$`
    re.compile(
        r"(?<![0-9])(?P<rate>\d{3}[,٬،.]\d{3}|\d{6})"
        r"\s*(?:دینار|دينار|IQD)?\s*(?:==|=|:)\s*"
        r"(?:\$\s*100|100\s*\$|100\s*(?:دۆلار|دولار|USD))(?![0-9])",
        re.IGNORECASE,
    ),
)

_MARKET_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,*/*;q=0.8",
}
_TELEGRAM_WEB_HEADERS: dict[str, str] = {
    "User-Agent": _MARKET_HEADERS["User-Agent"],
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ckb,ar,en-US;q=0.9,en;q=0.8",
}


@dataclass(frozen=True)
class MarketQuote:
    """Single formatted market indicator quote."""

    key: str
    emoji: str
    label_ku: str
    price: float
    formatted_value: str
    change_pct: Optional[float] = None

    def format_line(self) -> str:
        delta = ""
        if self.change_pct is not None:
            sign = "+" if self.change_pct >= 0 else ""
            delta = f" ({sign}{self.change_pct:.1f}%)"
        return f"{self.emoji} {self.label_ku}: <b>{html.escape(self.formatted_value)}</b>{html.escape(delta)}"


@dataclass(frozen=True)
class MarketSnapshot:
    """Lightweight market snapshot (each field is optional for partial-failure resilience)."""

    brent: Optional[MarketQuote] = None
    gold: Optional[MarketQuote] = None
    usd_iqd: Optional[MarketQuote] = None

    @property
    def has_any(self) -> bool:
        return any(q is not None for q in (self.brent, self.gold, self.usd_iqd))

    def format_lines(self) -> list[str]:
        return [q.format_line() for q in (self.brent, self.gold, self.usd_iqd) if q is not None]


@dataclass(frozen=True)
class MorningBriefingResult:
    """Rendered morning briefing output ready for Telegram publication."""

    date_str: str
    date_label: str
    story_count: int
    briefing_text: str
    market_snapshot: MarketSnapshot


def _parse_yahoo_chart_payload(payload: Any) -> Optional[tuple[float, Optional[float]]]:
    """Extract `(regularMarketPrice, change_pct)` from a Yahoo Finance chart JSON response."""
    if not isinstance(payload, dict):
        return None
    chart = payload.get("chart")
    if not isinstance(chart, dict):
        return None
    results = chart.get("result")
    if not isinstance(results, list) or not results:
        return None
    meta = results[0].get("meta") if isinstance(results[0], dict) else None
    if not isinstance(meta, dict):
        return None

    raw_price = meta.get("regularMarketPrice")
    if raw_price is None:
        return None
    try:
        price = float(raw_price)
    except (TypeError, ValueError):
        return None
    if price <= 0:
        return None

    change_pct: Optional[float] = None
    raw_prev = meta.get("chartPreviousClose") or meta.get("previousClose")
    if raw_prev is not None:
        try:
            prev = float(raw_prev)
            if prev > 0:
                change_pct = ((price - prev) / prev) * 100.0
        except (TypeError, ValueError):
            change_pct = None
    return price, change_pct


async def _fetch_json_short(
    session: aiohttp.ClientSession,
    url: str,
    timeout_sec: float = DEFAULT_MARKET_TIMEOUT_SECONDS,
) -> Optional[dict[str, Any]]:
    """Fetch JSON from a public endpoint with a strict short timeout; return None on any error."""
    try:
        timeout = aiohttp.ClientTimeout(total=max(1.0, float(timeout_sec)))
        async with session.get(url, headers=_MARKET_HEADERS, timeout=timeout) as resp:
            if resp.status != 200:
                logger.warning("Market endpoint %s returned HTTP %d.", url, resp.status)
                return None
            data = await resp.json(content_type=None)
            return data if isinstance(data, dict) else None
    except asyncio.TimeoutError:
        logger.warning("Market endpoint timed out after %.1fs: %s", timeout_sec, url)
        return None
    except Exception as exc:
        logger.warning("Market endpoint failed (%s): %s", url, str(exc)[:120])
        return None


async def fetch_brent_quote(
    session: aiohttp.ClientSession,
    *,
    timeout_sec: float = DEFAULT_MARKET_TIMEOUT_SECONDS,
) -> Optional[MarketQuote]:
    """Fetch Brent Crude Oil (`BZ=F`) quote with 5s timeout."""
    payload = await _fetch_json_short(session, YAHOO_CHART_URL.format(symbol="BZ=F"), timeout_sec=timeout_sec)
    parsed = _parse_yahoo_chart_payload(payload)
    if parsed is None:
        return None
    price, change_pct = parsed
    return MarketQuote(
        key="brent",
        emoji="🛢️",
        label_ku="نەوتی برێنت (Brent)",
        price=price,
        formatted_value=f"${price:,.2f}",
        change_pct=change_pct,
    )


async def fetch_gold_quote(
    session: aiohttp.ClientSession,
    *,
    timeout_sec: float = DEFAULT_MARKET_TIMEOUT_SECONDS,
) -> Optional[MarketQuote]:
    """Fetch Gold Futures (`GC=F`) quote with 5s timeout."""
    payload = await _fetch_json_short(session, YAHOO_CHART_URL.format(symbol="GC=F"), timeout_sec=timeout_sec)
    parsed = _parse_yahoo_chart_payload(payload)
    if parsed is None:
        return None
    price, change_pct = parsed
    return MarketQuote(
        key="gold",
        emoji="🥇",
        label_ku="زێڕ (Gold)",
        price=price,
        formatted_value=f"${price:,.2f}",
        change_pct=change_pct,
    )


def parse_usd_iqd_100_rate(
    text: str,
    *,
    min_rate: Optional[int] = None,
    max_rate: Optional[int] = None,
) -> Optional[int]:
    """
    Parse a Kurdistan/Erbil parallel market `$100` -> IQD integer rate from a Telegram post
    (e.g. `$100 = 168,250`, `100$ = ١٦٨,٢٥٠`, `$100=168250`), enforcing sanity bounds
    `[USD_IQD_RATE_MIN_100, USD_IQD_RATE_MAX_100]` so ads/phone numbers are ignored.
    """
    if not isinstance(text, str) or not text.strip():
        return None

    eff_min = (
        int(getattr(config, "USD_IQD_RATE_MIN_100", 120_000) or 120_000)
        if min_rate is None
        else int(min_rate)
    )
    eff_max = (
        int(getattr(config, "USD_IQD_RATE_MAX_100", 300_000) or 300_000)
        if max_rate is None
        else int(max_rate)
    )

    normalized = html.unescape(text).translate(_EASTERN_TO_ASCII_DIGITS)
    for pattern in _USD_100_RATE_PATTERNS:
        for match in pattern.finditer(normalized):
            raw_digits = re.sub(r"[,٬،.\s]", "", match.group("rate"))
            if not raw_digits.isdigit():
                continue
            val = int(raw_digits)
            if eff_min <= val <= eff_max:
                return val
    return None


async def _fetch_bazari_messages_via_telethon(
    channel: str,
    *,
    limit: int = USD_IQD_MARKET_FETCH_LIMIT,
    timeout_sec: float = DEFAULT_MARKET_TIMEOUT_SECONDS,
) -> list[str]:
    """Fetch latest ~10 post texts (newest-first) from `channel` via Telethon when configured."""
    from sources.telethon_client import (
        _build_telethon_client,
        _extract_msg_raw_text,
        get_telethon_credentials,
    )

    api_id, api_hash, session_string = get_telethon_credentials()
    if not (api_id and api_hash and session_string):
        return []

    try:
        client = _build_telethon_client(session_string, api_id, api_hash)
    except Exception as exc:
        logger.debug("Telethon unavailable for USD/IQD channel @%s: %s", channel, str(exc)[:120])
        return []

    eff_timeout = max(3.0, float(timeout_sec))
    try:
        await asyncio.wait_for(client.connect(), timeout=eff_timeout)
        if hasattr(client, "is_user_authorized"):
            authorized = await asyncio.wait_for(client.is_user_authorized(), timeout=eff_timeout)
            if not authorized:
                logger.warning("Telethon unauthorized when fetching USD/IQD rate from @%s; falling back to t.me/s/.", channel)
                return []
        raw_msgs = await asyncio.wait_for(
            client.get_messages(channel, limit=max(1, int(limit))),
            timeout=eff_timeout,
        )
        texts: list[str] = []
        for msg in (list(raw_msgs) if raw_msgs is not None else []):
            txt = _extract_msg_raw_text(msg)
            if txt:
                texts.append(txt)
        return texts
    except Exception as exc:
        logger.warning(
            "Telethon USD/IQD fetch from @%s failed (%s); falling back to t.me/s/.",
            channel,
            str(exc)[:140],
        )
        return []
    finally:
        try:
            await client.disconnect()
        except Exception:
            pass


async def _fetch_bazari_messages_via_public_web(
    session: aiohttp.ClientSession,
    channel: str,
    *,
    limit: int = USD_IQD_MARKET_FETCH_LIMIT,
    timeout_sec: float = DEFAULT_MARKET_TIMEOUT_SECONDS,
) -> list[str]:
    """
    Fetch latest ~10 post texts (newest-first) from `https://t.me/s/{channel}`.
    Public Telegram web lists messages oldest-to-newest, so we reverse the tail.
    """
    url = TELEGRAM_PUBLIC_WEB_CHANNEL_URL.format(username=channel)
    try:
        timeout = aiohttp.ClientTimeout(total=max(1.0, float(timeout_sec)))
        async with session.get(url, headers=_TELEGRAM_WEB_HEADERS, timeout=timeout) as resp:
            if resp.status != 200:
                logger.warning("Public Telegram USD/IQD page %s returned HTTP %d.", url, resp.status)
                return []
            html_body = await resp.text()
    except asyncio.TimeoutError:
        logger.warning("Public Telegram USD/IQD page timed out after %.1fs: %s", timeout_sec, url)
        return []
    except Exception as exc:
        logger.warning("Public Telegram USD/IQD page failed (%s): %s", url, str(exc)[:120])
        return []

    if not html_body or not html_body.strip():
        return []

    soup = BeautifulSoup(html_body, "html.parser")
    nodes = soup.select(".tgme_widget_message_text")
    if not nodes:
        return []

    # Take the most recent `limit` messages and reverse so index 0 is the newest post
    recent_nodes = nodes[-max(1, int(limit)):]
    texts: list[str] = []
    for node in reversed(recent_nodes):
        txt = node.get_text(" ", strip=True)
        if txt:
            texts.append(txt)
    return texts


async def fetch_usd_iqd_quote(
    session: aiohttp.ClientSession,
    *,
    timeout_sec: float = DEFAULT_MARKET_TIMEOUT_SECONDS,
    channel: Optional[str] = None,
) -> Optional[MarketQuote]:
    """
    Fetch the live Kurdistan/Erbil parallel-market `$100` USD/IQD rate from Telegram
    channel `bazari_dolaraka` (Telethon primary if configured, automatic fallback to
    `https://t.me/s/bazari_dolaraka`).

    NEVER falls back to the inaccurate international bank forex rate; returns `None`
    cleanly if the channel is unreachable or has no valid rate within sanity bounds.
    """
    target_channel = (
        (channel if channel is not None else getattr(config, "USD_IQD_MARKET_CHANNEL", "bazari_dolaraka"))
        or "bazari_dolaraka"
    ).strip().lstrip("@")
    if not target_channel:
        return None

    rate_100: Optional[int] = None

    # 1. Primary: Telethon (when TG_SESSION_STRING + API credentials are configured)
    tg_texts = await _fetch_bazari_messages_via_telethon(
        target_channel,
        limit=USD_IQD_MARKET_FETCH_LIMIT,
        timeout_sec=timeout_sec,
    )
    for msg_text in tg_texts:
        parsed = parse_usd_iqd_100_rate(msg_text)
        if parsed is not None:
            rate_100 = parsed
            break

    # 2. Automatic fallback: public Telegram web (`https://t.me/s/bazari_dolaraka`)
    if rate_100 is None:
        web_texts = await _fetch_bazari_messages_via_public_web(
            session,
            target_channel,
            limit=USD_IQD_MARKET_FETCH_LIMIT,
            timeout_sec=timeout_sec,
        )
        for msg_text in web_texts:
            parsed = parse_usd_iqd_100_rate(msg_text)
            if parsed is not None:
                rate_100 = parsed
                break

    if rate_100 is None:
        return None

    return MarketQuote(
        key="usd_iqd",
        emoji="💵",
        label_ku="دۆلار / دینار (بازاڕ)",
        price=float(rate_100),
        formatted_value=f"$100 = {rate_100:,} دینار",
        change_pct=None,
    )


async def fetch_market_snapshot(
    *,
    timeout_sec: float = DEFAULT_MARKET_TIMEOUT_SECONDS,
    session: Optional[aiohttp.ClientSession] = None,
) -> MarketSnapshot:
    """
    Fetch Brent Crude (`BZ=F`), Gold (`GC=F`), and USD/IQD concurrently with strict
    5-second timeouts. Any individual quote failure is isolated and omitted cleanly.
    """
    owns_session = session is None
    active_session = session or aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=max(1.0, float(timeout_sec))),
        headers=_MARKET_HEADERS,
    )
    try:
        results = await asyncio.gather(
            fetch_brent_quote(active_session, timeout_sec=timeout_sec),
            fetch_gold_quote(active_session, timeout_sec=timeout_sec),
            fetch_usd_iqd_quote(active_session, timeout_sec=timeout_sec),
            return_exceptions=True,
        )
        brent = results[0] if isinstance(results[0], MarketQuote) else None
        gold = results[1] if isinstance(results[1], MarketQuote) else None
        usd_iqd = results[2] if isinstance(results[2], MarketQuote) else None
        return MarketSnapshot(brent=brent, gold=gold, usd_iqd=usd_iqd)
    finally:
        if owns_session and not active_session.closed:
            await active_session.close()


def select_overnight_top_stories(
    articles: list[Article],
    *,
    hours: float = 12.0,
    limit: int = 5,
    now: Optional[datetime] = None,
) -> list[Article]:
    """
    Filter published articles to the last `hours` (default 12h), deduplicate cleanly,
    and return the top `limit` (default 5) highest-scoring stories.
    """
    if not articles or limit <= 0:
        return []
    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    cutoff = ref_now - timedelta(hours=max(1.0, float(hours)))

    eligible: list[tuple[Article, float]] = []
    seen_keys: set[str] = set()
    for art in articles:
        pub_dt = parse_utc_timestamp(art.published_at or art.discovered_at)
        if pub_dt is None or pub_dt < cutoff:
            continue
        dedup_key = (
            (art.canonical_url or art.original_url or "").strip().lower()
            or (art.translated_title or art.original_title or "").strip().lower()
        )
        if dedup_key and dedup_key in seen_keys:
            continue
        if dedup_key:
            seen_keys.add(dedup_key)
        eligible.append((art, pub_dt.timestamp()))

    eligible.sort(
        key=lambda pair: (
            -float(getattr(pair[0], "importance_score", 0.0) or 0.0),
            0 if bool(getattr(pair[0], "is_breaking", False)) else 1,
            -pair[1],
        )
    )
    return [art for art, _ts in eligible[:limit]]


async def fetch_top_overnight_stories(
    db: Any,
    *,
    hours: float = 12.0,
    limit: int = 5,
    now: Optional[datetime] = None,
) -> list[Article]:
    """Load top `limit` highest-scoring published articles from the last `hours` from SQLite/Supabase."""
    if not hasattr(db, "get_published_articles_last_24h"):
        return []
    raw_24h = await db.get_published_articles_last_24h(limit=100)
    top_stories = select_overnight_top_stories(raw_24h, hours=hours, limit=limit, now=now)

    # Backfill missing telegram_message_id from published_events when available
    if hasattr(db, "get_published_event"):
        for art in top_stories:
            if not getattr(art, "telegram_message_id", None) and getattr(art, "event_fingerprint", ""):
                try:
                    pe = await db.get_published_event(art.event_fingerprint)
                    if pe is not None and getattr(pe, "telegram_message_id", 0):
                        art.telegram_message_id = int(pe.telegram_message_id)
                except Exception:
                    pass
    return top_stories


def format_morning_briefing(
    stories: list[Article],
    snapshot: Optional[MarketSnapshot] = None,
    *,
    date_str: Optional[str] = None,
    channel_handle: str = "",
    channel_id: str = "",
) -> MorningBriefingResult:
    """
    Format one crisp Sorani morning briefing HTML post:
      `☀️ پوختەی بەیانیان — @KurdishGlobalNews`
    combining up to top 5 overnight stories (with clickable Telegram post links)
    and any available market snapshot quotes.
    """
    eff_handle = (channel_handle or getattr(config, "CHANNEL_HANDLE", "") or CHANNEL_HANDLE or "@KurdishGlobalNews").strip()
    eff_cid = str(channel_id or getattr(config, "TELEGRAM_CHANNEL_ID", "") or TELEGRAM_CHANNEL_ID or "").strip()
    eff_date = date_str or get_kurdistan_date_str()
    date_label = format_kurdish_date(eff_date)
    eff_snapshot = snapshot or MarketSnapshot()

    header = (
        f"<b>{MORNING_BRIEFING_HEADER_PREFIX} — {html.escape(eff_handle)}</b>\n"
        f"📅 {html.escape(date_label)}"
    )

    story_lines: list[str] = []
    for idx, art in enumerate(stories[:5], start=1):
        _, emoji = resolve_category_display(art.category)
        raw_head = (art.translated_title or art.original_title or "").strip()
        clean_head = sanitize_digest_bullet_text(raw_head)
        if not clean_head:
            continue
        link_url = resolve_digest_story_url(art, channel_handle=eff_handle, channel_id=eff_cid)
        escaped_head = html.escape(clean_head, quote=False)
        if link_url and link_url.lower().startswith(("http://", "https://")):
            safe_href = html.escape(link_url, quote=True)
            line = f'{idx}. {emoji} {escaped_head} — <a href="{safe_href}">{DIGEST_READ_MORE_LABEL}</a>'
        else:
            line = f"{idx}. {emoji} {escaped_head}"
        story_lines.append(line)

    sections: list[str] = [header]
    if story_lines:
        stories_block = "📰 <b>گرنگترین هەواڵەکانی ١٢ کاتژمێری ڕابردوو</b>\n\n" + "\n\n".join(story_lines)
        sections.append(stories_block)

    market_lines = eff_snapshot.format_lines()
    if market_lines:
        market_block = "━━━━━━━━━━━━━━━\n📊 <b>دیمەنی بازاڕەکان</b>\n" + "\n".join(market_lines)
        sections.append(market_block)

    sections.append(f"━━━━━━━━━━━━━━━\n📡 {html.escape(eff_handle)}")
    briefing_text = "\n\n".join(sections)

    max_chars = int(getattr(config, "TELEGRAM_MESSAGE_MAX_CHARS", 4096))
    if len(briefing_text) > max_chars:
        briefing_text = briefing_text[:max_chars]

    return MorningBriefingResult(
        date_str=eff_date,
        date_label=date_label,
        story_count=len(story_lines),
        briefing_text=briefing_text,
        market_snapshot=eff_snapshot,
    )
