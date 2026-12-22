"""
Kurdish Global News Bot — Weekly Telethon Analytics Report (`--weekly-report`)

Fetches the last 7 days of published channel posts via optional Telethon MTProto
(`views`, `forwards`), joins them with DB source metadata (`articles`), computes:
  - Top 5 posts by views & forwards (with clickable `t.me/<channel>/<msg_id>` links)
  - Top-performing source channels
  - Peak engagement hours (Erbil/Baghdad UTC+3)
And delivers a concise Sorani Kurdish DM to `ADMIN_CHAT_ID` (never to the public
channel). Gracefully exits without crashing when Telethon or `ADMIN_CHAT_ID` is unset.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import html
import logging
from typing import Any, Optional

from telegram import Bot, LinkPreviewOptions
from telegram.constants import ParseMode

import config
from monitoring.watchdog import KURDISTAN_TZ, is_valid_admin_target, redact_secrets
from sources.telethon_client import (
    _build_telethon_client,
    _is_flood_wait_error,
    get_telethon_credentials,
    is_telethon_configured,
)
from storage.utils import parse_utc_timestamp

logger = logging.getLogger("monitoring.weekly_report")

TEXT_MESSAGE_LIMIT = 4096
_KURDISH_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


@dataclass
class ChannelPostStat:
    """One fetched Telegram channel post enriched with optional DB source metadata."""

    message_id: int
    published_at: datetime
    title: str
    views: int = 0
    forwards: int = 0
    source_name: str = ""

    @property
    def engagement_score(self) -> int:
        return int(self.views) + (int(self.forwards) * 5)


@dataclass
class WeeklyAnalytics:
    """Aggregated 7-day channel performance metrics."""

    days: int = 7
    channel_username: str = "KurdishGlobalNews"
    total_posts: int = 0
    total_views: int = 0
    total_forwards: int = 0
    avg_views: float = 0.0
    top_posts: list[ChannelPostStat] = field(default_factory=list)
    top_sources: list[tuple[str, int, int, float]] = field(default_factory=list)  # (source, count, total_views, avg_views)
    peak_hours: list[tuple[int, int, float]] = field(default_factory=list)  # (hour_utc3, count, avg_views)


def _resolve_channel_username(channel_id: str = "") -> str:
    raw = (
        channel_id
        or getattr(config, "CHANNEL_HANDLE", "")
        or getattr(config, "TELEGRAM_CHANNEL_ID", "")
        or "KurdishGlobalNews"
    )
    clean = str(raw).strip().lstrip("@")
    if not clean or clean.startswith("-") or clean.isdigit():
        return "KurdishGlobalNews"
    return clean


def _extract_post_headline(raw_text: str) -> str:
    if not raw_text:
        return "پۆست"
    first_line = ""
    for line in str(raw_text).splitlines():
        cleaned = line.strip()
        if cleaned and not cleaned.startswith("━") and not cleaned.startswith("📡") and not cleaned.startswith("📂"):
            first_line = cleaned
            break
    if not first_line:
        first_line = str(raw_text).strip().splitlines()[0].strip()
    if len(first_line) > 72:
        first_line = first_line[:69].rstrip() + "..."
    return first_line


def _fmt_int(value: int) -> str:
    return f"{max(0, int(value)):,}".translate(_KURDISH_DIGITS)


def _fmt_hour_utc3(hour: int) -> str:
    return f"{int(hour) % 24:02d}:00".translate(_KURDISH_DIGITS)


async def fetch_weekly_channel_posts(
    *,
    days: int = 7,
    channel_id: Optional[str] = None,
    limit: int = 500,
    client_factory: Any = None,
    now: Optional[datetime] = None,
) -> tuple[list[ChannelPostStat], str]:
    """
    Fetch the last `days` of channel posts (`views`, `forwards`) using Telethon MTProto.
    Returns `(posts, status_reason)`. Degrades gracefully when unconfigured or on error.
    """
    if not is_telethon_configured():
        logger.warning("Weekly report skipped: Telethon credentials (TG_API_ID/TG_API_HASH/TG_SESSION_STRING) are unset.")
        return [], "telethon_unconfigured"

    api_id, api_hash, session_string = get_telethon_credentials()
    assert api_id is not None

    target_channel = str(
        channel_id
        or getattr(config, "TELEGRAM_CHANNEL_ID", "")
        or getattr(config, "CHANNEL_HANDLE", "")
        or "@KurdishGlobalNews"
    ).strip()
    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    cutoff = ref_now - timedelta(days=max(1, int(days)))

    factory = client_factory or _build_telethon_client
    client = None
    posts: list[ChannelPostStat] = []

    try:
        client = factory(session_string, api_id, api_hash)
        await client.connect()
        entity = await client.get_entity(target_channel)
        messages = await client.get_messages(entity, limit=max(10, int(limit)))

        for msg in messages or []:
            msg_id = int(getattr(msg, "id", 0) or 0)
            if msg_id <= 0:
                continue
            dt = getattr(msg, "date", None)
            if not isinstance(dt, datetime):
                continue
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            else:
                dt = dt.astimezone(timezone.utc)
            if dt < cutoff:
                continue

            raw_text = str(getattr(msg, "message", "") or getattr(msg, "raw_text", "") or getattr(msg, "text", "") or "")
            if not raw_text.strip() and not getattr(msg, "media", None):
                continue

            views = int(getattr(msg, "views", 0) or 0)
            forwards = int(getattr(msg, "forwards", 0) or 0)
            posts.append(
                ChannelPostStat(
                    message_id=msg_id,
                    published_at=dt,
                    title=_extract_post_headline(raw_text),
                    views=views,
                    forwards=forwards,
                )
            )
        return posts, "ok"
    except RuntimeError as exc:
        if "telethon_not_installed" in str(exc):
            logger.warning("Weekly report skipped: telethon package is not installed.")
            return [], "telethon_not_installed"
        logger.warning("Weekly report Telethon runtime error: %s", redact_secrets(str(exc)[:180]))
        return [], "telethon_error"
    except Exception as exc:
        flood_s = _is_flood_wait_error(exc)
        if flood_s is not None:
            logger.warning("Weekly report hit Telegram FloodWait (%ds); skipping cleanly.", flood_s)
            return [], f"flood_wait_{flood_s}"
        logger.warning("Weekly report Telethon fetch failed: %s", redact_secrets(str(exc)[:180]))
        return [], "telethon_error"
    finally:
        if client is not None:
            try:
                await client.disconnect()
            except Exception:
                pass


async def join_posts_with_db_sources(
    posts: list[ChannelPostStat],
    db: Any,
    *,
    hours: int = 168,
) -> list[ChannelPostStat]:
    """Attach `source_name` (and DB Kurdish headline fallback) by matching `telegram_message_id`."""
    if not posts or db is None or not hasattr(db, "get_recent_published_headlines"):
        return list(posts)

    by_msg_id: dict[int, dict[str, Any]] = {}
    try:
        rows = await db.get_recent_published_headlines(hours=hours)
        for row in rows or []:
            mid = row.get("telegram_message_id")
            if mid is not None:
                try:
                    by_msg_id[int(mid)] = row
                except (TypeError, ValueError):
                    continue
    except Exception as exc:
        logger.debug("Weekly report DB source join skipped: %s", str(exc)[:160])
        return list(posts)

    enriched: list[ChannelPostStat] = []
    for post in posts:
        row = by_msg_id.get(int(post.message_id))
        if row:
            src = str(row.get("source_name") or "").strip()
            db_title = str(row.get("translated_title") or "").strip()
            enriched.append(
                ChannelPostStat(
                    message_id=post.message_id,
                    published_at=post.published_at,
                    title=(post.title if post.title and post.title != "پۆست" else (db_title[:72] or post.title)),
                    views=post.views,
                    forwards=post.forwards,
                    source_name=src,
                )
            )
        else:
            enriched.append(post)
    return enriched


def build_weekly_analytics(
    posts: list[ChannelPostStat],
    *,
    days: int = 7,
    channel_username: str = "KurdishGlobalNews",
) -> WeeklyAnalytics:
    """Compute top 5 posts, top-performing source channels, and peak engagement hours (UTC+3)."""
    if not posts:
        return WeeklyAnalytics(days=days, channel_username=channel_username)

    total_posts = len(posts)
    total_views = sum(max(0, int(p.views)) for p in posts)
    total_forwards = sum(max(0, int(p.forwards)) for p in posts)
    avg_views = total_views / total_posts if total_posts else 0.0

    top_posts = sorted(
        posts,
        key=lambda p: (p.engagement_score, p.views, p.forwards, p.message_id),
        reverse=True,
    )[:5]

    source_buckets: dict[str, list[ChannelPostStat]] = defaultdict(list)
    for p in posts:
        src = (p.source_name or "").strip()
        if src:
            source_buckets[src].append(p)

    top_sources: list[tuple[str, int, int, float]] = []
    for src, items in source_buckets.items():
        s_views = sum(max(0, int(it.views)) for it in items)
        s_avg = s_views / len(items)
        top_sources.append((src, len(items), s_views, s_avg))
    top_sources.sort(key=lambda t: (t[3], t[2], t[1]), reverse=True)
    top_sources = top_sources[:5]

    hour_buckets: dict[int, list[ChannelPostStat]] = defaultdict(list)
    for p in posts:
        dt = p.published_at
        if isinstance(dt, str):
            parsed = parse_utc_timestamp(dt)
            if parsed is None:
                continue
            dt = parsed
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        local_hour = dt.astimezone(KURDISTAN_TZ).hour
        hour_buckets[local_hour].append(p)

    peak_hours: list[tuple[int, int, float]] = []
    for hour, items in hour_buckets.items():
        h_views = sum(max(0, int(it.views)) for it in items)
        h_avg = h_views / len(items)
        peak_hours.append((hour, len(items), h_avg))
    peak_hours.sort(key=lambda t: (t[2], t[1]), reverse=True)
    peak_hours = peak_hours[:3]

    return WeeklyAnalytics(
        days=days,
        channel_username=_resolve_channel_username(channel_username),
        total_posts=total_posts,
        total_views=total_views,
        total_forwards=total_forwards,
        avg_views=avg_views,
        top_posts=top_posts,
        top_sources=top_sources,
        peak_hours=peak_hours,
    )


def format_weekly_report_sorani(analytics: WeeklyAnalytics) -> str:
    """Format a concise Sorani Kurdish HTML analytics digest for `ADMIN_CHAT_ID` (<= 4096 chars)."""
    ch = html.escape(analytics.channel_username or "KurdishGlobalNews", quote=False)
    lines: list[str] = [
        f"📊 <b>ڕاپۆرتی هەفتانەی کەناڵ — @{ch}</b>",
        f"ماوە: دوایین {_fmt_int(analytics.days)} ڕۆژ",
        "",
        f"• کۆی پۆستەکان: <b>{_fmt_int(analytics.total_posts)}</b>",
        f"• کۆی بینینەکان: <b>{_fmt_int(analytics.total_views)}</b> (تێکڕا: {_fmt_int(round(analytics.avg_views))}/پۆست)",
        f"• کۆی فۆروەردەکان: <b>{_fmt_int(analytics.total_forwards)}</b>",
    ]

    if analytics.top_posts:
        lines.append("")
        lines.append("🔥 <b>٥ پۆستی سەرەکی (بینین و فۆروەرد):</b>")
        for idx, post in enumerate(analytics.top_posts, start=1):
            url = f"https://t.me/{ch}/{int(post.message_id)}"
            safe_title = html.escape(post.title or "پۆست", quote=False)
            src_tag = f" • {html.escape(post.source_name, quote=False)}" if post.source_name else ""
            lines.append(
                f"{_fmt_int(idx)}. <a href=\"{url}\">{safe_title}</a>\n"
                f"   👁 {_fmt_int(post.views)} | ↗️ {_fmt_int(post.forwards)}{src_tag}"
            )

    if analytics.top_sources:
        lines.append("")
        lines.append("📡 <b>باشترین سەرچاوەکان (بەپێی تێکڕای بینین):</b>")
        for src, count, _tot, avg_v in analytics.top_sources:
            lines.append(
                f"• {html.escape(src, quote=False)} — {_fmt_int(count)} پۆست (تێکڕا: {_fmt_int(round(avg_v))} بینین)"
            )

    if analytics.peak_hours:
        lines.append("")
        lines.append("⏰ <b>باشترین کاتەکانی بڵاوکردنەوە (هەولێر UTC+3):</b>")
        for hour, count, avg_v in analytics.peak_hours:
            lines.append(
                f"• {_fmt_hour_utc3(hour)} — تێکڕا {_fmt_int(round(avg_v))} بینین ({_fmt_int(count)} پۆست)"
            )

    if not analytics.total_posts:
        lines.append("")
        lines.append("هیچ پۆستێک لەم ماوەیەدا نەدۆزرایەوە.")

    return "\n".join(lines)[:TEXT_MESSAGE_LIMIT]


async def send_weekly_report(
    db: Any,
    *,
    days: int = 7,
    admin_chat_id: Optional[str] = None,
    channel_id: Optional[str] = None,
    bot_token: Optional[str] = None,
    bot: Optional[Any] = None,
    client_factory: Any = None,
) -> bool:
    """
    End-to-end weekly analytics job:
      1. Validate `ADMIN_CHAT_ID` (never sends to public channel).
      2. Fetch 7 days of channel posts via Telethon.
      3. Join with DB source metadata and format Sorani HTML report.
      4. Send silent DM to `ADMIN_CHAT_ID`.
    Always fails gracefully (returns False, logs reason) if Telethon or `ADMIN_CHAT_ID` is unset.
    """
    target_admin = str(
        admin_chat_id if admin_chat_id is not None else getattr(config, "ADMIN_CHAT_ID", "")
    ).strip()
    public_channel = str(
        channel_id if channel_id is not None else getattr(config, "TELEGRAM_CHANNEL_ID", "")
    ).strip()

    if not is_valid_admin_target(target_admin, public_channel):
        logger.warning(
            "Weekly report skipped: ADMIN_CHAT_ID is unset, invalid, or matches public channel."
        )
        return False

    posts, status = await fetch_weekly_channel_posts(
        days=days,
        channel_id=public_channel or None,
        client_factory=client_factory,
    )
    if status != "ok":
        return False

    enriched = await join_posts_with_db_sources(posts, db, hours=max(24, int(days) * 24))
    analytics = build_weekly_analytics(
        enriched,
        days=days,
        channel_username=_resolve_channel_username(public_channel),
    )
    report_text = format_weekly_report_sorani(analytics)

    owns_bot = False
    tg_bot = bot
    if tg_bot is None:
        token = str(bot_token or getattr(config, "TELEGRAM_BOT_TOKEN", "") or "").strip()
        if not token:
            logger.warning("Weekly report skipped: TELEGRAM_BOT_TOKEN is unset.")
            return False
        tg_bot = Bot(token=token)
        owns_bot = True

    try:
        await tg_bot.send_message(
            chat_id=target_admin,
            text=report_text,
            parse_mode=ParseMode.HTML,
            link_preview_options=LinkPreviewOptions(is_disabled=True),
            disable_notification=True,
        )
        logger.info(
            "Weekly analytics report sent to ADMIN_CHAT_ID (%d posts analyzed).",
            analytics.total_posts,
        )
        return True
    except Exception as exc:
        logger.warning("Weekly report Telegram DM failed: %s", redact_secrets(str(exc)[:180]))
        return False
    finally:
        if owns_bot and hasattr(tg_bot, "shutdown"):
            try:
                await tg_bot.shutdown()
            except Exception:
                pass
