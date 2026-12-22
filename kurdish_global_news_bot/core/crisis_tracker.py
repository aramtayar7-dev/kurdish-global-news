"""
Kurdish Global News Bot — Auto-Pinned Live Crisis Tracker

Tracks breaking news clusters inside the existing `bot_state` JSON table
(ZERO new DB schema migrations):
  - When >= `CRISIS_TRACKER_MIN_POSTS` (default: 3) breaking posts share the same
    country/crisis cluster within `CRISIS_TRACKER_WINDOW_HOURS` (default: 2h):
    * Publishes and silently pins (`disable_notification=True`) a single
      `🔴 ڕووماڵی تایبەت | <topic>` message containing timestamped clickable links
      (`https://t.me/<channel>/<msg_id>`) to each related post.
    * Edits that pinned message in place as additional breaking posts arrive.
  - Automatically unpins any active tracker `CRISIS_TRACKER_UNPIN_HOURS` (default: 12h)
    after its last update.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import html
import logging
from typing import Any, Optional

import config
from processing.deduplicator import extract_post_countries
from processing.live_event_updater import format_local_hhmm
from storage.models import Article
from storage.utils import parse_utc_timestamp

logger = logging.getLogger("core.crisis_tracker")

CRISIS_TRACKER_STATE_KEY = "active_crisis_trackers"
TEXT_MESSAGE_LIMIT = 4096

# Global superpowers skipped as primary cluster key when a concrete regional theater country is present
_SUPERPOWER_FLAGS: frozenset[str] = frozenset({"🇺🇸", "🇪🇺", "🇺🇳"})

_FLAG_TO_SORANI_TOPIC: dict[str, str] = {
    "☀️": "کوردستان",
    "🇮🇶": "عێراق",
    "🇮🇷": "ئێران",
    "🇮🇱": "ئیسرائیل",
    "🇱🇧": "لوبنان",
    "🇵🇸": "فەلەستین و غەززە",
    "🇸🇾": "سووریا",
    "🇹🇷": "تورکیا",
    "🇾🇪": "یەمەن",
    "🇺🇦": "ئۆکرانیا",
    "🇷🇺": "ڕووسیا",
    "🇸🇦": "سعوودیە",
    "🇶🇦": "قەتەر",
    "🇦🇪": "ئیمارات",
    "🇰🇼": "کوەیت",
    "🇧🇭": "بەحرەین",
    "🇴🇲": "عومان",
    "🇯🇴": "ئوردن",
    "🇪🇬": "میسر",
    "🇺🇸": "ئەمریکا",
    "🇨🇳": "چین",
    "🇹🇼": "تایوان",
    "🇨🇺": "کوبا",
    "🇻🇪": "ڤەنزوێلا",
    "🇰🇵": "کۆریای باکوور",
    "🇰🇷": "کۆریای باشوور",
    "🇵🇰": "پاکستان",
    "🇦🇫": "ئەفغانستان",
    "🇦🇲": "ئەرمینیا",
    "🇦🇿": "ئازەربایجان",
    "🇬🇧": "بەریتانیا",
    "🇫🇷": "فەڕەنسا",
    "🇩🇪": "ئەڵمانیا",
}


@dataclass(frozen=True)
class CrisisTrackerAction:
    """Result returned by `CrisisTracker.record_breaking_post`."""

    action: str  # ignored | buffered | created_pinned | updated | error
    cluster_key: str = ""
    tracker_message_id: Optional[int] = None
    post_count: int = 0


def _resolve_channel_username(channel_handle: str = "", channel_id: str = "") -> str:
    raw = (
        channel_handle
        or getattr(config, "CHANNEL_HANDLE", "")
        or channel_id
        or getattr(config, "TELEGRAM_CHANNEL_ID", "")
        or "KurdishGlobalNews"
    )
    clean = str(raw).strip().lstrip("@")
    if clean.startswith("-") or clean.isdigit() or not clean:
        return "KurdishGlobalNews"
    return clean


def resolve_crisis_cluster(article: Article) -> tuple[str, str]:
    """
    Deterministically resolve `(cluster_key, sorani_topic_label)` for a breaking article
    using country/theater detection. Returns `("", "")` when no country cluster is detected.
    """
    countries = extract_post_countries(article)
    if not countries:
        return "", ""

    theater = sorted(countries - _SUPERPOWER_FLAGS)
    primary_flag = theater[0] if theater else sorted(countries)[0]
    topic_label = _FLAG_TO_SORANI_TOPIC.get(primary_flag, "")
    if not topic_label:
        return "", ""
    return f"crisis:{primary_flag}", f"{primary_flag} {topic_label}"


def _build_post_link(channel_username: str, message_id: int) -> str:
    return f"https://t.me/{channel_username}/{int(message_id)}"


def format_crisis_tracker_message(
    topic_label: str,
    posts: list[dict[str, Any]],
    *,
    channel_username: str = "KurdishGlobalNews",
    tz_name: Optional[str] = None,
) -> str:
    """
    Render the pinned `🔴 ڕووماڵی تایبەت | <topic>` HTML message with timestamped
    clickable links (`https://t.me/<channel>/<msg_id>`) strictly <= 4096 chars.
    """
    header = f"🔴 <b>ڕووماڵی تایبەت | {html.escape(topic_label, quote=False)}</b>"
    intro = "پۆستە بەپەلە پەیوەندیدارەکانی ئەم ڕووداوە:"
    footer = f"\n━━━━━━━━━━━━━━━\n📡 @{html.escape(channel_username, quote=False)}"

    # Sort chronologically (oldest -> newest) so readers follow the escalation timeline
    ordered = sorted(
        posts,
        key=lambda p: (str(p.get("published_at") or ""), int(p.get("message_id") or 0)),
    )

    lines: list[str] = []
    for post in ordered:
        msg_id = int(post.get("message_id") or 0)
        if msg_id <= 0:
            continue
        title_raw = str(post.get("title") or "هەواڵی بەپەلە").strip()
        if len(title_raw) > 95:
            title_raw = title_raw[:92].rstrip() + "..."
        dt = parse_utc_timestamp(post.get("published_at"))
        hhmm = format_local_hhmm(tz_name=tz_name, now=dt) if dt is not None else "--:--"
        url = _build_post_link(channel_username, msg_id)
        safe_title = html.escape(title_raw, quote=False)
        lines.append(f"• <b>{hhmm}</b> — <a href=\"{url}\">{safe_title}</a>")

    # Enforce 4096-char Telegram limit cleanly by trimming oldest timeline lines if needed
    while lines:
        body = "\n".join(lines)
        full = f"{header}\n{intro}\n\n{body}{footer}"
        if len(full) <= TEXT_MESSAGE_LIMIT:
            return full
        lines.pop(0)

    return f"{header}\n{intro}{footer}"[:TEXT_MESSAGE_LIMIT]


def _normalize_state(raw_state: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw_state, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for key, val in raw_state.items():
        if isinstance(val, dict):
            out[str(key)] = dict(val)
    return out


class CrisisTracker:
    """Manages auto-pinned Live Crisis Tracker threads persisted in `bot_state` JSON."""

    def __init__(
        self,
        *,
        min_posts: Optional[int] = None,
        window_hours: Optional[float] = None,
        unpin_hours: Optional[float] = None,
        state_key: str = CRISIS_TRACKER_STATE_KEY,
        timezone_name: Optional[str] = None,
    ) -> None:
        self._min_posts = max(
            2,
            int(
                getattr(config, "CRISIS_TRACKER_MIN_POSTS", 3)
                if min_posts is None
                else min_posts
            ),
        )
        self._window_hours = max(
            0.25,
            float(
                getattr(config, "CRISIS_TRACKER_WINDOW_HOURS", 2.0)
                if window_hours is None
                else window_hours
            ),
        )
        self._unpin_hours = max(
            0.5,
            float(
                getattr(config, "CRISIS_TRACKER_UNPIN_HOURS", 12.0)
                if unpin_hours is None
                else unpin_hours
            ),
        )
        self._state_key = state_key
        self._timezone_name = (
            getattr(config, "LIVE_UPDATE_TIMEZONE", "Asia/Baghdad")
            if timezone_name is None
            else timezone_name
        )

    async def _load_state(self, db: Any) -> dict[str, dict[str, Any]]:
        if not hasattr(db, "get_bot_state"):
            return {}
        raw = await db.get_bot_state(self._state_key, default={})
        return _normalize_state(raw)

    async def _save_state(self, db: Any, state: dict[str, dict[str, Any]]) -> None:
        if hasattr(db, "set_bot_state"):
            await db.set_bot_state(self._state_key, state)

    async def record_breaking_post(
        self,
        article: Article,
        message_id: int,
        db: Any,
        publisher: Any,
        *,
        now: Optional[datetime] = None,
    ) -> CrisisTrackerAction:
        """
        Record a published breaking post in its country/crisis cluster inside `bot_state`.
        - Buffers posts within `window_hours` (2h).
        - Once `len(posts) >= min_posts` (3), publishes and silently pins one tracker message.
        - On subsequent breaking posts in that active cluster, edits the pinned message in place.
        """
        if not getattr(config, "ENABLE_CRISIS_TRACKER", True):
            return CrisisTrackerAction("ignored")
        if not getattr(article, "is_breaking", False) or not message_id:
            return CrisisTrackerAction("ignored")
        if not hasattr(db, "get_bot_state") or not hasattr(db, "set_bot_state"):
            return CrisisTrackerAction("ignored")

        cluster_key, topic_label = resolve_crisis_cluster(article)
        if not cluster_key:
            return CrisisTrackerAction("ignored")

        ref = now or datetime.now(timezone.utc)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=timezone.utc)
        ref_iso = ref.isoformat()

        chat_id = str(
            getattr(publisher, "_channel_id", "") or getattr(config, "TELEGRAM_CHANNEL_ID", "") or ""
        )
        channel_username = _resolve_channel_username(
            channel_handle=str(getattr(config, "CHANNEL_HANDLE", "") or ""),
            channel_id=chat_id,
        )

        state = await self._load_state(db)
        entry = state.get(cluster_key) or {
            "topic": topic_label,
            "chat_id": chat_id,
            "channel_username": channel_username,
            "pinned_message_id": None,
            "posts": [],
            "last_updated_at": ref_iso,
        }

        existing_posts: list[dict[str, Any]] = [
            p for p in (entry.get("posts") or []) if isinstance(p, dict)
        ]

        # If not yet pinned, prune posts outside the 2h clustering window
        pinned_msg_id = entry.get("pinned_message_id")
        if not pinned_msg_id:
            cutoff = ref - timedelta(hours=self._window_hours)
            existing_posts = [
                p for p in existing_posts
                if (dt := parse_utc_timestamp(p.get("published_at"))) is not None and dt >= cutoff
            ]
        else:
            # Check if an existing pinned tracker already passed the 12h idle unpin threshold
            last_dt = parse_utc_timestamp(entry.get("last_updated_at"))
            if last_dt is not None and (ref - last_dt).total_seconds() >= self._unpin_hours * 3600.0:
                await self._safe_unpin(publisher, chat_id or entry.get("chat_id", ""), int(pinned_msg_id))
                pinned_msg_id = None
                existing_posts = []

        # Append idempotently by Telegram message_id
        msg_id_int = int(message_id)
        if not any(int(p.get("message_id") or 0) == msg_id_int for p in existing_posts):
            existing_posts.append(
                {
                    "message_id": msg_id_int,
                    "title": (article.translated_title or article.original_title or "").strip(),
                    "published_at": str(getattr(article, "published_at", "") or ref_iso),
                }
            )

        entry["topic"] = topic_label
        entry["chat_id"] = chat_id or entry.get("chat_id", "")
        entry["channel_username"] = channel_username
        entry["posts"] = existing_posts[-20:]
        entry["last_updated_at"] = ref_iso
        entry["pinned_message_id"] = pinned_msg_id

        if len(existing_posts) < self._min_posts:
            state[cluster_key] = entry
            await self._save_state(db, state)
            return CrisisTrackerAction(
                action="buffered",
                cluster_key=cluster_key,
                post_count=len(existing_posts),
            )

        tracker_text = format_crisis_tracker_message(
            topic_label,
            entry["posts"],
            channel_username=channel_username,
            tz_name=self._timezone_name,
        )

        # Already pinned -> edit in place
        if pinned_msg_id:
            ok, _status = await publisher.edit_live_post(
                chat_id=entry["chat_id"],
                message_id=int(pinned_msg_id),
                new_text=tracker_text,
                has_media=False,
            )
            state[cluster_key] = entry
            await self._save_state(db, state)
            if ok:
                logger.info(
                    "[CRISIS TRACKER] Updated pinned tracker %s (msg_id=%s, posts=%d)",
                    cluster_key,
                    pinned_msg_id,
                    len(entry["posts"]),
                )
                return CrisisTrackerAction(
                    action="updated",
                    cluster_key=cluster_key,
                    tracker_message_id=int(pinned_msg_id),
                    post_count=len(entry["posts"]),
                )
            return CrisisTrackerAction(
                action="error",
                cluster_key=cluster_key,
                tracker_message_id=int(pinned_msg_id),
                post_count=len(entry["posts"]),
            )

        # Threshold reached (>= 3 within 2h) -> publish and silently pin
        new_msg_id = await publisher.publish_pinned_tracker_message(
            tracker_text,
            chat_id=entry["chat_id"],
        )
        if new_msg_id is not None:
            entry["pinned_message_id"] = int(new_msg_id)
            state[cluster_key] = entry
            await self._save_state(db, state)
            logger.info(
                "[CRISIS TRACKER] Published & silently pinned %s (msg_id=%d, posts=%d)",
                cluster_key,
                new_msg_id,
                len(entry["posts"]),
            )
            return CrisisTrackerAction(
                action="created_pinned",
                cluster_key=cluster_key,
                tracker_message_id=int(new_msg_id),
                post_count=len(entry["posts"]),
            )

        state[cluster_key] = entry
        await self._save_state(db, state)
        return CrisisTrackerAction(
            action="error",
            cluster_key=cluster_key,
            post_count=len(entry["posts"]),
        )

    @staticmethod
    async def _safe_unpin(publisher: Any, chat_id: str, message_id: int) -> bool:
        if hasattr(publisher, "unpin_message"):
            return bool(await publisher.unpin_message(int(message_id), chat_id=chat_id))
        return False

    async def unpin_expired_trackers(
        self,
        db: Any,
        publisher: Any,
        *,
        now: Optional[datetime] = None,
    ) -> list[str]:
        """
        Automatically unpin and clear any active tracker idle for >= `unpin_hours` (12h)
        since its last update. Also prunes stale unpinned buffers older than `window_hours`.
        Returns list of unpinned cluster keys.
        """
        if not hasattr(db, "get_bot_state") or not hasattr(db, "set_bot_state"):
            return []

        ref = now or datetime.now(timezone.utc)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=timezone.utc)

        state = await self._load_state(db)
        if not state:
            return []

        unpinned: list[str] = []
        changed = False
        new_state: dict[str, dict[str, Any]] = {}

        for cluster_key, entry in state.items():
            last_dt = parse_utc_timestamp(entry.get("last_updated_at"))
            pinned_msg_id = entry.get("pinned_message_id")
            if pinned_msg_id:
                idle_hours = (
                    (ref - last_dt).total_seconds() / 3600.0
                    if last_dt is not None
                    else self._unpin_hours + 1.0
                )
                if idle_hours >= self._unpin_hours:
                    chat_id = str(entry.get("chat_id") or getattr(publisher, "_channel_id", "") or "")
                    await self._safe_unpin(publisher, chat_id, int(pinned_msg_id))
                    unpinned.append(cluster_key)
                    changed = True
                    logger.info(
                        "[CRISIS TRACKER] Auto-unpinned %s (msg_id=%s, idle=%.1fh >= %.1fh)",
                        cluster_key,
                        pinned_msg_id,
                        idle_hours,
                        self._unpin_hours,
                    )
                    continue
                new_state[cluster_key] = entry
            else:
                # Prune old unpinned buffers
                if last_dt is not None and (ref - last_dt).total_seconds() <= self._window_hours * 3600.0:
                    new_state[cluster_key] = entry
                else:
                    changed = True

        if changed:
            await self._save_state(db, new_state)
        return unpinned
