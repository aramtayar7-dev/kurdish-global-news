"""
Kurdish Global News Bot — Optional Telethon (Telegram MTProto API) Client

Provides fast, read-only MTProto channel fetching and lazy on-demand single-video
downloads (`telethon://<channel_username>/<message_id>`) so HD, vertical, and round
videos hidden behind "Media is too big" on `t.me/s/` can be published via `send_video`.

Automatically degrades cleanly to the public `t.me/s/` scraper whenever credentials
are absent, `telethon` is unavailable, or Telegram returns a `FloodWaitError`.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
from pathlib import Path
import re
import tempfile
from typing import Any, Optional

import config
from processing.validator import ArticleValidator
from sources.base import RawArticle

logger = logging.getLogger("sources.telethon")

TELETHON_VIDEO_SCHEME = "telethon://"
_VALID_TG_USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{3,64}$")
DEFAULT_CHANNEL_FETCH_LIMIT = 25


def get_telethon_credentials() -> tuple[Optional[int], str, str]:
    """Read optional `(TG_API_ID, TG_API_HASH, TG_SESSION_STRING)` from `config`."""
    raw_id = getattr(config, "TG_API_ID", None)
    try:
        api_id = int(raw_id) if raw_id else None
    except (TypeError, ValueError):
        api_id = None
    if api_id is not None and api_id <= 0:
        api_id = None
    api_hash = str(getattr(config, "TG_API_HASH", "") or "").strip()
    session_string = str(getattr(config, "TG_SESSION_STRING", "") or "").strip()
    return api_id, api_hash, session_string


def is_telethon_configured() -> bool:
    """Return True when all three optional Telethon MTProto credentials are configured."""
    api_id, api_hash, session_string = get_telethon_credentials()
    return bool(api_id and api_hash and session_string)


def get_max_telethon_video_bytes() -> int:
    """Return max allowed video size in bytes (`TG_MAX_VIDEO_MB`, default 45 MB)."""
    max_mb = max(1, min(48, int(getattr(config, "TG_MAX_VIDEO_MB", 45) or 45)))
    return max_mb * 1024 * 1024


def make_telethon_video_url(channel_username: str, message_id: int) -> str:
    """Build a canonical lazy-download Telethon video URI."""
    clean_user = (channel_username or "").strip().lstrip("@")
    return f"{TELETHON_VIDEO_SCHEME}{clean_user}/{int(message_id)}"


def is_telethon_video_url(url: Optional[str]) -> bool:
    """Return True if `url` uses the `telethon://` lazy-download video scheme."""
    return isinstance(url, str) and url.strip().lower().startswith(TELETHON_VIDEO_SCHEME)


def parse_telethon_video_url(url: Optional[str]) -> Optional[tuple[str, int]]:
    """
    Parse and strictly validate `telethon://<channel_username>/<message_id>`.
    Returns `(channel_username, message_id)` or None if malformed/unsafe.
    """
    if not is_telethon_video_url(url):
        return None
    assert isinstance(url, str)
    remainder = url.strip()[len(TELETHON_VIDEO_SCHEME) :].strip("/")
    parts = remainder.split("/")
    if len(parts) != 2:
        return None
    username, raw_msg_id = parts[0].strip().lstrip("@"), parts[1].strip()
    if not _VALID_TG_USERNAME_RE.fullmatch(username):
        return None
    if not raw_msg_id.isdigit():
        return None
    msg_id = int(raw_msg_id)
    if msg_id <= 0:
        return None
    return username, msg_id


def _is_flood_wait_error(exc: BaseException) -> Optional[int]:
    """Return FloodWait duration in seconds if `exc` is a Telethon FloodWaitError, else None."""
    cls_name = type(exc).__name__
    if cls_name == "FloodWaitError":
        secs = getattr(exc, "seconds", None)
        try:
            return int(secs) if secs is not None else 60
        except (TypeError, ValueError):
            return 60
    try:
        from telethon.errors import FloodWaitError

        if isinstance(exc, FloodWaitError):
            return int(getattr(exc, "seconds", 60) or 60)
    except Exception:
        pass
    return None


def _build_telethon_client(session_string: str, api_id: int, api_hash: str) -> Any:
    """Instantiate a Telethon `TelegramClient` backed by `StringSession`."""
    try:
        from telethon import TelegramClient
        from telethon.sessions import StringSession
    except ImportError as exc:
        raise RuntimeError("telethon_not_installed") from exc
    return TelegramClient(StringSession(session_string), int(api_id), str(api_hash))


def _extract_document_size(obj: Any) -> int:
    """Safely extract integer file size in bytes from a Telethon media/document/file object."""
    if obj is None:
        return 0
    for attr in ("size",):
        val = getattr(obj, attr, None)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    return 0


def extract_telethon_message_video_info(msg: Any) -> tuple[bool, int, str]:
    """
    Detect whether a Telethon `Message` carries any publishable Telegram video:
      - Round video note (`msg.video_note`)
      - Standard or vertical/portrait video (`msg.video`)
      - Video document (`msg.document` with `mime_type` starting with `video/` or
        `DocumentAttributeVideo` attribute), excluding silent looping GIFs (`msg.gif`).
    Returns `(is_video, size_bytes, kind)`.
    """
    if msg is None:
        return False, 0, ""

    file_obj = getattr(msg, "file", None)
    file_size_fallback = _extract_document_size(file_obj)

    # 1. Round video note (circular video message)
    video_note = getattr(msg, "video_note", None)
    if video_note:
        size = _extract_document_size(video_note) or file_size_fallback
        return True, size, "video_note"

    # Skip silent auto-looping GIF animations unless explicitly a video_note
    if getattr(msg, "gif", False):
        return False, 0, ""

    # 2. Standard / vertical / HD video
    video = getattr(msg, "video", None)
    if video:
        size = _extract_document_size(video) or file_size_fallback
        return True, size, "video"

    # 3. Document with `video/*` MIME type or `DocumentAttributeVideo`
    doc = getattr(msg, "document", None)
    if doc:
        mime = str(getattr(doc, "mime_type", "") or "").strip().lower()
        attrs = getattr(doc, "attributes", None) or []
        has_video_attr = any("video" in type(a).__name__.lower() for a in attrs)
        if mime.startswith("video/") or has_video_attr:
            size = _extract_document_size(doc) or file_size_fallback
            return True, size, "video_document"

    return False, 0, ""


def _normalize_msg_datetime(msg: Any) -> Optional[datetime]:
    dt = getattr(msg, "date", None)
    if not isinstance(dt, datetime):
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _extract_msg_raw_text(msg: Any) -> str:
    for attr in ("message", "raw_text", "text"):
        val = getattr(msg, attr, None)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def parse_telethon_channel_messages(
    messages: list[Any],
    channel_cfg: dict[str, str],
    *,
    max_age_hours: float = 24.0,
    max_video_bytes: Optional[int] = None,
) -> list[RawArticle]:
    """
    Convert a channel's fetched Telethon `Message` objects into `RawArticle` entries.
    - Handles grouped media albums (`grouped_id`) so captions & videos stay paired cleanly.
    - Sets lazy `video_url = "telethon://<username>/<video_msg_id>"` without downloading media.
    - Skips/logs videos larger than `TG_MAX_VIDEO_MB`.
    """
    from sources.telegram_source import (
        _derive_headline_and_summary,
        clean_telegram_message_text,
        is_rejected_telegram_content,
    )

    username = (channel_cfg.get("username") or "").strip().lstrip("@")
    display_name = (channel_cfg.get("name") or username).strip()
    region_hint = (channel_cfg.get("region_hint") or "").strip()
    if not username or not messages:
        return []

    max_vid_bytes = get_max_telethon_video_bytes() if max_video_bytes is None else max(1, int(max_video_bytes))
    max_vid_mb = max_vid_bytes / (1024 * 1024)

    # Group album messages sharing the same `grouped_id` while preserving chronological/list order
    groups: list[list[Any]] = []
    grouped_index: dict[int, list[Any]] = {}
    for msg in messages:
        if msg is None or getattr(msg, "id", None) is None:
            continue
        gid = getattr(msg, "grouped_id", None)
        if gid is not None:
            bucket = grouped_index.get(gid)
            if bucket is None:
                bucket = []
                grouped_index[gid] = bucket
                groups.append(bucket)
            bucket.append(msg)
        else:
            groups.append([msg])

    articles: list[RawArticle] = []

    for group_msgs in groups:
        # Sort album members by ascending message id for stable canonical post_id & caption order
        ordered = sorted(group_msgs, key=lambda m: int(getattr(m, "id", 0) or 0))
        pub_dt = next((_normalize_msg_datetime(m) for m in ordered if _normalize_msg_datetime(m) is not None), None)
        if pub_dt is None:
            continue
        pub_iso = pub_dt.isoformat()
        is_recent, _ = ArticleValidator.is_recent(pub_iso, max_age_hours=max_age_hours)
        if not is_recent:
            continue

        # Pair caption text across album members
        caption_parts: list[str] = []
        primary_msg = ordered[0]
        found_captioned = False
        for m in ordered:
            raw_txt = _extract_msg_raw_text(m)
            if raw_txt:
                cleaned_part = clean_telegram_message_text(raw_txt)
                if cleaned_part:
                    if not found_captioned:
                        primary_msg = m
                        found_captioned = True
                    if cleaned_part not in caption_parts:
                        caption_parts.append(cleaned_part)

        cleaned_text = "\n\n".join(caption_parts).strip()
        if not cleaned_text:
            continue

        post_id = int(getattr(primary_msg, "id", 0) or 0)
        if post_id <= 0:
            continue

        # Detect any eligible video (regular, vertical, round video_note, video document) in this post/album
        video_url: Optional[str] = None
        oversized_mb: Optional[float] = None
        selected_kind = ""
        for m in ordered:
            is_vid, size_bytes, kind = extract_telethon_message_video_info(m)
            if not is_vid:
                continue
            vid_msg_id = int(getattr(m, "id", 0) or 0)
            if vid_msg_id <= 0:
                continue
            if size_bytes > max_vid_bytes:
                oversized_mb = size_bytes / (1024 * 1024)
                logger.info(
                    "Telethon post @%s/%d: skipping oversized %s (%.1f MB > %.0f MB limit)",
                    username,
                    vid_msg_id,
                    kind or "video",
                    oversized_mb,
                    max_vid_mb,
                )
                continue
            video_url = make_telethon_video_url(username, vid_msg_id)
            selected_kind = kind or "video"
            break

        if video_url:
            logger.info(
                "Telethon post @%s/%d: lazy video_url set (%s, kind=%s)",
                username,
                post_id,
                video_url,
                selected_kind,
            )
        elif oversized_mb is None:
            logger.info("Telethon post @%s/%d: no video attached", username, post_id)

        rejected, _ = is_rejected_telegram_content(cleaned_text)
        if rejected:
            continue

        headline, summary = _derive_headline_and_summary(cleaned_text)
        if not headline or not summary:
            continue

        canonical_url = f"https://t.me/{username}/{post_id}"
        articles.append(
            RawArticle(
                url=canonical_url,
                title=headline,
                summary=summary,
                source_name=display_name,
                category="",
                publication_date=pub_iso,
                image_url=None,
                video_url=video_url,
                country=region_hint,
                region=region_hint,
            )
        )

    return articles


async def fetch_telethon_channels(
    channels: list[dict[str, str]],
    *,
    max_age_hours: float = 24.0,
    limit_per_channel: int = DEFAULT_CHANNEL_FETCH_LIMIT,
    timeout_per_channel: float = 15.0,
) -> tuple[list[RawArticle], list[dict[str, str]]]:
    """
    Read-only batch fetch across configured Telegram channels using ONE shared Telethon
    client session. Never downloads media files during discovery.

    Returns `(articles, fallback_channels)` where `fallback_channels` lists any channels
    that failed or were skipped due to missing credentials / `FloodWaitError` so the
    caller can automatically fall back to `t.me/s/`.
    """
    if not channels:
        return [], []

    api_id, api_hash, session_string = get_telethon_credentials()
    if not (api_id and api_hash and session_string):
        return [], list(channels)

    try:
        client = _build_telethon_client(session_string, api_id, api_hash)
    except Exception as exc:
        logger.warning(
            "Telethon unavailable (%s); falling back to public t.me/s/ web scraper.",
            str(exc)[:140],
        )
        return [], list(channels)

    all_articles: list[RawArticle] = []
    fallback_channels: list[dict[str, str]] = []

    try:
        await asyncio.wait_for(client.connect(), timeout=20.0)
        if hasattr(client, "is_user_authorized"):
            authorized = await asyncio.wait_for(client.is_user_authorized(), timeout=15.0)
            if not authorized:
                logger.warning(
                    "Telethon session is not authorized; falling back to public t.me/s/ web scraper."
                )
                return [], list(channels)

        for idx, ch in enumerate(channels):
            username = (ch.get("username") or "").strip().lstrip("@")
            if not username:
                continue
            try:
                raw_msgs = await asyncio.wait_for(
                    client.get_messages(username, limit=limit_per_channel),
                    timeout=timeout_per_channel,
                )
                msg_list = list(raw_msgs) if raw_msgs is not None else []
                parsed = parse_telethon_channel_messages(
                    msg_list,
                    ch,
                    max_age_hours=max_age_hours,
                )
                all_articles.extend(parsed)
            except Exception as exc:
                flood_secs = _is_flood_wait_error(exc)
                if flood_secs is not None:
                    logger.warning(
                        "Telethon FloodWaitError (%ds) while fetching @%s; falling back to t.me/s/ for remaining %d channel(s).",
                        flood_secs,
                        username,
                        len(channels) - idx,
                    )
                    fallback_channels.extend(channels[idx:])
                    break
                logger.warning(
                    "Telethon fetch failed for @%s (%s); falling back to t.me/s/.",
                    username,
                    str(exc)[:160],
                )
                fallback_channels.append(ch)
    except Exception as exc:
        flood_secs = _is_flood_wait_error(exc)
        if flood_secs is not None:
            logger.warning(
                "Telethon connect hit FloodWaitError (%ds); falling back to t.me/s/.",
                flood_secs,
            )
        else:
            logger.warning(
                "Telethon client session error (%s); falling back to t.me/s/.",
                str(exc)[:160],
            )
        return [], list(channels)
    finally:
        try:
            await client.disconnect()
        except Exception as disc_exc:
            logger.debug("Telethon disconnect skipped: %s", str(disc_exc)[:120])

    logger.info(
        "Telethon MTProto discovered %d posts across %d channels (%d fallback to t.me/s/).",
        len(all_articles),
        len(channels) - len(fallback_channels),
        len(fallback_channels),
    )
    return all_articles, fallback_channels


def _create_telethon_temp_mp4() -> Path:
    with tempfile.NamedTemporaryFile(prefix="kgn_telethon_video_", suffix=".mp4", delete=False) as tmp:
        return Path(tmp.name)


async def download_telethon_video_to_temp(
    telethon_url: str,
    *,
    max_bytes: Optional[int] = None,
    timeout_sec: float = 90.0,
) -> tuple[Optional[Path], str]:
    """
    Lazily download ONE single Telegram video referenced by `telethon://<channel>/<msg_id>`
    to a temporary `.mp4` file right before publishing.

    Returns `(temp_path, "")` on success, or `(None, exact_failure_reason)` on failure.
    The caller is responsible for deleting `temp_path` in a `finally:` block.
    """
    parsed = parse_telethon_video_url(telethon_url)
    if parsed is None:
        return None, "invalid_telethon_video_url"
    username, msg_id = parsed

    api_id, api_hash, session_string = get_telethon_credentials()
    if not (api_id and api_hash and session_string):
        return None, "telethon_credentials_missing"

    eff_max_bytes = get_max_telethon_video_bytes() if max_bytes is None else max(1, int(max_bytes))

    try:
        client = _build_telethon_client(session_string, api_id, api_hash)
    except Exception as exc:
        return None, f"telethon_client_init_error:{str(exc)[:120]}"

    tmp_path: Optional[Path] = None
    try:
        await asyncio.wait_for(client.connect(), timeout=min(20.0, timeout_sec))
        if hasattr(client, "is_user_authorized"):
            authorized = await asyncio.wait_for(client.is_user_authorized(), timeout=15.0)
            if not authorized:
                return None, "telethon_session_unauthorized"

        msg = await asyncio.wait_for(
            client.get_messages(username, ids=msg_id),
            timeout=min(30.0, timeout_sec),
        )
        if isinstance(msg, list):
            msg = msg[0] if msg else None
        if msg is None:
            return None, f"telethon_message_not_found:@{username}/{msg_id}"

        is_vid, declared_size, _kind = extract_telethon_message_video_info(msg)
        if not is_vid:
            return None, f"telethon_message_has_no_video:@{username}/{msg_id}"
        if declared_size > eff_max_bytes:
            return None, f"telethon_video_exceeds_limit:{declared_size}>{eff_max_bytes}"

        tmp_path = await asyncio.to_thread(_create_telethon_temp_mp4)
        downloaded = await asyncio.wait_for(
            client.download_media(msg, file=str(tmp_path)),
            timeout=timeout_sec,
        )
        resolved_path = Path(downloaded) if downloaded else tmp_path
        if resolved_path != tmp_path:
            # Clean up unused placeholder temp file if Telethon wrote to a different path
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
            tmp_path = resolved_path

        if not tmp_path.exists():
            return None, "telethon_download_missing_output"
        actual_size = tmp_path.stat().st_size
        if actual_size <= 0:
            tmp_path.unlink(missing_ok=True)
            return None, "telethon_download_empty_0_bytes"
        if actual_size > eff_max_bytes:
            tmp_path.unlink(missing_ok=True)
            return None, f"telethon_downloaded_video_exceeds_limit:{actual_size}>{eff_max_bytes}"

        logger.info(
            "Lazily downloaded Telethon video @%s/%d (%d bytes) -> %s",
            username,
            msg_id,
            actual_size,
            tmp_path.name,
        )
        return tmp_path, ""
    except asyncio.TimeoutError:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        return None, f"telethon_download_timeout:{timeout_sec}s"
    except Exception as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        flood_secs = _is_flood_wait_error(exc)
        if flood_secs is not None:
            return None, f"telethon_flood_wait:{flood_secs}s"
        return None, f"telethon_download_error:{type(exc).__name__}:{str(exc)[:120]}"
    finally:
        try:
            await client.disconnect()
        except Exception:
            pass
