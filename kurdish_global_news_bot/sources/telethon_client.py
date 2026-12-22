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
    """Return max direct Telegram upload video size in bytes (`TG_MAX_VIDEO_MB`, default 48 MB)."""
    max_mb = max(1, min(48, int(getattr(config, "TG_MAX_VIDEO_MB", 48) or 48)))
    return max_mb * 1024 * 1024


def get_compressible_telethon_video_max_bytes() -> int:
    """
    Return upper raw Telethon video size in bytes eligible for FFmpeg compression
    down below `TG_MAX_VIDEO_MB` (`TG_COMPRESSIBLE_VIDEO_MAX_MB`, default 100 MB).
    """
    direct_mb = max(1, min(48, int(getattr(config, "TG_MAX_VIDEO_MB", 48) or 48)))
    raw_cap_mb = int(getattr(config, "TG_COMPRESSIBLE_VIDEO_MAX_MB", 100) or 100)
    eff_mb = max(direct_mb, min(150, raw_cap_mb))
    return eff_mb * 1024 * 1024


def get_max_media_group_items() -> int:
    """Return max items allowed in a Telegram media group album (`MAX_MEDIA_GROUP_ITEMS`, 2..10)."""
    return max(2, min(10, int(getattr(config, "MAX_MEDIA_GROUP_ITEMS", 10) or 10)))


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


def _get_webpage_photo_obj(msg: Any) -> Any:
    """Return the webpage preview photo object from a Telethon Message if present, else None."""
    if msg is None:
        return None
    web_preview = getattr(msg, "web_preview", None)
    if web_preview is not None:
        wp_photo = getattr(web_preview, "photo", None)
        if wp_photo is not None:
            return wp_photo
    media = getattr(msg, "media", None)
    webpage = getattr(media, "webpage", None) if media is not None else None
    if webpage is not None:
        wp_photo = getattr(webpage, "photo", None)
        if wp_photo is not None:
            return wp_photo
    return None


def extract_telethon_message_webpage_photo(msg: Any) -> bool:
    """Return True when a Telethon Message carries a webpage preview photo (`web_preview.photo`)."""
    if msg is None or getattr(msg, "sticker", False) or getattr(msg, "gif", False):
        return False
    return _get_webpage_photo_obj(msg) is not None


def extract_telethon_message_photo_info(msg: Any) -> bool:
    """
    Detect whether a Telethon `Message` carries a publishable Telegram photo:
      - Standard photo (`msg.photo`)
      - Non-sticker static image document (`msg.document` with `image/jpeg`, `image/png`, `image/webp`)
    """
    if msg is None or getattr(msg, "sticker", False) or getattr(msg, "gif", False):
        return False
    if getattr(msg, "photo", None):
        return True
    doc = getattr(msg, "document", None)
    if doc:
        mime = str(getattr(doc, "mime_type", "") or "").strip().lower()
        if mime in ("image/jpeg", "image/jpg", "image/png", "image/webp"):
            return True
    return False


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
    compress_cap_bytes = (
        get_compressible_telethon_video_max_bytes()
        if max_video_bytes is None
        else max_vid_bytes
    )
    compress_cap_mb = compress_cap_bytes / (1024 * 1024)

    # Group ONLY album messages sharing a genuine non-None, non-zero `grouped_id`.
    # Unrelated messages with `grouped_id=None` MUST NEVER be merged together.
    groups: list[list[Any]] = []
    grouped_index: dict[Any, list[Any]] = {}
    for msg in messages:
        if msg is None or getattr(msg, "id", None) is None:
            continue
        gid = getattr(msg, "grouped_id", None)
        if gid is not None and not isinstance(gid, bool) and str(gid).strip() not in ("", "0"):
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

        # Detect all eligible media items (photos & videos within TG_MAX_VIDEO_MB) in ascending msg.id order
        max_album_items = get_max_media_group_items()
        video_url: Optional[str] = None
        single_photo_url: Optional[str] = None
        webpage_photo_url: Optional[str] = None
        oversized_mb: Optional[float] = None
        selected_kind = ""
        album_items: list[dict[str, str]] = []
        for m in ordered:
            m_id = int(getattr(m, "id", 0) or 0)
            if m_id <= 0:
                continue
            is_vid, size_bytes, kind = extract_telethon_message_video_info(m)
            if is_vid:
                if size_bytes > compress_cap_bytes:
                    oversized_mb = size_bytes / (1024 * 1024)
                    logger.info(
                        "Telethon post @%s/%d: skipping oversized %s (%.1f MB > %.0f MB limit)",
                        username,
                        m_id,
                        kind or "video",
                        oversized_mb,
                        compress_cap_mb,
                    )
                    continue
                if size_bytes > max_vid_bytes:
                    logger.info(
                        "Telethon post @%s/%d: %s (%.1f MB) is between %.0f MB and %.0f MB; queuing for FFmpeg compression at publish time",
                        username,
                        m_id,
                        kind or "video",
                        size_bytes / (1024 * 1024),
                        max_vid_mb,
                        compress_cap_mb,
                    )
                vid_uri = make_telethon_video_url(username, m_id)
                if video_url is None:
                    video_url = vid_uri
                    selected_kind = kind or "video"
                # Album videos exceeding direct 48 MB limit are not added to media_group
                # unless within direct cap; standalone video still publishes via compressed send_video.
                if size_bytes <= max_vid_bytes and len(album_items) < max_album_items:
                    album_items.append({"type": "video", "url": vid_uri})
                continue

            if extract_telethon_message_photo_info(m):
                photo_uri = make_telethon_video_url(username, m_id)
                if single_photo_url is None:
                    single_photo_url = photo_uri
                if len(album_items) < max_album_items:
                    album_items.append({"type": "photo", "url": photo_uri})
                continue

            if extract_telethon_message_webpage_photo(m):
                if webpage_photo_url is None:
                    webpage_photo_url = make_telethon_video_url(username, m_id)

        media_group = [dict(item) for item in album_items] if len(album_items) >= 2 else []
        resolved_image_url: Optional[str] = (
            (single_photo_url or webpage_photo_url) if not media_group else None
        )
        if media_group:
            n_photos = sum(1 for item in media_group if item["type"] == "photo")
            n_videos = sum(1 for item in media_group if item["type"] == "video")
            logger.info(
                "Telethon album @%s/%d: lazy media_group collected (%d items: %d photo, %d video)",
                username,
                post_id,
                len(media_group),
                n_photos,
                n_videos,
            )
        elif video_url:
            logger.info(
                "Telethon post @%s/%d: lazy video_url set (%s, kind=%s)",
                username,
                post_id,
                video_url,
                selected_kind,
            )
        elif resolved_image_url:
            logger.info(
                "Telethon post @%s/%d: lazy image_url set (%s)",
                username,
                post_id,
                resolved_image_url,
            )
        elif oversized_mb is None:
            logger.info("Telethon post @%s/%d: no video or photo attached", username, post_id)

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
                image_url=resolved_image_url,
                video_url=video_url,
                media_group=media_group,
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
    timeout_per_channel: float = 6.0,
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
        await asyncio.wait_for(client.connect(), timeout=10.0)
        if hasattr(client, "is_user_authorized"):
            authorized = await asyncio.wait_for(client.is_user_authorized(), timeout=5.0)
            if not authorized:
                logger.warning(
                    "Telethon session is not authorized; falling back to public t.me/s/ web scraper."
                )
                return [], list(channels)

        # Parallel per-channel fetch: sequential reads of 32 channels blew
        # the whole-source timeout and lost every completed channel.
        semaphore = asyncio.Semaphore(8)
        flood_hit = asyncio.Event()

        async def _fetch_one(ch: dict[str, str]) -> None:
            username = (ch.get("username") or "").strip().lstrip("@")
            if not username:
                return
            if flood_hit.is_set():
                fallback_channels.append(ch)
                return
            async with semaphore:
                if flood_hit.is_set():
                    fallback_channels.append(ch)
                    return
                try:
                    raw_msgs = await asyncio.wait_for(
                        client.get_messages(username, limit=limit_per_channel),
                        timeout=timeout_per_channel,
                    )
                    msg_list = list(raw_msgs) if raw_msgs is not None else []
                    all_articles.extend(
                        parse_telethon_channel_messages(
                            msg_list, ch, max_age_hours=max_age_hours
                        )
                    )
                except Exception as exc:
                    flood_secs = _is_flood_wait_error(exc)
                    if flood_secs is not None:
                        flood_hit.set()
                        logger.warning(
                            "Telethon FloodWaitError (%ds) while fetching @%s; "
                            "falling back to t.me/s/ for remaining channel(s).",
                            flood_secs, username,
                        )
                    else:
                        logger.warning(
                            "Telethon fetch failed for @%s (%s); falling back to t.me/s/.",
                            username, str(exc)[:160],
                        )
                    fallback_channels.append(ch)

        tasks = [asyncio.ensure_future(_fetch_one(ch)) for ch in channels]
        done, pending = await asyncio.wait(tasks, timeout=25.0)
        if pending:
            logger.warning(
                "Telethon fetch budget hit; returning partial results "
                "(%d/%d channels done).", len(done), len(tasks),
            )
            for task in pending:
                task.cancel()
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


def _create_telethon_temp_media(media_type: str) -> Path:
    suffix = ".mp4" if media_type == "video" else ".jpg"
    prefix = "kgn_telethon_album_vid_" if media_type == "video" else "kgn_telethon_album_img_"
    with tempfile.NamedTemporaryFile(prefix=prefix, suffix=suffix, delete=False) as tmp:
        return Path(tmp.name)


async def download_telethon_media_group_to_temp(
    items: list[dict[str, str]],
    *,
    max_video_bytes: Optional[int] = None,
    max_photo_bytes: Optional[int] = None,
    timeout_sec: float = 120.0,
) -> tuple[list[dict[str, Any]], str]:
    """
    Lazily download a batch of `telethon://<channel>/<msg_id>` album items (photos and/or videos)
    using ONE shared Telethon client session right before `send_media_group`.

    Returns `(downloaded_items, error_reason)` where each entry in `downloaded_items` is:
      `{"type": "photo"|"video", "url": str, "path": Path}`
    The caller MUST delete every `item["path"]` in a `finally:` block.
    """
    if not items:
        return [], "empty_media_group"

    api_id, api_hash, session_string = get_telethon_credentials()
    if not (api_id and api_hash and session_string):
        return [], "telethon_credentials_missing"

    eff_max_vid = get_max_telethon_video_bytes() if max_video_bytes is None else max(1, int(max_video_bytes))
    eff_max_photo = (
        max(1, int(getattr(config, "MAX_IMAGE_SIZE_BYTES", 10 * 1024 * 1024) or (10 * 1024 * 1024)))
        if max_photo_bytes is None
        else max(1, int(max_photo_bytes))
    )
    # Telegram Bot API supports photos up to 10 MB
    eff_max_photo = max(eff_max_photo, 10 * 1024 * 1024)

    parsed_entries: list[tuple[str, str, str, int]] = []
    ids_by_channel: dict[str, list[int]] = {}
    for entry in items[: get_max_media_group_items()]:
        m_type = str(entry.get("type") or "").strip().lower()
        m_url = str(entry.get("url") or "").strip()
        if m_type not in ("photo", "video"):
            continue
        parsed = parse_telethon_video_url(m_url)
        if parsed is None:
            continue
        uname, mid = parsed
        parsed_entries.append((m_type, m_url, uname, mid))
        ids_by_channel.setdefault(uname, [])
        if mid not in ids_by_channel[uname]:
            ids_by_channel[uname].append(mid)

    if not parsed_entries:
        return [], "no_valid_telethon_album_uris"

    try:
        client = _build_telethon_client(session_string, api_id, api_hash)
    except Exception as exc:
        return [], f"telethon_client_init_error:{str(exc)[:120]}"

    downloaded: list[dict[str, Any]] = []
    try:
        await asyncio.wait_for(client.connect(), timeout=min(20.0, timeout_sec))
        if hasattr(client, "is_user_authorized"):
            authorized = await asyncio.wait_for(client.is_user_authorized(), timeout=15.0)
            if not authorized:
                return [], "telethon_session_unauthorized"

        fetched_msgs: dict[tuple[str, int], Any] = {}
        for uname, msg_ids in ids_by_channel.items():
            raw_res = await asyncio.wait_for(
                client.get_messages(uname, ids=msg_ids if len(msg_ids) > 1 else msg_ids[0]),
                timeout=min(30.0, timeout_sec),
            )
            msg_list = raw_res if isinstance(raw_res, list) else ([raw_res] if raw_res is not None else [])
            for msg in msg_list:
                if msg is not None and getattr(msg, "id", None) is not None:
                    fetched_msgs[(uname, int(msg.id))] = msg

        for m_type, m_url, uname, mid in parsed_entries:
            msg = fetched_msgs.get((uname, mid))
            if msg is None:
                logger.warning("Telethon album item @%s/%d not found; skipping item.", uname, mid)
                continue

            if m_type == "video":
                is_vid, declared_size, _kind = extract_telethon_message_video_info(msg)
                if not is_vid:
                    logger.warning("Telethon album item @%s/%d has no video; skipping item.", uname, mid)
                    continue
                if declared_size > eff_max_vid:
                    logger.warning(
                        "Telethon album video @%s/%d exceeds limit (%d > %d); skipping item.",
                        uname,
                        mid,
                        declared_size,
                        eff_max_vid,
                    )
                    continue
                size_cap = eff_max_vid
            else:
                if not extract_telethon_message_photo_info(msg):
                    logger.warning("Telethon album item @%s/%d has no photo; skipping item.", uname, mid)
                    continue
                size_cap = eff_max_photo

            tmp_path: Optional[Path] = None
            try:
                tmp_path = await asyncio.to_thread(_create_telethon_temp_media, m_type)
                dl_res = await asyncio.wait_for(
                    client.download_media(msg, file=str(tmp_path)),
                    timeout=timeout_sec,
                )
                resolved_path = Path(dl_res) if dl_res else tmp_path
                if resolved_path != tmp_path:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except Exception:
                        pass
                    tmp_path = resolved_path

                if not tmp_path.exists():
                    logger.warning("Telethon album download missing output for @%s/%d", uname, mid)
                    continue
                actual_size = tmp_path.stat().st_size
                if actual_size <= 0 or actual_size > size_cap:
                    tmp_path.unlink(missing_ok=True)
                    logger.warning(
                        "Telethon album item @%s/%d invalid size (%d bytes, cap=%d); skipping.",
                        uname,
                        mid,
                        actual_size,
                        size_cap,
                    )
                    continue

                downloaded.append({"type": m_type, "url": m_url, "path": tmp_path})
            except Exception as item_exc:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                flood_secs = _is_flood_wait_error(item_exc)
                if flood_secs is not None:
                    return downloaded, f"telethon_flood_wait:{flood_secs}s"
                logger.warning(
                    "Telethon album item @%s/%d download error: %s",
                    uname,
                    mid,
                    str(item_exc)[:140],
                )
                continue

        if not downloaded:
            return [], "telethon_album_no_items_downloaded"
        return downloaded, ""
    except asyncio.TimeoutError:
        return downloaded, f"telethon_album_timeout:{timeout_sec}s"
    except Exception as exc:
        flood_secs = _is_flood_wait_error(exc)
        if flood_secs is not None:
            return downloaded, f"telethon_flood_wait:{flood_secs}s"
        return downloaded, f"telethon_album_error:{type(exc).__name__}:{str(exc)[:120]}"
    finally:
        try:
            await client.disconnect()
        except Exception:
            pass


def _create_telethon_temp_photo() -> Path:
    with tempfile.NamedTemporaryFile(prefix="kgn_telethon_photo_", suffix=".jpg", delete=False) as tmp:
        return Path(tmp.name)


async def download_telethon_photo_to_temp(
    telethon_url: str,
    *,
    max_bytes: Optional[int] = None,
    timeout_sec: float = 45.0,
) -> tuple[Optional[Path], str]:
    """
    Lazily download ONE single Telegram photo (direct `msg.photo`, image document, or
    webpage preview photo) referenced by `telethon://<channel>/<msg_id>` to a temporary
    `.jpg` file right before building a branded news card.

    Returns `(temp_path, "")` on success, or `(None, exact_failure_reason)` on failure.
    The caller MUST delete `temp_path` in a `finally:` block.
    """
    parsed = parse_telethon_video_url(telethon_url)
    if parsed is None:
        return None, "invalid_telethon_photo_url"
    username, msg_id = parsed

    api_id, api_hash, session_string = get_telethon_credentials()
    if not (api_id and api_hash and session_string):
        return None, "telethon_credentials_missing"

    cfg_max_img = int(getattr(config, "MAX_IMAGE_SIZE_BYTES", 10 * 1024 * 1024) or (10 * 1024 * 1024))
    eff_max_bytes = max(cfg_max_img, 10 * 1024 * 1024) if max_bytes is None else max(1, int(max_bytes))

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

        has_direct_photo = extract_telethon_message_photo_info(msg)
        wp_photo = None if has_direct_photo else _get_webpage_photo_obj(msg)
        if not has_direct_photo and wp_photo is None:
            return None, f"telethon_message_has_no_photo:@{username}/{msg_id}"

        tmp_path = await asyncio.to_thread(_create_telethon_temp_photo)
        download_target = msg if has_direct_photo else wp_photo
        downloaded = await asyncio.wait_for(
            client.download_media(download_target, file=str(tmp_path)),
            timeout=timeout_sec,
        )
        resolved_path = Path(downloaded) if downloaded else tmp_path
        if resolved_path != tmp_path:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
            tmp_path = resolved_path

        if not tmp_path.exists():
            return None, "telethon_photo_download_missing_output"
        actual_size = tmp_path.stat().st_size
        if actual_size <= 0:
            tmp_path.unlink(missing_ok=True)
            return None, "telethon_photo_download_empty_0_bytes"
        if actual_size > eff_max_bytes:
            tmp_path.unlink(missing_ok=True)
            return None, f"telethon_photo_exceeds_limit:{actual_size}>{eff_max_bytes}"

        logger.info(
            "Lazily downloaded Telethon photo @%s/%d (%d bytes) -> %s",
            username,
            msg_id,
            actual_size,
            tmp_path.name,
        )
        return tmp_path, ""
    except asyncio.TimeoutError:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        return None, f"telethon_photo_download_timeout:{timeout_sec}s"
    except Exception as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        flood_secs = _is_flood_wait_error(exc)
        if flood_secs is not None:
            return None, f"telethon_flood_wait:{flood_secs}s"
        return None, f"telethon_photo_download_error:{type(exc).__name__}:{str(exc)[:120]}"
    finally:
        try:
            await client.disconnect()
        except Exception:
            pass


async def download_telethon_video_to_temp(
    telethon_url: str,
    *,
    max_bytes: Optional[int] = None,
    allow_compressible: bool = False,
    timeout_sec: float = 90.0,
) -> tuple[Optional[Path], str]:
    """
    Lazily download ONE single Telegram video referenced by `telethon://<channel>/<msg_id>`
    to a temporary `.mp4` file right before publishing.

    When `allow_compressible=True` and `max_bytes` is None, allows videos up to
    `TG_COMPRESSIBLE_VIDEO_MAX_MB` (default 100 MB) so the caller can compress
    48–100 MB videos down below `TG_MAX_VIDEO_MB` (48 MB) via FFmpeg.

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

    if max_bytes is not None:
        eff_max_bytes = max(1, int(max_bytes))
    elif allow_compressible:
        eff_max_bytes = get_compressible_telethon_video_max_bytes()
    else:
        eff_max_bytes = get_max_telethon_video_bytes()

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
