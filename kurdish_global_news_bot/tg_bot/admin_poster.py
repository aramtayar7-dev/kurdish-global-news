"""
Kurdish Global News Bot — Instant Admin Manual Poster

Allows the authorized channel admin (ADMIN_CHAT_ID) to send a Photo+Caption
or Text-only message directly to the Telegram bot in private chat and
immediately publish a branded 1280x720 news card to TELEGRAM_CHANNEL_ID.

- Strict security: only accepts messages from int(ADMIN_CHAT_ID).
- Zero LLM / translation calls: preserves admin Kurdish text verbatim.
- Photo+Caption: downloads highest-resolution photo (photo[-1]) for card_generator.py.
- Text-only: passes image_bytes=None so background_selector.py picks the matching theme.
"""

from __future__ import annotations

from datetime import datetime, timezone
import asyncio
import inspect
import logging
import re
import tempfile
from pathlib import Path
from typing import Any, Optional

from telegram import Bot, Message
from telegram.constants import ParseMode

import config
from core.importance_ranker import (
    is_bashur_article,
    is_cybersecurity_article,
    is_economy_article,
    is_politics_or_war,
)
from processing.card_generator import NewsCardGenerator
from processing.content_formatter import ContentFormatter
from storage.models import Article

logger = logging.getLogger(__name__)


def _redact_error(text: str) -> str:
    """Scrub tokens/keys lazily before logging or replying to admin."""
    try:
        from monitoring.watchdog import redact_secrets

        return redact_secrets(text)
    except Exception:
        return text

_BREAKING_PREFIX_RE = re.compile(
    r"^(?:🔴\s*)?بەپەلە(?:\s*[:|\-–—]\s*|\s+|$)"
)
_ADMIN_URL_RE = re.compile(
    r"(?:https?://[^\s<>\"'()]+|\b(?:t\.me|telegram\.me|telegram\.dog)/[^\s<>\"'()]+)",
    re.IGNORECASE,
)
_URL_TRAILING_PUNCT = ".,;!?،؛»)\"'|"


def extract_and_strip_admin_url(raw_text: str) -> tuple[str, str]:
    """
    Extract the first URL (`http(s)://...` or `t.me/...`) from admin text
    and strip all raw URLs from the body so captions only show a clean `🔗 سەرچاوە` link.
    """
    text = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n")
    extracted_url = ""

    def _replace(match: re.Match[str]) -> str:
        nonlocal extracted_url
        candidate = match.group(0).rstrip(_URL_TRAILING_PUNCT)
        if not extracted_url and candidate:
            if not candidate.lower().startswith(("http://", "https://")):
                candidate = f"https://{candidate}"
            extracted_url = candidate
        return " "

    stripped = _ADMIN_URL_RE.sub(_replace, text)
    cleaned_lines: list[str] = []
    for line in stripped.split("\n"):
        # Clean stray prefix markers left after removing a standalone source URL
        line_clean = re.sub(
            r"(?:🔗|سەرچاوە|source)\s*[:\-–—]?\s*$",
            "",
            line,
            flags=re.IGNORECASE,
        )
        line_clean = re.sub(r"[ \t]{2,}", " ", line_clean).strip()
        if line_clean:
            cleaned_lines.append(line_clean)

    return "\n".join(cleaned_lines), extracted_url


def _parse_int_id(value: Any) -> Optional[int]:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def is_authorized_admin_message(
    message: Optional[Message],
    admin_chat_id: Any = None,
) -> bool:
    """
    Strictly verify that the incoming Telegram message comes from ADMIN_CHAT_ID
    in a private chat. Any other user or missing ID is rejected/ignored.
    """
    if message is None:
        return False

    target_id = _parse_int_id(
        admin_chat_id if admin_chat_id is not None else config.ADMIN_CHAT_ID
    )
    if target_id is None:
        return False

    from_user = getattr(message, "from_user", None)
    if from_user is None or getattr(from_user, "id", None) is None:
        return False

    try:
        sender_id = int(from_user.id)
    except (TypeError, ValueError):
        return False

    if sender_id != target_id:
        return False

    chat = getattr(message, "chat", None)
    chat_type = getattr(chat, "type", None) if chat is not None else None
    if chat_type is not None and str(chat_type).lower() != "private":
        return False

    return True


def parse_admin_post_text(raw_text: str) -> tuple[str, str, bool]:
    """
    Parse admin message text into (headline, summary, is_breaking).

    - Detects leading 'بەپەلە' to set is_breaking=True without double-prefixing.
    - Multi-line: line 1 becomes headline, remaining lines become summary.
    - Single-line: becomes headline with empty summary (no duplicate body).
    """
    text = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return "", "", False

    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if not lines:
        return "", "", False

    is_breaking = False
    first_line = lines[0]
    match = _BREAKING_PREFIX_RE.match(first_line)
    if match:
        is_breaking = True
        remainder = first_line[match.end():].strip()
        if remainder:
            lines[0] = remainder
        elif len(lines) > 1:
            lines = lines[1:]
        else:
            lines[0] = first_line

    headline = lines[0]
    summary = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""
    return headline, summary, is_breaking


def infer_admin_article_category(headline: str, summary: str) -> str:
    """
    Infer the best-fitting visual category badge and background theme hint
    from the admin's Kurdish text without altering the text itself.
    """
    probe = Article(
        original_title=headline,
        translated_title=headline,
        translated_summary=summary,
        source_name="",
    )
    if is_bashur_article(probe):
        return "kurdistan"
    if is_cybersecurity_article(probe):
        return "cybersecurity"
    if is_economy_article(probe):
        return "economy_energy"
    if is_politics_or_war(probe):
        return "military_conflict"
    return "politics_world"


def build_admin_article(raw_text: str, source_name: str = "") -> Article:
    """
    Construct an Article directly from the admin's Kurdish text with zero
    translation or LLM rewriting, extracting any embedded source URL cleanly.
    """
    clean_text, extracted_url = extract_and_strip_admin_url(raw_text)
    headline, summary, is_breaking = parse_admin_post_text(clean_text)
    category = infer_admin_article_category(headline, summary)
    return Article(
        original_title=headline,
        translated_title=headline,
        translated_summary=summary,
        original_url=extracted_url,
        category=category,
        source_name=source_name,
        is_breaking=is_breaking,
        importance_score=9.5 if is_breaking else 7.5,
    )


async def download_highest_res_photo(
    bot: Bot,
    message: Message,
) -> Optional[bytes]:
    """Download the highest-resolution photo attached to a Telegram message."""
    photos = getattr(message, "photo", None)
    if not photos:
        return None
    largest = photos[-1]
    tg_file = await bot.get_file(largest.file_id)
    data = await tg_file.download_as_bytearray()
    return bytes(data)


def extract_admin_video_file_id(message: Optional[Message]) -> Optional[str]:
    """
    Extract Telegram `file_id` for video, animation, or video/* document
    without downloading or re-encoding the media.
    """
    if message is None:
        return None

    for attr in ("video", "animation"):
        media = getattr(message, attr, None)
        file_id = getattr(media, "file_id", None) if media is not None else None
        if isinstance(file_id, str) and file_id.strip():
            return file_id.strip()

    doc = getattr(message, "document", None)
    if doc is not None:
        mime = str(getattr(doc, "mime_type", "") or "").strip().lower()
        file_id = getattr(doc, "file_id", None)
        if mime.startswith("video/") and isinstance(file_id, str) and file_id.strip():
            return file_id.strip()

    return None


def extract_admin_video_file_size(message: Optional[Message]) -> Optional[int]:
    """Return declared byte size of an attached admin video/animation/video-document if available."""
    if message is None:
        return None
    for attr in ("video", "animation"):
        media = getattr(message, attr, None)
        if media is not None and isinstance(getattr(media, "file_id", None), str):
            raw_size = getattr(media, "file_size", None)
            if isinstance(raw_size, (int, float)) and raw_size > 0:
                return int(raw_size)
    doc = getattr(message, "document", None)
    if doc is not None:
        mime = str(getattr(doc, "mime_type", "") or "").strip().lower()
        if mime.startswith("video/") and isinstance(getattr(doc, "file_id", None), str):
            raw_size = getattr(doc, "file_size", None)
            if isinstance(raw_size, (int, float)) and raw_size > 0:
                return int(raw_size)
    return None


def _resolve_serverless_tmp_dir() -> str:
    """Use `/tmp` on Linux/Vercel serverless (read-only `/var/task`), falling back to OS tempdir on Windows."""
    if Path("/tmp").is_dir():
        return "/tmp"
    return tempfile.gettempdir()


async def _download_and_watermark_admin_video(
    bot: Bot,
    file_id: str,
    *,
    work_dir: Path,
    max_bytes: int,
    timeout_sec: float,
    declared_size: Optional[int] = None,
) -> Optional[Path]:
    """
    Download an admin Telegram video `file_id` into `work_dir` (inside `/tmp` on Vercel)
    and apply the subtle top-right KGN circular logo watermark via `processing.video_processor`.

    Returns the watermarked `.mp4` `Path` on success, or `None` (logging a `WARNING`)
    when the video exceeds `max_bytes` or downloading/watermarking fails or times out,
    so the caller safely falls back to sending the original `file_id`.
    """
    from processing.video_processor import apply_brand_watermark, resolve_logo_path

    if declared_size is not None and declared_size > max_bytes:
        logger.warning(
            "Admin video size (%.1f MB) exceeds ADMIN_VIDEO_WATERMARK_MAX_MB (%.0f MB); "
            "falling back to original file_id.",
            declared_size / (1024 * 1024),
            max_bytes / (1024 * 1024),
        )
        return None

    try:
        tg_file = await asyncio.wait_for(bot.get_file(file_id), timeout=min(15.0, timeout_sec))
        tg_file_size = getattr(tg_file, "file_size", None)
        if isinstance(tg_file_size, (int, float)) and tg_file_size > max_bytes:
            logger.warning(
                "Admin video Telegram file_size (%.1f MB) exceeds ADMIN_VIDEO_WATERMARK_MAX_MB (%.0f MB); "
                "falling back to original file_id.",
                float(tg_file_size) / (1024 * 1024),
                max_bytes / (1024 * 1024),
            )
            return None

        raw_path = work_dir / "admin_input.mp4"
        dl_to_drive = getattr(tg_file, "download_to_drive", None)
        if inspect.iscoroutinefunction(dl_to_drive):
            await asyncio.wait_for(
                dl_to_drive(custom_path=str(raw_path)),
                timeout=min(20.0, timeout_sec),
            )
        else:
            raw_bytes = await asyncio.wait_for(
                tg_file.download_as_bytearray(),
                timeout=min(20.0, timeout_sec),
            )
            await asyncio.to_thread(raw_path.write_bytes, bytes(raw_bytes))

        if not raw_path.exists():
            logger.warning(
                "Admin video download produced no local file (%s); falling back to original file_id.",
                file_id[:32],
            )
            return None

        actual_size = raw_path.stat().st_size
        if actual_size <= 0:
            logger.warning(
                "Admin video download was empty (0 bytes); falling back to original file_id."
            )
            return None
        if actual_size > max_bytes:
            logger.warning(
                "Downloaded admin video (%.1f MB) exceeds ADMIN_VIDEO_WATERMARK_MAX_MB (%.0f MB); "
                "falling back to original file_id.",
                actual_size / (1024 * 1024),
                max_bytes / (1024 * 1024),
            )
            return None

        branded_str, was_branded = await apply_brand_watermark(
            raw_path,
            timeout_sec=timeout_sec,
            logo_path=resolve_logo_path(),
            corner="top_right",
            output_dir=work_dir,
        )
        if not was_branded or not branded_str:
            logger.warning(
                "Admin video KGN watermarking did not succeed; falling back to original file_id."
            )
            return None

        branded_path = Path(branded_str)
        if not branded_path.exists() or branded_path.stat().st_size <= 0:
            logger.warning(
                "Admin watermarked video file missing/empty; falling back to original file_id."
            )
            return None
        return branded_path
    except asyncio.TimeoutError:
        logger.warning(
            "Admin video download/watermarking timed out after %.1fs; falling back to original file_id.",
            timeout_sec,
        )
        return None
    except Exception as exc:
        logger.warning(
            "Admin video watermarking failed (%s: %s); falling back to original file_id.",
            type(exc).__name__,
            _redact_error(str(exc))[:160],
        )
        return None


def _build_channel_message_link(
    channel_id: Any,
    message_id: Optional[int],
    channel_handle: str = "",
) -> str:
    if not message_id:
        return ""
    handle = (channel_handle or "").strip().lstrip("@")
    if handle:
        return f"https://t.me/{handle}/{message_id}"
    cid = str(channel_id or "").strip()
    if cid.startswith("@"):
        return f"https://t.me/{cid.lstrip('@')}/{message_id}"
    if cid.startswith("-100") and cid[4:].isdigit():
        return f"https://t.me/c/{cid[4:]}/{message_id}"
    return ""


async def _reply_admin(bot: Bot, message: Message, text: str) -> None:
    chat_id = getattr(getattr(message, "chat", None), "id", None) or getattr(
        getattr(message, "from_user", None), "id", None
    )
    if chat_id is None:
        return
    try:
        await bot.send_message(
            chat_id=chat_id,
            text=text,
            reply_to_message_id=getattr(message, "message_id", None),
            disable_web_page_preview=True,
        )
    except Exception as exc:
        logger.warning(
            "Failed to reply to admin chat_id=%s: %s",
            chat_id,
            _redact_error(str(exc))[:200],
        )


async def record_admin_post_in_db(
    article: Article,
    *,
    message_id: Optional[int],
    channel_id: Any = None,
    channel_handle: Optional[str] = None,
    db: Any = None,
    timeout_seconds: Optional[float] = None,
) -> Optional[int]:
    """
    Persist a manually published admin post with status='PUBLISHED' so the automated
    pipeline's 72h deduplicator sees it and avoids re-publishing the same story.
    Enforces strict bounded connection/query timeouts so slow Supabase responses
    cannot stall serverless admin webhooks.
    """
    target_db = db
    owns_db = False
    eff_timeout = max(
        0.1,
        float(
            timeout_seconds
            if timeout_seconds is not None
            else getattr(config, "ADMIN_DB_OPERATION_TIMEOUT_SECONDS", 8.0)
        ),
    )
    if target_db is None:
        if not (getattr(config, "SUPABASE_URL", "") and getattr(config, "SUPABASE_KEY", "")):
            return None
        from storage.supabase_db import SupabaseDatabase

        target_db = SupabaseDatabase(
            url=config.SUPABASE_URL,
            key=config.SUPABASE_KEY,
            max_retries=int(getattr(config, "ADMIN_DB_MAX_RETRIES", 2)),
            base_backoff=0.25,
            connect_timeout=float(getattr(config, "ADMIN_DB_CONNECT_TIMEOUT_SECONDS", 4.0)),
            read_timeout=float(getattr(config, "ADMIN_DB_READ_TIMEOUT_SECONDS", 6.0)),
        )
        owns_db = True

    async def _persist() -> Optional[int]:
        if owns_db:
            await target_db.connect()

        now_iso = datetime.now(timezone.utc).isoformat()
        raw_url = (article.canonical_url or article.original_url or "").strip()
        if not raw_url:
            msg_link = _build_channel_message_link(
                channel_id, message_id, channel_handle or ""
            )
            if msg_link:
                raw_url = msg_link
            else:
                ts_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
                raw_url = f"https://t.me/admin_manual/{message_id or ts_ms}"

        canon_url = Article.canonicalize_url(raw_url) or raw_url
        article.original_url = raw_url
        article.canonical_url = canon_url
        article.source_name = article.source_name or "Admin Manual"
        article.status = config.ArticleStatus.PUBLISHED
        article.published_at = now_iso
        article.processed_at = now_iso
        article.telegram_message_id = message_id
        article.normalized_title = Article.normalize_title(
            article.translated_title or article.original_title
        )
        article.compute_content_hash()
        article.compute_event_fingerprint()

        inserted_id = await target_db.insert_article(article)
        if inserted_id is None:
            existing = await target_db.get_article_by_canonical_url(canon_url)
            if existing is not None and existing.id is not None:
                await target_db.update_article_status(
                    existing.id,
                    config.ArticleStatus.PUBLISHED,
                    translated_title=article.translated_title,
                    translated_summary=article.translated_summary,
                    published_at=now_iso,
                    telegram_message_id=message_id,
                    source_name=article.source_name,
                )
                return existing.id
        return inserted_id

    try:
        return await asyncio.wait_for(_persist(), timeout=eff_timeout)
    except asyncio.TimeoutError:
        logger.error(
            "Timed out recording admin manual post in DB after %.2fs (message_id=%s).",
            eff_timeout,
            message_id,
        )
        return None
    except Exception as exc:
        logger.warning(
            "Failed to record admin manual post in DB (%s): %s",
            type(exc).__name__,
            _redact_error(str(exc))[:200],
        )
        return None
    finally:
        if owns_db:
            try:
                await asyncio.wait_for(target_db.close(), timeout=2.0)
            except Exception:
                pass


async def publish_admin_manual_post(
    bot: Bot,
    message: Optional[Message],
    *,
    card_generator: Optional[NewsCardGenerator] = None,
    formatter: Optional[ContentFormatter] = None,
    channel_id: Any = None,
    admin_chat_id: Any = None,
    channel_handle: Optional[str] = None,
    video_file_id: Optional[str] = None,
    photo_file_id: Optional[str] = None,
    caption_override: Optional[str] = None,
    force_breaking: Optional[bool] = None,
    reply_confirm: bool = True,
    db: Any = None,
) -> dict[str, Any]:
    """
    Validate admin authority, render the branded news card (or pass through video file_id),
    publish immediately to TELEGRAM_CHANNEL_ID, and confirm back to the admin in private chat.
    """
    if not is_authorized_admin_message(message, admin_chat_id=admin_chat_id):
        sender = getattr(getattr(message, "from_user", None), "id", None)
        logger.warning("Blocked unauthorized manual post attempt from user_id=%s", sender)
        return {"status": "ignored", "reason": "unauthorized"}

    assert message is not None
    raw_text = (
        caption_override
        if caption_override is not None
        else (
            getattr(message, "caption", None)
            or getattr(message, "text", None)
            or ""
        )
    ).strip()

    if not raw_text:
        await _reply_admin(
            bot,
            message,
            "⚠️ تکایە دەق یان سەردێڕ بنێرە لەگەڵ پۆستەکەدا.",
        )
        return {"status": "rejected", "reason": "empty_text"}

    target_channel = channel_id if channel_id is not None else config.TELEGRAM_CHANNEL_ID
    handle = channel_handle if channel_handle is not None else config.CHANNEL_HANDLE
    generator = card_generator or NewsCardGenerator()
    fmt = formatter or ContentFormatter()
    resolved_video_id = (
        video_file_id.strip()
        if isinstance(video_file_id, str) and video_file_id.strip()
        else extract_admin_video_file_id(message)
    )

    card_path: Optional[Path] = None
    try:
        article = build_admin_article(raw_text)
        if force_breaking is not None:
            article.is_breaking = bool(force_breaking)
            article.importance_score = 9.5 if article.is_breaking else 7.5
        if not article.translated_title:
            if reply_confirm:
                await _reply_admin(
                    bot,
                    message,
                    "⚠️ تکایە دەق یان سەردێڕ بنێرە لەگەڵ پۆستەکەدا.",
                )
            return {"status": "rejected", "reason": "empty_text"}

        caption = fmt.format_caption(article, has_inline_source_button=False)

        video_watermarked = False
        if resolved_video_id:
            brand_video = bool(getattr(config, "BRAND_VIDEO_WATERMARK", True))
            max_wm_mb = max(
                1, min(48, int(getattr(config, "ADMIN_VIDEO_WATERMARK_MAX_MB", 20) or 20))
            )
            wm_timeout = max(
                5.0,
                float(getattr(config, "ADMIN_VIDEO_WATERMARK_TIMEOUT_SECONDS", 25.0) or 25.0),
            )
            declared_size = extract_admin_video_file_size(message)
            sent_msg = None

            if brand_video:
                tmp_base = _resolve_serverless_tmp_dir()
                tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="kgn_admin_vid_", dir=tmp_base)
                try:
                    work_dir = Path(tmp_dir_ctx.name)
                    branded_path = await _download_and_watermark_admin_video(
                        bot,
                        resolved_video_id,
                        work_dir=work_dir,
                        max_bytes=max_wm_mb * 1024 * 1024,
                        timeout_sec=wm_timeout,
                        declared_size=declared_size,
                    )
                    if branded_path is not None and branded_path.exists():
                        with open(branded_path, "rb") as vid_fh:
                            sent_msg = await bot.send_video(
                                chat_id=target_channel,
                                video=vid_fh,
                                caption=caption[:1024],
                                parse_mode=ParseMode.HTML,
                                disable_notification=not article.is_breaking,
                                supports_streaming=True,
                            )
                        video_watermarked = True
                finally:
                    tmp_dir_ctx.cleanup()

            if sent_msg is None:
                sent_msg = await bot.send_video(
                    chat_id=target_channel,
                    video=resolved_video_id,
                    caption=caption[:1024],
                    parse_mode=ParseMode.HTML,
                    disable_notification=not article.is_breaking,
                    supports_streaming=True,
                )
            used_photo = False
            used_video = True
        else:
            if isinstance(photo_file_id, str) and photo_file_id.strip():
                tg_file = await bot.get_file(photo_file_id.strip())
                image_bytes = bytes(await tg_file.download_as_bytearray())
            else:
                image_bytes = await download_highest_res_photo(bot, message)
            card_path = await generator.generate_card_file(
                article,
                image_bytes=image_bytes,
                is_breaking=article.is_breaking,
            )
            with open(card_path, "rb") as photo_fh:
                sent_msg = await bot.send_photo(
                    chat_id=target_channel,
                    photo=photo_fh,
                    caption=caption[:1024],
                    parse_mode=ParseMode.HTML,
                    disable_notification=not article.is_breaking,
                )
            used_photo = image_bytes is not None
            used_video = False

        msg_id = getattr(sent_msg, "message_id", None)
        await record_admin_post_in_db(
            article,
            message_id=msg_id,
            channel_id=target_channel,
            channel_handle=handle,
            db=db,
        )
        link = _build_channel_message_link(target_channel, msg_id, handle)
        confirm = f"✅ بڵاوکرایەوە\n🆔 {msg_id}" if msg_id else "✅ بڵاوکرایەوە"
        if link:
            confirm = f"{confirm}\n🔗 {link}"
        if reply_confirm:
            await _reply_admin(bot, message, confirm)

        return {
            "status": "published",
            "message_id": msg_id,
            "is_breaking": article.is_breaking,
            "category": article.category,
            "used_photo": used_photo,
            "used_video": used_video,
            "video_watermarked": video_watermarked,
            "channel_link": link,
        }
    except Exception as exc:
        safe_err = _redact_error(str(exc))[:300]
        logger.error("Admin manual publish failed (%s): %s", type(exc).__name__, safe_err)
        await _reply_admin(bot, message, f"❌ هەڵە لە بڵاوکردنەوە:\n{safe_err}")
        return {"status": "error", "error": safe_err}
    finally:
        if card_path is not None:
            try:
                Path(card_path).unlink(missing_ok=True)
            except Exception as cleanup_exc:
                logger.debug("Temp card cleanup failed (%s): %s", card_path, cleanup_exc)
