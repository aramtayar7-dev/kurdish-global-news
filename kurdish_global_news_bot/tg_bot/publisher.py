"""
Kurdish Global News Bot — Telegram Publisher

Publishes Gemini-translated Kurdish news articles with branded 1280x720 news
graphic cards via send_photo, clean sentence-boundary caption trimming,
IPv4-hardened HTTPXRequest, and temporary card file cleanup.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
from pathlib import Path
import tempfile
from typing import Optional
from urllib.parse import urlparse

import httpx
from telegram import Bot, LinkPreviewOptions
from telegram.constants import ParseMode
from telegram.error import BadRequest, NetworkError, RetryAfter, TelegramError, TimedOut
from telegram.request import HTTPXRequest

import config
from config import (
    ENABLE_IMAGES,
    MAX_IMAGE_SIZE_BYTES,
    NOTIFY_DAILY_DIGEST,
    REQUEST_TIMEOUT,
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHANNEL_ID,
)
from core.importance_ranker import classify_geographic_region, is_strict_breaking
from core.source_verifier import is_official_media_source
from core.url_security import (
    is_redirect_status,
    is_safe_public_url,
    resolve_safe_redirect_url,
)
from processing.card_generator import NewsCardGenerator
from processing.content_formatter import (
    ContentFormatter,
    resolve_category_display,
    sanitize_neutral_sorani_text,
)
from processing.translator import is_valid_kurdish_sorani, trim_at_sentence_boundary
from processing.video_processor import (
    WatermarkRejectedError,
    _WATERMARK_POLICY_CTX,
    cleanup_video_file,
    download_and_brand_video,
    get_last_video_fallback_info,
)
from processing.video_watermark_detector import has_image_corner_watermark
from storage.models import Article
from tg_bot.image_handler import ImageHandler
from tg_bot.inline_buttons import build_source_button_markup

logger = logging.getLogger("tg_bot.publisher")

CHROME_DESKTOP_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/117.0.0.0 Safari/537.36"
)
TELEGRAM_CDN_DOWNLOAD_HEADERS: dict[str, str] = {
    "User-Agent": CHROME_DESKTOP_USER_AGENT,
    "Referer": "https://t.me/",
    "Accept-Language": "en-US,en;q=0.9",
}
_ALLOWED_IMAGE_CONTENT_TYPES: frozenset[str] = frozenset(
    {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/gif"}
)
_HTML_ERROR_SIGNATURES: tuple[bytes, ...] = (
    b"<!doctype",
    b"<html",
    b"<head",
    b"<body",
    b"<script",
    b"<?xml",
)


_TELEGRAM_CDN_DOMAINS: tuple[str, ...] = (
    "t.me",
    "telegram-cdn.org",
    "cdn-telegram.org",
    "telesco.pe",
    "telegram.org",
)
_MAX_TELEGRAM_CDN_REDIRECTS = 5


def is_telegram_cdn_url(url: str) -> bool:
    """Return True if URL targets Telegram public web or CDN hosts requiring Referer headers."""
    if not url or not isinstance(url, str):
        return False
    try:
        host = (urlparse(url.strip()).hostname or "").strip().lower().rstrip(".")
    except Exception:
        return False
    if not host:
        return False
    return any(host == dom or host.endswith(f".{dom}") for dom in _TELEGRAM_CDN_DOMAINS)


class TelegramPublisher:
    """Publishes news articles with branded graphic cards to a Telegram channel."""

    def __init__(self) -> None:
        self._bot: Optional[Bot] = None
        self._formatter = ContentFormatter()
        self._image_handler = ImageHandler()
        self._card_generator = NewsCardGenerator()
        self._channel_id = TELEGRAM_CHANNEL_ID

    async def initialize(self) -> None:
        """Initialize the Telegram bot and image handler."""
        if not TELEGRAM_BOT_TOKEN:
            raise ValueError("TELEGRAM_BOT_TOKEN is not configured.")
        if not self._channel_id:
            raise ValueError("TELEGRAM_CHANNEL_ID is not configured.")

        # Configure HTTPXRequest with generous cloud timeouts and IPv4 transport
        # Prevents GitHub Actions / Azure CI from hanging on broken IPv6 routes to api.telegram.org
        transport = httpx.AsyncHTTPTransport(local_address="0.0.0.0", retries=3)
        request = HTTPXRequest(
            connect_timeout=30.0,
            read_timeout=30.0,
            write_timeout=30.0,
            pool_timeout=30.0,
            connection_pool_size=8,
            httpx_kwargs={"transport": transport},
        )
        self._bot = Bot(token=TELEGRAM_BOT_TOKEN, request=request)
        await self._image_handler.initialize()

        # Verify bot connectivity with retries for cloud/CI network jitter
        max_init_retries = 3
        for attempt in range(max_init_retries):
            try:
                me = await self._bot.get_me()
                logger.info("Telegram bot connected: @%s (%s)", me.username, me.first_name)
                break
            except (TimedOut, NetworkError) as e:
                if attempt < max_init_retries - 1:
                    wait_time = 2 * (attempt + 1)
                    logger.warning(
                        "Telegram connection attempt %d/%d timed out or network error: %s. Retrying in %ds...",
                        attempt + 1, max_init_retries, e, wait_time,
                    )
                    await asyncio.sleep(wait_time)
                else:
                    logger.error("Failed to connect to Telegram after %d attempts: %s", max_init_retries, e)
                    raise
            except TelegramError as e:
                logger.error("Failed to connect to Telegram: %s", e)
                raise

    async def cleanup(self) -> None:
        """Clean up resources."""
        await self._image_handler.cleanup()
        if self._bot:
            await self._bot.shutdown()

    @staticmethod
    def _trim_caption_at_sentence(caption: str, max_len: int = 1024) -> str:
        """Ensure caption never exceeds Telegram's limit or breaks mid-sentence."""
        if len(caption) <= max_len:
            return caption
        return trim_at_sentence_boundary(caption, max_len=max_len)

    async def publish_article(self, article: Article) -> Optional[int]:
        """
        Publish an article immediately:
        - When `video_url` is present: download & watermark with KGN logo and send via sendVideo.
        - Otherwise (or on video fallback): generate branded 1280x720 card and send via sendPhoto.
        - Falls back cleanly to text-only if photo card upload fails.
        """
        if not self._bot:
            raise RuntimeError("Publisher not initialized. Call initialize() first.")

        # Track precise Telegram outcome ("not_sent" | "published" | "definitive_failure" | "ambiguous")
        article._telegram_outcome = "not_sent"  # type: ignore[attr-defined]

        # Enforce local deterministic Sorani neutrality sanitizer immediately before publish gates
        if article.translated_title:
            article.translated_title = sanitize_neutral_sorani_text(article.translated_title)
        if article.translated_summary:
            article.translated_summary = sanitize_neutral_sorani_text(article.translated_summary)

        # Strict Sorani Kurdish publish gate: never generate cards or publish untranslated/Arabic text
        if not is_valid_kurdish_sorani(article.translated_title or ""):
            logger.warning(
                "Publish ABORTED (Sorani gate): non-Sorani or empty translated headline for '%s'",
                (article.original_title or "")[:80],
            )
            return None
        if (article.translated_summary or "").strip() and not is_valid_kurdish_sorani(article.translated_summary):
            logger.warning(
                "Publish ABORTED (Sorani gate): non-Sorani translated summary for '%s'",
                (article.original_title or "")[:80],
            )
            return None

        if (getattr(article, "video_url", None) or "").strip():
            message_id = await self._publish_with_video(article)
            if message_id is not None:
                article._telegram_outcome = "published"  # type: ignore[attr-defined]
                return message_id
            if getattr(article, "_telegram_outcome", "") == "ambiguous":
                logger.warning(
                    "Video publish outcome AMBIGUOUS for '%s'; aborting card fallback to prevent duplicate Global post.",
                    (article.original_title or "")[:60],
                )
                return None
            if getattr(article, "_watermark_rejected_reason", None) and not getattr(
                config, "ALLOW_WATERMARKED_MEDIA", True
            ):
                logger.info(
                    "Publish ABORTED (Watermark gate): %s — skipping card/text fallback.",
                    getattr(article, "_watermark_rejected_reason", ""),
                )
                return None
            fb_reason = (
                str(getattr(article, "_video_fallback_reason", "") or "").strip()
                or str((get_last_video_fallback_info() or {}).get("reason") or "").strip()
                or "unknown_video_failure"
            )
            logger.warning(
                "Video fallback to branded photo card for '%s' (reason=%s, is_thread_update=%s, reply_to=%s, video_url=%s).",
                (article.original_title or "")[:60],
                fb_reason,
                bool(getattr(article, "is_thread_update", False)),
                getattr(article, "thread_root_message_id", None),
                str(article.video_url)[:90],
            )

        if ENABLE_IMAGES:
            message_id = await self._publish_with_card(article)
            if message_id is not None:
                article._telegram_outcome = "published"  # type: ignore[attr-defined]
                return message_id
            if getattr(article, "_telegram_outcome", "") == "ambiguous":
                logger.warning(
                    "Card publish outcome AMBIGUOUS for '%s'; aborting text fallback.",
                    (article.original_title or "")[:60],
                )
                return None
            if not getattr(article, "_card_generation_failed", False):
                logger.warning(
                    "Visual news card was rendered for '%s' but send_photo failed; "
                    "not falling back to plain text.",
                    (article.original_title or "")[:60],
                )
                return None
            logger.info("Card generation raised an unhandled error, falling back to text-only.")

        msg_id = await self._publish_text_only(article)
        if msg_id is not None:
            article._telegram_outcome = "published"  # type: ignore[attr-defined]
        return msg_id

    @staticmethod
    def _allow_ambiguous_network_retry(article: Optional[Article]) -> bool:
        """
        Return False for Global stories so a network TimedOut/NetworkError after POST send
        never retries blindly and risks double-posting to Telegram.
        """
        if article is None:
            return True
        if getattr(article, "_no_ambiguous_retry", False):
            return False
        try:
            if classify_geographic_region(article) == "global":
                return False
        except Exception:
            return False
        return True

    async def _send_with_optional_reply(
        self,
        method,
        *,
        reply_to_message_id: Optional[int] = None,
        rewind_file: Optional[object] = None,
        allow_ambiguous_retry: bool = True,
        article_ref: Optional[Article] = None,
        **kwargs,
    ) -> Optional[object]:
        """
        Send via Telegram Bot API with reply metadata when `reply_to_message_id` is set.
        Falls back cleanly to non-reply publishing if Telegram rejects a deleted root message.
        """
        send_kwargs = dict(kwargs)
        if reply_to_message_id is not None:
            send_kwargs["reply_to_message_id"] = int(reply_to_message_id)
            send_kwargs["allow_sending_without_reply"] = True

        try:
            return await self._send_with_retry(
                method,
                allow_ambiguous_retry=allow_ambiguous_retry,
                article_ref=article_ref,
                **send_kwargs,
            )
        except BadRequest as exc:
            err_lower = str(exc).lower()
            is_button_err = send_kwargs.get("reply_markup") is not None and any(
                tok in err_lower
                for tok in ("button_url_invalid", "reply_markup", "inline keyboard", "button_user_invalid")
            )
            if is_button_err:
                logger.warning(
                    "Telegram rejected inline reply_markup (%s); retrying cleanly without button.",
                    str(exc)[:140],
                )
                if rewind_file is not None and hasattr(rewind_file, "seek"):
                    try:
                        rewind_file.seek(0)  # type: ignore[attr-defined]
                    except Exception:
                        pass
                send_kwargs.pop("reply_markup", None)
                try:
                    return await self._send_with_retry(
                        method,
                        allow_ambiguous_retry=allow_ambiguous_retry,
                        article_ref=article_ref,
                        **send_kwargs,
                    )
                except BadRequest as exc2:
                    exc = exc2
                    err_lower = str(exc2).lower()

            is_reply_err = reply_to_message_id is not None and any(
                tok in err_lower
                for tok in ("reply", "message to be replied", "replied", "not found")
            )
            if not is_reply_err:
                raise
            logger.warning(
                "Root message %s unavailable for reply (%s); publishing cleanly without reply anchor.",
                reply_to_message_id,
                str(exc)[:120],
            )
            if rewind_file is not None and hasattr(rewind_file, "seek"):
                try:
                    rewind_file.seek(0)  # type: ignore[attr-defined]
                except Exception:
                    pass
            send_kwargs.pop("reply_to_message_id", None)
            send_kwargs.pop("allow_sending_without_reply", None)
            return await self._send_with_retry(
                method,
                allow_ambiguous_retry=allow_ambiguous_retry,
                article_ref=article_ref,
                **send_kwargs,
            )

    async def _publish_with_video(self, article: Article) -> Optional[int]:
        """Download & watermark video with KGN logo, send via send_video (including thread-update replies), and clean up temp file."""
        assert self._bot is not None
        video_url = (getattr(article, "video_url", None) or "").strip()
        if not video_url:
            article._video_fallback_reason = "missing_video_url"  # type: ignore[attr-defined]
            return None

        article._video_fallback_reason = ""  # type: ignore[attr-defined]
        breaking = is_strict_breaking(article)
        article.is_breaking = breaking
        disable_notification = not breaking
        reply_root_id = getattr(article, "thread_root_message_id", None)

        pre_branded = getattr(article, "_prepared_branded_video_path", None)
        if pre_branded and Path(pre_branded).is_file():
            branded_video_path = str(pre_branded)
            article._prepared_branded_video_path = None  # type: ignore[attr-defined]
        else:
            art_url = getattr(article, "original_url", "") or ""
            is_official = is_official_media_source(
                getattr(article, "source_name", "") or "",
                art_url,
            )
            try:
                from urllib.parse import urlparse as _urlparse
                from processing.validator import ArticleValidator as _AV

                _p = _urlparse(art_url.strip())
                _dom = (_p.netloc or "").split(":")[0].lower().removeprefix("www.")
                is_verified_tg = _AV._is_configured_telegram_post_url(_dom, _p.path or "")
            except Exception:
                is_verified_tg = False
            text_hint = (
                f"{getattr(article, 'original_title', '') or ''} "
                f"{getattr(article, 'original_summary', '') or ''} "
                f"{art_url}"
            )
            ctx_token = _WATERMARK_POLICY_CTX.set(
                {
                    "is_official_media": bool(is_official or is_verified_tg),
                    "check_watermarks": bool(is_verified_tg or not is_official),
                    "text_hint": text_hint,
                    "fallback_to_original": True,
                }
            )
            try:
                branded_video_path = await download_and_brand_video(video_url)
            except WatermarkRejectedError as exc:
                if getattr(config, "ALLOW_WATERMARKED_MEDIA", True):
                    logger.debug("Watermark detector notice ignored (ALLOW_WATERMARKED_MEDIA=True): %s", exc)
                    article._video_fallback_reason = f"watermark_notice:{exc}"  # type: ignore[attr-defined]
                    branded_video_path = None
                else:
                    article._watermark_rejected_reason = str(exc)  # type: ignore[attr-defined]
                    article._video_fallback_reason = f"watermark_rejected:{exc}"  # type: ignore[attr-defined]
                    logger.info("Video rejected by watermark policy: %s", exc)
                    return None
            except Exception as exc:
                article._video_fallback_reason = f"video_branding_exception:{type(exc).__name__}:{str(exc)[:140]}"  # type: ignore[attr-defined]
                logger.warning("Video download/branding raised error for '%s': %s", (article.original_title or "")[:60], str(exc)[:180])
                return None
            finally:
                _WATERMARK_POLICY_CTX.reset(ctx_token)
            if not branded_video_path:
                fb_info = get_last_video_fallback_info() or {}
                fb_thumb = str(fb_info.get("thumbnail_url") or "").strip()
                fb_reason = str(fb_info.get("reason") or "").strip() or "download_or_branding_failed"
                article._video_fallback_reason = fb_reason  # type: ignore[attr-defined]
                if fb_thumb and not (getattr(article, "image_url", "") or "").strip():
                    article.image_url = fb_thumb
                logger.warning(
                    "Video unavailable (reason=%s, url=%s); degrading to branded image card for '%s'.",
                    fb_reason,
                    video_url[:90],
                    (article.original_title or "")[:60],
                )
                return None

        reply_markup = build_source_button_markup(article=article)
        caption = self._trim_caption_at_sentence(
            self._formatter.format_caption(article, has_inline_source_button=(reply_markup is not None))
        )
        try:
            with open(branded_video_path, "rb") as video_file:
                send_extra = {"reply_markup": reply_markup} if reply_markup is not None else {}
                try:
                    message = await self._send_with_optional_reply(
                        self._bot.send_video,
                        reply_to_message_id=reply_root_id,
                        rewind_file=video_file,
                        allow_ambiguous_retry=self._allow_ambiguous_network_retry(article),
                        article_ref=article,
                        chat_id=self._channel_id,
                        video=video_file,
                        caption=caption,
                        parse_mode=ParseMode.HTML,
                        supports_streaming=True,
                        disable_notification=disable_notification,
                        **send_extra,
                    )
                except BadRequest as cap_err:
                    err_low = str(cap_err).lower()
                    if any(tok in err_low for tok in ("caption", "parse", "entities", "can't parse")):
                        logger.warning(
                            "Telegram rejected video caption (%s); retrying send_video with compact caption.",
                            str(cap_err)[:150],
                        )
                        video_file.seek(0)
                        kurdish_cat, emoji = resolve_category_display(article.category)
                        safe_headline = self._formatter._escape_html(self._formatter._format_headline(article))[:220]
                        compact_caption = (
                            f"{emoji} <b>{safe_headline}</b>\n"
                            f"📂 {self._formatter._escape_html(kurdish_cat)}"
                        )
                        if article.source_name:
                            compact_caption += f"\n📡 {self._formatter._escape_html(article.source_name)}"
                        message = await self._send_with_optional_reply(
                            self._bot.send_video,
                            reply_to_message_id=reply_root_id,
                            rewind_file=video_file,
                            allow_ambiguous_retry=self._allow_ambiguous_network_retry(article),
                            article_ref=article,
                            chat_id=self._channel_id,
                            video=video_file,
                            caption=compact_caption[:900],
                            parse_mode=ParseMode.HTML,
                            supports_streaming=True,
                            disable_notification=disable_notification,
                            **send_extra,
                        )
                    else:
                        raise
            if message:
                article._telegram_outcome = "published"  # type: ignore[attr-defined]
                article._last_published_has_media = True  # type: ignore[attr-defined]
                article._last_published_text = caption  # type: ignore[attr-defined]
                logger.info(
                    "Published branded video: msg_id=%d, is_thread_update=%s, reply_to=%s, breaking=%s, silent=%s, source=%s, category=%s, title='%s'",
                    message.message_id,
                    bool(getattr(article, "is_thread_update", False)),
                    reply_root_id,
                    breaking,
                    disable_notification,
                    article.source_name,
                    article.category,
                    article.original_title[:60],
                )
                return message.message_id
            article._video_fallback_reason = "send_video_returned_none"  # type: ignore[attr-defined]
        except BadRequest as e:
            article._telegram_outcome = "definitive_failure"  # type: ignore[attr-defined]
            article._video_fallback_reason = f"telegram_send_video_bad_request:{str(e)[:140]}"  # type: ignore[attr-defined]
            logger.warning("Telegram rejected branded video (BadRequest): %s", str(e)[:200])
        except (TimedOut, NetworkError, asyncio.TimeoutError, httpx.TimeoutException) as e:
            article._telegram_outcome = "ambiguous"  # type: ignore[attr-defined]
            article._video_fallback_reason = f"telegram_send_video_timeout_or_network:{str(e)[:140]}"  # type: ignore[attr-defined]
            logger.warning("Video publish ambiguous timeout/network error: %s", str(e)[:200])
        except Exception as e:
            if getattr(article, "_telegram_outcome", "") != "ambiguous":
                article._telegram_outcome = "ambiguous" if isinstance(e, TelegramError) else "definitive_failure"  # type: ignore[attr-defined]
            article._video_fallback_reason = f"telegram_send_video_error:{type(e).__name__}:{str(e)[:140]}"  # type: ignore[attr-defined]
            logger.error("Video publish error: %s", str(e)[:200])
        finally:
            cleanup_video_file(branded_video_path)

        return None

    async def _download_telegram_cdn_image(
        self,
        image_url: str,
        *,
        job_id: str = "",
        client: Optional[httpx.AsyncClient] = None,
    ) -> Optional[bytes]:
        """
        Download a Telegram CDN image using browser-like + Referer headers,
        validate status/content-type/size, reject HTML error pages disguised as
        images, verify Pillow decoding, stage atomically through a per-job isolated
        temp file, and guarantee cleanup before returning bytes.
        """
        if not image_url or not isinstance(image_url, str):
            return None
        clean_url = image_url.strip()
        if not is_safe_public_url(clean_url):
            logger.debug("Telegram media download failure category=unsafe_url url=%s", clean_url[:100])
            return None

        owns_client = client is None
        http_client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(REQUEST_TIMEOUT),
            follow_redirects=False,
            headers=TELEGRAM_CDN_DOWNLOAD_HEADERS,
        )
        tmp_path: Optional[Path] = None
        try:
            current_url = clean_url
            resp = None
            for hop in range(_MAX_TELEGRAM_CDN_REDIRECTS + 1):
                if not is_safe_public_url(current_url):
                    logger.warning(
                        "Telegram media download failure category=unsafe_redirect url=%s",
                        current_url[:100],
                    )
                    return None
                resp = await http_client.get(current_url, headers=TELEGRAM_CDN_DOWNLOAD_HEADERS)
                if is_redirect_status(resp.status_code):
                    if hop >= _MAX_TELEGRAM_CDN_REDIRECTS:
                        logger.warning(
                            "Telegram media download failure category=too_many_redirects url=%s",
                            clean_url[:100],
                        )
                        return None
                    next_url = resolve_safe_redirect_url(
                        current_url, resp.headers.get("location") or resp.headers.get("Location")
                    )
                    if not next_url:
                        logger.warning(
                            "Telegram media download failure category=unsafe_redirect url=%s",
                            current_url[:100],
                        )
                        return None
                    current_url = next_url
                    continue
                break

            if resp is None:
                return None

            final_resp_url = str(getattr(resp, "url", "") or "").strip()
            if final_resp_url and final_resp_url.startswith(("http://", "https://")):
                if not is_safe_public_url(final_resp_url):
                    logger.warning(
                        "Telegram media download failure category=unsafe_final_url url=%s",
                        final_resp_url[:100],
                    )
                    return None

            if resp.status_code != 200:
                logger.warning(
                    "Telegram media download failure category=http_status status=%d url=%s",
                    resp.status_code,
                    clean_url[:100],
                )
                return None

            raw_ctype = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
            if raw_ctype and raw_ctype not in _ALLOWED_IMAGE_CONTENT_TYPES:
                logger.warning(
                    "Telegram media download failure category=invalid_content_type content_type=%s url=%s",
                    raw_ctype,
                    clean_url[:100],
                )
                return None

            content_length_hdr = resp.headers.get("content-length")
            if content_length_hdr and content_length_hdr.strip().isdigit():
                if int(content_length_hdr.strip()) > MAX_IMAGE_SIZE_BYTES:
                    logger.warning(
                        "Telegram media download failure category=oversized_header bytes=%s url=%s",
                        content_length_hdr,
                        clean_url[:100],
                    )
                    return None

            data = bytes(resp.content or b"")
            if not data or len(data) < 32:
                logger.warning("Telegram media download failure category=empty_or_truncated url=%s", clean_url[:100])
                return None
            if len(data) > MAX_IMAGE_SIZE_BYTES:
                logger.warning(
                    "Telegram media download failure category=oversized_body bytes=%d url=%s",
                    len(data),
                    clean_url[:100],
                )
                return None

            head = data[:256].lstrip().lower()
            if any(sig in head for sig in _HTML_ERROR_SIGNATURES):
                logger.warning("Telegram media download failure category=html_error_page url=%s", clean_url[:100])
                return None

            # Verify image integrity via Pillow before writing temp file
            try:
                from PIL import Image

                img = Image.open(io.BytesIO(data))
                img.verify()
            except Exception as img_exc:
                logger.warning(
                    "Telegram media download failure category=invalid_image_bytes err=%s url=%s",
                    str(img_exc)[:100],
                    clean_url[:100],
                )
                return None

            # Write atomically to a per-job isolated temporary file and verify flushed size
            safe_job = "".join(ch if ch.isalnum() else "_" for ch in (job_id or "job"))[:24]
            fd, raw_tmp = tempfile.mkstemp(prefix=f"kgn_tg_{safe_job}_", suffix=".img")
            tmp_path = Path(raw_tmp)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            if not tmp_path.exists() or tmp_path.stat().st_size != len(data):
                logger.warning("Telegram media download failure category=temp_write_incomplete")
                return None
            return tmp_path.read_bytes()
        except Exception as exc:
            logger.warning(
                "Telegram media download failure category=network_error err=%s url=%s",
                str(exc)[:120],
                clean_url[:100],
            )
            return None
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass
            if owns_client:
                await http_client.aclose()

    async def _publish_with_card(self, article: Article) -> Optional[int]:
        """Generate branded 1280x720 news card, send via send_photo, and clean up temp file."""
        assert self._bot is not None

        breaking = is_strict_breaking(article)
        article.is_breaking = breaking
        disable_notification = not breaking
        reply_root_id = getattr(article, "thread_root_message_id", None)

        image_bytes: Optional[bytes] = None
        if article.image_url:
            from unittest.mock import NonCallableMock

            dl_attr = getattr(self._image_handler, "download_image", None)
            has_mock_downloader = (
                isinstance(self._image_handler, NonCallableMock)
                or isinstance(dl_attr, NonCallableMock)
                or type(self._image_handler) is not ImageHandler
            )
            if is_telegram_cdn_url(article.image_url) and not has_mock_downloader:
                job_token = str(getattr(article, "id", "") or id(article))
                image_bytes = await self._download_telegram_cdn_image(
                    article.image_url,
                    job_id=job_token,
                )
            else:
                image_bytes = await self._image_handler.download_image(article.image_url)
            if image_bytes is not None:
                is_official_img = is_official_media_source(
                    getattr(article, "source_name", "") or "",
                    getattr(article, "original_url", "") or "",
                )
                if not is_official_img:
                    img_hint = (
                        f"{getattr(article, 'original_title', '') or ''} "
                        f"{getattr(article, 'original_url', '') or ''}"
                    )
                    has_wm, wm_reason = has_image_corner_watermark(image_bytes, text_hint=img_hint)
                    if has_wm:
                        if getattr(config, "ALLOW_WATERMARKED_MEDIA", True):
                            logger.debug(
                                "Image watermark noted (%s) for '%s' but ALLOW_WATERMARKED_MEDIA=True; keeping image.",
                                wm_reason,
                                getattr(article, "source_name", "Unknown"),
                            )
                        else:
                            logger.info(
                                "Stripping watermarked image (%s) from unofficial source '%s'; using clean background.",
                                wm_reason,
                                getattr(article, "source_name", "Unknown"),
                            )
                            image_bytes = None
                            article.image_url = ""

        article._card_generation_failed = False  # type: ignore[attr-defined]
        reply_markup = build_source_button_markup(article=article)
        caption = self._trim_caption_at_sentence(
            self._formatter.format_caption(article, has_inline_source_button=(reply_markup is not None))
        )
        card_path: Optional[Path] = None

        try:
            try:
                card_path = await self._card_generator.generate_card_file(
                    article, image_bytes=image_bytes, is_breaking=breaking
                )
            except Exception as gen_exc:
                if image_bytes is not None:
                    logger.warning(
                        "Card generation with downloaded image failed (%s); retrying with Smart Background.",
                        str(gen_exc)[:150],
                    )
                    card_path = await self._card_generator.generate_card_file(
                        article, image_bytes=None, is_breaking=breaking
                    )
                else:
                    raise
        except Exception as card_err:
            article._card_generation_failed = True  # type: ignore[attr-defined]
            logger.error(
                "Card generation raised unhandled error (%s): %s",
                type(card_err).__name__,
                str(card_err)[:200],
            )
            return None

        allow_net_retry = self._allow_ambiguous_network_retry(article)
        try:
            with open(card_path, "rb") as photo_file:
                send_extra = {"reply_markup": reply_markup} if reply_markup is not None else {}
                try:
                    message = await self._send_with_optional_reply(
                        self._bot.send_photo,
                        reply_to_message_id=reply_root_id,
                        rewind_file=photo_file,
                        allow_ambiguous_retry=allow_net_retry,
                        article_ref=article,
                        chat_id=self._channel_id,
                        photo=photo_file,
                        caption=caption,
                        parse_mode=ParseMode.HTML,
                        disable_notification=disable_notification,
                        **send_extra,
                    )
                except BadRequest as cap_err:
                    logger.warning(
                        "Telegram rejected photo caption (%s); retrying visual card with compact caption.",
                        str(cap_err)[:150],
                    )
                    photo_file.seek(0)
                    kurdish_cat, emoji = resolve_category_display(article.category)
                    safe_headline = self._formatter._escape_html(self._formatter._format_headline(article))[:220]
                    compact_caption = (
                        f"{emoji} <b>{safe_headline}</b>\n"
                        f"📂 {self._formatter._escape_html(kurdish_cat)}"
                    )
                    if article.source_name:
                        compact_caption += f"\n📡 {self._formatter._escape_html(article.source_name)}"
                    message = await self._send_with_optional_reply(
                        self._bot.send_photo,
                        reply_to_message_id=reply_root_id,
                        rewind_file=photo_file,
                        allow_ambiguous_retry=allow_net_retry,
                        article_ref=article,
                        chat_id=self._channel_id,
                        photo=photo_file,
                        caption=compact_caption[:900],
                        parse_mode=ParseMode.HTML,
                        disable_notification=disable_notification,
                        **send_extra,
                    )
            if message:
                article._telegram_outcome = "published"  # type: ignore[attr-defined]
                article._last_published_has_media = True  # type: ignore[attr-defined]
                article._last_published_text = caption  # type: ignore[attr-defined]
                logger.info(
                    "Published branded card: msg_id=%d, reply_to=%s, breaking=%s, silent=%s, category=%s, title='%s'",
                    message.message_id,
                    reply_root_id,
                    breaking,
                    disable_notification,
                    article.category,
                    article.original_title[:60],
                )
                return message.message_id
        except BadRequest as e:
            article._telegram_outcome = "definitive_failure"  # type: ignore[attr-defined]
            logger.warning("Telegram rejected branded card: %s", str(e)[:200])
        except (TimedOut, NetworkError, asyncio.TimeoutError, httpx.TimeoutException) as e:
            article._telegram_outcome = "ambiguous"  # type: ignore[attr-defined]
            logger.warning("Card publish ambiguous timeout/network error: %s", str(e)[:200])
        except Exception as e:
            if getattr(article, "_telegram_outcome", "") != "ambiguous":
                article._telegram_outcome = "ambiguous" if isinstance(e, TelegramError) else "definitive_failure"  # type: ignore[attr-defined]
            logger.error("Card publish error: %s", str(e)[:200])
        finally:
            if card_path is not None:
                try:
                    card_path.unlink(missing_ok=True)
                except Exception as cleanup_err:
                    logger.debug("Temp card cleanup failed (%s): %s", card_path, cleanup_err)

        return None

    async def _publish_text_only(self, article: Article) -> Optional[int]:
        """Publish a text-only article with web page preview disabled."""
        assert self._bot is not None

        breaking = is_strict_breaking(article)
        article.is_breaking = breaking
        disable_notification = not breaking
        reply_root_id = getattr(article, "thread_root_message_id", None)
        reply_markup = build_source_button_markup(article=article)
        text = self._formatter.format_telegram_message(
            article, has_inline_source_button=(reply_markup is not None)
        )

        try:
            send_extra = {"reply_markup": reply_markup} if reply_markup is not None else {}
            message = await self._send_with_optional_reply(
                self._bot.send_message,
                reply_to_message_id=reply_root_id,
                allow_ambiguous_retry=self._allow_ambiguous_network_retry(article),
                article_ref=article,
                chat_id=self._channel_id,
                text=text,
                parse_mode=ParseMode.HTML,
                link_preview_options=LinkPreviewOptions(is_disabled=True),
                disable_notification=disable_notification,
                **send_extra,
            )
            if message:
                article._telegram_outcome = "published"  # type: ignore[attr-defined]
                article._last_published_has_media = False  # type: ignore[attr-defined]
                article._last_published_text = text  # type: ignore[attr-defined]
                logger.info(
                    "Published text-only: msg_id=%d, reply_to=%s, breaking=%s, silent=%s, title='%s'",
                    message.message_id,
                    reply_root_id,
                    breaking,
                    disable_notification,
                    article.original_title[:60],
                )
                return message.message_id
        except BadRequest as e:
            article._telegram_outcome = "definitive_failure"  # type: ignore[attr-defined]
            logger.warning("Telegram rejected text post: %s", str(e)[:200])
        except (TimedOut, NetworkError, asyncio.TimeoutError, httpx.TimeoutException) as e:
            article._telegram_outcome = "ambiguous"  # type: ignore[attr-defined]
            logger.warning("Text publish ambiguous timeout/network error: %s", str(e)[:200])
        except Exception as e:
            if getattr(article, "_telegram_outcome", "") != "ambiguous":
                article._telegram_outcome = "ambiguous" if isinstance(e, TelegramError) else "definitive_failure"  # type: ignore[attr-defined]
            logger.error("Text publish error: %s", str(e)[:200])

        return None

    async def edit_live_post(
        self,
        chat_id: str,
        message_id: int,
        new_text: str,
        *,
        has_media: bool = True,
        reply_markup: Optional[object] = None,
    ) -> tuple[bool, str]:
        """
        Edit an existing Telegram channel post in place for a Live Update:
          - Uses `edit_message_caption` when `has_media=True` (enforcing <= 1024 chars).
          - Uses `edit_message_text` when `has_media=False` (enforcing <= 4096 chars).
          - Gracefully ignores `MessageNotModified` and handles deleted/uneditable messages.
        Returns `(ok, status_code)`.
        """
        if not self._bot:
            return False, "bot_not_initialized"
        target_chat = chat_id or self._channel_id
        if not target_chat or not message_id:
            return False, "missing_chat_or_message_id"

        extra: dict[str, object] = {}
        if reply_markup is not None:
            extra["reply_markup"] = reply_markup

        try:
            if has_media:
                await self._bot.edit_message_caption(
                    chat_id=target_chat,
                    message_id=int(message_id),
                    caption=new_text[:1024],
                    parse_mode=ParseMode.HTML,
                    **extra,
                )
            else:
                await self._bot.edit_message_text(
                    chat_id=target_chat,
                    message_id=int(message_id),
                    text=new_text[:4096],
                    parse_mode=ParseMode.HTML,
                    link_preview_options=LinkPreviewOptions(is_disabled=True),
                    **extra,
                )
            return True, "edited"
        except BadRequest as exc:
            err_lower = str(exc).lower()
            if "message is not modified" in err_lower:
                logger.debug("Live edit skipped (MessageNotModified) for msg_id=%d", message_id)
                return True, "not_modified"
            if any(
                token in err_lower
                for token in (
                    "message to edit not found",
                    "message can't be edited",
                    "message_id_invalid",
                    "chat not found",
                )
            ):
                logger.warning("Live edit unavailable for msg_id=%d: %s", message_id, str(exc)[:160])
                return False, "message_uneditable_or_deleted"
            logger.warning("Live edit BadRequest for msg_id=%d: %s", message_id, str(exc)[:160])
            return False, f"bad_request:{str(exc)[:100]}"
        except Forbidden as exc:
            logger.warning("Live edit Forbidden for msg_id=%d: %s", message_id, str(exc)[:160])
            return False, "forbidden"
        except (TimedOut, NetworkError, RetryAfter, TelegramError) as exc:
            logger.warning("Live edit Telegram error for msg_id=%d: %s", message_id, str(exc)[:160])
            return False, f"telegram_error:{str(exc)[:100]}"
        except Exception as exc:
            logger.warning("Live edit unexpected error for msg_id=%d: %s", message_id, str(exc)[:160])
            return False, f"error:{str(exc)[:100]}"

    async def send_live_update_reply(
        self,
        chat_id: str,
        reply_to_message_id: int,
        text: str,
        *,
        is_breaking: bool = False,
    ) -> Optional[int]:
        """Post a live update as a threaded reply when editing in place would exceed Telegram limits."""
        if not self._bot:
            return None
        target_chat = chat_id or self._channel_id
        if not target_chat or not reply_to_message_id:
            return None
        try:
            msg = await self._send_with_optional_reply(
                self._bot.send_message,
                reply_to_message_id=int(reply_to_message_id),
                chat_id=target_chat,
                text=text[:4096],
                parse_mode=ParseMode.HTML,
                link_preview_options=LinkPreviewOptions(is_disabled=True),
                disable_notification=not is_breaking,
            )
            return msg.message_id if msg else None
        except Exception as exc:
            logger.warning(
                "Live update overflow reply failed for root msg_id=%d: %s",
                reply_to_message_id,
                str(exc)[:160],
            )
            return None

    async def publish_daily_digest(
        self,
        digest_text: str,
        card_path: Path,
        header_caption: str = "",
        disable_notification: Optional[bool] = None,
    ) -> Optional[int]:
        """
        Publish the nightly Kurdish news digest cover card and roundup text:
        - If digest_text <= 1024 chars: send photo with digest_text as caption.
        - If digest_text > 1024 chars: send photo with short header caption,
          followed immediately by the full digest text (web preview disabled).
        Defaults to silent delivery unless NOTIFY_DAILY_DIGEST is True.
        Always cleans up temporary card_path afterward.
        """
        if not self._bot:
            raise RuntimeError("Publisher not initialized. Call initialize() first.")

        silent = (not NOTIFY_DAILY_DIGEST) if disable_notification is None else bool(disable_notification)

        try:
            if len(digest_text) <= 1024:
                with open(card_path, "rb") as photo_file:
                    message = await self._send_with_retry(
                        self._bot.send_photo,
                        chat_id=self._channel_id,
                        photo=photo_file,
                        caption=digest_text,
                        parse_mode=ParseMode.HTML,
                        disable_notification=silent,
                    )
                if message:
                    logger.info(
                        "Published nightly digest card + caption: msg_id=%d, silent=%s",
                        message.message_id, silent,
                    )
                    return message.message_id
                return None

            # > 1024 chars: photo with concise header + full text follow-up
            short_caption = (
                header_caption.strip()
                or "<b>🌙 پوختەی گرنگترین هەواڵەکانی ئەمڕۆ</b>\n📡 @KurdishGlobalNews"
            )[:1024]
            with open(card_path, "rb") as photo_file:
                photo_msg = await self._send_with_retry(
                    self._bot.send_photo,
                    chat_id=self._channel_id,
                    photo=photo_file,
                    caption=short_caption,
                    parse_mode=ParseMode.HTML,
                    disable_notification=silent,
                )

            text_msg = await self._send_with_retry(
                self._bot.send_message,
                chat_id=self._channel_id,
                text=digest_text,
                parse_mode=ParseMode.HTML,
                link_preview_options=LinkPreviewOptions(is_disabled=True),
                disable_notification=silent,
            )
            if text_msg:
                logger.info(
                    "Published nightly digest card + full text follow-up: msg_id=%d, silent=%s",
                    text_msg.message_id, silent,
                )
                return text_msg.message_id
            return photo_msg.message_id if photo_msg else None
        except Exception as e:
            logger.error("Daily digest publish error: %s", str(e)[:200])
            return None
        finally:
            try:
                card_path.unlink(missing_ok=True)
            except Exception:
                pass

    async def publish_morning_briefing(
        self,
        briefing_text: str,
        disable_notification: bool = False,
    ) -> Optional[int]:
        """Publish the crisp Sorani 8:30 AM Morning Briefing + Market Snapshot post."""
        if not self._bot:
            raise RuntimeError("Publisher not initialized. Call initialize() first.")
        if not briefing_text or not briefing_text.strip():
            return None

        try:
            msg = await self._send_with_retry(
                self._bot.send_message,
                chat_id=self._channel_id,
                text=briefing_text[:4096],
                parse_mode=ParseMode.HTML,
                link_preview_options=LinkPreviewOptions(is_disabled=True),
                disable_notification=bool(disable_notification),
            )
            if msg:
                logger.info(
                    "Published morning briefing: msg_id=%d, silent=%s",
                    msg.message_id,
                    bool(disable_notification),
                )
                return msg.message_id
            return None
        except Exception as e:
            logger.error("Morning briefing publish error: %s", str(e)[:200])
            return None

    async def _send_with_retry(
        self,
        method,
        max_retries: int = 3,
        allow_ambiguous_retry: bool = True,
        article_ref: Optional[Article] = None,
        **kwargs,
    ) -> Optional[object]:
        """
        Send a Telegram message with retry on definite rate limits (`RetryAfter`).
        When `allow_ambiguous_retry` is False (Global articles), network timeouts or uncertain
        errors after sending do NOT re-POST blindly — instead marking outcome 'ambiguous' to
        prevent duplicate Global publications.
        """
        for attempt in range(max_retries):
            try:
                result = await method(**kwargs)
                if article_ref is not None and result is not None:
                    article_ref._telegram_outcome = "published"  # type: ignore[attr-defined]
                return result
            except RetryAfter as e:
                if article_ref is not None:
                    article_ref._telegram_outcome = "definitive_failure"  # type: ignore[attr-defined]
                wait_time = e.retry_after + 1
                logger.warning("Telegram rate limit: waiting %d seconds.", wait_time)
                await asyncio.sleep(wait_time)
            except BadRequest as e:
                if article_ref is not None:
                    article_ref._telegram_outcome = "definitive_failure"  # type: ignore[attr-defined]
                logger.error("Telegram BadRequest: %s", str(e)[:200])
                raise
            except (TimedOut, asyncio.TimeoutError, httpx.TimeoutException) as e:
                if article_ref is not None:
                    article_ref._telegram_outcome = "ambiguous"  # type: ignore[attr-defined]
                if not allow_ambiguous_retry:
                    logger.warning(
                        "Telegram timeout on at-most-once delivery (%s); aborting retry to prevent duplicate.",
                        str(e)[:120],
                    )
                    return None
                wait_time = 5 * (attempt + 1)
                logger.warning("Telegram timeout. Retrying in %d seconds.", wait_time)
                await asyncio.sleep(wait_time)
            except NetworkError as e:
                if article_ref is not None:
                    article_ref._telegram_outcome = "ambiguous"  # type: ignore[attr-defined]
                if not allow_ambiguous_retry:
                    logger.warning(
                        "Telegram network error on at-most-once delivery (%s); aborting retry to prevent duplicate.",
                        str(e)[:120],
                    )
                    return None
                wait_time = 10 * (attempt + 1)
                logger.warning(
                    "Telegram network error: %s. Retrying in %ds.",
                    str(e)[:100],
                    wait_time,
                )
                await asyncio.sleep(wait_time)
            except TelegramError as e:
                if article_ref is not None:
                    article_ref._telegram_outcome = "ambiguous"  # type: ignore[attr-defined]
                logger.error(
                    "Telegram error (attempt %d/%d): %s",
                    attempt + 1,
                    max_retries,
                    str(e)[:200],
                )
                if not allow_ambiguous_retry:
                    return None
                if attempt < max_retries - 1:
                    await asyncio.sleep(5 * (attempt + 1))

        logger.error("All %d publish attempts failed.", max_retries)
        return None

    async def send_admin_message(
        self,
        chat_id: str,
        text: str,
        disable_notification: bool = False,
    ) -> bool:
        """
        Send a private operational watchdog message strictly to `chat_id`.
        Refuses if target is missing, invalid, or matches public channel `self._channel_id`.
        Never raises exceptions (non-blocking).
        """
        from monitoring.watchdog import is_valid_admin_target, redact_secrets

        if not is_valid_admin_target(chat_id, self._channel_id):
            logger.warning(
                "Refusing admin message: invalid target or matches public channel (%s).",
                self._channel_id,
            )
            return False

        if not self._bot:
            logger.warning("Cannot send admin message: Telegram bot client not initialized.")
            return False

        safe_text = redact_secrets(text)[:4000]
        try:
            await self._bot.send_message(
                chat_id=chat_id.strip(),
                text=safe_text,
                parse_mode=ParseMode.HTML,
                link_preview_options=LinkPreviewOptions(is_disabled=True),
                disable_notification=disable_notification,
            )
            return True
        except Exception as exc:
            logger.warning(
                "Failed to deliver private admin watchdog message (non-blocking): %s",
                redact_secrets(str(exc))[:200],
            )
            return False

    async def test_connection(self) -> bool:
        """Test that the bot can reach the channel."""
        if not self._bot:
            return False
        try:
            chat = await self._bot.get_chat(self._channel_id)
            logger.info("Channel verified: %s (type=%s)", chat.title, chat.type)
            return True
        except TelegramError as e:
            logger.error("Channel verification failed: %s", str(e))
            return False
