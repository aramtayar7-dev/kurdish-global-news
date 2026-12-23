"""
Unit tests verifying stock/fallback background removal and clean text-only
Telegram publishing when no real article media exists:
  1. Article with no media publishes via `send_message` (HTML, web preview disabled),
     never `send_photo`, preserving headline, flags, body, `📌 بۆچی گرنگە:`, category,
     and `📡 @KurdishGlobalNews` footer.
  2. Article whose photo download fails falls back cleanly to text-only (`send_message`)
     without generating a fallback card or calling `send_photo`.
  3. Article with a real downloaded photo still publishes its photo card via `send_photo`.
"""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from PIL import Image
import pytest

from config import ASSETS_DIR, BACKGROUNDS_DIR
from storage.models import Article
from tg_bot.publisher import TelegramPublisher


def _make_jpeg_bytes(width: int = 800, height: int = 450, color: tuple[int, int, int] = (30, 80, 140)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _make_article(*, image_url: str = "", url: str = "https://reuters.com/world/erbil-talks-1") -> Article:
    return Article(
        original_url=url,
        canonical_url=url,
        original_title="Erbil and Baghdad hold security coordination talks",
        translated_title="هەولێر و بەغدا کۆبوونەوەی هاوئاهەنگی ئەمنییان ئەنجامدا",
        translated_summary=(
            "شاندی باڵای حکوومەتی هەرێمی کوردستان و بەغدا لە هەولێر تاوتوێی هاوئاهەنگیی ئەمنی "
            "و دۆخی ناوچە سنوورییەکانیان کرد."
        ),
        source_name="Reuters",
        category="kurdistan",
        importance_score=9.0,
        is_breaking=False,
        image_url=image_url,
        why_it_matters="ئەم کۆبوونەوەیە گرنگە بۆ سەقامگیریی ئەمنیی سنوورەکانی هەرێمی کوردستان.",
    )


def test_stock_backgrounds_removed_while_logo_fonts_flags_remain():
    """All stock/fallback background images are deleted; logo, fonts, and flags remain intact."""
    if BACKGROUNDS_DIR.exists():
        leftover = [
            p for p in BACKGROUNDS_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ]
        assert leftover == []

    assert (ASSETS_DIR / "logo.png").is_file()
    assert (ASSETS_DIR / "fonts").is_dir()
    assert any((ASSETS_DIR / "fonts").glob("*.ttf"))
    assert (ASSETS_DIR / "flags").is_dir()
    assert any((ASSETS_DIR / "flags").glob("*.png"))


@pytest.mark.asyncio
async def test_article_with_no_media_publishes_text_only_never_send_photo():
    mock_bot = AsyncMock()
    mock_bot.send_photo = AsyncMock()
    mock_bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=7001))

    pub = TelegramPublisher()
    pub._channel_id = "@KurdishGlobalNews"
    pub._bot = mock_bot
    pub._card_generator = MagicMock()
    pub._card_generator.generate_card_file = AsyncMock()

    art = _make_article(image_url="")
    with patch("tg_bot.publisher.ENABLE_IMAGES", True):
        msg_id = await pub.publish_article(art)

    assert msg_id == 7001
    mock_bot.send_photo.assert_not_awaited()
    pub._card_generator.generate_card_file.assert_not_awaited()
    mock_bot.send_message.assert_awaited_once()

    kw = mock_bot.send_message.call_args.kwargs
    assert kw["parse_mode"] == "HTML"
    assert kw["link_preview_options"].is_disabled is True
    text = kw["text"]
    assert "هەولێر و بەغدا کۆبوونەوەی هاوئاهەنگی ئەمنییان ئەنجامدا" in text
    assert "شاندی باڵای حکوومەتی هەرێمی کوردستان" in text
    assert "📌 بۆچی گرنگە:" in text
    assert "کوردستان" in text
    assert "📡 @KurdishGlobalNews" in text
    assert getattr(art, "_last_published_has_media", True) is False


@pytest.mark.asyncio
async def test_article_with_failed_photo_download_falls_back_to_text_only():
    mock_bot = AsyncMock()
    mock_bot.send_photo = AsyncMock()
    mock_bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=7002))

    pub = TelegramPublisher()
    pub._channel_id = "@KurdishGlobalNews"
    pub._bot = mock_bot
    pub._image_handler = MagicMock()
    pub._image_handler.download_image = AsyncMock(return_value=None)
    pub._card_generator = MagicMock()
    pub._card_generator.generate_card_file = AsyncMock()

    art = _make_article(image_url="https://example.com/broken-photo.jpg")
    with patch("tg_bot.publisher.ENABLE_IMAGES", True):
        msg_id = await pub.publish_article(art)

    assert msg_id == 7002
    pub._image_handler.download_image.assert_awaited_once_with("https://example.com/broken-photo.jpg")
    pub._card_generator.generate_card_file.assert_not_awaited()
    mock_bot.send_photo.assert_not_awaited()
    mock_bot.send_message.assert_awaited_once()
    assert getattr(art, "_last_published_has_media", True) is False


@pytest.mark.asyncio
async def test_article_with_real_photo_publishes_photo_card_normally(tmp_path: Path):
    mock_bot = AsyncMock()
    mock_bot.send_photo = AsyncMock(return_value=SimpleNamespace(message_id=7003))
    mock_bot.send_message = AsyncMock()

    real_bytes = _make_jpeg_bytes()
    pub = TelegramPublisher()
    pub._channel_id = "@KurdishGlobalNews"
    pub._bot = mock_bot
    pub._image_handler = MagicMock()
    pub._image_handler.download_image = AsyncMock(return_value=real_bytes)

    art = _make_article(image_url="https://example.com/real-photo.jpg")
    with patch("tg_bot.publisher.ENABLE_IMAGES", True):
        msg_id = await pub.publish_article(art)

    assert msg_id == 7003
    pub._image_handler.download_image.assert_awaited_once_with("https://example.com/real-photo.jpg")
    mock_bot.send_photo.assert_awaited_once()
    mock_bot.send_message.assert_not_awaited()
    caption = mock_bot.send_photo.call_args.kwargs["caption"]
    assert "هەولێر و بەغدا کۆبوونەوەی هاوئاهەنگی ئەمنییان ئەنجامدا" in caption
    assert "📡 @KurdishGlobalNews" in caption
    assert getattr(art, "_last_published_has_media", False) is True
