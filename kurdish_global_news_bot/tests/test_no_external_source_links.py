"""
Unit tests (zero network) verifying that published news posts NEVER include external
source links (`🔗 سەرچاوە`) or external source URLs (`http://`, `https://`, `t.me/`)
for BOTH Telegram sources and Search/Web/RSS sources, and display only our own channel
handle (`@KurdishGlobalNews`), while preserving internal digest/briefing links.
"""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from PIL import Image
import pytest

import config
from core.morning_briefing import MarketSnapshot, format_morning_briefing
from processing.card_generator import NewsCardGenerator
from processing.content_formatter import (
    ContentFormatter,
    resolve_channel_handle,
    strip_external_urls,
)
from processing.digest_generator import DailyDigestGenerator, resolve_digest_story_url
from processing.live_event_updater import LivePostUpdater
from storage.database import ArticleStatus
from storage.models import Article, PublishedEvent
from tg_bot.publisher import TelegramPublisher


def _make_valid_jpeg_bytes() -> bytes:
    img = Image.new("RGB", (640, 360), color=(30, 50, 80))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _assert_clean_own_channel_footer(text: str, *, expected_category: str = "", forbidden_source: str = "") -> None:
    assert "📡 @KurdishGlobalNews" in text
    assert f"📁 {expected_category}" in text if expected_category else "📁 " in text
    assert "🔗" not in text
    assert "سەرچاوە" not in text
    assert "http://" not in text.lower()
    assert "https://" not in text.lower()
    assert "t.me/" not in text.lower()
    if forbidden_source:
        assert f"📡 {forbidden_source}" not in text


class TestFormatterNoExternalSourceLinks:
    def test_telegram_source_caption_and_message_have_only_channel_handle(self):
        art = Article(
            original_url="https://t.me/SabrenNewss/98765",
            canonical_url="https://t.me/SabrenNewss/98765",
            original_title="Breaking update from telegram channel",
            translated_title="هێرشێکی درۆنی لە نزیک بەغدا ڕاگەیەندرا https://t.me/SabrenNewss/98765",
            translated_summary=(
                "سیستمی بەرگریی ئاسمانی لە دەوروبەری بەغدا چالاک کرا و ئامانجێکی ئاسمانی تێکشکێندرا.\n"
                "سەرچاوە: https://t.me/SabrenNewss/98765"
            ),
            source_name="Sabereen News",
            category="military_conflict",
            is_breaking=True,
        )
        fmt = ContentFormatter()
        caption = fmt.format_caption(art)
        message = fmt.format_telegram_message(art)

        for rendered in (caption, message):
            _assert_clean_own_channel_footer(
                rendered,
                expected_category="شەڕ و سەربازی",
                forbidden_source="Sabereen News",
            )
            assert rendered.rstrip().endswith("📁 شەڕ و سەربازی\n📡 @KurdishGlobalNews")

    def test_web_search_rss_source_caption_and_message_have_only_channel_handle(self):
        art = Article(
            original_url="https://www.reuters.com/world/middle-east/diplomatic-talks-2026/",
            canonical_url="https://www.reuters.com/world/middle-east/diplomatic-talks-2026/",
            original_title="Diplomatic talks resume in Geneva",
            translated_title="دانوستانی دیپلۆماسی لە ژنێڤ دەستی پێ کردەوە",
            translated_summary=(
                "شاندە نێودەوڵەتییەکان لە ژنێڤ کۆبوونەوە بۆ تاوتوێکردنی دۆخی ناوچەکە. "
                "وردەکاری زیاتر لە http://reuters.com/live و t.me/ReutersWorld."
            ),
            source_name="Reuters World",
            category="politics_world",
            publication_date="2026-12-16T00:10:00Z",
        )
        fmt = ContentFormatter()
        caption = fmt.format_caption(art)
        message = fmt.format_telegram_message(art)

        for rendered in (caption, message):
            _assert_clean_own_channel_footer(
                rendered,
                expected_category="سیاسەت و جیهان",
                forbidden_source="Reuters World",
            )
            assert rendered.rstrip().endswith("📁 سیاسەت و جیهان\n📡 @KurdishGlobalNews")

    def test_strip_external_urls_cleans_http_https_and_tme(self):
        dirty = (
            "هەواڵێکی نوێ لە هەولێر https://example.com/news/123\n"
            "درێژەی هەواڵ t.me/AjaNews/4422 و www.bbc.com/news.\n"
            "سەرچاوە: http://reuters.com/x"
        )
        cleaned = strip_external_urls(dirty)
        assert "http://" not in cleaned
        assert "https://" not in cleaned
        assert "t.me/" not in cleaned
        assert "www.bbc.com" not in cleaned
        assert "سەرچاوە" not in cleaned
        assert "هەواڵێکی نوێ لە هەولێر" in cleaned

    def test_resolve_channel_handle_falls_back_cleanly(self, monkeypatch):
        monkeypatch.setattr(config, "CHANNEL_HANDLE", "")
        monkeypatch.setattr(config, "TELEGRAM_CHANNEL_ID", "@KurdishGlobalNews")
        assert resolve_channel_handle() == "@KurdishGlobalNews"

        monkeypatch.setattr(config, "TELEGRAM_CHANNEL_ID", "-1001234567890")
        assert resolve_channel_handle() == "@KurdishGlobalNews"


class TestPublisherAndCardNoExternalSourceLinks:
    @pytest.mark.asyncio
    async def test_publisher_all_post_types_exclude_external_links_and_buttons(self, tmp_path):
        pub = TelegramPublisher()
        pub._channel_id = "@KurdishGlobalNews"
        pub._bot = MagicMock()
        pub._bot.send_photo = AsyncMock(return_value=MagicMock(message_id=101))
        pub._bot.send_video = AsyncMock(return_value=MagicMock(message_id=102))
        pub._bot.send_message = AsyncMock(return_value=MagicMock(message_id=103))
        pub._bot.send_media_group = AsyncMock(return_value=[MagicMock(message_id=104), MagicMock(message_id=105)])

        card_file = tmp_path / "card.jpg"
        card_file.write_bytes(_make_valid_jpeg_bytes())
        pub._card_generator = MagicMock()
        pub._card_generator.generate_card_file = AsyncMock(return_value=card_file)

        # 1. Single photo post (Web/Search source)
        web_art = Article(
            original_url="https://www.bbc.com/news/world-middle-east-9999",
            canonical_url="https://www.bbc.com/news/world-middle-east-9999",
            original_title="Regional summit opens",
            translated_title="لووتکەی ناوچەیی بە بەشداری سەرکردەکان کرایەوە",
            translated_summary="سەرکردەکانی ناوچەکە لەسەر پرسی ئاسایش و ئابووری کۆبوونەوە.",
            source_name="BBC World",
            category="politics_world",
        )
        assert await pub._publish_with_card(web_art) == 101
        photo_kw = pub._bot.send_photo.call_args.kwargs
        _assert_clean_own_channel_footer(photo_kw["caption"], expected_category="سیاسەت و جیهان", forbidden_source="BBC World")
        assert "reply_markup" not in photo_kw

        # 2. Video post (Telegram source)
        vid_file = tmp_path / "clip.mp4"
        vid_file.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 128)
        tg_vid_art = Article(
            original_url="https://t.me/ClashReport/5555",
            canonical_url="https://t.me/ClashReport/5555",
            video_url="https://cdn.example.com/clip.mp4",
            original_title="Video from Clash Report",
            translated_title="گرتە ڤیدیۆی جموجۆڵی سەربازی بڵاوکرایەوە",
            translated_summary="گرتە ڤیدیۆکان جموجۆڵی هێزەکان لە ناوچە سنوورییەکان نیشان دەدەن.",
            source_name="Clash Report",
            category="military_conflict",
            is_breaking=True,
        )
        with patch("tg_bot.publisher.download_and_brand_video", new=AsyncMock(return_value=str(vid_file))):
            assert await pub._publish_with_video(tg_vid_art) == 102
        vid_kw = pub._bot.send_video.call_args.kwargs
        _assert_clean_own_channel_footer(vid_kw["caption"], expected_category="شەڕ و سەربازی", forbidden_source="Clash Report")
        assert "reply_markup" not in vid_kw

        # 3. Text-only post (keeps link preview disabled, no external links/buttons)
        assert await pub._publish_text_only(web_art) == 103
        msg_kw = pub._bot.send_message.call_args.kwargs
        _assert_clean_own_channel_footer(msg_kw["text"], expected_category="سیاسەت و جیهان", forbidden_source="BBC World")
        assert "reply_markup" not in msg_kw
        assert msg_kw["link_preview_options"].is_disabled is True

        # 4. Media group / album post (mock local album files -> zero network)
        p1 = tmp_path / "p1.jpg"
        p2 = tmp_path / "p2.jpg"
        p1.write_bytes(_make_valid_jpeg_bytes())
        p2.write_bytes(_make_valid_jpeg_bytes())
        album_art = Article(
            original_url="https://t.me/AjaNews/7777",
            canonical_url="https://t.me/AjaNews/7777",
            original_title="Album dispatch",
            translated_title="وێنەی نوێی کۆبوونەوەی وەزیرانی دەرەوە بڵاوکرایەوە",
            translated_summary="وەزیرانی دەرەوە لەسەر ئاسایشی ناوچەکە گفتوگۆیان کرد.",
            source_name="Al Jazeera",
            category="politics_world",
            media_group=[
                {"type": "photo", "url": "https://cdn.example.com/p1.jpg"},
                {"type": "photo", "url": "https://cdn.example.com/p2.jpg"},
            ],
        )
        img_bytes = _make_valid_jpeg_bytes()
        pub._image_handler.download_image = AsyncMock(return_value=img_bytes)
        with patch("tg_bot.publisher.stamp_kgn_logo_on_photo_async", new=AsyncMock(return_value=(str(p1), True))):
            assert await pub._publish_with_media_group(album_art, album_art.media_group) == 104
        album_media = pub._bot.send_media_group.call_args.kwargs["media"]
        _assert_clean_own_channel_footer(album_media[0].caption, expected_category="سیاسەت و جیهان", forbidden_source="Al Jazeera")

    @pytest.mark.asyncio
    async def test_live_update_overflow_reply_never_appends_external_source_link(self):
        updater = LivePostUpdater()
        existing = PublishedEvent(
            event_fingerprint="fp_no_ext_link",
            telegram_chat_id="@KurdishGlobalNews",
            telegram_message_id=500,
            has_media=True,
            is_breaking=False,
            source_domains=["reuters.com"],
            update_count=0,
            rendered_text="خ" * 1000 + "\n━━━━━━━━━━━━━━━\n📁 شەڕ و سەربازی\n📡 @KurdishGlobalNews",
        )
        incoming = Article(
            original_url="https://www.bbc.com/news/world-12345",
            canonical_url="https://www.bbc.com/news/world-12345",
            original_title="Follow-up report",
            translated_title="ژمارەی قوربانییەکان بەرزبووەوە بۆ ١٢ کەس https://bbc.com/live",
            translated_summary="بەپێی زانیارییە نوێیەکان ژمارەی برینداران گەیشتە ١٢ کەس.",
            source_name="BBC World",
            category="military_conflict",
            event_fingerprint="fp_no_ext_link",
        )
        db = MagicMock()
        db.get_published_event = AsyncMock(return_value=existing)
        db.upsert_published_event = AsyncMock()
        pub = MagicMock()
        pub._channel_id = "@KurdishGlobalNews"
        pub.send_live_update_reply = AsyncMock(return_value=501)

        res = await updater.try_apply_live_update(incoming, db=db, publisher=pub)
        assert res.handled is True
        assert res.action == "overflow_reply"
        sent_reply = pub.send_live_update_reply.call_args.kwargs["text"]
        assert "سەرچاوە" not in sent_reply
        assert "https://" not in sent_reply
        assert "bbc.com" not in sent_reply

    def test_news_card_renders_only_channel_handle_without_external_source_name(self):
        gen = NewsCardGenerator(channel_handle="@KurdishGlobalNews")
        art_with_source = Article(
            original_url="https://reuters.com/world/1",
            canonical_url="https://reuters.com/world/1",
            original_title="Headline",
            translated_title="کۆبوونەوەیەکی گرنگ لە هەولێر بەڕێوەچوو",
            source_name="Reuters World",
            category="kurdistan",
        )
        art_without_source = Article(
            original_url="https://reuters.com/world/1",
            canonical_url="https://reuters.com/world/1",
            original_title="Headline",
            translated_title="کۆبوونەوەیەکی گرنگ لە هەولێر بەڕێوەچوو",
            source_name="",
            category="kurdistan",
        )
        bg = _make_valid_jpeg_bytes()
        # With the exact same background & headline, card output must be byte-identical
        # regardless of article.source_name (proving external source name is NOT drawn).
        bytes_with = gen.render_card_sync(art_with_source, image_bytes=bg)
        bytes_without = gen.render_card_sync(art_without_source, image_bytes=bg)
        assert bytes_with == bytes_without

    @pytest.mark.asyncio
    async def test_internal_channel_links_preserved_in_digest_and_morning_briefing(self):
        art = Article(
            original_url="https://reuters.com/world/story-9",
            canonical_url="https://reuters.com/world/story-9",
            original_title="Oil prices rose",
            translated_title="نرخی نەوت لە بازاڕە جیهانییەکاندا بەرزبووەوە",
            translated_summary="نرخی نەوتی برێنت بە ڕێژەی لەسەدا ٢ بەرزبووەوە.",
            source_name="Reuters",
            category="economy_markets",
            telegram_message_id=7788,
            status=ArticleStatus.PUBLISHED,
        )
        assert (
            resolve_digest_story_url(art, channel_handle="@KurdishGlobalNews")
            == "https://t.me/KurdishGlobalNews/7788"
        )

        # Morning briefing keeps internal channel link `https://t.me/KurdishGlobalNews/7788`
        briefing_res = format_morning_briefing(
            stories=[art],
            snapshot=MarketSnapshot(),
            channel_handle="@KurdishGlobalNews",
        )
        assert "https://t.me/KurdishGlobalNews/7788" in briefing_res.briefing_text
        assert "خوێندنەوە" in briefing_res.briefing_text

        # Nightly digest keeps internal channel links `https://t.me/KurdishGlobalNews/<msg_id>`
        art2 = Article(
            original_url="https://bbc.com/world/story-10",
            canonical_url="https://bbc.com/world/story-10",
            original_title="Diplomats met",
            translated_title="کۆبوونەوەی دیپلۆماسی لە هەولێر بەڕێوەچوو",
            translated_summary="بەرپرسان لەسەر پەیوەندییە ناوچەییەکان گفتوگۆیان کرد.",
            source_name="BBC",
            category="kurdistan",
            telegram_message_id=7789,
            status=ArticleStatus.PUBLISHED,
        )
        art3 = Article(
            original_url="https://apnews.com/world/story-11",
            canonical_url="https://apnews.com/world/story-11",
            original_title="Security talks",
            translated_title="وەزیرانی بەرگری لەسەر ئاسایشی سنوورەکان ڕێککەوتن",
            translated_summary="لایەنەکان لەسەر هەماهەنگییە سەربازییەکان ڕێککەوتن.",
            source_name="AP",
            category="military_conflict",
            telegram_message_id=7790,
            status=ArticleStatus.PUBLISHED,
        )
        gen = DailyDigestGenerator(api_key="", channel_handle="@KurdishGlobalNews")
        digest_res = await gen.generate_digest([art, art2, art3], digest_date="2026-12-16")
        assert digest_res is not None
        assert "https://t.me/KurdishGlobalNews/7788" in digest_res.digest_text
        assert "خوێندنەوە" in digest_res.digest_text
