"""
Unit tests for:
  1. Complete World Country Flag Dictionary (~149 countries/blocs) + Headline-First Card Flag
     (including Cuba headline mentioning Trump and Turkey in body -> 🇨🇺 card flag + 🇨🇺🇺🇸🇹🇷 caption).
  2. Telegram round-video & grouped-media `.mp4` extraction + INFO logging for every post.
  3. Permissive video processing for short (3s), 9-second square (360x360/384x384), and
     vertical/portrait (720x1280) Telegram clips + `telesco.pe` headers + exact WARNING logs.
  4. Native `send_video` publishing on `is_thread_update` (`🔄 نوێکردنەوە`) replies with
     `reply_to_message_id` (both via ArticlePipeline and TelegramPublisher) + WARNING fallback logging.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
import shutil
import subprocess
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from config import ASSETS_DIR, ArticleStatus
from core.pipeline import ArticlePipeline
from monitoring.health import HealthMonitor
from monitoring.metrics import Metrics
from processing.card_generator import (
    NewsCardGenerator,
    detect_country_flag_emoji,
    detect_country_flag_filename,
)
from processing.content_formatter import (
    ContentFormatter,
    FLAG_EMOJI_TO_FILENAME,
    _WORLD_COUNTRY_FLAG_SPECS,
    extract_article_country_flags,
    extract_country_flags,
)
from processing.video_processor import (
    MIN_VIDEO_DURATION_SEC,
    VideoProbeResult,
    build_video_download_headers,
    cleanup_video_file,
    download_and_brand_video,
    get_last_video_fallback_info,
    validate_video_probe,
)
from sources.telegram_source import TelegramSource, extract_telegram_video_url
from storage.database import Database
from storage.models import Article, PublishedEvent
from tg_bot.publisher import TelegramPublisher


def _recent_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ═══════════════════════════════════════════════════════════════════════════
# 1. World Country Flag Dictionary + Headline-First Card Flag
# ═══════════════════════════════════════════════════════════════════════════
class TestWorldCountryFlagsAndHeadlinePriority:
    def test_world_dictionary_covers_100_plus_countries_and_all_flag_png_assets_exist(self):
        assert len(_WORLD_COUNTRY_FLAG_SPECS) >= 120
        flags_dir = ASSETS_DIR / "flags"
        for emoji, fname, _ci, _cs in _WORLD_COUNTRY_FLAG_SPECS:
            assert FLAG_EMOJI_TO_FILENAME[emoji] == fname
            assert (flags_dir / fname).exists(), f"Missing flag PNG asset for {emoji}: {fname}"

    @pytest.mark.parametrize(
        "text,expected_emoji,expected_png",
        [
            ("Cuba condemns blockade", "🇨🇺", "cuba.png"),
            ("کووبا هۆشداری دەدات لەسەر سزاکان", "🇨🇺", "cuba.png"),
            ("کوبا وەڵامی هەڕەشەکان دەداتەوە", "🇨🇺", "cuba.png"),
            ("كوبا ترفض العقوبات الجديدة", "🇨🇺", "cuba.png"),
            ("Venezuela oil sanctions expanded", "🇻🇪", "venezuela.png"),
            ("Mexico border security talks", "🇲🇽", "mexico.png"),
            ("مەکسیک و کەنەدا ڕێککەوتن", "🇲🇽", "mexico.png"),
            ("Brazil hosts climate talks", "🇧🇷", "brazil.png"),
            ("Argentina economic policy update", "🇦🇷", "argentina.png"),
            ("Colombia peace talks resume", "🇨🇴", "colombia.png"),
            ("Australia defense pact signed", "🇦🇺", "australia.png"),
            ("Taiwan strait tensions rise", "🇹🇼", "taiwan.png"),
            ("Sudan ceasefire talks continue", "🇸🇩", "sudan.png"),
            ("Somalia security operation", "🇸🇴", "somalia.png"),
            ("Libya unity government meets", "🇱🇾", "libya.png"),
            ("Morocco trade agreement signed", "🇲🇦", "morocco.png"),
            ("Algeria gas export deal", "🇩🇿", "algeria.png"),
            ("Tunisia diplomatic visit", "🇹🇳", "tunisia.png"),
            ("Nigeria security update", "🇳🇬", "nigeria.png"),
            ("South Africa summit opens", "🇿🇦", "south_africa.png"),
            ("Greece and Cyprus energy talks", "🇬🇷", "greece.png"),
            ("قوبرس میوانداری کۆبوونەوەکە دەکات", "🇨🇾", "cyprus.png"),
            ("Armenia and Azerbaijan peace talks", "🇦🇲", "armenia.png"),
            ("ئازەربایجان ڕاگەیەندراوی بڵاوکردەوە", "🇦🇿", "azerbaijan.png"),
            ("Georgia protests continue in Tbilisi", "🇬🇪", "georgia.png"),
            ("Belarus border alert", "🇧🇾", "belarus.png"),
            ("Sweden and Finland NATO drill", "🇸🇪", "sweden.png"),
            ("فینلەندا ڕێککەوتنی بەرگری واژۆ کرد", "🇫🇮", "finland.png"),
            ("Norway sovereign fund update", "🇳🇴", "norway.png"),
            ("Netherlands defense budget", "🇳🇱", "netherlands.png"),
            ("Belgium cabinet meets", "🇧🇪", "belgium.png"),
            ("Switzerland hosts Geneva talks", "🇨🇭", "switzerland.png"),
            ("Austria diplomatic initiative", "🇦🇹", "austria.png"),
            ("Hungary vetoes EU package", "🇭🇺", "hungary.png"),
            ("Serbia tensions in Balkans", "🇷🇸", "serbia.png"),
        ],
    )
    def test_major_world_countries_match_in_formatter_and_card_generator(
        self, text: str, expected_emoji: str, expected_png: str
    ):
        assert extract_country_flags(text).startswith(expected_emoji)
        assert detect_country_flag_emoji(text) == expected_emoji
        assert detect_country_flag_filename(text) == expected_png

    def test_cuba_headline_with_trump_and_turkey_in_body_gets_cuba_card_flag_and_cuba_first_caption(self):
        cuba_article = Article(
            original_title="Cuba rejects new maritime restrictions amid diplomatic standoff",
            original_summary=(
                "Havana condemned statements from Donald Trump and noted that officials in Turkey "
                "called for dialogue to ease tensions."
            ),
            translated_title="کوبا ڕێکارە دەریاییە نوێیەکان ڕەتدەکاتەوە و هۆشداری دەدات",
            translated_summary=(
                "بەرپرسانی هاڤانا ڕایانگەیاند لێدوانەکانی ترەمپ گرژییەکان زیاد دەکەن و ئاماژەیان بەوەش کرد "
                "کە تورکیا داوای گفتوگۆی دیپلۆماسی کردووە بۆ کەمکردنەوەی ئاڵۆزییەکان."
            ),
            source_name="Reuters",
            category="politics_world",
            original_url="https://reuters.com/world/americas/cuba-standoff-1",
            is_breaking=False,
        )

        # 1. Branded photo card MUST select Cuba (`🇨🇺` / `cuba.png`) from the headline (NOT USA or Turkey)
        generator = NewsCardGenerator()
        assert generator._resolve_article_flag_emoji(cuba_article) == "🇨🇺"
        flag_path = generator._resolve_article_flag_path(cuba_article)
        assert flag_path is not None and flag_path.name == "cuba.png"

        # 2. Telegram caption flags MUST put 🇨🇺 first, followed by 🇺🇸 and 🇹🇷 from body
        flags = extract_article_country_flags(
            cuba_article,
            clean_title=cuba_article.translated_title,
            clean_summary=cuba_article.translated_summary,
        )
        assert flags == "🇨🇺🇺🇸🇹🇷"
        caption = ContentFormatter().format_caption(cuba_article, has_inline_source_button=True)
        assert caption.startswith("🇨🇺🇺🇸🇹🇷 <b>کوبا")

    def test_card_flag_falls_back_to_body_only_when_headline_has_no_country(self):
        art = Article(
            original_title="Emergency maritime security summit opens overnight",
            translated_title="لووتکەی بەپەلەی ئاسایشی دەریایی دەستی پێ کرد",
            translated_summary="لە کۆبوونەوەکەدا شاندی کووبا و مەکسیک بەشدارییان کرد.",
            source_name="Reuters",
            category="politics_world",
        )
        generator = NewsCardGenerator()
        assert generator._resolve_article_flag_emoji(art) == "🇨🇺"
        flag_path = generator._resolve_article_flag_path(art)
        assert flag_path is not None and flag_path.name == "cuba.png"


# ═══════════════════════════════════════════════════════════════════════════
# 2. Telegram Round-Video & Grouped-Media Extraction + INFO Diagnostics
# ═══════════════════════════════════════════════════════════════════════════
class TestTelegramRoundAndGroupedVideoExtraction:
    def test_extracts_roundvideo_and_grouped_media_and_logs_info_for_every_post(self, caplog):
        fresh_utc = _recent_iso()
        html_doc = f"""<!DOCTYPE html>
<html><body><main><section class="tgme_channel_history">
  <div class="tgme_widget_message_wrap">
    <div class="tgme_widget_message" data-post="clashreport/91001">
      <a class="tgme_widget_message_roundvideo_player" href="https://t.me/clashreport/91001">
        <div class="tgme_widget_message_roundvideo_wrap">
          <i class="tgme_widget_message_roundvideo_thumb" style="background-image:url('https://telesco.pe/file/round_thumb.jpg')"></i>
          <video class="tgme_widget_message_roundvideo" src="https://telesco.pe/file/round_91001.mp4"></video>
        </div>
      </a>
      <div class="tgme_widget_message_text">
        Field correspondent shares short round video update from diplomatic summit on regional security.
      </div>
      <a class="tgme_widget_message_date" href="https://t.me/clashreport/91001"><time datetime="{fresh_utc}"></time></a>
    </div>
  </div>
  <div class="tgme_widget_message_wrap">
    <div class="tgme_widget_message" data-post="clashreport/91002" data-grouped-id="grp_55">
      <div class="tgme_widget_message_grouped_layer">
        <a class="tgme_widget_message_photo_wrap" style="background-image:url('https://cdn4.telegram-cdn.org/file/grp_photo.jpg')"></a>
      </div>
      <div class="tgme_widget_message_text">
        Grouped media dispatch covers defense ministers reviewing joint border deployments and radar units.
      </div>
      <a class="tgme_widget_message_date" href="https://t.me/clashreport/91002"><time datetime="{fresh_utc}"></time></a>
    </div>
  </div>
  <div class="tgme_widget_message_wrap">
    <div class="tgme_widget_message" data-post="clashreport/91003" data-grouped-id="grp_55">
      <div class="tgme_widget_message_grouped_layer">
        <a class="tgme_widget_message_video_player" href="https://t.me/clashreport/91003">
          <video src="https://telesco.pe/file/grouped_91003.mp4"></video>
        </a>
      </div>
      <a class="tgme_widget_message_date" href="https://t.me/clashreport/91003"><time datetime="{fresh_utc}"></time></a>
    </div>
  </div>
  <div class="tgme_widget_message_wrap">
    <div class="tgme_widget_message" data-post="clashreport/91004">
      <div class="tgme_widget_message_video_player not_supported">
        <div class="message_media_not_supported_label">MEDIA IS TOO BIG</div>
      </div>
      <div class="tgme_widget_message_text">
        Large military briefing clip exceeds Telegram web preview size threshold for direct playback.
      </div>
      <a class="tgme_widget_message_date" href="https://t.me/clashreport/91004"><time datetime="{fresh_utc}"></time></a>
    </div>
  </div>
  <div class="tgme_widget_message_wrap">
    <div class="tgme_widget_message" data-post="clashreport/91005">
      <div class="tgme_widget_message_text">
        Text-only diplomatic readout confirms bilateral energy talks will continue next week in Ankara.
      </div>
      <a class="tgme_widget_message_date" href="https://t.me/clashreport/91005"><time datetime="{fresh_utc}"></time></a>
    </div>
  </div>
</section></main></body></html>"""

        src = TelegramSource()
        cfg = {"username": "clashreport", "name": "Clash Report", "region_hint": "middle_east", "lang": "en"}
        with caplog.at_level(logging.INFO, logger="sources.telegram"):
            articles = src.parse_channel_html(html_doc, cfg)

        by_url = {a.url: a for a in articles}
        assert len(articles) == 4  # grouped sibling 91003 merged cleanly into captioned 91002
        assert by_url["https://t.me/clashreport/91001"].video_url == "https://telesco.pe/file/round_91001.mp4"
        assert by_url["https://t.me/clashreport/91002"].video_url == "https://telesco.pe/file/grouped_91003.mp4"
        assert by_url["https://t.me/clashreport/91004"].video_url is None
        assert by_url["https://t.me/clashreport/91005"].video_url is None

        info_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        assert any("@clashreport/91001" in m and "video_url extracted" in m for m in info_msgs)
        assert any("@clashreport/91002" in m and "video_url extracted" in m for m in info_msgs)
        assert any("@clashreport/91004" in m and "Media is too big" in m for m in info_msgs)
        assert any("@clashreport/91005" in m and "no video tag present" in m for m in info_msgs)

    def test_extract_telegram_video_url_handles_roundvideo_data_src_on_player(self):
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(
            """
            <div class="tgme_widget_message">
              <a class="tgme_widget_message_roundvideo_player" data-src="//telesco.pe/file/note_384.mp4"></a>
            </div>
            """,
            "html.parser",
        )
        node = soup.select_one(".tgme_widget_message")
        assert extract_telegram_video_url(node) == "https://telesco.pe/file/note_384.mp4"


# ═══════════════════════════════════════════════════════════════════════════
# 3. Video Processor: 9s Square (360x360), 3s Short, Vertical, & telesco.pe Headers
# ═══════════════════════════════════════════════════════════════════════════
class TestShortSquareVerticalTelegramVideoAcceptance:
    def test_validate_video_probe_accepts_short_square_and_vertical_clips(self):
        assert MIN_VIDEO_DURATION_SEC == 3.0
        # 9-second 360x360 & 384x384 square/round Telegram videos
        ok_sq360, reason_sq360 = validate_video_probe(
            VideoProbeResult(valid=True, width=360, height=360, duration=9.0, file_size_bytes=500_000)
        )
        assert ok_sq360 is True and reason_sq360 == "ok"

        ok_sq384, _ = validate_video_probe(
            VideoProbeResult(valid=True, width=384, height=384, duration=3.0, file_size_bytes=200_000)
        )
        assert ok_sq384 is True

        # Vertical/portrait TRT World reel (720x1280)
        ok_vert, _ = validate_video_probe(
            VideoProbeResult(valid=True, width=720, height=1280, duration=4.5, file_size_bytes=900_000)
        )
        assert ok_vert is True

        # Sub-3s clip rejected by probe validator
        ok_tiny, reason_tiny = validate_video_probe(
            VideoProbeResult(valid=True, width=360, height=360, duration=1.5, file_size_bytes=50_000)
        )
        assert ok_tiny is False and "duration_too_short" in reason_tiny

    def test_telesco_pe_headers_include_browser_ua_and_tme_referer(self):
        hdrs = build_video_download_headers("https://cdn4.telesco.pe/file/round_9s.mp4")
        assert "Mozilla/5.0" in hdrs["User-Agent"]
        assert hdrs["Referer"] == "https://t.me/"

    @pytest.mark.asyncio
    async def test_nine_second_360x360_square_telegram_video_brands_cleanly_with_telesco_headers(self, tmp_path):
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            pytest.skip("ffmpeg/ffprobe required for real square video test")

        raw_mp4 = tmp_path / "round_360x360_9s.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=0x1e3a8a:s=360x360:r=15:d=9",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(raw_mp4),
            ],
            check=True,
        )
        mp4_bytes = raw_mp4.read_bytes()
        captured_headers: list[dict[str, str]] = []

        class _ChunkStream:
            async def iter_chunked(self, _size: int):
                yield mp4_bytes

        class _Resp:
            status = 200
            headers = {"Content-Type": "video/mp4", "Content-Length": str(len(mp4_bytes))}
            content = _ChunkStream()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class _Session:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def get(self, url, *, headers=None, **_kwargs):
                captured_headers.append(dict(headers or {}))
                return _Resp()

        with patch("processing.video_processor.aiohttp.ClientSession", return_value=_Session()):
            branded = await download_and_brand_video("https://cdn4.telesco.pe/file/round_360_9s.mp4")

        assert branded is not None
        try:
            branded_path = Path(branded)
            assert branded_path.exists() and branded_path.stat().st_size > 0
            assert captured_headers and captured_headers[0]["Referer"] == "https://t.me/"
            assert "Mozilla/5.0" in captured_headers[0]["User-Agent"]
        finally:
            cleanup_video_file(branded)

    @pytest.mark.asyncio
    async def test_download_failure_records_exact_reason_and_logs_warning(self, caplog):
        class _Resp403:
            status = 403
            headers = {"Content-Type": "text/plain"}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class _Session:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def get(self, *_args, **_kwargs):
                return _Resp403()

        with caplog.at_level(logging.WARNING, logger="processing.video_processor"), patch(
            "processing.video_processor.shutil.which", return_value="/usr/bin/ffmpeg"
        ), patch("processing.video_processor.aiohttp.ClientSession", return_value=_Session()):
            out = await download_and_brand_video("https://cdn4.telesco.pe/file/blocked.mp4")

        assert out is None
        fb = get_last_video_fallback_info()
        assert fb is not None and fb["reason"] == "video_download_http_403"
        assert any("HTTP 403" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


# ═══════════════════════════════════════════════════════════════════════════
# 4. Thread-Update (`🔄 نوێکردنەوە`) Vertical Video -> send_video + Fallback WARNING
# ═══════════════════════════════════════════════════════════════════════════
class TestThreadUpdateSendVideoAndFallbackWarning:
    @pytest.mark.asyncio
    async def test_vertical_telegram_video_on_thread_update_publishes_via_send_video_not_card_or_edit(
        self, tmp_path
    ):
        db = Database(db_path=str(tmp_path / "thread_video_test.db"))
        await db.connect()
        try:
            # Seed an already-published event (so live_event_updater would have tried in-place edit!)
            root_msg_id = 77700
            fp = "ev_fp_trt_vertical_1"
            await db.upsert_published_event(
                PublishedEvent(
                    event_fingerprint=fp,
                    telegram_chat_id="@KurdishGlobalNews",
                    telegram_message_id=root_msg_id,
                    has_media=True,
                    is_breaking=False,
                    source_domains=["reuters.com"],
                    update_count=0,
                    rendered_text="🇹🇷 <b>کۆبوونەوەی ئەمنی لە ئەنقەرە دەستی پێ کرد</b>",
                    published_at=_recent_iso(),
                    last_updated_at=_recent_iso(),
                    canonical_event_key="ankara_security_talks",
                )
            )

            # Create a real vertical (portrait 360x640) 4s clip if ffmpeg exists, else mock bytes
            vertical_mp4 = tmp_path / "trt_vertical_branded.mp4"
            if shutil.which("ffmpeg"):
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error",
                        "-f", "lavfi", "-i", "color=c=0x111827:s=360x640:r=15:d=4",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        str(vertical_mp4),
                    ],
                    check=True,
                )
            else:
                vertical_mp4.write_bytes(b"VERTICAL_VIDEO_STREAM")

            article = Article(
                original_url="https://t.me/trtworld/55120",
                canonical_url="https://t.me/trtworld/55120",
                original_title="TRT World vertical footage shows security talks arriving in Ankara",
                original_summary="New vertical video shows delegations arriving for the Ankara talks.",
                translated_title="گرتەی ڤیدیۆیی گەیشتنی شاندەکان بۆ کۆبوونەوەی ئەمنیی ئەنقەرە بڵاوکرایەوە",
                translated_summary="دیمەنی نوێی گەیشتنی وەزیرەکان بۆ ئەنقەرە و گفتوگۆی ئەمنیی ناوچەکە بڵاوکرایەوە.",
                source_name="TRT World",
                category="politics_world",
                publication_date=_recent_iso(),
                event_fingerprint=fp,
                event_key="ankara_security_talks",
                video_url="https://cdn4.telesco.pe/file/trt_vertical_reel.mp4",
                is_breaking=False,
                is_thread_update=True,
                thread_root_message_id=root_msg_id,
                importance_score=8.2,
                status=ArticleStatus.READY_TO_PUBLISH,
            )
            article.id = await db.insert_article(article)

            mock_bot = AsyncMock()
            sent_vid_msg = MagicMock()
            sent_vid_msg.message_id = 77705
            mock_bot.send_video = AsyncMock(return_value=sent_vid_msg)
            mock_bot.send_photo = AsyncMock()
            mock_bot.edit_message_caption = AsyncMock()
            mock_bot.edit_message_text = AsyncMock()

            publisher = TelegramPublisher()
            publisher._channel_id = "@KurdishGlobalNews"
            publisher._bot = mock_bot

            pipeline = ArticlePipeline(db, publisher, HealthMonitor(), Metrics())

            with patch(
                "tg_bot.publisher.download_and_brand_video",
                new=AsyncMock(return_value=str(vertical_mp4)),
            ) as mock_brand:
                published = await pipeline._publish_immediately(article)

            assert published is True
            mock_brand.assert_awaited_once_with("https://cdn4.telesco.pe/file/trt_vertical_reel.mp4")
            mock_bot.send_video.assert_awaited_once()
            mock_bot.send_photo.assert_not_awaited()
            mock_bot.edit_message_caption.assert_not_awaited()
            mock_bot.edit_message_text.assert_not_awaited()

            v_kwargs = mock_bot.send_video.call_args.kwargs
            assert v_kwargs["reply_to_message_id"] == root_msg_id
            assert v_kwargs["allow_sending_without_reply"] is True
            assert "🔄 نوێکردنەوە | " in v_kwargs["caption"]
        finally:
            await db.close()

    @pytest.mark.asyncio
    async def test_video_fallback_to_photo_card_logs_exact_reason_at_warning(self, caplog):
        mock_bot = AsyncMock()
        text_msg = MagicMock()
        text_msg.message_id = 88811
        mock_bot.send_photo = AsyncMock()
        mock_bot.send_video = AsyncMock()
        mock_bot.send_message = AsyncMock(return_value=text_msg)

        publisher = TelegramPublisher()
        publisher._channel_id = "@KurdishGlobalNews"
        publisher._bot = mock_bot
        publisher._image_handler.download_image = AsyncMock(return_value=None)

        art = Article(
            original_url="https://t.me/clashreport/88811",
            original_title="Cuba maritime update video",
            translated_title="کوبا بەیاننامەیەکی نوێی لەبارەی دەریاوە بڵاوکردەوە",
            translated_summary="بەرپرسانی هاڤانا ڕایانگەیاند ڕێوشوێنی نوێ دەگرنەبەر.",
            source_name="Clash Report",
            category="politics_world",
            video_url="https://cdn4.telesco.pe/file/fail_clip.mp4",
            is_thread_update=True,
            thread_root_message_id=88800,
        )

        async def _fail_brand(_url):
            from processing.video_processor import _record_video_fallback

            _record_video_fallback("video_download_http_403")
            return None

        with caplog.at_level(logging.WARNING, logger="tg_bot.publisher"), patch(
            "tg_bot.publisher.download_and_brand_video", side_effect=_fail_brand
        ):
            msg_id = await publisher.publish_article(art)

        assert msg_id == 88811
        mock_bot.send_photo.assert_not_awaited()
        mock_bot.send_video.assert_not_awaited()
        mock_bot.send_message.assert_awaited_once()
        warn_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any("video_download_http_403" in m and "Video fallback" in m for m in warn_msgs)
