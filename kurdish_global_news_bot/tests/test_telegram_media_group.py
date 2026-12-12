"""
Mocked (no-network) unit tests for Telegram Media Group (Album) support:
  1. Telethon 5-photo album (`grouped_id`) -> 1 article with all 5 items in `media_group`
     (and caps oversized 12-item albums strictly at `MAX_MEDIA_GROUP_ITEMS = 10`,
     while skipping videos > `TG_MAX_VIDEO_MB` and never downloading during discovery).
  2. `t.me/s/` `tgme_widget_message_grouped_wrap` fallback extracts ordered photos + videos.
  3. Mixed photo+video album publishes via `send_media_group` with the full Sorani HTML
     caption on item 0 only, returns `messages[0].message_id`, passes `reply_to_message_id`,
     and deletes all temporary album files in `finally:`.
  4. `send_media_group` failure logs a WARNING, cleans up temp files, and falls back
     gracefully to single-video or branded photo card publishing without crashing.
  5. Single-video posts stay unchanged and in-batch dedup preserves `media_group`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import InputMediaPhoto, InputMediaVideo
from telegram.constants import ParseMode
from telegram.error import BadRequest

import config
from processing.deduplicator import deduplicate_in_batch_clusters
from processing.extractor import ArticleExtractor
from sources.telegram_source import TelegramSource
from sources.telethon_client import (
    fetch_telethon_channels,
    parse_telethon_channel_messages,
)
from storage.models import Article
from tg_bot.publisher import TelegramPublisher


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _fake_album_msg(
    msg_id: int,
    text: str = "",
    *,
    has_photo: bool = False,
    video_size: int = 0,
    grouped_id: int | None = None,
    date: datetime | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=msg_id,
        message=text,
        raw_text=text,
        text=text,
        date=date or _utc_now(),
        photo=SimpleNamespace(id=msg_id) if has_photo else None,
        video=SimpleNamespace(size=video_size) if video_size > 0 else None,
        video_note=None,
        document=None,
        file=SimpleNamespace(size=video_size or (250_000 if has_photo else 0)),
        gif=False,
        sticker=False,
        grouped_id=grouped_id,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 1. Telethon Album Discovery (5-Photo Album + 10-Item Cap + No Eager Download)
# ═══════════════════════════════════════════════════════════════════════════
class TestTelethonAlbumDiscovery:
    def test_five_photo_grouped_id_produces_single_article_and_caps_at_10(self, monkeypatch):
        assert config.MAX_MEDIA_GROUP_ITEMS == 10
        monkeypatch.setattr(config, "TG_MAX_VIDEO_MB", 45)
        mb = 1024 * 1024

        # Album 1: 5 photos sharing grouped_id=77001 (caption on first message)
        album_5_msgs = [
            _fake_album_msg(
                201,
                "Erbil defense summit concludes with joint border security inspection across northern Kurdistan posts.",
                has_photo=True,
                grouped_id=77001,
            ),
            _fake_album_msg(202, "", has_photo=True, grouped_id=77001),
            _fake_album_msg(203, "", has_photo=True, grouped_id=77001),
            _fake_album_msg(204, "", has_photo=True, grouped_id=77001),
            _fake_album_msg(205, "", has_photo=True, grouped_id=77001),
        ]

        # Album 2: 12 items (10 photos + 1 eligible video + 1 oversized video + 1 extra photo) -> capped at 10
        album_12_msgs = [
            _fake_album_msg(
                301,
                "Joint military exercise showcases armored brigades and air defense batteries near Baghdad today.",
                has_photo=True,
                grouped_id=77002,
            ),
            _fake_album_msg(302, "", video_size=12 * mb, grouped_id=77002),  # Eligible video
            _fake_album_msg(303, "", video_size=60 * mb, grouped_id=77002),  # Oversized -> skipped
        ] + [
            _fake_album_msg(304 + k, "", has_photo=True, grouped_id=77002)
            for k in range(10)
        ]

        ch_cfg = {"username": "clashreport", "name": "Clash Report", "region_hint": "middle_east"}
        raw_articles = parse_telethon_channel_messages(album_5_msgs + album_12_msgs, ch_cfg, max_age_hours=24.0)
        assert len(raw_articles) == 2

        by_url = {a.url: a for a in raw_articles}

        # Verify 5-photo album
        raw_5 = by_url["https://t.me/clashreport/201"]
        assert len(raw_5.media_group) == 5
        assert raw_5.media_group == [
            {"type": "photo", "url": f"telethon://clashreport/{mid}"}
            for mid in (201, 202, 203, 204, 205)
        ]
        assert raw_5.video_url is None

        # ArticleExtractor preserves media_group cleanly onto Article
        extracted_5 = ArticleExtractor().extract(raw_5)
        assert extracted_5.media_group == raw_5.media_group

        # Verify 12-item album is capped strictly at MAX_MEDIA_GROUP_ITEMS (10) and skips oversized msg 303
        raw_10 = by_url["https://t.me/clashreport/301"]
        assert len(raw_10.media_group) == 10
        assert raw_10.media_group[0] == {"type": "photo", "url": "telethon://clashreport/301"}
        assert raw_10.media_group[1] == {"type": "video", "url": "telethon://clashreport/302"}
        assert all("303" not in item["url"] for item in raw_10.media_group)
        assert raw_10.video_url == "telethon://clashreport/302"

    @pytest.mark.asyncio
    async def test_telethon_album_discovery_never_downloads_files(self, monkeypatch):
        monkeypatch.setattr(config, "TG_API_ID", 123456)
        monkeypatch.setattr(config, "TG_API_HASH", "deadbeefhash")
        monkeypatch.setattr(config, "TG_SESSION_STRING", "valid_session")

        fake_client = MagicMock()
        fake_client.connect = AsyncMock()
        fake_client.disconnect = AsyncMock()
        fake_client.is_user_authorized = AsyncMock(return_value=True)
        fake_client.download_media = AsyncMock()
        fake_client.get_messages = AsyncMock(
            return_value=[
                _fake_album_msg(
                    401,
                    "Regional defense ministers review joint maritime patrol photos at coastal base.",
                    has_photo=True,
                    grouped_id=88001,
                ),
                _fake_album_msg(402, "", has_photo=True, grouped_id=88001),
                _fake_album_msg(403, "", video_size=8 * 1024 * 1024, grouped_id=88001),
            ]
        )

        with patch("sources.telethon_client._build_telethon_client", return_value=fake_client):
            raws, fallbacks = await fetch_telethon_channels(
                [{"username": "clashreport", "name": "Clash Report", "region_hint": "middle_east"}],
                max_age_hours=24.0,
            )

        assert fallbacks == []
        assert len(raws) == 1
        assert len(raws[0].media_group) == 3
        fake_client.download_media.assert_not_awaited()


# ═══════════════════════════════════════════════════════════════════════════
# 2. Public Web (`t.me/s/`) Grouped Media Wrapper Fallback Extraction
# ═══════════════════════════════════════════════════════════════════════════
def test_tme_s_grouped_wrap_extracts_ordered_photos_and_videos():
    now_iso = _utc_now().isoformat()
    html_page = f"""
    <div class="tgme_widget_message" data-post="clashreport/9001">
      <div class="tgme_widget_message_bubble">
        <div class="tgme_widget_message_grouped_wrap">
          <div class="tgme_widget_message_grouped_layer">
            <a class="tgme_widget_message_photo_wrap" style="background-image:url('https://cdn4.cdn-telegram.org/file/alb_p1.jpg')"></a>
            <div class="tgme_widget_message_video_player">
              <video src="https://cdn4.telesco.pe/file/alb_v1.mp4"></video>
            </div>
            <a class="tgme_widget_message_photo_wrap" style="background-image:url('https://cdn4.cdn-telegram.org/file/alb_p2.jpg')"></a>
          </div>
        </div>
        <div class="tgme_widget_message_text">
          Multiple photos and video show air defense radar batteries deployed along the northern border today.
        </div>
        <div class="tgme_widget_message_footer">
          <a class="tgme_widget_message_date" href="https://t.me/clashreport/9001"><time datetime="{now_iso}"></time></a>
        </div>
      </div>
    </div>
    """
    src = TelegramSource(channels=[{"username": "clashreport", "name": "Clash Report", "region_hint": "middle_east"}])
    raws = src.parse_channel_html(html_page, {"username": "clashreport", "name": "Clash Report", "region_hint": "middle_east"})
    assert len(raws) == 1
    assert raws[0].media_group == [
        {"type": "photo", "url": "https://cdn4.cdn-telegram.org/file/alb_p1.jpg"},
        {"type": "video", "url": "https://cdn4.telesco.pe/file/alb_v1.mp4"},
        {"type": "photo", "url": "https://cdn4.cdn-telegram.org/file/alb_p2.jpg"},
    ]
    assert raws[0].video_url == "https://cdn4.telesco.pe/file/alb_v1.mp4"
    assert raws[0].image_url == "https://cdn4.cdn-telegram.org/file/alb_p1.jpg"


# ═══════════════════════════════════════════════════════════════════════════
# 3. Native Mixed Photo+Video `send_media_group` Publishing & Cleanup
# ═══════════════════════════════════════════════════════════════════════════
class TestTelegramMediaGroupPublishing:
    @pytest.mark.asyncio
    async def test_mixed_photo_video_album_publishes_via_send_media_group_caption_on_0_and_cleans_temps(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(config, "TG_API_ID", 123456)
        monkeypatch.setattr(config, "TG_API_HASH", "deadbeefhash")
        monkeypatch.setattr(config, "TG_SESSION_STRING", "valid_session")
        monkeypatch.setattr(config, "BRAND_VIDEO_WATERMARK", True)

        created_temps: list[Path] = []

        def _fake_create_media(media_type: str) -> Path:
            ext = ".mp4" if media_type == "video" else ".jpg"
            p = tmp_path / f"album_dl_{len(created_temps)}{ext}"
            p.touch()
            created_temps.append(p)
            return p

        async def _fake_download_media(msg, file: str):
            data = b"\x00\x00\x00\x18ftypmp42" + b"V" * 256 if getattr(msg, "video", None) else b"\xff\xd8\xff" + b"P" * 256
            Path(file).write_bytes(data)
            return file

        fake_msgs = [
            _fake_album_msg(501, "Caption", has_photo=True, grouped_id=9100),
            _fake_album_msg(502, "", video_size=4096, grouped_id=9100),
            _fake_album_msg(503, "", has_photo=True, grouped_id=9100),
        ]
        fake_client = MagicMock()
        fake_client.connect = AsyncMock()
        fake_client.disconnect = AsyncMock()
        fake_client.is_user_authorized = AsyncMock(return_value=True)
        fake_client.get_messages = AsyncMock(return_value=fake_msgs)
        fake_client.download_media = AsyncMock(side_effect=_fake_download_media)

        branded_vid_path = tmp_path / "album_branded_video.mp4"

        async def _fake_apply_watermark(raw_path, **_kwargs):
            branded_vid_path.write_bytes(b"BRANDED_ALBUM_VIDEO" * 20)
            created_temps.append(branded_vid_path)
            return str(branded_vid_path), True

        mock_bot = AsyncMock()
        mock_bot.send_media_group = AsyncMock(
            return_value=[
                MagicMock(message_id=88001),
                MagicMock(message_id=88002),
                MagicMock(message_id=88003),
            ]
        )
        mock_bot.send_video = AsyncMock()
        mock_bot.send_photo = AsyncMock()

        publisher = TelegramPublisher()
        publisher._channel_id = "@KurdishGlobalNews"
        publisher._bot = mock_bot

        art = Article(
            original_url="https://t.me/clashreport/501",
            canonical_url="https://t.me/clashreport/501",
            original_title="Mixed photos and video show air defense interception near Erbil",
            translated_title="وێنە و ڤیدیۆی بەرپەرچدانەوەی هێرشی ئاسمانی لە نزیک هەولێر بڵاوکرایەوە",
            translated_summary="سیستەمی بەرگریی ئاسمانی چەند ئامانجێکی ئاسمانی تێکشکاند و تیمەکان لە شوێنی ڕووداوەکەن.",
            source_name="Clash Report",
            category="kurdistan",
            region="kurdistan_bashur",
            importance_score=9.1,
            is_breaking=False,
            is_thread_update=True,
            thread_root_message_id=77000,
            video_url="telethon://clashreport/502",
            media_group=[
                {"type": "photo", "url": "telethon://clashreport/501"},
                {"type": "video", "url": "telethon://clashreport/502"},
                {"type": "photo", "url": "telethon://clashreport/503"},
            ],
        )

        with patch("sources.telethon_client._build_telethon_client", return_value=fake_client), \
             patch("sources.telethon_client._create_telethon_temp_media", side_effect=_fake_create_media), \
             patch("tg_bot.publisher.apply_brand_watermark", side_effect=_fake_apply_watermark):
            msg_id = await publisher.publish_article(art)

        # Returns messages[0].message_id and uses send_media_group (NOT send_photo/send_video)
        assert msg_id == 88001
        mock_bot.send_media_group.assert_awaited_once()
        mock_bot.send_video.assert_not_awaited()
        mock_bot.send_photo.assert_not_awaited()

        call_kwargs = mock_bot.send_media_group.call_args.kwargs
        assert call_kwargs["chat_id"] == "@KurdishGlobalNews"
        assert call_kwargs["reply_to_message_id"] == 77000
        sent_media = call_kwargs["media"]
        assert len(sent_media) == 3
        assert isinstance(sent_media[0], InputMediaPhoto)
        assert isinstance(sent_media[1], InputMediaVideo)
        assert isinstance(sent_media[2], InputMediaPhoto)

        # Full Sorani HTML caption ONLY on item 0
        assert sent_media[0].caption
        assert "بەرپەرچدانەوەی هێرشی ئاسمانی" in sent_media[0].caption
        assert sent_media[0].parse_mode == ParseMode.HTML
        assert sent_media[1].caption is None
        assert sent_media[2].caption is None

        # Every single temporary file (raw photos, raw video, branded video) deleted in finally
        assert len(created_temps) == 4
        for temp_file in created_temps:
            assert not temp_file.exists(), f"Temp album file leaked: {temp_file}"

    @pytest.mark.asyncio
    async def test_send_media_group_failure_falls_back_cleanly_to_card_without_crashing(
        self, tmp_path, caplog
    ):
        img_bytes = b"\xff\xd8\xff\xe0" + b"J" * 200
        created_photo_temps: list[Path] = []

        def _fake_write_photo(data: bytes) -> Path:
            p = tmp_path / f"http_alb_photo_{len(created_photo_temps)}.jpg"
            p.write_bytes(data)
            created_photo_temps.append(p)
            return p

        card_path = tmp_path / "fallback_card.jpg"
        card_path.write_bytes(img_bytes)

        mock_bot = AsyncMock()
        mock_bot.send_media_group = AsyncMock(side_effect=BadRequest("MEDIA_GROUP_INVALID"))
        mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=99100))

        publisher = TelegramPublisher()
        publisher._channel_id = "@KurdishGlobalNews"
        publisher._bot = mock_bot
        publisher._image_handler = MagicMock()
        publisher._image_handler.download_image = AsyncMock(return_value=img_bytes)
        publisher._card_generator = MagicMock()
        publisher._card_generator.generate_card_file = AsyncMock(return_value=card_path)

        art = Article(
            original_url="https://t.me/Kurdistan24news/601",
            canonical_url="https://t.me/Kurdistan24news/601",
            original_title="Erbil hosts high-level security coordination summit",
            translated_title="کۆبوونەوەی باڵای هاوئاهەنگیی ئاسایشی لە هەولێر بەڕێوەچوو",
            translated_summary="بەرپرسانی سەربازی و ئەمنی پلانی نوێی پاراستنی سنوورەکانیان تاوتوێ کرد.",
            source_name="Kurdistan24",
            category="kurdistan",
            region="kurdistan_bashur",
            importance_score=8.5,
            image_url="https://example.com/p1.jpg",
            media_group=[
                {"type": "photo", "url": "https://example.com/p1.jpg"},
                {"type": "photo", "url": "https://example.com/p2.jpg"},
            ],
        )

        with caplog.at_level(logging.WARNING, logger="tg_bot.publisher"), \
             patch.object(TelegramPublisher, "_write_album_photo_temp", side_effect=_fake_write_photo):
            msg_id = await publisher.publish_article(art)

        assert msg_id == 99100
        mock_bot.send_media_group.assert_awaited_once()
        mock_bot.send_photo.assert_awaited_once()
        assert any("Media group publish failed" in rec.message for rec in caplog.records)
        assert len(created_photo_temps) == 2
        for p in created_photo_temps:
            assert not p.exists(), f"Fallback leaked temp album file: {p}"

    @pytest.mark.asyncio
    async def test_send_media_group_failure_on_mixed_album_falls_back_to_single_video(self, tmp_path):
        img_bytes = b"\xff\xd8\xff\xe0" + b"J" * 200
        album_vid = tmp_path / "album_vid.mp4"
        album_vid.write_bytes(b"MP4DATA" * 40)
        fallback_vid = tmp_path / "fallback_single_vid.mp4"
        fallback_vid.write_bytes(b"MP4DATA" * 40)

        mock_bot = AsyncMock()
        mock_bot.send_media_group = AsyncMock(side_effect=BadRequest("GROUP_SEND_FAILED"))
        mock_bot.send_video = AsyncMock(return_value=MagicMock(message_id=99200))
        mock_bot.send_photo = AsyncMock()

        publisher = TelegramPublisher()
        publisher._channel_id = "@KurdishGlobalNews"
        publisher._bot = mock_bot
        publisher._image_handler = MagicMock()
        publisher._image_handler.download_image = AsyncMock(return_value=img_bytes)

        art = Article(
            original_url="https://t.me/clashreport/701",
            canonical_url="https://t.me/clashreport/701",
            original_title="Naval forces conduct missile defense drill in Mediterranean",
            translated_title="هێزە دەریاییەکان مانۆڕی بەرگریی مووشەکییان ئەنجامدا",
            translated_summary="کەشتییە جەنگییەکان سیستەمی بەرگریی ئاسمانییان لە ڕۆژهەڵاتی دەریای ناوەڕاست تاقی کردەوە.",
            source_name="Clash Report",
            category="military_conflict",
            region="middle_east",
            importance_score=8.8,
            video_url="https://cdn4.telesco.pe/file/mix_v1.mp4",
            media_group=[
                {"type": "photo", "url": "https://example.com/mix_p1.jpg"},
                {"type": "video", "url": "https://cdn4.telesco.pe/file/mix_v1.mp4"},
            ],
        )

        with patch(
            "tg_bot.publisher.download_and_brand_video",
            new=AsyncMock(side_effect=[str(album_vid), str(fallback_vid)]),
        ):
            msg_id = await publisher.publish_article(art)

        assert msg_id == 99200
        mock_bot.send_media_group.assert_awaited_once()
        mock_bot.send_video.assert_awaited_once()
        mock_bot.send_photo.assert_not_awaited()
        assert not album_vid.exists()
        assert not fallback_vid.exists()


def test_in_batch_cluster_dedup_preserves_media_group_from_duplicate():
    now_iso = _utc_now().isoformat()
    text_only = Article(
        id=1,
        original_url="https://t.me/AjaNews/8101",
        canonical_url="https://t.me/AjaNews/8101",
        original_title="Erbil airport air defense intercepts armed drone attack tonight",
        original_summary="Security forces confirmed air defense systems intercepted armed drones over Erbil airport.",
        source_name="Al Jazeera",
        publication_date=now_iso,
    )
    album_dup = Article(
        id=2,
        original_url="https://t.me/clashreport/8102",
        canonical_url="https://t.me/clashreport/8102",
        original_title="Photos from Erbil airport after air defense intercepts armed drone attack",
        original_summary="Multiple photos show smoke rising near Erbil airport after drone interception.",
        source_name="Clash Report",
        publication_date=now_iso,
        media_group=[
            {"type": "photo", "url": "telethon://clashreport/8102"},
            {"type": "photo", "url": "telethon://clashreport/8103"},
            {"type": "photo", "url": "telethon://clashreport/8104"},
        ],
    )

    winners, dropped = deduplicate_in_batch_clusters([text_only, album_dup])
    assert len(winners) == 1
    assert len(dropped) == 1
    assert len(winners[0].media_group) == 3
