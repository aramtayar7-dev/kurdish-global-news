"""
Unit tests (zero network) for:
  1. Album photos sent via `send_media_group` receive the top-right circular KGN logo
     overlay and clean up all temporary files in `finally:` (with safe fallback on error).
  2. Deduplication (`deduplicate_in_batch_clusters` and `ArticlePipeline`) NEVER copies
     `video_url` or `media_group` from a dropped duplicate onto another article.
  3. Telethon `grouped_id=None` messages are never grouped together and each article gets
     its own fresh `media_group` list.
  4. `TG_MAX_VIDEO_MB = 48` and 48–100 MB Telethon HD videos (e.g., TRT World) are
     compressed via `ffmpeg -crf 28 -preset ultrafast` down below 48 MB instead of skipped.
"""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from PIL import Image
import pytest

import config
from core.importance_ranker import RelevanceEvaluation
from core.pipeline import ArticlePipeline
from monitoring.health import HealthMonitor
from monitoring.metrics import Metrics
from processing.deduplicator import SemanticDeduplicator, deduplicate_in_batch_clusters
from processing.image_processor import stamp_kgn_logo_on_photo
from processing.video_processor import (
    MAX_TELEGRAM_VIDEO_BYTES,
    build_ffmpeg_compress_ultrafast_command,
    download_and_brand_video,
)
from sources.telethon_client import parse_telethon_channel_messages
from storage.database import Database
from storage.models import Article
from tg_bot.publisher import TelegramPublisher


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _make_solid_jpeg_bytes(width: int = 800, height: int = 600, color: tuple[int, int, int] = (20, 90, 200)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _make_fake_tg_msg(
    msg_id: int,
    text: str,
    *,
    has_photo: bool = False,
    video_size: int = 0,
    grouped_id=None,
):
    video = SimpleNamespace(size=video_size) if video_size > 0 else None
    photo = SimpleNamespace(id=msg_id) if has_photo else None
    return SimpleNamespace(
        id=msg_id,
        date=_utc_now(),
        message=text,
        raw_text=text,
        text=text,
        video=video,
        video_note=None,
        photo=photo,
        document=None,
        file=SimpleNamespace(size=video_size) if video_size > 0 else None,
        gif=False,
        sticker=False,
        grouped_id=grouped_id,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 1. Album Photo Top-Right KGN Logo Stamping + Temp Cleanup + Safe Fallback
# ═══════════════════════════════════════════════════════════════════════════
class TestAlbumPhotoKGNLogoStamping:
    def test_stamp_kgn_logo_modifies_top_right_corner_and_leaves_bottom_left_intact(self, tmp_path):
        src_img = tmp_path / "sample_album_photo.jpg"
        src_img.write_bytes(_make_solid_jpeg_bytes(800, 600, (15, 70, 185)))

        stamped_path, was_stamped = stamp_kgn_logo_on_photo(src_img)
        try:
            assert was_stamped is True
            assert stamped_path != src_img
            assert stamped_path.exists()

            with Image.open(src_img) as orig, Image.open(stamped_path) as out:
                assert out.size == orig.size == (800, 600)
                orig_rgb = orig.convert("RGB")
                out_rgb = out.convert("RGB")

                # Top-right logo bounding box (margin ~ 800 * 0.035 = 28px, size ~ 66px)
                tr_diff = 0
                for y in range(28, 100):
                    for x in range(700, 775):
                        r1, g1, b1 = orig_rgb.getpixel((x, y))
                        r2, g2, b2 = out_rgb.getpixel((x, y))
                        if abs(r1 - r2) + abs(g1 - g2) + abs(b1 - b2) > 25:
                            tr_diff += 1
                assert tr_diff > 200, "Expected visible circular KGN logo pixels in top-right corner"

                # Bottom-left untouched solid blue
                bl_diff = 0
                for y in range(500, 580):
                    for x in range(20, 100):
                        r1, g1, b1 = orig_rgb.getpixel((x, y))
                        r2, g2, b2 = out_rgb.getpixel((x, y))
                        if abs(r1 - r2) + abs(g1 - g2) + abs(b1 - b2) > 25:
                            bl_diff += 1
                assert bl_diff == 0
        finally:
            stamped_path.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_send_media_group_stamps_all_album_photos_and_cleans_all_temp_files(self, tmp_path):
        publisher = TelegramPublisher()
        mock_bot = MagicMock()
        captured_photo_bytes: list[bytes] = []

        async def _fake_send_media_group(**kwargs):
            for item in kwargs["media"]:
                media_obj = getattr(item, "media", None)
                raw_content = getattr(media_obj, "input_file_content", None)
                if isinstance(raw_content, (bytes, bytearray)):
                    captured_photo_bytes.append(bytes(raw_content))
                elif media_obj is not None and hasattr(media_obj, "read"):
                    pos = media_obj.tell()
                    media_obj.seek(0)
                    captured_photo_bytes.append(media_obj.read())
                    media_obj.seek(pos)
            return [SimpleNamespace(message_id=98101), SimpleNamespace(message_id=98102)]

        mock_bot.send_media_group = AsyncMock(side_effect=_fake_send_media_group)
        publisher._bot = mock_bot
        publisher._channel_id = "@KurdishGlobalNews"

        raw_img_bytes = _make_solid_jpeg_bytes(800, 600, (10, 60, 175))
        raw_p1 = tmp_path / "dl_photo_1.jpg"
        raw_p2 = tmp_path / "dl_photo_2.jpg"
        raw_p1.write_bytes(raw_img_bytes)
        raw_p2.write_bytes(raw_img_bytes)

        stamped_paths: list[Path] = []
        real_stamp = stamp_kgn_logo_on_photo

        def _spy_stamp(input_path, **kwargs):
            out_p, ok = real_stamp(input_path, **kwargs)
            if ok:
                stamped_paths.append(out_p)
            return out_p, ok

        art = Article(
            original_title="Erbil summit photos released",
            translated_title="وێنەکانی کۆبوونەوەی لووتکەی هەولێر بڵاوکرانەوە",
            translated_summary="بەرپرسانی باڵا لە هەولێر تاوتوێی دۆخی ئەمنی و هاوکارییە ناوچەییەکانیان کرد.",
            source_name="Clash Report",
            category="kurdistan",
            original_url="https://t.me/clashreport/98101",
            media_group=[
                {"type": "photo", "url": "telethon://clashreport/98101"},
                {"type": "photo", "url": "telethon://clashreport/98102"},
            ],
        )

        with patch(
            "sources.telethon_client.download_telethon_media_group_to_temp",
            new=AsyncMock(
                return_value=(
                    [
                        {"type": "photo", "url": "telethon://clashreport/98101", "path": raw_p1},
                        {"type": "photo", "url": "telethon://clashreport/98102", "path": raw_p2},
                    ],
                    "",
                )
            ),
        ), patch("processing.image_processor.stamp_kgn_logo_on_photo", side_effect=_spy_stamp):
            msg_id = await publisher.publish_article(art)

        assert msg_id == 98101
        mock_bot.send_media_group.assert_awaited_once()
        assert len(stamped_paths) == 2
        assert len(captured_photo_bytes) == 2

        # Every uploaded photo differs from raw unbranded image in top-right corner
        orig_img = Image.open(BytesIO(raw_img_bytes)).convert("RGB")
        for uploaded in captured_photo_bytes:
            up_img = Image.open(BytesIO(uploaded)).convert("RGB")
            diff_pixels = sum(
                1
                for y in range(28, 100)
                for x in range(700, 775)
                if sum(abs(a - b) for a, b in zip(orig_img.getpixel((x, y)), up_img.getpixel((x, y)))) > 25
            )
            assert diff_pixels > 200

        # ALL temporary files (raw downloaded + stamped watermarked outputs) MUST be cleaned up
        assert not raw_p1.exists()
        assert not raw_p2.exists()
        for sp in stamped_paths:
            assert not sp.exists()

    @pytest.mark.asyncio
    async def test_album_photo_logo_overlay_failure_logs_warning_and_falls_back_to_original(
        self, tmp_path, caplog
    ):
        publisher = TelegramPublisher()
        mock_bot = MagicMock()
        mock_bot.send_media_group = AsyncMock(
            return_value=[SimpleNamespace(message_id=98201), SimpleNamespace(message_id=98202)]
        )
        publisher._bot = mock_bot
        publisher._channel_id = "@KurdishGlobalNews"

        raw_p1 = tmp_path / "orig_1.jpg"
        raw_p2 = tmp_path / "orig_2.jpg"
        raw_p1.write_bytes(_make_solid_jpeg_bytes(400, 300))
        raw_p2.write_bytes(_make_solid_jpeg_bytes(400, 300))

        art = Article(
            original_title="Border security patrol photos",
            translated_title="وێنەی گەڕانەکانی هێزە ئەمنییەکان لە ناوچەی سنووری",
            translated_summary="هێزە ئەمنییەکان ئۆپەراسیۆنی کۆنترۆڵکردنی سنوورەکانیان چڕ کردەوە.",
            source_name="Clash Report",
            category="military_conflict",
            original_url="https://t.me/clashreport/98201",
            media_group=[
                {"type": "photo", "url": "telethon://clashreport/98201"},
                {"type": "photo", "url": "telethon://clashreport/98202"},
            ],
        )

        with caplog.at_level(logging.WARNING), patch(
            "sources.telethon_client.download_telethon_media_group_to_temp",
            new=AsyncMock(
                return_value=(
                    [
                        {"type": "photo", "url": "telethon://clashreport/98201", "path": raw_p1},
                        {"type": "photo", "url": "telethon://clashreport/98202", "path": raw_p2},
                    ],
                    "",
                )
            ),
        ), patch(
            "tg_bot.publisher.stamp_kgn_logo_on_photo_async",
            new=AsyncMock(side_effect=RuntimeError("simulated Pillow failure")),
        ):
            msg_id = await publisher.publish_article(art)

        # Album is still published using original photos instead of dropping them
        assert msg_id == 98201
        mock_bot.send_media_group.assert_awaited_once()
        assert len(mock_bot.send_media_group.call_args.kwargs["media"]) == 2
        assert any("Album photo logo overlay failed" in rec.message for rec in caplog.records)
        assert not raw_p1.exists()
        assert not raw_p2.exists()


# ═══════════════════════════════════════════════════════════════════════════
# 2. Zero Cross-Article Media Contamination During Deduplication
# ═══════════════════════════════════════════════════════════════════════════
class TestNoCrossArticleMediaContamination:
    def test_in_batch_dedup_never_copies_video_or_media_group_from_dropped_duplicate(self):
        now_iso = _utc_now().isoformat()
        # Simulate two articles clustered together where winner has its OWN video_url only
        # and dropped duplicate has a DIFFERENT media_group album (e.g., X tweet screenshots).
        trt_winner = Article(
            id=201,
            original_url="https://t.me/trtworld/5001",
            canonical_url="https://t.me/trtworld/5001",
            original_title="Zaporizhzhia drone strike survivor report from eastern Ukraine",
            original_summary="TRT World correspondent reports from Zaporizhzhia following an overnight drone strike.",
            source_name="TRT World",
            publication_date=now_iso,
            video_url="telethon://trtworld/5001",
            media_group=[],
            event_key="zaporizhzhia_drone_strike",
        )
        other_dup = Article(
            id=202,
            original_url="https://t.me/otherchannel/9002",
            canonical_url="https://t.me/otherchannel/9002",
            original_title="Zaporizhzhia drone strike footage and tweet screenshots",
            original_summary="Short caption about Zaporizhzhia strike.",
            source_name="Other OSINT",
            publication_date=now_iso,
            video_url="telethon://otherchannel/9002",
            media_group=[
                {"type": "video", "url": "telethon://otherchannel/9002"},
                {"type": "photo", "url": "telethon://otherchannel/9003"},
            ],
            event_key="zaporizhzhia_drone_strike",
        )

        winners, dropped = deduplicate_in_batch_clusters([trt_winner, other_dup])
        assert len(winners) == 1
        assert len(dropped) == 1
        # Winner must be TRT World with ONLY its own original video_url and EMPTY media_group!
        assert winners[0].id == 201
        assert winners[0].video_url == "telethon://trtworld/5001"
        assert winners[0].media_group == []

    @pytest.mark.asyncio
    async def test_pipeline_pass2_dedup_never_transplants_video_or_album_onto_different_article(
        self, tmp_path
    ):
        db = Database(db_path=str(tmp_path / "no_contamination.db"))
        await db.connect()
        try:
            now_iso = _utc_now().isoformat()
            trt_post = Article(
                original_url="https://t.me/trtworld/61001",
                canonical_url="https://t.me/trtworld/61001",
                original_title="Zaporizhzhia drone strike damages residential buildings in southern Ukraine",
                original_summary=(
                    "Local emergency services in Zaporizhzhia responded after overnight drone strikes "
                    "damaged residential districts and injured civilians."
                ),
                source_name="Al Jazeera",  # Tier-1 so it evaluates first
                category="military_conflict",
                publication_date=now_iso,
                video_url=None,
                media_group=[],
            )
            serbia_album_post = Article(
                original_url="https://t.me/ddgeopolitics/61002",
                canonical_url="https://t.me/ddgeopolitics/61002",
                original_title="Serbia congress speech and social media reaction screenshots",
                original_summary=(
                    "Footage from Serbia congress alongside screenshots discussing European conflict."
                ),
                source_name="DD Geopolitics",
                category="military_conflict",
                publication_date=now_iso,
                video_url="telethon://ddgeopolitics/61002",
                media_group=[
                    {"type": "video", "url": "telethon://ddgeopolitics/61002"},
                    {"type": "photo", "url": "telethon://ddgeopolitics/61003"},
                ],
            )
            trt_post.id = await db.insert_article(trt_post)
            serbia_album_post.id = await db.insert_article(serbia_album_post)

            pipeline = ArticlePipeline(db, TelegramPublisher(), HealthMonitor(), Metrics())
            pipeline._semantic_dedup = SemanticDeduplicator(db, api_key="", base_backoff=0.0)
            pipeline.set_cycle_published_history([])
            pipeline.set_cycle_corroboration_pool([trt_post, serbia_album_post])

            # Even if Gemini accidentally collides their event_key, media MUST NEVER be transplanted!
            async def _colliding_eval(cands, batch_size=12):
                return [
                    RelevanceEvaluation(
                        score=9,
                        is_breaking=False,
                        category="military_conflict",
                        reason="Conflict report",
                        passed=True,
                        event_key="europe_conflict_collision_key",
                        event_entities=["ukraine", "drone", "europe"],
                    )
                    for _ in cands
                ]

            with patch.object(pipeline._ranker, "evaluate_batch_relevance", side_effect=_colliding_eval):
                eligible, _ = await pipeline.evaluate_batch_candidates([trt_post, serbia_album_post])

            assert len(eligible) == 1
            assert eligible[0].id == trt_post.id
            assert eligible[0].video_url is None
            assert eligible[0].media_group == []
        finally:
            await db.close()


# ═══════════════════════════════════════════════════════════════════════════
# 3. Telethon `grouped_id=None` Never Grouped + Fresh `media_group` Per Article
# ═══════════════════════════════════════════════════════════════════════════
class TestTelethonGroupedIdIsolation:
    def test_grouped_id_none_and_zero_messages_are_never_merged_and_have_isolated_lists(self):
        mb = 1024 * 1024
        msgs = [
            _make_fake_tg_msg(
                701,
                "TRT World correspondent reports from Zaporizhzhia after drone strike hits residential block.",
                video_size=18 * mb,
                grouped_id=None,
            ),
            _make_fake_tg_msg(
                702,
                "Serbia parliamentary session debates regional security pact with European delegations.",
                has_photo=True,
                grouped_id=None,
            ),
            _make_fake_tg_msg(
                703,
                "Pentagon confirms new air defense missile shipment heading to allied regional bases.",
                has_photo=True,
                grouped_id=0,
            ),
            # Separate real album with explicit grouped_id
            _make_fake_tg_msg(
                704,
                "Joint naval exercise photographs released by defense ministry headquarters today.",
                has_photo=True,
                grouped_id=555001,
            ),
            _make_fake_tg_msg(705, "", has_photo=True, grouped_id=555001),
        ]

        ch_cfg = {"username": "trtworld", "name": "TRT World", "region_hint": "global"}
        articles = parse_telethon_channel_messages(msgs, ch_cfg, max_age_hours=24.0)

        # 3 ungrouped singletons + 1 genuine album = 4 distinct articles
        assert len(articles) == 4
        by_url = {a.url: a for a in articles}

        assert by_url["https://t.me/trtworld/701"].video_url == "telethon://trtworld/701"
        assert by_url["https://t.me/trtworld/701"].media_group == []
        assert by_url["https://t.me/trtworld/702"].video_url is None
        assert by_url["https://t.me/trtworld/702"].media_group == []
        assert by_url["https://t.me/trtworld/703"].video_url is None
        assert by_url["https://t.me/trtworld/703"].media_group == []
        assert len(by_url["https://t.me/trtworld/704"].media_group) == 2

        # Verify distinct list instances (mutating one article's media_group never mutates another)
        assert by_url["https://t.me/trtworld/701"].media_group is not by_url["https://t.me/trtworld/702"].media_group
        by_url["https://t.me/trtworld/701"].media_group.append({"type": "photo", "url": "x"})
        assert by_url["https://t.me/trtworld/702"].media_group == []


# ═══════════════════════════════════════════════════════════════════════════
# 4. TG_MAX_VIDEO_MB = 48 & 48-100 MB HD Video Compression (`-crf 28 -preset ultrafast`)
# ═══════════════════════════════════════════════════════════════════════════
class TestTelethonVideoCompression48To100MB:
    def test_compress_command_uses_crf_28_and_preset_ultrafast(self):
        cmd = build_ffmpeg_compress_ultrafast_command("in.mp4", "out.mp4", ffmpeg_bin="/usr/bin/ffmpeg")
        assert "-crf" in cmd and cmd[cmd.index("-crf") + 1] == "28"
        assert "-preset" in cmd and cmd[cmd.index("-preset") + 1] == "ultrafast"
        assert "setsar=1" in " ".join(cmd)

    @pytest.mark.asyncio
    async def test_download_and_brand_compresses_60mb_telethon_video_below_48mb(self, monkeypatch, tmp_path):
        assert config.TG_MAX_VIDEO_MB == 48
        assert config.TG_COMPRESSIBLE_VIDEO_MAX_MB == 100
        monkeypatch.setattr(config, "BRAND_VIDEO_WATERMARK", False)

        # Simulate a 60 MB raw downloaded Telethon video (using sparse/mocked size > 48 MB)
        raw_60mb = tmp_path / "trt_60mb_raw.mp4"
        raw_60mb.write_bytes(b"\x00" * 1024)
        compressed_20mb = tmp_path / "trt_20mb_compressed.mp4"

        ffmpeg_calls: list[list[str]] = []

        async def _fake_ffmpeg(*cmd, **kwargs):
            ffmpeg_calls.append(list(cmd))
            out_file = Path(cmd[-1])
            out_file.write_bytes(b"compressed_mp4_payload_under_48mb")
            proc = MagicMock()
            proc.returncode = 0
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc

        orig_stat = Path.stat

        def _fake_stat(self, *args, **kwargs):
            res = orig_stat(self, *args, **kwargs)
            if self == raw_60mb:
                # Report 60 MB (> 48 MB TG_MAX_VIDEO_MB, <= 100 MB compressible cap)
                return SimpleNamespace(st_size=60 * 1024 * 1024, st_mode=res.st_mode)
            return res

        with patch(
            "sources.telethon_client.download_telethon_video_to_temp",
            new=AsyncMock(return_value=(raw_60mb, "")),
        ), patch("processing.video_processor.shutil.which", return_value="/usr/bin/ffmpeg"), patch(
            "processing.video_processor._create_temp_path", return_value=compressed_20mb
        ), patch(
            "processing.video_processor.asyncio.create_subprocess_exec", side_effect=_fake_ffmpeg
        ), patch.object(Path, "stat", _fake_stat):
            result_path = await download_and_brand_video("telethon://trtworld/701")

        try:
            assert result_path is not None
            assert Path(result_path) == compressed_20mb
            assert compressed_20mb.exists()
            assert compressed_20mb.stat().st_size <= MAX_TELEGRAM_VIDEO_BYTES
            assert not raw_60mb.exists()  # Original 60 MB raw temp file cleaned up
            assert len(ffmpeg_calls) == 1
            assert "-crf" in ffmpeg_calls[0] and "28" in ffmpeg_calls[0]
            assert "-preset" in ffmpeg_calls[0] and "ultrafast" in ffmpeg_calls[0]
        finally:
            compressed_20mb.unlink(missing_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# 5. Single-Photo Telethon Posts -> Real Photo on Branded Card (No Stock Fallback)
# ═══════════════════════════════════════════════════════════════════════════
class TestTelethonSinglePhotoCardResolution:
    def test_single_photo_and_webpage_photo_set_lazy_telethon_image_url(self):
        # 1. Direct single photo (like Kurdistan24)
        k24_photo_msg = _make_fake_tg_msg(
            44001,
            "سەرۆکی حکوومەتی هەرێمی کوردستان لە هەولێر پێشوازی لە شاندێکی باڵای ئەمنی کرد.",
            has_photo=True,
            grouped_id=None,
        )
        # 2. Webpage preview photo when no direct msg.photo
        wp_msg = _make_fake_tg_msg(
            44002,
            "وەزارەتی دەرەوە لە ڕاگەیەندراوێکدا هەڵوێستی خۆی لەبارەی گرژییە ناوچەییەکان خستە ڕوو.",
            has_photo=False,
            grouped_id=None,
        )
        wp_msg.web_preview = SimpleNamespace(photo=SimpleNamespace(id=99001))

        # 3. Text-only message (no photo, no webpage photo)
        text_only_msg = _make_fake_tg_msg(
            44003,
            "پەرلەمان کۆبوونەوەی نائاسایی خۆی بۆ تاوتوێکردنی دۆخی ئاسایش ئەنجام دەدات.",
            has_photo=False,
            grouped_id=None,
        )

        # 4. Multi-photo album (should use media_group, NOT single image_url)
        alb_1 = _make_fake_tg_msg(
            44004,
            "وێنەکانی کۆبوونەوەی لووتکەی ئەمنی لە هەولێر بڵاوکرانەوە و وردەکارییەکان ئاشکرا کران.",
            has_photo=True,
            grouped_id=880099,
        )
        alb_2 = _make_fake_tg_msg(44005, "", has_photo=True, grouped_id=880099)

        ch_cfg = {"username": "Kurdistan24Official", "name": "Kurdistan24", "region_hint": "kurdistan"}
        articles = parse_telethon_channel_messages(
            [k24_photo_msg, wp_msg, text_only_msg, alb_1, alb_2],
            ch_cfg,
            max_age_hours=24.0,
        )
        by_url = {a.url: a for a in articles}

        assert by_url["https://t.me/Kurdistan24Official/44001"].image_url == "telethon://Kurdistan24Official/44001"
        assert by_url["https://t.me/Kurdistan24Official/44001"].media_group == []
        assert by_url["https://t.me/Kurdistan24Official/44002"].image_url == "telethon://Kurdistan24Official/44002"
        assert by_url["https://t.me/Kurdistan24Official/44003"].image_url is None
        assert by_url["https://t.me/Kurdistan24Official/44004"].image_url is None
        assert len(by_url["https://t.me/Kurdistan24Official/44004"].media_group) == 2

    @pytest.mark.asyncio
    async def test_publisher_resolves_telethon_single_photo_lazily_for_branded_card_and_cleans_temp(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(config, "TG_API_ID", 123456)
        monkeypatch.setattr(config, "TG_API_HASH", "deadbeefhash")
        monkeypatch.setattr(config, "TG_SESSION_STRING", "valid_session_string")

        real_photo_bytes = _make_solid_jpeg_bytes(1024, 680, (180, 45, 30))
        created_photo_temps: list[Path] = []

        def _fake_photo_temp() -> Path:
            p = tmp_path / f"kgn_telethon_photo_{len(created_photo_temps)}.jpg"
            p.touch()
            created_photo_temps.append(p)
            return p

        async def _fake_download_media(target, file=None):
            Path(file).write_bytes(real_photo_bytes)
            return file

        fake_msg = _make_fake_tg_msg(44001, "Kurdistan24 news photo", has_photo=True)
        fake_client = MagicMock()
        fake_client.connect = AsyncMock()
        fake_client.disconnect = AsyncMock()
        fake_client.is_user_authorized = AsyncMock(return_value=True)
        fake_client.get_messages = AsyncMock(return_value=fake_msg)
        fake_client.download_media = AsyncMock(side_effect=_fake_download_media)

        publisher = TelegramPublisher()
        mock_bot = MagicMock()
        mock_bot.send_photo = AsyncMock(return_value=SimpleNamespace(message_id=99401))
        publisher._bot = mock_bot
        publisher._channel_id = "@KurdishGlobalNews"

        captured_card_bytes: list[bytes | None] = []
        fake_card = tmp_path / "rendered_k24_card.jpg"

        async def _fake_generate_card(art, image_bytes=None, is_breaking=False):
            captured_card_bytes.append(image_bytes)
            fake_card.write_bytes(_make_solid_jpeg_bytes(1280, 720, (25, 25, 25)))
            return fake_card

        publisher._card_generator = MagicMock()
        publisher._card_generator.generate_card_file = AsyncMock(side_effect=_fake_generate_card)

        art = Article(
            original_title="KRG security meeting held in Erbil",
            translated_title="کۆبوونەوەی باڵای ئەمنی لە هەولێر بەڕێوەچوو",
            translated_summary="بەرپرسانی هەرێمی کوردستان تاوتوێی دۆخی ئاسایشی ناوچەکە و هەماهەنگیی سنوورەکانیان کرد.",
            source_name="Kurdistan24",
            category="kurdistan",
            original_url="https://t.me/Kurdistan24Official/44001",
            image_url="telethon://Kurdistan24Official/44001",
        )

        with patch("sources.telethon_client._build_telethon_client", return_value=fake_client), patch(
            "sources.telethon_client._create_telethon_temp_photo", side_effect=_fake_photo_temp
        ):
            msg_id = await publisher.publish_article(art)

        assert msg_id == 99401
        fake_client.get_messages.assert_awaited_once_with("Kurdistan24Official", ids=44001)
        fake_client.download_media.assert_awaited_once()
        fake_client.disconnect.assert_awaited_once()
        # Real downloaded photo bytes were passed to card generator (NOT None / stock fallback!)
        assert captured_card_bytes == [real_photo_bytes]
        mock_bot.send_photo.assert_awaited_once()
        # Temp photo file & temp card file MUST both be cleaned up
        assert len(created_photo_temps) == 1 and not created_photo_temps[0].exists()
        assert not fake_card.exists()

    @pytest.mark.asyncio
    async def test_telethon_single_photo_failure_logs_warning_and_falls_back_to_stock_card(
        self, monkeypatch, tmp_path, caplog
    ):
        monkeypatch.setattr(config, "TG_API_ID", 123456)
        monkeypatch.setattr(config, "TG_API_HASH", "deadbeefhash")
        monkeypatch.setattr(config, "TG_SESSION_STRING", "valid_session_string")

        fake_client = MagicMock()
        fake_client.connect = AsyncMock()
        fake_client.disconnect = AsyncMock()
        fake_client.is_user_authorized = AsyncMock(return_value=True)
        fake_client.get_messages = AsyncMock(return_value=None)  # Message deleted / not found

        publisher = TelegramPublisher()
        mock_bot = MagicMock()
        mock_bot.send_photo = AsyncMock(return_value=SimpleNamespace(message_id=99402))
        publisher._bot = mock_bot
        publisher._channel_id = "@KurdishGlobalNews"

        captured_card_bytes: list[bytes | None] = []
        fake_card = tmp_path / "fallback_stock_card.jpg"

        async def _fake_generate_card(art, image_bytes=None, is_breaking=False):
            captured_card_bytes.append(image_bytes)
            fake_card.write_bytes(_make_solid_jpeg_bytes(1280, 720, (30, 30, 30)))
            return fake_card

        publisher._card_generator = MagicMock()
        publisher._card_generator.generate_card_file = AsyncMock(side_effect=_fake_generate_card)

        art = Article(
            original_title="Deleted photo post fallback test",
            translated_title="کۆبوونەوەی وەزیرانی دەرەوە لە بەغدا دەستی پێ کرد",
            translated_summary="بەرپرسان تاوتوێی هاوکاریی ئەمنی و دیپلۆماسیی ناوچەکەیان کرد.",
            source_name="Kurdistan24",
            category="politics_world",
            original_url="https://t.me/Kurdistan24Official/44999",
            image_url="telethon://Kurdistan24Official/44999",
        )

        with caplog.at_level(logging.WARNING), patch(
            "sources.telethon_client._build_telethon_client", return_value=fake_client
        ):
            msg_id = await publisher.publish_article(art)

        assert msg_id == 99402
        assert captured_card_bytes == [None]  # Clean fallback to Smart Background
        assert any("Telethon single-photo download failed" in rec.message for rec in caplog.records)
        assert not fake_card.exists()

