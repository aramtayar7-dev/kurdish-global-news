"""
Unit tests (no network calls) for fast perceptual media deduplication (64-bit dHash
for photos and FFmpeg video frames), 24h JSON persistence, pipeline pre-publish wiring,
and Sorani Lebanon / سازمان normalization polish.
"""

from __future__ import annotations

from datetime import datetime, timezone
import shutil
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from PIL import Image, ImageDraw
import pytest

import config
from config import ArticleStatus
from core.pipeline import ArticlePipeline
from monitoring.health import HealthMonitor
from monitoring.metrics import Metrics
from processing.media_dedup import (
    DEFAULT_HAMMING_THRESHOLD,
    MediaDeduplicator,
    compute_image_dhash,
    compute_video_dhashes,
    hamming_distance,
)
from processing.sorani_glossary import SoraniGlossary
from processing.sorani_linter import lint_sorani_text
from storage.database import Database
from storage.models import Article
from tg_bot.publisher import TelegramPublisher


def _make_rich_scene_image(width: int = 640, height: int = 420) -> Image.Image:
    """Create a synthetic multi-region photo-like image (sky, hills, buildings, sun)."""
    img = Image.new("RGB", (width, height), (30, 60, 120))
    draw = ImageDraw.Draw(img)
    # Sky gradient bands
    for y in range(0, height // 2):
        shade = int(40 + 140 * (y / (height / 2)))
        draw.line([(0, y), (width, y)], fill=(shade // 2, shade, min(255, shade + 60)))
    # Sun disc
    draw.ellipse((460, 40, 560, 140), fill=(250, 225, 110))
    # Horizon / terrain blocks
    draw.rectangle((0, height // 2, width, height), fill=(45, 70, 45))
    draw.polygon([(0, height // 2 + 40), (180, 130), (360, height // 2 + 40)], fill=(70, 55, 45))
    draw.polygon([(260, height // 2 + 50), (430, 160), (width, height // 2 + 50)], fill=(95, 75, 55))
    # Urban skyline silhouettes on left
    for i, bh in enumerate((95, 140, 70, 120, 85)):
        bx = 20 + i * 55
        draw.rectangle((bx, height - bh - 40, bx + 38, height - 40), fill=(20 + i * 15, 25, 35))
    return img


def _make_unrelated_image(width: int = 640, height: int = 420) -> Image.Image:
    """Create a structurally unrelated high-contrast geometric image."""
    img = Image.new("RGB", (width, height), (235, 235, 235))
    draw = ImageDraw.Draw(img)
    for row in range(6):
        for col in range(8):
            if (row + col) % 2 == 0:
                x0 = col * (width // 8)
                y0 = row * (height // 6)
                draw.rectangle((x0, y0, x0 + width // 8, y0 + height // 6), fill=(15, 15, 15))
    # Strong diagonal bright red stripe across center
    draw.line([(0, height), (width, 0)], fill=(220, 20, 20), width=42)
    return img


class TestPerceptualMediaDeduplication:
    def test_watermarked_duplicate_image_caught_within_hamming_threshold(self, tmp_path):
        store = tmp_path / "published_media_hashes.json"
        dedup = MediaDeduplicator(store_path=store, max_distance=DEFAULT_HAMMING_THRESHOLD)

        original = _make_rich_scene_image()
        orig_path = tmp_path / "orig.jpg"
        original.save(orig_path, format="JPEG", quality=92)

        # Stamp a semi-transparent text watermark right in the center (simulating e.g. `نایا`)
        watermarked = original.convert("RGBA")
        overlay = Image.new("RGBA", watermarked.size, (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        w, h = watermarked.size
        odraw.rectangle((w // 2 - 90, h // 2 - 28, w // 2 + 90, h // 2 + 28), fill=(255, 255, 255, 105))
        odraw.text((w // 2 - 36, h // 2 - 8), "NAYA NEWS", fill=(20, 20, 20, 175))
        watermarked_rgb = Image.alpha_composite(watermarked, overlay).convert("RGB")
        wm_path = tmp_path / "watermarked.jpg"
        watermarked_rgb.save(wm_path, format="JPEG", quality=80)

        h_orig = compute_image_dhash(orig_path)
        h_wm = compute_image_dhash(wm_path)
        assert len(h_orig) == 16
        assert len(h_wm) == 16
        dist = hamming_distance(h_orig, h_wm)
        assert dist <= DEFAULT_HAMMING_THRESHOLD, f"Expected distance <= 10, got {dist}"

        # Record original -> reload fresh instance from JSON file (simulating next 5-min GH Actions run)
        dedup.record_media(orig_path, source="ChannelA", article_id=101)
        assert store.exists()

        dedup_next_run = MediaDeduplicator(store_path=store, max_distance=DEFAULT_HAMMING_THRESHOLD)
        is_dup, match, _ = dedup_next_run.check_media(wm_path)
        assert is_dup is True
        assert match is not None
        assert match["distance"] <= DEFAULT_HAMMING_THRESHOLD
        assert match["source"] == "ChannelA"

    def test_unrelated_images_are_not_flagged_as_duplicates(self, tmp_path):
        store = tmp_path / "published_media_hashes.json"
        dedup = MediaDeduplicator(store_path=store, max_distance=DEFAULT_HAMMING_THRESHOLD)

        scene = _make_rich_scene_image()
        unrelated = _make_unrelated_image()
        h1 = compute_image_dhash(scene)
        h2 = compute_image_dhash(unrelated)
        assert hamming_distance(h1, h2) > DEFAULT_HAMMING_THRESHOLD

        dedup.record_media(scene, source="ChannelA", article_id=1)
        assert dedup.is_duplicate(unrelated) is False

    def test_blank_solid_frames_ignored_and_24h_ttl_expires(self, tmp_path):
        store = tmp_path / "published_media_hashes.json"
        dedup = MediaDeduplicator(store_path=store, ttl_hours=24.0)

        # Flat solid colors must never produce colliding hashes
        assert compute_image_dhash(Image.new("RGB", (320, 240), (0, 0, 0))) == ""
        assert compute_image_dhash(Image.new("RGB", (320, 240), (45, 95, 160))) == ""

        # Expired (>24h) hash is pruned automatically
        old_ts = time.time() - (25 * 3600)
        scene = _make_rich_scene_image()
        dedup.record_media(scene, source="OldChannel", now=old_ts)
        is_dup, _, _ = dedup.check_media(scene, now=time.time())
        assert is_dup is False

    def test_video_frame_dhash_catches_reencoded_duplicate(self, tmp_path):
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            pytest.skip("ffmpeg/ffprobe required for video dHash integration check")

        # Create a visually distinct synthetic source image and turn into 2 different encodings
        scene_a = _make_rich_scene_image(640, 360)
        img_a = tmp_path / "scene_a.png"
        scene_a.save(img_a)

        vid_a = tmp_path / "vid_a.mp4"
        vid_b = tmp_path / "vid_b_reencoded.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-loop", "1", "-t", "2",
                "-i", str(img_a), "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(vid_a),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(vid_a),
                "-c:v", "libx264", "-crf", "32", "-pix_fmt", "yuv420p", str(vid_b),
            ],
            check=True,
        )

        hashes_a = compute_video_dhashes(vid_a)
        assert 1 <= len(hashes_a) <= 3

        dedup = MediaDeduplicator(store_path=tmp_path / "video_hashes.json")
        dedup.record_hashes(hashes_a, kind="video", source="ChannelA")
        assert dedup.is_duplicate(vid_b) is True

    @pytest.mark.asyncio
    async def test_pipeline_skips_duplicate_media_and_records_after_publish(self, tmp_path, caplog):
        db = Database(db_path=str(tmp_path / "media_dedup_pipeline.db"))
        await db.connect()
        store = tmp_path / "published_media_hashes.json"
        try:
            scene = _make_rich_scene_image()
            img_path = tmp_path / "dup_photo.jpg"
            scene.save(img_path, format="JPEG", quality=90)

            now_iso = datetime.now(timezone.utc).isoformat()
            publisher = TelegramPublisher()
            mock_bot = MagicMock()
            mock_bot.send_photo = AsyncMock(return_value=SimpleNamespace(message_id=501))
            mock_bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=502))
            publisher._bot = mock_bot

            pipeline = ArticlePipeline(
                db=db,
                publisher=publisher,
                health=HealthMonitor(),
                metrics=Metrics(),
            )

            with patch.object(config, "MEDIA_HASH_STORE_PATH", str(store), create=True):
                # First article publishes and records hash
                art1 = Article(
                    original_url="https://reuters.com/world/middle-east/media-test-1",
                    canonical_url="https://reuters.com/world/middle-east/media-test-1",
                    original_title="Airstrike reported near base in southern Lebanon",
                    original_summary="Officials confirmed strikes near a military site.",
                    translated_title="هێرشی ئاسمانی لە نزیک بنکەیەک لە باشووری لوبنان ڕوویدا",
                    translated_summary="بەرپرسان هێرشە ئاسمانییەکانی نزیک بنکە سەربازییەکەیان لە باشووری لوبنان پشتڕاست کردەوە.",
                    source_name="Reuters",
                    category="military_conflict",
                    importance_score=8.5,
                    publication_date=now_iso,
                    discovered_at=now_iso,
                )
                art1.id = await db.insert_article(art1)
                art1._prepared_media_path = str(img_path)  # type: ignore[attr-defined]

                with patch.object(publisher, "publish_article", new_callable=AsyncMock, return_value=777) as mock_pub1:
                    ok1 = await pipeline._publish_immediately(art1)
                assert ok1 is True
                mock_pub1.assert_awaited_once()
                assert store.exists()

                # Second article from a different channel with the same media MUST be skipped before publish
                art2 = Article(
                    original_url="https://t.me/AjaNews/888111",
                    canonical_url="https://t.me/AjaNews/888111",
                    original_title="Different caption for the exact same footage",
                    original_summary="Another channel reposted identical media with a new caption.",
                    translated_title="گرتەی نوێی بۆردومانەکان لە ناوچەی سنووری بڵاوکرایەوە",
                    translated_summary="کەناڵێکی دیکە هەمان وێنەی دووبارەی بۆردومانەکەی بە سەردێرێکی جیاواز بڵاوکردەوە.",
                    source_name="Al Jazeera",
                    category="military_conflict",
                    importance_score=8.5,
                    publication_date=now_iso,
                    discovered_at=now_iso,
                )
                art2.id = await db.insert_article(art2)
                art2._prepared_media_path = str(img_path)  # type: ignore[attr-defined]

                with patch.object(publisher, "publish_article", new_callable=AsyncMock) as mock_pub2:
                    with caplog.at_level("INFO"):
                        ok2 = await pipeline._publish_immediately(art2)
                assert ok2 is False
                mock_pub2.assert_not_called()
                assert "SKIPPED [Duplicate Video/Image Media]" in caplog.text
        finally:
            await db.close()


class TestSoraniLebanonAndSazmanPolish:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("سازمان بەڕێوەبردنی قەیرانی لبنان", "دەزگای بەڕێوەبردنی قەیرانی لوبنان"),
            ("پێکدادان لە جەبەل لوعنان ڕوویدا", "پێکدادان لە جەبەل لوبنان ڕوویدا"),
            ("وەزارەتی دەرەوەی لبنانی ڕایگەیاند", "وەزارەتی دەرەوەی لوبنانی ڕایگەیاند"),
        ],
    )
    def test_normalizes_sazman_lubnan_and_jabal_lunan(self, raw: str, expected: str):
        fixed, _ = lint_sorani_text(raw)
        assert fixed == expected
        assert SoraniGlossary().enforce(raw) == expected
