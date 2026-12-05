"""
Unit tests for the hardened 3-tier async X (Twitter) video extractor:
  - URL normalization (x.com, twitter.com, mobile.twitter.com, fxtwitter.com, vxtwitter.com, t.co)
  - Strategy 1 (yt-dlp via Python API in asyncio.to_thread with cookies/proxy & format selector)
  - Strategy 2 (FxTwitter -> VxTwitter JSON API fallback via httpx)
  - Strategy 3 (X Syndication API variant selection: highest bitrate video/mp4 under 45 MB)
  - Media validation via ffprobe, oversized compression (< 48 MB), and temp file cleanup
  - Graceful degradation on photo/GIF or total failure (thumbnail attachment + card fallback)
"""

from __future__ import annotations

from pathlib import Path
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from processing.video_processor import (
    download_and_brand_video,
    get_last_video_fallback_info,
)
from processing.x_video_extractor import (
    TELEGRAM_MAX_VIDEO_BYTES,
    YTDLP_FORMAT_SELECTOR,
    ParsedTweetURL,
    VideoProbeResult,
    XVideoExtractionResult,
    XVideoExtractor,
    _select_best_mp4_variant,
    is_x_status_or_short_url,
    normalize_x_status_url,
    parse_x_status_url,
    validate_and_comply_telegram_video,
)
from storage.models import Article
from tg_bot.publisher import TelegramPublisher


# ═══════════════════════════════════════════════════════════════════
# 1. URL Normalization & t.co Redirect Resolution
# ═══════════════════════════════════════════════════════════════════


class TestXUrlNormalization:
    @pytest.mark.parametrize(
        "raw_url,exp_user,exp_id,exp_canonical",
        [
            (
                "https://x.com/CENTCOM/status/1901234567890123456?s=20&t=abc",
                "CENTCOM",
                "1901234567890123456",
                "https://x.com/CENTCOM/status/1901234567890123456",
            ),
            (
                "https://twitter.com/RudawEnglish/status/1901234567890123457",
                "RudawEnglish",
                "1901234567890123457",
                "https://x.com/RudawEnglish/status/1901234567890123457",
            ),
            (
                "https://mobile.twitter.com/kurdistan24tv/statuses/1901234567890123458",
                "kurdistan24tv",
                "1901234567890123458",
                "https://x.com/kurdistan24tv/status/1901234567890123458",
            ),
            (
                "https://fxtwitter.com/ClashReport/status/1901234567890123459/video/1",
                "ClashReport",
                "1901234567890123459",
                "https://x.com/ClashReport/status/1901234567890123459",
            ),
            (
                "https://vxtwitter.com/Liveuamap/status/1901234567890123460",
                "Liveuamap",
                "1901234567890123460",
                "https://x.com/Liveuamap/status/1901234567890123460",
            ),
            (
                "https://x.com/i/web/status/1901234567890123461",
                "i",
                "1901234567890123461",
                "https://x.com/i/status/1901234567890123461",
            ),
        ],
    )
    def test_parse_x_status_url_variants(self, raw_url, exp_user, exp_id, exp_canonical):
        assert is_x_status_or_short_url(raw_url) is True
        parsed = parse_x_status_url(raw_url)
        assert parsed == ParsedTweetURL(
            username=exp_user, tweet_id=exp_id, canonical_url=exp_canonical
        )

    def test_non_x_urls_rejected(self):
        assert parse_x_status_url("https://reuters.com/world/123") is None
        assert is_x_status_or_short_url("https://video.twimg.com/ext_tw_video/1/pu/vid/720x1280/a.mp4") is False
        assert is_x_status_or_short_url("https://t.co/AbCdEf123") is True

    @pytest.mark.asyncio
    async def test_normalize_resolves_tco_redirect_and_blocks_private_ssrf(self):
        def _handler(request: httpx.Request) -> httpx.Response:
            if str(request.url) == "https://t.co/goodlink":
                return httpx.Response(
                    301,
                    headers={"location": "https://mobile.twitter.com/CENTCOM/status/1999888777666"},
                )
            if str(request.url) == "https://t.co/badssrf":
                return httpx.Response(302, headers={"location": "http://127.0.0.1/internal"})
            return httpx.Response(404)

        transport = httpx.MockTransport(_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            ok = await normalize_x_status_url("https://t.co/goodlink", client=client)
            assert ok == ParsedTweetURL(
                username="CENTCOM",
                tweet_id="1999888777666",
                canonical_url="https://x.com/CENTCOM/status/1999888777666",
            )
            blocked = await normalize_x_status_url("https://t.co/badssrf", client=client)
            assert blocked is None


# ═══════════════════════════════════════════════════════════════════
# 2. 3-Tier Extraction Fallback Chain
# ═══════════════════════════════════════════════════════════════════


class TestThreeTierExtraction:
    @pytest.mark.asyncio
    async def test_strategy_1_ytdlp_primary_success_with_cookies_and_proxy(self, tmp_path, monkeypatch):
        cookies = tmp_path / "x_cookies.txt"
        cookies.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")

        captured_opts: dict = {}

        fake_ytdlp = types.ModuleType("yt_dlp")

        class _FakeYoutubeDL:
            def __init__(self, opts):
                captured_opts.update(opts)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download=True):
                assert url == "https://x.com/CENTCOM/status/1900000000001"
                out_dir = Path(captured_opts["outtmpl"]).parent
                mp4 = out_dir / "1900000000001.mp4"
                mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"v" * 2048)
                return {
                    "id": "1900000000001",
                    "ext": "mp4",
                    "url": "https://video.twimg.com/ext_tw_video/1/vid.mp4",
                    "thumbnail": "https://pbs.twimg.com/ext_tw_video_thumb/1/img/thumb.jpg",
                }

            def prepare_filename(self, info):
                out_dir = Path(captured_opts["outtmpl"]).parent
                return str(out_dir / f"{info['id']}.{info['ext']}")

        fake_ytdlp.YoutubeDL = _FakeYoutubeDL
        monkeypatch.setitem(sys.modules, "yt_dlp", fake_ytdlp)

        extractor = XVideoExtractor(
            cookies_path=str(cookies),
            proxy_url="http://proxy.example.com:8080",
            timeout_sec=15.0,
        )

        good_probe = VideoProbeResult(
            valid=True, width=1280, height=720, duration=14.2, file_size_bytes=2064, codec_name="h264"
        )
        with patch(
            "processing.x_video_extractor.probe_video_file",
            new=AsyncMock(return_value=good_probe),
        ):
            res = await extractor.extract_video("https://twitter.com/CENTCOM/status/1900000000001")

        try:
            assert res.success is True
            assert res.strategy == "yt-dlp"
            assert res.local_video_path is not None and res.local_video_path.exists()
            assert res.width == 1280 and res.height == 720
            assert captured_opts["format"] == YTDLP_FORMAT_SELECTOR
            assert captured_opts["cookiefile"] == str(cookies)
            assert captured_opts["proxy"] == "http://proxy.example.com:8080"
        finally:
            if res.local_video_path:
                res.local_video_path.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_strategy_2_fxtwitter_to_vxtwitter_fallback_when_ytdlp_fails(self):
        def _handler(request: httpx.Request) -> httpx.Response:
            u = str(request.url)
            if "api.fxtwitter.com" in u:
                return httpx.Response(429, text="Rate limited")
            if "api.vxtwitter.com" in u:
                return httpx.Response(
                    200,
                    json={
                        "media_extended": [
                            {
                                "type": "video",
                                "url": "https://video.twimg.com/ext_tw_video/2/pu/vid/720x1280/clip.mp4",
                                "thumbnail_url": "https://pbs.twimg.com/media/thumb2.jpg",
                            }
                        ]
                    },
                )
            if "video.twimg.com" in u:
                return httpx.Response(200, content=b"\x00\x00\x00\x18ftypmp42" + b"x" * 1024)
            return httpx.Response(404)

        transport = httpx.MockTransport(_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            extractor = XVideoExtractor(http_client=client, timeout_sec=15.0)
            good_probe = VideoProbeResult(
                valid=True, width=720, height=1280, duration=9.5, file_size_bytes=1040, codec_name="h264"
            )
            with patch.object(
                extractor,
                "_strategy_ytdlp",
                new=AsyncMock(
                    return_value=XVideoExtractionResult(
                        success=False, strategy="yt-dlp", failure_reason="yt_dlp_rate_limited"
                    )
                ),
            ), patch(
                "processing.x_video_extractor.probe_video_file",
                new=AsyncMock(return_value=good_probe),
            ):
                res = await extractor.extract_video("https://x.com/RudawEnglish/status/1900000000002")

        try:
            assert res.success is True
            assert res.strategy == "vxtwitter"
            assert res.thumbnail_url == "https://pbs.twimg.com/media/thumb2.jpg"
            assert res.local_video_path is not None and res.local_video_path.exists()
        finally:
            if res.local_video_path:
                res.local_video_path.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_strategy_3_syndication_picks_highest_bitrate_mp4_under_45mb(self):
        # 200-second video:
        #   - 2,500,000 bps -> ~62.5 MB (> 45 MB cap -> MUST skip!)
        #   - 1,400,000 bps -> ~35.0 MB (<= 45 MB cap -> MUST pick!)
        #   -   600,000 bps -> ~15.0 MB (lower bitrate)
        variants = [
            {"content_type": "application/x-mpegURL", "url": "https://video.twimg.com/pl.m3u8"},
            {"content_type": "video/mp4", "bitrate": 2_500_000, "url": "https://video.twimg.com/1080p_huge.mp4"},
            {"content_type": "video/mp4", "bitrate": 1_400_000, "url": "https://video.twimg.com/720p_best.mp4"},
            {"content_type": "video/mp4", "bitrate": 600_000, "url": "https://video.twimg.com/360p_low.mp4"},
        ]
        chosen = _select_best_mp4_variant(variants, duration_ms=200_000)
        assert chosen == "https://video.twimg.com/720p_best.mp4"

        def _handler(request: httpx.Request) -> httpx.Response:
            u = str(request.url)
            if "api.fxtwitter.com" in u or "api.vxtwitter.com" in u:
                return httpx.Response(503, text="Upstream error")
            if "cdn.syndication.twimg.com/tweet-result" in u:
                return httpx.Response(
                    200,
                    json={
                        "mediaDetails": [
                            {
                                "type": "video",
                                "media_url_https": "https://pbs.twimg.com/media/synd_thumb.jpg",
                                "video_info": {
                                    "duration_millis": 200_000,
                                    "variants": variants,
                                },
                            }
                        ]
                    },
                )
            if "720p_best.mp4" in u:
                return httpx.Response(200, content=b"\x00\x00\x00\x18ftypmp42" + b"z" * 1024)
            return httpx.Response(404)

        transport = httpx.MockTransport(_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            extractor = XVideoExtractor(http_client=client, timeout_sec=15.0)
            good_probe = VideoProbeResult(
                valid=True, width=1280, height=720, duration=200.0, file_size_bytes=1040, codec_name="h264"
            )
            with patch.object(
                extractor,
                "_strategy_ytdlp",
                new=AsyncMock(
                    return_value=XVideoExtractionResult(
                        success=False, strategy="yt-dlp", failure_reason="yt_dlp_error"
                    )
                ),
            ), patch(
                "processing.x_video_extractor.probe_video_file",
                new=AsyncMock(return_value=good_probe),
            ):
                res = await extractor.extract_video("https://x.com/ClashReport/status/1900000000003")

        try:
            assert res.success is True
            assert res.strategy == "syndication"
            assert res.direct_video_url == "https://video.twimg.com/720p_best.mp4"
            assert res.thumbnail_url == "https://pbs.twimg.com/media/synd_thumb.jpg"
        finally:
            if res.local_video_path:
                res.local_video_path.unlink(missing_ok=True)


# ═══════════════════════════════════════════════════════════════════
# 3. Media Validation, Oversized Compression & Graceful Degradation
# ═══════════════════════════════════════════════════════════════════


class TestValidationCompressionAndDegradation:
    @pytest.mark.asyncio
    async def test_oversized_video_triggers_compression_and_cleans_up_original(self, tmp_path):
        big_file = tmp_path / "raw_big.mp4"
        big_file.write_bytes(b"0" * 1024)
        comp_file = tmp_path / "compressed_ok.mp4"
        comp_file.write_bytes(b"1" * 512)

        oversized_probe = VideoProbeResult(
            valid=True,
            width=1920,
            height=1080,
            duration=60.0,
            file_size_bytes=TELEGRAM_MAX_VIDEO_BYTES + 5_000_000,
            codec_name="h264",
        )
        ok_probe = VideoProbeResult(
            valid=True,
            width=1280,
            height=720,
            duration=60.0,
            file_size_bytes=20 * 1024 * 1024,
            codec_name="h264",
        )

        with patch(
            "processing.x_video_extractor.probe_video_file",
            new=AsyncMock(side_effect=[oversized_probe, ok_probe]),
        ), patch(
            "processing.x_video_extractor.compress_video_for_telegram",
            new=AsyncMock(return_value=comp_file),
        ) as mock_comp:
            out_path, probe = await validate_and_comply_telegram_video(big_file)

        assert out_path == comp_file
        assert probe.valid is True
        assert not big_file.exists()  # original oversized temp file cleaned up
        mock_comp.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_corrupted_zero_duration_video_rejected_and_cleaned_up(self, tmp_path):
        bad_file = tmp_path / "corrupt.mp4"
        bad_file.write_bytes(b"not-a-valid-mp4")

        bad_probe = VideoProbeResult(
            valid=False, file_size_bytes=15, reason="zero_or_invalid_duration"
        )
        with patch(
            "processing.x_video_extractor.probe_video_file",
            new=AsyncMock(return_value=bad_probe),
        ):
            out_path, probe = await validate_and_comply_telegram_video(bad_file)

        assert out_path is None
        assert probe.valid is False
        assert probe.reason == "zero_or_invalid_duration"
        assert not bad_file.exists()

    @pytest.mark.asyncio
    async def test_photo_tweet_degrades_gracefully_with_thumbnail_and_publishes_card(self):
        def _handler(request: httpx.Request) -> httpx.Response:
            if "api.fxtwitter.com" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "tweet": {
                            "media": {
                                "photos": [
                                    {"url": "https://pbs.twimg.com/media/photo_only.jpg"}
                                ]
                            }
                        }
                    },
                )
            return httpx.Response(404)

        transport = httpx.MockTransport(_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            extractor = XVideoExtractor(http_client=client, timeout_sec=10.0)
            with patch.object(
                extractor,
                "_strategy_ytdlp",
                new=AsyncMock(
                    return_value=XVideoExtractionResult(
                        success=False, strategy="yt-dlp", failure_reason="no_video_formats"
                    )
                ),
            ):
                res = await extractor.extract_video("https://x.com/CENTCOM/status/1900000000004")

        assert res.success is False
        assert res.media_type == "photo"
        assert res.thumbnail_url == "https://pbs.twimg.com/media/photo_only.jpg"
        assert res.failure_reason == "tweet_is_photo"

        # Verify TelegramPublisher attaches thumbnail & falls back to card instead of dropping article
        publisher = TelegramPublisher()
        publisher._bot = AsyncMock()
        publisher._channel_id = "@KurdishGlobalNews"
        article = Article(
            original_title="CENTCOM statement on regional security",
            translated_title="سێنتکۆم ڕاگەیێندراوێکی لەبارەی ئاسایشی ناوچەکە بڵاوکردەوە",
            translated_summary="فەرماندەیی ناوەندیی ئەمریکا زانیاریی نوێی لەبارەی جموجۆڵەکان بڵاوکردەوە.",
            original_url="https://x.com/CENTCOM/status/1900000000004",
            canonical_url="https://x.com/CENTCOM/status/1900000000004",
            video_url="https://x.com/CENTCOM/status/1900000000004",
            image_url="",
            source_name="CENTCOM",
        )

        with patch("processing.video_processor.shutil.which", return_value="/usr/bin/ffmpeg"), \
             patch("processing.video_processor.extract_x_video", new=AsyncMock(return_value=res)), \
             patch.object(publisher, "_publish_with_card", new=AsyncMock(return_value=777)) as mock_card:
            msg_id = await publisher.publish_article(article)

        assert msg_id == 777
        assert article.image_url == "https://pbs.twimg.com/media/photo_only.jpg"
        mock_card.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_download_and_brand_video_routes_x_status_url_into_ffmpeg_pipeline(self, tmp_path):
        extracted_mp4 = tmp_path / "x_extracted.mp4"
        extracted_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"a" * 2048)

        x_ok = XVideoExtractionResult(
            success=True,
            local_video_path=extracted_mp4,
            direct_video_url="https://video.twimg.com/ext_tw_video/5/vid.mp4",
            thumbnail_url="https://pbs.twimg.com/media/thumb5.jpg",
            media_type="video",
            strategy="yt-dlp",
            duration_sec=10.0,
            width=1280,
            height=720,
            file_size_bytes=2064,
        )
        branded_out = tmp_path / "branded_out.mp4"

        recorded_cmd: list[str] = []

        async def fake_ffmpeg(*cmd, **_kwargs):
            recorded_cmd.extend(cmd)
            Path(cmd[-1]).write_bytes(b"BRANDED_X_VIDEO_DATA" * 100)
            proc = MagicMock()
            proc.returncode = 0
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc

        with patch("processing.video_processor.shutil.which", return_value="/usr/bin/ffmpeg"), \
             patch("processing.video_processor.extract_x_video", new=AsyncMock(return_value=x_ok)), \
             patch("processing.video_processor._create_temp_path", return_value=branded_out), \
             patch("processing.video_processor.asyncio.create_subprocess_exec", side_effect=fake_ffmpeg):
            result_path = await download_and_brand_video("https://x.com/CENTCOM/status/1900000000005")

        assert result_path == str(branded_out)
        assert branded_out.exists()
        assert not extracted_mp4.exists()  # raw extracted file cleaned up in finally!
        fc = recorded_cmd[recorded_cmd.index("-filter_complex") + 1]
        assert "setsar=1" in fc
        assert "yuv420p" in recorded_cmd
        assert "+faststart" in recorded_cmd
        branded_out.unlink(missing_ok=True)
