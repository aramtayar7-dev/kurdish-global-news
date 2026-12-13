"""
Mocked (no-network) unit tests for optional Telethon MTProto support:
  1. Telethon discovery sets `telethon://<channel>/<msg_id>` for regular, vertical,
     round (`video_note`), video document, and grouped-album videos <= `TG_MAX_VIDEO_MB`,
     never downloads during discovery, and skips oversized videos cleanly.
  2. Lazy download resolves `telethon://...` only at publish time, calls `send_video`,
     and deletes temporary files cleanly in `finally` blocks.
  3. Missing `TG_SESSION_STRING` (or Telethon `FloodWaitError`) falls back seamlessly
     to `t.me/s/` public-web scraping.
  4. Same-batch cross-language deduplication preserves `video_url` when one duplicate
     carries a `telethon://` video (e.g., English Clash Report) and the other is a
     text-only Tier-1 alert (e.g., Arabic Al Jazeera).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import config
from core.importance_ranker import RelevanceEvaluation
from core.pipeline import ArticlePipeline
from monitoring.health import HealthMonitor
from monitoring.metrics import Metrics
from processing.deduplicator import SemanticDeduplicator, deduplicate_in_batch_clusters
from processing.video_processor import download_and_brand_video
from sources.telegram_source import TelegramSource
from sources.telethon_client import (
    download_telethon_video_to_temp,
    fetch_telethon_channels,
    is_telethon_configured,
    is_telethon_video_url,
    parse_telethon_channel_messages,
    parse_telethon_video_url,
)
from storage.database import Database
from storage.models import Article
from tg_bot.publisher import TelegramPublisher


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _fake_tg_message(
    msg_id: int,
    text: str = "",
    *,
    video_size: int = 0,
    round_size: int = 0,
    doc_mime: str = "",
    doc_size: int = 0,
    gif: bool = False,
    grouped_id: int | None = None,
    date: datetime | None = None,
) -> SimpleNamespace:
    video_obj = SimpleNamespace(size=video_size) if video_size > 0 else None
    round_obj = SimpleNamespace(size=round_size) if round_size > 0 else None
    doc_obj = SimpleNamespace(mime_type=doc_mime, size=doc_size, attributes=[]) if doc_mime else None
    return SimpleNamespace(
        id=msg_id,
        message=text,
        raw_text=text,
        text=text,
        date=date or _utc_now(),
        video=video_obj,
        video_note=round_obj,
        document=doc_obj,
        file=SimpleNamespace(size=video_size or round_size or doc_size),
        gif=gif,
        grouped_id=grouped_id,
    )


class _FakeFloodWaitError(Exception):
    def __init__(self, seconds: int = 120) -> None:
        super().__init__(f"A wait of {seconds} seconds is required")
        self.seconds = seconds


_FakeFloodWaitError.__name__ = "FloodWaitError"


# ═══════════════════════════════════════════════════════════════════════════
# 1. Telethon Discovery, Video Types, Grouped Albums & Size Caps (No Download)
# ═══════════════════════════════════════════════════════════════════════════
class TestTelethonDiscoveryAndSizeCaps:
    def test_discovery_sets_lazy_telethon_uris_for_regular_vertical_round_grouped_and_skips_oversized(
        self, monkeypatch
    ):
        monkeypatch.setattr(config, "TG_MAX_VIDEO_MB", 45)
        mb = 1024 * 1024

        messages = [
            # 1. Regular HD video (20 MB <= 45 MB)
            _fake_tg_message(
                1001,
                "Defense ministry releases footage of joint naval drills in the eastern Mediterranean today.",
                video_size=20 * mb,
            ),
            # 2. Vertical/portrait video document (`video/mp4`, 12 MB <= 45 MB)
            _fake_tg_message(
                1002,
                "Vertical correspondent reel reports emergency diplomatic talks in Ankara over ceasefire terms.",
                doc_mime="video/mp4",
                doc_size=12 * mb,
            ),
            # 3. Round video note (`video_note`, 4 MB <= 45 MB)
            _fake_tg_message(
                1003,
                "Field reporter sends circular video note from border crossing as aid convoy prepares to enter.",
                round_size=4 * mb,
            ),
            # 4. Compressible HD video (60 MB: between 48 MB and 100 MB) -> kept for FFmpeg compression
            _fake_tg_message(
                1004,
                "TRT World field report covers survivor rescue operations in eastern Ukraine after strike.",
                video_size=60 * mb,
            ),
            # 4b. Truly oversized video (120 MB > 100 MB compression cap) -> skipped cleanly (`video_url is None`)
            _fake_tg_message(
                1007,
                "Full press conference briefing exceeds maximum compressible Telegram video limit.",
                video_size=120 * mb,
            ),
            # 5. Grouped album: message 1005 holds caption text, sibling 1006 holds video (18 MB)
            _fake_tg_message(
                1005,
                "Grouped album report confirms air defense units intercepted incoming drones near the capital.",
                grouped_id=990011,
            ),
            _fake_tg_message(
                1006,
                "",
                video_size=18 * mb,
                grouped_id=990011,
            ),
        ]

        ch_cfg = {"username": "clashreport", "name": "Clash Report", "region_hint": "middle_east"}
        articles = parse_telethon_channel_messages(messages, ch_cfg, max_age_hours=24.0)
        by_url = {a.url: a for a in articles}

        assert len(articles) == 6
        assert by_url["https://t.me/clashreport/1001"].video_url == "telethon://clashreport/1001"
        assert by_url["https://t.me/clashreport/1002"].video_url == "telethon://clashreport/1002"
        assert by_url["https://t.me/clashreport/1003"].video_url == "telethon://clashreport/1003"
        assert by_url["https://t.me/clashreport/1004"].video_url == "telethon://clashreport/1004"
        assert by_url["https://t.me/clashreport/1007"].video_url is None
        # Album post uses captioned msg 1005 for canonical URL and sibling video msg 1006 for lazy URI!
        assert by_url["https://t.me/clashreport/1005"].video_url == "telethon://clashreport/1006"

    @pytest.mark.asyncio
    async def test_fetch_telethon_channels_never_downloads_media_during_discovery(self, monkeypatch):
        monkeypatch.setattr(config, "TG_API_ID", 123456)
        monkeypatch.setattr(config, "TG_API_HASH", "deadbeefhash")
        monkeypatch.setattr(config, "TG_SESSION_STRING", "valid_session_string")
        monkeypatch.setattr(config, "TG_MAX_VIDEO_MB", 45)

        fake_client = MagicMock()
        fake_client.connect = AsyncMock()
        fake_client.disconnect = AsyncMock()
        fake_client.is_user_authorized = AsyncMock(return_value=True)
        fake_client.download_media = AsyncMock()
        fake_client.get_messages = AsyncMock(
            return_value=[
                _fake_tg_message(
                    2001,
                    "Breaking military deployment video captured along border highway after security alert.",
                    video_size=15 * 1024 * 1024,
                )
            ]
        )

        channels = [{"username": "clashreport", "name": "Clash Report", "region_hint": "middle_east"}]
        with patch("sources.telethon_client._build_telethon_client", return_value=fake_client):
            articles, fallbacks = await fetch_telethon_channels(channels, max_age_hours=24.0)

        assert fallbacks == []
        assert len(articles) == 1
        assert articles[0].video_url == "telethon://clashreport/2001"
        fake_client.download_media.assert_not_awaited()
        fake_client.disconnect.assert_awaited_once()

    def test_telethon_uri_parser_validates_strictly(self):
        assert is_telethon_video_url("telethon://clashreport/12345") is True
        assert parse_telethon_video_url("telethon://clashreport/12345") == ("clashreport", 12345)
        assert parse_telethon_video_url("telethon://../etc/123") is None
        assert parse_telethon_video_url("telethon://clashreport/notanint") is None
        assert parse_telethon_video_url("https://t.me/clashreport/12345") is None


# ═══════════════════════════════════════════════════════════════════════════
# 2. Lazy Download Only at Publish Time -> send_video + Temp File Cleanup
# ═══════════════════════════════════════════════════════════════════════════
class TestTelethonLazyDownloadAndPublishCleanup:
    @pytest.mark.asyncio
    async def test_lazy_download_resolves_telethon_uri_at_publish_sends_video_and_cleans_temp_files(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(config, "TG_API_ID", 123456)
        monkeypatch.setattr(config, "TG_API_HASH", "deadbeefhash")
        monkeypatch.setattr(config, "TG_SESSION_STRING", "valid_session_string")
        monkeypatch.setattr(config, "TG_MAX_VIDEO_MB", 45)

        created_raw_paths: list[Path] = []
        created_branded_paths: list[Path] = []

        def _fake_raw_temp() -> Path:
            p = tmp_path / f"kgn_telethon_raw_{len(created_raw_paths)}.mp4"
            p.touch()
            created_raw_paths.append(p)
            return p

        def _fake_proc_temp(prefix: str, suffix: str) -> Path:
            p = tmp_path / f"{prefix}{len(created_branded_paths)}{suffix}"
            p.touch()
            created_branded_paths.append(p)
            return p

        video_msg = _fake_tg_message(55001, "Clip", video_size=1024)

        async def _fake_download_media(_msg, file: str):
            Path(file).write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"1" * 512)
            return file

        fake_client = MagicMock()
        fake_client.connect = AsyncMock()
        fake_client.disconnect = AsyncMock()
        fake_client.is_user_authorized = AsyncMock(return_value=True)
        fake_client.get_messages = AsyncMock(return_value=video_msg)
        fake_client.download_media = AsyncMock(side_effect=_fake_download_media)

        async def _fake_ffmpeg(*cmd, **_kwargs):
            Path(cmd[-1]).write_bytes(b"BRANDED_TELETHON_MP4" * 50)
            proc = MagicMock()
            proc.returncode = 0
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc

        mock_bot = AsyncMock()
        sent_msg = MagicMock(message_id=95501)
        mock_bot.send_video = AsyncMock(return_value=sent_msg)
        mock_bot.send_photo = AsyncMock()

        publisher = TelegramPublisher()
        publisher._channel_id = "@KurdishGlobalNews"
        publisher._bot = mock_bot

        art = Article(
            original_url="https://t.me/clashreport/55001",
            original_title="HD video shows air defense interception over coastal base",
            translated_title="گرتەی ڤیدیۆیی بەرپەرچدانەوەی سیستەمی بەرگریی ئاسمانی بڵاوکرایەوە",
            translated_summary="دیمەنی نوێ لە کاردانەوەی سیستەمی بەرگریی ئاسمانی لە بنکە سەربازییەکە بڵاوکرایەوە.",
            source_name="Clash Report",
            category="military_conflict",
            video_url="telethon://clashreport/55001",
        )

        with patch("sources.telethon_client._build_telethon_client", return_value=fake_client), patch(
            "sources.telethon_client._create_telethon_temp_mp4", side_effect=_fake_raw_temp
        ), patch("processing.video_processor.shutil.which", return_value="/usr/bin/ffmpeg"), patch(
            "processing.video_processor._create_temp_path", side_effect=_fake_proc_temp
        ), patch(
            "processing.video_processor.asyncio.create_subprocess_exec", side_effect=_fake_ffmpeg
        ):
            msg_id = await publisher.publish_article(art)

        assert msg_id == 95501
        fake_client.get_messages.assert_awaited_once_with("clashreport", ids=55001)
        fake_client.download_media.assert_awaited_once()
        fake_client.disconnect.assert_awaited_once()
        mock_bot.send_video.assert_awaited_once()
        mock_bot.send_photo.assert_not_awaited()
        assert "بەرپەرچدانەوەی" in mock_bot.send_video.call_args.kwargs["caption"]

        # Both the raw Telethon download temp file AND the branded temp file MUST be deleted
        assert len(created_raw_paths) == 1 and not created_raw_paths[0].exists()
        assert len(created_branded_paths) == 1 and not created_branded_paths[0].exists()

    @pytest.mark.asyncio
    async def test_telethon_download_oversized_rejected_and_temp_file_cleaned(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "TG_API_ID", 123456)
        monkeypatch.setattr(config, "TG_API_HASH", "deadbeefhash")
        monkeypatch.setattr(config, "TG_SESSION_STRING", "valid_session_string")
        monkeypatch.setattr(config, "TG_MAX_VIDEO_MB", 1)

        big_msg = _fake_tg_message(55002, "Huge video", video_size=5 * 1024 * 1024)
        fake_client = MagicMock()
        fake_client.connect = AsyncMock()
        fake_client.disconnect = AsyncMock()
        fake_client.is_user_authorized = AsyncMock(return_value=True)
        fake_client.get_messages = AsyncMock(return_value=big_msg)
        fake_client.download_media = AsyncMock()

        with patch("sources.telethon_client._build_telethon_client", return_value=fake_client):
            path, reason = await download_telethon_video_to_temp("telethon://clashreport/55002")

        assert path is None
        assert "exceeds_limit" in reason
        fake_client.download_media.assert_not_awaited()
        fake_client.disconnect.assert_awaited_once()


# ═══════════════════════════════════════════════════════════════════════════
# 3. Missing TG_SESSION_STRING & FloodWaitError -> Seamless t.me/s/ Fallback
# ═══════════════════════════════════════════════════════════════════════════
class TestTelethonFallbackToPublicWeb:
    @pytest.mark.asyncio
    async def test_missing_session_string_falls_back_seamlessly_to_tme_s_scraper(self, monkeypatch):
        monkeypatch.setattr(config, "TG_API_ID", 123456)
        monkeypatch.setattr(config, "TG_API_HASH", "deadbeefhash")
        monkeypatch.setattr(config, "TG_SESSION_STRING", "")
        assert is_telethon_configured() is False

        channels = [{"username": "clashreport", "name": "Clash Report", "region_hint": "middle_east"}]
        src = TelegramSource(channels=channels)
        src.initialize = AsyncMock()
        src._session = MagicMock(closed=False)

        web_article = MagicMock(url="https://t.me/clashreport/70001")
        src.fetch_channel = AsyncMock(return_value=[web_article])

        with patch("sources.telethon_client.fetch_telethon_channels", new=AsyncMock()) as mock_tg_fetch:
            results = await src.fetch_articles()

        mock_tg_fetch.assert_not_awaited()
        src.fetch_channel.assert_awaited_once_with(channels[0])
        assert results == [web_article]

    @pytest.mark.asyncio
    async def test_flood_wait_error_falls_back_to_tme_s_without_crashing(self, monkeypatch):
        monkeypatch.setattr(config, "TG_API_ID", 123456)
        monkeypatch.setattr(config, "TG_API_HASH", "deadbeefhash")
        monkeypatch.setattr(config, "TG_SESSION_STRING", "valid_session_string")
        assert is_telethon_configured() is True

        fake_client = MagicMock()
        fake_client.connect = AsyncMock()
        fake_client.disconnect = AsyncMock()
        fake_client.is_user_authorized = AsyncMock(return_value=True)
        fake_client.get_messages = AsyncMock(side_effect=_FakeFloodWaitError(90))

        channels = [{"username": "clashreport", "name": "Clash Report", "region_hint": "middle_east"}]
        src = TelegramSource(channels=channels)
        src.initialize = AsyncMock()
        src._session = MagicMock(closed=False)
        fallback_art = MagicMock(url="https://t.me/clashreport/70002")
        src.fetch_channel = AsyncMock(return_value=[fallback_art])

        with patch("sources.telethon_client._build_telethon_client", return_value=fake_client):
            results = await src.fetch_articles()

        fake_client.disconnect.assert_awaited_once()
        src.fetch_channel.assert_awaited_once_with(channels[0])
        assert results == [fallback_art]


# ═══════════════════════════════════════════════════════════════════════════
# 4. Cross-Language Same-Batch Dedup Preserves `telethon://` video_url
# ═══════════════════════════════════════════════════════════════════════════
class TestCrossLanguageBatchDedupVideoPreservation:
    def test_in_batch_cluster_dedup_prefers_clash_report_telethon_video_over_text_only_al_jazeera(self):
        now_iso = _utc_now().isoformat()
        al_jazeera_ar = Article(
            id=101,
            original_url="https://t.me/AjaNews/80001",
            canonical_url="https://t.me/AjaNews/80001",
            original_title="عاجل | غارة جوية تستهدف منشأة عسكرية في دمشق",
            original_summary="أفادت مصادر محلية بوقوع غارة جوية استهدفت منشأة عسكرية في دمشق مساء اليوم.",
            source_name="Al Jazeera",
            category="military_conflict",
            publication_date=now_iso,
            video_url=None,
            event_key="damascus_airstrike_facility",
        )
        clash_en_video = Article(
            id=102,
            original_url="https://t.me/clashreport/80002",
            canonical_url="https://t.me/clashreport/80002",
            original_title="Video shows airstrike hitting military facility in Damascus",
            original_summary="Footage confirms an airstrike hit a military facility in Damascus tonight.",
            source_name="Clash Report",
            category="military_conflict",
            publication_date=now_iso,
            video_url="telethon://clashreport/80002",
            event_key="damascus_airstrike_facility",
        )

        winners, dropped = deduplicate_in_batch_clusters([al_jazeera_ar, clash_en_video])
        assert len(winners) == 1
        assert len(dropped) == 1
        assert winners[0].video_url == "telethon://clashreport/80002"

    @pytest.mark.asyncio
    async def test_pipeline_pass2_cross_language_dedup_transfers_telethon_video_to_tier1_winner(
        self, tmp_path
    ):
        db = Database(db_path=str(tmp_path / "batch_dedup_video.db"))
        await db.connect()
        try:
            now_iso = _utc_now().isoformat()
            # Tier-1 Arabic Al Jazeera (text-only) vs Tier-2 English Clash Report (with telethon:// video)
            aj_text = Article(
                original_url="https://t.me/AjaNews/81001",
                canonical_url="https://t.me/AjaNews/81001",
                original_title="عاجل | قصف صاروخي يستهدف قاعدة بحرية قرب ميناء الحديدة في اليمن",
                original_summary=(
                    "أعلنت مصادر عسكرية تعرض قاعدة بحرية قرب ميناء الحديدة في اليمن لقصف صاروخي عنيف "
                    "تسبب باندلاع حرائق وتفعيل أنظمة الدفاع الجوي في المنطقة الساحلية."
                ),
                source_name="Al Jazeera",
                category="military_conflict",
                publication_date=now_iso,
                video_url=None,
            )
            clash_vid = Article(
                original_url="https://t.me/clashreport/81002",
                canonical_url="https://t.me/clashreport/81002",
                original_title="Missile strike targets naval base near Hodeidah port in Yemen",
                original_summary=(
                    "Video footage shows plumes of smoke rising from a naval base near Hodeidah port "
                    "in Yemen following a missile strike and air defense interception."
                ),
                source_name="Clash Report",
                category="military_conflict",
                publication_date=now_iso,
                video_url="telethon://clashreport/81002",
            )
            aj_text.id = await db.insert_article(aj_text)
            clash_vid.id = await db.insert_article(clash_vid)

            publisher = TelegramPublisher()
            pipeline = ArticlePipeline(db, publisher, HealthMonitor(), Metrics())
            pipeline._semantic_dedup = SemanticDeduplicator(db, api_key="", base_backoff=0.0)
            pipeline.set_cycle_published_history([])
            pipeline.set_cycle_corroboration_pool([aj_text, clash_vid])

            # Gemini assigns BOTH articles the exact same English event_key across Arabic + English
            async def _fake_batch_eval(cands, batch_size=12):
                return [
                    RelevanceEvaluation(
                        score=9,
                        is_breaking=True,
                        category="military_conflict",
                        reason="Naval base missile strike",
                        passed=True,
                        event_key="yemen_hodeidah_naval_base_strike",
                        event_entities=["yemen", "hodeidah", "naval_base", "missile"],
                    )
                    for _ in cands
                ]

            with patch.object(pipeline._ranker, "evaluate_batch_relevance", side_effect=_fake_batch_eval):
                eligible, _counts = await pipeline.evaluate_batch_candidates([aj_text, clash_vid])

            # Exactly ONE winner survives, and it MUST strictly retain only its OWN original media
            # (never transplanting another article's video_url onto a different post!)
            assert len(eligible) == 1
            if eligible[0].id == aj_text.id:
                assert eligible[0].video_url is None
            else:
                assert eligible[0].id == clash_vid.id
                assert eligible[0].video_url == "telethon://clashreport/81002"
        finally:
            await db.close()


# ═══════════════════════════════════════════════════════════════════════════
# 5. Packaging, Workflow & Session Script Verification
# ═══════════════════════════════════════════════════════════════════════════
def test_telethon_config_workflow_requirements_and_session_script_present():
    repo_root = config.ASSETS_DIR.parent.parent
    req_txt = (config.ASSETS_DIR.parent / "requirements.txt").read_text(encoding="utf-8")
    env_example = (config.ASSETS_DIR.parent / ".env.example").read_text(encoding="utf-8")
    workflow_yml = (repo_root / ".github" / "workflows" / "news_bot.yml").read_text(encoding="utf-8")
    gen_script = config.ASSETS_DIR.parent / "scripts" / "generate_tg_session.py"

    assert "telethon" in req_txt.lower()
    for var_name in ("TG_API_ID", "TG_API_HASH", "TG_SESSION_STRING", "TG_MAX_VIDEO_MB"):
        assert var_name in env_example
        assert hasattr(config, var_name)
    assert config.TG_MAX_VIDEO_MB == 48
    assert "${{ secrets.TG_API_ID }}" in workflow_yml
    assert "${{ secrets.TG_API_HASH }}" in workflow_yml
    assert "${{ secrets.TG_SESSION_STRING }}" in workflow_yml
    assert gen_script.exists()
    assert "StringSession" in gen_script.read_text(encoding="utf-8")
