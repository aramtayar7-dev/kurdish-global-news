"""
Comprehensive no-network pytest suite for Tasks 1–5:
  1. Watermarked/corner-logo video is accepted (ALLOW_WATERMARKED_MEDIA=True, zero Pillow
     deprecation warnings) and sent via `send_video`; fallback to photo card ONLY on actual
     video download/upload error (logged at WARNING).
  2. `x_video` is never initialized or called during NewsEngine discovery.
  3. All 4 new OSINT Telegram channels (`Middle_East_Spectator`, `intelslava`,
     `DDGeopolitics`, `GeoPWatch`) are configured with no duplicates; 24h pacing keeps
     Search <= 5% and Telegram >= 95%.
  4. In-batch OSINT cluster dedup collapses 5-channel EN/AR/Sorani reports of the same
     strike into 1 post, picks the candidate with `video_url` over text-only duplicates,
     and logs winner + dropped IDs at INFO.
  5. Focused checks for: Telegram "Media is too big" INFO log, speaker-stub title fix
     ("Netanyahu:" -> full sentence), and generic-token false-positive guard ("سەرۆک").
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import warnings

from PIL import Image, ImageDraw
import pytest

import config
from config import ArticleStatus
from core.balancer import get_source_bucket, select_paced_batch
from core.engine import NewsEngine
from processing.deduplicator import (
    SemanticDeduplicator,
    deduplicate_in_batch_clusters,
    normalize_arabic_kurdish_text,
)
from processing.video_processor import download_and_brand_video
from processing.video_watermark_detector import (
    WatermarkReport,
    has_image_corner_watermark,
    inspect_frames_for_watermarks,
)
from sources.telegram_source import TelegramSource, _derive_headline_and_summary
from storage.database import Database
from storage.models import Article
from tg_bot.publisher import TelegramPublisher


def _recent_iso(minutes_ago: int = 5) -> str:
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).isoformat()


# ═══════════════════════════════════════════════════════════════════════════
# 1. Watermarked Video Accepted & Sent via send_video + Zero Pillow Warnings
# ═══════════════════════════════════════════════════════════════════════════
@pytest.mark.asyncio
async def test_watermarked_corner_logo_video_accepted_and_sent_via_send_video(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ALLOW_WATERMARKED_MEDIA", True)

    # Verify Pillow watermark detector emits ZERO DeprecationWarnings (uses get_flattened_data)
    frames = []
    for shift in (0, 20, 40):
        im = Image.new("RGB", (160, 90), color=(30 + shift, 50, 80))
        draw = ImageDraw.Draw(im)
        # Bright static corner logo in top-right across all 3 frames
        draw.rectangle((132, 2, 158, 14), fill=(255, 255, 255), outline=(0, 0, 0))
        frames.append(im)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        report = inspect_frames_for_watermarks(frames, text_hint="via @DDGeopolitics")
        has_img_wm, _ = has_image_corner_watermark(frames[0], text_hint="via @DDGeopolitics")

    pillow_deprecations = [w for w in caught if "getdata" in str(w.message).lower()]
    assert pillow_deprecations == []
    assert report.has_watermark is True
    assert has_img_wm is True

    # Watermarked video MUST NOT be rejected when ALLOW_WATERMARKED_MEDIA=True
    raw_mp4 = tmp_path / "raw_wm.mp4"
    raw_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    branded_mp4 = tmp_path / "branded_wm.mp4"
    branded_mp4.write_bytes(b"BRANDED_WATERMARKED_OK")

    class _FakeProc:
        returncode = 0

        async def communicate(self):
            return b"", b""

    with patch("processing.video_processor.shutil.which", return_value="ffmpeg"), \
         patch("processing.video_processor.resolve_logo_path", return_value=tmp_path / "logo.png"), \
         patch("processing.video_processor._download_video_to_temp", new=AsyncMock(return_value=raw_mp4)), \
         patch("processing.video_processor.detect_video_watermarks", new=AsyncMock(return_value=WatermarkReport(has_watermark=True, occupied_corners=["top_right"], has_third_party_repost_marker=True, reason="static_corner_logo:top_right"))), \
         patch("processing.video_processor._create_temp_path", return_value=branded_mp4), \
         patch("processing.video_processor._probe_video_display_dimensions", return_value=(1280, 720)), \
         patch("processing.video_processor.asyncio.create_subprocess_exec", new=AsyncMock(return_value=_FakeProc())):
        out_path = await download_and_brand_video(
            "https://cdn4.telesco.pe/file/wm_clip.mp4",
            is_official_media=False,
            text_hint="via @DDGeopolitics tiktok.com",
            check_watermarks=True,
        )

    assert out_path == str(branded_mp4)

    # Publisher sends it via send_video with Sorani caption (never falls back to send_photo)
    mock_bot = AsyncMock()
    mock_bot.send_video = AsyncMock(return_value=MagicMock(message_id=4455))
    mock_bot.send_photo = AsyncMock()

    pub = TelegramPublisher()
    pub._channel_id = "@KurdishGlobalNews"
    pub._bot = mock_bot

    art = Article(
        id=1,
        original_url="https://t.me/DDGeopolitics/7001",
        canonical_url="https://t.me/DDGeopolitics/7001",
        original_title="Airstrike reported near port depot",
        translated_title="هێرشێکی ئاسمانی کرایە سەر کۆگایەکی سەربازی لە بەندەرەکە",
        translated_summary="دیمەنەکان تەقینەوەیەک لە ناوچە سەربازییەکەدا پیشان دەدەن و هێزەکان لە ئامادەباشیدان.",
        source_name="DD Geopolitics",
        category="military_conflict",
        region="middle_east",
        video_url="https://cdn4.telesco.pe/file/wm_clip.mp4",
    )
    art._prepared_branded_video_path = str(branded_mp4)  # type: ignore[attr-defined]

    msg_id = await pub.publish_article(art)
    assert msg_id == 4455
    mock_bot.send_video.assert_awaited_once()
    mock_bot.send_photo.assert_not_awaited()


# ═══════════════════════════════════════════════════════════════════════════
# 2. x_video Is Never Initialized or Called During Engine Discovery
# ═══════════════════════════════════════════════════════════════════════════
@pytest.mark.asyncio
async def test_engine_discovery_never_initializes_or_calls_x_video(tmp_path):
    db = Database(str(tmp_path / "no_x_engine.db"))
    await db.connect()
    try:
        engine = NewsEngine()
        engine._db = db
        with patch("sources.telegram_source.TelegramSource.initialize", new=AsyncMock()), \
             patch("sources.rss_source.RSSSource.initialize", new=AsyncMock()), \
             patch("sources.kurdistan_source.KurdistanNewsSource.initialize", new=AsyncMock()), \
             patch("sources.official_sources.OfficialSourcesAdapter.initialize", new=AsyncMock()), \
             patch("sources.gdelt_source.GDELTSource.initialize", new=AsyncMock()), \
             patch("sources.duckduckgo_source.DuckDuckGoSource.initialize", new=AsyncMock()):
            await engine._init_sources()

        source_names = [s.name.lower() for s in engine._sources]
        source_types = [s.source_type.lower() for s in engine._sources]
        assert "x_video" not in source_names
        assert "x_video" not in source_types
        assert all("twitter" not in n and "nitter" not in n for n in source_names)
        assert "telegrampublicweb" in source_names
    finally:
        await db.close()


# ═══════════════════════════════════════════════════════════════════════════
# 3. Four New Telegram Channels (No Duplicates) + 95/5 Mix Simulation
# ═══════════════════════════════════════════════════════════════════════════
def test_four_new_telegram_channels_configured_once_and_95_5_mix_enforced(monkeypatch):
    monkeypatch.setattr(config, "ENABLE_SOURCE_DOMINANCE_CAP", False)

    # All 4 required channels present exactly once (case-insensitive URL uniqueness)
    norm_urls = [config._normalize_telegram_channel_url(ch) for ch in config.TELEGRAM_SOURCE_CHANNELS]
    assert len(norm_urls) == len(set(norm_urls)), "Duplicate Telegram channel URL detected"

    for expected_url in (
        "https://t.me/s/middle_east_spectator",
        "https://t.me/s/intelslava",
        "https://t.me/s/ddgeopolitics",
        "https://t.me/s/geopwatch",
    ):
        assert norm_urls.count(expected_url) == 1

    # Simulate 20 cycles over 24h (100 posts total) with abundant Telegram AND Search candidates
    total_pub = 0
    search_pub = 0
    tg_pub = 0
    for cycle in range(20):
        # Mix cycles: 16 cycles with plenty of Telegram (>=5) + 4 cycles with only 3 Telegram
        tg_count = 6 if cycle % 5 != 4 else 3
        tg_cands = [
            Article(
                id=cycle * 100 + i,
                original_url=f"https://t.me/Middle_East_Spectator/{cycle * 100 + i}",
                canonical_url=f"https://t.me/Middle_East_Spectator/{cycle * 100 + i}",
                original_title=f"Middle East military update {cycle}-{i}",
                original_summary="Regional military developments and border security coordination in Iraq and Syria.",
                source_name="Middle East Spectator",
                category="military_conflict",
                region="middle_east",
                importance_score=8.5,
                publication_date=_recent_iso(5),
            )
            for i in range(tg_count)
        ]
        search_cands = [
            Article(
                id=cycle * 100 + 50 + j,
                original_url=f"https://www.reuters.com/world/middle-east/story-{cycle}-{j}",
                canonical_url=f"https://www.reuters.com/world/middle-east/story-{cycle}-{j}",
                original_title=f"Reuters Middle East diplomatic summit {cycle}-{j}",
                original_summary="Middle East diplomatic talks and security agreements across regional capitals.",
                source_name="Reuters",
                category="politics_world",
                region="middle_east",
                importance_score=8.6,
                publication_date=_recent_iso(5),
            )
            for j in range(5)
        ]
        plan = select_paced_batch(
            tg_cands + search_cands,
            target_posts=5,
            total_posts_last_24h=total_pub,
            search_posts_last_24h=search_pub,
        )
        for art in plan.selected:
            total_pub += 1
            if get_source_bucket(art) == "search":
                search_pub += 1
            else:
                tg_pub += 1

    assert total_pub >= 80
    assert (search_pub / total_pub) <= config.SEARCH_MAX_SHARE + 1e-9
    assert (tg_pub / total_pub) >= config.TELEGRAM_TARGET_SHARE - 1e-9


# ═══════════════════════════════════════════════════════════════════════════
# 4. In-Batch Multi-Channel OSINT Cluster Dedup (Prefers video_url)
# ═══════════════════════════════════════════════════════════════════════════
def test_in_batch_osint_cluster_dedup_collapses_5_channels_and_picks_video(caplog):
    t0 = _recent_iso(10)
    t1 = _recent_iso(9)
    t2 = _recent_iso(8)

    # Same Erbil airport drone strike reported by 5 channels in EN, AR, and Sorani
    cands = [
        Article(
            id=11,
            original_url="https://t.me/Middle_East_Spectator/101",
            canonical_url="https://t.me/Middle_East_Spectator/101",
            original_title="⚡ BREAKING: Drone strike targets Erbil airport military base — via @Middle_East_Spectator",
            original_summary="Air defense intercepted a drone near Erbil airport. Source: local reports.",
            source_name="Middle East Spectator",
            publication_date=t0,
        ),
        Article(
            id=12,
            original_url="https://t.me/DDGeopolitics/202",
            canonical_url="https://t.me/DDGeopolitics/202",
            original_title="🔴 JUST IN: Erbil airport base hit by drone attack @DDGeopolitics",
            original_summary="Footage shows air defense engaging a drone near Erbil International Airport.",
            source_name="DD Geopolitics",
            video_url="https://cdn4.telesco.pe/file/erbil_drone.mp4",
            image_url="https://cdn4.telesco.pe/file/erbil_thumb.jpg",
            publication_date=t1,
        ),
        Article(
            id=13,
            original_url="https://t.me/GeoPWatch/303",
            canonical_url="https://t.me/GeoPWatch/303",
            original_title="URGENT: Drone targets Erbil international airport perimeter",
            original_summary="Explosions heard near Erbil airport as air defenses activate.",
            source_name="GeoPWatch",
            image_url="https://cdn4.telesco.pe/file/erbil_photo.jpg",
            publication_date=t1,
        ),
        Article(
            id=14,
            original_url="https://t.me/AjaNews/404",
            canonical_url="https://t.me/AjaNews/404",
            original_title="عاجل | هجوم بطائرة مسيرة يستهدف قاعدة في مطار أربيل",
            original_summary="الدفاعات الجوية تتصدى لطائرة مسيرة قرب مطار أربيل الدولي.",
            source_name="Al Jazeera",
            publication_date=t2,
        ),
        Article(
            id=15,
            original_url="https://t.me/Kurdistan24news/505",
            canonical_url="https://t.me/Kurdistan24news/505",
            original_title="بەپەلە | هێرشێکی درۆنی بۆ سەر فڕۆکەخانەی هەولێر تێکشکێندرا",
            original_summary="سیستەمی بەرگریی ئاسمانی لە فڕۆکەخانەی هەولێر درۆنێکی خستە خوارەوە.",
            source_name="Kurdistan24",
            publication_date=t2,
        ),
    ]

    with caplog.at_level(logging.INFO, logger="processing.deduplicator"):
        winners, dropped = deduplicate_in_batch_clusters(cands)

    assert len(winners) == 1
    assert len(dropped) == 4
    # Candidate #12 has `video_url`, so it MUST win over all 4 text/photo duplicates
    assert winners[0].id == 12
    assert winners[0].video_url == "https://cdn4.telesco.pe/file/erbil_drone.mp4"
    assert any("IN-BATCH DEDUP CLUSTER" in rec.message and "12" in rec.message for rec in caplog.records)


# ═══════════════════════════════════════════════════════════════════════════
# 5. Focused Checks: "Media is too big" INFO, Speaker Stub, Generic Token Guard
# ═══════════════════════════════════════════════════════════════════════════
def test_telegram_media_too_big_logs_single_info_with_channel_and_post_id(caplog):
    fresh_dt = _recent_iso(4)
    html = f"""
    <div class="tgme_widget_message" data-post="ClashReport/99887">
      <a class="tgme_widget_message_video_player not_supported" href="https://t.me/ClashReport/99887">
        <div class="message_media_not_supported_label">Media is too big</div>
      </a>
      <div class="tgme_widget_message_text">Long footage of military convoy moving across border highway in northern Syria.</div>
      <a class="tgme_widget_message_date" href="https://t.me/ClashReport/99887"><time datetime="{fresh_dt}">16:00</time></a>
    </div>
    """
    src = TelegramSource()
    with caplog.at_level(logging.INFO, logger="sources.telegram"):
        items = src.parse_channel_html(html, {"username": "ClashReport", "name": "Clash Report", "region_hint": "middle_east"})

    assert len(items) == 1
    assert items[0].video_url is None
    info_msgs = [r.message for r in caplog.records if r.levelno == logging.INFO and "Media is too big" in r.message]
    assert len(info_msgs) == 1
    assert "ClashReport" in info_msgs[0] and "99887" in info_msgs[0]


def test_speaker_stub_headline_never_returns_bare_name_colon():
    h1, _ = _derive_headline_and_summary("Netanyahu:\n\nIsrael will respond decisively to any missile strike.")
    assert h1 != "Netanyahu:"
    assert not h1.endswith(":")
    assert "Israel will respond decisively" in h1

    h2, _ = _derive_headline_and_summary("Zelensky:\nUkraine's air defense shot down 18 drones overnight.")
    assert h2 != "Zelensky:"
    assert "Ukraine's air defense" in h2


@pytest.mark.asyncio
async def test_generic_token_false_positive_guard_does_not_merge_unrelated_stories(tmp_path):
    db = Database(str(tmp_path / "fp_guard.db"))
    await db.connect()
    try:
        dedup = SemanticDeduplicator(db)
        now_iso = _recent_iso(10)

        # Two completely different stories that only share generic word "سەرۆک"
        art_a = Article(
            id=801,
            original_url="https://t.me/Kurdistan24news/801",
            canonical_url="https://t.me/Kurdistan24news/801",
            original_title="سەرۆک بڕیاری نۆژەنکردنەوەی بەنداوەکانی دەرکرد",
            translated_title="سەرۆک بڕیاری نۆژەنکردنەوەی بەنداوەکانی دەرکرد",
            translated_summary="لە کۆبوونەوەی ئەنجوومەندا بڕیاری تایبەت بە ئاو و کشتوکاڵ پەسەند کرا.",
            source_name="Kurdistan24",
            publication_date=now_iso,
        )
        art_b = Article(
            id=802,
            original_url="https://t.me/nrttvofficial/802",
            canonical_url="https://t.me/nrttvofficial/802",
            original_title="سەرۆک سەردانی بنکە سەربازییەکانی سنووری ڕۆژئاوای کرد",
            translated_title="سەرۆک سەردانی بنکە سەربازییەکانی سنووری ڕۆژئاوای کرد",
            translated_summary="لە میانەی گەشتێکی مەیدانیدا هێزە سنوورییەکان بەسەرکرانەوە.",
            source_name="NRT",
            publication_date=now_iso,
        )

        # In-batch cluster dedup must keep BOTH
        winners, dropped = deduplicate_in_batch_clusters([art_a, art_b])
        assert len(winners) == 2
        assert len(dropped) == 0

        # Post-translation Sorani dedup must also NOT merge them
        res = await dedup.check_post_translation_duplicate(
            art_b,
            recent_history=[
                {
                    "id": 801,
                    "source_name": "Kurdistan24",
                    "translated_title": art_a.translated_title,
                    "translated_summary": art_a.translated_summary,
                    "published_at": now_iso,
                    "telegram_message_id": 1111,
                }
            ],
        )
        assert res.is_duplicate is False

        # Normalization strips handles, via, URLs, emojis, breaking prefixes, and unifies Arabic/Kurdish chars
        norm = normalize_arabic_kurdish_text("⚡ BREAKING: @DDGeopolitics https://t.me/a/1 كركوك ي ١٢٣ — via @other")
        assert "ddgeopolitics" not in norm
        assert "https" not in norm
        assert "via" not in norm
        assert "123" in norm
        assert "ک" in norm and "ی" in norm
    finally:
        await db.close()


# ═══════════════════════════════════════════════════════════════════════════
# 6. Six New Telegram Channels + Global Daily Cap (15) Config Verification
# ═══════════════════════════════════════════════════════════════════════════
@pytest.mark.asyncio
async def test_six_new_telegram_channels_unique_and_global_daily_cap_default_15(tmp_path):
    """Verify all 6 newly added Telegram channels exist once (no duplicates) and daily global cap defaults to 15."""
    from core.balancer import can_admit_global_post

    norm_urls = [config._normalize_telegram_channel_url(ch) for ch in config.TELEGRAM_SOURCE_CHANNELS]
    usernames_lower = [str(ch.get("username") or "").strip().lower() for ch in config.TELEGRAM_SOURCE_CHANNELS]
    assert len(norm_urls) == len(set(norm_urls)), "Duplicate Telegram channel URL detected"
    assert len(usernames_lower) == len(set(usernames_lower)), "Duplicate Telegram channel username detected"

    by_norm_url = {config._normalize_telegram_channel_url(ch): ch for ch in config.TELEGRAM_SOURCE_CHANNELS}
    expected_new_channels = {
        "https://t.me/s/shafaaqnews": "Shafaq News",
        "https://t.me/s/rudawarabic": "Rudaw",
        "https://t.me/s/iranintltv": "Iran International",
        "https://t.me/s/middleeasteye_tg": "Middle East Eye",
        "https://t.me/s/bellumactanews": "Bellum Acta",
        "https://t.me/s/disclosetv": "Disclose.tv",
    }
    for norm_url, expected_name in expected_new_channels.items():
        assert norm_url in by_norm_url, f"Missing Telegram channel {norm_url}"
        assert by_norm_url[norm_url]["name"] == expected_name
        assert expected_name.lower() in config.SOURCE_CREDIBILITY

    # Existing core channels remain preserved
    for existing_url in (
        "https://t.me/s/ajanews",
        "https://t.me/s/kurdistan24news",
        "https://t.me/s/clashreport",
        "https://t.me/s/trtworld",
        "https://t.me/s/osintdefender",
        "https://t.me/s/liveuamap",
    ):
        assert existing_url in by_norm_url

    # Default 24h global cap is 15 (not clamped to 4) and remains configurable via env var
    assert config.MAX_GLOBAL_POSTS_PER_DAY == 15
    assert can_admit_global_post(published_global_24h=10, total_published_24h=120) is True
    assert can_admit_global_post(published_global_24h=15, total_published_24h=200) is False

    import os
    import subprocess
    import sys

    env_override = dict(os.environ)
    env_override["MAX_GLOBAL_POSTS_PER_DAY"] = "22"
    proc = subprocess.run(
        [sys.executable, "-c", "import config; print(config.MAX_GLOBAL_POSTS_PER_DAY)"],
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env_override,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "22"

    # SQLite reserve_global_slot honors the 15/day cap (does not prematurely reject at 4)
    db = Database(str(tmp_path / "global_cap_15.db"))
    await db.connect()
    try:
        now_iso = datetime.now(timezone.utc).isoformat()
        # Seed 5 published global + 60 published ME articles (total 65 -> 6/66 <= 10%)
        for i in range(1, 6):
            g_art = Article(
                original_url=f"https://t.me/BellumActaNews/{i}",
                canonical_url=f"https://t.me/BellumActaNews/{i}",
                original_title=f"Global breaking update {i}",
                source_name="Bellum Acta",
                category="military_conflict",
                region="global",
                status=ArticleStatus.PUBLISHED,
                published_at=now_iso,
            )
            aid = await db.insert_article(g_art)
            await db.update_article_status(aid, ArticleStatus.PUBLISHED, published_at=now_iso, telegram_message_id=1000 + i)
        for j in range(1, 61):
            me_art = Article(
                original_url=f"https://t.me/AjaNews/{j}",
                canonical_url=f"https://t.me/AjaNews/{j}",
                original_title=f"Middle East update {j}",
                source_name="Al Jazeera",
                category="military_conflict",
                region="middle_east",
                status=ArticleStatus.PUBLISHED,
                published_at=now_iso,
            )
            aid = await db.insert_article(me_art)
            await db.update_article_status(aid, ArticleStatus.PUBLISHED, published_at=now_iso, telegram_message_id=2000 + j)

        res = await db.reserve_global_slot(
            canonical_url="https://t.me/disclosetv/999",
            owner_token="worker:cap15",
        )
        assert res["admitted"] is True, f"Expected admission under cap 15, got {res}"
    finally:
        await db.close()
