"""
Mocked (no-network) unit tests for the 4 product upgrades:
  1. Subtle `@KurdishGlobalNews` video watermark command builder (`-preset ultrafast -crf 26 -c:a copy`)
     + graceful fallback to original video when ffmpeg is missing, fails, or times out.
  2. Single-pass `why_it_matters` Gemini translation (0 extra API calls) + `📌 بۆچی گرنگە:`
     rendered ONLY for `score >= 8.5` and strictly respecting Telegram's 1,024-char caption budget.
  3. 8:30 AM Erbil Morning Briefing (`--morning-briefing`, `30 5 * * *` UTC) with top 5 stories
     from the last 12h + mocked Brent/Gold/USD-IQD market quotes + partial-failure resilience.
  4. Breaking Fast-Lane (`score >= 9.5` / `CRITICAL`) front-of-batch ordering + 0s pacing delay.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import config
from core.engine import (
    NewsEngine,
    is_breaking_fast_lane_article,
    sort_batch_with_breaking_fast_lane,
)
from core.importance_ranker import RelevanceEvaluation
from core.morning_briefing import (
    MORNING_BRIEFING_HEADER_PREFIX,
    MarketQuote,
    MarketSnapshot,
    fetch_market_snapshot,
    format_morning_briefing,
    select_overnight_top_stories,
)
import main as main_mod
from processing.content_formatter import ContentFormatter
from processing.translator import GeminiTranslationProvider, sanitize_why_it_matters
from processing.video_processor import (
    apply_brand_watermark,
    build_subtle_watermark_command,
    resolve_logo_path,
)
from storage.database import Database
from storage.models import Article


def _iso_hours_ago(hours: float, now: datetime | None = None) -> str:
    ref = now or datetime.now(timezone.utc)
    return (ref - timedelta(hours=hours)).isoformat()


# ═══════════════════════════════════════════════════════════════════════════
# 1. Subtle `@KurdishGlobalNews` Video Watermark + Graceful Fallback
# ═══════════════════════════════════════════════════════════════════════════
class TestSubtleVideoWatermarkAndFallback:
    def test_subtle_watermark_command_prefers_logo_png_and_uses_fast_copy_audio_encoding(self):
        assert config.BRAND_VIDEO_WATERMARK is True
        assert config.BRAND_WATERMARK_TEXT == "@KurdishGlobalNews"

        logo = resolve_logo_path()
        assert logo is not None and logo.exists()

        cmd_logo = build_subtle_watermark_command(
            input_path="/tmp/raw.mp4",
            output_path="/tmp/out.mp4",
            logo_path=logo,
            ffmpeg_bin="ffmpeg",
        )
        assert "-preset" in cmd_logo and cmd_logo[cmd_logo.index("-preset") + 1] == "ultrafast"
        assert "-crf" in cmd_logo and cmd_logo[cmd_logo.index("-crf") + 1] == "26"
        assert "-c:a" in cmd_logo and cmd_logo[cmd_logo.index("-c:a") + 1] == "copy"
        fc = cmd_logo[cmd_logo.index("-filter_complex") + 1]
        assert "colorchannelmixer=aa=" in fc
        assert "overlay=" in fc

        # Text fallback when no logo PNG is provided
        cmd_text = build_subtle_watermark_command(
            input_path="/tmp/raw.mp4",
            output_path="/tmp/out.mp4",
            logo_path=None,
            watermark_text="@KurdishGlobalNews",
            ffmpeg_bin="ffmpeg",
            corner="bottom_left",
        )
        assert "-preset" in cmd_text and cmd_text[cmd_text.index("-preset") + 1] == "ultrafast"
        assert "-crf" in cmd_text and cmd_text[cmd_text.index("-crf") + 1] == "26"
        assert "-c:a" in cmd_text and cmd_text[cmd_text.index("-c:a") + 1] == "copy"
        vf = cmd_text[cmd_text.index("-vf") + 1]
        assert "drawtext=" in vf
        assert "@KurdishGlobalNews" in vf
        assert "fontcolor=white@0.65" in vf

    @pytest.mark.asyncio
    async def test_apply_brand_watermark_falls_back_to_original_video_on_ffmpeg_error_or_timeout(
        self, tmp_path, caplog
    ):
        raw_mp4 = tmp_path / "orig.mp4"
        raw_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"x" * 2048)

        # Case A: ffmpeg exits non-zero -> WARNING logged, returns original video intact (never drops!)
        async def _subproc_fail(*_cmd, **_kwargs):
            proc = MagicMock()
            proc.returncode = 1
            proc.communicate = AsyncMock(return_value=(b"", b"encoder error"))
            return proc

        with caplog.at_level(logging.WARNING, logger="processing.video_processor"), patch(
            "processing.video_processor.shutil.which", return_value="/usr/bin/ffmpeg"
        ), patch("processing.video_processor.asyncio.create_subprocess_exec", side_effect=_subproc_fail):
            out_path, branded = await apply_brand_watermark(raw_mp4, timeout_sec=10.0)

        assert branded is False
        assert out_path == str(raw_mp4)
        assert raw_mp4.exists()
        assert any("falling back to original video" in r.getMessage() for r in caplog.records)

        # Case B: ffmpeg unavailable -> WARNING logged, returns original video
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="processing.video_processor"), patch(
            "processing.video_processor.shutil.which", return_value=None
        ), patch(
            "processing.video_processor._resolve_imageio_ffmpeg_exe", return_value=None
        ):
            out_no_ff, branded_no_ff = await apply_brand_watermark(raw_mp4)
        assert branded_no_ff is False
        assert out_no_ff == str(raw_mp4)

        # Case C: ffmpeg times out -> kills process, WARNING logged, returns original video
        kill_mock = MagicMock()

        async def _subproc_timeout(*_cmd, **_kwargs):
            proc = MagicMock()
            proc.returncode = None
            proc.kill = kill_mock
            proc.wait = AsyncMock()
            proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError())
            return proc

        with patch("processing.video_processor.shutil.which", return_value="/usr/bin/ffmpeg"), patch(
            "processing.video_processor.asyncio.create_subprocess_exec", side_effect=_subproc_timeout
        ):
            out_to, branded_to = await apply_brand_watermark(raw_mp4, timeout_sec=2.0)
        assert branded_to is False
        assert out_to == str(raw_mp4)
        kill_mock.assert_called_once()


# ═══════════════════════════════════════════════════════════════════════════
# 2. One-Line `📌 بۆچی گرنگە:` for Score >= 8.5 + 1,024-Char Budget
# ═══════════════════════════════════════════════════════════════════════════
class TestWhyItMattersFeature:
    @pytest.mark.asyncio
    async def test_gemini_single_pass_requests_why_it_matters_only_for_score_ge_8_5(self):
        assert config.WHY_IT_MATTERS_MIN_SCORE == 8.5

        provider = GeminiTranslationProvider(api_key="test-key", max_validation_retries=0)
        captured_prompts: list[str] = []

        async def _fake_generate_json(system_prompt, user_content, **_kwargs):
            captured_prompts.append(user_content)
            return {
                "title": "ئۆپێک بڕیاری کەمکردنەوەی بەرهەمهێنانی نەوتی دا",
                "summary": (
                    "وڵاتانی ئەندامی ئۆپێک لە کۆبوونەوەی ڤییەننادا ڕێککەوتن لەسەر کەمکردنەوەی ئاستی هەناردەکردنی نەوت. "
                    "ئەم بڕیارە کاریگەری ڕاستەوخۆی لەسەر نرخی نەوتی برێنت لە بازاڕە جیهانییەکان دەبێت."
                ),
                "why_it_matters": "بەرزبوونەوەی نرخی نەوت داهاتی عێراق و هەرێمی کوردستان زیاد دەکات و کاریگەری لەسەر بازاڕی وزە هەیە.",
                "event_key": "opec_oil_output_cut",
                "event_entities": ["opec", "oil", "vienna"],
            }

        provider._client.generate_json = AsyncMock(side_effect=_fake_generate_json)

        # Score 8.8 (>= 8.5): single API call requests & populates why_it_matters
        await provider.translate_article(
            title="OPEC agrees to cut global oil production",
            summary="OPEC ministers agreed in Vienna to trim crude oil production next quarter.",
            importance_score=8.8,
        )
        assert provider._client.generate_json.await_count == 1
        assert "why_it_matters" in captured_prompts[-1]
        assert provider.last_event_metadata["why_it_matters"].startswith("بەرزبوونەوەی نرخی نەوت")
        assert len(provider.last_event_metadata["why_it_matters"]) <= 140

        # Score 7.5 (< 8.5): prompt does NOT request why_it_matters & metadata stays empty
        await provider.translate_article(
            title="OPEC agrees to cut global oil production",
            summary="OPEC ministers agreed in Vienna to trim crude oil production next quarter.",
            importance_score=7.5,
        )
        assert provider._client.generate_json.await_count == 2
        assert "why_it_matters" not in captured_prompts[-1]
        assert provider.last_event_metadata["why_it_matters"] == ""

    def test_formatter_renders_why_it_matters_only_for_high_score_and_respects_1024_budget(self):
        fmt = ContentFormatter()
        why_line = "ئەم بڕیارە کاریگەری ڕاستەوخۆی لەسەر نرخی نەوت و داهاتی عێراق و هەرێمی کوردستان دەبێت."

        # 1. Score 8.8 (>= 8.5) + fits cleanly in 1,024 chars -> rendered below body
        major_art = Article(
            original_title="OPEC cuts oil output",
            translated_title="ئۆپێک بڕیاری کەمکردنەوەی بەرهەمهێنانی نەوتی ڕاگەیاند",
            translated_summary="وەزیرانی وزە لە ڤییەننا لەسەر کەمکردنەوەی هەناردەی نەوت بۆ چارەکی داهاتوو ڕێککەوتن.",
            source_name="Reuters",
            category="economy_markets",
            original_url="https://reuters.com/markets/opec-1",
            importance_score=8.8,
            why_it_matters=why_line,
        )
        cap_major = fmt.format_caption(major_art, has_inline_source_button=True)
        assert len(cap_major) <= 1024
        assert f"📌 بۆچی گرنگە: {why_line}" in cap_major
        assert cap_major.index("وەزیرانی وزە") < cap_major.index("📌 بۆچی گرنگە:") < cap_major.index("━━━━━━━━━━━━━━━")

        # 2. Score 8.0 (< 8.5) -> NEVER rendered even if why_it_matters attribute is set
        normal_art = Article(
            original_title="Routine economic meeting",
            translated_title="کۆبوونەوەیەکی ئابووری لەسەر بازرگانی بەڕێوەچوو",
            translated_summary="بەرپرسانی بازرگانی لەسەر ئاڵوگۆڕی کاڵا گفتوگۆیان کرد.",
            source_name="Reuters",
            category="economy_markets",
            original_url="https://reuters.com/markets/meeting-2",
            importance_score=8.0,
            why_it_matters=why_line,
        )
        cap_normal = fmt.format_caption(normal_art, has_inline_source_button=True)
        assert "📌 بۆچی گرنگە:" not in cap_normal

        # 3. Tight 1,024-char budget -> omits `📌 بۆچی گرنگە:` cleanly rather than exceeding 1,024 chars
        long_body = (
            "وەزارەتی وزە ڕایگەیاند لە ماوەی چەند مانگی داهاتوودا پڕۆژەی فراوانی گواستنەوەی غاز و نەوت لە ناوچەکەدا جێبەجێ دەکرێت. "
            * 7
        ).strip()
        tight_art = Article(
            original_title="Major regional energy pipeline deal signed",
            translated_title="ڕێککەوتنێکی گەورەی گواستنەوەی وزە لە ڕۆژهەڵاتی ناوەڕاست واژۆ کرا",
            translated_summary=long_body,
            source_name="Reuters",
            category="economy_markets",
            original_url="https://reuters.com/markets/pipeline-3",
            importance_score=9.2,
            why_it_matters=why_line,
        )
        cap_tight = fmt.format_caption(tight_art, has_inline_source_button=True)
        assert len(cap_tight) <= 1024
        # Full body was ~840+ chars + header + footer (~980 chars) so why_line (~105 chars) must be omitted to stay <= 1024
        assert "📌 بۆچی گرنگە:" not in cap_tight

        # Sanitizer strips duplicate echoed prefix
        assert sanitize_why_it_matters("📌 بۆچی گرنگە: کاریگەری لەسەر بازاڕی وزە هەیە.") == "کاریگەری لەسەر بازاڕی وزە هەیە."


# ═══════════════════════════════════════════════════════════════════════════
# 3. 8:30 AM Erbil Morning Briefing + Market Snapshot + Partial Resilience
# ═══════════════════════════════════════════════════════════════════════════
class TestMorningBriefingAndMarkets:
    def test_selects_top_5_stories_from_last_12h_and_formats_clickable_briefing_with_markets(self):
        ref_now = datetime(2026, 12, 12, 5, 30, tzinfo=timezone.utc)
        articles = [
            Article(
                id=i,
                canonical_url=f"https://example.com/story-{i}",
                original_url=f"https://example.com/story-{i}",
                translated_title=f"هەواڵی گرنگی ژمارە {i} لە ناوچەکەدا بڵاوکرایەوە",
                category="kurdistan" if i == 1 else "military_conflict",
                importance_score=score,
                telegram_message_id=5000 + i,
                published_at=_iso_hours_ago(hrs, now=ref_now),
            )
            for i, (score, hrs) in enumerate(
                [
                    (7.8, 2.0),   # within 12h
                    (9.6, 4.0),   # within 12h (#1)
                    (9.9, 18.0),  # OLD (> 12h) -> MUST be excluded!
                    (9.1, 3.0),   # within 12h (#2)
                    (8.9, 5.0),   # within 12h (#3)
                    (8.5, 6.0),   # within 12h (#4)
                    (8.2, 1.0),   # within 12h (#5)
                ],
                start=1,
            )
        ]

        top5 = select_overnight_top_stories(articles, hours=12.0, limit=5, now=ref_now)
        assert len(top5) == 5
        assert [a.importance_score for a in top5] == [9.6, 9.1, 8.9, 8.5, 8.2]
        assert all(a.importance_score != 9.9 for a in top5)

        snapshot = MarketSnapshot(
            brent=MarketQuote("brent", "🛢️", "نەوتی برێنت (Brent)", 82.40, "$82.40", 1.2),
            gold=MarketQuote("gold", "🥇", "زێڕ (Gold)", 2645.50, "$2,645.50", -0.3),
            usd_iqd=MarketQuote("usd_iqd", "💵", "دۆلار / دینار (USD/IQD)", 1310.0, "1,310 دینار ($100 ≈ 131,000)"),
        )
        res = format_morning_briefing(
            top5,
            snapshot,
            date_str="2026-12-12",
            channel_handle="@KurdishGlobalNews",
            channel_id="@KurdishGlobalNews",
        )
        assert res.story_count == 5
        assert f"{MORNING_BRIEFING_HEADER_PREFIX} — @KurdishGlobalNews" in res.briefing_text
        assert "https://t.me/KurdishGlobalNews/5002" in res.briefing_text
        assert "$82.40" in res.briefing_text and "+1.2%" in res.briefing_text
        assert "$2,645.50" in res.briefing_text and "-0.3%" in res.briefing_text
        assert "1,310 دینار" in res.briefing_text
        assert len(res.briefing_text) <= 4096

    @pytest.mark.asyncio
    async def test_market_snapshot_partial_failure_omits_only_failed_quote(self, monkeypatch):
        monkeypatch.setattr(config, "TG_SESSION_STRING", "")

        class _FakeResp:
            def __init__(self, status: int, data: dict | None = None, body_text: str = ""):
                self.status = status
                self._data = data
                self._body_text = body_text

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def json(self, **_kwargs):
                return self._data

            async def text(self):
                return self._body_text

        class _FakeSession:
            closed = False

            def get(self, url: str, **_kwargs):
                if "BZ=F" in url:
                    return _FakeResp(
                        200,
                        {"chart": {"result": [{"meta": {"regularMarketPrice": 84.10, "chartPreviousClose": 83.00}}]}},
                    )
                if "GC=F" in url:
                    # Simulate Gold endpoint failure (HTTP 503)
                    return _FakeResp(503, None)
                if "t.me/s/bazari_dolaraka" in url:
                    return _FakeResp(
                        200,
                        body_text='<div class="tgme_widget_message_text">نرخی ئەمڕۆی بازاڕ: $100 = 168,250</div>',
                    )
                return _FakeResp(404, None)

        snap = await fetch_market_snapshot(timeout_sec=5.0, session=_FakeSession())
        assert snap.brent is not None and snap.brent.price == pytest.approx(84.10)
        assert snap.gold is None  # Failed quote cleanly omitted!
        assert snap.usd_iqd is not None and snap.usd_iqd.price == pytest.approx(168250.0)

        formatted = format_morning_briefing([], snap, date_str="2026-12-12")
        assert "نەوتی برێنت" in formatted.briefing_text
        assert "💵 دۆلار / دینار (بازاڕ): <b>$100 = 168,250 دینار</b>" in formatted.briefing_text
        assert "زێڕ (Gold)" not in formatted.briefing_text

    def test_cli_morning_briefing_flag_and_github_workflow_cron(self):
        args = main_mod.parse_args(["--morning-briefing", "--force"])
        assert args.morning_briefing is True
        assert args.force is True

        wf_path = config.ASSETS_DIR.parent.parent / ".github" / "workflows" / "morning_briefing.yml"
        assert wf_path.exists()
        wf_text = wf_path.read_text(encoding="utf-8")
        assert "30 5 * * *" in wf_text
        assert "--morning-briefing" in wf_text


# ═══════════════════════════════════════════════════════════════════════════
# 4. Breaking Fast-Lane (`score >= 9.5` / `CRITICAL` Front + 0s Delay)
# ═══════════════════════════════════════════════════════════════════════════
class TestBreakingFastLane:
    def test_sort_batch_places_fast_lane_articles_first_preserving_normal_order(self):
        assert config.BREAKING_FAST_LANE_MIN_SCORE == 9.5

        n1 = Article(id=1, original_title="Normal 1", importance_score=8.2, priority="HIGH")
        f1 = Article(id=2, original_title="Fast 9.5", importance_score=9.5, priority="HIGH")
        n2 = Article(id=3, original_title="Normal 2", importance_score=8.9, priority="HIGH")
        f2 = Article(id=4, original_title="Fast 9.9", importance_score=9.9, priority="CRITICAL")
        f3 = Article(id=5, original_title="Critical 9.0", importance_score=9.0, priority="CRITICAL")

        assert is_breaking_fast_lane_article(n1) is False
        assert is_breaking_fast_lane_article(f1) is True
        assert is_breaking_fast_lane_article(f2) is True
        assert is_breaking_fast_lane_article(f3) is True

        ordered = sort_batch_with_breaking_fast_lane([n1, f1, n2, f2, f3])
        assert [a.id for a in ordered] == [4, 2, 5, 1, 3]

    @pytest.mark.asyncio
    async def test_paced_batch_sends_fast_lane_articles_first_with_zero_pacing_delay(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(config, "AUTO_PUBLISH", True)
        monkeypatch.setattr(config, "ENABLE_BATCH_PACING_ENGINE", True)
        monkeypatch.setattr(config, "BATCH_TARGET_POSTS", 4)
        monkeypatch.setattr(config, "BATCH_PUBLISH_INTERVAL_SECONDS", 60.0)
        monkeypatch.setattr(config, "BATCH_ALIGN_TO_MINUTE_BOUNDARY", False)
        monkeypatch.setattr(config, "BATCH_REST_COOLDOWN_MINUTES", 0.0)
        monkeypatch.setattr(config, "BREAKING_FAST_LANE_MIN_SCORE", 9.5)

        db = Database(db_path=str(tmp_path / "fast_lane.db"))
        await db.connect()
        try:
            engine = NewsEngine()
            engine._db = db
            engine._running = False

            from core.pipeline import ArticlePipeline
            from monitoring.health import HealthMonitor
            from monitoring.metrics import Metrics
            from tg_bot.publisher import TelegramPublisher

            engine._publisher = TelegramPublisher()
            engine._pipeline = ArticlePipeline(db, engine._publisher, HealthMonitor(), Metrics())

            now_dt = datetime(2026, 12, 12, 10, 0, 0, tzinfo=timezone.utc)
            clock = {"now": now_dt}
            engine._utc_now = lambda: clock["now"]

            # Seed 4 completely distinct queued stories: 2 normal (8.1, 8.4) FIRST, 2 fast-lane (9.5, 9.8) AFTER
            specs = [
                (
                    "https://t.me/AjaNews/9101",
                    "Al Jazeera",
                    "Baghdad parliament approves annual oil revenue budget",
                    "پەرلەمانی عێراق بودجەی ساڵانەی داهاتی نەوتی لە بەغدا پەسەند کرد",
                    "ئەندامانی پەرلەمانی عێراق دەنگیان بە پرۆژەیاسای دابەشکردنی داهاتی نەوت و مووچە دا.",
                    "economy_markets",
                    "iraq_region",
                    8.1,
                    "HIGH",
                    False,
                ),
                (
                    "https://t.me/trtworld/9102",
                    "TRT World",
                    "Ankara and Athens sign Aegean maritime trade pact",
                    "ئەنقەرە و ئەسینا ڕێککەوتنی بازرگانیی دەریایی ئیجەیان واژۆ کرد",
                    "وەزیرانی بازرگانیی تورکیا و یۆنان لەسەر ئاسانکاریی گومرگی و گەشتی کەشتییەکان ڕێککەوتن.",
                    "politics_world",
                    "middle_east",
                    8.4,
                    "HIGH",
                    False,
                ),
                (
                    "https://t.me/clashreport/9103",
                    "Clash Report",
                    "Missile barrage targets military radar base in southern Lebanon",
                    "هێرشی مووشەکیی چڕ کرایە سەر بنکەیەکی ڕادار لە باشووری لوبنان",
                    "دەنگی تەقینەوەی بەهێز لە نزیک سنووری باشووری لوبنان بیسترا و ئاگربەست پێشێل کرا.",
                    "military_conflict",
                    "middle_east",
                    9.5,
                    "HIGH",
                    True,
                ),
                (
                    "https://t.me/OSINTdefender/9104",
                    "OSINTdefender",
                    "Emergency air defense intercepts drones over Erbil international airport",
                    "بەپەلە: سیستەمی بەرگریی ئاسمانی فڕۆکەی بێفڕۆکەوانی لە ئاسمانی فڕۆکەخانەی هەولێر تێکشکاند",
                    "بەپێی ڕاگەیەندراوی فەرمیی هەرێمی کوردستان هیچ زیانێکی گیانی لە نزیک فڕۆکەخانەی هەولێر نەبووە.",
                    "kurdistan",
                    "kurdistan_bashur",
                    9.8,
                    "CRITICAL",
                    True,
                ),
            ]
            for url, src_name, orig_t, tr_t, tr_sum, cat, reg, sc, prio, is_brk in specs:
                art = Article(
                    original_url=url,
                    canonical_url=url,
                    original_title=orig_t,
                    translated_title=tr_t,
                    translated_summary=tr_sum,
                    source_name=src_name,
                    category=cat,
                    region=reg,
                    importance_score=sc,
                    priority=prio,
                    is_breaking=is_brk,
                    status=config.ArticleStatus.QUEUED,
                    publication_date=now_dt.isoformat(),
                    discovered_at=now_dt.isoformat(),
                )
                art.id = await db.insert_article(art)
                await db.update_article_status(
                    art.id,
                    config.ArticleStatus.QUEUED,
                    translated_title=tr_t,
                    translated_summary=art.translated_summary,
                    importance_score=sc,
                    priority=prio,
                    is_breaking=is_brk,
                )

            publish_order: list[tuple[float, int]] = []
            sleep_delays: list[float] = []

            async def _fake_publish(art: Article) -> bool:
                publish_order.append((art.importance_score, len(sleep_delays)))
                return True

            async def _fake_sleep_renew(wait_sec: float, _pending):
                sleep_delays.append(wait_sec)
                clock["now"] = clock["now"] + timedelta(seconds=wait_sec)

            engine._pipeline._publish_immediately = AsyncMock(side_effect=_fake_publish)
            engine._sleep_with_global_lease_renewal = AsyncMock(side_effect=_fake_sleep_renew)

            await engine._run_batch_pacing_cycle([], [])

            # Fast-lane articles (9.8 then 9.5) published FIRST with ZERO sleeps before either of them!
            assert [sc for sc, _ in publish_order] == [9.8, 9.5, 8.4, 8.1] or [sc for sc, _ in publish_order][:2] == [9.8, 9.5]
            assert publish_order[0][1] == 0  # 0 sleeps before 9.8
            assert publish_order[1][1] == 0  # 0 sleeps before 9.5 (Breaking Fast-Lane!)
            # Normal articles (idx 2 & 3) DO incur the 60s pacing sleep
            assert sleep_delays == [60.0, 60.0]
        finally:
            await db.close()
