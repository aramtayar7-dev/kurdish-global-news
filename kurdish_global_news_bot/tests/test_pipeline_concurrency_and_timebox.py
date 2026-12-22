"""
Mocked, zero-network tests for pipeline evaluation concurrency, soft evaluation
time-box, Supabase content-hash caching, dead UN News feed removal, default 220s
cycle deadline, and daily calendar / religious ceremony pre-filtering.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

import config
from config import ArticleStatus
from core.importance_ranker import (
    RelevanceEvaluation,
    check_blocked_topic,
    check_pre_filter_off_topic,
)
from core.pipeline import ArticlePipeline
from monitoring.health import HealthMonitor
from monitoring.metrics import Metrics
from sources.official_sources import OFFICIAL_FEEDS
from storage.database import Database
from storage.models import Article
from storage.supabase_db import SupabaseDatabase
from tg_bot.publisher import TelegramPublisher


def _make_article(
    idx: int,
    *,
    title: str | None = None,
    summary: str | None = None,
    source_name: str = "Al Jazeera",
    category: str = "military_conflict",
) -> Article:
    ts = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    t = title or f"IRGC naval forces escalate missile patrol drill #{idx} near Strait of Hormuz"
    s = summary or (
        f"{t}. Regional military commands reported heightened alert posture and air-defense readiness "
        "along strategic maritime shipping corridors following emergency security consultations."
    )
    art = Article(
        original_url=f"https://aljazeera.com/news/hormuz-incident-{idx}",
        canonical_url=f"https://aljazeera.com/news/hormuz-incident-{idx}",
        original_title=t,
        normalized_title=Article.normalize_title(t),
        original_summary=s,
        source_name=source_name,
        category=category,
        publication_date=ts,
        discovered_at=ts,
        status=ArticleStatus.DISCOVERED,
    )
    art.compute_content_hash()
    art.compute_event_fingerprint()
    return art


@pytest.fixture
async def temp_db(tmp_path):
    db = Database(str(tmp_path / "test_concurrency.db"))
    await db.connect()
    yield db
    await db.close()


class TestConcurrentEvaluationAndTimeBox:
    """Prove Pass 1 runs concurrently and time-box still lets evaluated items publish."""

    @pytest.mark.asyncio
    async def test_concurrent_evaluation_is_much_faster_than_sequential_sum(self, temp_db):
        distinct_titles = [
            "IRGC naval forces warn shipping near Strait of Hormuz",
            "Kurdistan Parliament convenes emergency budget session in Erbil",
            "NATO ministers agree new eastern air defense rotation in Brussels",
            "Egyptian mediators host ceasefire delegations in Cairo",
            "Japanese defense ministry approves radar deployment in Okinawa",
            "Turkish foreign minister visits Ankara defense summit on Black Sea",
            "Indian navy escorts commercial tankers across Arabian Sea",
            "South Korean cabinet responds to missile launch near Yellow Sea",
            "Brazilian senate debates strategic defense modernization bill",
            "Polish border command reinforces eastern frontier patrols",
        ]
        articles = [_make_article(i, title=t) for i, t in enumerate(distinct_titles)]
        for art in articles:
            art.id = await temp_db.insert_article(art)

        publisher = MagicMock(spec=TelegramPublisher)
        pipeline = ArticlePipeline(temp_db, publisher, HealthMonitor(), Metrics())

        orig_pre_screen = pipeline._local_pre_screen_candidate
        per_article_delay = 0.25

        async def _slow_pre_screen(art, **kwargs):
            await asyncio.sleep(per_article_delay)
            return await orig_pre_screen(art, **kwargs)

        async def _fake_eval_batch(cands, **_kwargs):
            return [
                RelevanceEvaluation(
                    score=9,
                    is_breaking=True,
                    category="military_conflict",
                    reason="Distinct major geopolitical event",
                    passed=True,
                )
                for _ in cands
            ]

        with patch.object(pipeline, "_local_pre_screen_candidate", side_effect=_slow_pre_screen), \
             patch.object(pipeline._ranker, "evaluate_batch_relevance", side_effect=_fake_eval_batch):
            t0 = time.monotonic()
            eligible, counts = await pipeline.evaluate_batch_candidates(
                articles, concurrency=5, eval_timebox_seconds=10.0
            )
            elapsed = time.monotonic() - t0

        sequential_sum = per_article_delay * len(articles)  # 2.50s
        assert len(eligible) == 10
        assert counts["failed"] == 0
        # With concurrency=5, 10 x 0.25s finishes well under sequential sum (2.50s)
        assert elapsed < sequential_sum * 0.6, f"Expected concurrent speedup, got {elapsed:.2f}s vs {sequential_sum:.2f}s"

    @pytest.mark.asyncio
    async def test_timebox_mid_batch_still_translates_and_publishes_evaluated_items(self, temp_db):
        fast_breaking = _make_article(
            1,
            title="IRGC warns Strait of Hormuz shipping amid US-Iran military escalation",
            source_name="Reuters",
        )
        slow_articles = [
            _make_article(i, title=f"Slow regional diplomatic briefing update #{i}", source_name="Al Jazeera")
            for i in range(2, 7)
        ]
        all_articles = [fast_breaking] + slow_articles
        for art in all_articles:
            art.id = await temp_db.insert_article(art)

        mock_bot = AsyncMock()
        mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=7701))
        publisher = TelegramPublisher()
        publisher._channel_id = "@KurdishGlobalNews"
        publisher._bot = mock_bot
        publisher._image_handler.download_image = AsyncMock(return_value=None)

        pipeline = ArticlePipeline(temp_db, publisher, HealthMonitor(), Metrics())

        async def _mixed_latency_pre_screen(art, **kwargs):
            if art.id == fast_breaking.id:
                await asyncio.sleep(0.02)
            else:
                await asyncio.sleep(2.5)
            art.importance_score = 0.9
            art.priority = "CRITICAL"
            return True

        with patch.object(pipeline, "_local_pre_screen_candidate", side_effect=_mixed_latency_pre_screen), \
             patch.object(
                 pipeline._ranker,
                 "evaluate_batch_relevance",
                 new=AsyncMock(
                     return_value=[
                         RelevanceEvaluation(
                             score=9,
                             is_breaking=True,
                             category="military_conflict",
                             reason="Critical Hormuz escalation",
                             passed=True,
                         )
                     ]
                 ),
             ), \
             patch.object(pipeline._extractor, "fetch_article_content_and_image", new=AsyncMock(return_value=("", None))), \
             patch.object(
                 pipeline._translator,
                 "translate_article",
                 new=AsyncMock(
                     return_value=(
                         "سوپای پاسداران هۆشداری لەسەر گەرووی هورمز دەدات",
                         "گرژییە سەربازییەکانی نێوان ئەمریکا و ئێران لە گەرووی هورمز زیاتر بوون.",
                     )
                 ),
             ):
            # Force soft time-box to expire at 0.30s while slow items take 2.5s
            orig_eval = pipeline.evaluate_batch_candidates

            async def _timeboxed_eval(arts, extra_queue_refs=None):
                return await orig_eval(
                    arts,
                    extra_queue_refs=extra_queue_refs,
                    eval_timebox_seconds=0.30,
                    concurrency=2,
                )

            with patch.object(pipeline, "evaluate_batch_candidates", side_effect=_timeboxed_eval):
                t0 = time.monotonic()
                res = await pipeline.process_batch(all_articles, max_publish=4)
                elapsed = time.monotonic() - t0

        assert res["published"] == 1
        assert elapsed < 1.5
        mock_bot.send_photo.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_prescreen_dedup_timeout_fails_open(self, temp_db):
        art = _make_article(99)
        art.id = await temp_db.insert_article(art)
        pipeline = ArticlePipeline(temp_db, MagicMock(spec=TelegramPublisher), HealthMonitor(), Metrics())

        async def _hang(_art):
            await asyncio.sleep(5.0)
            return False, ""

        with patch.object(pipeline._dedup, "is_duplicate", side_effect=_hang), \
             patch.object(pipeline._dedup, "is_same_event_already_published", side_effect=_hang):
            t0 = time.monotonic()
            ok = await pipeline._local_pre_screen_candidate(
                art,
                preloaded_history=[],
                io_timeout=0.15,
                skip_transient_status_writes=True,
            )
            elapsed = time.monotonic() - t0

        assert ok is True
        assert elapsed < 1.0


class TestSupabaseHashCacheAndCleanup:
    """Verify hash caching, 220s deadline default, UN News disabled, and calendar pre-filter."""

    @pytest.mark.asyncio
    async def test_supabase_content_hashes_cached_with_exact_exclude_id(self):
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(
                200,
                json=[
                    {"id": 1, "content_hash": "hash_1"},
                    {"id": 2, "content_hash": "hash_2"},
                    {"id": 3, "content_hash": "hash_3"},
                ],
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            sb = SupabaseDatabase(url="https://proj.supabase.co", key="sb_key", client=client, base_backoff=0.0)
            h1 = await sb.get_recent_content_hashes(hours=48, exclude_id=1)
            h2 = await sb.get_recent_content_hashes(hours=48, exclude_id=2)
            h3 = await sb.get_recent_content_hashes(hours=48, exclude_id=3)

        assert calls == 1
        assert h1 == {"hash_2", "hash_3"}
        assert h2 == {"hash_1", "hash_3"}
        assert h3 == {"hash_1", "hash_2"}

    def test_un_news_disabled_and_cycle_deadline_raised_to_220(self):
        un_entries = [f for f in OFFICIAL_FEEDS if f.get("name") == "UN News"]
        assert len(un_entries) == 1
        assert un_entries[0]["enabled"] is False
        assert un_entries[0].get("fallback_urls") == []

        assert config.CYCLE_DEADLINE_SECONDS == 220.0
        assert config.EVALUATION_SOFT_TIMEBOX_SECONDS == 85.0
        main_src = (Path(__file__).resolve().parent.parent / "main.py").read_text(encoding="utf-8")
        assert '"CYCLE_DEADLINE_SECONDS", "220"' in main_src

    def test_daily_calendar_and_religious_ceremony_prefilter(self):
        date_card = _make_article(
            1,
            title="امروز ۲ دی ۱۴۰۵ مطابق با ۱۱ رجب ۱۴۴۸",
            summary="تقویم امروز و اوقات شرعی شهرهای مختلف.",
            source_name="IranChannel",
        )
        assert check_blocked_topic(date_card) == "Blocked topic: daily calendar or religious ceremony card"
        assert check_pre_filter_off_topic(date_card) is not None

        religious_card = _make_article(
            2,
            title="سالروز ولادت حضرت فاطمه زهرا (س) مبارک باد",
            summary="به مناسبت ولادت حضرت زهرا مراسم جشن برگزار می‌شود.",
            source_name="IranChannel",
        )
        assert check_blocked_topic(religious_card) == "Blocked topic: daily calendar or religious ceremony card"

        # Real military/breaking news mentioning the same Persian date MUST still pass
        real_news = _make_article(
            3,
            title="امروز ۲ دی هێرشێکی مووشەکی کرایە سەر بنکەیەکی سەربازی",
            summary="هێزەکانی بەرگریی ئاسمانی لە کاتی هێرشەکەدا وەڵامیان دایەوە.",
            source_name="Rudaw",
        )
        assert check_blocked_topic(real_news) is None
