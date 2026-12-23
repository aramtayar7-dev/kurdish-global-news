"""
Unit tests (zero network) for:
  1. Tiered importance thresholds (`MIN_TIER1_RELEVANCE_SCORE=7.5`, `MIN_TIER2_RELEVANCE_SCORE=8.5`,
     and `score >= 9.0` breaking fast-lane).
  2. Volume & Gemini quota caps (`MAX_POSTS_PER_24H=100`, `MAX_POSTS_PER_HOUR=6`,
     `MAX_POSTS_PER_CYCLE=3`, `MAX_GEMINI_CANDIDATES_PER_CYCLE=12`, urgent `score >= 9.5` bypass).
  3. Night Silent Mode (00:00–07:00 Erbil/Baghdad UTC+3): non-breaking silent, breaking audible.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import config
from core.balancer import check_volume_caps
from core.importance_ranker import (
    ImportanceRanker,
    get_required_relevance_score,
    passes_tiered_relevance_score,
    select_top_candidates_for_gemini,
)
from storage.models import Article
from tg_bot.publisher import (
    TelegramPublisher,
    is_erbil_night_silent_window,
    should_disable_notification,
)


def _make_article(
    *,
    title: str,
    url: str,
    summary: str = "",
    translated_title: str = "",
    translated_summary: str = "",
    score: float = 8.0,
    is_breaking: bool = False,
    category: str = "politics_world",
) -> Article:
    return Article(
        original_url=url,
        canonical_url=url,
        original_title=title,
        normalized_title=Article.normalize_title(title),
        original_summary=summary or title,
        translated_title=translated_title,
        translated_summary=translated_summary,
        source_name="Reuters",
        category=category,
        importance_score=score,
        is_breaking=is_breaking,
        publication_date=datetime.now(timezone.utc).isoformat(),
    )


class TestTieredImportanceThresholds:
    def test_config_defaults_match_selectivity_targets(self):
        assert config.MIN_TIER1_RELEVANCE_SCORE == 7.5
        assert config.MIN_TIER2_RELEVANCE_SCORE == 8.5
        assert config.MAX_POSTS_PER_24H == 100
        assert config.MAX_POSTS_PER_HOUR == 6
        assert config.MAX_POSTS_PER_CYCLE == 3
        assert config.MAX_GEMINI_CANDIDATES_PER_CYCLE == 12

    def test_tier2_7_5_rejected_while_tier1_7_5_and_tier2_8_5_pass(self):
        ranker = ImportanceRanker(api_key="dummy", min_relevance_score=7)

        # Tier-2 global filler (Sahel/AES routine speech & Florida state list) scoring 7.5 -> REJECTED
        sahel_art = _make_article(
            title="AES military leader delivers routine speech in Mali capital",
            url="https://reuters.com/africa/mali-aes-speech",
            summary="Alliance of Sahel States held a routine ceremony in Bamako.",
        )
        florida_art = _make_article(
            title="Florida announces state-level foreign sanctions list",
            url="https://apnews.com/us/florida-list",
            summary="Florida state officials issued a local procurement list.",
        )
        for art in (sahel_art, florida_art):
            assert get_required_relevance_score(art) == 8.5
            ev_75 = ranker._build_evaluation_from_payload(
                {"score": 7.5, "is_breaking": False, "category": "politics_world", "reason": "Minor global"},
                art,
                threshold=7,
            )
            assert ev_75.passed is False
            assert "8.5" in ev_75.reason

            ev_85 = ranker._build_evaluation_from_payload(
                {"score": 8.5, "is_breaking": False, "category": "politics_world", "reason": "Major global crisis"},
                art,
                threshold=7,
            )
            assert ev_85.passed is True
            assert ev_85.is_breaking is False

        # Tier-1 Middle East story scoring 7.5 -> PASSED
        me_art = _make_article(
            title="Baghdad and Tehran discuss border security deployment",
            url="https://reuters.com/mideast/baghdad-tehran",
            summary="Iraqi and Iranian officials reviewed joint border coordination.",
        )
        assert get_required_relevance_score(me_art) == 7.5
        ev_me_75 = ranker._build_evaluation_from_payload(
            {"score": 7.5, "is_breaking": False, "category": "politics_world", "reason": "Regional security"},
            me_art,
            threshold=7,
        )
        assert ev_me_75.passed is True
        assert ev_me_75.is_breaking is False

        # Breaking fast-lane strictly requires score >= 9.0
        ev_me_89 = ranker._build_evaluation_from_payload(
            {"score": 8.9, "is_breaking": True, "category": "military_conflict", "reason": "Strike"},
            me_art,
            threshold=7,
        )
        assert ev_me_89.is_breaking is False
        ev_me_90 = ranker._build_evaluation_from_payload(
            {"score": 9.0, "is_breaking": True, "category": "military_conflict", "reason": "Major strike"},
            me_art,
            threshold=7,
        )
        assert ev_me_90.is_breaking is True

        ok_t2, req_t2 = passes_tiered_relevance_score(8.0, sahel_art)
        assert ok_t2 is False and req_t2 == 8.5
        ok_t1, req_t1 = passes_tiered_relevance_score(7.5, me_art)
        assert ok_t1 is True and req_t1 == 7.5


class TestVolumeAndGeminiQuotaCaps:
    def test_volume_caps_and_urgent_9_5_bypass(self):
        # Under all caps -> allowed
        assert check_volume_caps(posts_last_hour=5, posts_last_24h=99, score=8.0)[0] is True

        # At hourly cap -> non-urgent blocked, urgent score >= 9.5 allowed
        ok_h, r_h = check_volume_caps(posts_last_hour=6, posts_last_24h=50, score=8.5, is_breaking=False)
        assert ok_h is False and "max_posts_per_hour" in r_h
        assert check_volume_caps(posts_last_hour=6, posts_last_24h=50, score=9.5, is_breaking=True)[0] is True

        # At 24h cap -> non-urgent blocked, urgent score >= 9.5 allowed
        ok_d, r_d = check_volume_caps(posts_last_hour=1, posts_last_24h=100, score=8.5, is_breaking=False)
        assert ok_d is False and "max_posts_per_24h" in r_d
        assert check_volume_caps(posts_last_hour=1, posts_last_24h=100, score=9.5, is_breaking=True)[0] is True

    def test_gemini_candidate_cap_picks_tier1_middle_east_first(self):
        tier1 = [
            _make_article(
                title=f"Erbil Baghdad security update {i}",
                url=f"https://rudaw.net/t1/{i}",
                category="kurdistan",
            )
            for i in range(10)
        ]
        tier2 = [
            _make_article(
                title=f"NATO European military summit update {i}",
                url=f"https://reuters.com/t2/{i}",
                category="politics_world",
            )
            for i in range(10)
        ]
        selected, _ = select_top_candidates_for_gemini(tier2 + tier1)
        assert len(selected) == 12
        # All 10 Tier-1 Middle East candidates must be chosen BEFORE filling the remaining 2 slots with Tier-2
        selected_urls = [a.original_url for a in selected]
        assert sum(1 for u in selected_urls if "/t1/" in u) == 10
        assert sum(1 for u in selected_urls if "/t2/" in u) == 2


class TestErbilNightSilentMode:
    def test_night_silent_window_00_to_07_utc3(self):
        # 21:00 UTC == 00:00 Erbil (start of quiet hours)
        assert is_erbil_night_silent_window(datetime(2026, 12, 23, 21, 0, tzinfo=timezone.utc)) is True
        # 00:30 UTC == 03:30 Erbil (middle of quiet hours)
        assert is_erbil_night_silent_window(datetime(2026, 12, 24, 0, 30, tzinfo=timezone.utc)) is True
        # 03:59 UTC == 06:59 Erbil (still quiet)
        assert is_erbil_night_silent_window(datetime(2026, 12, 24, 3, 59, tzinfo=timezone.utc)) is True
        # 04:00 UTC == 07:00 Erbil (end of quiet hours)
        assert is_erbil_night_silent_window(datetime(2026, 12, 24, 4, 0, tzinfo=timezone.utc)) is False

        night_utc = datetime(2026, 12, 24, 0, 30, tzinfo=timezone.utc)  # 03:30 Erbil
        normal_art = _make_article(title="Diplomatic briefing", url="https://reuters.com/n", score=8.0, is_breaking=False)
        breaking_art = _make_article(title="Missile strike", url="https://reuters.com/b", score=9.0, is_breaking=True)

        assert should_disable_notification(normal_art, is_breaking=False, now=night_utc) is True
        assert should_disable_notification(breaking_art, is_breaking=True, now=night_utc) is False

    @pytest.mark.asyncio
    async def test_publisher_applies_night_silent_to_non_breaking_only(self):
        mock_bot = AsyncMock()
        mock_bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=5001))

        pub = TelegramPublisher()
        pub._channel_id = "@KurdishGlobalNews"
        pub._bot = mock_bot

        normal_art = _make_article(
            title="Night normal news",
            url="https://reuters.com/norm",
            translated_title="هەواڵی ئاساییی شەوانە",
            translated_summary="پوختەیەکی کورت لەسەر پێشهاتەکانی جیهان.",
            score=8.0,
            is_breaking=False,
        )
        breaking_art = _make_article(
            title="Night breaking news",
            url="https://reuters.com/brk",
            translated_title="هەواڵی بەپەلەی مووشەکی",
            translated_summary="پوختەیەکی بەپەلە لەسەر هێرشە مووشەکییەکە.",
            score=9.0,
            is_breaking=True,
        )

        with patch("tg_bot.publisher.is_erbil_night_silent_window", return_value=True), \
             patch("tg_bot.publisher.ENABLE_IMAGES", False):
            await pub.publish_article(normal_art)
            assert mock_bot.send_message.call_args.kwargs["disable_notification"] is True

            await pub.publish_article(breaking_art)
            assert mock_bot.send_message.call_args.kwargs["disable_notification"] is False
