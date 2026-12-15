"""
Unit tests (zero network) for:
  1. `SabrenNewss` (`Sabereen News`) and `Sabren_News1` (`Sabereen News Plus`) configured
     in `config.TELEGRAM_SOURCE_CHANNELS` with no duplicates, plus `PRIORITY_VIDEO_SOURCES`.
  2. Two-layer neutral journalistic terminology filter (Gemini prompt + deterministic
     post-translation glossary/sanitizer working even on Google Translate fallback).
  3. Priority video ranking for `Sabereen News` / `Sabereen News Plus` video posts ahead
     of text-only candidates, and cross-channel deduplication collapsing duplicates across
     `SabrenNewss` + `Sabren_News1` into 1 single post.
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest

import config
from core.balancer import QuotaBalancer
from core.importance_ranker import article_selection_sort_key, is_priority_video_article
from core.source_verifier import get_source_group
from processing.content_formatter import sanitize_neutral_sorani_text
from processing.deduplicator import deduplicate_in_batch_clusters
from processing.sorani_glossary import SoraniGlossary
from processing.translator import GEMINI_TRANSLATION_SYSTEM_PROMPT, TranslationEngine
from storage.models import Article


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ═══════════════════════════════════════════════════════════════════════════
# 1. Channel Configuration & `PRIORITY_VIDEO_SOURCES`
# ═══════════════════════════════════════════════════════════════════════════
class TestSabereenChannelConfig:
    def test_sabrennewss_and_sabren_news1_configured_with_no_duplicates(self):
        channels = config.TELEGRAM_SOURCE_CHANNELS
        urls_lower = [str(ch.get("url") or "").strip().rstrip("/").lower() for ch in channels]
        usernames_lower = [str(ch.get("username") or "").strip().lower() for ch in channels]

        # Zero duplicate URLs or usernames across the entire channel roster
        assert len(urls_lower) == len(set(urls_lower))
        assert len(usernames_lower) == len(set(usernames_lower))

        by_user = {str(ch["username"]).lower(): ch for ch in channels}
        assert "sabrennewss" in by_user
        assert "sabren_news1" in by_user

        ch1 = by_user["sabrennewss"]
        ch2 = by_user["sabren_news1"]
        assert ch1["url"] == "https://t.me/s/SabrenNewss"
        assert ch1["name"] == "Sabereen News"
        assert ch2["url"] == "https://t.me/s/Sabren_News1"
        assert ch2["name"] == "Sabereen News Plus"

        # Both map to unified source group "sabereen"
        assert get_source_group("Sabereen News") == "sabereen"
        assert get_source_group("Sabereen News Plus") == "sabereen"
        assert "Sabereen News" in config.PRIORITY_VIDEO_SOURCES
        assert "Sabereen News Plus" in config.PRIORITY_VIDEO_SOURCES


# ═══════════════════════════════════════════════════════════════════════════
# 2. Two-Layer Neutral Journalistic Terminology Filter
# ═══════════════════════════════════════════════════════════════════════════
class TestTwoLayerNeutralTerminologyFilter:
    def test_layer1_gemini_prompt_explicitly_requires_neutral_bbc_reuters_sorani(self):
        assert "العدو الصهيوني" in GEMINI_TRANSLATION_SYSTEM_PROMPT
        assert "جيش الاحتلال الصهيوني" in GEMINI_TRANSLATION_SYSTEM_PROMPT
        assert "العدو الأمريكي" in GEMINI_TRANSLATION_SYSTEM_PROMPT
        assert "المرتزقة" in GEMINI_TRANSLATION_SYSTEM_PROMPT
        assert "العملاء" in GEMINI_TRANSLATION_SYSTEM_PROMPT
        assert "الشيطان الأكبر" in GEMINI_TRANSLATION_SYSTEM_PROMPT
        assert "BBC/Reuters" in GEMINI_TRANSLATION_SYSTEM_PROMPT

    @pytest.mark.parametrize(
        "loaded_input,expected_neutral,forbidden_phrase",
        [
            ("هێرشی العدو الصهيوني بۆ سەر باشووری لوبنان ٣ قوربانی لێکەوتەوە.", "ئیسرائیل", "العدو الصهيوني"),
            ("الكيان الصهيوني هێرشێکی ئاسمانی ئەنجام دا.", "ئیسرائیل", "الكيان الصهيوني"),
            ("دوژمنی زایۆنی چەند ناوچەیەکی بۆردومان کرد.", "ئیسرائیل", "دوژمنی زایۆنی"),
            ("قەوارەی زایۆنی هەڕەشەی هێرشی نوێ دەکات.", "ئیسرائیل", "قەوارەی زایۆنی"),
            ("ڕژێمی زایۆنی بەیاننامەیەکی بڵاوکردەوە.", "ئیسرائیل", "ڕژێمی زایۆنی"),
            ("جيش الاحتلال الصهيوني هێرشی سەربازی دەست پێ کرد.", "سوپای ئیسرائیل", "جيش الاحتلال الصهيوني"),
            ("قوات الاحتلال الإسرائيلي گەیشتنە سنوور.", "سوپای ئیسرائیل", "قوات الاحتلال الإسرائيلي"),
            ("سوپای داگیرکەری زایۆنی بۆردومانی کرد.", "سوپای ئیسرائیل", "سوپای داگیرکەری زایۆنی"),
            ("العدو الأمريكي بنکەیەکی سەربازی بۆردومان کرد.", "ئەمریکا", "العدو الأمريكي"),
            ("الاحتلال الأمريكي کاروانێکی سەربازی نارد.", "هێزەکانی ئەمریکا", "الاحتلال الأمريكي"),
            ("دوژمنی ئەمریکی هۆشداری دایە ناوچەکە.", "ئەمریکا", "دوژمنی ئەمریکی"),
            ("داگیرکەری ئەمریکی جووڵەی سەربازی کرد.", "ئەمریکا", "داگیرکەری ئەمریکی"),
            ("الشيطان الأكبر سزای نوێی سەپاند.", "ئەمریکا", "الشيطان الأكبر"),
            ("پێکدادان لەگەڵ المرتزقة لە ناوچەکەدا ڕوویدا.", "چەکداران", "المرتزقة"),
            ("گرووپەکە تۆمەتی هاوکاری لەگەڵ العملاء ڕەت دەکاتەوە.", "هاوکاران", "العملاء"),
        ],
    )
    def test_layer2_deterministic_sanitizer_and_glossary_neutralize_loaded_terms(
        self, loaded_input: str, expected_neutral: str, forbidden_phrase: str
    ):
        glossary = SoraniGlossary(load_env_overrides=False)
        enforced = glossary.enforce(loaded_input)
        assert expected_neutral in enforced
        assert forbidden_phrase not in enforced

        sanitized = sanitize_neutral_sorani_text(loaded_input)
        assert expected_neutral in sanitized
        assert forbidden_phrase not in sanitized

    @pytest.mark.asyncio
    async def test_google_translate_fallback_path_neutralizes_loaded_arabic_and_sorani(self):
        # Gemini completely disabled -> proves Layer 2 works even on Google Translate fallback
        engine = TranslationEngine(gemini_api_key="", llm_enabled=False)
        src_title = "عاجل: قصف جوي من العدو الصهيوني والعدو الأمريكي يستهدف مواقع عسكرية"
        src_body = "أفادت مصادر محلية بأن قەوارەی زایۆنی و دوژمنی ئەمریکی هێرشیان کردە سەر ٢ بنکەی سەربازی."

        # Simulate literal Google Translate output that still emitted loaded Sorani epithets
        # (even after pre-translation Arabic sanitization ran on src_title)
        def _fake_mt(txt: str, **kw) -> str:
            if "قصف" in txt:
                return "بەپەلە: بۆردومانی ئاسمانی لەلایەن دوژمنی زایۆنی و دوژمنی ئەمریکی بنکە سەربازییەکانی کردە ئامانج"
            return "سەرچاوە ناوخۆییەکان ڕایانگەیاند قەوارەی زایۆنی و داگیرکەری ئەمریکی هێرشیان کردە سەر ٢ بنکەی سەربازی."

        engine._google_fallback.translate = AsyncMock(side_effect=_fake_mt)

        tr_title, tr_body = await engine.translate_article(src_title, src_body)

        for forbidden in ("دوژمنی زایۆنی", "دوژمنی ئەمریکی", "قەوارەی زایۆنی", "داگیرکەری ئەمریکی"):
            assert forbidden not in tr_title
            assert forbidden not in tr_body
        assert "ئیسرائیل" in tr_title
        assert "ئەمریکا" in tr_title
        assert "ئیسرائیل" in tr_body
        assert "ئەمریکا" in tr_body
        # Facts and numbers preserved
        assert "٢" in tr_body


# ═══════════════════════════════════════════════════════════════════════════
# 3. Priority Video Ranking + Cross-Channel SabrenNewss / Sabren_News1 Dedup
# ═══════════════════════════════════════════════════════════════════════════
class TestSabereenPriorityVideoAndDedup:
    def test_sabereen_video_ranks_ahead_of_text_only_candidates_in_batch_selection(self):
        now_iso = _now_iso()
        text_only_aj = Article(
            id=1,
            original_url="https://t.me/AjaNews/95001",
            canonical_url="https://t.me/AjaNews/95001",
            original_title="Airstrikes reported near Damascus military airbase tonight",
            original_summary="Air defense systems engaged targets over Damascus after airstrikes.",
            source_name="Al Jazeera",
            category="military_conflict",
            region="middle_east",
            importance_score=8.5,
            publication_date=now_iso,
            video_url=None,
        )
        text_only_clash = Article(
            id=2,
            original_url="https://t.me/clashreport/95002",
            canonical_url="https://t.me/clashreport/95002",
            original_title="Drone alert issued in southern Lebanon border sector",
            original_summary="Sirens sounded along the border following drone activity.",
            source_name="Clash Report",
            category="military_conflict",
            region="middle_east",
            importance_score=8.4,
            publication_date=now_iso,
            video_url=None,
        )
        sabereen_video = Article(
            id=3,
            original_url="https://t.me/SabrenNewss/95003",
            canonical_url="https://t.me/SabrenNewss/95003",
            original_title="Video shows missile interception over Baghdad air defense sector",
            original_summary="Air defense units intercepted an aerial target over Baghdad tonight.",
            source_name="Sabereen News",
            category="military_conflict",
            region="middle_east",
            importance_score=8.0,
            publication_date=now_iso,
            video_url="telethon://SabrenNewss/95003",
        )

        assert is_priority_video_article(sabereen_video) is True
        assert is_priority_video_article(text_only_aj) is False

        # Priority video ranks strictly ahead of text-only candidates in sort key
        assert article_selection_sort_key(sabereen_video) < article_selection_sort_key(text_only_aj)
        assert article_selection_sort_key(sabereen_video) < article_selection_sort_key(text_only_clash)

        # And wins the top slot in QuotaBalancer.select_batch and select_paced_batch
        balancer = QuotaBalancer()
        plan = balancer.select_batch([text_only_aj, text_only_clash, sabereen_video], limit=2)
        assert len(plan.selected) == 2
        assert plan.selected[0].id == sabereen_video.id

        paced = balancer.select_paced_batch(
            [text_only_aj, text_only_clash, sabereen_video],
            target_posts=2,
        )
        assert len(paced.selected) == 2
        assert paced.selected[0].id == sabereen_video.id

    def test_duplicate_video_event_across_sabrennewss_and_sabren_news1_collapses_into_one_post(self):
        now_iso = _now_iso()
        post_main = Article(
            id=11,
            original_url="https://t.me/SabrenNewss/96001",
            canonical_url="https://t.me/SabrenNewss/96001",
            original_title="عاجل | قصف صاروخي يستهدف قاعدة عين الأسد الجوية في الأنبار بـ 4 صواريخ",
            original_summary="أفادت مصادر أمنية بتعرض قاعدة عين الأسد الجوية في الأنبار لقصف بـ 4 صواريخ وتفعيل الدفاع الجوي.",
            source_name="Sabereen News",
            category="military_conflict",
            publication_date=now_iso,
            video_url="telethon://SabrenNewss/96001",
        )
        post_plus = Article(
            id=12,
            original_url="https://t.me/Sabren_News1/96002",
            canonical_url="https://t.me/Sabren_News1/96002",
            original_title="عاجل | قصف صاروخي يستهدف قاعدة عين الأسد الجوية في الأنبار بـ 4 صواريخ الآن",
            original_summary="مصادر أمنية تؤكد سقوط 4 صواريخ قرب قاعدة عين الأسد الجوية في الأنبار وتفعيل الدفاع الجوي.",
            source_name="Sabereen News Plus",
            category="military_conflict",
            publication_date=now_iso,
            video_url="telethon://Sabren_News1/96002",
        )

        winners, dropped = deduplicate_in_batch_clusters([post_main, post_plus])
        assert len(winners) == 1
        assert len(dropped) == 1
        assert winners[0].video_url in ("telethon://SabrenNewss/96001", "telethon://Sabren_News1/96002")
