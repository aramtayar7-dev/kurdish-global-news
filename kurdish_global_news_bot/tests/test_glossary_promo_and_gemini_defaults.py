"""
Focused regression tests for 3 surgical production fixes:
  1. Over-broad Sorani glossary replacement ("پەرلەمانی عێراق" on non-Iraq news).
  2. Deterministic local promotional/podcast/livestream pre-filter (works even when Gemini is exhausted).
  3. Default Gemini model alignment (falls back cleanly to LLM_MODEL / gemini-3.5-flash-lite).
"""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock, patch

import pytest

import config
from core.importance_ranker import (
    ImportanceRanker,
    check_blocked_topic,
    check_pre_filter_off_topic,
    check_promotional_or_podcast_post,
)
from processing.gemini import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_MODEL,
    GeminiClient,
    GeminiQuotaExhaustedError,
    resolve_default_gemini_model,
    resolve_gemini_model_name,
)
from processing.sorani_glossary import DEFAULT_SORANI_GLOSSARY, SoraniGlossary
from processing.translator import TranslationEngine
from storage.models import Article


# ═══════════════════════════════════════════════════════════════════════════
# 1. Glossary Parliament Scoping & Non-Iraq Guard
# ═══════════════════════════════════════════════════════════════════════════
class TestGlossaryParliamentScoping:
    def test_italy_meloni_parliament_never_becomes_iraqi_parliament(self):
        source = "Italy's PM Giorgia Meloni told parliament the EU budget is unacceptable"
        glossary = SoraniGlossary(load_env_overrides=False)

        # Generic parliament must map to generic Sorani "پەرلەمان"
        assert DEFAULT_SORANI_GLOSSARY["parliament"] == "پەرلەمان"
        assert DEFAULT_SORANI_GLOSSARY["Italian parliament"] == "پەرلەمانی ئیتاڵیا"
        assert DEFAULT_SORANI_GLOSSARY["European Parliament"] == "پەرلەمانی ئەورووپا"

        # Case A: Leaked English "parliament" in translated Sorani
        leaked_en = "سەرۆکوەزیرانی ئیتاڵیا جۆرجیا مێلۆنی بە parliament گوت بودجەی یەکێتیی ئەورووپا قبووڵکراو نییە."
        enforced_en = glossary.enforce(leaked_en, source_text=source)
        assert "پەرلەمانی عێراق" not in enforced_en
        assert "پەرلەمان" in enforced_en

        # Case B: MT/LLM hallucinated "پەرلەمانی عێراق" on a non-Iraq story
        hallucinated = "سەرۆکوەزیرانی ئیتاڵیا جۆرجیا مێلۆنی بە پەرلەمانی عێراق گوت بودجەی یەکێتیی ئەورووپا قبووڵکراو نییە."
        repaired = glossary.enforce(hallucinated, source_text=source)
        assert "پەرلەمانی عێراق" not in repaired
        assert "پەرلەمان" in repaired

        # Case C: TranslationEngine._post_process end-to-end
        engine = TranslationEngine(gemini_api_key="", llm_enabled=False)
        post = engine._post_process(hallucinated, source)
        assert "پەرلەمانی عێراق" not in post
        assert "پەرلەمان" in post

    def test_explicit_iraqi_parliament_is_preserved_and_bad_override_is_sanitized(self):
        # Even if an old DB/env override tries to map bare "parliament" -> "پەرلەمانی عێراق",
        # SoraniGlossary sanitizes it back to generic "پەرلەمان".
        glossary = SoraniGlossary(
            overrides={"parliament": "پەرلەمانی عێراق"},
            load_env_overrides=False,
        )
        assert glossary.terms["parliament"] == "پەرلەمان"

        # Explicit Iraqi parliament phrases MUST still resolve to "پەرلەمانی عێراق"
        iraq_source = "The Iraqi Parliament voted on the federal budget in Baghdad."
        iraq_translated = glossary.enforce(
            "Iraqi Parliament لە بەغدا دەنگی لەسەر بودجەی فیدراڵی دا.",
            source_text=iraq_source,
        )
        assert "پەرلەمانی عێراق" in iraq_translated

        ar_iraq = glossary.enforce(
            "مجلس النواب العراقي دانیشتنی خۆی لە بەغدا ئەنجام دا.",
            source_text="مجلس النواب العراقي يعقد جلسة في بغداد",
        )
        assert "پەرلەمانی عێراق" in ar_iraq


# ═══════════════════════════════════════════════════════════════════════════
# 2. Deterministic Local Promo / Podcast / Livestream Filter
# ═══════════════════════════════════════════════════════════════════════════
class TestPromotionalPodcastFilter:
    def test_blocks_rumble_show_promo_even_when_gemini_is_exhausted(self, caplog):
        promo_article = Article(
            original_title="Watch Chris's interview on Kim Iversen's show on Rumble!",
            original_summary="Watch Chris's interview on Kim Iversen's show on Rumble! Subscribe to our channel.",
            original_url="https://t.me/DDGeopolitics/99999",
            source_name="DD Geopolitics",
        )

        with caplog.at_level(logging.INFO, logger="core.importance"):
            blocked = check_blocked_topic(promo_article)
        assert blocked is not None
        assert "Promotional/podcast post" in blocked
        assert any("[FILTERED] Promotional/podcast post" in rec.message for rec in caplog.records)

        assert check_pre_filter_off_topic(promo_article) is not None

    @pytest.mark.asyncio
    async def test_ranker_rejects_promo_locally_when_gemini_exhausted(self):
        promo_article = Article(
            original_title="Watch Chris's interview on Kim Iversen's show on Rumble!",
            original_summary="Full episode out now — tune in and support us on Patreon!",
            original_url="https://t.me/DDGeopolitics/99998",
            source_name="DD Geopolitics",
        )
        ranker = ImportanceRanker(api_key="dummy_key")
        with patch.object(
            ranker._gemini,
            "generate_json",
            new_callable=AsyncMock,
            side_effect=GeminiQuotaExhaustedError("GEMINI_EXHAUSTED"),
        ) as mock_gemini:
            result = await ranker.evaluate_global_relevance(promo_article)

        assert result.passed is False
        assert "Promotional/podcast post" in result.reason
        # Rejected deterministically BEFORE Gemini is ever called
        mock_gemini.assert_not_called()

        # Even direct rule-based fallback (GEMINI_EXHAUSTED fail-open path) blocks it
        fb_result = ranker._rule_based_fallback(promo_article, "GEMINI_EXHAUSTED")
        assert fb_result.passed is False
        assert "Promotional/podcast post" in fb_result.reason

    @pytest.mark.parametrize(
        "promo_text",
        [
            "New episode out now! Listen to our podcast for full analysis.",
            "Tune in tonight at 8pm EST for a special broadcast.",
            "Join our livestream as we break down the latest developments.",
            "Subscribe to our Substack for exclusive articles.",
            "Support us on Patreon or BuyMeACoffee to keep independent media alive.",
            "Boost our channel so we can unlock Telegram stories!",
            "Follow us on X and Instagram for daily updates.",
            "Limited edition merch drop is live now — use code SAVE20 at checkout!",
        ],
    )
    def test_common_promo_and_donation_patterns_are_caught(self, promo_text: str):
        assert check_promotional_or_podcast_post(promo_text) is not None

    @pytest.mark.parametrize(
        "news_title,news_summary",
        [
            (
                "Trump told Channel 12 he invited Eisenkot",
                "U.S. President Donald Trump told Israeli Channel 12 in an interview that he invited Gadi Eisenkot for security talks.",
            ),
            (
                "Zelensky told Politico Ukraine urgently needs air defense missiles",
                "Speaking in an interview with Politico, President Volodymyr Zelensky urged European allies to accelerate air defense deliveries.",
            ),
        ],
    )
    def test_real_breaking_news_interviews_are_allowed(self, news_title: str, news_summary: str):
        article = Article(
            original_title=news_title,
            original_summary=news_summary,
            original_url="https://t.me/Middle_East_Spectator/12345",
            source_name="Middle East Spectator",
        )
        assert check_promotional_or_podcast_post(f"{news_title} {news_summary}") is None
        assert check_blocked_topic(article) is None


# ═══════════════════════════════════════════════════════════════════════════
# 3. Default Gemini Model Alignment
# ═══════════════════════════════════════════════════════════════════════════
class TestDefaultGeminiModelAlignment:
    def test_defaults_to_llm_model_or_gemini_35_flash_lite(self):
        assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
        assert GEMINI_MODEL == "gemini-3.5-flash-lite"
        assert config.GEMINI_MODEL == "gemini-3.5-flash-lite"

        # When GEMINI_MODEL is unset, falls back to Gemini-compatible LLM_MODEL
        assert (
            resolve_default_gemini_model(
                gemini_model_env="",
                llm_model_env="gemini-3.8-flash",
                llm_base_url_env="",
            )
            == "gemini-3.8-flash"
        )
        # When LLM_BASE_URL is set (OpenAI-compatible endpoint), do not inherit gpt-4o-mini as Gemini model
        assert (
            resolve_default_gemini_model(
                gemini_model_env="",
                llm_model_env="gpt-4o-mini",
                llm_base_url_env="https://api.openai.com/v1",
            )
            == "gemini-3.5-flash-lite"
        )
        # Retired gemini-2.5-flash always upgrades to gemini-3.5-flash-lite
        assert resolve_gemini_model_name("gemini-2.5-flash") == "gemini-3.5-flash-lite"
        assert GeminiClient(api_key="test_key").model == "gemini-3.5-flash-lite"
