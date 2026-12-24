"""
Unit tests (zero network) for the 3 live-channel / admin-alert fixes:
  1. Source-channel promo/CTA footer stripping (`Follow us | Chat`, `فۆڵۆومان بکەن | گفتوگۆ`)
     both pre- and post-translation without touching real news sentences.
  2. Neutralizing standalone `إعلام العدو` / `مصادر العدو` / `رسانه‌های دشمن` /
     `سەرچاوە میدیاییەکانی دوژمن`.
  3. Preventing `PUBLISH_DROUGHT` during `GEMINI_EXHAUSTED` via sanitized fallback
     translation, plus `score >= 9.0` breaking news bypassing soft 24h cap.
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.balancer import check_volume_caps
from core.pipeline import ArticlePipeline, is_high_priority_or_keyword_urgent
from monitoring.health import HealthMonitor
from monitoring.metrics import Metrics
from processing.content_formatter import sanitize_neutral_sorani_text, strip_rss_boilerplate
from processing.neutrality_sanitizer import (
    apply_universal_sorani_neutralizer,
    sanitize_arabic_source_text,
    strip_channel_cta_lines,
)
from processing.sorani_linter import lint_sorani_text
from processing.translator import TranslationError
from sources.telegram_source import clean_telegram_message_text
from storage.database import Database
from storage.models import Article
from tg_bot.publisher import TelegramPublisher


# ═══════════════════════════════════════════════════════════════════════════
# 1. Source-Channel Promo / CTA Footer Stripping
# ═══════════════════════════════════════════════════════════════════════════
class TestChannelCTAStripping:
    def test_strips_english_and_arabic_cta_lines_without_removing_news(self):
        raw_en = (
            "Ukraine and Russia begin talks on a temporary ceasefire agreement.\n"
            "Follow us | Chat"
        )
        cleaned_en = clean_telegram_message_text(raw_en)
        assert "Follow us" not in cleaned_en
        assert "Chat" not in cleaned_en
        assert "Ukraine and Russia begin talks on a temporary ceasefire agreement." in cleaned_en

        raw_multi = (
            "Diplomats held a peace discussion in Geneva today.\n"
            "Subscribe\n"
            "Join us | Boost | Discussion"
        )
        cleaned_multi = strip_channel_cta_lines(raw_multi)
        assert "peace discussion in Geneva" in cleaned_multi
        assert "Subscribe" not in cleaned_multi
        assert "Join us" not in cleaned_multi
        assert "Boost" not in cleaned_multi

        raw_ar = "انطلاق محادثات وقف إطلاق النار في جنيف.\nتابعونا | اشتركوا | دردشة"
        cleaned_ar = clean_telegram_message_text(raw_ar)
        assert "محادثات وقف إطلاق النار" in cleaned_ar
        assert "تابعونا" not in cleaned_ar
        assert "اشتركوا" not in cleaned_ar

    def test_strips_sorani_cta_lines_without_removing_real_news_with_guftugo(self):
        raw_ku = (
            "گفتوگۆی ئاشتی بۆ ڕاگەیاندنی ئاگربەست لە ئۆکرانیا بەردەوامە.\n"
            "فۆڵۆومان بکەن | گفتوگۆ"
        )
        for fn in (strip_channel_cta_lines, strip_rss_boilerplate, sanitize_neutral_sorani_text, lambda s: lint_sorani_text(s)[0]):
            out = fn(raw_ku)
            assert "فۆڵۆومان بکەن" not in out
            assert "گفتوگۆی ئاشتی بۆ ڕاگەیاندنی ئاگربەست لە ئۆکرانیا بەردەوامە." in out

        # Other standalone Sorani CTAs
        extra = "هەواڵی گرنگ لە هەولێرەوە.\nسەبسکرایب | بەشداربن | جۆینمان بکەن"
        cleaned_extra = strip_channel_cta_lines(extra)
        assert "هەواڵی گرنگ لە هەولێرەوە." in cleaned_extra
        assert "سەبسکرایب" not in cleaned_extra
        assert "بەشداربن" not in cleaned_extra
        assert "جۆینمان بکەن" not in cleaned_extra

        # Inline trailing CTA stripped cleanly too
        inline = "ئاگربەستی کاتی ڕاگەیەندرا | فۆڵۆومان بکەن | گفتوگۆ"
        assert strip_channel_cta_lines(inline) == "ئاگربەستی کاتی ڕاگەیەندرا"


# ═══════════════════════════════════════════════════════════════════════════
# 2. Standalone Enemy-Media Neutralization
# ═══════════════════════════════════════════════════════════════════════════
class TestEnemyMediaNeutralization:
    def test_neutralizes_arabic_and_persian_enemy_media_pre_translation(self):
        cases = [
            ("إعلام العدو: انفجار قرب المطار.", "وسائل إعلام", ("العدو",)),
            ("وسائل إعلام العدو تؤكد وقوع هجوم.", "وسائل إعلام", ("العدو",)),
            ("مصادر إعلامية للعدو تعلن عن قصف.", "مصادر إعلامية", ("للعدو", "العدو")),
            ("مصادر العدو تتحدث عن استنفار أمني.", "مصادر إعلامية", ("العدو",)),
            ("رسانه‌های دشمن از حمله هوایی خبر دادند.", "رسانه‌ها", ("دشمن",)),
        ]
        for raw, expected, forbidden in cases:
            out = sanitize_arabic_source_text(raw)
            assert expected in out
            for bad in forbidden:
                assert bad not in out

    def test_neutralizes_sorani_enemy_media_post_translation(self):
        sorani_cases = [
            "سەرچاوە میدیاییەکانی دوژمن: تەقینەوەیەک لە نزیک فڕۆکەخانە ڕوویدا.",
            "میدیاکانی دوژمن باس لە هێرشێکی ئاسمانی دەکەن.",
            "ڕاگەیاندنەکانی دوژمن و سەرچاوە راگەیاندنی دوژمن بڵاویان کردەوە.",
            "سەرچاوەکانی دوژمن هەواڵەکەیان پشتڕاست کردەوە.",
            "إعلام العدو: سماع دوي انفجارات.",
        ]
        for raw in sorani_cases:
            for fn in (apply_universal_sorani_neutralizer, sanitize_neutral_sorani_text, lambda s: lint_sorani_text(s)[0]):
                out = fn(raw)
                assert "دوژمن" not in out
                assert "العدو" not in out
                assert "سەرچاوە میدیاییەکان" in out


# ═══════════════════════════════════════════════════════════════════════════
# 3. GEMINI_EXHAUSTED Fallback Rescue & 24h Breaking Cap Bypass
# ═══════════════════════════════════════════════════════════════════════════
class TestDroughtRescueAndBreakingCapBypass:
    def test_breaking_score_9_bypasses_soft_24h_and_hourly_caps(self):
        # Non-breaking blocked at 24h cap (100) and hourly cap (6)
        assert check_volume_caps(posts_last_hour=1, posts_last_24h=100, score=8.5, is_breaking=False)[0] is False
        assert check_volume_caps(posts_last_hour=6, posts_last_24h=50, score=8.5, is_breaking=False)[0] is False

        # Breaking score >= 9.0 bypasses soft 24h & hourly caps so crises are never silenced
        assert check_volume_caps(posts_last_hour=1, posts_last_24h=100, score=9.0, is_breaking=True)[0] is True
        assert check_volume_caps(posts_last_hour=6, posts_last_24h=100, score=9.0, is_breaking=True)[0] is True
        # Non-breaking score 9.0 still respects cap; score >= 9.5 always bypasses
        assert check_volume_caps(posts_last_hour=1, posts_last_24h=100, score=9.0, is_breaking=False)[0] is False
        assert check_volume_caps(posts_last_hour=6, posts_last_24h=100, score=9.5, is_breaking=False)[0] is True

    @pytest.mark.asyncio
    async def test_gemini_exhausted_rescues_high_priority_article_via_fallback(self, tmp_path):
        db = Database(str(tmp_path / "drought_rescue.db"))
        await db.connect()
        try:
            mock_bot = AsyncMock()
            mock_bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=9001))

            publisher = TelegramPublisher()
            publisher._channel_id = "@KurdishGlobalNews"
            publisher._bot = mock_bot

            pipeline = ArticlePipeline(db, publisher, HealthMonitor(), Metrics())
            now_iso = datetime.now(timezone.utc).isoformat()
            art = Article(
                original_url="https://reuters.com/world/erbil-drone-urgent",
                canonical_url="https://reuters.com/world/erbil-drone-urgent",
                original_title="Airstrike and drone attack reported near Erbil airport",
                normalized_title="airstrike and drone attack reported near erbil airport",
                original_summary=(
                    "Security officials reported an airstrike and drone attack near Erbil airport "
                    "with air defenses activated across the northern sector while emergency crews "
                    "and coalition commands assessed the situation and paused flights briefly."
                ),
                source_name="Reuters",
                category="kurdistan",
                importance_score=9.0,
                is_breaking=True,
                publication_date=now_iso,
                discovered_at=now_iso,
            )
            art.id = await db.insert_article(art)
            assert is_high_priority_or_keyword_urgent(art) is True

            # Simulate ALL Gemini keys exhausted -> fallback Google Translate rescues cleanly
            pipeline._translator.translate_article = AsyncMock(
                side_effect=TranslationError("All Gemini API keys exhausted. Last error: HTTP 429")
            )
            fake_gt = MagicMock()
            fake_gt.translate = AsyncMock(
                side_effect=[
                    "هێرشێکی درۆنی لە نزیک فڕۆکەخانەی هەولێر ڕاپۆرت کرا",
                    "بەرپرسانی ئەمنی هێرشی درۆنی لە نزیک فڕۆکەخانەی هەولێر پشتڕاست کردەوە.\nفۆڵۆومان بکەن | گفتوگۆ",
                ]
            )
            pipeline._translator._google_fallback = fake_gt
            pipeline._extractor.fetch_article_content_and_image = AsyncMock(return_value=("", None))

            prepared = await pipeline.prepare_article_for_publishing(art)
            assert prepared is True
            assert "فڕۆکەخانەی هەولێر" in art.translated_title
            assert "فۆڵۆومان بکەن" not in art.translated_summary

            with patch("tg_bot.publisher.ENABLE_IMAGES", True):
                msg_id = await publisher.publish_article(art)
            assert msg_id == 9001
            mock_bot.send_message.assert_awaited_once()
        finally:
            await db.close()
