"""
Comprehensive unit tests for the upgraded Central Kurdish (Sorani) newsroom
translation pipeline:
  1. Tiered LLM architecture (Gemini Flash & OpenAI-compatible primary + seamless fallback)
  2. Configurable geopolitical/news Sorani glossary, RTL punctuation & URL preservation
  3. Strengthened post-translation validator + 1x stricter-prompt retry + safe fallback
  4. Persistent SQLite translation caching keyed by source hash + glossary version
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import pytest

import config
from processing.sorani_glossary import (
    DEFAULT_SORANI_GLOSSARY,
    SoraniGlossary,
    normalize_rtl_punctuation,
)
from processing.translation_validator import (
    build_stricter_retry_prompt,
    validate_sorani_translation,
)
from processing.translator import (
    GEMINI_TRANSLATION_SYSTEM_PROMPT,
    GeminiTranslationProvider,
    GoogleTranslateProvider,
    OpenAICompatibleTranslationProvider,
    TranslationEngine,
    TranslationError,
)
from storage.migrations import run_migrations
from storage.translation_cache import (
    SQLiteTranslationCache,
    compute_translation_cache_key,
)


class _MockResponseContext:
    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, exc_type, exc, tb):
        return False


# ═══════════════════════════════════════════════════════════════════
# 1. Glossary, RTL Punctuation & Journalistic Prompt Enforcement
# ═══════════════════════════════════════════════════════════════════


class TestSoraniGlossaryAndRTL:
    def test_required_geopolitical_terms_in_default_glossary_and_prompt(self):
        expected = {
            "ceasefire": "ئاگربەست",
            "sanctions": "سزا",
            "UN Security Council": "ئەنجوومەنی ئاسایشی نەتەوە یەکگرتووەکان",
            "White House": "کۆشکی سپی",
            "Pentagon": "پنتاگۆن",
            "NATO": "ناتۆ",
        }
        for src, dst in expected.items():
            assert DEFAULT_SORANI_GLOSSARY[src] == dst
            assert dst in GEMINI_TRANSLATION_SYSTEM_PROMPT

    def test_glossary_enforce_replaces_leaked_terms_and_calques_preserving_urls_and_numbers(self):
        glossary = SoraniGlossary(load_env_overrides=False)
        raw = (
            "بەرپرسانی White House و Pentagon لەبارەی ceasefire و NATO قسەیان کرد, "
            "ئایا 1,200 سەرباز دەنێردرێن? "
            "سەرچاوە: https://whitehouse.gov/ceasefire?nato=1&id=2026-12-05"
        )
        cleaned = glossary.enforce(raw)

        assert "کۆشکی سپی" in cleaned
        assert "پنتاگۆن" in cleaned
        assert "ئاگربەست" in cleaned
        assert "ناتۆ" in cleaned
        assert "،" in cleaned
        assert "؟" in cleaned
        # Numbers and URLs must stay intact!
        assert "1,200" in cleaned
        assert "https://whitehouse.gov/ceasefire?nato=1&id=2026-12-05" in cleaned

    def test_glossary_repairs_persian_arabic_variants_and_literal_calques(self):
        glossary = SoraniGlossary(load_env_overrides=False)
        leaked = "خانووی سپی لەبارەی وقف إطلاق النار و آتش‌بس و تحریم‌ها بەیاننامەی بڵاوکردەوە."
        fixed = glossary.enforce(leaked)
        assert "کۆشکی سپی" in fixed
        assert "خانووی سپی" not in fixed
        assert "ئاگربەست" in fixed
        assert "سزاکان" in fixed
        assert "وقف إطلاق النار" not in fixed
        assert "آتش‌بس" not in fixed

    def test_glossary_version_changes_on_override_and_env_override(self, monkeypatch):
        g_base = SoraniGlossary(load_env_overrides=False)
        g_same = SoraniGlossary(load_env_overrides=False)
        g_custom = SoraniGlossary(
            overrides={"strategic corridor": "ڕێڕەوی ستراتیژی"},
            load_env_overrides=False,
        )
        assert g_base.version == g_same.version
        assert g_custom.version != g_base.version
        assert g_custom.terms["strategic corridor"] == "ڕێڕەوی ستراتیژی"

        monkeypatch.setattr(
            config,
            "TRANSLATION_GLOSSARY_OVERRIDES",
            json.dumps({"maritime security": "ئاسایشی دەریایی"}),
        )
        g_env = SoraniGlossary(load_env_overrides=True)
        assert g_env.terms["maritime security"] == "ئاسایشی دەریایی"
        assert g_env.version != g_base.version

    def test_normalize_rtl_punctuation_preserves_urls_and_numeric_commas(self):
        text = "ئایا لە ساڵی 2026 دا، بڕی 15,000 دۆلار خەرج کرا? بەڵێ, بڕوانە https://example.com/a?x=1,2"
        out = normalize_rtl_punctuation(text)
        assert "کرا؟" in out
        assert "بەڵێ،" in out
        assert "15,000" in out
        assert "https://example.com/a?x=1,2" in out


# ═══════════════════════════════════════════════════════════════════
# 2. Post-Translation Validator Edge Cases
# ═══════════════════════════════════════════════════════════════════


class TestPostTranslationValidator:
    def test_accepts_clean_sorani_with_proper_nouns_numbers_dates_and_urls(self):
        headline = "کۆشکی سپی لە ٢٠٢٦-١٢-٠٥ سزای نوێی بەسەر کۆمپانیا سەربازییەکاندا سەپاند"
        summary = (
            "وەزارەتی خەزێنەی ئەمریکا ڕایگەیاند، ١٢ کۆمپانیا خراونەتە لیستی سزاکانەوە. "
            "بەپێی ڕاگەیێندراوەکە لە https://treasury.gov/news/2026 ئەم هەنگاوە دوای کۆبوونەوەی ناتۆ دێت."
        )
        assert validate_sorani_translation(headline, is_headline=True).is_valid is True
        assert validate_sorani_translation(summary, is_headline=False).is_valid is True

    @pytest.mark.parametrize(
        "bad_text,is_headline,expected_reason",
        [
            ("", True, "empty_output"),
            ("   ", True, "empty_output"),
            ("سەردێڕی یەکەم\nسەردێڕی دووەم", True, "multiline_headline"),
            ("هەواڵی گرنگ لە {{city}} بڵاوکرایەوە", True, "corrupted_placeholder"),
            ("سەردێڕی {title} بۆ ئەمڕۆ", True, "corrupted_placeholder"),
            ("لێرە __PLACEHOLDER_1__ هەیە لە هەولێر", False, "corrupted_placeholder"),
            ("هەواڵی [TODO] لەبارەی ئاگربەستەوە", False, "corrupted_placeholder"),
            ("<untrusted_article_data>هەواڵی هەولێر</untrusted_article_data>", False, "prompt_leakage"),
            ("```json\n{\"title\": \"هەواڵ\"}\n```", False, "markdown_fence_leak"),
            ("As an AI, I cannot translate this هەواڵی کوردی", False, "llm_refusal_or_meta_text"),
            ("بەپێی ڕاپۆرتێک according to senior officials لە هەولێر کۆبوونەوە کرا.", False, "untranslated_latin_phrase"),
            ("US White House announces major new sanctions package هەولێر", False, "excessive_untranslated_latin"),
            ("هێزەکانی ڕووسیا لە Москва کۆبوونەوە.", False, "wrong_script"),
            ("ئەمڕۆ لە 北京 کۆبوونەوەی ئاسایش بەڕێوەچوو.", False, "wrong_script"),
            ("أعلنت وزارة الدفاع العراقية اليوم عن اجتماع أمني عاجل في بغداد", False, "failed_sorani_script_or_language_gate"),
            ("وزارت دفاع ایران امروز در تهران درباره آتش‌بس گزارش داد", False, "failed_sorani_script_or_language_gate"),
            ("سەرچاوە لە https: //example.com/news بڵاوکرایەوە لە هەولێر", False, "corrupted_url"),
        ],
    )
    def test_rejects_broken_outputs(self, bad_text: str, is_headline: bool, expected_reason: str):
        res = validate_sorani_translation(bad_text, is_headline=is_headline)
        assert res.is_valid is False
        assert expected_reason in res.reasons

    def test_build_stricter_retry_prompt_includes_reasons(self):
        strict = build_stricter_retry_prompt("BASE PROMPT", ("headline:excessive_untranslated_latin",))
        assert "BASE PROMPT" in strict
        assert "STRICT RETRY CORRECTION" in strict
        assert "headline:excessive_untranslated_latin" in strict


# ═══════════════════════════════════════════════════════════════════
# 3. Tiered LLM Providers, Strict Retry & Seamless Fallback
# ═══════════════════════════════════════════════════════════════════


class TestTieredLLMAndFallback:
    @pytest.mark.asyncio
    async def test_openai_compatible_primary_success_and_glossary_enforcement(self):
        engine = TranslationEngine(
            llm_enabled=True,
            llm_provider="openai",
            llm_api_key="sk-test-openai-123",
            llm_base_url="https://api.example-llm.test/v1/chat/completions",
            llm_model="gpt-4o-mini",
            llm_timeout_seconds=12.0,
            gemini_api_key="",
            delay=0.0,
        )
        assert [p.name for p in engine.providers] == ["OpenAICompatibleLLM", "GoogleTranslate"]
        assert engine.openai_provider is not None

        mock_resp = AsyncMock(
            status=200,
            json=AsyncMock(
                return_value={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "title": "White House لەبارەی ceasefire ڕاگەیێندراوی بڵاوکردەوە",
                                        "summary": (
                                            "بەرپرسانی Pentagon ڕایانگەیاند, گفتوگۆکانی ناتۆ بەردەوامن. "
                                            "لە کۆبوونەوەکەدا سزای نوێ تاوتوێ کرا و هەنگاوی داهاتوو دیاری کرا."
                                        ),
                                        "event_key": "white_house_ceasefire_talks",
                                        "event_entities": ["white_house", "nato", "ceasefire"],
                                    }
                                )
                            }
                        }
                    ]
                }
            ),
        )
        mock_session = MagicMock()
        mock_session.closed = False
        mock_session.post = MagicMock(return_value=_MockResponseContext(mock_resp))

        with patch.object(
            engine.openai_provider, "_get_session", new_callable=AsyncMock, return_value=mock_session
        ), patch.object(
            engine._google_fallback, "translate", new_callable=AsyncMock
        ) as mock_google:
            title, summary = await engine.translate_article(
                title="White House issues statement on ceasefire",
                summary="Pentagon officials said NATO discussions continue on new sanctions.",
            )

        assert "کۆشکی سپی" in title
        assert "ئاگربەست" in title
        assert "پنتاگۆن" in summary
        assert "ڕایانگەیاند،" in summary  # ASCII comma converted to RTL comma
        assert engine.last_event_metadata["event_key"] == "white_house_ceasefire_talks"
        mock_google.assert_not_called()
        call_args, call_kwargs = mock_session.post.call_args
        assert call_args[0] == "https://api.example-llm.test/v1/chat/completions"
        assert call_kwargs["headers"]["Authorization"] == "Bearer sk-test-openai-123"
        assert call_kwargs["json"]["model"] == "gpt-4o-mini"

    @pytest.mark.asyncio
    async def test_validation_failure_triggers_single_stricter_retry_and_succeeds(self):
        provider = GeminiTranslationProvider(
            api_key="gem_retry_key",
            base_backoff=0.0,
            max_validation_retries=1,
        )

        # Attempt 1: broken output with corrupted placeholder & untranslated Latin phrase
        bad_payload = {
            "title": "هەواڵی گرنگ {{placeholder}} in Washington",
            "summary": "This is completely untranslated English summary text.",
        }
        # Attempt 2 (after stricter prompt): valid Sorani output
        good_payload = {
            "title": "ئەنجوومەنی ئاسایشی نەتەوە یەکگرتووەکان لەسەر ئاگربەست کۆدەبێتەوە",
            "summary": (
                "نوێنەرانی وڵاتانی ئەندام لە نیویۆرک کۆبوونەوەیەکی بەپەلەیان ساز کرد. "
                "لە دانیشتنەکەدا پرسی ئاگربەست و هاوکاریی مرۆیی تاوتوێ کران."
            ),
            "event_key": "unsc_ceasefire_session",
            "event_entities": ["unsc", "ceasefire"],
        }

        with patch.object(
            provider._client,
            "generate_json",
            new_callable=AsyncMock,
            side_effect=[bad_payload, good_payload],
        ) as mock_gen:
            title, summary = await provider.translate_article(
                title="UN Security Council meets on ceasefire",
                summary="Member states convened an urgent meeting in New York on ceasefire and aid.",
            )

        assert mock_gen.await_count == 2
        # Attempt 1 used base prompt; Attempt 2 appended STRICT RETRY CORRECTION
        prompt_attempt_1 = mock_gen.call_args_list[0].kwargs["system_prompt"]
        prompt_attempt_2 = mock_gen.call_args_list[1].kwargs["system_prompt"]
        assert "STRICT RETRY CORRECTION" not in prompt_attempt_1
        assert "STRICT RETRY CORRECTION" in prompt_attempt_2
        assert "ئەنجوومەنی ئاسایشی نەتەوە یەکگرتووەکان" in title
        assert "ئاگربەست" in summary

    @pytest.mark.asyncio
    async def test_falls_back_safely_to_google_when_llm_fails_validation_twice(self):
        engine = TranslationEngine(
            gemini_api_key="gem_key",
            base_backoff=0.0,
            delay=0.0,
            max_validation_retries=1,
        )
        broken_payload = {
            "title": "Untranslated English Headline Still Here",
            "summary": "Still broken untranslated English body.",
        }

        with patch.object(
            engine._gemini_provider._client,
            "generate_json",
            new_callable=AsyncMock,
            side_effect=[broken_payload, broken_payload],
        ) as mock_gen, patch.object(
            engine._google_fallback,
            "translate",
            new_callable=AsyncMock,
            side_effect=[
                "کۆشکی سپی سزای نوێی ڕاگەیاند",
                "وەزارەتی دەرەوەی ئەمریکا بڕیاری سەپاندنی سزای نوێی بڵاوکردەوە.",
            ],
        ) as mock_google:
            title, summary = await engine.translate_article(
                title="White House announces new sanctions",
                summary="US State Department announced a new sanctions package.",
            )

        assert mock_gen.await_count == 2  # initial + 1 stricter retry
        assert mock_google.await_count == 2  # title + summary fallback
        assert title == "کۆشکی سپی سزای نوێی ڕاگەیاند"
        assert "سزای نوێی" in summary

    @pytest.mark.asyncio
    async def test_llm_disabled_skips_llm_and_uses_google_fallback_directly(self):
        engine = TranslationEngine(
            llm_enabled=False,
            gemini_api_key="gem_should_not_be_called",
            llm_api_key="sk_should_not_be_called",
            llm_base_url="https://api.example.test/v1/chat/completions",
            delay=0.0,
        )
        assert [p.name for p in engine.providers] == ["GoogleTranslate"]

        with patch.object(
            engine._gemini_provider, "translate_article", new_callable=AsyncMock
        ) as mock_gem, patch.object(
            engine._google_fallback,
            "translate",
            new_callable=AsyncMock,
            side_effect=[
                "کۆبوونەوەی ناتۆ لە برۆکسل دەستیپێکرد",
                "وەزیرانی بەرگریی وڵاتانی ناتۆ لە برۆکسل کۆبوونەوە.",
            ],
        ) as mock_google:
            title, summary = await engine.translate_article(
                "NATO summit begins in Brussels",
                "NATO defense ministers gathered in Brussels.",
            )

        mock_gem.assert_not_called()
        assert mock_google.await_count == 2
        assert "ناتۆ" in title
        assert "برۆکسل" in summary

    @pytest.mark.asyncio
    async def test_openai_timeout_and_429_seamlessly_fall_back_to_google(self):
        engine = TranslationEngine(
            llm_enabled=True,
            llm_provider="openai",
            llm_api_key="sk-timeout-key",
            llm_base_url="https://api.example.test/v1/chat/completions",
            llm_timeout_seconds=3.0,
            gemini_api_key="",
            delay=0.0,
        )

        # Case 1: Timeout -> fallback
        mock_session_timeout = MagicMock()
        mock_session_timeout.closed = False
        mock_session_timeout.post = MagicMock(side_effect=asyncio.TimeoutError())

        with patch.object(
            engine.openai_provider,
            "_get_session",
            new_callable=AsyncMock,
            return_value=mock_session_timeout,
        ), patch.object(
            engine._google_fallback,
            "translate",
            new_callable=AsyncMock,
            side_effect=[
                "هێرشی ئاسمانی کرایە سەر بنکەیەکی سەربازی",
                "بەرپرسان ڕایانگەیاند هێرشە ئاسمانییەکە زیانی لێکەوتووەتەوە.",
            ],
        ) as mock_google:
            title, summary = await engine.translate_article(
                "Airstrike hits military base",
                "Officials said the airstrike caused damage.",
            )

        assert "هێرشی ئاسمانی" in title
        assert mock_google.await_count == 2

        # Case 2: HTTP 429 rate-limit -> fallback
        resp_429 = AsyncMock(status=429, text=AsyncMock(return_value="Rate limit exceeded"))
        mock_session_429 = MagicMock()
        mock_session_429.closed = False
        mock_session_429.post = MagicMock(return_value=_MockResponseContext(resp_429))

        with patch.object(
            engine.openai_provider,
            "_get_session",
            new_callable=AsyncMock,
            return_value=mock_session_429,
        ), patch.object(
            engine._google_fallback,
            "translate",
            new_callable=AsyncMock,
            side_effect=[
                "دانوستانی ئاگربەست بەردەوامە",
                "شاندە دیپلۆماسییەکان لەسەر مێزی گفتوگۆ کۆبوونەوە.",
            ],
        ) as mock_google_2:
            title2, _ = await engine.translate_article(
                "Ceasefire talks continue",
                "Diplomatic delegations met at the negotiating table.",
            )

        assert "ئاگربەست" in title2
        assert mock_google_2.await_count == 2

    @pytest.mark.asyncio
    async def test_google_provider_falls_back_to_deep_translator_when_aiohttp_fails(self, monkeypatch):
        provider = GoogleTranslateProvider(delay=0.0)
        mock_session = MagicMock()
        mock_session.get = MagicMock(side_effect=asyncio.TimeoutError())

        fake_mod = types.ModuleType("deep_translator")

        class _FakeDeepGoogleTranslator:
            def __init__(self, source="auto", target="ckb"):
                self.source = source
                self.target = target

            def translate(self, text: str) -> str:
                assert self.target == "ckb"
                return "ئەمڕۆ کۆبوونەوەی گرنگ لە هەولێر بەڕێوەچوو"

        fake_mod.GoogleTranslator = _FakeDeepGoogleTranslator
        monkeypatch.setitem(sys.modules, "deep_translator", fake_mod)

        with patch.object(provider, "_get_session", new_callable=AsyncMock, return_value=mock_session):
            out = await provider.translate("Important meeting held in Erbil today")

        assert out == "ئەمڕۆ کۆبوونەوەی گرنگ لە هەولێر بەڕێوەچوو"


# ═══════════════════════════════════════════════════════════════════
# 4. SQLite Translation Caching (Source Hash + Glossary Version)
# ═══════════════════════════════════════════════════════════════════


class TestSQLiteTranslationCache:
    @pytest.mark.asyncio
    async def test_article_cache_hit_avoids_second_llm_call_and_restores_metadata(self, tmp_path):
        db_file = tmp_path / "cache_test.db"
        cache = SQLiteTranslationCache(db_path=db_file)
        engine = TranslationEngine(
            gemini_api_key="gem_cache_key",
            base_backoff=0.0,
            delay=0.0,
            cache=cache,
        )

        mock_llm_res = (
            "کۆشکی سپی سزای نوێی بەسەر ژمارەیەک دامەزراوەدا سەپاند",
            "وەزارەتی خەزێنەی ئەمریکا سزای نوێی ڕاگەیاند و داوای هاوکاریی نێودەوڵەتی کرد.",
        )

        async def fake_llm(title, summary="", is_kurdish=False):
            engine._gemini_provider.last_event_metadata = {
                "event_key": "us_sanctions_update",
                "event_entities": ["white_house", "sanctions"],
            }
            return mock_llm_res

        try:
            with patch.object(
                engine._gemini_provider, "translate_article", side_effect=fake_llm
            ) as mock_call:
                t1, s1 = await engine.translate_article(
                    "White House imposes new sanctions on entities",
                    "US Treasury announced new sanctions and called for international cooperation.",
                )
                assert mock_call.call_count == 1
                assert engine.last_event_metadata["event_key"] == "us_sanctions_update"

                # Reset metadata and translate identical source again -> MUST hit SQLite cache
                engine.last_event_metadata = {"event_key": "", "event_entities": []}
                t2, s2 = await engine.translate_article(
                    "White House   imposes new sanctions on entities",  # whitespace-normalized match
                    "US Treasury announced new sanctions and called for international cooperation.",
                )
                assert mock_call.call_count == 1  # ZERO additional LLM calls!
                assert (t2, s2) == (t1, s1)
                assert engine.last_event_metadata["event_key"] == "us_sanctions_update"
                assert engine.last_event_metadata["event_entities"] == ["white_house", "sanctions"]

            stats = await cache.get_stats()
            assert stats["entries"] == 1
            assert stats["persisted_hits"] == 1
            assert stats["session_hits"] == 1
            assert stats["session_misses"] == 1
        finally:
            await cache.close()

    @pytest.mark.asyncio
    async def test_cache_invalidates_automatically_when_glossary_version_changes(self, tmp_path):
        db_file = tmp_path / "glossary_invalidation.db"
        cache = SQLiteTranslationCache(db_path=db_file)
        g_v1 = SoraniGlossary(overrides={"special envoy": "نێردەی تایبەت"}, load_env_overrides=False)
        g_v2 = SoraniGlossary(overrides={"special envoy": "نوێنەری تایبەت"}, load_env_overrides=False)
        assert g_v1.version != g_v2.version

        key1, hash1 = compute_translation_cache_key("Special envoy visits Erbil", g_v1.version)
        key2, hash2 = compute_translation_cache_key("Special envoy visits Erbil", g_v2.version)
        assert hash1 == hash2
        assert key1 != key2

        engine_v1 = TranslationEngine(gemini_api_key="gem_k", delay=0.0, glossary=g_v1, cache=cache)
        engine_v2 = TranslationEngine(gemini_api_key="gem_k", delay=0.0, glossary=g_v2, cache=cache)

        try:
            with patch.object(
                engine_v1._gemini_provider,
                "translate",
                new_callable=AsyncMock,
                return_value="نێردەی تایبەت سەردانی هەولێری کرد",
            ) as mock_v1:
                out1 = await engine_v1.translate_title("Special envoy visits Erbil")
                out1_cached = await engine_v1.translate_title("Special envoy visits Erbil")
                assert out1 == out1_cached == "نێردەی تایبەت سەردانی هەولێری کرد"
                assert mock_v1.await_count == 1

            # New glossary version MUST miss old cache entry and re-translate
            with patch.object(
                engine_v2._gemini_provider,
                "translate",
                new_callable=AsyncMock,
                return_value="نوێنەری تایبەت سەردانی هەولێری کرد",
            ) as mock_v2:
                out2 = await engine_v2.translate_title("Special envoy visits Erbil")
                assert out2 == "نوێنەری تایبەت سەردانی هەولێری کرد"
                assert mock_v2.await_count == 1
        finally:
            await cache.close()

    @pytest.mark.asyncio
    async def test_cache_respects_ttl_expiration(self, tmp_path):
        db_file = tmp_path / "ttl_test.db"
        cache = SQLiteTranslationCache(db_path=db_file, ttl_hours=1.0)
        try:
            await cache.set_text(
                "Ceasefire begins at dawn",
                "ئاگربەست بەرەبەیان دەست پێدەکات",
                glossary_version="v1:abc",
                provider="Gemini",
            )
            assert (
                await cache.get_text("Ceasefire begins at dawn", glossary_version="v1:abc")
                == "ئاگربەست بەرەبەیان دەست پێدەکات"
            )

            # Backdate entry beyond 1-hour TTL
            expired_iso = (datetime.now(timezone.utc) - timedelta(hours=5)).isoformat()
            conn = await cache._ensure_connected_locked()
            await conn.execute("UPDATE translation_cache SET created_at = ?", (expired_iso,))
            await conn.commit()

            assert await cache.get_text("Ceasefire begins at dawn", glossary_version="v1:abc") is None
        finally:
            await cache.close()

    @pytest.mark.asyncio
    async def test_migration_10_creates_translation_cache_table(self, tmp_path):
        db_file = tmp_path / "legacy_v9.db"
        async with aiosqlite.connect(str(db_file)) as conn:
            await conn.execute("CREATE TABLE articles (id INTEGER PRIMARY KEY)")
            await conn.execute("PRAGMA user_version = 9")
            await conn.commit()

            await run_migrations(conn)

            async with conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='translation_cache'"
            ) as cur:
                row = await cur.fetchone()
            assert row is not None and row[0] == "translation_cache"
