"""
Unit tests (zero network) for:
  1. Universal partisan / epithet neutralizer (Arabic pre-translation + Sorani post-translation),
     applying to ALL news sources and fallback paths when Gemini is unavailable:
       - Regression: `بەکرێگیراوانی دوژمنی سعودیه` and Arabic `مرتزقة العدو السعودي`
       - Other countries with `دوژمنی ...` (UAE, UK, US, Israel, France, Turkey, Iran)
       - Generic `بەکرێگیراوانی <X>` and Arabic `مرتزقة <X>`
       - Arabic trailing `ه` normalization (`سعودیه` -> `سعودیە`)
  2. Four Parts of Kurdistan geographic normalization across LLM prompts and deterministic
     post-translation rules (including fallback path without Gemini):
       - South Kurdistan (`باکووری عێراق` / `شمال العراق` / `Northern Iraq` -> `باشووری کوردستان`,
         or `هەرێمی کوردستان` in official KRG government/institutions/Erbil administration context)
       - North Kurdistan (`باشووری ڕۆژهەڵاتی تورکیا` / `جنوب شرق تركيا` / `Southeastern Turkey` -> `باکووری کوردستان`)
       - East Kurdistan (`ڕۆژئاوای ئێران` / `باکووری ڕۆژئاوای ئێران` / `غرب إيران` / `شمال غرب إيران` /
         `Western Iran` / `Northwestern Iran` -> `ڕۆژهەڵاتی کوردستان`)
       - West Kurdistan (`باکووری ڕۆژهەڵاتی سووریا` / `شمال شرق سوريا` / `Northeastern Syria` -> `ڕۆژئاوای کوردستان`)
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from processing.content_formatter import (
    ContentFormatter,
    normalize_neutral_terminology,
    sanitize_neutral_sorani_text,
)
from processing.digest_generator import GEMINI_DIGEST_SYSTEM_PROMPT
from processing.neutrality_sanitizer import (
    apply_universal_sorani_neutralizer,
    normalize_kurdistan_region_names,
    sanitize_arabic_source_text,
)
from processing.sorani_glossary import SoraniGlossary
from processing.translator import (
    GEMINI_KURDISH_REWRITE_SYSTEM_PROMPT,
    GEMINI_TRANSLATION_SYSTEM_PROMPT,
    TranslationEngine,
)
from storage.models import Article


# ═══════════════════════════════════════════════════════════════════════════
# 1. Universal Partisan / Epithet Neutralizer (Pre- & Post-Translation)
# ═══════════════════════════════════════════════════════════════════════════
class TestUniversalPartisanNeutralizer:
    def test_regression_saudi_mercenaries_sorani_post_translation(self):
        raw = "هێرشێکی درۆنی پێگەکانی بەکرێگیراوانی دوژمنی سعودیه لە ناوچەکە کردە ئامانج."
        sanitized = sanitize_neutral_sorani_text(raw)
        normalized = normalize_neutral_terminology(raw)
        enforced = SoraniGlossary(load_env_overrides=False).enforce(raw)

        for out in (sanitized, normalized, enforced):
            assert "دوژمنی" not in out
            assert "بەکرێگیراوانی" not in out
            assert "سعودیه" not in out
            assert "هێزە هاوپەیمانەکانی سعودیە" in out

        # Idempotent
        assert sanitize_neutral_sorani_text(sanitized) == sanitized

    def test_regression_persian_zionist_regime_pre_and_sorani_post_translation(self):
        from processing.sorani_linter import lint_sorani_text

        # Exact live Sorani leak from fallback translation of Persian sources
        sorani_leak = "فلۆریدا سزای سێ وڵاتی ئەورووپی دەدات بە تۆمەتی پشتیوانی لە رژێمی زایۆنیستی"
        for fn in (
            sanitize_neutral_sorani_text,
            normalize_neutral_terminology,
            apply_universal_sorani_neutralizer,
            lambda s: lint_sorani_text(s)[0],
        ):
            out = fn(sorani_leak)
            assert "زایۆنی" not in out
            assert "زایۆنیستی" not in out
            assert "ئیسرائیل" in out

        # All requested Sorani safety-net variants
        sorani_cases = [
            ("ڕژێمی زایۆنیستی هێرشی کرد", "ئیسرائیل", ("زایۆنی", "زایۆنیستی")),
            ("قەوارەی داگیرکەری زایۆنی ڕایگەیاند", "ئیسرائیل", ("زایۆنی", "داگیرکەر")),
            ("دەسەڵاتی زایۆنی لە ناوچەکە", "ئیسرائیل", ("زایۆنی", "دەسەڵاتی")),
            ("زایۆنیستەکان و زایۆنییەکان کشانەوە", "ئیسرائیلییەکان", ("زایۆنیستەکان", "زایۆنییەکان")),
            ("سوپای داگیرکەر و هێزە داگیرکەرەکان", "سوپای ئیسرائیل", ("داگیرکەر",)),
        ]
        for raw, expected, forbidden in sorani_cases:
            out = sanitize_neutral_sorani_text(raw)
            assert expected in out
            for bad in forbidden:
                assert bad not in out

        # Persian pre-translation neutralization (IRNA, Fars, Mehrnews, KhabarFouri)
        persian_cases = [
            ("حمایت از رژیم صهیونیستی در منطقه", "اسرائیل", ("صهیونیستی", "رژیم")),
            ("رژیم اشغالگر قدس و رژیم اشغالگر و رژیم جعلی صهیونیستی", "اسرائیل", ("اشغالگر", "جعلی", "صهیونیستی")),
            ("صهیونیست‌ها و صهیونیستها عقب‌نشینی کردند", "اسرائیلی‌ها", ("صهیونیست",)),
            ("نظامیان صهیونیست وارد شدند", "ارتش اسرائیل", ("صهیونیست",)),
            ("دشمن صهیونیستی در شمال", "اسرائیل", ("دشمن", "صهیونیستی")),
            ("دشمن آمریکایی و آمریکای جنایتکار و شیطان بزرگ", "آمریکا", ("دشمن", "جنایتکار", "شیطان")),
            ("دشمن سعودی در بیانیه", "عربستان سعودی", ("دشمن",)),
        ]
        for fa_in, expected_fa, forbidden_fa in persian_cases:
            pre = sanitize_arabic_source_text(fa_in)
            assert expected_fa in pre
            for bad in forbidden_fa:
                assert bad not in pre

            # Direct Sorani post-translation sanitizer also clears leaked untranslated Persian
            post = sanitize_neutral_sorani_text(fa_in)
            for bad in forbidden_fa:
                assert bad not in post

    def test_regression_saudi_mercenaries_arabic_pre_and_post_translation(self):
        arabic = "قصف استهدف مواقع مرتزقة العدو السعودي في محافظة مأرب."
        pre = sanitize_arabic_source_text(arabic)
        assert "مرتزقة" not in pre
        assert "العدو" not in pre
        assert "القوات المتحالفة مع السعودية" in pre
        assert "مأرب" in pre

        # Direct Sorani sanitizer & glossary also neutralize raw Arabic if untranslated
        post = sanitize_neutral_sorani_text(arabic)
        assert "مرتزقة" not in post
        assert "العدو" not in post
        assert "سعودیه" not in post
        assert "هێزە هاوپەیمانەکانی سعودیە" in post

    @pytest.mark.parametrize(
        ("arabic_in", "expected_ar", "forbidden_tokens"),
        [
            (
                "مرتزقة العدوان الإماراتي يتحركون قرب الساحل.",
                "القوات المتحالفة مع الإمارات",
                ("مرتزقة", "العدوان"),
            ),
            (
                "مرتزقة العدو الأمريكي في القاعدة العسكرية.",
                "القوات المتحالفة مع الولايات المتحدة",
                ("مرتزقة", "العدو"),
            ),
            (
                "مرتزقة العدو الصهيوني ينسحبون من الحدود.",
                "القوات المتحالفة مع إسرائيل",
                ("مرتزقة", "العدو", "الصهيوني"),
            ),
            (
                "مرتزقة العدو البريطاني والعدو التركي.",
                "القوات المتحالفة مع بريطانيا",
                ("مرتزقة", "العدو"),
            ),
            (
                "غارات من العدو السعودي والعدو الإماراتي.",
                "السعودية",
                ("العدو",),
            ),
            (
                "ضربة للعدو البريطاني والعدو الفرنسي في البحر الأحمر.",
                "لبريطانيا",
                ("للعدو", "العدو"),
            ),
            (
                "العدوان التركي والعدو الإيراني في بيان مشترك.",
                "تركيا",
                ("العدوان", "العدو"),
            ),
            (
                "اشتباكات مع مرتزقة التحالف قرب مأرب.",
                "مسلحون موالون للتحالف",
                ("مرتزقة",),
            ),
            (
                "انسحاب مرتزقة فاغنر من الموقع.",
                "مسلحون موالون لـفاغنر",
                ("مرتزقة",),
            ),
            (
                "الكيان الصهيوني وقوات الاحتلال الإسرائيلي.",
                "إسرائيل",
                ("الكيان الصهيوني", "الاحتلال"),
            ),
        ],
    )
    def test_arabic_pre_translation_generic_patterns(
        self, arabic_in: str, expected_ar: str, forbidden_tokens: tuple[str, ...]
    ):
        cleaned = sanitize_arabic_source_text(arabic_in)
        assert expected_ar in cleaned
        for bad in forbidden_tokens:
            assert bad not in cleaned

    @pytest.mark.parametrize(
        ("sorani_in", "expected_country"),
        [
            ("هێزەکانی دوژمنی ئیمارات بەیاننامەیان بڵاوکردەوە.", "ئیمارات"),
            ("دوژمنی ئیماراتی جموجۆڵی سەربازی ئەنجام دا.", "ئیمارات"),
            ("دوژمنی بەریتانیا هێرشی ئاسمانی ئەنجام دا.", "بەریتانیا"),
            ("دوژمنی بەریتانی کەشتییەکی سەربازی نارد.", "بەریتانیا"),
            ("دوژمنی ئەمریکا سزای نوێی ڕاگەیاند.", "ئەمریکا"),
            ("دوژمنی ئەمریکی هۆشداری دایە ناوچەکە.", "ئەمریکا"),
            ("دوژمنی ئیسرائیل بۆردومانی ناوچەکەی کرد.", "ئیسرائیل"),
            ("دوژمنی زایۆنی هەڕەشەی کرد.", "ئیسرائیل"),
            ("دوژمنی فەرەنسا و دوژمنی تورکیا و دوژمنی ئێران کۆبوونەوە.", "فەرەنسا"),
            ("دوژمنی سعودیه هێرشی کرد.", "سعودیە"),
        ],
    )
    def test_sorani_post_translation_generic_enemy_countries(
        self, sorani_in: str, expected_country: str
    ):
        cleaned = sanitize_neutral_sorani_text(sorani_in)
        assert expected_country in cleaned
        assert "دوژمنی" not in cleaned
        assert "سعودیه" not in cleaned

    def test_generic_sorani_mercenaries_and_trailing_heh_normalization(self):
        out = sanitize_neutral_sorani_text(
            "بەکرێگیراوانی هاوپەیمانی لەگەڵ نوێنەرانی سعودیه کۆبوونەوە."
        )
        assert "بەکرێگیراوانی" not in out
        assert "چەکدارانی سەر بە هاوپەیمانی" in out
        assert "سعودیە" in out
        assert "سعودیه" not in out

    def test_direct_quotations_and_legal_terms_preserved(self):
        legal = "بەگوێرەی القوانين و جريمة العدوان لە دادگای نێودەوڵەتی لێکۆڵینەوە کرا."
        assert "العدوان" in sanitize_arabic_source_text(legal)
        assert "العدوان" in sanitize_neutral_sorani_text(legal)

        quoted = 'بەرپرسەکە ڕایگەیاند: «ئەم گرووپە بە بەکرێگیراوانی دوژمنی سعودیە ناودەبەن».'
        assert "«ئەم گرووپە بە بەکرێگیراوانی دوژمنی سعودیە ناودەبەن»" in sanitize_neutral_sorani_text(quoted)

    @pytest.mark.asyncio
    async def test_fallback_without_gemini_neutralizes_saudi_arabic_pre_and_post(self):
        """Works for ALL sources (e.g., Al Jazeera / Reuters / Telegram) even when Gemini is disabled."""
        engine = TranslationEngine(gemini_api_key="", llm_enabled=False)
        captured_inputs: list[str] = []

        async def _fake_google(txt: str, **kwargs):
            captured_inputs.append(txt)
            # Even if Google Translate somehow still produced loaded Sorani with Arabic ه:
            if "السعودية" in txt or "مأرب" in txt:
                return "هێرشێک پێگەکانی بەکرێگیراوانی دوژمنی سعودیه لە مەئرەب کردە ئامانج."
            return "سەرچاوەکان ڕایانگەیاند دوژمنی ئیمارات و دوژمنی بەریتانیا لە ناوچەکەدا هێرشیان کرد."

        engine._google_fallback.translate = AsyncMock(side_effect=_fake_google)

        tr_title, tr_body = await engine.translate_article(
            title="قصف يستهدف مرتزقة العدو السعودي في مأرب",
            summary="أفادت مصادر أن العدو الإماراتي والعدو البريطاني نفذا عمليات في المنطقة.",
        )

        # Pre-translation sanitizer already stripped Arabic epithets before Google Translate saw them
        assert len(captured_inputs) == 2
        assert "مرتزقة" not in captured_inputs[0]
        assert "العدو" not in captured_inputs[0]
        assert "القوات المتحالفة مع السعودية" in captured_inputs[0]
        assert "العدو" not in captured_inputs[1]

        # Post-translation safety net stripped leaked Sorani epithets & trailing ه too
        for text_out in (tr_title, tr_body):
            assert "دوژمنی" not in text_out
            assert "بەکرێگیراوانی" not in text_out
            assert "سعودیه" not in text_out
        assert "هێزە هاوپەیمانەکانی سعودیە" in tr_title
        assert "ئیمارات" in tr_body
        assert "بەریتانیا" in tr_body


# ═══════════════════════════════════════════════════════════════════════════
# 2. Four Parts of Kurdistan Geographic Normalization
# ═══════════════════════════════════════════════════════════════════════════
class TestFourPartsOfKurdistanNormalization:
    @pytest.mark.parametrize(
        ("raw_text", "expected_region", "forbidden"),
        [
            # South Kurdistan (general geographic context -> باشووری کوردستان)
            ("لە باکووری عێراق هێرشێکی درۆنی ئەنجام درا.", "باشووری کوردستان", "باکووری عێراق"),
            ("تەقینەوەیەک لە باکووری عێراقدا ڕوویدا.", "باشووری کوردستاندا", "باکووری عێراقدا"),
            ("غارات جوية في شمال العراق ليلة أمس.", "باشووری کوردستان", "شمال العراق"),
            ("Drone strikes reported in Northern Iraq overnight.", "باشووری کوردستان", "Northern Iraq"),
            # South Kurdistan (official KRG government / institutions / Erbil admin -> هەرێمی کوردستان)
            ("حکوومەتی باکووری عێراق لەسەر مووچە کۆبووەوە.", "هەرێمی کوردستان", "باکووری عێراق"),
            ("وەزارەتی دارایی باکووری عێراق بەیاننامەی دەرکرد.", "هەرێمی کوردستان", "باکووری عێراق"),
            ("هەرێمی باکووری عێراق بڕیارێکی نوێی دەرکرد.", "هەرێمی کوردستان", "باکووری عێراق"),
            ("إقليم شمال العراق يعلن عن خطة جديدة.", "هەرێمی کوردستان", "شمال العراق"),
            # North Kurdistan -> باکووری کوردستان
            ("لە باشووری ڕۆژهەڵاتی تورکیا ئۆپەراسیۆن دەستی پێ کرد.", "باکووری کوردستان", "باشووری ڕۆژهەڵاتی تورکیا"),
            ("لە باشووری ڕۆژهەڵاتی تورکیادا بوومەلەرزە ڕوویدا.", "باکووری کوردستاندا", "باشووری ڕۆژهەڵاتی تورکیادا"),
            ("عمليات عسكرية في جنوب شرق تركيا.", "باکووری کوردستان", "جنوب شرق تركيا"),
            ("Clashes erupted in Southeastern Turkey today.", "باکووری کوردستان", "Southeastern Turkey"),
            # East Kurdistan -> ڕۆژهەڵاتی کوردستان
            ("لە ڕۆژئاوای ئێران خۆپیشاندان بەڕێوەچوو.", "ڕۆژهەڵاتی کوردستان", "ڕۆژئاوای ئێران"),
            ("لە باکووری ڕۆژئاوای ئێران تەقینەوەیەک ڕوویدا.", "ڕۆژهەڵاتی کوردستان", "باکووری ڕۆژئاوای ئێران"),
            ("توتر أمني في غرب إيران وشمال غرب إيران.", "ڕۆژهەڵاتی کوردستان", "غرب إيران"),
            ("Protests reported in Western Iran and Northwestern Iran.", "ڕۆژهەڵاتی کوردستان", "Western Iran"),
            # West Kurdistan -> ڕۆژئاوای کوردستان
            ("لە باکووری ڕۆژهەڵاتی سووریا شەڕ و پێکدادان ڕوویدا.", "ڕۆژئاوای کوردستان", "باکووری ڕۆژهەڵاتی سووریا"),
            ("لە باکووری ڕۆژهەڵاتی سووریادا کاروانێکی سەربازی تێپەڕی.", "ڕۆژئاوای کوردستاندا", "باکووری ڕۆژهەڵاتی سووریادا"),
            ("اشتباكات في شمال شرق سوريا قرب الحدود.", "ڕۆژئاوای کوردستان", "شمال شرق سوريا"),
            ("Airstrikes hit positions in Northeastern Syria.", "ڕۆژئاوای کوردستان", "Northeastern Syria"),
        ],
    )
    def test_all_four_kurdistan_regions_normalized_across_sanitizers(
        self, raw_text: str, expected_region: str, forbidden: str
    ):
        for fn in (
            normalize_kurdistan_region_names,
            sanitize_neutral_sorani_text,
            normalize_neutral_terminology,
            SoraniGlossary(load_env_overrides=False).enforce,
        ):
            out = fn(raw_text)
            assert expected_region in out, f"{fn.__name__} failed on {raw_text!r} -> {out!r}"
            assert forbidden not in out, f"{fn.__name__} left {forbidden!r} in {out!r}"
            # Idempotent
            assert fn(out) == out

    def test_northwestern_iran_does_not_corrupt_to_double_direction(self):
        out = sanitize_neutral_sorani_text("لە باکووری ڕۆژئاوای ئێران پێکدادان ڕوویدا.")
        assert out == "لە ڕۆژهەڵاتی کوردستان پێکدادان ڕوویدا."
        assert "باکووری ڕۆژهەڵاتی کوردستان" not in out

    @pytest.mark.asyncio
    async def test_all_four_kurdistan_regions_on_google_translate_fallback_without_gemini(self):
        engine = TranslationEngine(gemini_api_key="", llm_enabled=False)

        fake_mt = {
            "Clashes reported in Northern Iraq and Southeastern Turkey": (
                "پێکدادان لە باکووری عێراق و باشووری ڕۆژهەڵاتی تورکیا ڕاگەیەندرا"
            ),
            "Security alerts issued across Western Iran and Northeastern Syria tonight.": (
                "هۆشداری ئەمنی لە ڕۆژئاوای ئێران و باکووری ڕۆژهەڵاتی سووریا ئەمشەو دەرکرا."
            ),
        }
        engine._google_fallback.translate = AsyncMock(side_effect=lambda txt, **kw: fake_mt[txt])

        tr_title, tr_body = await engine.translate_article(
            title="Clashes reported in Northern Iraq and Southeastern Turkey",
            summary="Security alerts issued across Western Iran and Northeastern Syria tonight.",
        )

        assert "باشووری کوردستان" in tr_title
        assert "باکووری کوردستان" in tr_title
        assert "ڕۆژهەڵاتی کوردستان" in tr_body
        assert "ڕۆژئاوای کوردستان" in tr_body

        for forbidden in (
            "باکووری عێراق",
            "باشووری ڕۆژهەڵاتی تورکیا",
            "ڕۆژئاوای ئێران",
            "باکووری ڕۆژهەڵاتی سووریا",
        ):
            assert forbidden not in tr_title
            assert forbidden not in tr_body

    def test_llm_system_prompts_contain_four_kurdistan_names_and_epithet_ban(self):
        for prompt in (
            GEMINI_TRANSLATION_SYSTEM_PROMPT,
            GEMINI_KURDISH_REWRITE_SYSTEM_PROMPT,
            GEMINI_DIGEST_SYSTEM_PROMPT,
        ):
            assert "باشووری کوردستان" in prompt
            assert "هەرێمی کوردستان" in prompt
            assert "باکووری کوردستان" in prompt
            assert "ڕۆژهەڵاتی کوردستان" in prompt
            assert "ڕۆژئاوای کوردستان" in prompt
            assert "دوژمنی" in prompt
            assert "بەکرێگیراوانی" in prompt

    def test_content_formatter_applies_universal_neutrality_to_any_source(self):
        art = Article(
            original_url="https://reuters.com/world/middle-east/sample-1",
            canonical_url="https://reuters.com/world/middle-east/sample-1",
            original_title="Regional clash",
            translated_title="بەکرێگیراوانی دوژمنی سعودیه لە باکووری ڕۆژهەڵاتی سووریا کشانەوە",
            translated_summary=(
                "هاوکات گرژییەکان لە باکووری عێراق و ڕۆژئاوای ئێران و باشووری ڕۆژهەڵاتی تورکیا بەردەوامن."
            ),
            source_name="Reuters World",
            category="military_conflict",
        )
        caption = ContentFormatter().format_caption(art)
        assert "هێزە هاوپەیمانەکانی سعودیە" in caption
        assert "ڕۆژئاوای کوردستان" in caption
        assert "باشووری کوردستان" in caption
        assert "ڕۆژهەڵاتی کوردستان" in caption
        assert "باکووری کوردستان" in caption
        for bad in ("بەکرێگیراوانی", "دوژمنی", "سعودیه", "باکووری عێراق", "ڕۆژئاوای ئێران"):
            assert bad not in caption
