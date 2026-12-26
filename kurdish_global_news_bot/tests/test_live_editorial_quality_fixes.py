"""
Unit tests (100% mocked, zero network) for live @KurdishGlobalNews editorial,
translation, Sorani linter, flag, sports/archive filter, OpenRouter wiring, and
strict GEMINI_EXHAUSTED breaking-only fallback fixes.
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import config
from config import ArticleStatus
from core.importance_ranker import (
    ImportanceRanker,
    check_blocked_topic,
    is_strictly_military_or_political,
)
from core.pipeline import ArticlePipeline
from core.source_verifier import compute_corroboration, needs_rumor_shield
from monitoring.health import HealthMonitor
from monitoring.metrics import Metrics
from processing.card_generator import NewsCardGenerator, detect_country_flag_emoji
from processing.content_formatter import (
    TIER3_ATTRIBUTION_PREFIX,
    ContentFormatter,
    extract_article_country_flags,
    extract_country_flags,
)
from processing.openrouter_client import OpenRouterClient
from processing.sorani_glossary import SoraniGlossary
from processing.sorani_linter import (
    check_final_neutrality_guard,
    check_foreign_token_leak,
    detect_untranslated_persian_arabic,
    has_dangling_headline_preposition,
    lint_sorani_article,
    lint_sorani_text,
    normalize_numerals_to_ascii,
)
from processing.translation_validator import validate_sorani_translation
from processing.translator import (
    GEMINI_KURDISH_REWRITE_SYSTEM_PROMPT,
    GEMINI_SINGLE_PASS_EVAL_AND_TRANSLATE_PROMPT,
    GEMINI_TRANSLATION_SYSTEM_PROMPT,
    GoogleTranslateProvider,
    TranslationEngine,
    TranslationError,
    check_valid_sorani_output,
    is_known_non_kurdish_source,
    is_native_sorani_article,
    is_valid_sorani_output,
    normalize_sorani_chars,
    normalize_sorani_orthography,
    protect_pre_translation_terms,
    strip_pre_translation_prefixes,
)
from storage.database import Database
from storage.models import Article
from tg_bot.publisher import TelegramPublisher


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_article(
    *,
    title: str,
    summary: str = "",
    url: str = "https://t.me/SabrenNewss/9911",
    source_name: str = "Sabereen News",
    category: str = "military_conflict",
    score: float = 8.2,
    is_breaking: bool = False,
    translated_title: str = "",
    translated_summary: str = "",
) -> Article:
    ts = _now_iso()
    return Article(
        original_url=url,
        canonical_url=Article.canonicalize_url(url),
        original_title=title,
        normalized_title=Article.normalize_title(title),
        original_summary=summary or title,
        translated_title=translated_title,
        translated_summary=translated_summary,
        source_name=source_name,
        category=category,
        importance_score=score,
        is_breaking=is_breaking,
        publication_date=ts,
        discovered_at=ts,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 1. Country/Entity Grounding, Bilingual Glosses & Sorani `که` Normalization
# ═══════════════════════════════════════════════════════════════════════════
class TestEditorialEntityGroundingAndSoraniLinter:
    def test_prompts_explicitly_forbid_hallucinated_countries_and_bilingual_glosses(self):
        for prompt in (GEMINI_TRANSLATION_SYSTEM_PROMPT, GEMINI_SINGLE_PASS_EVAL_AND_TRANSLATE_PROMPT):
            assert "عێراق" in prompt and "Yemen" in prompt
            assert "مسیر یان ڕێڕەو" in prompt

    def test_yemen_only_article_strips_hallucinated_iraq_and_removes_iraq_flag(self):
        yemen_src_title = "قوات الحكومة اليمنية تتقدم في تعز بعد اشتباكات مع الحوثيين"
        yemen_src_summary = "أفادت مصادر عسكرية في اليمن باندلاع مواجهات عنيفة في محافظة تعز ضد مسلحي الحوثي."
        hallucinated_ku_title = "هێزەکانی عێراق و یەمەن لە تەعز ڕووبەڕووی حووسییەکان بوونەوە"
        yemen_ku_summary = (
            "هێزەکانی حکوومەتی یەمەن لە پارێزگای تەعز پێشڕەوییان کرد و لەگەڵ چەکدارانی حووسی ڕووبەڕوو بوونەوە."
        )

        lint_res = lint_sorani_article(
            hallucinated_ku_title,
            yemen_ku_summary,
            source_title=yemen_src_title,
            source_summary=yemen_src_summary,
        )
        assert "عێراق" not in lint_res.title
        assert "هێزەکانی یەمەن" in lint_res.title
        assert "hallucinated_country_stripped:iraq" in lint_res.fixes_applied

        art = _make_article(
            title=yemen_src_title,
            summary=yemen_src_summary,
            translated_title=hallucinated_ku_title,
            translated_summary=yemen_ku_summary,
            source_name="Al Jazeera",
        )
        flags = extract_article_country_flags(
            art,
            clean_title=art.translated_title,
            clean_summary=art.translated_summary,
        )
        assert flags == "🇾🇪"
        assert "🇮🇶" not in flags

        caption = ContentFormatter().format_caption(art)
        assert "🇮🇶" not in caption
        assert "عێراق" not in caption
        assert caption.startswith("🇾🇪 <b>هێزەکانی یەمەن")
        assert NewsCardGenerator()._resolve_article_flag_emoji(art) == "🇾🇪"

    def test_cleans_bilingual_masir_gloss_and_standalone_masir(self):
        cleaned, fixes = lint_sorani_text("هێزەکان پێنج مسیر یان ڕێڕەوی سەرەکییان لە ناوچەکە کۆنترۆڵ کرد.")
        assert "پێنج ڕێڕەوی" in cleaned
        assert "مسیر" not in cleaned
        assert "bilingual_masir_yan_reraw" in fixes

        cleaned_single, _ = lint_sorani_text("ئەم مسیر ستراتیژییە بۆ گواستنەوە گرنگە.")
        assert "ئەم ڕێڕەو ستراتیژییە" in cleaned_single
        assert "مسیر" not in cleaned_single

    def test_normalizes_standalone_persian_arabic_keh_beh_leh_to_sorani(self):
        raw = "سەرچاوەکان ڕایانگەیاند که هێزەکان له ناوچەکەدا به خێرایی جێگیر کراون."
        cleaned, fixes = lint_sorani_text(raw)
        assert " که " not in f" {cleaned} "
        assert " له " not in f" {cleaned} "
        assert " به " not in f" {cleaned} "
        assert "ڕایانگەیاند کە هێزەکان لە ناوچەکەدا بە خێرایی" in cleaned
        assert "standalone_persian_heh_particle_to_sorani_ae" in fixes


# ═══════════════════════════════════════════════════════════════════════════
# 2. Untranslated Persian/Arabic Hard Gate & Raw Domain Watermark Stripping
# ═══════════════════════════════════════════════════════════════════════════
class TestUntranslatedPersianGateAndDomains:
    @pytest.mark.asyncio
    async def test_persian_mehrnews_half_translated_leak_aborts_publishing_and_strips_domains(self, tmp_path):
        half_persian_title = "سفر به قلب شەڕ موشکی و قهرمانانی که رویای دشمن را بر باد دادند"
        half_persian_body = (
            "گزارش ویژه از نیروهای موشکی که در میدان نبرد حضور داشتند.\n"
            "mehrnews.com\n"
            "https://www.tasnimnews.com/fa/news/1403/123"
        )

        leaked, markers = detect_untranslated_persian_arabic(half_persian_title)
        assert leaked is True
        assert len(markers) >= 3

        lint_res = lint_sorani_article(half_persian_title, half_persian_body)
        assert lint_res.has_untranslated_leakage is True
        assert "mehrnews.com" not in lint_res.summary
        assert "tasnimnews.com" not in lint_res.summary
        assert validate_sorani_translation(half_persian_title, is_headline=True).is_valid is False

        # Verify ArticlePipeline hard-aborts publishing before Telegram
        db = Database(str(tmp_path / "persian_gate.db"))
        await db.connect()
        try:
            mock_bot = AsyncMock()
            publisher = TelegramPublisher()
            publisher._channel_id = "@KurdishGlobalNews"
            publisher._bot = mock_bot

            pipeline = ArticlePipeline(db, publisher, HealthMonitor(), Metrics())
            art = _make_article(
                title="سفر به قلب جنگ موشکی",
                summary=half_persian_body,
                translated_title=half_persian_title,
                translated_summary="هێزەکانی مووشەکی لە ناوچەکەدا جێگیر کران.\nfarsnews.ir\nirna.ir",
                url="https://t.me/Mehrnews/5511",
                source_name="Mehrnews",
            )
            art.id = await db.insert_article(art)

            ok = await pipeline._publish_immediately(art)
            assert ok is False
            mock_bot.send_message.assert_not_called()
            mock_bot.send_photo.assert_not_called()
            saved = await db.get_article_by_canonical_url(art.canonical_url)
            assert saved is not None and saved.status == ArticleStatus.RETRY_PENDING
        finally:
            await db.close()


# ═══════════════════════════════════════════════════════════════════════════
# 3. Pre-Translation BREAKING Strip, Truth Social, Duplicate Words & Dangling Tail
# ═══════════════════════════════════════════════════════════════════════════
class TestPreTranslationAndFallbackGlitches:
    @pytest.mark.asyncio
    async def test_breaking_prefix_stripped_before_google_translate_never_produces_shkandin(self):
        assert strip_pre_translation_prefixes("BREAKING | Explosion rocks military port") == "Explosion rocks military port"
        assert strip_pre_translation_prefixes("URGENT: Missile intercepted over Red Sea") == "Missile intercepted over Red Sea"
        assert strip_pre_translation_prefixes("JUST IN: Emergency UN meeting called") == "Emergency UN meeting called"
        assert strip_pre_translation_prefixes("عاجل | قصف مدفعي في المنطقة") == "قصف مدفعي في المنطقة"
        assert strip_pre_translation_prefixes("فوری: صدای انفجار در بندر") == "صدای انفجار در بندر"

        gt = GoogleTranslateProvider(delay=0.0)
        sent_chunks: list[str] = []

        async def _fake_chunk(chunk: str, source_lang: str = "auto", target_lang: str = "ckb") -> str:
            sent_chunks.append(chunk)
            assert "BREAKING" not in chunk
            assert "ترووس سۆشیاڵ" in chunk
            return "شکاندن | دۆناڵد ترەمپ لە ترووس سۆشیاڵ پەیامێکی بڵاوکردەوە"

        with patch.object(gt, "_translate_chunk", side_effect=_fake_chunk):
            out = await gt.translate("BREAKING | Donald Trump posted a message on Truth Social")

        assert len(sent_chunks) == 1
        assert "شکاندن" not in out
        assert "ترووس سۆشیاڵ" in out

    def test_truth_social_glossary_duplicate_words_and_dangling_preposition_headline(self):
        glossary = SoraniGlossary(load_env_overrides=False)
        enforced = glossary.enforce("ترەمپ لەسەر Truth Social و ڕاستیی کۆمەڵایەتی لێدوانی دا.")
        assert enforced.count("ترووس سۆشیاڵ") == 2

        cleaned_dup, fixes = lint_sorani_text("پیرۆزبایی جەژنی جەژنی لە هاووڵاتییان کرا و وردە وردە ئاسایی بووەوە.")
        assert "جەژنی جەژنی" not in cleaned_dup
        assert "پیرۆزبایی جەژنی لە" in cleaned_dup
        assert "وردە وردە" in cleaned_dup
        assert "duplicate_consecutive_word_cleaned" in fixes

        # Dangling preposition headline rejected when unhealed, repaired when summary has full sentence
        dangling_h = "سەرۆکی ئەمریکا پەیامێکی نوێی ئاراستەی وڵاتان کرد جگە لە"
        assert has_dangling_headline_preposition(dangling_h) is True
        val_bad = validate_sorani_translation(dangling_h, is_headline=True)
        assert val_bad.is_valid is False
        assert "dangling_preposition_headline" in val_bad.reasons

        repaired = lint_sorani_article(
            dangling_h,
            "سەرۆکی ئەمریکا پەیامێکی نوێی ئاراستەی وڵاتان کرد جگە لە کۆریای باکوور. بەرپرسان کاردانەوەیان نیشان دا.",
            source_title="US President sent a new message to countries except North Korea",
        )
        assert has_dangling_headline_preposition(repaired.title) is False
        assert "جگە لە کۆریای باکوور" in repaired.title


# ═══════════════════════════════════════════════════════════════════════════
# 4. Sports Shield (Above Military Override), Non-News & Archive/Tribute Filters
# ═══════════════════════════════════════════════════════════════════════════
class TestSportsReligiousSchoolAndArchiveFilters:
    @pytest.mark.parametrize(
        "sports_title,sports_summary",
        [
            (
                "حمله پرسپولیس برای جذب ستاره جدید در نقل و انتقالات",
                "باشگاه پرسپولیس تهران نامه رسمی برای جذب بازیکن فوتبال ارسال کرد.",
            ),
            (
                "پێرسپۆلیس و ئیستقلال هێرشی نوێ دەستپێدەکەن لە خولی تۆپی پێ",
                "یانەکە هەوڵی گواستنەوەی سەردار ئازموون دەدات.",
            ),
            (
                "FC Dynamo sends Official Letter of Interest to sign Sardar Azmoun",
                "The football club launched an aggressive bid before the transfer deadline.",
            ),
        ],
    )
    def test_persepolis_and_club_sports_blocked_even_with_metaphorical_attack(
        self, sports_title: str, sports_summary: str
    ):
        art = _make_article(title=sports_title, summary=sports_summary)
        blocked = check_blocked_topic(art)
        assert blocked is not None and "sports" in blocked.lower()
        ok, _ = is_strictly_military_or_political(art)
        assert ok is False

    @pytest.mark.parametrize(
        "non_news_title,non_news_summary",
        [
            ("DEUS PAI — mensagem especial de fé e oração para todos", "Reflexão espiritual de Natal."),
            ("پەیامێک بەبۆنەی لەدایکبوونی مەسیح و جەژنەوە", "وتارێکی ئایینی لەسەر لەدایکبوونی مەسیح."),
            ("پیام تبریک به مناسبت میلاد مسیح", "جشن میلاد حضرت مسیح در کلیسا برگزار شد."),
            ("Merry Christmas to all, including the radical politicians!", "Personal holiday rant on social media."),
            ("تعطیلی مدارس ابتدایی استان به دلیل برودت هوا", "مدارس ابتدایی فردا غیرحضوری شد."),
            ("پشووی قوتابخانە سەرەتاییەکان لە چەند شارێک ڕاگەیەندرا", "بەهۆی سەرماوە قوتابخانە سەرەتاییەکان داخران."),
            ("گزارش ویژه از عملیات موشکی 13/10/1396", "بازخوانی آرشیو تاریخی سال ۱۳۹۶."),
            ("پەنجەرەیەکی جیاواز بە بۆنەی ساڵیادی فەرماندەی سەربازی", "گرتە ڤیدیۆی یادکردنەوە بڵاوکرایەوە."),
            ("روایتی متفاوت به مناسبت سالروز عملیات", "مستند ویژه سالروز."),
        ],
    )
    def test_blocks_religious_christmas_school_closures_and_archive_tributes(
        self, non_news_title: str, non_news_summary: str
    ):
        art = _make_article(title=non_news_title, summary=non_news_summary)
        assert check_blocked_topic(art) is not None
        ok, _ = is_strictly_military_or_political(art)
        assert ok is False


# ═══════════════════════════════════════════════════════════════════════════
# 5. Iranian Azerbaijan Flag Fix, Stray Bullets & Tightened Rumor Shield
# ═══════════════════════════════════════════════════════════════════════════
class TestFlagsBulletsAndRumorShield:
    @pytest.mark.parametrize(
        "province_text",
        [
            "بەفربارین و ڕێوشوێنی ئەمنی لە ئازەربایجانی ڕۆژئاوا و شاری ورمێ",
            "کۆبوونەوەی بەرپرسانی ئازەربایجانی ڕۆژهەڵات لە تەورێز",
            "گزارش امنیتی از استان آذربایجان غربی و ارومیه",
            "آذربایجان شرقی میزبان نشست مرزی بود",
            "Border security forces deployed in West Azerbaijan province near Urmia",
        ],
    )
    def test_iranian_azerbaijan_provinces_map_to_iran_never_azerbaijan_republic(self, province_text: str):
        flags = extract_country_flags(province_text)
        assert "🇦🇿" not in flags
        assert "🇮🇷" in flags
        assert detect_country_flag_emoji(province_text) == "🇮🇷"

    def test_stray_leading_bullets_stripped_before_flags_and_prefixes(self):
        formatter = ContentFormatter()
        for sym in ("🔘 ", "▪️ ", "▫️ ", "▶️ ", "• ", "- ", "— "):
            art = _make_article(
                title="Iraq security forces launch border patrol in Anbar",
                summary="Iraqi military units reinforced checkpoints across western Anbar province.",
                translated_title=f"{sym}هێزە ئەمنییەکانی عێراق ئۆپەراسیۆنێکیان لە ئەنبار دەستپێکرد",
                translated_summary="یەکە سەربازییەکانی عێراق بازگەکانیان لە ڕۆژئاوای ئەنبار توندوتۆڵ کرد.",
                is_breaking=False,
            )
            msg = formatter.format_telegram_message(art)
            assert sym.strip() not in msg.splitlines()[0]
            assert msg.startswith("🇮🇶 <b>هێزە ئەمنییەکانی عێراق")

    def test_rumor_shield_only_on_unverified_breaking_claims_not_official_statements(self):
        official_stmt = _make_article(
            title="Foreign Ministry issued an official statement condemning the border attack",
            summary="In a press release, the ministry spokesperson called for diplomatic restraint.",
            translated_title="وەزارەتی دەرەوە لە بەیاننامەیەکی فەرمیدا سەرکۆنەی هێرشەکەی کرد",
            translated_summary="وتەبێژی وەزارەت لە ڕاگەیەندراوێکدا داوای دانبەخۆداگرتنی کرد.",
            source_name="Mehrnews",
            url="https://t.me/Mehrnews/701",
            is_breaking=False,
        )
        corrob_stmt = compute_corroboration(official_stmt, batch_articles=[official_stmt], recent_history=[])
        assert corrob_stmt.is_uncorroborated_tier3 is False
        assert needs_rumor_shield(official_stmt, corroboration_count=1) is False

        unverified_breaking = _make_article(
            title="BREAKING: Massive explosion reported near military depot in western Iraq",
            summary="Local OSINT channel claims a drone strike hit a military site minutes ago.",
            translated_title="تەقینەوەیەکی گەورە لە نزیک کۆگایەکی سەربازی لە ڕۆژئاوای عێراق ڕوویدا",
            translated_summary="دەنگی تەقینەوەیەک لە نزیک بنکەیەکی سەربازی بیسترا.",
            source_name="Sabereen News",
            url="https://t.me/SabrenNewss/702",
            is_breaking=True,
        )
        corrob_brk = compute_corroboration(unverified_breaking, batch_articles=[unverified_breaking], recent_history=[])
        assert corrob_brk.is_uncorroborated_tier3 is True
        assert needs_rumor_shield(unverified_breaking, corroboration_count=1) is True
        assert TIER3_ATTRIBUTION_PREFIX.endswith("بەپێی ڕاپۆرتە سەرەتاییەکان، ")


# ═══════════════════════════════════════════════════════════════════════════
# 6. OpenRouter Translator Wiring & Strict Breaking-Only GEMINI_EXHAUSTED Gate
# ═══════════════════════════════════════════════════════════════════════════
class TestOpenRouterWiringAndStrictExhaustedGate:
    @pytest.mark.asyncio
    async def test_openrouter_active_between_gemini_and_google_translate_with_gemma4_models(self, monkeypatch):
        monkeypatch.setattr(config, "ENABLE_OPENROUTER_FALLBACK", True)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-live-wiring-key")

        engine = TranslationEngine(gemini_api_key="gem-key-1", delay=0.0, base_backoff=0.0)
        # LLM-only policy: Gemini -> OpenRouter (GoogleTranslate hard-banned from publishing chain)
        assert [p.name for p in engine.providers] == ["Gemini", "OpenRouter"]
        assert "GoogleTranslate" not in [p.name for p in engine.providers]
        assert engine.openrouter_provider is not None
        assert "google/gemma-4-31b-it:free" in engine.openrouter_provider.models
        assert "google/gemma-4-26b-a4b-it:free" in engine.openrouter_provider.models
        assert "openrouter/free" in engine.openrouter_provider.models

        # Put Gemini in 429 cooldown -> OpenRouter handles translation; GoogleTranslate NEVER called!
        engine._gemini_provider._client._cooldowns["gem-key-1"] = 9999999999.0
        or_json = {
            "title": "کۆشکی سپی سزای نوێی بەسەر تۆڕێکی سەربازیدا سەپاند",
            "summary": (
                "وەزارەتی دەرەوەی ئەمریکا ڕایگەیاند سزای نوێ بەسەر چەند دامەزراوەیەکدا سەپێندراوە. "
                "بەپێی ڕاگەیێندراوەکە ئەم بڕیارە دوای کۆبوونەوەی ئەمنیی واشنتۆن دراوە."
            ),
        }
        with patch.object(OpenRouterClient, "generate_json", new=AsyncMock(return_value=or_json)) as mock_or, patch.object(
            engine._google_fallback, "translate", new=AsyncMock()
        ) as mock_gt:
            t, s = await engine.translate_article(
                "White House imposes new sanctions on military network",
                "US State Department said new sanctions were imposed following a security meeting in Washington.",
            )

        assert "کۆشکی سپی" in t
        assert "وەزارەتی دەرەوەی ئەمریکا" in s
        assert engine.last_provider_used == "OpenRouter"
        mock_or.assert_awaited_once()
        mock_gt.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_gemini_exhausted_without_openrouter_skips_routine_posts_and_caps_breaking_at_2_per_hour(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(config, "ENABLE_OPENROUTER_FALLBACK", False)
        monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
        monkeypatch.setattr(config, "OPENROUTER_API_KEYS", [])

        cooldowns = {"gem-exhausted-key": 9999999999.0}
        ranker = ImportanceRanker(api_key="gem-exhausted-key", base_backoff=0.0, cooldown_store=cooldowns)

        # 1. Routine non-breaking geopolitical post (NO عاجل/فوری/BREAKING/بەپەلە) -> SKIPPED!
        routine_post = _make_article(
            title="Foreign ministers hold diplomatic talks on regional security in Ankara",
            summary="Delegations discussed bilateral diplomatic mechanisms and border cooperation in Ankara.",
            source_name="Reuters",
            url="https://reuters.com/world/ankara-talks-1",
        )
        ev_routine = await ranker.evaluate_global_relevance(routine_post)
        assert ev_routine.used_fallback is True
        assert ev_routine.passed is False
        assert "breaking-only" in ev_routine.reason.lower()

        # Verify pipeline skips routine post without ever calling Google Translate
        db = Database(str(tmp_path / "exhausted_strict.db"))
        await db.connect()
        try:
            mock_bot = AsyncMock()
            publisher = TelegramPublisher()
            publisher._channel_id = "@KurdishGlobalNews"
            publisher._bot = mock_bot

            pipeline = ArticlePipeline(db, publisher, HealthMonitor(), Metrics())
            pipeline._ranker = ranker
            pipeline._translator = TranslationEngine(
                gemini_api_key="gem-exhausted-key",
                openrouter_api_key="",
                cooldown_store=cooldowns,
                delay=0.0,
                base_backoff=0.0,
            )
            mock_gt = AsyncMock(return_value="سەردێڕی وەرگێڕدراو")
            pipeline._translator._google_fallback.translate = mock_gt

            routine_post.id = await db.insert_article(routine_post)
            published = await pipeline.process_article(routine_post)
            assert published is False
            mock_gt.assert_not_awaited()
            mock_bot.send_message.assert_not_called()
        finally:
            await db.close()

        # 2. Explicit breaking + hard military keyword posts pass up to max 2/hour; 3rd is blocked!
        brk1 = _make_article(
            title="عاجل | قصف صاروخي يستهدف قاعدة عسكرية قرب أربيل",
            summary="عاجل: سماع دوي انفجارات وتفعيل الدفاع الجوي قرب مطار أربيل.",
            url="https://t.me/AjaNews/8001",
            source_name="Al Jazeera",
        )
        brk2 = _make_article(
            title="BREAKING | Airstrike hits naval military base in Red Sea",
            summary="BREAKING: Warplanes conducted airstrikes targeting missile launchers overnight.",
            url="https://reuters.com/world/red-sea-brk-2",
            source_name="Reuters",
        )
        brk3 = _make_article(
            title="فوری: حمله پهپادی به پایگاه نظامی در مرز",
            summary="فوری: گزارش‌ها از انفجار و فعال شدن پدافند هوایی حکایت دارد.",
            url="https://t.me/KhabarFouri/8003",
            source_name="KhabarFouri",
        )

        ev1 = await ranker.evaluate_global_relevance(brk1)
        ev2 = await ranker.evaluate_global_relevance(brk2)
        ev3 = await ranker.evaluate_global_relevance(brk3)
        assert ev1.passed is True
        assert ev2.passed is True
        assert ev3.passed is False
        assert "max 2 posts/hour" in ev3.reason


# ═══════════════════════════════════════════════════════════════════════════
# 7. Permanent Quality & Neutrality Shield (LLM-Only, Final Neutrality Gate,
#    Upgraded Realtime Single-Pass Prompt, Religious Parables/Sermons Filter)
# ═══════════════════════════════════════════════════════════════════════════
class TestPermanentQualityAndNeutralityShield:
    @pytest.mark.asyncio
    async def test_llm_only_policy_hard_bans_google_translate_when_gemini_and_openrouter_fail(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(config, "ALLOW_GOOGLE_TRANSLATE_PUBLISH", False)
        monkeypatch.setattr(config, "ENABLE_OPENROUTER_FALLBACK", True)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")

        engine = TranslationEngine(gemini_api_key="gem-k1", delay=0.0, base_backoff=0.0)
        assert [p.name for p in engine.providers] == ["Gemini", "OpenRouter"]

        mock_gt = AsyncMock(return_value="سەردێڕی گووگڵ")
        engine._google_fallback.translate = mock_gt

        with patch.object(
            engine._gemini_provider,
            "translate_article",
            new=AsyncMock(side_effect=TranslationError("All Gemini API keys exhausted (HTTP 429)")),
        ), patch.object(
            engine._openrouter_provider,
            "translate_article",
            new=AsyncMock(side_effect=TranslationError("All OpenRouter models failed (HTTP 429)")),
        ):
            with pytest.raises(TranslationError, match="LLM-only"):
                await engine.translate_article(
                    "BREAKING | Airstrike targets military site near Erbil",
                    "Emergency units responded to explosions near an airbase.",
                )
        mock_gt.assert_not_awaited()

        # Verify ArticlePipeline requeues cleanly (RETRY_PENDING) and NEVER calls GoogleTranslate or Telegram
        db = Database(str(tmp_path / "llm_only_ban.db"))
        await db.connect()
        try:
            mock_bot = AsyncMock()
            publisher = TelegramPublisher()
            publisher._channel_id = "@KurdishGlobalNews"
            publisher._bot = mock_bot

            pipeline = ArticlePipeline(db, publisher, HealthMonitor(), Metrics())
            pipeline._extractor.fetch_article_content_and_image = AsyncMock(return_value=("", None))
            pipeline._translator._google_fallback.translate = mock_gt
            pipeline._translator.translate_article = AsyncMock(
                side_effect=TranslationError("All LLM translation providers failed (HTTP 429)")
            )
            if pipeline._translator._openrouter_provider is not None:
                pipeline._translator._openrouter_provider.translate_article = AsyncMock(
                    side_effect=TranslationError("All OpenRouter models failed (HTTP 429)")
                )

            art = _make_article(
                title="BREAKING | Airstrike targets military site near Erbil",
                summary=(
                    "Security officials reported explosions and air-defense activation near Erbil "
                    "airport overnight as regional military units secured the perimeter and aviation "
                    "authorities temporarily halted commercial departures pending damage inspection."
                ),
                url="https://reuters.com/world/erbil-strike-llm-only",
                source_name="Reuters",
                score=9.5,
                is_breaking=True,
            )
            art.id = await db.insert_article(art)

            prepared = await pipeline.prepare_article_for_publishing(art)
            assert prepared is False
            mock_gt.assert_not_awaited()
            mock_bot.send_message.assert_not_called()
            mock_bot.send_photo.assert_not_called()
            saved = await db.get_article_by_canonical_url(art.canonical_url)
            assert saved is not None and saved.status == ArticleStatus.RETRY_PENDING

            # Also verify _publish_immediately hard-blocks any article tagged as GoogleTranslate
            art.translated_title = "هێرشی ئاسمانی کرایە سەر بنکەیەکی سەربازی لە هەولێر"
            art.translated_summary = "بەرپرسانی ئەمنی هەولێر تەقینەوەیەکیان پشتڕاست کردەوە."
            art._translation_provider = "GoogleTranslate"
            published = await pipeline._publish_immediately(art)
            assert published is False
            mock_bot.send_message.assert_not_called()
        finally:
            await db.close()

    @pytest.mark.asyncio
    async def test_bulletproof_final_neutrality_gate_all_spelling_variants_and_hard_abort(self, tmp_path):
        # 1. Unattributed standalone double-waw `دووژمن سەروەری عێراق دەبەزێنێت` (no explicit actor in source)
        res_unattr = lint_sorani_article(
            "دووژمن سەروەری عێراق دەبەزێنێت",
            "سەرچاوەکان ئاماژەیان بەوە کرد کە هێرشەکە لە ڕێگەی فڕۆکە جەنگییەکانەوە ئەنجام دراوە.",
            source_title="العدو ينتهك سيادة العراق",
            source_summary="مصادر تفيد بوقوع غارات جوية.",
        )
        assert "دووژمن" not in res_unattr.title
        assert "دوژمن" not in res_unattr.title
        assert res_unattr.title == "هێرشە دەرەکییەکان سەروەری عێراق دەبەزێنن"
        assert res_unattr.has_partisan_leakage is False
        assert check_final_neutrality_guard(res_unattr.title)[0] is False

        # 2. Same phrasing with explicit foreign actor in source (`US airstrikes`) -> uses explicit actor `ئەمریکا`
        res_actor = lint_sorani_article(
            "دووژمن سەروەری عێراق دەبەزێنێت",
            "بەغدا کاردانەوەی نیشان دا.",
            source_title="US airstrikes violate Iraq sovereignty",
        )
        assert "دووژمن" not in res_actor.title
        assert res_actor.title == "ئەمریکا سەروەری عێراق دەبەزێنێت"
        assert res_actor.has_partisan_leakage is False

        # 3. All Sorani/Arabic/Persian partisan variants neutralized cleanly
        partisan_samples = [
            ("دوژمنی ئیسرائیلی هێرشی کردە سەر باشووری لوبنان", "ئیسرائیل"),
            ("دووژمنی ئەمریکی بنکەیەکی سەربازی بۆردومان کرد", "ئەمریکا"),
            ("دووژمنی زایۆنی و رژێمی زایۆنی هۆشدارییان دا", "ئیسرائیل"),
            ("ڕژێمی زایۆنی و هێزە زایۆنیستییەکان لە ناوچەکە کشانەوە", "ئیسرائیل"),
            ("بەکرێگیراوانی دووژمنی سعودیە لە سنوور جێگیر کران", "هێزە هاوپەیمانەکانی سعودیە"),
            ("هێرشەکانی العدو و دشمن و صهیونی لە سنوورەکان بەردەوامن", ""),
        ]
        for raw, expected_sub in partisan_samples:
            cleaned, _ = lint_sorani_text(raw, is_headline=True)
            for forbidden in ("دووژمن", "دوژمن", "زایۆنی", "بەکرێگیراو", "العدو", "دشمن", "صهیونی"):
                assert forbidden not in cleaned, f"Forbidden '{forbidden}' survived in: {cleaned}"
            if expected_sub:
                assert expected_sub in cleaned
            assert check_final_neutrality_guard(cleaned)[0] is False

        # 4. Final hard guard detects raw partisan words & aborts publishing in pipeline if somehow uncleaned
        has_bad, bad_terms = check_final_neutrality_guard("دووژمنی داگیرکەر هێرشی کرد")
        assert has_bad is True
        assert any("دووژمن" in t for t in bad_terms)

        db = Database(str(tmp_path / "neutrality_hard_abort.db"))
        await db.connect()
        try:
            mock_bot = AsyncMock()
            publisher = TelegramPublisher()
            publisher._channel_id = "@KurdishGlobalNews"
            publisher._bot = mock_bot
            pipeline = ArticlePipeline(db, publisher, HealthMonitor(), Metrics())

            art = _make_article(
                title="Partisan leak test",
                summary="Military report from regional border.",
                translated_title="دووژمن سەروەری عێراق دەبەزێنێت",
                translated_summary="لە هێرشێکی ئاسمانیدا چەند پێگەیەک کرانە ئامانج.",
                url="https://t.me/SabrenNewss/7777",
            )
            art.id = await db.insert_article(art)

            # Simulate check_final_neutrality_guard tripping -> publish MUST abort before Telegram send
            with patch(
                "core.pipeline.check_final_neutrality_guard",
                return_value=(True, ["دووژمن"]),
            ):
                ok = await pipeline._publish_immediately(art)
            assert ok is False
            mock_bot.send_message.assert_not_called()
            mock_bot.send_photo.assert_not_called()
        finally:
            await db.close()

    def test_realtime_single_pass_prompt_enforces_broadcast_sorani_and_strict_neutrality(self):
        prompt = GEMINI_SINGLE_PASS_EVAL_AND_TRANSLATE_PROMPT
        # Full broadcast newsroom standard (Rudaw / BBC) & strict orthography
        assert "Rudaw" in prompt and "BBC" in prompt
        assert "که" in prompt and "به" in prompt and "له" in prompt
        # 100% neutrality explicitly naming partisan channels & banned words
        for channel in ("Sabereen", "IRNA", "Fars", "Mehr", "Al-Manar", "QudsNen"):
            assert channel in prompt
        for banned in ("دووژمن", "دوژمن", "رژێمی زایۆنی", "زایۆنیستی", "بەکرێگیراوانی", "العدو", "دشمن", "صهیونی"):
            assert banned in prompt
        # Non-news relevance exclusions including viral clips, gossip, sports, sermons, and archives
        assert "viral" in prompt.lower()
        assert "gossip" in prompt.lower()
        assert "به جای خدا" in prompt
        assert "مناجات" in prompt

    @pytest.mark.parametrize(
        "sermon_title,sermon_summary",
        [
            ("به جای خدا قضاوت نکنیم — داستان آموزنده", "متن اخلاقی درباره ایمان و توکل."),
            ("پرهیز از گناه و بازگشت به مسیر درست", "موعظه روزانه درباره دوری از گناهان."),
            ("حکایت زاهد و پادشاه در زمان قدیم", "داستان عبرت‌آموز عرفانی."),
            ("پاداش نیکوکاران در بهشت جاودان", "سخنان اخلاقی درباره آخرت."),
            ("حدیث روز درباره صبر و بردباری", "نقل قول مذهبی برای آرامش دل."),
            ("حکایت زیبا از زندگی پارسایان", "پند و اندرزهای اخلاقی شبانه."),
            ("دعا و نیایش شب جمعه برای آرامش", "متن دعای روزانه و طلب مغفرت."),
            ("مناجات سحرگاهی و راز و نیاز", "نیایش معنوی در نیمه‌شب."),
            ("وانەیەک لەسەر تەقوا و پارێزکاری", "وتاری ئایینی لەبارەی خۆپاراستن لە گوناه."),
            ("ئامۆژگاری ئایینی لەسەر دوورکەوتنەوە لە گوناه", "وتاری هەینی و بابەتی ئەخلاقی."),
        ],
    )
    def test_hard_rejects_religious_parables_sermons_and_morality_stories_before_llm(
        self, sermon_title: str, sermon_summary: str
    ):
        art = _make_article(title=sermon_title, summary=sermon_summary)
        blocked = check_blocked_topic(art)
        assert blocked is not None and "religious parable" in blocked.lower()
        ok, _ = is_strictly_military_or_political(art)
        assert ok is False

    @pytest.mark.parametrize(
        "legit_title,legit_summary",
        [
            (
                "دعا وزير الخارجية العراقي إلى وقف التصعيد العسكري في المنطقة",
                "أكدت الوزارة في حديث صحفي أن بغداد تتابع التطورات الأمنية مع الشركاء.",
            ),
            (
                "حمله هوایی در نزدیکی شهر زاهدان و نگرانی درباره غیرنظامیان بی‌گناه",
                "منابع امنیتی از تشدید تدابیر نظامی در مرز خبر دادند.",
            ),
            (
                "هێرشی مووشەکی بووە هۆی برینداربوونی هاووڵاتیانی بێگوناه لە هەولێر",
                "هێزە ئەمنییەکان لێکۆڵینەوەیان لە هێرشە سەربازییەکە دەستپێکرد.",
            ),
        ],
    )
    def test_sermon_filter_does_not_false_positive_on_diplomatic_daa_zahedan_or_innocent_civilians(
        self, legit_title: str, legit_summary: str
    ):
        art = _make_article(title=legit_title, summary=legit_summary, source_name="Al Jazeera")
        assert check_blocked_topic(art) is None


class TestWestBankTerminologyAndKanariBawkiGuard:
    """Permanent West Bank -> کەناری ڕۆژئاوا terminology & کەناری/کەنارەی باوکی hallucination guard."""

    def test_prompts_enforce_west_bank_terminology_and_forbid_kanari_bawki(self):
        for prompt in (
            GEMINI_TRANSLATION_SYSTEM_PROMPT,
            GEMINI_KURDISH_REWRITE_SYSTEM_PROMPT,
            GEMINI_SINGLE_PASS_EVAL_AND_TRANSLATE_PROMPT,
        ):
            assert "الضفة الغربية" in prompt
            assert "الضفة" in prompt
            assert "West Bank" in prompt
            assert "کەناری ڕۆژئاوا" in prompt
            assert "کەناری باوکی" in prompt
            assert "کەنارەی باوکی" in prompt

    def test_glossary_and_linter_map_west_bank_variants_to_kanari_rozhawa(self):
        glossary = SoraniGlossary()

        # Glossary enforcement
        assert "کەناری ڕۆژئاوا" in glossary.enforce("الضفة الغربية")
        assert "کەناری ڕۆژئاوا" in glossary.enforce("الضفة")
        assert "لە کەناری ڕۆژئاوا" in glossary.enforce("عملية بالضفة")
        assert "کەناری ڕۆژئاوا" in glossary.enforce("West Bank")

        # Linter text enforcement
        for raw in ("الضفة الغربية", "الضفة", "West Bank"):
            fixed, _ = lint_sorani_text(raw)
            assert fixed == "کەناری ڕۆژئاوا", f"Expected کەناری ڕۆژئاوا for {raw!r}, got {fixed!r}"

        fixed_bi, _ = lint_sorani_text("بالضفة")
        assert fixed_bi == "لە کەناری ڕۆژئاوا"

        # Pre-translation protection
        assert "کەناری ڕۆژئاوا" in protect_pre_translation_terms("Clashes in West Bank today")
        assert "کەناری ڕۆژئاوا" in protect_pre_translation_terms("تطورات في الضفة الغربية")
        assert "کەناری ڕۆژئاوا" in protect_pre_translation_terms("تطورات في الضفة")

    def test_east_bank_is_not_rewritten_to_kanari_rozhawa(self):
        glossary = SoraniGlossary()
        source = "اجتماع أمني في الضفة الشرقية لنهر الأردن."
        assert "کەناری ڕۆژئاوا" not in glossary.enforce(source)
        fixed, _ = lint_sorani_text(source)
        assert "کەناری ڕۆژئاوا" not in fixed
        assert "الضفە الشرقیە" in fixed
        assert "کەناری ڕۆژئاوا" not in protect_pre_translation_terms(source)

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("هێرشێک لە کەناری باوکی ڕوویدا.", "هێرشێک لە کەناری ڕۆژئاوا ڕوویدا."),
            (
                "سوپای ئیسرائیل لە کەنارەی باوکی ئۆپەراسیۆنی دەستپێکرد.",
                "سوپای ئیسرائیل لە کەناری ڕۆژئاوا ئۆپەراسیۆنی دەستپێکرد.",
            ),
            ("لە کەناری باوکیدا پێکدادان ڕوویدا.", "لە کەناری ڕۆژئاوادا پێکدادان ڕوویدا."),
        ],
    )
    def test_linter_repairs_hallucinated_kanari_bawki(self, raw: str, expected: str):
        fixed, _ = lint_sorani_text(raw)
        assert fixed == expected

        result = lint_sorani_article(raw, raw)
        assert result.title == expected
        assert result.summary == expected

    def test_flag_extraction_matches_kanari_rozhawa(self):
        assert extract_country_flags("هێرشێکی سەربازی لە کەناری ڕۆژئاوا") == "🇵🇸"


class TestStrictSoraniOutputGateAndPersianLeakFix:
    """
    Regression tests for the critical live leak where raw untranslated Persian
    bypassed llm_only=True via NativeSorani normalization and published directly to Telegram.
    """

    LEAKED_PERSIAN_TITLE = "ادامه حملات ائتلاف سعودی به پایتخت و غرب یمن"
    LEAKED_PERSIAN_BODY_SPACE = (
        "رسانه های وابسته به انصارالله از ادامه حملات عربستان به پایتخت و غرب یمن خبر دادند."
    )
    LEAKED_PERSIAN_BODY_ZWNJ = (
        "رسانه‌های وابسته به انصارالله از ادامه حملات عربستان به پایتخت و غرب یمن خبر دادند."
    )

    def test_exact_leaked_persian_never_misclassified_as_native_sorani(self):
        # Neither space nor ZWNJ variants may EVER trigger NativeSorani bypass
        assert is_native_sorani_article(self.LEAKED_PERSIAN_TITLE, self.LEAKED_PERSIAN_BODY_SPACE) is False
        assert is_native_sorani_article(self.LEAKED_PERSIAN_TITLE, self.LEAKED_PERSIAN_BODY_ZWNJ) is False
        assert is_native_sorani_article(self.LEAKED_PERSIAN_TITLE, "") is False

    @pytest.mark.parametrize(
        "source_name,source_url",
        [
            ("Mehrnews", "https://t.me/Mehrnews/50112"),
            ("farsna", "https://t.me/farsna/98123"),
            ("IRNA_1313", "https://t.me/IRNA_1313/44120"),
            ("KhabarFouri", "https://t.me/KhabarFouri/88110"),
            ("IranintlTV", "https://t.me/IranintlTV/77123"),
        ],
    )
    def test_persian_sources_never_classified_as_native_kurdish(
        self, source_name: str, source_url: str
    ):
        assert is_known_non_kurdish_source(source_name, source_url) is True
        # Even if a headline looks Arabic-script-ambiguous, known Persian channels must never bypass translation
        assert (
            is_native_sorani_article(
                "ڕاپۆرتی نوێ لەبارەی دۆخی ئەمنیی ناوچەکە",
                "هێزەکان لە حاڵەتی ئامادەباشیدان لە هەموو ناوچەکاندا.",
                source_name=source_name,
                source_url=source_url,
            )
            is False
        )

    def test_is_valid_sorani_output_blocks_exact_leaked_persian_raw_and_normalized(self):
        for body in (self.LEAKED_PERSIAN_BODY_SPACE, self.LEAKED_PERSIAN_BODY_ZWNJ):
            assert (
                is_valid_sorani_output(
                    self.LEAKED_PERSIAN_TITLE,
                    body,
                    self.LEAKED_PERSIAN_TITLE,
                    body,
                )
                is False
            )
            # Even after normalize_sorani_orthography converts Persian ه -> ە, gate MUST still block
            norm_t = normalize_sorani_orthography(normalize_sorani_chars(self.LEAKED_PERSIAN_TITLE))
            norm_b = normalize_sorani_orthography(normalize_sorani_chars(body))
            assert (
                is_valid_sorani_output(
                    norm_t,
                    norm_b,
                    self.LEAKED_PERSIAN_TITLE,
                    body,
                )
                is False
            )

    @pytest.mark.parametrize(
        "bad_text",
        [
            "منابع محلی از درگیری جدید در مرز گزارش داد و اعلام کرد نیروها اعزام شدند.",
            "مقامات نظامی اظهار داشت بر اساس اطلاعات دریافتی عملیات در حال انجام است.",
            "أفادت مصادر محلية خلال الساعات الماضية بحسب مراسل القناة بشأن التطورات.",
            "عاجل: تواصل قوات الاحتلال عملياتها العسكرية في المنطقة.",
        ],
    )
    def test_is_valid_sorani_output_blocks_persian_and_arabic_journalistic_markers(self, bad_text: str):
        assert is_valid_sorani_output(bad_text, "", bad_text, "") is False
        # Also blocked if leaked into body while headline is Sorani
        valid_sorani_head = "هێزە ئەمنییەکان دۆخی ناوچەکە دەپارێزن"
        assert is_valid_sorani_output(valid_sorani_head, bad_text, "src", "src body") is False

    def test_is_valid_sorani_output_blocks_verbatim_non_kurdish_copy_and_markerless_forms(self):
        # Rule (b): Non-Kurdish source echoed near-identically (even with minor ه->ە tweaks)
        src_fa = "حملات شدید هوایی به مواضع نظامی در غرب یمن"
        echo_out = "حملات شدید هوایی بە مواضع نظامی در غرب یمن"
        ok, reason = check_valid_sorani_output(
            echo_out,
            "",
            src_fa,
            "",
            source_name="farsna",
            source_url="https://t.me/farsna/999",
        )
        assert ok is False
        assert reason

        # Rule (c): >25 chars lacking Sorani markers while containing ی + از/در/به/می/الـ
        fa_ar_forms = "تحولات جدید نظامی و سیاسی در منطقه و بررسی وضعیت امنیتی"
        assert is_valid_sorani_output(fa_ar_forms, "", "English source", "") is False

    def test_authentic_sorani_hezbollah_dahiyeh_passes_cleanly(self):
        sorani_title = "ڕێپێوانی لایەنگرانی حزب اللە لە ضاحیەی باشووری بەیروت"
        sorani_body = (
            "ئەمڕۆ ژمارەیەکی زۆر لە لایەنگرانی حزب اللە لە ضاحیەی باشووری بەیروت "
            "ڕێپێوانێکی جەماوەرییان ئەنجامدا و جەختیان لە هەڵوێستی خۆیان کردەوە."
        )
        arabic_source_title = "مسيرة لأنصار حزب الله في الضاحية الجنوبية لبيروت"
        arabic_source_body = "شارك آلاف من أنصار حزب الله في مسيرة شعبية بالضاحية الجنوبية لبيروت اليوم."

        # Passes when translated from Arabic source
        ok_from_ar, reason_ar = check_valid_sorani_output(
            sorani_title,
            sorani_body,
            arabic_source_title,
            arabic_source_body,
            source_name="Al Jazeera",
            source_url="https://t.me/AjaNews/555",
        )
        assert ok_from_ar is True, f"Expected authentic Sorani to pass, got blocked: {reason_ar}"

        # Passes as native Sorani article too
        assert is_valid_sorani_output(sorani_title, sorani_body, sorani_title, sorani_body) is True
        assert is_native_sorani_article(sorani_title, sorani_body, source_name="Kurdistan24") is True

    @pytest.mark.asyncio
    async def test_translation_engine_llm_only_never_bypasses_or_echoes_raw_persian(self):
        engine = TranslationEngine(
            llm_enabled=True,
            gemini_api_key="fake_gem_key",
            openrouter_api_key="",
            allow_google_fallback=False,
            delay=0.0,
            base_backoff=0.0,
        )
        # Simulate LLM echoing raw Persian verbatim (or failing)
        with patch.object(
            engine._gemini_provider,
            "translate_article",
            new_callable=AsyncMock,
            return_value=(self.LEAKED_PERSIAN_TITLE, self.LEAKED_PERSIAN_BODY_ZWNJ),
        ):
            with pytest.raises(TranslationError):
                await engine.translate_article(
                    title=self.LEAKED_PERSIAN_TITLE,
                    summary=self.LEAKED_PERSIAN_BODY_ZWNJ,
                    source_name="Mehrnews",
                    source_url="https://t.me/Mehrnews/50112",
                )
        assert engine.last_provider_used != "NativeSorani"
        assert engine.last_provider_used != "GoogleTranslate"

    @pytest.mark.asyncio
    async def test_pipeline_and_publisher_block_leaked_persian_before_card_and_telegram(
        self, tmp_path, caplog
    ):
        db = Database(db_path=str(tmp_path / "persian_leak_block.db"))
        await db.connect()
        try:
            publisher = TelegramPublisher()
            mock_bot = MagicMock()
            mock_bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=9001))
            mock_bot.send_photo = AsyncMock(return_value=SimpleNamespace(message_id=9002))
            publisher._bot = mock_bot
            publisher._card_generator.generate_card_bytes = AsyncMock(return_value=b"fake_jpg")
            publisher._card_generator.generate_card_file = AsyncMock()

            art = _make_article(
                title=self.LEAKED_PERSIAN_TITLE,
                summary=self.LEAKED_PERSIAN_BODY_ZWNJ,
                translated_title=normalize_sorani_orthography(
                    normalize_sorani_chars(self.LEAKED_PERSIAN_TITLE)
                ),
                translated_summary=normalize_sorani_orthography(
                    normalize_sorani_chars(self.LEAKED_PERSIAN_BODY_ZWNJ)
                ),
                source_name="Mehrnews",
                url="https://t.me/Mehrnews/50112",
            )
            art.id = await db.insert_article(art)

            # 1. Direct publisher gate blocks before card generation or Telegram send
            with caplog.at_level("WARNING"):
                pub_res = await publisher.publish_article(art)
            assert pub_res is None
            publisher._card_generator.generate_card_bytes.assert_not_called()
            publisher._card_generator.generate_card_file.assert_not_called()
            mock_bot.send_photo.assert_not_called()
            mock_bot.send_message.assert_not_called()
            assert "SKIPPED [Untranslated Non-Sorani Output]" in caplog.text

            # 2. Pipeline _publish_immediately blocks before publisher is ever invoked
            caplog.clear()
            pipeline = ArticlePipeline(
                db=db,
                publisher=publisher,
                health=HealthMonitor(),
                metrics=Metrics(),
            )
            with patch.object(publisher, "publish_article", new_callable=AsyncMock) as mock_pub:
                with caplog.at_level("WARNING"):
                    ok = await pipeline._publish_immediately(art)
            assert ok is False
            mock_pub.assert_not_called()
            assert "SKIPPED [Untranslated Non-Sorani Output]" in caplog.text
        finally:
            await db.close()


class TestSoraniBroadcastVocabularyPolish:
    """Verify Arabic/Persian news loanwords normalize cleanly to pure broadcast-grade Sorani."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("هێرش کرایە سەر تاسیساتە ئەتۆمییەکانمان", "هێرش کرایە سەر دامەزراوە ئەتۆمییەکانمان"),
            ("تأسیساتە ئەتۆمییەکان پارێزراون", "دامەزراوە ئەتۆمییەکان پارێزراون"),
            ("تاسیساتی ئەتۆمی لە نەتەنز", "دامەزراوەی ئەتۆمی لە نەتەنز"),
            ("تأسیساتی نەوتی ناوچەکە", "دامەزراوەی نەوتی ناوچەکە"),
            ("ئەم تاسیسات لەژێر چاودێریدایە", "ئەم دامەزراوە لەژێر چاودێریدایە"),
            ("پێشێلکردنی مؤسساتی دەوڵەت", "پێشێلکردنی دامودەزگاکانی دەوڵەت"),
            ("موئەسەساتی حکوومەت کار دەکەن", "دامودەزگاکانی حکوومەت کار دەکەن"),
            ("چەند مؤسسات و مؤسسە ڕاگەیەندراویان هەبوو", "چەند دامودەزگا و دامودەزگا ڕاگەیەندراویان هەبوو"),
            ("وزارەتی دەرەوە بەیاننامەی بڵاوکردەوە", "وەزارەتی دەرەوە بەیاننامەی بڵاوکردەوە"),
            ("وزارة دەرەوە کۆبوونەوەی کرد", "وەزارەتی دەرەوە کۆبوونەوەی کرد"),
            ("تصریحات و تەسریحات نوێ بڵاوکرانەوە", "لێدوانەکان و لێدوانەکان نوێ بڵاوکرانەوە"),
            ("سەرکردەکان لە اجتماع و ئجتیماع بەشداربوون", "سەرکردەکان لە کۆبوونەوە و کۆبوونەوە بەشداربوون"),
            ("تحقیقات لەسەر ڕووداوەکە بەردەوامە", "لێکۆڵینەوەکان لەسەر ڕووداوەکە بەردەوامە"),
            ("سوپا عملیات سەربازیی دەستپێکرد", "سوپا ئۆپەراسیۆن سەربازیی دەستپێکرد"),
        ],
    )
    def test_linter_and_glossary_replace_raw_loanwords_preserving_suffixes(self, raw: str, expected: str):
        fixed, _ = lint_sorani_text(raw)
        assert fixed == expected

        glossary = SoraniGlossary()
        enforced = glossary.enforce(raw)
        assert enforced == expected

    def test_normal_pure_sorani_text_untouched_without_false_positives(self):
        normal_sentences = [
            "وەزارەتی بەرگریی عێراق ڕایگەیاند کۆبوونەوەیەکی بەپەلە لەسەر دامەزراوە ئەتۆمییەکان و دامودەزگاکانی دەوڵەت ئەنجامدرا.",
            "لێدوانەکان و لێکۆڵینەوەکان لەبارەی ئۆپەراسیۆنە سەربازییەکان بەردەوامن.",
            "ڕێپێوانی لایەنگرانی حزب اللە لە ضاحیەی باشووری بەیروت بەڕێوەچوو.",
            "کۆمەڵایەتی و عەمەلیاتی سەربازی لە هەولێر و بەغدا تاوتوێ کران.",
        ]
        glossary = SoraniGlossary()
        for sentence in normal_sentences:
            fixed, _ = lint_sorani_text(sentence)
            assert fixed == sentence
            assert glossary.enforce(sentence) == sentence

    def test_llm_prompts_reinforce_pure_journalistic_sorani_vocabulary(self):
        for prompt in (
            GEMINI_TRANSLATION_SYSTEM_PROMPT,
            GEMINI_KURDISH_REWRITE_SYSTEM_PROMPT,
            GEMINI_SINGLE_PASS_EVAL_AND_TRANSLATE_PROMPT,
        ):
            for term in ("دامەزراوە", "دامودەزگا", "کۆبوونەوە", "لێدوان", "لێکۆڵینەوە"):
                assert term in prompt


class TestWesternAsciiNumeralNormalization:
    """Verify Persian (۰-۹) and Arabic-Indic (٠-٩) numerals normalize to Western ASCII (0-9) everywhere."""

    def test_exact_mixed_persian_arabic_indic_numeral_normalization(self):
        raw = "تۆمارکردنی نزیکەی ۲۰۰ هێرش لە ماوەی ۲٤ کاتژمێردا (۱۹۷ هێرش)"
        expected = "تۆمارکردنی نزیکەی 200 هێرش لە ماوەی 24 کاتژمێردا (197 هێرش)"

        assert normalize_numerals_to_ascii(raw) == expected

        linted, fixes = lint_sorani_text(raw)
        assert linted == expected
        assert "numerals_normalized_to_ascii" in fixes

        res = lint_sorani_article(raw, f"{raw}.")
        assert res.title == expected
        assert res.summary == f"{expected}."

    def test_formatter_and_card_headline_normalize_all_numerals_to_western_ascii(self):
        raw_title = "تۆمارکردنی نزیکەی ۲۰۰ هێرش لە ماوەی ۲٤ کاتژمێردا (۱۹۷ هێرش)"
        expected_title = "تۆمارکردنی نزیکەی 200 هێرش لە ماوەی 24 کاتژمێردا (197 هێرش)"
        raw_summary = "بەپێی ڕاپۆرتەکان ۱۵ بنکە و ٨٣ درۆن لە ماوەی ٤٨ کاتژمێردا تۆمار کراون."
        expected_summary = "بەپێی ڕاپۆرتەکان 15 بنکە و 83 درۆن لە ماوەی 48 کاتژمێردا تۆمار کراون."

        art = _make_article(
            title="Nearly 200 attacks recorded in 24 hours (197 strikes)",
            summary="Reports indicate 15 bases and 83 drones over 48 hours.",
            translated_title=raw_title,
            translated_summary=raw_summary,
        )

        fmt = ContentFormatter()
        msg = fmt.format_telegram_message(art)
        cap = fmt.format_caption(art)
        for rendered in (msg, cap):
            assert expected_title in rendered
            assert expected_summary in rendered
            assert not any(ch in rendered for ch in "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹")

        card_headline = NewsCardGenerator._resolve_card_headline_text(art)
        assert card_headline == expected_title
        assert not any(ch in card_headline for ch in "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹")

    def test_llm_prompts_require_western_ascii_digits(self):
        for prompt in (
            GEMINI_TRANSLATION_SYSTEM_PROMPT,
            GEMINI_KURDISH_REWRITE_SYSTEM_PROMPT,
            GEMINI_SINGLE_PASS_EVAL_AND_TRANSLATE_PROMPT,
        ):
            assert "0-9" in prompt
            assert "۰-۹" in prompt
            assert "٠-٩" in prompt


class TestSoraniPurityAndEditorialRelevanceTightening:
    """Tests for expanded Persian/Arabic military term replacement, foreign token leak gate, and filler/TV feature rejection."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            (
                "بە فەرمانی نیروی قدس سپاه و ئەندامی لشکر زینبیون",
                "بە فەرمانی فەیلەقی قودسی سوپای پاسداران و ئەندامی لیوای زەینەبییون",
            ),
            ("فەرماندەی نیروی قدس ڕایگەیاند", "فەرماندەی فەیلەقی قودس ڕایگەیاند"),
            ("هێرشی سپاه پاسداران و سپاه بەردەوامە", "هێرشی سوپای پاسداران و سوپای پاسداران بەردەوامە"),
            ("ئەندامانی لشکر لە سنوور جێگیر کران", "ئەندامانی لیوا لە سنوور جێگیر کران"),
            ("ارتش لەسەر سنوور کەوتە ئامادەباشییەوە", "سوپا لەسەر سنوور کەوتە ئامادەباشییەوە"),
            ("پهپاد و موشک ئاراستەی بنکەکە کران", "درۆن و مووشەک ئاراستەی بنکەکە کران"),
            ("پالایشگاه و ناوگان کرانە ئامانج", "پاڵاوگە و کەشتیگەل کرانە ئامانج"),
            ("نیروهای ئەمنی و مقامات کۆبوونەوە", "هێزەکانی ئەمنی و بەرپرسان کۆبوونەوە"),
            ("سەپاندنی تحریم نوێ دژی وڵاتەکە", "سەپاندنی سزا نوێ دژی وڵاتەکە"),
            ("لە اطلاعیه و بیانیه فەرمیدا هاتووە", "لە ڕاگەیەندراو و ڕاگەیەندراو فەرمیدا هاتووە"),
            ("وزارت خارجه و وزارة الخارجية ڕایانگەیاند", "وەزارەتی دەرەوە و وەزارەتی دەرەوە ڕایانگەیاند"),
            ("وزارت دفاع و وزارة الدفاع ڕایانگەیاند", "وەزارەتی بەرگری و وەزارەتی بەرگری ڕایانگەیاند"),
            ("کۆبوونەوەی مجلس الأمن ئەنجامدرا", "کۆبوونەوەی ئەنجوومەنی ئاسایش ئەنجامدرا"),
        ],
    )
    def test_military_political_persian_arabic_terms_replaced_cleanly(self, raw: str, expected: str):
        cleaned, _ = lint_sorani_text(raw)
        assert cleaned == expected
        res = lint_sorani_article(raw, raw)
        assert res.title == expected
        assert res.has_foreign_token_leak is False

        glossary = SoraniGlossary()
        assert glossary.enforce(raw) == expected

    @pytest.mark.parametrize(
        "dirty_text,expected_token",
        [
            ("سەرچاوەی خبرگزاری ڕایگەیاند هێرشەکە کرا", "خبرگزاری"),
            ("بەپێی گزارش سەرچاوەکان شەڕ دەستیپێکرد", "گزارش"),
            ("ئۆپەراسیۆنەکە ئەمڕۆ انجام می‌شود لە ناوچەکە", "می‌شود"),
            ("ئەوان لە ناوچەکە هستند و دۆخەکە ئاڵۆزە", "هستند"),
            ("ئەم ڕاپۆرتە فەرمی است بۆ بڵاوکردنەوە", "است"),
            ("قوات لە سنوورەکاندا بڵاوکرانەوە", "قوات"),
            ("الجيش لە ناوچەکەدا هێرشی کرد", "الجیش"),
            ("مراسل لە بەغدا زانیارییەکانی پشتڕاست کردەوە", "مراسل"),
            ("عاجل: هێرشێکی ئاسمانی کرا", "عاجل"),
            ("بەرپرسان أعلن بڕیاری نوێیان دا", "أعلن"),
            ("ئەمڕۆ تصريحات نوێ بڵاوکرایەوە", "تصریحات"),
            ("هێرش کرایە سەر مؤسسات دەوڵەت", "مؤسسات"),
            ("ئامانجەکە تاسیسات ئەتۆمی بوو", "تاسیسات"),
            ("هێرشی نیروی سپاه و لشکر پهپاد موشک ارتش", "نیروی"),
        ],
    )
    def test_check_foreign_token_leak_catches_unmistakable_raw_tokens(self, dirty_text: str, expected_token: str):
        leaked, tokens = check_foreign_token_leak(dirty_text)
        assert leaked is True
        assert tokens
        assert any(expected_token.replace("ي", "ی") in t.replace("ي", "ی") for t in tokens)

    def test_check_foreign_token_leak_does_not_false_flag_valid_sorani(self):
        valid_sorani = (
            "وەزارەتی بەرگریی عێراق بە شێوەیەکی ڕاست و دروست پاراستنی ئاسایشی ناوچەکەی ڕاگەیاند، "
            "دوای ئەوەی مووشەک و درۆنەکان لەلایەن سوپای پاسداران و لیوای زەینەبییون ئاراستە کران."
        )
        leaked, tokens = check_foreign_token_leak(valid_sorani, valid_sorani)
        assert leaked is False
        assert tokens == []

    @pytest.mark.asyncio
    async def test_pipeline_pre_publish_gate_blocks_remaining_foreign_word_leak(self, tmp_path, caplog):
        db = Database(db_path=str(tmp_path / "foreign_leak_block.db"))
        await db.connect()
        try:
            publisher = TelegramPublisher()
            mock_bot = MagicMock()
            mock_bot.send_message = AsyncMock()
            mock_bot.send_photo = AsyncMock()
            publisher._bot = mock_bot

            pipeline = ArticlePipeline(
                db=db,
                publisher=publisher,
                health=HealthMonitor(),
                metrics=Metrics(),
            )
            art = _make_article(
                title="IRGC missile alert reported",
                summary="State media reported missile developments.",
                translated_title="بەپێی خبرگزاری ڕاپۆرتی نوێ لەبارەی مووشەکەکان بڵاوکرایەوە",
                translated_summary="لە هێرشەکەدا ژمارەیەک مووشەک ئاراستە کران و زانیاری زیاتر نییە.",
                source_name="Reuters",
                url="https://reuters.com/world/middle-east/test-leak-99",
            )
            art.id = await db.insert_article(art)

            with patch.object(publisher, "publish_article", new_callable=AsyncMock) as mock_pub:
                with caplog.at_level("WARNING"):
                    ok = await pipeline._publish_immediately(art)

            assert ok is False
            mock_pub.assert_not_called()
            mock_bot.send_message.assert_not_called()
            mock_bot.send_photo.assert_not_called()
            assert "SKIPPED [Foreign Word Leak]" in caplog.text
        finally:
            await db.close()

    @pytest.mark.parametrize(
        "filler_title,filler_summary",
        [
            ("تحلیلگر نظامی درباره تنش‌های منطقه صحبت کرد", "دیدگاه کارشناس مسائل استراتژیک در برنامه شبانه."),
            ("کارشناس سیاسی: آینده مذاکرات مبهم است", "بررسی ابعاد سیاسی موضوع در استودیو."),
            ("گفتگو با یک دیپلمات سابق درباره تحولات", "مشروح مصاحبه اختصاصی با این چهره سیاسی."),
            ("مستند ویژه درباره تاریخ جنگ در خاورمیانه", "پخش مستند تحلیلی امشب."),
            ("ویژه‌برنامه تحلیلی پیرامون رویدادهای اخیر", "بررسی کارشناسی تحولات منطقه‌ای."),
            ("شیکەرەوە سیاسییەکان باسی دۆخی ناوچەکە دەکەن", "بۆچوونی چەندین شیکەرەوە لەسەر ڕووداوەکان."),
            ("چاوپێکەوتنێکی تایبەت لەگەڵ پەرلەمانتارێکی پێشوو", "لەم چاوپێکەوتنەدا تیشک دەخرێتە سەر دۆخەکە."),
            (
                "Investigative report: Inside an alleged plot in India",
                "An archival feature examining claims about a years-old alleged plot in New Delhi.",
            ),
            (
                "Officials reaffirmed commitment and stressed the importance of regional stability",
                "In a routine meeting, ministers emphasized the need for continued dialogue.",
            ),
            (
                "پێشبینیی کەشوهەوا بۆ سبەینێ لە پارێزگاکان",
                "پلەکانی گەرما دادەبەزن و ئەگەری بارانبارین هەیە.",
            ),
            (
                "گزارش وضعیت جوی و هواشناسی امروز",
                "تصادف رانندگی در جاده فرعی و ترافیک محلی.",
            ),
        ],
    )
    def test_editorial_filter_rejects_analyst_features_plots_boilerplate_and_local_filler(
        self, filler_title: str, filler_summary: str
    ):
        art = _make_article(
            title=filler_title,
            summary=filler_summary,
            source_name="Al Jazeera",
            url="https://t.me/AjaNews/8844",
        )
        assert check_blocked_topic(art) is not None
        ok, _ = is_strictly_military_or_political(art)
        assert ok is False

    def test_fresh_concrete_high_impact_events_still_pass_editorial_filter(self):
        strike_art = _make_article(
            title="BREAKING: Airstrike hits military depot near Erbil killing 3 fighters",
            summary="Security forces deployed around the site after missile strikes struck the compound.",
            source_name="Reuters",
            url="https://reuters.com/world/middle-east/erbil-strike-live",
        )
        assert check_blocked_topic(strike_art) is None
        ok, _ = is_strictly_military_or_political(strike_art)
        assert ok is True

    def test_relevance_prompts_reject_tv_analyst_and_feature_filler(self):
        from core.importance_ranker import GLOBAL_RELEVANCE_SYSTEM_PROMPT

        for prompt in (GLOBAL_RELEVANCE_SYSTEM_PROMPT, GEMINI_SINGLE_PASS_EVAL_AND_TRANSLATE_PROMPT):
            for kw in ("تحلیلگر", "کارشناس", "گفتگو با", "مستند", "ویژه‌برنامه", "شیکەرەوە", "چاوپێکەوتن"):
                assert kw in prompt
            assert "India" in prompt or "india" in prompt.lower()
            assert "1 to 5" in prompt or "1-5" in prompt




