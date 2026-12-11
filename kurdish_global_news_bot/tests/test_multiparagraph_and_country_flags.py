"""
Unit tests for:
  1. Preserving full multi-paragraph Telegram news text (extraction -> translation -> caption <= 1,024 chars).
  2. Prepending up to 3 ordered, deduplicated country/bloc flag emojis to Telegram post headlines
     (stripping duplicate source flags and falling back to category emoji when no country matches).
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest

from processing.content_formatter import (
    ContentFormatter,
    extract_country_flags,
    reconcile_headline_and_summary,
    strip_leading_flag_emojis,
)
from processing.live_event_updater import promote_text_to_breaking
from processing.translator import TranslationEngine
from sources.telegram_source import (
    TelegramSource,
    _derive_headline_and_summary,
    clean_telegram_message_text,
)
from storage.models import Article


def _recent_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ═══════════════════════════════════════════════════════════════════════════
# 1. Full Multi-Paragraph Telegram News Preservation
# ═══════════════════════════════════════════════════════════════════════════
class TestMultiParagraphTelegramPreservation:
    def test_telegram_html_extraction_preserves_three_paragraphs_and_strips_handle(self):
        pub_iso = _recent_iso()
        html_doc = f"""
        <div class="tgme_widget_message" data-post="DDGeopolitics/77101">
          <div class="tgme_widget_message_text">
            🇰🇵🇺🇸🇰🇷 North Korea's KCNA warns the United States and South Korea over joint military drills.<br/><br/>
            Pyongyang stated that the combined exercises near the Korean Peninsula escalate regional military tensions and directly threaten state security.<br/><br/>
            The statement added that strategic deterrence forces remain on full combat readiness to respond to any hostile provocation.<br/><br/>
            @DDGeopolitics
          </div>
          <a class="tgme_widget_message_date" href="https://t.me/DDGeopolitics/77101">
            <time datetime="{pub_iso}"></time>
          </a>
        </div>
        """
        src = TelegramSource(channels=[{"username": "DDGeopolitics", "name": "DD Geopolitics"}])
        articles = src.parse_channel_html(
            html_doc,
            {"username": "DDGeopolitics", "name": "DD Geopolitics"},
        )
        assert len(articles) == 1
        art = articles[0]
        assert "@DDGeopolitics" not in art.summary
        assert "@DDGeopolitics" not in art.title

        paragraphs = [p for p in art.summary.split("\n\n") if p.strip()]
        assert len(paragraphs) == 3
        assert "KCNA warns the United States and South Korea" in paragraphs[0]
        assert "combined exercises near the Korean Peninsula" in paragraphs[1]
        assert "strategic deterrence forces remain on full combat readiness" in paragraphs[2]

    def test_three_paragraph_kcna_post_keeps_all_paragraphs_in_caption_within_1024_chars(self):
        para1 = (
            "ئاژانسی هەواڵی فەرمیی کۆریای باکوور لە بەیاننامەیەکی تونددا ڕایگەیاند "
            "مانۆڕە سەربازییە هاوبەشەکانی ئەمریکا و کۆریای باشوور گرژییەکانی نیمچەدوورگەی کۆریا "
            "بە شێوەیەکی مەترسیدار بەرز دەکەنەوە و هەڕەشەی ڕاستەوخۆن بۆ سەر ئاسایشی ناوچەکە."
        )
        para2 = (
            "پیۆنگ یانگ ئاماژەی بەوەش کردووە کە واشنتۆن و سیۆل بەرپرسیارن لە هەر پەرەسەندنێکی "
            "سەربازی لە ناوچەکەدا و چالاکییە سەربازییەکان وەک ئامادەکاری بۆ ڕووبەڕووبوونەوە "
            "لێک دەداتەوە و داوای ڕاگرتنی دەستبەجێی مانۆڕەکان دەکات."
        )
        para3 = (
            "لە کۆتایی بەیاننامەکەدا جەخت کراوەتەوە کە هێزە ستراتیژییەکانی کۆریای باکوور "
            "لە ئامادەباشیی تەواودا دەمێننەوە بۆ بەرگریکردن لە سەروەریی وڵات و وەڵامدانەوەی "
            "هەر جووڵەیەکی نەیارانە و پاراستنی سەقامگیریی سنوورەکان لە کاتی پێویستدا."
        )
        full_three_para_body = f"{para1}\n\n{para2}\n\n{para3}"
        # Deliberately > 650 chars so old artificial 650-char cap would have truncated paragraph 3!
        assert len(full_three_para_body) > 650

        article = Article(
            original_title="North Korea warns the US and South Korea over joint military drills",
            translated_title="کۆریای باکوور هۆشداری دەداتە ئەمریکا و کۆریای باشوور لەبارەی مانۆڕە سەربازییەکان",
            translated_summary=full_three_para_body,
            source_name="DD Geopolitics",
            category="military_conflict",
            original_url="https://t.me/DDGeopolitics/77101",
            is_breaking=False,
        )

        fmt = ContentFormatter()
        caption = fmt.format_caption(article, has_inline_source_button=True)

        assert len(caption) <= 1024
        assert caption.startswith("🇰🇵🇺🇸🇰🇷 <b>کۆریای باکوور")
        # All 3 paragraphs preserved with paragraph breaks (`\n\n`) and zero mid-sentence truncation!
        assert para1 in caption
        assert para2 in caption
        assert para3 in caption
        assert f"{para1}\n\n{para2}\n\n{para3}" in caption
        assert "..." not in caption

    def test_caption_only_trims_cleanly_at_sentence_boundary_when_exceeding_1024(self):
        para_a = "هێزە سەربازییەکان لە ناوچەی سنووری ئۆپەراسیۆنێکی فراوانیان دەست پێ کرد و بنکە سەربازییەکان خرانە حاڵەتی ئامادەباشییەوە."
        para_b = "وەزارەتی بەرگری ڕایگەیاند تەواوی یەکە سەربازییەکان فەرمانی نوێیان پێ گەیشتووە و ڕێوشوێنی ئەمنی توندتر کراوەتەوە."
        para_c = "شاندێکی باڵای سەربازی سەردانی بنکە سەرەکییەکانی کرد بۆ هەڵسەنگاندنی دۆخی مەیدانی و کۆبوونەوە لەگەڵ فەرماندەکان."
        oversized_body = "\n\n".join([para_a, para_b, para_c, para_a, para_b, para_c, para_a, para_b])

        article = Article(
            original_title="Major military mobilization underway",
            translated_title="جووڵەپێکردنی فراوانی سەربازی لە ناوچە سنوورییەکان دەستی پێ کرد",
            translated_summary=oversized_body,
            source_name="Reuters",
            category="military_conflict",
            original_url="https://reuters.com/world/mobilization-1",
        )

        fmt = ContentFormatter()
        caption = fmt.format_caption(article)

        assert len(caption) <= 1024
        assert "..." not in caption
        body_section = caption.split("\n\n", 1)[1].split("\n\n━━━━━━━━━━━━━━━", 1)[0].strip()
        assert body_section.endswith(".")
        # Multi-paragraph breaks remain intact in kept portion
        assert "\n\n" in body_section

    @pytest.mark.asyncio
    async def test_google_fallback_translator_preserves_paragraphs_without_over_truncating(self):
        engine = TranslationEngine(gemini_api_key="", llm_enabled=False)
        source_title = "North Korea warns US and South Korea"
        source_body = (
            "First paragraph about KCNA warning on military exercises near the border.\n\n"
            "Second paragraph detailing Pyongyang's diplomatic response to Washington and Seoul.\n\n"
            "Third paragraph emphasizing readiness of strategic deterrence forces."
        )
        fake_translations = {
            source_title: "کۆریای باکوور هۆشداری دەداتە ئەمریکا و کۆریای باشوور",
            "First paragraph about KCNA warning on military exercises near the border.": (
                "پەرەگرافی یەکەم دەربارەی هۆشداریی کۆریای باکوور لەسەر مانۆڕە سەربازییەکان لە نزیک سنوور."
            ),
            "Second paragraph detailing Pyongyang's diplomatic response to Washington and Seoul.": (
                "پەرەگرافی دووەم وردەکاری وەڵامی دیپلۆماسی پیۆنگ یانگ بۆ واشنتۆن و سیۆل دەخاتە ڕوو."
            ),
            "Third paragraph emphasizing readiness of strategic deterrence forces.": (
                "پەرەگرافی سێیەم جەخت لە ئامادەباشیی هێزە ستراتیژییەکانی بەرگری دەکاتەوە."
            ),
        }
        engine._google_fallback.translate = AsyncMock(side_effect=lambda txt, **kw: fake_translations[txt])

        tr_title, tr_body = await engine.translate_article(source_title, source_body)
        assert "کۆریای باکوور" in tr_title
        paras = [p for p in tr_body.split("\n\n") if p.strip()]
        assert len(paras) == 3

    def test_reconcile_headline_and_summary_preserves_remaining_paragraphs(self):
        title = "کۆریای باکوور هۆشداری دەداتە ئەمریکا و کۆریای باشوور."
        summary = (
            "کۆریای باکوور هۆشداری دەداتە ئەمریکا و کۆریای باشوور. "
            "مانۆڕە سەربازییەکان گرژییەکان زیاد دەکەن.\n\n"
            "پیۆنگ یانگ داوای ڕاگرتنی دەستبەجێی مەشقە سەربازییەکانی کرد.\n\n"
            "هێزە ستراتیژییەکان لە ئامادەباشیی تەواودا دەمێننەوە."
        )
        out_title, out_body = reconcile_headline_and_summary(title, summary)
        assert out_title == title
        paras = [p for p in out_body.split("\n\n") if p.strip()]
        assert len(paras) == 3
        assert paras[0].startswith("مانۆڕە سەربازییەکان")
        assert paras[1].startswith("پیۆنگ یانگ")
        assert paras[2].startswith("هێزە ستراتیژییەکان")


# ═══════════════════════════════════════════════════════════════════════════
# 2. Country Flag Emoji Extraction & Headline Prepending
# ═══════════════════════════════════════════════════════════════════════════
class TestCountryFlagHeadlinePrefix:
    def test_extracts_ordered_flags_capped_at_three_with_no_duplicates(self):
        assert (
            extract_country_flags("North Korea warns the US and South Korea over military drills")
            == "🇰🇵🇺🇸🇰🇷"
        )
        assert (
            extract_country_flags("کۆریای باکوور هۆشداری دەداتە ئەمریکا و کۆریای باشوور")
            == "🇰🇵🇺🇸🇰🇷"
        )
        assert (
            extract_country_flags("كوريا الشمالية تحذر الولايات المتحدة وكوريا الجنوبية")
            == "🇰🇵🇺🇸🇰🇷"
        )
        # Capped at 3 unique flags, preserving first-appearance order and ignoring repeats
        assert (
            extract_country_flags(
                "US, Israel, and Iran clash at UN while US, Russia, and China debate sanctions"
            )
            == "🇺🇸🇮🇱🇮🇷"
        )
        # Blocs & European/Middle East coverage
        assert extract_country_flags("EU and UN condemn strikes in Lebanon and Palestine") == "🇪🇺🇺🇳🇱🇧"
        assert extract_country_flags("Italy, Germany, and France reject new tariff proposal") == "🇮🇹🇩🇪🇫🇷"
        assert extract_country_flags("Saudi Arabia, UAE, Qatar, Egypt, and Jordan meet") == "🇸🇦🇦🇪🇶🇦"
        assert extract_country_flags("هەرێمی کوردستان و عێراق و تورکیا کۆبوونەوە") == "☀️🇮🇶🇹🇷"

    def test_body_fallback_and_lowercase_us_no_false_positive(self):
        # Headline has no country -> falls back to body
        assert (
            extract_country_flags(
                "Emergency security summit convenes overnight",
                body="Officials from Ukraine and Poland met in Warsaw.",
            )
            == "🇺🇦🇵🇱"
        )
        # Headline flags take priority over body flags
        assert (
            extract_country_flags(
                "Yemen launches Red Sea drone",
                body="Iran, Russia, and China commented on the incident.",
            )
            == "🇾🇪"
        )
        # Lowercase English pronoun "us" or "un" must NEVER trigger US/UN flags
        assert extract_country_flags("They told us the summit was postponed") == ""
        # Outlet datelines must NOT inject Kurdistan flag
        assert extract_country_flags("هەولێر-کوردستان24: کۆبوونەوەیەکی گشتی بەڕێوەچوو") == ""

    def test_strips_duplicate_leading_flags_and_formats_normal_breaking_and_fallback(self):
        fmt = ContentFormatter()

        # Raw leading flags in source translated headline must be stripped, never duplicated
        nk_normal = Article(
            original_title="🇰🇵🇺🇸🇰🇷 North Korea warns US and South Korea",
            translated_title="🇰🇵🇺🇸🇰🇷 کۆریای باکوور هۆشداری دەداتە ئەمریکا و کۆریای باشوور",
            translated_summary="پیۆنگ یانگ مانۆڕە سەربازییە هاوبەشەکانی بە هەڕەشەیەکی مەترسیدار وەسف کرد.",
            source_name="DD Geopolitics",
            category="politics_world",
            original_url="https://t.me/DDGeopolitics/77102",
            is_breaking=False,
        )
        cap_normal = fmt.format_caption(nk_normal)
        assert cap_normal.startswith("🇰🇵🇺🇸🇰🇷 <b>کۆریای باکوور")
        assert "🇰🇵🇺🇸🇰🇷 🇰🇵🇺🇸🇰🇷" not in cap_normal
        assert "🌍" not in cap_normal

        # Breaking news with country flags -> `🔴 بەپەلە | 🇰🇵🇺🇸🇰🇷 ...` (no redundant globe/category emoji)
        nk_breaking = Article(
            original_title="BREAKING: 🇰🇵🇺🇸🇰🇷 North Korea warns US and South Korea",
            translated_title="بەپەلە | 🇰🇵🇺🇸🇰🇷 کۆریای باکوور هۆشداری دەداتە ئەمریکا و کۆریای باشوور",
            translated_summary="پیۆنگ یانگ مانۆڕە سەربازییە هاوبەشەکانی بە هەڕەشەیەکی مەترسیدار وەسف کرد.",
            source_name="DD Geopolitics",
            category="military_conflict",
            original_url="https://t.me/DDGeopolitics/77103",
            is_breaking=True,
        )
        cap_brk = fmt.format_caption(nk_breaking)
        assert cap_brk.startswith("<b>🔴 بەپەلە | 🇰🇵🇺🇸🇰🇷 کۆریای باکوور")
        assert cap_brk.count("🇰🇵") == 1
        assert cap_brk.count("بەپەلە") == 1
        assert "⚔️" not in cap_brk

        # Promoting a flag-prefixed non-breaking caption moves flags cleanly after `🔴 بەپەلە | `
        promoted = promote_text_to_breaking(cap_normal)
        assert promoted.startswith("<b>🔴 بەپەلە | 🇰🇵🇺🇸🇰🇷 کۆریای باکوور")

        # No country detected -> falls back cleanly to category emoji (`🌍`)
        generic_art = Article(
            original_title="Global summit opens with diplomatic talks",
            translated_title="لووتکەیەکی نێودەوڵەتی بۆ گفتوگۆی دیپلۆماسی دەستی پێ کرد",
            translated_summary="شاندەکان لەسەر هەماهەنگیی ئاسایش کۆبوونەوەی بەپەلەیان ساز کرد.",
            source_name="Reuters",
            category="politics_world",
            original_url="https://reuters.com/world/summit-1",
            is_breaking=False,
        )
        cap_generic = fmt.format_caption(generic_art)
        assert cap_generic.startswith("🌍 <b>لووتکەیەکی نێودەوڵەتی")

        assert strip_leading_flag_emojis("🇰🇵🇺🇸🇰🇷 | کۆریای باکوور") == "کۆریای باکوور"
