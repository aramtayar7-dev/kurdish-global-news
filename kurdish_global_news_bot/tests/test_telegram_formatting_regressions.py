"""
Regression tests for the 3 production Telegram formatting bugs:
  1. Daily Digest cut-off sentences (`رایگەیاند:.`, `و.`, `بۆ.`, `هەرێمی.`, `پەیوەندییەکی.`)
     and clickable story links (Telegram post link preferred, source URL fallback).
  2. Duplicate `بەپەلە | بەپەلە |` prefixes across `ContentFormatter`, `LivePostUpdater`,
     and `NewsCardGenerator`.
  3. Mid-word / mid-number truncated headlines (`نزیکەی ٣.` vs `نزیکەی 3600 خێزان...`)
     repeated again in the body, plus card word-boundary wrapping.
"""

from __future__ import annotations

from io import BytesIO
from unittest.mock import AsyncMock, patch

from PIL import Image, ImageDraw
import pytest

from processing.card_generator import CONTENT_MAX_WIDTH, NewsCardGenerator
from processing.content_formatter import (
    ContentFormatter,
    reconcile_headline_and_summary,
    strip_leading_breaking_prefix,
)
from processing.digest_generator import (
    DIGEST_READ_MORE_LABEL,
    DailyDigestGenerator,
    resolve_digest_story_url,
    sanitize_digest_bullet_text,
)
from processing.live_event_updater import promote_text_to_breaking
from processing.translator import trim_at_sentence_boundary
from sources.telegram_source import _derive_headline_and_summary
from storage.models import Article


# ─────────────────────────────────────────────────────────────
# BUG 1: Daily Digest Complete Sentences + Clickable Links
# ─────────────────────────────────────────────────────────────


def test_sanitize_digest_bullet_strips_broken_colon_dot_and_dangling_connectors():
    assert sanitize_digest_bullet_text("وەزارەتی دەرەوە لە بەیاننامەیەکدا رایگەیاند:.") == (
        "وەزارەتی دەرەوە لە بەیاننامەیەکدا."
    )
    assert sanitize_digest_bullet_text("شەڕ و پێکدادان لە ناوچەکە بەردەوامە و.") == (
        "شەڕ و پێکدادان لە ناوچەکە بەردەوامە."
    )
    assert sanitize_digest_bullet_text("شاندێکی باڵا گەیشتە بەغدا بۆ.") == (
        "شاندێکی باڵا گەیشتە بەغدا."
    )
    assert sanitize_digest_bullet_text("سەرۆکوەزیران ئەنجامدانی پەیوەندییەکی.") == (
        "سەرۆکوەزیران ئەنجامدانی."
    )
    assert sanitize_digest_bullet_text("کۆبوونەوەی فەرمی لەگەڵ نوێنەری هەرێمی.") == (
        "کۆبوونەوەی فەرمی لەگەڵ نوێنەری."
    )


@pytest.mark.asyncio
async def test_daily_digest_never_truncates_mid_sentence_and_includes_clickable_links():
    broken_endings = ("رایگەیاند:.", "ڕایگەیاند:.", "پەیوەندییەکی.", "هەرێمی.", "بەردەوامە و.", " بۆ.", " لە.")

    articles = [
        Article(
            id=1,
            original_url="https://www.rudaw.net/sorani/kurdistan/101",
            translated_title="هەولێر و بەغدا لەسەر ناردنی بودجە و مووچە گەیشتنە ڕێککەوتنی کۆتایی",
            translated_summary=(
                "لە کۆبوونەوەی ئەمڕۆی ئەنجوومەنی وەزیراندا گوتەبێژی فەرمیی شاندی دانوستانکار لە بەیاننامەیەکی درێژدا رایگەیاند: "
                "ڕێککەوتنەکە لەم هەفتەیەوە دەچێتە بواری جێبەجێکردنەوە و سەرجەم شایستە داراییەکان خەرج دەکرێن."
            ),
            category="kurdistan",
            source_name="Rudaw",
            telegram_message_id=881,
        ),
        Article(
            id=2,
            original_url="https://www.aljazeera.net/news/2026/diplomacy-202",
            translated_title="وەزیرانی دەرەوەی ئەمریکا و ئەورووپا تاوتوێی ئاگربەستی ناوچەکەیان کرد",
            translated_summary=(
                "کۆشکی سپی ئاشکرای کرد سەرۆکی ئەمریکا دوای کۆبوونەوە ئەمنییەکەی واشنتن ئەنجامدانی پەیوەندییەکی تەلەفۆنیی گرنگی لەگەڵ هاوتاکانی پشتڕاست کردەوە."
            ),
            category="politics_world",
            source_name="Al Jazeera",
            telegram_message_id=882,
        ),
        Article(
            id=3,
            original_url="https://www.reuters.com/world/middle-east/red-sea-303",
            translated_title="گرژییە سەربازییەکان لە دەریای سوور پێی نایە قۆناغێکی نوێوە",
            translated_summary=(
                "فەرماندەیی ناوەندیی هێزەکانی ئەمریکا ڕایگەیاند چاودێریی دەریایی لە ڕێڕەوە نێودەوڵەتییەکان بەردەوامە و هێزی زیاتر ڕەوانەی ناوچەکە کراوە."
            ),
            category="military_conflict",
            source_name="Reuters",
            telegram_message_id=None,  # Must fall back cleanly to source URL!
        ),
    ]

    # 1. Fallback digest mode (no Gemini key)
    gen_fb = DailyDigestGenerator(api_key="", channel_handle="@KurdishGlobalNews")
    fb_res = await gen_fb.generate_digest(articles, digest_date="2026-12-10")
    assert fb_res is not None
    assert fb_res.used_fallback is True
    assert fb_res.story_count == 3

    for bad in broken_endings:
        assert bad not in fb_res.digest_text

    # Story 1 & 2 prefer published Telegram channel post URL; Story 3 falls back to Reuters URL
    assert f'<a href="https://t.me/KurdishGlobalNews/881">{DIGEST_READ_MORE_LABEL}</a>' in fb_res.digest_text
    assert f'<a href="https://t.me/KurdishGlobalNews/882">{DIGEST_READ_MORE_LABEL}</a>' in fb_res.digest_text
    assert f'<a href="https://www.reuters.com/world/middle-east/red-sea-303">{DIGEST_READ_MORE_LABEL}</a>' in fb_res.digest_text
    assert len(fb_res.digest_text) <= 1024

    # 2. Gemini synthesis mode (even if LLM emits a broken fragment for story 1, it heals & links cleanly)
    gen_llm = DailyDigestGenerator(api_key="test_key", channel_handle="@KurdishGlobalNews", base_backoff=0.0)
    mock_payload = {
        "stories": [
            {"index": 1, "emoji": "☀️", "summary": "گوتەبێژی فەرمیی شاندی دانوستانکار رایگەیاند:."},
            {"index": 2, "emoji": "🌍", "summary": "وەزیرانی دەرەوەی ئەمریکا و ئەورووپا تاوتوێی ئاگربەستی ناوچەکەیان کرد."},
            {"index": 3, "emoji": "⚔️", "summary": "گرژییە سەربازییەکان لە دەریای سوور پێی نایە قۆناغێکی نوێوە."},
        ]
    }
    with patch.object(gen_llm._gemini, "generate_json", new_callable=AsyncMock, return_value=mock_payload):
        llm_res = await gen_llm.generate_digest(articles, digest_date="2026-12-10")

    assert llm_res is not None
    assert llm_res.used_fallback is False
    for bad in broken_endings:
        assert bad not in llm_res.digest_text
    assert 'href="https://t.me/KurdishGlobalNews/881"' in llm_res.digest_text
    assert 'href="https://www.reuters.com/world/middle-east/red-sea-303"' in llm_res.digest_text
    assert resolve_digest_story_url(articles[0], channel_handle="@KurdishGlobalNews") == "https://t.me/KurdishGlobalNews/881"
    assert resolve_digest_story_url(articles[2], channel_handle="@KurdishGlobalNews") == "https://www.reuters.com/world/middle-east/red-sea-303"


# ─────────────────────────────────────────────────────────────
# BUG 2: Duplicate "بەپەلە | بەپەلە |" Prefix Stripping
# ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw_input,expected",
    [
        ("بەپەلە | هێزەکانی حکومەتی یەمەن: هێرشێک تێکشکێندرا", "هێزەکانی حکومەتی یەمەن: هێرشێک تێکشکێندرا"),
        ("🔴 بەپەلە | بەپەلە | هێزەکانی حکومەتی یەمەن: هێرشێک تێکشکێندرا", "هێزەکانی حکومەتی یەمەن: هێرشێک تێکشکێندرا"),
        ("⚡ عاجل | عاجل: انفجار في محيط المطار", "انفجار في محيط المطار"),
        ("🔴 BREAKING: URGENT — Ceasefire talks resume in Doha", "Ceasefire talks resume in Doha"),
        ("بەپەلەترین کۆبوونەوەی ئەنجوومەنی ئاسایش دەستی پێکرد", "بەپەلەترین کۆبوونەوەی ئەنجوومەنی ئاسایش دەستی پێکرد"),
    ],
)
def test_strip_leading_breaking_prefix_idempotent_and_safe(raw_input: str, expected: str):
    assert strip_leading_breaking_prefix(raw_input) == expected
    assert strip_leading_breaking_prefix(strip_leading_breaking_prefix(raw_input)) == expected


def test_yemen_double_breaking_prefix_never_duplicated_in_message_live_update_or_card():
    yemen_art = Article(
        original_title="عاجل | قوات الحكومة اليمنية: تصدينا لهجوم في مأرب",
        translated_title="بەپەلە | هێزەکانی حکومەتی یەمەن: بەرپەرچی هێرشێکمان لە مەئرەب دایەوە",
        translated_summary=(
            "بەپەلە | سەرچاوە سەربازییەکانی یەمەن ڕایانگەیاند هێزەکانیان لە میحوەری مەئرەب هێرشێکی چەکدارییان تێکشکاندووە."
        ),
        source_name="Al Jazeera",
        category="military_conflict",
        original_url="https://t.me/AjaNews/9100",
        is_breaking=True,
        importance_score=9.5,
    )

    fmt = ContentFormatter()
    caption = fmt.format_caption(yemen_art)
    msg = fmt.format_telegram_message(yemen_art)

    for rendered in (caption, msg):
        assert "بەپەلە | بەپەلە" not in rendered
        assert rendered.count("بەپەلە") == 1
        assert "🔴 بەپەلە | 🇾🇪 هێزەکانی حکوو" in rendered or "🔴 بەپەلە | 🇾🇪 هێزەکانی حکومەتی" in rendered

    # LivePostUpdater promotion on a post that already had plain `بەپەلە |` inside <b>...</b>
    pre_existing = "⚔️ <b>بەپەلە | هێزەکانی حکومەتی یەمەن: بەرپەرچی هێرشێکمان دایەوە</b>\n\nوردەکاری."
    promoted = promote_text_to_breaking(pre_existing)
    assert "بەپەلە | بەپەلە" not in promoted
    assert promoted.count("بەپەلە") == 1
    assert "<b>🔴 بەپەلە | هێزەکانی حکومەتی یەمەن:" in promoted

    # CardGenerator strips `بەپەلە |` from overlay text when red `بەپەلە` pill badge is rendered
    gen = NewsCardGenerator()
    card_text = gen._resolve_card_headline_text(yemen_art, effective_breaking=True)
    assert not card_text.startswith("بەپەلە")
    assert "بەپەلە |" not in card_text
    card_bytes = gen.render_card_sync(yemen_art, is_breaking=True)
    with Image.open(BytesIO(card_bytes)) as im:
        assert im.size == (1280, 720)


# ─────────────────────────────────────────────────────────────
# BUG 3: Darfur Mid-Number Truncation ("نزیکەی ٣.") + Duplicate Body
# ─────────────────────────────────────────────────────────────


def test_telegram_source_and_trim_never_cut_inside_decimal_or_thousands_numbers():
    arabic_darfur = (
        "عاجل | المنسقية العامة للنازحين واللاجئين في دارفور: "
        "نحو ٣.٦٠٠ أسرة في مخيم بجبل مرة تعاني نقص الغذاء والمياه"
    )
    headline, summary = _derive_headline_and_summary(arabic_darfur)
    assert not headline.endswith("٣.")
    assert "٣.٦٠٠" in headline
    assert summary == arabic_darfur

    ascii_darfur = (
        "عاجل | المنسقية العامة للنازحين واللاجئين في دارفور: "
        "نحو 3.600 أسرة في مخيم بجبل مرة تعاني نقص الغذاء والمياه"
    )
    h2, _ = _derive_headline_and_summary(ascii_darfur)
    assert not h2.endswith("3.")
    assert "3.600" in h2

    # trim_at_sentence_boundary must also ignore `.` inside `3.600`
    long_num_text = "ڕاپۆرتی فەرمی دەڵێت نزیکەی 3.600 خێزان لە کەمپەکانی دارفور پێویستیان بە هاوکاریی بەپەلەی خۆراک و ئاو هەیە. تیمەکان گەیشتن."
    trimmed = trim_at_sentence_boundary(long_num_text, max_len=125)
    assert not trimmed.endswith("3.")
    assert "3.600 خێزان" in trimmed


def test_darfur_3600_regression_heals_truncated_headline_and_omits_duplicate_body():
    darfur_art = Article(
        original_title="عاجل | المنسقية العامة للنازحين واللاجئين في دارفور: نحو ٣.",
        translated_title="بەپەلە | هەماهەنگی گشتی بۆ ئاوارە و کەمپەکانی پەنابەران لە دارفور: نزیکەی ٣.",
        translated_summary=(
            "بەپەلە | هەماهەنگی گشتی بۆ ئاوارە و کەمپەکانی پەنابەران لە دارفور: "
            "نزیکەی 3600 خێزان لە کەمپێکی جەبەل مەرا بەدەست کەمی خۆراک و ئاوەوە دەناڵێنن."
        ),
        source_name="Al Jazeera",
        category="politics_world",
        original_url="https://t.me/AjaNews/9200",
        is_breaking=True,
        importance_score=9.1,
    )

    healed_title, remaining_body = reconcile_headline_and_summary(
        darfur_art.translated_title, darfur_art.translated_summary
    )
    assert "نزیکەی ٣." not in healed_title
    assert "3600 خێزان" in healed_title
    assert "بەدەست کەمی خۆراک و ئاوەوە دەناڵێنن" in healed_title
    assert remaining_body == ""

    fmt = ContentFormatter()
    caption = fmt.format_caption(darfur_art)
    msg = fmt.format_telegram_message(darfur_art)

    for rendered in (caption, msg):
        assert "نزیکەی ٣." not in rendered
        assert "بەپەلە | بەپەلە" not in rendered
        assert rendered.count("بەپەلە") == 1
        assert rendered.count("3600 خێزان") == 1
        assert "کەمپێکی جەبەل مەرا بەدەست کەمی خۆراک و ئاوەوە دەناڵێنن." in rendered

    # CardGenerator also heals `نزیکەی ٣.` and wraps `3600` cleanly at word boundaries
    gen = NewsCardGenerator()
    card_headline = gen._resolve_card_headline_text(darfur_art, effective_breaking=True)
    assert "نزیکەی ٣." not in card_headline
    assert "3600 خێزان" in card_headline
    assert "بەپەلە" not in card_headline

    canvas = Image.new("RGBA", (1280, 720))
    draw = ImageDraw.Draw(canvas)
    lines, _, _ = gen._wrap_headline(draw, card_headline, max_width=CONTENT_MAX_WIDTH)
    joined_lines = " ".join(lines)
    assert "3600" in joined_lines
    assert not joined_lines.endswith("٣.")


def test_multi_sentence_body_strips_duplicated_first_sentence_and_keeps_new_details():
    art = Article(
        translated_title="تەقینەوەیەک لە نزیک بەندەری حودەیدە لە یەمەن ڕوویدا",
        translated_summary=(
            "تەقینەوەیەک لە نزیک بەندەری حودەیدە لە یەمەن ڕوویدا. "
            "سەرچاوە خۆجێییەکان ڕایانگەیاند تیمەکانی فریاگوزاری گەیشتوونەتە شوێنی ڕووداوەکە و لێکۆڵینەوە دەستی پێکردووە."
        ),
        source_name="Reuters",
        category="military_conflict",
        original_url="https://www.reuters.com/world/middle-east/hodeidah-2026",
        is_breaking=False,
    )
    fmt = ContentFormatter()
    cap = fmt.format_caption(art)
    assert cap.count("تەقینەوەیەک لە نزیک بەندەری حودەیدە") == 1
    assert "تیمەکانی فریاگوزاری گەیشتوونەتە شوێنی ڕووداوەکە" in cap
