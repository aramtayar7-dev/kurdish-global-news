"""
Regression tests for strict Kurdistan region/category classification.

Prevents false-positive Kurdistan tagging on foreign news containing bare
directional or generic governance terms (e.g., باشوور, باشووری, ڕۆژئاوا, باکوور,
ڕۆژهەڵات, فیدراڵی, هەرێم, ویلایەت, southwest, federal, region), specifically
covering the production Al Jazeera Somalia (Baidoa / Southwest State) incident.
"""

from __future__ import annotations

from io import BytesIO
from unittest.mock import patch

from PIL import Image
import pytest

from core.importance_ranker import (
    REGION_KURDISTAN_BASHUR,
    classify_geographic_region,
    is_bashur_article,
    is_genuine_kurdistan_event,
    normalize_category,
)
from core.pipeline import ArticlePipeline
from core.importance_ranker import RelevanceEvaluation
from processing.background_selector import THEME_KURDISTAN_BASHUR, select_background_theme
from processing.card_generator import CATEGORY_COLORS, NewsCardGenerator
from processing.content_formatter import ContentFormatter
from storage.models import Article


def _make_somalia_sorani_article(*, forced_category: str = "kurdistan") -> Article:
    return Article(
        original_url="https://www.aljazeera.net/news/2026/somalia-baidoa-clashes",
        original_title="لە تێکهەڵچوونەکانی سۆماڵ کەسێک کوژرا و ٢٨ کەسیش بریندار بوون",
        translated_title="لە تێکهەڵچوونەکانی سۆماڵ کەسێک کوژرا و ٢٨ کەسیش بریندار بوون",
        original_summary=(
            "لە شاری بەیدۆوا لە باشووری سۆماڵ و لە سنووری ویلایەتی باشووری ڕۆژئاوا "
            "شەڕ و پێکدادان لە نێوان هێزەکانی ویلایەت و فیدراڵی ڕوویدا و بەهۆیەوە کەسێک کوژرا و ٢٨ کەس بریندار بوون."
        ),
        translated_summary=(
            "لە شاری بەیدۆوا لە باشووری سۆماڵ و لە سنووری ویلایەتی باشووری ڕۆژئاوا "
            "شەڕ و پێکدادان لە نێوان هێزەکانی ویلایەت و فیدراڵی ڕوویدا و بەهۆیەوە کەسێک کوژرا و ٢٨ کەس بریندار بوون."
        ),
        source_name="Al Jazeera",
        category=forced_category,
        region="kurdistan_bashur" if forced_category == "kurdistan" else "",
    )


def _make_somalia_english_article(*, forced_category: str = "kurdistan") -> Article:
    return Article(
        original_url="https://www.aljazeera.com/news/2026/somalia-southwest-state-baidoa",
        original_title="One killed, 28 wounded in Somalia clashes in Baidoa",
        translated_title="لە تێکهەڵچوونەکانی سۆماڵ کەسێک کوژرا و ٢٨ کەسیش بریندار بوون",
        original_summary=(
            "Clashes erupted in Baidoa in southern Somalia's Southwest State between "
            "regional state security forces and federal government troops, leaving one dead and 28 wounded."
        ),
        translated_summary=(
            "لە باشووری سۆماڵ و لە ویلایەتی باشووری ڕۆژئاوا پێکدادان لە نێوان هێزەکانی هەرێم و فیدراڵی ڕوویدا."
        ),
        source_name="Al Jazeera",
        category=forced_category,
        region="kurdistan_bashur" if forced_category == "kurdistan" else "",
    )


@pytest.mark.parametrize("article_factory", [_make_somalia_sorani_article, _make_somalia_english_article])
def test_somalia_baidoa_southwest_state_never_classified_as_kurdistan(article_factory):
    art = article_factory(forced_category="kurdistan")

    assert is_genuine_kurdistan_event(art) is False
    assert is_bashur_article(art) is False
    assert classify_geographic_region(art) != REGION_KURDISTAN_BASHUR
    assert select_background_theme(art) != THEME_KURDISTAN_BASHUR

    # Category normalization downgrades wrong "kurdistan" label cleanly
    norm_cat = normalize_category(
        "kurdistan",
        text_hint=f"{art.original_title} {art.original_summary} {art.translated_title} {art.translated_summary}",
    )
    assert norm_cat != "kurdistan"

    # Pipeline relevance field population rejects fake "kurdistan" & clears region
    rel = RelevanceEvaluation(
        score=8,
        is_breaking=False,
        reason="Deadly armed clashes",
        passed=True,
        category="kurdistan",
    )
    ArticlePipeline._populate_relevance_fields(art, rel)
    assert art.category == "military_conflict"
    assert art.region == ""

    # ContentFormatter NEVER emits ☀️ or 📂 کوردستان even if category="kurdistan" was passed directly
    art_forced = article_factory(forced_category="kurdistan")
    fmt = ContentFormatter()
    caption = fmt.format_caption(art_forced)
    message = fmt.format_telegram_message(art_forced)
    assert "☀️" not in caption
    assert "📂 کوردستان" not in caption
    assert "☀️" not in message
    assert "📂 کوردستان" not in message

    # Card generator must NOT resolve kurdistan pill color (amber) or Kurdistan flag (resolves Somalia instead)
    gen = NewsCardGenerator()
    resolved_flag = gen._resolve_article_flag_path(art_forced)
    assert resolved_flag is not None and resolved_flag.name == "somalia.png"
    with patch("processing.card_generator.resolve_category_display", wraps=__import__("processing.content_formatter", fromlist=["resolve_category_display"]).resolve_category_display) as spy_disp:
        card_bytes = gen.render_card_sync(art_forced)
        assert len(card_bytes) > 1000
        resolved_arg = spy_disp.call_args.args[0]
        assert resolved_arg != "kurdistan"
        assert resolved_arg == "military_conflict"
        img = Image.open(BytesIO(card_bytes))
        assert img.size == (1280, 720)


@pytest.mark.parametrize(
    "title,summary",
    [
        ("تێکهەڵچوون لە باشووری سودان بەردەوامە", "هێزە فیدراڵییەکان لە هەرێمی باشووری ڕۆژئاوا بڵاوەیان پێکرا."),
        ("شەڕ لە باکووری یەمەن و ڕۆژهەڵاتی وڵاتەکە", "ویلایەتە فیدراڵییەکان هۆشدارییان دا."),
        ("Ukraine forces advance in southwest region", "Federal authorities reported heavy fighting across the region."),
        ("ڕووداوێکی ئەمنی لە هەرێمی ڕۆژئاوا و باشوور", "حکومەتی فیدراڵی و دەسەڵاتی ویلایەت کۆبوونەوە."),
    ],
)
def test_bare_directional_and_generic_governance_terms_never_trigger_kurdistan(title: str, summary: str):
    art = Article(
        original_title=title,
        translated_title=title,
        original_summary=summary,
        translated_summary=summary,
        source_name="Al Jazeera",
        category="kurdistan",
    )
    assert is_genuine_kurdistan_event(art) is False
    assert is_bashur_article(art) is False
    assert select_background_theme(art) != THEME_KURDISTAN_BASHUR
    fmt = ContentFormatter()
    cap = fmt.format_caption(art)
    assert "☀️" not in cap
    assert "📂 کوردستان" not in cap


def test_foreign_headline_primary_location_guard_blocks_kurdistan_even_with_incidental_body_mention():
    art = Article(
        original_title="Somalia federal forces clash with regional militia in Baidoa",
        translated_title="لە سۆماڵ هێزە فیدراڵییەکان لەگەڵ هێزە ناوخۆییەکان پێکداهەڵپژان",
        original_summary="Analysts compared the federal budget structure to models such as Kurdistan Region.",
        translated_summary="چاودێران سیستەمەکەیان بە هەرێمی کوردستان بەراورد کردووە.",
        source_name="Reuters",
        category="kurdistan",
    )
    assert is_genuine_kurdistan_event(art) is False
    assert is_bashur_article(art) is False


@pytest.mark.parametrize(
    "title,summary,expect_bashur",
    [
        ("کۆبوونەوەی ئەنجوومەنی وەزیرانی هەرێمی کوردستان لە هەولێر", "حکوومەتی هەرێمی کوردستان بڕیاری نوێی دا.", True),
        ("هێزەکانی پێشمەرگە لە کەرکووک و سلێمانی ئامادەباشییان ڕاگەیاند", "وەزارەتی پێشمەرگە بەیاننامەی بڵاوکردەوە.", True),
        ("KRG and Baghdad hold talks on Erbil security and Duhok border", "Peshmerga officials attended the meeting.", True),
        ("Halabja provincial council meets on regional administration", "Officials in Sulaymaniyah and Halabja met.", True),
        ("پێشهاتی نوێ لە ڕۆژئاوای کوردستان و قامیشلۆ", "هێزەکانی سووریای دیموکرات بەیاننامەیان دەرکرد.", False),
        ("Rojava authorities in Qamishli issue new security statement", "SDF forces increased patrols.", False),
    ],
)
def test_genuine_kurdistan_articles_still_classify_and_badge_cleanly(
    title: str, summary: str, expect_bashur: bool
):
    art = Article(
        original_title=title,
        translated_title=title,
        original_summary=summary,
        translated_summary=summary,
        source_name="Kurdistan24",
        category="kurdistan",
    )
    assert is_genuine_kurdistan_event(art) is True
    assert is_bashur_article(art) is expect_bashur

    fmt = ContentFormatter()
    cap = fmt.format_caption(art)
    assert "☀️" in cap
    assert "📂 کوردستان" in cap
