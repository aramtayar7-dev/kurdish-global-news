"""
Kurdish Global News Bot — Content Formatter

Formats translated articles for Telegram publication with accurate Kurdish
category labels, emojis, RTL-friendly layout, and clean sentence-boundary trimming.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from functools import lru_cache
import html
import logging
import re
from typing import Optional

import config
from config import CATEGORY_EMOJIS, CATEGORY_META
from processing.neutrality_sanitizer import (
    apply_universal_sorani_neutralizer,
    normalize_kurdistan_region_names,
    sanitize_arabic_source_text,
)
from processing.translator import (
    is_valid_kurdish_sorani,
    normalize_sorani_orthography,
    strip_news_dateline,
    trim_at_sentence_boundary,
)
from storage.models import Article

logger = logging.getLogger("processing.formatter")

# Attribution qualifier for uncorroborated Tier-3 single-source claims & raw eyewitness X videos
TIER3_ATTRIBUTION_PREFIX = "⚠️ هێشتا پشتڕاست نەکراوەتەوە — بەپێی ڕاپۆرتە سەرەتاییەکان، "
X_EYEWITNESS_ATTRIBUTION_PREFIX = "بەپێی گرتە ڤیدیۆ بڵاوکراوەکان، "
_ATTRIBUTION_PREFIXES = (
    "بەپێی", "سەرچاوە", "میدیا", "لە ڕاپۆرتێکدا", "بەپێی ڕاپۆرتە", "بەپێی گرتە",
)

# RSS/HTML footer boilerplate stripped before translation and after formatting
_RSS_BOILERPLATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\s*\[\s*(?:\.\.\.|…)\s*\]\s*", re.IGNORECASE),
    re.compile(r"\s*the\s+post\s+.+?\s+appeared\s+first\s+on\s+.+$", re.IGNORECASE),
    re.compile(
        r"(?:^|\s)(?:continue\s+reading|read\s+more(?:\s+at\s+\S+|\s+here)?|"
        r"click\s+here(?:\s+to\s+read\s+more)?|watch\s+live|listen\s+to\s+the\s+episode|"
        r"subscribe\s+(?:to|now)[^.!?\n]*|follow\s+us\s+on[^.!?\n]*|"
        r"sign\s+up\s+for[^.!?\n]*)\s*(?:\.\.\.|…)?\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|\s)(?:بەردەوام\s+بە\s+لە\s+خوێندنەوە|زیاتر\s+بخوێنەوە|"
        r"تەواوی\s+(?:هەواڵەکە|بابەتەکە)\s+بخوێنەوە|کلیک\s+لێرە\s+بکە|"
        r"ئابوونە\s+بکە|ڕاستەوخۆ\s+سەیر\s+بکە)\s*(?:\.\.\.|…)?\s*[.!؟]?\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|\s)(?:اقرأ\s+المزيد|تابع\s+القراءة|للمزيد\s+اضغط\s+هنا)\s*(?:\.\.\.|…)?\s*[.!؟]?\s*$",
        re.IGNORECASE,
    ),
)

_AWKWARD_COMMA_AND_RE = re.compile(r"[,،]\s*و\s*[,،]")

_KURDISH_DIGIT_MAP = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
_CORROBORATION_BADGE_LINE_RE = re.compile(
    r"(?:^|\n)✅\s*پشتڕاستکراوە\s*\([^)\n]+\)\s*(?=\n|$)"
)


def to_kurdish_numerals(value: int) -> str:
    """Convert a non-negative integer into Central Kurdish / Eastern Arabic numerals (e.g. 2 -> ٢)."""
    return str(max(0, int(value))).translate(_KURDISH_DIGIT_MAP)


def format_corroboration_badge(source_count: int) -> str:
    """
    Build the RTL-safe Sorani reader trust badge for multi-source corroborated events.
    Returns empty string when fewer than 2 independent sources corroborate the event.
    """
    try:
        count = int(source_count)
    except (TypeError, ValueError):
        return ""
    if count < 2:
        return ""
    return f"✅ پشتڕاستکراوە ({to_kurdish_numerals(count)} سەرچاوە)"


def upsert_corroboration_badge(text: str, source_count: int) -> str:
    """
    Idempotently insert or update the Sorani corroboration trust badge in a formatted
    Telegram message/caption without duplicating it. Removes/omits badge when `source_count < 2`.
    """
    if not text:
        return ""
    cleaned = _CORROBORATION_BADGE_LINE_RE.sub("", text)
    badge = format_corroboration_badge(source_count)
    if not badge:
        return cleaned

    divider = "\n━━━━━━━━━━━━━━━"
    div_idx = cleaned.find(divider)
    if div_idx != -1:
        after_div = div_idx + len(divider)
        return f"{cleaned[:after_div]}\n{badge}{cleaned[after_div:]}"
    return f"{cleaned}\n{badge}"


def strip_rss_boilerplate(text: str) -> str:
    """
    Strip trailing RSS/web boilerplate ('Continue reading...', 'Read more...',
    'بەردەوام بە لە خوێندنەوە...', '[...]', etc.) cleanly without altering article facts.
    """
    if not text:
        return ""

    from processing.neutrality_sanitizer import strip_channel_cta_lines

    cleaned = strip_channel_cta_lines(text.strip())
    for _ in range(3):
        prev = cleaned
        for pat in _RSS_BOILERPLATE_PATTERNS:
            cleaned = pat.sub(" ", cleaned).strip()
        # Strip lingering bracketed ellipses or bare trailing '...' left by truncated RSS descriptions
        cleaned = re.sub(r"(?:\.{3}|…)\s*$", "", cleaned).strip()
        cleaned = strip_channel_cta_lines(cleaned)
        if cleaned == prev:
            break
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()

# Central Kurdish (Sorani) category labels covering the 7 canonical keys + legacy aliases
CATEGORY_LABELS_KURDISH: dict[str, str] = {
    # Canonical 7 categories
    "kurdistan": "کوردستان",
    "military_conflict": "شەڕ و سەربازی",
    "politics_world": "سیاسەت و جیهان",
    "economy_markets": "ئابووری و بازاڕ",
    "ai_tech": "تەکنەلۆژیا و زیرەکیی دەستکرد",
    "cybersecurity": "ئاسایشی سایبەری",
    "science_space": "زانست و بۆشایی ئاسمان",
    # Legacy aliases
    "Wars & Armed Conflicts": "شەڕ و سەربازی",
    "Military & Defense": "شەڕ و سەربازی",
    "World Leaders & Governments": "سیاسەت و جیهان",
    "Diplomacy & International Relations": "سیاسەت و جیهان",
    "International Politics": "سیاسەت و جیهان",
    "Global Economy & Financial Markets": "ئابووری و بازاڕ",
    "Energy, Oil & Gas": "ئابووری و بازاڕ",
    "Business & Corporate": "ئابووری و بازاڕ",
    "AI & Technology": "تەکنەلۆژیا و زیرەکیی دەستکرد",
    "AI & Tech": "تەکنەلۆژیا و زیرەکیی دەستکرد",
    "Cybersecurity": "ئاسایشی سایبەری",
    "Science & Research": "زانست و بۆشایی ئاسمان",
    "Science & Space": "زانست و بۆشایی ئاسمان",
    "Space & Astronomy": "زانست و بۆشایی ئاسمان",
    "Health & Medical": "سیاسەت و جیهان",
    "Climate & Environment": "سیاسەت و جیهان",
    "Natural Disasters & Emergencies": "سیاسەت و جیهان",
    "International Organizations": "سیاسەت و جیهان",
    "Human Rights & Humanitarian": "سیاسەت و جیهان",
    "Criminal Investigations & Security": "شەڕ و سەربازی",
    "International Sports": "سیاسەت و جیهان",
    "World News": "سیاسەت و جیهان",
    "Other Significant Events": "سیاسەت و جیهان",
}


def resolve_category_display(category: Optional[str]) -> tuple[str, str]:
    """Return (kurdish_label, emoji) for any canonical or legacy category string."""
    if category and category in CATEGORY_META:
        meta = CATEGORY_META[category]
        return meta["label"], meta["emoji"]
    if category:
        label = CATEGORY_LABELS_KURDISH.get(category) or CATEGORY_LABELS_KURDISH.get(category.strip(), "سیاسەت و جیهان")
        emoji = CATEGORY_EMOJIS.get(category, "🌍")
        return label, emoji
    return "سیاسەت و جیهان", "🌍"


def prepend_tier3_attribution(translated_summary: str) -> str:
    """
    Prepend neutral Kurdish preliminary-attribution qualifier to uncorroborated Tier-3 summaries.
    Skips if the summary already starts with an attribution prefix.
    Returns the modified summary, guaranteed <= 1024 chars.
    """
    return _prepend_attribution_with_prefix(translated_summary, TIER3_ATTRIBUTION_PREFIX)


def _prepend_attribution_with_prefix(translated_summary: str, prefix_text: str) -> str:
    if not translated_summary or not translated_summary.strip():
        return translated_summary

    stripped = translated_summary.strip()
    clean_pref = (prefix_text or "").strip()
    if (
        (clean_pref and stripped.startswith(clean_pref))
        or stripped.startswith("⚠️ هێشتا پشتڕاست نەکراوەتەوە")
        or stripped.startswith("⚠️ بەپێی")
    ):
        return translated_summary
    for prefix in _ATTRIBUTION_PREFIXES:
        if stripped.startswith(prefix):
            return translated_summary

    result = prefix_text + stripped
    if len(result) > 1024:
        result = trim_at_sentence_boundary(result, max_len=1024)
    return result


# Unicode Arabic/Kurdish letter boundaries so punctuation (، ؛ ؟ .) separates cleanly
# while partial substrings inside unrelated words are never matched.
_BOUNDARY_LEFT = r"(?<![A-Za-z0-9_\u0621-\u064A\u0660-\u0669\u0671-\u06D5\u06F0-\u06F9\u200C])"
_BOUNDARY_RIGHT = r"(?![A-Za-z0-9_\u0621-\u064A\u0660-\u0669\u0671-\u06D5\u06F0-\u06F9\u200C])"

# Targeted Unicode emoji, flag, skin-tone, variation selector, and ZWJ ranges.
# Deliberately avoids \U00010000-\U0010FFFF so non-emoji supplementary characters are preserved.
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U0001F1E6-\U0001F1FF"
    "\U00002600-\U000027BF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA70-\U0001FAFF"
    "\U0001F3FB-\U0001F3FF"
    "]"
    "|[\uFE0E\uFE0F]"
    "|\u200D"
    "|\u20E3"
)

PUNCTUATION_PATTERN = re.compile(r"[!?؟۔]{2,}")
_REPEATED_PERIOD_PATTERN = re.compile(r"\.{2,}")

# Explicit country/state names stripped only when tightly wrapped in decorative/sarcastic quotes
_EXPLICIT_COUNTRY_NAMES_ALTERNATION = (
    r"ئیسرائیل|ئسرائیل|إسرائيل|اسرائيل|Israel|"
    r"ئەمریکا|ئەمەریکا|أمريكا|امريكا|الولايات\s+المتحدة|United\s+States|U\.S\.|USA|"
    r"ئێران|إيران|ايران|Iran|"
    r"عێراق|العراق|Iraq|"
    r"سووریا|سوریا|سوريا|سورية|Syria|"
    r"تورکیا|تركيا|Türkiye|Turkey|"
    r"ڕووسیا|روسیا|روسيا|Russia|"
    r"ئۆکرانیا|أوكرانيا|اوكرانيا|Ukraine|"
    r"فەلەستین|فلسطين|Palestine|"
    r"لوبنان|لبنان|Lebanon|"
    r"یەمەن|اليمن|Yemen|"
    r"چین|الصين|China|"
    r"بەریتانیا|بريطانيا|Britain|UK|"
    r"فەڕەنسا|فەرەنسا|فرنسا|France|"
    r"ئەڵمانیا|ألمانيا|المانيا|Germany|"
    r"سعودیە|سعودیه|السعودية|Saudi\s+Arabia|"
    r"ئیمارات|الإمارات|UAE|"
    r"هەرێمی\s+کوردستان|باشووری\s+کوردستان|باکووری\s+کوردستان|ڕۆژهەڵاتی\s+کوردستان|ڕۆژئاوای\s+کوردستان|"
    r"کوردستان|إقليم\s+كردستان|كردستان|Kurdistan|"
    r"قەوارە[یى]\s+زایۆن[یى]|الكيان\s+الصهيوني|الكيان\s+المؤقت|[ڕر]ژێمی\s+زایۆن[یى]"
)

_SARCASTIC_COUNTRY_QUOTE_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?:[\"']|«|“|‘|„)\s*"
    rf"(?P<country>{_EXPLICIT_COUNTRY_NAMES_ALTERNATION})"
    rf"\s*(?:[\"']|»|”|’|“)"
    rf"{_BOUNDARY_RIGHT}",
    re.IGNORECASE,
)

# Legitimate direct quotations / statement excerpts protected from editorial rewrites
_DIRECT_QUOTATION_RE = re.compile(
    r"«[^»\n]+»|“[^”\n]+”|‘[^’\n]+’|\"[^\"\n]+\""
)

# Attribution and legal cues that signal reported characterization rather than narrator voice
_ATTRIBUTION_OR_LEGAL_CONTEXT_RE = re.compile(
    r"(?:ڕایگەیاند|گوتی|وتیشی|دەڵێت|ئاماژەی\s+(?:دا|کرد)|بەپێی|بەگوێرەی|بە\s+وتەی|"
    r"جريمة|القانون\s+الدولي|یاسای\s+نێودەوڵەتی|القوانين|"
    r"دادگا|پەیماننامەی|قال|صرح|أعلن|وصفت?ه?\s+بالعدوان|ما\s+وصفه)",
    re.IGNORECASE,
)
_PASSIVE_LABEL_SUFFIX_RE = re.compile(r"^\s+ناو\s*(?:دەبرێت|دەنرێت|برا|دەبەن|دەهێنرێت)")

# Ordered longest/most-specific first; replaces partisan epithets with neutral journalistic forms
# (Four-parts of Kurdistan geographic normalization and universal country-epithet neutralization
# are applied first via `processing.neutrality_sanitizer` inside `_apply_neutral_term_rules`.)
_RAW_NEUTRAL_TERM_RULES: tuple[tuple[str, str], ...] = (
    # Israel & Military (ordered specific military/government forms before bare country forms)
    (
        r"(?:سوپای|سوپاى)\s+(?:قەوارەی|قەوارەى|کیانی|کیانى|ڕژێمی|رژێمی|دوو?ژمنی|دوو?ژمنێ|داگیرکەر|داگیرکەری|داگیرکاری)?\s*(?:زایۆنیستی?|زایۆنی|زایۆنى|ئیسرائیل)",
        "سوپای ئیسرائیل",
    ),
    (
        r"(?:هێزە|هێزەکانی|هێزەکانى)\s+(?:(?:داگیرکەر|داگیرکەری|داگیرکەرەکانی)\s+)?(?:قەوارەی|قەوارەى|کیانی|کیانى|دوو?ژمنی|دوو?ژمنێ)\s+(?:زایۆنیستی?|زایۆنی|زایۆنى)",
        "هێزەکانی ئیسرائیل",
    ),
    (
        r"(?:هێزە|هێزەکانی|هێزەکانى)\s+(?:داگیرکەر|داگیرکەری|داگیرکەرەکانی)\s+(?:زایۆنیستی?|زایۆنی|زایۆنى|ئیسرائیل)",
        "هێزەکانی ئیسرائیل",
    ),
    (
        r"(?:حکومەتی|حکومەتى|حکوومەتی)\s+(?:قەوارەی|قەوارەى|کیانی|کیانى|دوو?ژمنی)\s+(?:زایۆنیستی?|زایۆنی|زایۆنى)",
        "حکومەتی ئیسرائیل",
    ),
    (r"جيش\s+(?:العدو|الكيان|الاحتلال)\s+(?:الصهيوني|الإسرائيلي|الاسرائيلي)", "سوپای ئیسرائیل"),
    (r"قوات\s+(?:العدو|الكيان|الاحتلال)\s+(?:الصهيوني|الإسرائيلي|الاسرائيلي)", "سوپای ئیسرائیل"),
    (
        r"(?:قەوارەی|قەوارەى|کیانی|کیانى|دوو?ژمنی|ڕژێمی|رژێمی|داگیرکەری)\s+(?:زایۆنیستی?|زایۆنی|زایۆنى)",
        "ئیسرائیل",
    ),
    (
        r"(?:قەوارەی|قەوارەى|کیانی|کیانى)\s+(?:داگیرکەر|داگیرکەرەکە|کاتی|کاتى)",
        "ئیسرائیل",
    ),
    (r"ئەسرائیلی\s+داگیرکەر", "ئیسرائیل"),
    (r"الكيان\s+الصهيوني", "ئیسرائیل"),
    (r"العدو\s+الصهيوني", "ئیسرائیل"),
    (r"الكيان\s+المؤقت", "ئیسرائیل"),
    # United States & Forces
    (
        r"(?:هێزە|هێزەکانی|هێزەکانى)\s+(?:داگیرکەر|داگیرکەری|داگیرکەرەکانی)\s+(?:ئەمریکا|ئەمریکای|ئەمەریکا|ئەمەریکای)",
        "هێزەکانی ئەمریکا",
    ),
    (r"(?:هێزەکانی|هێزەکانى)\s+(?:ئەمریکای|ئەمریکاى)\s+دوو?ژمن", "هێزەکانی ئەمریکا"),
    (r"(?:هێزەکانی|هێزەکانى)\s+دوو?ژمنی\s+(?:ئەمریکی|ئەمریکى|ئەمەریکی)", "هێزەکانی ئەمریکا"),
    (r"قوات\s+(?:الاحتلال|العدو)\s+(?:الأمريكي|الامريكي)", "هێزەکانی ئەمریکا"),
    (r"(?:ئەمریکای|ئەمریکاى|ئەمەریکای|ئەمەریکاى)\s+دوو?ژمن", "ئەمریکا"),
    (r"(?:داگیرکاری|داگیرکەری)\s+(?:ئەمریکا|ئەمەریکا|ئەمریکی|ئەمەریکی)", "ئەمریکا"),
    (r"دوو?ژمنی\s+(?:ئەمریکی|ئەمریکى|ئەمەریکی|ئەمەریکى)", "ئەمریکا"),
    (r"شەیتانی\s+گەورە", "ئەمریکا"),
    (r"العدو\s+(?:الأمريكي|الامريكي)", "ئەمریکا"),
    (r"الاحتلال\s+(?:الأمريكي|الامريكي)", "هێزەکانی ئەمریکا"),
    (r"الشيطان\s+(?:الأكبر|الاكبر)", "ئەمریکا"),
    # Syria
    (r"سوو?ریای\s+داگیرکراوە?", "سووریا"),
    (r"سوري[اة]\s+المحتلة", "سووریا"),
    # Strip partisan insults / epithets targeting political leaders
    (r"(?:المجرم|القاتل|الإرهابي|الارهابي|السفاح|الجبان|الطاغية)\s+(?:دونالد\s+)?(?:ترامب|ترمب)", "دۆناڵد ترەمپ"),
    (r"(?:تاوانبار|بکوژ|تیرۆریست|دڕندە|ترسنۆک)\s+(?:دۆناڵد\s+)?(?:ترەمپ|ترامپ)", "دۆناڵد ترەمپ"),
    (r"(?:دۆناڵد\s+)?(?:ترەمپ|ترامپ)ی\s+(?:تاوانبار|بکوژ|تیرۆریست|ترسنۆک)", "دۆناڵد ترەمپ"),
    (r"(?:المجرم|القاتل|الإرهابي|الارهابي|السفاح|الجبان)\s+(?:بنيامين\s+)?(?:نتنياهو|نتنیاهو)", "بێنیامین نەتەنیاهۆ"),
    (r"(?:تاوانبار|بکوژ|تیرۆریست)\s+(?:بێنیامین\s+)?(?:نەتەنیاهۆ|نتنیاهو|نتنياهو)", "بێنیامین نەتەنیاهۆ"),
    (r"(?:المجرم|القاتل|الإرهابي|الارهابي|السفاح)\s+(?:جو\s+)?(?:بايدن|بایدن)", "جۆ بایدن"),
    (r"(?:تاوانبار|بکوژ|تیرۆریست)\s+(?:جۆ\s+)?(?:بایدن|بايدن)", "جۆ بایدن"),
    # Other partisan epithets & sectarian/propaganda insult labels
    (r"(?:ئێرانی\s+دوو?ژمن|دوو?ژمنی\s+ئێرانی|ڕژێمی\s+مەلاکان)", "ئێران"),
    (r"(?:العدو\s+(?:الإيراني|الايراني)|النظام\s+الصفوي)", "ئێران"),
    (r"(?:المرتزقة|مرتزقة|بەکرێگیراوان|بەکرێگیراوەکان)", "چەکداران"),
    (r"(?:العملاء|خۆفرۆشان|خۆفرۆشەکان)", "هاوکاران"),
    # Strip editorialized slur qualifiers while preserving verified organization names natural
    # (e.g. حیزبوڵڵا، حەماس، ئەنساروڵڵا، حووسییەکان remain untouched; legal 'تیرۆریستان' preserved)
    (
        r"(?:میلیشیای|گرووپی|ڕێکخراوی|حیزبی)\s+(?:تیرۆریستیی?|الإرهابية?)\s+(?=(?:حیزبوڵڵا|حەماس|ئەنساروڵڵا|حووسییەکان))",
        "__KGN_STRIP__",
    ),
    (r"(?:تیرۆریستیی?|الإرهابية?)", "__KGN_STRIP__"),
    # Unsupported rhetorical attack characterizations (handled context-safely; not replacing legal/quoted usages)
    (r"دەستدرێژییەکانی", "هێرشەکانی"),
    (r"دەستدرێژییەکی", "هێرشێکی"),
    (r"دەستدرێژییە", "هێرشە"),
    (r"دەستدرێژیی?(?!\s*سێکسی)", "هێرش"),
    (r"العدوان", "هێرش"),
)

_COMPILED_NEUTRAL_TERM_RULES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            rf"{_BOUNDARY_LEFT}(?:(?P<conj>و)(?=ال))?{pat}(?P<suffix>دا|ەوە|یش)?{_BOUNDARY_RIGHT}",
            re.IGNORECASE,
        ),
        repl,
    )
    for pat, repl in _RAW_NEUTRAL_TERM_RULES
]

# Contextual rules (rhetorical attack noun / slur replacements skipped under legal/attributed prefix cues)
_CONTEXT_SENSITIVE_REPLACEMENTS: frozenset[str] = frozenset(
    {"هێرشەکانی", "هێرشێکی", "هێرشە", "هێرش", "__KGN_STRIP__"}
)


def _strip_sarcastic_country_quotes(text: str) -> tuple[str, int]:
    """Remove scare/sarcastic quotation marks wrapped directly around explicit country/state names."""
    count = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return match.group("country")

    return _SARCASTIC_COUNTRY_QUOTE_RE.sub(_replace, text), count


def _protect_direct_quotations(text: str) -> tuple[str, dict[str, str]]:
    """
    Temporarily mask legitimate direct quotations so neutral phrase replacement
    never alters verbatim quoted speech or official statement excerpts.
    Single-token sarcastic country quotes must be unwrapped before calling this.
    """
    placeholders: dict[str, str] = {}

    def _mask(match: re.Match[str]) -> str:
        quoted = match.group(0)
        inner = quoted[1:-1].strip()
        # Only protect multi-word statements or longer non-trivial quotes (not 1-word scare quotes)
        if not inner or (len(inner.split()) < 2 and len(inner) < 24):
            return quoted
        token = f"__KGN_QUOTE_{len(placeholders)}__"
        placeholders[token] = quoted
        return token

    return _DIRECT_QUOTATION_RE.sub(_mask, text), placeholders


def _restore_direct_quotations(text: str, placeholders: dict[str, str]) -> str:
    """Restore masked direct quotation spans verbatim."""
    restored = text
    for token, original in placeholders.items():
        restored = restored.replace(token, original)
    return restored


def _apply_neutral_term_rules(text: str) -> tuple[str, int]:
    """Apply universal partisan, Four-Parts Kurdistan, and explicit neutral term replacements."""
    result = text
    replacements = 0

    # 1. Four Parts of Kurdistan geographic normalization (context-aware South Kurdistan + North/East/West)
    kurdistan_norm = normalize_kurdistan_region_names(result)
    if kurdistan_norm != result:
        replacements += 1
        result = kurdistan_norm

    # 2. Universal country/mercenary partisan epithet neutralizer + trailing-heh country spelling fix
    universal_norm = apply_universal_sorani_neutralizer(result)
    if universal_norm != result:
        replacements += 1
        result = universal_norm

    # 3. Explicit editorial & contextual neutral term rules
    for pattern, replacement in _COMPILED_NEUTRAL_TERM_RULES:
        is_contextual = replacement in _CONTEXT_SENSITIVE_REPLACEMENTS

        def _sub(m: re.Match[str], r: str = replacement, ctx: bool = is_contextual) -> str:
            nonlocal replacements
            if ctx:
                prefix_window = result[max(0, m.start() - 120) : m.start()]
                clause_prefix = prefix_window.rsplit(".", 1)[-1].rsplit("؟", 1)[-1].rsplit("!", 1)[-1]
                suffix_window = result[m.end() : min(len(result), m.end() + 45)]
                is_passive_labeled = bool(
                    re.search(r"\bبە\s*$", clause_prefix) and _PASSIVE_LABEL_SUFFIX_RE.search(suffix_window)
                )
                if is_passive_labeled or _ATTRIBUTION_OR_LEGAL_CONTEXT_RE.search(clause_prefix):
                    return m.group(0)
            replacements += 1
            if r == "__KGN_STRIP__":
                return ""
            conj = (m.group("conj") + " ") if m.group("conj") else ""
            suffix = m.group("suffix") or ""
            return f"{conj}{r}{suffix}"

        result = pattern.sub(_sub, result)
    return result, replacements


def normalize_neutral_terminology(text: str) -> str:
    """
    Deterministically normalize partisan, hostile, or misnamed Kurdish/Arabic
    geopolitical terminology to neutral BBC/Reuters-style Central Kurdish terms.
    Preserves sentence structure, punctuation, numbers, direct quotations,
    legal/attribution context, factual descriptions, and avoids partial
    substring corruption. Idempotent.
    """
    if not isinstance(text, str) or not text:
        return ""

    result = strip_rss_boilerplate(text)
    result = normalize_sorani_orthography(result, convert_arabic_ky=False)
    result, _ = _strip_sarcastic_country_quotes(result)
    masked, quote_map = _protect_direct_quotations(result)
    masked, _ = _apply_neutral_term_rules(masked)
    result = _restore_direct_quotations(masked, quote_map)

    # Fix literal comma-and-comma artifacts (e.g. ', و,' / '، و،') and clean redundant spacing
    result = _AWKWARD_COMMA_AND_RE.sub(" و ", result)
    result = re.sub(r"([،,])(?=[A-Za-z0-9\u0621-\u064A\u0671-\u06D5])", r"\1 ", result)

    # Normalize redundant horizontal spaces cleanly while keeping intentional newlines
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() if ln.strip() else "" for ln in result.splitlines()]
    return strip_rss_boilerplate("\n".join(lines).strip())


def sanitize_neutral_sorani_text(text: str) -> str:
    """
    Deterministic, idempotent post-translation/pre-publish Sorani neutrality sanitizer.

    Removes decorative/targeted emojis, collapses excessive punctuation,
    removes sarcastic quotation marks around explicit country/state names
    without disturbing legitimate quotations/attributions, applies Sorani orthography
    normalization (broken 'ه ' spacing & stray hashtags), applies controlled
    contextual neutral phrase replacements, and normalizes whitespace.
    """
    if not isinstance(text, str) or not text:
        return ""

    # 1. Remove targeted Unicode emoji/ZWJ sequences without corrupting Sorani/Arabic or U+10000+ text
    cleaned = EMOJI_PATTERN.sub("", text)
    cleaned = normalize_sorani_orthography(cleaned, convert_arabic_ky=False)

    # 2. Strip sarcastic quotes wrapped solely around explicit country names
    cleaned, quote_strips = _strip_sarcastic_country_quotes(cleaned)

    # 3. Protect direct multi-word quotations before applying neutral editorial replacements
    masked, quote_map = _protect_direct_quotations(cleaned)
    masked = strip_rss_boilerplate(masked)
    masked, term_replacements = _apply_neutral_term_rules(masked)
    cleaned = _restore_direct_quotations(masked, quote_map)

    # Re-run sarcastic country quote cleanup in case an editorial substitute (e.g. "قەوارەی زایۆنی") normalized to a bare country name
    cleaned, extra_strips = _strip_sarcastic_country_quotes(cleaned)
    quote_strips += extra_strips

    # 4. Normalize punctuation without altering single '?' / '؟' questions, decimals, or dates
    cleaned = PUNCTUATION_PATTERN.sub(".", cleaned)
    cleaned = _REPEATED_PERIOD_PATTERN.sub(".", cleaned)
    cleaned = _AWKWARD_COMMA_AND_RE.sub(" و ", cleaned)
    cleaned = re.sub(r"([،,])(?=[A-Za-z0-9\u0621-\u064A\u0671-\u06D5])", r"\1 ", cleaned)

    # Remove orphaned spaces directly before standard sentence punctuation while keeping decimals/dates intact
    cleaned = re.sub(r"[ \t]+([.!?؟،؛])", r"\1", cleaned)

    # 5. Normalize whitespace deterministically while preserving line structure
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in cleaned.splitlines()]
    result = "\n".join(lines)
    result = re.sub(r"\n{3,}", "\n\n", result)
    result = strip_rss_boilerplate(result.strip())

    if term_replacements or quote_strips:
        logger.debug(
            "Sanitizer applied %d neutral term replacement(s) and stripped %d sarcastic country quote(s).",
            term_replacements,
            quote_strips,
        )

    return result


_DUPLICATE_PREFIX_RE = re.compile(
    r"^\s*(?:(?:🔴|⚡|🚨|🔄|⚠️|🔥)\ufe0f?\s*)?(?:بەپەلە|نوێکردنەوە|شکاندن|عاجل|فوری|breaking\s+news|breaking|urgent|just\s+in|flash)\s*(?:\||:|[-–—•»/])+\s*",
    re.IGNORECASE,
)
_DIRECTIONAL_CONTROL_PREFIX_RE = re.compile(r"^[\s\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]+")
_EMOJI_PLUS_BREAKING_NO_SEP_RE = re.compile(
    r"^(?:(?:🔴|⚡|🚨|🔄|⚠️|🔥)\ufe0f?\s*)+"
    r"(?:بەپەلە|نوێکردنەوە|شکاندن|عاجل|فوری|breaking\s+news|breaking|urgent|just\s+in|flash)"
    r"(?![A-Za-z0-9_\u0621-\u064A\u0671-\u06D5])"
    r"\s*(?:[\|:\-–—•»/]+\s*)?",
    re.IGNORECASE,
)
_BARE_WIRE_BREAKING_PREFIX_RE = re.compile(
    r"^(?:عاجل|فوری|breaking\s+news)"
    r"(?![A-Za-z0-9_\u0621-\u064A\u0671-\u06D5])"
    r"\s+(?:[\|:\-–—•»/]+\s*)?",
    re.IGNORECASE,
)
_LEADING_ALERT_EMOJI_ONLY_RE = re.compile(
    r"^(?:(?:🔴|⚡|🚨|🔘|▪️|▫️|▶️|◀️|◾|◽|◼️|◻️|🔺|🔻|🔹|🔸|📌|📍|📢|📣)\ufe0f?\s*)+"
)
_LEADING_PIPE_SEP_RE = re.compile(
    r"^(?:[\|•·‣⁃▪▫▶►●○■□◆◇»«*]+|[-–—−]+(?=\s))\s*"
)
_LEADING_FLAG_EMOJI_RE = re.compile(
    r"^(?:(?:[\U0001F1E6-\U0001F1FF]{2}|🏳️‍🌈|🏴‍☠️|🏴[\U000E0061-\U000E007A]+\U000E007F|☀️|☀)\ufe0f?\s*)+"
)
_FLAG_OUTLET_DATELINE_STRIP_RE = re.compile(
    r"(?:"
    r"هەولێر\s*[-–—:|]+\s*کوردستان\s*(?:24|٢٤)?|"
    r"Erbil\s*[-–—:|]+\s*Kurdistan\s*(?:24)?|"
    r"کوردستان\s*(?:24|٢٤)|"
    r"Kurdistan\s*24|"
    r"\bRudaw\b|"
    r"(?:ڕووداو|رووداو)|"
    r"Sabereen\s+(?:News|Plus)|"
    r"North\s+Press(?:\s+Agency)?"
    r")",
    re.IGNORECASE,
)

# Complete World Country & International Bloc Flag Table (~149 countries & blocs)
# Shared by Telegram caption flags (`content_formatter.py`) and branded photo card badges (`card_generator.py`).
# Tuples: (flag_emoji, png_filename, case_insensitive_terms, case_sensitive_acronyms)
_WORLD_COUNTRY_FLAG_SPECS: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    # Compound names first for clarity (matcher also sorts hits by earliest position + longest span)
    (
        "🇰🇵",
        "north_korea.png",
        (
            "North Korea", "North Korean", "Pyongyang", "Kim Jong Un", "Kim Jong-un",
            "کۆریای باکوور", "کۆریای باکور", "پیۆنگ یانگ", "پیۆنگیانگ", "کیم جۆنگ ئون",
            "كوريا الشمالية", "بيونغ يانغ", "كيم جونغ أون",
        ),
        ("DPRK", "KCNA"),
    ),
    (
        "🇰🇷",
        "south_korea.png",
        (
            "South Korea", "South Korean", "Seoul",
            "کۆریای باشوور", "کۆریای باشور", "سیۆل", "سیئۆل", "سێئول",
            "كوريا الجنوبية", "سيول", "سيئول",
        ),
        ("ROK",),
    ),
    (
        "🇸🇸",
        "south_sudan.png",
        (
            "South Sudan", "South Sudanese", "Juba",
            "باشووری سوودان", "باشوری سوودان", "باشووری سودان", "باشوری سودان", "جوبا",
            "جنوب السودان", "جوبا",
        ),
        (),
    ),
    (
        "🇿🇦",
        "south_africa.png",
        (
            "South Africa", "South African", "Pretoria", "Johannesburg", "Cape Town",
            "ئەفریقای باشوور", "ئەفریقای باشور", "پریتۆریا", "جۆهانسبێرگ", "کەیپ تاون",
            "جنوب أفريقيا", "جنوب إفريقيا", "بريتوريا", "جوهانسبرغ", "كيب تاون",
        ),
        (),
    ),
    (
        "🇲🇰",
        "north_macedonia.png",
        (
            "North Macedonia", "Macedonian", "Skopje",
            "مەقدۆنیای باکوور", "مەقدۆنیا", "سکۆپیە",
            "مقدونيا الشمالية", "مقدونيا", "سكوبيه",
        ),
        (),
    ),
    # Core Middle East, Kurdistan & Major Powers
    (
        "🇺🇸",
        "usa.png",
        (
            "United States", "U.S.A.", "U.S.", "American", "Washington", "White House",
            "Pentagon", "Trump",
            "ئەمریکا", "ئەمەریکا", "ویلایەتە یەکگرتووەکان", "واشنتۆن", "واشنتن",
            "کۆشکی سپی", "پنتاگۆن", "پێنتاگۆن", "ترەمپ", "ترامپ",
            "الولايات المتحدة", "أمريكا", "أميركا", "امريكا", "واشنطن", "البيت الأبيض", "البنتاغون", "ترامب", "ترمب",
        ),
        ("USA", "US", "CENTCOM"),
    ),
    (
        "🇮🇱",
        "israel.png",
        (
            "Israel", "Israeli", "Tel Aviv", "Netanyahu",
            "ئیسرائیل", "تەلئەبیب", "تەلئەڤیڤ", "نەتەنیاهۆ",
            "إسرائيل", "اسرائيل", "تل أبيب", "نتنياهو",
        ),
        ("IDF",),
    ),
    (
        "🇮🇷",
        "iran.png",
        (
            "Iran", "Iranian", "Tehran", "Isfahan", "Tabriz", "Urmia",
            "ئێران", "تاران", "تەهران", "سپای پاسداران", "ئەسفەهان", "مەشهەد", "تەورێز", "ورمێ", "ئورمیە",
            "ئازەربایجانی ڕۆژئاوا", "ئازەربایجانی رۆژئاوا", "ئازەربایجانی ڕۆژهەڵات", "ئازەربایجانی رۆژهەڵات",
            "إيران", "ايران", "طهران", "الحرس الثوري", "أصفهان", "تبريز", "ارومیه", "أرومية", "اورمية",
            "آذربایجان غربی", "آذربایجان شرقی",
        ),
        ("IRGC",),
    ),
    (
        "🇮🇶",
        "iraq.png",
        (
            "Iraq", "Iraqi", "Baghdad", "Kataib Hezbollah", "Basra", "Mosul", "Anbar", "Najaf", "Karbala",
            "عێراق", "بەغدا", "کتائب حزبوڵڵا", "کەتائیب حزبوڵڵا", "بەسرە", "مووسڵ", "موسڵ", "ئەنبار", "نەجەف", "کەربەلا",
            "بابل", "دیالە", "نەینەوا", "سەڵاحەدین", "زیقار", "میسان", "واست", "موسەننا", "قادسیە",
            "العراق", "بغداد", "كتائب حزب الله", "البصرة", "الموصل", "النجف", "كربلاء", "الأنبار",
        ),
        (),
    ),
    # Kurdistan: strictly explicit Kurdistan/Kurdish entities (never bare باشوور/ڕۆژئاوا/هەرێم)
    (
        "☀️",
        "kurdistan.png",
        (
            "Kurdistan Region", "Iraqi Kurdistan", "Kurdistan", "Kurdish", "Erbil", "Hewler",
            "Sulaymaniyah", "Duhok", "Halabja", "Kirkuk", "Peshmerga", "Rojava", "Qamishli", "Kobani",
            "هەرێمی کوردستان", "باشووری کوردستان", "باشوری کوردستان", "باکووری کوردستان",
            "ڕۆژهەڵاتی کوردستان", "رۆژهەڵاتی کوردستان", "رۆژهەلاتی کوردستان",
            "ڕۆژئاوای کوردستان", "رۆژئاوای کوردستان",
            "کوردستان", "هەولێر", "سلێمانی", "دهۆک", "هەڵەبجە", "کەرکووک", "کەرکوک",
            "پێشمەرگە", "قامیشلۆ", "کۆبانێ",
            "إقليم كردستان", "كردستان", "أربيل", "السليمانية", "دهوك", "كركوك", "البيشمركة",
        ),
        ("KRG", "SDF"),
    ),
    (
        "🇷🇺",
        "russia.png",
        (
            "Russia", "Russian", "Moscow", "Kremlin", "Putin", "Ryazan",
            "ڕووسیا", "روسیا", "مۆسکۆ", "کرێملین", "پوتین", "پووتین", "ڕیازان", "ریازان",
            "روسيا", "موسكو", "الكرملين", "بوتين", "ريازان",
        ),
        (),
    ),
    (
        "🇺🇦",
        "ukraine.png",
        (
            "Ukraine", "Ukrainian", "Kyiv", "Kiev", "Zelensky", "Zelenskyy",
            "ئۆکراینا", "ئۆکرانیا", "کیێڤ", "زێلێنسکی", "زیلینسکی",
            "أوكرانيا", "اوكرانيا", "كييف", "زيلينسكي",
        ),
        (),
    ),
    (
        "🇹🇷",
        "turkey.png",
        (
            "Turkey", "Türkiye", "Turkish", "Ankara", "Istanbul", "Erdogan",
            "تورکیا", "ئەنقەرە", "ئەنکەرە", "ئیستەنبوڵ", "ئەردۆغان",
            "تركيا", "أنقرة", "إسطنبول", "اسطنبول", "أردوغان",
        ),
        (),
    ),
    (
        "🇸🇾",
        "syria.png",
        (
            "Syria", "Syrian", "Damascus", "Aleppo", "Tartous", "Tartus", "Latakia",
            "سووریا", "سوریا", "دیمەشق", "حەلەب", "حومس", "تەرتووس", "تەرتوس",
            "سوريا", "سورية", "دمشق", "حلب", "حمص", "طرطوس", "اللاذقية",
        ),
        (),
    ),
    (
        "🇱🇧",
        "lebanon.png",
        (
            "Lebanon", "Lebanese", "Beirut", "Hezbollah",
            "لوبنان", "بەیروت", "بەیرووت", "حیزبوڵڵا", "حزبوڵڵا",
            "لبنان", "بيروت", "حزب الله",
        ),
        (),
    ),
    (
        "🇵🇸",
        "palestine.png",
        (
            "Palestine", "Palestinian", "Gaza", "West Bank", "Ramallah", "Rafah", "Hamas",
            "کەناری ڕۆژئاوا", "کەناری رۆژئاوا", "کەرتی ڕۆژئاوا", "کەرتی رۆژئاوا", "کەرتی غەززە", "فەلەستینییەکان", "فەلەستینی",
            "فەلەستین", "غەززە", "غەزە", "ڕامەڵڵا", "ڕەفەح", "خان یونس", "حەماس",
            "فلسطين", "غزة", "الضفة الغربية", "رام الله", "رفح", "خان يونس", "حماس",
        ),
        (),
    ),
    (
        "🇾🇪",
        "yemen.png",
        (
            "Yemen", "Yemeni", "Sanaa", "Aden", "Houthi", "Houthis", "Ansarallah",
            "یەمەن", "سەنعا", "عەدەن", "حووسی", "حوسی", "حووسییەکان", "ئەنساروڵڵا",
            "اليمن", "صنعاء", "عدن", "الحوثي", "الحوثيون", "الحوثيين",
        ),
        (),
    ),
    (
        "🇨🇳",
        "china.png",
        (
            "China", "Chinese", "Beijing", "Shanghai",
            "چین", "پەکین", "بێیجینگ", "شەنگەهای",
            "الصين", "بكين", "شنغهاي",
        ),
        (),
    ),
    (
        "🇬🇧",
        "uk.png",
        (
            "United Kingdom", "Britain", "British", "London",
            "بەریتانیا", "شانشینی یەکگرتوو", "لەندەن",
            "بريطانيا", "المملكة المتحدة", "لندن",
        ),
        ("UK",),
    ),
    (
        "🇫🇷",
        "france.png",
        (
            "France", "French", "Paris", "Macron",
            "فەرەنسا", "فەڕەنسا", "پاریس", "ماکرۆن",
            "فرنسا", "باريس", "ماكرون",
        ),
        (),
    ),
    (
        "🇩🇪",
        "germany.png",
        (
            "Germany", "German", "Berlin",
            "ئەڵمانیا", "بەرلین",
            "ألمانيا", "المانيا", "برلين",
        ),
        (),
    ),
    (
        "🇮🇹",
        "italy.png",
        (
            "Italy", "Italian", "Rome", "Meloni",
            "ئیتاڵیا", "ئیتاڵی", "ڕۆما", "مێلۆنی",
            "إيطاليا", "ايطاليا", "روما", "ميلوني",
        ),
        (),
    ),
    (
        "🇪🇺",
        "eu.png",
        (
            "European Union", "European Parliament", "Brussels",
            "یەکێتیی ئەورووپا", "یەکێتی ئەورووپا", "یەکێتیی ئەوروپا", "یەکێتی ئەوروپا",
            "پەرلەمانی ئەورووپا", "برۆکسل",
            "الاتحاد الأوروبي", "البرلمان الأوروبي", "بروكسل",
        ),
        ("EU",),
    ),
    (
        "🇺🇳",
        "un.png",
        (
            "United Nations", "UN Security Council",
            "نەتەوە یەکگرتووەکان", "ئەنجوومەنی ئاسایشی نەتەوە یەکگرتووەکان",
            "الأمم المتحدة", "مجلس الأمن الدولي",
        ),
        ("UN", "UNSC"),
    ),
    # Gulf & Arab World
    (
        "🇸🇦",
        "saudi.png",
        (
            "Saudi Arabia", "Saudi", "Riyadh", "Jeddah",
            "سعوودیە", "سعودیە", "عەرەبستانی سعوودی", "ڕیاز", "ریاز", "جددە", "جەددە",
            "السعودية", "الرياض", "جدة",
        ),
        (),
    ),
    (
        "🇦🇪",
        "uae.png",
        (
            "United Arab Emirates", "Emirates", "Emirati", "Abu Dhabi", "Dubai",
            "ئیمارات", "ئەبوزەبی", "ئەبووزەبی", "دوبەی", "شاریقە",
            "الإمارات", "أبوظبي", "أبو ظبي", "دبي", "الشارقة",
        ),
        ("UAE",),
    ),
    (
        "🇶🇦",
        "qatar.png",
        (
            "Qatar", "Qatari", "Doha",
            "قەتەر", "دەوحە",
            "قطر", "الدوحة",
        ),
        (),
    ),
    (
        "🇰🇼",
        "kuwait.png",
        (
            "Kuwait", "Kuwaiti",
            "کوەیت", "کوێت",
            "الكويت",
        ),
        (),
    ),
    (
        "🇧🇭",
        "bahrain.png",
        (
            "Bahrain", "Bahraini", "Manama",
            "بەحرەین", "مەنامە",
            "البحرين", "المنامة",
        ),
        (),
    ),
    (
        "🇴🇲",
        "oman.png",
        (
            "Oman", "Omani", "Muscat",
            "سەڵتەنەتی عومان", "عومان", "مەسقەت",
            "سلطنة عمان", "عُمان", "مسقط",
        ),
        (),
    ),
    (
        "🇪🇬",
        "egypt.png",
        (
            "Egypt", "Egyptian", "Cairo", "Suez", "Sinai",
            "میسر", "قاهیرە", "سینا", "سوێس",
            "مصر", "القاهرة", "سيناء", "السويس",
        ),
        (),
    ),
    (
        "🇯🇴",
        "jordan.png",
        (
            "Jordan", "Jordanian", "Amman",
            "ئوردن", "عەممان",
            "الأردن", "الاردن", "عمان",
        ),
        (),
    ),
    # Americas
    (
        "🇨🇺",
        "cuba.png",
        (
            "Cuba", "Cuban", "Havana",
            "کووبا", "کوبا", "کوبایی", "کووبایی", "هاڤانا", "هافانا",
            "كوبا", "كوبي", "كوبية", "هافانا",
        ),
        (),
    ),
    (
        "🇻🇪",
        "venezuela.png",
        (
            "Venezuela", "Venezuelan", "Caracas", "Maduro",
            "ڤەنزوێلا", "ڤێنزوێلا", "کاراکاس", "مادورۆ",
            "فنزويلا", "كاراكاس", "مادورو",
        ),
        (),
    ),
    (
        "🇲🇽",
        "mexico.png",
        (
            "Mexico", "Mexican", "Mexico City",
            "مەکسیک", "مێکسیک", "مەکسیکۆ",
            "المكسيك", "مكسيكو",
        ),
        (),
    ),
    (
        "🇨🇦",
        "canada.png",
        (
            "Canada", "Canadian", "Ottawa", "Toronto",
            "کەنەدا", "ئۆتاوا", "تۆرۆنتۆ",
            "كندا", "أوتاوا", "تورنتو",
        ),
        (),
    ),
    (
        "🇧🇷",
        "brazil.png",
        (
            "Brazil", "Brazilian", "Brasilia", "Rio de Janeiro", "Sao Paulo",
            "بەرازیل", "بڕازیل", "برازیل", "بەرازیلیا",
            "البرازيل", "برازيليا", "ساو باولو",
        ),
        (),
    ),
    (
        "🇦🇷",
        "argentina.png",
        (
            "Argentina", "Argentine", "Argentinian", "Buenos Aires",
            "ئەرژەنتین", "ئەرجەنتین", "بۆینس ئایرێس",
            "الأرجنتين", "الارجنتين", "بوينس آيرس",
        ),
        (),
    ),
    (
        "🇨🇴",
        "colombia.png",
        (
            "Colombia", "Colombian", "Bogota",
            "کۆڵۆمبیا", "کۆلۆمبیا", "بۆگۆتا",
            "كولومبيا", "بوغوتا",
        ),
        (),
    ),
    (
        "🇨🇱",
        "chile.png",
        (
            "Chile", "Chilean", "Santiago",
            "چیلی", "شیلی", "سانتیاگۆ",
            "تشيلي", "سانتياغو",
        ),
        (),
    ),
    (
        "🇵🇪",
        "peru.png",
        (
            "Peru", "Peruvian", "Lima",
            "پیرۆ", "پێروو", "لیما",
            "بيرو", "ليما",
        ),
        (),
    ),
    (
        "🇪🇨",
        "ecuador.png",
        (
            "Ecuador", "Ecuadorian", "Quito",
            "ئیکوادۆر", "ئێکوادۆر", "کیتۆ",
            "الإكوادور", "الاكوادور", "كيتو",
        ),
        (),
    ),
    (
        "🇧🇴",
        "bolivia.png",
        (
            "Bolivia", "Bolivian", "La Paz",
            "بۆلیڤیا", "لاپاز",
            "بوليفيا", "لاباز",
        ),
        (),
    ),
    (
        "🇵🇾",
        "paraguay.png",
        (
            "Paraguay", "Paraguayan", "Asuncion",
            "پاراگوای", "ئاسونسیۆن",
            "باراغواي", "أسونسيون",
        ),
        (),
    ),
    (
        "🇺🇾",
        "uruguay.png",
        (
            "Uruguay", "Uruguayan", "Montevideo",
            "ئۆرۆگوای", "ئوروگوای", "مۆنتیڤیدیۆ",
            "أوروغواي", "الأوروغواي", "مونتيفيديو",
        ),
        (),
    ),
    (
        "🇵🇦",
        "panama.png",
        (
            "Panama", "Panamanian", "Panama Canal",
            "پەنەما", "کەناڵی پەنەما",
            "بنما", "قناة بنما",
        ),
        (),
    ),
    (
        "🇨🇷",
        "costa_rica.png",
        (
            "Costa Rica", "Costa Rican",
            "کۆستاریکا", "کۆستا ڕیکا",
            "كوستاريكا",
        ),
        (),
    ),
    (
        "🇬🇹",
        "guatemala.png",
        (
            "Guatemala", "Guatemalan",
            "گواتیمالا",
            "غواتيمالا",
        ),
        (),
    ),
    (
        "🇭🇳",
        "honduras.png",
        (
            "Honduras", "Honduran",
            "هۆندوراس",
            "هندوراس",
        ),
        (),
    ),
    (
        "🇸🇻",
        "el_salvador.png",
        (
            "El Salvador", "Salvadoran",
            "ئێل سەلڤادۆر", "سەلڤادۆر",
            "السلفادور",
        ),
        (),
    ),
    (
        "🇳🇮",
        "nicaragua.png",
        (
            "Nicaragua", "Nicaraguan", "Managua",
            "نیکاراگوا", "ماناگوا",
            "نيكاراغوا", "ماناغوا",
        ),
        (),
    ),
    (
        "🇭🇹",
        "haiti.png",
        (
            "Haiti", "Haitian", "Port-au-Prince",
            "هایتی", "پۆرت ئۆ پرێنس",
            "هايتي", "بورت أو برنس",
        ),
        (),
    ),
    (
        "🇩🇴",
        "dominican_republic.png",
        (
            "Dominican Republic", "Santo Domingo",
            "کۆماری دۆمینیکان", "دۆمینیکان",
            "جمهورية الدومينيكان", "الدومينيكان",
        ),
        (),
    ),
    (
        "🇯🇲",
        "jamaica.png",
        (
            "Jamaica", "Jamaican", "Kingston",
            "جامایکا", "کینگستۆن",
            "جامايكا",
        ),
        (),
    ),
    (
        "🇬🇱",
        "greenland.png",
        (
            "Greenland", "Greenlandic", "Nuuk",
            "گرینلاند", "گرینلەند",
            "غرينلاند", "جرينلاند",
        ),
        (),
    ),
    # Asia & Oceania
    (
        "🇮🇳",
        "india.png",
        (
            "India", "Indian", "New Delhi", "Mumbai",
            "هیندستان", "هیند", "نیودەلهی", "مۆمبای",
            "الهند", "نيودلهي", "مومباي",
        ),
        (),
    ),
    (
        "🇵🇰",
        "pakistan.png",
        (
            "Pakistan", "Pakistani", "Islamabad", "Karachi", "Lahore",
            "پاکستان", "ئیسلامئاباد", "کەراچی", "لاهۆر",
            "باكستان", "إسلام آباد", "كراتشي",
        ),
        (),
    ),
    (
        "🇦🇫",
        "afghanistan.png",
        (
            "Afghanistan", "Afghan", "Kabul", "Kandahar", "Taliban",
            "ئەفغانستان", "کابول", "کابوڵ", "کۆنار", "قەندەهار", "تالیبان",
            "أفغانستان", "افغانستان", "كابل", "قندهار", "طالبان",
        ),
        (),
    ),
    (
        "🇯🇵",
        "japan.png",
        (
            "Japan", "Japanese", "Tokyo",
            "ژاپۆن", "تۆکیۆ",
            "اليابان", "طوكيو",
        ),
        (),
    ),
    (
        "🇹🇼",
        "taiwan.png",
        (
            "Taiwan", "Taiwanese", "Taipei",
            "تایوان", "تایپێ", "تایپێی",
            "تايوان", "تايبيه",
        ),
        (),
    ),
    (
        "🇦🇺",
        "australia.png",
        (
            "Australia", "Australian", "Canberra", "Sydney", "Melbourne",
            "ئوسترالیا", "ئوستورالیا", "کانبێرا", "سیدنی",
            "أستراليا", "استراليا", "كانبرا", "سيدني",
        ),
        (),
    ),
    (
        "🇳🇿",
        "new_zealand.png",
        (
            "New Zealand", "Wellington", "Auckland",
            "نیوزیلەندا", "نیوزلەندا", "وێلینگتۆن",
            "نيوزيلندا", "ويلينغتون",
        ),
        (),
    ),
    (
        "🇮🇩",
        "indonesia.png",
        (
            "Indonesia", "Indonesian", "Jakarta",
            "ئیندۆنیزیا", "ئەندۆنیزیا", "جاکارتا",
            "إندونيسيا", "اندونيسيا", "جاكرتا",
        ),
        (),
    ),
    (
        "🇲🇾",
        "malaysia.png",
        (
            "Malaysia", "Malaysian", "Kuala Lumpur",
            "مالیزیا", "کوالالامپور",
            "ماليزيا", "كوالالمبور",
        ),
        (),
    ),
    (
        "🇸🇬",
        "singapore.png",
        (
            "Singapore", "Singaporean",
            "سەنگافوورە", "سەنگافورە", "سینگاپوور",
            "سنغافورة",
        ),
        (),
    ),
    (
        "🇹🇭",
        "thailand.png",
        (
            "Thailand", "Thai", "Bangkok",
            "تایلەند", "تایلاند", "بانکۆک",
            "تايلاند", "تايلند", "بانكوك",
        ),
        (),
    ),
    (
        "🇻🇳",
        "vietnam.png",
        (
            "Vietnam", "Vietnamese", "Hanoi",
            "ڤێتنام", "ڤیەتنام", "هانۆی",
            "فيتنام", "هانوي",
        ),
        (),
    ),
    (
        "🇵🇭",
        "philippines.png",
        (
            "Philippines", "Philippine", "Filipino", "Manila",
            "فلیپین", "فلیپینییەکان", "مانێلا", "مانیلا",
            "الفلبين", "مانيلا",
        ),
        (),
    ),
    (
        "🇲🇲",
        "myanmar.png",
        (
            "Myanmar", "Burma", "Burmese", "Yangon", "Naypyidaw",
            "میانمار", "بۆرما",
            "ميانمار", "بورما",
        ),
        (),
    ),
    (
        "🇰🇭",
        "cambodia.png",
        (
            "Cambodia", "Cambodian", "Phnom Penh",
            "کەمبۆدیا", "پنۆم پێن",
            "كمبوديا", "بنوم بنه",
        ),
        (),
    ),
    (
        "🇲🇳",
        "mongolia.png",
        (
            "Mongolia", "Mongolian", "Ulaanbaatar",
            "مەنگۆلیا", "ئۆلانباتۆر",
            "منغوليا", "أولان باتور",
        ),
        (),
    ),
    (
        "🇧🇩",
        "bangladesh.png",
        (
            "Bangladesh", "Bangladeshi", "Dhaka",
            "بەنگلادیش", "بەنگلادێش", "داکا",
            "بنغلاديش", "بنغلادش", "دكا",
        ),
        (),
    ),
    (
        "🇱🇰",
        "sri_lanka.png",
        (
            "Sri Lanka", "Sri Lankan", "Colombo",
            "سریلانکا", "کۆڵۆمبۆ",
            "سريلانكا", "كولومبو",
        ),
        (),
    ),
    (
        "🇳🇵",
        "nepal.png",
        (
            "Nepal", "Nepalese", "Nepali", "Kathmandu",
            "نیپاڵ", "کاتماندۆ",
            "نيبال", "كاتماندو",
        ),
        (),
    ),
    # Caucasus & Central Asia
    (
        "🇦🇲",
        "armenia.png",
        (
            "Armenia", "Armenian", "Yerevan",
            "ئەرمینیا", "ئەرمەنستان", "یەریڤان", "یێرێڤان",
            "أرمينيا", "ارمينيا", "يريفان",
        ),
        (),
    ),
    (
        "🇦🇿",
        "azerbaijan.png",
        (
            "Azerbaijan", "Azerbaijani", "Baku",
            "ئازەربایجان", "ئازەربیجان", "باکۆ",
            "أذربيجان", "اذربيجان", "باكو",
        ),
        (),
    ),
    (
        "🇬🇪",
        "georgia.png",
        (
            "Georgia", "Georgian", "Tbilisi",
            "جۆرجیا", "گورجستان", "تەبلیس", "تبلیسی",
            "جورجيا", "تبليسي",
        ),
        (),
    ),
    (
        "🇰🇿",
        "kazakhstan.png",
        (
            "Kazakhstan", "Kazakh", "Astana", "Almaty",
            "کازاخستان", "ئاستانا",
            "كازاخستان", "أستانا",
        ),
        (),
    ),
    (
        "🇺🇿",
        "uzbekistan.png",
        (
            "Uzbekistan", "Uzbek", "Tashkent",
            "ئۆزبەکستان", "تاشکەند",
            "أوزبكستان", "اوزبكستان", "طشقند",
        ),
        (),
    ),
    (
        "🇹🇲",
        "turkmenistan.png",
        (
            "Turkmenistan", "Ashgabat",
            "تورکمانستان", "ئەشقاباد",
            "تركمانستان", "عشق آباد",
        ),
        (),
    ),
    (
        "🇰🇬",
        "kyrgyzstan.png",
        (
            "Kyrgyzstan", "Kyrgyz", "Bishkek",
            "قیرغیزستان", "قرغیزستان", "بیشکێک",
            "قيرغيزستان", "قرغيزستان", "بيشكيك",
        ),
        (),
    ),
    (
        "🇹🇯",
        "tajikistan.png",
        (
            "Tajikistan", "Tajik", "Dushanbe",
            "تاجیکستان", "دوشەنبە",
            "طاجيكستان", "دوشنبه",
        ),
        (),
    ),
    # Europe
    (
        "🇪🇸",
        "spain.png",
        (
            "Spain", "Spanish", "Madrid", "Barcelona",
            "ئیسپانیا", "مەدرید", "بارسێلۆنا",
            "إسبانيا", "اسبانيا", "مدريد",
        ),
        (),
    ),
    (
        "🇵🇱",
        "poland.png",
        (
            "Poland", "Polish", "Warsaw",
            "پۆڵەندا", "پۆڵۆنیا", "وارسۆ",
            "بولندا", "وارسو",
        ),
        (),
    ),
    (
        "🇬🇷",
        "greece.png",
        (
            "Greece", "Greek", "Athens",
            "یۆنان", "ئەسینا",
            "اليونان", "أثينا",
        ),
        (),
    ),
    (
        "🇨🇾",
        "cyprus.png",
        (
            "Cyprus", "Cypriot", "Nicosia",
            "قوبرس", "نیکۆسیا",
            "قبرص", "نيقوسيا",
        ),
        (),
    ),
    (
        "🇧🇾",
        "belarus.png",
        (
            "Belarus", "Belarusian", "Minsk", "Lukashenko",
            "بیلاڕووس", "بیلاڕوس", "بیلاڕووسیا", "مینسک", "لوکاشینکۆ",
            "بيلاروسيا", "بيلاروس", "مينسك", "لوكاشينكو",
        ),
        (),
    ),
    (
        "🇸🇪",
        "sweden.png",
        (
            "Sweden", "Swedish", "Stockholm",
            "سوید", "ستۆکهۆڵم",
            "السويد", "ستوكهولم",
        ),
        (),
    ),
    (
        "🇫🇮",
        "finland.png",
        (
            "Finland", "Finnish", "Helsinki",
            "فینلەندا", "فینلاند", "هێلسنکی",
            "فنلندا", "هلسنكي",
        ),
        (),
    ),
    (
        "🇳🇴",
        "norway.png",
        (
            "Norway", "Norwegian", "Oslo",
            "نەرویج", "نەرویژ", "ئۆسلۆ",
            "النرويج", "أوسلو",
        ),
        (),
    ),
    (
        "🇩🇰",
        "denmark.png",
        (
            "Denmark", "Danish", "Copenhagen",
            "دانیمارک", "کۆپنهاگن",
            "الدنمارك", "كوبنهاغن",
        ),
        (),
    ),
    (
        "🇮🇸",
        "iceland.png",
        (
            "Iceland", "Icelandic", "Reykjavik",
            "ئایسلەندا", "ئایسلاند", "ڕێکیاڤیک",
            "آيسلندا", "أيسلندا", "ريكيافيك",
        ),
        (),
    ),
    (
        "🇮🇪",
        "ireland.png",
        (
            "Ireland", "Irish", "Dublin",
            "ئێرلەندا", "ئایرلەندا", "دەبلن",
            "أيرلندا", "ايرلندا", "دبلن",
        ),
        (),
    ),
    (
        "🇳🇱",
        "netherlands.png",
        (
            "Netherlands", "Dutch", "Amsterdam", "The Hague",
            "هۆڵەندا", "ئەمستردام", "لاهای",
            "هولندا", "أمستردام", "لاهاي",
        ),
        (),
    ),
    (
        "🇧🇪",
        "belgium.png",
        (
            "Belgium", "Belgian",
            "بەلجیکا",
            "بلجيكا",
        ),
        (),
    ),
    (
        "🇱🇺",
        "luxembourg.png",
        (
            "Luxembourg",
            "لۆکسمبۆرگ",
            "لوكسمبورغ",
        ),
        (),
    ),
    (
        "🇨🇭",
        "switzerland.png",
        (
            "Switzerland", "Swiss", "Geneva", "Zurich", "Bern",
            "سویسرا", "جنێڤ", "زیورخ",
            "سويسرا", "جنيف", "زيورخ",
        ),
        (),
    ),
    (
        "🇦🇹",
        "austria.png",
        (
            "Austria", "Austrian", "Vienna",
            "نەمسا", "ڤییەنا", "ڤیەننا",
            "النمسا", "فيينا",
        ),
        (),
    ),
    (
        "🇭🇺",
        "hungary.png",
        (
            "Hungary", "Hungarian", "Budapest", "Orban",
            "هەنگاریا", "مەجەرستان", "بوداپێست", "ئۆربان",
            "المجر", "هنغاريا", "بودابست", "أوربان",
        ),
        (),
    ),
    (
        "🇷🇸",
        "serbia.png",
        (
            "Serbia", "Serbian", "Belgrade",
            "سربیا", "سڕبیا", "بەلگراد",
            "صربيا", "بلغراد",
        ),
        (),
    ),
    (
        "🇵🇹",
        "portugal.png",
        (
            "Portugal", "Portuguese", "Lisbon",
            "پورتوگال", "پرتوگال", "لشبۆنە",
            "البرتغال", "لشبونة",
        ),
        (),
    ),
    (
        "🇨🇿",
        "czechia.png",
        (
            "Czech Republic", "Czechia", "Czech", "Prague",
            "کۆماری چیک", "چیک", "پراگ",
            "التشيك", "جمهورية التشيك", "براغ",
        ),
        (),
    ),
    (
        "🇸🇰",
        "slovakia.png",
        (
            "Slovakia", "Slovak", "Bratislava",
            "سلۆڤاکیا", "براتیسلاڤا",
            "سلوفاكيا", "براتيسلافا",
        ),
        (),
    ),
    (
        "🇷🇴",
        "romania.png",
        (
            "Romania", "Romanian", "Bucharest",
            "ڕۆمانیا", "رۆمانیا", "بوخارست",
            "رومانيا", "بوخارست",
        ),
        (),
    ),
    (
        "🇧🇬",
        "bulgaria.png",
        (
            "Bulgaria", "Bulgarian", "Sofia",
            "بولگاریا", "سۆفیا",
            "بلغاريا", "صوفيا",
        ),
        (),
    ),
    (
        "🇭🇷",
        "croatia.png",
        (
            "Croatia", "Croatian", "Zagreb",
            "کرواتیا", "زاگرێب",
            "كرواتيا", "زغرب",
        ),
        (),
    ),
    (
        "🇸🇮",
        "slovenia.png",
        (
            "Slovenia", "Slovenian", "Ljubljana",
            "سلۆڤینیا", "لوبلیانا",
            "سلوفينيا", "ليوبليانا",
        ),
        (),
    ),
    (
        "🇧🇦",
        "bosnia.png",
        (
            "Bosnia and Herzegovina", "Bosnia", "Bosnian", "Sarajevo",
            "بۆسنە", "بۆسنیا", "سارایێڤۆ",
            "البوسنة والهرسك", "البوسنة", "سراييفو",
        ),
        (),
    ),
    (
        "🇦🇱",
        "albania.png",
        (
            "Albania", "Albanian", "Tirana",
            "ئەلبانیا", "تیرانا",
            "ألبانيا", "البانيا", "تيرانا",
        ),
        (),
    ),
    (
        "🇽🇰",
        "kosovo.png",
        (
            "Kosovo", "Kosovar", "Pristina",
            "کۆسۆڤۆ", "پریشتینا",
            "كوسوفو", "بريشتينا",
        ),
        (),
    ),
    (
        "🇲🇪",
        "montenegro.png",
        (
            "Montenegro", "Podgorica",
            "مۆنتینیگرۆ", "چیای ڕەش",
            "الجبل الأسود", "مونتينيغرو",
        ),
        (),
    ),
    (
        "🇲🇩",
        "moldova.png",
        (
            "Moldova", "Moldovan", "Chisinau",
            "مۆلدۆڤا", "کیشیناۆ",
            "مولدوفا", "كيشيناو",
        ),
        (),
    ),
    (
        "🇪🇪",
        "estonia.png",
        (
            "Estonia", "Estonian", "Tallinn",
            "ئیستۆنیا", "تالین",
            "إستونيا", "استونيا", "تالين",
        ),
        (),
    ),
    (
        "🇱🇻",
        "latvia.png",
        (
            "Latvia", "Latvian", "Riga",
            "لاتڤیا", "ڕیگا",
            "لاتفيا", "ريغا",
        ),
        (),
    ),
    (
        "🇱🇹",
        "lithuania.png",
        (
            "Lithuania", "Lithuanian", "Vilnius",
            "لیتوانیا", "ڤیلنیوس",
            "ليتوانيا", "فيلنيوس",
        ),
        (),
    ),
    (
        "🇲🇹",
        "malta.png",
        (
            "Malta", "Maltese", "Valletta",
            "ماڵتا", "ڤالێتا",
            "مالطا", "فاليتا",
        ),
        (),
    ),
    (
        "🇻🇦",
        "vatican.png",
        (
            "Vatican", "Holy See",
            "ڤاتیکان",
            "الفاتيكان",
        ),
        (),
    ),
    # Africa
    (
        "🇸🇩",
        "sudan.png",
        (
            "Sudan", "Sudanese", "Khartoum", "Darfur",
            "سوودان", "سودان", "خەرتووم", "دارفور",
            "السودان", "الخرطوم", "دارفور",
        ),
        (),
    ),
    (
        "🇸🇴",
        "somalia.png",
        (
            "Somalia", "Somali", "Mogadishu", "Baidoa",
            "سۆماڵ", "سۆماڵیا", "مۆگادیشۆ", "بەیدۆوا",
            "الصومال", "مقديشو",
        ),
        (),
    ),
    (
        "🇱🇾",
        "libya.png",
        (
            "Libya", "Libyan", "Tripoli", "Benghazi",
            "لیبیا", "تەرابلوس", "بەنغازی",
            "ليبيا", "طرابلس", "بنغازي",
        ),
        (),
    ),
    (
        "🇲🇦",
        "morocco.png",
        (
            "Morocco", "Moroccan", "Rabat", "Casablanca",
            "مەغریب", "مەراکیش", "ڕیبات",
            "المغرب", "الرباط", "الدار البيضاء",
        ),
        (),
    ),
    (
        "🇩🇿",
        "algeria.png",
        (
            "Algeria", "Algerian", "Algiers",
            "جەزائیر", "ئەلجەزائیر",
            "الجزائر",
        ),
        (),
    ),
    (
        "🇹🇳",
        "tunisia.png",
        (
            "Tunisia", "Tunisian", "Tunis",
            "توونس", "تونس",
            "تونس",
        ),
        (),
    ),
    (
        "🇲🇷",
        "mauritania.png",
        (
            "Mauritania", "Mauritanian", "Nouakchott",
            "مۆریتانیا", "نواکشۆت",
            "موريتانيا", "نواكشوط",
        ),
        (),
    ),
    (
        "🇳🇬",
        "nigeria.png",
        (
            "Nigeria", "Nigerian", "Abuja", "Lagos",
            "نایجیریا", "نێجیریا", "ئەبوجا", "لاگۆس",
            "نيجيريا", "أبوجا", "لاغوس",
        ),
        (),
    ),
    (
        "🇪🇹",
        "ethiopia.png",
        (
            "Ethiopia", "Ethiopian", "Addis Ababa",
            "ئەسیوبیا", "ئەسیوپیا", "ئەدیس ئەبابا",
            "إثيوبيا", "اثيوبيا", "أديس أبابا",
        ),
        (),
    ),
    (
        "🇰🇪",
        "kenya.png",
        (
            "Kenya", "Kenyan", "Nairobi",
            "کینیا", "نایرۆبی",
            "كينيا", "نيروبي",
        ),
        (),
    ),
    (
        "🇪🇷",
        "eritrea.png",
        (
            "Eritrea", "Eritrean", "Asmara",
            "ئەریتریا", "ئەسمەرە",
            "إريتريا", "اريتريا", "أسمرة",
        ),
        (),
    ),
    (
        "🇩🇯",
        "djibouti.png",
        (
            "Djibouti",
            "جیبۆتی",
            "جيبوتي",
        ),
        (),
    ),
    (
        "🇺🇬",
        "uganda.png",
        (
            "Uganda", "Ugandan", "Kampala",
            "ئۆگەندا", "کامپالا",
            "أوغندا", "اوغندا", "كمبالا",
        ),
        (),
    ),
    (
        "🇹🇿",
        "tanzania.png",
        (
            "Tanzania", "Tanzanian", "Dodoma", "Dar es Salaam",
            "تەنزانیا", "داروسەلام",
            "تنزانيا", "دار السلام",
        ),
        (),
    ),
    (
        "🇷🇼",
        "rwanda.png",
        (
            "Rwanda", "Rwandan", "Kigali",
            "ڕواندا", "رواندا", "کیگالی",
            "رواندا", "كيغالي",
        ),
        (),
    ),
    (
        "🇨🇩",
        "dr_congo.png",
        (
            "Democratic Republic of the Congo", "DR Congo", "Congolese", "Kinshasa",
            "کۆنگۆی دیموکرات", "کۆنگۆ", "کینشاسا",
            "الكونغو الديمقراطية", "الكونغو", "كينشاسا",
        ),
        ("DRC",),
    ),
    (
        "🇬🇭",
        "ghana.png",
        (
            "Ghana", "Ghanaian", "Accra",
            "گانا", "ئەکرا",
            "غانا", "أكرا",
        ),
        (),
    ),
    (
        "🇸🇳",
        "senegal.png",
        (
            "Senegal", "Senegalese", "Dakar",
            "سەنیگال", "داکار",
            "السنغال", "داكار",
        ),
        (),
    ),
    (
        "🇨🇮",
        "ivory_coast.png",
        (
            "Ivory Coast", "Cote d'Ivoire", "Côte d'Ivoire", "Abidjan",
            "کۆتدیڤوار", "کەناری عاج", "ئابیدجان",
            "ساحل العاج", "كوت ديفوار", "أبيدجان",
        ),
        (),
    ),
    (
        "🇨🇲",
        "cameroon.png",
        (
            "Cameroon", "Cameroonian", "Yaounde",
            "کامیرۆن", "یاوندی",
            "الكاميرون", "ياوندي",
        ),
        (),
    ),
    (
        "🇦🇴",
        "angola.png",
        (
            "Angola", "Angolan", "Luanda",
            "ئەنگۆلا", "لواندا",
            "أنغولا", "انغولا", "لواندا",
        ),
        (),
    ),
    (
        "🇲🇿",
        "mozambique.png",
        (
            "Mozambique", "Mozambican", "Maputo",
            "مۆزەمبیق", "ماپوتۆ",
            "موزمبيق", "مابوتو",
        ),
        (),
    ),
    (
        "🇿🇼",
        "zimbabwe.png",
        (
            "Zimbabwe", "Zimbabwean", "Harare",
            "زیمبابۆی", "هاراری",
            "زيمبابوي", "هراري",
        ),
        (),
    ),
    (
        "🇿🇲",
        "zambia.png",
        (
            "Zambia", "Zambian", "Lusaka",
            "زامبیا", "لوساکا",
            "زامبيا", "لوساكا",
        ),
        (),
    ),
    (
        "🇲🇱",
        "mali.png",
        (
            # Avoid bare Arabic/Persian "مالي" which means "financial" in Arabic news!
            "Mali", "Malian", "Bamako",
            "وڵاتی مالی", "باماکۆ",
            "دولة مالي", "جمهورية مالي", "باماكو",
        ),
        (),
    ),
    (
        "🇳🇪",
        "niger.png",
        (
            "Niger", "Nigerien", "Niamey",
            "نیجەر", "نیامی",
            "النيجر", "نيامي",
        ),
        (),
    ),
    (
        "🇧🇫",
        "burkina_faso.png",
        (
            "Burkina Faso", "Ouagadougou",
            "بۆرکینا فاسۆ", "بورکینا فاسۆ",
            "بوركينا فاسو", "واغادوغو",
        ),
        (),
    ),
    (
        "🇹🇩",
        "chad.png",
        (
            "Chad", "Chadian", "N'Djamena",
            "چاد", "ئەنجامینا",
            "تشاد", "نجامينا",
        ),
        (),
    ),
    (
        "🇲🇬",
        "madagascar.png",
        (
            "Madagascar", "Antananarivo",
            "ماداگاسکار",
            "مدغشقر",
        ),
        (),
    ),
    (
        "🇳🇦",
        "namibia.png",
        (
            "Namibia", "Namibian", "Windhoek",
            "نامیبیا", "ویندهۆک",
            "ناميبيا", "ويندهوك",
        ),
        (),
    ),
    (
        "🇧🇼",
        "botswana.png",
        (
            "Botswana", "Gaborone",
            "بۆتسوانا",
            "بوتسوانا",
        ),
        (),
    ),
    (
        "🇬🇦",
        "gabon.png",
        (
            "Gabon", "Gabonese", "Libreville",
            "گابۆن", "لیبرڤیل",
            "الغابون", "ليبرفيل",
        ),
        (),
    ),
)

# Backward-compatible 3-tuple view + flag emoji <-> card PNG filename lookup maps
_COUNTRY_FLAG_EMOJI_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = tuple(
    (flag, ci_terms, cs_terms) for flag, _fname, ci_terms, cs_terms in _WORLD_COUNTRY_FLAG_SPECS
)
FLAG_EMOJI_TO_FILENAME: dict[str, str] = {
    flag: fname for flag, fname, _ci, _cs in _WORLD_COUNTRY_FLAG_SPECS
}
FILENAME_TO_FLAG_EMOJI: dict[str, str] = {
    fname: flag for flag, fname, _ci, _cs in _WORLD_COUNTRY_FLAG_SPECS
}

_KURDISH_SCRIPT_WORD_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D5]")
_KURDISH_EXCLUSIVE_CHAR_RE = re.compile(r"[پچژڤگکێۆڵڕە]")
# Strict Unicode word-boundary suffix matcher for Kurdish/Arabic country & city keywords:
# Allows ONLY valid attached Sorani/Arabic case/clitic/demonym suffixes (ی، دا، ەوە، ش، یش، یی، ە، ەکان...)
# and deliberately EXCLUDES `ان` / `انی` so short names like `ریاز`/`ڕیاز` NEVER match unrelated words
# such as `ریازان`/`ڕیازانی` (Ryazan), `عدن` never matches `عدنان`, and `قطر` never matches `قطران`.
_RTL_TERM_RIGHT = (
    r"(?:(?:ییەکان|یەکان|ەکان|یەوە|ەوە|یدا|دا|ییش|یش|یی|ش|ی|ە)?)"
    rf"{_BOUNDARY_RIGHT}"
)


def _compile_flag_emoji_matchers() -> list[tuple[str, re.Pattern[str]]]:
    matchers: list[tuple[str, re.Pattern[str]]] = []
    for flag, ci_terms, cs_terms in _COUNTRY_FLAG_EMOJI_SPECS:
        ci_parts: list[str] = []
        for term in sorted(ci_terms, key=len, reverse=True):
            esc = re.escape(term).replace(r"\ ", r"\s+")
            if _KURDISH_SCRIPT_WORD_RE.search(term):
                if _KURDISH_EXCLUSIVE_CHAR_RE.search(term):
                    # Sorani-script keyword: allow optional glued Kurdish preposition (لە/بە/بۆ)
                    # without single-letter `ب`/`ل`/`و`/`ف` so verbs like `بچین` never match `چین`.
                    ci_parts.append(rf"{_BOUNDARY_LEFT}(?:لە|بە|بۆ)?{esc}{_RTL_TERM_RIGHT}")
                else:
                    # Arabic-script keyword: allow Arabic proclitics (و/ب/ل/ف) and definite `ال`
                    # (plus `لل<stem>` when term begins with `ال`, e.g. `للرياض`).
                    ci_parts.append(rf"{_BOUNDARY_LEFT}(?:[وبلف])?(?:ال|لە|بە|بۆ)?{esc}{_RTL_TERM_RIGHT}")
                    if term.startswith("ال") and len(term) > 3:
                        stem_esc = re.escape(term[2:]).replace(r"\ ", r"\s+")
                        ci_parts.append(rf"{_BOUNDARY_LEFT}لل{stem_esc}{_RTL_TERM_RIGHT}")
            elif term.endswith("."):
                ci_parts.append(rf"(?<![A-Za-z0-9_]){esc}(?![A-Za-z0-9_])")
            else:
                ci_parts.append(rf"(?<![A-Za-z0-9_]){esc}(?![A-Za-z0-9_])")
        if ci_parts:
            matchers.append((flag, re.compile("|".join(ci_parts), re.IGNORECASE)))
        if cs_terms:
            cs_parts = [
                rf"(?<![A-Za-z0-9_]){re.escape(ac)}(?![A-Za-z0-9_])"
                for ac in sorted(cs_terms, key=len, reverse=True)
            ]
            matchers.append((flag, re.compile("|".join(cs_parts))))
    return matchers


_COMPILED_FLAG_EMOJI_MATCHERS: list[tuple[str, re.Pattern[str]]] = _compile_flag_emoji_matchers()


def strip_leading_flag_emojis(text: str) -> str:
    """Strip any raw leading country/bloc flag emojis and trailing separator pipes/spaces."""
    if not isinstance(text, str) or not text:
        return ""
    work = text
    for _ in range(4):
        prev = work
        work = _DIRECTIONAL_CONTROL_PREFIX_RE.sub("", work)
        work = _LEADING_FLAG_EMOJI_RE.sub("", work)
        work = _LEADING_PIPE_SEP_RE.sub("", work)
        if work == prev:
            break
    return work.strip()


_KATAIB_HEZBOLLAH_NORMALIZE_RE = re.compile(
    r"(?i)kataib\s+hezbollah|کتائب\s+حزبوڵڵا|کەتائیب\s+حزبوڵڵا|كتائب\s+حزب\s+الله"
)
# Iranian provinces West/East Azerbaijan & Urmia must map to Iran (🇮🇷), NEVER Republic of Azerbaijan (🇦🇿)
_IRANIAN_AZERBAIJAN_PROVINCE_RE = re.compile(
    r"(?i)(?:"
    r"ئازەربایجانی\s+[ڕر]ۆژ(?:ئاوا|هە[ڵل]ات)|"
    r"آذربایجان\s+(?:غربی|شرقی)|"
    r"[أا]ذربيجان\s+(?:الغربية|الشرقية)|"
    r"\b(?:west(?:ern)?|east(?:ern)?)\s+azerbaijan(?:\s+province)?\b|"
    r"(?<![A-Za-z0-9_\u0621-\u064A\u0671-\u06D5])(?:ورمێ|ئورمیە|ارومی[هە]|[أا]رومية|اورمية)(?![A-Za-z0-9_\u0621-\u064A\u0671-\u06D5])|"
    r"\burmia\b"
    r")"
)


@lru_cache(maxsize=1024)
def _extract_flags_from_text_cached(text: str, max_flags: int = 3) -> tuple[str, ...]:
    """Cached core flag extractor returning an immutable tuple of ordered flag emojis."""
    cleaned = _FLAG_OUTLET_DATELINE_STRIP_RE.sub(" ", text)
    cleaned = _KATAIB_HEZBOLLAH_NORMALIZE_RE.sub("Iraq", cleaned)
    cleaned = _IRANIAN_AZERBAIJAN_PROVINCE_RE.sub("ئێران", cleaned)
    if not cleaned.strip():
        return ()

    raw_hits: list[tuple[int, int, str]] = []
    for flag, pat in _COMPILED_FLAG_EMOJI_MATCHERS:
        for m in pat.finditer(cleaned):
            raw_hits.append((m.start(), m.end(), flag))

    if not raw_hits:
        return ()

    # Sort by earliest start position, preferring longer spans when two terms start at the same offset
    raw_hits.sort(key=lambda item: (item[0], -(item[1] - item[0])))

    flags: list[str] = []
    used_spans: list[tuple[int, int]] = []
    for start, end, flag in raw_hits:
        if any(not (end <= s or start >= e) for s, e in used_spans):
            continue
        used_spans.append((start, end))
        if flag not in flags:
            flags.append(flag)
            if len(flags) >= max_flags:
                break
    return tuple(flags)


def _extract_flags_from_text(text: str, max_flags: int = 3) -> list[str]:
    """Return up to `max_flags` unique flag emojis ordered strictly by appearance in `text`."""
    if not text:
        return []
    return list(_extract_flags_from_text_cached(text, max_flags))


def extract_country_flags(
    headline: str,
    body: str = "",
    *,
    max_flags: Optional[int] = None,
) -> str:
    """
    Extract up to `max_flags` (default 3) unique country/bloc flag emojis ordered by
    their appearance in `headline` first, falling back to `body` only when none appear
    in `headline`. Returns an empty string when no country/region is detected.
    """
    cap = int(getattr(config, "TELEGRAM_MAX_HEADLINE_FLAGS", 3)) if max_flags is None else max(1, int(max_flags))
    headline_flags = _extract_flags_from_text(headline, max_flags=cap)
    if headline_flags:
        return "".join(headline_flags)
    if body:
        body_flags = _extract_flags_from_text(body, max_flags=cap)
        if body_flags:
            return "".join(body_flags)
    return ""


def extract_article_country_flags(
    article: Article,
    *,
    clean_title: str = "",
    clean_summary: str = "",
    max_flags: Optional[int] = None,
) -> str:
    """
    Extract up to `max_flags` unique country/region flag emojis for an Article:
      1. ALWAYS place countries detected in the headline first (`clean_title`, then `original_title`).
      2. If fewer than `max_flags` countries appear in the headline, top up with additional unique
         countries mentioned in the body (`clean_summary`, then `original_summary`), preserving
         strict headline-first ordering.
      3. Never emit `☀️` when the article fails `is_genuine_kurdistan_event` and targets a foreign country.
    """
    cap = int(getattr(config, "TELEGRAM_MAX_HEADLINE_FLAGS", 3)) if max_flags is None else max(1, int(max_flags))
    allow_kurdistan_flag = True
    try:
        from core.importance_ranker import _is_foreign_headline_without_kurdistan

        if _is_foreign_headline_without_kurdistan(article):
            allow_kurdistan_flag = False
    except Exception:
        pass

    collected: list[str] = []

    def _append_from(text: str) -> None:
        if not text or len(collected) >= cap:
            return
        for flag in _extract_flags_from_text(text, max_flags=cap + 2):
            if flag == "☀️" and not allow_kurdistan_flag:
                continue
            if flag not in collected:
                collected.append(flag)
                if len(collected) >= cap:
                    break

    # 1. Headline candidates strictly first (translated headline after entity grounding, then original headline)
    verified_clean_title = clean_title
    orig_blob = f"{getattr(article, 'original_title', '') or ''} {getattr(article, 'original_summary', '') or ''}".strip()
    if verified_clean_title and orig_blob:
        from processing.sorani_linter import strip_hallucinated_headline_countries

        verified_clean_title, _ = strip_hallucinated_headline_countries(
            verified_clean_title,
            source_text=orig_blob,
            translated_summary=clean_summary,
        )
    for candidate_headline in (verified_clean_title, getattr(article, "original_title", "") or ""):
        _append_from(candidate_headline)

    # 2. Top up remaining slots (or fall back if headline had none) from body
    if len(collected) < cap:
        for candidate_body in (clean_summary, getattr(article, "original_summary", "") or ""):
            _append_from(candidate_body)

    return "".join(collected[:cap])
_DUPLICATE_PUNCT_RE = re.compile(r"[.!؟?،,؛;:\"'«»“”‘’()\[\]{}\-–—_|/\\]+")
_ALL_DIGITS_TO_ASCII = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_SAFE_SENTENCE_SPLIT_RE = re.compile(
    r"(?<![0-9\u0660-\u0669\u06F0-\u06F9])[.!؟]+(?![0-9\u0660-\u0669\u06F0-\u06F9])\s+"
)


def strip_leading_breaking_prefix(text: str) -> str:
    """
    Idempotently strip repeated leading breaking/urgent prefixes, leading flag emojis,
    and alert emojis (`🔴`, `⚡`, `بەپەلە |`, `عاجل |`, `BREAKING:`, `URGENT —`,
    `🔄 نوێکردنەوە |`, `🇰🇵🇺🇸`, etc.) in a loop until only the clean headline/body remains.
    """
    if not isinstance(text, str) or not text:
        return ""
    work = text
    for _ in range(8):
        prev = work
        work = _DIRECTIONAL_CONTROL_PREFIX_RE.sub("", work)
        work = _LEADING_FLAG_EMOJI_RE.sub("", work)
        work = _EMOJI_PLUS_BREAKING_NO_SEP_RE.sub("", work)
        work = _DUPLICATE_PREFIX_RE.sub("", work)
        work = _BARE_WIRE_BREAKING_PREFIX_RE.sub("", work)
        work = _LEADING_ALERT_EMOJI_ONLY_RE.sub("", work)
        work = _LEADING_PIPE_SEP_RE.sub("", work)
        if work == prev:
            break
    return work.strip()


def _normalize_for_duplicate_check(text: str) -> str:
    """Normalize headline or summary for duplicate detection (strip emojis, prefixes, digits, orthography, punctuation)."""
    if not isinstance(text, str) or not text.strip():
        return ""
    work = html.unescape(text)
    work = strip_leading_breaking_prefix(work)
    work = EMOJI_PATTERN.sub(" ", work)
    work = normalize_sorani_orthography(work)
    work = strip_leading_breaking_prefix(work)
    work = work.translate(_ALL_DIGITS_TO_ASCII)
    work = _DUPLICATE_PUNCT_RE.sub(" ", work)
    return re.sub(r"\s+", " ", work).strip().lower()


def _split_sentences_number_safe(text: str) -> list[str]:
    """Split text into complete sentences without breaking on `.` inside numbers like `3.600`."""
    clean = (text or "").strip()
    if not clean:
        return []
    sentences: list[str] = []
    start = 0
    for match in _SAFE_SENTENCE_SPLIT_RE.finditer(clean):
        end_idx = match.end()
        seg = clean[start:end_idx].strip()
        if seg:
            sentences.append(seg)
        start = end_idx
    tail = clean[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _is_duplicate_summary(headline: str, summary: str) -> bool:
    """
    Return True when `summary` adds no distinct detail beyond `headline`
    (empty, identical, substring/prefix containment, SequenceMatcher ratio >= 0.75,
    token overlap >= 0.80, or single-sentence near-repeat of headline).
    """
    norm_summary = _normalize_for_duplicate_check(summary)
    if not norm_summary:
        return True

    norm_headline = _normalize_for_duplicate_check(headline)
    if not norm_headline:
        return False

    if norm_summary == norm_headline or norm_summary in norm_headline:
        return True

    # Single-sentence summary where headline is a truncated prefix of the same sentence
    sentences = _split_sentences_number_safe(strip_leading_breaking_prefix(summary))
    is_single_sentence = len(sentences) <= 1
    if is_single_sentence and len(norm_headline) >= 20 and norm_summary.startswith(norm_headline):
        return True

    ratio = SequenceMatcher(None, norm_headline, norm_summary).ratio()
    if ratio >= 0.82 or (is_single_sentence and ratio >= 0.75):
        return True

    h_tokens = norm_headline.split()
    s_tokens = norm_summary.split()
    if is_single_sentence and norm_headline in norm_summary and len(s_tokens) <= len(h_tokens) + 6:
        return True

    if h_tokens and s_tokens:
        h_set = set(h_tokens)
        s_set = set(s_tokens)
        overlap = len(h_set & s_set)
        if (overlap / len(s_set)) >= 0.85 and (overlap / len(h_set)) >= 0.80:
            return True
        if is_single_sentence and (overlap / max(1, min(len(h_set), len(s_set)))) >= 0.85 and ratio >= 0.68:
            return True
        if (overlap / len(s_set)) >= 0.90 and len(s_tokens) <= len(h_tokens) + 2:
            return True

    return False


_EXTERNAL_URL_WITH_LABEL_RE = re.compile(
    r"(?:(?:🔗|🌐)?\s*(?:سەرچاوە|لینک|source|via|link)\s*[:：\-–—]\s*)?"
    r"(?:https?://[^\s<>\"')]+|(?<![A-Za-z0-9_@])(?:www\.)?(?:t\.me|telegram\.me|telegram\.dog)/[^\s<>\"')]+|(?<![A-Za-z0-9_@])www\.[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:/[^\s<>\"')]*)?)",
    re.IGNORECASE,
)


def resolve_channel_handle(channel_handle: str = "", channel_id: str = "") -> str:
    """
    Resolve our own public Telegram channel handle (e.g. `@KurdishGlobalNews`).
    Prefers explicit `channel_handle` or configured `CHANNEL_HANDLE` / `@`-prefixed
    `TELEGRAM_CHANNEL_ID` (ignoring numeric chat IDs or placeholders), falling back
    to `@KurdishGlobalNews`.
    """
    candidates = (
        channel_handle,
        getattr(config, "CHANNEL_HANDLE", ""),
        channel_id,
        getattr(config, "TELEGRAM_CHANNEL_ID", ""),
    )
    for raw in candidates:
        val = str(raw or "").strip()
        if val.startswith("@") and val != "@your_channel_id_here" and len(val) > 1:
            return val
    return "@KurdishGlobalNews"


def strip_external_urls(text: str) -> str:
    """
    Remove any raw external `http://`, `https://`, `t.me/`, `www.` URLs, or
    raw source domain watermarks (`mehrnews.com`, `farsnews.ir`, `irna.ir`, `tasnimnews.com`)
    (and any immediately preceding orphan `سەرچاوە:` / `🔗` label) from news
    headlines/bodies so external source links never leak into published posts.
    """
    if not isinstance(text, str) or not text:
        return ""
    from processing.sorani_linter import strip_raw_source_domains

    cleaned, _ = strip_raw_source_domains(text)
    cleaned = _EXTERNAL_URL_WITH_LABEL_RE.sub("", cleaned)
    # Remove any dangling bare `🔗` or `سەرچاوە:` left on its own line
    cleaned = re.sub(r"(?m)^\s*(?:🔗\s*)?(?:سەرچاوە|لینک)\s*[:：]?\s*$", "", cleaned)
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in cleaned.splitlines()]
    result = "\n".join(lines)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def reconcile_headline_and_summary(raw_title: str, raw_summary: str) -> tuple[str, str]:
    """
    Clean leading breaking prefixes, stray leading bullets, raw flag emojis, duplicate consecutive
    words, and any embedded external URLs/domains from `(raw_title, raw_summary)`, heal mid-word,
    mid-number, or dangling-preposition truncated headlines using the complete first sentence of
    `raw_summary`, and strip any duplicated first sentence from the body while preserving
    multi-paragraph breaks (`\\n\\n`) in remaining paragraphs.
    """
    from processing.sorani_linter import (
        clean_duplicate_consecutive_words,
        repair_dangling_headline,
        strip_stray_leading_symbols,
    )

    clean_title = strip_leading_breaking_prefix(
        strip_leading_flag_emojis(
            strip_external_urls(sanitize_neutral_sorani_text((raw_title or "").strip()))
        )
    )
    clean_title, _ = strip_stray_leading_symbols(clean_title)
    clean_title, _ = clean_duplicate_consecutive_words(clean_title)
    clean_title = strip_leading_breaking_prefix(clean_title)

    clean_summary = strip_leading_breaking_prefix(
        strip_leading_flag_emojis(
            strip_external_urls(
                sanitize_neutral_sorani_text(strip_news_dateline((raw_summary or "").strip()))
            )
        )
    )
    clean_summary, _ = clean_duplicate_consecutive_words(clean_summary)

    if not clean_summary:
        return clean_title, ""

    clean_title, _ = repair_dangling_headline(clean_title, clean_summary)

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", clean_summary) if p.strip()]
    if not paragraphs:
        return clean_title, ""

    first_para_sentences = _split_sentences_number_safe(paragraphs[0])
    first_sent = (
        strip_leading_breaking_prefix(first_para_sentences[0])
        if first_para_sentences
        else paragraphs[0]
    )
    first_para_rest = (
        " ".join(first_para_sentences[1:]).strip()
        if len(first_para_sentences) > 1
        else ""
    )
    remaining_paras = ([first_para_rest] if first_para_rest else []) + paragraphs[1:]
    rest_summary = "\n\n".join(remaining_paras).strip()

    if not clean_title:
        return first_sent, rest_summary

    norm_title = _normalize_for_duplicate_check(clean_title)
    norm_first = _normalize_for_duplicate_check(first_sent)

    if norm_title and norm_first:
        # Case 1: Headline is a truncated prefix of the first sentence (e.g. `نزیکەی ٣.` vs `نزیکەی 3600 خێزان...`)
        is_truncated_prefix = (
            len(norm_title) >= 18
            and norm_first.startswith(norm_title)
            and len(norm_first) >= len(norm_title)
        )
        first_ratio = SequenceMatcher(None, norm_title, norm_first).ratio()
        h_set = set(norm_title.split())
        f_set = set(norm_first.split())
        first_containment = (
            len(h_set & f_set) / max(1, min(len(h_set), len(f_set)))
            if (h_set and f_set)
            else 0.0
        )

        if is_truncated_prefix or first_ratio >= 0.78 or (first_containment >= 0.85 and first_ratio >= 0.65):
            # Heal truncated/shorter headline to the full complete first sentence when reasonable length
            if (is_truncated_prefix or len(first_sent) > len(clean_title)) and len(first_sent) <= 320:
                clean_title = first_sent
            clean_summary = rest_summary
        else:
            clean_summary = "\n\n".join(paragraphs)
    else:
        clean_summary = "\n\n".join(paragraphs)

    if not clean_summary or _is_duplicate_summary(clean_title, clean_summary):
        return clean_title, ""

    return clean_title, clean_summary


class ContentFormatter:
    """Formats articles for Telegram publication in Kurdish Sorani."""

    def _format_headline_from_clean(
        self,
        clean_title: str,
        article: Article,
        *,
        flags: str = "",
    ) -> str:
        """
        Format a prefix-stripped Sorani headline with AT MOST ONE breaking/update prefix:
        `🔴 بەپەلە | ` when breaking, or `🔄 نوێکردنەوە | ` for non-breaking live thread updates.
        When `flags` is provided on a breaking/thread headline, inserts `flags` right after
        the breaking prefix (`🔴 بەپەلە | 🇰🇵🇺🇸🇰🇷 ...`).
        """
        base_title = strip_leading_breaking_prefix(strip_leading_flag_emojis(clean_title))
        flag_part = f"{flags} " if flags else ""
        if getattr(article, "is_breaking", False):
            prefix = f"🔴 بەپەلە | {flag_part}"
        elif getattr(article, "is_thread_update", False) or getattr(article, "thread_root_message_id", None):
            prefix = f"🔄 نوێکردنەوە | {flag_part}"
        else:
            prefix = ""
        return self._escape_html(f"{prefix}{base_title}")

    def _build_header(
        self,
        clean_title: str,
        article: Article,
        *,
        fallback_emoji: str,
        flags: str,
    ) -> str:
        """
        Build the Telegram HTML headline line:
          - Country flags detected (normal): `🇰🇵🇺🇸🇰🇷 <b>...</b>`
          - Country flags detected (breaking): `<b>🔴 بەپەلە | 🇰🇵🇺🇸🇰🇷 ...</b>`
          - No country flags detected: `{fallback_emoji} <b>...</b>` (or `{fallback_emoji} <b>🔴 بەپەلە | ...</b>`)
        """
        is_flagged_alert = bool(
            flags
            and (
                getattr(article, "is_breaking", False)
                or getattr(article, "is_thread_update", False)
                or getattr(article, "thread_root_message_id", None)
            )
        )
        if is_flagged_alert:
            headline = self._format_headline_from_clean(clean_title, article, flags=flags)
            return f"<b>{headline}</b>"
        headline = self._format_headline_from_clean(clean_title, article)
        lead = flags if flags else fallback_emoji
        return f"{lead} <b>{headline}</b>"

    def _format_headline(self, article: Article) -> str:
        """
        Escape the headline from strict Sorani translation only (never raw source text).
        Strips any source breaking prefixes first so `🔴 بەپەلە | ` appears AT MOST ONCE.
        """
        from processing.sorani_linter import normalize_numerals_to_ascii

        clean_title, _ = reconcile_headline_and_summary(
            article.translated_title or "",
            article.translated_summary or "",
        )
        return self._format_headline_from_clean(normalize_numerals_to_ascii(clean_title), article)

    def format_telegram_message(
        self,
        article: Article,
        has_inline_source_button: bool = False,
    ) -> str:
        """
        Format an article as a Telegram HTML text message (up to 4,096 chars),
        preserving full multi-paragraph bodies and prepending detected country flags.
        Omits the bottom text URL line when `has_inline_source_button=True`.
        """
        from core.importance_ranker import is_genuine_kurdistan_event, is_politics_or_war

        display_cat = article.category
        if (display_cat or "").strip().lower() in {"kurdistan", "کوردستان", "كردستان"} and not is_genuine_kurdistan_event(article):
            display_cat = "military_conflict" if is_politics_or_war(article) else "politics_world"

        kurdish_cat, emoji = resolve_category_display(display_cat)
        clean_title, summary = reconcile_headline_and_summary(
            article.translated_title or "",
            article.translated_summary or "",
        )
        from processing.sorani_linter import normalize_numerals_to_ascii, strip_hallucinated_headline_countries

        clean_title = normalize_numerals_to_ascii(clean_title)
        summary = normalize_numerals_to_ascii(summary)
        orig_blob = f"{article.original_title or ''} {article.original_summary or ''}".strip()
        if clean_title and orig_blob:
            clean_title, _ = strip_hallucinated_headline_countries(
                clean_title,
                source_text=orig_blob,
                translated_summary=summary,
            )
        flags = extract_article_country_flags(
            article,
            clean_title=clean_title,
            clean_summary=summary,
        )
        header = self._build_header(clean_title, article, fallback_emoji=emoji, flags=flags)

        footer_parts: list[str] = ["\n━━━━━━━━━━━━━━━"]
        corrob_badge = format_corroboration_badge(
            int(getattr(article, "corroborated_source_count", 0) or 0)
        )
        if corrob_badge:
            footer_parts.append(corrob_badge)
        footer_parts.append(f"📁 {self._escape_html(kurdish_cat)}")
        footer_parts.append(f"📡 {self._escape_html(resolve_channel_handle())}")
        footer = "\n".join(footer_parts)

        msg_limit = int(getattr(config, "TELEGRAM_MESSAGE_MAX_CHARS", 4096))
        why_line = self._format_why_it_matters_block(article)
        why_suffix = f"\n\n{why_line}" if why_line else ""
        if summary and not _is_duplicate_summary(clean_title, summary):
            full_body = strip_leading_breaking_prefix(sanitize_neutral_sorani_text(summary))
            if full_body and not _is_duplicate_summary(clean_title, full_body):
                escaped_body = self._escape_html(full_body)
                candidate = f"{header}\n\n{escaped_body}{why_suffix}\n{footer}"
                if len(candidate) <= msg_limit:
                    return candidate
                if why_suffix:
                    candidate_no_why = f"{header}\n\n{escaped_body}\n{footer}"
                    if len(candidate_no_why) <= msg_limit:
                        return candidate_no_why
                max_body = max(200, msg_limit - len(header) - len(footer) - len(why_suffix) - 8)
                trimmed = sanitize_neutral_sorani_text(self._truncate_summary(full_body, max_len=max_body))
                if trimmed and not _is_duplicate_summary(clean_title, trimmed):
                    with_why = f"{header}\n\n{self._escape_html(trimmed)}{why_suffix}\n{footer}"
                    if len(with_why) <= msg_limit:
                        return with_why
                    return f"{header}\n\n{self._escape_html(trimmed)}\n{footer}"

        if why_suffix:
            minimal_with_why = f"{header}{why_suffix}\n{footer}"
            if len(minimal_with_why) <= msg_limit:
                return minimal_with_why
        return f"{header}\n{footer}"

    def _format_why_it_matters_block(self, article: Article) -> str:
        """
        Format the optional one-line Sorani context `📌 بۆچی گرنگە: ...` strictly when
        `article.importance_score >= WHY_IT_MATTERS_MIN_SCORE` and `why_it_matters` is non-empty valid Sorani.
        """
        raw_why = str(getattr(article, "why_it_matters", "") or "").strip()
        if not raw_why:
            return ""
        min_score = float(getattr(config, "WHY_IT_MATTERS_MIN_SCORE", 8.5))
        score = float(getattr(article, "importance_score", 0.0) or 0.0)
        if score < min_score:
            return ""
        from processing.sorani_linter import normalize_numerals_to_ascii
        from processing.translator import sanitize_why_it_matters

        clean_why = normalize_numerals_to_ascii(sanitize_why_it_matters(raw_why))
        if not clean_why:
            return ""
        return f"📌 بۆچی گرنگە: {self._escape_html(clean_why)}"

    def format_caption(
        self,
        article: Article,
        has_inline_source_button: bool = False,
    ) -> str:
        """
        Format a photo/video caption guaranteed to fit within Telegram's 1,024-character limit:
        - Prepends up to 3 unique country/region flag emojis when detected (category emoji fallback).
        - Preserves full multi-paragraph body text with `\\n\\n` spacing whenever it fits within 1,024 chars.
        - Appends `📌 بۆچی گرنگە: ...` below the body for `score >= WHY_IT_MATTERS_MIN_SCORE` when it fits cleanly.
        - Trims cleanly at a full sentence boundary ONLY when the full caption exceeds 1,024 chars.
        """
        from core.importance_ranker import is_genuine_kurdistan_event, is_politics_or_war

        caption_limit = int(getattr(config, "TELEGRAM_CAPTION_MAX_CHARS", 1024))
        display_cat = article.category
        if (display_cat or "").strip().lower() in {"kurdistan", "کوردستان", "كردستان"} and not is_genuine_kurdistan_event(article):
            display_cat = "military_conflict" if is_politics_or_war(article) else "politics_world"

        kurdish_cat, emoji = resolve_category_display(display_cat)
        clean_title, summary = reconcile_headline_and_summary(
            article.translated_title or "",
            article.translated_summary or "",
        )
        from processing.sorani_linter import normalize_numerals_to_ascii, strip_hallucinated_headline_countries

        clean_title = normalize_numerals_to_ascii(clean_title)
        summary = normalize_numerals_to_ascii(summary)
        orig_blob = f"{article.original_title or ''} {article.original_summary or ''}".strip()
        if clean_title and orig_blob:
            clean_title, _ = strip_hallucinated_headline_countries(
                clean_title,
                source_text=orig_blob,
                translated_summary=summary,
            )
        flags = extract_article_country_flags(
            article,
            clean_title=clean_title,
            clean_summary=summary,
        )
        header = self._build_header(clean_title, article, fallback_emoji=emoji, flags=flags)
        why_line = self._format_why_it_matters_block(article)
        why_suffix = f"\n\n{why_line}" if why_line else ""

        footer_parts = [
            "\n━━━━━━━━━━━━━━━",
        ]
        corrob_badge = format_corroboration_badge(
            int(getattr(article, "corroborated_source_count", 0) or 0)
        )
        if corrob_badge:
            footer_parts.append(corrob_badge)
        footer_parts.append(f"📁 {self._escape_html(kurdish_cat)}")
        footer_parts.append(f"📡 {self._escape_html(resolve_channel_handle())}")
        footer = "\n".join(footer_parts)

        def _minimal_caption() -> str:
            if why_suffix:
                cap_with_why = f"{header}{why_suffix}\n{footer}"
                if len(cap_with_why) <= caption_limit:
                    return cap_with_why
            caption = f"{header}\n{footer}"
            if len(caption) <= caption_limit:
                return caption
            safe_head = self._truncate_summary(clean_title, max_len=max(120, caption_limit - len(footer) - 64))
            return f"{self._build_header(safe_head, article, fallback_emoji=emoji, flags=flags)}\n{footer}"[:caption_limit]

        if not summary or _is_duplicate_summary(clean_title, summary):
            return _minimal_caption()

        # Preserve full multi-paragraph summary whenever it fits cleanly within Telegram's 1,024-char limit
        full_summary = strip_leading_breaking_prefix(sanitize_neutral_sorani_text(summary))
        if not full_summary or _is_duplicate_summary(clean_title, full_summary):
            return _minimal_caption()

        escaped_full = self._escape_html(full_summary)
        if why_suffix:
            full_with_why = f"{header}\n\n{escaped_full}{why_suffix}\n{footer}"
            if len(full_with_why) <= caption_limit:
                return full_with_why

        full_result = f"{header}\n\n{escaped_full}\n{footer}"
        if len(full_result) <= caption_limit:
            # Full body fits, adding why_it_matters would overflow 1,024 -> omit why_it_matters cleanly
            return full_result

        # Only trim when the full caption genuinely exceeds 1,024 characters (always at a full sentence boundary)
        fixed_overhead = len(header) + len(footer) + 3  # `\n\n` + `\n`
        max_summary_budget = max(80, caption_limit - fixed_overhead)

        candidate_summary = sanitize_neutral_sorani_text(
            self._truncate_summary(full_summary, max_len=max_summary_budget)
        )
        if not candidate_summary or _is_duplicate_summary(clean_title, candidate_summary):
            return _minimal_caption()

        escaped_summary = self._escape_html(candidate_summary)
        result = f"{header}\n\n{escaped_summary}\n{footer}"

        # Iteratively step down by sentence boundary if HTML escaping expanded past 1,024 chars
        while len(result) > caption_limit and max_summary_budget > 80:
            max_summary_budget -= 60
            candidate_summary = sanitize_neutral_sorani_text(
                self._truncate_summary(full_summary, max_len=max_summary_budget)
            )
            if not candidate_summary or _is_duplicate_summary(clean_title, candidate_summary):
                minimal = f"{header}\n{footer}"
                return minimal if len(minimal) <= caption_limit else f"<b>{self._escape_html(clean_title[:200])}</b>\n{footer}"[:caption_limit]
            escaped_summary = self._escape_html(candidate_summary)
            result = f"{header}\n\n{escaped_summary}\n{footer}"

        if len(result) > caption_limit:
            # Drop optional summary cleanly rather than breaking HTML anchor or cutting mid-sentence
            minimal = f"{header}\n{footer}"
            if len(minimal) <= caption_limit:
                return minimal
            return f"<b>{self._escape_html(clean_title[:200])}</b>\n{footer}"[:caption_limit]

        # Append optional why_it_matters ONLY if it fits cleanly within the remaining 1,024-char budget
        if why_suffix:
            result_with_why = f"{header}\n\n{escaped_summary}{why_suffix}\n{footer}"
            if len(result_with_why) <= caption_limit:
                return result_with_why

        return result

    @staticmethod
    def _escape_html(text: str) -> str:
        """Escape HTML special characters for Telegram HTML parse mode."""
        return html.escape(text, quote=False)

    @staticmethod
    def _truncate_summary(text: str, max_len: int = 650) -> str:
        """Trim summary cleanly at a full sentence boundary (., ؟, !) with no mid-sentence ellipsis."""
        return trim_at_sentence_boundary(text, max_len=max_len)

    @staticmethod
    def _format_date(date_str: str) -> str:
        """Format a date string for display."""
        if not date_str:
            return ""
        try:
            from dateutil import parser as dateparser
            dt = dateparser.parse(date_str)
            if dt:
                return dt.strftime("%Y-%m-%d %H:%M UTC")
        except Exception:
            pass
        return date_str[:20] if len(date_str) > 20 else date_str
