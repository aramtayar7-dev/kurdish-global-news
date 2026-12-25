"""
Kurdish Global News Bot — Universal Journalistic Neutrality & Kurdistan Regional Normalizer

Provides zero-circular-dependency, deterministic pre-translation (Arabic) and
post-translation (Central Kurdish / Sorani) neutrality sanitization plus Four-Parts
of Kurdistan geographic normalization for ALL news sources and fallback paths.
"""

from __future__ import annotations

import re

# Unicode Arabic/Kurdish word boundaries (prevents substring corruption inside longer words)
_BOUNDARY_LEFT = r"(?<![A-Za-z0-9_\u0621-\u064A\u0660-\u0669\u0671-\u06D5\u06F0-\u06F9\u200C])"
_BOUNDARY_RIGHT = r"(?![A-Za-z0-9_\u0621-\u064A\u0660-\u0669\u0671-\u06D5\u06F0-\u06F9\u200C])"

_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_DIRECT_QUOTATION_RE = re.compile(r"«[^»\n]+»|“[^”\n]+”|‘[^’\n]+’|\"[^\"\n]+\"")

# Source-channel promotional / CTA footer segments (pre-translation EN/AR/FA & post-translation Sorani)
_CTA_SEGMENT_RE = re.compile(
    r"^(?:[\s\W_]*)"
    r"(?:"
    # English
    r"follow\s+us(?:\s+on\b.*)?|follow|subscribe(?:\s+now|\s+to\b.*)?|"
    r"join\s+us(?:\s+now|\s+on\b.*)?|join(?:\s+our\s+channel)?|"
    r"boost(?:\s+us|\s+the\s+channel)?|chat|discussion|discuss|"
    r"share(?:\s+this)?|turn\s+on\s+notifications|read\s+more|more\s+news|"
    r"support\s+us|donate|tip\s+us|contact\s+us|advertise|"
    # Arabic
    r"تابعونا(?:\s+على\b.*)?|اشتركوا(?:\s+في\b.*)?|اشترك(?:\s+في\b.*)?|"
    r"انضموا(?:\s+إلينا|\s+الى\b.*|\s+إلى\b.*)?|دردش[ةه]|نقاش|مناقش[ةه]|"
    r"مجموع[ةه]\s+النقاش|شاركوا|للاشتراك|للمزيد|ادعمونا|تواصل\s+معنا|"
    # Persian
    r"عضویت(?:\s+در\s+کانال)?|دنبال\s+کنید|گروه\s+بحث|گفتگو|چت|اشتراک\s+گذاری|"
    # Central Kurdish (Sorani)
    r"فۆڵۆومان\s+بکەن|فۆڵۆومان\s+بکە|بەدوای\s+ئێمەدا\s+بگەڕێن|"
    r"گفتوگۆ|چات|سەبسکرایب|بەشداربن|بەشدار\s+ببن|"
    r"جۆینمان\s+بکەن|جۆینمان\s+بکە|بڵاوی\s+بکەنەوە|هاوبەشی\s+پێ\s+بکەن|"
    r"پشتیوانیمان\s+بکەن|کەناڵەکەمان\s+بڵاوبکەنەوە"
    r")"
    r"(?:[\s\W_]*)$",
    re.IGNORECASE,
)

# Trailing inline CTA suffix (e.g. "... news sentence. | Follow us | Chat" or "— فۆڵۆومان بکەن | گفتوگۆ")
_TRAILING_INLINE_CTA_RE = re.compile(
    r"(?:\s*[|•·—–\-]\s*"
    r"(?:follow\s+us|subscribe|join\s+us|boost|chat|discussion|"
    r"تابعونا|اشتركوا|انضموا|دردش[ةه]|نقاش|"
    r"فۆڵۆومان\s+بکەن|گفتوگۆ|سەبسکرایب|بەشداربن|جۆینمان\s+بکەن)"
    r")+\s*$",
    re.IGNORECASE,
)


def _is_cta_only_line(line: str) -> bool:
    stripped = (line or "").strip()
    if not stripped:
        return False
    if _CTA_SEGMENT_RE.match(stripped):
        return True
    parts = [p.strip() for p in re.split(r"[|•·]+", stripped) if p.strip()]
    if len(parts) >= 2 and all(_CTA_SEGMENT_RE.match(p) for p in parts):
        return True
    return False


def strip_channel_cta_lines(text: str) -> str:
    """
    Strip standalone/trailing source-channel promo & CTA footer lines
    (e.g. `Follow us | Chat`, `Subscribe`, `تابعونا`, `فۆڵۆومان بکەن | گفتوگۆ`)
    without touching real news sentences or paragraphs.
    """
    if not isinstance(text, str) or not text:
        return ""

    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    kept: list[str] = []
    for line in lines:
        if _is_cta_only_line(line):
            continue
        cleaned_line = _TRAILING_INLINE_CTA_RE.sub("", line).rstrip()
        if not cleaned_line.strip():
            if kept and kept[-1].strip():
                kept.append("")
            continue
        if _is_cta_only_line(cleaned_line):
            continue
        kept.append(cleaned_line)

    while kept and not kept[-1].strip():
        kept.pop()
    while kept and not kept[0].strip():
        kept.pop(0)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def _protect_urls(text: str) -> tuple[str, list[str]]:
    urls: list[str] = []

    def _sub(match: re.Match[str]) -> str:
        idx = len(urls)
        urls.append(match.group(0))
        return f"\uE000NURL{idx}\uE001"

    return _URL_RE.sub(_sub, text), urls


def _restore_urls(text: str, urls: list[str]) -> str:
    for idx, url in enumerate(urls):
        text = text.replace(f"\uE000NURL{idx}\uE001", url)
    return text


def _protect_quotes(text: str) -> tuple[str, dict[str, str]]:
    placeholders: dict[str, str] = {}

    def _mask(match: re.Match[str]) -> str:
        quoted = match.group(0)
        inner = quoted[1:-1].strip()
        if not inner or (len(inner.split()) < 2 and len(inner) < 24):
            return quoted
        token = f"\uE002NQT{len(placeholders)}\uE003"
        placeholders[token] = quoted
        return token

    return _DIRECT_QUOTATION_RE.sub(_mask, text), placeholders


def _restore_quotes(text: str, placeholders: dict[str, str]) -> str:
    for token, original in placeholders.items():
        text = text.replace(token, original)
    return text


# ═══════════════════════════════════════════════════════════════════════════
# 1. Country Demonym / Variant Lookup Tables (Arabic & Sorani)
# ═══════════════════════════════════════════════════════════════════════════

# Arabic country adjectives/names -> (canonical Arabic country, canonical Sorani country)
_ARABIC_COUNTRY_ENTRIES: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("السعودي", "السعودية", "السعوديه", "سعودي", "سعودية", "سعوديه"), "السعودية", "سعودیە"),
    (("الإماراتي", "الاماراتي", "الإماراتية", "الاماراتية", "الإمارات", "الامارات", "إماراتي", "اماراتي"), "الإمارات", "ئیمارات"),
    (("الأمريكي", "الامريكي", "الأميركي", "الاميركي", "الأمريكية", "الامريكية", "الأميركية", "الاميركية", "أمريكي", "امريكي"), "الولايات المتحدة", "ئەمریکا"),
    (("الصهيوني", "الصهيونية", "الإسرائيلي", "الاسرائيلي", "الإسرائيلية", "الاسرائيلية", "إسرائيلي", "اسرائيلي", "صهيوني"), "إسرائيل", "ئیسرائیل"),
    (("البريطاني", "البريطانية", "بريطاني", "بريطانية"), "بريطانيا", "بەریتانیا"),
    (("الفرنسي", "الفرنسية", "فرنسي", "فرنسية"), "فرنسا", "فەرەنسا"),
    (("التركي", "التركية", "تركي", "تركية"), "تركيا", "تورکیا"),
    (("الإيراني", "الايراني", "الإيرانية", "الايرانية", "إيراني", "ايراني"), "إيران", "ئێران"),
    (("العراقي", "العراقية", "عراقي"), "العراق", "عێراق"),
    (("السوري", "السورية", "سوري"), "سوريا", "سووریا"),
    (("القطري", "القطرية", "قطري"), "قطر", "قەتەر"),
    (("الأردني", "الاردني", "الأردنية", "الاردنية", "أردني"), "الأردن", "ئوردن"),
    (("المصري", "المصرية", "مصري"), "مصر", "میسر"),
    (("الكويتي", "الكويتية", "كويتي"), "الكويت", "کوەیت"),
    (("البحريني", "البحرينية", "بحريني"), "البحرين", "بەحرەین"),
    (("اليمني", "اليمنية", "يمني"), "اليمن", "یەمەن"),
    (("اللبناني", "اللبنانية", "لبناني"), "لبنان", "لوبنان"),
    (("الروسي", "الروسية", "روسي"), "روسيا", "ڕووسیا"),
    (("الأوكراني", "الاوكراني", "الأوكرانية", "الاوكرانية"), "أوكرانيا", "ئۆکرانیا"),
    (("الصيني", "الصينية", "صيني"), "الصين", "چین"),
    (("الألماني", "الالماني", "الألمانية", "الالمانية"), "ألمانيا", "ئەڵمانیا"),
    (("الإيطالي", "الايطالي", "الإيطالية", "الايطالية"), "إيطاليا", "ئیتاڵیا"),
    (("الهندي", "الهندية"), "الهند", "هیندستان"),
    (("الباكستاني", "الباكستانية"), "باكستان", "پاکستان"),
    (("الأفغاني", "الافغاني", "الأفغانية", "الافغانية"), "أفغانستان", "ئەفغانستان"),
    (("السوداني", "السودانية"), "السودان", "سوودان"),
    (("المغربي", "المغربية"), "المغرب", "مەغریب"),
    (("الجزائري", "الجزائرية"), "الجزائر", "جەزائیر"),
    (("الليبي", "الليبية"), "ليبيا", "لیبیا"),
    (("الغربي", "الغربية"), "الغرب", "ڕۆژئاوا"),
)

_ARABIC_TO_AR_COUNTRY: dict[str, str] = {}
_ARABIC_TO_KU_COUNTRY: dict[str, str] = {}
for _variants, _ar_name, _ku_name in _ARABIC_COUNTRY_ENTRIES:
    for _v in _variants:
        _ARABIC_TO_AR_COUNTRY[_v] = _ar_name
        _ARABIC_TO_KU_COUNTRY[_v] = _ku_name

_ARABIC_COUNTRY_ALT = "|".join(
    re.escape(k) for k in sorted(_ARABIC_TO_AR_COUNTRY.keys(), key=len, reverse=True)
)

# Sorani country variants (including Arabic-heh typos & demonyms) -> canonical Sorani country
_SORANI_COUNTRY_ENTRIES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("سعودیە", "سعودیه", "سعوودیە", "سعوودیه", "سعودی", "سعوودی", "سعودى", "سعوودى"), "سعودیە"),
    (("ئیمارات", "ئیماراتی", "ئیماراتى", "ئیماراتیی"), "ئیمارات"),
    (("ئەمریکا", "ئەمەریکا", "ئەمریکه", "ئەمەریکه", "ئەمریکی", "ئەمەریکی", "ئەمریکى", "ئەمەریکى"), "ئەمریکا"),
    (("ئیسرائیل", "ئسرائیل", "ئیسرائیلی", "ئیسرائیلى", "ئسرائیلی", "زایۆنیستی", "زایۆنیستیی", "زایۆنیست", "زایۆنی", "زایۆنى"), "ئیسرائیل"),
    (("بەریتانیا", "بەریتانیه", "بەریتانی", "بەریتانى"), "بەریتانیا"),
    (("فەرەنسا", "فەڕەنسا", "فەرەنسه", "فەڕەنسه", "فەرەنسی", "فەڕەنسی"), "فەرەنسا"),
    (("تورکیا", "تورکیه", "تورکی", "تورکى"), "تورکیا"),
    (("ئێران", "ئێرانی", "ئێرانى"), "ئێران"),
    (("عێراق", "عێراقی", "عێراقى"), "عێراق"),
    (("سووریا", "سوریا", "سووریه", "سوریه", "سووری", "سوری"), "سووریا"),
    (("قەتەر", "قەتەری"), "قەتەر"),
    (("ئوردن", "ئوردنی"), "ئوردن"),
    (("میسر", "میسری"), "میسر"),
    (("کوەیت", "کوەیتی", "کوێت", "کوێتی"), "کوەیت"),
    (("بەحرەین", "بەحرەینی"), "بەحرەین"),
    (("یەمەن", "یەمەنی"), "یەمەن"),
    (("لوبنان", "لوبنانی"), "لوبنان"),
    (("ڕووسیا", "روسیا", "ڕووسیه", "رووسیه", "ڕووسی", "رووسی"), "ڕووسیا"),
    (("ئۆکرانیا", "ئۆکرانیه", "ئۆکرانی"), "ئۆکرانیا"),
    (("چین", "چینی"), "چین"),
    (("ئەڵمانیا", "ئەڵمانیه", "ئەڵمانی"), "ئەڵمانیا"),
    (("ئیتاڵیا", "ئیتاڵیه", "ئیتاڵی"), "ئیتاڵیا"),
    (("سوودان", "سودان", "سوودانی", "سودانی"), "سوودان"),
)

_SORANI_TO_KU_COUNTRY: dict[str, str] = {}
for _variants, _ku_name in _SORANI_COUNTRY_ENTRIES:
    for _v in _variants:
        _SORANI_TO_KU_COUNTRY[_v] = _ku_name

_SORANI_COUNTRY_ALT = "|".join(
    re.escape(k) for k in sorted(_SORANI_TO_KU_COUNTRY.keys(), key=len, reverse=True)
)

# ═══════════════════════════════════════════════════════════════════════════
# 2. Arabic Pre-Translation Universal Partisan Neutralizer
# ═══════════════════════════════════════════════════════════════════════════

_AR_MERCENARIES_OF_ENEMY_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?P<proc>و|ف|ب|ل)?مرتزق[ةه]\s+(?:العدو|العدوان|الاحتلال)\s+"
    rf"(?P<c1>{_ARABIC_COUNTRY_ALT})"
    rf"(?:(?:\s+و\s*|\s+)(?P<c2>{_ARABIC_COUNTRY_ALT}))?"
    rf"{_BOUNDARY_RIGHT}"
)

_AR_MILITARY_OF_ENEMY_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?P<proc>و|ف|ب|ل)?(?P<force>جيش|قوات|طيران|طائرات|سلاح\s+جو)\s+"
    rf"(?:العدو|العدوان|الكيان|الاحتلال)\s+"
    rf"(?P<c1>{_ARABIC_COUNTRY_ALT})"
    rf"(?:(?:\s+و\s*|\s+)(?P<c2>{_ARABIC_COUNTRY_ALT}))?"
    rf"{_BOUNDARY_RIGHT}"
)

_AR_ENEMY_COUNTRY_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?:(?P<li_proc>لل)(?=(?:عدو|عدوان)\b)|(?P<proc>و|ف|ب|ك)?(?=ال(?:عدو|عدوان)\b))"
    rf"(?:ال)?(?:عدو|عدوان)\s+"
    rf"(?P<c1>{_ARABIC_COUNTRY_ALT})"
    rf"(?:(?:\s+و\s*|\s+)(?P<c2>{_ARABIC_COUNTRY_ALT}))?"
    rf"{_BOUNDARY_RIGHT}"
)

# Explicit Arabic Israel/US/Zionist/Iran/Syria epithets preserved cleanly in pre-translation
_AR_EXPLICIT_PRE_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(rf"{_BOUNDARY_LEFT}(?P<proc>و|ف|ب)?الكيان\s+(?:الصهيوني|المؤقت){_BOUNDARY_RIGHT}"),
        r"\g<proc>إسرائيل",
    ),
    (
        re.compile(rf"{_BOUNDARY_LEFT}للكيان\s+(?:الصهيوني|المؤقت){_BOUNDARY_RIGHT}"),
        "لإسرائيل",
    ),
    (
        re.compile(rf"{_BOUNDARY_LEFT}(?P<proc>و|ف|ب)?الشيطان\s+(?:الأكبر|الاكبر){_BOUNDARY_RIGHT}"),
        r"\g<proc>الولايات المتحدة",
    ),
    (
        re.compile(rf"{_BOUNDARY_LEFT}(?P<proc>و|ف|ب)?الاحتلال\s+(?:الأمريكي|الامريكي){_BOUNDARY_RIGHT}"),
        r"\g<proc>القوات الأمريكية",
    ),
    (
        re.compile(rf"{_BOUNDARY_LEFT}(?P<proc>و|ف|ب)?النظام\s+الصفوي{_BOUNDARY_RIGHT}"),
        r"\g<proc>إيران",
    ),
    (
        re.compile(rf"{_BOUNDARY_LEFT}سوري[اة]\s+المحتلة{_BOUNDARY_RIGHT}"),
        "سوريا",
    ),
    # Standalone enemy-media phrases (without a country name attached)
    (
        re.compile(rf"{_BOUNDARY_LEFT}(?P<proc>و|ف|ب|ل)?وسائل\s+(?:الإعلام|الاعلام|إعلام|اعلام)\s+(?:العدو|العدوان){_BOUNDARY_RIGHT}"),
        r"\g<proc>وسائل إعلام",
    ),
    (
        re.compile(rf"{_BOUNDARY_LEFT}(?P<proc>و|ف|ب|ل)?(?:إعلام|اعلام)\s+(?:العدو|العدوان){_BOUNDARY_RIGHT}"),
        r"\g<proc>وسائل إعلام",
    ),
    (
        re.compile(rf"{_BOUNDARY_LEFT}(?P<proc>و|ف|ب|ل)?مصادر\s+(?:إعلامية|اعلامية)\s+للعدو{_BOUNDARY_RIGHT}"),
        r"\g<proc>مصادر إعلامية",
    ),
    (
        re.compile(rf"{_BOUNDARY_LEFT}(?P<proc>و|ف|ب|ل)?مصادر\s+(?:العدو|العدوان){_BOUNDARY_RIGHT}"),
        r"\g<proc>مصادر إعلامية",
    ),
)

# Explicit Persian pre-translation partisan epithet rules (IRNA, Fars, Mehrnews, KhabarFouri)
# Note: preserve Persian ZWNJ (\u200C) inside words like `صهیونیست‌ها` by ordering longest first
# and matching explicit word boundaries without forbidding internal ZWNJ.
_FA_LB = r"(?<![A-Za-z0-9_\u0621-\u064A\u0660-\u0669\u0671-\u06D5\u06F0-\u06F9])"
_FA_RB = r"(?![A-Za-z0-9_\u0621-\u064A\u0660-\u0669\u0671-\u06D5\u06F0-\u06F9])"
_FA_EXPLICIT_PRE_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Longest phrases first so partial matches never leave stray adjectives behind
    (
        re.compile(rf"{_FA_LB}رژیم\s+جعلی\s+صهیونیست[یي]{_FA_RB}"),
        "اسرائیل",
    ),
    (
        re.compile(rf"{_FA_LB}رژیم\s+اشغالگر\s+قدس{_FA_RB}"),
        "اسرائیل",
    ),
    (
        re.compile(rf"{_FA_LB}رژیم\s+صهیونیست[یي]{_FA_RB}"),
        "اسرائیل",
    ),
    (
        re.compile(rf"{_FA_LB}رژیم\s+اشغالگر{_FA_RB}"),
        "اسرائیل",
    ),
    (
        re.compile(rf"{_FA_LB}نظامیان\s+صهیونیست{_FA_RB}"),
        "ارتش اسرائیل",
    ),
    (
        re.compile(rf"{_FA_LB}صهیونیست(?:\u200C|\s)?ها{_FA_RB}"),
        "اسرائیلی‌ها",
    ),
    (
        re.compile(rf"{_FA_LB}دشمن\s+صهیونیست[یي]{_FA_RB}"),
        "اسرائیل",
    ),
    (
        re.compile(rf"{_FA_LB}دشمن\s+[آا]مر[یي]کا[یي][یي]{_FA_RB}"),
        "آمریکا",
    ),
    (
        re.compile(rf"{_FA_LB}دشمن\s+سعود[یي]{_FA_RB}"),
        "عربستان سعودی",
    ),
    (
        re.compile(rf"{_FA_LB}[آا]مر[یي]کا[یي]\s+جنا[یي]تکار{_FA_RB}"),
        "آمریکا",
    ),
    (
        re.compile(rf"{_FA_LB}ش[یي]طان\s+بزرگ{_FA_RB}"),
        "آمریکا",
    ),
    (
        re.compile(rf"{_FA_LB}رسانه(?:\u200C|\s)?ها[یي]\s+دشمن{_FA_RB}"),
        "رسانه‌ها",
    ),
    (
        re.compile(rf"{_FA_LB}منابع\s+(?:خبری|رسانه(?:\u200C|\s)?ای)?\s*دشمن{_FA_RB}"),
        "منابع خبری",
    ),
)

# Sorani post-translation safety net for leaked Persian/Arabic Zionist & occupier epithets
_KU_ZIONIST_OCCUPIER_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Longest phrases first: `رژێمی داگیرکەری زایۆنی`, `رژێمی زایۆنیستی`, etc. -> `ئیسرائیل`
    (
        re.compile(
            rf"{_BOUNDARY_LEFT}"
            rf"(?:رژێم[یى]|ڕژێم[یى]|قەوارە[یى]|دەسەڵات[یى]|کیان[یى])\s+"
            rf"(?:داگیرکەر[یى]\s+زایۆنیست[یى]|داگیرکەر[یى]\s+زایۆن[یى]|زایۆنیست[یى]{{1,2}}|زایۆن[یى]{{1,2}}|داگیرکەر)"
            rf"(?P<suffix>دا|ەوە|یش)?"
            rf"{_BOUNDARY_RIGHT}"
        ),
        r"ئیسرائیل\g<suffix>",
    ),
    (
        re.compile(rf"{_BOUNDARY_LEFT}(?:زایۆنیست(?:یی?)?ەکان[یى]|زایۆنیی?ەکان[یى]){_BOUNDARY_RIGHT}"),
        "ئیسرائیلییەکانی",
    ),
    (
        re.compile(rf"{_BOUNDARY_LEFT}(?:زایۆنیست(?:یی?)?ەکان|زایۆنیی?ەکان){_BOUNDARY_RIGHT}"),
        "ئیسرائیلییەکان",
    ),
    (
        re.compile(rf"{_BOUNDARY_LEFT}(?:سوپا[یى]\s+داگیرکەر|هێزە\s+داگیرکەرەکان)(?P<suffix>دا|ەوە|یش)?{_BOUNDARY_RIGHT}"),
        r"سوپای ئیسرائیل\g<suffix>",
    ),
    # Also neutralize any raw Persian partisan phrases that leaked untranslated into Sorani output
    (
        re.compile(rf"{_FA_LB}رژیم\s+(?:جعلی\s+صهیونیست[یي]|اشغالگر\s+قدس|صهیونیست[یي]|اشغالگر){_FA_RB}"),
        "ئیسرائیل",
    ),
    (
        re.compile(rf"{_FA_LB}نظامیان\s+صهیونیست{_FA_RB}"),
        "سوپای ئیسرائیل",
    ),
    (
        re.compile(rf"{_FA_LB}صهیونیست(?:\u200C|\s)?ها{_FA_RB}"),
        "ئیسرائیلییەکان",
    ),
    (
        re.compile(rf"{_FA_LB}دشمن\s+صهیونیست[یي]{_FA_RB}"),
        "ئیسرائیل",
    ),
    (
        re.compile(rf"{_FA_LB}(?:دشمن\s+[آا]مر[یي]کا[یي][یي]|[آا]مر[یي]کا[یي]\s+جنا[یي]تکار|ش[یي]طان\s+بزرگ){_FA_RB}"),
        "ئەمریکا",
    ),
    (
        re.compile(rf"{_FA_LB}دشمن\s+سعود[یي]{_FA_RB}"),
        "سعودیە",
    ),
    (
        re.compile(
            rf"{_BOUNDARY_LEFT}"
            rf"(?:سوپا[یى]|هێزەکان[یى]|هێزە|فڕۆکە(?: جەنگییە)?کان[یى]|حکوو?مەت[یى]|بەرپرسان[یى]|میدیاکان[یى]|سەرچاوەکان[یى])\s+"
            rf"(?:زایۆنیست[یى]{{0,2}}|زایۆن[یى]{{1,2}}|صهیون[یي](?:ست[یي]?)?)"
            rf"(?P<suffix>دا|ەوە|یش)?"
            rf"{_BOUNDARY_RIGHT}"
        ),
        lambda m: f"{m.group(0).split()[0]} ئیسرائیل{m.group('suffix') or ''}",
    ),
    (
        re.compile(rf"{_BOUNDARY_LEFT}(?:زایۆنیست[یى]{{1,2}}|زایۆنیست|زایۆن[یى]){_BOUNDARY_RIGHT}"),
        "ئیسرائیلی",
    ),
    (
        re.compile(rf"{_FA_LB}صهیون[یي](?:ست[یي]?)?{_FA_RB}"),
        "ئیسرائیلی",
    ),
    # Standalone enemy-media phrases (Sorani single/double waw + raw leaked Arabic/Persian)
    (
        re.compile(
            rf"{_BOUNDARY_LEFT}"
            rf"(?:سەرچاوە\s+)?میدیا(?:ییەکان|کان)[یى]\s+(?:دوو?ژمن|داگیرکەر)"
            rf"(?P<suffix>دا|ەوە|یش)?"
            rf"{_BOUNDARY_RIGHT}"
        ),
        r"سەرچاوە میدیاییەکان\g<suffix>",
    ),
    (
        re.compile(
            rf"{_BOUNDARY_LEFT}"
            rf"(?:سەرچاوە\s+)?[رڕ]اگەیاندن(?:ەکان)?[یى]\s+(?:دوو?ژمن|داگیرکەر)"
            rf"(?P<suffix>دا|ەوە|یش)?"
            rf"{_BOUNDARY_RIGHT}"
        ),
        r"سەرچاوە میدیاییەکان\g<suffix>",
    ),
    (
        re.compile(
            rf"{_BOUNDARY_LEFT}"
            rf"سەرچاوەکان[یى]\s+(?:دوو?ژمن|داگیرکەر)"
            rf"(?P<suffix>دا|ەوە|یش)?"
            rf"{_BOUNDARY_RIGHT}"
        ),
        r"سەرچاوە میدیاییەکان\g<suffix>",
    ),
    (
        re.compile(
            rf"{_BOUNDARY_LEFT}"
            rf"(?:(?:وسائل\s+)?(?:الإعلام|الاعلام|إعلام|اعلام)\s+(?:العدو|العدوان)"
            rf"|مصادر\s+(?:إعلامية|اعلامية)\s+للعدو"
            rf"|مصادر\s+(?:العدو|العدوان))"
            rf"{_BOUNDARY_RIGHT}"
        ),
        "سەرچاوە میدیاییەکان",
    ),
    (
        re.compile(rf"{_FA_LB}(?:رسانه(?:\u200C|\s)?ها[یي]\s+دشمن|منابع\s+(?:خبری|رسانه(?:\u200C|\s)?ای)?\s*دشمن){_FA_RB}"),
        "سەرچاوە میدیاییەکان",
    ),
)

_AR_STANDALONE_MERCENARIES_ENEMY_RE = re.compile(
    rf"{_BOUNDARY_LEFT}(?P<proc>و|ف|ب|ل)?مرتزق[ةه]\s+(?:العدو|العدوان){_BOUNDARY_RIGHT}"
)

# Generic fallback for `مرتزقة (العدو|العدوان) ال<any_demonym>` not already in the country table
_AR_GENERIC_MERCENARIES_ENEMY_ANY_RE = re.compile(
    rf"{_BOUNDARY_LEFT}(?P<proc>و|ف|ب|ل)?مرتزق[ةه]\s+(?:العدو|العدوان)\s+(?P<adj>ال[\u0621-\u064A]{{3,}}){_BOUNDARY_RIGHT}"
)

# Standalone `مرتزقة <X>` (excluding Arabic prepositions/conjunctions/relatives so grammar stays intact)
_AR_NON_OWNER_FOLLOWERS = (
    r"في|من|على|إلى|الى|عن|مع|و|أو|او|ثم|قد|تم|كان|كانت|كانوا|"
    r"الذين|التي|الذي|اللذين|اللواتي|حيث|بين|قرب|ضد|تحت|فوق|داخل|خارج|عبر|بعد|قبل"
)
_AR_MERCENARIES_OF_ENTITY_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?P<proc>و|ف|ب|ل)?مرتزق[ةه]\s+"
    rf"(?!(?:{_AR_NON_OWNER_FOLLOWERS}){_BOUNDARY_RIGHT})"
    rf"(?P<entity>[\u0621-\u064A\u0671-\u06D5]+)"
    rf"{_BOUNDARY_RIGHT}"
)

_AR_BARE_MERCENARIES_RE = re.compile(
    rf"{_BOUNDARY_LEFT}(?P<proc>و|ف|ب|ل)?(?P<def>ال)?مرتزق[ةه]{_BOUNDARY_RIGHT}"
)
_AR_BARE_COLLABORATORS_RE = re.compile(
    rf"{_BOUNDARY_LEFT}(?P<proc>و|ف|ب|ل)?العملاء{_BOUNDARY_RIGHT}"
)

_ARABIC_SCRIPT_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D5]")


def _attach_arabic_proclitic(proc: str, phrase: str) -> str:
    if not proc:
        return phrase
    if proc == "ل":
        if phrase.startswith("ال"):
            return f"لل{phrase[2:]}"
        return f"ل{phrase}"
    return f"{proc}{phrase}"


def _format_arabic_owner_preposition(entity: str) -> str:
    """Format Arabic 'لـ<entity>' cleanly ('لل<stem>' if starting with 'ال', else 'لـ<entity>')."""
    if entity.startswith("ال") and len(entity) > 2:
        return f"لل{entity[2:]}"
    return f"لـ{entity}"


def sanitize_arabic_source_text(text: str) -> str:
    """
    Universal deterministic Arabic pre-translation neutrality sanitizer.

    Applies to ALL sources before LLM or Google Translate fallback:
      - `مرتزقة (العدو|العدوان) <country>` -> `القوات المتحالفة مع <country>`
      - `(العدو|العدوان) <country>` -> `<neutral country>`
      - Standalone `مرتزقة <X>` -> `مسلحون موالون لـ<X>`
      - Preserves direct quotations, URLs, numbers, and legal terms (e.g. `جريمة العدوان`).
    """
    if not isinstance(text, str) or not text:
        return ""
    if not _ARABIC_SCRIPT_RE.search(text):
        return text

    protected, urls = _protect_urls(text)
    masked, quote_map = _protect_quotes(protected)
    work = masked

    # 1. `مرتزقة (العدو|العدوان|الاحتلال) <country>[ <country2>]`
    def _sub_merc_enemy(m: re.Match[str]) -> str:
        proc = m.group("proc") or ""
        c1 = _ARABIC_TO_AR_COUNTRY.get(m.group("c1"), m.group("c1"))
        c2_raw = m.group("c2")
        target = f"{c1} و{_ARABIC_TO_AR_COUNTRY.get(c2_raw, c2_raw)}" if c2_raw else c1
        return _attach_arabic_proclitic(proc, f"القوات المتحالفة مع {target}")

    work = _AR_MERCENARIES_OF_ENEMY_RE.sub(_sub_merc_enemy, work)
    work = _AR_GENERIC_MERCENARIES_ENEMY_ANY_RE.sub(
        lambda m: _attach_arabic_proclitic(
            m.group("proc") or "", f"القوات المتحالفة مع الجانب {m.group('adj')}"
        ),
        work,
    )

    # 2. `(جيش|قوات|طيران|...) (العدو|العدوان|الكيان|الاحتلال) <country>`
    def _sub_mil_enemy(m: re.Match[str]) -> str:
        proc = m.group("proc") or ""
        force = m.group("force")
        c1 = _ARABIC_TO_AR_COUNTRY.get(m.group("c1"), m.group("c1"))
        c2_raw = m.group("c2")
        if c1 == "إسرائيل" and not c2_raw and force in ("جيش", "قوات"):
            phrase = "الجيش الإسرائيلي"
        elif c1 == "الولايات المتحدة" and not c2_raw and force == "قوات":
            phrase = "القوات الأمريكية"
        else:
            target = f"{c1} و{_ARABIC_TO_AR_COUNTRY.get(c2_raw, c2_raw)}" if c2_raw else c1
            phrase = f"{force} {target}"
        return _attach_arabic_proclitic(proc, phrase)

    work = _AR_MILITARY_OF_ENEMY_RE.sub(_sub_mil_enemy, work)

    # 3. `(العدو|العدوان) <country>[ <country2>]`
    def _sub_enemy_country(m: re.Match[str]) -> str:
        li_proc = m.group("li_proc") or ""
        proc = "ل" if li_proc else (m.group("proc") or "")
        c1 = _ARABIC_TO_AR_COUNTRY.get(m.group("c1"), m.group("c1"))
        c2_raw = m.group("c2")
        if c2_raw:
            c2 = _ARABIC_TO_AR_COUNTRY.get(c2_raw, c2_raw)
            return f"{_attach_arabic_proclitic(proc, c1)} و{c2}"
        return _attach_arabic_proclitic(proc, c1)

    work = _AR_ENEMY_COUNTRY_RE.sub(_sub_enemy_country, work)

    # 4. Explicit Israel/US/Zionist/Iran/Syria pre-translation rules (Arabic + Persian)
    for pat, repl in _AR_EXPLICIT_PRE_RULES:
        work = pat.sub(repl, work)
    for pat, repl in _FA_EXPLICIT_PRE_RULES:
        work = pat.sub(repl, work)

    # 5. Standalone `مرتزقة العدو` / `مرتزقة <X>` / bare `المرتزقة` / `العملاء`
    work = _AR_STANDALONE_MERCENARIES_ENEMY_RE.sub(
        lambda m: _attach_arabic_proclitic(m.group("proc") or "", "القوات المتحالفة"),
        work,
    )

    def _sub_merc_entity(m: re.Match[str]) -> str:
        proc = m.group("proc") or ""
        entity = m.group("entity")
        # Normalize Arabic country adjective if present
        norm_entity = _ARABIC_TO_AR_COUNTRY.get(entity, entity)
        owner = _format_arabic_owner_preposition(norm_entity)
        return _attach_arabic_proclitic(proc, f"مسلحون موالون {owner}")

    work = _AR_MERCENARIES_OF_ENTITY_RE.sub(_sub_merc_entity, work)

    work = _AR_BARE_MERCENARIES_RE.sub(
        lambda m: _attach_arabic_proclitic(
            m.group("proc") or "",
            "المسلحون" if m.group("def") else "مسلحون",
        ),
        work,
    )
    work = _AR_BARE_COLLABORATORS_RE.sub(
        lambda m: _attach_arabic_proclitic(m.group("proc") or "", "المتعاونون"),
        work,
    )

    restored = _restore_quotes(work, quote_map)
    return _restore_urls(restored, urls)


# ═══════════════════════════════════════════════════════════════════════════
# 3. Sorani Post-Translation Universal Partisan Neutralizer
# ═══════════════════════════════════════════════════════════════════════════

_KU_MERCENARIES_ENEMY_COUNTRY_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?:بەکرێگیراوانی|بەکرێگیراوانى|بەکرێگیراوەکانی|بەکرێگیراوەکانى)\s+"
    rf"(?:دوو?ژمنی|دوو?ژمنى|دەستدرێژیی?|داگیرکەری|داگیرکاری)\s+"
    rf"(?P<c1>{_SORANI_COUNTRY_ALT})"
    rf"(?P<suffix>دا|ەوە|یش)?"
    rf"{_BOUNDARY_RIGHT}"
)

_KU_FORCES_ENEMY_COUNTRY_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?P<force>سوپای|سوپاى|هێزە|هێزەکانی|هێزەکانى)\s+"
    rf"(?:دوو?ژمنی|دوو?ژمنى)\s+"
    rf"(?P<c1>{_SORANI_COUNTRY_ALT})"
    rf"(?P<suffix>دا|ەوە|یش)?"
    rf"{_BOUNDARY_RIGHT}"
)

_KU_ENEMY_COUNTRY_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?:دوو?ژمنی|دوو?ژمنى)\s+"
    rf"(?P<c1>{_SORANI_COUNTRY_ALT})"
    rf"(?P<suffix>دا|ەوە|یش)?"
    rf"{_BOUNDARY_RIGHT}"
)

_KU_INVERTED_ENEMY_COUNTRY_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?P<c1>{_SORANI_COUNTRY_ALT})(?:ی|ى)\s+دوو?ژمن"
    rf"(?P<suffix>دا|ەوە|یش)?"
    rf"{_BOUNDARY_RIGHT}"
)

_KU_MERCENARIES_BARE_ENEMY_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?:بەکرێگیراوانی|بەکرێگیراوانى|بەکرێگیراوەکانی|بەکرێگیراوەکانى)\s+"
    rf"(?:دوو?ژمن|دوو?ژمنان)"
    rf"(?P<suffix>دا|ەوە|یش)?"
    rf"{_BOUNDARY_RIGHT}"
)

_KU_MERCENARIES_ENEMY_ANY_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?:بەکرێگیراوانی|بەکرێگیراوانى|بەکرێگیراوەکانی|بەکرێگیراوەکانى)\s+"
    rf"(?:دوو?ژمنی|دوو?ژمنى)\s+"
    rf"(?P<target>[\u0621-\u064A\u0671-\u06D5]{{3,}})"
    rf"{_BOUNDARY_RIGHT}"
)

_KU_GENERIC_MERCENARIES_OF_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?:بەکرێگیراوانی|بەکرێگیراوانى|بەکرێگیراوەکانی|بەکرێگیراوەکانى)\s+"
)
_KU_BARE_MERCENARIES_RE = re.compile(
    rf"{_BOUNDARY_LEFT}(?:بەکرێگیراوان|بەکرێگیراوەکان|بەکرێگیراو){_BOUNDARY_RIGHT}"
)

# Normalize Arabic trailing ه (U+0647) in common Sorani country names -> proper Sorani spelling
_KU_COUNTRY_TRAILING_HEH_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(rf"{_BOUNDARY_LEFT}سعوو?دی\u0647(?P<suffix>دا|ەوە|یش)?{_BOUNDARY_RIGHT}"), r"سعودیە\g<suffix>"),
    (re.compile(rf"{_BOUNDARY_LEFT}فە[رڕ]ەنس\u0647(?P<suffix>دا|ەوە|یش)?{_BOUNDARY_RIGHT}"), r"فەرەنسا\g<suffix>"),
    (re.compile(rf"{_BOUNDARY_LEFT}سوو?ری\u0647(?P<suffix>دا|ەوە|یش)?{_BOUNDARY_RIGHT}"), r"سووریا\g<suffix>"),
    (re.compile(rf"{_BOUNDARY_LEFT}تورکی\u0647(?P<suffix>دا|ەوە|یش)?{_BOUNDARY_RIGHT}"), r"تورکیا\g<suffix>"),
    (re.compile(rf"{_BOUNDARY_LEFT}ئەمە?ریک\u0647(?P<suffix>دا|ەوە|یش)?{_BOUNDARY_RIGHT}"), r"ئەمریکا\g<suffix>"),
    (re.compile(rf"{_BOUNDARY_LEFT}بەریتانی\u0647(?P<suffix>دا|ەوە|یش)?{_BOUNDARY_RIGHT}"), r"بەریتانیا\g<suffix>"),
    (re.compile(rf"{_BOUNDARY_LEFT}ئۆکرانی\u0647(?P<suffix>دا|ەوە|یش)?{_BOUNDARY_RIGHT}"), r"ئۆکرانیا\g<suffix>"),
    (re.compile(rf"{_BOUNDARY_LEFT}ئەڵمانی\u0647(?P<suffix>دا|ەوە|یش)?{_BOUNDARY_RIGHT}"), r"ئەڵمانیا\g<suffix>"),
    (re.compile(rf"{_BOUNDARY_LEFT}ئیتاڵی\u0647(?P<suffix>دا|ەوە|یش)?{_BOUNDARY_RIGHT}"), r"ئیتاڵیا\g<suffix>"),
)


def apply_universal_sorani_neutralizer(text: str) -> str:
    """
    Deterministic Sorani post-translation safety net for ALL sources.

    Catches universal partisan patterns in Sorani (e.g. `بەکرێگیراوانی دوژمنی سعودیه` ->
    `هێزە هاوپەیمانەکانی سعودیە`, `دوژمنی ئیمارات` -> `ئیمارات`, generic `بەکرێگیراوانی <X>` ->
    `چەکدارانی سەر بە <X>`), normalizes Arabic trailing `ه` in common Sorani country names,
    and also neutralizes raw Arabic partisan phrases if any leaked untranslated.
    """
    if not isinstance(text, str) or not text:
        return ""

    protected, urls = _protect_urls(text)
    work = protected

    # 1. Raw Arabic partisan phrases that might have leaked untranslated into Sorani output
    def _sub_ar_merc_ku(m: re.Match[str]) -> str:
        proc = (m.group("proc") or "")
        prefix = "و " if proc == "و" else ""
        c1 = _ARABIC_TO_KU_COUNTRY.get(m.group("c1"), m.group("c1"))
        c2_raw = m.group("c2")
        target = f"{c1} و {_ARABIC_TO_KU_COUNTRY.get(c2_raw, c2_raw)}" if c2_raw else c1
        return f"{prefix}هێزە هاوپەیمانەکانی {target}"

    work = _AR_MERCENARIES_OF_ENEMY_RE.sub(_sub_ar_merc_ku, work)

    def _sub_ar_mil_ku(m: re.Match[str]) -> str:
        proc = (m.group("proc") or "")
        prefix = "و " if proc == "و" else ""
        force = m.group("force")
        c1 = _ARABIC_TO_KU_COUNTRY.get(m.group("c1"), m.group("c1"))
        c2_raw = m.group("c2")
        target = f"{c1} و {_ARABIC_TO_KU_COUNTRY.get(c2_raw, c2_raw)}" if c2_raw else c1
        if force == "جيش" or (force == "قوات" and c1 == "ئیسرائیل" and not c2_raw):
            return f"{prefix}سوپای {target}"
        if force in ("طيران", "طائرات", "سلاح جو"):
            return f"{prefix}فڕۆکە جەنگییەکانی {target}"
        return f"{prefix}هێزەکانی {target}"

    work = _AR_MILITARY_OF_ENEMY_RE.sub(_sub_ar_mil_ku, work)

    def _sub_ar_enemy_ku(m: re.Match[str]) -> str:
        proc = (m.group("proc") or "")
        prefix = "و " if proc == "و" else ""
        c1 = _ARABIC_TO_KU_COUNTRY.get(m.group("c1"), m.group("c1"))
        c2_raw = m.group("c2")
        target = f"{c1} و {_ARABIC_TO_KU_COUNTRY.get(c2_raw, c2_raw)}" if c2_raw else c1
        return f"{prefix}{target}"

    work = _AR_ENEMY_COUNTRY_RE.sub(_sub_ar_enemy_ku, work)

    work = _AR_STANDALONE_MERCENARIES_ENEMY_RE.sub(
        lambda m: ("و " if (m.group("proc") or "") == "و" else "") + "هێزە هاوپەیمانەکان",
        work,
    )

    def _sub_ar_merc_entity_ku(m: re.Match[str]) -> str:
        proc = (m.group("proc") or "")
        prefix = "و " if proc == "و" else ""
        entity = m.group("entity")
        norm_entity = _ARABIC_TO_KU_COUNTRY.get(entity, entity)
        return f"{prefix}چەکدارانی سەر بە {norm_entity}"

    work = _AR_MERCENARIES_OF_ENTITY_RE.sub(_sub_ar_merc_entity_ku, work)

    # 2. Sorani `بەکرێگیراوانی دوژمنی <country>` -> `هێزە هاوپەیمانەکانی <neutral country>`
    def _sub_ku_merc_enemy(m: re.Match[str]) -> str:
        country = _SORANI_TO_KU_COUNTRY.get(m.group("c1"), m.group("c1"))
        suffix = m.group("suffix") or ""
        return f"هێزە هاوپەیمانەکانی {country}{suffix}"

    work = _KU_MERCENARIES_ENEMY_COUNTRY_RE.sub(_sub_ku_merc_enemy, work)
    work = _KU_MERCENARIES_ENEMY_ANY_RE.sub(r"هێزە هاوپەیمانەکانی \g<target>", work)

    # 3. Sorani `(سوپای|هێزەکانی) دوژمنی <country>` -> `(سوپای|هێزەکانی) <neutral country>`
    def _sub_ku_forces_enemy(m: re.Match[str]) -> str:
        force_raw = m.group("force")
        force = "سوپای" if force_raw.startswith("سوپا") else "هێزەکانی"
        country = _SORANI_TO_KU_COUNTRY.get(m.group("c1"), m.group("c1"))
        suffix = m.group("suffix") or ""
        return f"{force} {country}{suffix}"

    work = _KU_FORCES_ENEMY_COUNTRY_RE.sub(_sub_ku_forces_enemy, work)

    # 4. Sorani `دوژمنی <country>` and `<country>ی دوژمن` -> `<neutral country>`
    def _sub_ku_enemy_country(m: re.Match[str]) -> str:
        country = _SORANI_TO_KU_COUNTRY.get(m.group("c1"), m.group("c1"))
        suffix = m.group("suffix") or ""
        return f"{country}{suffix}"

    work = _KU_ENEMY_COUNTRY_RE.sub(_sub_ku_enemy_country, work)
    work = _KU_INVERTED_ENEMY_COUNTRY_RE.sub(_sub_ku_enemy_country, work)

    # 5. Sorani `بەکرێگیراوانی دوژمن` / generic `بەکرێگیراوانی <X>`
    work = _KU_MERCENARIES_BARE_ENEMY_RE.sub(
        lambda m: f"هێزە چەکدارەکان{m.group('suffix') or ''}",
        work,
    )
    work = _KU_GENERIC_MERCENARIES_OF_RE.sub("چەکدارانی سەر بە ", work)
    work = _KU_BARE_MERCENARIES_RE.sub("چەکداران", work)

    # 5b. Sorani & leaked Persian Zionist/occupier partisan epithet safety net
    for pat, repl in _KU_ZIONIST_OCCUPIER_RULES:
        work = pat.sub(repl, work)

    # 6. Normalize Arabic trailing `ه` (U+0647) in common Sorani country names (`سعودیه` -> `سعودیە`)
    for pat, repl in _KU_COUNTRY_TRAILING_HEH_RULES:
        work = pat.sub(repl, work)

    return _restore_urls(work, urls)


# ═══════════════════════════════════════════════════════════════════════════
# 4. Four Parts of Kurdistan Geographic Normalization
# ═══════════════════════════════════════════════════════════════════════════

# Explicit KRG government / official institutions / Erbil administration context cues
_KRG_OFFICIAL_ADMIN_CONTEXT_RE = re.compile(
    r"(?:"
    r"حکوو?مەت|وەزارەت|وەزیری|پەرلەمان|سەرۆکایەتی|سەرۆکوەزیران|ئەنجوو?مەنی\s+وەزیران|"
    r"ئیدارەی\s+هەولێر|حکوو?مەتی\s+هەولێر|بەرپرسانی\s+هەولێر|"
    r"شاند(?:ێکی|ی)?|مووچە|بودجە|هەناردەی\s+نەوت|"
    r"حكوم[ةه]|وزار[ةه]|برلمان|رئاس[ةه]|وفد|إدارة\s+أربيل|"
    r"\bkrg\b|\berbil\s+administration\b|\bkurdistan\s+regional\s+government\b|"
    r"\bgovernment\b|\bministry\b|\bparliament\b|\bprime\s+minister\b|"
    r"\bdelegation\b|\boil\s+exports?\b"
    r")",
    re.IGNORECASE,
)

# Explicit KRG-region prefix (`إقليم شمال العراق` / `هەرێمی باکووری عێراق`) -> always `هەرێمی کوردستان`
_KRG_EXPLICIT_REGION_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?:(?:إقليم|اقليم)\s+شمال\s+العراق|هەرێمی\s+باکوو?ری\s+عێراق)"
    rf"(?P<suffix>دا|ەوە|یش)?"
    rf"{_BOUNDARY_RIGHT}",
    re.IGNORECASE,
)

# South Kurdistan (`شمال العراق` / `Northern Iraq` / `باکووری عێراق`) ->
# `باشووری کوردستان` by default, or `هەرێمی کوردستان` in official KRG/Erbil-admin context.
_SOUTH_KURDISTAN_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?:شمالي?\s+العراق|Northern\s+Iraq|North\s+Iraq|باکوو?ری\s+عێراق)"
    rf"(?P<suffix>دا|ەوە|یش)?"
    rf"{_BOUNDARY_RIGHT}",
    re.IGNORECASE,
)

# North Kurdistan (`جنوب شرق تركيا` / `Southeastern Turkey` / `باشووری ڕۆژهەڵاتی تورکیا`) -> `باکووری کوردستان`
_NORTH_KURDISTAN_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?:"
    rf"الجنوب\s+الشرقي\s+(?:من|لـ?)\s*تركي[اأ]|"
    rf"جنوب\s+شرقي?\s+تركي[اأ]|"
    rf"South[-\s]?eastern\s+(?:Turkey|T[üu]rkiye)|"
    rf"South[-\s]?east\s+(?:Turkey|T[üu]rkiye)|"
    rf"باشوو?ری\s+[ڕر]ۆژهە[ڵل]اتی\s+تورکی[ا\u0647ە]"
    rf")"
    rf"(?P<suffix>دا|ەوە|یش)?"
    rf"{_BOUNDARY_RIGHT}",
    re.IGNORECASE,
)

# East Kurdistan (`شمال غرب إيران` / `غرب إيران` / `Northwestern Iran` / `Western Iran` /
# `باکووری ڕۆژئاوای ئێران` / `ڕۆژئاوای ئێران`) -> `ڕۆژهەڵاتی کوردستان`
# Longer northwestern forms MUST appear before shorter western forms inside the alternation.
_EAST_KURDISTAN_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?:"
    rf"الشمال\s+الغربي\s+(?:من|لـ?)\s*(?:إيران|ايران)|"
    rf"شمال\s+غربي?\s+(?:إيران|ايران)|"
    rf"غربي?\s+(?:إيران|ايران)|"
    rf"North[-\s]?western\s+Iran|"
    rf"North[-\s]?west\s+Iran|"
    rf"Western\s+Iran|"
    rf"West\s+Iran|"
    rf"باکوو?ری\s+[ڕر]ۆژئاوای\s+ئێران|"
    rf"[ڕر]ۆژئاوای\s+ئێران"
    rf")"
    rf"(?P<suffix>دا|ەوە|یش)?"
    rf"{_BOUNDARY_RIGHT}",
    re.IGNORECASE,
)

# West Kurdistan (`شمال شرق سوريا` / `Northeastern Syria` / `باکووری ڕۆژهەڵاتی سووریا`) -> `ڕۆژئاوای کوردستان`
_WEST_KURDISTAN_RE = re.compile(
    rf"{_BOUNDARY_LEFT}"
    rf"(?:"
    rf"الشمال\s+الشرقي\s+(?:من|لـ?)\s*سوري[اة]|"
    rf"شمال\s+شرقي?\s+سوري[اة]|"
    rf"North[-\s]?eastern\s+Syria|"
    rf"North[-\s]?east\s+Syria|"
    rf"باکوو?ری\s+[ڕر]ۆژهە[ڵل]اتی\s+سوو?ری[ا\u0647ە]"
    rf")"
    rf"(?P<suffix>دا|ەوە|یش)?"
    rf"{_BOUNDARY_RIGHT}",
    re.IGNORECASE,
)


def normalize_kurdistan_region_names(text: str, *, context_text: str = "") -> str:
    """
    Enforce standard Central Kurdish (Sorani) journalistic geographic names for all
    Four Parts of Kurdistan:
      - South Kurdistan: `باکووری عێراق` / `شمال العراق` / `Northern Iraq` ->
        `باشووری کوردستان` (or `هەرێمی کوردستان` in official KRG/Erbil-admin context).
      - North Kurdistan: `باشووری ڕۆژهەڵاتی تورکیا` / `جنوب شرق تركيا` / `Southeastern Turkey` ->
        `باکووری کوردستان`.
      - East Kurdistan: `ڕۆژئاوای ئێران` / `باکووری ڕۆژئاوای ئێران` / `غرب إيران` /
        `شمال غرب إيران` / `Western Iran` / `Northwestern Iran` -> `ڕۆژهەڵاتی کوردستان`.
      - West Kurdistan: `باکووری ڕۆژهەڵاتی سووریا` / `شمال شرق سوريا` / `Northeastern Syria` ->
        `ڕۆژئاوای کوردستان`.
    """
    if not isinstance(text, str) or not text:
        return ""

    protected, urls = _protect_urls(text)
    work = protected

    # 1. Explicit `إقليم شمال العراق` / `هەرێمی باکووری عێراق` -> always `هەرێمی کوردستان`
    work = _KRG_EXPLICIT_REGION_RE.sub(r"هەرێمی کوردستان\g<suffix>", work)

    # 2. South Kurdistan (context-aware: `هەرێمی کوردستان` for official KRG/Erbil admin, else `باشووری کوردستان`)
    combined_ctx = f"{work} {context_text}" if context_text else work
    south_target = (
        "هەرێمی کوردستان"
        if _KRG_OFFICIAL_ADMIN_CONTEXT_RE.search(combined_ctx)
        else "باشووری کوردستان"
    )
    work = _SOUTH_KURDISTAN_RE.sub(rf"{south_target}\g<suffix>", work)

    # 3. North, East, and West Kurdistan
    work = _NORTH_KURDISTAN_RE.sub(r"باکووری کوردستان\g<suffix>", work)
    work = _EAST_KURDISTAN_RE.sub(r"ڕۆژهەڵاتی کوردستان\g<suffix>", work)
    work = _WEST_KURDISTAN_RE.sub(r"ڕۆژئاوای کوردستان\g<suffix>", work)

    return _restore_urls(work, urls)
