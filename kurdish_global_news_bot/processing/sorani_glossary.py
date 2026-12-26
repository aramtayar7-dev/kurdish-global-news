"""
Kurdish Global News Bot — Configurable Newsroom Sorani Glossary & RTL Post-Processing

Maintains a versioned geopolitical/news terminology glossary for consistent
Central Kurdish (Sorani) broadcast journalism, formats concise glossary directives
for LLM system prompts, and deterministically enforces canonical Sorani terms and
clean RTL punctuation without altering URLs, numbers, or dates.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Mapping, Optional

import config
from processing.neutrality_sanitizer import (
    apply_universal_sorani_neutralizer,
    normalize_kurdistan_region_names,
)

logger = logging.getLogger("processing.sorani_glossary")

GLOSSARY_SCHEMA_VERSION = "v2"

# Canonical geopolitical, diplomatic, military, and institutional newsroom terms.
# Keys are source terms (English/Arabic/Persian) mapped to standard journalistic Sorani.
DEFAULT_SORANI_GLOSSARY: dict[str, str] = {
    # Core geopolitical & diplomatic terms
    "ceasefire": "ئاگربەست",
    "sanctions": "سزا",
    "UN Security Council": "ئەنجوومەنی ئاسایشی نەتەوە یەکگرتووەکان",
    "United Nations": "نەتەوە یەکگرتووەکان",
    "White House": "کۆشکی سپی",
    "Truth Social": "ترووس سۆشیاڵ",
    "TruthSocial": "ترووس سۆشیاڵ",
    "Pentagon": "پنتاگۆن",
    "NATO": "ناتۆ",
    "European Union": "یەکێتیی ئەورووپا",
    "Kremlin": "کرێملین",
    "U.S. State Department": "وەزارەتی دەرەوەی ئەمریکا",
    "US State Department": "وەزارەتی دەرەوەی ئەمریکا",
    "State Department": "وەزارەتی دەرەوەی ئەمریکا",
    "Ministry of Defense": "وەزارەتی بەرگری",
    "Kurdistan Regional Government": "حکوومەتی هەرێمی کوردستان",
    "Kurdistan Region": "هەرێمی کوردستان",
    "Kurdistan Parliament": "پەرلەمانی کوردستان",
    "Peshmerga": "پێشمەرگە",
    # Parliamentary & legislative bodies (explicit country qualification required)
    "Council of Representatives of Iraq": "پەرلەمانی عێراق",
    "Iraqi Parliament": "پەرلەمانی عێراق",
    "Iraq's Parliament": "پەرلەمانی عێراق",
    "European Parliament": "پەرلەمانی ئەورووپا",
    "Italian parliament": "پەرلەمانی ئیتاڵیا",
    "British parliament": "پەرلەمانی بەریتانیا",
    "French parliament": "پەرلەمانی فەڕەنسا",
    "German parliament": "پەرلەمانی ئەڵمانیا",
    "Turkish parliament": "پەرلەمانی تورکیا",
    "Iranian parliament": "پەرلەمانی ئێران",
    "House of Representatives": "پەرلەمان",
    "parliament": "پەرلەمان",
    # Military & conflict terms
    "airstrikes": "هێرشە ئاسمانییەکان",
    "airstrike": "هێرشی ئاسمانی",
    "ballistic missile": "مووشەکی بالیستی",
    "drone strike": "هێرشی درۆنی",
    "military base": "بنکەی سەربازی",
    "intelligence agency": "دەزگای هەواڵگری",
    "escalation": "گرژی و ئاڵۆزی",
    # Diplomatic & governance roles/concepts
    "prime minister": "سەرۆکوەزیران",
    "foreign minister": "وەزیری دەرەوە",
    "defense minister": "وەزیری بەرگری",
    "diplomatic talks": "دانوستانی دیپلۆماسی",
    "nuclear talks": "دانوستانی ئەتۆمی",
    "peace agreement": "ڕێککەوتنی ئاشتی",
    "humanitarian aid": "هاوکاریی مرۆیی",
    "embargo": "گەمارۆ",
    "refugees": "پەنابەران",
    "West Bank": "کەناری ڕۆژئاوا",
}

# Arabic & Persian newsroom term variants -> canonical Central Kurdish (Sorani)
# Applied deterministically during post-processing to eliminate regional phrasing leakage.
_FOREIGN_VARIANT_TO_SORANI: dict[str, str] = {
    "وقف إطلاق النار": "ئاگربەست",
    "وقف اطلاق النار": "ئاگربەست",
    "مجلس الأمن الدولي": "ئەنجوومەنی ئاسایشی نەتەوە یەکگرتووەکان",
    "مجلس الأمن": "ئەنجوومەنی ئاسایش",
    "الأمم المتحدة": "نەتەوە یەکگرتووەکان",
    "البيت الأبيض": "کۆشکی سپی",
    "البنتاغون": "پنتاگۆن",
    "حلف الناتو": "ناتۆ",
    "الناتو": "ناتۆ",
    "الاتحاد الأوروبي": "یەکێتیی ئەورووپا",
    "مجلس النواب العراقي": "پەرلەمانی عێراق",
    "البرلمان العراقي": "پەرلەمانی عێراق",
    "البرلمان الأوروبي": "پەرلەمانی ئەورووپا",
    "البرلمان الإيطالي": "پەرلەمانی ئیتاڵیا",
    "البرلمان": "پەرلەمان",
    "آتش‌بس": "ئاگربەست",
    "آتش بس": "ئاگربەست",
    "تحریم‌ها": "سزاکان",
    "تحریم ها": "سزاکان",
    "کاخ سفید": "کۆشکی سپی",
    "شورای امنیت سازمان ملل": "ئەنجوومەنی ئاسایشی نەتەوە یەکگرتووەکان",
    "شورای امنیت": "ئەنجوومەنی ئاسایش",
    "پنتاگون": "پنتاگۆن",
    # Deterministic Layer-2 neutral journalistic terminology normalization (Arabic & Sorani)
    "جيش الاحتلال الصهيوني": "سوپای ئیسرائیل",
    "قوات الاحتلال الإسرائيلي": "سوپای ئیسرائیل",
    "قوات الاحتلال الاسرائيلي": "سوپای ئیسرائیل",
    "قوات الاحتلال الصهيوني": "سوپای ئیسرائیل",
    "سوپای داگیرکەری زایۆنی": "سوپای ئیسرائیل",
    "سوپای داگیرکاری زایۆنی": "سوپای ئیسرائیل",
    "العدو الصهيوني": "ئیسرائیل",
    "الكيان الصهيوني": "ئیسرائیل",
    "الكيان المؤقت": "ئیسرائیل",
    "دوژمنی زایۆنی": "ئیسرائیل",
    "قەوارەی زایۆنی": "ئیسرائیل",
    "ڕژێمی زایۆنی": "ئیسرائیل",
    "رژێمی زایۆنی": "ئیسرائیل",
    "قوات الاحتلال الأمريكي": "هێزەکانی ئەمریکا",
    "قوات الاحتلال الامريكي": "هێزەکانی ئەمریکا",
    "الاحتلال الأمريكي": "هێزەکانی ئەمریکا",
    "الاحتلال الامريكي": "هێزەکانی ئەمریکا",
    "العدو الأمريكي": "ئەمریکا",
    "العدو الامريكي": "ئەمریکا",
    "الشيطان الأكبر": "ئەمریکا",
    "الشيطان الاكبر": "ئەمریکا",
    "دوژمنی ئەمریکی": "ئەمریکا",
    "داگیرکەری ئەمریکی": "ئەمریکا",
    "داگیرکاری ئەمریکی": "ئەمریکا",
    "ئەمریکای دوژمن": "ئەمریکا",
    "شەیتانی گەورە": "ئەمریکا",
    "المرتزقة": "چەکداران",
    "مرتزقة": "چەکداران",
    "بەکرێگیراوان": "چەکداران",
    "بەکرێگیراوەکان": "چەکداران",
    "العملاء": "هاوکاران",
    "خۆفرۆشان": "هاوکاران",
    "خۆفرۆشەکان": "هاوکاران",
    "الضفة الغربية": "کەناری ڕۆژئاوا",
    "الضفة الغربیة": "کەناری ڕۆژئاوا",
    "تأسيسات": "دامەزراوە",
    "تأسیسات": "دامەزراوە",
    "تاسیسات": "دامەزراوە",
    "مؤسسات": "دامودەزگا",
    "مؤسسة": "دامودەزگا",
    "مؤسسە": "دامودەزگا",
    "وزارة": "وەزارەتی",
    "تصريحات": "لێدوانەکان",
    "تصریحات": "لێدوانەکان",
    "تەسریحات": "لێدوانەکان",
    "اجتماع": "کۆبوونەوە",
    "ئجتیماع": "کۆبوونەوە",
    "تحقيقات": "لێکۆڵینەوەکان",
    "تحقیقات": "لێکۆڵینەوەکان",
    "عمليات": "ئۆپەراسیۆن",
    "عملیات": "ئۆپەراسیۆن",
    "نیروی قدس سپاه": "فەیلەقی قودسی سوپای پاسداران",
    "نیروی قدس": "فەیلەقی قودس",
    "سپاه پاسداران": "سوپای پاسداران",
    "سپاه": "سوپای پاسداران",
    "لشکر زینبیون": "لیوای زەینەبییون",
    "لشکر": "لیوا",
    "ارتش": "سوپا",
    "پهپاد": "درۆن",
    "موشک": "مووشەک",
    "پالایشگاه": "پاڵاوگە",
    "ناوگان": "کەشتیگەل",
    "نیروهای": "هێزەکانی",
    "مقامات": "بەرپرسان",
    "تحریم": "سزا",
    "اطلاعیه": "ڕاگەیەندراو",
    "بیانیه": "ڕاگەیەندراو",
    "وزارت خارجه": "وەزارەتی دەرەوە",
    "وزارة الخارجية": "وەزارەتی دەرەوە",
    "وزارت دفاع": "وەزارەتی بەرگری",
    "وزارة الدفاع": "وەزارەتی بەرگری",
    "سازمان": "دەزگای",
    "لبنان": "لوبنان",
    "جەبەل لوعنان": "جەبەل لوبنان",
}

_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_KURDISH_CHAR = r"[\u0621-\u064A\u0671-\u06D5]"
_BOUNDARY_LEFT = r"(?<![A-Za-z0-9_\u0621-\u064A\u0660-\u0669\u0671-\u06D5\u06F0-\u06F9\u200C])"
_BOUNDARY_RIGHT = r"(?![A-Za-z0-9_\u0621-\u064A\u0660-\u0669\u0671-\u06D5\u06F0-\u06F9\u200C])"

_WEST_BANK_NON_REGION_LOOKAHEAD = (
    r"(?!\s+(?:الشرق[يی][ةهە]|الأخرى|الاخرى|الجنوب[يی][ةهە]|الشمال[يی][ةهە]|اليسرى|اليمنى|نهر))"
)

# Literal MT Sorani calques / misspellings -> formal journalistic Sorani
_LITERAL_CALQUE_REPAIRS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<!\w)خانووی\s+سپی(?!\w)"), "کۆشکی سپی"),
    (re.compile(r"(?<!\w)ماڵی\s+سپی(?!\w)"), "کۆشکی سپی"),
    (re.compile(r"(?<!\w)(?:ڕاستیی?|راستیی?|حەقیقەتی)\s+کۆمەڵایەتی(?!\w)"), "ترووس سۆشیاڵ"),
    (re.compile(r"(?<!\w)ئاگربڕ(?!\w)"), "ئاگربەست"),
    (re.compile(r"(?<!\w)پێنتاگۆن(?!\w)"), "پنتاگۆن"),
    (re.compile(r"(?<!\w)پێنتاگون(?!\w)"), "پنتاگۆن"),
    (re.compile(r"(?<!\w)ئەنجومەنی\s+ئاسایشی\s+نەتەوە\s+یەکگرتووەکان(?!\w)"), "ئەنجوومەنی ئاسایشی نەتەوە یەکگرتووەکان"),
    (re.compile(rf"{_BOUNDARY_LEFT}کەنار(?:ی|ى|ەی|ەى)\s+باوک[یى]ی?ەوە{_BOUNDARY_RIGHT}"), "کەناری ڕۆژئاواوە"),
    (re.compile(rf"{_BOUNDARY_LEFT}کەنار(?:ی|ى|ەی|ەى)\s+باوک[یى](?P<suffix>دا|ش|){_BOUNDARY_RIGHT}"), r"کەناری ڕۆژئاوا\g<suffix>"),
    (re.compile(rf"{_BOUNDARY_LEFT}الضف[ةهە]\s+الغرب[يی][ةهە]{_BOUNDARY_RIGHT}"), "کەناری ڕۆژئاوا"),
    (re.compile(rf"{_BOUNDARY_LEFT}بالضف[ةهە](?:\s+الغرب[يی][ةهە])?{_WEST_BANK_NON_REGION_LOOKAHEAD}{_BOUNDARY_RIGHT}"), "لە کەناری ڕۆژئاوا"),
    (re.compile(rf"{_BOUNDARY_LEFT}للضف[ةهە](?:\s+الغرب[يی][ةهە])?{_WEST_BANK_NON_REGION_LOOKAHEAD}{_BOUNDARY_RIGHT}"), "بۆ کەناری ڕۆژئاوا"),
    (re.compile(rf"{_BOUNDARY_LEFT}والضف[ةهە](?:\s+الغرب[يی][ةهە])?{_WEST_BANK_NON_REGION_LOOKAHEAD}{_BOUNDARY_RIGHT}"), "و کەناری ڕۆژئاوا"),
    (re.compile(rf"{_BOUNDARY_LEFT}الضف[ةهە]{_WEST_BANK_NON_REGION_LOOKAHEAD}{_BOUNDARY_RIGHT}"), "کەناری ڕۆژئاوا"),
    # Pure Sorani broadcast-journalism vocabulary polish
    (re.compile(rf"{_BOUNDARY_LEFT}ت[اأئ]س[یي]سات[ەه](?P<suf>کان(?:[یي]|مان|تان|یان|دا|ەوە|یش|ش)?|کە(?:[یي]|ش|دا)?){_BOUNDARY_RIGHT}"), r"دامەزراوە\g<suf>"),
    (re.compile(rf"{_BOUNDARY_LEFT}ت[اأئ]س[یي]سات[ەه]{_BOUNDARY_RIGHT}"), "دامەزراوە"),
    (re.compile(rf"{_BOUNDARY_LEFT}ت[اأئ]س[یي]سات[یي](?P<suf>دا|ش|){_BOUNDARY_RIGHT}"), r"دامەزراوەی\g<suf>"),
    (re.compile(rf"{_BOUNDARY_LEFT}ت[اأئ]س[یي]سات(?P<suf>دا|ش|){_BOUNDARY_RIGHT}"), r"دامەزراوە\g<suf>"),
    (re.compile(rf"{_BOUNDARY_LEFT}(?:م[ؤو]سس?ات|موئەسس?ەسات)[ەه]?(?P<suf>کان(?:[یي]|مان|تان|یان|دا|ش)?){_BOUNDARY_RIGHT}"), r"دامودەزگا\g<suf>"),
    (re.compile(rf"{_BOUNDARY_LEFT}(?:م[ؤو]سس?ات|موئەسس?ەسات)[یي]{_BOUNDARY_RIGHT}"), "دامودەزگاکانی"),
    (re.compile(rf"{_BOUNDARY_LEFT}(?:م[ؤو]سس?ات|موئەسس?ەسات)[ەه]?(?P<suf>دا|ش|){_BOUNDARY_RIGHT}"), r"دامودەزگا\g<suf>"),
    (re.compile(rf"{_BOUNDARY_LEFT}(?:م[ؤو]سس?|موئەسس?ەس)[ەةه][یي]{_BOUNDARY_RIGHT}"), "دامودەزگای"),
    (re.compile(rf"{_BOUNDARY_LEFT}(?:م[ؤو]سس?|موئەسس?ەس)[ەةه]{_BOUNDARY_RIGHT}"), "دامودەزگا"),
    (re.compile(rf"{_BOUNDARY_LEFT}وزارت\s+(?:امور\s+)?خارج[هە]{_BOUNDARY_RIGHT}"), "وەزارەتی دەرەوە"),
    (re.compile(rf"{_BOUNDARY_LEFT}وزار[ةهە]\s+الخارج[یي][ةهە]{_BOUNDARY_RIGHT}"), "وەزارەتی دەرەوە"),
    (re.compile(rf"{_BOUNDARY_LEFT}وزارت\s+دفاع{_BOUNDARY_RIGHT}"), "وەزارەتی بەرگری"),
    (re.compile(rf"{_BOUNDARY_LEFT}وزار[ةهە]\s+الدفاع{_BOUNDARY_RIGHT}"), "وەزارەتی بەرگری"),
    (re.compile(rf"{_BOUNDARY_LEFT}وزارەت(?P<suf>[یي]|ەکە[یي]?|ەکان[یي]?|دا|ش|){_BOUNDARY_RIGHT}"), r"وەزارەت\g<suf>"),
    (re.compile(rf"{_BOUNDARY_LEFT}وزار[ةهە]{_BOUNDARY_RIGHT}"), "وەزارەتی"),
    (re.compile(rf"{_BOUNDARY_LEFT}(?:تصریحات|تصريحات|تەسریحات)[یي]{_BOUNDARY_RIGHT}"), "لێدوانەکانی"),
    (re.compile(rf"{_BOUNDARY_LEFT}(?:تصریحات|تصريحات|تەسریحات)(?P<suf>دا|ش|){_BOUNDARY_RIGHT}"), r"لێدوانەکان\g<suf>"),
    (re.compile(rf"{_BOUNDARY_LEFT}(?:اجتماع|ئجتیماع|ئیجتیماع)[یي]{_BOUNDARY_RIGHT}"), "کۆبوونەوەی"),
    (re.compile(rf"{_BOUNDARY_LEFT}(?:اجتماع|ئجتیماع|ئیجتیماع)(?P<suf>دا|ش|){_BOUNDARY_RIGHT}"), r"کۆبوونەوە\g<suf>"),
    (re.compile(rf"{_BOUNDARY_LEFT}تحق[یي]قات[یي]{_BOUNDARY_RIGHT}"), "لێکۆڵینەوەکانی"),
    (re.compile(rf"{_BOUNDARY_LEFT}تحق[یي]قات(?P<suf>دا|ش|){_BOUNDARY_RIGHT}"), r"لێکۆڵینەوەکان\g<suf>"),
    (re.compile(rf"{_BOUNDARY_LEFT}عمل[یي]ات{_BOUNDARY_RIGHT}"), "ئۆپەراسیۆن"),
    (re.compile(rf"{_BOUNDARY_LEFT}ن[یي]رو[یي]\s+قدس\s+سپاه(?:\s+پاسداران)?{_BOUNDARY_RIGHT}"), "فەیلەقی قودسی سوپای پاسداران"),
    (re.compile(rf"{_BOUNDARY_LEFT}ن[یي]رو[یي]\s+قدس{_BOUNDARY_RIGHT}"), "فەیلەقی قودس"),
    (re.compile(rf"{_BOUNDARY_LEFT}سپاه\s+پاسداران(?:\s+انقلاب\s+اسلام[یي])?{_BOUNDARY_RIGHT}"), "سوپای پاسداران"),
    (re.compile(rf"{_BOUNDARY_LEFT}سپاه{_BOUNDARY_RIGHT}"), "سوپای پاسداران"),
    (re.compile(rf"{_BOUNDARY_LEFT}لشکر\s+ز[یي]نب[یي]ون{_BOUNDARY_RIGHT}"), "لیوای زەینەبییون"),
    (re.compile(rf"{_BOUNDARY_LEFT}لشکر{_BOUNDARY_RIGHT}"), "لیوا"),
    (re.compile(rf"{_BOUNDARY_LEFT}مجلس\s+الأمن\s+الدول[یي]{_BOUNDARY_RIGHT}"), "ئەنجوومەنی ئاسایشی نەتەوە یەکگرتووەکان"),
    (re.compile(rf"{_BOUNDARY_LEFT}مجلس\s+(?:الأمن|الامن){_BOUNDARY_RIGHT}"), "ئەنجوومەنی ئاسایش"),
    (re.compile(rf"{_BOUNDARY_LEFT}ارتش[یي]{_BOUNDARY_RIGHT}"), "سوپایی"),
    (re.compile(rf"{_BOUNDARY_LEFT}ارتش{_BOUNDARY_RIGHT}"), "سوپا"),
    (re.compile(rf"{_BOUNDARY_LEFT}پهپاد(?:[\u200c\s]?ها[یي])?{_BOUNDARY_RIGHT}"), lambda m: "درۆنەکانی" if "های" in m.group(0) or "ها" in m.group(0) else "درۆن"),
    (re.compile(rf"{_BOUNDARY_LEFT}پهپاد[یي]{_BOUNDARY_RIGHT}"), "درۆنی"),
    (re.compile(rf"{_BOUNDARY_LEFT}موشک[\u200c\s]?ها(?P<iz>[یي]?){_BOUNDARY_RIGHT}"), lambda m: "مووشەکەکانی" if m.group("iz") else "مووشەکەکان"),
    (re.compile(rf"{_BOUNDARY_LEFT}موشک[یي]{_BOUNDARY_RIGHT}"), "مووشەکی"),
    (re.compile(rf"{_BOUNDARY_LEFT}موشک{_BOUNDARY_RIGHT}"), "مووشەک"),
    (re.compile(rf"{_BOUNDARY_LEFT}پالا[یي]شگاه[یي]?{_BOUNDARY_RIGHT}"), lambda m: "پاڵاوگەی" if m.group(0).endswith(("ی", "ي")) else "پاڵاوگە"),
    (re.compile(rf"{_BOUNDARY_LEFT}ناوگان[یي]?{_BOUNDARY_RIGHT}"), lambda m: "کەشتیگەلی" if m.group(0).endswith(("ی", "ي")) else "کەشتیگەل"),
    (re.compile(rf"{_BOUNDARY_LEFT}ن[یي]روها[یي]{_BOUNDARY_RIGHT}"), "هێزەکانی"),
    (re.compile(rf"{_BOUNDARY_LEFT}مقامات[یي]?{_BOUNDARY_RIGHT}"), lambda m: "بەرپرسانی" if m.group(0).endswith(("ی", "ي")) else "بەرپرسان"),
    (re.compile(rf"{_BOUNDARY_LEFT}تحر[یي]م[\u200c\s]?ها(?P<iz>[یي]?){_BOUNDARY_RIGHT}"), lambda m: "سزاکانی" if m.group("iz") else "سزاکان"),
    (re.compile(rf"{_BOUNDARY_LEFT}تحر[یي]م(?P<suf>[یي]|دا|){_BOUNDARY_RIGHT}"), lambda m: "سزای" if m.group("suf") in ("ی", "ي") else f"سزا{m.group('suf')}"),
    (re.compile(rf"{_BOUNDARY_LEFT}(?:اطلاع[یي][هە]|ب[یي]ان[یي][هە]){_BOUNDARY_RIGHT}"), "ڕاگەیەندراو"),
    (re.compile(rf"{_BOUNDARY_LEFT}سازمان[یي]?{_BOUNDARY_RIGHT}"), "دەزگای"),
    (re.compile(rf"{_BOUNDARY_LEFT}جەبەل\s+لوعنان(?P<suf>[یي]|دا|ەوە|ش|){_BOUNDARY_RIGHT}"), r"جەبەل لوبنان\g<suf>"),
    (re.compile(rf"{_BOUNDARY_LEFT}لبنان(?P<suf>[یي]|دا|ەوە|ش|){_BOUNDARY_RIGHT}"), r"لوبنان\g<suf>"),
)

_RTL_QUESTION_RE = re.compile(rf"({_KURDISH_CHAR})\s*\?")
_RTL_COMMA_RE = re.compile(rf"({_KURDISH_CHAR})\s*,")
_RTL_SEMICOLON_RE = re.compile(rf"({_KURDISH_CHAR})\s*;")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([،؛؟.!])")
_MISSING_SPACE_AFTER_PUNCT_RE = re.compile(rf"([،؛؟])({_KURDISH_CHAR}|[A-Za-z0-9])")

# Guard against over-broad Iraq-specific parliament substitution on non-Iraq stories
_GENERIC_PARLIAMENT_KEYS: frozenset[str] = frozenset({
    "parliament",
    "house of representatives",
    "البرلمان",
    "مجلس النواب",
})
_IRAQ_CONTEXT_RE = re.compile(
    r"(\biraq(?:i|'s)?\b|\bbaghdad\b|\bmosul\b|\bbasra\b|عێراق|العراق|بەغدا|بغداد)",
    re.IGNORECASE,
)
_IRAQI_PARLIAMENT_SORANI_RE = re.compile(
    rf"{_BOUNDARY_LEFT}(?:پەرلەمانی\s+عێراق|ئەنجوو?مەنی\s+نوێنەرانی\s+عێراق){_BOUNDARY_RIGHT}"
)


def _sanitize_override_value(key: str, value: str) -> str:
    """Prevent bare generic legislative keys from being overridden to Iraq-specific Sorani."""
    if key.strip().lower() in _GENERIC_PARLIAMENT_KEYS and _IRAQI_PARLIAMENT_SORANI_RE.search(value):
        return "پەرلەمان"
    return value


def _protect_urls(text: str) -> tuple[str, list[str]]:
    """Temporarily replace URLs with collision-safe placeholders before text transforms."""
    urls: list[str] = []

    def _sub(match: re.Match[str]) -> str:
        idx = len(urls)
        urls.append(match.group(0))
        return f"\uE000URL{idx}\uE001"

    return _URL_RE.sub(_sub, text), urls


def _restore_urls(text: str, urls: list[str]) -> str:
    for idx, url in enumerate(urls):
        text = text.replace(f"\uE000URL{idx}\uE001", url)
    return text


def normalize_rtl_punctuation(text: str) -> str:
    """
    Normalize Latin punctuation adjacent to Kurdish/Arabic text into clean RTL Sorani
    punctuation (`،`, `؟`, `؛`) while preserving URLs, numbers (e.g. `1,200`), and dates.
    """
    if not text:
        return ""

    protected, urls = _protect_urls(text)
    cleaned = _RTL_QUESTION_RE.sub(r"\1؟", protected)
    cleaned = _RTL_COMMA_RE.sub(r"\1،", cleaned)
    cleaned = _RTL_SEMICOLON_RE.sub(r"\1؛", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _MISSING_SPACE_AFTER_PUNCT_RE.sub(r"\1 \2", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return _restore_urls(cleaned, urls)


def _parse_env_glossary_overrides(raw_json: str) -> dict[str, str]:
    raw = (raw_json or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            logger.warning("TRANSLATION_GLOSSARY_OVERRIDES must be a JSON object; ignoring.")
            return {}
        out: dict[str, str] = {}
        for k, v in parsed.items():
            ks = str(k).strip()
            vs = str(v).strip()
            if ks and vs:
                out[ks] = vs
        return out
    except Exception as exc:
        logger.warning("Failed to parse TRANSLATION_GLOSSARY_OVERRIDES: %s", exc)
        return {}


class SoraniGlossary:
    """
    Configurable, versioned geopolitical/newsroom terminology glossary for Sorani Kurdish.

    Computes a deterministic `version` hash from its active term pairs so SQLite
    translation caches automatically invalidate whenever glossary entries change.
    """

    def __init__(
        self,
        overrides: Optional[Mapping[str, str]] = None,
        *,
        include_defaults: bool = True,
        load_env_overrides: bool = True,
    ) -> None:
        merged: dict[str, str] = dict(DEFAULT_SORANI_GLOSSARY) if include_defaults else {}
        if load_env_overrides:
            env_raw = getattr(config, "TRANSLATION_GLOSSARY_OVERRIDES", "")
            for k, v in _parse_env_glossary_overrides(env_raw).items():
                merged[k] = _sanitize_override_value(k, v)
        if overrides:
            for k, v in overrides.items():
                ks = str(k).strip()
                vs = str(v).strip()
                if ks and vs:
                    merged[ks] = _sanitize_override_value(ks, vs)

        self._terms: dict[str, str] = merged
        self._version: str = self._compute_version(merged)
        self._compiled_rules: list[tuple[re.Pattern[str], str]] = self._compile_enforcement_rules(merged)

    @staticmethod
    def _compute_version(terms: Mapping[str, str]) -> str:
        canonical = json.dumps(
            sorted((k.lower(), v) for k, v in terms.items()),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
        return f"{GLOSSARY_SCHEMA_VERSION}:{digest}"

    @staticmethod
    def _compile_enforcement_rules(terms: Mapping[str, str]) -> list[tuple[re.Pattern[str], str]]:
        # Combine active glossary terms + Arabic/Persian regional variants; sort longest-first
        combined: dict[str, str] = dict(_FOREIGN_VARIANT_TO_SORANI)
        combined.update(terms)
        ordered = sorted(combined.items(), key=lambda kv: len(kv[0]), reverse=True)
        rules: list[tuple[re.Pattern[str], str]] = []
        for src, dst in ordered:
            escaped = re.escape(src).replace(r"\ ", r"\s+")
            pattern = re.compile(
                rf"{_BOUNDARY_LEFT}{escaped}{_BOUNDARY_RIGHT}",
                re.IGNORECASE,
            )
            rules.append((pattern, dst))
        return rules

    @property
    def terms(self) -> dict[str, str]:
        return dict(self._terms)

    @property
    def version(self) -> str:
        return self._version

    def matching_terms(self, source_text: str) -> list[tuple[str, str]]:
        """Return active glossary `(source, sorani)` pairs present in `source_text`."""
        if not source_text or not source_text.strip():
            return []
        lowered = source_text.lower()
        hits: list[tuple[str, str]] = []
        for src, dst in sorted(self._terms.items(), key=lambda kv: len(kv[0]), reverse=True):
            if src.lower() in lowered:
                hits.append((src, dst))
        return hits

    def format_for_prompt(self, source_text: str = "", max_terms: int = 24) -> str:
        """Render a concise mandatory terminology glossary block for LLM prompts."""
        if not self._terms:
            return ""

        selected: list[tuple[str, str]] = []
        seen: set[str] = set()

        # Prioritize terms explicitly appearing in the source text first
        for src, dst in self.matching_terms(source_text):
            key = src.lower()
            if key not in seen:
                selected.append((src, dst))
                seen.add(key)

        # Fill remaining slots with core high-frequency geopolitical entries
        for src, dst in self._terms.items():
            if len(selected) >= max_terms:
                break
            key = src.lower()
            if key not in seen:
                selected.append((src, dst))
                seen.add(key)

        lines = [f'  * "{src}" -> "{dst}"' for src, dst in selected[:max_terms]]
        return "Mandatory Geopolitical & Newsroom Terminology Glossary:\n" + "\n".join(lines)

    def enforce(self, translated_text: str, source_text: str = "") -> str:
        """
        Deterministically enforce canonical Sorani glossary terms, repair known literal
        MT calques, and clean RTL punctuation while strictly preserving URLs and numbers.
        """
        if not translated_text or not translated_text.strip():
            return ""

        protected, urls = _protect_urls(translated_text)
        result = protected

        # Run universal partisan neutralizer & 4-part Kurdistan regional normalizer BEFORE
        # single-word glossary rules so compound patterns (e.g. `مرتزقة العدو السعودي`,
        # `بەکرێگیراوانی دوژمنی سعودیه`, context-aware South Kurdistan) match cleanly first.
        result = apply_universal_sorani_neutralizer(result)
        result = normalize_kurdistan_region_names(result, context_text=source_text)

        for pattern, replacement in self._compiled_rules:
            result = pattern.sub(replacement, result)

        for calque_re, replacement in _LITERAL_CALQUE_REPAIRS:
            result = calque_re.sub(replacement, result)

        # Re-apply universal neutralizer & regional normalizer after glossary/calque repairs
        # to ensure idempotent, zero-leakage Sorani output.
        result = apply_universal_sorani_neutralizer(result)
        result = normalize_kurdistan_region_names(result, context_text=source_text)

        # Strip hallucinated/over-broad "پەرلەمانی عێراق" when the source text is not about Iraq
        if source_text and source_text.strip() and not _IRAQ_CONTEXT_RE.search(source_text):
            if _IRAQI_PARLIAMENT_SORANI_RE.search(result):
                result = _IRAQI_PARLIAMENT_SORANI_RE.sub("پەرلەمان", result)

        result = _restore_urls(result, urls)
        result = normalize_rtl_punctuation(result)
        return result

    def with_overrides(self, extra_terms: Optional[Mapping[str, str]]) -> "SoraniGlossary":
        """
        Return a NEW `SoraniGlossary` merging `extra_terms` over the current terms
        without mutating `DEFAULT_SORANI_GLOSSARY` or `self`.
        """
        combined = dict(self._terms)
        if extra_terms:
            for k, v in extra_terms.items():
                ks = str(k or "").strip()
                vs = str(v or "").strip()
                if ks and vs:
                    combined[ks] = vs
        return SoraniGlossary(
            overrides=combined,
            include_defaults=False,
            load_env_overrides=False,
        )


_DEFAULT_GLOSSARY_INSTANCE: Optional[SoraniGlossary] = None


def get_default_glossary() -> SoraniGlossary:
    """Return the process-wide default SoraniGlossary instance."""
    global _DEFAULT_GLOSSARY_INSTANCE
    if _DEFAULT_GLOSSARY_INSTANCE is None:
        _DEFAULT_GLOSSARY_INSTANCE = SoraniGlossary()
    return _DEFAULT_GLOSSARY_INSTANCE


async def load_glossary_from_db(
    db: object,
    *,
    base_glossary: Optional[SoraniGlossary] = None,
) -> SoraniGlossary:
    """
    Load persisted custom glossary terms from `db` (SQLite or Supabase) and merge
    them cleanly on top of `base_glossary` (or built-in defaults + env overrides)
    without mutating `DEFAULT_SORANI_GLOSSARY`.
    """
    base = base_glossary if base_glossary is not None else SoraniGlossary()
    if db is None or not hasattr(db, "get_glossary_terms"):
        return base
    try:
        custom_terms = await db.get_glossary_terms()  # type: ignore[attr-defined]
        if isinstance(custom_terms, dict) and custom_terms:
            return base.with_overrides(custom_terms)
    except Exception as exc:
        logger.debug("Falling back to default glossary (DB read skipped): %s", exc)
    return base
